"""Этап 3: модели прогноза T и CO2 на 15/30/60 минут.

Все модели предсказывают ИЗМЕНЕНИЕ (y(t+h) - y(t)), потом прибавляем текущее значение.
Подбор гиперпараметров - на val; финальная модель переобучается на train+val и один раз
проверяется на test.
"""
from __future__ import annotations

import io
import itertools
import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prep import HORIZONS, PROC

SEED = 42
TARGETS = {"T": "T", "CO2": "CO2"}
SEQ_COLS = ["T", "CO2", "RH", "pir", "hour_sin", "hour_cos", "weekend", "T_out", "min_to_slot"]
SEQ_LEN = 12


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load():
    d = pd.read_parquet(PROC / "A101_5min.parquet")
    tcols = [c for c in d.columns if c.startswith(("T_h", "CO2_h"))]
    fcols = [c for c in d.columns if c not in tcols + ["observed", "split"]]
    return d, fcols, tcols


def tcols_of(var: str) -> list[str]:
    return [f"{var}_h{h}" for h in HORIZONS]


def metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    return {"MAE": mean_absolute_error(y, yhat), "RMSE": float(np.sqrt(mean_squared_error(y, yhat))),
            "R2": r2_score(y, yhat)}


def model_bytes(obj) -> int:
    buf = io.BytesIO()
    if isinstance(obj, nn.Module):
        torch.save(obj.state_dict(), buf)
    else:
        pickle.dump(obj, buf)
    return buf.getbuffer().nbytes


# ----------------------------------------------------------------------------- LSTM
class LSTMNet(nn.Module):
    def __init__(self, n_in: int, hidden: int, n_out: int):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_in, 32), nn.ReLU(), nn.Linear(32, n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(torch.cat([out[:, -1], x[:, -1]], dim=1))


def make_sequences(d: pd.DataFrame, idx: pd.Index) -> np.ndarray:
    """Окно последних SEQ_LEN шагов (60 мин) для каждой метки времени из idx."""
    arr = d[SEQ_COLS].to_numpy(dtype=np.float32)
    pos = d.index.get_indexer(idx)
    win = np.stack([arr[p - SEQ_LEN + 1: p + 1] for p in pos])
    return win


@dataclass
class LSTMModel:
    hidden: int = 32
    epochs: int = 40
    lr: float = 3e-3
    best_epoch: int | None = None
    net: LSTMNet | None = field(default=None, repr=False)

    def _prep(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)

    def fit(self, X, Y, Xv=None, Yv=None):
        set_seed()
        self.mu = X.reshape(-1, X.shape[-1]).mean(0)
        self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        self.ymu, self.ysd = Y.mean(0), Y.std(0) + 1e-6
        Xt = torch.tensor(self._prep(X))
        Yt = torch.tensor(((Y - self.ymu) / self.ysd).astype(np.float32))
        self.net = LSTMNet(X.shape[-1], self.hidden, Y.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        g = torch.Generator().manual_seed(SEED)
        best, best_state, hist = np.inf, None, []
        n_ep = self.best_epoch or self.epochs
        for ep in range(n_ep):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                loss = ((self.net(Xt[b]) - Yt[b]) ** 2).mean()
                loss.backward()
                opt.step()
            if Xv is not None:
                vl = float(((self.predict(Xv) - Yv) / self.ysd).__pow__(2).mean())
                hist.append(vl)
                if vl < best:
                    best, best_state, self.best_epoch = vl, {k: v.clone() for k, v in self.net.state_dict().items()}, ep + 1
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.history = hist
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(self._prep(X))).numpy()
        return out * self.ysd + self.ymu


# ----------------------------------------------------------------------------- фабрики и сетки
def grid(model: str):
    if model == "Ridge":
        return [{"alpha": a} for a in [0.1, 1, 10, 100]]
    if model == "RandomForest":
        return [{"max_depth": d, "min_samples_leaf": l} for d, l in itertools.product([10, 20], [2, 10])]
    if model == "XGBoost":
        return [{"max_depth": d, "learning_rate": lr} for d, lr in itertools.product([3, 5, 7], [0.05, 0.1])]
    if model == "MLP":
        return [{"hidden_layer_sizes": h, "alpha": a} for h, a in itertools.product([(64, 32), (128, 64)], [1e-4, 1e-2])]
    if model == "LSTM":
        return [{"hidden": h} for h in [32, 64]]
    raise ValueError(model)


def build(model: str, p: dict):
    if model == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"]))
    if model == "RandomForest":
        return RandomForestRegressor(n_estimators=200, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                     max_features=0.5, n_jobs=-1, random_state=SEED)
    if model == "MLP":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=p["hidden_layer_sizes"], alpha=p["alpha"],
                                                            learning_rate_init=1e-3, max_iter=300, early_stopping=True,
                                                            n_iter_no_change=15, random_state=SEED))
    raise ValueError(model)


class XGBMulti:
    """Отдельный бустинг на каждый горизонт, число деревьев - по ранней остановке на val."""

    def __init__(self, max_depth, learning_rate, n_estimators=None):
        self.p = dict(max_depth=max_depth, learning_rate=learning_rate)
        self.n_estimators = n_estimators
        self.models = []

    def fit(self, X, Y, Xv=None, Yv=None):
        self.models, best = [], []
        for j in range(Y.shape[1]):
            n = self.n_estimators[j] if self.n_estimators else 2000
            m = xgb.XGBRegressor(n_estimators=n, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                 random_state=SEED, n_jobs=4, tree_method="hist",
                                 early_stopping_rounds=50 if Xv is not None else None, **self.p)
            if Xv is not None:
                m.fit(X, Y[:, j], eval_set=[(Xv, Yv[:, j])], verbose=False)
                best.append(m.best_iteration + 1)
            else:
                m.fit(X, Y[:, j], verbose=False)
            self.models.append(m)
        if Xv is not None:
            self.n_estimators = best
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models])


# ----------------------------------------------------------------------------- основной цикл
def datasets(d, fcols, var):
    """Строки без пропусков в признаках и целях; Y - изменение относительно текущего значения."""
    tc = tcols_of(var)
    # для LSTM нужно полное окно 60 мин без пропусков; это же условие для всех моделей,
    # чтобы все сравнивались на одних и тех же строках
    win_ok = d[SEQ_COLS].notna().all(axis=1).astype(int).rolling(SEQ_LEN).sum().eq(SEQ_LEN)
    ok = d[fcols + tc].notna().all(axis=1) & win_ok
    out = {}
    for s in ["train", "val", "test"]:
        part = d[ok & (d.split == s)]
        out[s] = (part, part[fcols].to_numpy(), (part[tc].to_numpy() - part[[var]].to_numpy()), part[tc].to_numpy())
    return out


def fit_predict(model, params, d, fcols, var, sets, tune: bool):
    tr, va, te = sets["train"], sets["val"], sets["test"]
    if model == "LSTM":
        Xs = {s: make_sequences(d, sets[s][0].index) for s in sets}
        if tune:
            m = LSTMModel(hidden=params["hidden"]).fit(Xs["train"], tr[2], Xs["val"], va[2])
            return m, m.predict(Xs["val"]) + va[0][[var]].to_numpy()
        m = LSTMModel(hidden=params["hidden"], best_epoch=params["best_epoch"])
        Xtv = np.concatenate([Xs["train"], Xs["val"]]); Ytv = np.concatenate([tr[2], va[2]])
        t0 = time.perf_counter(); m.fit(Xtv, Ytv); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); pr = m.predict(Xs["test"]); t_inf = time.perf_counter() - t0
        return m, pr + te[0][[var]].to_numpy(), t_fit, t_inf
    if model == "XGBoost":
        if tune:
            m = XGBMulti(**params).fit(tr[1], tr[2], va[1], va[2])
            return m, m.predict(va[1]) + va[0][[var]].to_numpy()
        m = XGBMulti(params["max_depth"], params["learning_rate"], params["n_estimators"])
    else:
        m = build(model, params)
        if tune:
            m.fit(tr[1], tr[2])
            return m, m.predict(va[1]) + va[0][[var]].to_numpy()
    Xtv = np.concatenate([tr[1], va[1]]); Ytv = np.concatenate([tr[2], va[2]])
    t0 = time.perf_counter(); m.fit(Xtv, Ytv); t_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); pr = m.predict(te[1]); t_inf = time.perf_counter() - t0
    return m, pr + te[0][[var]].to_numpy(), t_fit, t_inf


MODELS = ["Ridge", "RandomForest", "XGBoost", "MLP", "LSTM"]


def run_all(log=print):
    set_seed()
    d, fcols, _ = load()
    rows, tuning, preds, fitted = [], [], {}, {}
    for var in TARGETS:
        sets = datasets(d, fcols, var)
        te_idx, y_te = sets["test"][0].index, sets["test"][3]
        y_va = sets["val"][3]
        # базовая модель: значение не изменится
        pers = np.repeat(sets["test"][0][[var]].to_numpy(), len(HORIZONS), axis=1)
        preds[(var, "Persistence")] = pd.DataFrame(pers, index=te_idx, columns=tcols_of(var))
        for j, h in enumerate(HORIZONS):
            rows.append({"target": var, "horizon": h, "model": "Persistence", **metrics(y_te[:, j], pers[:, j]),
                         "fit_s": 0.0, "infer_us": 0.0, "size_kb": 0.0})
        for model in MODELS:
            best, best_p = np.inf, None
            for p in grid(model):
                m, pv = fit_predict(model, p, d, fcols, var, sets, tune=True)
                score = np.mean([np.sqrt(mean_squared_error(y_va[:, j], pv[:, j])) for j in range(len(HORIZONS))])
                tuning.append({"target": var, "model": model, "params": str(p), "val_RMSE_mean": score})
                if score < best:
                    best, best_p = score, dict(p)
                    if model == "XGBoost":
                        best_p["n_estimators"] = m.n_estimators
                    if model == "LSTM":
                        best_p["best_epoch"] = m.best_epoch
            m, pt, t_fit, t_inf = fit_predict(model, best_p, d, fcols, var, sets, tune=False)
            fitted[(var, model)] = (m, best_p)
            preds[(var, model)] = pd.DataFrame(pt, index=te_idx, columns=tcols_of(var))
            size = sum(model_bytes(x) for x in m.models) if model == "XGBoost" else model_bytes(m.net if model == "LSTM" else m)
            for j, h in enumerate(HORIZONS):
                rows.append({"target": var, "horizon": h, "model": model, **metrics(y_te[:, j], pt[:, j]),
                             "fit_s": t_fit, "infer_us": 1e6 * t_inf / len(pt), "size_kb": size / 1024})
            log(f"{var:4s} {model:13s} best={best_p}  val RMSE={best:.3f}  fit={t_fit:.1f}s")
    res = pd.DataFrame(rows)
    base = res[res.model == "Persistence"].set_index(["target", "horizon"])["RMSE"]
    res["skill_vs_persistence"] = 1 - res["RMSE"] / res.set_index(["target", "horizon"]).index.map(base)
    return res, pd.DataFrame(tuning), preds, fitted, d, fcols
