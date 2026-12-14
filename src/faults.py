"""Этап 4: синтетические неисправности датчиков, детекторы и оценка.

Данные - офлайн-версия ряда (1 мин) из этапа 2. Обучение детекторов - на train (там неисправностей нет,
мусор уже вычищен), порог - по val, проверка - на test с внесёнными неисправностями.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest

from prep import PROC, SPLITS

SEED = 42
TYPES = ["stuck", "drift", "spike", "dropout", "bias"]
SCD30_OFFSET = 0.9     # самонагрев SCD30, известен после калибровки


def load_base() -> dict[str, pd.DataFrame]:
    off = pd.read_parquet(PROC / "A101_1min_offline.parquet")
    cols = ["temp_c", "temp2_c", "rh_pct", "co2_ppm", "pir"]
    base = off[cols].interpolate("time", limit_direction="both")   # длинные естественные дыры закрываем, чтобы
    return {k: base.loc[a:b].copy() for k, (a, b) in SPLITS.items()}  # потеря данных была только внесённая


# ----------------------------------------------------------------------------- внесение неисправностей
def inject(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Возвращает испорченный ряд, разметку по минутам и список событий."""
    rng = np.random.default_rng(seed)
    x = df.copy()
    n = len(x)
    lab = pd.DataFrame({"type": "normal", "channel": ""}, index=x.index)
    busy = np.zeros(n, bool)
    plan = [("stuck", 6, (60, 240)), ("drift", 4, (360, 720)), ("bias", 5, (180, 480)),
            ("dropout", 6, (10, 120)), ("spike", 15, (1, 3))]
    events = []
    for kind, count, (lo, hi) in plan:
        k = 0
        while k < count:
            L = int(rng.integers(lo, hi + 1))
            s = int(rng.integers(60, n - L - 60))
            if busy[max(0, s - 60): s + L + 60].any():
                continue
            busy[s: s + L] = True
            ch = "both" if kind == "dropout" else str(rng.choice(["co2_ppm", "temp_c"]))
            sl = slice(s, s + L)
            if kind == "stuck":
                x.iloc[sl, x.columns.get_loc(ch)] = x[ch].iloc[s]
            elif kind == "drift":
                amp = rng.uniform(150, 300) if ch == "co2_ppm" else rng.uniform(1.0, 2.0)
                x.iloc[sl, x.columns.get_loc(ch)] += np.linspace(0, amp, L)
            elif kind == "bias":
                amp = rng.uniform(100, 200) if ch == "co2_ppm" else rng.uniform(1.5, 2.5)
                x.iloc[sl, x.columns.get_loc(ch)] += amp * rng.choice([-1, 1]) if ch == "temp_c" else amp
            elif kind == "spike":
                amp = rng.uniform(400, 1500) if ch == "co2_ppm" else rng.uniform(3, 8) * rng.choice([-1, 1])
                x.iloc[sl, x.columns.get_loc(ch)] += amp
            elif kind == "dropout":
                x.iloc[sl, [x.columns.get_loc(c) for c in ["temp_c", "temp2_c", "rh_pct", "co2_ppm", "pir"]]] = np.nan
            lab.iloc[sl, 0] = kind
            lab.iloc[sl, 1] = ch
            events.append({"type": kind, "channel": ch, "start": x.index[s], "end": x.index[s + L - 1], "minutes": L})
            k += 1
    ev = pd.DataFrame(events).sort_values("start").reset_index(drop=True)
    return x, lab, ev


# ----------------------------------------------------------------------------- признаки для детекторов
def features(x: pd.DataFrame) -> pd.DataFrame:
    """Признаки на каждую минуту, только прошлое. Потерянные минуты держим последним значением,
    как сделал бы сервер, но флаг пропуска оставляем отдельно."""
    miss = x["co2_ppm"].isna()
    f = x.ffill()
    out = pd.DataFrame(index=x.index)
    out["co2"] = f.co2_ppm
    out["t"] = f.temp_c
    out["t_minus_t2"] = f.temp_c - (f.temp2_c - SCD30_OFFSET)
    out["dco2"] = f.co2_ppm.diff()
    out["dt"] = f.temp_c.diff()
    # логарифм, чтобы "разброс ровно ноль" (залипание) был заметно далеко от нормы
    out["co2_std15"] = np.log10(f.co2_ppm.rolling(15, min_periods=5).std() + 0.01)
    out["t_std15"] = np.log10(f.temp_c.rolling(15, min_periods=5).std() + 1e-4)
    out["dco2_15"] = f.co2_ppm.diff(15)
    out["pir15"] = f.pir.rolling(15, min_periods=1).mean()
    h = x.index.hour + x.index.minute / 60
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    out["missing"] = miss.astype(int)
    return out.bfill()


# ----------------------------------------------------------------------------- детекторы
def detect_rules(x: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=x.index)
    miss = x["co2_ppm"].isna()
    r["data_loss"] = miss & miss.shift(1, fill_value=False)                        # нет данных 2 мин подряд
    r["range"] = (f.co2 < 350) | (f.co2 > 5000) | (f.t < 5) | (f.t > 35)
    r["rate"] = (f.dco2.abs() > 250) | (f.dt.abs() > 1.0)
    flat_c = x.co2_ppm.rolling(15).std() == 0
    flat_t = x.temp_c.rolling(15).std() == 0
    r["flatline"] = (flat_c | flat_t) & ~miss
    r["cross_sensor"] = (f.t_minus_t2.abs() > 0.8).rolling(10).sum().eq(10) & ~miss   # SHT31 и SCD30 расходятся 10 мин
    r["co2_no_people"] = (f.dco2_15 > 150) & (f.pir15 == 0) & ~miss                 # CO2 растёт, а людей нет
    return r


class RobustZ:
    """z-score: изменение за минуту и расхождение двух датчиков температуры относительно train.
    Медиана и MAD устойчивы к редким выбросам."""

    def fit(self, f: pd.DataFrame):
        cols = ["dco2", "dt", "t_minus_t2"]
        self.cols = cols
        self.med = f[cols].median()
        self.mad = (f[cols] - self.med).abs().median() * 1.4826 + 1e-9
        return self

    def score(self, f: pd.DataFrame) -> pd.Series:
        z = ((f[self.cols] - self.med) / self.mad).abs()
        # расхождение датчиков сглаживаем 10 мин, иначе шум даёт ложные тревоги
        z["t_minus_t2"] = z["t_minus_t2"].rolling(10, min_periods=1).median()
        return z.max(axis=1)


IF_COLS = ["co2", "t", "t_minus_t2", "dco2", "dt", "co2_std15", "t_std15", "dco2_15", "pir15", "hour_sin", "hour_cos"]


def fit_iforest(f: pd.DataFrame) -> IsolationForest:
    return IsolationForest(n_estimators=300, max_samples=4096, random_state=SEED, n_jobs=-1).fit(f[IF_COLS])


def iforest_score(m: IsolationForest, f: pd.DataFrame) -> pd.Series:
    return pd.Series(-m.score_samples(f[IF_COLS]), index=f.index)


AE_WIN = 30
AE_COLS = ["co2", "t", "t_minus_t2", "pir15"]


class AE(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 12))
        self.dec = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, n))

    def forward(self, x):
        return self.dec(self.enc(x))


def _windows(f: pd.DataFrame, mu, sd) -> np.ndarray:
    a = ((f[AE_COLS] - mu) / sd).to_numpy(np.float32)
    w = np.lib.stride_tricks.sliding_window_view(a, (AE_WIN, a.shape[1]))[:, 0]
    # вычитаем последнее значение окна по CO2 и T: учим форму, а не уровень
    w = w.copy()
    w[:, :, :2] -= w[:, -1:, :2]
    return w.reshape(len(w), -1)


class AEDetector:
    def fit(self, f: pd.DataFrame, epochs: int = 15):
        torch.manual_seed(SEED)
        self.mu, self.sd = f[AE_COLS].mean(), f[AE_COLS].std() + 1e-6
        X = torch.tensor(_windows(f, self.mu, self.sd))
        self.net = AE(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(SEED)
        for _ in range(epochs):
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), 512):
                b = X[perm[i:i + 512]]
                opt.zero_grad()
                loss = ((self.net(b) - b) ** 2).mean()
                loss.backward()
                opt.step()
        return self

    def score(self, f: pd.DataFrame) -> pd.Series:
        X = torch.tensor(_windows(f, self.mu, self.sd))
        with torch.no_grad():
            err = ((self.net(X) - X) ** 2).mean(1).numpy()
        s = pd.Series(np.nan, index=f.index)
        s.iloc[AE_WIN - 1:] = err
        return s.bfill()


# ----------------------------------------------------------------------------- оценка
def evaluate(alarm: pd.Series, lab: pd.DataFrame, ev: pd.DataFrame, slack_min: int = 5,
             after_min: int = 30) -> tuple[pd.DataFrame, dict]:
    """По каждому типу: recall по точкам, доля найденных событий, задержка, F1 "тип против нормы".
    Ложные тревоги - срабатывания на нормальных минутах вне окна [начало - slack_min, конец + after_min]
    любой неисправности (скользящие окна признаков ещё помнят неисправность после её конца)."""
    alarm = alarm.fillna(False).astype(bool)
    fault = lab.type != "normal"
    near = fault.copy()
    for e in ev.itertuples():
        near[e.start - pd.Timedelta(minutes=slack_min): e.end + pd.Timedelta(minutes=after_min)] = True
    fp = int((alarm & ~near).sum())
    days = (lab.index[-1] - lab.index[0]).total_seconds() / 86400
    rows = []
    for t in TYPES:
        m = lab.type == t
        tp = int((alarm & m).sum())
        rec = tp / max(int(m.sum()), 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        delays, found = [], 0
        for e in ev[ev.type == t].itertuples():
            w = alarm[e.start: e.end + pd.Timedelta(minutes=slack_min)]
            if w.any():
                found += 1
                delays.append((w.idxmax() - e.start).total_seconds() / 60)
        rows.append({"type": t, "events": int((ev.type == t).sum()), "events_found": found,
                     "point_recall": rec, "precision": prec, "F1": f1,
                     "delay_min_median": float(np.median(delays)) if delays else np.nan})
    tp_all = int((alarm & fault).sum())
    overall = {"precision": tp_all / max(tp_all + fp, 1), "recall": tp_all / max(int(fault.sum()), 1),
               "false_alarm_minutes_per_day": fp / days}
    overall["F1"] = 2 * overall["precision"] * overall["recall"] / max(overall["precision"] + overall["recall"], 1e-9)
    return pd.DataFrame(rows).set_index("type"), overall


def repeat_injections(clean_test: pd.DataFrame, detectors: dict, seeds=range(100, 120)) -> tuple[pd.DataFrame, ...]:
    """Те же обученные детекторы, но 20 разных раскладок неисправностей: одна раскладка - это всего 4-15 событий
    каждого типа, и по ней легко ошибиться. Возвращает метрики по типам, общие и по каждому событию
    (found - было ли срабатывание, cover - доля испорченных минут, на которых метод сработал)."""
    per, tot, hits = [], [], []
    for seed in seeds:
        x, lab, ev = inject(clean_test, seed)
        f = features(x)
        for name, det in detectors.items():
            alarm = det(x, f).fillna(False).astype(bool)
            tab, overall = evaluate(alarm, lab, ev)
            for e in ev.itertuples():
                w = alarm[e.start: e.end]
                hits.append({"method": name, "seed": seed, "type": e.type, "channel": e.channel,
                             "found": bool(w.any()), "cover": w.mean()})
            per.append(tab.reset_index().assign(method=name, seed=seed))
            tot.append({"method": name, "seed": seed, **overall})
    return pd.concat(per, ignore_index=True), pd.DataFrame(tot), pd.DataFrame(hits)


# ----------------------------------------------------------------------------- логика оповещений
SEVERITY = {"data_loss": "warning", "range": "critical", "flatline": "warning", "cross_sensor": "warning",
            "rate": "info", "co2_no_people": "warning", "ml": "warning"}


def alerts(rules: pd.DataFrame, ml_flag: pd.Series, *, hold: dict | None = None, clear_min: int = 15,
           cooldown_min: int = 60) -> pd.DataFrame:
    """Из сырых срабатываний делает оповещения.

    * подтверждение: условие должно держаться hold[причина] минут подряд (одиночный шум не будит дежурного);
    * всплески (rate) - только запись в журнал, оповещение если их >= 3 за час;
    * потеря данных: warning через 5 мин, critical через 30 мин;
    * одно открытое оповещение на причину, закрытие после clear_min минут нормы;
    * повтор той же причины не раньше чем через cooldown_min после закрытия.
    """
    hold = hold or {"data_loss": 5, "range": 2, "flatline": 1, "cross_sensor": 20, "co2_no_people": 5, "ml": 10}
    src = rules.copy()
    src["ml"] = ml_flag.fillna(False)
    src["rate_burst"] = rules["rate"].rolling(60, min_periods=1).sum() >= 3
    hold["rate_burst"] = 1
    out = []
    for cause in list(hold):
        s = src[cause].fillna(False).astype(bool).to_numpy()
        idx = src.index
        run, open_at, normal_run, last_close = 0, None, 0, None
        for i, v in enumerate(s):
            run = run + 1 if v else 0
            normal_run = 0 if v else normal_run + 1
            if open_at is None and run >= hold[cause]:
                if last_close is None or (idx[i] - last_close) >= pd.Timedelta(minutes=cooldown_min):
                    open_at = idx[i]
                    sev = SEVERITY.get(cause, "info")
            if open_at is not None and cause == "data_loss" and run >= 30:
                sev = "critical"
            if open_at is not None and normal_run >= clear_min:
                out.append({"cause": cause, "severity": sev, "opened": open_at, "closed": idx[i]})
                open_at, last_close = None, idx[i]
        if open_at is not None:
            out.append({"cause": cause, "severity": sev, "opened": open_at, "closed": idx[-1]})
    return pd.DataFrame(out, columns=["cause", "severity", "opened", "closed"]).sort_values("opened").reset_index(drop=True)


def evaluate_alerts(al: pd.DataFrame, ev: pd.DataFrame, after_min: int = 30) -> tuple[pd.DataFrame, dict]:
    """Какие события получили оповещение и сколько оповещений ложные (не пересекаются ни с одной неисправностью)."""
    rows = []
    hit = np.zeros(len(al), bool)
    for e in ev.itertuples():
        lo, hi = e.start, e.end + pd.Timedelta(minutes=after_min)
        m = (al.opened <= hi) & (al.closed >= lo)
        hit |= m.to_numpy()
        first = al[m].opened.min() if m.any() else pd.NaT
        rows.append({"type": e.type, "channel": e.channel, "start": e.start, "minutes": e.minutes,
                     "alerted": bool(m.any()), "delay_min": (first - e.start).total_seconds() / 60 if m.any() else np.nan,
                     "causes": ", ".join(sorted(set(al[m].cause)))})
    per_event = pd.DataFrame(rows, columns=["type", "channel", "start", "minutes", "alerted", "delay_min", "causes"])
    summary = {"alerts_total": len(al), "false_alerts": int((~hit).sum()),
               "events_alerted": int(per_event.alerted.sum()), "events_total": len(per_event)}
    return per_event, summary
