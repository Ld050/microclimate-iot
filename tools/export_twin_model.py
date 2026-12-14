"""Выгружает XGBoost (CO2, +30 мин) из этапа 3 в JS для цифрового двойника в браузере.

Пишет viz/model_co2_h30.js: деревья в компактном виде + 20 контрольных строк с прогнозом Python,
по которым страница сама проверяет, что считает так же.
Запуск:  python tools/export_twin_model.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forecast import datasets, load  # noqa: E402

H = 1  # 30 минут


def compact(tree: dict) -> dict:
    nodes = {}

    def walk(n):
        nodes[n["nodeid"]] = n
        for c in n.get("children", []):
            walk(c)

    walk(tree)
    size = max(nodes) + 1
    f, t, y, no, m = [-1] * size, [0.0] * size, [0] * size, [0] * size, [0] * size
    for i, n in nodes.items():
        if "leaf" in n:
            t[i] = n["leaf"]
        else:
            f[i] = int(n["split"][1:])
            t[i] = n["split_condition"]
            y[i], no[i], m[i] = n["yes"], n["no"], n["missing"]
    return {"f": f, "t": t, "y": y, "n": no, "m": m}


def predict_compact(model, x):
    s = model["base"]
    x32 = np.float32(x)
    for tr in model["trees"]:
        i = 0
        while tr["f"][i] >= 0:
            v = x32[tr["f"][i]]
            if np.isnan(v):
                i = tr["m"][i]
            else:
                i = tr["y"][i] if v < np.float32(tr["t"][i]) else tr["n"][i]
        s += tr["t"][i]
    return s


def main():
    pk = pickle.load(open(ROOT / "models" / "xgb_CO2.pkl", "rb"))
    booster = pk["model"].models[H].get_booster()
    base = float(json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))
    trees = [compact(json.loads(s)) for s in booster.get_dump(dump_format="json")]
    model = {"features": pk["features"], "base": base, "trees": trees, "horizon_min": 30,
             "note": "XGBoost из этапа 3, прогноз изменения CO2 за 30 мин; признаки как в src/prep.py"}

    d, fcols, _ = load()
    part, X, Y, _ = datasets(d, fcols, "CO2")["test"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), 20, replace=False)
    ref = pk["model"].models[H].predict(X[idx])
    mine = np.array([predict_compact(model, X[i]) for i in idx])
    print("сверка экспорта в Python: max |разница| =", float(np.abs(ref - mine).max()))
    model["selftest"] = {"X": X[idx].astype(float).tolist(), "y": ref.astype(float).tolist()}

    # контроль признаков: 26 пятиминуток подряд -> признаки последней, как в prep.make_features
    pos = d.index.get_loc(part.index[100])
    win = d.iloc[pos - 25: pos + 1]
    model["feattest"] = {"t0": win.index[-1].strftime("%Y-%m-%dT%H:%M:00Z"),
                         "buckets": win[["T", "CO2", "RH", "pir", "T_out"]].astype(float).values.tolist(),
                         "expected": win.iloc[-1][fcols].astype(float).tolist()}

    out = ROOT / "viz" / "model_co2_h30.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("window.CO2_MODEL = " + json.dumps(model, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"{len(trees)} деревьев -> {out} ({out.stat().st_size / 1024:.0f} КБ)")


if __name__ == "__main__":
    main()
