"""Интерфейс и аналитика на живом потоке.

Что делает:
  * при старте берёт историю из базы (только чтение), дальше слушает MQTT под пользователем dashboard
    (TLS, свой сертификат, по ACL может только читать telemetry и status);
  * раз в секунду: каузальная очистка -> 5-минутные средние -> признаки -> прогноз XGBoost для A101
    на 15/30/60 мин -> правила неисправностей и проверка "нет данных";
  * когда приходит факт, сверяет с ним старый прогноз и считает живую ошибку (и то же для persistence);
  * отдаёт страницу http://127.0.0.1:8050 и состояние в JSON (/api/state).

Датчик движения в интерфейс не выводится (приватность). Модели обучены на A101, для B204 - только показания.
Дрейф CO2 здесь не поправляется: для этого нужна неделя ночных данных.

Запуск:  python src/dashboard.py --db data/tsdb_live.sqlite --speed 60
"""
from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from faults import detect_rules, features
from mqtt_common import HOST as MQTT_HOST, PORT as MQTT_PORT, ROOT, make_client
from prep import HORIZONS, clean, make_features, resample_5min
from room_sim import make_weather

COLS = ["temp_c", "temp2_c", "rh_pct", "co2_ppm", "pir"]
MODEL_NODE = "esp32-a101-01"
NO_DATA_MIN = 5            # минут модели без данных до оповещения
RULE_TEXT = {"range": "значение вне диапазона", "rate": "резкий скачок", "flatline": "значение не меняется 15 мин",
             "cross_sensor": "термометры расходятся", "co2_no_people": "CO2 растёт, людей нет"}


class Live:
    def __init__(self, db: str, speed: float, start: str, minutes: int, seed: int):
        self.lock = threading.Lock()
        self.speed = speed
        self.rows: dict[str, dict[pd.Timestamp, list]] = {}
        self.status: dict[str, dict] = {}
        self.last_rx: dict[str, float] = {}
        self.pending: dict[tuple, tuple] = {}          # (величина, горизонт, время цели) -> (прогноз, persistence)
        self.scores: dict[tuple, list] = {}
        self.log: list[dict] = []
        self.open: set = set()
        self.last_step = None
        self.forecast: dict = {}
        self.models = {v: pickle.load(open(ROOT / "models" / f"xgb_{v}.pkl", "rb")) for v in ("T", "CO2")}
        # погодного сервиса на стенде нет: уличная температура берётся из того же генератора, что и у узла
        idx = pd.date_range(start, periods=minutes, freq="min")
        self.t_out = make_weather(idx, np.random.default_rng(seed)).T_out.resample("5min").mean()
        self._backfill(db)

    def _backfill(self, db: str):
        if not Path(db).exists():
            return
        con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
        try:
            q = f"SELECT ts, node, {', '.join(COLS)} FROM telemetry ORDER BY ts"
            for ts, node, *vals in con.execute(q):
                self.rows.setdefault(node, {})[pd.Timestamp(ts)] = vals
        except sqlite3.OperationalError:
            pass
        con.close()

    # ---------------------------------------------------------------- MQTT
    def on_message(self, c, userdata, msg):
        _, room, node, kind = msg.topic.split("/")
        try:
            d = json.loads(msg.payload)
        except json.JSONDecodeError:
            return
        with self.lock:
            if kind == "status":
                new = "offline" if d.get("state") == "offline" else "online"
                how = "штатно" if d.get("reason") == "shutdown" else "Last Will" if new == "offline" else ""
                if self.status.get(node, {}).get("state") != new:
                    self.note(node, f"узел {new}" + (f" ({how})" if how else ""), "warning" if how == "Last Will" else "info")
                self.status[node] = {"state": new, "how": how, "at": time.time()}
                return
            self.rows.setdefault(node, {})[pd.Timestamp(d["ts"])] = [d.get(k) for k in COLS]
            self.last_rx[node] = time.time()

    def note(self, node: str, text: str, level: str):
        ts = max(self.rows[node]) if self.rows.get(node) else None
        self.log.append({"node": node, "text": text, "level": level, "ts": f"{ts:%H:%M}" if ts is not None else "-",
                         "wall": time.time()})

    # ---------------------------------------------------------------- аналитика
    def frame(self, node: str) -> pd.DataFrame:
        r = self.rows[node]
        df = pd.DataFrame.from_dict(r, orient="index", columns=COLS).astype(float).sort_index()
        return df.asfreq("min").iloc[-600:]

    def switch(self, node: str, key: str, active: bool, text: str, level: str):
        """Оповещение пишется один раз при появлении и один раз при снятии."""
        k = (node, key)
        if active and k not in self.open:
            self.open.add(k)
            self.note(node, text, level)
        elif not active and k in self.open:
            self.open.discard(k)
            self.note(node, f"снято: {text}", "info")

    def tick(self):
        with self.lock:
            for node in list(self.rows):
                silent = (time.time() - self.last_rx.get(node, time.time())) * self.speed / 60
                self.switch(node, "no_data", silent > NO_DATA_MIN, "нет данных больше 5 мин", "warning")
                df = self.frame(node)
                if len(df) < 20:
                    continue
                last = detect_rules(df, features(df)).iloc[-1]
                for rule, text in RULE_TEXT.items():
                    self.switch(node, rule, bool(last[rule]), text, "warning")
            if MODEL_NODE in self.rows:
                self.predict(self.frame(MODEL_NODE))

    def predict(self, df: pd.DataFrame):
        cl, _ = clean(df.assign(lost=False), causal=True)
        for c in COLS:
            cl[c] = cl[c].ffill(limit=15)
        d5 = resample_5min(cl)
        d5 = d5[d5.index + pd.Timedelta("5min") <= df.index[-1] + pd.Timedelta("1min")]    # только закрытые 5-минутки
        if d5.empty or d5.index[-1] == self.last_step:
            return
        self.last_step = t = d5.index[-1]
        now = {"T": d5.temp_c.iloc[-1], "CO2": d5.co2_ppm.iloc[-1]}
        for key in [k for k in self.pending if k[2] <= t]:            # факт пришёл - проверяем старый прогноз
            p, pers = self.pending.pop(key)
            src = d5.temp_c if key[0] == "T" else d5.co2_ppm
            if key[2] in src.index and not np.isnan(src[key[2]]):
                self.scores.setdefault(key[:2], []).append((abs(p - src[key[2]]), abs(pers - src[key[2]])))
        f = make_features(d5, self.t_out).iloc[[-1]]
        out = {}
        for v, m in self.models.items():
            x = f[m["features"]]
            if x.isna().any(axis=None):
                return
            pr = m["model"].predict(x.to_numpy())[0] + now[v]
            for (h, steps), val in zip(HORIZONS.items(), pr):
                target = t + pd.Timedelta(minutes=5 * steps)
                out[f"{v}_{h}"] = round(float(val), 2)
                self.pending[(v, h, target)] = (float(val), float(now[v]))
        self.forecast = {"made_at": f"{t:%H:%M}", "t": t, **out}

    # ---------------------------------------------------------------- состояние для страницы
    def state(self) -> dict:
        with self.lock:
            nodes = {}
            for node in sorted(self.rows):
                df = self.frame(node).iloc[-180:]
                last = df.dropna(subset=["co2_ppm"]).iloc[-1]
                nodes[node] = {
                    "ts": [f"{t:%H:%M}" for t in df.index], "co2": [None if np.isnan(v) else v for v in df.co2_ppm],
                    "temp": [None if np.isnan(v) else v for v in df.temp_c],
                    "now": {"time": f"{df.index[-1]:%H:%M}", "temp": last.temp_c, "rh": last.rh_pct, "co2": last.co2_ppm},
                    "status": self.status.get(node, {}).get("state", "?"), "how": self.status.get(node, {}).get("how", ""),
                    "rows": len(self.rows[node])}
            live = {f"{v}_{h}": {"n": len(s), "mae": round(float(np.mean([a for a, _ in s])), 3),
                                 "mae_persistence": round(float(np.mean([b for _, b in s])), 3)}
                    for (v, h), s in sorted(self.scores.items())}
            fc = {k: v for k, v in self.forecast.items() if k != "t"}
            if self.forecast:
                off = len(nodes[MODEL_NODE]["ts"]) - 1
                fc["lag_min"] = int((self.frame(MODEL_NODE).index[-1] - self.forecast["t"]).total_seconds() // 60)
                fc["pos"] = off
            return {"nodes": nodes, "forecast": fc, "live_error": live, "log": self.log[-14:][::-1],
                    "model_node": MODEL_NODE}


PAGE = (Path(__file__).resolve().parents[1] / "viz" / "dashboard.html")


def make_handler(live: Live):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/state":
                body, kind = json.dumps(live.state(), ensure_ascii=False).encode(), "application/json"
            elif self.path.split("?")[0] == "/":
                body, kind = PAGE.read_bytes(), "text/html"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "tsdb_live.sqlite"))
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--start", default="2026-03-09 08:00")
    ap.add_argument("--minutes", type=int, default=240)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=8050)
    a = ap.parse_args()
    live = Live(a.db, a.speed, a.start, a.minutes, a.seed)
    c = make_client("dashboard")
    c.on_message = live.on_message
    c.on_connect = lambda c, u, f, rc, p: c.subscribe([("building/+/+/telemetry", 1), ("building/+/+/status", 1)])
    c.connect_async(MQTT_HOST, MQTT_PORT, keepalive=10)
    c.loop_start()
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(live)).serve_forever,
                     daemon=True).start()
    print(f"http://127.0.0.1:{a.port}", flush=True)
    try:
        while True:
            t0 = time.time()
            live.tick()
            time.sleep(max(0.05, 1.0 - (time.time() - t0)))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
