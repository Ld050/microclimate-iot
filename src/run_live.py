"""Живой стенд целиком: брокер + приём в базу + 2 узла + дашборд с прогнозом (http://127.0.0.1:8050).

На 100-й секунде узел B204 "ломается" (процесс убит, без прощального сообщения): брокер должен сам
разослать Last Will, а дашборд - поднять "нет данных".

Запуск для показа:  python src/run_live.py            (Ctrl+C - остановка)
Проверка без показа: python src/run_live.py --auto     (сам завершится и запишет results/live_demo.json)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
import webbrowser

from run_pipeline_demo import LOGS, ROOT, spawn

DB = ROOT / "data" / "tsdb_live.sqlite"
URL = "http://127.0.0.1:8050"
START = "2026-03-09 08:00"


def state() -> dict | None:
    try:
        return json.load(urllib.request.urlopen(URL + "/api/state", timeout=2))
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=240, help="сколько минут модели (1 мин = 1 с)")
    ap.add_argument("--kill-at", type=float, default=100.0, help="секунда отказа узла B204, 0 - не ломать")
    ap.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    for f in ROOT.glob("data/tsdb_live.sqlite*"):
        f.unlink()
    procs: dict[str, subprocess.Popen] = {}
    res: dict = {"minutes": a.minutes}
    try:
        procs["broker"] = spawn("live_broker", "broker.py")
        time.sleep(2.5)
        procs["ingest"] = spawn("live_ingest", "ingest.py", "--db", str(DB))
        common = ["--start", START, "--minutes", str(a.minutes)]
        procs["dashboard"] = spawn("live_dashboard", "dashboard.py", "--db", str(DB), "--speed", "60", "--seed", "7", *common)
        while state() is None:
            time.sleep(0.5)
        for room, seed in (("A101", 7), ("B204", 8)):
            procs[room] = spawn(f"live_{room}", "node_sim.py", "--room", room, "--speed", "60", "--seed", str(seed), *common)
        t0 = time.time()
        print(f"стенд работает: {URL}", flush=True)
        if not a.auto:
            webbrowser.open(URL)
        killed = None
        while procs["A101"].poll() is None:
            time.sleep(0.2)
            if a.kill_at and killed is None and time.time() - t0 >= a.kill_at:
                procs["B204"].kill()
                killed = time.time()
                print("узел B204 убит", flush=True)
            if killed and ("no_data_s" not in res or "lwt_s" not in res):
                for e in (state() or {}).get("log", []):
                    if e["node"] == "esp32-b204-01" and e["wall"] >= killed:
                        key = "lwt_s" if "Last Will" in e["text"] else "no_data_s" if "нет данных" in e["text"] else None
                        if key and key not in res:
                            res[key] = round(e["wall"] - killed, 2)
                            print(key, res[key], flush=True)
        time.sleep(3)
        s = state()
        res |= {"rows": {k: n["rows"] for k, n in s["nodes"].items()}, "status": {k: n["status"] for k, n in s["nodes"].items()},
                "live_error": s["live_error"], "log": [{k: e[k] for k in ("ts", "node", "text")} for e in s["log"][::-1]]}
        (ROOT / "results" / "live_demo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not a.auto:
            print("узлы закончили, дашборд ещё открыт; Ctrl+C - остановка")
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()


if __name__ == "__main__":
    main()
