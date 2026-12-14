"""Демонстрация конвейера в реальном времени: брокер + сервис приёма + 2 виртуальных узла.

Сценарий (около 2 минут):
  0 с    старт брокера, сервиса приёма, узлов A101 и B204 (1 мин модели = 1 с);
  30 с   брокер "падает" (процесс убит) - узлы копят данные в буфере;
  50 с   брокер поднимается снова - узлы досылают накопленное;
  ~95 с  узлы заканчивают, считаем, что дошло до базы.

Результат: data/tsdb_demo.sqlite и results/pipeline_demo.json
Запуск:  python src/run_pipeline_demo.py
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DB = ROOT / "data" / "tsdb_demo.sqlite"
LOGS = ROOT / "results" / "logs"
MINUTES = 90
SPEED = 60.0
OUTAGE = (30.0, 50.0)


def spawn(name: str, *args: str) -> subprocess.Popen:
    LOGS.mkdir(parents=True, exist_ok=True)
    f = open(LOGS / f"{name}.log", "w", encoding="utf-8")
    return subprocess.Popen([PY, "-u", str(ROOT / "src" / args[0]), *args[1:]], stdout=f, stderr=subprocess.STDOUT,
                            cwd=ROOT, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})


def main():
    if DB.exists():
        DB.unlink()
    t0 = time.time()
    broker = spawn("broker_1", "broker.py")
    time.sleep(2.5)
    ingest = spawn("ingest", "ingest.py", "--db", str(DB), "--duration", str(MINUTES / SPEED * 60 + 40))
    time.sleep(1.5)
    nodes = [spawn(f"node_{r}", "node_sim.py", "--room", r, "--speed", str(SPEED), "--minutes", str(MINUTES),
                   "--seed", str(s)) for r, s in (("A101", 7), ("B204", 8))]
    t_nodes = time.time()

    time.sleep(OUTAGE[0] - (time.time() - t_nodes))
    broker.kill()
    broker.wait()
    t_down = time.time()
    print(f"[{t_down - t0:5.1f} s] broker killed", flush=True)
    time.sleep(OUTAGE[1] - (time.time() - t_nodes))
    broker = spawn("broker_2", "broker.py")
    t_up = time.time()
    print(f"[{t_up - t0:5.1f} s] broker restarted", flush=True)

    for n in nodes:
        n.wait()
    ingest.wait()
    broker.kill()
    broker.wait()

    db = sqlite3.connect(DB)
    res = {"minutes_simulated": MINUTES, "speed": SPEED,
           "outage_real_s": round(t_up - t_down, 1), "nodes": {}}
    for node, cnt, smin, smax in db.execute("SELECT node, COUNT(*), MIN(seq), MAX(seq) FROM telemetry GROUP BY node"):
        lat = np.array([r[0] for r in db.execute(
            "SELECT received_at - sent_at FROM telemetry WHERE node=?", (node,))])
        seqs = {r[0] for r in db.execute("SELECT seq FROM telemetry WHERE node=?", (node,))}
        missing = sorted(set(range(1, MINUTES + 1)) - seqs)
        res["nodes"][node] = {
            "rows_in_db": cnt, "expected": MINUTES, "missing_seq": missing,
            "latency_ms_p50_live": round(float(np.percentile(lat[lat < 1.0], 50) * 1000), 1) if (lat < 1.0).any() else None,
            "latency_ms_p95_live": round(float(np.percentile(lat[lat < 1.0], 95) * 1000), 1) if (lat < 1.0).any() else None,
            "delivered_from_buffer": int((lat >= 1.0).sum()),
        }
    res["status_events"] = [dict(zip(("node", "state"), r)) for r in
                            db.execute("SELECT node, state FROM node_status ORDER BY received_at")]
    for name in ["node_A101", "node_B204", "ingest"]:
        last = (LOGS / f"{name}.log").read_text(encoding="utf-8").strip().splitlines()
        res[f"{name}_report"] = json.loads(last[-1]) if last and last[-1].startswith("{") else last[-3:]
    db.close()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "pipeline_demo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
