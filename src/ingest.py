"""Сервис приёма: подписка на телеметрию всех узлов и запись в базу временных рядов.

В качестве хранилища взят SQLite: таблица с индексом (node, ts) и уникальностью (node, seq),
так дубли QoS 1 отбрасываются сами. Для учебного стенда этого хватает; для здания
целиком стоило бы взять InfluxDB или TimescaleDB (см. отчёт).

Запуск:  python src/ingest.py --db data/tsdb.sqlite --duration 120
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import threading
import time
from pathlib import Path

from mqtt_common import HOST, PORT, ROOT, make_client

SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry (
    ts TEXT NOT NULL, room TEXT NOT NULL, node TEXT NOT NULL, seq INTEGER NOT NULL,
    temp_c REAL, temp2_c REAL, rh_pct REAL, co2_ppm INTEGER, pir INTEGER, rssi_dbm INTEGER,
    edge_co2_alarm INTEGER, sent_at REAL, received_at REAL,
    UNIQUE(node, seq)
);
CREATE INDEX IF NOT EXISTS ix_tel_node_ts ON telemetry(node, ts);
CREATE TABLE IF NOT EXISTS node_status (
    received_at REAL, room TEXT, node TEXT, state TEXT, payload TEXT
);
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "tsdb.sqlite"))
    ap.add_argument("--duration", type=float, default=0, help="секунд работы, 0 - бесконечно")
    a = ap.parse_args()
    Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(a.db, check_same_thread=False)
    db.executescript(SCHEMA)
    lock = threading.Lock()
    stats = {"messages": 0, "inserted": 0, "duplicates": 0, "bad": 0, "status": 0}

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            print("ingest: connect refused", reason_code, flush=True)
            return
        c.subscribe([("building/+/+/telemetry", 1), ("building/+/+/status", 1)])

    def on_message(c, userdata, msg):
        now = time.time()
        _, room, node, kind = msg.topic.split("/")
        try:
            d = json.loads(msg.payload)
        except json.JSONDecodeError:
            stats["bad"] += 1
            return
        with lock:
            if kind == "status":
                stats["status"] += 1
                db.execute("INSERT INTO node_status VALUES (?,?,?,?,?)",
                           (now, room, node, d.get("state"), msg.payload.decode()))
                return
            stats["messages"] += 1
            # имя узла берём из топика (его гарантирует ACL), а не из тела сообщения
            cur = db.execute(
                "INSERT OR IGNORE INTO telemetry VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (d["ts"], room, node, int(d["seq"]), d.get("temp_c"), d.get("temp2_c"), d.get("rh_pct"),
                 d.get("co2_ppm"), d.get("pir"), d.get("rssi_dbm"), int(bool(d.get("edge_co2_alarm"))),
                 d.get("sent_at"), now))
            if cur.rowcount:
                stats["inserted"] += 1
            else:
                stats["duplicates"] += 1

    c = make_client("ingest")
    c.on_connect, c.on_message = on_connect, on_message
    c.connect_async(HOST, PORT, keepalive=10)
    c.loop_start()
    t_end = time.time() + a.duration if a.duration else float("inf")
    try:
        while time.time() < t_end:
            time.sleep(1.0)
            with lock:
                db.commit()
    except KeyboardInterrupt:
        pass
    c.loop_stop()
    with lock:
        db.commit()
    db.close()
    print(json.dumps({"ingest": stats}), flush=True)


if __name__ == "__main__":
    main()
