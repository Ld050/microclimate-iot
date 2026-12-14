"""Генерация набора данных за 8 недель (вариант "симулятор" из задания).

Для каждого помещения:
  data/raw/telemetry_<room>.csv  - то, что пришло бы от узла по MQTT (с потерями, сбоями, дрейфом)
  data/raw/truth_<room>.csv      - истинное состояние помещения (для проверки методов)
  data/raw/events_<room>.json    - журнал "естественных" сбоев, которые внёс генератор

Запуск:  python src/generate_dataset.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from room_sim import ROOMS, RoomState, SensorNode, sat_abs_humidity, simulate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
START = "2026-01-12"   # понедельник
DAYS = 56
SEEDS = {"A101": 101, "B204": 204}
DRIFT = {"A101": 1.8, "B204": 0.0}   # ppm/сутки


def telemetry_from_truth(room: str, truth: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed + 1000)
    node = SensorNode(node_id=f"esp32-{room.lower()}-01", rng=rng, co2_drift_per_day=DRIFT[room])
    rows = []
    t0 = truth.index[0]
    for ts, r in zip(truth.index, truth.itertuples()):
        # влажность в truth уже относительная, восстановим абсолютную для датчика
        s = RoomState(Ta=r.T_true, Tm=r.T_true, C=r.CO2_true, w=r.RH_true / 100 * sat_abs_humidity(r.T_true))
        rows.append(node.measure(ts, s, r.occupancy, (ts - t0).total_seconds() / 86400))
    tel = pd.DataFrame(rows)
    n = len(tel)
    tel["lost"] = False
    events = {"packet_loss": [], "outages": [], "co2_spikes": [], "co2_zero": [], "sht31_crc": []}

    # 1) Wi-Fi обрывы (точка доступа перезагружается и т.п.)
    for dur in [15, 40, 90, 180, 300]:
        st = int(rng.integers(1440, n - dur - 1))
        events["outages"].append({"start": str(tel.ts[st]), "minutes": dur})
        tel.loc[st:st + dur - 1, "lost"] = True
        # после долгого обрыва узел перезагружается: SCD30 первую минуту отдаёт 0
        if dur >= 90 and st + dur < n:
            tel.loc[st + dur, "co2_ppm"] = 0
            events["co2_zero"].append(str(tel.ts[st + dur]))
    # 2) одиночные потери пакетов ~0.8 %
    lost1 = rng.random(n) < 0.008
    tel.loc[lost1, "lost"] = True
    events["packet_loss"] = int(lost1.sum())
    # 3) всплески CO2: кто-то дышит прямо на датчик (только когда люди есть)
    occ_idx = np.flatnonzero(truth.occupancy.values > 0)
    for i in rng.choice(occ_idx, 25, replace=False):
        tel.loc[i, "co2_ppm"] += int(rng.integers(300, 1200))
        events["co2_spikes"].append(str(tel.ts[i]))
    # 4) ошибка CRC у SHT31: сырой 0 декодируется в -45 °C
    for i in rng.choice(n, 3, replace=False):
        tel.loc[i, "temp_c"] = -45.0
        events["sht31_crc"].append(str(tel.ts[i]))

    tel = tel[~tel["lost"]].drop(columns="lost").reset_index(drop=True)
    return tel, events


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for room, seed in SEEDS.items():
        truth = simulate(room, START, DAYS, seed)
        tel, events = telemetry_from_truth(room, truth, seed)
        truth.round(4).to_csv(OUT / f"truth_{room}.csv")
        tel.to_csv(OUT / f"telemetry_{room}.csv", index=False)
        events["co2_drift_ppm_per_day"] = DRIFT[room]
        events["params"] = ROOMS[room].__dict__
        (OUT / f"events_{room}.json").write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{room}: {len(truth)} минут, получено пакетов {len(tel)} "
              f"({100 * (1 - len(tel) / len(truth)):.2f} % потеряно)")


if __name__ == "__main__":
    main()
