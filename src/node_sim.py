"""Виртуальный узел ESP32: моделирует помещение и датчики и публикует показания по MQTT.

Что делает узел (как делала бы прошивка):
  * раз в "минуту" читает датчики; CO2 читается 3 раза, отправляется медиана (edge-фильтр);
  * локальная тревога CO2 > 1500 ppm (на реальном узле - светодиод), флаг уходит в сообщении;
  * QoS 1, сообщение с порядковым номером seq - на сервере видно потери и дубли;
  * Last Will: при пропаже узла брокер сам публикует status=offline;
  * store-and-forward: пока связи нет, показания копятся в кольцевом буфере и
    отправляются после переподключения.

Время ускорено: --speed 60 значит 1 минута модели за 1 секунду.

Запуск:  python src/node_sim.py --room A101 --speed 60 --minutes 120
"""
from __future__ import annotations

import argparse
import collections
import json
import time

import numpy as np
import pandas as pd

from mqtt_common import HOST, PORT, make_client, topic
from room_sim import ROOMS, LegacyBMS, RoomState, SensorNode, make_occupancy, make_weather, step

FW = "1.0.3-sim"


def run(room: str, speed: float, minutes: int, start: str, seed: int, buffer_max: int = 2000):
    p = ROOMS[room]
    node_id = f"esp32-{room.lower()}-01"
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=minutes, freq="min")
    weather = make_weather(index, rng)
    occ = make_occupancy(index, p, rng)
    bms = LegacyBMS(rng)
    sensor = SensorNode(node_id=node_id, rng=rng)
    s = RoomState(Ta=20.5, Tm=20.0, C=480.0, w=weather.w_out.iloc[0] + 1.0)

    t_tel, t_status = topic(room, node_id, "telemetry"), topic(room, node_id, "status")
    client = make_client(node_id)
    client.will_set(t_status, json.dumps({"node": node_id, "state": "offline"}), qos=1, retain=True)
    buffer: collections.deque[str] = collections.deque(maxlen=buffer_max)
    stats = {"published": 0, "buffered_max": 0, "dropped_from_buffer": 0, "reconnects": 0}
    connected_since = {"t": None}

    def ready() -> bool:
        # после переподключения ждём 2 с: брокер без persistence теряет подписки,
        # и серверу приёма нужно время переподписаться, иначе досланный буфер уйдёт в никуда
        return client.is_connected() and connected_since["t"] is not None and time.time() - connected_since["t"] > 2.0

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            print(f"[{node_id}] connect refused: {reason_code}", flush=True)
            return
        stats["reconnects"] += 1
        connected_since["t"] = time.time()
        c.publish(t_status, json.dumps({"node": node_id, "state": "online", "fw": FW}), qos=1, retain=True)
        c.subscribe(topic(room, node_id, "cmd"), qos=1)

    def on_disconnect(c, userdata, flags, reason_code, properties):
        connected_since["t"] = None

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.connect_async(HOST, PORT, keepalive=10)
    client.loop_start()

    dt_real = 60.0 / speed
    t_next = time.perf_counter()
    for i, ts in enumerate(index):
        u_heat, u_vent, window = bms(ts, s, occ[i])
        s = step(p, s, 60.0, T_out=weather.T_out.iloc[i], w_out=weather.w_out.iloc[i], n_people=occ[i],
                 u_vent=u_vent, u_heat=u_heat, window=window, solar=weather.solar_frac.iloc[i] * p.solar_peak)
        m = sensor.measure(ts, s, occ[i], 0.0)
        m["ts"] = ts.isoformat()
        m["sent_at"] = time.time()
        m["fw"] = FW
        m["edge_co2_alarm"] = m["co2_ppm"] > 1500
        payload = json.dumps(m)

        if ready():
            while buffer:                      # сначала досылаем накопленное
                client.publish(t_tel, buffer.popleft(), qos=1)
                stats["published"] += 1
            client.publish(t_tel, payload, qos=1)
            stats["published"] += 1
        else:
            if len(buffer) == buffer.maxlen:
                stats["dropped_from_buffer"] += 1
            buffer.append(payload)
            stats["buffered_max"] = max(stats["buffered_max"], len(buffer))

        t_next += dt_real
        time.sleep(max(0.0, t_next - time.perf_counter()))

    # дождаться отправки остатка буфера
    deadline = time.time() + 15
    while buffer and time.time() < deadline:
        if ready():
            while buffer:
                client.publish(t_tel, buffer.popleft(), qos=1)
                stats["published"] += 1
        time.sleep(0.2)
    time.sleep(1.0)
    client.publish(t_status, json.dumps({"node": node_id, "state": "offline", "reason": "shutdown"}),
                   qos=1, retain=True).wait_for_publish(3)
    client.disconnect()
    client.loop_stop()
    stats["seq_last"] = sensor.seq
    print(json.dumps({"node": node_id, **stats}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default="A101", choices=list(ROOMS))
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--minutes", type=int, default=120)
    ap.add_argument("--start", default="2026-03-09 08:00")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    run(a.room, a.speed, a.minutes, a.start, a.seed)


if __name__ == "__main__":
    main()
