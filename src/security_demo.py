"""Проверка защиты брокера: каждая попытка - отдельный тест с ожидаемым результатом.

Поднимает свой брокер (src/broker.py), прогоняет атаки/проверки и пишет
results/security_demo.json. Запуск:  python src/security_demo.py
"""
from __future__ import annotations

import datetime as dt
import json
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from mqtt_common import HOST, PORT, ROOT, SEC, make_client

RESULTS = []


def record(name: str, expected: str, got: str, ok: bool):
    RESULTS.append({"test": name, "expected": expected, "observed": got, "passed": ok})
    print(f"[{'OK ' if ok else 'BAD'}] {name}: {got}", flush=True)


def try_connect(client: mqtt.Client, timeout: float = 4.0) -> str:
    """Возвращает 'connected' или текст ошибки."""
    result = {}
    ev = threading.Event()

    def on_connect(c, u, f, rc, p):
        result["rc"] = rc
        ev.set()

    client.on_connect = on_connect
    try:
        client.connect(HOST, PORT, keepalive=5)
    except (ssl.SSLError, OSError) as e:
        return f"{type(e).__name__}: {e}"[:160]
    client.loop_start()
    ev.wait(timeout)
    client.loop_stop()
    if "rc" not in result:
        return "no CONNACK (connection dropped by broker)"
    rc = result["rc"]
    try:
        client.disconnect()
    except Exception:
        pass
    return "connected" if not rc.is_failure else f"CONNACK refused: {rc}"


def tls_probe(certfile: str | None = None, keyfile: str | None = None) -> str:
    """Голое TLS-рукопожатие без MQTT. Версия ограничена TLS 1.2: там клиентский
    сертификат проверяется прямо в рукопожатии, и отказ виден сразу."""
    ctx = ssl.create_default_context(cafile=str(SEC / "ca.crt"))
    ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    if certfile:
        ctx.load_cert_chain(certfile, keyfile)
    try:
        with socket.create_connection((HOST, PORT), timeout=3) as raw:
            with ctx.wrap_socket(raw, server_hostname="localhost") as tls:
                return f"handshake ok ({tls.version()})"
    except ssl.SSLError as e:
        return f"handshake failed: {type(e).__name__}"
    except OSError as e:
        return f"handshake failed: {type(e).__name__}"


def self_signed_client(tmp: Path) -> tuple[str, str]:
    """Сертификат, который злоумышленник выпустил себе сам (не нашим CA)."""
    k = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "esp32-a101-01")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
            .serial_number(1).not_valid_before(now).not_valid_after(now + dt.timedelta(days=1))
            .sign(k, hashes.SHA256()))
    (tmp / "evil.key").write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                   serialization.NoEncryption()))
    (tmp / "evil.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(tmp / "evil.crt"), str(tmp / "evil.key")


def main():
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    log = open(ROOT / "results" / "logs" / "broker_security.log", "w", encoding="utf-8")
    broker = subprocess.Popen([sys.executable, "-u", str(ROOT / "src" / "broker.py")], stdout=log,
                              stderr=subprocess.STDOUT, cwd=ROOT)
    time.sleep(2.5)
    try:
        # 1. открытого порта 1883 нет
        s = socket.socket()
        s.settimeout(2)
        r = s.connect_ex((HOST, 1883))
        s.close()
        record("plain MQTT on 1883", "connection refused", "refused" if r else "OPEN", r != 0)

        # 2. MQTT без TLS на защищённый порт
        c = make_client("esp32-a101-01", use_tls=False, client_id="t2")
        got = try_connect(c)
        record("no TLS on 8883", "rejected", got, got != "connected")

        # 3. TLS, правильный пароль, но без клиентского сертификата
        c = make_client("esp32-a101-01", use_cert=False, client_id="t3")
        got = try_connect(c) + "; raw TLS: " + tls_probe()
        record("TLS without client cert (mTLS)", "rejected in TLS handshake", got, not got.startswith("connected"))

        # 4. самоподписанный сертификат злоумышленника
        with tempfile.TemporaryDirectory() as td:
            crt, key = self_signed_client(Path(td))
            c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="t4")
            c.username_pw_set("esp32-a101-01", json.loads((SEC / "secrets.json").read_text())["esp32-a101-01"])
            c.tls_set(ca_certs=str(SEC / "ca.crt"), certfile=crt, keyfile=key, tls_version=ssl.PROTOCOL_TLS_CLIENT)
            got = try_connect(c) + "; raw TLS: " + tls_probe(crt, key)
        record("client cert not signed by our CA", "rejected", got, not got.startswith("connected"))

        # 5. верный сертификат, неверный пароль
        c = make_client("esp32-a101-01", password="guess123", client_id="t5")
        got = try_connect(c)
        record("valid cert, wrong password", "CONNACK not authorized", got, got != "connected")

        # 6. всё верно
        c = make_client("esp32-a101-01", client_id="t6")
        got = try_connect(c) + "; raw TLS: " + tls_probe(str(SEC / "clients" / "esp32-a101-01.crt"),
                                                         str(SEC / "clients" / "esp32-a101-01.key"))
        record("valid cert + password", "connected", got, got.startswith("connected"))

        # 6а. украденный пароль другого узла: сертификат A101, логин и пароль B204
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="t6a")
        c.username_pw_set("esp32-b204-01", json.loads((SEC / "secrets.json").read_text())["esp32-b204-01"])
        c.tls_set(ca_certs=str(SEC / "ca.crt"), certfile=str(SEC / "clients" / "esp32-a101-01.crt"),
                  keyfile=str(SEC / "clients" / "esp32-a101-01.key"), tls_version=ssl.PROTOCOL_TLS_CLIENT)
        got = try_connect(c)
        record("cert of A101 + login of B204", "CONNACK not authorized", got, got != "connected")

        # 6б. то же, но с client_id настоящего B204, который уже подключался (у брокера есть его сессия)
        real = try_connect(make_client("esp32-b204-01"))
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="esp32-b204-01", clean_session=False)
        c.username_pw_set("esp32-b204-01", json.loads((SEC / "secrets.json").read_text())["esp32-b204-01"])
        c.tls_set(ca_certs=str(SEC / "ca.crt"), certfile=str(SEC / "clients" / "esp32-a101-01.crt"),
                  keyfile=str(SEC / "clients" / "esp32-a101-01.key"), tls_version=ssl.PROTOCOL_TLS_CLIENT)
        got = try_connect(c)
        record("same attack reusing B204 session", "CONNACK not authorized", got, real == "connected" and got != "connected")

        # 7. клиент проверяет брокер: подмена брокера с чужим сертификатом
        ctx = ssl.create_default_context(cafile=str(SEC / "ca.crt"))
        try:
            with socket.create_connection((HOST, PORT), timeout=3) as raw:
                with ctx.wrap_socket(raw, server_hostname="evil.example.com"):
                    got = "handshake ok (BAD)"
        except ssl.SSLCertVerificationError as e:
            got = f"SSLCertVerificationError: {e.verify_message}"
        except ssl.SSLError as e:
            got = f"SSLError: {e.reason}"
        record("client checks broker hostname", "verification fails for wrong name", got, "BAD" not in got)

        # 8-10. ACL: подписчик ingest слушает всё, смотрим, что до него доходит
        received: list[str] = []
        ing = make_client("ingest", client_id="t-ingest")
        ing.on_message = lambda c, u, m: received.append(m.topic)
        ing.on_connect = lambda c, u, f, rc, p: c.subscribe([("building/+/+/telemetry", 1)])
        ing.connect(HOST, PORT)
        ing.loop_start()
        time.sleep(1.0)

        node = make_client("esp32-a101-01", client_id="t-node")
        node.connect(HOST, PORT)
        node.loop_start()
        time.sleep(0.8)
        node.publish("building/A101/esp32-a101-01/telemetry", json.dumps({"ts": "x", "seq": 1}), qos=1)
        node.publish("building/B204/esp32-b204-01/telemetry", json.dumps({"ts": "x", "seq": 666, "co2_ppm": 5000}), qos=1)
        time.sleep(1.5)
        record("node publishes to its own topic", "delivered",
               "delivered" if "building/A101/esp32-a101-01/telemetry" in received else "not delivered",
               "building/A101/esp32-a101-01/telemetry" in received)
        record("node A101 spoofs node B204 topic", "dropped by ACL",
               "DELIVERED" if "building/B204/esp32-b204-01/telemetry" in received else "dropped",
               "building/B204/esp32-b204-01/telemetry" not in received)

        subres = {}
        dash = make_client("dashboard", client_id="t-dash")
        dash.on_subscribe = lambda c, u, mid, rcs, p: subres.setdefault(mid, [str(x) for x in rcs])
        dash.connect(HOST, PORT)
        dash.loop_start()
        time.sleep(0.8)
        _, mid_ok = dash.subscribe("building/+/+/telemetry", qos=1)
        _, mid_bad = dash.subscribe("building/+/+/cmd", qos=1)
        time.sleep(1.0)
        record("dashboard subscribes to telemetry", "granted", str(subres.get(mid_ok)),
               subres.get(mid_ok) is not None and "Unspecified" not in str(subres.get(mid_ok)) and "128" not in str(subres.get(mid_ok)))
        record("dashboard subscribes to cmd topics", "SUBACK failure (0x80)", str(subres.get(mid_bad)),
               subres.get(mid_bad) is not None and ("128" in str(subres.get(mid_bad)) or "Unspecified" in str(subres.get(mid_bad))))
        for cl in (node, dash, ing):
            cl.loop_stop()
            cl.disconnect()
    finally:
        broker.kill()
        broker.wait()
    out = ROOT / "results" / "security_demo.json"
    out.write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"passed {sum(r['passed'] for r in RESULTS)}/{len(RESULTS)}")


if __name__ == "__main__":
    main()
