"""Общие настройки MQTT-клиентов (paho-mqtt 2.x)."""
from __future__ import annotations

import json
import ssl
from pathlib import Path

import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "security"
HOST, PORT = "127.0.0.1", 8883


def topic(room: str, node: str, kind: str) -> str:
    return f"building/{room}/{node}/{kind}"


def make_client(user: str, *, password: str | None = None, use_cert: bool = True,
                use_tls: bool = True, client_id: str | None = None) -> mqtt.Client:
    """Клиент с TLS, клиентским сертификатом и паролем из security/secrets.json."""
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id or user,
                    protocol=mqtt.MQTTv311, clean_session=False)
    if password is None:
        secrets = json.loads((SEC / "secrets.json").read_text(encoding="utf-8"))
        password = secrets.get(user, "")
    c.username_pw_set(user, password)
    if use_tls:
        cert = (str(SEC / "clients" / f"{user}.crt"), str(SEC / "clients" / f"{user}.key")) if use_cert else (None, None)
        c.tls_set(ca_certs=str(SEC / "ca.crt"), certfile=cert[0], keyfile=cert[1],
                  cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    c.reconnect_delay_set(min_delay=1, max_delay=8)
    return c
