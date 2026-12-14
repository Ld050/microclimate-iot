"""MQTT-брокер (amqtt) с защитой: TLS 1.2+, обязательный клиентский сертификат (mTLS),
логин/пароль (argon2), совпадение логина с CN сертификата и ACL по топикам.

Слушает только 127.0.0.1:8883 - открытого порта 1883 нет.

Запуск:  python src/broker.py            (Ctrl+C - остановка)
         python src/broker.py --no-mtls  (без клиентских сертификатов, для сравнения)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import ssl
import warnings
from pathlib import Path

import yaml
from amqtt.broker import Broker

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "security"
HOST, PORT = "127.0.0.1", 8883

warnings.filterwarnings("ignore", category=DeprecationWarning)


def make_config() -> dict:
    acl = yaml.safe_load((ROOT / "config" / "acl.yaml").read_text(encoding="utf-8"))
    return {
        "listeners": {
            "default": {
                "type": "tcp", "bind": f"{HOST}:{PORT}", "ssl": True,
                "cafile": str(SEC / "ca.crt"),
                "certfile": str(SEC / "broker.crt"), "keyfile": str(SEC / "broker.key"),
            }
        },
        "plugins": {
            "amqtt.plugins.logging_amqtt.EventLoggerPlugin": {},
            "broker_auth.CertBoundAuthPlugin": {"password_file": str(SEC / "passwd")},
            "amqtt.plugins.topic_checking.TopicAccessControlListPlugin": {
                "publish_acl": acl["publish"], "acl": acl["subscribe"]},
        },
    }


def patch_tls(require_client_cert: bool):
    """amqtt по умолчанию ставит CERT_OPTIONAL. Ужесточаем: TLS >= 1.2 и, если нужно,
    обязательный клиентский сертификат, подписанный нашим CA."""
    original = Broker._create_ssl_context

    def strict(listener):
        ctx = original(listener)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.verify_mode = ssl.CERT_REQUIRED if require_client_cert else ssl.CERT_NONE
        return ctx

    Broker._create_ssl_context = staticmethod(strict)


class Subscriptions(dict):
    """Рассылка в amqtt 0.12.1 обходит словарь подписок с await внутри; если в этот момент кто-то подпишется,
    цикл падает с RuntimeError и сообщение теряется. Обход по копии это убирает."""

    def items(self):
        return list(super().items())

    def __iter__(self):
        return iter(list(super().__iter__()))


def patch_session():
    """При переподключении amqtt берёт сохранённую сессию вместе со старым TLS-соединением. Для проверки
    сертификата (broker_auth.py) нужно текущее, иначе чужой узел с тем же client_id прошёл бы по старому."""
    original = Broker._initialize_client_session

    async def init(self, reader, writer, *args):
        handler, session = await original(self, reader, writer, *args)
        session.ssl_object = writer.get_ssl_info()
        return handler, session

    Broker._initialize_client_session = init


async def run(require_client_cert: bool):
    patch_tls(require_client_cert)
    patch_session()
    broker = Broker(make_config())
    broker._subscriptions = Subscriptions(broker._subscriptions)
    await broker.start()
    logging.getLogger("broker").info("broker up on %s:%s (mTLS=%s)", HOST, PORT, require_client_cert)
    try:
        await asyncio.Event().wait()
    finally:
        await broker.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mtls", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for noisy in ("amqtt", "transitions"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        asyncio.run(run(not args.no_mtls))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
