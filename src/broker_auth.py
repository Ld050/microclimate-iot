"""Плагин аутентификации: пароль (argon2) + привязка логина к клиентскому сертификату.

Одного mTLS мало: узел с верным сертификатом A101 и украденным паролем B204 вошёл бы как B204.
Поэтому имя (CN) в сертификате должно совпадать с логином MQTT.
"""
from __future__ import annotations

from amqtt.plugins.authentication import FileAuthPlugin


def peer_cn(session) -> str | None:
    cert = session.ssl_object.getpeercert() if session.ssl_object else None
    for rdn in (cert or {}).get("subject", ()):
        for key, value in rdn:
            if key == "commonName":
                return value
    return None


class CertBoundAuthPlugin(FileAuthPlugin):
    async def authenticate(self, *, session) -> bool | None:
        if not await super().authenticate(session=session):
            return False
        cn = peer_cn(session)
        if cn != session.username:
            self.context.logger.warning("login '%s' does not match certificate CN '%s'", session.username, cn)
            return False
        return True
