"""Готовит всё для защищённого брокера: свой CA, сертификат брокера, клиентские
сертификаты для каждого узла/сервиса, случайные пароли и файл паролей (argon2).

Результат кладётся в security/ (кроме config/acl.yaml, его пишем руками).
security/secrets.json - пароли в открытом виде, нужны клиентам. В git не коммитить.

Запуск:  python src/make_security.py
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import json
import secrets
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "security"
CLIENTS = ["esp32-a101-01", "esp32-b204-01", "ingest", "dashboard"]


def _key():
    return ec.generate_private_key(ec.SECP256R1())


def _save(path: Path, key, cert):
    path.with_suffix(".key").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    path.with_suffix(".crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def _name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Microclimate IoT lab"),
                      x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def main():
    SEC.mkdir(exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)

    ca_key = _key()
    ca_cert = (x509.CertificateBuilder().subject_name(_name("Microclimate Lab CA")).issuer_name(_name("Microclimate Lab CA"))
               .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(now).not_valid_after(now + dt.timedelta(days=365))
               .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
               .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
               .sign(ca_key, hashes.SHA256()))
    _save(SEC / "ca", ca_key, ca_cert)

    def issue(cn: str, server: bool):
        k = _key()
        b = (x509.CertificateBuilder().subject_name(_name(cn)).issuer_name(ca_cert.subject)
             .public_key(k.public_key()).serial_number(x509.random_serial_number())
             .not_valid_before(now).not_valid_after(now + dt.timedelta(days=180))
             .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True))
        if server:
            b = (b.add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                                              x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
                 .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False))
        else:
            b = b.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), False)
        return k, b.sign(ca_key, hashes.SHA256())

    _save(SEC / "broker", *issue("localhost", server=True))
    (SEC / "clients").mkdir(exist_ok=True)
    for c in CLIENTS:
        _save(SEC / "clients" / c, *issue(c, server=False))

    hasher = PasswordHash((Argon2Hasher(),))
    pw = {c: secrets.token_urlsafe(18) for c in CLIENTS}
    (SEC / "passwd").write_text("".join(f"{c}:{hasher.hash(p)}\n" for c, p in pw.items()), encoding="utf-8")
    (SEC / "secrets.json").write_text(json.dumps(pw, indent=2), encoding="utf-8")
    print("CA, broker cert, client certs:", ", ".join(CLIENTS))
    print("passwd (argon2) ->", SEC / "passwd")


if __name__ == "__main__":
    main()
