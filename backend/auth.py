"""Zero-dependency dashboard password hashing and HMAC session cookies (stdlib scrypt + hmac)."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
import time

SESSION_COOKIE_NAME = "baq_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days
MIN_PASSWORD_LENGTH = 10


def resolve_bind_host(has_password: bool, requested_host: str | None = None) -> str:
    """Fail-closed host binding: refuse public 0.0.0.0 bind when dashboard password is not configured."""
    if not has_password:
        return "127.0.0.1"
    host = (requested_host or "").strip()
    return host or "0.0.0.0"


def is_localhost_host(host: str | None) -> bool:
    """True only for loopback binds; unknown/empty/wildcard hosts are NOT localhost (fail-closed)."""
    h = (host or "").strip().strip("[]").lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def can_clear_password(bind_host: str | None) -> bool:
    """Password lock may only be cleared when bound to localhost.

    On a non-localhost bind, clearing via API would leave a public dashboard
    unauthenticated until restart (and forever if the process manager keeps
    the wide bind), so it is rejected outright.
    """
    return is_localhost_host(bind_host)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or not password:
        return False
    try:
        parts = stored_hash.split("$")
        if len(parts) != 3 or parts[0] != "scrypt":
            return False
        _, salt, expected_hex = parts
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def create_session_token(secret: str, password_hash: str) -> str:
    """Create HMAC-signed token bound to current secret & password hash (changing password invalidates old tokens)."""
    ts = str(int(time.time()))
    nonce = secrets.token_hex(8)
    payload = f"{ts}.{nonce}"
    key = f"{secret}:{password_hash}".encode("utf-8")
    sig = hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_session_token(token: str | None, secret: str, password_hash: str) -> bool:
    if not token or not secret or not password_hash:
        return False
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return False
        ts_str, nonce, sig = parts
        ts = int(ts_str)
        if abs(time.time() - ts) > SESSION_TTL_SECONDS:
            return False
        payload = f"{ts_str}.{nonce}"
        key = f"{secret}:{password_hash}".encode("utf-8")
        expected = hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)
    except Exception:
        return False
