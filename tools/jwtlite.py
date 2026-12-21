"""HS256 tokens for the scheduler sign-in hand-off, with nothing but the standard library.

The scheduler signs a token after the person signed in with Google there; this server checks it. Strict on purpose:
only alg HS256 (never "none", never another algorithm), the audience must be this server, the token must be young
(it lives at most MAX_AGE seconds), carry the nonce this browser started the sign-in with, and each token id (jti)
is accepted once.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time

MAX_AGE = 60
SKEW = 10
MIN_SECRET = 32


class Invalid(Exception):
    """The token is not acceptable; the message is for the server log, never for the person."""


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def sign(claims: dict, secret: str) -> str:
    """Make a token (the scheduler does this; here it is for the stub scheduler and the tests)."""
    head = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64(json.dumps(claims, separators=(",", ":")).encode())
    mac = hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{_b64(mac)}"


class Verifier:
    def __init__(self, secret: str, audience: str, now=time.time):
        if len(secret) < MIN_SECRET:
            raise ValueError(f"the signing secret must be at least {MIN_SECRET} characters")
        self.secret, self.aud, self.now = secret, audience, now
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def verify(self, token: str, nonce: str) -> dict:
        try:
            head_b, body_b, mac_b = str(token).split(".")
            head = json.loads(_unb64(head_b))
            claims = json.loads(_unb64(body_b))
            mac = _unb64(mac_b)
        except (ValueError, TypeError):
            raise Invalid("malformed token")
        if not isinstance(head, dict) or head.get("alg") != "HS256" or not isinstance(claims, dict):
            raise Invalid("algorithm is not HS256")
        want = hmac.new(self.secret.encode(), f"{head_b}.{body_b}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(mac, want):
            raise Invalid("bad signature")
        now = self.now()
        try:
            exp, iat = float(claims["exp"]), float(claims["iat"])
        except (KeyError, TypeError, ValueError):
            raise Invalid("no exp/iat")
        if exp < now - SKEW or exp - iat > MAX_AGE + SKEW or iat > now + SKEW:
            raise Invalid("expired, or valid for too long")
        if claims.get("aud") != self.aud:
            raise Invalid("wrong audience")
        if not nonce or not hmac.compare_digest(str(claims.get("nonce") or ""), nonce):
            raise Invalid("not the sign-in this browser started")
        jti = str(claims.get("jti") or "")
        if not jti or not isinstance(claims.get("sub"), str) or not claims["sub"]:
            raise Invalid("no jti or sub")
        with self._lock:
            self._seen = {k: v for k, v in self._seen.items() if v > now}
            if jti in self._seen:
                raise Invalid("token already used")
            self._seen[jti] = exp + SKEW
        return claims
