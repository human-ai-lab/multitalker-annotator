"""Sending the password-reset email over SMTP (the only mail this tool sends).

The credentials never go in a command line or the repo. They are read, in this order, from
  1. environment variables  ANNOTATOR_SMTP_HOST, _PORT, _USER, _PASSWORD, _FROM, _SECURITY (starttls | ssl | none)
  2. <state>/smtp.json      {"host": ..., "port": 587, "user": ..., "password": ..., "from": ..., "security": "starttls"}
The state folder is git-ignored; smtp.json must not be readable by others (the server refuses it otherwise).
Without them there is no password reset by email (an admin runs `python -m tools.accounts passwd`).
"""
from __future__ import annotations

import json
import os
import smtplib
import ssl
import stat
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path

PREFIX = "ANNOTATOR_SMTP_"


@dataclass(frozen=True)
class Smtp:
    host: str
    port: int
    user: str
    password: str
    sender: str
    security: str = "starttls"

    def __repr__(self) -> str:   # never print the password into a log
        return f"Smtp({self.host}:{self.port}, user={self.user!r}, security={self.security})"


def load(state: Path, environ=os.environ) -> Smtp | None:
    """The SMTP settings, or None if there are none. A half-filled or world-readable file is an error, not 'off'."""
    raw: dict = {}
    if environ.get(PREFIX + "HOST"):
        raw = {k: environ.get(PREFIX + k.upper(), "") for k in ("host", "port", "user", "password", "from", "security")}
    else:
        f = Path(state) / "smtp.json"
        if not f.is_file():
            return None
        if f.stat().st_mode & (stat.S_IRGRP | stat.S_IROTH):
            raise SystemExit(f"{f} holds a password and is readable by others: chmod 600 {f}")
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SystemExit(f"{f}: cannot read ({e}).")
    security = str(raw.get("security") or "starttls").lower()
    if security not in ("starttls", "ssl", "none"):
        raise SystemExit(f'SMTP security must be starttls, ssl or none, not {security!r}.')
    try:
        port = int(raw.get("port") or {"starttls": 587, "ssl": 465, "none": 25}[security])
    except ValueError:
        raise SystemExit("SMTP port must be a number.")
    host, sender = str(raw.get("host") or ""), str(raw.get("from") or "")
    if not host or not sender:
        raise SystemExit("SMTP settings need at least host and from.")
    return Smtp(host, port, str(raw.get("user") or ""), str(raw.get("password") or ""), sender, security)


def send(cfg: Smtp, to: str, subject: str, body: str) -> None:
    """One plain-text message. Raises OSError / smtplib.SMTPException on failure (the caller logs it, never shows it)."""
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = cfg.sender, to, subject
    msg.set_content(body)
    ctx = ssl.create_default_context()
    if cfg.security == "ssl":
        s = smtplib.SMTP_SSL(cfg.host, cfg.port, timeout=15, context=ctx)
    else:
        s = smtplib.SMTP(cfg.host, cfg.port, timeout=15)
    with s:
        if cfg.security == "starttls":
            s.starttls(context=ctx)
        if cfg.user:
            s.login(cfg.user, cfg.password)
        s.send_message(msg)
