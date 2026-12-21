"""Who is using the page, for the shared-server mode (`python -m tools.annotate --serve`).

The local mode (no --serve) has no accounts and does not import any of this. In serve mode every request must
resolve to a `User` or it is refused: 401 for the API, a short text page otherwise.

Backends (one per run, chosen with --auth):
  dev:<id>[:admin]   Login bypass for trying the tool by hand and offline: every request is that user. It needs no
                     scheduler, no network and no secret, so it is only allowed on a loopback address and the page
                     shows a DEV LOGIN banner. The id is the scheduler user id the person would have (it is what
                     the conflict-of-interest rule compares with the recording's speakers).
  accounts           Email + password accounts kept by tools.accounts, with an emailed reset link (tools.login). A real
                     login: it may bind a LAN address, but then only over TLS (--ssl-certfile/--ssl-keyfile, or
                     --behind-proxy when a reverse proxy terminates it).
  (scheduler SSO is a later backend behind the same `resolve(request)` interface.)

Also here: the check against cross-site writes (Origin must match Host; a body must be JSON, which a browser cannot
send cross-site without a preflight that this server never approves).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from urllib.parse import quote, urlsplit

ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
CODE_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")   # becomes a file name and a timelog value (pilot.validate_ids)
LOOPBACK = ("127.0.0.1", "::1", "localhost")
ROLES = ("annotator", "admin")
SAFE = ("GET", "HEAD", "OPTIONS")


@dataclass(frozen=True)
class User:
    id: str        # the scheduler's user id: what session.json's speaker_id / schedule.participants hold
    code: str      # the annotator code in file names and timelog.csv (r1, r2, ...); defaults to the id
    name: str
    role: str = "annotator"
    dev: bool = False
    must_change: bool = False   # signed in with a temporary password: may only change it

    @property
    def admin(self) -> bool:
        return self.role == "admin"

    def public(self) -> dict:
        return {"id": self.id, "code": self.code, "name": self.name, "role": self.role, "dev": self.dev, "must_change": self.must_change}


class DevAuth:
    """Every request is one fixed user (see the module doc). `directory` may give it a code and a name."""

    def __init__(self, spec: str, directory=None):
        parts = spec.split(":")
        uid, role = parts[0], (parts[1] if len(parts) > 1 else "annotator")
        if len(parts) > 2 or not ID_RE.fullmatch(uid) or role not in ROLES:
            raise SystemExit(f"--auth dev:{spec}: use dev:<id>[:annotator|admin], the id of letters, digits, - and _.")
        entry = directory.users.get(uid, {}) if directory else {}
        code = str(entry.get("code") or uid)
        if not CODE_RE.fullmatch(code):
            raise SystemExit(f"annotator code {code!r}: use at most 32 letters, digits, - and _ (it becomes a file name).")
        self.user = User(uid, code, str(entry.get("name") or uid), role, dev=True)

    def resolve(self, request: Request) -> User | None:
        return self.user


def parse_auth(spec: str, host: str, directory=None, state=None, public_url: str = "", secure_transport: bool = False):
    """The backend for --auth. The dev bypass refuses a non-loopback host: on a network it would be no login at all.
    Accounts may bind a network address only over TLS (`secure_transport`: --ssl-certfile or --behind-proxy)."""
    if spec.startswith("dev:"):
        if host not in LOOPBACK:
            raise SystemExit(f"--auth dev: skips the login, so it only runs on a loopback address, not on {host}.\n"
                             "  Use it with --host 127.0.0.1 (the default), or --auth accounts for a shared server.")
        return DevAuth(spec[4:], directory)
    if spec == "accounts":
        from pathlib import Path
        from tools import mailer
        from tools.accounts import DEFAULT_STATE, Accounts
        from tools.login import AccountsAuth
        if host not in LOOPBACK and not secure_transport:
            raise SystemExit(f"--auth accounts on {host} would send passwords in the clear: add --ssl-certfile and --ssl-keyfile, "
                             "or --behind-proxy if a reverse proxy (Caddy, nginx) provides HTTPS.")
        state = Path(state or DEFAULT_STATE)
        acc = Accounts(state / "accounts.json")
        if not acc.users():
            raise SystemExit(f"No accounts in {state / 'accounts.json'}: create one first, e.g.\n"
                             "  python -m tools.accounts add you@example.org --name You --code r1 --role admin")
        smtp = mailer.load(state)
        if smtp and not public_url:
            print("  Password reset by email is off: give --public-url (the address people use, e.g. https://annotate.lab.example).")
        return AccountsAuth(acc, smtp, public_url)
    raise SystemExit(f"--auth {spec!r}: use dev:<id>[:admin] or accounts (the scheduler login is not set up yet).")


def install(app: FastAPI, auth) -> None:
    """Put the login and cross-site checks in front of every route except /static."""
    public = tuple(getattr(auth, "public_paths", ()))
    login_url = getattr(auth, "login_url", None)
    pending = tuple(getattr(auth, "allowed_when_must_change", ()))

    @app.middleware("http")
    async def gate(request: Request, call_next):
        path = request.url.path
        if path.startswith("/static/") or path == "/favicon.ico":
            return await call_next(request)
        if request.method not in SAFE:   # also the login form: a page on another site must not sign you in as someone else
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
            if not origin and not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"detail": "send JSON"}, status_code=403)
        user = auth.resolve(request)
        request.state.user = user
        if path in public:
            return await call_next(request)
        if user is None:
            if not path.startswith("/api/") and request.method == "GET" and login_url:   # a page: send them to sign in
                nxt = path + (f"?{request.url.query}" if request.url.query else "")
                return RedirectResponse(f"{login_url}?next={quote(nxt, safe='')}")
            if path.startswith("/api/") or request.method != "GET":
                return JSONResponse({"detail": "sign in first"}, status_code=401)
            return PlainTextResponse("Sign in first.", status_code=401)
        if user.must_change and path not in pending:
            if path.startswith("/api/") or request.method != "GET":
                return JSONResponse({"detail": "change your password first", "must_change": True}, status_code=403)
            return RedirectResponse(f"{login_url or '/'}?next={quote(path, safe='')}")
        return await call_next(request)

    if hasattr(auth, "install_routes"):
        auth.install_routes(app)

    @app.get("/auth/me")
    def me(request: Request):
        return {**request.state.user.public(), "logout": bool(login_url)}
