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
  scheduler          Sign-in through the scheduler (tools.login.SchedulerAuth, set up by annotate.serve_main).

Also here: the check against cross-site writes (Origin must be this server: the Host asked for, or --public-url when a
proxy rewrites Host; a body must be JSON, which a browser cannot send cross-site without a preflight that this server
never approves), and `loopback_only`, which protects the modes without a login from other web pages.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from urllib.parse import quote, urlsplit

from tools import fsio

log = logging.getLogger(__name__)
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
CODE_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")   # becomes a file name and a timelog value (pilot.validate_ids)
LOOPBACK = ("127.0.0.1", "::1", "localhost")
ROLES = ("annotator", "admin")
SAFE = ("GET", "HEAD", "OPTIONS")
MAX_BODY, MAX_PUBLIC_BODY = 64 * 1024 * 1024, 64 * 1024   # bytes; the second for the sign-in forms, which anybody can send
DOWN = "The server cannot read its accounts right now. What you typed stays on the page; tell the admin."


@dataclass(frozen=True)
class User:
    id: str        # the scheduler's user id: what session.json's speaker_id / schedule.participants hold
    code: str      # the annotator code in file names and timelog.csv (r1, r2, ...); defaults to the id
    name: str
    role: str = "annotator"
    dev: bool = False
    must_change: bool = False   # signed in with a temporary password: may only change it
    also: tuple[str, ...] = ()  # other ids the person was recorded under (conflict of interest: Serve.ids)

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


def _split(url: str):
    try:
        return urlsplit(url)
    except ValueError:   # an unclosed [ and the like
        return urlsplit("")


def origin_of(url: str) -> str:
    """The origin of a web address as a browser writes it: lower case, no default port, no path. "" for anything else."""
    try:
        u = urlsplit(str(url or "").strip())
        port = u.port
    except ValueError:
        return ""
    if u.scheme.lower() not in ("http", "https") or not u.hostname:
        return ""
    host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
    return f"{u.scheme.lower()}://{host}" + (f":{port}" if port and port != {"http": 80, "https": 443}[u.scheme.lower()] else "")


def public_origin(url: str) -> str:
    """--public-url, checked: https (http only on this machine), and the bare address of a server of its own. The page
    asks for /api/... and /static/..., so it cannot live under a path of another site."""
    if not url:
        return ""
    origin = origin_of(url)
    u = urlsplit(url.strip())
    if not origin or not (origin.startswith("https://") or u.hostname in LOOPBACK):
        raise SystemExit("--public-url must be https:// (sign-in tokens and reset links go through it), e.g. https://annotate.lab.example.")
    if u.path not in ("", "/") or u.query or u.fragment or u.username:
        raise SystemExit(f"--public-url must be only the address, without a path: {origin}. The annotator needs a host name of its own.")
    return origin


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
        try:
            empty = not acc.users()
        except fsio.Unreadable as e:
            raise SystemExit(str(e))
        if empty:
            raise SystemExit(f"No accounts in {state / 'accounts.json'}: create one first, e.g.\n"
                             "  python -m tools.accounts add you@example.org --name You --code r1 --role admin")
        smtp = mailer.load(state)
        if smtp and not public_url:
            print("  Password reset by email is off: give --public-url (the address people use, e.g. https://annotate.lab.example).")
        return AccountsAuth(acc, smtp, public_url)
    raise SystemExit(f"--auth {spec!r}: use dev:<id>[:admin], accounts or scheduler.")


def loopback_only(app: FastAPI) -> None:
    """For the modes without a login (the page on your own machine, --auth dev:): answer only when the browser asked for
    this machine by a loopback name. Binding 127.0.0.1 keeps other computers out, but not a web page open in the same
    browser whose host name was made to point at 127.0.0.1: that one sends its own name as Host."""
    @app.middleware("http")
    async def local(request: Request, call_next):
        if _split("//" + request.headers.get("host", "")).hostname not in LOOPBACK:
            return PlainTextResponse("This page is only for this machine: open it as http://127.0.0.1 or http://localhost.", status_code=403)
        return await call_next(request)


def install(app: FastAPI, auth, public_url: str = "") -> None:
    """Put the login and cross-site checks in front of every route except /static."""
    ours = origin_of(public_url)
    public = tuple(getattr(auth, "public_paths", ()))
    login_url = getattr(auth, "login_url", None)
    pending = tuple(getattr(auth, "allowed_when_must_change", ()))

    @app.middleware("http")
    async def gate(request: Request, call_next):
        path = request.url.path
        if path.startswith("/static/") or path in ("/favicon.ico", "/healthz"):
            return await call_next(request)
        if request.method not in SAFE:   # also the login form: a page on another site must not sign you in as someone else
            origin = request.headers.get("origin")
            if origin and _split(origin).netloc != request.headers.get("host") and not (ours and origin_of(origin) == ours):
                return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
            if not origin and not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"detail": "send JSON"}, status_code=403)
            if path in public and "transfer-encoding" in request.headers:   # no length, so it could go on for ever; a browser gives one
                return JSONResponse({"detail": "send the length"}, status_code=411)
            size = request.headers.get("content-length", "0")
            if not size.isdigit() or int(size) > (MAX_PUBLIC_BODY if path in public else MAX_BODY):
                return JSONResponse({"detail": "too large"}, status_code=413)
        try:
            user = auth.resolve(request)
        except fsio.Unreadable as e:
            log.error("%s", e)   # the path and the reason are for the admin, not for whoever is asking
            return JSONResponse({"detail": DOWN}, status_code=503) if path.startswith("/api/") or request.method != "GET" else PlainTextResponse(DOWN, status_code=503)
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

    @app.exception_handler(fsio.Unreadable)
    async def unreadable(request: Request, e: fsio.Unreadable):   # from the sign-in routes; the annotator's own answer 409 themselves
        log.error("%s", e)
        return JSONResponse({"detail": DOWN}, status_code=503)

    if hasattr(auth, "install_routes"):
        auth.install_routes(app)

    @app.get("/auth/me")
    def me(request: Request):
        return {**request.state.user.public(), "logout": bool(login_url)}
