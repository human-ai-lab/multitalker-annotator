"""`--auth accounts`: the email + password login of the shared server (accounts: tools.accounts; mail: tools.mailer).

Sessions live in this process (a restart signs everyone out) as random tokens; the cookie is HttpOnly, SameSite=Lax and
Secure over HTTPS, and lasts 12 hours. A session is good for the password it was started with: changing or resetting the
password (on the page, by the emailed link, or with `python -m tools.accounts passwd`) signs out every other browser.
A failed sign-in is answered the same whether or not the email exists, and
repeated failures are slowed down. "Forgot password" mails a single-use link (30 minutes) built from the configured
--public-url, never from the request's Host header, and always answers the same whether or not the email is registered.
Signing in with a temporary password (a new account, or an admin's reset) only lets the person change it.
"""
from __future__ import annotations

import logging
import re
import secrets
import threading
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Callable
from urllib.parse import unquote

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from tools import fsio, mailer
from tools.accounts import Accounts, RESET_TTL, _token_hash
from tools.auth import CODE_RE, User, origin_of

log = logging.getLogger(__name__)
COOKIE = "an_session"
SESSION_TTL = 12 * 3600
MAX_FAILS, FAIL_WINDOW = 5, 600
MAX_TRACKED = 5000   # names and addresses the throttle remembers; more only come from somebody trying them out
STATIC = Path(__file__).parent.parent / "static"


class CookieSessions:
    """Random session tokens kept in this process (a restart signs everyone out), sent as an HttpOnly cookie."""
    public_url = ""

    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _session(self, request: Request) -> dict | None:
        """This browser's session, {who, exp, mark}, or None."""
        tok = request.cookies.get(COOKIE)
        if not tok:
            return None
        with self._lock:
            s = self._sessions.get(_token_hash(tok))
        return s if s and s["exp"] >= time.time() else None

    def _start(self, who: str, mark: str = "") -> str:
        """A new session. `mark`: what it depends on besides the person (the password's fingerprint)."""
        tok, now = secrets.token_urlsafe(32), time.time()
        with self._lock:
            for k in [k for k, s in self._sessions.items() if s["exp"] < now]:
                del self._sessions[k]
            self._sessions[_token_hash(tok)] = {"who": who, "exp": now + SESSION_TTL, "mark": mark}
        return tok

    def _end(self, request: Request) -> None:
        tok = request.cookies.get(COOKIE)
        if tok:
            with self._lock:
                self._sessions.pop(_token_hash(tok), None)

    def _end_all(self, who: str) -> None:
        with self._lock:
            for k in [k for k, s in self._sessions.items() if s["who"] == who]:
                del self._sessions[k]

    def _secure(self, request: Request) -> bool:
        """Is the browser on HTTPS? A proxy may forget to say so (X-Forwarded-Proto); then the page's origin does, or the
        address it asked for when that is the https one of --public-url."""
        h = request.headers
        return (request.url.scheme == "https" or h.get("x-forwarded-proto") == "https" or origin_of(h.get("origin", "")).startswith("https://")
                or (self.public_url.startswith("https://") and origin_of("https://" + h.get("host", "")) == origin_of(self.public_url)))

    def _cookie(self, resp, request: Request, who: str, mark: str = ""):
        resp.set_cookie(COOKIE, self._start(who, mark), max_age=SESSION_TTL, httponly=True, samesite="lax", secure=self._secure(request), path="/")
        return resp


def ip(request: Request) -> str:
    return request.client.host if request.client else "?"


def password_mark(u: dict) -> str:
    return _token_hash(u["hash"])[:16]


class AccountsAuth(CookieSessions):
    login_url = "/auth/login"
    public_paths = ("/auth/login", "/auth/config", "/auth/forgot", "/auth/reset")
    allowed_when_must_change = ("/auth/me", "/auth/password", "/auth/logout")

    def __init__(self, accounts: Accounts, smtp: mailer.Smtp | None = None, public_url: str = "",
                 send: Callable[[mailer.Smtp, str, str, str], None] = mailer.send, background: bool = True):
        super().__init__()
        self.accounts, self.smtp, self.public_url = accounts, smtp, public_url.rstrip("/")
        self.send, self.background = send, background
        self._fails: dict[str, list[float]] = defaultdict(list)
        self._asked: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    @property
    def reset_enabled(self) -> bool:
        return bool(self.smtp and self.public_url)

    # ---- who ----
    def resolve(self, request: Request) -> User | None:
        s = self._session(request)
        u = self.accounts.get(s["who"]) if s else None   # looked up each time: a removed or changed account takes effect at once
        if not u or s.get("mark") != password_mark(u):
            return None
        return self._user(u)

    @staticmethod
    def _user(u: dict) -> User:
        return User(u["id"], u["code"], u["name"], u["role"], must_change=bool(u.get("must_change")), also=tuple(u.get("also") or ()))

    def people(self) -> list[User]:
        """Everybody who can sign in (for Serve.warnings)."""
        return [self._user(u) for u in self.accounts.users()]

    # ---- throttling ----
    def _slowed(self, table: dict, key: str, limit: int, window: float) -> bool:
        now = time.time()
        with self._lock:
            if len(table) > MAX_TRACKED:
                for k in [k for k, ts in table.items() if not ts or now - ts[-1] >= window]:
                    del table[k]
            recent = [t for t in table.get(key, ()) if now - t < window]
            if recent:
                table[key] = recent
            else:
                table.pop(key, None)
            return len(recent) >= limit

    def _note(self, table: dict, key: str) -> None:
        with self._lock:
            table[key].append(time.time())

    # ---- routes ----
    def install_routes(self, app: FastAPI) -> None:
        @app.get("/auth/login")
        def page():
            return FileResponse(STATIC / "login.html")

        @app.get("/auth/config")
        def config():
            return {"reset": self.reset_enabled}

        @app.post("/auth/login")
        def login(request: Request, body: dict = Body(...)):
            email = str(body.get("email") or "").strip().lower()[:254]
            keys = (f"e:{email}", f"i:{ip(request)}")
            if any(self._slowed(self._fails, k, MAX_FAILS if k[0] == "e" else MAX_FAILS * 4, FAIL_WINDOW) for k in keys):
                return JSONResponse({"detail": "Too many tries. Wait a few minutes."}, status_code=429, headers={"Retry-After": "300"})
            u = self.accounts.verify(email, str(body.get("password") or ""))
            if not u:
                for k in keys:
                    self._note(self._fails, k)
                log.warning("failed sign-in from %s", ip(request))   # never what was typed: people type passwords in the wrong box
                return JSONResponse({"detail": "Wrong email or password."}, status_code=401)
            for k in keys:
                self._fails.pop(k, None)
            log.info("%s signed in from %s", u["code"], ip(request))
            return self._cookie(JSONResponse({"ok": True, "must_change": bool(u.get("must_change"))}), request, u["email"], password_mark(u))

        @app.post("/auth/logout")
        def logout(request: Request):
            self._end(request)
            resp = JSONResponse({"ok": True})
            resp.delete_cookie(COOKIE, path="/")
            return resp

        @app.post("/auth/password")
        def password(request: Request, body: dict = Body(...)):
            user = getattr(request.state, "user", None)
            if user is None:
                raise HTTPException(401, "sign in first")
            email = next((u["email"] for u in self.accounts.users() if u["id"] == user.id), "")
            if self._slowed(self._fails, f"p:{email}", MAX_FAILS, FAIL_WINDOW):
                raise HTTPException(429, "Too many tries. Wait a few minutes.")
            if not self.accounts.verify(email, str(body.get("current") or "")):
                self._note(self._fails, f"p:{email}")
                raise HTTPException(403, "The current password is wrong.")
            try:
                self.accounts.set_password(email, str(body.get("new") or ""), must_change=False)
            except ValueError as e:
                raise HTTPException(400, str(e))
            self._end_all(email)   # whoever else was signed in with the old password is out; this browser goes on
            return self._cookie(JSONResponse({"ok": True}), request, email, password_mark(self.accounts.get(email)))

        @app.post("/auth/forgot")
        def forgot(request: Request, body: dict = Body(...)):
            if not self.reset_enabled:
                raise HTTPException(404, "Password reset by email is not set up: ask an admin.")
            email = str(body.get("email") or "").strip().lower()[:254]
            said = {"ok": True, "detail": "If that address has an account, an email with a link is on its way."}
            if self._slowed(self._asked, f"e:{email}", 1, 60) or self._slowed(self._asked, f"i:{ip(request)}", 5, 3600):
                return said   # same answer: neither the limit nor the account is revealed
            self._note(self._asked, f"e:{email}")
            self._note(self._asked, f"i:{ip(request)}")

            def work():
                try:
                    tok = self.accounts.make_reset(email)
                except (fsio.Unreadable, OSError) as e:
                    log.error("no reset link was made: %s", e)
                    return
                if not tok:
                    return
                link = f"{self.public_url}/auth/login?token={tok}"
                try:
                    self.send(self.smtp, email, "Reset your annotator password",
                              f"Someone asked to reset the password of this account on the annotator.\n\n"
                              f"Open this link within {RESET_TTL // 60} minutes to choose a new one:\n{link}\n\n"
                              "If it was not you, ignore this email: the password stays as it is.\n")
                except Exception as e:   # never shown to the asker; the admin sees it in the server log
                    log.error("password reset email to an account failed: %s", type(e).__name__)
            if self.background:
                threading.Thread(target=work, daemon=True).start()   # the answer must not take longer for a real account
            else:
                work()
            return said

        @app.post("/auth/reset")
        def reset(request: Request, body: dict = Body(...)):
            try:
                email = self.accounts.reset_with(str(body.get("token") or ""), str(body.get("new") or ""))
            except ValueError as e:
                raise HTTPException(400, str(e))
            if not email:
                raise HTTPException(400, "This link has expired or was already used. Ask for a new one.")
            self._end_all(email)
            return {"ok": True}


# ---------------- the scheduler's Google sign-in ----------------
STATE_COOKIE, NEXT_COOKIE = "an_state", "an_next"
PAGE_RE = re.compile(r"/annotate(/report)?(\?[^\s\\\x00-\x1f]{0,300})?")   # where a sign-in may lead back to
ROLE_MAP = {"ANNOTATOR": "annotator", "ADMIN": "admin"}


class SchedulerAuth(CookieSessions):
    """Sign in through the scheduler (multitalker-recorder PR #8's Auth.js + Google): this server never sees a Google credential.

    GET /auth/login           -> a random `state` goes into a short cookie and the person is sent to
                                 {scheduler}/annotator/launch?return=<public-url>/auth/callback&state=...
    GET /auth/callback?token&state -> the scheduler sends them back with a short-lived HS256 token (tools.jwtlite) that
                                 carries the same state as `nonce`; it is accepted once, for this browser only, and only
                                 for the roles ANNOTATOR and ADMIN. Then a session cookie of our own starts.
    The callback address comes from --public-url, never from the request, and a return address that is not ours is never used.

    The scheduler's token says who someone is (its user id, name, role), not which annotator code they have: that comes from
    `directory` (its `users`), looked up on every request like everything else in it. Without a code there, the id is the code.
    """
    login_url = "/auth/login"
    public_paths = ("/auth/login", "/auth/callback", "/auth/config")
    allowed_when_must_change = ()

    def __init__(self, settings, public_url: str, verifier=None, directory=None):
        from tools.jwtlite import Verifier
        super().__init__()
        self.settings, self.public_url, self.directory = settings, origin_of(public_url), directory   # an origin, as the scheduler writes `aud`
        self.verifier = verifier or Verifier(settings.secret, self.public_url)
        self._users: dict[str, User] = {}

    def resolve(self, request: Request) -> User | None:
        s = self._session(request)
        u = self._users.get(s["who"]) if s else None
        known = self.directory.users.get(u.id) if u and self.directory else None
        if not known:
            return u
        code = str(known.get("code") or "")
        return replace(u, code=code if CODE_RE.fullmatch(code) else u.code, name=str(known.get("name") or u.name)[:80])

    def install_routes(self, app: FastAPI) -> None:
        from fastapi.responses import PlainTextResponse, RedirectResponse
        from urllib.parse import quote
        from tools.jwtlite import Invalid
        import hashlib

        @app.get("/auth/config")
        def config():
            return {"reset": False}

        @app.get("/auth/login")
        def login(request: Request, next: str = ""):
            state = secrets.token_urlsafe(24)
            resp = RedirectResponse(f"{self.settings.url}/annotator/launch?return={quote(self.public_url + '/auth/callback', safe='')}&state={state}")
            opts = {"max_age": 600, "httponly": True, "samesite": "lax", "secure": self._secure(request), "path": "/auth"}
            resp.set_cookie(STATE_COOKIE, state, **opts)
            if PAGE_RE.fullmatch(next):   # the recording they were on; a page of ours and nothing else
                resp.set_cookie(NEXT_COOKIE, quote(next, safe="/?=&%"), **opts)
            else:
                resp.delete_cookie(NEXT_COOKIE, path="/auth")
            return resp

        @app.get("/auth/callback")
        def callback(request: Request, token: str = "", state: str = ""):
            cookie = request.cookies.get(STATE_COOKIE, "")
            try:
                if not cookie or state != cookie:
                    raise Invalid("state does not match this browser")
                claims = self.verifier.verify(token, cookie)
            except Invalid as e:
                log.warning("sign-in refused: %s", e)
                return PlainTextResponse("Sign-in failed. Start again from the sign-in page.", status_code=401)
            role = ROLE_MAP.get(str(claims.get("role") or "").upper())
            if not role:
                log.warning("sign-in refused: role %r is not an annotator", claims.get("role"))
                return PlainTextResponse("This account has no annotator role. Ask an admin to give it to you.", status_code=403)
            uid = claims["sub"]
            code = str(claims.get("code") or uid)
            if not CODE_RE.fullmatch(code):   # a long or odd id still needs a file-name-safe code
                code = "u" + hashlib.sha1(uid.encode()).hexdigest()[:20]
            who = f"scheduler:{uid}"
            self._users[who] = User(uid, code, str(claims.get("name") or claims.get("email") or uid)[:80], role)
            log.info("%s signed in from %s", code, ip(request))
            back = unquote(request.cookies.get(NEXT_COOKIE, ""))
            resp = RedirectResponse(back if PAGE_RE.fullmatch(back) else "/annotate")
            for c in (STATE_COOKIE, NEXT_COOKIE):
                resp.delete_cookie(c, path="/auth")
            return self._cookie(resp, request, who)

        @app.post("/auth/logout")
        def logout(request: Request):
            self._end(request)
            resp = JSONResponse({"ok": True})
            resp.delete_cookie(COOKIE, path="/")
            return resp
