"""`--auth accounts`: the email + password login of the shared server (accounts: tools.accounts; mail: tools.mailer).

Sessions live in this process (a restart signs everyone out) as random tokens; the cookie is HttpOnly, SameSite=Lax and
Secure over HTTPS, and lasts 12 hours. A failed sign-in is answered the same whether or not the email exists, and
repeated failures are slowed down. "Forgot password" mails a single-use link (30 minutes) built from the configured
--public-url, never from the request's Host header, and always answers the same whether or not the email is registered.
Signing in with a temporary password (a new account, or an admin's reset) only lets the person change it.
"""
from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from tools import mailer
from tools.accounts import Accounts, RESET_TTL, _token_hash
from tools.auth import User

log = logging.getLogger(__name__)
COOKIE = "an_session"
SESSION_TTL = 12 * 3600
MAX_FAILS, FAIL_WINDOW = 5, 600
STATIC = Path(__file__).parent.parent / "static"


class CookieSessions:
    """Random session tokens kept in this process (a restart signs everyone out), sent as an HttpOnly cookie."""

    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _who(self, request: Request) -> str | None:
        tok = request.cookies.get(COOKIE)
        if not tok:
            return None
        key = _token_hash(tok)
        with self._lock:
            s = self._sessions.get(key)
            if s and s["exp"] < time.time():
                self._sessions.pop(key, None)
                s = None
        return s["who"] if s else None

    def _start(self, who: str) -> str:
        tok = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[_token_hash(tok)] = {"who": who, "exp": time.time() + SESSION_TTL}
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

    @staticmethod
    def _secure(request: Request) -> bool:
        return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"

    def _cookie(self, resp, request: Request, who: str):
        resp.set_cookie(COOKIE, self._start(who), max_age=SESSION_TTL, httponly=True, samesite="lax", secure=self._secure(request), path="/")
        return resp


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
        email = self._who(request)
        u = self.accounts.get(email) if email else None   # looked up each time: a removed or changed account takes effect at once
        if not u:
            return None
        return User(u["id"], u["code"], u["name"], u["role"], must_change=bool(u.get("must_change")))

    # ---- throttling ----
    def _slowed(self, table: dict, key: str, limit: int, window: float) -> bool:
        now = time.time()
        with self._lock:
            table[key] = [t for t in table[key] if now - t < window]
            return len(table[key]) >= limit

    def _note(self, table: dict, key: str) -> None:
        with self._lock:
            table[key].append(time.time())

    # ---- routes ----
    def install_routes(self, app: FastAPI) -> None:
        def ip(request: Request) -> str:
            return request.client.host if request.client else "?"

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
                return JSONResponse({"detail": "Wrong email or password."}, status_code=401)
            for k in keys:
                self._fails.pop(k, None)
            return self._cookie(JSONResponse({"ok": True, "must_change": bool(u.get("must_change"))}), request, u["email"])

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
            if not self.accounts.verify(email, str(body.get("current") or "")):
                raise HTTPException(403, "The current password is wrong.")
            try:
                self.accounts.set_password(email, str(body.get("new") or ""), must_change=False)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return {"ok": True}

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
                tok = self.accounts.make_reset(email)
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
STATE_COOKIE = "an_state"
ROLE_MAP = {"ANNOTATOR": "annotator", "ADMIN": "admin"}


class SchedulerAuth(CookieSessions):
    """Sign in through the scheduler (multitalker-recorder PR #8's Auth.js + Google): this server never sees a Google credential.

    GET /auth/login           -> a random `state` goes into a short cookie and the person is sent to
                                 {scheduler}/annotator/launch?return=<public-url>/auth/callback&state=...
    GET /auth/callback?token&state -> the scheduler sends them back with a short-lived HS256 token (tools.jwtlite) that
                                 carries the same state as `nonce`; it is accepted once, for this browser only, and only
                                 for the roles ANNOTATOR and ADMIN. Then a session cookie of our own starts.
    The callback address comes from --public-url, never from the request, and a return address that is not ours is never used.
    """
    login_url = "/auth/login"
    public_paths = ("/auth/login", "/auth/callback", "/auth/config")
    allowed_when_must_change = ()

    def __init__(self, settings, public_url: str, verifier=None):
        from tools.jwtlite import Verifier
        super().__init__()
        self.settings, self.public_url = settings, public_url.rstrip("/")
        self.verifier = verifier or Verifier(settings.secret, self.public_url)
        self._users: dict[str, User] = {}

    def resolve(self, request: Request) -> User | None:
        who = self._who(request)
        return self._users.get(who) if who else None

    def install_routes(self, app: FastAPI) -> None:
        from fastapi.responses import PlainTextResponse, RedirectResponse
        from urllib.parse import quote
        from tools.auth import CODE_RE
        from tools.jwtlite import Invalid
        import hashlib

        @app.get("/auth/config")
        def config():
            return {"reset": False}

        @app.get("/auth/login")
        def login(request: Request):
            state = secrets.token_urlsafe(24)
            resp = RedirectResponse(f"{self.settings.url}/annotator/launch?return={quote(self.public_url + '/auth/callback', safe='')}&state={state}")
            resp.set_cookie(STATE_COOKIE, state, max_age=600, httponly=True, samesite="lax", secure=self._secure(request), path="/auth")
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
            resp = RedirectResponse("/annotate")
            resp.delete_cookie(STATE_COOKIE, path="/auth")
            return self._cookie(resp, request, who)

        @app.post("/auth/logout")
        def logout(request: Request):
            self._end(request)
            resp = JSONResponse({"ok": True})
            resp.delete_cookie(COOKIE, path="/")
            return resp
