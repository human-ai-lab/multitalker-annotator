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


class AccountsAuth:
    login_url = "/auth/login"
    public_paths = ("/auth/login", "/auth/config", "/auth/forgot", "/auth/reset")
    allowed_when_must_change = ("/auth/me", "/auth/password", "/auth/logout")

    def __init__(self, accounts: Accounts, smtp: mailer.Smtp | None = None, public_url: str = "",
                 send: Callable[[mailer.Smtp, str, str, str], None] = mailer.send, background: bool = True):
        self.accounts, self.smtp, self.public_url = accounts, smtp, public_url.rstrip("/")
        self.send, self.background = send, background
        self._sessions: dict[str, dict] = {}
        self._fails: dict[str, list[float]] = defaultdict(list)
        self._asked: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    @property
    def reset_enabled(self) -> bool:
        return bool(self.smtp and self.public_url)

    # ---- who ----
    def resolve(self, request: Request) -> User | None:
        tok = request.cookies.get(COOKIE)
        if not tok:
            return None
        key = _token_hash(tok)
        with self._lock:
            s = self._sessions.get(key)
            if s and s["exp"] < time.time():
                self._sessions.pop(key, None)
                s = None
        u = self.accounts.get(s["email"]) if s else None   # looked up each time: a removed or changed account takes effect at once
        if not u:
            return None
        return User(u["id"], u["code"], u["name"], u["role"], must_change=bool(u.get("must_change")))

    def _start(self, email: str) -> str:
        tok = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[_token_hash(tok)] = {"email": email, "exp": time.time() + SESSION_TTL}
        return tok

    def _end_all(self, email: str) -> None:
        with self._lock:
            for k in [k for k, s in self._sessions.items() if s["email"] == email]:
                del self._sessions[k]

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
        def https(request: Request) -> bool:
            return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"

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
            resp = JSONResponse({"ok": True, "must_change": bool(u.get("must_change"))})
            resp.set_cookie(COOKIE, self._start(u["email"]), max_age=SESSION_TTL, httponly=True, samesite="lax", secure=https(request), path="/")
            return resp

        @app.post("/auth/logout")
        def logout(request: Request):
            tok = request.cookies.get(COOKIE)
            if tok:
                with self._lock:
                    self._sessions.pop(_token_hash(tok), None)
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
