"""A stand-in for the scheduler (multitalker-recorder PR #8) with the endpoints proposed in the comment on that PR, so the
annotator's scheduler integration can be built, tried by hand and tested without the real app.

    python -m tools.stub_scheduler --data stub.json --state .annotator --public-url http://127.0.0.1:8765 [--port 3000]
    python -m tools.annotate <recordings> --serve --auth scheduler --state .annotator --public-url http://127.0.0.1:8765

It writes <state>/scheduler.json (chmod 600) with a fresh API token and signing secret, so the annotator finds it. Instead of
Google it shows a page where you pick which user you are ("sign in as"). Data file:

    {"users": [{"id": "u1", "name": "Aiko", "email": "aiko@example.org", "role": "ANNOTATOR", "code": "r1"}],
     "assignments": [{"id": "a1", "sessionId": "<schedule.sessionId>", "userId": "u1", "role": "PRIMARY",
                      "dueAt": "2026-12-31T00:00:00Z", "pilotId": "P1", "status": "ASSIGNED"}]}

It is for trying the annotator, never for real use: anybody who can reach it can sign in as anybody.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import time
from html import escape
from pathlib import Path
from urllib.parse import quote

import uvicorn
from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse

from tools import jwtlite


def make_app(users: list[dict], assignments: list[dict], token: str, secret: str, public_url: str) -> FastAPI:
    """`public_url` is the annotator's address: the only place a sign-in may return to, and the token's audience."""
    app = FastAPI()
    app.state.users = {u["id"]: u for u in users}
    app.state.assignments = list(assignments)
    app.state.progress = []   # [(assignment id, body)]: what the annotator reported
    app.state.fail = 0        # when set, the API answers with this status (to watch the annotator retry)
    callback = public_url.rstrip("/") + "/auth/callback"

    def bearer(authorization: str | None) -> None:
        if not authorization or not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "bad token")
        if app.state.fail:
            raise HTTPException(app.state.fail, "stub failure")

    @app.get("/annotator/launch")
    def launch(state: str = "", return_to: str = Query("", alias="return"), as_user: str = Query("", alias="as")):
        if return_to != callback:   # the real one checks the return address against an allowlist
            raise HTTPException(400, "return address not allowed")
        u = app.state.users.get(as_user)
        if not u:
            rows = "".join(f'<li><a href="/annotator/launch?return={quote(return_to, safe="")}&state={quote(state, safe="")}&as={quote(x["id"], safe="")}">'
                           f'{escape(x.get("name") or x["id"])}</a> <small>{escape(x.get("role", "ANNOTATOR"))}</small></li>' for x in app.state.users.values())
            return HTMLResponse(f"<h1>Stub scheduler</h1><p>Sign in as:</p><ul>{rows}</ul>")
        now = time.time()
        tok = jwtlite.sign({"sub": u["id"], "email": u.get("email", ""), "name": u.get("name", ""), "role": u.get("role", "ANNOTATOR"),
                            **({"code": u["code"]} if u.get("code") else {}), "aud": public_url.rstrip("/"), "iat": now, "exp": now + 45,
                            "jti": secrets.token_hex(8), "nonce": state}, secret)
        return RedirectResponse(f"{callback}?token={quote(tok, safe='')}&state={quote(state, safe='')}")

    @app.get("/api/annotator/assignments")
    def assignments_(authorization: str | None = Header(None)):
        bearer(authorization)
        return {"assignments": app.state.assignments}

    @app.get("/api/annotator/users")
    def users_(ids: str = "", authorization: str | None = Header(None)):
        bearer(authorization)
        want = [i for i in ids.split(",") if i]
        return {"users": [{k: u[k] for k in ("id", "name", "code") if u.get(k)} for i in want if (u := app.state.users.get(i))]}

    @app.post("/api/annotator/assignments/{aid}/progress")
    def progress(aid: str, body: dict = Body(...), authorization: str | None = Header(None)):
        bearer(authorization)
        if not any(a["id"] == aid for a in app.state.assignments):
            raise HTTPException(404, "no such assignment")
        app.state.progress.append((aid, body))
        return {"ok": True}

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="A stand-in scheduler for trying the annotator.")
    ap.add_argument("--data", type=Path, required=True, help="users and assignments (see the module doc)")
    ap.add_argument("--state", type=Path, default=Path(".annotator"), help="where to write scheduler.json for the annotator")
    ap.add_argument("--public-url", required=True, help="the annotator's address (where sign-ins return to)")
    ap.add_argument("--port", type=int, default=3000)
    args = ap.parse_args()
    doc = json.loads(args.data.read_text(encoding="utf-8"))
    token, secret = secrets.token_hex(32), secrets.token_hex(32)
    args.state.mkdir(parents=True, exist_ok=True)
    conf = args.state / "scheduler.json"
    fd = os.open(conf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"url": f"http://127.0.0.1:{args.port}", "token": token, "secret": secret}, f)
    print(f"\n  Stub scheduler on http://127.0.0.1:{args.port}  (settings written to {conf})\n")
    uvicorn.run(make_app(doc.get("users", []), doc.get("assignments", []), token, secret, args.public_url),
                host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
