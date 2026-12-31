"""The annotator's side of the scheduler integration (multitalker-recorder PR #8's schedule_manager, plus the endpoints
proposed in the comment on that PR). Only metadata crosses the network: ids, names, assignments, counts. Never audio,
never transcript text.

    GET  /api/annotator/assignments            -> {"assignments": [{id, sessionId, userId, role: PRIMARY|SECOND, pilotId?,
                                                                     tasks?, dueAt?, status}]}
    GET  /api/annotator/users?ids=a,b          -> {"users": [{id, name, code?}]}
    POST /api/annotator/assignments/{id}/progress   {status, segments, done, minutes, rev}   -> {"ok": true}
    GET  {url}/annotator/launch?return=&state=      the sign-in hand-off (tools.login.SchedulerAuth)

Only the last one exists in the scheduler so far (recorder repo, schedule_manager/src/lib/annotator.ts). Until the others do,
run `--auth scheduler --assignments FILE`: people sign in through the scheduler, and who annotates what comes from the file.

Settings come from environment variables or <state>/scheduler.json (chmod 600), never a command line:
  ANNOTATOR_SCHEDULE_URL, ANNOTATOR_API_TOKEN (bearer, >= 32; not needed with --assignments), ANNOTATOR_AUTH_SECRET
  (signs the sign-in token, >= 32, and different from the API token).
The pattern is the recorder's schedule.py: https (or loopback) only, no redirects (never forward the bearer token), short
timeouts, the last good answer cached on disk so a lost connection does not stop the work.
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from tools import fsio
from tools.common import load_session
from tools.serve import DATE_RE, Directory

log = logging.getLogger(__name__)
LOOPBACK = ("localhost", "127.0.0.1", "::1")
REFRESH_EVERY = 60
BATCH = 100


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


@dataclass(frozen=True)
class Settings:
    url: str
    token: str
    secret: str

    def __repr__(self) -> str:
        return f"Settings({self.url})"


def load_settings(state: Path, environ=os.environ, need_token: bool = True) -> Settings | None:
    raw = {}
    if environ.get("ANNOTATOR_SCHEDULE_URL"):
        raw = {"url": environ.get("ANNOTATOR_SCHEDULE_URL"), "token": environ.get("ANNOTATOR_API_TOKEN", ""), "secret": environ.get("ANNOTATOR_AUTH_SECRET", "")}
    else:
        f = Path(state) / "scheduler.json"
        if not f.is_file():
            return None
        if f.stat().st_mode & (stat.S_IRGRP | stat.S_IROTH):
            raise SystemExit(f"{f} holds secrets and is readable by others: chmod 600 {f}")
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SystemExit(f"{f}: cannot read ({e}).")
    url, token, secret = str(raw.get("url") or "").rstrip("/"), str(raw.get("token") or ""), str(raw.get("secret") or "")
    u = urlsplit(url)
    if not (u.hostname and (u.scheme == "https" or (u.scheme == "http" and u.hostname in LOOPBACK))):
        raise SystemExit("The scheduler URL must be https (http only for localhost).")
    if len(secret) < 32 or (need_token and len(token) < 32) or token == secret:
        raise SystemExit("The scheduler's API token and sign-in secret must each be 32+ characters, and different from each other." if need_token
                         else "The scheduler's sign-in secret must be 32+ characters, and different from the API token.")
    return Settings(url, token, secret)


def urllib_transport(settings: Settings):
    """(status, answer) of one call. OSError: the scheduler was not reached. An answer that is not a JSON object (a proxy's
    error page, a sign-in page) counts as 502, whatever status it came with: it is not the scheduler's word."""
    opener = build_opener(NoRedirect())

    def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        req = Request(settings.url + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                      headers={"Authorization": "Bearer " + settings.token, "Content-Type": "application/json"})
        try:
            with opener.open(req, timeout=6) as r:
                doc = json.load(r)
                return (r.status, doc) if isinstance(doc, dict) else (502, {})
        except HTTPError as e:
            e.close()
            return e.code, {}
        except ValueError:
            return 502, {}
        except http.client.HTTPException as e:   # cut off half way, or not HTTP at all: not an OSError by itself
            raise OSError(f"{type(e).__name__}: {e}") from e
    return call


class Client:
    """Calls the scheduler through `transport(method, path, body) -> (status, json)`; raises OSError when unreachable."""

    def __init__(self, transport):
        self.transport = transport

    def assignments(self) -> list[dict]:
        status, doc = self.transport("GET", "/api/annotator/assignments", None)
        if status == 404:
            raise OSError("this scheduler does not hand out assignments yet (HTTP 404): start with --assignments FILE")
        if status != 200 or not isinstance(doc.get("assignments"), list):
            raise OSError(f"assignments: HTTP {status}")
        return [a for a in doc["assignments"] if isinstance(a, dict)]

    def users(self, ids: list[str]) -> list[dict]:
        out = []
        for i in range(0, len(ids), BATCH):
            status, doc = self.transport("GET", "/api/annotator/users?ids=" + ",".join(quote(x, safe="") for x in ids[i:i + BATCH]), None)
            if status != 200 or not isinstance(doc.get("users"), list):
                raise OSError(f"users: HTTP {status}")
            out += [u for u in doc["users"] if isinstance(u, dict) and u.get("id")]
        return out

    def progress(self, assignment_id: str, body: dict) -> int:
        return self.transport("POST", f"/api/annotator/assignments/{quote(assignment_id, safe='')}/progress", body)[0]


def to_local(a: dict, folders: dict[str, str]) -> dict | None:
    """One scheduler assignment as the annotator's own shape (tools.serve.Directory), or None if it cannot be placed:
    sessionId is the scheduler's id, found in a recording's session.json under schedule.sessionId."""
    folder = a.get("folder") or folders.get(str(a.get("sessionId") or ""))
    role = str(a.get("role") or "PRIMARY").lower()
    if not (a.get("id") and folder and a.get("userId")) or role not in ("primary", "second"):
        return None
    if str(a.get("status") or "").upper() == "CANCELLED":
        return None
    return {"id": str(a["id"]), "session": folder, "user": str(a["userId"]), "role": role,
            **({"pilot_id": str(a["pilotId"])} if a.get("pilotId") else {}),
            **({"due": str(a["dueAt"])[:10]} if DATE_RE.match(str(a.get("dueAt") or "")) else {}), **({"tasks": a["tasks"]} if a.get("tasks") else {})}


class SchedulerDirectory(Directory):
    """Users and assignments from the scheduler, refreshed in the background every REFRESH_EVERY seconds. The last good
    answer is kept on disk and in memory, so a lost connection or a bad answer never empties the page."""

    def __init__(self, client: Client, rec: Path, state: Path, show_names: str = "admin", background: bool = True):
        super().__init__({"show_names": show_names, "enforced": True})   # the scheduler decides who sees what, even while its list is empty
        self.client, self.rec, self.cache = client, Path(rec), Path(state) / "scheduler-cache.json"
        self.show_names, self.background = show_names, background
        self.fetched = 0.0
        self.error = ""
        self._busy = threading.Lock()
        try:
            doc = fsio.read_doc(self.cache, "")
        except fsio.Unreadable:
            doc = None
        if doc:
            try:
                self._adopt(doc)
            except SystemExit:
                pass   # a cache that no longer passes the checks is as good as none
        self.refresh()

    def _adopt(self, doc: dict) -> None:
        fresh = Directory({"show_names": self.show_names, "users": doc.get("users"), "assignments": doc.get("assignments")})   # validates
        self.users, self.assignments = fresh.users, fresh.assignments

    def _folders(self) -> tuple[dict[str, str], set[str]]:
        """schedule.sessionId -> recording folder, and every id that spoke in a recording (their names are needed)."""
        folders, people = {}, set()
        for sdir in sorted(self.rec.iterdir()) if self.rec.is_dir() else []:
            try:
                meta = load_session(sdir)
            except (OSError, ValueError):
                continue
            sch = meta.get("schedule") if isinstance(meta, dict) else None
            if isinstance(sch, dict) and sch.get("sessionId"):
                folders[str(sch["sessionId"])] = sdir.name
                people |= {str(p) for p in sch.get("participants") or []}
        return folders, people

    def refresh(self) -> bool:
        if not self._busy.acquire(blocking=False):
            return False
        try:
            folders, people = self._folders()
            assigns = self.client.assignments()
            local = [x for x in (to_local(a, folders) for a in assigns) if x]
            ids = sorted({x["user"] for x in local} | people)
            users = {u["id"]: {k: u[k] for k in ("name", "code") if u.get(k)} for u in self.client.users(ids)} if ids else {}
            doc = {"users": users, "assignments": local}
            self._adopt(doc)   # SystemExit on an inconsistent answer (e.g. the same person primary and second): keep the old one
            self.error = ""
            try:   # the cache is a convenience for the next start; failing to write it is not the scheduler's fault
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                fsio.write_atomic(self.cache, json.dumps(doc, indent=1), backup=False)
            except OSError as e:
                log.warning("could not write %s: %s", self.cache, e)
            return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError, SystemExit) as e:   # the last three: an answer of another shape
            self.error = str(e) or type(e).__name__
            log.warning("scheduler refresh failed, keeping the last answer: %s", self.error)
            return False
        finally:
            self.fetched = time.time()
            self._busy.release()

    def fresh(self) -> None:
        if time.time() - self.fetched < REFRESH_EVERY:
            return
        self.fetched = time.time()   # one try per interval, whatever happens
        if self.background:
            threading.Thread(target=self.refresh, daemon=True).start()
        else:
            self.refresh()
