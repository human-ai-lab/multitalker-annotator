"""The shared-server mode's rules: who may open which recording, and in which workspace their work is saved.

`Directory` is the offline stand-in for the scheduler: a JSON file (`--assignments FILE`) with the users' names and
annotator codes and the annotation assignments. The scheduler's own API (a later backend) returns the same shape, so
`Serve` does not care which one it was given.

    {"show_names": "admin",                         # who sees participants' real names: "admin" (default) or "all"
     "users": {"<scheduler user id>": {"name": "Aiko", "code": "r1"}},
     "assignments": [{"id": "a1", "session": "<recording folder>", "user": "<user id>",
                      "role": "primary" | "second", "pilot_id": "P1",     # pilot_id: pilot mode; absent: default mode
                      "due": "2026-12-31", "tasks": ["transcription"]}]}

Rules (each one is checked on every request, not only when the page lists sessions):
  - Conflict of interest: nobody opens a recording they spoke in (schedule.participants / a device's speaker_id).
  - With assignments configured (a file, or the scheduler: even while its list is empty) an annotator sees only their own;
    an admin sees every recording.
  - A write must say which annotator its page was opened as (`as`); a page opened as someone else gets 409 (Serve.bound).
  - The independent second annotation must be by someone other than the primary one (checked when the file loads).
  - Work never crosses annotators: default-mode text goes to transcript_<code>.json, pilot work to work_<code>.json,
    and no route reads another annotator's file.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import HTTPException, Request

from tools.auth import CODE_RE, User
from tools.schedule_meta import spoke_in

ASSIGN_ROLES = ("primary", "second")


class Directory:
    def __init__(self, doc: dict | None = None):
        doc = doc or {}
        self.show_names = doc.get("show_names", "admin")
        self.users: dict[str, dict] = {str(k): v for k, v in (doc.get("users") or {}).items() if isinstance(v, dict)}
        self.assignments: list[dict] = [a for a in (doc.get("assignments") or []) if isinstance(a, dict)]
        # Whether annotators are limited to their own assignments is decided by the setup, not by the list's length: an
        # assignments file or the scheduler that has (for now) no assignments for anyone means nobody may open anything.
        self.enforced = bool(doc.get("enforced")) or bool(self.assignments)
        if self.show_names not in ("admin", "all"):
            raise SystemExit(f'"show_names" must be "admin" or "all", not {self.show_names!r}.')
        seen_codes: dict[str, str] = {}
        for uid, u in self.users.items():
            code = str(u.get("code") or uid)
            if not CODE_RE.fullmatch(code):
                raise SystemExit(f"user {uid!r}: code {code!r} must be at most 32 letters, digits, - and _.")
            if seen_codes.setdefault(code, uid) != uid:
                raise SystemExit(f"users {seen_codes[code]!r} and {uid!r} share the code {code!r}: their work files would collide.")
        by_work: dict[tuple, dict] = {}
        for a in self.assignments:
            for k in ("id", "session", "user"):
                if not str(a.get(k) or ""):
                    raise SystemExit(f"assignment {a!r} has no {k!r}.")
            if a.get("role", "primary") not in ASSIGN_ROLES:
                raise SystemExit(f"assignment {a['id']!r}: role must be one of {ASSIGN_ROLES}.")
            a["role"] = a.get("role", "primary")
            key = (a["session"], a.get("pilot_id") or "")
            roles = by_work.setdefault(key, {})
            if a.get("pilot_id") and a["role"] in roles and roles[a["role"]]["user"] != a["user"]:   # one final.json / final_b.json each;
                # on the default page every annotator has their own file, so several people may work on one recording
                raise SystemExit(f"{a['session']}: two different {a['role']} annotators (assignments {roles[a['role']]['id']!r} and {a['id']!r}).")
            roles[a["role"]] = a
        for (sess, _), roles in by_work.items():
            if "primary" in roles and "second" in roles and roles["primary"]["user"] == roles["second"]["user"]:
                raise SystemExit(f"{sess}: {roles['primary']['user']!r} is both the primary and the independent second annotator; "
                                 "the second annotation must be by someone else.")

    @classmethod
    def load(cls, path: Path | None) -> "Directory":
        if path is None:
            return cls()
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            return cls({**doc, "enforced": True} if isinstance(doc, dict) else doc)   # a file was given: its list is the rule, even if empty
        except (OSError, ValueError) as e:
            raise SystemExit(f"{path}: cannot read the assignments file ({e}).")

    def fresh(self) -> None:
        """Called on every request. The file-based directory never changes; the scheduler's refreshes itself here."""

    def code_of(self, uid: str) -> str:
        return str(self.users.get(uid, {}).get("code") or uid)

    def name_of(self, uid: str) -> str:
        return str(self.users.get(uid, {}).get("name") or uid)


class Serve:
    def __init__(self, auth, directory: Directory, pilot_dir: Path | None = None, progress=None):
        self.auth, self.dir, self.pilot_dir, self.progress = auth, directory, pilot_dir, progress

    def note(self, user: User, sid: str, **kw) -> None:
        """Record progress on this user's assignment of this recording (nothing if there is none, or no progress store)."""
        if self.progress:
            self.progress.record(self.assignment(user, sid), **kw)

    # ---- who ----
    def user(self, request: Request) -> User:
        self.dir.fresh()
        u = getattr(request.state, "user", None)
        if u is None:
            raise HTTPException(401, "sign in first")
        return u

    def stem(self, user: User) -> str:
        """Default-mode transcript file name (without .json/.tsv): one per annotator."""
        return f"transcript_{user.code}"

    def bound(self, request: Request, body: dict) -> None:
        """Refuse a write made by a page that was loaded as someone else (another tab signed out and in as a different
        annotator): the cookie is the new user's, the content is the old one's. Checked before anything is written."""
        user = self.user(request)
        if body.get("as") != user.code:
            raise HTTPException(409, {"reason": "other_user", "message": "This page was opened as a different annotator than the one signed in now. Nothing was saved; reload the page."})

    # ---- which recordings ----
    def mine(self, user: User, sid: str) -> list[dict]:
        return [a for a in self.dir.assignments if a["session"] == sid and (a["user"] == user.id or self.dir.code_of(a["user"]) == user.code)]

    def assignments_for(self, user: User) -> list[dict]:
        if user.admin:
            return list(self.dir.assignments)
        return [a for a in self.dir.assignments if a["user"] == user.id or self.dir.code_of(a["user"]) == user.code]

    def refusal(self, user: User, sid: str, meta: dict) -> tuple[int, str] | None:
        """(status, why) if this user may not open this recording; None if they may."""
        if spoke_in(meta, user.id):
            return 403, "You took part in this recording, so you cannot annotate it."
        if self.dir.enforced and not user.admin and not self.mine(user, sid):
            return 404, ""   # not theirs: the same answer as a recording that does not exist
        return None

    def check(self, user: User, sid: str, meta: dict) -> None:
        bad = self.refusal(user, sid, meta)
        if bad:
            raise HTTPException(*bad)

    def assignment(self, user: User, sid: str) -> dict | None:
        """The assignment this user works on in this recording (a pilot one first), or None."""
        mine = self.mine(user, sid)
        return next((a for a in mine if a.get("pilot_id")), mine[0] if mine else None)

    def pilot_for(self, user: User, sid: str, rec: Path):
        """The pilot workspace of this user in this recording, or None for default mode."""
        from tools import pilot as pilot_mod
        a = self.assignment(user, sid)
        if not a or not a.get("pilot_id"):
            return None
        if self.pilot_dir is None:
            raise HTTPException(409, "This assignment is for the pilot, but the server was started without --pilot.")
        if not CODE_RE.fullmatch(str(a["pilot_id"])):
            raise HTTPException(409, f"pilot id {a['pilot_id']!r} is not a valid id.")
        return pilot_mod.Pilot(self.pilot_dir, a["pilot_id"], user.code, a["role"] == "second", sid, rec / sid)

    # ---- names ----
    def label(self, user: User, meta: dict, key: str) -> str:
        """What the page calls a speaker. The saved transcript always keeps the id; real names are shown only to the
        people `show_names` allows, everyone else sees the device label."""
        sid = meta["devices"].get(key, {}).get("speaker_id") or ""
        if sid and sid in self.dir.users:
            return self.dir.name_of(sid) if (user.admin or self.dir.show_names == "all") else key
        if sid and isinstance(meta.get("schedule"), dict):   # scheduled recording: speaker ids are opaque user ids
            return key
        return sid or key   # a manual recording: the speaker id is whatever the operator typed, as before
