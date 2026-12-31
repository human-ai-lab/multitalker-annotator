"""The shared-server mode's rules: who may open which recording, and in which workspace their work is saved.

`Directory` is the offline stand-in for the scheduler: a JSON file (`--assignments FILE`) with the users' names and
annotator codes and the annotation assignments. The scheduler's own API (a later backend) returns the same shape, so
`Serve` does not care which one it was given.

    {"show_names": "admin",                         # who sees participants' real names: "admin" (default) or "all"
     "users": {"<scheduler user id>": {"name": "Aiko", "code": "r1",
                                       "also": ["ABC"]}},                # other ids this person was recorded under
     "assignments": [{"id": "a1", "session": "<recording folder>", "user": "<user id>",
                      "role": "primary" | "second", "pilot_id": "P1",     # pilot_id: pilot mode; absent: default mode
                      "due": "2026-12-31", "tasks": ["transcription"]}]}

The file is read again when it changes (`FileDirectory`), so a new assignment needs no restart.

Rules (each one is checked on every request, not only when the page lists sessions):
  - Conflict of interest: nobody opens a recording they spoke in (schedule.participants / a device's speaker_id). A person
    may have several ids: the scheduler's, and the three letters typed at the start of a manual recording (`also`).
  - With assignments configured (a file, or the scheduler: even while its list is empty) an annotator sees only their own;
    an admin sees every recording.
  - A write must say which annotator its page was opened as (`as`); a page opened as someone else gets 409 (Serve.bound).
  - The independent second annotation must be by someone other than the primary one (checked when the file loads).
  - Work never crosses annotators: default-mode text goes to transcript_<code>.json, pilot work to work_<code>.json,
    and no route reads another annotator's file.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path

from fastapi import HTTPException, Request

from tools import fsio
from tools.auth import CODE_RE, User
from tools.common import load_session
from tools.schedule_meta import spoke_in

log = logging.getLogger(__name__)
ASSIGN_ROLES = ("primary", "second")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def also_ids(v) -> tuple[str, ...]:
    """The extra ids of a person, from a list or one string; ValueError for anything else."""
    v = [v] if isinstance(v, str) else (v or [])
    if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v):
        raise ValueError('"also" must be a list of ids')
    return tuple(x.strip() for x in v if x.strip())


class Directory:
    error = ""   # why the newest list could not be used (the last good one is); shown to admins

    def __init__(self, doc: dict | None = None):
        doc = {} if doc is None else doc
        if not isinstance(doc, dict) or not isinstance(doc.get("users") or {}, dict) or not isinstance(doc.get("assignments") or [], list):
            raise SystemExit('The assignments must be one JSON object: {"users": {"<id>": {...}}, "assignments": [{...}]}.')
        self.show_names = doc.get("show_names", "admin")
        self.users: dict[str, dict] = {str(k): v for k, v in (doc.get("users") or {}).items()}
        self.assignments: list[dict] = list(doc.get("assignments") or [])
        for what, x in [*((f"user {k!r}", v) for k, v in self.users.items()), *((f"assignment {a!r}", a) for a in self.assignments)]:
            if not isinstance(x, dict):   # never skipped in silence: somebody would wait for a recording that does not come
                raise SystemExit(f"{what} must be an object, like the example in tools/serve.py.")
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
            if seen_codes.setdefault(code.lower(), uid) != uid:   # r1 and R1 are one file on a Mac or on Windows
                raise SystemExit(f"users {seen_codes[code.lower()]!r} and {uid!r} share the code {code!r}: their work files would collide.")
            try:
                also_ids(u.get("also"))
            except ValueError as e:
                raise SystemExit(f"user {uid!r}: {e}.")
        by_work: dict[tuple, dict] = {}
        seen_ids: set[str] = set()
        for i, a in enumerate(self.assignments):
            for k in ("id", "session", "user"):
                if not str(a.get(k) or ""):
                    raise SystemExit(f"assignment {a!r} has no {k!r}.")
            if a.get("role", "primary") not in ASSIGN_ROLES:
                raise SystemExit(f"assignment {a['id']!r}: role must be one of {ASSIGN_ROLES}.")
            if a.get("due") and not (isinstance(a["due"], str) and DATE_RE.fullmatch(a["due"])):
                raise SystemExit(f"assignment {a['id']!r}: due must be a date like \"2026-12-31\", not {a['due']!r}.")
            a = self.assignments[i] = {**a, "role": a.get("role", "primary"), **{k: str(a[k]) for k in ("id", "session", "user")}}
            if a["id"] in seen_ids:
                raise SystemExit(f"two assignments have the id {a['id']!r}: their progress would be counted as one.")
            seen_ids.add(a["id"])
            key = (a["session"], a.get("pilot_id") or "")
            roles = by_work.setdefault(key, {})
            who = self.code_of(a["user"])   # an assignment may name a person by id or by code: compare people, not spellings
            if a.get("pilot_id") and a["role"] in roles and self.code_of(roles[a["role"]]["user"]) != who:   # one final.json / final_b.json each;
                # on the default page every annotator has their own file, so several people may work on one recording
                raise SystemExit(f"{a['session']}: two different {a['role']} annotators (assignments {roles[a['role']]['id']!r} and {a['id']!r}).")
            roles[a["role"]] = a
        for (sess, _), roles in by_work.items():
            if "primary" in roles and "second" in roles and self.code_of(roles["primary"]["user"]) == self.code_of(roles["second"]["user"]):
                raise SystemExit(f"{sess}: {roles['primary']['user']!r} is both the primary and the independent second annotator; "
                                 "the second annotation must be by someone else.")

    @classmethod
    def load(cls, path: Path | None) -> "Directory":
        return FileDirectory(path) if path else cls()

    def fresh(self) -> None:
        """Called on every request: a list that can change (the file's, the scheduler's) brings itself up to date here."""

    def code_of(self, uid: str) -> str:
        return str(self.users.get(uid, {}).get("code") or uid)

    def name_of(self, uid: str) -> str:
        return str(self.users.get(uid, {}).get("name") or uid)

    def also_of(self, uid: str) -> tuple[str, ...]:
        return also_ids(self.users.get(uid, {}).get("also"))


class FileDirectory(Directory):
    """`--assignments FILE`, read again when the file changes (a restart would sign everyone out). A version that cannot be
    used is logged and shown to admins, and the last good one stays in force."""
    CHECK_EVERY = 2.0

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock, self._checked, self._seen = threading.Lock(), time.monotonic(), self._stamp()
        super().__init__(self._read())

    def _stamp(self):
        try:
            st = self.path.stat()
            return st.st_mtime_ns, st.st_size, st.st_ino
        except OSError:
            return None

    def _read(self) -> dict:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8-sig"))   # -sig: Windows editors start a file with a mark
        except (OSError, ValueError) as e:
            raise SystemExit(f"{self.path}: cannot read the assignments file ({e}).")
        return {**doc, "enforced": True} if isinstance(doc, dict) else doc   # a file was given: its list is the rule, even if empty

    def fresh(self) -> None:
        if time.monotonic() - self._checked < self.CHECK_EVERY or not self._lock.acquire(blocking=False):
            return
        try:
            self._checked, seen = time.monotonic(), self._stamp()
            if seen == self._seen:
                return
            self._seen = seen
            try:
                new = Directory(self._read())
            except SystemExit as e:
                self.error = f"The new version of the assignments file is not used, the last good one still is: {e}"
                log.error("%s", self.error)
                return
            self.users, self.assignments, self.show_names, self.error = new.users, new.assignments, new.show_names, ""
            log.info("assignments read again: %d for %d people", len(new.assignments), len(new.users))
        finally:
            self._lock.release()


def _is_file(f: Path) -> bool:
    try:
        return f.is_file()
    except OSError:      # in a folder we may not enter (Python 3.14 says False itself)
        return False


class Serve:
    def __init__(self, auth, directory: Directory, pilot_dir: Path | None = None, progress=None):
        self.auth, self.dir, self.pilot_dir, self.progress = auth, directory, pilot_dir, progress

    def note(self, user: User, sid: str, **kw) -> bool:
        """Record progress on this user's assignment of this recording (nothing if there is none, or no progress store).
        False when it could not be written. That is logged and never raised: the work itself is already on disk by now, and
        an error would make the page save it again and again."""
        try:
            if self.progress:
                self.progress.record(self.assignment(user, sid), **kw)
            return True
        except (OSError, fsio.Unreadable) as e:
            log.error("progress of %s on %s was not recorded: %s", user.code, sid, e)
            return False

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

    def ids(self, user: User) -> set[str]:
        """Every id this person may be recorded under: their own, the extra ones (`also`) of their account and of the
        directory, and the directory's id for their code (an account made without --id only has its code)."""
        out = {user.id, *user.also}
        for uid in self.dir.users:
            if uid == user.id or self.dir.code_of(uid) == user.code:
                out |= {uid, *self.dir.also_of(uid)}
        return out

    def refusal(self, user: User, sid: str, meta: dict) -> tuple[int, str] | None:
        """(status, why) if this user may not open this recording; None if they may."""
        if spoke_in(meta, self.ids(user)):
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

    def called(self, who: str) -> tuple[str, str]:
        """(code, name) of the annotator an assignment names, for the admins' report: the code is the one their files carry."""
        u, name = self._person(who), self.dir.name_of(who)
        return (u.code if u else self.dir.code_of(who)), (name if name != who else (u and u.name) or who)

    # ---- is the setup right? ----
    def _person(self, who: str) -> User | None:
        """The annotator an assignment names (by id or code), None if nobody could ever sign in as them. With the scheduler's
        sign-in anybody may, so there a name nobody knows is not a mistake."""
        code = self.dir.code_of(who)
        if not hasattr(self.auth, "people"):
            return User(who, code, self.dir.name_of(who))
        return next((u for u in self.auth.people() if u.id == who or u.code == code), None)

    def warnings(self, rec: Path) -> list[str]:
        """What in the setup keeps somebody from working, or hands a recording to the wrong person. Printed at startup and
        shown in the admins' report; it never stops the server."""
        out = [self.dir.error] if self.dir.error else []
        for a in self.dir.assignments:
            what = f"Assignment {a['id']} ({a['session']} for {a['user']})"
            u = self._person(a["user"])
            if u is None:
                out.append(f"{what}: no account has this id or code.")
            elif self.dir.users.get(u.id, {}).get("code") and self.dir.code_of(u.id) != u.code:
                out.append(f"{what}: the account's code is {u.code}, but the assignments say {self.dir.code_of(u.id)}. Files are named after the account's.")
            sdir = rec / a["session"]
            try:
                meta = load_session(sdir)
                refused = bool(u) and spoke_in(meta, self.ids(u))
            except (FileNotFoundError, NotADirectoryError):
                out.append(f"{what}: there is no recording folder of this name.")
                continue
            except (OSError, ValueError, AttributeError, TypeError) as e:
                out.append(f"{what}: its session.json cannot be read ({e}).")
                continue
            if refused:
                out.append(f"{what}: this person spoke in the recording, so they cannot open it. Give it to somebody else.")
            if u and u.id != u.code:   # they worked before they were given a code: that work is not on their page any more
                out += [f"{what}: {f.relative_to(rec)} was written before this person had the code {u.code}. To get it back, rename it to "
                        f"transcript_{u.code}.json." for f in (d / f"transcript_{u.id}.json" for d in (sdir, sdir / "aligned")) if _is_file(f)]
            if a.get("pilot_id"):
                if self.pilot_dir is None:
                    out.append(f"{what}: it is for the pilot, but the server runs without --pilot.")
                elif not CODE_RE.fullmatch(str(a["pilot_id"])):
                    out.append(f"{what}: {a['pilot_id']!r} is not a valid pilot id.")
                elif not _is_file(self.pilot_dir / str(a["pilot_id"]) / "vad.json"):
                    out.append(f"{what}: {self.pilot_dir / str(a['pilot_id']) / 'vad.json'} is missing.")
        return out
