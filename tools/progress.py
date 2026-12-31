"""How far each annotator is with each assignment: kept here, and reported to the scheduler when one is configured.

State is one JSON file (<state>/progress.json) keyed by assignment id: status (assigned | in_progress | done), the counts
of segments and of those with text, minutes logged in the pilot's timer, the page's revision, and when it last changed.
Reporting is latest-wins: the scheduler is sent the newest state of an assignment, retried every 60 s while it is
unreachable, so a lost connection loses nothing and a long outage does not queue a thousand saves.
Only counts and status leave this machine, never a transcript.

The file is bookkeeping, and the transcripts do not depend on it. So a damaged one repairs itself: it is put aside
(progress.json.corrupt-<time>) and the newest readable backup takes its place, instead of waiting for somebody.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path

from tools import fsio
from tools.common import in_range

log = logging.getLogger(__name__)
STATUSES = ("assigned", "in_progress", "done")
RETRY_EVERY = 60


@in_range
def parse_progress(doc: dict) -> dict:
    """progress.json: assignment id -> its state. ValueError or TypeError if its shape is wrong."""
    for p in doc.values():
        if not isinstance(p, dict) or p.get("status") not in STATUSES:
            raise ValueError("an entry is not an assignment's progress")
        for k in ("segments", "done", "minutes", "rev", "sent", "updated"):
            if not math.isfinite(p.get(k) or 0):      # TypeError for a text
                raise ValueError(f"{k!r} is not a usable number")
    return doc


class Progress:
    def __init__(self, state: Path, client=None):
        self.path = Path(state) / "progress.json"
        self.client = client
        self._lock = threading.Lock()
        self.wake = threading.Event()
        self._thread = None

    # ---- file ----
    def _load(self) -> dict:
        """The recorded state. fsio.Unreadable only when the system will not let us read the file: then it stays as it is."""
        for _ in range(2):
            try:
                doc = fsio.read_doc(self.path) or {}
                try:
                    return parse_progress(doc)
                except (ValueError, TypeError) as e:
                    raise fsio.Unreadable(fsio.describe(self.path, e, ""))
            except fsio.Unreadable as e:
                if not e.damaged:
                    raise
                log.error("%s", e)
            try:
                log.error("%s", fsio.recover(self.path, parse_progress))
            except SystemExit:
                log.error("No usable backup: the progress counts start again. The old file is kept as %s.", fsio.set_aside(self.path).name)
        return {}

    def _save(self, doc: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fsio.write_atomic(self.path, json.dumps(doc, indent=1), backup=True, valid=parse_progress)

    def get(self, aid: str) -> dict:
        with self._lock:
            return dict(self._load().get(aid) or {})

    def all(self) -> dict:
        with self._lock:
            return self._load()

    # ---- recording ----
    def record(self, a: dict | None, *, segments: int | None = None, done: int | None = None, minutes: float = 0.0,
               rev: int | None = None, status: str | None = None) -> None:
        """Update this assignment's progress. `status` set explicitly (done / in_progress) wins; otherwise any work moves it
        from assigned to in_progress and leaves a finished one finished."""
        if not a:
            return
        if status is not None and status not in STATUSES:
            raise ValueError(status)
        aid = str(a["id"])
        with self._lock:
            doc = self._load()
            cur = doc.get(aid) or {"status": "assigned", "segments": 0, "done": 0, "minutes": 0.0, "rev": 0, "sent": 0}
            if segments is not None:
                cur["segments"] = int(segments)
            if done is not None:
                cur["done"] = int(done)
            if rev is not None:
                cur["rev"] = int(rev)
            cur["minutes"] = round(float(cur["minutes"]) + float(minutes), 2)
            worked = bool(minutes) or bool(segments) or bool(done)
            cur["status"] = status or (cur["status"] if cur["status"] == "done" else "in_progress" if worked else cur["status"])
            cur["updated"] = time.time()
            cur["conflict"] = False   # new work is worth another try after a refusal
            cur["user"] = a.get("user")
            doc[aid] = cur
            self._save(doc)
        self.wake.set()

    # ---- reporting ----
    def pending(self) -> list[tuple[str, dict]]:
        return [(aid, p) for aid, p in self.all().items() if p.get("updated", 0) > p.get("sent", 0) and not p.get("conflict")]

    def flush(self) -> None:
        """Send the newest state of every changed assignment. 400/404/409: the scheduler will not take it (kept, marked, and
        sent again only after a newer change). Anything else (401: the token is wrong; 5xx) is logged and tried again later."""
        if not self.client:
            return
        for aid, p in self.pending():
            body = {"status": p["status"].upper(), "segments": p["segments"], "done": p["done"], "minutes": p["minutes"], "rev": p["rev"]}
            try:
                code = self.client.progress(aid, body)
            except OSError:
                return   # offline: the rest would fail too; try again at the next interval
            with self._lock:
                doc = self._load()
                cur = doc.get(aid)
                if not cur:
                    continue
                if code == 200:
                    cur.update(sent=p["updated"], conflict=False)
                    cur.pop("error", None)
                elif code in (400, 404, 409):   # what was refused is this state: work recorded in the meantime is still to be sent
                    cur.update(sent=p["updated"], conflict=cur.get("updated") == p["updated"], error=code)
                    log.warning("scheduler refused the progress of assignment %s (HTTP %s)", aid, code)
                else:
                    cur["error"] = code
                    log.warning("progress of assignment %s not sent (HTTP %s); will retry", aid, code)
                doc[aid] = cur
                self._save(doc)

    def start(self) -> None:
        if not self.client or self._thread:
            return

        def loop():
            while True:
                self.wake.clear()
                try:
                    self.flush()
                except Exception:
                    log.exception("progress sync failed")
                self.wake.wait(RETRY_EVERY)
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
