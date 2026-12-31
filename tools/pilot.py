"""Pilot mode of the transcription page: the three annotation tasks of the HAI001 pilot
(segmentation review, transcription, qa) on top of the files `python -m corpus` reads.

    python -m tools.annotate recordings/<session> --pilot PILOT --pilot-id P1 --annotator r1
    python -m tools.annotate recordings/<session> --pilot PILOT --pilot-id P2 --annotator r2 --second

Layout (what `python -m corpus pilot-report PILOT` expects):

    PILOT/timelog.csv        annotator,session_id,task,minutes,note,role   (appended by the page's timer;
                             role: primary, or independent for a --second run)
    PILOT/P1/vad.json        IN   `corpus vad session.json -o ...`: segments + vad.flag, and the session metadata
    PILOT/P1/draft.json      IN   ASR first draft on the merged turns, made BEFORE any edit. Never written here.
    PILOT/P1/work_r1.json    the annotator's working state (one file per annotator, so r2 never sees r1's work)
    PILOT/P1/final.json      OUT  r1's segments as session JSON (`--second`: final_b.json, for the agreement)

The working segments are turns: the draft's turns, or, without a draft, the VAD segments of one speaker
joined across gaps of up to MERGE_GAP_S (the protocol's turn rule). A turn is flagged when any VAD segment
inside it was flagged crosstalk_suspect; that flagged turn is what the review queue shows.

Turns and speech are kept apart. A turn is the unit that gets text and may contain short pauses; the speech is the
VAD segments, corrected, and is stored per device in the work file (`speech`) and exported as the top-level `speech`
list. overlap / overlap_with of a turn are derived from those intervals with corpus.overlap, so a speaker talking
entirely inside another speaker's pause gives no overlap. `segments` stay the turns, which is what `corpus validate`
reads; it recomputes overlap from the turns' edges, so QA (qa()) checks the flags against `speech` itself.

Nothing is invented on export: no emotion (none of the three tasks asks for one), and the language is always "ja".
`metadata.annotation` says who wrote the file (annotator and role).

The primary and the independent second annotation never mix: work_<annotator>.json records its role, the exports are
stamped, and a run that would resume or overwrite another annotator's (or the other role's) file refuses. On startup
and on every open the page checks the recording identity, the alignment, where draft.json came from (`source`, written
by tools.asr_draft) and that every speaker has a device and aligned audio; the work file stores fingerprints of
vad.json, draft.json and the alignment, and refuses to resume when one has changed.
"""
from __future__ import annotations

import codecs
import csv
import hashlib
import io
import itertools
import json
import math
import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException, Request

from tools import fsio
from tools.common import CHANGED, follows, history_mode, in_range
from tools.fsio import fcntl

TASKS = ("segmentation_review", "transcription", "qa")
MERGE_GAP_S = 1.0           # protocol: ASR draft on VAD turns merged across gaps up to 1 s
OVERLAP_TOL_S = 0.05        # corpus.validate's default tolerance
FLAG = "crosstalk_suspect"
MAX_SEGMENTS, MAX_TEXT = 20000, 5000
TIMELOG_HEADER = ["annotator", "session_id", "task", "minutes", "note", "role"]
_lock = threading.Lock()


@dataclass
class Pilot:
    dir: Path           # the pilot folder (holds timelog.csv and one folder per session)
    pid: str            # session id in the pilot, e.g. P1: the folder name and the timelog's session_id
    annotator: str
    second: bool = False  # write final_b.json (the independent second annotation) instead of final.json
    session: str = ""     # folder name of the recording this pilot session belongs to: the only one the page may open
    rec: Path | None = None  # that recording's folder (for aligned/alignment.json); None skips the alignment checks

    @property
    def role(self) -> str:
        return "second" if self.second else "primary"

    @property
    def sdir(self) -> Path:
        return self.dir / self.pid

    @property
    def legacy_workspace(self) -> str:
        """The workspace id before it included annotator and role: the browser may still hold a timer under it."""
        return hashlib.sha1(str(self.sdir.resolve()).encode()).hexdigest()[:10]

    @property
    def workspace(self) -> str:
        """Stable id of this workspace (the browser keeps timer state per workspace, not per port)."""
        key = f"{self.sdir.resolve()}|{self.annotator}|{self.role}"   # two annotators in one browser must not share a timer
        return hashlib.sha1(key.encode()).hexdigest()[:10]

    @property
    def work(self) -> Path:
        return self.sdir / f"work_{self.annotator}.json"

    @property
    def final(self) -> Path:
        return self.sdir / ("final_b.json" if self.second else "final.json")


def validate_ids(pid: str, annotator: str) -> None:
    for v in (pid, annotator):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", v):
            raise SystemExit(f"'{v}': use letters, digits, - and _ only (it becomes a file and a timelog value).")


def import_corpus(path: Path | None):
    """The HAI001 `corpus` package: --corpus PATH, else an installed one, else ../HAI001-dataset next to this repo."""
    cands = [path] if path else [None, Path(__file__).resolve().parents[2] / "HAI001-dataset"]
    for c in cands:
        if c is not None and c.is_dir():
            sys.path.insert(0, str(c))
        try:
            from corpus import overlap, validate
            return overlap, validate
        except ImportError:
            continue
    raise SystemExit("Pilot mode needs the HAI001 `corpus` package (QA and overlap use its code, not a copy of it).\n"
                     "Pass --corpus /path/to/HAI001-dataset.")


# ---------------- files ----------------
def read_json(path: Path) -> dict | None:
    """The JSON object in `path`, None when there is no such file; a file that exists but cannot be read is an error
    (409), never "not there"."""
    try:
        return fsio.read_doc(path, "Move it away or restore it, then start again.")
    except fsio.Unreadable as e:
        raise HTTPException(409, str(e))


write_atomic = fsio.write_atomic


def sha1_file(path: Path) -> str | None:
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except OSError:
        return None


def fingerprints(p: Pilot) -> dict:
    """What the work is tied to: if vad.json, draft.json or the alignment changes, the timestamps / text in the work
    file no longer mean what they meant when it was written."""
    return {"vad": sha1_file(p.sdir / "vad.json"), "draft": sha1_file(p.sdir / "draft.json"),
            "alignment": sha1_file(p.rec / "aligned" / "alignment.json") if p.rec else None}


def device_map(meta: dict) -> dict[str, str]:
    """speaker id (as in vad.json) or device name -> device, as the page's own draft() resolves it."""
    return {k: k for k in meta["devices"]} | {d["speaker_id"]: k for k, d in meta["devices"].items() if d.get("speaker_id")}


# ---------------- initial working state ----------------
def merge_turns(segs: list[dict], gap: float = MERGE_GAP_S) -> list[dict]:
    """VAD segments -> turns: one speaker's segments joined across gaps <= gap. A turn is flagged if any part was."""
    out: list[dict] = []
    for g in sorted(segs, key=lambda g: (g["speaker_id"], g["start"])):
        flagged = (g.get("vad") or {}).get("flag") == FLAG
        if out and out[-1]["speaker_id"] == g["speaker_id"] and g["start"] - out[-1]["end"] <= gap:
            out[-1]["end"] = max(out[-1]["end"], g["end"])
            out[-1]["flag"] = out[-1]["flag"] or flagged
        else:
            out.append({"speaker_id": g["speaker_id"], "start": g["start"], "end": g["end"], "flag": flagged})
    return out


def _flagged(vad: dict, spk: str, a: float, b: float) -> bool:
    return any((g.get("vad") or {}).get("flag") == FLAG and g["speaker_id"] == spk and min(b, g["end"]) > max(a, g["start"])
               for g in vad["segments"])


def turn_id(p: Pilot, device: str, start: float, end: float) -> str:
    """The id of an initial turn: from its place, so opening the page twice (or a save arriving before any work file
    exists) sees the same ids and the work file can tell which turn the annotator edited."""
    return hashlib.sha1(f"{p.pid}|{device}|{start:.3f}|{end:.3f}".encode()).hexdigest()[:16]


def initial_segments(p: Pilot, meta: dict, vad: dict, draft: dict | None) -> tuple[list[dict], list[str]]:
    """Turns from the draft (text prefilled) or from the VAD, mapped onto the page's devices. Second value: warnings.
    Raises ValueError if a speaker has no device: a partial transcript would be saved as if it were whole."""
    dev, warn = device_map(meta), []
    if draft is not None:
        turns = [{"speaker_id": g["speaker_id"], "start": g["start"], "end": g["end"], "text": g.get("text", ""),
                  "flag": _flagged(vad, g["speaker_id"], g["start"], g["end"])} for g in draft["segments"]]
    else:
        turns = [dict(t, text="") for t in merge_turns(vad["segments"])]
        warn.append("There is no draft.json for this session yet: segments are the merged VAD turns with empty text.")
    unknown = sorted({t["speaker_id"] for t in turns if t["speaker_id"] not in dev})
    if unknown:
        raise ValueError(f"Speakers in vad.json / draft.json with no matching device in this recording: {unknown}. "
                         "Name each iPad's device (or its participant ID) like the speaker id.")
    out = []
    for t in turns:
        d = dev[t["speaker_id"]]
        out.append({"id": turn_id(p, d, t["start"], t["end"]), "device": d, "start": t["start"], "end": t["end"], "text": t["text"],
                    "flag": FLAG if t["flag"] else "", "reviewed": False} | asr_flag({"asr": True, "text": t["text"]}))
    out.sort(key=lambda s: (s["start"], s["device"]))
    return out, warn


def asr_flag(g: dict) -> dict:
    """{"asr": True} on a turn whose text is still the unchecked ASR draft, nothing otherwise. Work file only, never
    exported: it keeps drafted text nobody has checked from being counted as transcribed."""
    return {"asr": True} if g.get("asr") is True and str(g.get("text") or "").strip() else {}


@in_range
def parse_work(t: dict) -> dict:
    """The working state in a work_<annotator>.json document; a ValueError (or KeyError/TypeError/AttributeError) if its
    shape is wrong. The one rule for 'can this file be opened', shared by the loader, the backups and --recover."""
    raw = t.get("segments", [])
    if not isinstance(raw, list):
        raise ValueError("'segments' is not a list")
    if not all(math.isfinite(float(g[k])) for g in raw for k in ("start", "end")):   # Infinity: a page could not read the answer
        raise ValueError("a segment without usable times")
    segs = [{"id": str(g.get("id", "")), "device": g["device"], "start": g["start"], "end": g["end"], "text": g.get("text", ""),
             "flag": g.get("flag", ""), "reviewed": bool(g.get("reviewed"))} | asr_flag(g) for g in raw]
    return {"rev": int(t.get("rev", 0)), "segments": segs, "digest": str(t.get("digest") or ""), "writer": str(t.get("writer") or ""),
            "speech": t.get("speech") if isinstance(t.get("speech"), dict) else None,
            "removed": t.get("removed") if isinstance(t.get("removed"), dict) else {},
            "annotator": t.get("annotator"), "second": t.get("second"), "session": t.get("session"),
            "fingerprints": t.get("fingerprints") if isinstance(t.get("fingerprints"), dict) else None}


def load_work(p: Pilot) -> dict | None:
    """The annotator's working file; None if there is none yet; an unreadable one is an error (409)."""
    t = read_json(p.work)
    if t is None:
        return None
    try:
        return parse_work(t)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise HTTPException(409, fsio.describe(p.work, f"bad segment data: {e}", "Restore the newest backup with --recover."))


# ---------------- speech intervals ----------------
# The page edits TURNS (the draft's turns: one speaker's VAD segments joined across pauses up to 1 s, the unit that
# gets text). The speech itself is the VAD segments, corrected, and it has gaps inside a turn. The work file keeps both:
# `segments` are the turns, `speech` is per device the corrected speech intervals. Overlap is computed from the speech,
# so a speaker talking entirely inside another speaker's pause is not overlap.
def _merge(iv: list) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted([float(x[0]), float(x[1])] for x in iv if x[1] > x[0]):
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _clip(iv: list, a: float, b: float) -> list[list[float]]:
    return [[max(x, a), min(y, b)] for x, y in iv if min(y, b) > max(x, a)]


def _subtract(a: float, b: float, iv: list) -> list[list[float]]:
    """[a, b] minus the union of `iv`."""
    out, cur = [], a
    for x, y in _merge(iv):
        if y <= cur:
            continue
        if x >= b:
            break
        if x > cur:
            out.append([cur, x])
        cur = max(cur, y)
    if cur < b:
        out.append([cur, b])
    return out


def initial_speech(meta: dict, vad: dict) -> dict[str, list]:
    """device -> the VAD segments of that device's speaker, merged."""
    dev = device_map(meta)
    per: dict[str, list] = {}
    for g in vad["segments"]:
        d = dev.get(g["speaker_id"])
        if d:
            per.setdefault(d, []).append([g["start"], g["end"]])
    return {d: _merge(iv) for d, iv in per.items()}


MAX_REMOVED = 500
MAX_CHAIN = 8


def _removed_entry(e) -> dict | None:
    """A `removed` entry as stored in the work file, or None if it is not one (a hand-edited or damaged file)."""
    try:
        return {"device": str(e["device"]), "start": float(e["start"]), "end": float(e["end"]),
                "speech": [[float(x), float(y)] for x, y in e["speech"]]}
    except (KeyError, TypeError, ValueError):
        return None


def _ancestor(g: dict, old: dict, removed: dict, parents: dict):
    """Where a turn comes from: ("live", stored turn) | ("gone", removed entry) | None (added on the page).
    The turn's own id first (an Undo brings back a deleted turn under its id), then the ids it was split from, nearest
    first, also through turns that are only in this save."""
    todo, seen = [g["id"]], set()
    while todo and len(seen) < 64:
        cid = todo.pop(0)
        if cid in seen:
            continue
        seen.add(cid)
        if cid in old:
            return "live", old[cid]
        if cid in removed:
            return "gone", removed[cid]
        up = parents.get(cid, [])
        todo += [up] if isinstance(up, str) else list(up)
    return None


def reconcile_speech(prev_turns: list[dict], prev_speech: dict, new_turns: list[dict], parents: dict[str, list[str]],
                     removed: dict | None = None) -> dict[str, list]:
    """The speech intervals after the annotator's edit of the turns.

    A turn that existed before (or is a split-off half of one: `parents[new id]` lists the ids it came from, nearest
    first; or one that was deleted and has been brought back by Undo: `removed[id]`) keeps the speech it had inside
    its new edges (also ground it was pulled in from and is now stretched back over: `removed[id]` again); what it gained at its edges, where no turn of that device was before, is speech (it was dragged
    out over it); pauses inside it stay pauses. A turn with no ancestor (added on the page) is speech throughout.
    Merging two turns keeps the stretch between them a pause."""
    old = {g["id"]: g for g in prev_turns}
    removed = {k: e for k, v in (removed or {}).items() if (e := _removed_entry(v))}
    out: dict[str, list] = {}
    for d in {g["device"] for g in new_turns}:
        cover = _merge([[g["start"], g["end"]] for g in prev_turns if g["device"] == d])
        ps = prev_speech.get(d, [])
        parts: list = []
        for g in (g for g in new_turns if g["device"] == d):
            found = _ancestor(g, old, removed, parents)
            kind, anc = found if found else (None, None)
            if anc is not None and anc["device"] == d:
                known, speech = cover, ps
                memo = anc if kind == "gone" else removed.get(g["id"])   # a deleted turn, or ground this turn was pulled in from
                if memo is not None and memo["device"] == d:             # its own old ground is known ground, with its pauses (not
                    known = cover + [[memo["start"], memo["end"]]]       # shared with other turns: that would hand this turn's
                    speech = memo["speech"] if kind == "gone" else ps + memo["speech"]   # pauses to a neighbour dragged over them)
                gained = [x for x in _subtract(g["start"], g["end"], known)
                          if x[0] <= g["start"] + 1e-9 or x[1] >= g["end"] - 1e-9]   # ground the edge was dragged over
                parts += _clip(speech, g["start"], g["end"]) + gained
            else:
                parts.append([g["start"], g["end"]])
        out[d] = [[round(a, 3), round(b, 3)] for a, b in _merge(parts)]
    return out


def update_removed(prev_turns: list[dict], prev_speech: dict, new_turns: list[dict], removed: dict, keep: bool) -> dict:
    """The speech an Undo could still bring back: of deleted turns, and of the ground a turn was pulled in from.

    Kept while it is the same page load (`keep`): a new page load starts with an empty undo stack. An entry is by turn id,
    with the span it covers and the speech (pauses included) inside it; pulling a turn's edge in twice adds up. It goes
    when the turn is back over all of that ground, and the oldest go when there are too many. Work file only: never exported."""
    now = {g["id"]: g for g in new_turns}
    out = {k: v for k, v in (removed if keep else {}).items() if _removed_entry(v)}
    for k in [k for k in out if k in now and now[k]["device"] == out[k]["device"]
              and now[k]["start"] <= out[k]["start"] + 1e-9 and now[k]["end"] >= out[k]["end"] - 1e-9]:
        del out[k]   # back over everything it had
    for g in prev_turns:
        n = now.get(g["id"])
        if n is not None and n["device"] == g["device"] and n["start"] <= g["start"] + 1e-9 and n["end"] >= g["end"] - 1e-9:
            continue   # not pulled in
        mine = [[round(a, 3), round(b, 3)] for a, b in _clip(prev_speech.get(g["device"], []), g["start"], g["end"])]
        e = _removed_entry(out.pop(g["id"], None))   # popped and put back last: the newest entry is the last
        if e is not None and e["device"] == g["device"]:
            out[g["id"]] = {"device": g["device"], "start": min(e["start"], g["start"]), "end": max(e["end"], g["end"]),
                            "speech": [[round(a, 3), round(b, 3)] for a, b in _merge(e["speech"] + mine)]}
        else:
            out[g["id"]] = {"device": g["device"], "start": g["start"], "end": g["end"], "speech": mine}
    return dict(list(out.items())[-MAX_REMOVED:])


def state(p: Pilot, meta: dict, have=None) -> dict:
    """What the page loads: the working segments plus the facts the pilot bar needs."""
    vad = read_json(p.sdir / "vad.json")
    if vad is None:
        raise HTTPException(404, f"{p.sdir / 'vad.json'} not found: run `python -m corpus vad session.json -o {p.sdir / 'vad.json'}` first.")
    draft = read_json(p.sdir / "draft.json")
    work, warnings = load_work(p), []
    if work is None:
        try:
            segs, warnings = initial_segments(p, meta, vad, draft)
        except ValueError as e:
            raise HTTPException(409, str(e))
        work = {"rev": 0, "segments": segs}
    errs, warns = problems(p, meta, vad, draft, work if work["rev"] else None, have)
    if errs:
        raise HTTPException(409, " ".join(errs))
    warnings += warns
    n_flag = sum(1 for g in vad["segments"] if (g.get("vad") or {}).get("flag") == FLAG)
    return {"pilot": {"id": p.pid, "workspace": p.workspace, "legacy_workspace": p.legacy_workspace, "annotator": p.annotator, "second": p.second, "role": p.role,
                      "tasks": list(TASKS), "warnings": warnings,
                      "vad_segments": len(vad["segments"]), "vad_flagged": n_flag, "final": p.final.name},
            "transcript": {"rev": work["rev"], "segments": work["segments"]}}


def missing_tracks(work: dict, have) -> list[str]:
    """Devices that carry segments but have no audio track on this timeline. The page drops segments it cannot
    show, and the next save would delete them for good, so the page must not open in that case."""
    return sorted({g["device"] for g in work["segments"]} - set(have))


# ---------------- startup / resume checks ----------------
def problems(p: Pilot, meta: dict, vad: dict, draft: dict | None, work: dict | None, have=None) -> tuple[list[str], list[str]]:
    """(errors, warnings) about this workspace. Errors stop the page from opening (and saving); they are checked at
    startup and again on every open, so a resumed session cannot quietly run on different files than it started with.

    Recording identity, alignment, where the draft came from, and that every speaker has a device and audio."""
    errs, warns = [], []
    fp = fingerprints(p)
    dev = device_map(meta)
    # -- recording identity
    made_for, mine = (vad.get("metadata") or {}).get("recorder_session"), meta.get("session_id")
    if made_for and mine and made_for != mine:
        errs.append(f"vad.json was made for recording {made_for!r}, but {p.session or 'this folder'} is {mine!r}: "
                    "its timestamps do not belong to this audio.")
    elif not made_for:
        warns.append("vad.json does not say which recording it was made for (metadata.recorder_session): "
                     "its timestamps cannot be checked against this audio.")
    # -- alignment
    if p.rec is not None and fp["alignment"] is None:
        errs.append("The recording is not aligned (aligned/alignment.json is missing): run `python -m tools.align` in the "
                    "recorder repo first. Pilot timestamps only mean something on the aligned timeline, even with one device.")
    # -- speaker coverage
    spoken = {g["speaker_id"] for g in vad["segments"]}
    declared = {x["speaker_id"] for x in (vad.get("metadata") or {}).get("speakers", [])} - spoken
    unknown = sorted(spoken - set(dev))
    if unknown:
        errs.append(f"Speakers {unknown} in vad.json have no matching device in this recording "
                    "(name each iPad's device, or its participant ID, like the speaker id).")
    if declared - set(dev):   # declared but silent: nothing of theirs is lost, so this is not a reason to stop
        warns.append(f"vad.json declares speakers {sorted(declared - set(dev))} with no speech and no matching device here.")
    if have is not None:
        silent = sorted({dev[s] for s in spoken if s in dev} - set(have))
        if silent:
            errs.append(f"No aligned audio for {silent} (aligned/<device>.wav is missing): run `python -m tools.align` again.")
    # -- draft provenance and coverage
    if draft is not None:
        in_draft = {g["speaker_id"] for g in draft.get("segments", [])}
        if draft.get("session_id") not in (None, vad.get("session_id")):
            errs.append(f"draft.json is for session {draft.get('session_id')!r} but vad.json is {vad.get('session_id')!r}.")
        if in_draft - spoken - declared:
            errs.append(f"draft.json has speakers {sorted(in_draft - spoken - declared)} that vad.json does not.")
        if spoken - in_draft:
            errs.append(f"draft.json has no turns for {sorted(spoken - in_draft)}, who speak in vad.json: "
                        "their speech would be missing from the export.")
        src = draft.get("source")
        if not isinstance(src, dict):
            warns.append("draft.json does not record which vad.json and alignment it was made from "
                         "(it predates that check): its provenance cannot be verified.")
        else:
            if src.get("vad_sha1") != fp["vad"]:
                errs.append("draft.json was made from a different vad.json than the one here: its turns do not belong to it.")
            if src.get("alignment_sha1") and fp["alignment"] and src["alignment_sha1"] != fp["alignment"]:
                errs.append("draft.json was made before the recording was aligned again: its timestamps no longer fit.")
    # -- resume
    if work is not None:
        if work.get("session") and p.session and work["session"] != p.session:
            errs.append(f"{p.work.name} was started on recording {work['session']!r}, not {p.session!r}.")
        was = work.get("fingerprints")
        if was:
            names = {"vad": "vad.json", "draft": "draft.json", "alignment": "the alignment"}
            for k, label in names.items():
                if was.get(k) != fp[k]:
                    errs.append(f"{label} changed since {p.work.name} was started: the saved work no longer matches it. "
                                f"Restore {label}, or move {p.work.name} away to start again.")
    errs += authorship_errors(p, work)
    return errs, warns


def authorship_errors(p: Pilot, work: dict | None) -> list[str]:
    """The primary and the independent second annotation must be two people's separate files: refuse to resume or
    overwrite anything another annotator, or the other role, wrote."""
    errs, role = [], p.role
    if work is not None:
        if work.get("annotator") not in (None, p.annotator):
            errs.append(f"{p.work.name} was written by {work['annotator']!r}, not {p.annotator!r}.")
        if work.get("second") is not None and bool(work["second"]) != p.second:
            was = "second" if work["second"] else "primary"
            errs.append(f"{p.work.name} is {p.annotator}'s {was} annotation, but this run is the {role} one: one annotator cannot "
                        "do both. The independent second annotation needs a different annotator id.")
    mine = read_json(p.final)
    if mine is not None:
        ann = (mine.get("metadata") or {}).get("annotation")
        if ann:
            if ann.get("annotator") != p.annotator or ann.get("role") != role:
                errs.append(f"{p.final.name} was written by {ann.get('annotator')!r} as the {ann.get('role')} annotation: "
                            f"this run ({p.annotator!r}, {role}) will not overwrite it.")
        elif work is None:
            errs.append(f"{p.final.name} already exists without an author mark and there is no {p.work.name} here: "
                        "it will not be overwritten.")
    other = read_json(p.sdir / ("final.json" if p.second else "final_b.json"))
    oa = ((other or {}).get("metadata") or {}).get("annotation") or {}
    if oa.get("annotator") == p.annotator:
        errs.append(f"{p.annotator!r} already wrote the {oa.get('role')} annotation of this session: the {role} one must be "
                    "by a different annotator.")
    return errs


def check_ready(p: Pilot, meta: dict, have) -> None:
    """Startup check (raises SystemExit): the same checks the page makes on every open, so a bad setup stops here
    with a message instead of in the browser."""
    try:
        vad = read_json(p.sdir / "vad.json")
        if vad is None:
            raise SystemExit(f"{p.sdir / 'vad.json'} not found.")
        draft = read_json(p.sdir / "draft.json")
        work = load_work(p)
    except HTTPException as e:
        raise SystemExit(str(e.detail))
    if work is None:
        try:
            work = {"rev": 0, "segments": initial_segments(p, meta, vad, draft)[0]}
        except ValueError as e:
            raise SystemExit(str(e))
    miss = missing_tracks(work, have)
    errs, warns = problems(p, meta, vad, draft, work if work["rev"] else None, have)
    if miss:
        errs.append(f"No audio for {miss} on this timeline (aligned/<device>.wav is missing): "
                    "run `python -m tools.align` on the session again.")
    for w in warns:
        print(f"  ! {w}")
    if errs:
        raise SystemExit("\n".join(errs))


# ---------------- save + export ----------------
def to_session(p: Pilot, meta: dict, vad: dict, segs: list[dict], overlap, speech: dict, rev: int = 0) -> dict:
    """The annotator's turns as session JSON, with the metadata of vad.json.

    `segments` are the turns (text, one per turn: what corpus.validate and the agreement measures read). `speech` lists
    the corrected speech intervals of every turn, and `overlap` / `overlap_with` of a turn come from those intervals, not
    from the turn's edges: a speaker inside another speaker's pause gives no overlap. `metadata.annotation` says who
    wrote this file and in which role."""
    vad_spk = {g["speaker_id"] for g in vad["segments"]} | {x["speaker_id"] for x in vad.get("metadata", {}).get("speakers", [])}
    spk = {d: s for s, d in device_map(meta).items() if s in vad_spk}  # device -> the speaker id vad.json uses
    out, ivs, owner = [], [], []
    for s in sorted(segs, key=lambda s: (s["start"], s["device"])):
        sp = spk.get(s["device"], s["device"])
        out.append({"id": s["id"], "speaker_id": sp, "start": s["start"], "end": s["end"],
                    "text": s["text"].strip(), "language": "ja"})
        parts = _clip(speech.get(s["device"], []), s["start"], s["end"]) or [[s["start"], s["end"]]]
        for k, (a, b) in enumerate(parts):
            ivs.append({"id": f"{s['id']}.{k}", "turn": s["id"], "speaker_id": sp, "start": round(a, 3), "end": round(b, 3)})
            owner.append(len(out) - 1)
    real = overlap.segment_overlaps(ivs, OVERLAP_TOL_S)
    with_: list[set] = [set() for _ in out]
    for j, o in enumerate(owner):
        with_[o] |= set(real[j])
    for i, g in enumerate(out):
        g["overlap"] = bool(with_[i])
        g["overlap_with"] = sorted(with_[i])
    md = dict(vad.get("metadata", {}))
    md["annotation"] = {"annotator": p.annotator, "role": p.role, "work_rev": rev,
                        "saved_at": datetime.now().isoformat(timespec="seconds")}
    return {"session_id": vad.get("session_id", p.pid), "metadata": md, "segments": out, "speech": ivs}


def _digest(segs: list[dict], speech: dict) -> str:
    return hashlib.sha1(json.dumps([segs, speech], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(p: Pilot, meta: dict, body: dict, overlap, have=None) -> int:
    raw = body.get("segments")
    if not isinstance(raw, list) or len(raw) > MAX_SEGMENTS:
        raise HTTPException(400, "bad segments")
    segs, parents = [], {}
    for r in raw:
        try:
            s, e, dev = round(float(r["start"]), 3), round(float(r["end"]), 3), r["device"]
            seg = {"id": re.sub(r"[^\w-]", "", str(r["id"]))[:32], "device": dev, "start": s, "end": e,
                   "text": str(r.get("text") or "")[:MAX_TEXT],
                   "flag": FLAG if r.get("flag") == FLAG else "", "reviewed": bool(r.get("reviewed"))} | asr_flag(r)
            src = r.get("from")
            if src:   # the ids this turn was split from, nearest first (an older page sends one id)
                src = src if isinstance(src, list) else [src]
                parents[seg["id"]] = [re.sub(r"[^\w-]", "", str(x))[:32] for x in src[:MAX_CHAIN]]
        except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
            raise HTTPException(400, "bad segment")
        if not isinstance(dev, str) or dev not in meta["devices"] or not (0 <= s < e < math.inf) or not seg["id"]:
            raise HTTPException(400, "bad segment")
        segs.append(seg)
    vad = read_json(p.sdir / "vad.json")
    if vad is None:
        raise HTTPException(404, "vad.json not found")
    draft = read_json(p.sdir / "draft.json")
    with _lock:  # one server per annotator and session: the work file is only written here
        work = load_work(p)
        errs, _ = problems(p, meta, vad, draft, work if work and work["rev"] else None, have)
        if errs:
            raise HTTPException(409, " ".join(errs))
        rev = work["rev"] if work else 0
        writer = str(body.get("writer") or "")[:32]
        if work is not None and work["speech"] is not None:
            prev_turns, prev_speech = work["segments"], work["speech"]
        elif work is not None:   # a work file from before speech was kept: whole turns, as they were exported then
            prev_turns = work["segments"]
            prev_speech = {d: _merge([[g["start"], g["end"]] for g in prev_turns if g["device"] == d]) for d in meta["devices"]}
        else:                    # nothing saved yet: what the page was shown, the turns and the VAD segments under them
            try:
                prev_turns = initial_segments(p, meta, vad, draft)[0]
            except ValueError as e:
                raise HTTPException(409, str(e))
            prev_speech = initial_speech(meta, vad)
        if body.get("marks") is not True:   # a page loaded before the ASR marks existed says nothing about them: keep them where the text is unchanged
            unchecked = {g["id"]: g["text"] for g in prev_turns if g.get("asr")}
            segs = [g | asr_flag({"asr": unchecked.get(g["id"]) == g["text"], "text": g["text"]}) for g in segs]
        # what an Undo could bring back is only meaningful within one page load: the first save of a new load starts empty
        prev_removed = work["removed"] if work is not None and writer and work["writer"] == writer else {}
        speech = reconcile_speech(prev_turns, prev_speech, segs, parents, prev_removed)
        removed = update_removed(prev_turns, prev_speech, segs, prev_removed, keep=True)
        digest = _digest(segs, speech)
        if body.get("rev") != rev:  # another window of the same annotator saved in between
            if work is not None and work["digest"] == digest and body.get("rev") == rev - 1:
                _export(p, meta, vad, segs, overlap, speech, rev)   # this very save, retried after its answer was lost
                return rev
            if work is None or not follows(body.get("rev"), rev, work["writer"], writer):
                raise HTTPException(409, CHANGED)
            rev = max(rev, body["rev"])
        rev += 1
        doc = {"version": 1, "annotator": p.annotator, "second": p.second, "session": p.session, "rev": rev, "digest": digest, "writer": writer,
               "fingerprints": fingerprints(p), "saved_at": datetime.now().isoformat(timespec="seconds"),
               "segments": segs, "speech": speech, "removed": removed}
        # The export is written before the work file, whose rev is the commit: whatever fails, the page's retry (same
        # rev) is accepted and the export is never behind the work file.
        _export(p, meta, vad, segs, overlap, speech, rev)
        write_atomic(p.work, json.dumps(doc, indent=1, ensure_ascii=False), backup=True, valid=parse_work,
                     history=history_mode(work["segments"] if work else [], segs))
    return rev


def _export(p: Pilot, meta: dict, vad: dict, segs: list[dict], overlap, speech: dict, rev: int) -> None:
    write_atomic(p.final, json.dumps(to_session(p, meta, vad, segs, overlap, speech, rev), indent=1, ensure_ascii=False))


def reexport(p: Pilot, meta: dict, overlap) -> bool:
    """Write final.json again from the work file (after --recover or --restore, so the two say the same). False: no work
    file with its speech intervals, or the export is somebody else's."""
    with _lock:
        work, vad = load_work(p), read_json(p.sdir / "vad.json")
        if not work or not vad or work["speech"] is None or authorship_errors(p, work):
            return False
        _export(p, meta, vad, work["segments"], overlap, work["speech"], work["rev"])
        return True


def _written_by(p: Pilot, final: dict) -> bool:
    """Is this export the annotator's own? It says who wrote it; one from before it did is theirs if they have a work file."""
    ann = (final.get("metadata") or {}).get("annotation")
    return (ann.get("annotator") == p.annotator and ann.get("role") == p.role) if ann else p.work.is_file()


def qa(p: Pilot, validate, overlap=None) -> list[dict]:
    """`corpus validate`'s checks on what is saved so far. The segment id is the page's own, to jump to.

    validate recomputes overlap from the turns' edges; the export's overlap comes from its `speech` intervals, so
    validate is given the session without the overlap fields and the flags are checked against `speech` here."""
    final = read_json(p.final)
    if final is None or not _written_by(p, final):   # an assignment that changed hands: the earlier annotator's text is not theirs to see
        raise HTTPException(409, "Nothing of yours is saved in this session yet, so there is nothing to check.")
    issues = []
    if "speech" in final and overlap is not None:
        issues += check_overlap_flags(final, overlap)
        final = dict(final, segments=[{k: v for k, v in g.items() if k not in ("overlap", "overlap_with")} for g in final["segments"]])
    return issues_of(validate.validate_session(final)) + issues


def issues_of(found) -> list[dict]:
    return [{"level": i.level, "code": i.code, "message": i.message, "segment": i.segment} for i in found]


def check_overlap_flags(final: dict, overlap) -> list[dict]:
    real = overlap.segment_overlaps(final["speech"], OVERLAP_TOL_S)
    turns: dict[str, set] = {g["id"]: set() for g in final["segments"]}
    for j, iv in enumerate(final["speech"]):
        if iv.get("turn") in turns:
            turns[iv["turn"]] |= set(real[j])
    out = []
    for g in final["segments"]:
        want = turns[g["id"]]
        if "overlap" in g and bool(g["overlap"]) != bool(want):
            out.append({"level": "warn", "code": "overlap_flag_mismatch", "segment": g["id"],
                        "message": f"annotated overlap={g['overlap']} but the speech intervals give {sorted(want) or 'none'}"})
        elif g.get("overlap_with") is not None and set(g["overlap_with"]) != want:
            out.append({"level": "warn", "code": "overlap_with_mismatch", "segment": g["id"],
                        "message": f"annotated {sorted(g['overlap_with'])} vs the speech intervals {sorted(want)}"})
    return out


def _csv_row(*cells) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(cells)
    return buf.getvalue()


def _timelog_role(second: bool) -> str:
    """`corpus pilot-report` calls the second annotation "independent" and refuses a row without a role."""
    return "independent" if second else "primary"


def _own_role(p: Pilot, sid: str) -> str:
    """This annotator's role in session `sid`, from their own work file there; "" if there is no record. Another
    annotator's work file is never opened: their rows get a role when they log a block themselves, or by hand."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", sid):
        return ""
    try:
        second = fsio.read_doc(p.dir / sid / f"work_{p.annotator}.json")["second"]
    except (fsio.Unreadable, KeyError, TypeError):
        return ""
    return _timelog_role(second) if isinstance(second, bool) else ""


def _parse_timelog(text: str, p: Pilot) -> tuple[list[str] | None, bool, str]:
    """(columns, needs rewriting, the text rewritten) of a time log, split into rows the way `corpus pilot-report` splits
    it: comment lines out first, then csv. A log from before `role` gets that column, this annotator's rows without a
    role get it, and a header the report could not read (spaces around the names) is written clean. No header yet:
    columns is None. ValueError: not a time log, or a quote that is never closed (it would swallow what follows)."""
    out: list[str] = []
    end = ["#end"]   # no row of the file can be this: lines starting with # are taken out

    def rows():
        for line in io.StringIO(text, newline=""):
            if line.startswith("#"):
                out.append(line.rstrip("\r\n") + "\n")
            else:
                yield line
        yield end[0]

    columns, changed, n, raw = None, False, 0, None
    for raw in csv.reader(rows()):
        if raw == end:
            break
        cells = [c.strip() for c in raw]
        if not any(cells):
            out.append("\n")
        elif columns is None:
            if not set(TIMELOG_HEADER[:-1]) <= set(cells):
                raise ValueError(f"its first line does not have the columns {','.join(TIMELOG_HEADER)}")
            n, changed = len(cells), cells != raw or "role" not in cells
            columns = cells if "role" in cells else cells + ["role"]
            who, sid, role = (columns.index(c) for c in ("annotator", "session_id", "role"))
            out.append(_csv_row(*columns))
        else:
            cells += [""] * (n - len(cells))
            if len(columns) > n and cells[n:n + 1] not in (["primary"], ["independent"]):   # else: already typed after the last column
                cells.insert(n, "")
            if not cells[role] and cells[who] == p.annotator:
                cells[role] = _own_role(p, cells[sid])
                changed = changed or bool(cells[role])
            out.append(_csv_row(*cells))
    if raw != end:
        raise ValueError('a note has an opening " that is never closed')
    return columns, changed, "".join(out)


def _read_all(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    parts = []
    while part := os.read(fd, 1 << 20):
        parts.append(part)
    return b"".join(parts)


def _write_all(fd: int, data: bytes) -> None:
    while data:
        data = data[os.write(fd, data):]


def _append(fd: int, data: bytes) -> int:
    """Append all of `data` or nothing. Returns the size before it."""
    size = os.fstat(fd).st_size
    try:
        _write_all(fd, data)
    except OSError:
        os.ftruncate(fd, size)
        raise
    return size


def _overwrite(fd: int, data: bytes) -> None:
    os.ftruncate(fd, 0)
    _write_all(fd, data)
    os.fsync(fd)


def _finish_upgrade(fd: int, log: Path, journal: Path) -> None:
    """Complete an upgrade that a crash interrupted. The journal holds the log before and after it, and exists only
    while the log is being rewritten."""
    doc = fsio.read_doc(journal)
    if doc is None:
        return
    old, new, now = str(doc.get("old")).encode(), str(doc.get("new")).encode(), _read_all(fd)
    if now != old and not now.startswith(new):
        if not new.startswith(now):
            raise ValueError(f"an upgrade of it was interrupted and it was changed since. Compare it with {log.name}.bak*, then delete {journal.name}")
        _overwrite(fd, new)
    journal.unlink()


def _upgrade(fd: int, log: Path, journal: Path, old: bytes, new: str) -> None:
    """Replace the contents of the log. In place, so its owner, group and permissions stay and the lock stays on the
    same file; the old log is kept as a new timelog.csv.bakN."""
    text = old.decode("utf-8")
    bak = next(b for b in (log.with_name(f"{log.name}.bak{i}") for i in itertools.count(1)) if not os.path.lexists(b))
    write_atomic(bak, text)
    os.chmod(bak, os.fstat(fd).st_mode & 0o777)
    write_atomic(journal, json.dumps({"old": text, "new": new}, ensure_ascii=False))
    try:
        _overwrite(fd, new.encode())
        journal.unlink()
    except OSError:                  # a full disk: put the old log back
        _overwrite(fd, old)
        journal.unlink(missing_ok=True)
        raise
    print(f"  ! {log} was upgraded (the old file is {bak.name}). A role still empty is filled in when that annotator logs a block, or by hand.")


def _log_block(p: Pilot, row: dict, key: str) -> bool:
    """Append `row` (by column name) to PILOT/timelog.csv, upgrading the file first if it needs it. False: the block
    with this key is already there. Everything happens under one lock, for all servers on the folder."""
    log, keys, journal = (p.dir / n for n in ("timelog.csv", ".timelog_keys", ".timelog_upgrade"))
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(log, flags, 0o644)
    try:
        fsio.lock_fd(fd)   # against the servers of other annotators on the same pilot folder
        if key and keys.is_file() and key in keys.read_text(encoding="utf-8").split():
            return False
        _finish_upgrade(fd, log, journal)
        old = _read_all(fd)
        text = old.decode("utf-8-sig")       # Excel's "CSV UTF-8" starts with a mark that the report cannot read
        columns, changed, new = _parse_timelog(text, p)
        lead = "" if not text or text.endswith(("\n", "\r")) else "\n"   # a hand-edited file may not end with one
        if columns is None:
            columns, lead = TIMELOG_HEADER, lead + _csv_row(*TIMELOG_HEADER)
        elif changed or old.startswith(codecs.BOM_UTF8):
            _upgrade(fd, log, journal, old, new)
            lead = ""
        size = _append(fd, (lead + _csv_row(*(row.get(c, "") for c in columns))).encode())
        if key:
            try:
                kfd = os.open(keys, flags, 0o644)
                try:
                    _append(kfd, (key + "\n").encode())
                finally:
                    os.close(kfd)
            except OSError:                  # not remembered as logged: take the row back, or the page's retry would double it
                os.ftruncate(fd, size)
                raise
        return True
    finally:
        os.close(fd)


def log_time(p: Pilot, body: dict) -> dict:
    """Append one timed block to PILOT/timelog.csv (the protocol's time log). `key` (the page's id of the block)
    makes a retry harmless: a block whose key is already in PILOT/.timelog_keys is not appended again."""
    task = body.get("task")
    try:
        minutes = round(float(body.get("minutes")), 2)
    except (TypeError, ValueError):
        raise HTTPException(400, "bad minutes")
    if task not in TASKS or not (0 < minutes <= 600):
        raise HTTPException(400, "bad task or minutes")
    key = re.sub(r"[^\w-]", "", str(body.get("key") or ""))[:64]
    note = " ".join(str(body.get("note") or "").split())[:200]
    if note[:1] in ("=", "+", "-", "@"):
        note = "'" + note  # a spreadsheet must not read the note as a formula
    log, keys = p.dir / "timelog.csv", p.dir / ".timelog_keys"
    for f in (log, keys):
        if f.is_symlink():
            raise HTTPException(500, f"{f.name} is a symbolic link: refusing to write through it.")
    row = dict(zip(TIMELOG_HEADER, (p.annotator, p.pid, task, f"{minutes:g}", note, _timelog_role(p.second))))
    try:
        with _lock:
            logged = _log_block(p, row, key)
    except (OSError, ValueError, csv.Error, fsio.Unreadable) as e:   # the page keeps the block, shows this and tries again later
        print(f"  ! Nothing was logged in {log}: {e}")
        raise HTTPException(500, f"{log.name} cannot be used: {e}")
    return {"logged": minutes} if logged else {"logged": minutes, "duplicate": True}


def make_router(p: Pilot | None, validate, overlap=None, resolve=None, after_log=None, bind=None) -> APIRouter:
    """The QA and time-log routes of one recording: /api/pilot/s/<session folder>/qa and /timelog.

    `p` is the pilot fixed at startup (local mode: only its own recording is served). On a shared server `resolve(request,
    sid)` returns the signed-in user's pilot workspace for that recording (and has checked that they may open it)."""
    r = APIRouter()

    def pilot_of(request: Request, sid: str) -> Pilot:
        q = resolve(request, sid) if resolve else (p if p and sid == p.session else None)
        if q is None:
            raise HTTPException(404)
        return q

    @r.get("/api/pilot/s/{sid}/qa")
    def qa_route(request: Request, sid: str):
        return {"issues": qa(pilot_of(request, sid), validate, overlap)}

    @r.post("/api/pilot/s/{sid}/timelog")
    def timelog_route(request: Request, sid: str, body: dict = Body(...)):
        if bind:
            bind(request, body)   # shared server: the block must be by the user who is signed in now
        q = pilot_of(request, sid)
        out = log_time(q, body)
        if after_log and not out.get("duplicate"):
            after_log(request, sid, out["logged"])   # a retried block (same key) must not count twice
        return out

    return r
