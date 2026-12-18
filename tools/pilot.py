"""Pilot mode of the transcription page: the three annotation tasks of the HAI001 pilot
(segmentation review, transcription, qa) on top of the files `python -m corpus` reads.

    python -m tools.annotate recordings/<session> --pilot PILOT --pilot-id P1 --annotator r1
    python -m tools.annotate recordings/<session> --pilot PILOT --pilot-id P2 --annotator r2 --second

Layout (what `python -m corpus pilot-report PILOT` expects):

    PILOT/timelog.csv        annotator,session_id,task,minutes,note   (appended by the page's timer)
    PILOT/P1/vad.json        IN   `corpus vad session.json -o ...`: segments + vad.flag, and the session metadata
    PILOT/P1/draft.json      IN   ASR first draft on the merged turns, made BEFORE any edit. Never written here.
    PILOT/P1/work_r1.json    the annotator's working state (one file per annotator, so r2 never sees r1's work)
    PILOT/P1/final.json      OUT  r1's segments as session JSON (`--second`: final_b.json, for the agreement)

The working segments are turns: the draft's turns, or, without a draft, the VAD segments of one speaker
joined across gaps of up to MERGE_GAP_S (the protocol's turn rule). A turn is flagged when any VAD segment
inside it was flagged crosstalk_suspect; that flagged turn is what the review queue shows.

Nothing is invented on export: no emotion (HAI001's is a self-report), language "ja" and no spans
(language_spans is not one of the three tasks), overlap / overlap_with derived from the timestamps with
corpus.overlap, the same function `corpus validate` checks them against.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException

TASKS = ("segmentation_review", "transcription", "qa")
MERGE_GAP_S = 1.0           # protocol: ASR draft on VAD turns merged across gaps up to 1 s
OVERLAP_TOL_S = 0.05        # corpus.validate's default tolerance
FLAG = "crosstalk_suspect"
MAX_SEGMENTS, MAX_TEXT = 20000, 5000
TIMELOG_HEADER = ["annotator", "session_id", "task", "minutes", "note"]
_lock = threading.Lock()


@dataclass
class Pilot:
    dir: Path           # the pilot folder (holds timelog.csv and one folder per session)
    pid: str            # session id in the pilot, e.g. P1: the folder name and the timelog's session_id
    annotator: str
    second: bool = False  # write final_b.json (the independent second annotation) instead of final.json
    session: str = ""     # folder name of the recording this pilot session belongs to: the only one the page may open

    @property
    def sdir(self) -> Path:
        return self.dir / self.pid

    @property
    def workspace(self) -> str:
        """Stable id of this workspace (the browser keeps timer state per workspace, not per port)."""
        return hashlib.sha1(str(self.sdir.resolve()).encode()).hexdigest()[:10]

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
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as e:
        raise HTTPException(500, f"{path.name} is not valid JSON: {e}")


def write_atomic(path: Path, text: str) -> None:
    """Write via a fresh temp file in the same folder (mkstemp: exclusive, never follows a planted link)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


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


def initial_segments(p: Pilot, meta: dict, vad: dict, draft: dict | None, new_id) -> tuple[list[dict], list[str]]:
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
        out.append({"id": new_id(), "device": dev[t["speaker_id"]], "start": t["start"], "end": t["end"], "text": t["text"],
                    "flag": FLAG if t["flag"] else "", "reviewed": False})
    out.sort(key=lambda s: (s["start"], s["device"]))
    return out, warn


def load_work(p: Pilot) -> dict | None:
    t = read_json(p.work)
    if t is None:
        return None
    segs = [{"id": str(g.get("id", "")), "device": g["device"], "start": g["start"], "end": g["end"], "text": g.get("text", ""),
             "flag": g.get("flag", ""), "reviewed": bool(g.get("reviewed"))} for g in t.get("segments", [])]
    return {"rev": int(t.get("rev", 0)), "segments": segs}


def state(p: Pilot, meta: dict, new_id) -> dict:
    """What the page loads: the working segments plus the facts the pilot bar needs."""
    vad = read_json(p.sdir / "vad.json")
    if vad is None:
        raise HTTPException(404, f"{p.sdir / 'vad.json'} not found: run `python -m corpus vad session.json -o {p.sdir / 'vad.json'}` first.")
    work, warnings = load_work(p), []
    if work is None:
        try:
            segs, warnings = initial_segments(p, meta, vad, read_json(p.sdir / "draft.json"), new_id)
        except ValueError as e:
            raise HTTPException(409, str(e))
        work = {"rev": 0, "segments": segs}
    n_flag = sum(1 for g in vad["segments"] if (g.get("vad") or {}).get("flag") == FLAG)
    return {"pilot": {"id": p.pid, "workspace": p.workspace, "annotator": p.annotator, "second": p.second, "tasks": list(TASKS), "warnings": warnings,
                      "vad_segments": len(vad["segments"]), "vad_flagged": n_flag, "final": p.final.name},
            "transcript": work}


def missing_tracks(work: dict, have) -> list[str]:
    """Devices that carry segments but have no audio track on this timeline. The page drops segments it cannot
    show, and the next save would delete them for good, so the page must not open in that case."""
    return sorted({g["device"] for g in work["segments"]} - set(have))


def check_ready(p: Pilot, meta: dict, have) -> None:
    """Startup check (raises SystemExit): speakers map to devices, and every device used has its aligned audio."""
    vad = read_json(p.sdir / "vad.json")
    if vad is None:
        raise SystemExit(f"{p.sdir / 'vad.json'} not found.")
    work = load_work(p)
    if work is None:
        try:
            work = {"segments": initial_segments(p, meta, vad, read_json(p.sdir / "draft.json"), lambda: "x")[0]}
        except ValueError as e:
            raise SystemExit(str(e))
    miss = missing_tracks(work, have)
    if miss:
        raise SystemExit(f"No audio for {miss} on this timeline (aligned/<device>.wav is missing): "
                         "run `python -m tools.align` on the session again.")


# ---------------- save + export ----------------
def to_session(p: Pilot, meta: dict, vad: dict, segs: list[dict], overlap) -> dict:
    """The annotator's segments as session JSON, with the metadata of vad.json."""
    vad_spk = {g["speaker_id"] for g in vad["segments"]} | {x["speaker_id"] for x in vad.get("metadata", {}).get("speakers", [])}
    spk = {d: s for s, d in device_map(meta).items() if s in vad_spk}  # device -> the speaker id vad.json uses
    out = []
    for s in sorted(segs, key=lambda s: (s["start"], s["device"])):
        out.append({"id": s["id"], "speaker_id": spk.get(s["device"], s["device"]), "start": s["start"], "end": s["end"],
                    "text": s["text"].strip(), "language": "ja"})
    real = overlap.segment_overlaps(out, OVERLAP_TOL_S)
    for i, g in enumerate(out):
        g["overlap"] = bool(real[i])
        g["overlap_with"] = sorted(real[i])
    md = dict(vad.get("metadata", {}))
    return {"session_id": vad.get("session_id", p.pid), "metadata": md, "segments": out}


def save(p: Pilot, meta: dict, body: dict, overlap) -> int:
    raw = body.get("segments")
    if not isinstance(raw, list) or len(raw) > MAX_SEGMENTS:
        raise HTTPException(400, "bad segments")
    segs = []
    for r in raw:
        try:
            s, e, dev = round(float(r["start"]), 3), round(float(r["end"]), 3), r["device"]
            seg = {"id": re.sub(r"[^\w-]", "", str(r["id"]))[:32], "device": dev, "start": s, "end": e,
                   "text": str(r.get("text") or "")[:MAX_TEXT],
                   "flag": FLAG if r.get("flag") == FLAG else "", "reviewed": bool(r.get("reviewed"))}
        except (KeyError, TypeError, ValueError):
            raise HTTPException(400, "bad segment")
        if dev not in meta["devices"] or not (0 <= s < e) or not seg["id"]:
            raise HTTPException(400, "bad segment")
        segs.append(seg)
    vad = read_json(p.sdir / "vad.json")
    if vad is None:
        raise HTTPException(404, "vad.json not found")
    with _lock:  # one server per annotator and session: the work file is only written here
        rev = (load_work(p) or {"rev": 0})["rev"]
        if body.get("rev") != rev:  # another window of the same annotator saved in between
            raise HTTPException(409, "transcript changed elsewhere")
        rev += 1
        doc = {"version": 1, "annotator": p.annotator, "rev": rev, "saved_at": datetime.now().isoformat(timespec="seconds"),
               "segments": segs}
        # Both documents are built first and the export is written before the work file, whose rev is the commit:
        # whatever fails, the page's retry (same rev) is accepted and the export is never behind the work file.
        final_text = json.dumps(to_session(p, meta, vad, segs, overlap), indent=1, ensure_ascii=False)
        write_atomic(p.final, final_text)
        write_atomic(p.work, json.dumps(doc, indent=1, ensure_ascii=False))
    return rev


def qa(p: Pilot, validate) -> list[dict]:
    """`corpus validate`'s checks on what is saved so far. The segment id is the page's own, to jump to."""
    final = read_json(p.final)
    if final is None:
        raise HTTPException(409, f"{p.final.name} has not been written yet: nothing saved to check.")
    return [{"level": i.level, "code": i.code, "message": i.message, "segment": i.segment} for i in validate.validate_session(final)]


def _csv_row(*cells) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(cells)
    return buf.getvalue()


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
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    with _lock:
        if key and keys.is_file() and key in keys.read_text(encoding="utf-8").split():
            return {"logged": minutes, "duplicate": True}
        try:  # O_EXCL: of several servers writing the first row at once, exactly one writes the header
            fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(_csv_row(*TIMELOG_HEADER))
        except FileExistsError:
            pass
        fd = os.open(log, flags, 0o644)  # one write per row, so rows of different servers do not interleave
        with os.fdopen(fd, "a", encoding="utf-8", newline="") as f:
            f.write(_csv_row(p.annotator, p.pid, task, f"{minutes:g}", note))
        if key:
            fd = os.open(keys, flags, 0o644)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(key + "\n")
    return {"logged": minutes}


def make_router(p: Pilot, validate) -> APIRouter:
    r = APIRouter()

    @r.get("/api/pilot/qa")
    def qa_route():
        return {"issues": qa(p, validate)}

    @r.post("/api/pilot/timelog")
    def timelog_route(body: dict = Body(...)):
        return log_time(p, body)

    return r
