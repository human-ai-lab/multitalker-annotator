"""Transcribe a session in the browser: waveform, playback and four lines per speech segment
(text as written, yomigana, pitch accent, romaji; the readings are drafted by tools.reading and then
corrected, the pitch is filled in by hand: one of L / H / D per mora of the yomigana), plus one emotion
label per segment and the ratings below.

    python -m tools.annotate recordings/<session>     (or the recordings folder, to pick a session)

Opens http://127.0.0.1:8765/annotate on this machine only; it needs no certificate and no iPads.
Sessions are made by the recorder (github.com/human-ai-lab/multitalker-recorder); without a path
this looks in ./recordings, then in the recorder's recordings/ folder next to this repo.

Timeline: if the session has been aligned (tools.align) the aligned tracks are used and the transcript
is saved in aligned/, next to draft.rttm and utterances.tsv. Otherwise the raw tracks are used and the
transcript is saved in the session folder (fine for one device; align first when there are several).

Output, rewritten on every change:
  transcript.json   segments (device, speaker, start, end, emotion, text, kana, pitch, romaji and the ratings)
                    - what the page loads again
  transcript.tsv    speaker, device, start_s, end_s, dur_s, emotion, text, kana, pitch, romaji, then the ratings:
                    valence, arousal, engagement, cognitive_load, certainty, confused, drowsy, dominance, rapport,
                    politeness - the columns of utterances.tsv plus the transcript lines and the ratings

Ratings, in three panels on the page, each one optional:
  Affective   valence (1 unpleasant .. 9 pleasant) and arousal (1 sleepy .. 9 aroused), one click on the Affect Grid
  Cognitive   engagement (1 disengaged .. 9 engaged), cognitive_load (1 effortless .. 9 high mental effort),
              certainty (1 uncertain .. 9 confident); confused and drowsy are yes/no
  Social      dominance (1 submissive .. 9 dominant: how the speaker acts toward the others), rapport (1 cold,
              distant .. 9 warm, connected), politeness (1 blunt, rude .. 9 very polite)
A scale is empty until someone rates the segment; a yes/no is 1 when marked, else empty. With face video (aligned/video.json from tools.align) the page shows the selected speaker's face in
sync with the playhead.

Emotion: a segment starts with the emotion the speaker had tapped during most of it (neutral when nothing
was tapped) and the annotator can change it. The taps themselves are never rewritten: they stay in
session.json / aligned/emotions.tsv, and the page shows them as a thin strip under each waveform.

In the yomigana a ＊ after a mora marks a devoiced vowel (し＊ -> shI in the romaji). The pitch line has
one letter per mora, grouped like the words of the yomigana: L low, H high, D devoiced (and low),
_ not filled in yet. Example: です＊ -> pitch "LD", romaji "desU".
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import webbrowser
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import APIRouter, Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from scipy.ndimage import median_filter

from tools import fsio
from tools import pilot as pilot_mod
from tools import auth as auth_mod
from tools import reading
from tools.progress import Progress
from tools.schedule_meta import schedule_info
from tools.serve import Directory, Serve
from tools.common import CHANGED, CHIRP_DUR, ROOM_MICS, follows, history_mode, in_range, is_done, load_session, read_text, recorder_repo
from tools.draft_rttm import AI_RE, frame_energy_db, segments
from tools.utterances import UNLABELED, read_rttm

STATIC = Path(__file__).parent.parent / "static"
PEAK_HZ = 200          # waveform resolution sent to the page (min/max pairs per second, roughly)
MAX_SEGMENTS, MAX_TEXT = 20000, 5000
ASR_DRAFT = "asr_draft.json"   # next to transcript.json: the first-draft text for the segments Auto-segment will make (tools.asr_draft)
SCRIPTS = ("text", "kana", "pitch", "romaji")  # as written (kanji), yomigana, pitch per mora, romaji
# Ratings of a segment, by dimension (the transcript.tsv columns, in this order). Scales are 1-9, None when not
# rated; flags are True when marked. Affective: valence, arousal. Cognitive: engagement, cognitive_load,
# certainty, confused, drowsy. Social: dominance (how the speaker acts toward the others), rapport, politeness.
RATINGS = ("valence", "arousal", "engagement", "cognitive_load", "certainty", "confused", "drowsy",
           "dominance", "rapport", "politeness")
FLAGS = ("confused", "drowsy")
SCALES = tuple(k for k in RATINGS if k not in FLAGS)
DEFAULT_EMOTION = "neutral"  # an id from static/emotions.js; a segment nobody labelled is this
GRACE_S = 3   # seconds open downloads get when the server is told to stop; a paused player would hold it for ever
NO_EMOTION = (UNLABELED, "-")   # what utterances.tsv writes when nothing was tapped, and for the AI agent (it has no buttons)
HINTS = {"emotions.tsv": ("device", "start_s", "end_s", "emotion"), "markers.tsv": ("time_s",), "alignment.json": (), "video.json": ()}   # what
# tools.align writes next to the tracks and the page can do without; for a table, the columns it must have
_save_lock = threading.Lock()
log = logging.getLogger(__name__)


# ---------------- session layout ----------------
def find_session(rec: Path, sid: str) -> tuple[Path, dict]:
    """Session folder + its session.json. `sid` is the folder name (folders may have been renamed)."""
    if not sid or sid.startswith(".") or any(c in sid for c in "/\\\x00"):
        raise HTTPException(404)
    sdir = rec / sid
    if not (sdir / "session.json").is_file():
        raise HTTPException(404)
    try:
        meta = load_session(sdir)
    except (OSError, ValueError) as e:
        raise HTTPException(409, f"session.json of {sid} cannot be read ({e}).")
    if not isinstance(meta, dict) or not isinstance(meta.get("devices"), dict):
        raise HTTPException(409, f"session.json of {sid} does not list its devices.")
    return sdir, meta


def timeline(sdir: Path, meta: dict) -> tuple[str, Path]:
    """("aligned", aligned/) once tools.align has run, else ("raw", session folder)."""
    adir = sdir / "aligned"
    if any((adir / f"{k}.wav").is_file() for k in meta["devices"]):
        return "aligned", adir
    return "raw", sdir


@lru_cache(maxsize=4096)
def _audio(path: str, mtime_ns: int, size: int) -> tuple[int, float] | None:
    try:
        i = sf.info(path)
    except (RuntimeError, OSError):   # soundfile's own errors are RuntimeErrors
        return None
    return (i.samplerate, i.duration) if i.frames and i.samplerate else None


def audio_info(path: Path) -> tuple[int, float] | None:
    """(sample rate, seconds) of a WAV; None when there is no such file, it cannot be read, or it holds no sound at all.
    Remembered per file version: the session list asks for every track of every recording."""
    try:
        st = path.stat()
    except OSError:
        return None
    return _audio(str(path), st.st_mtime_ns, st.st_size) if path.is_file() else None


def track_files(meta: dict, base: Path) -> dict[str, Path]:
    """device -> WAV on the current timeline; speaker iPads first, room mics last. A damaged or empty WAV counts as no
    audio, like a missing one: the other tracks still open, and what was typed for this one is kept (save_transcript)."""
    keys = sorted(meta["devices"], key=lambda k: (k in ROOM_MICS, k))
    return {k: base / f"{k}.wav" for k in keys if audio_info(base / f"{k}.wav")}


def speaker_name(meta: dict, key: str) -> str:
    """The speaker of a device, named as in the recorder's tables: the participant's id, "AI" for an AI agent, else the device."""
    sid = (meta["devices"].get(key) or {}).get("speaker_id")
    return sid or (("AI" if key == "ai" else key.upper()) if AI_RE.fullmatch(key) else key)


def read_table(path: Path, need: tuple[str, ...]) -> list[dict]:
    """The rows of one of the recorder's tab-separated tables; ValueError if it is not one, with the columns `need`. It
    writes them without quoting, so a `"` in a marker's label is just a character (the csv module would otherwise swallow
    every line up to the next one)."""
    table = csv.DictReader(io.StringIO(read_text(path), newline=""), delimiter="\t", quoting=csv.QUOTE_NONE)
    try:
        for k in need:
            if k not in (table.fieldnames or ()):
                raise ValueError(f"it has no column {k!r}")
        return list(table)
    except csv.Error as e:
        raise ValueError(str(e))


def hints(base: Path, name: str) -> list[dict]:
    """The rows of a table the page can do without: none if it is not there, or cannot be read (damaged_hints says so)."""
    try:
        return read_table(base / name, HINTS[name])
    except (OSError, ValueError):
        return []


def damaged_hints(base: Path) -> list[str]:
    """The files of HINTS that are there but cannot be read. The recording opens without them, and the page says what is missing."""
    out = []
    for name, need in HINTS.items():
        try:
            read_table(base / name, need) if need else json.loads(read_text(base / name))
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            out.append(name)
    return out


def emotion_ranges(sdir: Path, meta: dict, tl: str, base: Path, durations: dict[str, float]) -> dict[str, list]:
    """device -> [[start_s, end_s, emotion], ...] on the current timeline."""
    out: dict[str, list] = defaultdict(list)
    if tl == "aligned":
        for r in hints(base, "emotions.tsv"):
            try:
                if r["emotion"]:
                    out[r["device"]].append([float(r["start_s"]), float(r["end_s"]), r["emotion"]])
            except (TypeError, ValueError):
                continue   # a line cut off half way
    else:
        for key, d in meta["devices"].items():
            sr, dur = d.get("sample_rate"), durations.get(key)
            if not sr or dur is None:
                continue
            # a tap the recorder could not place yet (its device never sent audio) has "frame": null
            evs = sorted((e for e in d.get("emotions") or [] if isinstance(e.get("frame"), (int, float))), key=lambda e: e["frame"])
            for i, e in enumerate(evs):
                a = e["frame"] / sr
                b = evs[i + 1]["frame"] / sr if i + 1 < len(evs) else dur
                if b > a:
                    out[key].append([round(a, 3), round(min(b, dur), 3), e["emotion"]])
    return {k: sorted(v) for k, v in out.items()}


def chirp_times(sdir: Path, meta: dict, tl: str, key: str) -> list[float]:
    """Where the sync chirps sit in one track (seconds, roughly +/- 0.1 s)."""
    chirps = [c for c in meta.get("chirps", []) if c.get("server_ms")]
    if tl == "raw":
        t0 = meta["devices"][key].get("first_sample_server_ms")
        return [(c["server_ms"] - t0) / 1000 for c in chirps] if t0 else []
    try:
        start_at = float(json.loads(read_text(sdir / "aligned" / "alignment.json"))["start_chirp_at_s"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    ref = next((c["server_ms"] for c in chirps if c.get("label") == "start"), None)
    return [start_at + (c["server_ms"] - ref) / 1000 for c in chirps] if ref else []


def marks(sdir: Path, meta: dict, tl: str, base: Path, first_key: str | None) -> list[dict]:
    """Admin markers and chirps for the ruler. Raw timeline: relative to the first track."""
    out = []
    if first_key:
        out += [{"t": round(t, 3), "label": "chirp", "kind": "chirp"} for t in chirp_times(sdir, meta, tl, first_key)]
    if tl == "aligned":
        for r in hints(base, "markers.tsv"):
            try:
                out.append({"t": float(r["time_s"]), "label": r.get("label") or "marker", "kind": "marker"})
            except (TypeError, ValueError):
                continue
    elif first_key:
        t0 = meta["devices"][first_key].get("first_sample_server_ms")
        if t0:
            out += [{"t": round((m["server_ms"] - t0) / 1000, 3), "label": m.get("label") or "marker", "kind": "marker"}
                    for m in meta.get("markers", []) if m.get("server_ms")]
    return sorted((m for m in out if m["t"] >= 0), key=lambda m: m["t"])


# ---------------- waveform peaks ----------------
@lru_cache(maxsize=96)   # about 0.7 MB per half hour of audio; a few annotators with four or five tracks each
def _peaks(path: str, mtime_ns: int, size: int) -> bytes:
    """int8 (min, max) pairs, one pair per sr // PEAK_HZ samples. Cached per file version."""
    info = sf.info(path)
    hop = max(1, info.samplerate // PEAK_HZ)
    lo, hi, carry = [], [], np.zeros(0, np.float32)
    for blk in sf.blocks(path, blocksize=hop * 4000, dtype="float32", always_2d=True):
        x = np.concatenate([carry, blk.mean(axis=1)])
        n = len(x) // hop
        fr = x[: n * hop].reshape(n, hop)
        lo.append(fr.min(axis=1))
        hi.append(fr.max(axis=1))
        carry = x[n * hop:]
    if len(carry):
        lo.append(np.array([carry.min()]))
        hi.append(np.array([carry.max()]))
    if not lo:
        return b""
    lo, hi = np.concatenate(lo), np.concatenate(hi)
    # Scale to the loud end of the speech, not to the single loudest click (the chirp), and clip.
    ref = max(float(np.percentile(np.maximum(-lo, hi), 99.8)), 1e-6)
    q = np.empty(2 * len(lo), np.int8)
    q[0::2] = np.clip(np.round(lo / ref * 100), -127, 127)
    q[1::2] = np.clip(np.round(hi / ref * 100), -127, 127)
    return q.tobytes()


def peaks(path: Path) -> bytes:
    st = path.stat()
    return _peaks(str(path), st.st_mtime_ns, st.st_size)


# ---------------- draft segments ----------------
def in_chirp(s: float, t: float, chirps: list[float], margin: float) -> float:
    """The share of [s, t] that is a sync chirp (`margin` seconds around it included): loud, but not speech."""
    return sum(max(0.0, min(t, c + CHIRP_DUR + margin) - max(s, c - margin)) for c in chirps) / (t - s)


def silence_segments(path: Path, chirps: list[float], snr_db: float = 12.0, below_loud_db: float = 25.0,
                     min_dur: float = 0.3, min_gap: float = 0.45, pad: float = 0.12) -> list[tuple[float, float]]:
    """Speech stretches of one track, split at pauses. A starting point, like draft.rttm.

    A frame counts as speech when it is clearly above the noise floor AND within `below_loud_db` of
    the loud end of the track; the second test is what separates sentences, because breaths and room
    sound between them sit well above the floor of a quiet room.
    """
    info = audio_info(path)
    if not info:
        return []
    e, _ = frame_energy_db(path, None)
    if not len(e):
        return []
    dur = info[1]
    thr = max(np.percentile(e, 10) + snr_db, np.percentile(e, 95) - below_loud_db)
    active = median_filter((e > thr).astype(np.uint8), size=7) > 0
    out = []
    for s, t in segments(active, min_dur, min_gap):
        if in_chirp(s, t, chirps, 0.4) < 0.6:
            out.append([float(s), float(t)])
    for i, seg in enumerate(out):  # a little air on both sides, without touching the neighbours
        lo = (out[i - 1][1] + seg[0]) / 2 if i else 0.0
        seg[0] = max(lo, seg[0] - pad)
    for i, seg in enumerate(out):
        hi = (seg[1] + out[i + 1][0]) / 2 if i + 1 < len(out) else dur
        seg[1] = min(hi, seg[1] + pad, dur)
    return [(round(s, 3), round(t, 3)) for s, t in out]


def draft(sdir: Path, meta: dict, tl: str, base: Path, devices: list[str]) -> dict:
    """Draft segments for `devices`: utterances.tsv, else draft.rttm, else silence detection."""
    files = track_files(meta, base)
    want = [d for d in devices if d in files]
    to_device = {speaker_name(meta, k): k for k in meta["devices"]} | {k: k for k in meta["devices"]} | \
                {d["speaker_id"]: k for k, d in meta["devices"].items() if d.get("speaker_id")}
    def device_of(who: str) -> str:   # draft_rttm calls the channels of a lav receiver lav_ch1, lav_ch2, ...: one track here
        return to_device.get(who) or ("lav" if "lav" in meta["devices"] and re.fullmatch(r"lav_ch\d+", who) else "")
    rows: list[dict] = []
    source = ""
    if tl == "aligned" and (base / "utterances.tsv").exists():
        source = "utterances.tsv"
        try:
            for r in read_table(base / "utterances.tsv", ("speaker", "start_s", "end_s")):
                row = {"device": r.get("device") or device_of(r["speaker"]), "who": r["speaker"], "start": float(r["start_s"]), "end": float(r["end_s"])}
                if r.get("emotion") and r["emotion"] not in NO_EMOTION:  # already worked out there (maybe with --shift)
                    row["emotion"] = r["emotion"]
                rows.append(row)
        except (OSError, ValueError, TypeError) as e:   # never half of it: the missing speech would not be noticed
            raise HTTPException(409, f"aligned/utterances.tsv cannot be read ({e}): run `python -m tools.utterances` again.")
    elif tl == "aligned" and (base / "draft.rttm").exists():
        source = "draft.rttm"
        try:
            found = read_rttm(base / "draft.rttm")
            if not found and (base / "draft.rttm").read_bytes() not in (b"\n", b"\r\n"):   # what the recorder writes when nobody spoke
                raise ValueError("it has no SPEAKER lines")
        except (OSError, ValueError, IndexError) as e:
            raise HTTPException(409, f"aligned/draft.rttm cannot be read ({e}): run `python -m tools.draft_rttm` again.")
        for spk, segs in found.items():
            rows += [{"device": device_of(spk), "who": spk, "start": s, "end": e} for s, e in segs]
    lost = Counter(r["who"] or "?" for r in rows if r["device"] not in meta["devices"])   # said on the page: it must not look like silence
    if source:   # these come from the level of each track alone, so each speaker has a "segment" that is the start chirp
        chirps = chirp_times(sdir, meta, tl, "")
        rows = [{k: v for k, v in r.items() if k != "who"} for r in rows
                if r["device"] in want and r["end"] > r["start"] and in_chirp(r["start"], r["end"], chirps, 0.15) < 0.8]
    else:
        source = "silence"
        speakers = [d for d in files if d not in ROOM_MICS]   # of the recording, not of `devices`: the page asks for the tracks without segments
        for dev in want if not speakers else [d for d in want if d in speakers]:  # a room mic hears everyone: only draft it when it is all there is
            for s, e in silence_segments(files[dev], chirp_times(sdir, meta, tl, dev)):
                rows.append({"device": dev, "start": s, "end": e})
    rows.sort(key=lambda r: (r["start"], r["device"]))
    texts, warning = asr_texts(base)
    if warning is None and tl == "aligned" and not (base / ASR_DRAFT).exists() and (sdir / ASR_DRAFT).is_file():
        warning = (f"{ASR_DRAFT} in the session folder was made before the session was aligned, on another timeline, so its text is not used. "
                   "Run `python -m tools.asr_draft` again.")
    n = 0
    for r in rows:
        t = texts.get((r["device"], round(r["start"], 3), round(r["end"], 3)))
        if t:       # exact boundaries only: if the segmentation changed since tools.asr_draft ran, no stale text is attached
            r["text"], r["asr"] = t, True
            n += 1
    out = {"source": source, "segments": rows, "asr": n}
    if warning:
        out["asr_warning"] = warning
    if lost:
        out["warning"] = (f"{source} also has speech of {', '.join(f'{who} ({k} segments)' for who, k in sorted(lost.items()))}, who is on no device of this "
                          f"recording, so it was left out. Was an ID changed since? Then make {source} again with the recorder's tools.")
    return out


def asr_texts(base: Path) -> tuple[dict[tuple[str, float, float], str], str | None]:
    """((device, start, end) -> text from asr_draft.json (written by tools.asr_draft), a warning for the page or None).
    Auto-segment must work without the file, so a damaged or out-of-date one gives no text, never an error; but the
    page is told, because "no text" would otherwise read as "the recognizer heard nothing". No file: no warning."""
    path = base / ASR_DRAFT
    if not path.exists():
        return {}, None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        texts = {(g["device"], round(float(g["start"]), 3), round(float(g["end"]), 3)): g["text"].strip()
                 for g in doc["segments"] if isinstance(g["text"], str) and g["text"].strip()}
        made_for = (doc.get("source") or {}).get("alignment_sha1")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        return {}, f"{ASR_DRAFT} could not be read, so no ASR text was attached. Run `python -m tools.asr_draft` again."
    if made_for and made_for != pilot_mod.sha1_file(base / "alignment.json"):   # the tracks were aligned again after the text was made
        return {}, f"{ASR_DRAFT} was made for an earlier alignment of this session, so its text is not used. Run `python -m tools.asr_draft` again."
    return texts, None


# ---------------- face video ----------------
_remux_lock = threading.Lock()


def face_videos(sdir: Path, tl: str, base: Path) -> dict[str, dict]:
    """device -> {file, offset, rate, duration} from aligned/video.json (tools.align). The page shows
    video_time = (aligned_time - offset) / rate. A rendered aligned/<device>.mp4 is already on the timeline."""
    if tl != "aligned":
        return {}
    try:
        vj = json.loads(read_text(base / "video.json"))
        videos = dict(vj.get("videos") or {})
    except (OSError, ValueError, TypeError, AttributeError):
        return {}
    out = {}
    for k, v in videos.items():
        try:
            ren, src = str(v.get("aligned") or ""), str(v.get("source") or "")
            if ren and Path(ren).name == ren and (base / ren).is_file():
                out[k] = {"file": base / ren, "offset": 0.0, "rate": 1.0, "duration": float(vj.get("length_s") or 0)}
            elif src and Path(src).name == src and (sdir / src).is_file():
                out[k] = {"file": sdir / src, "offset": float(v["offset_s"]), "rate": float(v["rate"]),
                          "duration": float(v.get("duration_s") or 0)}
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return out


def playable(path: Path, base: Path) -> Path:
    """The iPads' MediaRecorder writes fragmented MP4, which browsers seek in slowly. The page gets a copy with
    its index at the front: streams copied, not re-encoded, timestamps kept. Made once, in aligned/.cache/."""
    if path.parent == base or path.suffix != ".mp4" or not shutil.which("ffmpeg"):
        return path   # a rendered video is a normal MP4 already
    cache = base / ".cache" / path.name
    try:
        with _remux_lock:
            if cache.is_file() and cache.stat().st_mtime >= path.stat().st_mtime:
                return cache
            cache.parent.mkdir(exist_ok=True)
            tmp = cache.with_name(cache.stem + ".tmp.mp4")
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c", "copy", "-copyts",
                                "-movflags", "+faststart", str(tmp)], capture_output=True, stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                tmp.unlink(missing_ok=True)
                return path
            os.replace(tmp, cache)
    except OSError as e:   # a full disk, a read-only folder: the original plays too, it only seeks slowly
        log.warning("no copy of %s for fast seeking: %s", path.name, e)
        return path
    return cache


# ---------------- transcript ----------------
RECOVER_HINT = "To restore the newest backup, run: python -m tools.annotate --recover <session folder>"


def recover_hint(stem: str) -> str:
    return RECOVER_HINT + (f" --annotator {stem.removeprefix('transcript_')}" if stem != "transcript" else "")


@in_range
def parse_transcript(t: dict) -> dict:
    """The {rev, digest, writer, segments} in a transcript.json document; ValueError/TypeError if its shape is wrong.
    The one rule for 'can this file be opened', shared by the loader, the backups and --recover."""
    raw = t.get("segments", [])
    if not isinstance(raw, list) or not all(isinstance(g, dict) for g in raw):
        raise ValueError("'segments' is not a list of segments")
    if not all(math.isfinite(float(g.get(k))) for g in raw for k in ("start", "end")):   # Infinity: a page could not read the answer
        raise ValueError("a segment without usable times")
    segs = [{k: g.get(k, "") for k in ("id", "device", "start", "end", "emotion", *SCRIPTS)} | _ratings(g) | _asr_flag(g) for g in raw]
    return {"rev": int(t.get("rev", 0)), "digest": str(t.get("digest") or ""), "writer": str(t.get("writer") or ""), "segments": segs}


def load_transcript(base: Path, stem: str = "transcript") -> dict:
    """<stem>.json (transcript.json; transcript_<annotator>.json on a shared server) as {rev, digest, segments}. No file:
    a new transcript (rev 0). A file that exists but cannot be read raises fsio.Unreadable: it must never be taken
    for a new transcript and saved over."""
    path = base / f"{stem}.json"
    t = fsio.read_doc(path, recover_hint(stem))
    if t is None:
        return {"rev": 0, "digest": "", "writer": "", "segments": []}
    try:
        return parse_transcript(t)
    except (TypeError, ValueError) as e:
        raise fsio.Unreadable(fsio.describe(path, e, recover_hint(stem)))


def _asr_flag(g: dict) -> dict:
    """{"asr": True} on a segment whose text came from tools.asr_draft and has not been checked yet; nothing otherwise
    (so a transcript without ASR text is byte-for-byte what it always was)."""
    return {"asr": True} if g.get("asr") is True and str(g.get("text") or "").strip() else {}


def _ratings(g: dict) -> dict:
    return {k: g.get(k) is True if k in FLAGS else _rating(g.get(k)) for k in RATINGS}


def _rating(v) -> int | None:
    """An affect rating: a whole number 1-9, anything else is 'not rated'."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() and 1 <= f <= 9 else None


def _emotion_for(ranges: list, s: float, e: float) -> str:
    """The emotion tapped for the longest TOTAL time within [s, e): what a segment starts with before anyone edits it.
    Time is summed per emotion, so two 2 s stretches of one emotion outweigh a single 3 s stretch of another. A tie goes
    to the emotion that was tapped first in the segment, then to the lower id. Mirrors tappedEmotion in annotate.js."""
    total: dict[str, float] = {}
    first: dict[str, float] = {}
    for a, b, emo in ranges:
        ov = min(e, b) - max(s, a)
        if ov > 1e-9:
            total[emo] = total.get(emo, 0.0) + ov
            first[emo] = min(first.get(emo, float("inf")), max(s, a))
    if not total:
        return DEFAULT_EMOTION
    return min(total, key=lambda k: (-round(total[k], 6), first[k], k))


def _digest(segs: list[dict]) -> str:
    return hashlib.sha1(json.dumps(segs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _table(segs: list[dict]) -> str:
    lines = ["speaker\tdevice\tstart_s\tend_s\tdur_s\temotion\t" + "\t".join((*SCRIPTS, *RATINGS))]
    for g in segs:
        scripts = "\t".join(" ".join(g[k].split()) for k in SCRIPTS)  # tabs / newlines would break the table
        affect = "\t".join(("1" if g[k] else "") if k in FLAGS else ("" if g[k] is None else str(g[k])) for k in RATINGS)
        lines.append(f"{g['speaker']}\t{g['device']}\t{g['start']:.3f}\t{g['end']:.3f}\t"
                     f"{g['end'] - g['start']:.3f}\t{g['emotion']}\t{scripts}\t{affect}")
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=256)
def _not_listed(name: str, why: str) -> None:
    log.warning("The folder %r is not listed: %s", name, why)     # once, not at every look at the list


def is_recording(sdir: Path) -> bool:
    """Is this a recorder's session folder, under a name that can be sent and asked for? One that cannot be entered (lost+found on a disk
    of its own, somebody's private folder) or has no UTF-8 name (unpacked from a Japanese Windows zip) is left out: the others stay."""
    try:
        sdir.name.encode()
        return stat.S_ISREG((sdir / "session.json").stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError) as e:
        _not_listed(sdir.name, str(e))
        return False


def started_ms(meta: dict) -> float:
    """When the recording began, for the list; 0 for anything that is no such time (the list is sorted by it)."""
    t = meta.get("started_at_ms")
    return t if isinstance(t, (int, float)) and 0 < t < 1e15 else 0


def save_transcript(sdir: Path, meta: dict, body: dict, stem: str = "transcript", annotator: str = "") -> int:
    """Write transcript.tsv, then transcript.json. The JSON's rev is the commit, so whatever fails the page's retry
    (same rev) is accepted; and a retry of a save that did go through (response lost) is recognised by its digest.

    Segments of a device with no audio on this timeline are not on the page (it cannot show them), so the page does
    not send them: they are carried over from the stored transcript, never dropped."""
    tl, base = timeline(sdir, meta)
    files = track_files(meta, base)
    raw = body.get("segments")
    if not isinstance(raw, list) or len(raw) > MAX_SEGMENTS:
        raise HTTPException(400, "bad segments")
    durations = {k: audio_info(f)[1] for k, f in files.items()}
    emo = emotion_ranges(sdir, meta, tl, base, durations)

    def norm(r: dict, check_device: bool) -> dict:
        try:
            s, e, dev = float(r["start"]), float(r["end"]), r["device"]
            scripts = {k: str(r.get(k) or "")[:MAX_TEXT] for k in SCRIPTS}
            scripts["pitch"] = re.sub(r"[^LHD_ ]", "", scripts["pitch"])
            emotion = re.sub(r"[^\w-]", "", str(r.get("emotion") or ""))[:32]  # an id, as in static/emotions.js
            if not (0 <= s < e < math.inf) or not isinstance(dev, str) or (check_device and dev not in meta["devices"]):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise HTTPException(400, "bad segment")
        return {"id": str(r.get("id", ""))[:32], "device": dev, "speaker": speaker_name(meta, dev),
                "start": round(s, 3), "end": round(e, 3),
                "emotion": emotion or _emotion_for(emo.get(dev, []), s, e), **scripts, **_ratings(r), **_asr_flag({**r, "text": scripts["text"]})}

    if not all(isinstance(r, dict) for r in raw):
        raise HTTPException(400, "bad segment")
    sent = [norm(r, True) for r in raw]
    with _save_lock:
        try:
            stored = load_transcript(base, stem)
        except fsio.Unreadable as e:
            raise HTTPException(409, str(e))
        sent_devs = {g["device"] for g in sent}
        writer = str(body.get("writer") or "")[:32]
        carried = [norm(g, False) for g in stored["segments"] if g["device"] not in files and g["device"] not in sent_devs]
        segs = sorted(sent + carried, key=lambda g: (g["start"], g["device"]))
        digest = _digest(segs)
        rev = stored["rev"]
        if body.get("rev") != rev:
            if body.get("rev") == rev - 1 and stored["digest"] == digest:
                _rewrite_table(base, segs, stem)   # this very save, retried after its answer was lost: nothing to redo but the table
                return rev
            if not follows(body.get("rev"), rev, stored["writer"], writer):
                raise HTTPException(409, CHANGED)  # another window saved in between: don't overwrite it
            rev = max(rev, body["rev"])
        rev += 1
        doc = {"version": 1, "session_id": meta.get("session_id", sdir.name), "timeline": tl, "rev": rev, "digest": digest, "writer": writer,
               **({"annotator": annotator} if annotator else {}), "saved_at": datetime.now().isoformat(timespec="seconds"), "segments": segs}
        _rewrite_table(base, segs, stem)
        fsio.write_atomic(base / f"{stem}.json", json.dumps(doc, indent=1, ensure_ascii=False), backup=True, valid=parse_transcript,
                          history=history_mode(stored["segments"], segs))
    return rev


def _rewrite_table(base: Path, segs: list[dict], stem: str = "transcript") -> None:
    fsio.write_atomic(base / f"{stem}.tsv", _table(segs))


# ---------------- HTTP ----------------
def _mine(serve: Serve, user, sid: str) -> tuple[dict | None, dict | None]:
    a = serve.assignment(user, sid)
    try:
        return a, (serve.progress.get(a["id"]) if a and serve.progress else None)
    except (fsio.Unreadable, OSError) as e:   # the counts are not worth keeping somebody from their recording
        log.error("%s", e)
        return a, None


def _assign_row(a: dict | None, progress: dict | None = None) -> dict | None:
    """What the page shows of an assignment (id, role, due date, tasks, status), never the other annotator's."""
    return {**{k: a.get(k) for k in ("id", "role", "pilot_id", "due", "tasks")}, "status": (progress or {}).get("status", "assigned")} if a else None


def make_router(rec_dir: Callable[[], Path], pilot=None, overlap=None, serve: Serve | None = None) -> APIRouter:
    """`pilot` (tools.pilot.Pilot) switches the page to the pilot's three tasks; `overlap` is corpus.overlap.

    `serve` (tools.serve.Serve) is the shared-server mode: who is asking, and with it which recordings are theirs,
    which pilot workspace they work in (the fixed `pilot` is then not used) and which files their work goes to."""
    r = APIRouter()

    def me(request: Request):
        return serve.user(request) if serve else None

    def pilot_of(request: Request, sid: str):
        """The pilot workspace for this request: the one fixed at startup, or, on a shared server, this user's."""
        return serve.pilot_for(serve.user(request), sid, rec_dir()) if serve else pilot

    def find(request: Request, sid: str) -> tuple[Path, dict]:
        if pilot and sid != pilot.session:  # the pilot's files belong to one recording; no other may be opened or saved
            raise HTTPException(404)
        sdir, meta = find_session(rec_dir(), sid)
        if serve:
            serve.check(serve.user(request), sdir.name, meta)
        return sdir, meta

    def stem_of(request: Request) -> str:
        return serve.stem(serve.user(request)) if serve else "transcript"

    @r.get("/annotate")
    def page():
        return FileResponse(STATIC / "annotate.html")

    @r.get("/api/annotate/sessions")
    def sessions(request: Request):
        out = []
        root = rec_dir()
        user, stem = me(request), stem_of(request)
        for sdir in root.iterdir() if root.is_dir() else []:
            if sdir.name.startswith(".") or (pilot and sdir.name != pilot.session) or not is_recording(sdir):
                continue
            try:
                meta = load_session(sdir)
                if serve and serve.refusal(user, sdir.name, meta):
                    continue   # not theirs, or they spoke in it: it is not listed
                tl, base = timeline(sdir, meta)
                try:
                    p = pilot_of(request, sdir.name)
                except HTTPException:
                    p, unavailable = None, True   # an assignment this server cannot serve: still listed, opening it says why
                else:
                    unavailable = False
                try:   # pilot mode has its own working file
                    segs = [] if unavailable else ((pilot_mod.load_work(p) or {"segments": []}) if p else load_transcript(base, stem))["segments"]
                    bad = False
                except (fsio.Unreadable, HTTPException):
                    segs, bad = [], True   # listed, flagged: it must not look like "not started"
                dur = max((d["frames"] / d["sample_rate"] for d in meta["devices"].values()
                           if d.get("frames") and d.get("sample_rate")), default=None)
                row = {"id": sdir.name, "name": meta.get("name") or sdir.name, "timeline": tl,
                       "started_at_ms": started_ms(meta), "duration": dur,
                       "tracks": list(track_files(meta, base)),
                       **({"schedule": schedule_info(meta), "assignment": _assign_row(*_mine(serve, user, sdir.name))} if serve else {}),
                       "unreadable": bad, "unavailable": unavailable, "segments": len(segs), "done": sum(map(is_done, segs))}
                json.dumps(row, allow_nan=False, ensure_ascii=False).encode()   # can it be sent? NaN, half an emoji: here it costs this row, later the list
                out.append(row)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError):   # a broken session.json: it must not hide the other recordings
                if not serve or user.admin:   # nor vanish itself. Annotators are not told: who may open it stands in that file
                    out.append({"id": sdir.name, "name": sdir.name, "broken": True, "started_at_ms": 0, "tracks": [], "segments": 0, "done": 0})
        return sorted(out, key=lambda s: (-s["started_at_ms"], s.get("broken", False), s["id"]))   # without a time: not in the disk's own order

    @r.get("/api/annotate/s/{sid}")
    def info(request: Request, sid: str):
        sdir, meta = find(request, sid)
        pilot = pilot_of(request, sdir.name)
        tl, base = timeline(sdir, meta)
        files = track_files(meta, base)
        try:
            transcript = {"rev": 0, "segments": []} if pilot else load_transcript(base, stem_of(request))  # pilot mode has its own working file
        except fsio.Unreadable as e:
            raise HTTPException(409, str(e))
        infos = {k: audio_info(f) for k, f in files.items()}   # (sample rate, seconds)
        emo = emotion_ranges(sdir, meta, tl, base, {k: dur for k, (_, dur) in infos.items()})
        url = f"/api/annotate/s/{quote(sid)}"
        faces = face_videos(sdir, tl, base)
        user = me(request)
        tracks = [{"device": k, "speaker": serve.label(user, meta, k) if serve else speaker_name(meta, k), "duration": dur,
                   "peaks_rate": sr / max(1, sr // PEAK_HZ),
                   "audio": f"{url}/audio/{k}", "peaks": f"{url}/peaks/{k}", "emotions": emo.get(k, []),
                   "video": {"url": f"{url}/video/{k}", **{x: faces[k][x] for x in ("offset", "rate", "duration")}}
                   if k in faces else None, "room": k in ROOM_MICS}
                  for k, (sr, dur) in infos.items()]
        out = {"id": sid, "name": meta.get("name") or sid, "timeline": tl, "tracks": tracks,
               "mix": f"{url}/audio/mix_mono" if tl == "aligned" and (base / "mix_mono.wav").is_file() else None,
               "marks": marks(sdir, meta, tl, base, next(iter(files), None)),
               "readings": reading.available(),  # can yomigana be drafted from the text?
               "transcript": transcript}
        if serve:
            out["as"] = user.code   # the page sends it back with every write (Serve.bound)
            out["schedule"] = schedule_info(meta)
            out["assignment"] = _assign_row(*_mine(serve, user, sdir.name))
        out["hidden"] = {k: n for k in sorted({g["device"] for g in transcript["segments"]} - set(files))
                         if (n := sum(1 for g in transcript["segments"] if g["device"] == k))}  # kept, but not shown: no audio
        if not pilot and tl == "aligned" and not transcript["rev"] and (sdir / f"{stem_of(request)}.json").is_file():
            out["unaligned_transcript"] = True   # made before tools.align ran, on another timeline: say so, or it looks lost
        out["damaged"] = [k for k in meta["devices"] if k not in files and (base / f"{k}.wav").is_file()]   # there, but cannot be played
        out["damaged_files"] = damaged_hints(base) if tl == "aligned" else []
        if pilot:  # the pilot's own working segments replace the page's transcript; no readings, no emotions
            out |= pilot_mod.state(pilot, meta, files) | {"readings": False}
            miss = pilot_mod.missing_tracks(out["transcript"], files)
            if miss:  # the page drops segments it has no track for, and the next save would delete them
                raise HTTPException(409, f"No audio for {miss} on this timeline: run `python -m tools.align` again.")
        return out

    def wav(request: Request, sid: str, name: str) -> Path:
        sdir, meta = find(request, sid)
        base = timeline(sdir, meta)[1]
        if name != "mix_mono" and name not in meta["devices"]:
            raise HTTPException(404)
        f = base / f"{name}.wav"
        if not f.is_file():
            raise HTTPException(404)
        return f

    @r.get("/api/annotate/s/{sid}/audio/{name}")
    def audio(request: Request, sid: str, name: str):
        return FileResponse(wav(request, sid, name), media_type="audio/wav")  # supports Range, so seeking is instant

    @r.get("/api/annotate/s/{sid}/video/{name}")
    def video(request: Request, sid: str, name: str):
        sdir, meta = find(request, sid)
        tl, base = timeline(sdir, meta)
        fv = face_videos(sdir, tl, base).get(name)
        if not fv:
            raise HTTPException(404)
        f = playable(fv["file"], base)
        return FileResponse(f, media_type="video/webm" if f.suffix == ".webm" else "video/mp4")  # Range: instant seeks

    @r.get("/api/annotate/s/{sid}/peaks/{name}")
    def peaks_route(request: Request, sid: str, name: str):
        return Response(peaks(wav(request, sid, name)), media_type="application/octet-stream")

    @r.get("/api/annotate/s/{sid}/draft")
    def draft_route(request: Request, sid: str, devices: str = ""):
        sdir, meta = find(request, sid)
        tl, base = timeline(sdir, meta)
        return draft(sdir, meta, tl, base, [d for d in devices.split(",") if d])

    @r.post("/api/annotate/reading")
    def reading_route(body: dict = Body(...)):
        """Draft readings. {text, prev_text} -> kana + romaji; {kana, prev_kana} -> romaji.
        The prev_* results tell the page whether a field still holds an untouched draft."""
        cut = lambda k: str(body.get(k) or "")[:MAX_TEXT]
        if "text" in body:
            new, old = reading.readings(cut("text")), reading.readings(cut("prev_text"))
            return {"kana": new["kana"], "romaji": new["romaji"], "prev_kana": old["kana"], "prev_romaji": old["romaji"]}
        return {"romaji": reading.romaji(cut("kana")), "prev_romaji": reading.romaji(cut("prev_kana"))}

    @r.put("/api/annotate/s/{sid}/transcript")
    def save(request: Request, sid: str, body: dict = Body(...)):
        if serve:
            serve.bound(request, body)   # first: somebody else may not open this recording at all, and "not found" would not say why
        sdir, meta = find(request, sid)
        pilot = pilot_of(request, sdir.name)
        user = me(request)
        if pilot:
            rev = pilot_mod.save(pilot, meta, body, overlap, track_files(meta, timeline(sdir, meta)[1]))
        else:
            rev = save_transcript(sdir, meta, body, stem_of(request), user.code if user else "")
        if serve:
            rows = body["segments"]
            serve.note(user, sdir.name, segments=len(rows), rev=rev, done=sum(map(is_done, rows)))
        return {"rev": rev}

    if serve:
        @r.post("/api/annotate/s/{sid}/done")
        def mark_done(request: Request, sid: str, body: dict = Body(...)):
            """The annotator says they are finished (or reopens it): the status the scheduler is told."""
            serve.bound(request, body)
            sdir, meta = find(request, sid)
            user = serve.user(request)
            if not serve.assignment(user, sdir.name):
                raise HTTPException(404, "This recording is not assigned to you.")
            on = body.get("done") is True
            if not serve.note(user, sdir.name, status="done" if on else "in_progress"):
                raise HTTPException(503, "The server could not record this. Your transcript is saved; try again, and tell the admin if it stays like this.")
            return {"done": on}

        @r.get("/api/annotate/report")
        def report(request: Request):
            """Who is where with which assignment (admins only): the page behind /annotate/report."""
            user = serve.user(request)
            if not user.admin:
                raise HTTPException(403, "admins only")
            warnings, rows, today = serve.warnings(rec_dir()), [], datetime.now().date().isoformat()
            try:
                prog = serve.progress.all() if serve.progress else {}
            except (fsio.Unreadable, OSError) as e:
                prog = {}
                warnings.insert(0, f"The progress counts cannot be read: {e}")
            for a in serve.dir.assignments:
                p = prog.get(a["id"], {})
                status = p.get("status", "assigned")
                code, name = serve.called(a["user"])
                rows.append({"id": a["id"], "session": a["session"], "user": a["user"], "name": name,
                             "code": code, "role": a["role"], "pilot_id": a.get("pilot_id"), "due": a.get("due"),
                             "status": status, "segments": p.get("segments", 0), "done": p.get("done", 0), "minutes": p.get("minutes", 0),
                             "overdue": bool(a.get("due") and a["due"] < today and status != "done"),
                             "reported": bool(p.get("sent") and p["sent"] >= p.get("updated", 0)), "conflict": bool(p.get("conflict")),
                             "last": p.get("updated"), "error": p.get("error")})
            return {"today": today, "warnings": warnings, "reporting": bool(serve.progress and serve.progress.client),   # is there a scheduler to tell?
                    "rows": sorted(rows, key=lambda x: (x["status"] == "done", x["due"] or "9999", x["session"]))}

        @r.get("/annotate/report")
        def report_page(request: Request):
            if not serve.user(request).admin:
                raise HTTPException(403, "admins only")
            return FileResponse(STATIC / "report.html")

    return r


def default_recordings() -> Path:
    """recordings/ here, else the recorder repo's recordings/ next to this one (the usual layout), else recordings/."""
    here = Path(__file__).parent.parent
    for c in (here / "recordings", recorder_repo() / "recordings"):
        if c.is_dir():
            return c
    return here / "recordings"


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe a session in the browser.")
    ap.add_argument("path", type=Path, nargs="?", default=default_recordings(),
                    help="a session folder, or the folder that holds the sessions "
                         "(default: ./recordings, else recordings/ of the recorder checkout next to this repo)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    old = ap.add_argument_group("getting earlier work back (then exit)",
                                "They work on transcript.json; with --annotator CODE on a shared server's transcript_CODE.json; with --pilot, "
                                "--pilot-id and --annotator (and --second) on the pilot's work_<annotator>.json.")
    old.add_argument("--recover", action="store_true", help="restore the newest readable backup of a file that cannot be read any more")
    old.add_argument("--versions", action="store_true", help="list the kept earlier states (about every 20 minutes of work, and before a big deletion)")
    old.add_argument("--restore", metavar="VERSION", help="go back to one of the states --versions lists (the present one is kept too)")
    sv = ap.add_argument_group("shared server (step by step: docs/server.md)")
    sv.add_argument("--serve", action="store_true",
                    help="serve several annotators: every request needs a signed-in user, work is kept per annotator, "
                         "and a recording is opened only by the people it is assigned to (and never by one who spoke in it)")
    sv.add_argument("--host", default="127.0.0.1", help="address to bind (default 127.0.0.1; a shared server uses a LAN address behind TLS)")
    sv.add_argument("--auth", metavar="BACKEND", help="how people sign in, with --serve. 'accounts': email + password accounts made with "
                                                       "python -m tools.accounts, with a reset link by email. 'scheduler': their account of the lab's scheduler app. "
                                                       "dev:<id>[:admin] skips the login (for trying it by hand, offline; loopback only, and the id is the "
                                                       "scheduler user id the person would have)")
    sv.add_argument("--state", type=Path, metavar="DIR", help="the server's own files: accounts.json, progress.json, smtp.json, scheduler.json (default ./.annotator; git-ignored)")
    sv.add_argument("--public-url", default="", metavar="URL", help="the address people open (https://..., without a path): the link in the password-reset email and the way "
                                                                    "back from the scheduler's sign-in lead there, and a page on another address may not write")
    sv.add_argument("--ssl-certfile", type=Path); sv.add_argument("--ssl-keyfile", type=Path)
    sv.add_argument("--behind-proxy", action="store_true", help="a reverse proxy (Caddy, nginx) provides HTTPS in front of this server")
    sv.add_argument("--proxy-ip", default="127.0.0.1", metavar="IP", help="the address that proxy connects from (default: this machine); only its word about "
                                                                            "who is asking (X-Forwarded-For, X-Forwarded-Proto) is believed")
    sv.add_argument("--assignments", type=Path, metavar="FILE", help="who annotates what, as JSON (see tools/serve.py), instead of asking the scheduler; read again when it changes")
    g = ap.add_argument_group("pilot mode (segmentation review, transcription, qa; see tools/pilot.py)")
    g.add_argument("--pilot", type=Path, metavar="DIR", help="the pilot folder (holds timelog.csv and one folder per session)")
    g.add_argument("--pilot-id", metavar="Pn", help="this session's id in the pilot: its folder name and timelog id")
    g.add_argument("--annotator", metavar="rN", help="who is annotating (timelog and working file)")
    g.add_argument("--second", action="store_true", help="the independent second annotation: writes final_b.json")
    g.add_argument("--corpus", type=Path, metavar="PATH", help="the HAI001-dataset folder (default: ../HAI001-dataset)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)   # as a service, what is printed must reach the log now, not at exit

    path = args.path.resolve()
    is_session = (path / "session.json").is_file()
    rec = path.parent if is_session else path
    if not rec.is_dir():
        raise SystemExit(f"{args.path} not found.")

    if args.recover or args.versions or args.restore:
        if not is_session:
            raise SystemExit("--recover, --versions and --restore need a session folder.")
        return earlier_work(args, path)

    if args.serve:
        return serve_main(args, path, is_session, rec)
    if args.auth or args.assignments or args.host != "127.0.0.1" or args.behind_proxy or args.public_url:
        raise SystemExit("--auth, --assignments, --host, --public-url and --behind-proxy belong to --serve; without it the page is for this machine only.")
    pilot = overlap = None
    if args.pilot or args.pilot_id or args.annotator:
        if not (args.pilot and args.pilot_id and args.annotator and is_session):
            raise SystemExit("Pilot mode needs a session folder plus --pilot, --pilot-id and --annotator.")
        pilot_mod.validate_ids(args.pilot_id, args.annotator)
        meta = load_session(path)
        if len(meta["devices"]) > 1 and timeline(path, meta)[0] == "raw":
            raise SystemExit(f"{path.name} is not aligned: run `python -m tools.align {args.path}` first.\n"
                             "The pilot's vad.json, flags and timestamps only mean something on the aligned timeline.")
        missing = [f for f in ("vad.json", "draft.json") if not (args.pilot / args.pilot_id / f).is_file()]
        if missing:
            raise SystemExit(f"Missing in {args.pilot / args.pilot_id}: {', '.join(missing)}.\n"
                             "  vad.json:   python -m corpus vad session.json -o <that folder>/vad.json  (near-field files = aligned/<device>.wav)\n"
                             "  draft.json: the ASR first draft on the merged VAD turns, made before any edit (see tools/pilot.py).")
        overlap, validate = pilot_mod.import_corpus(args.corpus)
        pilot = pilot_mod.Pilot(args.pilot.resolve(), args.pilot_id, args.annotator, args.second, path.name, path)
        pilot_mod.check_ready(pilot, meta, track_files(meta, timeline(path, meta)[1]))

    app = FastAPI()

    @app.middleware("http")
    async def no_cache(request, call_next):  # always pick up page updates
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    auth_mod.loopback_only(app)

    @app.get("/")
    def index():
        return RedirectResponse("/annotate")

    @app.get("/auth/me")
    def nobody():   # the page asks who is signed in: here there is nobody to sign in
        return Response(status_code=204)

    app.include_router(make_router(lambda: rec, pilot, overlap))
    if pilot:
        app.include_router(pilot_mod.make_router(pilot, validate, overlap))
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    url = f"http://127.0.0.1:{args.port}/annotate" + (f"?s={quote(path.name)}" if is_session else "")
    print(f"\n  Transcribe: {url}\n  (Ctrl+C to stop)\n")
    if not args.no_open:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", timeout_graceful_shutdown=GRACE_S)


def earlier_work(args, path: Path) -> None:
    """--recover, --versions and --restore. What is made from the file (transcript.tsv, the pilot's final.json) follows it."""
    pilot = None
    if args.pilot or args.pilot_id:
        if not (args.pilot and args.pilot_id and args.annotator):
            raise SystemExit("In pilot mode this needs --pilot, --pilot-id and --annotator.")
        pilot_mod.validate_ids(args.pilot_id, args.annotator)
        pilot = pilot_mod.Pilot(args.pilot.resolve(), args.pilot_id, args.annotator, args.second, path.name, path)
        target, valid = pilot.work, pilot_mod.parse_work
    else:
        if args.annotator and not auth_mod.CODE_RE.fullmatch(args.annotator):
            raise SystemExit(f"--annotator {args.annotator!r}: at most 32 letters, digits, - and _.")
        target, valid = timeline(path, load_session(path))[1] / (f"transcript_{args.annotator}.json" if args.annotator else "transcript.json"), parse_transcript
    if args.versions:
        kept = fsio.versions(target)
        print(f"{target}: {len(kept)} earlier states" + (", newest first. To go back to one: --restore <the first column>" if kept else "."))
        for f in kept:
            try:
                segs = valid(fsio.read_version(f))["segments"]
                print(f"  {fsio.version_name(f)}   {len(segs)} segments, {sum(map(is_done, segs))} transcribed")
            except (fsio.Unreadable, ValueError, TypeError, KeyError, AttributeError) as e:
                print(f"  {fsio.version_name(f)}   cannot be used ({e})")
        return
    print(fsio.restore(target, args.restore, valid) if args.restore else fsio.recover(target, valid))
    meta = load_session(path)
    if pilot is None:
        segs = parse_transcript(fsio.read_doc(target))["segments"]
        _rewrite_table(target.parent, [{**g, "speaker": speaker_name(meta, g["device"])} for g in segs], target.stem)
        return
    try:
        done = pilot_mod.reexport(pilot, meta, pilot_mod.import_corpus(args.corpus)[0])
    except (SystemExit, HTTPException) as e:
        done = False
        print(f"  ! {getattr(e, 'detail', e)}")
    print(f"{pilot.final.name} was written again from it." if done else f"  ! {pilot.final.name} was not changed: it follows at the next save on the page.")


def make_serve_app(rec: Path, serve: Serve, overlap=None, validate=None, public_url: str = "") -> FastAPI:
    """The shared-server app: the login gate in front of the annotator's routes (and the pilot's, when there is a pilot folder)."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def headers(request, call_next):
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store" if request.url.path.startswith(("/api/", "/auth/")) else "no-cache"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"              # no other site may show the page inside its own and steer the clicks
        resp.headers["Referrer-Policy"] = "same-origin"       # a reset link carries its token in the address
        return resp

    auth_mod.install(app, serve.auth, public_url)   # added last, so it runs first: nothing below is reached without a user

    @app.get("/")
    def index():
        return RedirectResponse("/annotate")

    @app.get("/healthz")
    def healthz():
        """For a monitor: the server answers, and it can see the recordings (a network disk may be gone). No login."""
        ok = rec.is_dir()
        return JSONResponse({"ok": ok}, status_code=200 if ok else 503)

    app.include_router(make_router(lambda: rec, None, overlap, serve))
    if serve.pilot_dir:
        def resolve(request: Request, sid: str):
            sdir, meta = find_session(rec, sid)
            user = serve.user(request)
            serve.check(user, sdir.name, meta)
            return serve.pilot_for(user, sdir.name, rec)
        def after_log(request: Request, sid: str, minutes: float):
            serve.note(serve.user(request), sid, minutes=minutes)
        app.include_router(pilot_mod.make_router(None, validate, overlap, resolve, after_log, serve.bound))
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve_main(args, path: Path, is_session: bool, rec: Path) -> None:
    """The shared-server launcher: one process, many annotators (see tools/serve.py for the rules)."""
    if is_session:
        raise SystemExit("--serve takes the recordings folder, not one session: annotators pick from the sessions assigned to them.")
    if args.pilot_id or args.annotator or args.second:
        raise SystemExit("--pilot-id, --annotator and --second come from each user's assignment with --serve.")
    if not args.auth:
        raise SystemExit("--serve needs --auth: accounts, scheduler, or dev:<id>[:admin] to try it by hand and offline.")
    state = (args.state or Path(".annotator")).resolve()
    tls = bool(args.ssl_certfile and args.ssl_keyfile)
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        raise SystemExit("--ssl-certfile and --ssl-keyfile go together.")
    public_url = auth_mod.public_origin(args.public_url)
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    logging.getLogger("tools").setLevel(logging.INFO)
    client = None
    if args.auth == "scheduler":   # people sign in through the scheduler; assignments and names from it too, or from a file
        from tools import schedule_client as sc
        from tools.login import SchedulerAuth
        if not public_url:
            raise SystemExit("--auth scheduler needs --public-url: the scheduler sends people back to it.")
        if args.host not in auth_mod.LOOPBACK and not (tls or args.behind_proxy):
            raise SystemExit(f"--auth scheduler on {args.host} needs HTTPS: --ssl-certfile/--ssl-keyfile, or --behind-proxy.")
        settings = sc.load_settings(state, need_token=not args.assignments)
        if not settings:
            raise SystemExit(f"No scheduler settings: set ANNOTATOR_SCHEDULE_URL, ANNOTATOR_AUTH_SECRET and (without --assignments) ANNOTATOR_API_TOKEN, "
                             f"or write {state / 'scheduler.json'}.\n"
                             "  To try it without the real scheduler: python -m tools.stub_scheduler --data stub.json --public-url <this server's address>")
        if args.assignments:
            directory = Directory.load(args.assignments.resolve())
        else:
            client = sc.Client(sc.urllib_transport(settings))
            directory = sc.SchedulerDirectory(client, rec, state)
            if directory.error:
                print(f"  ! No assignments from the scheduler: {directory.error}. Using its last answer, if there is one.")
        auth = SchedulerAuth(settings, public_url, directory=directory)
    else:
        directory = Directory.load(args.assignments.resolve() if args.assignments else None)
        auth = auth_mod.parse_auth(args.auth, args.host, directory, state, public_url, tls or args.behind_proxy)
    pilot_dir = args.pilot.resolve() if args.pilot else None
    overlap = validate = None
    if pilot_dir:
        if not (args.assignments or client):
            raise SystemExit("--serve --pilot needs assignments (--assignments, or the scheduler's): they say who works on which pilot session, as primary or second.")
        overlap, validate = pilot_mod.import_corpus(args.corpus)
    progress = Progress(state, client)   # always kept here; sent to the scheduler when there is one
    serve = Serve(auth, directory, pilot_dir, progress)
    app = make_serve_app(rec, serve, overlap, validate, public_url)
    if args.auth.startswith("dev:"):
        auth_mod.loopback_only(app)
    progress.start()
    for w in serve.warnings(rec):
        print(f"  ! {w}")
    if args.behind_proxy and args.host not in auth_mod.LOOPBACK and not tls:
        print(f"  ! Everybody who can reach {args.host}:{args.port} gets past the proxy, without HTTPS. With the proxy on this machine, drop --host.")

    shown = "localhost" if args.host in auth_mod.LOOPBACK else args.host
    print(f"\n  Shared annotator: http{'s' if tls else ''}://{shown}:{args.port}/annotate\n"
          + (f"  DEV LOGIN: every request is {auth.user.id!r} ({auth.user.role}); nothing here is a real login.\n" if getattr(auth, "user", None) else "")
          + "  (Ctrl+C to stop)\n")
    if not args.no_open and args.host in auth_mod.LOOPBACK:
        threading.Timer(0.8, webbrowser.open, [f"http://127.0.0.1:{args.port}/annotate"]).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", log_config=None, timeout_graceful_shutdown=GRACE_S,
                **({"ssl_certfile": str(args.ssl_certfile), "ssl_keyfile": str(args.ssl_keyfile)} if tls else {}),
                proxy_headers=args.behind_proxy, forwarded_allow_ips=args.proxy_ip)


if __name__ == "__main__":
    main()
