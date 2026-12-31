"""The little the annotator needs from a recording session.

A session folder is made by the recorder (github.com/human-ai-lab/multitalker-recorder; the repository was
called multitalker-recorder-annotator until the annotator moved out); its `session.json` lists the devices,
chirps, markers and emotion taps.
"""
from __future__ import annotations

import json
import locale
from functools import wraps
from pathlib import Path

# The recorder checkout next to this repo has gone by both names; the first one that exists wins.
RECORDER_DIRS = ("multitalker-recorder", "multitalker-recorder-annotator")
ROOM_MICS = ("center", "lav")   # room mics hear everyone: never a speaker's voiceprint, never "somebody else talking"
CHIRP_DUR = 0.5     # seconds; the recorder's sync chirp (tools/common.py there), drawn as a mark on the waveform


def read_text(path: Path) -> str:
    """A text file the recorder wrote. It names no encoding, so that is UTF-8 on a Mac or Linux, and the system's own one on Windows."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(False))


def load_session(session_dir: Path) -> dict:
    """session.json (names and marker labels may be Japanese)."""
    try:
        return json.loads(read_text(session_dir / "session.json"))
    except RecursionError as e:
        raise ValueError(f"nested too deeply ({e})") from e


def in_range(parse):
    """For the functions that check a document's shape: a number out of range (Infinity, 400 digits) is a damaged document like any
    other, so a ValueError, and not the OverflowError that nobody who opens files expects."""
    @wraps(parse)
    def checked(doc):
        try:
            return parse(doc)
        except OverflowError as e:
            raise ValueError(f"a number is out of range ({e})") from e
    return checked


# ---------------- segments and saves: the rules default mode and the pilot share ----------------
BIG_LOSS = 5     # a save that empties this many segments keeps the state before it at once, however recent the last kept one
CHANGED = {"reason": "changed", "message": "This transcript was changed in another window."}   # what a refused save says


def has_text(g: dict) -> bool:
    return bool(str(g.get("text") or "").strip())


def is_done(g: dict) -> bool:
    """Transcribed: it has text, and that text is not a recognizer's draft nobody has checked."""
    return has_text(g) and not g.get("asr")


def history_mode(old: list[dict], new: list[dict]) -> bool | str:
    """fsio's `history` for a save: "now" when it drops the text of many segments (Auto-segment's "replace everything", a
    long selection deleted), because the state before it is the one somebody will ask for."""
    return "now" if sum(map(has_text, old)) - sum(map(has_text, new)) >= BIG_LOSS else True


def follows(rev, stored_rev: int, stored_writer: str, writer: str) -> bool:
    """May a page that is at `rev` save over a stored state with another revision? Yes when that state is the page's own:
    one ahead (the answer to its last save was lost, and it was edited since), or behind (the file was damaged and an older
    backup was put back with --recover: the page holds the newer work). Anything else is another window's."""
    return isinstance(rev, int) and bool(writer) and stored_writer == writer and (rev == stored_rev - 1 or rev > stored_rev)


def recorder_repo(env: str | None = None) -> Path:
    """The recorder checkout: `env` (RECORDER_REPO) if given, else the first RECORDER_DIRS name that exists next to
    this repo, else the first name (so messages say where it was looked for)."""
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent.parent.parent
    return next((here / n for n in RECORDER_DIRS if (here / n).is_dir()), here / RECORDER_DIRS[0])
