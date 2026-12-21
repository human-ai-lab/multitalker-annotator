"""The little the annotator needs from a recording session.

A session folder is made by the recorder (github.com/human-ai-lab/multitalker-recorder; the repository was
called multitalker-recorder-annotator until the annotator moved out); its `session.json` lists the devices,
chirps, markers and emotion taps.
"""
from __future__ import annotations

import json
from pathlib import Path

# The recorder checkout next to this repo has gone by both names; the first one that exists wins.
RECORDER_DIRS = ("multitalker-recorder", "multitalker-recorder-annotator")
ROOM_MICS = ("center", "lav")   # room mics hear everyone: never a speaker's voiceprint, never "somebody else talking"
CHIRP_DUR = 0.5     # seconds; the recorder's sync chirp (tools/common.py there), drawn as a mark on the waveform


def load_session(session_dir: Path) -> dict:
    return json.loads((session_dir / "session.json").read_text())


def recorder_repo(env: str | None = None) -> Path:
    """The recorder checkout: `env` (RECORDER_REPO) if given, else the first RECORDER_DIRS name that exists next to
    this repo, else the first name (so messages say where it was looked for)."""
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent.parent.parent
    return next((here / n for n in RECORDER_DIRS if (here / n).is_dir()), here / RECORDER_DIRS[0])
