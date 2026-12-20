"""The little the annotator needs from a recording session.

A session folder is made by the recorder (github.com/human-ai-lab/multitalker-recorder-annotator); its
`session.json` lists the devices, chirps, markers and emotion taps.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOM_MICS = ("center", "lav")   # room mics hear everyone: never a speaker's voiceprint, never "somebody else talking"
CHIRP_DUR = 0.5     # seconds; the recorder's sync chirp (tools/common.py there), drawn as a mark on the waveform


def load_session(session_dir: Path) -> dict:
    return json.loads((session_dir / "session.json").read_text())
