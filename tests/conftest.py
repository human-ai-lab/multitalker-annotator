"""Synthetic fixtures only: tiny generated WAVs and hand-written JSON. No real recording, no private data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SR = 8000


class FakeOverlap:
    """The logic of HAI001's corpus.overlap.segment_overlaps (read from that package), so the tests do not need it."""

    @staticmethod
    def segment_overlaps(segments, min_overlap_s=0.05):
        res = {i: set() for i in range(len(segments))}
        order = sorted(range(len(segments)), key=lambda i: segments[i]["start"])
        for ai, i in enumerate(order):
            si = segments[i]
            for j in order[ai + 1:]:
                sj = segments[j]
                if sj["start"] >= si["end"]:
                    break
                if sj["speaker_id"] != si["speaker_id"] and min(si["end"], sj["end"]) - max(si["start"], sj["start"]) >= min_overlap_s:
                    res[i].add(sj["speaker_id"])
                    res[j].add(si["speaker_id"])
        return res


def write_wav(path: Path, seconds: float = 12.0) -> None:
    t = np.arange(int(SR * seconds)) / SR
    sf.write(str(path), (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32"), SR)


def make_session(root: Path, name: str = "S1", devices=("spk1", "spk2"), aligned: bool = True, session_id: str = "rec-001") -> Path:
    sdir = root / name
    (sdir / "aligned").mkdir(parents=True)
    meta = {"session_id": session_id, "name": name, "devices": {
        d: {"sample_rate": SR, "channels": 1, "wav_file": f"{d}.wav", "frames": SR * 12} for d in devices}}
    (sdir / "session.json").write_text(json.dumps(meta))
    for d in devices:
        write_wav(sdir / "aligned" / f"{d}.wav")
    if aligned:
        (sdir / "aligned" / "alignment.json").write_text(json.dumps({"start_chirp_at_s": 0.5}))
    return sdir


@pytest.fixture
def session(tmp_path):
    return make_session(tmp_path / "rec")


@pytest.fixture
def overlap():
    return FakeOverlap
