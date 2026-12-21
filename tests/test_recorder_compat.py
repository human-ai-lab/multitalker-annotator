"""Compatibility with the recorder (github.com/human-ai-lab/multitalker-recorder), which makes the session
folders this tool reads and which holds the originals of the files copied here.

Skipped when the recorder is not checked out next to this repo (`../multitalker-recorder`, or the older name `../multitalker-recorder-annotator`). To run against
another checkout: RECORDER_REPO=/path/to/it pytest.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
from pathlib import Path

import pytest

from tools.common import recorder_repo

HERE = Path(__file__).resolve().parent.parent
REC = recorder_repo(os.environ.get("RECORDER_REPO"))
pytestmark = pytest.mark.skipif(not (REC / "tools" / "align.py").is_file(), reason=f"recorder repo not found at {REC}")


def sha(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("rel", ["static/emotions.js", "tools/draft_rttm.py", "tools/utterances.py"])
def test_copied_files_are_identical(rel):
    """Emotion ids are written into session.json by the recorder and read here; Auto-segment must cut like the recorder's."""
    assert sha(HERE / rel) == sha(REC / rel), f"{rel} differs from the recorder's: copy the newer one over the older"


def test_chirp_duration_matches():
    from tools.common import CHIRP_DUR
    rec = re.search(r"^CHIRP_DUR\s*=\s*([0-9.]+)", (REC / "tools" / "common.py").read_text(), re.M)
    assert rec and float(rec.group(1)) == CHIRP_DUR


def test_unlabeled_marker_matches():
    from tools.utterances import UNLABELED
    assert re.search(rf'^UNLABELED\s*=\s*"{UNLABELED}"', (REC / "tools" / "utterances.py").read_text(), re.M)


def test_recorder_still_writes_what_the_annotator_reads():
    """The session.json keys and the aligned/ table columns tools/annotate.py depends on."""
    src = "\n".join((REC / f).read_text() for f in ("server.py", "tools/align.py", "tools/utterances.py"))
    for key in ("first_sample_server_ms", "server_ms", "speaker_id", "emotions", "session_id", "sample_rate"):
        assert key in src, f"the recorder no longer mentions {key!r}"
    assert "start_chirp_at_s" in src and "alignment.json" in src
    # tab-separated headers the annotator reads with csv.DictReader
    assert 'device\\tspeaker_id\\tstart_s\\tend_s\\temotion' in src          # aligned/emotions.tsv
    assert 'time_s\\tlabel' in src                                           # aligned/markers.tsv
    assert 'speaker\\tdevice\\tstart_s\\tend_s\\tdur_s\\temotion' in src     # aligned/utterances.tsv


def test_annotator_reads_the_recorders_utterances_header():
    """transcript.tsv is documented as 'the columns of utterances.tsv plus ...': keep the shared prefix equal."""
    from tools import annotate
    head = annotate._table([]).split("\n")[0].split("\t")
    rec = re.search(r'f\.write\("(speaker\\tdevice[^"]*?)\\n"\)', (REC / "tools" / "utterances.py").read_text())
    assert rec and head[:6] == rec.group(1).replace("\\t", "\t").split("\t")


def test_annotator_default_emotion_agrees_with_the_recorders_cut():
    """utterances.py cuts a segment where the tapped emotion changes; summed over the pieces, the emotion with the most
    time is what the annotator starts a segment with. Feed the recorder's own cutter and compare."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("recorder_utterances", REC / "tools" / "utterances.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from tools import annotate
    ranges = [(0.0, 2.0, "happy"), (2.0, 5.0, "sad"), (5.0, 7.0, "happy")]
    pieces = mod.split_segment(0.0, 7.0, ranges, 0.1)
    total: dict[str, float] = {}
    for a, b, emo in pieces:
        total[emo] = total.get(emo, 0.0) + (b - a)
    assert max(total, key=total.get) == annotate._emotion_for([list(r) for r in ranges], 0.0, 7.0) == "happy"
