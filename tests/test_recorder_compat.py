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


@pytest.mark.parametrize("rel", ["static/emotions.js", "static/app.css", "tools/draft_rttm.py", "tools/utterances.py"])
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


# ---------------- the scheduler (schedule_manager/ in the same repo): the sign-in hand-off ----------------
LAUNCH = REC / "schedule_manager" / "src" / "lib" / "annotator.ts"
scheduler = pytest.mark.skipif(not LAUNCH.is_file(), reason=f"the scheduler has no sign-in hand-off at {LAUNCH}")


@scheduler
def test_a_token_as_the_scheduler_makes_it_is_accepted():
    """launchClaims() there, tools/jwtlite.py here. Built from the names and values in its source, so a change there fails here."""
    import time
    from tools import jwtlite
    src = LAUNCH.read_text(encoding="utf-8")
    seconds = int(re.search(r"LAUNCH_TOKEN_SECONDS = (\d+);", src).group(1))
    body = re.search(r"return \{(.*?)\n  \};", src[src.index("function launchClaims"):], re.S).group(1)
    names = re.findall(r"^\s*(\w+)(?::|,)", body, re.M)
    assert set(names) == {"sub", "email", "name", "role", "aud", "iat", "exp", "jti", "nonce"}
    assert "aud: returnUrl.origin" in body and "exp: iat + LAUNCH_TOKEN_SECONDS" in body and "nonce: state" in body and '"HS256"' in src
    iat, secret = int(time.time()), "s" * 40
    tok = jwtlite.sign({"sub": "cm3x", "email": "", "name": "千恵", "role": "ANNOTATOR", "aud": "https://annotate.lab.example", "iat": iat, "exp": iat + seconds,
                        "jti": "j", "nonce": "n" * 32}, secret)
    assert jwtlite.Verifier(secret, "https://annotate.lab.example").verify(tok, "n" * 32)["name"] == "千恵"


@scheduler
def test_the_stub_scheduler_signs_in_like_the_real_one():
    from tools import stub_scheduler as stub
    src, route = LAUNCH.read_text(encoding="utf-8"), (LAUNCH.parent.parent / "app" / "annotator" / "launch" / "route.ts").read_text(encoding="utf-8")
    assert stub.LAUNCH_SECONDS == int(re.search(r"LAUNCH_TOKEN_SECONDS = (\d+);", src).group(1))
    assert stub.STATE_RE.pattern == re.search(r"STATE_RE = /(.*)/;", src).group(1)
    assert set(stub.LAUNCH_ROLES) == {r.removeprefix("UserRole.") for r in re.search(r"LAUNCH_ROLES: UserRole\[\] = \[(.*?)\]", src).group(1).split(", ")}
    assert "status: 303" in route and all(f'"{k}": "{v}"' in route for k, v in stub.HEADERS.items())


@scheduler
def test_the_sign_in_asks_the_way_the_scheduler_expects():
    from urllib.parse import parse_qs, urlsplit
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from tools.login import ROLE_MAP, SchedulerAuth
    from tools.schedule_client import Settings
    src, route = LAUNCH.read_text(encoding="utf-8"), (LAUNCH.parent.parent / "app" / "annotator" / "launch" / "route.ts").read_text(encoding="utf-8")
    app = FastAPI()
    SchedulerAuth(Settings("https://sched.example", "", "s" * 40), "https://annotate.lab.example").install_routes(app)
    to = urlsplit(TestClient(app, follow_redirects=False).get("/auth/login").headers["location"])
    q = parse_qs(to.query)
    assert to.path == "/annotator/launch" and set(q) == {"return", "state"} and all(f'params.get("{k}")' in route for k in q)
    assert re.fullmatch(re.search(r"STATE_RE = /(.*)/;", src).group(1), q["state"][0])
    assert q["return"] == ["https://annotate.lab.example/auth/callback"]          # what ANNOTATOR_RETURN_URLS must list, letter for letter
    assert {r.removeprefix("UserRole.") for r in re.search(r"LAUNCH_ROLES: UserRole\[\] = \[(.*?)\]", src).group(1).split(", ")} == set(ROLE_MAP)
    assert all(f'searchParams.set("{k}"' in route for k in ("token", "state"))    # what /auth/callback reads
