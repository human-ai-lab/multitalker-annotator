"""The page in a real browser (tests/browser.js): skipped unless node finds Playwright. To get it, once:
npm install --no-save playwright && npx playwright install chromium"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import make_session
from tests.test_launcher import server
from tests.test_pilot import VAD_SEGS, build
from tests.test_sessions import talk
from tests.test_transcript import save, seg
from tools import accounts, pilot as P

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT.parent / "HAI001-dataset"


def has_playwright() -> bool:
    return bool(shutil.which("node")) and subprocess.run(["node", "-e", "require('playwright')"], cwd=ROOT, capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not has_playwright(), reason="node with Playwright is not installed")


def drive(scenario: str, port: int, sid: str, *args) -> None:
    p = subprocess.run(["node", str(ROOT / "tests" / "browser.js"), scenario, f"http://127.0.0.1:{port}/annotate?s={sid}", *map(str, args)],
                       cwd=ROOT, capture_output=True, encoding="utf-8", timeout=90)
    assert p.returncode == 0, p.stderr


@pytest.fixture
def filled(tmp_path):
    sdir = make_session(tmp_path / "rec")
    save(sdir, [seg(f"spk{1 + i % 2}", i * 0.45, i * 0.45 + 0.6, f"発話{i}" if i % 3 else "", id=f"g{i}", **({"asr": True} if i % 4 == 1 else {})) for i in range(24)], 0)
    return sdir


def test_editing_saving_and_a_second_window(filled):
    with server(filled) as (_, port):
        drive("edit", port, filled.name)


def test_auto_segment_pressed_again_asks_and_leaves_the_room_mic_alone(tmp_path):
    sdir = make_session(tmp_path / "rec", devices=("spk1", "spk2", "center"))
    for d, spans in {"spk1": [(1, 2)], "spk2": [(4, 5)], "center": [(1, 2), (4, 5)]}.items():
        talk(sdir / "aligned" / f"{d}.wav", *spans)
    (sdir / "aligned" / "markers.tsv").write_bytes(bytes(50))
    make_session(tmp_path / "rec", "S2")
    (tmp_path / "rec" / "S2" / "session.json").write_text("{")
    with server(sdir) as (_, port):
        drive("again", port, sdir.name)


@pytest.mark.parametrize("seed", [1, 2])
def test_the_list_always_shows_what_its_segments_say(filled, seed):
    with server(filled) as (_, port):
        drive("walk", port, filled.name, seed)


def test_nothing_typed_is_lost_when_the_sign_in_ends(tmp_path):
    sdir = make_session(tmp_path / "rec")
    (sdir / "aligned" / "utterances.tsv").write_text("speaker\tdevice\tstart_s\tend_s\tdur_s\temotion\nABC\tspk1\t1.0\t2.0\t1.0\tneutral\n")
    accounts.Accounts(tmp_path / "state" / "accounts.json").add("chie@example.org", "Chie", "r1", password="correct horse battery", must_change=False)
    with server(tmp_path / "rec", "--serve", "--auth", "accounts", "--state", tmp_path / "state") as (_, port):
        drive("signedout", port, "S1", "chie@example.org/correct horse battery")


@pytest.mark.skipif(not (CORPUS / "corpus").is_dir(), reason="pilot mode needs HAI001-dataset next to this repo")
def test_the_pilots_queue_tags_and_timer(tmp_path):
    flagged = [{**g, "vad": {"flag": P.FLAG}} if i % 2 else g for i, g in enumerate(VAD_SEGS)]
    sdir, pdir, pil, _ = build(tmp_path, vad_segs=flagged)
    with server(sdir, "--pilot", tmp_path / "PILOT", "--pilot-id", "P1", "--annotator", "r1") as (_, port):
        drive("pilot", port, sdir.name)
    row = (tmp_path / "PILOT" / "timelog.csv").read_text().splitlines()[1].split(",")
    assert row[:3] == ["r1", "P1", "segmentation_review"] and 1.4 < float(row[3]) < 1.8
    texts = [g["text"] for g in json.loads(pil.final.read_text())["segments"]]
    assert "(F あのー)今日は" in texts
