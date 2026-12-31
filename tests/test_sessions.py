"""Reading the recorder's session folders: what a real evening of recording leaves behind (an iPad that never sent sound, a
half-copied file, an AI device, quotes in a marker's label) must not keep the page from opening."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.conftest import SR, make_session
from tests.test_transcript import meta_of, save, seg, stored
from tools import annotate
from tools.utterances import UNLABELED


@pytest.fixture
def page(session):
    app = FastAPI()
    app.include_router(annotate.make_router(lambda: session.parent))
    return TestClient(app)


def change(sdir: Path, **kw) -> None:
    meta = meta_of(sdir)
    meta.update(kw)
    (sdir / "session.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def write(path: Path, *rows: str) -> None:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def talk(path: Path, *spans, seconds: float = 12.0) -> None:
    """A track with a voice (a tone) in `spans` and a quiet room in between."""
    t = np.arange(int(SR * seconds)) / SR
    x = np.random.default_rng(0).normal(0, 0.0005, len(t))
    for a, b in spans:
        x[(t >= a) & (t < b)] += 0.2 * np.sin(2 * np.pi * 220 * t[(t >= a) & (t < b)])
    sf.write(str(path), x.astype("float32"), SR)


# ---------------- audio ----------------
@pytest.mark.parametrize("content", [b"", b"RIFF", b"not a wav at all" * 9])
def test_a_damaged_track_is_named_and_the_others_open(session, page, content):
    rev = save(session, [seg("spk1", 1, 2, "one"), seg("spk2", 3, 4, "two")], 0)
    (session / "aligned" / "spk2.wav").write_bytes(content)
    r = page.get("/api/annotate/s/S1")
    assert r.status_code == 200 and [t["device"] for t in r.json()["tracks"]] == ["spk1"]
    assert r.json()["damaged"] == ["spk2"] and r.json()["hidden"] == {"spk2": 1}
    save(session, [seg("spk1", 1, 2, "one edited")], rev)                         # and nothing typed for it is lost
    assert [g["text"] for g in stored(session)["segments"]] == ["one edited", "two"]


def test_a_track_without_a_single_sample_counts_as_damaged(session, page):
    sf.write(str(session / "aligned" / "spk2.wav"), np.zeros(0, "float32"), SR)
    r = page.get("/api/annotate/s/S1").json()
    assert r["damaged"] == ["spk2"] and [t["device"] for t in r["tracks"]] == ["spk1"]
    assert page.get("/api/annotate/sessions").json()[0]["tracks"] == ["spk1"]
    assert page.get("/api/annotate/s/S1/draft?devices=spk1,spk2").status_code == 200


def test_a_repaired_track_is_back_at_once(session, page):
    f = session / "aligned" / "spk2.wav"
    good = f.read_bytes()
    f.write_bytes(b"")
    assert page.get("/api/annotate/s/S1").json()["damaged"] == ["spk2"]
    f.write_bytes(good)                                                          # remembered per version of the file, not for good
    assert page.get("/api/annotate/s/S1").json()["damaged"] == []


# ---------------- session.json ----------------
@pytest.mark.parametrize("text", ["{ cut off", "[]", "{}", '{"devices": []}'])
def test_a_session_json_that_cannot_be_used_says_so(session, page, text):
    (session / "session.json").write_text(text)
    r = page.get("/api/annotate/s/S1")
    assert r.status_code == 409 and "session.json of S1" in r.json()["detail"]
    make_session(session.parent, "S2")
    listed = page.get("/api/annotate/sessions").json()
    assert [(s["id"], s.get("broken", False)) for s in listed] == [("S2", False), ("S1", True)]    # it hides no other, and does not vanish itself


@pytest.mark.parametrize("last_first", [False, True])
def test_the_list_does_not_depend_on_the_order_of_the_disk(session, page, monkeypatch, last_first):
    for name, started in (("S2", 0), ("S3", 1000), ("S4", 2000), ("S0", 0)):
        change(make_session(session.parent, name), started_at_ms=started)
    (session.parent / "S0" / "session.json").write_text("{")
    entries = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(sorted(entries(self), reverse=last_first)))
    assert [s["id"] for s in page.get("/api/annotate/sessions").json()] == ["S4", "S3", "S1", "S2", "S0"]      # newest first, no time, broken


@pytest.mark.parametrize("started", ["2026-12-30T10:00:00", [1], {"ms": 1}, float("nan"), float("inf"), 10**400, -5, None])
def test_a_start_time_that_is_none_does_not_take_the_list_down(session, page, started):
    change(session, started_at_ms=started)
    change(make_session(session.parent, "S2"), started_at_ms=1000)
    r = page.get("/api/annotate/sessions")
    assert r.status_code == 200 and [(s["id"], s["started_at_ms"]) for s in r.json()] == [("S2", 1000), ("S1", 0)]


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("kw", [{"name": NAN}, {"name": "half an emoji \ud83d"}, {"devices": {"spk1": {"frames": NAN, "sample_rate": SR}}},
                                {"devices": {"spk1": {"frames": INF, "sample_rate": SR}}}, {"devices": {"spk1": {"frames": 10**400, "sample_rate": SR}}},
                                {"devices": {"spk1": {"frames": 1, "sample_rate": 5e-324}}}], ids=lambda kw: ascii(kw)[:60])
def test_a_recording_that_cannot_be_sent_hides_no_other(session, page, kw):
    (session / "session.json").write_text(json.dumps({**meta_of(session), **kw}))
    make_session(session.parent, "S2")
    r = page.get("/api/annotate/sessions")
    assert r.status_code == 200 and [(s["id"], s.get("broken", False)) for s in r.json()] == [("S2", False), ("S1", True)]


def test_a_session_json_nested_without_end_hides_no_other(session, page):
    (session / "session.json").write_text('{"name": ' + "[" * 200000 + "]" * 200000 + "}")
    make_session(session.parent, "S2")
    r = page.get("/api/annotate/sessions")
    assert r.status_code == 200 and [(s["id"], s.get("broken", False)) for s in r.json()] == [("S2", False), ("S1", True)]


def test_a_folder_the_server_may_not_enter_hides_no_recording(session, page, monkeypatch, caplog):
    (session.parent / "lost+found").mkdir()
    look = Path.stat

    def stat(self, **kw):
        if "lost+found" in self.parts[:-1]:
            raise PermissionError(13, "Permission denied")
        return look(self, **kw)
    monkeypatch.setattr(Path, "stat", stat)
    for _ in range(3):
        r = page.get("/api/annotate/sessions")
        assert r.status_code == 200 and [s["id"] for s in r.json()] == ["S1"]
    assert [m for m in caplog.messages if "lost+found" in m and "Permission denied" in m] == caplog.messages[:1]     # said, but once


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse such a name")
def test_a_folder_name_that_is_not_utf8_hides_no_recording(session, page):
    make_session(session.parent, "S2").rename(os.fsdecode(os.fsencode(session.parent) + "/会話".encode("cp932")))     # from a zip packed on Windows
    r = page.get("/api/annotate/sessions")
    assert r.status_code == 200 and [s["id"] for s in r.json()] == ["S1"]


def test_session_json_is_read_as_utf8_whatever_the_computer_prefers(session, page, monkeypatch):
    import locale
    monkeypatch.setattr(locale, "getencoding", lambda: "cp932", raising=False)
    change(session, name="会話 その1")
    assert page.get("/api/annotate/s/S1").json()["name"] == "会話 その1"


def test_a_recording_made_on_windows_opens(session, page, monkeypatch):
    """The recorder names no encoding for its files: there they are in the system's own one, and so is what this program must expect."""
    change(session, name="会話 その1")
    (session / "session.json").write_bytes((session / "session.json").read_text(encoding="utf-8").encode("cp932"))
    (session / "aligned" / "markers.tsv").write_bytes("time_s\tlabel\r\n1.0\t休憩\r\n".encode("cp932"))
    assert page.get("/api/annotate/s/S1").status_code == 409                               # elsewhere nobody can know what it is
    monkeypatch.setattr("locale.getpreferredencoding", lambda *a: "cp932")
    r = page.get("/api/annotate/s/S1").json()
    assert r["name"] == "会話 その1" and [m["label"] for m in r["marks"] if m["kind"] == "marker"] == ["休憩"]


def test_a_name_that_is_not_a_folder_is_not_found(page):
    for sid in ("..", ".hidden", "S9", "a%5Cb", "a%00b"):
        assert page.get(f"/api/annotate/s/{sid}").status_code == 404, sid


# ---------------- the recorder's tables ----------------
def test_quotes_in_a_markers_label_do_not_swallow_the_markers_after_it(session, page):
    write(session / "aligned" / "markers.tsv", "time_s\tlabel", '1.0\t"topic A', "2.0\tB", '3.0\tsay "hi"')
    marks = [m["label"] for m in page.get("/api/annotate/s/S1").json()["marks"] if m["kind"] == "marker"]
    assert marks == ['"topic A', "B", 'say "hi"']


def test_a_table_cut_off_half_way_gives_what_it_has(session, page):
    write(session / "aligned" / "emotions.tsv", "device\tspeaker_id\tstart_s\tend_s\temotion", "spk1\t\t0.0\t5.0\thappy", "spk1\t\t5.0")
    write(session / "aligned" / "markers.tsv", "time_s\tlabel", "1.0\tA", "x")
    r = page.get("/api/annotate/s/S1")
    assert r.status_code == 200 and r.json()["tracks"][0]["emotions"] == [[0.0, 5.0, "happy"]]
    assert [m["label"] for m in r.json()["marks"] if m["kind"] == "marker"] == ["A"]


JUNK = {"empty": b"", "zeros": bytes(300), "many zeros": bytes(200_000), "not text": bytes(range(128, 256)) * 9}


@pytest.mark.parametrize("junk", JUNK.values(), ids=JUNK)
@pytest.mark.parametrize("name", annotate.HINTS)
def test_a_damaged_file_next_to_the_tracks_is_named_and_the_recording_opens(session, page, name, junk):
    assert page.get("/api/annotate/s/S1").json()["damaged_files"] == []
    (session / "aligned" / name).write_bytes(junk)
    r = page.get("/api/annotate/s/S1")
    assert r.status_code == 200 and r.json()["damaged_files"] == [name]
    assert save(session, [seg("spk1", 1, 2, "one")], 0) == 1                                # a save reads the taps too
    assert page.get("/api/annotate/s/S1/draft?devices=spk1").status_code == 200


def test_an_alignment_without_a_chirp_opens(session, page):
    (session / "aligned" / "alignment.json").write_text(json.dumps({"start_chirp_at_s": None}))
    change(session, chirps=[{"server_ms": 1000.0, "label": "start"}])
    assert page.get("/api/annotate/s/S1").status_code == 200


# ---------------- Auto-segment ----------------
HEAD = "speaker\tdevice\tstart_s\tend_s\tdur_s\temotion"


def test_auto_segment_finds_the_ai_and_does_not_call_its_dash_an_emotion(tmp_path):
    sdir = make_session(tmp_path, devices=("spk1", "ai", "ai-2"))
    base = sdir / "aligned"
    write(base / "utterances.tsv", HEAD, "ABC\tspk1\t1.0\t2.0\t1.0\thappy", "AI\tai\t3.0\t4.0\t1.0\t-", f"AI-2\tai-2\t5.0\t6.0\t1.0\t{UNLABELED}")
    d = annotate.draft(sdir, meta_of(sdir), "aligned", base, ["spk1", "ai", "ai-2"])
    assert [(r["device"], r.get("emotion")) for r in d["segments"]] == [("spk1", "happy"), ("ai", None), ("ai-2", None)]
    (base / "utterances.tsv").unlink()
    write(base / "draft.rttm", *rttm((1, "spk1"), (3, "AI"), (5, "AI-2")))
    d = annotate.draft(sdir, meta_of(sdir), "aligned", base, ["spk1", "ai", "ai-2"])     # draft.rttm knows the AI only by its name
    assert [r["device"] for r in d["segments"]] == ["spk1", "ai", "ai-2"]


def test_the_ai_is_named_as_in_the_recorders_tables(tmp_path):
    sdir = make_session(tmp_path, devices=("spk1", "ai"))
    save(sdir, [seg("ai", 1, 2, "はい"), seg("spk1", 3, 4, "うん")], 0)
    assert [g["speaker"] for g in stored(sdir)["segments"]] == ["AI", "spk1"]
    assert (sdir / "aligned" / "transcript.tsv").read_text(encoding="utf-8").splitlines()[1].startswith("AI\tai\t")


def test_the_sync_chirp_is_not_a_segment(session):
    change(session, chirps=[{"server_ms": 1000.0, "label": "start"}, {"server_ms": 9000.0, "label": "end"}])
    base = session / "aligned"
    write(base / "alignment.json", json.dumps({"start_chirp_at_s": 0.5}))
    write(base / "utterances.tsv", HEAD, "a\tspk1\t0.45\t1.05\t0.6\tneutral", "a\tspk1\t0.6\t2.6\t2.0\tneutral", "a\tspk1\t8.4\t9.1\t0.7\tneutral", "a\tspk1\t10.0\t10.4\t0.4\tneutral")
    d = annotate.draft(session, meta_of(session), "aligned", base, ["spk1"])
    assert [(r["start"], r["end"]) for r in d["segments"]] == [(0.6, 2.6), (10.0, 10.4)]      # speech that runs into the chirp stays


@pytest.mark.parametrize("name, text", [("utterances.tsv", HEAD + "\nABC\tspk1\t1.0\t2.0\t1.0\thappy\nABC\tspk1\t3.0"),
                                        ("draft.rttm", "SPEAKER S1 1 x 1.000 <NA> <NA> spk1 <NA> <NA>\n"),
                                        ("utterances.tsv", ""), ("draft.rttm", ""), ("draft.rttm", "\0" * 40)])
def test_auto_segment_never_uses_half_a_table(session, page, name, text):
    (session / "aligned" / name).write_text(text)
    r = page.get("/api/annotate/s/S1/draft?devices=spk1")
    assert r.status_code == 409 and name in r.json()["detail"] and "again" in r.json()["detail"]


def rttm(*rows) -> list[str]:
    return [f"SPEAKER S1 1 {a:.3f} 1.000 <NA> <NA> {who} <NA> <NA>" for a, who in rows]


def test_a_draft_in_which_nobody_spoke_is_no_error(session, page):
    write(session / "aligned" / "draft.rttm")                                              # one empty line: what draft_rttm writes then
    r = page.get("/api/annotate/s/S1/draft?devices=spk1").json()
    assert (r["source"], r["segments"], r.get("warning")) == ("draft.rttm", [], None)


def test_the_channels_of_a_lav_receiver_are_drafted_on_its_track(tmp_path):
    sdir = make_session(tmp_path, devices=("lav",))
    base, meta = sdir / "aligned", meta_of(sdir)
    write(base / "draft.rttm", *rttm((1, "lav_ch1"), (3, "lav_ch2")))
    from_rttm = annotate.draft(sdir, meta, "aligned", base, ["lav"])
    write(base / "utterances.tsv", HEAD, "lav_ch1\t\t1.0\t2.0\t1.0\tunlabeled", "lav_ch2\t\t3.0\t4.0\t1.0\tunlabeled")
    from_tsv = annotate.draft(sdir, meta, "aligned", base, ["lav"])
    for d in (from_rttm, from_tsv):
        assert [(r["device"], r["start"], r["end"]) for r in d["segments"]] == [("lav", 1.0, 2.0), ("lav", 3.0, 4.0)] and "warning" not in d


def test_speech_of_somebody_who_is_on_no_device_is_reported(session, page):
    write(session / "aligned" / "draft.rttm", *rttm((1, "spk1"), (3, "ABC"), (5, "ABC"), (7, "lav_ch1")))
    r = page.get("/api/annotate/s/S1/draft?devices=spk1,spk2").json()
    assert r["segments"] == [{"device": "spk1", "start": 1.0, "end": 2.0}]
    assert "ABC (2 segments), lav_ch1 (1 segments)" in r["warning"] and "draft.rttm" in r["warning"]


def test_a_room_mic_is_drafted_only_when_it_is_all_there_is(tmp_path):
    sdir = make_session(tmp_path, devices=("spk1", "center"))
    base, meta = sdir / "aligned", meta_of(sdir)
    for d in ("spk1", "center"):
        talk(base / f"{d}.wav", (2, 4), (6, 8))
    who = lambda s, *devices: [r["device"] for r in annotate.draft(s, meta_of(s), "aligned", s / "aligned", list(devices))["segments"]]
    assert who(sdir, "spk1", "center") == ["spk1", "spk1"]
    assert who(sdir, "center") == []                                                       # what the page asks for once the speaker has segments
    alone = make_session(tmp_path, "S2", devices=("center",))
    talk(alone / "aligned" / "center.wav", (2, 4), (6, 8))
    assert who(alone, "center") == ["center", "center"]
    write(base / "draft.rttm", *rttm((1, "spk1"), (3, "center")))                          # corrected by hand: somebody without an iPad
    assert who(sdir, "spk1", "center") == ["spk1", "center"]


# ---------------- a transcript on the other timeline ----------------
def test_a_transcript_from_before_the_alignment_is_mentioned(tmp_path):
    sdir = make_session(tmp_path / "rec", devices=("spk1",), aligned=False)
    (sdir / "aligned" / "spk1.wav").rename(sdir / "spk1.wav")
    app = FastAPI()
    app.include_router(annotate.make_router(lambda: sdir.parent))
    page = TestClient(app)
    assert page.get("/api/annotate/s/S1").json()["timeline"] == "raw"
    save(sdir, [seg("spk1", 1, 2, "early")], 0)
    assert "unaligned_transcript" not in page.get("/api/annotate/s/S1").json()
    (sdir / "aligned" / "spk1.wav").write_bytes((sdir / "spk1.wav").read_bytes())           # tools.align ran
    assert page.get("/api/annotate/s/S1").json()["unaligned_transcript"] is True
    save(sdir, [seg("spk1", 1, 2, "late")], 0)
    assert "unaligned_transcript" not in page.get("/api/annotate/s/S1").json()              # started again: nothing to explain any more
