"""Default mode (no --pilot): tools.asr_draft writes asr_draft.json for the segments Auto-segment will make, draft() attaches the
text where the boundaries are the same, and the unchecked-ASR flag survives a save. Haas is the fake module of test_asr_draft."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import soundfile as sf

from tests.conftest import make_session
from tests.test_asr_draft import SR, TONE, FakeHaas
from tools import annotate, asr_draft as D


def rttm(rows):
    return "".join(f"SPEAKER s 1 {a} {b - a:.3f} <NA> <NA> {spk} <NA> <NA>\n" for spk, a, b in rows)


# spk1 talks 1-6 alone and 10-12 over spk2's 11-13; spk2 is alone at 8-9: the same shape as test_asr_draft.SEGS
ROWS = [("spk1", 1, 6), ("spk2", 8, 9), ("spk1", 10, 12), ("spk2", 11, 13)]


def make_default(tmp_path, rows=ROWS, seconds=14, aligned=True):
    sdir = make_session(tmp_path / "rec", devices=("spk1", "spk2"), aligned=aligned)
    base = sdir / "aligned" if aligned else sdir
    if not aligned:
        for f in (sdir / "aligned").glob("*.wav"):      # make_session always writes aligned tracks: this one has only raw ones
            f.unlink()
    for d, f in TONE.items():
        t = np.arange(int(SR * seconds)) / SR
        sf.write(str(base / f"{d}.wav"), (0.1 * np.sin(2 * np.pi * f * t)).astype("float32"), SR)
    if aligned:
        (base / "draft.rttm").write_text(rttm(rows))
    return sdir, base


def run(monkeypatch, sdir, *extra):
    monkeypatch.setattr(sys, "argv", ["asr_draft", str(sdir), *extra])
    D.main()


def meta_of(sdir):
    return json.loads((sdir / "session.json").read_text())


def drafted(sdir, base):
    return annotate.draft(sdir, meta_of(sdir), "aligned", base, ["spk1", "spk2"])


def test_the_text_is_for_the_segments_the_page_will_draft_and_comes_back_with_them(tmp_path, monkeypatch):
    fake = FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    before = drafted(sdir, base)["segments"]
    run(monkeypatch, sdir, "--engine", "haas")
    doc = json.loads((base / "asr_draft.json").read_text(encoding="utf-8"))
    assert [(g["device"], g["start"], g["end"]) for g in doc["segments"]] == [(r["device"], r["start"], r["end"]) for r in before]
    assert doc["asr"]["engine"] == "haas" and doc["source"]["segments_from"] == "draft.rttm"
    # voiceprints from each device's own track, spk1 from its solo speech, spk2 too little
    assert [c["speaker"] for c in fake.calls] == ["voiceprint@220", None, "voiceprint@220", None]
    out = drafted(sdir, base)
    assert out["asr"] == 4 and all(r["text"] == "てすと" and r["asr"] is True for r in out["segments"])


def test_changed_boundaries_get_no_stale_text(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    run(monkeypatch, sdir, "--engine", "haas")
    (base / "draft.rttm").write_text(rttm([("spk1", 1.5, 6), ("spk2", 8, 9), ("spk1", 10, 12), ("spk2", 11, 13)]))   # one start moved
    out = drafted(sdir, base)
    assert out["asr"] == 3 and "text" not in out["segments"][0] and out["segments"][0]["start"] == 1.5


def test_a_boundary_moved_by_a_few_hundredths_is_already_not_the_same_segment(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    run(monkeypatch, sdir, "--engine", "haas")
    (base / "draft.rttm").write_text(rttm([("spk1", 1.04, 6), ("spk2", 8, 9), ("spk1", 10, 12), ("spk2", 11, 13)]))
    assert drafted(sdir, base)["asr"] == 3


@pytest.mark.parametrize("content", ["{not json", "[]", '{"segments": 5}', '{"segments": [{"device": "spk1"}]}',
                                     '{"segments": [{"device": "spk1", "start": "x", "end": 2, "text": "a"}]}', ""])
def test_a_damaged_asr_draft_never_breaks_auto_segment(tmp_path, content):
    sdir, base = make_default(tmp_path)
    (base / "asr_draft.json").write_text(content)
    out = drafted(sdir, base)
    assert len(out["segments"]) == 4 and out["asr"] == 0 and all("text" not in r for r in out["segments"])


def test_a_damaged_asr_draft_is_reported_not_silently_ignored(tmp_path):
    sdir, base = make_default(tmp_path)
    assert "asr_warning" not in drafted(sdir, base)                      # no file: nothing to warn about
    for content in ("{not json", '{"segments": [{"device": "spk1", "start": HUGE, "end": 2, "text": "a"}]}'):
        (base / "asr_draft.json").write_text(content.replace("HUGE", "1" + "0" * 400))   # a huge integer: float() overflows
        out = drafted(sdir, base)
        assert out["asr"] == 0 and len(out["segments"]) == 4 and "could not be read" in out["asr_warning"]


def test_text_made_for_an_earlier_alignment_is_not_attached(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    run(monkeypatch, sdir, "--engine", "haas")
    assert drafted(sdir, base)["asr"] == 4 and "asr_warning" not in drafted(sdir, base)
    (base / "alignment.json").write_text(json.dumps({"start_chirp_at_s": 0.9}))      # aligned again: same boundaries, other audio
    out = drafted(sdir, base)
    assert out["asr"] == 0 and "earlier alignment" in out["asr_warning"] and all("text" not in r for r in out["segments"])


def test_a_draft_without_a_fingerprint_is_still_used(tmp_path):
    sdir, base = make_default(tmp_path)         # written by an older version of the tool: no source.alignment_sha1
    (base / "asr_draft.json").write_text(json.dumps({"source": {"segments_from": "draft.rttm"}, "segments": [
        {"device": "spk1", "start": 1, "end": 6, "text": "a"}]}))
    out = drafted(sdir, base)
    assert out["asr"] == 1 and "asr_warning" not in out


def test_text_made_before_alignment_is_flagged_once_the_session_is_aligned(tmp_path, monkeypatch, capsys):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path, aligned=False)       # two raw tracks: refused, so use one device
    meta = meta_of(sdir)
    del meta["devices"]["spk2"]
    (sdir / "session.json").write_text(json.dumps(meta))
    monkeypatch.setattr(annotate, "draft", lambda *a: {"source": "silence", "segments": [{"device": "spk1", "start": 1.0, "end": 6.0}]})
    run(monkeypatch, sdir, "--engine", "haas")
    assert (sdir / "asr_draft.json").exists() and "not aligned" in capsys.readouterr().out
    monkeypatch.undo()
    (sdir / "aligned").mkdir(exist_ok=True)
    sf.write(str(sdir / "aligned" / "spk1.wav"), np.zeros(SR, np.float32), SR)      # tools.align has run: the page switches timeline
    (sdir / "aligned" / "draft.rttm").write_text(rttm([("spk1", 1, 6)]))
    out = annotate.draft(sdir, meta, "aligned", sdir / "aligned", ["spk1"])
    assert out["asr"] == 0 and "before the session was aligned" in out["asr_warning"]


def test_empty_asr_text_is_not_attached(tmp_path):
    sdir, base = make_default(tmp_path)
    (base / "asr_draft.json").write_text(json.dumps({"segments": [{"device": "spk1", "start": 1, "end": 6, "text": "  "}]}))
    assert drafted(sdir, base)["asr"] == 0


def test_without_an_asr_draft_the_page_gets_what_it_always_did(tmp_path):
    sdir, base = make_default(tmp_path)
    out = drafted(sdir, base)
    assert out["asr"] == 0 and [set(r) for r in out["segments"]] == [{"device", "start", "end"}] * 4


def test_running_again_replaces_the_file(tmp_path, monkeypatch, capsys):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    run(monkeypatch, sdir, "--engine", "haas")
    run(monkeypatch, sdir, "--engine", "haas", "--haas-mode", "intended")
    assert json.loads((base / "asr_draft.json").read_text())["asr"]["mode"] == "intended" and "Replaced" in capsys.readouterr().out


def test_several_unaligned_tracks_are_refused(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, _ = make_default(tmp_path, aligned=False)
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, sdir, "--engine", "haas")
    assert "tools.align" in str(e.value) and not (sdir / "asr_draft.json").exists()


def test_no_speech_writes_nothing(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path, rows=[])
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, sdir, "--engine", "haas")
    assert "No speech" in str(e.value) or "No audio" in str(e.value)


def test_pilot_and_pilot_id_go_together(tmp_path, monkeypatch):
    sdir, _ = make_default(tmp_path)
    for extra in (["--pilot", str(tmp_path)], ["--pilot-id", "P1"]):
        with pytest.raises(SystemExit) as e:
            run(monkeypatch, sdir, *extra)
        assert e.value.code == 2


def test_room_mics_get_no_voiceprint(tmp_path, monkeypatch):
    fake = FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    meta = meta_of(sdir)
    meta["devices"]["center"] = dict(meta["devices"]["spk1"], wav_file="center.wav")
    (sdir / "session.json").write_text(json.dumps(meta))
    sf.write(str(base / "center.wav"), np.zeros(SR * 14, np.float32) + 0.05 * np.sin(np.arange(SR * 14) / 7), SR)
    (base / "draft.rttm").write_text(rttm(ROWS + [("center", 1, 6)]))
    monkeypatch.setattr(annotate, "draft", lambda sdir_, meta_, tl, b, devs: {"source": "draft.rttm", "segments": [
        {"device": "spk1", "start": 1.0, "end": 6.0}, {"device": "center", "start": 1.0, "end": 6.0}]})
    run(monkeypatch, sdir, "--engine", "haas")
    assert [c["speaker"] for c in fake.calls] == ["voiceprint@220", None]
    assert list(json.loads((base / "asr_draft.json").read_text())["asr"]["focus_by_speaker"]) == ["spk1"]


def test_the_session_list_does_not_count_unchecked_asr_text_as_done(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    sdir, _ = make_default(tmp_path)
    annotate.save_transcript(sdir, meta_of(sdir), {"rev": 0, "segments": [
        seg("spk1", 1, 6, "drafted", asr=True), seg("spk2", 8, 9, "checked"), seg("spk1", 10, 12, "")]})
    app = FastAPI(); app.include_router(annotate.make_router(lambda: sdir.parent))
    row = TestClient(app).get("/api/annotate/sessions").json()[0]
    assert (row["done"], row["segments"]) == (1, 3)


def test_a_room_mic_in_pilot_vad_does_not_block_enrollment(tmp_path, monkeypatch):
    from tests.test_asr_draft import make_recording, run_main
    fake = FakeHaas(monkeypatch)
    # spk1 talks 1-6; the room mic "center" has a segment at 3-4 of its own: it must not cut spk1's solo speech
    sdir, pdir = make_recording(tmp_path, [{"id": "a", "speaker_id": "spk1", "start": 1, "end": 6, "vad": {"flag": "clean"}},
                                           {"id": "b", "speaker_id": "center", "start": 3, "end": 4, "vad": {"flag": "clean"}}])
    meta = meta_of(sdir)
    meta["devices"]["center"] = dict(meta["devices"]["spk1"], wav_file="center.wav")
    (sdir / "session.json").write_text(json.dumps(meta))
    sf.write(str(sdir / "aligned" / "center.wav"), np.zeros(SR * 14, np.float32), SR)
    doc = run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    assert doc["asr"]["enroll_s"] == {"spk1": 5.0} and list(doc["asr"]["focus_by_speaker"]) == ["spk1"]
    assert [c["speaker"] for c in fake.calls] == ["voiceprint@220", None]      # the room mic's own turn: no voiceprint


# ---------------- the flag survives saves ----------------
def seg(dev, a, b, text="", **kw):
    return {"id": f"{dev}-{a}", "device": dev, "start": a, "end": b, "text": text, "emotion": "neutral", **kw}


def test_the_unchecked_flag_is_saved_loaded_and_kept_out_of_the_table(tmp_path):
    sdir, base = make_default(tmp_path)
    meta = meta_of(sdir)
    rev = annotate.save_transcript(sdir, meta, {"rev": 0, "segments": [seg("spk1", 1, 6, "てすと", asr=True), seg("spk2", 8, 9, "確認済み")]})
    stored = json.loads((base / "transcript.json").read_text(encoding="utf-8"))["segments"]
    assert stored[0]["asr"] is True and "asr" not in stored[1]                       # absent, not false: old transcripts are unchanged
    assert [g.get("asr") for g in annotate.load_transcript(base)["segments"]] == [True, None]
    assert "asr" not in (base / "transcript.tsv").read_text().splitlines()[0]
    # the annotator marks it checked: the page sends no flag, and the file loses it
    annotate.save_transcript(sdir, meta, {"rev": rev, "segments": [seg("spk1", 1, 6, "てすと"), seg("spk2", 8, 9, "確認済み")]})
    assert all("asr" not in g for g in json.loads((base / "transcript.json").read_text())["segments"])


def test_a_flag_on_empty_text_is_dropped_and_only_true_counts(tmp_path):
    sdir, base = make_default(tmp_path)
    annotate.save_transcript(sdir, meta_of(sdir), {"rev": 0, "segments": [
        seg("spk1", 1, 6, "", asr=True), seg("spk2", 8, 9, "a", asr="yes"), seg("spk1", 10, 12, "b", asr=1)]})
    assert all("asr" not in g for g in json.loads((base / "transcript.json").read_text())["segments"])


def test_a_segment_of_a_missing_track_keeps_its_flag(tmp_path):
    sdir, base = make_default(tmp_path)
    meta = meta_of(sdir)
    rev = annotate.save_transcript(sdir, meta, {"rev": 0, "segments": [seg("spk1", 1, 6, "a"), seg("spk2", 8, 9, "b", asr=True)]})
    (base / "spk2.wav").unlink()
    annotate.save_transcript(sdir, meta, {"rev": rev, "segments": [seg("spk1", 1, 6, "a2")]})
    assert [g.get("asr") for g in json.loads((base / "transcript.json").read_text())["segments"]] == [None, True]


def test_pause_based_segments_of_several_speakers_come_with_a_crosstalk_note(tmp_path, monkeypatch, capsys):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    monkeypatch.setattr(annotate, "draft", lambda *a: {"source": "silence", "segments": [
        {"device": "spk1", "start": 1.0, "end": 6.0}, {"device": "spk2", "start": 8.0, "end": 9.0}]})
    run(monkeypatch, sdir, "--engine", "haas")
    assert "draft_rttm" in capsys.readouterr().out
    monkeypatch.setattr(annotate, "draft", lambda *a: {"source": "draft.rttm", "segments": [{"device": "spk1", "start": 1.0, "end": 6.0}]})
    run(monkeypatch, sdir, "--engine", "haas")
    assert "draft_rttm" not in capsys.readouterr().out
