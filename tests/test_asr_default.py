"""Default mode (no --pilot): tools.asr_draft writes asr_draft.json for the segments Auto-segment will make, draft() attaches the
text where the boundaries are the same, and the unchecked-ASR flag survives a save. Haas is the fake module of test_asr_draft."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tests.conftest import make_session
from tests.test_asr_draft import SR, TONE, FakeHaas
from tools import annotate, asr_draft as D, draft_rttm
from tools.utterances import read_rttm


def rttm(rows):
    return "".join(f"SPEAKER s 1 {a} {b - a:.3f} <NA> <NA> {spk} <NA> <NA>\n" for spk, a, b in rows) or "\n"   # as draft_rttm when nobody spoke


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


def test_what_is_wrong_with_the_recorders_table_is_said_before_any_work(tmp_path, monkeypatch, capsys):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    (base / "draft.rttm").write_text("")
    with pytest.raises(SystemExit, match="draft.rttm cannot be read"):
        run(monkeypatch, sdir, "--engine", "haas")
    (base / "draft.rttm").write_text(rttm([("XYZ", 1, 6)]))
    with pytest.raises(SystemExit, match="No speech"):
        run(monkeypatch, sdir, "--engine", "haas")
    assert "XYZ (1 segments)" in capsys.readouterr().out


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


@pytest.mark.parametrize("change", ["audio", "alignment"])
def test_a_session_realigned_while_this_runs_gets_no_draft(tmp_path, monkeypatch, change):
    FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, -30)          # pauses + level comparison: the levels are read apart from the audio that is transcribed
    real = D.level_segments

    def realigned(paths):
        out = real(paths)           # read before; tools.align rewrites the tracks (or the alignment) right after
        if change == "audio":
            sf.write(str(base / "spk2.wav"), np.zeros(SR * 40, np.float32), SR)
        else:
            (base / "alignment.json").write_text(json.dumps({"start_chirp_at_s": 0.9}))
        return out
    monkeypatch.setattr(D, "level_segments", realigned)
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, sdir, "--engine", "haas")
    assert "changed while this was running" in str(e.value) and not (base / "asr_draft.json").exists()


def test_the_fingerprint_is_the_alignment_the_audio_was_read_with(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    (base / "alignment.json").write_text(json.dumps({"start_chirp_at_s": 0.5}))
    run(monkeypatch, sdir, "--engine", "haas")
    assert json.loads((base / "asr_draft.json").read_text())["source"]["alignment_sha1"] == D.sha1_file(base / "alignment.json")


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


# ---------------- pause-based segments, several speakers: voiceprints from a level comparison ----------------
# Two iPads, each hearing the other speaker at `bleed_db` below the wearer's own voice. A voice is a burst of a pure tone (spk1 220 Hz,
# spk2 330 Hz), so FakeHaas's voiceprint says whose voice an enrollment clip holds.
SPOKEN = {"spk1": [(1, 11), (20, 24), (30, 33)],      # alone 1-11 and 20-24 (14 s); 30-33 is spoken over spk2
          "spk2": [(13, 17), (26, 34)]}               # alone 13-17, 26-30 and 33-34, minus a 0.3 s margin round spk1's 30-33: 4 + 3.7 + 0.7 s
SOLO_S = {"spk1": 14.0, "spk2": 8.4}


def burst(freq, spans, n, amp=0.1):
    t = np.arange(n) / SR
    env = np.zeros(n)
    for a, b in spans:
        env[int(a * SR):int(b * SR)] = 1.0
    env = np.convolve(env, np.hanning(161) / np.hanning(161).sum(), "same")     # 10 ms edges: no clicks
    return (amp * env * np.sin(2 * np.pi * freq * t)).astype("float32")


def make_crosstalk(tmp_path, bleed_db, gains=(1.0, 1.0), amps=(0.1, 0.1), seconds=40, rttm_file=False):
    """An aligned session with no draft.rttm (so Auto-segment and tools.asr_draft use the pauses), the voices mirrored onto each other's mic."""
    sdir, base = make_default(tmp_path, seconds=seconds)
    (base / "draft.rttm").unlink()
    n, g = int(SR * seconds), 10 ** (bleed_db / 20)
    v1, v2 = burst(TONE["spk1"], SPOKEN["spk1"], n, amps[0]), burst(TONE["spk2"], SPOKEN["spk2"], n, amps[1])
    rng = np.random.default_rng(1)
    for dev, own, other, gain in (("spk1", v1, v2, gains[0]), ("spk2", v2, v1, gains[1])):
        x = gain * (own + g * other + 0.002 * rng.standard_normal(n).astype("float32"))   # the room noise goes through the same gain
        sf.write(str(base / f"{dev}.wav"), x.astype("float32"), SR)
    return sdir, base


def focus_of(base):
    return json.loads((base / "asr_draft.json").read_text(encoding="utf-8"))["asr"]


@pytest.mark.parametrize("bleed_db", [-30, -16, -9])
def test_pause_based_enrollment_uses_only_stretches_where_one_mic_is_clearly_the_loudest(tmp_path, monkeypatch, capsys, bleed_db):
    fake = FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, bleed_db)
    run(monkeypatch, sdir, "--engine", "haas")
    asr = focus_of(base)
    assert json.loads((base / "asr_draft.json").read_text())["source"]["segments_from"] == "silence"
    assert asr["focus_by_speaker"] == {"spk1": True, "spk2": True}
    # each voiceprint is made of the wearer's own voice (220 / 330 Hz) and of nothing else, however much bleed the pauses picked up
    assert [f for f, _ in fake.embedded] == [220, 330]
    for (_, seconds), spk in zip(fake.embedded, ("spk1", "spk2")):
        assert seconds == pytest.approx(SOLO_S[spk], abs=0.5)
    assert "level comparison" in capsys.readouterr().out


def test_bleed_as_loud_as_the_wearers_own_voice_gives_nobody_a_voiceprint(tmp_path, monkeypatch, capsys):
    # at 0 dB both tracks hold both voices at the same level (here: the same track): no stretch is anyone's alone, and the run says so
    fake = FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, 0)
    run(monkeypatch, sdir, "--engine", "haas")
    assert focus_of(base)["focus_by_speaker"] == {"spk1": False, "spk2": False} and fake.embedded == []
    assert "Without focus" in capsys.readouterr().out


def test_bleed_only_3_db_down_is_still_not_told_apart(tmp_path, monkeypatch):
    fake = FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, -3)       # within the 6 dB of the loudest channel that counts as talking
    run(monkeypatch, sdir, "--engine", "haas")
    assert fake.embedded == [] and focus_of(base)["focus"] is False


def test_ipads_with_different_gains_compare_fairly(tmp_path, monkeypatch):
    fake = FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, -16, gains=(1.0, 0.25))      # spk2's iPad is 12 dB quieter, noise floor and all
    run(monkeypatch, sdir, "--engine", "haas")
    assert [f for f, _ in fake.embedded] == [220, 330]
    assert [round(sec) for _, sec in fake.embedded] == [round(SOLO_S["spk1"]), round(SOLO_S["spk2"])]


def test_a_loud_voice_in_the_quiet_speakers_mic_is_not_taken_for_theirs(tmp_path, monkeypatch):
    # spk2 is 3x louder than spk1, so at -9 dB spk2's voice in spk1's mic is as loud as spk1's own voice. A rule that only asks
    # "is this speech loud in my mic" would enrol it for spk1; the comparison with spk2's own mic does not.
    fake = FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, -9, amps=(0.1, 0.3))
    run(monkeypatch, sdir, "--engine", "haas")
    assert dict(fake.embedded).keys() == {220, 330} and [f for f, _ in fake.embedded] == [220, 330]
    assert fake.embedded[0][1] == pytest.approx(SOLO_S["spk1"], abs=0.5)


def test_level_segments_say_what_draft_rttm_would_write(tmp_path, monkeypatch):
    # asr_draft carries its own copy of draft_rttm's per-frame rule (draft_rttm.py is a verbatim copy of the recorder's and must not
    # be edited here); this keeps the two from drifting apart
    for bleed_db in (-16, 0):
        sdir, base = make_crosstalk(tmp_path / str(-bleed_db), bleed_db)
        mine = D.level_segments({d: base / f"{d}.wav" for d in ("spk1", "spk2")})
        monkeypatch.setattr(sys, "argv", ["draft_rttm", str(sdir)])
        draft_rttm.main()
        theirs = read_rttm(base / "draft.rttm")
        for spk in ("spk1", "spk2"):
            got = sorted((g["start"], g["end"]) for g in mine if g["speaker_id"] == spk)
            want = sorted(theirs.get(spk, []))
            assert len(got) == len(want) and all(abs(a - c) < 0.002 and abs(b - d) < 0.002 for (a, b), (c, d) in zip(got, want))
        assert bleed_db == 0 or mine           # the check above is not vacuous


def test_the_level_comparison_is_only_for_pause_based_segments_of_several_wearers(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)           # draft.rttm exists: its segments already reject crosstalk
    monkeypatch.setattr(D, "level_segments", lambda paths: pytest.fail("the levels were compared although draft.rttm made the segments"))
    run(monkeypatch, sdir, "--engine", "haas")
    # and without focus there is nothing to enrol
    sdir2, _ = make_crosstalk(tmp_path / "b", -16)
    run(monkeypatch, sdir2, "--engine", "haas", "--no-focus")
    # one wearer and a room mic: nobody to compare with
    sdir3, base3 = make_crosstalk(tmp_path / "c", -16)
    meta = meta_of(sdir3)
    del meta["devices"]["spk2"]
    meta["devices"]["center"] = dict(meta["devices"]["spk1"], wav_file="center.wav")
    (sdir3 / "session.json").write_text(json.dumps(meta))
    (base3 / "spk2.wav").rename(base3 / "center.wav")
    run(monkeypatch, sdir3, "--engine", "haas")


def test_the_crosstalk_note_is_for_every_engine_and_the_voiceprint_note_only_for_focus(tmp_path, monkeypatch, capsys):
    FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, -16)
    run(monkeypatch, sdir, "--engine", "haas", "--no-focus")        # no voiceprints: the segments can still be doubled by crosstalk
    out = capsys.readouterr().out
    assert "draft_rttm" in out and "transcribed twice" in out and "level comparison" not in out
    run(monkeypatch, sdir, "--engine", "haas")
    out = capsys.readouterr().out
    assert "draft_rttm" in out and "level comparison" in out


def test_enrollment_comes_only_from_stretches_that_are_also_a_segment(tmp_path, monkeypatch):
    # the levels say spk1 is alone 1-11, but the page will only have a segment at 1-6 (the pause detector leaves out chirps and non-speech)
    fake = FakeHaas(monkeypatch)
    sdir, base = make_crosstalk(tmp_path, -16)
    monkeypatch.setattr(annotate, "draft", lambda *a: {"source": "silence", "segments": [
        {"device": "spk1", "start": 1.0, "end": 6.0}, {"device": "spk2", "start": 13.0, "end": 17.0}]})
    run(monkeypatch, sdir, "--engine", "haas")
    assert [f for f, _ in fake.embedded] == [220, 330]
    assert [round(sec, 1) for _, sec in fake.embedded] == [5.0, 4.0]


def test_a_session_with_an_ai_device_keeps_the_pause_based_enrollment(tmp_path, monkeypatch, capsys):
    # draft_rttm compares an AI loopback track by its own rule (digital silence between turns), so the plain level rule is not applied
    FakeHaas(monkeypatch)
    sdir, base = make_default(tmp_path)
    meta = meta_of(sdir)
    meta["devices"]["ai"] = dict(meta["devices"]["spk2"], wav_file="ai.wav")
    (sdir / "session.json").write_text(json.dumps(meta))
    sf.write(str(base / "ai.wav"), np.zeros(SR * 14, np.float32), SR)
    monkeypatch.setattr(D, "level_segments", lambda paths: pytest.fail("levels compared although an AI track is in the session"))
    monkeypatch.setattr(annotate, "draft", lambda *a: {"source": "silence", "segments": [
        {"device": "spk1", "start": 1.0, "end": 6.0}, {"device": "ai", "start": 8.0, "end": 9.0}]})
    run(monkeypatch, sdir, "--engine", "haas")
    assert "level comparison" not in capsys.readouterr().out and (base / "asr_draft.json").exists()


def test_the_level_rule_keeps_draft_rttms_constants():
    # the copy of draft_rttm here is verbatim and may be updated from the recorder's; the rule in level_segments is ours, so its numbers are read back
    import re
    src = Path(draft_rttm.__file__).read_text()
    default = lambda flag: float(re.search(rf'"{flag}".*?default=([\d.]+)', src).group(1))
    assert (default("--snr-db"), default("--overlap-db"), default("--min-dur"), default("--min-gap")) == \
           (D.LEVEL_SNR_DB, D.LEVEL_OVERLAP_DB, D.LEVEL_MIN_DUR_S, D.LEVEL_MIN_GAP_S)
    assert "np.percentile(E, 10, axis=1, keepdims=True)" in src and "size=(1, 7)" in src and "loudest - args.overlap_db" in src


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
    assert "level comparison" in capsys.readouterr().out
    monkeypatch.setattr(annotate, "draft", lambda *a: {"source": "draft.rttm", "segments": [{"device": "spk1", "start": 1.0, "end": 6.0}]})
    run(monkeypatch, sdir, "--engine", "haas")
    assert "level comparison" not in capsys.readouterr().out
