"""tools.asr_draft: the Haas engine's per-speaker enrollment and what reaches the model. Haas itself is replaced by a fake module
(it needs NeMo and a GPU), so these check our side: who is enrolled with what, what each turn is sent with, and what is recorded."""
from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest
import soundfile as sf

from tests.conftest import make_session
from tools import asr_draft as D

SR = 16000
TONE = {"spk1": 220.0, "spk2": 330.0}


def seg(spk, a, b, flag="clean"):
    return {"id": f"{spk}-{a}", "speaker_id": spk, "start": a, "end": b, "vad": {"flag": flag}}


# ---------------- solo_regions / enrollment_clip: pure ----------------
def test_solo_regions_cut_out_whatever_the_other_speaker_touches():
    segs = [seg("a", 0, 10), seg("b", 4, 5)]
    # b's segment plus 0.3 s on both sides is 3.7-5.3: a's solo speech is what is left on either side
    assert D.solo_regions(segs, "a") == [(0, pytest.approx(3.7)), (pytest.approx(5.3), 10)]
    assert D.solo_regions(segs, "b") == []          # b talks entirely inside a's speech


def test_solo_regions_merge_overlapping_blockers_and_drop_crumbs():
    segs = [seg("a", 0, 6), seg("b", 1, 2), seg("b", 2.2, 3), seg("b", 3.5, 3.9)]
    # b blocks 0.7-4.2 as one stretch; before it only 0.7 s is left, after it 1.8 s
    assert D.solo_regions(segs, "a") == [(0, pytest.approx(0.7)), (pytest.approx(4.2), 6)]
    # a piece shorter than PIECE_MIN_S is dropped
    assert D.solo_regions([seg("a", 0, 1.0), seg("b", 0.6, 3)], "a") == []     # 0.3 s left before b


def test_solo_regions_skip_flagged_speech_and_a_flagged_other_does_not_block():
    segs = [seg("a", 0, 5, flag=D.FLAG), seg("a", 6, 9), seg("b", 7, 7.5, flag=D.FLAG), seg("b", 8.5, 8.8)]
    out = D.solo_regions(segs, "a")
    # a's flagged 0-5 is not enrollment; b's flagged 7-7.5 is bleed of a, so it is no gap; b's clean 8.5-8.8 still cuts 8.2-9.1
    assert out == [(6, pytest.approx(8.2))]
    # and the same rule the other way round: a's flagged 0-5 does not block b
    assert D.solo_regions([seg("a", 0, 5, flag=D.FLAG), seg("b", 1, 4)], "b") == [(1, 4)]
    assert D.solo_regions([seg("a", 0, 5), seg("b", 1, 4, flag=D.FLAG)], "a") == [(0, 5)]


def test_enrollment_clip_takes_the_longest_pieces_up_to_the_cap_in_time_order():
    track = np.arange(30 * SR, dtype=np.float32)       # every sample is its own index, so the cut is visible
    regions = [(0.0, 1.0), (5.0, 9.0), (12.0, 14.0), (20.0, 23.0)]
    clip = D.enrollment_clip(track, regions, max_s=6.0)
    # 4 s + 2 s fit: (5-9) and the longer of the rest, (20-23) cut to 2 s; the 1 s and the 2 s piece at 12 do not
    starts = [int(clip[0]), int(clip[4 * SR])]
    assert len(clip) == 6 * SR and starts == [5 * SR, 20 * SR]


def test_enrollment_clip_without_solo_speech_is_empty():
    assert len(D.enrollment_clip(np.zeros(10 * SR, np.float32), [])) == 0


# ---------------- the engine end to end, against a fake haas_asr ----------------
class FakeHaas:
    """Stands in for haas_asr: a voiceprint is the dominant frequency of its enrollment, so a test can tell whose audio made it."""
    def __init__(self, monkeypatch, modes=("verbatim", "intended"), can_follow=True, fast_ok=True, embed_error=None):
        self.calls, self.embedded, self.loaded = [], [], []
        outer = self
        mod, fast = types.ModuleType("haas_asr"), types.ModuleType("haas_asr.fast")
        mod.__version__ = "9.9.9"

        class Model:
            pass
        m = Model()
        if modes:
            m.modes = list(modes)
        m.has_speaker_condition = can_follow
        self.embed_error = embed_error

        def load_model(name, device="auto"):
            outer.loaded.append((name, device))
            return m

        def embed_speaker(model, audio):
            if outer.embed_error:
                raise ValueError(outer.embed_error)
            spec = np.abs(np.fft.rfft(audio))
            freq = round(float(np.argmax(spec)) * SR / len(audio))
            outer.embedded.append((freq, len(audio) / SR))
            return f"voiceprint@{freq}"

        def accelerate(model):
            if not fast_ok:
                raise ValueError("no kernels")
            return types.SimpleNamespace(fast=True)

        def transcribe_longform(engine, audio, *, mode=None, speaker=None, **k):
            outer.calls.append({"speaker": speaker, "seconds": len(audio) / SR, "mode": mode, "fast": getattr(engine, "fast", False),
                                "dtype": str(audio.dtype)})
            return " てすと "
        mod.load_model, mod.embed_speaker, mod.transcribe_longform, fast.accelerate = load_model, embed_speaker, transcribe_longform, accelerate
        mod.fast = fast
        monkeypatch.setitem(sys.modules, "haas_asr", mod)
        monkeypatch.setitem(sys.modules, "haas_asr.fast", fast)


def make_recording(tmp_path, segs, seconds=14):
    sdir = make_session(tmp_path / "rec", devices=("spk1", "spk2"))
    for d, f in TONE.items():
        t = np.arange(int(SR * seconds)) / SR
        sf.write(str(sdir / "aligned" / f"{d}.wav"), (0.1 * np.sin(2 * np.pi * f * t)).astype("float32"), SR)
    pdir = tmp_path / "PILOT" / "P1"
    pdir.mkdir(parents=True)
    (pdir / "vad.json").write_text(json.dumps({"session_id": "P1", "metadata": {"recorder_session": "rec-001"}, "segments": segs}))
    return sdir, pdir


# spk1: 1-6 on its own, then 10-12 over spk2's 11-13: 5 s + 0.7 s solo (spk2's 0.3 s margin starts at 10.7). spk2: 8-9 and 13 only: 1.7 s, not enough.
SEGS = [seg("spk1", 1, 6), seg("spk2", 8, 9), seg("spk1", 10, 12), seg("spk2", 11, 13)]


def run_main(monkeypatch, sdir, pdir, *extra):
    monkeypatch.setattr(sys, "argv", ["asr_draft", str(sdir), "--pilot", str(pdir.parent), "--pilot-id", "P1", *extra])
    D.main()
    return json.loads((pdir / "draft.json").read_text(encoding="utf-8"))


def test_haas_sends_each_turn_with_its_own_speakers_voiceprint(tmp_path, monkeypatch, capsys):
    fake = FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, SEGS)
    doc = run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    out = capsys.readouterr().out
    # spk1's voiceprint is made from spk1's own track (220 Hz), from its 5.7 s alone; spk2 has 1.7 s alone, so no voiceprint
    assert len(fake.embedded) == 1 and fake.embedded[0][0] == 220 and fake.embedded[0][1] == pytest.approx(5.7, abs=0.01)
    by_turn = [(s["speaker_id"], c["speaker"]) for s, c in zip(sorted(doc["segments"], key=lambda s: (s["start"], s["speaker_id"])), fake.calls)]
    assert by_turn == [("spk1", "voiceprint@220"), ("spk2", None), ("spk1", "voiceprint@220"), ("spk2", None)]
    assert "spk2 has 1.7 s of speech with nobody else talking" in out
    assert all(c["mode"] == "verbatim" and c["fast"] and c["dtype"] == "float32" for c in fake.calls)
    assert fake.loaded == [(D.HAAS_MODEL, "auto")]
    assert [s["text"] for s in doc["segments"]] == ["てすと"] * 4        # stripped


def test_haas_records_how_the_draft_was_made(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, SEGS)
    asr = run_main(monkeypatch, sdir, pdir, "--engine", "haas", "--haas-mode", "intended", "--device", "cuda", "--model", "me/own")["asr"]
    assert asr == {"engine": "haas", "model": "me/own", "language": "ja", "haas_asr": "9.9.9", "mode": "intended", "focus": True,
                   "focus_by_speaker": {"spk1": True, "spk2": False}, "fast": True, "enroll_s": {"spk1": 5.7, "spk2": 0.0}, "filter": "v2-rate"}


def test_no_focus_makes_no_voiceprints(tmp_path, monkeypatch):
    fake = FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, SEGS)
    asr = run_main(monkeypatch, sdir, pdir, "--engine", "haas", "--no-focus")["asr"]
    assert fake.embedded == [] and {c["speaker"] for c in fake.calls} == {None}
    assert asr["focus"] is False and asr["enroll_s"] == {} and asr["focus_by_speaker"] == {}


def test_a_turn_over_thirty_seconds_goes_whole_to_haas_which_cuts_it_itself(tmp_path, monkeypatch):
    fake = FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, [seg("spk1", 1, 25), seg("spk1", 25.5, 50), seg("spk2", 52, 56)], seconds=60)
    doc = run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    long_turn = next(c for c in fake.calls if c["seconds"] > 30)
    assert len(doc["segments"]) == 2 and long_turn["speaker"] == "voiceprint@220" and long_turn["seconds"] == pytest.approx(49 + 0.4, abs=0.05)


def test_the_run_names_the_speakers_that_had_no_focus(tmp_path, monkeypatch, capsys):
    FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, SEGS)
    run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    summary = [l for l in capsys.readouterr().out.splitlines() if l.startswith("Without focus")]
    assert len(summary) == 1 and summary[0].endswith(": spk2.")


def test_a_runaway_decode_is_still_dropped_for_haas_and_kept_under_asr_dropped(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, [seg("spk1", 1, 2), seg("spk2", 8, 9)])
    monkeypatch.setattr(sys.modules["haas_asr"], "transcribe_longform", lambda *a, **k: "はい" * 40)    # 80 characters in 1 s
    doc = run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    assert [s["text"] for s in doc["segments"]] == ["", ""] and [s["asr_dropped"] for s in doc["segments"]] == ["はい" * 40] * 2


def test_stock_outro_text_is_not_dropped_for_haas_but_is_for_whisper(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, [seg("spk1", 1, 2), seg("spk2", 8, 9)])
    monkeypatch.setattr(sys.modules["haas_asr"], "transcribe_longform", lambda *a, **k: "ありがとうございました")
    doc = run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    assert [s["text"] for s in doc["segments"]] == ["ありがとうございました"] * 2 and not any("asr_dropped" in s for s in doc["segments"])


@pytest.mark.parametrize("language", ["", "en", "id"])
def test_haas_refuses_other_languages_and_writes_nothing(tmp_path, monkeypatch, language):
    fake = FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, SEGS)
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, sdir, pdir, "--engine", "haas", "--language", language)
    assert "Japanese only" in str(e.value) and not (pdir / "draft.json").exists() and fake.loaded == []


def test_haas_flags_with_another_engine_are_refused_not_ignored(tmp_path, monkeypatch):
    sdir, pdir = make_recording(tmp_path, SEGS)
    for flags in (["--no-focus"], ["--haas-mode", "intended"]):
        with pytest.raises(SystemExit) as e:
            run_main(monkeypatch, sdir, pdir, "--engine", "sherox", *flags)
        assert "only apply to --engine haas" in str(e.value) and not (pdir / "draft.json").exists()


def test_the_language_and_install_checks_come_before_any_audio_is_read(tmp_path, monkeypatch):
    # the recording does not exist: the error must be about the flag, not about the missing session
    monkeypatch.setattr(sys, "argv", ["asr_draft", str(tmp_path / "nope"), "--pilot", str(tmp_path), "--pilot-id", "P1", "--engine", "haas", "--language", "en"])
    with pytest.raises(SystemExit) as e:
        D.main()
    assert "Japanese only" in str(e.value)
    monkeypatch.setitem(sys.modules, "haas_asr", None)
    monkeypatch.setattr(sys, "argv", ["asr_draft", str(tmp_path / "nope"), "--pilot", str(tmp_path), "--pilot-id", "P1", "--engine", "haas"])
    with pytest.raises(SystemExit) as e:
        D.main()
    assert "uv sync" in str(e.value)


def test_a_bad_enrollment_is_reported_as_that_not_as_a_model_that_cannot_follow(tmp_path, monkeypatch):
    FakeHaas(monkeypatch, embed_error="enrollment contains NaN")
    sdir, pdir = make_recording(tmp_path, SEGS)
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    assert "spk1's voiceprint" in str(e.value) and "NaN" in str(e.value) and "cannot follow" not in str(e.value)


def test_haas_missing_install_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "haas_asr", None)      # makes `import haas_asr` raise ImportError
    sdir, pdir = make_recording(tmp_path, SEGS)
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    assert "uv sync" in str(e.value) and "Haas-ASR" in str(e.value) and not (pdir / "draft.json").exists()


def test_a_model_that_cannot_follow_a_speaker_points_to_no_focus(tmp_path, monkeypatch):
    FakeHaas(monkeypatch, modes=None, can_follow=False)
    sdir, pdir = make_recording(tmp_path, SEGS)
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    assert "--no-focus" in str(e.value) and not (pdir / "draft.json").exists()
    # without focus the same model works, and records that it has no writing mode
    doc = run_main(monkeypatch, sdir, pdir, "--engine", "haas", "--no-focus")
    assert doc["asr"]["mode"] is None and doc["asr"]["focus"] is False


def test_a_model_without_writing_modes_refuses_intended(tmp_path, monkeypatch):
    FakeHaas(monkeypatch, modes=None)
    sdir, pdir = make_recording(tmp_path, SEGS)
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, sdir, pdir, "--engine", "haas", "--haas-mode", "intended")
    assert "no writing modes" in str(e.value)


def test_fast_inference_failing_falls_back_and_says_so(tmp_path, monkeypatch, capsys):
    fake = FakeHaas(monkeypatch, fast_ok=False)
    sdir, pdir = make_recording(tmp_path, SEGS)
    asr = run_main(monkeypatch, sdir, pdir, "--engine", "haas")["asr"]
    assert asr["fast"] is False and not any(c["fast"] for c in fake.calls) and "fast inference unavailable" in capsys.readouterr().out


def test_a_missing_fast_module_falls_back_to_the_plain_path(tmp_path, monkeypatch, capsys):
    fake = FakeHaas(monkeypatch)
    monkeypatch.delattr(sys.modules["haas_asr"], "fast")
    monkeypatch.setitem(sys.modules, "haas_asr.fast", None)          # `from haas_asr import fast` raises ImportError, as when its own imports are missing
    sdir, pdir = make_recording(tmp_path, SEGS)
    asr = run_main(monkeypatch, sdir, pdir, "--engine", "haas")["asr"]
    assert asr["fast"] is False and fake.calls and not any(c["fast"] for c in fake.calls) and "fast inference unavailable" in capsys.readouterr().out


def test_the_draft_stays_write_once_with_haas(tmp_path, monkeypatch):
    FakeHaas(monkeypatch)
    sdir, pdir = make_recording(tmp_path, SEGS)
    run_main(monkeypatch, sdir, pdir, "--engine", "haas")
    before = (pdir / "draft.json").read_bytes()
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, sdir, pdir, "--engine", "haas", "--haas-mode", "intended")
    assert "already exists" in str(e.value) and (pdir / "draft.json").read_bytes() == before


# ---------------- the engines that were already there still work through the new (audio, speaker) call ----------------
def test_whisper_engine_still_runs_and_keeps_its_hallucination_filter(tmp_path, monkeypatch):
    fw = types.ModuleType("faster_whisper")
    seen, clips = {}, []

    class WhisperModel:
        def __init__(self, name, device, compute_type):
            seen["model"] = name

        def transcribe(self, x, **k):
            clips.append(x)
            return [types.SimpleNamespace(text="ご視聴ありがとうございました", no_speech_prob=0.1, avg_logprob=-0.2)], None
    fw.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    sdir, pdir = make_recording(tmp_path, [seg("spk1", 1, 2), seg("spk2", 8, 9)])
    doc = run_main(monkeypatch, sdir, pdir)
    assert seen["model"] == "large-v3" and doc["asr"]["engine"] == "faster-whisper" and doc["asr"]["filter"] == "v2"
    assert [s["text"] for s in doc["segments"]] == ["", ""] and all(s["asr_dropped"] for s in doc["segments"])
    # what reached the model: each turn's own speaker's track, with PAD_S of context on both sides, not silence or the other track
    assert len(clips) == 2 and [round(len(c) / SR, 2) for c in clips] == [1 + 2 * D.PAD_S, 1 + 2 * D.PAD_S]
    for clip, spk in zip(clips, ("spk1", "spk2")):
        assert np.argmax(np.abs(np.fft.rfft(clip))) * SR / len(clip) == pytest.approx(TONE[spk], abs=2)
