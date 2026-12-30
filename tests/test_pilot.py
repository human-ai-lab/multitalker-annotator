"""Pilot mode: exports, authorship, startup and resume checks, speech intervals vs turns, retries."""
from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tests.conftest import FakeOverlap, make_session
from tools import annotate, fsio, pilot as P


def seg(spk, a, b, i=None):
    return {"id": i or f"{spk}-{a}", "speaker_id": spk, "start": a, "end": b, "vad": {"flag": "clean"}}


# spk1 talks 1-3 and 3.5-6 (a 0.5 s pause: one turn 1-6); spk2 says something short INSIDE that pause (3.1-3.4),
# and later really overlaps spk1's second stretch (5-7).
VAD_SEGS = [seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk2", 3.1, 3.4), seg("spk2", 5, 7)]


def build(tmp: Path, annotator="r1", second=False, vad_segs=None, draft="auto", session_id="rec-001", recorded_for="rec-001",
          aligned=True, devices=("spk1", "spk2")):
    sdir = make_session(tmp / "rec", devices=devices, aligned=aligned, session_id=session_id)
    pdir = tmp / "PILOT" / "P1"
    pdir.mkdir(parents=True)
    vad = {"session_id": "P1", "metadata": {"speakers": [{"speaker_id": s} for s in ("spk1", "spk2")]},
           "segments": copy.deepcopy(vad_segs or VAD_SEGS)}
    if recorded_for:
        vad["metadata"]["recorder_session"] = recorded_for
    (pdir / "vad.json").write_text(json.dumps(vad))
    if draft == "auto":
        draft = make_draft(vad, sdir, pdir)
    if draft:
        (pdir / "draft.json").write_text(json.dumps(draft))
    pil = P.Pilot((tmp / "PILOT").resolve(), "P1", annotator, second, "S1", sdir)
    return sdir, pdir, pil, vad


def make_draft(vad, sdir, pdir, with_source=True):
    turns = P.merge_turns(vad["segments"])
    doc = {"session_id": "P1", "asr": {"engine": "fake"}, "segments": [dict(speaker_id=t["speaker_id"], start=t["start"], end=t["end"], text="こんにちは") for t in turns]}
    if with_source:
        doc["source"] = {"vad_sha1": P.sha1_file(pdir / "vad.json"), "alignment_sha1": P.sha1_file(sdir / "aligned" / "alignment.json")}
    return doc


def meta_of(sdir):
    return json.loads((sdir / "session.json").read_text())


def have_of(sdir):
    return annotate.track_files(meta_of(sdir), sdir / "aligned")


def opened(sdir, pil):
    return P.state(pil, meta_of(sdir), have_of(sdir))


def page_save(sdir, pil, segs, rev, extra=None):
    body = {"rev": rev, "segments": segs, "marks": True, **(extra or {})}
    return P.save(pil, meta_of(sdir), body, FakeOverlap, have_of(sdir))


def exported(pil):
    return json.loads(pil.final.read_text())


def test_fixture_is_a_ready_workspace(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    P.check_ready(pil, meta_of(sdir), have_of(sdir))
    turns = opened(sdir, pil)["transcript"]["segments"]
    assert [(t["device"], t["start"], t["end"]) for t in turns] == [("spk1", 1, 6), ("spk2", 3.1, 3.4), ("spk2", 5, 7)]


# ---------------- 5. speech intervals vs turns ----------------
def test_speaker_inside_another_speakers_pause_gives_zero_overlap(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=[seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk2", 3.1, 3.4)])
    turns = opened(sdir, pil)["transcript"]["segments"]
    page_save(sdir, pil, turns, 0)
    out = exported(pil)
    assert [g["overlap"] for g in out["segments"]] == [False, False]
    assert [g["overlap_with"] for g in out["segments"]] == [[], []]
    # the turn still spans the pause (that is what gets the text), and the speech intervals have the gap in them
    assert [(g["speaker_id"], g["start"], g["end"]) for g in out["segments"]] == [("spk1", 1, 6), ("spk2", 3.1, 3.4)]
    assert [(g["speaker_id"], g["start"], g["end"]) for g in out["speech"] if g["speaker_id"] == "spk1"] == [("spk1", 1, 3), ("spk1", 3.5, 6)]
    # what a turn-edge computation would say, to show the case is the one that used to go wrong
    edge = FakeOverlap.segment_overlaps(out["segments"])
    assert edge[0] == {"spk2"}


def test_a_real_overlap_is_still_overlap(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    by = {(g["speaker_id"], g["start"]): g for g in exported(pil)["segments"]}
    assert by[("spk1", 1)]["overlap_with"] == ["spk2"] and by[("spk2", 5)]["overlap_with"] == ["spk1"]
    assert by[("spk2", 3.1)]["overlap"] is False


def test_speech_survives_the_next_save_and_edge_edits(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=[seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk2", 3.1, 3.4)])
    segs = opened(sdir, pil)["transcript"]["segments"]
    rev = page_save(sdir, pil, segs, 0)
    work = P.load_work(pil)
    assert work["speech"]["spk1"] == [[1, 3], [3.5, 6]]
    t1 = next(g for g in segs if g["device"] == "spk1")
    t1["end"] = 5.0                                   # drag the end in
    rev = page_save(sdir, pil, segs, rev)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 5]]
    t1["end"] = 8.0                                   # and out past where there was speech: the new stretch is speech
    rev = page_save(sdir, pil, segs, rev)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 8]]
    assert all(g["overlap"] is False for g in exported(pil)["segments"])


def test_split_halves_inherit_the_speech_of_their_parent(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=[seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk2", 3.1, 3.4)])
    segs = opened(sdir, pil)["transcript"]["segments"]
    rev = page_save(sdir, pil, segs, 0)
    t1 = next(g for g in segs if g["device"] == "spk1")
    right = dict(t1, id="new-right", start=3.2, end=6, **{"from": t1["id"]})    # split at 3.2, inside the pause
    t1["end"] = 3.2
    rev = page_save(sdir, pil, segs + [right], rev)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 6]]


def test_a_turn_added_on_the_page_is_speech_throughout(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    segs.append({"id": "added", "device": "spk2", "start": 9, "end": 10, "text": "x", "flag": "", "reviewed": False})
    page_save(sdir, pil, segs, 0)
    assert [9, 10] in P.load_work(pil)["speech"]["spk2"]


def test_reconcile_speech_unit():
    prev = [{"id": "a", "device": "d", "start": 0, "end": 10}]
    ps = {"d": [[0, 2], [4, 10]]}
    r = lambda new, parents={}: P.reconcile_speech(prev, ps, new, parents)["d"]
    assert r([{"id": "a", "device": "d", "start": 0, "end": 10}]) == [[0, 2], [4, 10]]
    assert r([{"id": "a", "device": "d", "start": 3, "end": 10}]) == [[4, 10]]
    assert r([{"id": "a", "device": "d", "start": 3, "end": 3.5}]) == []          # all pause: caller falls back to the whole turn
    assert r([{"id": "a", "device": "d", "start": 0, "end": 12}]) == [[0, 2], [4, 12]]
    assert r([{"id": "z", "device": "d", "start": 2.5, "end": 3.5}]) == [[2.5, 3.5]]            # no ancestor
    assert r([{"id": "z", "device": "d", "start": 2.5, "end": 3.5}], {"z": "a"}) == []           # a half of "a"


def test_qa_checks_flags_against_speech_and_hides_turn_edge_noise(tmp_path):
    from types import SimpleNamespace
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=[seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk2", 3.1, 3.4)])
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)

    class V:   # corpus.validate's overlap check, as read from that package
        @staticmethod
        def validate_session(session, tol=0.05):
            real = FakeOverlap.segment_overlaps(session["segments"], tol)
            return [SimpleNamespace(level="warn", code="overlap_flag_mismatch", message="m", segment=s["id"])
                    for i, s in enumerate(session["segments"]) if "overlap" in s and bool(s["overlap"]) != bool(real[i])]
    assert P.qa(pil, V, FakeOverlap) == []
    doc = exported(pil)                                # tamper: claim an overlap the speech does not have
    doc["segments"][0]["overlap"] = True
    pil.final.write_text(json.dumps(doc))
    assert [i["code"] for i in P.qa(pil, V, FakeOverlap)] == ["overlap_flag_mismatch"]


# ---------------- 3. primary and second annotation, and who wrote them ----------------
def test_export_is_stamped_with_its_author(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    rev = page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    ann = exported(pil)["metadata"]["annotation"]
    assert (ann["annotator"], ann["role"], ann["work_rev"]) == ("r1", "primary", rev)
    assert json.loads(pil.work.read_text())["second"] is False


def test_second_annotator_never_touches_final_json(tmp_path):
    sdir, pdir, pil1, vad = build(tmp_path)
    page_save(sdir, pil1, opened(sdir, pil1)["transcript"]["segments"], 0)
    before = pil1.final.read_bytes()
    pil2 = P.Pilot(pil1.dir, "P1", "r2", True, "S1", sdir)
    rev = page_save(sdir, pil2, opened(sdir, pil2)["transcript"]["segments"], 0)
    page_save(sdir, pil2, opened(sdir, pil2)["transcript"]["segments"], rev)
    assert pil1.final.read_bytes() == before and pil2.final.name == "final_b.json"
    assert exported(pil2)["metadata"]["annotation"]["role"] == "second"


def test_run_without_second_cannot_overwrite_the_primary_export(tmp_path):
    sdir, pdir, pil1, vad = build(tmp_path)
    page_save(sdir, pil1, opened(sdir, pil1)["transcript"]["segments"], 0)
    before = pil1.final.read_bytes()
    pil2 = P.Pilot(pil1.dir, "P1", "r2", False, "S1", sdir)      # r2 forgot --second
    with pytest.raises(HTTPException) as e:
        opened(sdir, pil2)
    assert "r1" in e.value.detail and "will not overwrite" in e.value.detail
    with pytest.raises(SystemExit):
        P.check_ready(pil2, meta_of(sdir), have_of(sdir))
    with pytest.raises(HTTPException):
        page_save(sdir, pil2, [], 0)
    assert pil1.final.read_bytes() == before


def test_same_annotator_cannot_be_both_roles(tmp_path):
    sdir, pdir, pil1, vad = build(tmp_path)
    page_save(sdir, pil1, opened(sdir, pil1)["transcript"]["segments"], 0)
    pil1b = P.Pilot(pil1.dir, "P1", "r1", True, "S1", sdir)          # r1 again, as the "independent" second
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil1b, meta_of(sdir), have_of(sdir))
    assert "one annotator cannot do both" in str(e.value)


def test_second_by_a_different_name_but_same_person_as_final_is_refused(tmp_path):
    sdir, pdir, pil1, vad = build(tmp_path)
    page_save(sdir, pil1, opened(sdir, pil1)["transcript"]["segments"], 0)
    (pdir / "work_r1.json").unlink()                                   # r1's work file is gone, the export remains
    pil1b = P.Pilot(pil1.dir, "P1", "r1", True, "S1", sdir)
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil1b, meta_of(sdir), have_of(sdir))
    assert "different annotator" in str(e.value)


def test_unmarked_export_with_no_work_file_is_not_overwritten(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    pil.final.write_text(json.dumps({"segments": [], "legacy": True}))
    with pytest.raises(SystemExit):
        P.check_ready(pil, meta_of(sdir), have_of(sdir))


def test_workspace_id_differs_per_annotator_and_role(tmp_path):
    sdir, pdir, pil, _ = build(tmp_path)
    ids = {P.Pilot(pil.dir, "P1", a, s, "S1", sdir).workspace for a in ("r1", "r2") for s in (False, True)}
    assert len(ids) == 4


# ---------------- 4. startup and resume ----------------
def test_wrong_recording_is_refused(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, session_id="rec-OTHER")
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert "was made for recording 'rec-001'" in str(e.value)


def test_vad_that_names_no_recording_is_a_warning(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, recorded_for=None)
    st = opened(sdir, pil)
    assert any("does not say which recording" in w for w in st["pilot"]["warnings"])


def test_unaligned_recording_is_refused_even_with_one_device(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, aligned=False, devices=("spk1",), vad_segs=[seg("spk1", 1, 3)])
    (pdir / "vad.json").write_text(json.dumps({"session_id": "P1", "metadata": {"recorder_session": "rec-001", "speakers": [{"speaker_id": "spk1"}]},
                                               "segments": [seg("spk1", 1, 3)]}))
    (pdir / "draft.json").unlink()
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert "not aligned" in str(e.value)


def test_a_speaker_without_a_device_is_refused_even_when_work_exists(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    vad["segments"].append(seg("ghost", 1, 2))
    vad["metadata"]["speakers"].append({"speaker_id": "ghost"})
    (pdir / "vad.json").write_text(json.dumps(vad))
    with pytest.raises(HTTPException) as e:
        opened(sdir, pil)
    assert "ghost" in e.value.detail


def test_a_declared_speaker_without_aligned_audio_is_refused(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    (sdir / "aligned" / "spk2.wav").unlink()
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert "spk2" in str(e.value)


def test_draft_that_misses_a_speaker_is_refused(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    d = json.loads((pdir / "draft.json").read_text())
    d["segments"] = [g for g in d["segments"] if g["speaker_id"] != "spk2"]
    (pdir / "draft.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert "no turns for ['spk2']" in str(e.value)


def test_draft_made_from_another_vad_is_refused(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    vad["segments"][0]["end"] = 2.9                                # vad.json regenerated after the draft was made
    (pdir / "vad.json").write_text(json.dumps(vad))
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert "different vad.json" in str(e.value)


def test_draft_made_before_a_realignment_is_refused(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    (sdir / "aligned" / "alignment.json").write_text(json.dumps({"start_chirp_at_s": 0.6}))
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert "aligned again" in str(e.value)


def test_a_draft_without_provenance_is_a_warning_not_a_refusal(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, draft=None)
    (pdir / "draft.json").write_text(json.dumps(make_draft(vad, sdir, pdir, with_source=False)))
    P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert any("provenance cannot be verified" in w for w in opened(sdir, pil)["pilot"]["warnings"])


@pytest.mark.parametrize("what", ["vad", "alignment"])
def test_resume_refuses_when_the_files_changed_since_the_work_began(tmp_path, what):
    sdir, pdir, pil, vad = build(tmp_path, draft=None)           # no draft: only the work file ties the files together
    rev = page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    if what == "vad":
        vad["segments"][0]["end"] = 2.9
        (pdir / "vad.json").write_text(json.dumps(vad))
    else:
        (sdir / "aligned" / "alignment.json").write_text(json.dumps({"start_chirp_at_s": 0.9}))
    with pytest.raises(SystemExit):
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    with pytest.raises(HTTPException):
        opened(sdir, pil)
    with pytest.raises(HTTPException):
        page_save(sdir, pil, [], rev)                                 # and nothing is written over the old work


def test_resume_on_another_recording_is_refused(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    other = P.Pilot(pil.dir, "P1", "r1", False, "S2", sdir)
    with pytest.raises(HTTPException) as e:
        opened(sdir, other)
    assert "was started on recording 'S1'" in e.value.detail


def test_clean_resume_works(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    rev = page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert opened(sdir, pil)["transcript"]["rev"] == rev


def test_missing_audio_on_resume_never_drops_work(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    page_save(sdir, pil, segs, 0)
    before = pil.work.read_bytes()
    (sdir / "aligned" / "spk2.wav").unlink()
    with pytest.raises(SystemExit):
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    with pytest.raises(HTTPException):
        page_save(sdir, pil, [s for s in segs if s["device"] == "spk1"], 1)
    assert pil.work.read_bytes() == before


# ---------------- 2. (pilot) unreadable work file ----------------
def test_unreadable_work_file_is_not_a_fresh_start(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    rev = page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], rev)
    pil.work.write_text("{cut off")
    with pytest.raises(HTTPException) as e:
        opened(sdir, pil)
    assert e.value.status_code == 409
    with pytest.raises(SystemExit):
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    with pytest.raises(HTTPException):
        page_save(sdir, pil, [], 0)
    assert pil.work.read_text() == "{cut off"
    assert "Restored work_r1.json" in fsio.recover(pil.work, P.parse_work)
    assert opened(sdir, pil)["transcript"]["rev"] == 1


# ---------------- 6. (pilot) retries ----------------
def test_pilot_retry_after_the_work_file_failed_is_accepted(tmp_path, monkeypatch):
    sdir, pdir, pil, vad = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    real = P.write_atomic
    monkeypatch.setattr(P, "write_atomic", lambda path, *a, **k: (_ for _ in ()).throw(OSError("full")) if path == pil.work else real(path, *a, **k))
    with pytest.raises(OSError):
        page_save(sdir, pil, segs, 0)
    monkeypatch.setattr(P, "write_atomic", real)
    assert page_save(sdir, pil, segs, 0) == 1


def test_pilot_retry_of_a_save_whose_answer_was_lost(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    assert page_save(sdir, pil, segs, 0) == 1
    pil.final.unlink()
    assert page_save(sdir, pil, segs, 0) == 1 and pil.final.exists()
    segs[0]["text"] = "changed"
    with pytest.raises(HTTPException) as e:
        page_save(sdir, pil, segs, 0)                                # a different save with the old rev is a real conflict
    assert e.value.status_code == 409


def test_work_file_backups_are_kept(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    rev = 0
    for i in range(3):
        segs[0]["text"] = f"v{i}"
        rev = page_save(sdir, pil, segs, rev)
    assert json.loads((pdir / "work_r1.json.bak1").read_text())["segments"][0]["text"] == "v1"


# ---------------- optional: against the real HAI001 corpus package ----------------
CORPUS = Path(__file__).resolve().parents[2] / "HAI001-dataset"


@pytest.mark.skipif(not (CORPUS / "corpus" / "overlap.py").is_file(), reason="../HAI001-dataset is not next to this repo")
def test_with_the_real_corpus_package(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CORPUS))
    from corpus import overlap, validate
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=[seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk2", 3.1, 3.4)])
    P.save(pil, meta_of(sdir), {"rev": 0, "segments": opened(sdir, pil)["transcript"]["segments"]}, overlap, have_of(sdir))
    assert [g["overlap"] for g in exported(pil)["segments"]] == [False, False]
    assert not [i for i in P.qa(pil, validate, overlap) if i["code"].startswith("overlap")]
    if hasattr(overlap, "activity"):   # a corpus that reads the `speech` array: the export, as it is, agrees with the page
        final = exported(pil)
        assert not [i.code for i in validate.validate_session(final) if i.code.startswith(("overlap", "speech", "bad_speech"))]
        assert overlap.stats(overlap.activity(final))["overlap_ratio"] == 0


# ---------------- work, exports and drafts made before these checks existed ----------------
def legacy_workspace(tmp_path):
    """The shapes a pilot already in progress has on disk: random ids, no second / speech / fingerprints / digest in
    the work file, an export with no metadata.annotation, a draft with no `source`, a vad.json that declares a speaker
    nobody recorded."""
    sdir, pdir, pil, vad = build(tmp_path, draft=None, recorded_for=None)
    vad["metadata"]["speakers"].append({"speaker_id": "spk3"})        # declared, no speech, no device
    (pdir / "vad.json").write_text(json.dumps(vad))
    (pdir / "draft.json").write_text(json.dumps(make_draft(vad, sdir, pdir, with_source=False)))
    segs = [{"id": "a1b2c3", "device": "spk1", "start": 1, "end": 6, "text": "こんにちは", "flag": "", "reviewed": True},
            {"id": "d4e5f6", "device": "spk2", "start": 3.1, "end": 3.4, "text": "はい", "flag": "", "reviewed": False}]
    (pdir / "work_r1.json").write_text(json.dumps({"version": 1, "annotator": "r1", "rev": 4, "saved_at": "2026-12-10T10:00:00", "segments": segs}))
    pil.final.write_text(json.dumps({"session_id": "P1", "metadata": {}, "segments": [], "legacy": True}))
    return sdir, pdir, pil, segs


def test_legacy_pilot_files_still_open_and_save(tmp_path):
    sdir, pdir, pil, segs = legacy_workspace(tmp_path)
    P.check_ready(pil, meta_of(sdir), have_of(sdir))                 # warnings only
    st = opened(sdir, pil)
    assert st["transcript"]["rev"] == 4 and [g["id"] for g in st["transcript"]["segments"]] == ["a1b2c3", "d4e5f6"]
    warns = " ".join(st["pilot"]["warnings"])
    assert "provenance cannot be verified" in warns and "spk3" in warns
    segs[0]["text"] = "こんにちは。"
    assert page_save(sdir, pil, segs, 4) == 5
    ann = exported(pil)["metadata"]["annotation"]
    assert (ann["annotator"], ann["role"]) == ("r1", "primary")        # stamped on the first save
    doc = json.loads(pil.work.read_text())
    assert doc["second"] is False and doc["fingerprints"]["vad"] and doc["speech"]["spk1"] == [[1, 6]]   # whole turns, as exported before
    P.check_ready(pil, meta_of(sdir), have_of(sdir))                 # and it resumes as a new-format workspace
    assert (pdir / "work_r1.json.bak1").exists()                       # the legacy file was kept as a backup


def test_a_declared_speaker_who_speaks_without_a_device_is_still_an_error(tmp_path):
    sdir, pdir, pil, segs = legacy_workspace(tmp_path)
    vad = json.loads((pdir / "vad.json").read_text())
    vad["segments"].append(seg("spk3", 8, 9))
    (pdir / "vad.json").write_text(json.dumps(vad))
    with pytest.raises(SystemExit) as e:
        P.check_ready(pil, meta_of(sdir), have_of(sdir))
    assert "spk3" in str(e.value)


# ---------------- merge must not turn a pause into speech ----------------
def test_merging_two_turns_keeps_the_pause_between_them(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=[seg("spk1", 1, 3), seg("spk1", 5, 7), seg("spk2", 3.5, 4.5)])
    segs = opened(sdir, pil)["transcript"]["segments"]                  # two spk1 turns: the 2 s pause is longer than 1 s
    assert [(g["device"], g["start"], g["end"]) for g in segs if g["device"] == "spk1"] == [("spk1", 1, 3), ("spk1", 5, 7)]
    rev = page_save(sdir, pil, segs, 0)
    first, second = [g for g in segs if g["device"] == "spk1"]
    first["end"] = second["end"]                                         # the page's merge: first takes second's end
    segs = [g for g in segs if g is not second]
    page_save(sdir, pil, segs, rev)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [5, 7]]
    assert [g["overlap"] for g in exported(pil)["segments"]] == [False, False]   # spk2 in the pause: still no overlap


# ---------------- a retry of a save with newer content ----------------
def test_own_lost_save_then_edit_is_accepted_but_another_writer_conflicts(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    P.save(pil, meta_of(sdir), {"rev": 0, "writer": "win-A", "segments": segs}, FakeOverlap, have_of(sdir))   # answer lost
    segs[0]["text"] = "typed while it was in flight"
    assert P.save(pil, meta_of(sdir), {"rev": 0, "writer": "win-A", "segments": segs}, FakeOverlap, have_of(sdir)) == 2
    segs[0]["text"] = "another window's edit"
    with pytest.raises(HTTPException) as e:
        P.save(pil, meta_of(sdir), {"rev": 1, "writer": "win-B", "segments": segs}, FakeOverlap, have_of(sdir))
    assert e.value.status_code == 409
    with pytest.raises(HTTPException):
        P.save(pil, meta_of(sdir), {"rev": 1, "segments": segs}, FakeOverlap, have_of(sdir))          # no writer id: unknown


def test_legacy_timer_workspace_id_is_offered(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    pilot_info = opened(sdir, pil)["pilot"]
    assert pilot_info["legacy_workspace"] == P.hashlib.sha1(str(pil.sdir.resolve()).encode()).hexdigest()[:10]
    assert pilot_info["legacy_workspace"] != pilot_info["workspace"]


@pytest.mark.parametrize("bad", ['{"segments": 5}', '{"rev": "x", "segments": []}', '{"segments": [{"id": "a"}]}'])
def test_work_file_of_the_wrong_shape_is_recoverable(tmp_path, bad):
    sdir, pdir, pil, vad = build(tmp_path)
    rev = page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], rev)
    pil.work.write_text(bad)
    with pytest.raises(HTTPException) as e:
        opened(sdir, pil)
    assert e.value.status_code == 409
    assert "Restored work_r1.json" in fsio.recover(pil.work, P.parse_work)
    assert opened(sdir, pil)["transcript"]["rev"] == 1


def test_work_file_recovery_skips_a_backup_of_the_wrong_shape(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    rev = 0
    for t in ("a", "b", "c"):
        segs = opened(sdir, pil)["transcript"]["segments"]
        segs[0]["text"] = t
        rev = page_save(sdir, pil, segs, rev)
    pil.work.write_text("{cut")
    (pil.work.with_name(pil.work.name + ".bak1")).write_text('{"segments": 5}')
    fsio.recover(pil.work, P.parse_work)
    assert opened(sdir, pil)["transcript"]["segments"][0]["text"] == "a"       # bak2


def test_recover_cli_in_pilot_mode_uses_the_work_file_rules(tmp_path, monkeypatch, capsys):
    sdir, pdir, pil, vad = build(tmp_path)
    rev = page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], rev)
    pil.work.write_text('{"segments": 5}')
    monkeypatch.setattr("sys.argv", ["annotate", str(sdir), "--recover", "--pilot", str(tmp_path / "PILOT"), "--pilot-id", "P1", "--annotator", "r1"])
    annotate.main()
    assert "Restored work_r1.json" in capsys.readouterr().out


# ---------------- speech survives Undo of a saved deletion, and splits of splits ----------------
W = {"writer": "page1"}
PAUSED = [seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk2", 3.1, 3.4)]   # spk1: one turn 1-6 with a pause 3-3.5; spk2 inside it


def paused(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=PAUSED)
    segs = opened(sdir, pil)["transcript"]["segments"]
    t1 = next(g for g in segs if g["device"] == "spk1")
    return sdir, pil, segs, t1, page_save(sdir, pil, segs, 0, W)


def test_undo_of_a_saved_deletion_restores_the_pause(tmp_path):
    sdir, pil, segs, t1, rev = paused(tmp_path)
    rev = page_save(sdir, pil, [g for g in segs if g is not t1], rev, W)      # delete the turn; the 700 ms autosave runs
    assert "spk1" not in P.load_work(pil)["speech"] or P.load_work(pil)["speech"]["spk1"] == []
    rev = page_save(sdir, pil, segs, rev, W)                                   # Undo: the same turn, same id, comes back
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 6]]
    assert all(g["overlap"] is False for g in exported(pil)["segments"])       # spk2 is still inside the pause
    assert "removed" not in exported(pil) and P.load_work(pil)["removed"] == {}


def test_undo_two_saves_later_and_with_a_dragged_edge(tmp_path):
    sdir, pil, segs, t1, rev = paused(tmp_path)
    others = [g for g in segs if g is not t1]
    rev = page_save(sdir, pil, others, rev, W)
    others[0]["text"] = "typed meanwhile"
    rev = page_save(sdir, pil, others, rev, W)                                 # more saves while the turn is gone
    back = dict(t1, start=0.5, end=8.0)                                        # Undo, then the edges are dragged out
    rev = page_save(sdir, pil, others + [back], rev, W)
    assert P.load_work(pil)["speech"]["spk1"] == [[0.5, 3], [3.5, 8]]          # pause kept; the dragged ground is speech


def test_a_new_page_load_forgets_deleted_turns(tmp_path):
    sdir, pil, segs, t1, rev = paused(tmp_path)
    rev = page_save(sdir, pil, [g for g in segs if g is not t1], rev, W)
    assert t1["id"] in P.load_work(pil)["removed"]
    rev = page_save(sdir, pil, [g for g in segs if g is not t1], rev, {"writer": "page2"})   # a reload: its undo stack is empty
    assert P.load_work(pil)["removed"] == {}


def test_removed_is_bounded_and_ignores_damaged_entries(tmp_path):
    prev = [{"id": f"t{i}", "device": "d", "start": i, "end": i + 0.5} for i in range(P.MAX_REMOVED + 20)]
    r = P.update_removed(prev, {"d": []}, [], {"junk": "not an entry", "old": {"device": "d", "start": 0, "end": 1, "speech": []}}, keep=True)
    assert len(r) == P.MAX_REMOVED and "junk" not in r and f"t{len(prev) - 1}" in r
    assert P.reconcile_speech([], {}, [{"id": "x", "device": "d", "start": 0, "end": 1}], {}, {"x": "damaged"})["d"] == [[0, 1]]


def split_pieces(t1):
    left = dict(t1, end=3.2)
    mid = dict(t1, id="mid", start=3.2, end=3.3, **{"from": [t1["id"]]})
    right = dict(t1, id="right", start=3.3, end=6.0, **{"from": ["mid", t1["id"]]})   # cut from the half that is not saved yet
    return left, mid, right


def test_a_split_of_an_unsaved_split_keeps_the_pause(tmp_path):
    sdir, pil, segs, t1, rev = paused(tmp_path)
    left, mid, right = split_pieces(t1)
    page_save(sdir, pil, [g for g in segs if g is not t1] + [left, mid, right], rev, W)     # two splits, one autosave
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 6]]


def test_a_split_whose_middle_half_is_gone_still_leads_back(tmp_path):
    sdir, pil, segs, t1, rev = paused(tmp_path)
    left, mid, right = split_pieces(t1)
    page_save(sdir, pil, [g for g in segs if g is not t1] + [left, right], rev, W)           # the middle half was deleted/merged away
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 6]]


def test_the_server_follows_a_chain_through_turns_in_the_same_save(tmp_path):
    sdir, pil, segs, t1, rev = paused(tmp_path)
    left, mid, right = split_pieces(t1)
    mid["from"], right["from"] = t1["id"], "mid"                                             # one id each, as an older page sends
    page_save(sdir, pil, [g for g in segs if g is not t1] + [left, mid, right], rev, W)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 6]]


def test_two_splits_in_one_save_equal_two_saves(tmp_path):
    a = paused(tmp_path / "a")
    left, mid, right = split_pieces(a[3])
    page_save(a[0], a[1], [g for g in a[2] if g is not a[3]] + [left, mid, right], a[4], W)
    b = paused(tmp_path / "b")
    left, mid, right = split_pieces(b[3])
    r = page_save(b[0], b[1], [g for g in b[2] if g is not b[3]] + [left, dict(mid, end=6.0)], b[4], W)
    page_save(b[0], b[1], [g for g in b[2] if g is not b[3]] + [left, mid, dict(right, **{"from": [b[3]["id"]]})], r, W)
    assert P.load_work(a[1])["speech"] == P.load_work(b[1])["speech"]


def test_a_legacy_work_file_without_removed_still_saves(tmp_path):
    sdir, pil, segs, t1, rev = paused(tmp_path)
    doc = json.loads(pil.work.read_text())
    doc.pop("removed")
    pil.work.write_text(json.dumps(doc))
    assert page_save(sdir, pil, [g for g in segs if g is not t1], rev, W) == rev + 1


# ---------------- Undo of saved boundary edits ----------------
def edge_edit(tmp_path, **edit):
    """spk1's turn 1-6 (speech 1-3, 3.5-6) pulled in by `edit`, saved; returns what is needed to put it back."""
    sdir, pil, segs, t1, rev = paused(tmp_path)
    t1.update(edit)
    return sdir, pil, segs, t1, page_save(sdir, pil, segs, rev, W)


def test_undo_of_a_saved_shortening_restores_the_pause(tmp_path):
    sdir, pil, segs, t1, rev = edge_edit(tmp_path, end=2.0)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 2]]
    t1["end"] = 6.0                                                           # Undo: the same turn, edges as they were
    rev = page_save(sdir, pil, segs, rev, W)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 6]]
    assert all(g["overlap"] is False for g in exported(pil)["segments"])      # spk2 is still inside the pause
    assert P.load_work(pil)["removed"] == {}                                  # nothing left to remember


def test_undo_of_a_saved_start_move_and_of_two_edits(tmp_path):
    sdir, pil, segs, t1, rev = edge_edit(tmp_path, start=3.6)                  # the start dragged in past the pause
    assert P.load_work(pil)["speech"]["spk1"] == [[3.6, 6]]
    t1["end"] = 4.0                                                           # and then the end
    rev = page_save(sdir, pil, segs, rev, W)
    t1["end"] = 6.0                                                           # Undo twice, one save in between
    rev = page_save(sdir, pil, segs, rev, W)
    t1["start"] = 1.0
    rev = page_save(sdir, pil, segs, rev, W)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 6]]


def test_a_pulled_in_edge_stretched_past_what_it_had_gets_speech_beyond_it(tmp_path):
    sdir, pil, segs, t1, rev = edge_edit(tmp_path, end=2.0)
    t1["end"] = 8.0
    page_save(sdir, pil, segs, rev, W)
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 3], [3.5, 8]]           # old pauses kept; new ground is speech


def test_a_new_page_load_forgets_pulled_in_ground(tmp_path):
    sdir, pil, segs, t1, rev = edge_edit(tmp_path, end=2.0)
    rev = page_save(sdir, pil, segs, rev, {"writer": "page2"})                 # a reload: no undo stack to restore from
    assert P.load_work(pil)["removed"] == {}
    t1["end"] = 6.0
    page_save(sdir, pil, segs, rev, {"writer": "page2"})
    assert P.load_work(pil)["speech"]["spk1"] == [[1, 6]]                     # ground dragged over: speech, as before


def test_removed_entries_add_up_and_leave_when_the_turn_is_back():
    prev = [{"id": "a", "device": "d", "start": 0, "end": 10}]
    ps = {"d": [[0, 2], [4, 10]]}
    once = P.update_removed(prev, ps, [{"id": "a", "device": "d", "start": 0, "end": 6}], {}, keep=True)
    assert once == {"a": {"device": "d", "start": 0, "end": 10, "speech": [[0, 2], [4, 10]]}}
    ps2 = {"d": [[0, 2], [4, 6]]}
    twice = P.update_removed([{"id": "a", "device": "d", "start": 0, "end": 6}], ps2, [{"id": "a", "device": "d", "start": 0, "end": 3}], once, keep=True)
    assert twice["a"] == {"device": "d", "start": 0, "end": 10, "speech": [[0, 2], [4, 10]]}       # the first memory is not lost
    assert P.update_removed([{"id": "a", "device": "d", "start": 0, "end": 3}], ps2, [{"id": "a", "device": "d", "start": 0, "end": 10}], twice, keep=True) == {}


# ---------------- the whole class: any saved edit, Undo, saved again, gives the speech it had ----------------
THREE = [seg("spk1", 1, 3), seg("spk1", 3.5, 6), seg("spk1", 7.5, 9), seg("spk2", 3.1, 3.4)]   # spk1: turns 1-6 (pause 3-3.5) and 7.5-9


def e_end_in(segs, t1, t2):       t1["end"] = 2.0
def e_start_in(segs, t1, t2):     t1["start"] = 3.6
def e_start_later(segs, t1, t2):  t1["start"] = 1.5
def e_both_in(segs, t1, t2):      t1["start"], t1["end"] = 2.0, 5.0
def e_end_out(segs, t1, t2):      t1["end"] = 7.0
def e_start_out(segs, t1, t2):    t1["start"] = 0.2
def e_t2_start_over_t1(segs, t1, t2):  t2["start"] = 4.0
def e_delete_t1(segs, t1, t2):    segs.remove(t1)
def e_delete_t2(segs, t1, t2):    segs.remove(t2)
def e_add(segs, t1, t2):          segs.append({"id": "added", "device": "spk1", "start": 20, "end": 21, "text": "", "flag": "", "reviewed": False})


def e_split_in_pause(segs, t1, t2):
    segs.append(dict(t1, id="r1", start=3.2, end=6.0, **{"from": [t1["id"]]}))
    t1["end"] = 3.2


def e_split_in_speech(segs, t1, t2):
    segs.append(dict(t1, id="r2", start=2.0, end=6.0, **{"from": [t1["id"]]}))
    t1["end"] = 2.0


def e_merge(segs, t1, t2):
    t1["end"] = t2["end"]
    segs.remove(t2)


SEQUENCES = [[e_end_in], [e_start_in], [e_both_in], [e_end_out], [e_start_out], [e_t2_start_over_t1], [e_delete_t1], [e_delete_t2],
             [e_add], [e_split_in_pause], [e_split_in_speech], [e_merge],
             [e_end_in, e_start_later], [e_start_in, e_end_out], [e_split_in_pause, e_end_in], [e_end_in, e_end_out], [e_merge, e_delete_t1],
             [e_delete_t1, e_add], [e_split_in_speech, e_split_in_pause]]


@pytest.mark.parametrize("edits", SEQUENCES, ids=lambda es: "+".join(e.__name__[2:] for e in es))
def test_undoing_saved_edits_one_by_one_restores_the_speech_each_time(tmp_path, edits):
    """The page's Undo puts back the segments as they were before the edit, whatever the autosave wrote in between: the
    speech must be what it was before that edit, step by step (the page's undo stack is a stack of such snapshots)."""
    sdir, pdir, pil, vad = build(tmp_path, vad_segs=THREE)
    segs = opened(sdir, pil)["transcript"]["segments"]
    rev = page_save(sdir, pil, segs, 0, W)
    history = [(copy.deepcopy(segs), copy.deepcopy(P.load_work(pil)["speech"]))]          # before the first edit
    ids = [g["id"] for g in sorted(segs, key=lambda g: g["start"]) if g["device"] == "spk1"]   # the two turns, by id
    for edit in edits:
        t1, t2 = (next((g for g in segs if g["id"] == i), None) for i in ids)
        if (t1 is None and edit is not e_add) or (t2 is None and edit in (e_delete_t2, e_merge, e_t2_start_over_t1)):
            raise AssertionError(f"the sequence is wrong: {edit.__name__} has no turn to work on")
        edit(segs, t1, t2)
        rev = page_save(sdir, pil, segs, rev, W)
        history.append((copy.deepcopy(segs), copy.deepcopy(P.load_work(pil)["speech"])))
    for k in range(len(edits), 0, -1):                                                     # Undo, newest first, saving after each
        segs = copy.deepcopy(history[k - 1][0])
        rev = page_save(sdir, pil, segs, rev, W)
        assert P.load_work(pil)["speech"] == history[k - 1][1], f"after undoing edit {k}"
    assert exported(pil)["speech"] and all(g["overlap"] is False for g in exported(pil)["segments"] if g["speaker_id"] == "spk2")


# ---------------- the time log ----------------
def block(pil, task="qa", key="", note=""):
    return P.log_time(pil, {"task": task, "minutes": 2, "key": key, "note": note})


def log_rows(pil):
    with open(pil.dir / "timelog.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def test_time_log_rows_carry_the_role_pilot_report_reads(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    block(pil)
    block(P.Pilot(pil.dir, "P1", "r2", True, "S1", sdir))
    assert (pil.dir / "timelog.csv").read_text().splitlines()[0] == "annotator,session_id,task,minutes,note,role"
    assert [(r["annotator"], r["role"]) for r in log_rows(pil)] == [("r1", "primary"), ("r2", "independent")]


def test_a_time_log_without_roles_is_upgraded_once_and_never_guesses(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)          # work_r1.json records r1 as primary
    (pdir / "work_r2.json").write_text(json.dumps({"second": True}))
    (pdir / "work_r3.json").write_text("{cut off")
    old = ("annotator,session_id,task,minutes,note\n"
           "# a comment, kept\n"
           'r1,P1,transcription,40,"two, speakers"\n'
           "r2,P1,transcription,70,\n"
           "r3,P1,qa,3,\n"
           "r9,P9,qa,1,\n"
           "../..,P1,qa,1,\n"
           "r1,P1,qa,5")                                                           # hand-edited: no final newline
    log = pil.dir / "timelog.csv"
    log.write_text(old)
    log.chmod(0o664)
    block(pil, key="k1")
    block(pil, key="k1")                                                           # a retry is still not logged twice
    block(pil, key="k2")
    assert [(r["annotator"], r["minutes"], r["role"]) for r in log_rows(pil)] == [
        ("r1", "40", "primary"), ("r2", "70", ""), ("r3", "3", ""), ("r9", "1", ""), ("../..", "1", ""),
        ("r1", "5", "primary"), ("r1", "2", "primary"), ("r1", "2", "primary")]
    block(P.Pilot(pil.dir, "P1", "r2", True, "S1", sdir))                         # r2's rows only when r2 logs: nobody else opens their work file
    assert [r["role"] for r in log_rows(pil) if r["annotator"] == "r2"] == ["independent"] * 2
    assert log_rows(pil)[0]["note"] == "two, speakers" and "# a comment, kept\n" in log.read_text()
    assert (pil.dir / "timelog.csv.bak1").read_text() == old
    assert log.stat().st_mode & 0o777 == 0o664 and (pil.dir / "timelog.csv.bak1").stat().st_mode & 0o777 == 0o664


def test_time_log_rows_follow_the_columns_of_the_file(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    log = pil.dir / "timelog.csv"
    log.write_text("role,annotator,session_id,task,minutes,note\n")
    block(pil, note="here")
    assert log.read_text().splitlines()[1] == "primary,r1,P1,qa,2,here"
    log.write_text("who,what\n")
    with pytest.raises(HTTPException) as e:
        block(pil)
    assert e.value.status_code == 500 and log.read_text() == "who,what\n"            # not our log: left alone


@pytest.mark.skipif(not (CORPUS / "corpus" / "pilot.py").is_file(), reason="../HAI001-dataset is not next to this repo")
def test_the_real_pilot_report_reads_the_time_log(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CORPUS))
    from corpus import pilot as report
    sdir, pdir, pil, vad = build(tmp_path)
    block(pil)
    block(P.Pilot(pil.dir, "P1", "r2", True, "S1", sdir))
    assert [r["role"] for r in report.read_timelog(str(pil.dir / "timelog.csv"))] == ["primary", "independent"]
    for bad in (b"\xef\xbb\xbfannotator,session_id,task,minutes,note,role\n", b"annotator, session_id, task, minutes, note\n"):
        upgrade(pil, bad)
        assert [r["role"] for r in report.read_timelog(str(pil.dir / "timelog.csv"))] == ["primary"]


def upgrade(pil, old):
    """Write `old` (str or bytes) as the log, log one block, return the rows."""
    (pil.dir / "timelog.csv").write_bytes(old if isinstance(old, bytes) else old.encode())
    block(pil)
    return log_rows(pil)


OLD = "annotator,session_id,task,minutes,note\n"


def test_a_final_comment_without_a_newline_does_not_swallow_the_block(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    assert [r["role"] for r in upgrade(pil, OLD + "# checked by hand")] == ["primary"]
    assert [r["role"] for r in upgrade(pil, OLD.replace("note", "note,role") + "# checked by hand")] == ["primary"]


def test_a_stray_quote_in_a_note_does_not_hide_the_rows_after_it(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    (pdir / "work_r1.json").write_text(json.dumps({"second": False}))
    (pdir / "work_r2.json").write_text(json.dumps({"second": True}))
    rows = upgrade(pil, OLD + 'r1,P1,qa,5,check 5" gap\nr2,P1,qa,6,\nr2,P1,qa,7,another " here\nr1,P1,qa,8,"two\nlines"\n')
    assert [(r["annotator"], r["minutes"], r["role"]) for r in rows[:4]] == [
        ("r1", "5", "primary"), ("r2", "6", ""), ("r2", "7", ""), ("r1", "8", "primary")]
    assert rows[0]["note"] == 'check 5" gap' and rows[3]["note"] == "two\nlines"


def test_a_log_with_extra_columns_or_a_header_from_excel_is_made_readable(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    rows = upgrade(pil, OLD.replace("note", "note,checked_by") + "r9,P1,qa,5,n,boss\n")
    assert [(r["checked_by"], r["role"]) for r in rows] == [("boss", ""), ("", "primary")]
    for old in (b"\xef\xbb\xbf" + OLD.replace("note", "note,role").encode() + b"r1,P1,qa,5,,primary\r\n",
                b"annotator, session_id, task, minutes, note, role\nr1, P1, qa, 5, , primary\n"):
        assert [(r["annotator"], r["session_id"], r["role"]) for r in upgrade(pil, old)] == [("r1", "P1", "primary")] * 2


def test_the_upgrade_keeps_the_same_file_and_a_failed_one_keeps_the_old_log(tmp_path, monkeypatch):
    sdir, pdir, pil, vad = build(tmp_path)
    log = pil.dir / "timelog.csv"
    log.write_text(OLD + "r1,P1,qa,5,\n")
    before, inode, real = log.read_bytes(), log.stat().st_ino, os.fsync
    monkeypatch.setattr(P.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("full")) if os.fstat(fd).st_ino == inode else real(fd))
    with pytest.raises(HTTPException) as e:
        block(pil, key="k")
    assert "full" in e.value.detail and log.read_bytes() == before
    monkeypatch.setattr(P.os, "fsync", real)
    block(pil, key="k")                                                            # the page's retry is not taken for a duplicate
    assert log.stat().st_ino == inode and len(log_rows(pil)) == 2                  # in place: owner and group cannot change


@pytest.mark.skipif(P.fcntl is None, reason="no file locks here")
def test_a_block_from_another_server_is_not_lost_in_the_upgrade(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    log = pil.dir / "timelog.csv"
    log.write_text(OLD)
    with open(log, "a") as other:                                                  # another server is in the middle of logging
        P.fcntl.flock(other, P.fcntl.LOCK_EX)
        t = threading.Thread(target=block, args=(pil,))
        t.start()
        t.join(0.3)
        assert t.is_alive()
        other.write("r2,P1,qa,9,\n")
    t.join(5)
    assert [r["annotator"] for r in log_rows(pil)] == ["r2", "r1"]


def test_no_other_annotators_work_file_is_opened(tmp_path, monkeypatch):
    sdir, pdir, pil, vad = build(tmp_path)
    for who in ("r1", "r2"):
        (pdir / f"work_{who}.json").write_text(json.dumps({"second": False}))
    read, real = [], P.fsio.read_doc
    monkeypatch.setattr(P.fsio, "read_doc", lambda path, *a: read.append(path.name) or real(path, *a))
    upgrade(pil, OLD + "r2,P1,qa,6,\nr1,P1,qa,5,\n")
    assert "work_r1.json" in read and "work_r2.json" not in read


def test_an_unclosed_quote_is_refused_and_the_log_left_alone(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    for head in (OLD, OLD.replace("note", "note,role")):
        bad = head + 'r1,P1,qa,5,"check\nr2,P1,qa,6,\n'
        with pytest.raises(HTTPException) as e:
            upgrade(pil, bad)
        assert "never closed" in e.value.detail and (pil.dir / "timelog.csv").read_text() == bad


def test_own_short_or_empty_role_rows_are_filled_in_an_upgraded_log(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    (pdir / "work_r1.json").write_text(json.dumps({"second": False}))
    rows = upgrade(pil, OLD.replace("note", "note,role") + "r1,P1,qa,5,n\nr1,P1,qa,6,n,\nr1,P1,qa,7\nr2,P1,qa,8,n\n")
    assert [(r["minutes"], r["role"]) for r in rows] == [("5", "primary"), ("6", "primary"), ("7", "primary"), ("8", ""), ("2", "primary")]


def test_a_failed_append_or_key_leaves_nothing_behind(tmp_path, monkeypatch):
    sdir, pdir, pil, vad = build(tmp_path)
    block(pil, key="k1")
    log, keys, real = pil.dir / "timelog.csv", pil.dir / ".timelog_keys", os.write
    for broken in (log, keys):
        before, inode = (log.read_bytes(), keys.read_bytes()), broken.stat().st_ino

        def half(fd, data):                                                        # part of it is written, then the disk is full
            if os.fstat(fd).st_ino != inode:
                return real(fd, data)
            if len(data) < 3:
                raise OSError("full")
            return real(fd, data[:len(data) - 2])
        monkeypatch.setattr(P.os, "write", half)
        with pytest.raises(HTTPException):
            block(pil, key="k2")
        monkeypatch.setattr(P.os, "write", real)
        assert (log.read_bytes(), keys.read_bytes()) == before
    block(pil, key="k2")
    assert len(log_rows(pil)) == 2


@pytest.mark.parametrize("left", [0, 30, None], ids=["emptied", "half written", "not started"])
def test_an_interrupted_upgrade_is_finished_at_the_next_block(tmp_path, monkeypatch, left):
    sdir, pdir, pil, vad = build(tmp_path)
    log = pil.dir / "timelog.csv"
    log.write_text(OLD + "r9,P1,qa,5,\n")

    def crash(fd, data):
        if left is not None:
            os.ftruncate(fd, 0)
            os.write(fd, data[:left])
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(P, "_overwrite", crash)
        with pytest.raises(KeyboardInterrupt):
            block(pil, key="k")
    block(pil, key="k")
    assert [(r["annotator"], r["minutes"], r["role"]) for r in log_rows(pil)] == [("r9", "5", ""), ("r1", "2", "primary")]
    assert not (pil.dir / ".timelog_upgrade").exists()


@pytest.mark.skipif(P.fcntl is None, reason="no file locks here")
def test_the_same_block_sent_to_two_servers_is_logged_once(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    row = dict(zip(P.TIMELOG_HEADER, ("r1", "P1", "qa", "2", "", "primary")))
    got = []
    threads = [threading.Thread(target=lambda: got.append(P._log_block(pil, row, "k"))) for _ in range(8)]   # without the in-process lock
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(got) == [False] * 7 + [True] and len(log_rows(pil)) == 1


def test_a_page_from_before_the_asr_marks_does_not_erase_them(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    turns = opened(sdir, pil)["transcript"]["segments"]
    old = [{**t, "asr": False} for t in turns]                                      # what such a page sends for every turn
    old[0]["text"] = "corrected"
    page_save(sdir, pil, old, 0, {"marks": None})
    assert [bool(g.get("asr")) for g in P.load_work(pil)["segments"]] == [False, True, True]


# ---------------- progress: what counts as started and as transcribed ----------------
def listed(pil, sdir):
    app = FastAPI()
    app.include_router(annotate.make_router(lambda: sdir.parent, pil, FakeOverlap))
    return TestClient(app).get("/api/annotate/sessions").json()[0]


def test_the_session_list_shows_the_pilot_work_and_not_unchecked_asr_text(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    row = listed(pil, sdir)
    assert (row["segments"], row["done"], row["unreadable"]) == (0, 0, False)            # not started
    turns = opened(sdir, pil)["transcript"]["segments"]
    assert all(t["asr"] for t in turns)                                                  # drafted, nobody has checked it
    page_save(sdir, pil, turns, 0)
    row = listed(pil, sdir)
    assert (row["segments"], row["done"]) == (3, 0)
    turns = opened(sdir, pil)["transcript"]["segments"]
    assert all(t["asr"] for t in turns)                                                  # the mark survives a reload
    turns[0]["asr"] = False
    page_save(sdir, pil, turns, 1)
    assert listed(pil, sdir)["done"] == 1
    assert not any("asr" in g for g in exported(pil)["segments"])
    pil.work.write_text("{cut off")
    assert listed(pil, sdir)["unreadable"] is True                                       # never "not started"


def test_empty_draft_turns_and_older_work_files_carry_no_asr_mark(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    d = json.loads((pdir / "draft.json").read_text())
    d["segments"][0]["text"] = ""
    (pdir / "draft.json").write_text(json.dumps(d))
    assert sum("asr" in t for t in opened(sdir, pil)["transcript"]["segments"]) == 2
    old = P.parse_work({"rev": 1, "segments": [{"id": "a", "device": "spk1", "start": 1, "end": 2, "text": "はい"}]})
    assert "asr" not in old["segments"][0]


# ---------------- what a save may contain, and whose turn it is ----------------
@pytest.mark.parametrize("bad", [{"end": float("inf")}, {"start": float("nan")}, {"device": ["spk1"]}, {"device": "nobody"}, {"end": 10 ** 400}])
def test_a_turn_no_page_could_show_again_is_refused(tmp_path, bad):
    sdir, pdir, pil, _ = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    with pytest.raises(HTTPException) as e:
        page_save(sdir, pil, [{**segs[0], **bad}, *segs[1:]], 0)
    assert e.value.status_code == 400 and not pil.work.exists() and not pil.final.exists()


def test_another_window_and_an_unreadable_file_are_told_apart(tmp_path):
    sdir, pdir, pil, _ = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    rev = page_save(sdir, pil, segs, 0, {"writer": "w1"})
    with pytest.raises(HTTPException) as e:
        page_save(sdir, pil, [{**g, "text": "from the other window"} for g in segs], 0, {"writer": "w2"})
    assert e.value.detail["reason"] == "changed"
    pil.work.write_text("{")
    with pytest.raises(HTTPException) as e:
        page_save(sdir, pil, segs, rev, {"writer": "w1"})
    assert e.value.status_code == 409 and "cannot be read" in e.value.detail


def test_the_page_that_was_open_goes_on_after_the_work_file_was_recovered(tmp_path):
    sdir, pdir, pil, _ = build(tmp_path)
    segs, rev = opened(sdir, pil)["transcript"]["segments"], 0
    for n in range(4):
        rev = page_save(sdir, pil, [{**g, "text": f"v{n}"} for g in segs], rev, {"writer": "w1"})
    pil.work.write_text("{ cut off")
    fsio.recover(pil.work, P.parse_work)
    assert P.reexport(pil, meta_of(sdir), FakeOverlap) and {g["text"] for g in exported(pil)["segments"]} == {"v2"}      # the export follows
    new = page_save(sdir, pil, [{**g, "text": "v3 and more"} for g in segs], rev, {"writer": "w1"})
    assert new > rev and {g["text"] for g in exported(pil)["segments"]} == {"v3 and more"}


def test_the_checks_never_show_somebody_elses_export(tmp_path):
    sdir, pdir, pil, _ = build(tmp_path)
    page_save(sdir, pil, opened(sdir, pil)["transcript"]["segments"], 0)
    corpus = SimpleNamespace(validate_session=lambda doc: [])
    assert P.qa(pil, corpus) == []
    other = P.Pilot(pil.dir, "P1", "r7", False, "S1", sdir)
    with pytest.raises(HTTPException, match="Nothing of yours"):
        P.qa(other, corpus)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_a_draft_can_be_read_by_everyone_on_the_pilot(tmp_path):
    from tools.asr_draft import publish_new
    publish_new(tmp_path / "draft.json", "{}")
    (tmp_path / "plain").write_text("")
    assert (tmp_path / "draft.json").stat().st_mode == (tmp_path / "plain").stat().st_mode
