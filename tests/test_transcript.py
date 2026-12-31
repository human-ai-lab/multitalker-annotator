"""Default mode: transcript.json saves, preservation of work, backups, retries, default emotion."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi import HTTPException

from tests.conftest import make_session
from tools import annotate, fsio


def seg(dev, a, b, text="", id=None, **kw):
    return {"id": id or f"{dev}-{a}", "device": dev, "start": a, "end": b, "text": text, "emotion": "neutral", **kw}


def meta_of(sdir):
    return json.loads((sdir / "session.json").read_text())


def save(sdir, segs, rev):
    return annotate.save_transcript(sdir, meta_of(sdir), {"rev": rev, "segments": segs})


def stored(sdir):
    return json.loads((sdir / "aligned" / "transcript.json").read_text())


# ---------------- 1. a missing track must not cost annotations ----------------
def test_missing_track_keeps_its_segments(session):
    rev = save(session, [seg("spk1", 1, 2, "one"), seg("spk2", 3, 4, "two")], 0)
    (session / "aligned" / "spk2.wav").unlink()          # spk2's audio is gone; the page can show only spk1
    rev = save(session, [seg("spk1", 1, 2, "one edited")], rev)
    t = stored(session)
    assert [(g["device"], g["text"]) for g in t["segments"]] == [("spk1", "one edited"), ("spk2", "two")]
    assert "two" in (session / "aligned" / "transcript.tsv").read_text()


def test_save_that_still_sends_the_missing_device_is_accepted(session):
    rev = save(session, [seg("spk1", 1, 2, "one"), seg("spk2", 3, 4, "two")], 0)
    (session / "aligned" / "spk2.wav").unlink()
    save(session, [seg("spk1", 1, 2, "one"), seg("spk2", 3, 4, "two, edited before the file vanished")], rev)   # was a 400
    assert [g["text"] for g in stored(session)["segments"]][-1].startswith("two, edited")


def test_sent_segments_replace_stored_ones_of_a_device_with_audio(session):
    rev = save(session, [seg("spk1", 1, 2, "a"), seg("spk1", 5, 6, "b")], 0)
    save(session, [seg("spk1", 1, 2, "a")], rev)          # the user deleted one: that is theirs to do
    assert [g["text"] for g in stored(session)["segments"]] == ["a"]


def test_info_says_which_segments_are_hidden(session):
    rev = save(session, [seg("spk1", 1, 2, "one"), seg("spk2", 3, 4, "two"), seg("spk2", 5, 6, "three")], 0)
    (session / "aligned" / "spk2.wav").unlink()
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI(); app.include_router(annotate.make_router(lambda: session.parent))
    body = TestClient(app).get("/api/annotate/s/S1").json()
    assert body["hidden"] == {"spk2": 2}
    assert len(body["transcript"]["segments"]) == 3       # the server still has all of them


def test_a_device_that_is_not_in_the_session_is_rejected(session):
    with pytest.raises(HTTPException) as e:
        save(session, [seg("ghost", 1, 2, "x")], 0)
    assert e.value.status_code == 400


# ---------------- 2. new vs unreadable, backups, recovery ----------------
def test_no_file_is_a_new_transcript(session):
    assert annotate.load_transcript(session / "aligned") == {"rev": 0, "digest": "", "writer": "", "segments": []}


@pytest.mark.parametrize("junk", ["{not json", "[]", '{"rev": "x", "segments": []}', '{"segments": 5}', '{"segments": [1]}', "\x00\x01"])
def test_an_unreadable_transcript_is_not_a_new_one(session, junk):
    f = session / "aligned" / "transcript.json"
    f.write_text(junk)
    with pytest.raises(fsio.Unreadable) as e:
        annotate.load_transcript(session / "aligned")
    assert str(f) in str(e.value) and "--recover" in str(e.value)
    with pytest.raises(HTTPException) as h:
        save(session, [seg("spk1", 1, 2, "x")], 0)         # rev 0 matches a "new" transcript: must still refuse
    assert h.value.status_code == 409
    assert f.read_text() == junk                           # untouched


def test_session_list_flags_an_unreadable_transcript(session):
    (session / "aligned" / "transcript.json").write_text("{oops")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI(); app.include_router(annotate.make_router(lambda: session.parent))
    row = TestClient(app).get("/api/annotate/sessions").json()[0]
    assert row["unreadable"] is True
    assert TestClient(app).get("/api/annotate/s/S1").status_code == 409


def test_backups_and_recover(session):
    rev = 0
    for text in ("v1", "v2", "v3", "v4", "v5"):
        rev = save(session, [seg("spk1", 1, 2, text)], rev)
    base = session / "aligned"
    assert sorted(p.name for p in base.glob("transcript.json.bak*")) == ["transcript.json.bak1", "transcript.json.bak2", "transcript.json.bak3"]
    assert json.loads((base / "transcript.json.bak1").read_text())["segments"][0]["text"] == "v4"   # newest backup = previous save
    (base / "transcript.json").write_text("{cut off")
    msg = fsio.recover(base / "transcript.json")
    assert "bak1" in msg and list(base.glob("transcript.json.corrupt-*"))     # the bad file is kept, not deleted
    assert annotate.load_transcript(base)["segments"][0]["text"] == "v4"
    save(session, [seg("spk1", 1, 2, "v6")], annotate.load_transcript(base)["rev"])  # and work continues


def test_recover_without_a_good_backup_changes_nothing(session):
    f = session / "aligned" / "transcript.json"
    f.write_text("{cut")
    with pytest.raises(SystemExit):
        fsio.recover(f)
    assert f.read_text() == "{cut"


def test_a_corrupt_backup_is_skipped(session):
    base = session / "aligned"
    rev = save(session, [seg("spk1", 1, 2, "v1")], 0)
    rev = save(session, [seg("spk1", 1, 2, "v2")], rev)
    rev = save(session, [seg("spk1", 1, 2, "v3")], rev)
    (base / "transcript.json").write_text("{cut")
    (base / "transcript.json.bak1").write_text("{also cut")
    fsio.recover(base / "transcript.json")
    assert annotate.load_transcript(base)["segments"][0]["text"] == "v1"      # bak2


def test_a_backup_is_not_made_of_an_unreadable_file(session):
    base = session / "aligned"
    rev = save(session, [seg("spk1", 1, 2, "good")], 0)
    rev = save(session, [seg("spk1", 1, 2, "better")], rev)
    # an unreadable transcript.json is never overwritten, so it cannot push the good backups out
    (base / "transcript.json").write_text("{cut")
    for _ in range(5):
        with pytest.raises(HTTPException):
            save(session, [seg("spk1", 1, 2, "x")], rev)
    assert json.loads((base / "transcript.json.bak1").read_text())["segments"][0]["text"] == "good"


def test_recover_cli_restores_the_transcript(session, monkeypatch, capsys):
    rev = save(session, [seg("spk1", 1, 2, "v1")], 0)
    save(session, [seg("spk1", 1, 2, "v2")], rev)
    (session / "aligned" / "transcript.json").write_text("{cut")
    monkeypatch.setattr("sys.argv", ["annotate", str(session), "--recover"])
    annotate.main()
    assert "Restored transcript.json from transcript.json.bak1" in capsys.readouterr().out
    assert annotate.load_transcript(session / "aligned")["segments"][0]["text"] == "v1"


# ---------------- 6. retries ----------------
def test_retry_after_the_table_failed_is_accepted(session, monkeypatch):
    real = annotate._rewrite_table
    monkeypatch.setattr(annotate, "_rewrite_table", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        save(session, [seg("spk1", 1, 2, "x")], 0)
    assert not (session / "aligned" / "transcript.json").exists()      # nothing was committed
    monkeypatch.setattr(annotate, "_rewrite_table", real)
    assert save(session, [seg("spk1", 1, 2, "x")], 0) == 1             # the page retries with the same rev: no 409
    assert "x" in (session / "aligned" / "transcript.tsv").read_text()


def test_retry_after_the_json_failed_is_accepted(session, monkeypatch):
    real = fsio.write_atomic
    def flaky(path, text, *a, **k):
        if path.name == "transcript.json":
            raise OSError("disk full")
        return real(path, text, *a, **k)
    monkeypatch.setattr(fsio, "write_atomic", flaky)
    with pytest.raises(OSError):
        save(session, [seg("spk1", 1, 2, "x")], 0)
    monkeypatch.setattr(fsio, "write_atomic", real)
    assert save(session, [seg("spk1", 1, 2, "x")], 0) == 1
    assert stored(session)["segments"][0]["text"] == "x"


def test_retry_of_a_save_whose_answer_was_lost_does_not_conflict_with_itself(session):
    segs = [seg("spk1", 1, 2, "x")]
    assert save(session, segs, 0) == 1
    (session / "aligned" / "transcript.tsv").unlink()
    assert save(session, segs, 0) == 1                    # same rev, same content: this very save again
    assert (session / "aligned" / "transcript.tsv").exists()   # and the table is whole again
    assert stored(session)["rev"] == 1


def test_a_different_save_with_a_stale_rev_still_conflicts(session):
    save(session, [seg("spk1", 1, 2, "x")], 0)
    with pytest.raises(HTTPException) as e:
        save(session, [seg("spk1", 1, 2, "changed elsewhere")], 0)
    assert e.value.status_code == 409


# ---------------- 7. default emotion by total duration ----------------
def test_emotion_two_by_two_beats_one_by_three():
    ranges = [[0, 2, "happy"], [2, 5, "sad"], [5, 7, "happy"]]
    assert annotate._emotion_for(ranges, 0, 7) == "happy"            # 4 s against 3 s
    assert annotate._emotion_for([[0, 2, "happy"], [2, 5, "sad"]], 0, 5) == "sad"


def test_emotion_tie_goes_to_the_first_tapped_then_the_lower_id():
    assert annotate._emotion_for([[0, 2, "sad"], [2, 4, "happy"]], 0, 4) == "sad"
    assert annotate._emotion_for([[0, 2, "happy"], [2, 4, "sad"]], 0, 4) == "happy"
    assert annotate._emotion_for([[0, 2, "b"], [0, 2, "a"]], 0, 2) == "a"


def test_emotion_none_tapped_is_neutral_and_only_the_segment_counts():
    assert annotate._emotion_for([], 0, 3) == "neutral"
    assert annotate._emotion_for([[10, 20, "sad"]], 0, 3) == "neutral"
    assert annotate._emotion_for([[0, 100, "happy"], [3, 4, "sad"]], 3, 4) == "happy"


def test_new_segment_gets_the_total_duration_emotion(session):
    (session / "aligned" / "emotions.tsv").write_text(
        "device\tstart_s\tend_s\temotion\nspk1\t0\t2\thappy\nspk1\t2\t5\tsad\nspk1\t5\t7\thappy\n")
    s = seg("spk1", 0, 7, "x"); s["emotion"] = ""
    save(session, [s], 0)
    assert stored(session)["segments"][0]["emotion"] == "happy"


def test_own_lost_save_then_edit_is_accepted_but_another_window_conflicts(session):
    meta = meta_of(session)
    annotate.save_transcript(session, meta, {"rev": 0, "writer": "win-A", "segments": [seg("spk1", 1, 2, "typed")]})   # answer lost
    again = {"rev": 0, "writer": "win-A", "segments": [seg("spk1", 1, 2, "typed, then more")]}
    assert annotate.save_transcript(session, meta, again) == 2
    with pytest.raises(HTTPException) as e:
        annotate.save_transcript(session, meta, {"rev": 1, "writer": "win-B", "segments": [seg("spk1", 1, 2, "other window")]})
    assert e.value.status_code == 409
    assert stored(session)["segments"][0]["text"] == "typed, then more"


def test_repeated_failed_writes_do_not_push_good_backups_out(session, monkeypatch):
    rev = 0
    for t in ("v1", "v2", "v3", "v4"):
        rev = save(session, [seg("spk1", 1, 2, t)], rev)
    import os
    real = os.replace
    def boom(src, dst, *a):
        if str(dst).endswith("transcript.json"):
            raise OSError("disk full")
        return real(src, dst, *a)
    monkeypatch.setattr(os, "replace", boom)
    snap = lambda: {p.name: p.read_text() for p in (session / "aligned").glob("transcript.json.bak*")}
    with pytest.raises(OSError):
        save(session, [seg("spk1", 1, 2, "never")], rev)
    after_first = snap()                       # the current version is now also .bak1: one step, never more
    for _ in range(6):
        with pytest.raises(OSError):
            save(session, [seg("spk1", 1, 2, "never")], rev)
    assert snap() == after_first
    monkeypatch.setattr(os, "replace", real)
    assert stored(session)["segments"][0]["text"] == "v4"          # and the real file was never touched


# ---------------- recovery judges a file by the rule that opens it ----------------
@pytest.mark.parametrize("bad", ['{"segments": 5}', '{"rev": "x", "segments": []}', '{"segments": [1, 2]}', "[]"])
def test_recover_restores_a_file_of_the_wrong_shape(session, bad):
    """Valid JSON that load_transcript refuses must be recoverable, not reported as 'nothing to recover'."""
    base = session / "aligned"
    rev = save(session, [seg("spk1", 1, 2, "v1")], 0)
    save(session, [seg("spk1", 1, 2, "v2")], rev)
    (base / "transcript.json").write_text(bad)
    with pytest.raises(fsio.Unreadable):
        annotate.load_transcript(base)
    msg = fsio.recover(base / "transcript.json", annotate.parse_transcript)
    assert "Restored" in msg and "nothing to recover" not in msg
    assert annotate.load_transcript(base)["segments"][0]["text"] == "v1"


def test_recover_skips_a_backup_of_the_wrong_shape(session):
    base = session / "aligned"
    rev = save(session, [seg("spk1", 1, 2, "v1")], 0)
    rev = save(session, [seg("spk1", 1, 2, "v2")], rev)
    rev = save(session, [seg("spk1", 1, 2, "v3")], rev)
    (base / "transcript.json").write_text("{cut")
    (base / "transcript.json.bak1").write_text('{"segments": 5}')              # JSON, but not a transcript
    fsio.recover(base / "transcript.json", annotate.parse_transcript)
    assert annotate.load_transcript(base)["segments"][0]["text"] == "v1"       # bak2


def test_a_file_of_the_wrong_shape_is_not_made_a_backup(session):
    base = session / "aligned"
    save(session, [seg("spk1", 1, 2, "good")], 0)
    (base / "transcript.json.bak1").unlink(missing_ok=True)
    fsio.write_atomic(base / "transcript.json", '{"segments": 5}')              # something wrote a wrong-shaped file
    fsio.write_atomic(base / "transcript.json", "{}", backup=True, valid=annotate.parse_transcript)
    assert not list(base.glob("transcript.json.bak*"))                           # ... and it was not kept as a backup


def test_recover_cli_handles_a_wrong_shaped_transcript(session, monkeypatch, capsys):
    rev = save(session, [seg("spk1", 1, 2, "v1")], 0)
    save(session, [seg("spk1", 1, 2, "v2")], rev)
    (session / "aligned" / "transcript.json").write_text('{"segments": 5}')
    monkeypatch.setattr("sys.argv", ["annotate", str(session), "--recover"])
    annotate.main()
    assert "Restored transcript.json from transcript.json.bak1" in capsys.readouterr().out


# ---------------- 8. what a save may contain, and whose turn it is ----------------
@pytest.mark.parametrize("bad", [{"start": 1, "end": float("inf")}, {"start": float("nan"), "end": 2}, {"start": "x", "end": 2}, {"start": 2, "end": 1},
                                 {"start": -1, "end": 1}, {"start": 10 ** 400, "end": 1}, {"device": ["spk1"]}, {"device": "nobody"}])
def test_a_segment_no_page_could_show_again_is_refused(session, bad):
    rev = save(session, [seg("spk1", 1, 2, "good")], 0)
    with pytest.raises(HTTPException) as e:
        save(session, [{**seg("spk1", 1, 2, "x"), **bad}], rev)
    assert e.value.status_code == 400 and [g["text"] for g in stored(session)["segments"]] == ["good"]


def test_a_stored_time_that_is_not_a_number_is_unreadable_not_an_answer_no_browser_can_read(session):
    save(session, [seg("spk1", 1, 2, "a")], 0)
    f = session / "aligned" / "transcript.json"
    f.write_text(f.read_text().replace('"end": 2.0', '"end": Infinity'))
    with pytest.raises(fsio.Unreadable):
        annotate.load_transcript(session / "aligned")


def page_save(sdir, segs, rev, writer):
    return annotate.save_transcript(sdir, meta_of(sdir), {"rev": rev, "writer": writer, "segments": segs})


def test_a_refused_save_says_why_in_words_the_page_can_tell_apart(session):
    page_save(session, [seg("spk1", 1, 2, "a")], 0, "w1")
    with pytest.raises(HTTPException) as e:
        page_save(session, [seg("spk1", 1, 2, "b")], 0, "w2")
    assert e.value.status_code == 409 and e.value.detail["reason"] == "changed"
    (session / "aligned" / "transcript.json").write_text("{")
    with pytest.raises(HTTPException) as e:
        page_save(session, [seg("spk1", 1, 2, "b")], 1, "w1")
    assert e.value.status_code == 409 and "cannot be read" in e.value.detail      # not "another window": nobody else is there


def test_the_page_that_was_open_goes_on_after_recover(session, monkeypatch):
    rev = 0
    for n in range(4):
        rev = page_save(session, [seg("spk1", 1, 2, f"v{n}")], rev, "w1")
    f = session / "aligned" / "transcript.json"
    f.write_text("{ cut off")
    fsio.recover(f, annotate.parse_transcript)                                    # an older revision than the page has
    assert stored(session)["rev"] < rev
    new = page_save(session, [seg("spk1", 1, 2, "v3 and more")], rev, "w1")       # its own earlier state: the page holds the newer work
    assert new > rev and stored(session)["segments"][0]["text"] == "v3 and more"
    with pytest.raises(HTTPException):
        page_save(session, [seg("spk1", 1, 2, "x")], new + 5, "w2")               # but nobody else jumps the queue


@pytest.mark.parametrize("bad", [{"rev": float("inf")}, {"rev": 0, "segments": [{**seg("spk1", 1, 2, "a"), "start": 10**400}]}])
def test_a_number_out_of_range_is_a_damaged_transcript_like_any_other(session, bad):
    page_save(session, [seg("spk1", 1, 2, "good")], 0, "w1")
    page_save(session, [seg("spk1", 1, 2, "better")], 1, "w1")
    f = session / "aligned" / "transcript.json"
    f.write_text(json.dumps({"segments": [], **bad}))
    with pytest.raises(fsio.Unreadable, match="out of range"):
        annotate.load_transcript(f.parent)
    assert "Restored" in fsio.recover(f, annotate.parse_transcript) and stored(session)["segments"][0]["text"] == "good"


def test_a_big_deletion_right_after_recover_keeps_the_state_before_it(session):
    f = session / "aligned" / "transcript.json"
    rows = [seg("spk1", i, i + 0.5, f"t{i}") for i in range(7)]
    rev = page_save(session, rows[:1], 0, "w1")
    for _ in range(2):
        rev = page_save(session, rows, rev, "w1")
    f.write_text("{ cut off")
    fsio.recover(f, annotate.parse_transcript)
    rev = page_save(session, [], rev, "w1")
    for n in range(4):                                                            # the .bak files turn over
        rev = page_save(session, [seg("spk1", 1, 2, f"typing {n}")], rev, "w1")
    assert [len(fsio.read_version(v)["segments"]) for v in fsio.versions(f)] == [7, 1]


def test_a_big_deletion_keeps_the_state_before_it(session):
    f = session / "aligned" / "transcript.json"
    rows = [seg("spk1", i, i + 0.5, f"t{i}") for i in range(7)]
    rev = page_save(session, rows, 0, "w1")
    rev = page_save(session, rows[:5], rev, "w1")                                 # two gone: ordinary work (the first state is kept anyway)
    page_save(session, [], rev, "w1")                                             # five gone at once, in the same second or not
    assert [len(fsio.read_version(v)["segments"]) for v in fsio.versions(f)] == [5, 7]
