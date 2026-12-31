"""The shared-server mode: login gate, conflict of interest, assignments, per-annotator files, cross-site writes."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeOverlap, make_session
from tests.test_pilot import build
from tools import annotate, auth as A
from tools.progress import Progress
from tools.serve import Directory, FileDirectory, Serve


class HeaderAuth:
    """A test login: the user is named by the X-User header (no header: not signed in)."""

    def __init__(self, users: dict[str, A.User]):
        self.users = users

    def resolve(self, request):
        return self.users.get(request.headers.get("x-user", ""))


USERS = {
    "u1": A.User("u1", "u1", "Aiko"),                      # spoke in S1
    "u2": A.User("u2", "u2", "Ben"),                       # spoke in S1
    "u3": A.User("u3", "r1", "Chie"),                      # annotator
    "u4": A.User("u4", "r2", "Dai"),                       # annotator
    "boss": A.User("boss", "boss", "Admin", role="admin"),
}


def scheduled(sdir: Path, people=("u1", "u2")) -> None:
    meta = json.loads((sdir / "session.json").read_text())
    for dev, uid in zip(("spk1", "spk2"), people):
        meta["devices"][dev]["speaker_id"] = uid
    meta["schedule"] = {"sessionId": "r1", "team": "Blue", "sessionNumber": 2, "startTime": "2026-01-01T00:00:00.000Z",
                        "durationMinutes": 20, "participants": list(people), "version": "1" * 64,
                        "devices": dict(zip(("spk1", "spk2"), people))}
    (sdir / "session.json").write_text(json.dumps(meta))


def client(rec: Path, directory: dict | None = None, pilot_dir: Path | None = None, validate=None) -> TestClient:
    serve = Serve(HeaderAuth(USERS), Directory(directory), pilot_dir)
    return TestClient(annotate.make_serve_app(rec, serve, FakeOverlap, validate))


def as_(c: TestClient, who: str) -> dict:
    return {"x-user": who}


def seg(a=1.0, b=2.0, text="こんにちは"):
    return {"id": "g1", "device": "spk1", "start": a, "end": b, "emotion": "", "text": text, "kana": "", "pitch": "", "romaji": ""}


@pytest.fixture
def rec(tmp_path):
    root = tmp_path / "rec"
    s1 = make_session(root, "S1")
    scheduled(s1)
    make_session(root, "S2", session_id="rec-002")
    return root


def test_a_recording_that_cannot_be_read_is_listed_for_admins_only(rec):
    (rec / "S1" / "session.json").write_text("{")
    c = client(rec)
    listed = lambda who: [(s["id"], s.get("broken", False)) for s in c.get("/api/annotate/sessions", headers=as_(c, who)).json()]
    assert listed("boss") == [("S2", False), ("S1", True)] and listed("u3") == [("S2", False)]    # who may open it stands in that very file


# ---------------- the login gate ----------------
def test_nothing_is_served_without_a_user(rec):
    c = client(rec)
    for path in ("/api/annotate/sessions", "/api/annotate/s/S2", "/api/annotate/s/S2/audio/spk1", "/api/annotate/s/S2/peaks/spk1", "/annotate", "/auth/me"):
        assert c.get(path).status_code == 401, path
    assert c.put("/api/annotate/s/S2/transcript", json={"rev": 0, "segments": []}).status_code == 401
    assert c.get("/static/annotate.js").status_code == 200   # the page's own files are public; the data is not


def test_me_says_who_is_signed_in(rec):
    me = client(rec).get("/auth/me", headers=as_(None, "u3")).json()
    assert me == {"id": "u3", "code": "r1", "name": "Chie", "role": "annotator", "dev": False, "must_change": False, "logout": False}


# ---------------- the dev login bypass ----------------
def test_dev_login_works_offline_and_only_on_loopback(rec):
    for host in ("127.0.0.1", "localhost", "::1"):
        assert A.parse_auth("dev:alice", host).user.id == "alice"
    for host in ("0.0.0.0", "192.168.1.5", "lab.example.org"):
        with pytest.raises(SystemExit, match="loopback"):
            A.parse_auth("dev:alice", host)
    app = annotate.make_serve_app(rec, Serve(A.parse_auth("dev:alice:admin", "127.0.0.1"), Directory()))
    c = TestClient(app)
    assert c.get("/auth/me").json()["role"] == "admin" and c.get("/auth/me").json()["dev"] is True
    assert {s["id"] for s in c.get("/api/annotate/sessions").json()} == {"S1", "S2"}
    assert c.get("/api/annotate/s/S2").status_code == 200


def test_dev_login_rejects_bad_specs():
    for bad in ("dev:", "dev:a:root", "dev:a:admin:x", "dev:has space", "something-else"):
        with pytest.raises(SystemExit):
            A.parse_auth(bad, "127.0.0.1")


def test_dev_login_takes_its_code_from_the_directory():
    d = Directory({"users": {"alice": {"name": "Alice", "code": "r1"}}})
    u = A.parse_auth("dev:alice", "127.0.0.1", d).user
    assert (u.id, u.code, u.name) == ("alice", "r1", "Alice")


# ---------------- conflict of interest ----------------
def test_nobody_opens_a_recording_they_spoke_in(rec):
    c = client(rec)
    for who in ("u1", "u2"):
        h = as_(c, who)
        assert [s["id"] for s in c.get("/api/annotate/sessions", headers=h).json()] == ["S2"]
        assert c.get("/api/annotate/s/S1", headers=h).status_code == 403
        assert c.get("/api/annotate/s/S1/audio/spk1", headers=h).status_code == 403
        assert c.get("/api/annotate/s/S1/peaks/spk1", headers=h).status_code == 403
        assert c.put("/api/annotate/s/S1/transcript", headers=h, json={"rev": 0, "segments": [seg()], "as": who}).status_code == 403
    h = as_(c, "u3")
    assert {s["id"] for s in c.get("/api/annotate/sessions", headers=h).json()} == {"S1", "S2"}
    assert c.get("/api/annotate/s/S1", headers=h).status_code == 200


def test_an_admin_who_spoke_is_refused_too(rec):
    USERS_ADMIN_SPOKE = {"u1": A.User("u1", "u1", "Aiko", role="admin")}
    c = TestClient(annotate.make_serve_app(rec, Serve(HeaderAuth(USERS_ADMIN_SPOKE), Directory())))
    assert c.get("/api/annotate/s/S1", headers={"x-user": "u1"}).status_code == 403


def test_a_manual_recording_is_checked_by_its_speaker_ids_too(tmp_path):
    root = tmp_path / "rec"
    s = make_session(root, "M1")
    meta = json.loads((s / "session.json").read_text())
    meta["devices"]["spk1"]["speaker_id"] = "u3"   # no schedule block at all
    (s / "session.json").write_text(json.dumps(meta))
    c = client(root)
    assert c.get("/api/annotate/s/M1", headers=as_(c, "u3")).status_code == 403
    assert c.get("/api/annotate/s/M1", headers=as_(c, "u4")).status_code == 200


# ---------------- assignments ----------------
ASSIGN = {"assignments": [{"id": "a1", "session": "S2", "user": "u3", "due": "2026-12-31", "tasks": ["transcription"]},
                          {"id": "a2", "session": "S2", "user": "u4"}]}


def test_an_annotator_sees_only_their_assigned_recordings(rec):
    c = client(rec, {"assignments": [{"id": "a1", "session": "S1", "user": "u3"}]})
    h3, h4 = as_(c, "u3"), as_(c, "u4")
    rows = c.get("/api/annotate/sessions", headers=h3).json()
    assert [(r["id"], r["assignment"]["id"]) for r in rows] == [("S1", "a1")]
    assert c.get("/api/annotate/sessions", headers=h4).json() == []
    for path in ("/api/annotate/s/S1", "/api/annotate/s/S1/audio/spk1", "/api/annotate/s/S1/peaks/spk1"):
        assert c.get(path, headers=h4).status_code == 404, path   # not theirs: looks like it does not exist
    assert c.get("/api/annotate/s/S2", headers=h3).status_code == 404
    assert {r["id"] for r in c.get("/api/annotate/sessions", headers=as_(c, "boss")).json()} == {"S1", "S2"}


def test_the_session_list_shows_schedule_facts_but_no_participant_ids(rec):
    c = client(rec)
    row = next(r for r in c.get("/api/annotate/sessions", headers=as_(c, "u3")).json() if r["id"] == "S1")
    assert row["schedule"]["team"] == "Blue" and row["schedule"]["session_number"] == 2 and row["schedule"]["participants"] == 2
    assert "u1" not in json.dumps(row)
    info = c.get("/api/annotate/s/S1", headers=as_(c, "u3")).json()
    assert info["schedule"]["team"] == "Blue" and "u1" not in json.dumps(info["schedule"])


def test_the_same_person_cannot_be_primary_and_second():
    with pytest.raises(SystemExit, match="someone else"):
        Directory({"assignments": [{"id": "a", "session": "S1", "user": "u3", "role": "primary", "pilot_id": "P1"},
                                   {"id": "b", "session": "S1", "user": "u3", "role": "second", "pilot_id": "P1"}]})
    Directory({"assignments": [{"id": "a", "session": "S1", "user": "u3", "role": "primary", "pilot_id": "P1"},
                               {"id": "b", "session": "S1", "user": "u4", "role": "second", "pilot_id": "P1"}]})


def test_directory_refuses_broken_files():
    with pytest.raises(SystemExit):
        Directory({"assignments": [{"id": "a", "session": "S1"}]})                       # no user
    with pytest.raises(SystemExit):
        Directory({"assignments": [{"id": "a", "session": "S1", "user": "u", "role": "boss"}]})
    with pytest.raises(SystemExit, match="share the code"):
        Directory({"users": {"u3": {"code": "r1"}, "u4": {"code": "r1"}}})
    with pytest.raises(SystemExit, match="code"):
        Directory({"users": {"u3": {"code": "../x"}}})
    with pytest.raises(SystemExit):
        Directory({"show_names": "everyone"})


# ---------------- names ----------------
def test_real_names_reach_only_the_people_allowed_to_see_them(rec):
    d = {"users": {"u1": {"name": "Aiko Tanaka"}, "u2": {"name": "Ben Ito"}}}
    c = client(rec, d)
    names = lambda who: [t["speaker"] for t in c.get("/api/annotate/s/S1", headers=as_(c, who)).json()["tracks"]]
    assert names("boss") == ["Aiko Tanaka", "Ben Ito"]
    assert names("u3") == ["spk1", "spk2"]          # the device label, not the name or the opaque id
    c = client(rec, {**d, "show_names": "all"})
    assert names("u3") == ["Aiko Tanaka", "Ben Ito"]


def test_a_manual_recording_keeps_the_speaker_id_the_operator_typed(tmp_path):
    root = tmp_path / "rec"
    s = make_session(root, "M1")
    meta = json.loads((s / "session.json").read_text())
    meta["devices"]["spk1"]["speaker_id"] = "Aiko"
    (s / "session.json").write_text(json.dumps(meta))
    c = client(root)
    assert c.get("/api/annotate/s/M1", headers=as_(c, "u3")).json()["tracks"][0]["speaker"] == "Aiko"


def test_the_saved_transcript_keeps_the_id_not_the_name(rec):
    c = client(rec, {"users": {"u1": {"name": "Aiko Tanaka"}}})
    h = as_(c, "u3")
    assert c.put("/api/annotate/s/S1/transcript", headers=h, json={"rev": 0, "segments": [seg()], "as": "r1"}).json() == {"rev": 1}
    doc = json.loads((rec / "S1" / "aligned" / "transcript_r1.json").read_text())
    assert doc["segments"][0]["speaker"] == "u1" and doc["annotator"] == "r1"
    assert "Aiko" not in (rec / "S1" / "aligned" / "transcript_r1.tsv").read_text()


# ---------------- work stays per annotator ----------------
def test_two_annotators_save_the_same_recording_without_touching_each_other(rec):
    c = client(rec)
    h3, h4 = as_(c, "u3"), as_(c, "u4")
    url = "/api/annotate/s/S2/transcript"
    assert c.put(url, headers=h3, json={"rev": 0, "writer": "w3", "segments": [seg(text="三")], "as": "r1"}).json() == {"rev": 1}
    assert c.put(url, headers=h4, json={"rev": 0, "writer": "w4", "segments": [seg(text="四")], "as": "r2"}).json() == {"rev": 1}   # no 409: not the same file
    base = rec / "S2" / "aligned"
    assert json.loads((base / "transcript_r1.json").read_text())["segments"][0]["text"] == "三"
    assert json.loads((base / "transcript_r2.json").read_text())["segments"][0]["text"] == "四"
    assert not (base / "transcript.json").exists()
    assert c.get("/api/annotate/s/S2", headers=h3).json()["transcript"]["segments"][0]["text"] == "三"
    assert c.get("/api/annotate/s/S2", headers=h4).json()["transcript"]["segments"][0]["text"] == "四"
    done = {w: c.get("/api/annotate/sessions", headers=as_(c, w)).json() for w in ("u3", "u4")}
    assert [r["done"] for r in done["u3"] if r["id"] == "S2"] == [1]


def test_the_same_annotator_in_two_windows_still_gets_the_409(rec):
    c = client(rec)
    h = as_(c, "u3")
    url = "/api/annotate/s/S2/transcript"
    assert c.put(url, headers=h, json={"rev": 0, "writer": "a", "segments": [seg()], "as": "r1"}).status_code == 200
    assert c.put(url, headers=h, json={"rev": 0, "writer": "b", "segments": [seg(text="x")], "as": "r1"}).status_code == 409


# ---------------- writes from another site ----------------
def test_a_write_from_another_site_is_refused(rec):
    c = client(rec)
    url, body = "/api/annotate/s/S2/transcript", {"rev": 0, "segments": [seg()], "as": "r1"}
    assert c.put(url, headers={"x-user": "u3", "origin": "https://evil.example"}, json=body).status_code == 403
    assert c.put(url, headers={"x-user": "u3", "origin": "http://testserver"}, json=body).status_code == 200   # same site
    # a form post or a text/plain body (what a page on another site can send without a preflight) is not JSON
    assert c.put(url, headers={"x-user": "u3", "content-type": "text/plain"}, content=json.dumps(body)).status_code == 403
    assert c.post("/api/annotate/reading", headers={"x-user": "u3", "content-type": "application/x-www-form-urlencoded"}, content="text=a").status_code == 403


# ---------------- pilot workspaces ----------------
def pilot_world(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    pilot_dir = tmp_path / "PILOT"
    d = {"assignments": [{"id": "a1", "session": "S1", "user": "u3", "role": "primary", "pilot_id": "P1"},
                         {"id": "a2", "session": "S1", "user": "u4", "role": "second", "pilot_id": "P1"}]}
    return sdir.parent, pilot_dir, d


def test_each_annotators_pilot_work_is_their_own_and_the_second_never_sees_the_primarys(tmp_path):
    rec, pilot_dir, d = pilot_world(tmp_path)
    c = client(rec, d, pilot_dir)
    h3, h4 = as_(c, "u3"), as_(c, "u4")
    one = c.get("/api/annotate/s/S1", headers=h3).json()
    two = c.get("/api/annotate/s/S1", headers=h4).json()
    assert (one["pilot"]["annotator"], one["pilot"]["role"]) == ("r1", "primary")
    assert (two["pilot"]["annotator"], two["pilot"]["role"]) == ("r2", "second")
    row = client(rec, d, None).get("/api/annotate/sessions", headers=h3).json()[0]   # a server started without --pilot
    assert (row["unavailable"], row["segments"]) == (True, 0)
    assert one["pilot"]["workspace"] != two["pilot"]["workspace"]   # separate timers in one browser
    turns = one["transcript"]["segments"]
    turns[0]["text"] = "primary's edit"
    r = c.put("/api/annotate/s/S1/transcript", headers=h3, json={"rev": 0, "writer": "w", "segments": turns, "as": "r1"})
    assert r.status_code == 200, r.text
    assert (pilot_dir / "P1" / "work_r1.json").is_file() and (pilot_dir / "P1" / "final.json").is_file()
    assert not (pilot_dir / "P1" / "work_r2.json").exists()
    listed = {w: c.get("/api/annotate/sessions", headers=h).json()[0]["segments"] for w, h in (("r1", h3), ("r2", h4))}
    assert listed == {"r1": len(turns), "r2": 0}                       # each one's own work, not the other's
    again = c.get("/api/annotate/s/S1", headers=h4).json()
    assert "primary's edit" not in json.dumps(again)                  # the independent pass starts from the draft
    assert again["transcript"]["rev"] == 0


def test_the_pilot_time_log_names_the_signed_in_annotator(tmp_path):
    rec, pilot_dir, d = pilot_world(tmp_path)
    c = client(rec, d, pilot_dir)
    for who in ("u3", "u4"):
        r = c.post("/api/pilot/s/S1/timelog", headers=as_(c, who), json={"task": "transcription", "minutes": 5, "key": f"k-{who}", "as": USERS[who].code})
        assert r.status_code == 200, r.text
    rows = (pilot_dir / "timelog.csv").read_text().splitlines()
    assert [r.split(",")[:3] for r in rows[1:]] == [["r1", "P1", "transcription"], ["r2", "P1", "transcription"]]
    assert [r.split(",")[-1] for r in rows] == ["role", "primary", "independent"]   # the second annotator's role, as pilot-report names it
    # somebody with no assignment, or one who spoke in the recording, cannot log time on it
    assert c.post("/api/pilot/s/S1/timelog", headers=as_(c, "boss"), json={"task": "qa", "minutes": 1, "as": "boss"}).status_code == 404


def test_an_unassigned_user_cannot_open_the_pilot_recording(tmp_path):
    rec, pilot_dir, d = pilot_world(tmp_path)
    c = client(rec, d, pilot_dir)
    other = A.User("u9", "u9", "Eve")
    c2 = TestClient(annotate.make_serve_app(rec, Serve(HeaderAuth({"u9": other}), Directory(d), pilot_dir), ))
    assert c2.get("/api/annotate/s/S1", headers={"x-user": "u9"}).status_code == 404
    assert c2.get("/api/annotate/sessions", headers={"x-user": "u9"}).json() == []
    assert c2.post("/api/pilot/s/S1/timelog", headers={"x-user": "u9"}, json={"task": "qa", "minutes": 1, "as": "u9"}).status_code == 404
    # an admin has no pilot workspace of their own: they get the plain page, never somebody's pilot work
    r = c.get("/api/annotate/s/S1", headers=as_(c, "boss"))
    assert r.status_code == 200 and "pilot" not in r.json()


def test_a_pilot_assignment_without_a_pilot_folder_says_so(tmp_path):
    rec, pilot_dir, d = pilot_world(tmp_path)
    c = client(rec, d, None)
    r = c.get("/api/annotate/s/S1", headers=as_(c, "u3"))
    assert r.status_code == 409 and "--pilot" in r.json()["detail"]


def test_an_assignments_file_with_no_assignments_opens_nothing(rec, tmp_path):
    f = tmp_path / "assign.json"
    f.write_text(json.dumps({"assignments": []}))
    c = TestClient(annotate.make_serve_app(rec, Serve(HeaderAuth(USERS), Directory.load(f), None), FakeOverlap))
    assert c.get("/api/annotate/sessions", headers=as_(c, "u3")).json() == []
    assert c.get("/api/annotate/s/S2", headers=as_(c, "u3")).status_code == 404
    assert {s["id"] for s in c.get("/api/annotate/sessions", headers=as_(c, "boss")).json()} == {"S1", "S2"}
    # no file at all is the offline trial: every recording the user did not speak in
    c = client(rec)
    assert c.get("/api/annotate/s/S2", headers=as_(c, "u3")).status_code == 200


# ---------------- a page opened as someone else cannot write ----------------
def test_a_stale_page_cannot_save_into_the_next_annotators_file(rec):
    """Tab A was loaded as r1; the browser has since signed out and in as r2. A's autosave must not land in r2's file."""
    c = client(rec)
    assert c.get("/api/annotate/s/S2", headers=as_(c, "u3")).json()["as"] == "r1"
    url = "/api/annotate/s/S2/transcript"
    mine = {"rev": 0, "writer": "w", "segments": [seg(text="r2's own")], "as": "r2"}
    assert c.put(url, headers=as_(c, "u4"), json=mine).status_code == 200
    stale = {"rev": 1, "writer": "w", "segments": [seg(text="r1's work")], "as": "r1"}      # same rev: would have succeeded before
    r = c.put(url, headers=as_(c, "u4"), json=stale)
    assert r.status_code == 409 and r.json()["detail"]["reason"] == "other_user"
    assert json.loads((rec / "S2" / "aligned" / "transcript_r2.json").read_text())["segments"][0]["text"] == "r2's own"
    assert not (rec / "S2" / "aligned" / "transcript_r1.json").exists()
    for body in ({"rev": 1, "segments": []}, {"rev": 1, "segments": [], "as": ""}):         # an old page that sends nothing
        assert c.put(url, headers=as_(c, "u4"), json=body).status_code == 409


def test_a_stale_page_cannot_log_time_or_mark_done_for_the_next_annotator(tmp_path):
    rec, pilot_dir, d = pilot_world(tmp_path)
    c = client(rec, d, pilot_dir)
    block = {"task": "transcription", "minutes": 5, "key": "k1"}
    assert c.post("/api/pilot/s/S1/timelog", headers=as_(c, "u4"), json={**block, "as": "r1"}).status_code == 409
    assert c.post("/api/pilot/s/S1/timelog", headers=as_(c, "u4"), json=block).status_code == 409
    assert not (pilot_dir / "timelog.csv").exists()
    assert c.post("/api/annotate/s/S1/done", headers=as_(c, "u4"), json={"done": True, "as": "r1"}).status_code == 409
    assert c.post("/api/pilot/s/S1/timelog", headers=as_(c, "u4"), json={**block, "as": "r2"}).status_code == 200


def test_a_local_run_keeps_its_old_behaviour(rec):
    """No --serve: no login, one transcript.json, and the pilot routes only for the recording fixed at startup."""
    from fastapi import FastAPI
    app = FastAPI(); app.include_router(annotate.make_router(lambda: rec))
    c = TestClient(app)
    assert {s["id"] for s in c.get("/api/annotate/sessions").json()} == {"S1", "S2"}
    assert c.put("/api/annotate/s/S2/transcript", json={"rev": 0, "segments": [seg()]}).json() == {"rev": 1}
    assert (rec / "S2" / "aligned" / "transcript.json").is_file()
    assert "annotator" not in json.loads((rec / "S2" / "aligned" / "transcript.json").read_text())


def test_a_stale_page_is_told_that_somebody_else_signed_in_even_where_they_may_not_go(rec):
    """The next user of the browser spoke in S1, so S1 is closed to them. "Not found" would send r1 looking for the wrong problem."""
    c = client(rec)
    r = c.put("/api/annotate/s/S1/transcript", headers=as_(c, "u1"), json={"rev": 0, "segments": [seg()], "as": "r1"})
    assert r.status_code == 409 and r.json()["detail"]["reason"] == "other_user"


# ---------------- one person, several ids ----------------
def manual(root: Path, name: str, speaker: str) -> Path:
    s = make_session(root, name)
    meta = json.loads((s / "session.json").read_text())
    meta["devices"]["spk1"]["speaker_id"] = speaker
    (s / "session.json").write_text(json.dumps(meta))
    return s


def test_a_speaker_is_recognised_under_each_of_their_ids(tmp_path):
    """A recording started by hand names its speakers by three letters, a scheduled one by the scheduler's user id."""
    root = tmp_path / "rec"
    manual(root, "M1", "CHI")
    manual(root, "M2", "chi")
    manual(root, "M3", "DAI")
    for users, directory in (({"u3": A.User("u3", "r1", "Chie", also=("CHI",))}, None), ({"u3": USERS["u3"]}, {"users": {"u3": {"code": "r1", "also": ["CHI"]}}}),
                             ({"r1": A.User("r1", "r1", "Chie")}, {"users": {"CHI": {"code": "r1"}}})):    # an account made without --id
        c = TestClient(annotate.make_serve_app(root, Serve(HeaderAuth(users), Directory(directory)), FakeOverlap))
        who = {"x-user": next(iter(users))}
        assert [s["id"] for s in c.get("/api/annotate/sessions", headers=who).json()] == ["M3"]
        assert [c.get(f"/api/annotate/s/{s}", headers=who).status_code for s in ("M1", "M2", "M3")] == [403, 403, 200]


def test_an_assignment_may_name_the_person_by_id_or_by_code(rec):
    for name in ("u3", "r1"):
        c = client(rec, {"users": {"u3": {"code": "r1"}}, "assignments": [{"id": "a1", "session": "S2", "user": name}]})
        assert [s["id"] for s in c.get("/api/annotate/sessions", headers=as_(c, "u3")).json()] == ["S2"], name
        assert c.get("/api/annotate/sessions", headers=as_(c, "u4")).json() == []


def test_two_names_for_one_person_are_not_two_annotators():
    pilot = lambda *who: {"users": {"u3": {"code": "r1"}}, "assignments": [{"id": str(i), "session": "S1", "user": u, "role": r, "pilot_id": "P1"} for i, (u, r) in enumerate(who)]}
    with pytest.raises(SystemExit, match="someone else"):
        Directory(pilot(("u3", "primary"), ("r1", "second")))
    Directory(pilot(("u3", "primary"), ("r1", "primary")))            # the same primary, named twice
    with pytest.raises(SystemExit, match="two different primary"):
        Directory(pilot(("u3", "primary"), ("u4", "primary")))


@pytest.mark.parametrize("doc, why", [
    ([], "one JSON object"), ({"users": [{"id": "u3"}]}, "one JSON object"), ({"assignments": {"a1": {}}}, "one JSON object"),
    ({"assignments": ["S1"]}, "must be an object"), ({"users": {"u3": "r1"}}, "must be an object"),
    ({"assignments": [{"id": "a", "session": "S1", "user": "u3", "due": "31.12.2026"}]}, "due must be a date"),
    ({"assignments": [{"id": "a", "session": s, "user": "u3"} for s in ("S1", "S2")]}, "have the id 'a'"),
    ({"users": {"u3": {"code": "r1"}, "u4": {"code": "R1"}}}, "share the code"),
])
def test_a_mistake_in_the_assignments_is_said_and_never_skipped(doc, why):
    with pytest.raises(SystemExit, match=why):
        Directory(doc)


# ---------------- the assignments file while the server runs ----------------
def later(f: Path) -> None:
    os.utime(f, (f.stat().st_mtime + 5,) * 2)


def test_the_assignments_file_is_read_again_when_it_changes(rec, tmp_path, monkeypatch):
    monkeypatch.setattr(FileDirectory, "CHECK_EVERY", 0)
    f = tmp_path / "assign.json"
    assign = lambda *sessions: (f.write_text(json.dumps({"assignments": [{"id": s, "session": s, "user": "r1"} for s in sessions]})), later(f))
    assign("S1")
    c = TestClient(annotate.make_serve_app(rec, Serve(HeaderAuth(USERS), Directory.load(f)), FakeOverlap))
    seen = lambda: {s["id"] for s in c.get("/api/annotate/sessions", headers=as_(c, "u3")).json()}
    warned = lambda: c.get("/api/annotate/report", headers=as_(c, "boss")).json()["warnings"]
    assert seen() == {"S1"} and warned() == []
    assign("S1", "S2")
    assert seen() == {"S1", "S2"}
    f.write_text('{"assignments": [')                                 # an editor's half-written file, or a mistake
    assert seen() == {"S1", "S2"} and "last good one" in warned()[0]
    f.unlink()
    assert seen() == {"S1", "S2"}
    f.write_bytes(b"\xef\xbb\xbf" + json.dumps({"assignments": []}).encode())       # as Windows' Notepad saves it
    assert seen() == set() and warned() == []                         # an empty list means nobody has anything, as at startup


# ---------------- what the setup gets wrong ----------------
def test_the_admin_is_told_which_assignments_cannot_work(rec, tmp_path):
    (tmp_path / "PILOT" / "P2").mkdir(parents=True)
    auth = HeaderAuth(USERS)
    auth.people = lambda: list(USERS.values())
    a = lambda i, s, u, **kw: {"id": i, "session": s, "user": u, **kw}
    serve = Serve(auth, Directory({"assignments": [a("ok", "S2", "r1"), a("spoke", "S1", "u1"), a("gone", "S9", "r1"), a("who", "S2", "nobody"),
                                                   a("pid", "S2", "r2", pilot_id="P2")]}), tmp_path / "PILOT")
    c = TestClient(annotate.make_serve_app(rec, serve, FakeOverlap))
    w = {x.split()[1]: x for x in c.get("/api/annotate/report", headers=as_(c, "boss")).json()["warnings"]}
    assert set(w) == {"spoke", "gone", "who", "pid"}
    assert "spoke in the recording" in w["spoke"] and "no recording folder" in w["gone"] and "no account" in w["who"] and "vad.json is missing" in w["pid"]
    assert c.get("/api/annotate/report", headers=as_(c, "u3")).status_code == 403


def test_work_saved_before_somebody_had_a_code_is_pointed_out(rec):
    c = client(rec, {"assignments": [{"id": "a", "session": "S2", "user": "u3"}]})
    (rec / "S2" / "aligned" / "transcript_u3.json").write_text("{}")
    serve = Serve(HeaderAuth(USERS), Directory({"users": {"u3": {"code": "r1"}}, "assignments": [{"id": "a", "session": "S2", "user": "u3"}]}))
    assert ["rename it to transcript_r1.json" in w for w in serve.warnings(rec)] == [True]


@pytest.mark.parametrize("closed", ["S2", "S2/aligned"])
def test_a_folder_the_server_may_not_enter_stops_neither_the_start_nor_the_report(rec, monkeypatch, closed):
    """Before Python 3.14 even Path.exists() raises there."""
    shut = (rec / closed).parts

    def guard(name):
        real = getattr(Path, name)

        def ask(self, *a, **kw):
            if self.parts[:len(shut)] == shut and len(self.parts) > len(shut):
                raise PermissionError(13, "Permission denied")
            return real(self, *a, **kw)
        monkeypatch.setattr(Path, name, ask)
    c = client(rec, {"users": {"u3": {"code": "r1"}}, "assignments": [{"id": "a", "session": "S2", "user": "u3"}, {"id": "b", "session": "S9", "user": "u3"}]})
    for name in ("stat", "exists", "is_file", "open", "read_text", "read_bytes"):
        guard(name)
    r = c.get("/api/annotate/report", headers=as_(c, "boss"))
    assert r.status_code == 200
    w = {x.split()[1]: x for x in r.json()["warnings"]}
    assert "no recording folder" in w["b"] and ("Permission denied" in w["a"] if closed == "S2" else "a" not in w)


# ---------------- the work is safe when the bookkeeping is not ----------------
@pytest.mark.parametrize("bad", [{"minutes": float("nan")}, {"sent": "yesterday"}, {"segments": 10**400}, {"updated": "1"}], ids=str)
def test_progress_with_an_impossible_number_comes_back_from_its_backup(rec, tmp_path, bad):
    progress = Progress(tmp_path / "state")
    for done in (1, 2):
        progress.record({"id": "a", "user": "u3"}, segments=5, done=done)
    doc = json.loads(progress.path.read_text())
    doc["a"].update(bad)
    progress.path.write_text(json.dumps(doc))
    serve = Serve(HeaderAuth(USERS), Directory({"assignments": [{"id": "a", "session": "S2", "user": "u3"}]}), None, progress)
    c = TestClient(annotate.make_serve_app(rec, serve, FakeOverlap))
    assert [s["id"] for s in c.get("/api/annotate/sessions", headers=as_(c, "u3")).json()] == ["S2"]
    r = c.get("/api/annotate/report", headers=as_(c, "boss"))
    assert r.status_code == 200 and [(x["segments"], x["done"]) for x in r.json()["rows"]] == [(5, 1)]


def test_a_save_succeeds_when_its_progress_cannot_be_recorded(rec, tmp_path, monkeypatch):
    serve = Serve(HeaderAuth(USERS), Directory({"assignments": [{"id": "a1", "session": "S2", "user": "u3"}]}), None, Progress(tmp_path / "state"))
    c = TestClient(annotate.make_serve_app(rec, serve, FakeOverlap))
    put = lambda rev, text: c.put("/api/annotate/s/S2/transcript", headers=as_(c, "u3"), json={"rev": rev, "writer": "w", "segments": [seg(text=text)], "as": "r1"})
    assert put(0, "一").json() == {"rev": 1} and serve.progress.get("a1")["done"] == 1
    monkeypatch.setattr(Progress, "_save", lambda self, doc: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    r = put(1, "二")
    assert r.status_code == 200 and r.json() == {"rev": 2}             # an error here would make the page save the same thing for ever
    r = c.post("/api/annotate/s/S2/done", headers=as_(c, "u3"), json={"done": True, "as": "r1"})
    assert r.status_code == 503 and "try again" in r.json()["detail"]  # but "done" is nothing but that record: it must not look done


def test_an_assignment_that_changed_hands_does_not_show_the_earlier_annotators_text(tmp_path):
    rec, pilot_dir, d = pilot_world(tmp_path)
    c = client(rec, d, pilot_dir, validate=lambda doc: [])
    h3, h4 = as_(c, "u3"), as_(c, "u4")
    turns = c.get("/api/annotate/s/S1", headers=h3).json()["transcript"]["segments"]
    assert c.put("/api/annotate/s/S1/transcript", headers=h3, json={"rev": 0, "writer": "w", "segments": turns, "as": "r1"}).status_code == 200
    d["assignments"] = [{"id": "a9", "session": "S1", "user": "u4", "role": "primary", "pilot_id": "P1"}]
    c = client(rec, d, pilot_dir, validate=lambda doc: [])
    r = c.get("/api/pilot/s/S1/qa", headers=h4)
    assert r.status_code == 409 and "Nothing of yours" in r.json()["detail"]


# ---------------- the edge of the server ----------------
def test_a_monitor_can_ask_without_a_login(rec):
    c = client(rec)
    assert c.get("/healthz").json() == {"ok": True}
    rec.rename(rec.with_name("unmounted"))
    assert c.get("/healthz").status_code == 503


def test_answers_carry_the_headers_that_keep_other_sites_out(rec):
    c = client(rec)
    r = c.get("/annotate", headers=as_(c, "u3"))
    assert (r.headers["x-frame-options"], r.headers["x-content-type-options"], r.headers["referrer-policy"]) == ("DENY", "nosniff", "same-origin")
    assert c.get("/api/annotate/sessions", headers=as_(c, "u3")).headers["cache-control"] == "no-store"


def test_a_body_that_is_far_too_large_is_refused_before_it_is_read(rec):
    c = client(rec)
    h = {**as_(c, "u3"), "content-type": "application/json"}
    for size in (str(A.MAX_BODY + 1), "x"):
        assert c.put("/api/annotate/s/S2/transcript", headers={**h, "content-length": size}, content=b"{}").status_code == 413, size


def test_a_proxy_that_changes_the_host_header_is_no_cross_site_request(rec):
    """nginx sends its own name for the upstream as Host unless told otherwise; --public-url then says who we are."""
    app = annotate.make_serve_app(rec, Serve(HeaderAuth(USERS), Directory()), FakeOverlap, public_url="https://annotate.example")
    c = TestClient(app, base_url="http://127.0.0.1:8765")
    put = lambda origin: c.put("/api/annotate/s/S2/transcript", headers={"x-user": "u3", "origin": origin}, json={"rev": 0, "writer": "w", "segments": [seg()], "as": "r1"}).status_code
    assert put("https://annotate.example") == 200
    for origin in ("https://evil.example", "http://annotate.example", "https://annotate.example.evil.example", "https://annotate.example:444", "null"):
        assert put(origin) == 403, origin


@pytest.mark.parametrize("url, origin", [("", ""), ("https://annotate.lab.example/", "https://annotate.lab.example"), ("HTTPS://Annotate.Lab.Example:443", "https://annotate.lab.example"),
                                         ("http://127.0.0.1:8765", "http://127.0.0.1:8765"), ("https://lab.example:8443", "https://lab.example:8443")])
def test_the_public_address_is_kept_as_a_browser_writes_it(url, origin):
    assert A.public_origin(url) == origin


def test_the_report_names_people_by_their_account_and_the_code_on_their_files(rec):
    """An assignment may name somebody by the scheduler's id, while their file carries the code of their account."""
    auth = HeaderAuth(USERS)
    auth.people = lambda: list(USERS.values())
    serve = Serve(auth, Directory({"users": {"u4": {"name": "Dai from the file"}}, "assignments": [{"id": u, "session": "S2", "user": u} for u in ("u3", "r2", "u9")]}))
    c = TestClient(annotate.make_serve_app(rec, serve, FakeOverlap))
    rows = {r["id"]: (r["code"], r["name"]) for r in c.get("/api/annotate/report", headers=as_(c, "boss")).json()["rows"]}
    assert rows == {"u3": ("r1", USERS["u3"].name), "r2": ("r2", USERS["u4"].name), "u9": ("u9", "u9")}       # nobody has the id u9: as it is written
