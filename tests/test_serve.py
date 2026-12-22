"""The shared-server mode: login gate, conflict of interest, assignments, per-annotator files, cross-site writes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeOverlap, make_session
from tests.test_pilot import build
from tools import annotate, auth as A
from tools.serve import Directory, Serve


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
        assert c.put("/api/annotate/s/S1/transcript", headers=h, json={"rev": 0, "segments": [seg()]}).status_code == 403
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
    assert c.post("/api/pilot/s/S1/timelog", headers=as_(c, "boss"), json={"task": "qa", "minutes": 1}).status_code == 404


def test_an_unassigned_user_cannot_open_the_pilot_recording(tmp_path):
    rec, pilot_dir, d = pilot_world(tmp_path)
    c = client(rec, d, pilot_dir)
    other = A.User("u9", "u9", "Eve")
    c2 = TestClient(annotate.make_serve_app(rec, Serve(HeaderAuth({"u9": other}), Directory(d), pilot_dir), ))
    assert c2.get("/api/annotate/s/S1", headers={"x-user": "u9"}).status_code == 404
    assert c2.get("/api/annotate/sessions", headers={"x-user": "u9"}).json() == []
    assert c2.post("/api/pilot/s/S1/timelog", headers={"x-user": "u9"}, json={"task": "qa", "minutes": 1}).status_code == 404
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
