"""The scheduler integration, against the stub scheduler (tools.stub_scheduler): sign-in hand-off, assignments, names,
progress reporting, the admin report. The stub signs people in as the real scheduler does; its /api/annotator/* endpoints are
the ones proposed in the comment on multitalker-recorder PR #8, which the real one does not have yet."""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_session
from tests.test_pilot import build
from tests.test_serve import scheduled, seg
from tools import annotate, jwtlite, schedule_client as sc
from tools.login import SchedulerAuth
from tools.progress import Progress
from tools.serve import Directory, Serve
from tools.stub_scheduler import make_app

PUBLIC = "https://annotate.example"
TOKEN, SECRET = "t" * 40, "s" * 40
USERS = [{"id": "u1", "name": "Aiko Tanaka", "role": "PARTICIPANT"},      # spoke in S1
         {"id": "u2", "name": "Ben Ito", "role": "PARTICIPANT"},
         {"id": "u3", "name": "Chie", "email": "chie@example.org", "role": "ANNOTATOR", "code": "r1"},
         {"id": "u4", "name": "Dai", "role": "ANNOTATOR", "code": "r2"},
         {"id": "boss", "name": "Admin", "role": "ADMIN"},
         {"id": "pt", "name": "Pat", "role": "PARTICIPANT"}]
ASSIGN = [{"id": "a1", "sessionId": "r1", "userId": "u3", "role": "PRIMARY", "dueAt": "2020-01-01T00:00:00Z", "status": "ASSIGNED"},
          {"id": "a2", "sessionId": "r2", "userId": "u3", "role": "PRIMARY", "status": "ASSIGNED"},
          {"id": "a3", "sessionId": "r2", "userId": "u4", "role": "PRIMARY", "status": "ASSIGNED"}]


def stub(assignments=ASSIGN, api=True):
    return TestClient(make_app(USERS, [dict(a) for a in assignments], TOKEN, SECRET, PUBLIC, api), follow_redirects=False)


def transport(st: TestClient, token=TOKEN):
    def call(method, path, body=None):
        r = st.request(method, path, json=body, headers={"authorization": f"Bearer {token}"})
        return r.status_code, (r.json() if r.status_code == 200 else {})
    return call


@pytest.fixture
def rec(tmp_path):
    root = tmp_path / "rec"
    scheduled(make_session(root, "S1"))                                  # schedule.sessionId r1, spoken by u1 and u2
    s2 = make_session(root, "S2", session_id="rec-2")
    meta = json.loads((s2 / "session.json").read_text())
    meta["schedule"] = {"sessionId": "r2", "participants": ["pt"], "team": "Red", "sessionNumber": 1}
    (s2 / "session.json").write_text(json.dumps(meta))
    return root


def world(tmp_path, rec, st=None, **kw):
    st = st or stub()
    client = sc.Client(transport(st))
    state = tmp_path / "state"
    directory = sc.SchedulerDirectory(client, rec, state, background=False, **kw)
    auth = SchedulerAuth(sc.Settings("http://sched.local", TOKEN, SECRET), PUBLIC, directory=directory)
    progress = Progress(state, client)
    serve = Serve(auth, directory, None, progress)
    app = TestClient(annotate.make_serve_app(rec, serve), follow_redirects=False, base_url=PUBLIC)
    return app, st, serve


def sign_in(app: TestClient, st: TestClient, who: str) -> None:
    r = app.get("/auth/login")
    assert r.status_code == 307 and r.headers["location"].startswith("http://sched.local/annotator/launch?")
    q = parse_qs(urlsplit(r.headers["location"]).query)
    assert q["return"] == [PUBLIC + "/auth/callback"]
    back = st.get("/annotator/launch", params={"return": q["return"][0], "state": q["state"][0], "as": who})
    assert back.status_code == 303
    cb = urlsplit(back.headers["location"])
    r2 = app.get(f"/auth/callback?{cb.query}")
    assert r2.status_code == 307 and r2.headers["location"] == "/annotate", r2.text


# ---------------- the token ----------------
def claims(**kw):
    now = time.time()
    return {"sub": "u3", "aud": PUBLIC, "iat": now, "exp": now + 45, "jti": "j1", "nonce": "n1", **kw}


def test_token_checks():
    v = jwtlite.Verifier(SECRET, PUBLIC)
    assert v.verify(jwtlite.sign(claims(), SECRET), "n1")["sub"] == "u3"
    bad = [("signed with another secret", jwtlite.sign(claims(jti="a"), "x" * 40), "n1"),
           ("another audience", jwtlite.sign(claims(jti="b", aud="https://other"), SECRET), "n1"),
           ("another browser's nonce", jwtlite.sign(claims(jti="c"), SECRET), "n2"),
           ("no nonce", jwtlite.sign(claims(jti="d"), SECRET), ""),
           ("expired", jwtlite.sign(claims(jti="e", iat=time.time() - 300, exp=time.time() - 200), SECRET), "n1"),
           ("valid for too long", jwtlite.sign(claims(jti="f", exp=time.time() + 3600), SECRET), "n1"),
           ("no jti", jwtlite.sign({k: v for k, v in claims().items() if k != "jti"}, SECRET), "n1"),
           ("garbage", "not.a.token", "n1")]
    for why, tok, nonce in bad:
        with pytest.raises(jwtlite.Invalid):
            v.verify(tok, nonce)
        assert why
    tok = jwtlite.sign(claims(jti="once"), SECRET)
    v.verify(tok, "n1")
    with pytest.raises(jwtlite.Invalid, match="already used"):
        v.verify(tok, "n1")


def test_alg_none_and_other_algorithms_are_refused():
    import base64
    b = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    v = jwtlite.Verifier(SECRET, PUBLIC)
    for alg in ("none", "HS512", "RS256"):
        tok = f"{b({'alg': alg, 'typ': 'JWT'})}.{b(claims(jti='x' + alg))}.AAAA"
        with pytest.raises(jwtlite.Invalid):
            v.verify(tok, "n1")


def test_a_short_secret_is_refused():
    with pytest.raises(ValueError):
        jwtlite.Verifier("short", PUBLIC)


# ---------------- signing in through the scheduler ----------------
def test_sign_in_through_the_scheduler(tmp_path, rec):
    app, st, _ = world(tmp_path, rec)
    assert app.get("/annotate").status_code == 307 and app.get("/annotate").headers["location"].startswith("/auth/login")
    assert app.get("/api/annotate/sessions").status_code == 401
    sign_in(app, st, "u3")
    me = app.get("/auth/me").json()
    assert (me["id"], me["code"], me["role"], me["name"], me["dev"], me["logout"]) == ("u3", "r1", "annotator", "Chie", False, True)
    assert app.get("/api/annotate/sessions").status_code == 200
    app.post("/auth/logout", json={})
    assert app.get("/api/annotate/sessions").status_code == 401


def test_a_callback_not_started_by_this_browser_is_refused(tmp_path, rec):
    app, st, _ = world(tmp_path, rec)
    tok = jwtlite.sign(claims(sub="u3", nonce="someone-elses", jti="z", role="ANNOTATOR"), SECRET)
    assert app.get(f"/auth/callback?token={tok}&state=someone-elses").status_code == 401          # no state cookie at all
    app.get("/auth/login")                                                                          # this browser has its own state
    assert app.get(f"/auth/callback?token={tok}&state=someone-elses").status_code == 401
    assert app.get("/api/annotate/sessions").status_code == 401


def test_a_replayed_callback_is_refused(tmp_path, rec):
    app, st, _ = world(tmp_path, rec)
    r = app.get("/auth/login")
    q = parse_qs(urlsplit(r.headers["location"]).query)
    back = st.get("/annotator/launch", params={"return": q["return"][0], "state": q["state"][0], "as": "u3"})
    cb = urlsplit(back.headers["location"]).query
    assert app.get(f"/auth/callback?{cb}").status_code == 307
    app.cookies.set("an_state", q["state"][0], path="/auth")      # an attacker who has the link and the state tries again
    assert app.get(f"/auth/callback?{cb}").status_code == 401


def test_only_annotators_and_admins_may_sign_in(tmp_path, rec):
    app, st, _ = world(tmp_path, rec)
    r = app.get("/auth/login")
    q = parse_qs(urlsplit(r.headers["location"]).query)
    state = q["state"][0]
    assert st.get("/annotator/launch", params={"return": q["return"][0], "state": state, "as": "pt"}).status_code == 403      # the scheduler says no
    tok = jwtlite.sign(claims(sub="pt", nonce=state, role="PARTICIPANT"), SECRET)                                               # and if it did not, we do
    r2 = app.get("/auth/callback", params={"token": tok, "state": state})
    assert r2.status_code == 403 and "annotator role" in r2.text
    assert app.get("/api/annotate/sessions").status_code == 401


def test_the_stub_only_returns_to_the_annotator(tmp_path):
    st, state = stub(), "s" * 32
    launch = lambda to, state: st.get("/annotator/launch", params={"return": to, "state": state, "as": "u3"}).status_code
    assert launch(PUBLIC + "/auth/callback", state) == 303
    assert launch("https://evil.example/auth/callback", state) == 400 and launch(PUBLIC + "/auth/callback", "short") == 400


# ---------------- assignments and names from the scheduler ----------------
def test_assignments_decide_what_an_annotator_sees(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    sign_in(app, st, "u3")
    rows = {r["id"]: r for r in app.get("/api/annotate/sessions").json()}
    assert set(rows) == {"S1", "S2"}                                  # a1 -> S1 (sessionId r1), a2 -> S2 (r2)
    assert rows["S1"]["assignment"]["id"] == "a1" and rows["S1"]["assignment"]["due"] == "2020-01-01"
    sign_in(app, st, "u4")
    assert set(r["id"] for r in app.get("/api/annotate/sessions").json()) == {"S2"}
    assert app.get("/api/annotate/s/S1").status_code == 404


def test_people_who_spoke_are_still_kept_out(tmp_path, rec):
    st = stub(ASSIGN + [{"id": "a9", "sessionId": "r1", "userId": "u1", "role": "SECOND", "status": "ASSIGNED"}])
    st.app.state.users["u1"]["role"] = "ANNOTATOR"                    # even assigned, and even an annotator, u1 spoke in S1
    app, st, _ = world(tmp_path, rec, st)
    sign_in(app, st, "u1")
    assert app.get("/api/annotate/s/S1").status_code == 403
    assert app.get("/api/annotate/sessions").json() == []


def test_names_come_from_the_scheduler_and_only_admins_see_them(tmp_path, rec):
    app, st, _ = world(tmp_path, rec)
    sign_in(app, st, "boss")
    assert [t["speaker"] for t in app.get("/api/annotate/s/S1").json()["tracks"]] == ["Aiko Tanaka", "Ben Ito"]
    sign_in(app, st, "u3")
    assert [t["speaker"] for t in app.get("/api/annotate/s/S1").json()["tracks"]] == ["spk1", "spk2"]


def test_a_cancelled_or_unplaceable_assignment_is_dropped():
    folders = {"r1": "S1"}
    ok = {"id": "a", "sessionId": "r1", "userId": "u", "role": "SECOND", "dueAt": "2026-12-31T00:00:00Z", "pilotId": "P1"}
    assert sc.to_local(ok, folders) == {"id": "a", "session": "S1", "user": "u", "role": "second", "pilot_id": "P1", "due": "2026-12-31"}
    assert sc.to_local({**ok, "status": "CANCELLED"}, folders) is None
    assert sc.to_local({**ok, "sessionId": "unknown"}, folders) is None
    assert sc.to_local({**ok, "role": "BOSS"}, folders) is None


def test_the_last_answer_survives_an_outage_and_a_restart(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    assert len(serve.dir.assignments) == 3
    st.app.state.fail = 503
    assert serve.dir.refresh() is False and serve.dir.error
    assert len(serve.dir.assignments) == 3                            # kept
    again = sc.SchedulerDirectory(sc.Client(transport(st)), rec, tmp_path / "state", background=False)   # restarted while it is down
    assert len(again.assignments) == 3 and again.users["u3"]["name"] == "Chie"


def test_no_assignments_means_no_recordings_not_every_recording(tmp_path, rec):
    """An empty list (nothing assigned yet, all cancelled, or the first fetch failed with no cache) must not open the recordings."""
    st = stub([])
    app, _, serve = world(tmp_path, rec, st)
    assert serve.dir.assignments == [] and serve.dir.enforced
    sign_in(app, st, "u4")
    assert app.get("/api/annotate/sessions").json() == []
    assert app.get("/api/annotate/s/S2").status_code == 404
    assert app.get("/api/annotate/s/S2/audio/spk1").status_code == 404
    me = app.get("/auth/me").json()["code"]                                    # their id: the code comes with their first assignment
    assert me == "u4" and app.put("/api/annotate/s/S2/transcript", json={"rev": 0, "segments": [seg()], "as": me}).status_code == 404
    boss = TestClient(annotate.make_serve_app(rec, serve), follow_redirects=False, base_url=PUBLIC)
    sign_in(boss, st, "boss")
    assert {x["id"] for x in boss.get("/api/annotate/sessions").json()} == {"S1", "S2"}     # an admin still sees everything


def test_a_first_fetch_that_fails_does_not_open_the_recordings(tmp_path, rec):
    st = stub()
    st.app.state.fail = 503                                                  # down at start-up, and no cache yet
    app, _, serve = world(tmp_path, rec, st)
    assert serve.dir.error and serve.dir.assignments == []
    st.app.state.fail = 0
    sign_in(app, st, "u4")
    assert app.get("/api/annotate/s/S2").status_code == 404


def test_an_inconsistent_answer_is_not_adopted(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    st.app.state.assignments.append({"id": "a7", "sessionId": "r2", "userId": "u3", "role": "SECOND", "pilotId": "P1"})
    st.app.state.assignments.append({"id": "a8", "sessionId": "r2", "userId": "u3", "role": "PRIMARY", "pilotId": "P1"})
    assert serve.dir.refresh() is False                               # u3 would be primary and second of the same work
    assert {a["id"] for a in serve.dir.assignments} == {"a1", "a2", "a3"}


def test_a_wrong_token_is_an_error_not_an_empty_list(tmp_path, rec):
    st = stub()
    with pytest.raises(OSError):
        sc.Client(transport(st, token="x" * 40)).assignments()


# ---------------- progress ----------------
def save(app, sid="S2", rev=0, texts=("あ", "")):
    segs = [{**seg(1.0 + i, 2.0 + i, t), "id": f"g{i}"} for i, t in enumerate(texts)]
    r = app.put(f"/api/annotate/s/{sid}/transcript", json={"rev": rev, "writer": "w", "segments": segs, "as": "r1"})
    assert r.status_code == 200, r.text
    return r.json()["rev"]


def test_saving_records_progress_and_it_is_reported(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    sign_in(app, st, "u3")
    save(app)
    p = serve.progress.get("a2")
    assert (p["status"], p["segments"], p["done"], p["rev"]) == ("in_progress", 2, 1, 1)
    assert serve.progress.get("a3") == {}                              # u4's assignment is untouched
    serve.progress.flush()
    assert st.app.state.progress == [("a2", {"status": "IN_PROGRESS", "segments": 2, "done": 1, "minutes": 0.0, "rev": 1})]
    assert serve.progress.pending() == []
    serve.progress.flush()
    assert len(st.app.state.progress) == 1                             # nothing new, nothing sent again


def test_an_unchecked_asr_draft_is_not_counted_as_done(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    sign_in(app, st, "u3")
    r = app.put("/api/annotate/s/S2/transcript", json={"rev": 0, "segments": [{**seg(), "asr": True}], "as": "r1"})
    assert r.status_code == 200
    assert serve.progress.get("a2")["done"] == 0


def test_mark_done_and_reopen(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    sign_in(app, st, "u3")
    assert app.post("/api/annotate/s/S2/done", json={"done": True, "as": "r1"}).json() == {"done": True}
    assert serve.progress.get("a2")["status"] == "done"
    save(app)                                                          # more work does not reopen a finished assignment
    assert serve.progress.get("a2")["status"] == "done"
    assert app.get("/api/annotate/s/S2").json()["assignment"]["status"] == "done"
    app.post("/api/annotate/s/S2/done", json={"done": False, "as": "r1"})
    assert serve.progress.get("a2")["status"] == "in_progress"
    sign_in(app, st, "u4")
    assert app.post("/api/annotate/s/S1/done", json={"done": True, "as": "r2"}).status_code == 404     # not theirs
    assert app.post("/api/annotate/s/S1/done", json={"done": True, "as": "r1"}).json()["detail"]["reason"] == "other_user"   # r1's page, still open


def test_progress_is_kept_and_retried_while_the_scheduler_is_down(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    sign_in(app, st, "u3")
    save(app)
    st.app.state.fail = 503
    serve.progress.flush()
    assert st.app.state.progress == [] and len(serve.progress.pending()) == 1 and serve.progress.get("a2")["error"] == 503
    st.app.state.fail = 0
    serve.progress.flush()
    assert len(st.app.state.progress) == 1 and serve.progress.pending() == []


def test_a_refused_report_is_not_retried_until_something_changes(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    sign_in(app, st, "u3")
    save(app)
    st.app.state.fail = 409
    serve.progress.flush()
    assert serve.progress.get("a2")["conflict"] is True and serve.progress.pending() == []
    st.app.state.fail = 0
    serve.progress.flush()
    assert st.app.state.progress == []                                # still not sent: the scheduler said no
    save(app, rev=1, texts=("あ", "い"))                               # new work is worth another try
    assert serve.progress.get("a2")["conflict"] is False and len(serve.progress.pending()) == 1
    serve.progress.flush()
    assert [b["done"] for _, b in st.app.state.progress] == [2]


def test_without_a_scheduler_progress_is_only_kept_here(tmp_path, rec):
    p = Progress(tmp_path / "s", None)
    p.record({"id": "a1", "user": "u"}, segments=3, done=1, rev=2)
    assert p.get("a1")["status"] == "in_progress" and p.pending()      # waiting, harmlessly
    p.flush()                                                           # no client: nothing happens
    assert (tmp_path / "s" / "progress.json").is_file()


def test_pilot_minutes_are_counted_once_per_block(tmp_path):
    sdir, pdir, pil, vad = build(tmp_path)
    users = [{"id": "u3", "name": "Chie", "role": "ANNOTATOR", "code": "r1"}]
    scheduled(sdir, ("pa", "pb"))
    meta = json.loads((sdir / "session.json").read_text())
    st = TestClient(make_app(users, [{"id": "a1", "sessionId": "r1", "userId": "u3", "role": "PRIMARY", "pilotId": "P1"}], TOKEN, SECRET, PUBLIC), follow_redirects=False)
    state = tmp_path / "state"
    directory = sc.SchedulerDirectory(sc.Client(transport(st)), sdir.parent, state, background=False)
    auth = SchedulerAuth(sc.Settings("http://sched.local", TOKEN, SECRET), PUBLIC, directory=directory)
    serve = Serve(auth, directory, tmp_path / "PILOT", Progress(state, None))
    app = TestClient(annotate.make_serve_app(sdir.parent, serve), follow_redirects=False, base_url=PUBLIC)
    sign_in(app, st, "u3")
    for _ in range(2):                                                  # the page retries a block with the same key
        assert app.post("/api/pilot/s/S1/timelog", json={"task": "transcription", "minutes": 7.5, "key": "k1", "as": "r1"}).status_code == 200
    assert serve.progress.get("a1")["minutes"] == 7.5
    assert app.post("/api/pilot/s/S1/timelog", json={"task": "qa", "minutes": 2, "key": "k2", "as": "r1"}).status_code == 200
    assert serve.progress.get("a1")["minutes"] == 9.5


# ---------------- the admin report ----------------
def test_the_report_is_for_admins_and_marks_overdue(tmp_path, rec):
    app, st, serve = world(tmp_path, rec)
    sign_in(app, st, "u3")
    save(app)
    assert app.get("/api/annotate/report").status_code == 403 and app.get("/annotate/report").status_code == 403
    sign_in(app, st, "boss")
    rep = app.get("/api/annotate/report").json()
    rows = {r["id"]: r for r in rep["rows"]}
    assert set(rows) == {"a1", "a2", "a3"}
    assert rows["a1"]["overdue"] is True and rows["a1"]["name"] == "Chie" and rows["a1"]["status"] == "assigned"
    assert (rows["a2"]["status"], rows["a2"]["done"], rows["a2"]["segments"], rows["a2"]["reported"]) == ("in_progress", 1, 2, False)
    serve.progress.flush()
    assert {r["id"]: r for r in app.get("/api/annotate/report").json()["rows"]}["a2"]["reported"] is True
    assert app.get("/annotate/report").status_code == 200
    assert [r["id"] for r in rep["rows"]][0] == "a1"                  # unfinished and due first


# ---------------- settings ----------------
def test_settings_need_https_and_two_different_long_secrets(tmp_path):
    env = {"ANNOTATOR_SCHEDULE_URL": "https://sched.example", "ANNOTATOR_API_TOKEN": TOKEN, "ANNOTATOR_AUTH_SECRET": SECRET}
    s = sc.load_settings(tmp_path, env)
    assert s.url == "https://sched.example" and TOKEN not in repr(s)
    assert sc.load_settings(tmp_path, {**env, "ANNOTATOR_SCHEDULE_URL": "http://localhost:3000"}).url == "http://localhost:3000"
    for bad in ({"ANNOTATOR_SCHEDULE_URL": "http://sched.example"}, {"ANNOTATOR_API_TOKEN": "short"},
                {"ANNOTATOR_AUTH_SECRET": TOKEN}, {"ANNOTATOR_SCHEDULE_URL": "ftp://x"}):
        with pytest.raises(SystemExit):
            sc.load_settings(tmp_path, {**env, **bad})
    assert sc.load_settings(tmp_path, {}) is None


def test_scheduler_json_must_be_private(tmp_path):
    f = tmp_path / "scheduler.json"
    f.write_text(json.dumps({"url": "https://sched.example", "token": TOKEN, "secret": SECRET}))
    f.chmod(0o644)
    with pytest.raises(SystemExit, match="readable by others"):
        sc.load_settings(tmp_path, {})
    f.chmod(0o600)
    assert sc.load_settings(tmp_path, {}).secret == SECRET


def test_the_scheduler_client_never_follows_a_redirect():
    assert sc.NoRedirect().redirect_request() is None


# ---------------- signing in through the scheduler, assignments from a file ----------------
def test_the_scheduler_as_it_is_today_with_an_assignments_file(tmp_path, rec):
    """Only the sign-in exists there so far. Its token knows the person's id and name, not their annotator code: the file does."""
    st = stub(api=False)
    (tmp_path / "assign.json").write_text(json.dumps({"users": {"u3": {"code": "r1", "name": "Chie from the file"}},
                                                      "assignments": [{"id": "a1", "session": "S2", "user": "r1"}, {"id": "a2", "session": "S1", "user": "u1"}]}))
    d = Directory.load(tmp_path / "assign.json")
    serve = Serve(SchedulerAuth(sc.Settings("http://sched.local", "", SECRET), PUBLIC, directory=d), d, None, Progress(tmp_path / "state"))
    app = TestClient(annotate.make_serve_app(rec, serve), follow_redirects=False, base_url=PUBLIC)
    sign_in(app, st, "u3")
    me = app.get("/auth/me").json()
    assert (me["id"], me["code"], me["name"]) == ("u3", "r1", "Chie from the file")
    assert [s["id"] for s in app.get("/api/annotate/sessions").json()] == ["S2"]
    save(app)
    assert (rec / "S2" / "aligned" / "transcript_r1.json").is_file() and serve.progress.get("a1")["status"] == "in_progress"
    assert app.get("/api/annotate/s/S2").json()["as"] == "r1"
    assert [w.split(":")[0] for w in serve.warnings(rec)] == ["Assignment a2 (S1 for u1)"]          # u1 spoke in S1


def test_a_sign_in_leads_back_to_the_page_asked_for_and_nowhere_else(tmp_path, rec):
    app, st, _ = world(tmp_path, rec)
    for nxt, ends in [("/annotate?s=S2", "/annotate?s=S2"), ("/annotate/report", "/annotate/report"), ("/annotate?s=%E4%BC%9A", "/annotate?s=%E4%BC%9A"),
                      ("https://evil.example/", "/annotate"), ("//evil.example/annotate", "/annotate"), ("/annotate\\@evil.example", "/annotate"), ("/auth/logout", "/annotate"), ("", "/annotate")]:
        r = app.get("/auth/login", params={"next": nxt})
        q = parse_qs(urlsplit(r.headers["location"]).query)
        cb = urlsplit(st.get("/annotator/launch", params={"return": q["return"][0], "state": q["state"][0], "as": "u3"}).headers["location"])
        assert app.get(f"/auth/callback?{cb.query}").headers["location"] == ends, nxt


def test_the_token_is_for_our_origin_as_the_scheduler_writes_it(tmp_path, rec):
    auth = SchedulerAuth(sc.Settings("http://sched.local", TOKEN, SECRET), "https://Annotate.Example:443/")
    assert auth.verifier.verify(jwtlite.sign(claims(aud="https://annotate.example"), SECRET), "n1")["sub"] == "u3"


# ---------------- answers that are not the scheduler's ----------------
@pytest.mark.parametrize("answer, status", [
    (b"HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\n<html></html>", 502),             # a captive portal, a proxy's own page
    (b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n[]", 502),
    (b"HTTP/1.1 503 Down\r\nContent-Length: 0\r\n\r\n", 503),
    (b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{\"ok\"", None),                 # cut off half way
    (b"SSH-2.0-OpenSSH_9.6\r\n", None), (b"", None),
])
def test_whatever_answers_at_the_schedulers_address_is_no_crash(answer, status):
    import socket
    import threading
    srv = socket.create_server(("127.0.0.1", 0))

    def serve_one():
        c, _ = srv.accept()
        c.recv(65536)
        c.sendall(answer)
        c.close()
    threading.Thread(target=serve_one, daemon=True).start()
    call = sc.urllib_transport(sc.Settings(f"http://127.0.0.1:{srv.getsockname()[1]}", TOKEN, SECRET))
    if status is None:
        with pytest.raises(OSError):       # what Client and Progress take as "not reached: try again later"
            call("GET", "/api/annotator/assignments")
    else:
        assert call("GET", "/api/annotator/assignments") == (status, {})
    srv.close()


def test_a_scheduler_without_the_assignments_address_says_what_to_do(tmp_path, rec):
    d = sc.SchedulerDirectory(sc.Client(transport(stub(api=False))), rec, tmp_path / "state", background=False)
    assert "--assignments FILE" in d.error and d.assignments == [] and d.enforced


def test_the_api_token_is_only_needed_for_the_schedulers_assignments(tmp_path):
    env = {"ANNOTATOR_SCHEDULE_URL": "https://sched.example", "ANNOTATOR_AUTH_SECRET": SECRET}
    assert sc.load_settings(tmp_path, env, need_token=False).secret == SECRET
    with pytest.raises(SystemExit, match="API token"):
        sc.load_settings(tmp_path, env)
    with pytest.raises(SystemExit, match="different"):
        sc.load_settings(tmp_path, {**env, "ANNOTATOR_API_TOKEN": SECRET}, need_token=False)


# ---------------- the progress file ----------------
def test_a_damaged_progress_file_repairs_itself(tmp_path):
    p = Progress(tmp_path)
    for n in range(1, 4):
        p.record({"id": "a1", "user": "r1"}, segments=10, done=n)
    p.path.write_text("{ cut off")
    assert p.get("a1")["done"] == 2                                               # the newest backup
    p.record({"id": "a1", "user": "r1"}, segments=10, done=4)
    assert p.get("a1")["done"] == 4 and len(list(tmp_path.glob("progress.json.corrupt-*"))) == 1
    for f in tmp_path.glob("progress.json*"):
        f.write_text('{"a1": {"status": "finished"}}')                            # no usable backup either: the counts start again
    p.record({"id": "a2", "user": "r1"}, segments=3, done=1)
    assert p.all().keys() == {"a2"}


def test_work_done_while_a_refusal_was_on_its_way_is_still_sent(tmp_path):
    calls = []

    class Slow:
        def progress(self, aid, body):
            calls.append(body["done"])
            if len(calls) == 1:
                p.record({"id": "a1", "user": "r1"}, segments=10, done=5)         # an autosave between the question and the answer
                return 409
            return 200
    p = Progress(tmp_path, Slow())
    p.record({"id": "a1", "user": "r1"}, segments=10, done=1)
    p.flush()
    assert not p.get("a1")["conflict"] and len(p.pending()) == 1
    p.flush()
    assert calls == [1, 5] and p.pending() == []
