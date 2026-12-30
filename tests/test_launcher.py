"""The command line: going back to earlier work, and the real server process (its address, its health page, stopping)."""
from __future__ import annotations

import http.client
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.conftest import FakeOverlap, make_session
from tests.test_pilot import build, exported, meta_of as pilot_meta, opened, page_save
from tests.test_transcript import save, seg, stored
from tools import accounts, annotate, fsio, pilot as P

ROOT = Path(__file__).resolve().parent.parent


def run(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["annotate", *map(str, args)])
    annotate.main()


# ---------------- earlier work ----------------
def test_everything_deleted_by_mistake_comes_back(session, monkeypatch, capsys):
    rows = [seg("spk1", i, i + 0.5, f"line {i}") for i in range(8)]
    rev = save(session, rows, 0)
    rev = save(session, [seg("spk1", 1, 2, "")], rev)                 # Auto-segment's "replace everything", say; noticed much later
    for n in range(5):
        rev = save(session, [seg("spk1", 1, 2, f"typing {n}")], rev)   # the .bak files hold only the last three of these
    run(monkeypatch, session, "--versions")
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if "8 segments, 8 transcribed" in x)
    run(monkeypatch, session, "--restore", line.split()[0])
    t = stored(session)
    assert [g["text"] for g in t["segments"]] == [f"line {i}" for i in range(8)] and t["rev"] > rev
    assert "line 7" in (session / "aligned" / "transcript.tsv").read_text()                      # the table follows
    with pytest.raises(annotate.HTTPException) as e:                                             # a page still open on the other state
        annotate.save_transcript(session, json.loads((session / "session.json").read_text()), {"rev": rev, "writer": "w", "segments": []})
    assert e.value.status_code == 409 and e.value.detail["reason"] == "changed"


def test_recover_and_versions_reach_an_annotators_own_file(session, monkeypatch, capsys):
    meta = json.loads((session / "session.json").read_text())
    for n in range(3):
        annotate.save_transcript(session, meta, {"rev": n, "segments": [seg("spk1", 1, 2, f"v{n}")]}, "transcript_r1", "r1")
    f = session / "aligned" / "transcript_r1.json"
    f.write_text("{ cut off")
    with pytest.raises(fsio.Unreadable, match="--annotator r1"):      # the message names the command that helps
        annotate.load_transcript(session / "aligned", "transcript_r1")
    run(monkeypatch, session, "--recover", "--annotator", "r1")
    assert json.loads(f.read_text())["segments"][0]["text"] == "v1" and "v1" in f.with_suffix(".tsv").read_text()
    assert not (session / "aligned" / "transcript.json").exists()     # nobody else's file was touched
    run(monkeypatch, session, "--versions", "--annotator", "r1")
    assert "transcript_r1.json: 1 earlier states" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="letters"):
        run(monkeypatch, session, "--recover", "--annotator", "../x")


def test_restoring_the_pilots_work_writes_its_export_again(tmp_path, monkeypatch, capsys):
    sdir, pdir, pil, _ = build(tmp_path)
    segs = opened(sdir, pil)["transcript"]["segments"]
    rev = page_save(sdir, pil, [{**g, "text": "はじめ"} for g in segs], 0)
    page_save(sdir, pil, [{**g, "text": "あと"} for g in segs], rev)
    monkeypatch.setattr(P, "import_corpus", lambda path=None: (FakeOverlap, None))
    where = ("--pilot", tmp_path / "PILOT", "--pilot-id", "P1", "--annotator", "r1")
    run(monkeypatch, sdir, "--restore", fsio.version_name(fsio.versions(pil.work)[0]), *where)
    assert {g["text"] for g in exported(pil)["segments"]} == {"はじめ"}
    assert {g["text"] for g in opened(sdir, pil)["transcript"]["segments"]} == {"はじめ"}
    assert "final.json was written again" in capsys.readouterr().out


def test_earlier_work_needs_a_session_folder(session, monkeypatch):
    for args in ((session.parent, "--versions"), (session.parent, "--recover"), (session, "--versions", "--pilot-id", "P1")):
        with pytest.raises(SystemExit):
            run(monkeypatch, *args)


# ---------------- the real process ----------------
def free_port() -> int:
    """Not one the system would pick: those it also gives to outgoing connections, maybe before the server has started."""
    while True:
        port = random.randrange(20000, 32000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass


@contextmanager
def server(*args):
    port = free_port()
    p = subprocess.Popen([sys.executable, "-m", "tools.annotate", *map(str, args), "--port", str(port), "--no-open"], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    try:
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError:
                assert p.poll() is None, p.stdout.read()
                time.sleep(0.1)
        yield p, port
    finally:
        p.kill()
        p.wait()


def ask(port, path, host="127.0.0.1", method="GET"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, headers={"Host": host})
    r = c.getresponse()
    return r.status, r.read()


def test_the_local_page_answers_this_machine_only_and_stops_when_told(session):
    with server(session) as (p, port):
        assert ask(port, f"/api/annotate/s/{session.name}")[0] == 200
        assert ask(port, "/annotate", host=f"localhost:{port}")[0] == 200
        assert ask(port, "/auth/me") == (204, b"")                                  # nobody to sign in, and no error in the browser's console
        for path in ("/annotate", f"/api/annotate/s/{session.name}", "/static/annotate.js"):
            assert ask(port, path, host="evil.example")[0] == 403, path             # a web page that points its own name at 127.0.0.1
        s = socket.create_connection(("127.0.0.1", port))                           # a paused player holds its download open
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        s.sendall(f"GET /api/annotate/s/{session.name}/audio/spk1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
        assert b"200" in s.recv(100)
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=annotate.GRACE_S + 7)
        assert time.monotonic() - t0 < annotate.GRACE_S + 5
        s.close()


def test_the_shared_server_starts_says_what_is_wrong_and_answers_a_monitor(tmp_path):
    make_session(tmp_path / "rec", "S1")
    accounts.main(["--state", str(tmp_path / "state"), "add", "chie@example.org", "--code", "r1"])
    (tmp_path / "a.json").write_text(json.dumps({"assignments": [{"id": "a1", "session": "S1", "user": "r1"}, {"id": "a2", "session": "S1", "user": "r7"}, {"id": "a3", "session": "S9", "user": "r1"}]}))
    with server(tmp_path / "rec", "--serve", "--auth", "accounts", "--state", tmp_path / "state", "--assignments", tmp_path / "a.json") as (p, port):
        assert ask(port, "/healthz") == (200, b'{"ok":true}')
        assert ask(port, "/annotate")[0] == 307 and ask(port, "/api/annotate/sessions")[0] == 401
        assert ask(port, "/docs")[0] != 200 and ask(port, "/openapi.json")[0] != 200
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=10)[0]
    assert "Assignment a2 (S1 for r7): no account has this id or code." in out
    assert "Assignment a3 (S9 for r1): there is no recording folder of this name." in out and "Assignment a1" not in out


def test_what_the_shared_server_refuses_to_start_with(tmp_path, monkeypatch):
    make_session(tmp_path / "rec", "S1")
    rec, state = tmp_path / "rec", tmp_path / "state"
    base = (rec, "--serve", "--state", state)
    for args, why in [((rec / "S1", "--serve", "--auth", "dev:a"), "recordings folder"), (base, "--auth"), ((*base, "--auth", "accounts"), "create one first"),
                      ((*base, "--auth", "scheduler"), "--public-url"), ((*base, "--auth", "dev:a", "--host", "0.0.0.0"), "loopback"),
                      ((*base, "--auth", "accounts", "--public-url", "http://annotate.lab.example"), "https"),
                      ((*base, "--auth", "accounts", "--public-url", "https://lab.example/annotate"), "without a path"),
                      ((*base, "--auth", "accounts", "--host", "0.0.0.0"), "in the clear"), ((*base, "--auth", "dev:a", "--pilot", tmp_path), "assignments"),
                      ((rec, "--host", "0.0.0.0"), "belong to --serve")]:
        with pytest.raises(SystemExit, match=why):
            run(monkeypatch, *args)
    accounts.main(["--state", str(state), "add", "chie@example.org", "--code", "r1"])
    (state / "accounts.json").write_text('{"users": {"x@example.org": {}}}')
    with pytest.raises(SystemExit, match="cannot be read"):          # damaged accounts: said at once, not at the first sign-in
        run(monkeypatch, *base, "--auth", "accounts")
