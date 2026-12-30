"""The file layer: permissions, kept earlier states, going back to one, locks between processes."""
from __future__ import annotations

import gzip
import json
import os
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tools import fsio

ROOT = Path(__file__).resolve().parent.parent


def put(path, history=False, **doc):
    fsio.write_atomic(path, json.dumps(doc), backup=True, history=history)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def age(path, seconds):
    t = path.stat().st_mtime - seconds
    os.utime(path, (t, t))


# ---------------- permissions ----------------
@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_a_file_keeps_its_permissions_and_a_new_one_is_an_ordinary_file(tmp_path):
    p = tmp_path / "transcript.json"
    put(p, n=1)
    plain = tmp_path / "plain"
    plain.write_text("")
    assert mode(p) == mode(plain)            # mkstemp's own 0600 would keep the rest of the lab out of a finished transcript
    p.chmod(0o640)
    put(p, n=2)
    assert mode(p) == 0o640
    fsio.write_atomic(tmp_path / "secret.json", "{}", mode=0o600)
    assert mode(tmp_path / "secret.json") == 0o600


# ---------------- unreadable: damaged, or only out of reach ----------------
def test_unreadable_says_whether_the_content_is_at_fault(tmp_path):
    p = tmp_path / "a.json"
    for text in ("{", "[1]", '{"a": 1'):
        p.write_text(text)
        with pytest.raises(fsio.Unreadable) as e:
            fsio.read_doc(p)
        assert e.value.damaged, text
    p.write_bytes(b'\xff\xfe{"a": 1}')
    with pytest.raises(fsio.Unreadable) as e:
        fsio.read_doc(p)
    assert e.value.damaged
    d = tmp_path / "b.json"
    d.mkdir()                                # reading it is an OSError, like a lost network disk or missing permissions
    with pytest.raises(fsio.Unreadable) as e:
        fsio.read_doc(d)
    assert not e.value.damaged


def test_two_files_put_aside_in_the_same_second_both_stay(tmp_path):
    names = []
    for text in ("one", "two", "three"):
        p = tmp_path / "a.json"
        p.write_text(text)
        names.append(fsio.set_aside(p))
    assert len(set(names)) == 3 and [n.read_text() for n in names] == ["one", "two", "three"]


# ---------------- earlier states ----------------
def test_an_earlier_state_is_kept_every_twenty_minutes_of_work(tmp_path):
    p = tmp_path / "a.json"
    put(p, history=True, n=1)
    put(p, history=True, n=2)                               # the state before the second save: the first one kept
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [1]
    for n in range(3, 9):                                   # more typing: only the .bak files turn over
        put(p, history=True, n=n)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [1]
    age(p, -1)                                              # (another second, another name)
    age(fsio.versions(p)[0], fsio.HISTORY_EVERY + 1)
    put(p, history=True, n=9)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [8, 1]


def test_a_clock_that_was_wrong_for_a_while_does_not_stop_the_history(tmp_path):
    p = tmp_path / "a.json"
    put(p, history=True, n=1)
    put(p, history=True, n=2)
    year = 365 * 86400
    first = fsio.versions(p)[0]                             # kept while the clock was a year ahead, and it still sorts as the newest
    first = first.rename(first.with_name(f"{datetime.now() + timedelta(seconds=year):{fsio.STAMP}}.json.gz"))
    age(first, -year)
    for n in (3, 4, 5):
        put(p, history=True, n=n)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [1, 2]                              # one new state, and not one per save


def test_now_keeps_the_state_whatever_its_age_and_no_history_keeps_nothing(tmp_path):
    p = tmp_path / "a.json"
    put(p, n=1)
    put(p, n=2)
    assert fsio.versions(p) == [] and not (tmp_path / ".history").exists()
    put(p, history=True, n=3)
    age(p, -1)
    put(p, history="now", n=4)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [3, 2]


def test_a_full_history_keeps_the_newest_and_one_per_day(tmp_path):
    p = tmp_path / "a.json"
    p.write_text("{}")
    d = tmp_path / ".history" / "a.json"
    d.mkdir(parents=True)
    now = datetime.now()
    for days in range(1, 130):
        for hour in (9, 15):                                # two states a day for 129 days
            t = (now - timedelta(days=days)).replace(hour=hour, minute=0, second=0)
            (d / f"{t:%Y%m%d-%H%M%S}.json.gz").write_bytes(gzip.compress(b"{}"))
    fsio.keep_version(p, always=True)
    left = [fsio.version_name(v) for v in fsio.versions(p)]
    assert len(set(left[:fsio.HISTORY_ALL])) == fsio.HISTORY_ALL
    older = left[fsio.HISTORY_ALL:]
    assert len({v[:8] for v in older}) == len(older) and all(v.endswith("-150000") for v in older)   # the last one of each day
    assert older[-1][:8] in {f"{now - timedelta(days=fsio.HISTORY_DAYS + k):%Y%m%d}" for k in (0, 1)}  # and nothing older (1: summer time)


def test_history_that_cannot_be_written_does_not_stop_a_save(tmp_path):
    p = tmp_path / "a.json"
    put(p, n=1)
    (tmp_path / ".history").write_text("in the way")
    put(p, history="now", n=2)
    assert json.loads(p.read_text()) == {"n": 2}


def test_restore_is_newer_than_what_it_replaces_and_nobodys_page(tmp_path):
    p = tmp_path / "a.json"
    put(p, rev=1, text="early", writer="w1", digest="d1")
    put(p, history="now", rev=2, text="late", writer="w1", digest="d2")
    version = fsio.version_name(fsio.versions(p)[0])
    age(p, -2)
    assert "Restored" in fsio.restore(p, version)
    doc = json.loads(p.read_text())
    assert doc["text"] == "early" and doc["rev"] == 3 and not doc["writer"] and not doc["digest"]
    assert [fsio.read_version(v)["text"] for v in fsio.versions(p)] == ["late", "early"]             # and back again, if that was wrong
    with pytest.raises(SystemExit, match="no version"):
        fsio.restore(p, "../../etc/passwd")


def test_restore_over_a_damaged_file_and_from_a_damaged_version(tmp_path):
    p = tmp_path / "a.json"
    put(p, rev=1, text="early")
    put(p, history="now", rev=2, text="late")
    v = fsio.versions(p)[0]
    p.write_text("{ cut off")
    fsio.restore(p, fsio.version_name(v))
    assert json.loads(p.read_text())["text"] == "early"
    assert [q.read_text() for q in tmp_path.glob("a.json.corrupt-*")] == ["{ cut off"]
    v.write_bytes(b"not gzip")
    with pytest.raises(SystemExit, match="cannot be used"):
        fsio.restore(p, fsio.version_name(v))
    assert json.loads(p.read_text())["text"] == "early"


# ---------------- locks ----------------
def test_a_lock_keeps_other_processes_out(tmp_path):
    """Four programs each add 1 to a number forty times; without the lock some of the steps would be lost."""
    p = tmp_path / "n.json"
    p.write_text('{"n": 0}')
    code = ("import json, sys; from pathlib import Path; from tools import fsio; p = Path(sys.argv[1])\n"
            "for _ in range(40):\n"
            "    with fsio.locked(p):\n"
            "        d = fsio.read_doc(p); d['n'] += 1; fsio.write_atomic(p, json.dumps(d))\n")
    runs = [subprocess.Popen([sys.executable, "-c", code, str(p)], cwd=ROOT) for _ in range(4)]
    assert [r.wait(timeout=60) for r in runs] == [0] * 4
    assert json.loads(p.read_text())["n"] == 160


def test_a_lock_can_be_tried_without_waiting(tmp_path):
    a, b = (os.open(tmp_path / "x", os.O_RDWR | os.O_CREAT) for _ in range(2))
    try:
        fsio.lock_fd(a, wait=False)
        t0 = time.monotonic()
        with pytest.raises(OSError):
            fsio.lock_fd(b, wait=False)
        assert time.monotonic() - t0 < 1
    finally:
        os.close(a)
    fsio.lock_fd(b, wait=False)      # free again
    os.close(b)
