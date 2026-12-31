"""The file layer: permissions, kept earlier states, going back to one, locks between processes."""
from __future__ import annotations

import gzip
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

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


# ---------------- backups ----------------
def test_a_backup_that_does_not_fit_on_the_disk_costs_no_other(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    baks = lambda: [json.loads(b.read_text())["n"] for b in fsio.backup_files(p)]
    copy = shutil.copy2

    def full(src, dst):
        Path(dst).write_text('{"n"')
        raise OSError("disk full")
    put(p, n=1)
    monkeypatch.setattr(fsio.shutil, "copy2", full)
    with pytest.raises(OSError, match="disk full"):
        put(p, n=2)
    assert baks() == [] and json.loads(p.read_text()) == {"n": 1}                        # the very first backup: nothing half-written stays
    monkeypatch.setattr(fsio.shutil, "copy2", copy)
    for n in range(2, 6):
        put(p, n=n)
    assert baks() == [4, 3, 2]
    monkeypatch.setattr(fsio.shutil, "copy2", full)
    for _ in range(5):                                                                   # the page tries again and again
        with pytest.raises(OSError, match="disk full"):
            put(p, n=6)
        assert baks() == [4, 3] and json.loads(p.read_text()) == {"n": 5}                # the oldest made room
    monkeypatch.setattr(fsio.shutil, "copy2", copy)
    put(p, n=6)
    assert baks() == [5, 4, 3] and not list(tmp_path.glob("*.tmp"))
    (tmp_path / "a.json.bak1").unlink()
    put(p, n=7)
    assert baks() == [6, 4, 3]                                                           # a free place: none has to go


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


def test_a_clock_that_ran_ahead_does_not_fill_the_history_with_the_last_minutes(tmp_path, monkeypatch):
    """The last state saved under a wrong clock is kept at the first save after the correction: its name is a day ahead, but it was kept now."""
    p = tmp_path / "a.json"
    now = [time.time() - 86400]
    replace = os.replace

    def stamped(src, dst):                                  # files get the time of the test's own clock
        replace(src, dst)
        os.utime(dst, (now[0], now[0]))
    monkeypatch.setattr(fsio.os, "replace", stamped)
    monkeypatch.setattr(fsio, "time", SimpleNamespace(time=lambda: now[0]))
    now[0] += 86400
    put(p, history=True, n=0)                               # a day ahead
    now[0] -= 86400
    start = now[0]
    for n in range(1, 181):                                 # three hours of work, a save every minute
        now[0] = start + n * 60
        put(p, history=True, n=n)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [0, *range(160, 0, -20)]


def own_clock(monkeypatch, disk=0):
    """The time is `now[0]`, and the disk stamps the versions it writes with its own, `disk` seconds ahead."""
    now, write = [1.8e9], Path.write_bytes

    def stamped(path, data):
        write(path, data)
        os.utime(path, (now[0] + disk,) * 2)
    monkeypatch.setattr(fsio, "time", SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(Path, "write_bytes", stamped)
    return now


def test_the_hours_a_wrong_clock_had_already_shown_are_kept_when_they_come_round(tmp_path, monkeypatch):
    """Three hours of work with the clock nine hours ahead (Japanese time read as UTC); then it is put right, and the day goes on."""
    p = tmp_path / "a.json"
    now = own_clock(monkeypatch)
    start = now[0]

    def work(minutes, ahead=0):
        for m in minutes:
            now[0] = start + (m + ahead) * 60
            put(p, history=True, m=m)
            os.utime(p, (now[0], now[0]))
    work(range(0, 180), ahead=9 * 60)
    work(range(180, 15 * 60, 2))
    kept = sorted(fsio.read_version(v)["m"] for v in fsio.versions(p))
    assert max(b - a for a, b in zip(kept, kept[1:])) <= 22 and kept[-1] >= 15 * 60 - 24


@pytest.mark.parametrize("ahead", [-1200, 0, 300, 1200])
def test_a_file_server_with_another_clock_changes_nothing(tmp_path, monkeypatch, ahead):
    p = tmp_path / "a.json"
    now = own_clock(monkeypatch, disk=ahead)
    for m in range(180):
        now[0] += 60
        put(p, history=True, m=m)
        os.utime(p, (now[0] + ahead,) * 2)
    assert [fsio.read_version(v)["m"] for v in fsio.versions(p)] == list(range(160, -1, -20))


def test_a_version_that_vanishes_or_cannot_be_stamped_does_not_stop_the_history(tmp_path, monkeypatch):
    """Another process has just thinned the versions out, or the file belongs to somebody else."""
    p = tmp_path / "a.json"
    put(p, n=1)
    put(p, history=True, n=2)
    v = fsio.versions(p)[0]
    age(v, -86400)                                          # kept while the clock ran ahead
    gone, listed = v.with_name("20260101-000000.json.gz"), fsio.versions
    monkeypatch.setattr(fsio, "versions", lambda path: [*listed(path), gone])
    utime = os.utime

    def not_ours(path, *a, **kw):
        if Path(path) == v:
            raise PermissionError("not the owner")
        utime(path, *a, **kw)
    monkeypatch.setattr(fsio.os, "utime", not_ours)
    put(p, history=True, n=3)
    assert [fsio.read_version(x)["n"] for x in listed(p)] == [2, 1]


def test_now_keeps_the_state_whatever_its_age_and_no_history_keeps_nothing(tmp_path):
    p = tmp_path / "a.json"
    put(p, n=1)
    put(p, n=2)
    assert fsio.versions(p) == [] and not (tmp_path / ".history").exists()
    put(p, history=True, n=3)
    put(p, history="now", n=4)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [3, 2]


def in_one_second(path, monkeypatch):
    """Every state of `path` from now on is from the same second, each a little newer: fast saves, whatever the test's own speed."""
    replace, t = os.replace, [int(time.time()) - 5]

    def stamped(src, dst):
        replace(src, dst)
        if Path(dst) == path:
            t[0] += 0.01
            os.utime(path, (t[0], t[0]))
    monkeypatch.setattr(fsio.os, "replace", stamped)


def test_states_of_the_same_second_all_stay_and_in_order(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    in_one_second(p, monkeypatch)
    for n in range(1, 13):
        put(p, history="now", n=n)
    kept = fsio.versions(p)
    assert [fsio.read_version(v)["n"] for v in kept] == list(range(11, 0, -1))       # -10 is newer than -2, and both than the first
    names = [fsio.version_name(v) for v in kept]
    assert len({v[:15] for v in names}) == 1 and names[-1] == names[0][:15] and names[0].endswith("-11")
    for v, n in zip(names, range(11, 0, -1)):                                        # each can be asked for by its name
        fsio.restore(p, v)
        assert json.loads(p.read_text())["n"] == n


def test_thinning_goes_by_the_order_within_a_second_too(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    in_one_second(p, monkeypatch)
    monkeypatch.setattr(fsio, "HISTORY_ALL", 3)
    for n in range(1, 13):
        put(p, history="now", n=n)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [11, 10, 9]      # the numbers go on: no name is used again


def test_one_state_is_kept_once_however_often_the_save_after_it_fails(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    put(p, n=1)
    replace = os.replace

    def full(src, dst):
        if Path(dst) == p:
            raise OSError("disk full")
        replace(src, dst)
    monkeypatch.setattr(fsio.os, "replace", full)
    for _ in range(3):
        with pytest.raises(OSError, match="disk full"):
            put(p, history="now", n=2)
        (tmp_path / "a.json.bak1").unlink()                 # with it the retry would not come as far as the history
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [1]


def test_a_kept_state_is_never_overwritten_by_another_process(tmp_path, monkeypatch):
    """The server saves while --restore runs: one of them lists the versions, the other keeps one, the first goes on."""
    p = tmp_path / "a.json"
    in_one_second(p, monkeypatch)
    put(p, n=1)
    put(p, history="now", n=2)
    stale, listed = fsio.versions(p), fsio.versions
    put(p, history="now", n=3)
    first = [stale]
    monkeypatch.setattr(fsio, "versions", lambda path: first.pop() if first else listed(path))
    put(p, history="now", n=4)
    assert [fsio.read_version(v)["n"] for v in listed(p)] == [3, 2, 1]
    second = fsio.version_name(stale[0])
    busy = stale[0].with_name(f"{second}-4.json.gz.tmp")                              # the other one is writing this one just now
    busy.write_bytes(b"half")
    put(p, history="now", n=5)
    assert fsio.version_name(listed(p)[0]) == f"{second}-5" and busy.read_bytes() == b"half"
    assert [fsio.read_version(v)["n"] for v in listed(p)] == [4, 3, 2, 1]


def test_a_state_that_does_not_fit_on_the_disk_leaves_nothing_behind(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    put(p, n=1)
    write = Path.write_bytes

    def full(path, data):
        write(path, data[:5])
        raise OSError("disk full")
    monkeypatch.setattr(Path, "write_bytes", full)
    put(p, history="now", n=2)
    assert json.loads(p.read_text()) == {"n": 2} and list((tmp_path / ".history" / "a.json").iterdir()) == []


def test_somebody_elses_file_in_the_history_does_not_stop_a_save(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    in_one_second(p, monkeypatch)
    put(p, n=1)
    put(p, history="now", n=2)
    first = fsio.versions(p)[0]
    for name in (f"{fsio.version_name(first)}-copy", "notes"):
        first.with_name(f"{name}.json.gz").write_bytes(first.read_bytes())
    put(p, history="now", n=3)
    names = [fsio.version_name(v) for v in fsio.versions(p) if v.name.startswith(fsio.version_name(first))]
    assert json.loads(p.read_text()) == {"n": 3} and names == [f"{fsio.version_name(first)}{x}" for x in ("-2", "", "-copy")]


def test_the_first_save_after_a_recovery_keeps_the_state_before_it_too(tmp_path):
    p = tmp_path / "a.json"
    for n in range(1, 4):
        put(p, history=True, n=n)
    p.write_text("{ cut off")
    fsio.recover(p)                                         # .bak1 and the file are the same now
    put(p, history="now", n=4)
    assert [fsio.read_version(v)["n"] for v in fsio.versions(p)] == [2, 1]
    assert [json.loads(b.read_text())["n"] for b in fsio.backup_files(p)] == [2, 1]      # and the backups hold it once


def test_a_damaged_version_neither_stops_a_save_nor_hides_a_state(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    in_one_second(p, monkeypatch)
    put(p, n=1)
    put(p, history="now", n=2)
    first = fsio.versions(p)[0]
    whole = first.read_bytes()
    for n, bad in enumerate((b"", b"not gzip", whole[:-4], whole[:10] + b"\xff" * 9), 3):      # the last one: zlib.error, not an OSError
        fsio.versions(p)[0].write_bytes(bad)
        with pytest.raises(fsio.Unreadable, match="cannot be read"):
            fsio.read_version(fsio.versions(p)[0])
        put(p, history="now", n=n)
        assert json.loads(p.read_text()) == {"n": n} and fsio.read_version(fsio.versions(p)[0])["n"] == n - 1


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
    assert older[-1][:8] in {f"{now - timedelta(days=fsio.HISTORY_DAYS + k):%Y%m%d}" for k in (-1, 0, 1)}  # and nothing older (1: summer time, -1: midnight just now)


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
