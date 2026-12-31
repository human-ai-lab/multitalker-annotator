"""Safe reading and writing of the annotator's own files (transcript.json, work_<annotator>.json, accounts.json, ...).

Four rules, because these files are hours of someone's work:

* A file that does not exist is *new*. A file that exists but cannot be read (cut off, not JSON, wrong shape) is
  *unreadable*: `read_doc` raises `Unreadable` for it, and nothing may save over it.
* Every write goes to a fresh temp file, is flushed to disk and then renamed into place, so a crash never leaves a
  half-written file. Before a document is replaced, the readable old one is kept as `<name>.bak1` (newest) ..
  `<name>.bak3`.
* Those three are only the last few seconds of typing. With `history`, an older state is also kept every HISTORY_EVERY
  seconds of work, in `.history/<name>/<time>.json.gz`, so a mistake noticed the next day can be undone (`versions`, `restore`).
  Different states of the same second all stay: `<time>-2`, `<time>-3`, ...
* Recovery is explicit: `recover(path)` moves the unreadable file aside (`<name>.corrupt-<time>`, never deleted) and
  puts the newest readable backup in its place.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import stat
import tempfile
import time
import zlib
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path

try:
    import fcntl
except ImportError:   # Windows
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None

BACKUPS = 3
HISTORY_EVERY = 20 * 60       # seconds between two kept states of one file
HISTORY_ALL, HISTORY_DAYS = 48, 120   # keep this many of the newest, and before them the last one of each day, for this many days
STAMP = "%Y%m%d-%H%M%S"
STAMP_LEN = len("20260131-235959")
_umask = os.umask(0)          # read once, at import: changing it later would race with other threads
os.umask(_umask)
NEW_MODE = 0o666 & ~_umask    # what an ordinary new file gets


class Unreadable(Exception):
    """A file that exists but cannot be used. `str(e)` says which file, why, and the command that recovers it.
    `damaged`: its content is wrong, so a backup may take its place; False when the system would not let us read it
    (permissions, a lost network disk), where the file itself may be perfectly fine."""

    def __init__(self, message: str, damaged: bool = True):
        super().__init__(message)
        self.damaged = damaged


def read_doc(path: Path, hint: str = "") -> dict | None:
    """The JSON object in `path`; None if there is no such file; `Unreadable` for anything else."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as e:
        raise Unreadable(describe(path, e, hint), damaged=not isinstance(e, OSError))
    try:
        doc = json.loads(text)
    except (ValueError, RecursionError) as e:
        raise Unreadable(describe(path, e, hint))
    if not isinstance(doc, dict):
        raise Unreadable(describe(path, "it is not a JSON object", hint))
    return doc


def describe(path: Path, why, hint: str) -> str:
    backups = [b.name for b in backup_files(path)]
    tail = f" Backups: {', '.join(backups)}." if backups else " There is no backup."
    return (f"{path} exists but cannot be read ({why}). Nothing was changed and nothing will be saved over it.{tail}"
            + (f" {hint}" if hint else ""))


def backup_files(path: Path) -> list[Path]:
    return [b for b in (path.with_name(f"{path.name}.bak{i}") for i in range(1, BACKUPS + 1)) if b.is_file()]


def _readable(path: Path, valid=None) -> bool:
    """Can `path` be used as a document? `valid(doc)` is the caller's own shape check (raises ValueError/TypeError/
    KeyError/AttributeError for a document of the wrong shape): the same one the loader applies, so a backup is only
    ever chosen, kept or declared unnecessary by the rule that decides whether the file opens."""
    try:
        doc = read_doc(path)
        if doc is None:
            return False
        if valid is not None:
            valid(doc)
        return True
    except (Unreadable, ValueError, TypeError, KeyError, AttributeError):
        return False


def write_atomic(path: Path, text: str, backup: bool = False, valid=None, mode: int | None = None, history: bool | str = False) -> None:
    """Write `text` to `path` through a fresh temp file in the same folder (mkstemp: exclusive, never follows a
    planted link), flushed to disk before the rename. With `backup`, a readable old `path` (one that passes `valid`)
    is kept as .bak1 first; with `history` too, also in .history/ when the last one there is old enough ("now": in any case).

    `mode`: the permissions of the new file (0o600 for anything secret). Without it a file keeps the ones it has, and a new
    one gets the usual ones (umask): mkstemp's private 0600 would lock the rest of the lab out of a finished transcript."""
    if mode is None:
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except OSError:
            mode = NEW_MODE
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        if backup and path.is_file() and _readable(path, valid):
            if history:
                keep_version(path, always=history == "now")
            newest = path.with_name(f"{path.name}.bak1")
            if not (newest.is_file() and newest.read_bytes() == path.read_bytes()):   # a retry, or just recovered: it would push good backups out
                _keep_backup(path)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _keep_backup(path: Path) -> None:
    """`path` becomes .bak1, .bak1 becomes .bak2, ... When the copy fails (a full disk) the others move back: the page tries the
    save again and again, and each time would cost one of them. The oldest is gone then: its room is what the copy needs."""
    bak = [path.with_name(f"{path.name}.bak{i}") for i in range(1, BACKUPS + 1)]
    free = next((i for i, b in enumerate(bak) if not b.is_file()), BACKUPS - 1)      # none free: the oldest goes
    for i in range(free, 0, -1):
        os.replace(bak[i - 1], bak[i])
    try:
        shutil.copy2(path, bak[0])
    except BaseException:
        bak[0].unlink(missing_ok=True)       # cut off
        for i in range(free):
            os.replace(bak[i + 1], bak[i])
        raise


def set_aside(path: Path, why: str = "corrupt") -> Path:
    """Move `path` out of the way under a new name (never over an earlier one)."""
    base = f"{path.name}.{why}-{datetime.now():{STAMP}}"
    aside = path.with_name(base)
    n = 1
    while os.path.lexists(aside):
        n += 1
        aside = path.with_name(f"{base}-{n}")
    os.replace(path, aside)
    return aside


def recover(path: Path, valid=None) -> str:
    """Put the newest readable backup in place of an unreadable `path`. Returns what was done (for the user)."""
    if _readable(path, valid):
        return f"{path} is readable: nothing to recover."
    good = next((b for b in backup_files(path) if _readable(b, valid)), None)
    if good is None:
        raise SystemExit(f"{path}: no readable backup to restore"
                         + (f" (looked at {', '.join(b.name for b in backup_files(path))})." if backup_files(path) else ".")
                         + (" There are older versions: see --versions." if versions(path) else ""))
    aside = set_aside(path) if path.exists() else None
    shutil.copy2(good, path)
    return (f"Restored {path.name} from {good.name}." + (f" The unreadable file is kept as {aside.name}." if aside else "")
            + " Work saved after that backup is not in it.")


# ---------------- history: older states of one file ----------------
def _history_dir(path: Path) -> Path:
    return path.parent / ".history" / path.name


def versions(path: Path) -> list[Path]:
    """The kept states of `path`, newest first (named by when each was the current file)."""
    d = _history_dir(path)
    return sorted((f for f in d.glob("*.json.gz") if f.is_file()), key=_when, reverse=True) if d.is_dir() else []


def version_name(f: Path) -> str:
    return f.name.removesuffix(".json.gz")


def _when(f: Path) -> tuple[str, int, str]:
    """What the versions are sorted by: the second, then the number of the state within it (`<time>` is 1, `<time>-2` is 2, ...;
    as text, -10 would come before -2, and -2.json.gz before .json.gz). A name that is not ours is 0."""
    name = version_name(f)
    second, n = name[:STAMP_LEN], name[STAMP_LEN + 1:] or "1"
    return second, int(n) if n.isdecimal() else 0, name


def _unpack(f: Path) -> bytes:
    try:
        return gzip.decompress(f.read_bytes())
    except (EOFError, zlib.error) as e:      # cut off, or damaged inside: neither is an OSError
        raise OSError(str(e)) from e


def read_version(f: Path) -> dict:
    try:
        doc = json.loads(_unpack(f).decode("utf-8"))
    except (OSError, ValueError) as e:
        raise Unreadable(f"{f} cannot be read ({e}).")
    if not isinstance(doc, dict):
        raise Unreadable(f"{f} cannot be read (it is not a JSON object).")
    return doc


def _holds(f: Path, data: bytes) -> bool:
    try:
        return _unpack(f) == data
    except OSError:
        return False


def _last_kept(have: list[Path], now: float) -> float:
    """When a state was last kept. The names do not say it: after a wrong clock or another time zone the first is not the latest.
    One from the future was kept while the clock ran ahead, so before now: it is stamped again, or it would count as just kept, and
    keep the new states out, when that time comes round."""
    last = 0.0
    for f in have:
        with suppress(FileNotFoundError):    # another process has just thinned them out
            t = f.stat().st_mtime
            if t > now + 60:
                t = now - HISTORY_EVERY
                with suppress(OSError):      # not our file
                    os.utime(f, (t, t))
            last = max(last, t)
    return last


def keep_version(path: Path, always: bool = False) -> None:
    """Keep the current state of `path` in .history/, at most one per HISTORY_EVERY (`always`: whatever its age). It is a
    safety net: when it cannot be written (a full disk), the save itself goes on."""
    try:
        now, have = time.time(), versions(path)
        if not always and now - _last_kept(have, now) < HISTORY_EVERY:
            return
        d, st, data = _history_dir(path), path.stat(), path.read_bytes()
        second = f"{datetime.fromtimestamp(st.st_mtime):{STAMP}}"
        same = next((f for f in have if _when(f)[0] == second), None)     # the last state kept of that second
        if same and _holds(same, data):      # this very state, kept when the save after it failed
            return
        n = _when(same)[1] + 1 if same else 1
        d.mkdir(parents=True, exist_ok=True)
        while True:      # --restore may run next to the server, so `have` can be out of date: a name belongs to whoever creates its temp file
            out = d / (second + (f"-{n}" if n > 1 else "") + ".json.gz")
            tmp = out.with_name(out.name + ".tmp")
            n += 1
            try:
                tmp.touch(exist_ok=False)
            except FileExistsError:
                continue
            if not out.exists():
                break
            tmp.unlink()
        try:
            tmp.write_bytes(gzip.compress(data, 6))
            os.chmod(tmp, stat.S_IMODE(st.st_mode))
            with suppress(OSError):
                os.utime(tmp, (now, now))    # our clock, which _last_kept compares it with: a file server has its own
            os.replace(tmp, out)
        except OSError:
            tmp.unlink(missing_ok=True)      # it would hold the name, and the space the save itself needs
            raise
        _thin(versions(path), now)
    except OSError:
        pass


def _thin(files: list[Path], now: float) -> None:
    """Newest first: keep HISTORY_ALL of them, then the last one of each day for HISTORY_DAYS."""
    days = {f.name[:8] for f in files[:HISTORY_ALL]}
    oldest = datetime.fromtimestamp(now - HISTORY_DAYS * 86400).strftime("%Y%m%d")
    for f in files[HISTORY_ALL:]:
        day = f.name[:8]
        if day in days or day < oldest:
            f.unlink(missing_ok=True)
        days.add(day)


def restore(path: Path, version: str, valid=None) -> str:
    """Put a kept state back as `path` (what is there now goes to .history/ first, or aside if it cannot be read). Its
    revision becomes newer than the current one and belongs to no page, so a page still open on the old state is told
    to reload instead of saving over it."""
    f = next((v for v in versions(path) if version_name(v) == version), None)
    if f is None:
        raise SystemExit(f"{path.name} has no version {version!r}. See --versions.")
    try:
        doc = read_version(f)
        if valid is not None:
            valid(doc)
    except (Unreadable, ValueError, TypeError, KeyError, AttributeError) as e:
        raise SystemExit(f"Version {version} of {path.name} cannot be used: {e}")
    rev = 0
    if path.exists():
        if _readable(path, valid):
            rev = int((read_doc(path) or {}).get("rev") or 0)
            keep_version(path, always=True)
        else:
            set_aside(path)
    doc.update(rev=max(rev, int(doc.get("rev") or 0)) + 1, writer="", digest="")
    write_atomic(path, json.dumps(doc, indent=1, ensure_ascii=False), backup=True, valid=valid)
    return f"Restored {path.name} as it was at {version}. The state it replaced is kept too (--versions). Pages open on it have to be reloaded."


# ---------------- locks between processes ----------------
def lock_fd(fd: int, wait: bool = True) -> None:
    """Hold `fd` against other processes until it is closed. OSError when `wait` is off and somebody else holds it."""
    if fcntl:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    elif msvcrt:   # Windows locks bytes, not files: one far past the end, so that the file stays readable. Gives up after 10 s
        os.lseek(fd, 1 << 30, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)


@contextmanager
def locked(path: Path):
    """Keep other processes out of a read-change-write of `path` (the server and the command line change the same files).
    The lock is a file next to it, `.<name>.lock`, because `path` itself is replaced at every write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.with_name(f".{path.name}.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        lock_fd(fd)
        yield
    finally:
        os.close(fd)
