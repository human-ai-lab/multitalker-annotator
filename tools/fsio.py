"""Safe reading and writing of the annotator's own files (transcript.json, work_<annotator>.json).

Three rules, because these files are hours of someone's work:

* A file that does not exist is *new*. A file that exists but cannot be read (cut off, not JSON, wrong shape) is
  *unreadable*: `read_doc` raises `Unreadable` for it, and nothing may save over it.
* Every write goes to a fresh temp file, is flushed to disk and then renamed into place, so a crash never leaves a
  half-written file. Before a document is replaced, the readable old one is kept as `<name>.bak1` (newest) ..
  `<name>.bak3`.
* Recovery is explicit: `recover(path)` moves the unreadable file aside (`<name>.corrupt-<time>`, never deleted) and
  puts the newest readable backup in its place.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

BACKUPS = 3


class Unreadable(Exception):
    """A file that exists but cannot be used. `str(e)` says which file, why, and the command that recovers it."""


def read_doc(path: Path, hint: str = "") -> dict | None:
    """The JSON object in `path`; None if there is no such file; `Unreadable` for anything else."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as e:
        raise Unreadable(describe(path, e, hint))
    try:
        doc = json.loads(text)
    except ValueError as e:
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


def write_atomic(path: Path, text: str, backup: bool = False, valid=None) -> None:
    """Write `text` to `path` through a fresh temp file in the same folder (mkstemp: exclusive, never follows a
    planted link), flushed to disk before the rename. With `backup`, a readable old `path` (one that passes `valid`)
    is kept as .bak1 first."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        newest = path.with_name(f"{path.name}.bak1")
        same = newest.is_file() and path.is_file() and newest.read_bytes() == path.read_bytes()
        if backup and path.is_file() and not same and _readable(path, valid):   # not for a retry: it would push good backups out
            for i in range(BACKUPS, 1, -1):
                older = path.with_name(f"{path.name}.bak{i - 1}")
                if older.is_file():
                    os.replace(older, path.with_name(f"{path.name}.bak{i}"))
            shutil.copy2(path, path.with_name(f"{path.name}.bak1"))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def recover(path: Path, valid=None) -> str:
    """Put the newest readable backup in place of an unreadable `path`. Returns what was done (for the user)."""
    if _readable(path, valid):
        return f"{path} is readable: nothing to recover."
    good = next((b for b in backup_files(path) if _readable(b, valid)), None)
    if good is None:
        raise SystemExit(f"{path}: no readable backup to restore"
                         + (f" (looked at {', '.join(b.name for b in backup_files(path))})." if backup_files(path) else "."))
    aside = None
    if path.exists():
        aside = path.with_name(f"{path.name}.corrupt-{datetime.now():%Y%m%d-%H%M%S}")
        os.replace(path, aside)
    shutil.copy2(good, path)
    return (f"Restored {path.name} from {good.name}." + (f" The unreadable file is kept as {aside.name}." if aside else "")
            + " Work saved after that backup is not in it.")
