"""Local accounts for the shared server (`--auth accounts`): email + password, kept in <state>/accounts.json.

    python -m tools.accounts add chie@example.org --name Chie --code r1 [--role admin] [--id <scheduler user id>] [--also ABC]
    python -m tools.accounts passwd chie@example.org        # a new temporary password, shown once
    python -m tools.accounts edit chie@example.org [--name N] [--role admin|annotator] [--id ID] [--also ABC,DEF]
    python -m tools.accounts list | remove EMAIL            # (--state DIR for another state folder; default ./.annotator)

`add` and `passwd` print a temporary password the person must change at their first sign-in (or `--prompt` to type one
yourself). Passwords are stored only as scrypt hashes, so nobody, the server included, can read one back; a forgotten
password is replaced through an emailed one-time link (tools.auth) or by `passwd`.

The file (and the reset tokens in it, stored as hashes) is written through tools.fsio, mode 600, under a lock: this
command and a running server may change it at the same time. `id` is what session.json's speaker_id /
schedule.participants hold for this person, so the conflict-of-interest rule can match them; it defaults to the code.
`also` are further ids they were recorded under (the three-letter participant ID of a recording started by hand). The
code cannot be changed: it is in the names of their files. Everything here is local: no network, no scheduler.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from tools import fsio
from tools.auth import CODE_RE, ID_RE, ROLES

EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
MIN_PASSWORD = 10
RESET_TTL = 30 * 60
SCRYPT_N = 2 ** 15
DEFAULT_STATE = Path(".annotator")


def norm_email(email: str) -> str:
    e = str(email or "").strip().lower()
    if not EMAIL_RE.fullmatch(e) or len(e) > 254:
        raise ValueError("that is not an email address")
    return e


def check_password(pw: str, email: str = "") -> None:
    if len(pw) < MIN_PASSWORD:
        raise ValueError(f"use at least {MIN_PASSWORD} characters")
    if len(pw) > 256:
        raise ValueError("too long")
    if email and pw.lower() == email.lower():
        raise ValueError("the password cannot be the email address")


def hash_password(pw: str, n: int = SCRYPT_N) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=n, r=8, p=1, maxmem=128 * 1024 * 1024, dklen=32)
    return f"scrypt${n}${salt.hex()}${h.hex()}"


def verify_hash(pw: str, stored: str) -> bool:
    try:
        _, n, salt, h = stored.split("$")
        got = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=int(n), r=8, p=1, maxmem=128 * 1024 * 1024, dklen=32)
        return hmac.compare_digest(got, bytes.fromhex(h))
    except (ValueError, TypeError):
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def parse_accounts(doc: dict) -> dict:
    """accounts.json with its two tables; ValueError (or TypeError, KeyError) if its shape is wrong."""
    doc.setdefault("users", {})
    doc.setdefault("resets", {})
    if not isinstance(doc["users"], dict) or not isinstance(doc["resets"], dict):
        raise ValueError("'users' and 'resets' must be objects")
    for e, u in doc["users"].items():
        if not all(isinstance(u[k], str) and u[k] for k in ("id", "code", "name", "role", "hash")):
            raise ValueError(f"the account {e} is not complete")
    return doc


def split_ids(text: str) -> list[str]:
    """--also ABC,DEF as a list, each a plausible id."""
    ids = [x for x in re.split(r"[,\s]+", text or "") if x]
    if not all(ID_RE.fullmatch(x) for x in ids):
        raise ValueError("also: ids of letters, digits, - and _, separated by commas")
    return ids


class Accounts:
    def __init__(self, path: Path, scrypt_n: int = SCRYPT_N):
        self.path, self.n = Path(path), scrypt_n
        self._lock = threading.Lock()
        self._dummy = hash_password("not-a-real-password", scrypt_n)   # so an unknown email costs the same time as a wrong password

    # ---- file ----
    @property
    def hint(self) -> str:
        return f"To restore the newest backup, run: python -m tools.accounts --state {self.path.parent} recover"

    def _doc(self) -> dict:
        """The accounts; fsio.Unreadable when the file is damaged (never "no accounts": the next change would delete them all)."""
        doc = fsio.read_doc(self.path, self.hint)
        try:
            return parse_accounts(doc or {})
        except (ValueError, TypeError, KeyError) as e:
            raise fsio.Unreadable(fsio.describe(self.path, e, self.hint))

    def _save(self, doc: dict) -> None:
        fsio.write_atomic(self.path, json.dumps(doc, indent=1, ensure_ascii=False), backup=True, valid=parse_accounts, mode=0o600)

    @contextmanager
    def _changing(self):
        """The accounts, to be changed and saved with nobody else (a thread, or the other program) in between."""
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._lock, fsio.locked(self.path):
            yield self._doc()

    # ---- accounts ----
    def get(self, email: str) -> dict | None:
        try:
            e = norm_email(email)
        except ValueError:
            return None
        u = self._doc()["users"].get(e)
        return {**u, "email": e} if u else None

    def users(self) -> list[dict]:
        return [{**u, "email": e} for e, u in sorted(self._doc()["users"].items())]

    @staticmethod
    def _check(doc: dict, email: str, u: dict) -> None:
        """Would this account (new or changed) be a valid one, and nobody else's? An assignment may name a person by id or by
        code, so no two people may share either, in any combination; r1 and R1 are one file on a Mac or on Windows."""
        if not CODE_RE.fullmatch(u["code"]):
            raise ValueError("code: at most 32 letters, digits, - and _")
        if not ID_RE.fullmatch(u["id"]):
            raise ValueError("id: at most 64 letters, digits, - and _")
        if u["role"] not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        mine = {u["code"].lower(), u["id"].lower()}
        for other, o in doc["users"].items():
            if other != email and mine & {o["code"].lower(), o["id"].lower()}:
                raise ValueError(f"{other} already uses that code or id: work files and the conflict-of-interest check key on them")

    def add(self, email: str, name: str, code: str, role: str = "annotator", uid: str = "", password: str = "", must_change: bool = True,
            also: list[str] | None = None) -> None:
        e = norm_email(email)
        code, uid = code.strip(), (uid or code).strip()
        u = {"id": uid, "code": code, "name": name.strip() or e, "role": role}
        check_password(password, e)
        with self._changing() as doc:
            if e in doc["users"]:
                raise ValueError(f"{e} already has an account")
            self._check(doc, e, u)
            doc["users"][e] = {**u, **({"also": also} if also else {}), "hash": hash_password(password, self.n), "must_change": must_change}
            self._save(doc)

    def edit(self, email: str, **changes) -> dict:
        """Change name, role, id or also (those given, not None) of an account; its new state."""
        e = norm_email(email)
        with self._changing() as doc:
            if e not in doc["users"]:
                raise ValueError(f"no account for {e}")
            u = {**doc["users"][e], **{k: v for k, v in changes.items() if v is not None}}
            u["name"] = u["name"].strip() or e
            self._check(doc, e, u)
            doc["users"][e] = u
            self._save(doc)
        return u

    def remove(self, email: str) -> bool:
        e = norm_email(email)
        with self._changing() as doc:
            gone = doc["users"].pop(e, None) is not None
            doc["resets"] = {k: v for k, v in doc["resets"].items() if v["email"] != e}
            if gone:
                self._save(doc)
        return gone

    def set_password(self, email: str, password: str, must_change: bool = False) -> None:
        e = norm_email(email)
        check_password(password, e)
        with self._changing() as doc:
            if e not in doc["users"]:
                raise ValueError(f"no account for {e}")
            doc["users"][e].update(hash=hash_password(password, self.n), must_change=must_change)
            doc["resets"] = {k: v for k, v in doc["resets"].items() if v["email"] != e}   # a new password voids pending links
            self._save(doc)

    def verify(self, email: str, password: str) -> dict | None:
        """The account if the password is right, else None. Takes the same time whether or not the email exists."""
        u = self.get(email)
        ok = verify_hash(str(password or "")[:256], u["hash"] if u else self._dummy)
        return u if (u and ok) else None

    # ---- one-time reset links ----
    def make_reset(self, email: str) -> str | None:
        """A single-use token for this account (replacing any earlier one); None if there is no such account."""
        u = self.get(email)
        if not u:
            return None
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._changing() as doc:
            doc["resets"] = {k: v for k, v in doc["resets"].items() if v["email"] != u["email"] and v["exp"] > now}
            doc["resets"][_token_hash(token)] = {"email": u["email"], "exp": now + RESET_TTL}
            self._save(doc)
        return token

    def reset_with(self, token: str, password: str) -> str | None:
        """Set a new password with a reset token (used once); the account's email, or None if the token is unknown or expired."""
        key = _token_hash(str(token or ""))
        r = self._doc()["resets"].get(key)
        if not r or r["exp"] < time.time():
            return None
        self.set_password(r["email"], password, must_change=False)   # raises ValueError on a weak password; the token stays valid
        return r["email"]


# ---------------- command line ----------------
def _temp_password() -> str:
    return secrets.token_urlsafe(12)


def _pick_password(prompt: bool) -> tuple[str, bool]:
    if not prompt:
        return _temp_password(), True
    a, b = getpass.getpass("Password: "), getpass.getpass("Again: ")
    if a != b:
        raise SystemExit("The two passwords differ.")
    return a, False


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Manage the shared annotator's local accounts.")
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE, help=f"state folder (default {DEFAULT_STATE})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="create an account")
    a.add_argument("email"); a.add_argument("--name", default=""); a.add_argument("--code", required=True, help="annotator code in file names (r1, r2, ...)")
    a.add_argument("--role", choices=ROLES, default="annotator"); a.add_argument("--id", default="", help="scheduler user id (default: the code)")
    also = "other ids this person was recorded under, e.g. the three-letter participant ID of a recording started by hand (comma-separated)"
    a.add_argument("--also", default="", metavar="ID,...", help=also)
    a.add_argument("--prompt", action="store_true", help="type the password instead of generating a temporary one")
    c = sub.add_parser("edit", help="change an account (not its code: that is in the names of its files)"); c.add_argument("email")
    c.add_argument("--name"); c.add_argument("--role", choices=ROLES); c.add_argument("--id"); c.add_argument("--also", metavar="ID,...", help=also + "; replaces the earlier list")
    p = sub.add_parser("passwd", help="set a new password"); p.add_argument("email"); p.add_argument("--prompt", action="store_true")
    sub.add_parser("list", help="list accounts")
    r = sub.add_parser("remove", help="delete an account"); r.add_argument("email")
    sub.add_parser("recover", help="put the newest readable backup in place of an accounts.json that cannot be read")
    args = ap.parse_args(argv)
    acc = Accounts(args.state / "accounts.json")
    try:
        if args.cmd == "add":
            pw, temp = _pick_password(args.prompt)
            acc.add(args.email, args.name, args.code, args.role, args.id, pw, must_change=temp, also=split_ids(args.also))
            print(f"Created {norm_email(args.email)} ({args.role}, code {args.code}).")
            if temp:
                print(f"Temporary password (shown once; they must change it at first sign-in): {pw}")
        elif args.cmd == "passwd":
            pw, temp = _pick_password(args.prompt)
            acc.set_password(args.email, pw, must_change=temp)
            print(f"New password for {norm_email(args.email)}." + (f"\nTemporary password (shown once): {pw}" if temp else ""))
        elif args.cmd == "list":
            for u in acc.users():
                print(f"{u['email']:32} {u['role']:9} code={u['code']:10} id={u['id']}" + (f" also={','.join(u['also'])}" if u.get("also") else "")
                      + ("  (must change password)" if u.get("must_change") else ""))
        elif args.cmd == "edit":
            u = acc.edit(args.email, name=args.name, role=args.role, id=args.id, also=None if args.also is None else split_ids(args.also))
            print(f"{norm_email(args.email)}: {u['name']}, {u['role']}, code={u['code']} id={u['id']}" + (f" also={','.join(u['also'])}" if u.get("also") else ""))
        elif args.cmd == "remove":
            print("Removed." if acc.remove(args.email) else "No such account.")
        elif args.cmd == "recover":
            with fsio.locked(acc.path):
                print(fsio.recover(acc.path, parse_accounts))
    except (ValueError, fsio.Unreadable) as e:
        raise SystemExit(f"{e}")


if __name__ == "__main__":
    main()
