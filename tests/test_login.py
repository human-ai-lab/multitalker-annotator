"""`--auth accounts`: email + password accounts, temporary passwords, the emailed reset link, throttling, SMTP settings."""
from __future__ import annotations

import json
import re
import stat
import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_session
from tools import accounts as AC, annotate, auth as A, mailer
from tools.login import AccountsAuth
from tools.serve import Directory, Serve

PW = "correct horse battery"
SMTP = mailer.Smtp("smtp.example.org", 587, "bot", "s3cret-smtp", "annotator@example.org")


class Outbox(list):
    def __call__(self, cfg, to, subject, body):
        self.append({"to": to, "subject": subject, "body": body})


@pytest.fixture
def acc(tmp_path):
    a = AC.Accounts(tmp_path / "state" / "accounts.json", scrypt_n=2 ** 4)   # fast hashes for the tests
    a.add("Chie@Example.org", "Chie", "r1", password=PW, must_change=False)
    a.add("boss@example.org", "Boss", "boss", role="admin", password=PW, must_change=False)
    return a


def world(tmp_path, acc, smtp=SMTP, public_url="https://annotate.example"):
    root = tmp_path / "rec"
    if not (root / "S1").exists():
        make_session(root, "S1")
    out = Outbox()
    auth = AccountsAuth(acc, smtp, public_url, send=out, background=False)
    c = TestClient(annotate.make_serve_app(root, Serve(auth, Directory())), follow_redirects=False)
    return c, auth, out


def sign_in(c, email="chie@example.org", pw=PW):
    return c.post("/auth/login", json={"email": email, "password": pw})


# ---------------- the account store ----------------
def test_passwords_are_stored_hashed_and_the_file_is_private(acc):
    text = acc.path.read_text()
    assert PW not in text and "scrypt$" in text
    assert stat.S_IMODE(acc.path.stat().st_mode) == 0o600
    assert acc.get("CHIE@example.ORG")["code"] == "r1"        # email is case-insensitive
    assert acc.verify("chie@example.org", PW)["name"] == "Chie"
    assert acc.verify("chie@example.org", "wrong password!") is None
    assert acc.verify("nobody@example.org", PW) is None


def test_the_store_refuses_weak_or_clashing_accounts(acc):
    with pytest.raises(ValueError, match="at least"):
        acc.add("x@example.org", "X", "r9", password="short")
    with pytest.raises(ValueError, match="already"):
        acc.add("chie@example.org", "Again", "r8", password=PW)
    with pytest.raises(ValueError, match="code or id"):
        acc.add("other@example.org", "Other", "r1", password=PW)       # the code is a file name: two people cannot share it
    with pytest.raises(ValueError):
        acc.add("not-an-email", "X", "r7", password=PW)
    with pytest.raises(ValueError):
        acc.add("y@example.org", "Y", "../x", password=PW)


def test_the_command_line_makes_a_temporary_password_that_must_be_changed(tmp_path, capsys):
    AC.main(["--state", str(tmp_path / "st"), "add", "new@example.org", "--name", "New", "--code", "r3", "--id", "cm3x"])
    out = capsys.readouterr().out
    temp = re.search(r"change it at first sign-in\): (\S+)", out).group(1)
    acc = AC.Accounts(tmp_path / "st" / "accounts.json")
    u = acc.verify("new@example.org", temp)
    assert u and u["must_change"] and u["id"] == "cm3x"
    AC.main(["--state", str(tmp_path / "st"), "list"])
    assert "new@example.org" in capsys.readouterr().out
    AC.main(["--state", str(tmp_path / "st"), "passwd", "new@example.org"])
    new_temp = re.search(r"shown once\): (\S+)", capsys.readouterr().out).group(1)
    assert acc.verify("new@example.org", temp) is None and acc.verify("new@example.org", new_temp)


# ---------------- signing in ----------------
def test_a_page_sends_you_to_sign_in_and_the_api_says_401(tmp_path, acc):
    c, _, _ = world(tmp_path, acc)
    r = c.get("/annotate?s=S1")
    assert r.status_code == 307 and r.headers["location"] == "/auth/login?next=%2Fannotate%3Fs%3DS1"
    assert c.get("/api/annotate/sessions").status_code == 401
    assert c.get("/api/annotate/s/S1/audio/spk1").status_code == 401
    assert c.get("/auth/login").status_code == 200 and c.get("/auth/config").json() == {"reset": True}


def test_sign_in_and_out(tmp_path, acc):
    c, _, _ = world(tmp_path, acc)
    r = sign_in(c)
    assert r.status_code == 200 and r.json() == {"ok": True, "must_change": False}
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie
    me = c.get("/auth/me").json()
    assert (me["code"], me["role"], me["dev"], me["logout"]) == ("r1", "annotator", False, True)
    assert [s["id"] for s in c.get("/api/annotate/sessions").json()] == ["S1"]
    c.post("/auth/logout", json={})
    assert c.get("/api/annotate/sessions").status_code == 401


def test_a_wrong_password_and_an_unknown_email_look_the_same(tmp_path, acc):
    c, _, _ = world(tmp_path, acc)
    a, b = sign_in(c, pw="wrong password!"), sign_in(c, email="nobody@example.org")
    assert (a.status_code, a.json()) == (b.status_code, b.json()) == (401, {"detail": "Wrong email or password."})
    assert "set-cookie" not in a.headers


def test_the_sign_in_form_takes_no_body_without_an_end(tmp_path, acc):
    """Anybody who can reach the server can send it something there."""
    c, _, _ = world(tmp_path, acc)
    body, h = json.dumps({"email": "chie@example.org", "password": PW}).encode(), {"content-type": "application/json"}
    post = lambda content, **more: c.post("/auth/login", headers={**h, **more}, content=content).status_code
    assert post(iter([body])) == 411                                             # chunked: it does not say how long it is
    assert post(body, **{"content-length": str(A.MAX_PUBLIC_BODY + 1)}) == 413
    assert post(body) == 200


def test_repeated_failures_are_slowed_down_even_with_the_right_password(tmp_path, acc):
    c, _, _ = world(tmp_path, acc)
    for _ in range(5):
        assert sign_in(c, pw="wrong password!").status_code == 401
    r = sign_in(c)
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_removing_an_account_signs_them_out_at_once(tmp_path, acc):
    c, _, _ = world(tmp_path, acc)
    sign_in(c)
    assert c.get("/api/annotate/sessions").status_code == 200
    acc.remove("chie@example.org")
    assert c.get("/api/annotate/sessions").status_code == 401


def test_a_login_from_another_site_is_refused(tmp_path, acc):
    c, _, _ = world(tmp_path, acc)
    r = c.post("/auth/login", json={"email": "chie@example.org", "password": PW}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403 and "set-cookie" not in r.headers


def test_sessions_expire(tmp_path, acc, monkeypatch):
    c, auth, _ = world(tmp_path, acc)
    sign_in(c)
    for s in auth._sessions.values():
        s["exp"] = time.time() - 1
    assert c.get("/api/annotate/sessions").status_code == 401


# ---------------- temporary passwords ----------------
def test_a_temporary_password_only_lets_you_change_it(tmp_path, acc):
    acc.add("temp@example.org", "Temp", "r5", password="temporary-pass", must_change=True)
    c, _, _ = world(tmp_path, acc)
    assert sign_in(c, "temp@example.org", "temporary-pass").json()["must_change"] is True
    assert c.get("/api/annotate/sessions").status_code == 403 and c.get("/api/annotate/sessions").json()["must_change"] is True
    assert c.get("/annotate").status_code == 307 and c.get("/annotate").headers["location"].startswith("/auth/login")
    assert c.get("/auth/me").json()["must_change"] is True
    assert c.post("/auth/password", json={"current": "wrong", "new": "a-brand-new-pass"}).status_code == 403
    assert c.post("/auth/password", json={"current": "temporary-pass", "new": "short"}).status_code == 400
    assert c.post("/auth/password", json={"current": "temporary-pass", "new": "a-brand-new-pass"}).status_code == 200
    assert c.get("/api/annotate/sessions").status_code == 200
    assert acc.verify("temp@example.org", "temporary-pass") is None and acc.verify("temp@example.org", "a-brand-new-pass")


# ---------------- the emailed reset link ----------------
def asked(c, email):
    return c.post("/auth/forgot", json={"email": email})


def link_of(mail):
    return re.search(r"(https://\S+)", mail["body"]).group(1)


def test_forgot_password_mails_a_one_time_link_that_sets_a_new_password(tmp_path, acc):
    c, auth, out = world(tmp_path, acc)
    sign_in(c)                                               # an older session of the same person
    r = asked(c, "Chie@example.org")
    assert r.status_code == 200 and "on its way" in r.json()["detail"]
    assert len(out) == 1 and out[0]["to"] == "chie@example.org"
    link = link_of(out[0])
    assert link.startswith("https://annotate.example/auth/login?token=")      # built from --public-url, not from the request
    token = link.split("token=")[1]
    assert PW not in out[0]["body"] and token not in acc.path.read_text()      # the token is stored only as a hash
    assert c.post("/auth/reset", json={"token": token, "new": "short"}).status_code == 400
    assert c.post("/auth/reset", json={"token": token, "new": "my new passphrase"}).status_code == 200   # the weak try did not burn it
    assert c.post("/auth/reset", json={"token": token, "new": "another passphrase"}).status_code == 400  # single use
    assert acc.verify("chie@example.org", PW) is None and acc.verify("chie@example.org", "my new passphrase")
    assert c.get("/api/annotate/sessions").status_code == 401                  # the old session was ended
    assert sign_in(c, pw="my new passphrase").status_code == 200


def test_an_unknown_email_gets_the_same_answer_and_no_mail(tmp_path, acc):
    c, _, out = world(tmp_path, acc)
    known, unknown = asked(c, "chie@example.org"), asked(c, "nobody@example.org")
    assert known.json() == unknown.json() and known.status_code == unknown.status_code == 200
    assert [m["to"] for m in out] == ["chie@example.org"]


def test_asking_again_within_a_minute_sends_no_second_mail(tmp_path, acc):
    c, _, out = world(tmp_path, acc)
    asked(c, "chie@example.org"); asked(c, "chie@example.org")
    assert len(out) == 1


def test_an_expired_link_does_not_work(tmp_path, acc):
    c, _, out = world(tmp_path, acc)
    asked(c, "chie@example.org")
    token = link_of(out[0]).split("token=")[1]
    doc = json.loads(acc.path.read_text())
    for r in doc["resets"].values():
        r["exp"] = time.time() - 1
    acc.path.write_text(json.dumps(doc))
    r = c.post("/auth/reset", json={"token": token, "new": "my new passphrase"})
    assert r.status_code == 400 and "expired" in r.json()["detail"]


def test_a_new_link_replaces_the_old_one_and_an_admin_reset_voids_it(tmp_path, acc):
    c, auth, out = world(tmp_path, acc)
    t1 = acc.make_reset("chie@example.org")
    t2 = acc.make_reset("chie@example.org")
    assert acc.reset_with(t1, "my new passphrase") is None
    acc.set_password("chie@example.org", "set by the admin!", must_change=True)     # `tools.accounts passwd`
    assert acc.reset_with(t2, "my new passphrase") is None


def test_without_smtp_settings_there_is_no_reset_by_email(tmp_path, acc):
    c, _, out = world(tmp_path, acc, smtp=None)
    assert c.get("/auth/config").json() == {"reset": False}
    assert asked(c, "chie@example.org").status_code == 404 and out == []
    c, _, out = world(tmp_path, acc, public_url="")                     # mail settings but no public address to put in the link
    assert c.get("/auth/config").json() == {"reset": False}


def test_a_mail_failure_is_not_shown_to_the_person_asking(tmp_path, acc):
    c, auth, out = world(tmp_path, acc)
    def boom(*a):
        raise OSError("connection refused: smtp.example.org")
    auth.send = boom
    r = asked(c, "chie@example.org")
    assert r.status_code == 200 and "smtp" not in r.text


# ---------------- starting the server ----------------
def test_accounts_on_a_network_address_need_https(tmp_path, acc):
    with pytest.raises(SystemExit, match="in the clear"):
        A.parse_auth("accounts", "0.0.0.0", state=acc.path.parent)
    assert isinstance(A.parse_auth("accounts", "0.0.0.0", state=acc.path.parent, secure_transport=True), AccountsAuth)
    assert isinstance(A.parse_auth("accounts", "127.0.0.1", state=acc.path.parent), AccountsAuth)


def test_accounts_need_at_least_one_account(tmp_path):
    with pytest.raises(SystemExit, match="tools.accounts add"):
        A.parse_auth("accounts", "127.0.0.1", state=tmp_path / "empty")


# ---------------- SMTP settings ----------------
def test_smtp_settings_come_from_the_environment_first(tmp_path):
    env = {"ANNOTATOR_SMTP_HOST": "mail.example.org", "ANNOTATOR_SMTP_FROM": "a@example.org", "ANNOTATOR_SMTP_USER": "u",
           "ANNOTATOR_SMTP_PASSWORD": "pw", "ANNOTATOR_SMTP_SECURITY": "ssl"}
    cfg = mailer.load(tmp_path, env)
    assert (cfg.host, cfg.port, cfg.security) == ("mail.example.org", 465, "ssl")
    assert "pw" not in repr(cfg)
    assert mailer.load(tmp_path, {}) is None


def test_smtp_json_must_be_private_and_complete(tmp_path):
    f = tmp_path / "smtp.json"
    f.write_text(json.dumps({"host": "mail.example.org", "from": "a@example.org", "password": "pw"}))
    f.chmod(0o644)
    with pytest.raises(SystemExit, match="readable by others"):
        mailer.load(tmp_path, {})
    f.chmod(0o600)
    assert mailer.load(tmp_path, {}).port == 587
    f.write_text(json.dumps({"host": "mail.example.org"}))
    with pytest.raises(SystemExit, match="host and from"):
        mailer.load(tmp_path, {})


# ---------------- a new password ends the sessions of the old one ----------------
def browsers(tmp_path, acc, n=2):
    c, auth, _ = world(tmp_path, acc)
    out = [c] + [TestClient(c.app, follow_redirects=False) for _ in range(n - 1)]
    for b in out:
        assert sign_in(b).status_code == 200
    return out


def test_changing_the_password_signs_out_every_other_browser(tmp_path, acc):
    here, elsewhere = browsers(tmp_path, acc)
    assert here.post("/auth/password", json={"current": PW, "new": "a-brand-new-pass"}).status_code == 200
    assert here.get("/api/annotate/sessions").status_code == 200
    assert elsewhere.get("/api/annotate/sessions").status_code == 401


def test_a_reset_on_the_command_line_signs_out_everywhere(tmp_path, acc):
    a, b = browsers(tmp_path, acc)
    AC.main(["--state", str(acc.path.parent), "passwd", "chie@example.org"])          # another process: this one only has the file
    assert [x.get("/api/annotate/sessions").status_code for x in (a, b)] == [401, 401]


def test_guessing_the_current_password_is_slowed_down_too(tmp_path, acc):
    c, _, _ = world(tmp_path, acc)
    sign_in(c)
    change = lambda cur: c.post("/auth/password", json={"current": cur, "new": "a-brand-new-pass"}).status_code
    assert [change(f"guess number {i}") for i in range(5)] == [403] * 5
    assert change(PW) == 429


# ---------------- the cookie ----------------
@pytest.mark.parametrize("base, headers, secure", [
    ("http://127.0.0.1:8765", {}, False),                                            # trying it on one's own machine
    ("https://annotate.example", {}, True),
    ("http://127.0.0.1:8765", {"x-forwarded-proto": "https"}, True),
    ("http://127.0.0.1:8765", {"origin": "https://annotate.example"}, True),         # a proxy that says nothing at all
    ("http://annotate.example", {}, True),                                           # ... but keeps the Host
])
def test_the_cookie_is_secure_whenever_the_browser_is_on_https(tmp_path, acc, base, headers, secure):
    make_session(tmp_path / "rec", "S1")
    auth = AccountsAuth(acc, None, "https://annotate.example")
    c = TestClient(annotate.make_serve_app(tmp_path / "rec", Serve(auth, Directory()), public_url="https://annotate.example"), base_url=base)
    r = c.post("/auth/login", json={"email": "chie@example.org", "password": PW}, headers=headers)
    assert r.status_code == 200 and ("Secure" in r.headers["set-cookie"]) is secure


# ---------------- damaged accounts ----------------
def test_damaged_accounts_are_a_server_problem_and_no_reason_to_tell_everybody_where_they_are(tmp_path, acc, caplog):
    c, _, _ = world(tmp_path, acc)
    sign_in(c)
    acc.path.write_text('{"users": {"chie@example.org": {"id": "r1"}}}')
    for r in (c.get("/api/annotate/sessions"), sign_in(c), c.get("/annotate"), c.post("/auth/reset", json={"token": "x", "new": "my new passphrase"})):
        assert r.status_code == 503 and "accounts.json" not in r.text and str(tmp_path) not in r.text
    assert "accounts.json" in caplog.text                                            # the admin finds it in the log
    with pytest.raises(SystemExit, match="cannot be read"):
        AC.main(["--state", str(acc.path.parent), "add", "x@example.org", "--code", "r7"])
    assert "r7" not in acc.path.read_text()                                          # and no command starts a new, empty file
    AC.main(["--state", str(acc.path.parent), "recover"])
    assert [u["code"] for u in acc.users()] == ["r1"] and stat.S_IMODE(acc.path.stat().st_mode) == 0o600      # the state before the last change
    assert len(list(acc.path.parent.glob("accounts.json.corrupt-*"))) == 1


# ---------------- changing accounts ----------------
def test_an_account_can_be_changed_but_not_into_somebody_else(tmp_path, acc, capsys):
    state = ["--state", str(acc.path.parent)]
    AC.main([*state, "edit", "chie@example.org", "--id", "cm3chie", "--also", "CHI,cm3old", "--name", "Chie M", "--role", "admin"])
    u = acc.get("chie@example.org")
    assert (u["id"], u["also"], u["name"], u["role"], u["code"]) == ("cm3chie", ["CHI", "cm3old"], "Chie M", "admin", "r1")
    assert acc.verify("chie@example.org", PW)                                         # the password is not touched
    AC.main([*state, "edit", "chie@example.org", "--also", ""])
    assert acc.get("chie@example.org")["also"] == []
    for args in (["edit", "chie@example.org", "--id", "BOSS"], ["edit", "nobody@example.org", "--name", "X"], ["edit", "chie@example.org", "--also", "../x"],
                 ["add", "new@example.org", "--code", "R1"], ["add", "new@example.org", "--code", "r8", "--id", "boss"]):
        with pytest.raises(SystemExit):
            AC.main([*state, *args])
    assert len(acc.users()) == 2


def test_two_programs_change_the_accounts_at_the_same_time(tmp_path, acc):
    """The server (a new password) and the command line (a new account): neither may undo the other."""
    import subprocess
    import sys
    code = ("import sys; from pathlib import Path; from tools.accounts import Accounts\n"
            "a = Accounts(Path(sys.argv[1]), scrypt_n=16)\n"
            "for i in range(12): a.add(f'p{sys.argv[2]}x{i}@example.org', '', f'p{sys.argv[2]}x{i}', password='correct horse battery')\n")
    runs = [subprocess.Popen([sys.executable, "-c", code, str(acc.path), str(n)], cwd=AC.__file__.rsplit("tools", 1)[0]) for n in range(3)]
    assert [r.wait(timeout=60) for r in runs] == [0, 0, 0]
    assert len(acc.users()) == 2 + 36
