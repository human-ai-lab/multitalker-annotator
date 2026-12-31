"""static/tags.js, the pilot's tag buttons, run with node (skipped without it). Whatever is selected, what comes out must be
text that `corpus validate` accepts: the buttons' own tags, none inside another, and no other half-width parenthesis."""
from __future__ import annotations

import itertools
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_pilot import CORPUS, P, build, exported, have_of, meta_of, opened

TAGS = Path(__file__).resolve().parent.parent / "static" / "tags.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


def run(calls: list[list]) -> list[dict]:
    """[function, text, a, b, kind] -> its result, all in one go."""
    code = "import(process.argv[1]).then((m) => process.stdin.on('data', (d) => (s += d)).on('end', () => " \
           "process.stdout.write(JSON.stringify(JSON.parse(s).map(([f, ...a]) => m[f](...a)))))); let s = '';"
    p = subprocess.run(["node", "-e", code, TAGS.as_uri()], input=json.dumps(calls), capture_output=True, encoding="utf-8", timeout=60)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_wrapping():
    cases = [  # text, selected part (^ a cursor), kind -> text, selected afterwards
        ("[あのー]今日は", "F", "(F あのー)|今日は"),
        ("今日は|", "B", "今日は(B |)"),                                     # nothing selected: an empty tag to type in
        ("(F [あのー])今日は", "F", "[あのー]今日は"),                        # the same again: off
        ("(F あ|のー)今日は", "B", "(B あのー)|今日は"),                      # another kind: changed, not nested
        ("(F あの[ー)今日]は", "F", "(F あのー今日)|は"),                     # half a tag selected: all of it
        ("[(F あのー)今日は(B うん)]", "B", "(B あのー今日はうん)|"),
        ("[あのー(LAUGH)今日]は", "F", "(F あのー)(LAUGH)(F 今日)|は"),        # around a bare tag
        ("あ(LAU|GH)", "F", "あ(LAUGH)(F |)"), ("[(?)]", "F", "(?)(F |)"),
        ("[ えっと ]今日", "F", " (F えっと) |今日"),                         # the spaces stay outside
        ("[(えっと]今日", "F", "(F えっと)|今日"),                            # a stray parenthesis goes
    ]

    def parse(s):
        a = s.index("[") if "[" in s else s.index("|")
        t = s.replace("[", "").replace("|", "")
        return t.replace("]", ""), a, t.index("]") if "]" in t else a
    got = run([["wrapTag", *parse(before), kind] for before, kind, _ in cases])
    for (before, kind, after), g in zip(cases, got):
        text, a, b = parse(after)
        assert (g["text"], g["a"], g["b"]) == (text, a, b), before


def test_bare_tags_go_behind_a_tag_not_into_it():
    got = run([["bareTag", "(F あのー)今日", 5, 5, "LAUGH"], ["bareTag", "今日は", 1, 2, "NOISE"], ["bareTag", "今日は", 3, 3, "?"], ["bareTag", "(F あのー)今日", 4, 9, "?"]])
    assert [g["text"] for g in got] == ["(F あのー)(LAUGH)今日", "今(NOISE)は", "今日は(?)", "(F あのー)(?)今日"]


# every button on every selection in these texts
CALLS = [[f, t, a, b, k] for t in ("", "あ", "(F あ)", "(F あ)い(B う)", "(LAUGH)あ(?)", "あ (B い) (NOISE)(F う)え", "(F )", "(F あ) (F い)")
         for a, b in itertools.combinations_with_replacement(range(len(t) + 1), 2) for f, kinds in (("wrapTag", "FB"), ("bareTag", ("LAUGH", "?"))) for k in kinds]


def without_tags(text: str) -> str:
    for bare in ("(LAUGH)", "(NOISE)", "(?)"):
        text = text.replace(bare, "")
    while (at := max(text.find("(F "), text.find("(B "))) >= 0 and (end := text.find(")", at)) > 0 and "(" not in text[at + 1:end]:
        text = text[:at] + text[at + 3:end] + text[end + 1:]
    return text


def test_no_selection_ever_gives_anything_but_whole_tags():
    letters = lambda s: re.sub(r"[()\sFB?]|LAUGH|NOISE", "", s)
    for (f, t, a, b, k), g in zip(CALLS, run(CALLS)):
        assert not set("()") & set(without_tags(g["text"])), (f, t, a, b, k, g["text"])
        assert 0 <= g["a"] <= g["b"] <= len(g["text"])
        if f == "wrapTag":
            assert letters(g["text"]) == letters(t), (t, a, b, k, g["text"])          # no word is lost


@pytest.mark.skipif(not (CORPUS / "corpus").is_dir(), reason="../HAI001-dataset is not next to this repo")
def test_the_corpus_accepts_what_the_buttons_make(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CORPUS))
    from corpus import overlap, validate
    sdir, _, pil, _ = build(tmp_path)
    P.save(pil, meta_of(sdir), {"rev": 0, "segments": opened(sdir, pil)["transcript"]["segments"]}, overlap, have_of(sdir))
    final = exported(pil)
    one = {**final["segments"][0], "overlap": False, "overlap_with": []}

    def says(texts) -> set[str]:
        segs = [{**one, "id": f"t{i}", "start": 10.0 * i, "end": 10.0 * i + 9, "text": t} for i, t in enumerate(texts)]
        return {i.code for i in validate.validate_session({**final, "segments": segs, "speech": []})}
    wrong = says(["あ", "(あ"]) - says(["あ"])                                          # what it says about a stray parenthesis
    assert wrong and not wrong & says(sorted({g["text"] for g in run(CALLS)}))
