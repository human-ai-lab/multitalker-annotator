"""The pages themselves, without a browser: the scripts parse, and what they look for in the HTML is there."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "static"
read = lambda name: (STATIC / name).read_text(encoding="utf-8")


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("name, kind", [("annotate.js", "module"), ("tags.js", "module"), ("emotions.js", "module"), ("login.js", "commonjs"), ("report.html", "commonjs")])
def test_the_scripts_parse(name, kind):
    code = read(name) if name.endswith(".js") else "\n".join(re.findall(r"<script>(.*?)</script>", read(name), re.S))
    p = subprocess.run(["node", f"--input-type={kind}", "--check"], input=code, capture_output=True, encoding="utf-8", timeout=60)
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize("page, script", [("annotate.html", "annotate.js"), ("login.html", "login.js"), ("report.html", "report.html")])
def test_every_element_a_script_asks_for_is_in_its_page(page, script):
    ids = re.findall(r'\bid="([\w-]+)"', read(page))
    assert len(ids) == len(set(ids))
    asked = set(re.findall(r'(?:\$|getElementById)\("([\w-]+)"\)', read(script)))
    made = set(re.findall(r'\bid[=:] ?"([\w-]+)"', read(script)))      # by the script itself
    assert asked and asked <= set(ids) | made, asked - set(ids) - made


@pytest.mark.parametrize("page", ["annotate.html", "login.html", "report.html"])
def test_every_file_a_page_loads_exists(page):
    files = re.findall(r'(?:src|href)="/static/([^"]+)"', read(page)) + re.findall(r'from "/static/([^"]+)"', read("annotate.js"))
    assert len(files) > 2 and all((STATIC / f).is_file() for f in files)


def test_the_ratings_are_the_same_in_the_page_and_on_the_server():
    from tools import annotate
    js = read("annotate.js")
    table = js[js.index("const RATING_SCALES"):js.index("];", js.index("const RATING_SCALES"))]
    rows = re.findall(r'\{ k: "(\w+)", dim: "\w+",( flag: true,)?', table)
    assert ("valence", "arousal", *(k for k, _ in rows)) == annotate.RATINGS      # also in this order: it is the order of the columns
    assert tuple(k for k, flag in rows if flag) == annotate.FLAGS
