#!/usr/bin/env python3
"""Write src/lineinfo_split/plan_keys.json, the launch plan keys for agents: every KPlanHelp entry
(webui/planhelp.js, read through node as the page loads it) and every example plan on the launch plan
reference page (webui/planref.html). lineinfo_split.plan_keys renders it, with the plan check's own
refusals, for help {topic: "plan_keys"}, GET /api/plan_keys and the pair folder.

Run it after changing either file. --check writes nothing and exits 1 when the file is stale
(tests/test_plan_keys.py runs it so)."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser

UNIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBUI = os.path.join(UNIT, "webui")
OUT = os.path.join(UNIT, "src", "lineinfo_split", "plan_keys.json")
SCHEMA = "kernelscope/plan-keys@1"
_FIELDS = ("id", "title", "section", "what", "values", "default", "example", "choices", "complete")


def help_table() -> dict:
    """KPlanHelp's sections and entries, each entry with the title the page shows."""
    node = shutil.which("node")
    if not node:
        raise SystemExit("gen_plan_keys: node is required to read webui/planhelp.js")
    js = ("const K = require(process.argv[1]); process.stdout.write(JSON.stringify({sections: K.SECTIONS, "
          "entries: Object.values(K.ENTRIES).map(e => Object.assign({}, e, {title: K.title(e)}))}))")
    r = subprocess.run([node, "-e", js, os.path.join(WEBUI, "planhelp.js")], capture_output=True, text=True,
                       timeout=60)
    if r.returncode != 0:
        raise SystemExit("gen_plan_keys: node could not read planhelp.js: " + r.stderr.strip()[-2000:])
    return json.loads(r.stdout)


class _Page(HTMLParser):
    """The page's element ids, in-page links and examples. An example is a figure.ex in a guide section:
    the signatures in its caption (code.sig, with data-target in a program), its files (pre[data-file])
    and its plan (pre[data-plan])."""

    def __init__(self):
        super().__init__()
        self.ids, self.hrefs, self.examples = [], [], []
        self._section = None        # {"id", "title"} of the enclosing <section>
        self._h2 = False
        self._ex = None
        self._grab = None           # (kind, key, depth) inside a code.sig, a pre or the caption
        self._text = []
        self._depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.append(a["id"])
        if a.get("href", "").startswith("#"):
            self.hrefs.append(a["href"][1:])
        self._depth += 1
        cls = (a.get("class") or "").split()
        if tag == "section":
            self._section = {"id": a.get("id"), "title": ""}
        elif tag == "h2" and self._section is not None:
            self._h2 = True
        if tag == "figure" and "ex" in cls:
            self._ex = {"section": dict(self._section or {}), "caption": "", "sigs": [], "files": {}, "plan": None,
                        "format": None, "depth": self._depth}
        elif self._ex is not None and self._grab is None:
            if tag == "code" and "sig" in cls:
                self._grab = ("sig", a.get("data-target"), self._depth)
            elif tag == "pre" and "data-plan" in a:
                self._grab = ("plan", a["data-plan"], self._depth)
            elif tag == "pre" and "data-file" in a:
                self._grab = ("file", a["data-file"], self._depth)
            self._text = []

    def handle_endtag(self, tag):
        if tag == "h2":
            self._h2 = False
        if self._grab is not None and self._grab[2] == self._depth:
            kind, key, _d = self._grab
            text = "".join(self._text)
            if kind == "sig":
                self._ex["sigs"].append([key, text])
            elif kind == "plan":
                self._ex["plan"], self._ex["format"] = text, key
            else:
                self._ex["files"][key] = text
            self._grab = None
        if self._ex is not None and self._ex["depth"] == self._depth and tag == "figure":
            self._ex.pop("depth")
            self._ex["caption"] = re.sub(r",?\s*for$", "", " ".join(self._ex["caption"].split()))
            self.examples.append(self._ex)
            self._ex = None
        if tag == "section":
            self._section = None
        self._depth -= 1

    def handle_data(self, data):
        if self._h2 and self._section is not None:
            self._section["title"] += data
        if self._grab is not None:
            self._text.append(data)
        if self._ex is not None and self._grab is None and not self._ex["sigs"] and self._ex["plan"] is None:
            self._ex["caption"] += data          # the caption's words before its first signature


def page(path: str = os.path.join(WEBUI, "planref.html")) -> _Page:
    p = _Page()
    with open(path, encoding="utf-8") as f:
        p.feed(f.read())
    return p


def document() -> dict:
    table = help_table()
    entries = [{k: e[k] for k in _FIELDS if k in e} for e in table["entries"]]
    return {"schema": SCHEMA, "made_from": ["webui/planhelp.js", "webui/planref.html"],
            "sections": table["sections"], "entries": entries, "examples": page().examples}


def text() -> str:
    return json.dumps(document(), indent=1, ensure_ascii=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when plan_keys.json is stale; write nothing")
    args = ap.parse_args(argv)
    want = text()
    try:
        with open(OUT, encoding="utf-8") as f:
            have = f.read()
    except FileNotFoundError:
        have = None
    if args.check:
        if have != want:
            print("gen_plan_keys: src/lineinfo_split/plan_keys.json is stale: run scripts/gen_plan_keys.py",
                  file=sys.stderr)
            return 1
        return 0
    if have != want:
        # stdlib only rather than rsi_core.io, so the system python3 the shebang names can write it
        with open(OUT + ".tmp", "w", encoding="utf-8") as f:
            f.write(want)
        os.replace(OUT + ".tmp", OUT)
        print("gen_plan_keys: wrote " + os.path.relpath(OUT, UNIT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
