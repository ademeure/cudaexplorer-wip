#!/usr/bin/env python3
"""Hold every GitHub Actions workflow to four rules, so that it runs only code it names by content and its
token can change nothing:

- the workflow sets `permissions:` at its top level, and no permission in it is `write` (or `write-all`),
  except the write permissions WRITE_ALLOWED grants by name to a release workflow;
- every `uses:` names an action at a full 40-hex commit (a tag or a branch can be moved to other code), or a
  local action (`./...`);
- every actions/checkout step sets `persist-credentials: false`, so no token stays in the working copy for the
  steps after it;
- every `pip install` names each package at one version (`name==version`; an editable folder or an index URL
  as an option's value is fine, a URL to install from is not), and every cargo build, check or test runs
  `--locked`, so CI tests the versions the repository pins.

It reads the text line by line, with no YAML parser. A step's lines are its `uses:` line and the lines after it
indented at least as deep as the `uses:` key. A pip install continued onto another line with a backslash is a
finding, because the lint reads one line. It lints the tracked .github/workflows/*.yml and *.yaml files.

    python3 scripts/workflow_lint.py              # lint the tree's workflows
    python3 scripts/workflow_lint.py --selftest   # prove it can FAIL

Exit codes: 0 clean - 1 a finding, or a self-test failure - 2 error, or no workflow to lint.
"""
import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)")
PINNED = re.compile(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}")
WRITE = re.compile(r"^\s*(permissions:\s*write-all|[\w-]+:\s*write)\s*$")
CARGO = re.compile(r"\bcargo\s+(build|check|test)\b")
PIP = re.compile(r"\bpip3?\s+install\b(.*)")
PIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?==[A-Za-z0-9.+!_-]+")
#: the write permissions a workflow may grant, by its file name, each with the reason it needs them
WRITE_ALLOWED = {
    "publish-images.yml": ({"contents", "packages"},
                           "it attaches the images to a tagged release and pushes them to the package registry"),
}
#: pip's options whose value is the next word: an editable folder, or the index to read
VALUE_OPTIONS = ("-e", "--editable", "-i", "--index-url")
#: where a shell command line moves on to another command
SHELL_BREAKS = ("&&", "||", ";", "|")


def step_lines(lines: list, at: int) -> list:
    """The lines of the step whose `uses:` is lines[at]: it, then each line after it that is blank or indented at
    least as deep as the `uses:` key."""
    key = lines[at].index("uses:")
    out = [lines[at]]
    for line in lines[at + 1:]:
        if line.strip() and len(line) - len(line.lstrip(" ")) < key:
            break
        out.append(line)
    return out


def unpinned(words: list) -> list:
    """The words of a pip install's arguments that name a package at no one version."""
    bad, i = [], 0
    while i < len(words) and words[i] not in SHELL_BREAKS:
        word = words[i]
        if word in VALUE_OPTIONS:
            value = words[i + 1] if i + 1 < len(words) else ""
            if not value or (word in ("-e", "--editable") and "://" in value):
                bad.append(f"{word} {value}".strip())
            i += 2
            continue
        if not word.startswith("-") and not PIN.fullmatch(word):
            bad.append(word)
        i += 1
    return bad


def problems(text: str, name: str = "") -> list:
    """The rules the workflow ``text``, in the file called ``name``, breaks, one finding per rule and line."""
    allowed = WRITE_ALLOWED.get(name, (set(), ""))[0]
    lines = text.splitlines()
    out = []
    if not any(line.startswith("permissions:") for line in lines):
        out.append("the workflow sets no top-level permissions (give it `permissions:` with `contents: read`)")
    for n, line in enumerate(lines, 1):
        code = line.split(" #", 1)[0].rstrip()
        if WRITE.match(code) and code.split(":")[0].strip() not in allowed:
            out.append(f"line {n}: grants the workflow's token write access: {code.strip()}")
        m = USES.match(code)
        if m and not m.group(1).startswith("./"):
            if not PINNED.fullmatch(m.group(1)):
                out.append(f"line {n}: uses {m.group(1)}, which is not pinned to a full commit")
            if m.group(1).startswith("actions/checkout@") and not any(
                    re.fullmatch(r"\s*persist-credentials:\s*false\s*", s) for s in step_lines(lines, n - 1)):
                out.append(f"line {n}: checks out with persist-credentials left on (set it to false)")
        if CARGO.search(code) and "--locked" not in code.split():
            out.append(f"line {n}: runs cargo without --locked")
        m = PIP.search(code)
        if m:
            if code.endswith("\\"):
                out.append(f"line {n}: a pip install continued onto another line, which the lint cannot read")
                continue
            try:
                bad = unpinned(shlex.split(m.group(1)))
            except ValueError:
                bad = [m.group(1).strip()]
            if bad:
                out.append(f"line {n}: pip installs at no one version: {' '.join(bad)}")
    return out


#: a workflow that keeps every rule, with each form the rules allow
CLEAN = """\
name: demo

on: [push, pull_request]

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@1111111111111111111111111111111111111111 # v4.0.0
        with:
          persist-credentials: false
      - name: python
        uses: actions/setup-python@2222222222222222222222222222222222222222 # v5.0.0
        with:
          python-version: "3.12"
      - uses: ./.github/actions/local
      - run: |
          python -m pip install --no-deps pytest==9.1.1 numpy[extra]==2.5.3 -e ./core && python -m pytest -q
          python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
      - run: cargo test --locked --all-targets
"""

#: (old, new, what): an edit of CLEAN, and the one finding it must draw
PLANTS = [
    ("permissions:\n  contents: read\n", "", "no top-level permissions"),
    ("contents: read", "contents: write", "grants the workflow's token write"),
    ("permissions:\n  contents: read\n", "permissions: write-all\n", "grants the workflow's token write"),
    ("actions/setup-python@2222222222222222222222222222222222222222", "actions/setup-python@v5",
     "not pinned to a full commit"),
    ("          persist-credentials: false\n", "", "persist-credentials left on"),
    ("pytest==9.1.1", "pytest", "at no one version: pytest"),
    ("-e ./core", "-e git+https://example.invalid/core.git", "at no one version: -e git+"),
    ("torch==2.9.0", "torch==2.9.0 \\", "continued onto another line"),
    ("cargo test --locked --all-targets", "cargo test --all-targets", "without --locked"),
]


def selftest() -> int:
    failures = []
    if problems(CLEAN):
        failures.append(f"the clean workflow draws findings: {problems(CLEAN)}")
    for old, new, what in PLANTS:
        if old not in CLEAN:
            failures.append(f"the plant's text is not in the clean workflow: {old!r}")
            continue
        found = problems(CLEAN.replace(old, new, 1))
        if len(found) != 1 or what not in found[0]:
            failures.append(f"{old!r} -> {new!r}: want one finding with {what!r}, got {found}")
    for failure in failures:
        print(f"[workflow-lint selftest] FAIL: {failure}")
    print(f"[workflow-lint selftest] {len(PLANTS)} plants, 1 control: {'FAIL' if failures else 'ok'}")
    return 1 if failures else 0


def workflows() -> list:
    listed = subprocess.run(["git", "ls-files", "-z", "--", ".github/workflows/*.yml", ".github/workflows/*.yaml"],
                            cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return [REPO_ROOT / p for p in listed.split("\0") if p]


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args(argv).selftest:
        return selftest()
    try:
        files = workflows()
        found = [f"{p.relative_to(REPO_ROOT)} {x}" for p in files for x in problems(p.read_text(encoding="utf-8"), p.name)]
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[workflow-lint] error: {exc}", file=sys.stderr)
        return 2
    if not files:
        print("[workflow-lint] no tracked workflow to lint", file=sys.stderr)
        return 2
    for f in found:
        print(f"[workflow-lint] {f}")
    print(f"[workflow-lint] {len(files)} workflow(s), {len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
