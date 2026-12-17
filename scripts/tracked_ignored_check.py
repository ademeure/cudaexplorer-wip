#!/usr/bin/env python3
"""Refuse a tracked file that a .gitignore rule also matches.

Git keeps tracking such a file, so `git status` hides the conflict until a tree
is rebuilt from files (`git add -A` into a fresh repo once dropped 17 .cubin
fixtures). Fix with a precise `!` exception for a fixture, or `git rm --cached`
for a build output; this check does not guess which.

    python3 scripts/tracked_ignored_check.py            # check this tree
    python3 scripts/tracked_ignored_check.py --selftest # prove it can FAIL

Exit codes: 0 clean - 1 tracked files are ignored - 2 error.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(repo, *args, check=True):
    return subprocess.run(["git", "-C", repo, *args], check=check, capture_output=True, text=True)


def tracked_ignored(repo):
    """Tracked paths that the standard exclude rules also match."""
    out = _git(repo, "ls-files", "-z", "--cached", "--ignored", "--exclude-standard").stdout
    return [p for p in out.split("\0") if p]


def matching_rules(repo, paths):
    """`source:line:pattern` of the rule that ignores each path."""
    if not paths:
        return {}
    res = subprocess.run(
        ["git", "-C", repo, "check-ignore", "-v", "--no-index", "-z", "--stdin"],
        input="\0".join(paths) + "\0", capture_output=True, text=True)
    fields = res.stdout.split("\0")
    rules = {}
    # -v -z output: source, linenum, pattern, pathname per record
    for i in range(0, len(fields) - 3, 4):
        src, line, pat, path = fields[i:i + 4]
        rules[path] = f"{src}:{line}:{pat}"
    return rules


def check(repo, quiet=False):
    paths = tracked_ignored(repo)
    if not paths:
        if not quiet:
            print("tracked_ignored_check: OK (no tracked file is ignored)")
        return 0
    rules = matching_rules(repo, paths)
    print(f"tracked_ignored_check: FAIL -- {len(paths)} tracked file(s) "
          "match an ignore rule; `git add -A` into a fresh repo would drop "
          "them.")
    for p in paths:
        print(f"  {p}    <- {rules.get(p, '?')}")
    print("Fix: a real fixture gets a precise `!` exception beside the rule; "
          "a build output gets `git rm --cached`.")
    return 1


def selftest():
    """Positive control: a force-added ignored file fails, a `!` exception passes."""
    with tempfile.TemporaryDirectory(prefix="tracked_ignored_") as d:
        _git(d, "init", "-q")
        os.makedirs(os.path.join(d, "sub", "fixtures"))
        with open(os.path.join(d, "sub", ".gitignore"), "w") as f:
            f.write("*.cubin\n")
        with open(os.path.join(d, "sub", "fixtures", "k.cubin"), "wb") as f:
            f.write(b"\x7fELF")
        _git(d, "add", "sub/.gitignore")
        _git(d, "add", "-f", "sub/fixtures/k.cubin")
        bad = tracked_ignored(d)
        if bad != ["sub/fixtures/k.cubin"]:
            print(f"selftest FAIL: expected the forced file, got {bad}")
            return 1
        rule = matching_rules(d, bad).get("sub/fixtures/k.cubin", "")
        if not rule.endswith(":1:*.cubin"):
            print(f"selftest FAIL: rule attribution wrong: {rule!r}")
            return 1
        with open(os.path.join(d, "sub", ".gitignore"), "a") as f:
            f.write("!fixtures/*.cubin\n")
        good = tracked_ignored(d)
        if good:
            print(f"selftest FAIL: `!` exception not honoured: {good}")
            return 1
    print("tracked_ignored_check selftest: OK (forced ignored file caught; "
          "`!` exception clears it)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--repo", default=ROOT)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        return selftest() if args.selftest else check(args.repo, args.quiet)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"tracked_ignored_check: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
