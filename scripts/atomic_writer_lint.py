#!/usr/bin/env python3
"""Refuse a module that writes a file "atomically" with its own temp file and rename.

rsi_core.io holds the one atomic-write family (atomic_open, atomic_path, atomic_write_bytes/
text/json, stage_files and put_in_place, sync_dir, note_rename, dir_syncs, sweep_temps). By
2026-10-30 more than 300 functions repeated the dance by hand: a temp name (often a fixed
"path.tmp", which two writers share), a write, maybe an fsync, os.replace, maybe a directory
sync. Most never flushed, so a crash could publish an empty file, and each copy had its own idea
of permission bits and symlink safety. This lint keeps new copies out.

A function (module level counts as ``<module>``; nested functions are their own sites) is
flagged when it renames (os.replace, os.rename, os.renames, shutil.move, or a one-argument
.replace() or .rename(), which is pathlib's) and either

- also writes a file itself (open for writing, os.open, os.fdopen, tempfile.mkstemp or
  NamedTemporaryFile, .write_text or .write_bytes, json/pickle/numpy/torch dump or save, a
  shutil copy), or
- renames from a name that spells a temp ("tmp", "temp", ".part", ".new", "staged").

    python3 scripts/atomic_writer_lint.py                # lint the tree
    python3 scripts/atomic_writer_lint.py --update-baseline
    python3 scripts/atomic_writer_lint.py --selftest     # prove it can FAIL

The fix for a finding is to call rsi_core.io. The baseline (scripts/atomic_writer_baseline.txt)
records the sites that rename for another reason (an atomic directory swap, a rotation, a move
of a finished file) or that cannot import rsi_core, each with its reason after a ``#``: an entry
with no reason is not an answer. Entries name a site as ``path::function``, so an edit above it
is not a new site. rsi_core/io.py itself and test files are not scanned.

Exit codes: 0 clean (or all findings baselined) - 1 new finding - 2 error.
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys

import lint_pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(ROOT, "scripts", "atomic_writer_baseline.txt")
#: the helper itself, whose job is exactly this pairing
HELPER = {"core/rsi_core/io.py"}
DEFAULT_HEADER = (
    "# Functions that rename a file next to writing one, or rename from a temp-like name,\n"
    "# without going through rsi_core.io's atomic writers. See scripts/atomic_writer_lint.py.\n"
    "# Each entry says why it is not a hand-rolled atomic writer, or why it cannot use the\n"
    "# shared one. A new site fails until it calls rsi_core.io or is answered here.\n")

RENAMES = {"os.replace", "os.rename", "os.renames", "shutil.move"}
WRITES = {"os.open", "os.fdopen", "tempfile.mkstemp", "tempfile.NamedTemporaryFile",
          "mkstemp", "NamedTemporaryFile", "json.dump", "pickle.dump", "np.save", "np.savez",
          "np.savez_compressed", "numpy.save", "torch.save", "shutil.copy", "shutil.copy2",
          "shutil.copyfile", "shutil.copyfileobj"}
WRITE_METHODS = {"write_text", "write_bytes"}
TEMP_WORDS = re.compile(r"tmp|temp|\.part\b|\.new\b|staged", re.I)
#: what git grep must find in a file before it is parsed
NEEDLE = r"replace\(|rename\(|renames\(|move\("


def dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _open_writes(call: ast.Call) -> bool:
    """open(path, mode) or Path.open(mode) with a writing mode (w, x, a or +)."""
    mode = None
    if dotted(call.func) in ("open", "io.open", "builtins.open"):
        mode = call.args[1] if len(call.args) > 1 else None
    elif isinstance(call.func, ast.Attribute) and call.func.attr == "open":
        mode = call.args[0] if call.args else None
    else:
        return False
    for kw in call.keywords:
        if kw.arg == "mode":
            mode = kw.value
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return bool(set(mode.value) & set("wxa+"))
    return mode is not None             # a computed mode may write


def _rename_source(call: ast.Call):
    """The source argument of a rename call, or None when the call is not a rename."""
    name = dotted(call.func)
    if name in RENAMES:
        return call.args[0] if call.args else None
    if (isinstance(call.func, ast.Attribute) and call.func.attr in ("replace", "rename")
            and len(call.args) == 1 and not call.keywords
            and not isinstance(call.func.value, ast.Constant)):
        return call.func.value            # pathlib: src.replace(dst)
    return None


def _is_write(call: ast.Call) -> bool:
    name = dotted(call.func)
    return (name in WRITES or name.rsplit(".", 1)[-1] in ("mkstemp", "NamedTemporaryFile")
            or (isinstance(call.func, ast.Attribute) and call.func.attr in WRITE_METHODS)
            or _open_writes(call))


def _scan_scope(scope, qual: str, out: list) -> None:
    """Flag scope (its own statements, lambdas included) and recurse into the functions and
    classes defined in it, each a site of its own."""
    renames, writes = [], False
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _scan_scope(node, node.name if qual == "<module>" else f"{qual}.{node.name}", out)
            continue
        stack.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Call):
            src_arg = _rename_source(node)
            if src_arg is not None:
                renames.append((node, src_arg))
            elif _is_write(node):
                writes = True
    for call, src_arg in sorted(renames, key=lambda r: r[0].lineno):
        if writes or TEMP_WORDS.search(ast.unparse(src_arg)):
            out.append((call.lineno, qual,
                        "writes a file and renames it" if writes else "renames from a temp name"))
            return


def scan_source(src: str):
    """Each flagged site as ``(line, site, why)``, one per function."""
    out: list = []
    _scan_scope(ast.parse(src), "<module>", out)
    return sorted(out)


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    base = parts[-1]
    return ("tests" in parts[:-1] or "test" in parts[:-1] or base.startswith("test_")
            or base.endswith("_test.py") or base == "conftest.py")


def tracked(root: str):
    """The tracked .py files that may hold a rename, by git grep; refuse a tree git cannot read."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["LC_ALL"] = "C"
    r = subprocess.run(["git", "-C", root, "grep", "-l", "-z", "--no-color", "--no-full-name",
                        "-E", "-e", NEEDLE, "--", "*.py"], capture_output=True, env=env)
    if r.returncode not in (0, 1) or r.stderr.strip():
        print(f"[atomic-writer] git cannot search {root}: "
              f"{r.stderr.decode(errors='replace').strip()}", file=sys.stderr)
        sys.exit(2)
    for raw in r.stdout.split(b"\0"):
        rel = os.fsdecode(raw)
        if rel and rel not in HELPER and not is_test_path(rel):
            yield rel


def _scan_path(path: str):
    """scan_source of one file: its sites, or the SyntaxError's text when it does not parse."""
    if os.path.islink(path) or not os.path.isfile(path):
        return []                       # a symlink is the same file under another name
    with open(path, encoding="utf-8", errors="replace") as fh:
        src = fh.read()
    try:
        return scan_source(src)
    except SyntaxError as e:
        return str(e)


def collect(root: str):
    findings = []
    rels = list(tracked(root))
    for rel, sites in zip(rels, lint_pool.scan_all(_scan_path, [os.path.join(root, rel) for rel in rels])):
        if isinstance(sites, str):
            print(f"[atomic-writer] cannot parse {rel}: {sites}", file=sys.stderr)
            sys.exit(2)
        findings += [(rel, line, site, why) for line, site, why in sites]
    return sorted(findings)


def load_baseline(path=None):
    """``(keys, header, notes)``: entry keys, the leading comment block and each entry's note."""
    entries, header, notes = set(), [], {}
    try:
        with open(path or BASELINE, encoding="utf-8") as fh:
            for raw in fh:
                key, _, note = raw.partition("#")
                key = key.strip()
                if key:
                    entries.add(key)
                    notes[key] = note.strip()
                elif not entries:
                    header.append(raw)
    except OSError:
        pass
    return entries, header, notes


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    findings = collect(args.root)
    baseline_path = args.baseline or os.path.join(args.root, "scripts", "atomic_writer_baseline.txt")
    baseline, header, notes = load_baseline(baseline_path)
    keys = [f"{p}::{site}" for p, _l, site, _w in findings]
    if args.update_baseline:
        with open(baseline_path, "w", encoding="utf-8") as fh:
            fh.write("".join(header) if header else DEFAULT_HEADER)
            for key in sorted(set(keys)):
                fh.write(f"{key}  # {notes.get(key, '')}\n")
        print(f"baseline updated: {len(set(keys))} site(s) -> {baseline_path}")
        return 0
    unanswered = sorted(k for k in baseline if not notes.get(k))
    stale = sorted(baseline - set(keys))
    new = [(f, k) for f, k in zip(findings, keys) if k not in baseline]
    print(f"[atomic-writer] {len(set(keys))} site(s) rename next to a write or from a temp name; "
          f"{len(set(keys)) - len({k for _f, k in new})} baselined, {len({k for _f, k in new})} NEW, "
          f"{len(stale)} stale baseline entr(ies)")
    for key in unanswered:
        print(f"  baseline entry with no reason: {key}")
    for key in stale:
        print(f"  stale baseline entry (no such site now; delete it): {key}")
    for (p, line, site, why), _k in new:
        print(f"  {p}:{line}  {site}: {why}")
    if new:
        print("\nWrite the file with rsi_core.io instead (atomic_open, atomic_path, "
              "atomic_write_bytes/text/json,\nstage_files and put_in_place). If the rename is "
              "not a hand-rolled atomic write, record it:\n"
              "  python3 scripts/atomic_writer_lint.py --update-baseline\n"
              "and write the reason beside the entry (after its `#`).")
    return 1 if new or unanswered or stale else 0


PROBES = {
    "fixed_temp": "import os, json\ndef save(p, d):\n    with open(p + '.tmp', 'w') as f:\n"
                  "        json.dump(d, f)\n    os.replace(p + '.tmp', p)\n",
    "mkstemp": "import os, tempfile\ndef save(p, b):\n    fd, t = tempfile.mkstemp(dir='.')\n"
               "    os.write(fd, b)\n    os.close(fd)\n    os.rename(t, p)\n",
    "pathlib": "from pathlib import Path\ndef save(p, s):\n    t = Path(str(p) + '.x')\n"
               "    t.write_text(s)\n    t.replace(p)\n",
    "split_helper": "import os\ndef publish(tmp_path, p):\n    os.replace(tmp_path, p)\n",
    "nested": "import os\ndef outer():\n    def inner(p):\n        with open(p + '.part', 'wb') as f:\n"
              "            f.write(b'x')\n        os.replace(p + '.part', p)\n    return inner\n",
    "method": "import os, shutil\nclass S:\n    def put(self, src, dst):\n"
              "        shutil.copyfile(src, dst + '.new')\n        shutil.move(dst + '.new', dst)\n",
    "module": "import os\nopen('x.tmp', 'w').write('1')\nos.replace('x.tmp', 'x')\n",
}
CONTROLS = {
    "str_replace": "def f(s):\n    return s.replace('a', 'b')\n",
    "move_finished": "import os\ndef rotate(log):\n    os.rename(log, log + '.1')\n",
    "helper": "from rsi_core.io import atomic_write_json\ndef save(p, d):\n    atomic_write_json(p, d)\n",
    "read_then_rename": "import os\ndef adopt(src, dst):\n    with open(src) as f:\n"
                        "        f.read()\n    os.rename(src, dst)\n",
    "write_elsewhere": "import os\ndef a(p):\n    open(p, 'w').write('x')\ndef b(old, new):\n"
                       "    os.rename(old, new)\n",
}


def selftest() -> int:
    """A lint that cannot fail is indistinguishable from one that always passes."""
    bad = []
    for name, src in PROBES.items():
        if not scan_source(src):
            bad.append(f"probe {name} was not flagged")
    for name, src in CONTROLS.items():
        if scan_source(src):
            bad.append(f"control {name} was flagged: {scan_source(src)}")
    nested = scan_source(PROBES["nested"])
    if [s for _l, s, _w in nested] != ["outer.inner"]:
        bad.append(f"nested site named {nested}")
    method = scan_source(PROBES["method"])
    if [s for _l, s, _w in method] != ["S.put"]:
        bad.append(f"method site named {method}")
    if is_test_path("pkg/mod.py") or not is_test_path("pkg/tests/x.py") \
            or not is_test_path("pkg/test_x.py"):
        bad.append("is_test_path misreads a path")
    for line in bad:
        print(f"[atomic-writer selftest] FAIL: {line}")
    print(f"[atomic-writer selftest] {len(PROBES)} probes, {len(CONTROLS)} controls: "
          f"{'FAIL' if bad else 'ok'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
