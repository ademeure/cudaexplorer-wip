#!/usr/bin/env python3
"""kg_check: the secret judge's binary, scripts/kg-check, and a run of every repo lint.

The Rust binary in scripts/kg-check is secret_lint's one judge (`kg-check secrets`, src/secrets.rs):
secret_lint.py finds it through binary() here and holds no judge of its own. Build it with `make kg-check`.
KG_CHECK_BIN names another binary, which must be built from these sources too.

The binary is current when the source identity ``make kg-check`` built it with (it passes
``source_digest()`` to cargo as KG_CHECK_SOURCE) equals the identity of the crate's sources now: a sha256
over Cargo.toml, Cargo.lock, build.rs when there is one and every .rs file under src/, read directly, so no
git is needed. It is asked for its identity before every call, and a missing, stale or broken binary is
refused with a message naming ``make kg-check``.

    python3 scripts/kg_check.py --source   # the identity make kg-check stamps
    python3 scripts/kg_check.py --check    # is the binary secret_lint runs built from these sources?
    python3 scripts/kg_check.py --all      # every repo lint one after another, each with its whole output
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
#: the crate beside this file
CRATE = Path(__file__).resolve().parent / "kg-check"
DEFAULT_BIN = CRATE / "target" / "release" / "kg-check"
BUILD = "make kg-check"
FIX = f"build it with `{BUILD}`"
#: how long the binary may take over one call; it reads the tree in about a second, so this is a hang
TIMEOUT_S = 300


def _refuse(message: str):
    print(message, file=sys.stderr)
    raise SystemExit(2)


def source_digest(crate: Path = CRATE, fix: str = FIX) -> str:
    """The identity of the crate's build inputs: a sha256 over Cargo.toml, Cargo.lock, build.rs when there is
    one and every .rs file under src/, in the sorted order of their paths in the crate, each as the path, a NUL,
    the byte length in decimal, a NUL and the bytes. Only .rs files, so that an editor's swap file never makes
    the build look stale; an include_str! input has to be added here first. A dangling symlink is no build input, because cargo cannot read it either (an
    editor's lock file, such as Emacs's .#main.rs, is one), so it is left out. A refusal ends in ``fix``, which
    binary() passes on."""
    names = ["Cargo.toml", "Cargo.lock"] + (["build.rs"] if os.path.exists(crate / "build.rs") else [])
    for top, dirs, files in os.walk(crate / "src"):
        for d in dirs:      # os.walk would not follow it, and cargo would compile what it holds
            if os.path.islink(os.path.join(top, d)):
                _refuse(f"kg-check: {os.path.join(top, d)} is a symlinked folder, which the source identity does "
                        f"not follow; {fix}")
        names += [os.path.relpath(os.path.join(top, f), crate).replace(os.sep, "/") for f in files
                  if f.endswith(".rs") and os.path.exists(os.path.join(top, f))]
    h = hashlib.sha256()
    for rel in sorted(names):
        try:
            data = (crate / rel).read_bytes()
        except OSError as e:
            _refuse(f"kg-check: cannot read {crate / rel} for the source identity ({e}); {fix}")
        h.update(b"%s\0%d\0" % (rel.encode("utf-8", "surrogateescape"), len(data)))
        h.update(data)
    return h.hexdigest()


#: how long the binary may take to state its source identity, in seconds: it prints a constant, so a binary that
#: has not answered in this long is hung
SOURCE_SECONDS = 10


def run_bounded(argv, data: bytes = b"", seconds: float = TIMEOUT_S, env=None):
    """(stdout, stderr, exit status) of argv fed ``data``, or None when it outlived ``seconds``: it is then killed and
    reaped, and its pipes are closed unread, so a child it left holding them cannot keep the call waiting. It runs
    in this process's own session and process group, so whatever stops this process's group (timeout(1), a
    terminal's Ctrl-C or hang-up) stops it and its children too. An OSError (it cannot start) is raised."""
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        out, err = p.communicate(data, timeout=seconds)
        return out, err, p.returncode
    except subprocess.TimeoutExpired:
        return None
    finally:
        if p.returncode is None:        # timed out, or this process is being stopped: no binary outlives the call
            p.kill()
            p.wait()
        for pipe in (p.stdin, p.stdout, p.stderr):
            if pipe:
                pipe.close()


def binary(fix: str = FIX) -> str:
    """The kg-check binary secret_lint runs (KG_CHECK_BIN, else the crate's release build), asked now, before the
    secret call that runs it, which source it is built from: its stamp, the binary's own statement of
    the sources it was built from, must match the crate's sources now, a freshness check and not an attestation.
    A missing, stale or broken one is refused, with ``fix`` saying what to do. A refusal prints this file's own words, the binary's path and its
    exit status, never anything it wrote."""
    named = (os.environ.get("KG_CHECK_BIN") or "").strip()
    path = os.path.abspath(named) if named else str(DEFAULT_BIN)
    where = f"KG_CHECK_BIN={named}" if named else path
    want = source_digest(fix=fix)
    if not os.path.isfile(path) or not os.access(path, os.X_OK):
        _refuse(f"kg-check: there is no binary at {where}; {fix}")
    try:
        answer = run_bounded([path, "source"], seconds=SOURCE_SECONDS)
    except OSError as e:
        _refuse(f"kg-check: {where} does not run ({type(e).__name__}); {fix}")
    if answer is None:
        _refuse(f"kg-check: {where} stated no source identity in {SOURCE_SECONDS} s and was stopped; {fix}")
    out, _err, rc = answer
    if rc != 0:
        _refuse(f"kg-check: {where} exited {rc} when asked its source; {fix}")
    if out.decode("ascii", "replace").strip() != want:
        _refuse(f"kg-check: {where} is stale: the source identity it states is not that of the crate's sources now, "
                f"or it states none (a plain cargo build); {fix}")
    return path


#: every repo lint, as `make lint` runs them from the checkout's root
LINTS = (
    ("secret_lint", ["scripts/secret_lint.py"]),
    ("privacy_scan", ["scripts/privacy_scan.py"]),
    ("workflow_lint", ["scripts/workflow_lint.py"]),
    ("vendor_manifest_lint", ["scripts/vendor_manifest_lint.py"]),
    ("tracked_ignored_check", ["scripts/tracked_ignored_check.py"]),
    ("atomic_writer_lint", ["scripts/atomic_writer_lint.py"]),
    ("mp_start_method_lint", ["scripts/mp_start_method_lint.py"]),
    ("tree_scan_lint", ["scripts/tree_scan_lint.py"]),
    ("python_floor", ["scripts/python_floor.py"]),
    ("docs_check", ["scripts/docs.py", "check"]),
)


def run_all() -> int:
    """The lints over this checkout, one after another: each one's whole output and seconds, in this order. The
    exit status is 2 when any lint exited with anything but 0 or 1 (it refused or could not run), else 1 when any
    found something, else 0. secret_lint refuses for itself without the binary, so a machine without it still
    runs the others, and its refusals exit 1, so --all counts them as a finding. One at a time, because the
    pooled ones each run up to eight workers."""
    if sys.version_info < (3, 11):
        # several lints read pyproject.toml with tomllib and use newer grammar: say so once, not as tracebacks
        print(f"kg-check: the lints need Python 3.11 or later, and {sys.executable} is "
              f"{sys.version_info.major}.{sys.version_info.minor}. Run them under a newer one, for example:\n"
              f"    uv run --no-project --python 3.12 make lint", file=sys.stderr)
        return 2
    started = time.monotonic()
    codes = []
    for name, argv in LINTS:
        t0 = time.monotonic()
        r = subprocess.run([sys.executable, *argv], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        text = r.stdout.decode(errors="replace")
        codes.append(r.returncode)
        print(f"== {name}: {'ok' if r.returncode == 0 else f'FAILED (exit {r.returncode})'} "
              f"in {time.monotonic() - t0:.1f} s")
        print(text, end="" if text.endswith("\n") or not text else "\n", flush=True)
    print(f"kg-check: {codes.count(0)} of {len(LINTS)} lints passed in {time.monotonic() - started:.1f} s")
    if any(code not in (0, 1) for code in codes):
        return 2
    return 1 if 1 in codes else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--source", action="store_true", help="print the crate's source identity")
    what.add_argument("--check", action="store_true",
                      help="refuse unless the binary secret_lint runs is built from the crate's sources now")
    what.add_argument("--all", action="store_true", help="run every repo lint one after another")
    args = ap.parse_args(argv)
    if args.source:
        print(source_digest())
        return 0
    if args.check:
        print(f"kg-check: {binary()} is built from the sources now ({source_digest()})")
        return 0
    return run_all()


if __name__ == "__main__":
    sys.exit(main())
