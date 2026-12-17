"""Bake the verifier identity's slow part into an image (``identity``'s
module docstring): run :func:`identity.identity` once at image build, with an
empty digest cache, and write what it computed, every file digest and every
module env scan, to one sealed file a fresh container names with
``$KBOX_IDENTITY_BAKED``. Each digest is bound to its file's realpath, size
and mtime_ns; each scan to the scanned bytes' sha256 and the scanner
(``identity._parser_digest``). Environment values are never written: the
identity reads them live.

    python -m kernelbox.sassedit.identity_bake OUT

writes OUT, then checks it: a fresh process with an empty cache and
``KBOX_IDENTITY_BAKED=OUT`` must compute the SAME identity (the same code
path as every reader: :func:`identity.identity`), else OUT is removed and
the exit status is 1. Any identity failure (None) is exit status 1 and no
file. The check's counters (``identity.bake_status``) are printed: a
complete bake hashes and parses ~nothing.

    python -m kernelbox.sassedit.identity_bake --check OUT

is that check alone (prints one JSON line: the identity's digest and the
counters).
"""
from __future__ import annotations

from kerneltools.sassedit import session as _session

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

from rsi_core.idwalk import Unusable as _Unusable
from rsi_core.io import atomic_write_bytes

from kerneltools.sassedit import identity as _identity


def _ident_digest(ident) -> str | None:
    return None if ident is None else hashlib.sha256(
        json.dumps(ident, sort_keys=True).encode()).hexdigest()


def collect() -> tuple:
    """(identity, body): :func:`identity.identity` now and every digest and scan it computed; (None,
    None) when it fails."""
    ident = _identity.identity()
    if ident is None:
        return None, None
    memo = _identity._memo
    files: dict = {}
    clash: set = set()

    def put(real, key, algo, digest):
        if key is None or not digest:
            return
        e = files.setdefault(real, [key[2], key[3], {}])
        if e[0] != key[2] or e[1] != key[3] or e[2].get(algo, digest) != digest:
            clash.add(real)  # moved while it was walked: leave it out
        e[2][algo] = digest
    for (real, key, algo), digest in list(memo("digests").items()):
        put(real, list(key), algo, digest)
    for root, man in list(memo("trees").items()):
        for rel, val in man.items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], list):
                put(os.path.realpath(os.path.join(root, rel)), val[0], "sha256", val[1])
    for real in clash:
        files.pop(real, None)
    body = {"parser": _identity._parser_digest(), "files": files, "reads": dict(memo("reads_by_sha"))}
    return ident, body


def write(out: str, body: dict) -> None:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    head = json.dumps({"format": _identity.BAKED_FORMAT,
                       "seal": hashlib.sha256(raw).hexdigest()}).encode()
    atomic_write_bytes(out, head + b"\n" + raw, fsync=False)


def check(out: str) -> dict:
    """The identity a fresh process computes with ``out`` baked: {"identity", "status"}."""
    with tempfile.TemporaryDirectory(prefix="identity_bake.") as xdg:
        env = dict(os.environ, XDG_CACHE_HOME=xdg, KBOX_IDENTITY_BAKED=os.path.abspath(out))
        argv = [sys.executable] + (["-B"] if sys.flags.dont_write_bytecode else []) + [
            "-m", "kerneltools.sassedit.identity_bake", "--check", out]
        r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError("the check process failed (rc %d): %s"
                           % (r.returncode, (r.stdout + r.stderr)[-2000:]))
    return json.loads(r.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--check", action="store_true",
                    help="only compute the identity under OUT and print it (JSON)")
    a = ap.parse_args(argv)
    try:
        return _bake(a)
    except _Unusable as e:     # libidwalk missing or stale: its text names the fix
        if not a.check and os.path.lexists(a.out):
            os.unlink(a.out)  # never leave an older bake named
        return _session.refuse("identity_bake: %s: nothing baked" % e, rc=1, file=sys.stderr)


def _bake(a) -> int:
    if a.check:
        ident = _identity.identity()
        _session.emit(json.dumps({"identity": _ident_digest(ident), "why": _identity.last_refusal(),
                          "status": _identity.bake_status()}))
        return 0 if ident is not None else 1
    ident, body = collect()
    if ident is None:
        if os.path.lexists(a.out):
            os.unlink(a.out)  # never leave an older bake named
        return _session.refuse("identity_bake: no identity here, nothing baked", rc=1, file=sys.stderr)
    write(a.out, body)
    try:
        got = check(a.out)
    except Exception as e:  # the check could not run: no bake
        os.unlink(a.out)
        return _session.refuse("identity_bake: %s: removed %s" % (e, a.out), rc=1, file=sys.stderr)
    want = _ident_digest(ident)
    st = got.get("status") or {}
    _session.emit("identity_bake: %s: %d files, %d scans; a fresh process: identity %s, "
          "hashed %s, parsed %s, baked digests %s, baked scans %s"
          % (a.out, len(body["files"]), len(body["reads"]),
             "SAME" if got.get("identity") == want else "DIFFERENT",
             st.get("hashed"), st.get("parsed"), st.get("baked_digests"), st.get("baked_reads")),
          flush=True)
    if got.get("identity") != want:
        os.unlink(a.out)
        return _session.refuse("identity_bake: a fresh process computed another identity under the bake "
              "(%s): removed %s" % (got.get("why") or got.get("identity"), a.out), rc=1, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
