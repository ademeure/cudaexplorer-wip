#!/usr/bin/env python3
"""regflow.movable: the schema-derived certified-movable root allowlist.

A name-keyed fence vocabulary fails open: a sync root that gains an exact
(empty) register rule falls through classify_mem to NON_MEM (CCTL.IVALL was
hoisted over UCGABAR_WAIT on cub::DeviceScanKernel). So only roots on this
committed allowlist get NON_MEM; every other fall-through fences.

A root is certified when it is outside every blocking vocabulary and, for
every fleet-schema variant with a sample, sass_rw certifies it with the
learned tier off (a known rule, not a barrier), it writes at least one
register-file unit (which mechanically excludes ACQBULK, UCGABAR_*, BPT,
...), and it has no bracketed operand outside the constant banks. Unsampled
variants are skipped; classify_mem's bracket backstop runs first anyway. NOP
is the one recorded exception.

Regenerate after any schema or sass_rw rule change (the generator asserts
known sync roots are out and data-path roots in):

    python3 tools/stall/regflow/movable.py --regen
"""

import argparse
import glob
import hashlib
import json
import os
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw  # noqa: E402
from verify_barriers import BOUNDARY_ROOTS  # noqa: E402
from analyze_deps import CTRL_FLOW  # noqa: E402
from regflow import memdeps  # noqa: E402
from regflow.program import CALL_OVERLAY, is_indirect_root  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.join(_HERE, "movable_roots.json")
# the repo root, three levels up
_REPO = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
SCHEMA_GLOB = os.path.join(_REPO, "schemas", "sm_*", "schema.json")

# the one documented zero-write exception
_EXCEPTIONS = {"NOP": "padding op: zero writes BY DESIGN, no side "
                      "effects; the only zero-write root granted "
                      "mobility"}

# tripwires, never the filter: the derivation must produce these by itself
_MUST_EXCLUDE = ("ACQBULK", "ACQSHMINIT", "ENDCOLLECTIVE", "UCGABAR_ARV",
                 "UCGABAR_WAIT", "CGAERRBAR", "UTCBAR", "BPT", "PMTRIG",
                 "RPCMOV", "BAR", "MEMBAR", "DEPBAR", "WARPSYNC", "EXIT",
                 "BRA", "CALL", "RET", "LDG", "STG", "ATOMG", "RED")
# data-path roots that must certify when the fleet has them (FP64 included)
_MUST_INCLUDE = ("IADD3", "IMAD", "FFMA", "FADD", "MOV", "LOP3", "ISETP",
                 "SEL", "S2R", "PRMT", "SHF", "UFFMA", "F2FP", "HFMA2",
                 "DADD", "DMUL", "DFMA", "DSETP")

_PREFIXES = (memdeps._ATOMIC_PREFIXES + memdeps._TMA_PREFIXES
             + memdeps._STORE_PREFIXES + memdeps._OPAQUE_PREFIXES)


def _blocking_vocab():
    bs = memdeps._barsets()
    return (memdeps.FENCE_ROOTS | memdeps.SYSTEM_OPAQUE_ROOTS
            | memdeps.PLAIN_LOAD_ROOTS | bs["atomics"] | bs["stores"]
            | bs["tma"] | bs["modal"] | frozenset(CTRL_FLOW)
            | frozenset(BOUNDARY_ROOTS) | {"BSSY", "LDGSTS"}
            | CALL_OVERLAY)


def _root_reason(root, samples, block):
    """None when certified movable, else the exclusion reason."""
    if root in _EXCEPTIONS:
        return None
    if root in block or root.startswith(_PREFIXES) \
            or is_indirect_root(root):
        return "vocab"
    classified = 0
    for _arch, text in samples:
        text = (text or "").strip()
        if not text:
            continue  # unsampled
        try:
            c = sass_rw.classify(text, allow_guess=True)
        except Exception:
            return "classify_raises"
        if c.unknown:
            return "rw_unknown"
        if getattr(c, "barrier", False):
            return "rw_barrier"
        if not c.writes:
            return "no_register_writes"
        try:
            parsed = sass_rw.parse_inst(text)
        except Exception:
            return "parse_raises"
        for op in parsed[4]:
            core = op.lstrip("!-~|")
            if "[" in core and not core.startswith(("c[", "cx[")):
                return "memory_operand"
        classified += 1
    if not classified:
        return "no_classified_sample"
    return None


def derive(schemas):
    """{arch: schema} -> (sorted allowlist, {root: reason}, n_roots), with the
    learned tier disabled so the artifact never depends on the loaded file."""
    roots = {}
    for arch in sorted(schemas):
        for v in schemas[arch]["variants"].values():
            r = v.get("base_name", "?")
            roots.setdefault(r, []).append((arch, v.get("sample_disasm")))
    block = _blocking_vocab()
    state = sass_rw._resource_state()
    saved = (state.LEARNED, state.SYNTH, state.SYNTH_BARRIERS)
    state.LEARNED, state.SYNTH, state.SYNTH_BARRIERS = {}, {}, set()
    try:
        allow, excluded = [], {}
        for r, samples in sorted(roots.items()):
            reason = _root_reason(r, samples, block)
            if reason is None:
                allow.append(r)
            else:
                excluded[r] = reason
    finally:
        state.LEARNED, state.SYNTH, state.SYNTH_BARRIERS = saved
    return sorted(allow), excluded, len(roots)


def _sanity(allow, excluded):
    problems = []
    allow_set = set(allow)
    for r in _MUST_EXCLUDE:
        if r in allow_set:
            problems.append("%s is allowlisted — sync/memory/control "
                            "root leaked" % r)
    present = allow_set | set(excluded)
    for r in _MUST_INCLUDE:
        if r in present and r not in allow_set:
            problems.append("%s is in the schema fleet but NOT "
                            "allowlisted (%s) — derivation signal "
                            "over-excludes"
                            % (r, excluded.get(r, "?")))
    return problems


def _schema_paths():
    return sorted(glob.glob(SCHEMA_GLOB))


def generate(out_path=ARTIFACT):
    paths = _schema_paths()
    if not paths:
        raise SystemExit("no fleet schemas found at %s" % SCHEMA_GLOB)
    schemas, shas = {}, {}
    for p in paths:
        arch = os.path.basename(os.path.dirname(p))
        with open(p, "rb") as f:
            raw = f.read()
        shas[arch] = hashlib.sha256(raw).hexdigest()
        schemas[arch] = json.loads(raw)
    allow, excluded, n_roots = derive(schemas)
    problems = _sanity(allow, excluded)
    if problems:
        for pr in problems:
            print("SANITY FAIL: %s" % pr, file=sys.stderr)
        raise SystemExit("movable allowlist NOT written — investigate "
                         "the derivation signal before shipping")
    doc = {
        "_meta": {
            "generator": "python3 tools/stall/regflow/movable.py --regen",
            "criteria": "outside every blocking vocabulary; EVERY "
                        "sampled variant: sass_rw analytic rule (learned "
                        "tier disabled), >=1 register-file write, no "
                        "non-constant bracketed operand; >=1 classified "
                        "sample per root; consumed FAIL-CLOSED at "
                        "memdeps.classify_mem's NON_MEM fall-through",
            "exceptions": dict(_EXCEPTIONS),
            "schemas": shas,
            "n_roots_union": n_roots,
            "n_allowlisted": len(allow),
            "excluded": excluded,
        },
        "roots": allow,
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    return doc


def load_allowlist(path=ARTIFACT):
    """The committed allowlist; empty when absent, so the fall-through fences."""
    try:
        with open(path) as f:
            return frozenset(json.load(f)["roots"])
    except (OSError, ValueError, KeyError):
        return frozenset()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="schema-derived certified-movable root allowlist")
    ap.add_argument("--regen", action="store_true",
                    help="regenerate the committed artifact")
    ap.add_argument("--out", default=ARTIFACT)
    args = ap.parse_args(argv)
    if not args.regen:
        ap.error("nothing to do (use --regen)")
    doc = generate(args.out)
    m = doc["_meta"]
    print("wrote %s: %d/%d roots allowlisted over %d schemas"
          % (args.out, m["n_allowlisted"], m["n_roots_union"],
             len(m["schemas"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
