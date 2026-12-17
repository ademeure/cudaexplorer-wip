#!/usr/bin/env python3
"""regflow.noncontrol: the schema-derived certified-non-control allowlist.

A root is certified non-control when no variant has an operand marked
`branch_target` (the schema's pc-relative immediate target encoding), it is
not a CFG terminator (verify_barriers.BOUNDARY_ROOTS or BSSY), and it is not
a regflow control-overlay root. Register-target transfers carry no marker but
fail the other two tests. program.py exempts these roots from the
unknown-root function-level refusal: an `rw.unknown` root that cannot be a
hidden branch keeps only the opaque full-fence semantics.

Regenerate after any schema.json change (the generator asserts the control
roots are out and FMNMX3/UTCBAR/ARRIVES in):

    python3 tools/stall/regflow/noncontrol.py --regen
"""

import argparse
import hashlib
import json
import os
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from verify_barriers import BOUNDARY_ROOTS  # noqa: E402
from regflow.program import CALL_OVERLAY, is_indirect_root  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.join(_HERE, "noncontrol_roots.json")
# the repo root, three levels up
DEFAULT_SCHEMA = os.path.normpath(
    os.path.join(_HERE, "..", "..", "..", "schema.json"))

# tripwires, never the filter: the derivation must exclude these by itself
_MUST_EXCLUDE = ("BRA", "BRX", "CALL", "RET", "JMP", "JCAL", "BSSY",
                 "BSYNC")
# plain data-path roots that must pass when the schema has them
_MUST_INCLUDE = ("FMNMX3", "UTCBAR", "ARRIVES")


def _variant_has_branch_target(variant):
    for op in variant.get("operands", []) or []:
        if "branch_target" in op:
            return True
        for sub in op.get("sub_operands", []) or []:
            if "branch_target" in sub:
                return True
    return False


def derive(schema):
    """schema dict -> (sorted allowlist, sorted excluded, root count)."""
    by_root = {}
    for v in schema["variants"].values():
        by_root.setdefault(v.get("base_name", "?"), []).append(v)
    allow, excluded = [], []
    for root, variants in by_root.items():
        control = (any(_variant_has_branch_target(v) for v in variants)
                   or root in BOUNDARY_ROOTS
                   or root == "BSSY"
                   or root in CALL_OVERLAY
                   or is_indirect_root(root))
        (excluded if control else allow).append(root)
    return sorted(allow), sorted(excluded), len(by_root)


def _sanity(allow, excluded):
    problems = []
    allow_set = set(allow)
    for r in _MUST_EXCLUDE:
        if r in allow_set:
            problems.append("%s is allowlisted — control root leaked" % r)
    present = allow_set | set(excluded)
    for r in _MUST_INCLUDE:
        if r in present and r not in allow_set:
            problems.append("%s is in the schema but NOT allowlisted — "
                            "marker over-matches" % r)
    return problems


def generate(schema_path=DEFAULT_SCHEMA, out_path=ARTIFACT):
    with open(schema_path, "rb") as f:
        raw = f.read()
    schema = json.loads(raw)
    allow, excluded, n_roots = derive(schema)
    problems = _sanity(allow, excluded)
    if problems:
        for p in problems:
            print("SANITY FAIL: %s" % p, file=sys.stderr)
        raise SystemExit("noncontrol allowlist NOT written — investigate "
                         "the branch_target marker before shipping")
    doc = {
        "_meta": {
            "generator": "python3 tools/stall/regflow/noncontrol.py --regen",
            "criteria": "no variant with a branch_target operand/"
                        "sub-operand; not a cfg.py terminator "
                        "(BOUNDARY_ROOTS|BSSY); not a regflow overlay "
                        "root (CALL_OVERLAY, BRX*/JMX*/JCAL*)",
            "schema": os.path.relpath(schema_path, os.path.join(
                _HERE, "..", "..", "..")),
            "schema_arch": schema.get("arch"),
            "schema_sha256": hashlib.sha256(raw).hexdigest(),
            "n_roots_schema": n_roots,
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
    """The committed allowlist; empty when absent, which fails closed."""
    try:
        with open(path) as f:
            return frozenset(json.load(f)["roots"])
    except (OSError, ValueError, KeyError):
        return frozenset()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="schema-derived certified-non-control root allowlist")
    ap.add_argument("--regen", action="store_true",
                    help="regenerate the committed artifact")
    ap.add_argument("--schema", default=DEFAULT_SCHEMA)
    ap.add_argument("--out", default=ARTIFACT)
    args = ap.parse_args(argv)
    if not args.regen:
        ap.error("nothing to do (use --regen)")
    doc = generate(args.schema, args.out)
    m = doc["_meta"]
    print("wrote %s: %d/%d roots allowlisted (excluded: %s)"
          % (args.out, m["n_allowlisted"], m["n_roots_schema"],
             ", ".join(m["excluded"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
