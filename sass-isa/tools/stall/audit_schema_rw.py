#!/usr/bin/env python3
"""Completeness audit of the stall RW classifier against the canonical SASS spec.

The conservative never-under-stall guarantee rests on a COMPLETE
producer->consumer dependency graph: every register an instruction actually
reads or writes must be seen by ``sass_rw.classify()``.  If an operand is
silently dropped, its dependency edge never exists, so no floor, repair or
barrier can cover it, and that is a real GPU under-stall.  ``schema.json`` is
the oracle-gated operand model for the FULL ISA — every encoding variant
carries a canonical ``sample_disasm`` — so it is the ground truth for "did we
miss an operand", including rare opcodes the stall corpus never exercised.

CHECKS, per variant, with its sample_disasm rendered using DISTINCT registers
per operand token so a fully-dropped operand becomes detectable:

  COVERAGE  every rendered register base must appear in classify().reads or
            .writes.  A miss is a fully-dropped operand and a guaranteed
            dropped dependency.  This is the HARD invariant; ``--gate`` exits
            non-zero on any miss.
  FALLBACK  classify().unknown is True when the opcode has NEITHER an analytic
            rule NOR a confident learned width, so every operand falls to
            ``UNKNOWN_DEP_WIDTH`` (1 by default).  Width 1 is exact for
            single-register ops but UNDER-covers a multi-register operand
            (pair, quad, texel span).  Reported, not gated.

SCOPE.  schema.json models operands at the ENCODING level — which bit field is
a register — NOT at the DATAFLOW level: it carries no register-PAIR width and
no read/write ROLE, both of which are semantic.  So this audit proves operand
COVERAGE, not width or role.  FP64 pair widths and memory address spans ride
hand-audited analytic rules (sass_rw.LEARNED_SKIP) and are validated by the
corpus plus the conservative slack_under gates, not here.

USAGE
  python3 audit_schema_rw.py                       # canonical schema.json
  python3 audit_schema_rw.py --schema PATH         # a specific schema
  python3 audit_schema_rw.py --all-arches          # every schemas/<arch>/
  python3 audit_schema_rw.py --gate                # exit 1 if any drop
  python3 audit_schema_rw.py --json out.json       # machine-readable report
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tools/ holds the rsi_core link, so a run with no venv finds it
import sass_rw  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fallback families that might carry multi-register operands: a coarse upper
# bound for prioritization, never a gate (QMUL4 packs 4 lanes in one register,
# UTCHMMA writes tensor memory); confirm against real instances.
_MULTIREG_PREFIX = ("TEX", "TLD", "TXD", "TMML", "TXQ", "FOOTPRINT",  # texture
                    "SULD", "SUST", "SUATOM", "SUQUERY",  # surface
                    "Q",  # quad ALU
                    "UTC", "JMXU", "OMMA", "QMMA", "HMMA", "IMMA")  # tensor
_FP64 = ("DADD", "DMUL", "DFMA", "DSETP", "DSET", "DMNMX", "DADD2",
         "DMMA", "UTCQMMA", "UTCOMMA")


def distinctify(disasm):
    """Rewrite each register token to a distinct base (R/UR 4 apart so pairs stay
    disjoint, P/UP small ids) so a dropped operand shows -> (text, bases)."""
    cnt = {"R": 0, "UR": 0, "P": 0, "UP": 0}
    inj = set()

    def repl(m):
        kind, num, suf = m.group(1), m.group(2), m.group(3) or ""
        if num in ("Z", "T"):
            return m.group(0)
        cnt[kind] += 1
        if kind in ("R", "UR"):
            base = cnt[kind] * 4 + 4  # 8, 12, 16, ...  (pairs disjoint)
        else:
            base = min(cnt[kind] - 1, 6)  # P0..P6 / UP0..UP6
        inj.add(f"{kind}{base}")
        return f"{kind}{base}{suf}"

    return sass_rw.REG_RE.sub(repl, disasm), inj


def _missed_operands(disasm):
    """Dropped operands by per-token isolation -> [(token_index, sentinel)].

    Each register token in turn goes to a far sentinel (R/UR200, P6) with the
    rest at low bases, and the sentinel must appear in classify's sets. A wide
    span from another operand cannot reach it, as it could in the flat
    distinctify check. It may over-report, never hide, a drop."""
    matches = list(sass_rw.REG_RE.finditer(disasm))
    real = [i for i, m in enumerate(matches) if m.group(2) not in ("Z", "T")]
    missed = []
    for probe in real:
        out = []
        last = 0
        low = {"R": 0, "UR": 0, "P": 0, "UP": 0}
        sentinel = None
        for i, m in enumerate(matches):
            out.append(disasm[last:m.start()])
            last = m.end()
            kind, num, suf = m.group(1), m.group(2), m.group(3) or ""
            if num in ("Z", "T"):
                out.append(m.group(0))
                continue
            if i == probe:
                base = 200 if kind in ("R", "UR") else 6
                sentinel = f"{kind}{base}"
                out.append(f"{kind}{base}{suf}")
            else:
                low[kind] += 1
                base = (low[kind] * 4 if kind in ("R", "UR")
                        else min(low[kind] - 1, 5))
                out.append(f"{kind}{base}{suf}")
        out.append(disasm[last:])
        rw = sass_rw.classify("".join(out), allow_guess=True)  # the audit reports guesses
        if sentinel not in (rw.reads | rw.writes):
            missed.append((probe, sentinel))
    return missed


def audit_schema(path, synth="auto"):
    """Run both checks over every variant of one schema.json -> report dict.
    ``synth='auto'`` loads the arch's rw_synth tier, as the Scheduler runs;
    rules and learned alone overstated the fallback by 89%."""
    s = json.load(open(path))
    arch = s.get("arch", "?")
    synth_path = None
    if synth and synth not in ("0", "none"):
        synth_path = (sass_rw.synth_path_for_arch(arch)
                      if synth == "auto" else synth)
        if synth_path:
            n = sass_rw.load_synth(
                synth_path, expect_arch=arch if synth == "auto" else None)
            print(f"  [{arch}] synth tier: {synth_path} ({n} keys)",
                  file=sys.stderr)
        else:
            sass_rw.clear_synth()
            print(f"  [{arch}] no rw_synth artifact — auditing "
                  f"rules+learned only", file=sys.stderr)
    else:
        sass_rw.clear_synth()
    variants = s.get("variants", {})
    dropped = []  # (root, key, disasm, missing, seen): coverage failures
    fallback = []  # (root, key, disasm): classify().unknown
    no_sample = 0
    ok = 0
    for key, v in variants.items():
        dis = v.get("sample_disasm")
        if not dis:
            no_sample += 1
            continue
        dis = dis.strip().rstrip(";").strip()
        txt, inj = distinctify(dis)
        if not inj:  # no register operands
            ok += 1
            continue
        rw = sass_rw.classify(txt, allow_guess=True)  # render-insensitive: unknown flag
        miss = _missed_operands(dis)  # per-token isolation: coverage
        root = v.get("base_name", key.split(".", 1)[-1].split("_", 1)[0])
        if rw.unknown:
            fallback.append((root, key, dis))
        if miss:
            dropped.append((root, key, dis, [s for _, s in miss],
                            sorted(rw.reads | rw.writes)))
        elif not rw.unknown:
            ok += 1
    return {
        "arch": arch, "path": path, "n_variants": len(variants),
        "ok": ok, "no_sample": no_sample, "synth": synth_path,
        "dropped": dropped, "fallback": fallback,
    }


def _multireg(root):
    return any(root.startswith(p) for p in _MULTIREG_PREFIX)


def print_report(rep):
    print(f"\n===== schema RW completeness audit: {rep['arch']} "
          f"({os.path.relpath(rep['path'], _REPO)}) =====")
    print(f"  variants={rep['n_variants']}  clean={rep['ok']}  "
          f"no_sample={rep['no_sample']}  "
          f"DROPPED-OPERAND={len(rep['dropped'])}  "
          f"unknown-fallback={len(rep['fallback'])}")

    if rep["dropped"]:
        print("\n  !!! DROPPED-OPERAND (a rendered register absent from "
              "classify reads|writes — a dropped dependency / under-stall):")
        for root, key, dis, miss, seen in rep["dropped"][:40]:
            print(f"    {root:12s} {key}: missing={miss}  dis={dis!r}")
        if len(rep["dropped"]) > 40:
            print(f"    ... +{len(rep['dropped']) - 40} more")
    else:
        print("  COVERAGE: PASS — every rendered operand is seen by classify().")

    fb = rep["fallback"]
    if fb:
        by_root = collections.Counter(r for r, _, _ in fb)
        risky = sorted((n, r) for r, n in by_root.items() if _multireg(r))
        plain = sorted((n, r) for r, n in by_root.items() if not _multireg(r))
        nrisk = sum(n for n, _ in risky)
        print(f"\n  unknown-fallback (UNKNOWN_DEP_WIDTH=1) — {len(fb)} variants / "
              f"{len(by_root)} roots; {nrisk} variants in multi-register families "
              f"(B5 priority):")
        if risky:
            print("    multi-register (width-1 UNDER-covers — raise UNKNOWN_DEP_WIDTH):")
            for n, r in sorted(risky, reverse=True):
                print(f"      {r:14s} x{n}")
        if plain:
            ptxt = ", ".join(f"{r}x{n}" for n, r in sorted(plain, reverse=True)[:24])
            print(f"    other (likely single-register): {ptxt}"
                  + (" ..." if len(plain) > 24 else ""))

    fp_drop = [d for d in rep["dropped"] if d[0] in _FP64]
    fp_fb = [f for f in fb if f[0] in _FP64]
    print(f"\n  FP64 mission path: dropped={len(fp_drop)}  fallback={len(fp_fb)}  "
          + ("CLEAN" if not fp_drop and not fp_fb else "REVIEW"))
    for root, key, dis, miss, seen in fp_drop:
        print(f"    FP64 DROP {root} {key}: missing={miss}")
    for root, key, dis in fp_fb:
        print(f"    FP64 FALLBACK {root} {key}: dis={dis!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schema", help="path to one schema.json "
                    "(default: repo-root schema.json)")
    ap.add_argument("--all-arches", action="store_true",
                    help="audit every schemas/<arch>/schema.json")
    from rsi_core import paths as rsi_paths
    ap.add_argument("--learned", default=os.path.join(
        rsi_paths.sched_data_dir(), "learned_rw_v3.json"),
        help="learned RW widths (matches the runtime classifier)")
    ap.add_argument("--synth", default="auto",
                    help="rw_synth tier: 'auto' (default) loads each "
                         "schema arch's committed artifact; a path pins "
                         "one; '0' audits rules+learned only")
    ap.add_argument("--gate", action="store_true",
                    help="exit 1 if any variant drops an operand")
    ap.add_argument("--json", dest="json_out", help="write the report as JSON")
    args = ap.parse_args()

    if os.path.exists(args.learned):
        sass_rw.load_learned(args.learned)
    else:
        print(f"WARNING: learned table {args.learned} missing — "
              "auditing analytic rules only", file=sys.stderr)

    if args.all_arches:
        paths = sorted(
            os.path.join(_REPO, "schemas", d, "schema.json")
            for d in os.listdir(os.path.join(_REPO, "schemas"))
            if os.path.exists(os.path.join(_REPO, "schemas", d, "schema.json")))
        if not paths:
            print("no schemas/<arch>/schema.json found", file=sys.stderr)
            return 2
    else:
        paths = [args.schema or os.path.join(_REPO, "schema.json")]

    reps = [audit_schema(p, synth=args.synth) for p in paths]
    for rep in reps:
        print_report(rep)

    total_dropped = sum(len(r["dropped"]) for r in reps)
    print(f"\n===== TOTAL dropped-operand across {len(reps)} schema(s): "
          f"{total_dropped} =====")

    if args.json_out:
        out = [{"arch": r["arch"], "path": r["path"],
                "n_variants": r["n_variants"], "ok": r["ok"],
                "dropped": [{"root": d[0], "variant": d[1], "disasm": d[2],
                             "missing": d[3]} for d in r["dropped"]],
                "fallback": [{"root": f[0], "variant": f[1], "disasm": f[2]}
                             for f in r["fallback"]]}
               for r in reps]
        json.dump(out, open(args.json_out, "w"), indent=1)
        print(f"wrote {args.json_out}")

    if args.gate and total_dropped:
        print(f"GATE FAIL: {total_dropped} dropped-operand variant(s)",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
