"""Cross-validation: sassflow's per-instruction register R/W vs an independent operand
classifier (sass_isa ``tools/stall/sass_rw.py``).

Sassflow passes through ``nvdisasm -c -plr -lrm narrow`` life-range marks; the oracle derives
reads and writes from the text alone with per-opcode rules, so agreement checks both. Every
instruction is strict-compared (any disagreement fails the run), advisory (the oracle's one blind
spot: the implicit 64-bit ``desc[URx]`` descriptor of a global/generic memory op, detected
exactly by :func:`_implicit_ur_descriptor`), or skipped with a reason (an ``unknown`` opcode, a
``GuessedRWError`` root, a ``barrier`` CALL/RET, or a failed-closed sassflow function).
:func:`available` needs the sass_isa ``tools/stall`` dir and ``nvdisasm``; no GPU.
"""
from __future__ import annotations

import os
import re
from typing import List, Tuple

from . import nvtools, sassflow, sasstext
from . import _extern

_UR_IN_TEXT_RE = re.compile(r"\bUR(\d+)\b")

# ops that implicitly read the 64-bit descriptor in a UR pair (shared, local and constant don't)
_MEM_DESC_ROOTS = frozenset(
    "LDG STG LD ST LDGSTS LDGMC ATOM ATOMG ATOMS ATOMCAS "
    "RED REDG".split())


def nv_stall_dir() -> str:
    return _extern.stall_dir()


def available() -> Tuple[bool, str]:
    try:
        sd = nv_stall_dir()
    except _extern.Unresolved as e:
        return False, str(e)
    p = os.path.join(sd, "sass_rw.py")
    if not os.path.exists(p):
        return False, f"missing sass_rw.py in {sd} (set SASS_ISA_STALL)"
    if not nvtools.have_toolchain():
        return False, "CUDA toolchain (nvdisasm) not available"
    return True, ""


def _load_oracle():
    """Import sass-isa's sass_rw as an isolated module (no sys.path change, no .pyc)."""
    return _extern.load_isolated_file(
        os.path.join(nv_stall_dir(), "sass_rw.py"), "_lis_sass_rw_oracle")


def _mem_root(sass: str) -> str:
    return sasstext.base_opcode(sass)


def _implicit_ur_descriptor(reg: str, sass: str) -> bool:
    """``reg`` is UR-class, absent from the operand text, on a global/generic memory op: the
    implicit descriptor (a ``c[..][..]`` operand's root is the ALU opcode, so never misfires)."""
    if not reg.startswith("UR"):
        return False
    if _mem_root(sass) not in _MEM_DESC_ROOTS:
        return False
    present = {"UR" + m.group(1) for m in _UR_IN_TEXT_RE.finditer(sass)}
    return reg not in present                  # implicit ⇒ absent from operands


def cross_validate_rw(cubin: str, max_report: int = 40) -> dict:
    """Compare sassflow's (reads, writes) with the oracle on every function -> a crossval_rw@1
    verdict, ok iff something was strict-compared and all agreed; the rest is in
    advisory[]/skipped[] with reasons."""
    ok_env, why = available()
    if not ok_env:
        return {"schema": "lineinfo-split/crossval_rw@1", "ok": False,
                "error": "environment", "detail": why}
    try:
        oracle = _load_oracle()
    except Exception as e:                     # noqa: BLE001
        return {"schema": "lineinfo-split/crossval_rw@1", "ok": False,
                "error": "oracle-load", "detail": str(e)[-500:]}

    insns = nvtools.disasm(cubin, include_labels=True, encodings=True)
    by_fn = nvtools.by_function(insns)
    tables, errors = sassflow.disasm_plr(cubin)

    functions: List[dict] = []
    strict_mismatches: List[dict] = []
    advisory: List[dict] = []
    skipped: List[dict] = []
    n_insns_total = n_compared = n_agree = 0
    n_advisory_descriptor = n_advisory_invisible = 0

    for fn, recs in by_fn.items():
        flow, notes = sassflow.compute_flow(
            recs, tables.get(fn), plr_error=errors.get(fn), func=fn)
        real = [r for r in recs if r.label is None]
        n_insns_total += len(real)
        if flow is None:
            skipped.append({"func": fn, "addr": None, "sass": None,
                            "reason": "sassflow fail-closed: "
                            + ("; ".join(notes) if notes else "no flow")})
            functions.append({"func": fn, "compared": 0, "agree": 0,
                              "skipped_function": True})
            continue
        regs = flow["regs"]
        colset = set(regs)
        f_cmp = f_agree = 0
        for i, rec in enumerate(real):
            sass = rec.sass
            marks = flow["rw"][i]
            sf_reads = {regs[ci] for ci, code in marks if code in (1, 2)}
            sf_writes = {regs[ci] for ci, code in marks if code in (0, 2)}
            try:
                rw = oracle.classify(sass)
            except RuntimeError as e:
                # a ruleless root raises (matched by name: the oracle is an isolated copy)
                if type(e).__name__ != "GuessedRWError":
                    raise
                skipped.append({"func": fn, "addr": rec.addr, "sass": sass,
                                "reason": "oracle-no-rule (ruleless opcode: "
                                "sass_rw would guess its R/W)"})
                continue
            if rw.unknown:
                skipped.append({"func": fn, "addr": rec.addr, "sass": sass,
                                "reason": "oracle-no-rule (unknown opcode)"})
                continue
            if rw.barrier:
                skipped.append({"func": fn, "addr": rec.addr, "sass": sass,
                                "reason": "oracle-barrier (CALL/RET — "
                                "life-range marks are the ABI clobber model)"})
                continue
            n_compared += 1
            f_cmp += 1
            insn_strict: List[dict] = []
            insn_adv: List[dict] = []
            # --- writes: oracle-only (visible) and sassflow-only are strict ---
            for reg in rw.writes - sf_writes:
                if reg in colset:
                    insn_strict.append(("W+", reg))
                else:
                    n_advisory_invisible += 1
                    insn_adv.append(("W+inv", reg))
            for reg in sf_writes - rw.writes:
                insn_strict.append(("W-", reg))
            # --- reads: R+ (visible) strict; R- strict UNLESS implicit desc ---
            for reg in rw.reads - sf_reads:
                if reg in colset:
                    insn_strict.append(("R+", reg))
                else:
                    n_advisory_invisible += 1
                    insn_adv.append(("R+inv", reg))
            for reg in sf_reads - rw.reads:
                if _implicit_ur_descriptor(reg, sass):
                    n_advisory_descriptor += 1
                    insn_adv.append(("R-desc", reg))
                else:
                    insn_strict.append(("R-", reg))
            if not insn_strict:
                f_agree += 1
                n_agree += 1
            for kind, reg in insn_strict:
                if len(strict_mismatches) < max_report:
                    strict_mismatches.append({
                        "func": fn, "addr": "0x%x" % rec.addr, "sass": sass,
                        "kind": kind, "reg": reg,
                        "sf_reads": sorted(sf_reads), "sf_writes": sorted(sf_writes),
                        "oracle_reads": sorted(rw.reads),
                        "oracle_writes": sorted(rw.writes)})
            for kind, reg in insn_adv:
                if len(advisory) < max_report:
                    advisory.append({"func": fn, "addr": "0x%x" % rec.addr,
                                     "sass": sass, "kind": kind, "reg": reg})
        functions.append({"func": fn, "compared": f_cmp, "agree": f_agree,
                          "skipped_function": False})

    # from the full tally, so the strict_mismatches[] cap never masks a count
    n_mismatch_insns = n_compared - n_agree
    n_functions_skipped = sum(1 for f in functions if f.get("skipped_function"))
    # a whole skipped function leaves the check incomplete: never ok
    ok = (n_compared > 0 and n_mismatch_insns == 0
          and n_functions_skipped == 0)
    # a closed-set reason so the UI renders each not-ok mode distinctly
    why_not_ok = None
    if not ok:
        if n_mismatch_insns > 0:
            why_not_ok = "mismatch"
        elif n_functions_skipped:
            why_not_ok = "function-skipped"
        else:
            why_not_ok = "nothing-compared"
    return {
        "schema": "lineinfo-split/crossval_rw@1",
        "ok": ok,
        "why_not_ok": why_not_ok,
        "n_functions_skipped": n_functions_skipped,
        "cubin": os.path.abspath(cubin),
        "n_insns_total": n_insns_total,
        "n_compared": n_compared,
        "n_agree": n_agree,
        "n_mismatch_insns": n_mismatch_insns,
        "agreement": (n_agree / n_compared) if n_compared else 0.0,
        "n_strict_mismatch_regs": len(strict_mismatches),
        "strict_mismatches": strict_mismatches,
        "n_advisory_descriptor": n_advisory_descriptor,
        "n_advisory_invisible": n_advisory_invisible,
        "advisory": advisory,
        "n_skipped": len(skipped),
        "skipped": skipped,
        "functions": functions,
        "method": (
            "sassflow reads/writes = nvdisasm -c -plr -lrm narrow life-range "
            "marks (compute_flow passthrough); oracle reads/writes = "
            "sass_isa sass_rw.classify (analytic per-opcode rules over "
            "SASS text, no learned table); compared as canonical register-name "
            "sets (RZ/URZ/PT/UPT dropped by both). STRICT = every register "
            "except the oracle's implicit-memory-descriptor blind spot "
            "(advisory R-desc) and oracle-declared unknown/barrier rows "
            "(skipped); ok iff every strict-comparable instruction agreed "
            "AND no whole function was skipped (sassflow fail-closed)"),
    }


def to_text(v: dict) -> str:
    if v.get("error"):
        return "crossval_rw ERROR (%s): %s" % (v["error"], v.get("detail", ""))
    L = ["crossval_rw %s  cubin=%s" %
         ("OK" if v["ok"] else "MISMATCH/INCOMPLETE", v["cubin"]),
         "  insns=%d compared=%d agree=%d (%.3f%%) strict_mismatch_insns=%d" %
         (v["n_insns_total"], v["n_compared"], v["n_agree"],
          100.0 * v["agreement"], v["n_mismatch_insns"]),
         "  advisory: %d implicit-descriptor R- (oracle under-reads), "
         "%d invisible-register claims; skipped: %d" %
         (v["n_advisory_descriptor"], v["n_advisory_invisible"],
          v["n_skipped"])]
    for m in v["strict_mismatches"]:
        L.append("  STRICT %s %s @%s %s  sfR=%s sfW=%s | orR=%s orW=%s"
                 % (m["kind"], m["reg"], m["addr"], m["sass"],
                    m["sf_reads"], m["sf_writes"],
                    m["oracle_reads"], m["oracle_writes"]))
    return "\n".join(L)
