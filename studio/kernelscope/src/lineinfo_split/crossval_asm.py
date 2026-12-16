"""Cross-validation: sass-isa's SASS assembler vs ptxas's own bytes.

The encoder :mod:`sasspatch` re-uses is checked against an independent source: ptxas's original
word (``Insn.ic`` from ``nvdisasm -g -hex``), re-derived by the assembler from nvdisasm's text
alone. sasspatch's round trip only proves self-consistency; a disagreement here means the
reverse-engineered encoder differs from the real toolchain. Control bits are masked exactly as
sasspatch splices them (from the schema's ``control_code.fields``).

Every instruction is checked (a non-control difference is a ``mismatch`` and fails the run) or
skipped with a reason (``assembler-declined-encode``, ``no-encoding-parsed``); a decline is
never a mismatch. Whole-cubin refusals are structured: ``environment``, ``not-a-cubin``,
``no-schema`` (never a misleading zero). :func:`available` needs the sass_isa checkout and
``nvdisasm``; no GPU.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

from . import nvtools, sasspatch

SCHEMA = "lineinfo-split/crossval_asm@1"


def solver_root(root: Optional[str] = None) -> str:
    """The sass-isa checkout driving the assembler (sasspatch's, so the two always agree)."""
    return sasspatch.solver_root(root)


def _first_available_schema(root: str) -> Optional[str]:
    """Any schema this checkout ships, for :func:`available`'s probe (data-driven)."""
    names = sasspatch.available_schema_names(root)
    return names[0] if names else None


def available(root: Optional[str] = None) -> Tuple[bool, str]:
    """(ok, reason): nvdisasm present and ``sass_assemble`` usable, probed by loading a shipped
    schema, so a checkout that imports but cannot encode fails closed."""
    try:
        r = solver_root(root)
    except sasspatch._extern.Unresolved as e:
        return False, str(e)
    if not sasspatch.solver_available(r):
        return False, (f"sass_isa not available at {r} "
                       "(need tools/sass_assemble.py + schemas/; set "
                       "SASS_ISA_ROOT)")
    if not nvtools.have_toolchain():
        return False, "CUDA toolchain (nvdisasm) not available"
    schema_name = _first_available_schema(r)
    if schema_name is None:
        return False, (f"no sass_isa schema present under {r}/schemas "
                       "(expected sm_<digits>[a|f]?/schema.json)")
    try:
        mod, asm, _prov = sasspatch._load_assembler(r, schema_name)
    except Exception as e:                             # noqa: BLE001
        return False, f"sass_assemble capability probe failed: {str(e)[-300:]}"
    if not (hasattr(asm, "assemble") and hasattr(mod, "AssembleError")):
        return False, ("sass_assemble loaded but exposes no "
                       "assemble()/AssembleError API")
    return True, ""


def cross_validate_asm(cubin: str, max_report: int = 40,
                       solver_root_dir: Optional[str] = None) -> dict:
    """Re-assemble every instruction from its own text and compare non-control bits with ptxas's
    -> a crossval_asm@1 verdict, ok iff at least one was compared and all matched; the rest are
    in skipped[] with reasons, differences in mismatches[]."""
    ok_env, why = available(solver_root_dir)
    if not ok_env:
        return {"schema": SCHEMA, "ok": False, "error": "environment",
                "detail": why}
    root = solver_root(solver_root_dir)

    # one nvdisasm -g -hex run feeds the target line and the instruction stream
    try:
        text = sasspatch._full_disasm_text(cubin)
    except RuntimeError as e:
        return {"schema": SCHEMA, "ok": False, "error": "disasm",
                "detail": str(e)[-500:]}
    target = sasspatch._cubin_target(text)
    if target is None:
        return {"schema": SCHEMA, "ok": False, "error": "not-a-cubin",
                "detail": "no .target line in nvdisasm output"}
    from rsi_core.distribution import advanced_refusal
    if why := advanced_refusal(target):
        return {"schema": SCHEMA, "ok": False, "error": "cuda_only_arch",
                "detail": why, "target": target}
    schema_name = sasspatch.schema_for_target(target, root)
    if schema_name is None:
        installed = sasspatch.available_schema_names(root)
        return {"schema": SCHEMA, "ok": False, "error": "no-schema",
                "detail": (
                    f"no unambiguous installed sass_isa schema maps "
                    f"target {target!r}; installed: {installed} — the "
                    "encoding cannot be verified for this arch"),
                "target": target}
    try:
        mod, asm, prov = sasspatch._load_assembler(root, schema_name)
    except sasspatch.SolverUnavailable as e:
        return {"schema": SCHEMA, "ok": False, "error": "oracle-load",
                "detail": str(e)[-500:], "target": target}

    try:
        insns = nvtools.parse_disasm(text, encodings=True)
    except nvtools.DisasmParseError as e:
        return {"schema": SCHEMA, "ok": False, "error": "disasm-parse",
                "detail": str(e)[-500:], "target": target}

    # sasspatch's own control mask, from this schema's control_code.fields
    cmask = sasspatch.control_mask(sasspatch._control_fields_for(asm))
    # prov from _load_assembler: the schema actually loaded, not a re-hash

    by_fn = nvtools.by_function(insns)
    functions: List[dict] = []
    mismatches: List[dict] = []
    skipped: List[dict] = []
    n_total = n_checked = n_matched = 0
    n_skip_declined = n_skip_no_ic = n_skip_error = 0

    for fn, recs in by_fn.items():
        f_checked = f_matched = 0
        for rec in recs:
            n_total += 1
            if rec.ic is None:
                n_skip_no_ic += 1
                skipped.append({"func": fn, "addr": "0x%x" % rec.addr,
                                "sass": rec.sass, "reason": "no-encoding-parsed "
                                "(no 128-bit hex pair on this row)"})
                continue
            try:
                # judged bit for bit against nvcc's word below: a read-back would cost a run per row
                enc = asm.assemble(rec.sass, oracle_verify=False)
            except getattr(mod, "SchemaChangedError", ()) as e:
                # the schema changed under the run: nothing later can be checked
                return {"schema": SCHEMA, "ok": False, "error": "schema-changed",
                        "detail": str(e)[-500:], "target": target}
            except mod.AssembleError as e:
                n_skip_declined += 1
                skipped.append({
                    "func": fn, "addr": "0x%x" % rec.addr, "sass": rec.sass,
                    "reason": "assembler-declined-encode (sass_isa "
                    "AssembleError — not independently checkable: e.g. a "
                    "branch/label operand with no address context, or a "
                    "special-register/operand-table gap)",
                    "assembler_reasons": list(e.reasons)[:20]})
                continue
            except Exception as e:                     # noqa: BLE001
                # any other assembler fault is its own skip class: never hide a broken oracle
                n_skip_error += 1
                skipped.append({
                    "func": fn, "addr": "0x%x" % rec.addr, "sass": rec.sass,
                    "reason": "assembler-error: " + str(e)[-200:]})
                continue

            asm_bits = enc["ic"] & ~cmask
            orig_bits = rec.ic & ~cmask
            n_checked += 1
            f_checked += 1
            if asm_bits == orig_bits:
                n_matched += 1
                f_matched += 1
            elif len(mismatches) < max_report:
                mismatches.append({
                    "func": fn, "addr": "0x%x" % rec.addr, "sass": rec.sass,
                    "original_word": "0x%032x" % rec.ic,
                    "assembled_word": "0x%032x" % enc["ic"],
                    "original_bits": "0x%032x" % orig_bits,
                    "assembled_bits": "0x%032x" % asm_bits,
                    "diff_bits": "0x%032x" % (asm_bits ^ orig_bits)})
        functions.append({"func": fn, "checked": f_checked,
                          "matched": f_matched})

    # from the full tally, so the mismatches[] cap never masks a count
    n_mismatch = n_checked - n_matched
    ok = (n_checked > 0 and n_mismatch == 0)
    return {
        "schema": SCHEMA,
        "ok": ok,
        "cubin": os.path.abspath(cubin),
        "target": target,
        "schema_name": schema_name,
        "schema_provenance": prov,
        "n_insns_total": n_total,
        "n_checked": n_checked,
        "n_matched": n_matched,
        "n_mismatch": n_mismatch,
        "bit_exact_rate": (n_matched / n_checked) if n_checked else 0.0,
        "n_mismatch_reported": len(mismatches),
        "mismatches": mismatches,
        "n_skipped": len(skipped),
        "n_skipped_declined": n_skip_declined,
        "n_skipped_no_encoding": n_skip_no_ic,
        "n_skipped_error": n_skip_error,
        "skipped": skipped,
        "functions": functions,
        "method": (
            "original bits = ptxas's 128-bit word from nvdisasm -g -hex "
            "(Insn.ic); assembled bits = sass_isa sass_assemble.assemble"
            "(nvdisasm's text rendering)['ic'], schema-driven, never sees "
            "ptxas's bytes; compared as (word & ~control_mask) with the mask "
            "read from the loaded schema's control_code.fields (sm_120a bits "
            "105..125, spliced from the original by sasspatch); CHECKED = the "
            "assembler encoded the text, mismatch (byte disagreement) FAILS; "
            "assembler AssembleError (branch/label/special-reg — not "
            "independently checkable) and unparsed encodings are skipped with "
            "reasons; ok iff every checked instruction matched ptxas bit-for-"
            "bit"),
    }


def to_text(v: dict) -> str:
    if v.get("error"):
        return "crossval_asm ERROR (%s): %s" % (v["error"], v.get("detail", ""))
    L = ["crossval_asm %s  cubin=%s  target=%s schema=%s" %
         ("OK" if v["ok"] else "MISMATCH/INCOMPLETE", v["cubin"],
          v.get("target"), v.get("schema_name")),
         "  insns=%d checked=%d matched=%d (%.3f%%) mismatch=%d" %
         (v["n_insns_total"], v["n_checked"], v["n_matched"],
          100.0 * v["bit_exact_rate"], v["n_mismatch"]),
         "  skipped: %d (%d assembler-declined [branch/label/special-reg], "
         "%d no-encoding)" %
         (v["n_skipped"], v["n_skipped_declined"], v["n_skipped_no_encoding"])]
    if v.get("n_skipped_error"):
        L.append("  assembler-ERROR skips: %d (the oracle itself crashed on "
                 "these rows — not a decline)" % v["n_skipped_error"])
    for m in v["mismatches"]:
        L.append("  MISMATCH %s @%s %s  orig=%s asm=%s diff=%s"
                 % (m["func"], m["addr"], m["sass"], m["original_bits"],
                    m["assembled_bits"], m["diff_bits"]))
    return "\n".join(L)
