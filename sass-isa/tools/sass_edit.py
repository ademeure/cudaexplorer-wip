#!/usr/bin/env python3
"""Unified SASS editing on a cuda-edit dump's <kernel>.bin: the one edit implementation, driven by
the fail-closed assembler (sass_assemble.py).

inplace_edit(bin, off, sass): same length; swap one 16-byte word and keep its control word (bits
105-127), since a same-length edit keeps the positional read/write set ptxas scheduled for.
build_length_edit(orig, inserts): insert whole instructions (it deletes none), re-encode every branch a
splice straddles, and emit the <kernel>.bin and <kernel>.map `cuda-edit apply` needs.

Branch law, measured on sm_120: target = source + rendered exactly, so new_rendered =
new_off(target) - new_off(source); only branch_target windows are rewritten (fidelity invariant 1).
Indirect branches, every CALL/RET and register/UR-computed targets are refused. The master gate is
still running the applied cubin against baseline.

  sass_edit.py <kernel.bin> <OFF> "<SASS>"
  sass_edit.py <kernel.bin> --insert OFF=SASS[;;SASS...] [--after] [--schema PATH] [--regcount N]
               [--out BIN] [--map MAP] [--dry-run]
  sass_edit.py --selftest
"""
from __future__ import annotations
import json, os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def default_cuda_edit(required=True):
    """$CUDA_EDIT (must be a file), else the checkout's cudaparsers/ build, release before debug;
    raises naming the variable, or returns None with required=False."""
    from rsi_core import paths
    try:
        return paths.cuda_edit()
    except paths.Unresolved:
        if required:
            raise
        return None


CTRL_MASK = ((1 << 23) - 1) << 105

# Re-encoding keys on the routed variant carrying a branch_target operand, not the mnemonic:
# BSYNC/BREAK/RET/EXIT take their destination from a barrier or link register and are insert-safe.
# These roots always carry a PC-relative immediate, so one routing to a variant without
# branch_target is a schema gap and refuses.
_MUST_HAVE_TARGET = {"BRA", "BSSY"}
# Jump-table targets (.nv.constant2) would need table regen after an insert: refused.
_INDIRECT_BRANCH_ROOTS = {"BRX", "BRXU", "JMX", "JMXU"}
# Every CALL/RET variant is refused under a length edit (_xfer_refusal). Deliberately not in
# _XFER_FAMILY: exactly one guard owns each class (--selftest guard-ownership).
_SUBROUTINE_ROOTS = {"CALL", "RET"}
# Transfer roots that can take a register/UR-computed target, refused when inserting.
_XFER_FAMILY = {"BRA", "BSSY", "BSYNC", "JMP", "BREAK", "RTT"}

# Refusal class -> its owning clause's message prefix, defined once so the selftest cannot agree
# with itself while disagreeing with the guard.
_CLASS_PREFIX = {"indirect": "indirect branch",
                 "subroutine": "subroutine transfer",
                 "ur": "register/UR-computed"}


class LengthEditError(Exception):
    pass


def load_assembler(schema_path=None):
    """(module, SassAssembler): the bit helpers and the routed variant table."""
    if schema_path is None:
        schema_path = os.path.join(_HERE, os.pardir, "schema.json")
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    import sass_assemble
    return sass_assemble, sass_assemble.load(schema_path)


def _sidecar(asm, basename):
    """A per-arch sidecar beside the schema the assembler loaded, from the resolved `_src_path`:
    sass-isa/schema.json is a symlink, and its own dirname holds no sidecars (an armed vs a dark
    gate)."""
    return os.path.join(os.path.dirname(asm._src_path), basename)


def assemble_word(m_asm, sass, control=None):
    """Assemble one SASS line to 16 little-endian bytes (fail-closed assembler)."""
    _m, asm = m_asm
    ic = asm.assemble(sass, control=control)["ic"]
    return ic.to_bytes(16, "little")


def inplace_edit(bin_path, offset, new_sass, schema_path=None, dry_run=False):
    """Splice `new_sass` over the word at `offset`, keeping its control word. Raises AssembleError.
    Splice `new_sass` over the word at `offset`, keeping its control word. Raises AssembleError."""
    _m, asm = load_assembler(schema_path)
    new_ic = asm.assemble(new_sass)["ic"]

    data = bytearray(open(bin_path, "rb").read())
    if offset + 16 > len(data):
        raise ValueError(f"offset 0x{offset:x} + 16 past end of {len(data)}-byte .bin")
    orig_ic = int.from_bytes(data[offset:offset + 16], "little")
    spliced = (new_ic & ~CTRL_MASK) | (orig_ic & CTRL_MASK)

    info = {
        "offset": offset,
        "orig_ic": orig_ic,
        "assembled_ic": new_ic,
        "spliced_ic": spliced,
        "ctrl_orig": (orig_ic & CTRL_MASK) >> 105,
        "ctrl_kept": (spliced & CTRL_MASK) >> 105,
        "operand_bits_changed": (orig_ic & ~CTRL_MASK) != (new_ic & ~CTRL_MASK),
        "noop": spliced == orig_ic,
        "wrote": False,
    }
    if not dry_run:
        data[offset:offset + 16] = spliced.to_bytes(16, "little")
        open(bin_path, "wb").write(data)
        info["wrote"] = True
    return info


def _variant_root(vk):
    return vk.split(".", 1)[-1].split("_", 1)[0] if vk else ""


def _branch_field(m, asm, ic):
    """(vk, (wins, scale, offset, width, bt)) when `ic` routes to a branch_target variant, else (vk,
    None). The whole `bt` travels along: a conditional `offset_when` would otherwise re-encode
    the wrong bias."""
    vk = asm.route(ic) if asm.route is not None else None
    if not vk or vk not in asm.variants:
        return None, None
    v = asm.variants[vk]
    for o in v.get("operands", []):
        for cand in [o] + (o.get("sub_operands") or []):
            bt = cand.get("branch_target")
            if bt:
                wins = m._wins(cand)
                if wins:
                    return vk, (wins, bt.get("scale", 1), bt.get("offset", 0),
                                m._wlen(wins), bt)
    return vk, None


def _rendered(m, ic, field):
    """Forward render of a branch target, conditional bias included
    (sass_assemble_text._branch_target_offset owns the law)."""
    import sass_assemble
    wins, scale, _offv, width, bt = field
    raw = m._wread(ic, wins)
    sraw = raw - (1 << width) if raw >= (1 << (width - 1)) else raw
    return sraw * scale + sass_assemble._branch_target_offset(bt, ic)


def _has_ur_operand(variant):
    """Read from operand kinds, not the key: gen1 keys (BRA_1947) do not spell UR. Nested
    sub_operands count."""
    todo = list((variant or {}).get("operands", []))
    while todo:
        o = todo.pop()
        if o.get("kind") == "UR":
            return True
        todo.extend(o.get("sub_operands") or [])
    return False


def _xfer_refusal(vk, off, variant=None):
    """The single owner of insert-time transfer refusals: a message, or None.

    Indirect roots: table distances would move. CALL/RET: an insert across the call boundary moves
    the implicit return address (RET.REL returns to the CALL's PC + size). Other _XFER_FAMILY
    variants with a UR operand: the target is not a resolvable immediate. Without `variant` a
    transfer is refused.
    """
    root = _variant_root(vk)
    if root in _INDIRECT_BRANCH_ROOTS:
        return (f"indirect branch {vk} at 0x{off:x}: jump-table regen not implemented "
                f"(fail-closed)")
    if root in _SUBROUTINE_ROOTS:
        return (f"subroutine transfer {vk} at 0x{off:x}: length-changing instrumentation across a "
                f"CALL/RET boundary (e.g. an FP64 division/sqrt/transcendental compiled as a call) "
                f"is not supported (fail-closed)")
    if root in _XFER_FAMILY:
        if variant is None:
            return (f"transfer {vk} at 0x{off:x}: no schema record to classify its target "
                    f"(fail-closed)")
        if _has_ur_operand(variant):
            return (f"register/UR-computed transfer {vk} at 0x{off:x}: target is not a resolvable "
                    f"PC-relative immediate (fail-closed)")
    return None


def _reencode(m, asm, ic, field, new_rendered):
    wins, scale, _offv, width, bt = field
    # `bt` verbatim on the original word: any offset_when is decided by `ic` itself; the round-trip
    # assert below is the gate.
    try:
        raw = m._imm_raw(new_rendered, {"branch_target": bt}, width, ic)
    except Exception as e:
        raise LengthEditError(f"branch target not re-encodable: {e}") from e
    if raw is None:
        raise LengthEditError(f"new displacement {new_rendered} not encodable (scale={scale})")
    new_ic = m._wwrite(ic, wins, raw)
    mask = 0  # Fidelity invariant 1: only the branch_target windows may change.
    for st, ln in wins:
        mask |= ((1 << ln) - 1) << st
    if (new_ic & ~mask) != (ic & ~mask):
        raise LengthEditError("re-encode touched non-target bits (assembler bug?)")
    if _rendered(m, new_ic, field) != new_rendered:
        raise LengthEditError("re-encode did not round-trip to requested displacement")
    return new_ic


def build_length_edit(orig, inserts, m_asm, regcount=None, shared=None, frame=None):
    """(new_bin, map_text, report) for inserting words into `orig` (a multiple of 16 bytes).

    `inserts`: {orig_offset: [word, ...]} inserted before that instruction (len(orig) appends;
    offset X+16 inserts after X). Resource headers are written when not None. report: reencoded,
    branches, n_new, n_orig.
    """
    m, asm = m_asm
    if len(orig) % 16:
        raise LengthEditError("orig .bin length is not a multiple of 16")
    n = len(orig) // 16
    orig_len = len(orig)
    for off, blk in inserts.items():
        if off < 0 or off > orig_len or off % 16:
            raise LengthEditError(f"insert offset 0x{off:x} out of range / not 16-aligned")
        for w in blk:
            if len(w) != 16:
                raise LengthEditError(f"insert word at 0x{off:x} is {len(w)} bytes, not 16")

    # Refuse every transfer that cannot survive a length change (_xfer_refusal).
    any_insert = any(inserts.get(i * 16) for i in range(n + 1))
    if any_insert:
        for i in range(n):
            ic = int.from_bytes(orig[i * 16:i * 16 + 16], "little")
            vk, _f = _branch_field(m, asm, ic)
            refusal = _xfer_refusal(vk, i * 16, asm.variants.get(vk) if vk else None)
            if refusal is not None:
                raise LengthEditError(refusal)

    seq = []
    for i in range(n + 1):
        for w in inserts.get(i * 16, []):
            seq.append(("new", w))
        if i < n:
            seq.append(("orig", i * 16))
    orig_to_new = {orig_off: idx * 16 for idx, (k, orig_off) in enumerate(seq) if k == "orig"}
    orig_to_new[orig_len] = len(seq) * 16  # A branch to one-past-end maps to the new end.

    out = bytearray()
    report = {"reencoded": [], "branches": [], "n_new": len(seq), "n_orig": n}
    for kind, payload in seq:
        if kind == "new":
            out += payload
            continue
        s = payload
        ic = int.from_bytes(orig[s:s + 16], "little")
        vk, field = _branch_field(m, asm, ic)
        if field is None:
            if _variant_root(vk) in _MUST_HAVE_TARGET:
                raise LengthEditError(
                    f"branch {vk} at 0x{s:x} must carry a PC-relative target but none was "
                    f"decoded (schema gap; fail-closed)")
            out += orig[s:s + 16]
            continue
        rendered = _rendered(m, ic, field)
        t = s + rendered  # Measured: target = source + rendered.
        report["branches"].append((s, t, rendered, vk))
        if t < 0 or t % 16 or t not in orig_to_new:
            raise LengthEditError(
                f"branch @0x{s:x} ({vk}) target 0x{t:x} is not an original instruction boundary")
        new_rendered = orig_to_new[t] - orig_to_new[s]
        if new_rendered == rendered:
            out += orig[s:s + 16]
        else:
            new_ic = _reencode(m, asm, ic, field, new_rendered)
            out += new_ic.to_bytes(16, "little")
            report["reencoded"].append((s, t, rendered, new_rendered))

    lines = []
    if regcount is not None:
        lines.append(f"regcount {regcount}")
    if shared is not None:
        lines.append(f"shared {shared}")
    if frame is not None:
        lines.append(f"frame {frame}")
    for kind, payload in seq:
        lines.append("new" if kind == "new" else f"0x{payload:x}")
    return bytes(out), "\n".join(lines) + "\n", report


def _selftest_guard_ownership():
    """Exactly one guard clause owns each refusal class over every transfer variant of the loaded
    schema (the static check), and build_length_edit raises the owner's message on real
    instructions (dynamic). GPU-free."""
    m_asm = load_assembler()
    _m, asm = m_asm
    fails = 0

    # 1) No root set may be claimed by two clauses.
    for other_name, other in (("_SUBROUTINE_ROOTS", _SUBROUTINE_ROOTS),
                              ("_INDIRECT_BRANCH_ROOTS", _INDIRECT_BRANCH_ROOTS)):
        if not other.isdisjoint(_XFER_FAMILY):
            print(f"  [guard-own] FAIL: {other_name} overlaps _XFER_FAMILY: "
                  f"{sorted(other & _XFER_FAMILY)}")
            fails += 1

    # 2) Every transfer-family variant key is refused by exactly its owning guard.
    fam = _XFER_FAMILY | _INDIRECT_BRANCH_ROOTS | _SUBROUTINE_ROOTS
    seen = {"indirect": 0, "subroutine": 0, "ur": 0, "none": 0}
    for vk in sorted(asm.variants):
        root = _variant_root(vk)
        if root not in fam:
            continue
        msg = _xfer_refusal(vk, 0, asm.variants[vk]) or ""
        got = next((cls for cls, pre in _CLASS_PREFIX.items()
                    if msg.startswith(pre)), "none")
        want = ("indirect" if root in _INDIRECT_BRANCH_ROOTS else
                "subroutine" if root in _SUBROUTINE_ROOTS else
                "ur" if _has_ur_operand(asm.variants[vk]) else "none")
        seen[got] += 1
        if got != want:
            print(f"  [guard-own] FAIL: {vk} refused by {got!r}, expected {want!r}")
            fails += 1
    # Anti-vacuity: the schema must contain UR-target CALL/RET variants, or (2) proves nothing.
    ur_call_ret = sorted(vk for vk in asm.variants
                         if _variant_root(vk) in _SUBROUTINE_ROOTS
                         and _has_ur_operand(asm.variants[vk]))
    if not ur_call_ret or not seen["indirect"] or not seen["subroutine"] or not seen["ur"]:
        print(f"  [guard-own] FAIL: vacuous enumeration (UR CALL/RET={len(ur_call_ret)}, seen={seen})")
        fails += 1

    # 3) Dynamic: oracle-derived sample texts (samples.json) through the real insert path. Hand-
    # typed texts went stale silently: four were mislabelled and two named spellings the ISA lacks.
    nop = assemble_word(m_asm, "NOP")
    spath = _sidecar(asm, "samples.json")
    try:
        with open(spath) as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        print(f"  [guard-own] REFUSED: no oracle sample text at {spath}: {e} — the "
              f"dynamic half cannot run here, and a selftest that could not run is "
              f"not a selftest that passed")
        return fails + 1
    samples = {}
    for vk, rec in doc.items():
        text = ((rec.get("examples") or [{}])[0].get("disasm") or "").strip()
        text = text.rstrip(";").strip()
        # `.???N` is the oracle declining to name a modifier; nothing can assemble it.
        if text and "???" not in text:
            samples[vk] = text

    checked = dict.fromkeys(_CLASS_PREFIX, 0)
    unassemblable = []
    for vk in sorted(asm.variants):
        root = _variant_root(vk)
        want = ("indirect" if root in _INDIRECT_BRANCH_ROOTS else
                "subroutine" if root in _SUBROUTINE_ROOTS else
                "ur" if root in _XFER_FAMILY and _has_ur_operand(asm.variants[vk]) else None)
        if want is None or vk not in samples:
            continue
        try:
            w = assemble_word(m_asm, samples[vk])
        except Exception as e:                      # noqa: BLE001 — reported, not hidden
            unassemblable.append(f"{vk} {samples[vk]!r}: {str(e)[:60]}")
            continue
        try:
            build_length_edit(w + nop, {32: [nop]}, m_asm)
            print(f"  [guard-own] FAIL: {vk} ({samples[vk]!r}) was NOT refused")
            fails += 1
        except LengthEditError as e:
            if not str(e).startswith(_CLASS_PREFIX[want]):
                print(f"  [guard-own] FAIL: {vk} ({samples[vk]!r}) refused by the "
                      f"wrong clause: {e}")
                fails += 1
            else:
                checked[want] += 1

    # A clause with nothing to refuse is unproven, not clean: an empty `samples` must trip this.
    for cls, n in sorted(checked.items()):
        if not n:
            print(f"  [guard-own] FAIL: the {cls} clause was not exercised on any real "
                  f"encoding — unproven, not absent")
            fails += 1
    if unassemblable:
        # Printed, never dropped: an oracle encoding this assembler cannot rebuild is worth seeing.
        print(f"  [guard-own] {len(unassemblable)} sampled transfer variant(s) did not "
              f"assemble: {'; '.join(unassemblable[:3])}"
              f"{' …' if len(unassemblable) > 3 else ''}")
    print(f"  [guard-own] transfer-guard ownership: {seen['indirect']} indirect / "
          f"{seen['subroutine']} subroutine / {seen['ur']} UR variants statically, "
          f"{sum(checked.values())} exercised on real bytes "
          f"({checked['indirect']}/{checked['subroutine']}/{checked['ur']}), "
          f"{len(ur_call_ret)} UR-target CALL/RET owned by the subroutine clause "
          f"-> {'PASS' if fails == 0 else 'FAIL'}")
    return fails


def _selftest():
    fails = _selftest_guard_ownership()
    print("sass_edit selftest:", "PASS" if fails == 0 else f"{fails} FAIL(s)")
    return 1 if fails else 0


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Unified SASS edit (same-length or length-changing)")
    ap.add_argument("bin", help="<kernel>.bin from a cuda-edit dump")
    ap.add_argument("pos", nargs="*", metavar="OFF SASS",
                    help="same-length in-place replace: byte offset then \"<SASS>\"")
    ap.add_argument("--insert", action="append", default=[], metavar="OFF=SASS[;;SASS...]",
                    help="length-changing: insert assembled SASS word(s) at byte OFF (repeatable)")
    ap.add_argument("--after", action="store_true",
                    help="treat each --insert OFF as 'after' the instruction at OFF (uses OFF+16)")
    ap.add_argument("--schema", default=None)
    ap.add_argument("--regcount", type=int, default=None)
    ap.add_argument("--out", default=None, help="output .bin (default: overwrite input)")
    ap.add_argument("--map", dest="mapout", default=None, help="output .map (default: <bin>.map)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if a.insert:
        m_asm = load_assembler(a.schema)
        orig = open(a.bin, "rb").read()
        inserts = {}
        for spec in a.insert:
            off_s, _, sass_s = spec.partition("=")
            off = int(off_s, 0) + (16 if a.after else 0)
            words = [assemble_word(m_asm, s.strip()) for s in sass_s.split(";;") if s.strip()]
            inserts.setdefault(off, []).extend(words)
        new_bin, map_text, report = build_length_edit(orig, inserts, m_asm, regcount=a.regcount)
        print(f"orig {report['n_orig']} instrs -> {report['n_new']} instrs "
              f"({len(orig)} -> {len(new_bin)} bytes); "
              f"{len(report['branches'])} branch(es), {len(report['reencoded'])} re-encoded")
        for s, t, old, new in report["reencoded"]:
            print(f"  re-encoded branch 0x{s:x} -> 0x{t:x}: displacement {old} -> {new}")
        if a.dry_run:
            print("(dry-run: nothing written)")
            return 0
        out_bin = a.out or a.bin
        map_out = a.mapout or (out_bin[:-4] + ".map" if out_bin.endswith(".bin") else out_bin + ".map")
        open(out_bin, "wb").write(new_bin)
        open(map_out, "w").write(map_text)
        print(f"wrote {out_bin} ({len(new_bin)} bytes) and {map_out}")
        return 0

    if len(a.pos) == 2:
        off = int(a.pos[0], 0)
        info = inplace_edit(a.bin, off, a.pos[1], a.schema, dry_run=a.dry_run)
        print(f"offset 0x{info['offset']:04x}{'  (dry-run)' if a.dry_run else ''}")
        print(f"  orig     0x{info['orig_ic']:032x}")
        print(f"  assembled0x{info['assembled_ic']:032x}")
        print(f"  spliced  0x{info['spliced_ic']:032x}")
        print(f"  ctrl word kept: 0x{info['ctrl_orig']:06x} "
              f"(operand bits changed: {info['operand_bits_changed']})")
        if info["noop"]:
            print("  NOTE: result identical to original (no-op edit)")
        return 0

    ap.error("give `OFF \"<SASS>\"` for a same-length in-place edit, or --insert for a "
             "length-changing edit")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    raise SystemExit(_main(sys.argv[1:]))
