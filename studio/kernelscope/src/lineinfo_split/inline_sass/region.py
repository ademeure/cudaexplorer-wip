"""The marker-loop region of one block instance: its shape (single entry, one loop, no rotation or peeling),
its scaffold rows, the binders read off its markers, and the lineinfo cross-check."""
from __future__ import annotations

import dataclasses

import re
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from . import arrays as _arrays
from . import jumptables as _jt
from .errors import InlineSassError
from .ldgsts_guard import FILLER_TEXT
from .manifest import Binder, Block, Manifest
from .matcher import (_CLOCK_CONSUMERS, _CLOCK_ROOTS, _FENCE_ROOTS, _REG_RE, _UR_TOK_RE, _ZERO_32, _ZERO_64,
                      BoundVar, FunctionRows, _branch_target, _MarkerRow, _mods, _parse_imm, _reg_token, _root,
                      _split_row, _units)
from .syntax import sync_barrier_id


def _back_edges(rows: FunctionRows) -> List[Tuple[int, int]]:
    """Every backward direct BRA as (target_row, bra_row)."""
    out = []
    for i, t in enumerate(rows.texts):
        _g, op, _o = _split_row(t)
        if _root(op) != "BRA":
            continue
        tgt = _branch_target(t, rows)
        if tgt is not None and tgt <= i:
            out.append((tgt, i))
    return out


def _innermost_region(edges: List[Tuple[int, int]], row: int) -> Optional[Tuple[int, int]]:
    # innermost, so an enclosing real loop cannot swallow the marker loop
    best = None
    for lo, hi in edges:
        if lo <= row <= hi and (best is None or (hi - lo) < (best[1] - best[0])):
            best = (lo, hi)
    return best


def _check_counts(rows: FunctionRows, manifest: Manifest, markers: List[_MarkerRow]) -> None:
    """Every offset of a block must appear the same number of times in the function, each filled slot of an
    array binder's included (Block.expected_offsets). So every instance of one block in one function binds
    each array at one length: a lost element and a second length look alike in the counts."""
    by_block: Dict[int, Dict[int, int]] = {}
    for mk in markers:
        by_block.setdefault(mk.block_id, {})[mk.off] = by_block.get(mk.block_id, {}).get(mk.off, 0) + 1
    for blk in manifest.blocks:
        counts = by_block.get(blk.id)
        if not counts:
            continue
        offs = blk.expected_offsets(counts)
        per = {o: counts.get(o, 0) for o in offs}
        if len(set(per.values())) > 1:
            index = manifest.offset_index()
            names = {o: f"{index[o][1] or 'id'}:{index[o][2]}[{index[o][3]}]" for o in offs}
            fixed = set(blk.all_offsets())
            whole = {per[o] for o in fixed}
            arrays_only = len(whole) == 1
            # the arrays with a slot whose count is not the fixed markers' one
            uneven = sorted({index[o][1] for o in offs if o not in fixed and {per[o]} != whole})
            who = (f"binders {', '.join(uneven)} disagree" if len(uneven) > 1 else
                   f"binder {''.join(uneven)} disagrees")
            raise InlineSassError(
                "instance_count_mismatch",
                f"function {rows.name}: block {blk.id}'s markers disagree on the instance count: "
                + ", ".join(f"{names[o]}@{o:#x} x{per[o]}" for o in offs)
                + (". ptxas dropped or merged part of an instance. The fix: keep every binder used "
                   "(a dead out is fine, a dead in is not) and rebuild" if not arrays_only else
                   f". Only array {who}: the "
                   "instances of this block in one function hold different lengths (a template's N, say), or "
                   "ptxas dropped part of one. Every instance of a block in one function binds an array at "
                   "one length; give each length its own function or its own block"),
                detail={"function": rows.name, "block": blk.id,
                        "counts": {("%#x" % o): per[o] for o in offs}})


#: the direct branches that may enter a marker loop at its first row (_single_entry_labels): a plain or uniform
#: BRA, whose PC-relative target the patch moves onto the entry NOP. BRA.DIV and the other forms stay refused.
_ENTRY_BRANCH_OPS = ("BRA", "BRA.U")


def _single_entry_labels(rows: FunctionRows, lo: int, hi: int) -> List[int]:
    """No outside row may target [lo, hi], except at lo: a BSSY join, or a direct BRA. The replacement keeps
    lo's origin on an entry NOP for both. -> the rows of those BRAs, which _entry_branches proves before
    they may stay (the back edge of a loop whose body starts with the block)."""
    entries: List[int] = []
    for j, t in enumerate(rows.texts):
        if lo <= j <= hi:
            continue
        _g, op, _o = _split_row(t)
        root = _root(op)
        # BRX/JMX land through a table, not their immediate (jumptables.check_region)
        if root not in ("BRA", "BSSY", "JMP"):
            continue
        tgt = _branch_target(t, rows)
        if tgt is None:
            continue
        if root == "BSSY" and tgt == lo:
            # The replacement keeps this join as an entry NOP with the same origin. Every
            # reconverging lane runs the whole body, and neither half of BSSY/BSYNC is removed.
            continue
        if tgt == lo and op in _ENTRY_BRANCH_OPS:
            entries.append(j)
            continue
        if root == "BSSY" and lo <= tgt <= hi:
            raise InlineSassError(
                "refused_function_shape",
                f"function {rows.name}: BSSY at {rows.origin(j)} reconverges at {rows.origin(tgt)} "
                f"inside the marker loop {rows.origin(lo)}..{rows.origin(hi)}; the region would be "
                f"a reconvergence target. The fix: move the block out of the divergent branch",
                detail={"function": rows.name, "row": j, "target": tgt, "region": [lo, hi]})
        if lo <= tgt <= hi:
            raise InlineSassError(
                "multi_entry_region",
                f"function {rows.name}: row {rows.origin(j)} {t!r} branches into the marker loop "
                f"{rows.origin(lo)}..{rows.origin(hi)} at {rows.origin(tgt)}; a region must have "
                f"exactly one entry (its label, reached only by fallthrough and its own back edge). "
                f"The fix: restructure the control flow around the block",
                detail={"function": rows.name, "row": j, "target": tgt, "region": [lo, hi]})
    return entries


def _entry_branches(rows: FunctionRows, lo: int, hi: int, entries: List[int], facts: Any, rf: Any,
                    live_after: Set[str], steps: "_CallSteps", deleted: FrozenSet[int]) -> None:
    """Prove that each outside BRA to the marker loop's first row (_single_entry_labels) belongs to the kernel,
    not to the marker loop, so the replaced region may keep it as a second way in.

    The region is one back-edge loop of markers and scaffold, entered at lo only (every other target in it
    refuses) and left only past hi. So every lane that reaches lo, by fallthrough or by such a branch, runs the
    marker loop from its start, and the patch, which keeps lo's origin on an entry row the branch lands on,
    runs the block once from its first row in its place. What is left to prove is that the branch is not a
    second test of the marker loop itself: its condition must not come from the loop. Every value the loop
    writes that a row past it reads is already a bound out or inout, a constant written again, or refused
    (_region_facts), except a predicate, which only warns. So no row past the loop may read a predicate the
    loop writes (_context_live_after, walking over the rows the patch deletes, ``deleted``). Without regflow
    none of this is known, and the branch refuses."""
    if not entries:
        return
    first = entries[0]
    detail = {"function": rows.name, "row": first, "target": lo, "region": [lo, hi], "entry_branches": entries}
    head = (f"function {rows.name}: row {rows.origin(first)} {rows.texts[first]!r} branches to the first row "
            f"{rows.origin(lo)} of the marker loop {rows.origin(lo)}..{rows.origin(hi)}")
    if facts is None:
        raise InlineSassError(
            "multi_entry_region",
            f"{head}, and with regflow checks disabled (regflow=False) nothing proves that the branch's "
            "condition is not computed by the loop. The fix: match with regflow", detail=detail)
    from .matcher import _PRED_UNIT_RE
    for u in sorted(u for u in live_after if _PRED_UNIT_RE.match(u)
                    and any(lo <= r <= hi for r in rf.rows_defining(facts, u))):
        verdict, reader, words = _context_live_after(rows, lo, hi, facts, u, steps, skip=deleted)
        if verdict == "dead":
            continue
        if verdict != "read":
            # the walk stopped before it found a reader. If the loop's exits reach, in regflow's CFG, a row
            # with no read and write rule or a CALL regflow cannot summarise, this refuses as that kind and
            # names the first such row, whichever row the walk stopped at; any other stop refuses as the loop
            # below (which row a refusal names: the reported case)
            _live_after_is_readable(rows, lo, hi, facts, u)
        raise InlineSassError(
            "multi_entry_region",
            f"{head}, which the patch can keep as the block's own entry only when the branch's condition does "
            f"not come from the loop. The loop writes the predicate {u}, and it is still live after the loop. "
            f"{words}So a test of {u} after the loop, this branch's among them, may be part of the marker loop "
            "and not of your kernel. The fix: put the block after the first statement of the loop body, or at "
            "its end; if it persists, report the kernel shape",
            detail=dict(detail, unit=u, **({"reader": reader} if verdict == "read" else {})))


def _single_entry_cfg(rows: FunctionRows, lo: int, hi: int, facts: Any) -> None:
    """regflow's CFG must agree: only the entry block has predecessors outside the region."""
    liv = getattr(facts, "liveness", None)
    cfg = getattr(liv, "cfg", None)
    if cfg is None:
        return
    if lo not in cfg.leaders:
        raise InlineSassError(
            "multi_entry_region",
            f"function {rows.name}: the marker loop label {rows.origin(lo)} is not a CFG block "
            f"leader in regflow's view; the region boundary is not a control-flow boundary",
            detail={"function": rows.name, "region": [lo, hi]})
    blocks = sorted({cfg.block_of[i] for i in range(lo, hi + 1)})
    entry_block = cfg.block_of[lo]
    for b in blocks:
        start, end = cfg.blocks[b]
        if start < lo or end > hi + 1:
            raise InlineSassError(
                "multi_entry_region",
                f"function {rows.name}: CFG block {b} (rows {start}..{end - 1}) crosses the marker "
                f"loop boundary {rows.origin(lo)}..{rows.origin(hi)}",
                detail={"function": rows.name, "region": [lo, hi], "block": [start, end - 1]})
        for p, _kind in cfg.pred[b]:
            if p in blocks:
                continue
            if b == entry_block:
                continue
            raise InlineSassError(
                "multi_entry_region",
                f"function {rows.name}: regflow's CFG has an edge from block {p} into the marker "
                f"loop {rows.origin(lo)}..{rows.origin(hi)} that is not the loop entry; the region "
                f"has more than one entry. The fix: restructure the control flow around the block",
                detail={"function": rows.name, "region": [lo, hi], "pred_block": p, "block": b})


def _mov_source(text: str) -> Optional[Tuple[str, str]]:
    """(dest, src) if the row is a plain 32-bit register copy."""
    guard, op, ops = _split_row(text)
    if guard is not None:
        return None
    if _root(op) == "MOV" and len(ops) == 2 and not _mods(op):
        d, s = _reg_token(ops[0]), _reg_token(ops[1])
        if _REG_RE.match(d) and _REG_RE.match(s):
            return d, s
    if op == "IMAD.MOV.U32" and len(ops) == 4 and ops[1] == "RZ" and ops[2] == "RZ":
        d, s = _reg_token(ops[0]), _reg_token(ops[3])
        if _REG_RE.match(d) and _REG_RE.match(s):
            return d, s
    return None


_LANE_ISETP = ("ISETP.NE.U32.AND", "ISETP.NE.AND")
_R_RE = re.compile(r"^R\d+$")
_P_RE = re.compile(r"^P[0-6]$")


def _plop3_copy_source(srcs: List[str], lut: str) -> Optional[str]:
    """The predicate that ``PLOP3.LUT Pd, PT, a, b, c, lut, lut2`` copies into Pd, or None. One source is a plain
    predicate, the other two are PT or !PT, and the LUT (bit index a*4 + b*2 + c) maps that predicate to
    itself. The second destination is PT, so lut2 decides nothing, and ptxas spells it 0x8 or 0x0 by arch."""
    try:
        table = int(lut, 16)
    except ValueError:
        return None
    var, fixed = None, {}
    for k, s in enumerate(srcs):
        if s in ("PT", "!PT"):
            fixed[k] = s == "PT"
        elif _P_RE.match(s) and var is None:
            var = k
        else:
            return None
    if var is None:
        return None

    def out(v: bool) -> int:
        bits = {**fixed, var: v}
        return (table >> (bits[0] * 4 + bits[1] * 2 + bits[2])) & 1

    return srcs[var] if (out(False), out(True)) == (0, 1) else None


def _uniform_copy_source(text: str) -> Optional[str]:
    """``URn`` if the unguarded row is ``IMAD.U32 Rd, RZ, RZ, URn``, ptxas's copy of a uniform value into an
    R register, else None. Every lane computes URn, so no lane proof is needed beyond the empty guard."""
    guard, op, ops = _split_row(text)
    if guard is None and op == "IMAD.U32" and len(ops) == 4 and ops[1] == ops[2] == "RZ" \
            and _R_RE.match(ops[0]) and _UR_TOK_RE.match(ops[3]) and ops[3] != "URZ":
        return ops[3]
    return None


def _lane_zero(text: str, ur_values: Optional[Dict[int, Any]] = None) -> Optional[Tuple[str, ...]]:
    """The registers an unguarded row sets to 0 in a way ptxas spells an out's start value (rewrite._lambda_out,
    REWRITER_VERSION 3), or None. ``ur_values`` (matcher._ur_constants at this row) also admits a copy of a
    uniform register proven 0 here, ptxas's other spelling on a wide ``out``. Only the shape:
    _lane_guards proves that a guarded load overwrites each one before anything reads it."""
    guard, op, ops = _split_row(text)
    if guard is not None or not ops or not _R_RE.match(_reg_token(ops[0])) or ops[0] != _reg_token(ops[0]):
        return None
    if (op, tuple(ops[1:])) in _ZERO_32:
        return (ops[0],)
    if (op, tuple(ops[1:])) in _ZERO_64 and int(ops[0][1:]) % 2 == 0:
        return _units(ops[0], 64)
    src = _ur_copy_source(op, ops)
    if src is not None and ur_values is not None and ur_values.get(src) == 0:
        return (ops[0],)
    return None


def _ur_copy_source(op: str, ops: List[str]) -> Optional[int]:
    """The number of the uniform register a plain ``IMAD.U32 Rd, RZ, RZ, URn`` (or its .MOV spelling) copies."""
    if op in ("IMAD.U32", "IMAD.MOV.U32") and len(ops) == 4 and ops[1] == ops[2] == "RZ":
        m = _UR_TOK_RE.match(ops[3])
        return int(m.group(1)) if m else None
    return None


def _lane_shape(text: str) -> Optional[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]:
    """``(kind, dests, srcs)`` for the unguarded rows ptxas makes of the lane glue (rewrite.LANE_MASK and
    each load's guard), one source per destination unit: "mask" for ``S2R Rd, SR_EQMASK`` (no source),
    "pred" for ``ISETP.NE[.U32].AND Pd, PT, Rm, RZ, PT``, "pcopy" for the PLOP3 that copies Ps to Pd, and
    "copy" for a register copy (MOV, IMAD.MOV.U32 or MOV.64). Only the shape: _lane_value proves where the
    values come from."""
    guard, op, ops = _split_row(text)
    if guard is not None:
        return None
    if _root(op) == "S2R" and len(ops) == 2 and ops[1] == "SR_EQMASK" and _R_RE.match(_reg_token(ops[0])):
        return "mask", (_reg_token(ops[0]),), ("",)
    if op in _LANE_ISETP and len(ops) == 5 and ops[1] == "PT" and ops[3:] == ["RZ", "PT"] \
            and _P_RE.match(ops[0]) and _R_RE.match(_reg_token(ops[2])):
        return "pred", (ops[0],), (_reg_token(ops[2]),)
    if op == "PLOP3.LUT" and len(ops) == 7 and ops[1] == "PT" and _P_RE.match(ops[0]):
        src = _plop3_copy_source(ops[2:5], ops[5])
        if src is not None:
            return "pcopy", (ops[0],), (src,)
    if op == "MOV.64" and len(ops) == 2 and _R_RE.match(_reg_token(ops[0])) and _R_RE.match(_reg_token(ops[1])):
        return "copy", _units(ops[0], 64), _units(ops[1], 64)
    mv = _mov_source(text)
    if mv is not None and _R_RE.match(mv[0]) and _R_RE.match(mv[1]):
        return "copy", (mv[0],), (mv[1],)
    return None


def _follow_chain(rows: FunctionRows, lo: int, hi: int, start_row: int, units: Tuple[str, ...]
                  ) -> Tuple[Tuple[str, ...], List[int], List[List[Tuple[str, int]]]]:
    """Follow ``MOV Rd, Rs`` copies of the LDS destination inside the region -> (chain ends, copy rows, each
    register a unit passed through with the row that wrote it, the destination first)."""
    cur = list(units)
    seen = [[(u, start_row)] for u in units]
    copy_rows: List[int] = []
    for j in range(start_row + 1, hi + 1):
        mv = _mov_source(rows.texts[j])
        if mv is None:
            continue
        d, s = mv
        if s in cur and d != "RZ":
            k = cur.index(s)
            cur[k] = d
            seen[k].append((d, j))
            copy_rows.append(j)
    return tuple(cur), copy_rows, seen


#: every R register a row names, by number
_R_NUM_RE = re.compile(r"\bR(\d+)\b")


def _tie_copies(rows: FunctionRows, lo: int, loads: List[_MarkerRow], st_units: Tuple[str, ...]) -> List[int]:
    """An inout's guarded load keeps the old value when its guard is false, so ptxas may copy the store's
    source into the load's destination first (`IMAD.MOV.U32 R5, RZ, RZ, R0` before `@P0 LDS R5`): a copy of
    the binder's own entry, not lane glue. Only when no row between the copy and the load names the
    destination (as part of a wide operand too), since the patch deletes the copy and such a row may read it."""
    out: List[int] = []
    for mk in loads:
        dest = _units(mk.data, mk.width)
        base = mk.part * len(dest)
        for j in range(lo, mk.row):
            mv = _mov_source(rows.texts[j])
            if mv is None or mv[0] not in dest or base + dest.index(mv[0]) >= len(st_units) \
                    or st_units[base + dest.index(mv[0])] != mv[1]:
                continue
            if not any(_names_unit(t, mv[0]) for t in rows.texts[j + 1:mk.row]):
                out.append(j)
    return out


def _names_unit(text: str, unit: str) -> bool:
    """Whether a row names R register ``unit``: as itself, or inside a wide operand (a ``.64`` operand, or any
    operand of a ``.64``, ``.128`` or ``WIDE`` opcode, which may span four registers)."""
    d = int(unit[1:])
    _guard, op, _ops = _split_row(text)
    wide_op = any(w in op for w in (".64", ".128", "WIDE"))
    for m in _R_NUM_RE.finditer(text):
        n = int(m.group(1))
        span = 3 if wide_op or text.startswith(".64", m.end()) else 0
        if 0 <= d - n <= span:
            return True
    return False


def _bind(rows: FunctionRows, blk: Block, binder: Binder, marks: List[_MarkerRow],
          lo: int, hi: int) -> Tuple[BoundVar, List[int]]:
    """Learn width and registers for one binder in one instance."""
    by_kind: Dict[str, List[_MarkerRow]] = {}
    for mk in marks:
        by_kind.setdefault(mk.kind, []).append(mk)
    for k in by_kind:
        by_kind[k].sort(key=lambda m: m.part)
    nparts = max((mk.part for mk in marks), default=0) + 1

    def part_width(kind: str) -> int:
        ws = [mk.width for mk in by_kind[kind]]
        if len(set(ws)) != 1:
            raise InlineSassError(
                "width_mismatch",
                f"function {rows.name}: binder {binder.name!r} {kind} parts have different widths "
                f"{ws} at {[rows.origin(mk.row) for mk in by_kind[kind]]}",
                detail={"function": rows.name, "binder": binder.name, "widths": ws})
        return ws[0]

    role = binder.role
    primary = "store" if role == "in" else "load"
    if primary not in by_kind:
        raise InlineSassError(
            "partial_instance",
            f"function {rows.name}: binder {binder.name!r} ({role}) has no {primary} marker in the "
            f"loop {rows.origin(lo)}..{rows.origin(hi)}",
            detail={"function": rows.name, "binder": binder.name, "region": [lo, hi]})
    pw = part_width(primary)
    if nparts == 2 and pw != 128:
        raise InlineSassError(
            "width_mismatch",
            f"function {rows.name}: binder {binder.name!r} is a two-part (256-bit) binder but its "
            f"parts are {pw}-bit markers, not 128; a 256-bit binder needs a 32-byte variable",
            detail={"function": rows.name, "binder": binder.name, "part_width": pw})
    total = pw * nparts
    if binder.width is not None and binder.width != total:
        raise InlineSassError(
            "width_mismatch",
            f"function {rows.name}: binder {binder.name!r} asserts {binder.width} bits but its "
            f"marker at {rows.origin(by_kind[primary][0].row)} is {total}-bit "
            f"({rows.texts[by_kind[primary][0].row]!r}). The fix: correct the width suffix or the "
            f"variable's type",
            detail={"function": rows.name, "binder": binder.name, "declared": binder.width,
                    "learned": total})
    marker_rows = {k: [mk.row for mk in v] for k, v in by_kind.items()}
    copy_rows: List[int] = []

    def units_of(kind: str) -> Tuple[str, ...]:
        u: Tuple[str, ...] = ()
        for mk in by_kind[kind]:
            tok = _reg_token(mk.data)
            if tok != "RZ" and not _REG_RE.match(tok):
                raise InlineSassError(
                    "partial_instance",
                    f"function {rows.name}: binder {binder.name!r} {kind} marker at {rows.origin(mk.row)} "
                    f"{rows.texts[mk.row]!r} carries a non-register data operand {mk.data!r}; the "
                    "rewriter's markers always move a register (or RZ). The fix: rebuild",
                    detail={"function": rows.name, "row": mk.row, "data": mk.data})
            u += _units(mk.data, mk.width)
        return u

    chain = None
    if role == "in":
        regs = units_of("store")
        entry = None
    else:
        lds_units = units_of("load")
        # copy chains run per part from that part's LDS row
        regs_l: List[str] = []
        chain_l: List[Tuple[Tuple[str, int], ...]] = []
        for mk in by_kind["load"]:
            end, crows, seen = _follow_chain(rows, lo, hi, mk.row, _units(mk.data, mk.width))
            regs_l.extend(end)
            copy_rows.extend(crows)
            chain_l.extend(tuple(x) for x in seen)
        regs = tuple(regs_l)
        chain = tuple(chain_l) if any(len(x) > 1 for x in chain_l) else None
        entry = None
        if role == "inout":
            if "store" in by_kind:
                sw = part_width("store")
                if sw != pw:
                    raise InlineSassError(
                        "width_mismatch",
                        f"function {rows.name}: binder {binder.name!r} (inout) store is {sw}-bit "
                        f"but load is {pw}-bit at {rows.origin(lo)}..{rows.origin(hi)}",
                        detail={"function": rows.name, "binder": binder.name})
                st_units = units_of("store")
                entry = st_units if st_units != regs else None
                copy_rows.extend(_tie_copies(rows, lo, by_kind["load"], st_units))
        else:  # out: the echo must read the LDS dest or the chain end
            if "echo" in by_kind:
                ew = part_width("echo")
                if ew > pw:
                    raise InlineSassError(
                        "width_mismatch",
                        f"function {rows.name}: binder {binder.name!r} (out) echo is {ew}-bit but "
                        f"the load is {pw}-bit",
                        detail={"function": rows.name, "binder": binder.name})
                allowed = set(lds_units) | set(regs)
                for mk in by_kind["echo"]:
                    eu = _units(mk.data, mk.width)
                    if not set(eu) <= allowed:
                        raise InlineSassError(
                            "live_out_def_in_region",
                            f"function {rows.name}: binder {binder.name!r} (out) echo at "
                            f"{rows.origin(mk.row)} reads {eu} but the load defined {lds_units} "
                            f"(chain end {regs}); the exit register is not the load's register. "
                            f"The fix: rebuild; if it persists, report the kernel shape",
                            detail={"function": rows.name, "binder": binder.name,
                                    "echo": list(eu), "load": list(lds_units)})
    lines = {rows.lines[r] if r < len(rows.lines) else None for v in marker_rows.values() for r in v}
    home = next(iter(lines)) if total < 256 and len(lines) == 1 else None
    return BoundVar(name=binder.name, role=role, width=total, regs=regs, entry_regs=entry,
                    marker_rows=marker_rows, chain=None if role == "in" else chain,
                    home_line=None if home is None else int(home)), copy_rows


def _bra_predicate(guard: Optional[str], ops: List[str]) -> Optional[str]:
    """The predicate controlling a BRA (``@Pn BRA`` / ``BRA.U UPn``), or None when unconditional."""
    if guard is not None:
        p = guard.lstrip("!")
        return None if p in ("PT", "UPT") else p
    for o in ops[:-1]:
        m = re.match(r"^!?(U?P\w+)$", o)
        if m and m.group(1) not in ("PT", "UPT"):
            return m.group(1)
    return None


#: an operand of a uniform row built from uniform registers and constants alone: a UR, a uniform predicate (the
#: carry of a 64-bit UIADD3 pair) or an immediate
_UNIFORM_SRC_RE = re.compile(r"^(!?(UR\d+|URZ|UP[0-6]|UPT)|-?(0x[0-9a-fA-F]+|\d+))$")


def _foreign_row_advice(rows: FunctionRows, i: int, lo: int, hi: int,
                        binders: Optional[Dict[str, BoundVar]]) -> str:
    """The cause and fix for the foreign row ``i`` of the marker loop ``[lo, hi]`` when binding again cannot
    help, else the general words."""
    guard, op, ops = _split_row(rows.texts[i])
    if _root(op) == "YIELD":
        return ("ptxas put its YIELD, a scheduling hint at a loop head, in the marker loop. The patch keeps one "
                "only as the row a branch of your kernel lands on: unguarded, on the marker loop's first row, with "
                "that branch entering there (help {topic: \"inline_sass\"}). The fix: "
                "if the block is the first statement of a loop body, put it after that statement; otherwise rebuild, "
                "and if the YIELD persists, report the kernel shape")
    dest = _reg_token(ops[0]) if ops else ""
    if op == "IMAD.U32" and len(ops) == 4 and ops[1] == ops[2] == "RZ" and _R_RE.match(dest) \
            and _UR_TOK_RE.match(ops[3]):
        return ("ptxas copied a uniform register into an R register inside the loop: an `in` value it "
                "rematerialised there, a zero it set for an `out` binder it guards (a wide `out` most often), "
                "or the not-taken side of a conditional it if-converted. Binding that value again cannot help. "
                "The fix: make a wide `out` binder `inout` with its zero-init in CUDA before the block; move the "
                "block out of an if/else and pass the condition in as a binder; for a uniform `in` value, make it "
                "depend on the lane (an asm mov is copied straight through)")
    own = next((name for name, b in (binders or {}).items() if dest in b.regs), None)
    if own is not None and binders[own].role != "out" and len(ops) > 1 \
            and all(o in ("RZ", "URZ") or o.lstrip("-").startswith("0x") for o in ops[1:]):
        return (f"The row writes binder '{own}''s own register, so its value is being built inside the loop, as "
                "ptxas does for a compile-time constant, and binding it again cannot help. The fix: make the value "
                "a runtime one (an expression ptxas cannot fold), or write it as an immediate in the row")
    if guard not in (None, "PT", "UPT") and _root(op) == "UMOV" and len(ops) == 2 and _UR_TOK_RE.match(dest) \
            and (ops[1] == "URZ" or _parse_imm(ops[1]) is not None):
        return (f"ptxas sets {dest} to a constant under the guard {guard} inside the loop, so what {dest} holds after "
                "it depends on that guard. No binder can name ptxas's constant, and the patch writes one again in "
                "front of the block only when an unguarded UMOV sets it. The fix: report the kernel shape")
    if guard is None and _UR_TOK_RE.match(dest) and len(ops) > 1 and all(_UNIFORM_SRC_RE.match(o) for o in ops[1:]):
        # an in_64 address from a uniform base, computed again where the loop uses it, which another loop
        # row copies into the binder's register
        copies = [_split_row(rows.texts[j])[2] for j in range(lo, hi + 1) if j != i]
        dests = {_reg_token(c[0]) for c in copies if c and any(_reg_token(o) == dest for o in c[1:])}
        name = next((n for n, b in (binders or {}).items() if dests & set(b.regs + (b.entry_regs or ()))), None)
        if name is not None:
            return (f"ptxas computes binder '{name}''s value at its use inside the loop, from uniform registers and "
                    "constants, so binding it again cannot help. The fix: pass the raw values in and derive the value "
                    "inside the block, or make it depend on the lane (an asm mov is copied straight through)")
    return ("ptxas moved real work into the loop. The fix: bind that value with a binder so it stays outside, "
            "or rebuild")


def _classify_scaffold(rows: FunctionRows, lo: int, hi: int, marker_rows: Set[int],
                       copy_rows: Set[int], *, fence: bool, barrier_ids=(), lane: bool = False,
                       binders: Optional[Dict[str, BoundVar]] = None,
                       consts: Optional[List[Dict[int, Any]]] = None, entry_head: bool = False) -> Dict[int, str]:
    """Every region row is a marker or a known scaffold shape, else refuse: anything else is foreign code
    the patch must never delete. A MEMBAR is scaffold only in a ``fence`` block, a lane row only in a
    ``lane`` one. ``binders`` lets the refusal name a binder's own register; ``consts``
    (matcher._ur_constants) lets a lane zero be a copy of a UR proven 0. ``entry_head``: a kernel branch enters
    at lo (_single_entry_labels), so a YIELD there is ptxas's hint on the kernel loop's head, which the
    patch keeps as the entry row."""
    kinds: Dict[int, str] = {}
    clock_regs: Set[str] = set()
    clock_preds: Set[str] = set()
    pending_barriers = set(barrier_ids)
    for i in range(lo, hi + 1):
        t = rows.texts[i]
        guard, op, ops = _split_row(t)
        root = _root(op)
        if i in marker_rows:
            kinds[i] = "marker"
            continue
        if i in copy_rows:
            kinds[i] = "copy"
            continue
        # ptxas may sink input parameter loads into the marker loop; they are kept, not deleted
        if guard is None and re.fullmatch(r"(?:LDC|LDCU|ULDC)(?:\.(?:U8|S8|U16|S16|64|128))?", op) \
                and len(ops) == 2 and _REG_RE.fullmatch(ops[0]) \
                and re.fullmatch(r"c\[0x[0-9a-fA-F]+\]\[0x[0-9a-fA-F]+\]", ops[1]):
            kinds[i] = "input_load"
            continue
        # ... and rematerialise a uniform in-value there; _input_loads proves the source holds its entry value
        if _uniform_copy_source(t) is not None and any(
                b.role in ("in", "inout") and ops[0] in (b.entry_regs or b.regs) for b in (binders or {}).values()):
            kinds[i] = "input_load"
            continue
        if i == hi and root == "BRA":
            pred = _bra_predicate(guard, ops)
            if pred is None:
                raise InlineSassError(
                    "foreign_row_in_region",
                    f"function {rows.name}: row {rows.origin(i)} {t!r} closes the region "
                    f"{rows.origin(lo)}..{rows.origin(hi)} with an UNCONDITIONAL backward BRA; "
                    f"a marker loop's back edge is always guarded (while (clock() & 3)), so this "
                    f"is a real loop, not a marker loop. Patching it would replace an infinite "
                    f"loop with fallthrough. The fix: rebuild; if it persists, report the shape",
                    detail={"function": rows.name, "row": i, "text": t, "region": [lo, hi]})
            if pred not in clock_preds:
                raise InlineSassError(
                    "foreign_row_in_region",
                    f"function {rows.name}: row {rows.origin(i)} {t!r} closes the region "
                    f"{rows.origin(lo)}..{rows.origin(hi)} on predicate {pred}, which no clock consumer "
                    "inside the region produces; the loop condition is not while (clock() & 3), so this is "
                    "a real loop, not a marker loop. The fix: rebuild; if it persists, report the shape",
                    detail={"function": rows.name, "row": i, "text": t, "pred": pred,
                            "region": [lo, hi]})
            kinds[i] = "bra"
            continue
        if root == "NOP":
            kinds[i] = "nop"
            continue
        if root == "YIELD" and guard is None and i == lo and entry_head:
            # kept, not deleted: kerneltools makes it the row the entering branch lands on
            kinds[i] = "yield"
            continue
        bid = sync_barrier_id(op, guard, ops)
        if bid is not None and bid in pending_barriers:
            pending_barriers.remove(bid)
            kinds[i] = "barrier"
            continue
        if root in _FENCE_ROOTS:
            if not fence:
                raise InlineSassError(
                    "foreign_row_in_region",
                    f"function {rows.name}: row {rows.origin(i)} {t!r} inside the marker loop "
                    f"{rows.origin(lo)}..{rows.origin(hi)} is a memory fence, but the block does "
                    f"not carry the fence option; deleting it would drop a real memory-ordering "
                    f"operation. The fix: write the block as __sass__(fence, ...) and rebuild",
                    detail={"function": rows.name, "row": i, "text": t, "region": [lo, hi]})
            kinds[i] = "fence"
            continue
        if _is_filler(t):
            _membar_guard(rows, i, lo, hi, fence=fence)     # refuses unless it guards the fence's MEMBAR
            kinds[i] = "fence_guard"
            continue
        if root == "UMOV" and guard is None and len(ops) == 2 and _UR_TOK_RE.match(ops[0]) \
                and (ops[1] == "URZ" or _parse_imm(ops[1]) is not None):
            kinds[i] = "umov"
            continue
        # a clock row must read SR_CLOCK*; any other source is foreign code
        if root in _CLOCK_ROOTS + ("S2R", "S2UR") and guard is None and len(ops) == 2 \
                and ops[1].startswith("SR_CLOCK"):
            clock_regs.add(_reg_token(ops[0]))
            kinds[i] = "clock"
            continue
        if root in _CLOCK_CONSUMERS and any(_reg_token(o) in clock_regs for o in ops[1:]):
            # results stay clock-derived; RZ/URZ/PT/UPT are sinks, never carriers
            for o in ops[:2]:
                tok = _reg_token(o).lstrip("!")
                if tok in ("RZ", "URZ", "PT", "UPT"):
                    continue
                if re.match(r"^U?P\d+$", tok):
                    clock_preds.add(tok)
                elif _REG_RE.match(tok):
                    clock_regs.add(tok)
            kinds[i] = "clock"
            continue
        if lane and (_lane_shape(t) is not None
                     or _lane_zero(t, consts[i] if consts is not None else None) is not None):
            kinds[i] = "lane"        # proven by _lane_guards once regflow's facts exist
            continue
        if _frame_row(t):
            kinds[i] = "frame"       # proven by _frame_rows once regflow's facts exist
            continue
        if root in _SPILL_ROOTS:
            raise _spill_in_region(rows, i, lo, hi, t)
        raise InlineSassError(
            "foreign_row_in_region",
            f"function {rows.name}: row {rows.origin(i)} {t!r} inside the marker loop "
            f"{rows.origin(lo)}..{rows.origin(hi)} is not a marker or scaffold row (clock read "
            f"of SR_CLOCK* + its consumers, fence of a fence block, UMOV base, NOP, copy chain, "
            f"conditional back-edge BRA). {_foreign_row_advice(rows, i, lo, hi, binders)}",
            detail={"function": rows.name, "row": i, "text": t, "region": [lo, hi]})
    if pending_barriers:
        raise InlineSassError(
            "foreign_row_in_region",
            f"function {rows.name}: missing compiled barrier resource markers for "
            f"IDs {sorted(pending_barriers)}; recompile the source containing the barriers",
            detail={"function": rows.name, "barrier_ids": sorted(pending_barriers)})
    return kinds


#: ptxas's guard in front of a MEMBAR: this many never-executed ``@!PT LDS RZ, [RZ]`` rows, the LDGSTS guard's
#: filler (docs/INLINE_SASS.md §21). Every run in front of a MEMBAR that the corpus grep found had four.
_MEMBAR_GUARD_ROWS = 4


def _is_filler(text: str) -> bool:
    """ptxas's never-executed filler row, ``@!PT LDS RZ, [RZ]`` (ldgsts_guard.FILLER_TEXT)."""
    return "".join(text.strip().rstrip(";").split()) == "".join(FILLER_TEXT.split())   # any spacing


def _membar_guard(rows: FunctionRows, i: int, lo: int, hi: int, *, fence: bool) -> None:
    """Row i of the marker loop [lo, hi] is ptxas's filler row. The patch deletes it with the fence only as the
    MEMBAR guard: one of exactly four filler rows directly in front of a MEMBAR, the run and its MEMBAR
    inside the loop of a fence block and past lo, no label on any of the four, and in a function with no LDGSTS
    and no MEMBAR outside the loop. Anything else refuses, fail-closed, because such a run may guard a row the patch
    keeps: ptxas may leave a row short of its own guard when filler rows already sit in front of it (the fence's
    second MEMBAR has none, and filler rows protect an LDGSTS even with rows between them, §21). lo is where the
    loop's back edge lands; a branch or jump table that lands on another row of the loop has refused already
    (_single_entry_labels, jumptables.check_region), and in a decoded function any other row that names a target
    there names its label."""
    s = i
    while s > 0 and _is_filler(rows.texts[s - 1]):
        s -= 1
    e = i + 1
    while e < len(rows.texts) and _is_filler(rows.texts[e]):
        e += 1
    run = f"{rows.origin(s)}..{rows.origin(e - 1)}"
    roots = [_root(_split_row(t)[1]) for t in rows.texts]
    membar_next = e < len(roots) and roots[e] in _FENCE_ROOTS
    labelled = sorted(set(rows.labels.values()) & set(range(s, e)))
    # the rows these fillers may also guard: any LDGSTS, and any MEMBAR outside this loop (one in another fence
    # block's loop refuses too, more than it needs to)
    kept = [k for k, r in enumerate(roots) if r == "LDGSTS" or (r in _FENCE_ROOTS and not lo <= k <= hi)]
    fix = "The fix: rebuild; if it persists, report the kernel shape"
    if e - s != _MEMBAR_GUARD_ROWS:
        why = f"the run {run} has {e - s} rows, not {_MEMBAR_GUARD_ROWS}"
    elif s <= lo or e > hi:
        why = f"the run {run} does not sit inside the marker loop past its first row, where the loop's back edge lands"
    elif not membar_next:
        why = f"the row after the run {run} is {rows.texts[e]!r}, not a MEMBAR"
    elif labelled:
        why = f"a label names {rows.origin(labelled[0])}, inside the run {run}"
    elif kept:
        where = "in" if lo <= kept[0] <= hi else "outside"
        why = (f"the function holds {rows.texts[kept[0]]!r} at {rows.origin(kept[0])}, {where} this marker loop, which "
               "these rows may also guard")
        if fence and where == "outside":
            # the rewriter sets the fence option on a block holding an EXIT or a raw .word row, or the user writes
            # it, as §10's proxy_fence_half route asks; an LDGSTS in the loop stays a foreign row with no fence, so
            # it keeps the general fix
            fix = ("The fix: if the block needs no fence, give it none: drop the fence option if you wrote it, and "
                   "keep the kernel's exit and any raw .word row out of the block. If it needs the fence, as on the "
                   "proxy_fence_half route with fence.proxy.async after the block, report the kernel shape")
    elif not fence:
        why = "the block does not carry the fence option"
        fix = "The fix: write the block as __sass__(fence, ...) and rebuild"
    else:
        return
    raise InlineSassError(
        "foreign_row_in_region",
        f"function {rows.name}: row {rows.origin(i)} {rows.texts[i]!r} inside the marker loop "
        f"{rows.origin(lo)}..{rows.origin(hi)} is one of ptxas's never-executed filler rows, which the patch deletes "
        f"only as the MEMBAR guard, because another run may guard a row the patch keeps: exactly {_MEMBAR_GUARD_ROWS} "
        f"of them directly in front of a fence block's MEMBAR in its marker loop, past its first row, with no label "
        f"on them, in a function with no LDGSTS and no MEMBAR outside that loop (help {{topic: \"inline_sass\"}}). Here {why}. {fix}",
        detail={"function": rows.name, "row": i, "text": rows.texts[i], "region": [lo, hi], "run": [s, e - 1]})


def _frame_row(text: str) -> bool:
    """ptxas's stack-frame row, ``IADD R1, R1, -imm`` with no guard: the kernel's entry moves the stack
    pointer R1 down by its frame size once. sm_120a spells it this way; another spelling still
    refuses as a foreign row."""
    guard, op, ops = _split_row(text)
    if guard is not None or op != "IADD" or len(ops) != 3 or ops[0] != "R1" or ops[1] != "R1":
        return False
    size = _parse_imm(ops[2])
    return size is not None and size < 0


def _branches_back(rows: FunctionRows, lo: int, hi: int) -> List[int]:
    """The rows past the marker loop [lo, hi] that branch to a row at or before lo, through which the kernel can
    run the loop again: a direct BRA, BSSY or JMP, or an indirect branch whose proven jump table lands there
    (jumptables.sites; function_shape_blockers has already refused an unproven one)."""
    proven, _unproven = _jt.sites(rows)
    back: List[int] = []
    for j in range(hi + 1, len(rows.texts)):
        _g, op, _o = _split_row(rows.texts[j])
        if _root(op) in ("BRA", "BSSY", "JMP"):
            tgt = _branch_target(rows.texts[j], rows)
            targets: Tuple[int, ...] = () if tgt is None else (tgt,)
        else:
            targets = tuple(proven.get(j, ()))
        if any(t <= lo for t in targets):
            back.append(j)
    return back


def _frame_rows(rows: FunctionRows, lo: int, hi: int, kinds: Dict[int, str], facts: Any, rf: Any,
                entries: Tuple[int, ...]) -> List[str]:
    """The stack-frame row ptxas scheduled into the marker loop of a block that opens the kernel, as the row the
    patch writes again in front of the block's body (bind replays it with the input loads). In the marker
    build it runs on every pass of the marker loop; the kernel without the markers runs it once, and so does
    the patch, which is right while the loop is entered once and nothing else in it touches R1. So it refuses
    a second frame row, a kernel branch to the loop's first row (back or forward) or from past the loop to a
    row before it (each pass of a kernel loop would move R1 again), any other row of the loop that reads or
    writes R1 or that regflow cannot read (poison, unknown), and a build without regflow, which cannot see
    those reads and writes."""
    frames = [i for i in range(lo, hi + 1) if kinds.get(i) == "frame"]
    if not frames:
        return []
    i = frames[0]
    head = (f"function {rows.name}: row {rows.origin(i)} {rows.texts[i]!r} inside the marker loop "
            f"{rows.origin(lo)}..{rows.origin(hi)} is ptxas's stack-frame row, which the patch writes again once "
            "in front of the block when ")
    detail = {"function": rows.name, "row": i, "text": rows.texts[i], "region": [lo, hi]}

    def refuse(why: str, **more: Any) -> None:
        raise InlineSassError("foreign_row_in_region", head + why, detail=dict(detail, **more))
    if len(frames) > 1:
        refuse(f"it is the loop's only one, but {rows.origin(frames[1])} {rows.texts[frames[1]]!r} is another. "
               "The fix: rebuild; if it persists, report the kernel shape", rows=frames)
    if entries:
        refuse(f"no branch of your kernel enters the loop at its first row, but {rows.origin(entries[0])} "
               f"{rows.texts[entries[0]]!r} does: a kernel loop through it would move the stack pointer again "
               "on each pass, and the proof covers no second way in. The fix: put the block where the kernel "
               "reaches it once by falling through, outside its loops and branches", entry_branches=list(entries))
    back = _branches_back(rows, lo, hi)
    if back:
        refuse(f"no branch of your kernel leads back to the loop, but {rows.origin(back[0])} "
               f"{rows.texts[back[0]]!r} branches to a row at or before its first row, so each pass of that "
               "kernel loop would move the stack pointer again. The fix: put the block where the kernel runs it "
               "once, outside its loops", back_branches=back)
    if facts is None:
        refuse("regflow proves that no other row of the loop touches R1, and regflow checks are disabled "
               "(regflow=False). The fix: match with regflow")
    r1 = rf.bits_of_names(["R1"], "stack frame")
    for j in range(lo, hi + 1):
        ins = facts.program.insts[j]
        if j != i and (ins.poison or ins.unknown or (ins.reads | ins.writes) & r1):
            refuse(f"no other row of the loop touches R1, but {rows.origin(j)} {rows.texts[j]!r} may. The fix: "
                   "rebuild; if it persists, report the kernel shape", other=j)
    return [rows.texts[i].strip().rstrip(";").strip()]


def _input_loads(rows, lo, hi, kinds, binders, facts, rf):
    """Sunk constant loads that may move to the entry: each destination is a bound input, no row before the
    load in the region reads it, no other sunk load writes it, and every input marker that reads it sees
    this load's value alone. The patch replaces the whole region, so any other write there (an out binder's
    marker reusing the register once the input is stored, as ptxas does for ``cycles(clk)``) goes with it.
    Their controls do not move; the scheduler assigns new ones."""
    inputs = {u for b in binders.values() if b.role in ("in", "inout") for u in (b.entry_regs or b.regs)}
    loads = []
    for i, kind in kinds.items():
        if kind != "input_load":
            continue
        if facts is None:
            raise InlineSassError(
                "foreign_row_in_region",
                f"function {rows.name}: cannot preserve input load at {rows.origin(i)} "
                f"{rows.texts[i]!r} with regflow checks disabled (regflow=False): only regflow can prove "
                "the load's value is the one the block's inputs read. The fix: match with regflow",
                detail={"function": rows.name, "row": i, "region": [lo, hi]})
        dests = rf.defs_at(facts, i)
        why = None
        if not dests or not dests <= inputs:
            why = (f"it writes {sorted(dests - inputs) or 'nothing'}, which no in or inout binder "
                   "of the block reads")
        elif any(ins.reads & facts.program.insts[i].writes for ins in facts.program.insts[lo:i]):
            why = "a row above it in the marker loop already reads its destination"
        elif (src := _uniform_copy_source(rows.texts[i])) is not None and any(
                ins.writes & rf.bits_of_names([src], "uniform copy") for ins in facts.program.insts[lo:hi + 1]):
            why = f"a row of the marker loop writes {src}, so the value it copies is not the one the block sees"
        else:
            for u in sorted(dests):
                other = [j for j in rf.rows_defining(facts, u)
                         if lo <= j <= hi and j != i and kinds.get(j) == "input_load"]
                if other:
                    why = (f"the input load at {rows.origin(other[0])} {rows.texts[other[0]]!r} "
                           f"also writes {u}")
                    break
                stale = _input_reads_not_from(facts, rf, binders, i, u)
                if stale is not None:
                    r, defs = stale
                    why = (f"the input marker at {rows.origin(r)} {rows.texts[r]!r} reads {u} from "
                           + (", ".join(f"{rows.origin(j)} {rows.texts[j]!r}" for j in defs if j != i)
                              if defs else "a path regflow cannot follow")
                           + ", not from the load")
                    break
        if why is not None:
            raise InlineSassError(
                "foreign_row_in_region",
                f"function {rows.name}: cannot preserve input load at {rows.origin(i)} "
                f"{rows.texts[i]!r}: {why}. The patch keeps the load and deletes the rest of the "
                "marker loop, so the block's inputs must read exactly the value it loads. The fix: "
                "rebuild; if it persists, report the kernel shape",
                detail={"function": rows.name, "row": i, "region": [lo, hi], "why": why})
        loads.append(rows.texts[i])
    return loads


def _input_reads_not_from(facts, rf, binders, load: int, unit: str):
    """``(row, reaching defs)`` for the first input marker that reads ``unit`` and can see a value other
    than the one row ``load`` writes, or None when every such read sees that load's value alone. Reaching
    defs of None mean a path regflow cannot follow; they refuse too."""
    bit = rf.bits_of_names([unit], "input load")
    for b in binders.values():
        if b.role not in ("in", "inout") or unit not in (b.entry_regs or b.regs):
            continue
        for r in b.marker_rows.get("store", ()):
            if not facts.program.insts[r].reads & bit:
                continue
            defs = _reaching_defs(facts, r, unit)
            if defs != [load]:
                return r, defs or []
    return None


def _live_after_is_readable(rows: FunctionRows, lo: int, hi: int, facts: Any,
                            unit: str) -> None:
    """Called only when a live-after refusal is certain: blame the row that caused it, not the scaffold.

    regflow makes an opcode with no R/W rule, or a CALL it cannot summarise, read every register, so one
    such row after the loop reports the loop's own clock register and back-edge predicate live (seen with
    `CGAERRBAR` on a cg::grid_group kernel)."""
    fence = list(getattr(facts, "call_fence_rows", ()) or ())
    if fence:
        r = fence[0]
        raise InlineSassError(
            "call_unsummarised",
            f"function {rows.name}: the CALL at {rows.origin(r)} {rows.texts[r]!r} runs after the "
            f"marker loop {rows.origin(lo)}..{rows.origin(hi)}, and regflow cannot summarise its "
            "callee (not a leaf CALL.REL.NOINC subroutine it can bound), so it counts every register "
            f"as read there. {unit} is reported live after the loop for that reason alone, so the "
            "liveness proof the patch needs cannot run. The fix: move the block after the call, or "
            "change the code the call comes from so ptxas emits no such call (a leaf CALL.REL.NOINC "
            "subroutine, such as a divide slow path, is summarised and does not block)",
            detail={"function": rows.name, "row": r, "text": rows.texts[r],
                    "region": [lo, hi], "unit": unit, "call_rows": fence[:16]})
    opaque = list(getattr(facts, "opaque_rows", ()) or ())
    if not opaque:
        return
    r = opaque[0]
    _g, op, _o = _split_row(rows.texts[r])
    root = _root(op)
    raise InlineSassError(
        "liveness_opaque",
        f"function {rows.name}: row {rows.origin(r)} {rows.texts[r]!r} is reachable from the "
        f"marker loop {rows.origin(lo)}..{rows.origin(hi)}, and the register model has no "
        f"read/write rule for {root}. regflow must then assume that row reads every register. "
        f"{unit} is reported live after the loop for that reason alone, so the liveness proof the "
        f"patch needs cannot run. The fix: add a {root} rule to sass-isa/tools/stall/sass_rw.py",
        detail={"function": rows.name, "row": r, "root": root,
                "text": rows.texts[r], "region": [lo, hi],
                "unit": unit, "opaque_rows": opaque[:16]})


def _hoisted_candidates(rows: FunctionRows, lo: int) -> List[Tuple[int, Optional[int]]]:
    """(row, URn or None) for scaffold-shaped rows directly above the label."""
    out = []
    j = lo - 1
    while j >= 0:
        guard, op, ops = _split_row(rows.texts[j])
        root = _root(op)
        if j > 0 and _root(_split_row(rows.texts[j - 1])[1]).startswith("CALL"):
            # the row after a CALL is its return point: deleting it would strand the CALL
            break
        if root == "NOP":
            out.append((j, None))
        elif root == "UMOV" and guard is None and len(ops) == 2 and _UR_TOK_RE.match(ops[0]) \
                and (ops[1] == "URZ" or _parse_imm(ops[1]) is not None):
            out.append((j, int(_UR_TOK_RE.match(ops[0]).group(1))))
        elif (_lane_shape(rows.texts[j]) or ("copy",))[0] == "copy":
            break
        # a lane mask or guard row is passed over and kept. The patch keeps it too: cuda-edit will not
        # delete the S2R, which sets a scoreboard, and deleting the guard tests piles their stalls onto a
        # neighbour that may then be too long to delete
        j -= 1
    out.reverse()
    return out


def _lineinfo_check(rows: FunctionRows, blk: Block, marks: List[_MarkerRow],
                    warnings: List[str], require: bool, seen_warn: Set[str],
                    translate: Optional[Dict[int, int]] = None) -> None:
    """``translate``: the block's marked-file -> compiled-file line map (contract §13.1), None when the cubin
    is the marked compile. A marked line with no image refuses."""
    has_lines = any(l is not None for l in rows.lines)
    if not has_lines:
        if require:
            raise InlineSassError(
                "lineinfo_mismatch",
                f"function {rows.name}: the cubin carries no line attribution, so the lineinfo "
                f"cross-check cannot run. The fix: compile with -lineinfo",
                detail={"function": rows.name})
        key = rows.name
        if key not in seen_warn:
            seen_warn.add(key)
            warnings.append(f"function {rows.name}: no lineinfo in the cubin; the lineinfo "
                            f"cross-check did not run (compile with -lineinfo to enable it)")
        return
    for mk in marks:
        ln = rows.lines[mk.row]
        # Measured with nvdisasm -g: the id marker reports the loop's line (a segment's, beside it, too), a binder
        # marker its lambda's.
        if mk.kind in ("id", "segment"):
            cands: Tuple[int, ...] = (int(blk.loop_line()),)
        else:
            cands = blk.lambda_lines()
        if translate is None:
            want: Tuple[int, ...] = cands
        else:
            images_all: List[int] = []
            for marked in cands:
                images = translate.get(int(marked))
                if isinstance(images, int):
                    images = (images,)
                if not images:
                    raise InlineSassError(
                        "line_untranslatable",
                        f"function {rows.name}: block {blk.id} puts a {mk.kind} marker on marked-file "
                        f"line {marked}, but the line translation for the compiled file has no image "
                        f"for that line; the cross-check cannot run without guessing. The fix: rebuild "
                        f"the artifact so its split line map covers every block line",
                        detail={"function": rows.name, "block": blk.id, "marked_line": marked})
                images_all.extend(int(x) for x in images)
            want = tuple(images_all)
        if ln not in want:
            marked_disp = cands[0] if len(cands) == 1 else list(cands)
            xl_note = "" if translate is None else f" (marked-file line {marked_disp})"
            want_disp = want[0] if len(want) == 1 else list(want)
            fix = (f"the #line directive on line {blk.conditional_line_directive} above the block lies "
                   "inside a conditional region, which the preprocessor may keep or skip. The fix: move "
                   "the directive out of the conditional region, or move the block above it"
                   if blk.conditional_line_directive is not None else
                   "a #line directive before the block renumbers its lines. The fix: remove the "
                   "directive, or move the block above it" if blk.line_directive else
                   "the offset match and the line table disagree. The fix: rebuild from the current "
                   "source (a stale manifest or cubin)")
            raise InlineSassError(
                "lineinfo_mismatch",
                f"function {rows.name}: marker row {rows.origin(mk.row)} {rows.texts[mk.row]!r} "
                f"(block {blk.id}, offset {mk.off:#x}) is attributed to source line {ln} but the "
                f"block puts this marker on line {want_disp}{xl_note}; {fix}",
                detail={"function": rows.name, "row": mk.row, "line": ln,
                        "block_line": want_disp})


#: ptxas's spill and reload of a register (local memory)
_SPILL_ROOTS = ("LDL", "STL")


def _spill_in_region(rows: FunctionRows, i: int, lo: int, hi: int,
                     text: str) -> InlineSassError:
    """A spill in the marker loop is register pressure, not moved work: the spilled values are often the
    binders themselves (field notes 4.2/4.3)."""
    spills = [k for k in range(lo, hi + 1) if _root(_split_row(rows.texts[k])[1]) in _SPILL_ROOTS]
    line = rows.lines[i] if i < len(rows.lines) else None
    where = f" (source line {line})" if line else ""
    cap = f" at its {rows.regcount}-register count" if rows.regcount else ""
    return InlineSassError(
        "foreign_row_in_region",
        f"function {rows.name}: row {rows.origin(i)} {text!r} inside the marker loop "
        f"{rows.origin(lo)}..{rows.origin(hi)}{where} is a local-memory access (LDL/STL): "
        f"{len(spills)} such row(s) sit in the loop. Most often this is a register SPILL: ptxas ran "
        f"out of registers around this block{cap} and spilled values (likely the block's own binders) "
        "there, because the binders plus what the kernel keeps live at this call site do not fit. (A "
        "thread-local array indexed at run time looks the same: check the source line.) The fix for a "
        "spill: free registers at this site (fewer live values or binders, narrower binders), raise "
        "the register cap, or keep the CUDA path at this call site and use the SASS block elsewhere",
        detail={"function": rows.name, "row": i, "text": text, "region": [lo, hi],
                "spills": spills, "regcount": rows.regcount, "line": line})


def _rotated_marker_loop(rows: FunctionRows, manifest: Manifest,
                         edges: List[Tuple[int, int]], markers: List["_MarkerRow"],
                         block_id: int) -> Optional[Dict[str, Tuple[int, int]]]:
    """A marker loop ptxas rotated: one straight-line copy of every marker offset falling into a back-edge
    region holding the same set. -> ``{"copy": rows, "loop": region}`` or None."""
    blk = manifest.block(block_id)
    if blk is None:
        return None
    # a segment's markers are left out: this only names the shape for a refusal
    mine = [m for m in markers if m.block_id == block_id and m.kind != "segment"]
    want = sorted(blk.expected_offsets(m.off for m in mine))
    outside = [m for m in mine if _innermost_region(edges, m.row) is None]
    if not outside or sorted(m.off for m in outside) != want:
        return None
    last = max(m.row for m in outside)
    by_region: Dict[Tuple[int, int], List[int]] = {}
    for m in mine:
        reg = _innermost_region(edges, m.row)
        if reg is not None:
            by_region.setdefault(reg, []).append(m.off)
    after = sorted(reg for reg, offs in by_region.items() if reg[0] > last and sorted(offs) == want)
    if not after:
        return None
    first, head = min(m.row for m in outside), after[0][0]
    if not _falls_into(rows, first, head):
        return None
    return {"copy": (first, last), "loop": after[0]}


# control flow a straight-line copy may not hold
_PATH_BREAKERS = frozenset(("EXIT", "RET", "BRX", "BRXU", "JMP", "JMX",
                            "JMXU", "CALL", "KILL", "BPT", "BREAK", "SYNC",
                            "WARPSYNC", "BSYNC", "BSSY"))
_PRED_OPERAND_RE = re.compile(r"^!?U?P\d+$")


def _falls_into(rows: FunctionRows, first: int, head: int) -> bool:
    """Do rows ``first..head-1`` run straight into ``head``: no label enters their middle and their only
    control flow is conditional direct branches?"""
    if not first < head:
        return False
    if any(first < r < head for r in rows.labels.values()):
        return False
    for i in range(first, head):
        guard, op, operands = _split_row(rows.texts[i])
        root = _root(op)
        if root in _PATH_BREAKERS:
            return False
        if root != "BRA":
            continue
        if guard is not None and guard.lstrip("!").upper() not in ("PT", "UPT"):
            continue
        if operands and _PRED_OPERAND_RE.match(operands[0]) and \
                operands[0].lstrip("!") not in ("PT", "UPT"):
            continue
        return False                       # an unconditional BRA
    return True


def _refuse_rotated_marker_loop(rows: FunctionRows, mk: "_MarkerRow",
                                rot: Dict[str, Tuple[int, int]],
                                detail: Dict[str, Any]) -> None:
    """ptxas rotated ``do { markers } while (clock() & 3)`` into one pass plus a bottom-tested loop
    (sm_120a, a block in one arm of a multi-way branch)."""
    (c0, c1), (l0, l1) = rot["copy"], rot["loop"]
    raise InlineSassError(
        "marker_outside_region",
        f"function {rows.name}: block {mk.block_id}'s marker loop was rotated by ptxas: it copied the "
        f"loop's first pass to straight-line rows {rows.origin(c0)}..{rows.origin(c1)} (marker row "
        f"{rows.origin(mk.row)} {rows.texts[mk.row]!r} is one of them) and kept the loop at "
        f"{rows.origin(l0)}..{rows.origin(l1)} for the later passes. Two copies of the block are not "
        "one region to replace. ptxas does this to a block in one arm of a multi-way branch (a switch "
        "case, an if/else-if arm) when the loop exits straight to the join the other arms share; the "
        "rewriter's exit statement after the loop normally stops it, and here it did not. The fix: take "
        "the block out of the multi-way branch. Leave the arm empty and put the block after the branch "
        f"under a predicate, e.g. __sass__(in(o), in(x), in(y), in(z), inout(r)) {{ ISETP.EQ.AND VP0, "
        f"PT, $o, 0x2, PT; @VP0 FFMA $r, $x, $y, $z }} (o is the switch value; one instruction per "
        f"line), or move it under a lone `if (o == 2) {{ ... }}` of its own. Rebuild and dry-run again",
        detail=dict(detail, rotated=True, copy_rows=[c0, c1], loop=[l0, l1]))


def _refuse_peeled_marker_loop(rows: FunctionRows,
                               loops: Dict[Tuple[int, int], List["_MarkerRow"]],
                               outer: Tuple[int, int],
                               inner: Tuple[int, int]) -> None:
    """Refuse the overlap of a real loop and a marker loop. When ptxas peels a marker loop's first iteration,
    the straight-line copy's innermost region is the enclosing real loop, which also holds the second copy's
    loop (field notes 2.7/2.10). The words name that case only when the overlap is a peel."""
    mk_out, mk_in = loops[outer], loops[inner]
    offs_out = {m.off for m in mk_out}
    offs_in = {m.off for m in mk_in}
    blocks = sorted({m.block_id for m in mk_out} & {m.block_id for m in mk_in})
    first = min(m.row for m in mk_out)
    last = max(m.row for m in mk_out)
    same = offs_out == offs_in and last < inner[0]
    raise InlineSassError(
        "multi_entry_region",
        f"function {rows.name}: block {', '.join(map(str, blocks)) or '?'}'s markers sit in two "
        f"places: rows {rows.origin(first)}..{rows.origin(last)} (inside the enclosing loop "
        f"{rows.origin(outer[0])}..{rows.origin(outer[1])}, which is a real loop of your kernel, "
        f"not a marker loop) and the loop {rows.origin(inner[0])}..{rows.origin(inner[1])}"
        + ("; both carry the same marker rows, so ptxas peeled the first "
           "iteration of the block's marker loop into a straight-line copy "
           "ahead of the loop, and a peeled block is not one region to replace"
           if same else
           "; the first set is not inside a back-edge loop of its own")
        + (". A peel like this was seen for a block in one arm of a "
           "multi-way branch (a switch case, an if/else-if arm) whose marker loop exited straight "
           "to the join the other arms share; the rewriter's exit statement after the loop normally "
           "stops that. The fix: if the block sits in such an arm, take it out: leave the arm empty "
           "and put the block after the branch under a predicate, or under a lone `if` of its own"
           if same else
           ". The fix: simplify the control flow around the block (take it "
           "out of a branch arm or an unrolled loop)")
        + ". Rebuild and dry-run again; if it persists, report the kernel shape",
        detail={"function": rows.name, "regions": [list(outer), list(inner)],
                "peeled_first_iteration": same,
                "blocks": blocks, "marker_rows_outside": [first, last]})


def _marker_loops(rows: FunctionRows, manifest: Manifest, edges: List[Tuple[int, int]],
                  markers: List[_MarkerRow]) -> Dict[Tuple[int, int], List[_MarkerRow]]:
    """Each marker's innermost back-edge loop. A marker outside every loop, or two loops that overlap,
    refuse."""
    index = manifest.offset_index()
    loops: Dict[Tuple[int, int], List[_MarkerRow]] = {}
    for mk in markers:
        reg = _innermost_region(edges, mk.row)
        if reg is None:
            who = index[mk.off]
            detail = {"function": rows.name, "row": mk.row, "offset": mk.off,
                      "block": mk.block_id, "binder": who[1], "kind": mk.kind}
            rot = _rotated_marker_loop(rows, manifest, edges, markers, mk.block_id)
            if rot is not None:
                _refuse_rotated_marker_loop(rows, mk, rot, detail)
            if mk.kind != "load":
                raise InlineSassError(
                    "marker_outside_region",
                    f"function {rows.name}: marker row {rows.origin(mk.row)} {rows.texts[mk.row]!r} (block "
                    f"{mk.block_id}, {who[1] or 'id'} {mk.kind} offset {mk.off:#x}) is not inside any "
                    "backward-branch loop: ptxas moved part of the block's marker loop out of the loop, in "
                    "a shape the matcher does not know. The fix: move the block out of the control flow "
                    "around it (a branch arm, an unrolled loop) and rebuild; if it persists, report "
                    f"the kernel shape", detail=detail)
            raise InlineSassError(
                "marker_outside_region",
                f"function {rows.name}: marker row {rows.origin(mk.row)} {rows.texts[mk.row]!r} (block "
                f"{mk.block_id}, {who[1] or 'id'} {mk.kind} offset {mk.off:#x}) is not inside any "
                "backward-branch loop; ptxas sank this load below the back edge because nothing in the loop "
                "reads it. A rewriter-built loop always reads it (an out load has an echo store, an inout "
                "load feeds the next pass's store), so for a __sass__ block report the kernel shape. The "
                "fix for a hand-written marker loop: give every out load an echo store of its full width",
                detail=detail)
        loops.setdefault(reg, []).append(mk)
    # Overlapping innermost regions: a loop nested in a marker loop, or an extra back edge.
    ordered = sorted(loops)
    for a, b in zip(ordered, ordered[1:]):
        if b[0] <= a[1]:
            if a[0] <= b[0] and b[1] <= a[1]:
                _refuse_peeled_marker_loop(rows, loops, a, b)
            raise InlineSassError(
                "multi_entry_region",
                f"function {rows.name}: marker loops {rows.origin(a[0])}..{rows.origin(a[1])} and "
                f"{rows.origin(b[0])}..{rows.origin(b[1])} overlap; a marker loop must be one "
                f"self-contained back-edge region",
                detail={"function": rows.name, "regions": [list(a), list(b)]})
    return loops


def _dropped_lines(rows: FunctionRows, blk: Block, marks: List[_MarkerRow], lo: int, hi: int
                   ) -> Tuple[Tuple[int, int], ...]:
    """The first and last line of each segment of ``blk`` that the preprocessor dropped from the instance whose
    markers are ``marks`` (conditionals.py): exactly one of a segment's two stores is there, or it refuses."""
    dropped = []
    for s in blk.segments:
        found = [mk.off for mk in marks if mk.off in (s.off, s.off + 4)]
        if len(found) != 1:
            raise InlineSassError(
                "partial_instance",
                f"function {rows.name}: marker loop {rows.origin(lo)}..{rows.origin(hi)} of block {blk.id} holds "
                f"{len(found)} stores that say whether the preprocessor kept {s.name}, and a compile writes exactly "
                "one. The fix: rebuild; if it persists, report the kernel shape", line=s.first,
                detail={"function": rows.name, "region": [lo, hi], "block": blk.id, "segment": [s.first, s.last],
                        "found": found})
        if found == [s.off]:
            dropped.append((s.first, s.last))
    return tuple(dropped)


def _instance_block(rows: FunctionRows, manifest: Manifest, marks: List[_MarkerRow],
                    lo: int, hi: int) -> Tuple[int, Block, Tuple[Tuple[int, int], ...]]:
    """The one block whose markers fill the loop exactly, each the kind the manifest names and unguarded but for a
    load's lane guard, and the lines the preprocessor dropped from it."""
    blocks = sorted({mk.block_id for mk in marks})
    if len(blocks) > 1:
        raise InlineSassError(
            "two_blocks_one_loop",
            f"function {rows.name}: marker loop {rows.origin(lo)}..{rows.origin(hi)} holds "
            f"markers of blocks {blocks}; ptxas merged two blocks into one loop. The fix: "
            f"separate the blocks with a data dependence, or rebuild",
            detail={"function": rows.name, "region": [lo, hi], "blocks": blocks})
    block_id = blocks[0]
    blk = manifest.block(block_id)
    assert blk is not None
    dropped = _dropped_lines(rows, blk, marks, lo, hi)
    got = sorted(mk.off for mk in marks if mk.kind != "segment")
    want = blk.expected_offsets(got)
    if got != sorted(want):
        missing = sorted(set(want) - set(got))
        dup = sorted({o for o in got if got.count(o) > 1})
        raise InlineSassError(
            "partial_instance",
            f"function {rows.name}: marker loop {rows.origin(lo)}..{rows.origin(hi)} is a partial "
            f"instance of block {block_id}: missing offsets {[('%#x' % o) for o in missing]}, duplicated "
            f"{[('%#x' % o) for o in dup]}. The fix: rebuild; if it persists, report the kernel shape",
            detail={"function": rows.name, "region": [lo, hi], "block": block_id,
                    "missing": missing, "duplicated": dup})
    for mk in marks:
        want_store = mk.kind in ("store", "echo", "id", "segment")
        if mk.is_store != want_store:
            raise InlineSassError(
                "partial_instance",
                f"function {rows.name}: row {rows.origin(mk.row)} {rows.texts[mk.row]!r} "
                f"carries offset {mk.off:#x} which the manifest calls a {mk.kind} marker, but "
                f"the row is a {'store' if mk.is_store else 'load'}",
                detail={"function": rows.name, "row": mk.row, "offset": mk.off, "kind": mk.kind})
        # a load carries the lane guard, which _lane_guards proves once regflow's facts exist
        if mk.guard is not None and not (blk.lane_guard and mk.kind == "load" and _P_RE.match(mk.guard)):
            raise _guarded_marker(rows, mk)
    return block_id, blk, dropped


def _guarded_marker(rows: FunctionRows, mk: _MarkerRow,
                    unfollowed: Optional[Dict[str, Any]] = None) -> InlineSassError:
    """The refusal for a marker under a guard the matcher cannot prove is the lane guard. ``unfollowed`` is
    the row where the walk back to the guard's definition stopped (``_reaching_defs``): then the guard may well
    be the lane guard, and the refusal names that row rather than an if-converted block, and the
    routes ``how`` (_CallSteps.why_not) that remove its ``call``, the CALL that caused the stop."""
    if unfollowed is not None:
        r, c = unfollowed["row"], unfollowed.get("call")
        if c is None:
            route = "report the kernel shape"
        else:
            from .calls import _callee_hint, _callee_of
            hint = _callee_hint(_callee_of(rows.texts[c]))
            avoid = f"avoid it ({hint})" if hint else "inline the function it calls (__forceinline__)"
            move = f"move the CALL at {rows.origin(c)} below the block"
            route = {"move": move, "either": f"{move}, or {avoid}"}.get(
                unfollowed["how"], f"{avoid}, which removes the CALL at {rows.origin(c)}; moving it does not help")
        return InlineSassError(
            "guarded_marker",
            f"function {rows.name}: marker row {rows.origin(mk.row)} {rows.texts[mk.row]!r} is guarded by "
            f"{mk.guard}, and the lane guard's definition could not be followed to it: {unfollowed['why']}. The "
            f"patch runs the block unguarded, so every value of {mk.guard} that reaches the load must be proven "
            f"to come from the lane mask. The fix: {route}",
            detail={"function": rows.name, "row": mk.row, "guard": mk.guard, "unfollowed_row": r,
                    "why": unfollowed["why"]})
    return InlineSassError(
        "guarded_marker",
        f"function {rows.name}: marker row {rows.origin(mk.row)} {rows.texts[mk.row]!r} is "
        f"predicated (@{mk.guard}), and not by the lane guard the rewriter puts on each load; an if-converted "
        "block would run the user's SASS unguarded. The fix: move the block out of the conditional, or make "
        "the condition a plain branch",
        detail={"function": rows.name, "row": mk.row, "guard": mk.guard})


def _bind_array(rows: FunctionRows, blk: Block, binder: Binder, marks: List[_MarkerRow], lo: int, hi: int
                ) -> Tuple[Dict[str, BoundVar], List[int], _arrays.ArrayShape]:
    """An array binder read off its filled slots: its shape, and each element (or, held _x128, each 128-bit
    group) bound as a binder of its own, named ``v[i]`` (``v.q<k>``), so every per-binder check holds for each
    (docs/INLINE_SASS.md §26)."""
    align = bool(binder.array.get("align128"))
    by_slot: Dict[int, List[_MarkerRow]] = {}
    for mk in marks:
        by_slot.setdefault(mk.part, []).append(mk)
    widths = {mk.width for mk in marks}
    if align and widths != {128}:
        raise InlineSassError(
            "width_mismatch",
            f"function {rows.name}: array binder {binder.name!r} is held _x128, but its markers are "
            f"{sorted(widths)}-bit, not 128. The fix: rebuild",
            detail={"function": rows.name, "binder": binder.name, "widths": sorted(widths)})
    if len(widths) != 1:
        raise InlineSassError(
            "width_mismatch",
            f"function {rows.name}: array binder {binder.name!r}'s element markers have different widths "
            f"{sorted(widths)}. The fix: rebuild",
            detail={"function": rows.name, "binder": binder.name, "widths": sorted(widths)})
    shape = _arrays.shape_of_slots(binder.name, list(by_slot), align128=align,
                                   elem_units=None if align else widths.pop() // 32, function=rows.name)
    if binder.width is not None and binder.width != shape.elem_units * 32:
        raise InlineSassError(
            "width_mismatch",
            f"function {rows.name}: array binder {binder.name!r} asserts {binder.width}-bit elements, but they "
            f"are {shape.elem_units * 32}-bit. The fix: correct the width suffix or the element type",
            detail={"function": rows.name, "binder": binder.name, "declared": binder.width,
                    "learned": shape.elem_units * 32})
    written = _arrays.written_length((binder.array or {}).get("length"))
    if written is not None and written != shape.count:
        # the compile proved the array holds `written` elements, so fewer filled slots are lost markers
        raise InlineSassError(
            "partial_instance",
            f"function {rows.name}: array binder {binder.name!r} is written with {written} elements, and this "
            f"instance's markers fill {shape.count}, so ptxas dropped part of the array. The fix: rebuild; if it "
            "persists, report the kernel shape",
            detail={"function": rows.name, "binder": binder.name, "length": written, "filled": shape.count})
    unit_width = 128 if align else shape.elem_units * 32
    out: Dict[str, BoundVar] = {}
    copy_rows: List[int] = []
    for slot, unit in zip(sorted(by_slot), shape.unit_names()):
        part = Binder(name=unit, role=binder.role, width=unit_width, declared=binder.declared,
                      line=binder.line, col=binder.col)
        bv, crows = _bind(rows, blk, part, [dataclasses.replace(mk, part=0, binder=unit) for mk in by_slot[slot]],
                          lo, hi)
        out[unit] = bv
        copy_rows.extend(crows)
    return out, copy_rows, shape


def _instance_binders(rows: FunctionRows, blk: Block, marks: List[_MarkerRow], lo: int, hi: int,
                      warnings: List[str], who: str
                      ) -> Tuple[Dict[str, BoundVar], Set[int], Dict[str, "_arrays.ArrayShape"]]:
    """The binders read off the markers, the copy rows they claim and the arrays' shapes. Aliasing is
    reported, never refused."""
    for mk in marks:
        if mk.kind in ("id", "segment") and mk.width != 32:
            raise InlineSassError(
                "width_mismatch",
                f"function {rows.name}: block-{mk.kind} marker at {rows.origin(mk.row)} is "
                f"{mk.width}-bit; the rewriter emits a 32-bit {mk.kind} store",
                detail={"function": rows.name, "row": mk.row})
    binders: Dict[str, BoundVar] = {}
    copy_rows: Set[int] = set()
    arrays: Dict[str, _arrays.ArrayShape] = {}
    for binder in blk.binders:
        mine = [mk for mk in marks if mk.binder == binder.name]
        if binder.array is not None:
            units, crows, arrays[binder.name] = _bind_array(rows, blk, binder, mine, lo, hi)
            binders.update(units)
            copy_rows.update(crows)
            continue
        bv, crows = _bind(rows, blk, binder, mine, lo, hi)
        binders[binder.name] = bv
        copy_rows.update(crows)
    unit_owner: Dict[str, str] = {}
    for bv in binders.values():
        for u in bv.regs:
            if u == "RZ":
                continue
            if u in unit_owner and unit_owner[u] != bv.name:
                warnings.append(f"{who}: binders "
                                f"{unit_owner[u]!r} and {bv.name!r} share unit {u} "
                                f"(ptxas common-subexpression aliasing)")
            unit_owner.setdefault(u, bv.name)
    return binders, copy_rows, arrays


def _rebind_live_chain(rows: FunctionRows, lo: int, hi: int, binders: Dict[str, BoundVar],
                       live_after: Set[str], facts: Any) -> None:
    """Bind an out or inout whose loaded value an in-loop copy carries on to the copy the code after the loop
    reads. Before sm_100a ptxas often keeps the value in the load's own register and copies it on only for
    the next iteration's store, so the chain's end is dead after the loop and binding it would leave the
    load's register an unbound live-out. A register still holds the value at the loop's end only when no
    later row in the loop writes it (another binder's load may reuse it). Two such copies live after the loop
    refuse."""
    from . import regflow_edge as _redge
    insts = facts.program.insts
    for name, bv in list(binders.items()):
        if not bv.chain:
            continue
        regs = list(bv.regs)
        others = {u for n2, b2 in binders.items() if n2 != name for u in b2.regs + (b2.entry_regs or ())}
        for k, steps in enumerate(bv.chain):
            last: Dict[str, int] = {}
            for u, row in steps:
                last[u] = max(row, last.get(u, row))
            live = [u for u, row in last.items() if u in live_after and u not in others
                    and not any(insts[j].writes & _redge.bits_of_names([u], "chain unit")
                                for j in range(row + 1, hi + 1))]
            if len(live) > 1:
                raise InlineSassError(
                    "live_out_def_in_region",
                    f"function {rows.name}: the value of binder {name!r} is in {live[0]} and its copy "
                    f"{live[1]} after the marker loop {rows.origin(lo)}..{rows.origin(hi)}, and both are read "
                    "later, so no one register can carry the block's result. The fix: report the kernel shape",
                    detail={"function": rows.name, "binder": name, "units": live, "region": [lo, hi]})
            if live:
                regs[k] = live[0]
        if tuple(regs) != bv.regs:
            # an inout's store source stays its entry; an out has none
            st = bv.entry_regs if bv.entry_regs is not None else (bv.regs if bv.role == "inout" else None)
            binders[name] = dataclasses.replace(bv, regs=tuple(regs),
                                                entry_regs=st if st is not None and st != tuple(regs) else None)


def _region_facts(rows: FunctionRows, lo: int, hi: int, binders: Dict[str, BoundVar],
                  kinds: Dict[int, str], rf: Any, *, arch: str, pred_live_out: str,
                  warnings: List[str], glue_reads: Optional[Dict[int, Set[str]]] = None,
                  flow: Any = None, steps: "_CallSteps",
                  entries: Tuple[int, ...] = ()) -> Tuple[Any, List[Any], List[int], List[int]]:
    """``(facts, input_loads, hoisted, kept)``: the region's regflow facts (None without regflow), its input
    loads, the hoisted scaffold rows and the hoisted rows kept as the compiler's code (``_keeps_hoisted``). A
    value the region writes that is live after it must be bound, and any other hoisted scaffold row must not
    define a live-after UR. ``flow``: the facts of an earlier marker loop of this function, whose program and
    liveness regflow reuses (regflow_edge.region_facts). ``steps``: the function's _CallSteps. ``entries``: the
    outside BRA rows to lo that _entry_branches must prove."""
    from .calls import _callee_touches_pred, call_sites
    from .matcher import _PRED_UNIT_RE
    hoisted_c = _hoisted_candidates(rows, lo)
    if rf is None:
        _entry_branches(rows, lo, hi, list(entries), None, None, set(), steps, frozenset())
        _frame_rows(rows, lo, hi, kinds, None, rf, entries)
        return (None, _input_loads(rows, lo, hi, kinds, binders, None, rf), [r for r, _u in hoisted_c], [])
    bound: Set[str] = set()
    for bv in binders.values():
        bound.update(u for u in bv.regs if u != "RZ")
        if bv.entry_regs:
            bound.update(u for u in bv.entry_regs if u != "RZ")
    facts = rf.region_facts(rows.regflow_texts(), rows.addrs, arch=arch,
                            regcount=rows.regcount, lo=lo, hi=hi, bound_units=bound,
                            branch_targets=_jt.regflow_records(rows),
                            ics=rows.ics,  # sm_8x: the words name the hidden descriptor
                            glue_reads=glue_reads,
                            syscalls=[c.row for c in call_sites(rows) if c.syscall and c.why is None],
                            flow=flow)
    _single_entry_cfg(rows, lo, hi, facts)
    input_loads = _input_loads(rows, lo, hi, kinds, binders, facts, rf)
    # the stack-frame row is written again in front of the body too, so the R1 it leaves is not lost
    input_loads += _frame_rows(rows, lo, hi, kinds, facts, rf, entries)
    live_after = set(getattr(facts, "live_in_after", ()))
    # the region rows the patch deletes and never replays; an input load stays in front of the block
    deleted = frozenset(r for r in range(lo, hi + 1) if kinds.get(r) in _DELETED_KINDS)

    def read_only_by_the_loop(u: str) -> bool:
        """With a kernel branch back to lo, regflow's live-after also counts the marker loop's own
        reads at its top. A unit no binder holds that only rows the patch deletes read is dead after the
        patch. Only the hoisted base above the label uses it (row_cumsum): no kernel seen needs more."""
        return bool(entries) and u not in bound and \
            _context_live_after(rows, lo, hi, facts, u, steps, skip=deleted)[0] == "dead"
    _rebind_live_chain(rows, lo, hi, binders, live_after, facts)
    # before the live-out checks, so a predicate the loop writes refuses here and is not warned of first
    _entry_branches(rows, lo, hi, list(entries), facts, rf, live_after, steps, deleted)
    exit_units: Set[str] = set()
    for bv in binders.values():
        if bv.role in ("out", "inout"):
            exit_units.update(bv.regs)
    for u in sorted(live_after):
        if u in exit_units:
            continue
        inside = [r for r in rf.rows_defining(facts, u) if lo <= r <= hi and kinds.get(r) not in _REPLAYED_KINDS]
        if inside and _PRED_UNIT_RE.match(u) and pred_live_out == "warn" \
                and not _callee_touches_pred(rows, u):
            # a predicate cannot be bound, so refusing offers no way forward
            kind = kinds.get(inside[0], "region")
            warnings.append(
                f"function {rows.name}: the marker loop {rows.origin(lo)}..{rows.origin(hi)} writes {u} "
                f"at {rows.origin(inside[0])} ({kind} row {rows.texts[inside[0]]!r}), and regflow reports "
                f"{u} live after the loop. The patch deletes that write. This is almost always regflow "
                f"being conservative about a {'clock-scaffold ' if kind == 'clock' else ''}predicate; set "
                "'live-out predicates' to 'refuse' to stop instead of warn")
            continue
        if inside:
            reader = None
            words = _live_read_words(rows, facts, lo, hi, u, rf)
            if facts.call_rows:
                # regflow joins every RET to every CALL's next row; ask again along each CALL's own return
                steps.on(facts)
                verdict, reader, ctx_words = _context_live_after(rows, lo, hi, facts, u, steps)
                if verdict == "dead":
                    continue
                words = ctx_words if verdict == "read" else words + ctx_words
                if verdict != "read":
                    reader = None
            again, row = _constant_again(rows, facts, lo, hi, inside, u)
            if again and u not in bound:
                # ptxas's own constant, reused after the block: written again in front of the body
                again = rows.texts[row].strip().rstrip(";").strip()
                if again not in input_loads:
                    input_loads.append(again)
                warnings.append(
                    f"function {rows.name}: the marker loop {rows.origin(lo)}..{rows.origin(hi)} leaves {u} "
                    f"holding the constant {again!r} ({rows.origin(inside[0])}), and the code after it reads that "
                    f"value. {words}No binder can name it, so the patch writes it again in front of the block's "
                    "body")
                continue
            _live_after_is_readable(rows, lo, hi, facts, u)
            kind = kinds.get(row, "region")
            lost = (f"no binder can name it, so deleting the loop would lose what {u} holds. The fix: report the "
                    "kernel shape, because no binder or option of the block keeps it")
            if kind == "lane":
                why = f"The row has the shape of the lane glue, but glue is not read after the loop: {lost}"
            elif kind in _SCAFFOLD_KINDS:
                why = (f"The row is the block's own scaffold ({kind}), which ptxas owns, and the patch writes a value "
                       f"again only when the loop sets it with UMOV to one constant, so {lost}")
            else:
                why = (f"{u} is not bound as out or inout, so deleting the loop would lose that value. The fix: bind "
                       "the value as out or inout")
            raise InlineSassError(
                "live_out_def_in_region",
                f"function {rows.name}: region row {rows.origin(row)} {rows.texts[row]!r} writes {u}, and {u} is "
                f"still live after the marker loop {rows.origin(lo)}..{rows.origin(hi)}. {words}{why}",
                detail={"function": rows.name, "row": row, "unit": u,
                        "region": [lo, hi], **({"reader": reader} if reader is not None else {})})
    hoisted: List[int] = []
    kept: List[int] = []
    for r, urn in hoisted_c:
        if urn is not None and ("UR%d" % urn) in live_after and not read_only_by_the_loop("UR%d" % urn):
            if _keeps_hoisted(lo, hi, facts, rf, "UR%d" % urn, bound):
                kept.append(r)
                warnings.append(
                    f"function {rows.name}: row {rows.origin(r)} {rows.texts[r]!r} above the marker loop label "
                    f"{rows.origin(lo)} sets UR{urn}, which regflow counts live after the loop, and no row of the "
                    "loop and no binder writes it, so the patch keeps the row as the compiler's code")
                continue
            _live_after_is_readable(rows, lo, hi, facts, "UR%d" % urn)
            raise InlineSassError(
                "live_hoisted_scaffold",
                f"function {rows.name}: row {rows.origin(r)} {rows.texts[r]!r} above the "
                f"marker loop label {rows.origin(lo)} defines UR{urn}, which is live after the "
                "loop; it is real code, not dead scaffold, and would survive the patch with "
                "the wrong meaning. The fix: rebuild; if it persists, report the kernel shape",
                detail={"function": rows.name, "row": r, "unit": "UR%d" % urn})
        hoisted.append(r)
    return facts, input_loads, hoisted, kept


def _keeps_hoisted(lo: int, hi: int, facts: Any, rf: Any, unit: str, bound: Set[str]) -> bool:
    """Whether a hoisted `UMOV URn, URZ|imm` above the marker loop's label (``_hoisted_candidates``) whose URn
    is live after the loop is the compiler's own constant that the patch keeps. Rows above
    the label leave the patch only through the dead-producer sweep, the lane-glue removal and the bracket
    moves, and all three honour the keep set the patch puts this row in, so its instruction ships as ptxas
    wrote it (a fold may still set its stall, which is timing, not value). Its value then reaches the code
    after the loop exactly when nothing in between writes URn: no binder holds it (the block writes its
    binders), and no row of the loop writes it, a replayed one included (rows_defining sees every write; the
    live-out checks above let a replayed row, a constant written again and a dead CALL walk through). The
    block's scratch and raw names never take a unit live after the loop (RegionFacts.free_ur,
    bind_raw._check_raw), save under force."""
    return unit not in bound and not any(lo <= r <= hi for r in rf.rows_defining(facts, unit))


# ── The lane guard on each load ──────────────────────────────────────────────────────────────────────

_CALL_OVERLAY = ("CALL", "CALLU", "CALLA", "RET", "RETU", "LONGJMP")


def _live_read_words(rows: FunctionRows, facts: Any, lo: int, hi: int, unit: str, rf: Any) -> str:
    """A sentence naming the row after the loop whose read keeps ``unit`` live, and the branches on the way
   . The walk starts where regflow_edge's live-after check looked and follows only rows where ``unit``
    is live, so it ends at a row that reads it."""
    bit = rf.bits_of_names([unit], "live read")
    insts, liv = facts.program.insts, facts.liveness
    cfg = liv.cfg
    head, last = cfg.block_of[lo], cfg.block_of[hi]
    starts = [hi + 1] if hi + 1 < len(insts) else []
    starts += [cfg.blocks[s][0] for s, _kind in cfg.succ[last] if s != head]
    came = {r: None for r in starts if liv.live_in[r] & bit}
    todo = list(came)
    while todo:
        first = todo.pop(0)
        b = cfg.block_of[first]
        for i in range(first, cfg.blocks[b][1]):
            if insts[i].reads & bit or not liv.live_out[i] & bit:
                path = [first]              # the first row of each block on the walk's way to row i, in order
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                path.reverse()
                ends = [cfg.blocks[cfg.block_of[p]][1] for p in path[:-1]] + [i]
                via = [end - 1 for end, nxt in zip(ends, path[1:]) if end != nxt]
                route = (" over " + ", ".join(rows.origin(r) for r in via[-6:])) if via else ""
                # rows on that way that write the unit without ending its life
                kept = [k for p, end in zip(path, ends) for k in range(p, end)
                        if insts[k].writes & bit and not insts[k].kill & bit]
                maybe = "".join(
                    f"{rows.origin(k)} {rows.texts[k]!r} writes {unit} on the way, but it may keep the old value "
                    "(a guarded row or a load under a predicate may not write at all, and a masked write keeps "
                    "part), so it does not prove the register dead. " for k in kept[:2])
                return f"The read that keeps it live is {rows.origin(i)} {rows.texts[i]!r}{route}. {maybe}"
        for s, _kind in cfg.succ[b]:
            r = cfg.blocks[s][0]
            if r not in came and liv.live_in[r] & bit:
                came[r] = first
                todo.append(r)
    return "regflow holds it live after the loop but its graph names no reading row. "


_CALL_ROOTS = ("CALL", "CALLU", "CALLA")
_RET_ROOTS = ("RET", "RETU", "LONGJMP")


class _CallSteps:
    """Which CALLs a backward reaching-definition walk may step over, and why not.

    regflow's CFG gives a CALL one edge, to the row after it, and every RET an edge to the row after every
    CALL, so read as it is, the value after a CALL may come out of any callee, and _reaching_defs used to stop
    at every CALL. A CALL is stepped over on its own terms instead: a unit holds after a followed CALL the
    value it held before it when the callee surely writes it nowhere, under a guard or not. That needs the
    callee's RETs to return to the row after the CALL when this CALL entered it (sass-isa's return-address
    proof). A RET of a callee whose CALLs are all proven returns to those CALLs' next rows only, so its edge to
    any other row is not followed. Anything else stops the walk with a reason: a CALL the matcher does not
    follow, a failed proof, or a callee that writes the unit or holds a row regflow cannot read.

    The walks meet no other way into a callee: function_shape_blockers refuses a CALL the matcher does not
    follow, a RET of no followed callee and a branch into a callee, and a callee the code above falls into
    leaves its RET unproven, so regflow_edge.region_facts refuses the function as cfg_unresolved. One instance
    serves every marker loop of a function (``on`` takes the first loop's facts, whose program and CFG the
    others share), and ``proofs`` is the matcher's cache of return-address proofs, so each CALL is proven
    once."""

    def __init__(self, rows: FunctionRows, sites: Optional[List[Any]] = None,
                 proofs: Optional[Dict[int, Tuple[bool, Any]]] = None, arch: Optional[str] = None):
        from .calls import _followed_bodies, call_sites
        self.rows, self.facts, self.arch = rows, None, arch
        sites = call_sites(rows) if sites is None else sites
        self.sites = {s.row: s for s in sites if not s.syscall}
        self.syscalls = {s.row for s in sites if s.syscall}
        self.ret_owner: Dict[int, List[int]] = {}
        for s in self.sites.values():
            if s.why is None:
                for r in s.rets:
                    self.ret_owner.setdefault(r, []).append(s.row)
        self.bodies = _followed_bodies(sites)
        # a followed callee's entry row -> its CALL rows; a callee is entered by its CALLs alone
        self.calls_into: Dict[int, List[int]] = {}
        for s in self.sites.values():
            if s.why is None:
                self.calls_into.setdefault(s.entry, []).append(s.row)
        self._proofs = {} if proofs is None else proofs

    def on(self, facts: Any) -> "_CallSteps":
        if self.facts is None:
            self.facts = facts
        return self

    def _row(self, i: int) -> str:
        return f"{self.rows.origin(i)} {self.rows.texts[i]!r}"

    def callee_holding(self, row: int) -> Optional[Any]:
        """The followed call site whose callee holds ``row`` (a block of a __noinline__ function), else None.
        Every CALL of that callee shares its body, so any one of them names it; a row the bodies of two
        callees hold (one falling into the other's entry) names none, and calls.call_region_blockers
        refuses a marker loop there first."""
        held = [s for s in self.sites.values() if s.why is None and row in s.body]
        return held[0] if held and len({s.entry for s in held}) == 1 else None

    def unproven(self, c: int) -> Optional[str]:
        """None when sass-isa's return-address proof ties CALL ``c``'s return to the row after it, else why
        not. One proof run answers every followed CALL not proven yet."""
        if c not in self._proofs:
            from .matcher import _call_proof_blockers
            from . import regflow_edge as _redge
            _call_proof_blockers(self.rows, list(self.sites.values()), _redge, self.arch or self.facts.arch,
                                 proofs=self._proofs)
        ok, why = self._proofs.get(c, (False, "no proof was run"))
        return None if ok else (f"sass-isa's return-address proof does not tie its callee's return to "
                                f"the row after it ({why})")

    def unfollowable(self, c: int) -> Optional[str]:
        """None when the callee of the non-system CALL at row ``c`` returns to the row after it when that CALL
        entered it; else why not."""
        s = self.sites.get(c)
        if s is None:
            return "the matcher reads no call site there"
        return s.why if s.why is not None else self.unproven(c)

    def why_not(self, c: int, bit: int, unit: str) -> Optional[Tuple[str, str]]:
        """None when a value of ``unit`` (bits ``bit``) surely crosses the CALL at row ``c`` unchanged, else (the
        routes that remove the cause, why not): "either" moving the CALL below the block or inlining its callee
        when the callee writes ``unit`` and has a read and write rule for every row, "move" for a system call,
        else "inline", since a CALL below the block needs the same proof and callee summary."""
        if c in self.syscalls:
            return "move", f"it is a system call, and the routine's ABI does not keep {unit}"
        why = self.unfollowable(c)
        if why is not None:
            return "inline", why
        insts = self.facts.program.insts
        either = None
        for k in sorted(self.sites[c].body):
            if insts[k].poison:
                return "inline", f"its callee's row {self._row(k)} has no read and write rule, so what it writes is " \
                                 "unknown"
            if either is None and insts[k].writes & bit:
                either = "either", f"its callee writes {unit} at {self._row(k)}"
        return either

    def ret_elsewhere(self, r: int, cont: int) -> Optional[Tuple[int, str]]:
        """None when the RET at row ``r``, which _reaching_defs meets at row ``cont`` other than from the CALL
        just above ``cont``, returns only to its CALLs' next rows; else (the CALL whose proof fails, why the RET
        may return to ``cont``)."""
        for d in self.ret_owner[r]:
            why = self.unproven(d)
            if why is not None:
                return d, (f"the RET at {self._row(r)} may return to {self.rows.origin(cont)}: for the CALL at "
                           f"{self._row(d)}, {why}")
        return None


#: region row kinds that are the block's scaffold, which no binder names (_classify_scaffold)
_SCAFFOLD_KINDS = ("umov", "clock", "lane", "nop", "fence", "fence_guard", "barrier", "bra")
#: region row kinds the patch writes again in front of the block's body, so what they write is not lost: the
#: input loads (_input_loads) and the stack-frame row (_frame_rows)
_REPLAYED_KINDS = ("input_load", "frame")
#: the region rows whose reads end with the patch, which the entry-branch walk and read_only_by_the_loop step
#: over. Two of them can survive, and neither adds a read: an unguarded YIELD kept as the landing row
#: reads nothing, and a constant UMOV that _constant_again writes again in front of the body reads only an
#: immediate or URZ (skipping its write only keeps a unit live longer). An input load is replayed with its
#: reads, and a copy or lane row counts as kept too: its reads can only refuse more. A write of a copy or a
#: lane ISETP or PLOP3 row can hide only a read by a later region row the walk does not step over: another
#: copy or lane row, which goes with the patch, or an input load, which reads no predicate or UR the loop
#: writes (_input_loads). Every row past the region is walked from its exits.
_DELETED_KINDS = ("marker", "clock", "umov", "nop", "fence", "fence_guard", "barrier", "bra", "yield")


def _constant_write(text: str, unit: str) -> Optional[int]:
    """The value of an unguarded ``UMOV unit, URZ`` or ``UMOV unit, <immediate>``, else None. These are the
    only constant moves _classify_scaffold admits in a marker loop (kind "umov") that the patch writes again; a
    lane zero there (kind "lane", `MOV R9, RZ`) is none, so one read after the loop refuses."""
    guard, op, ops = _split_row(text)
    if guard is not None or op != "UMOV" or len(ops) != 2 or ops[0] != unit:
        return None
    v = 0 if ops[1] == "URZ" else _parse_imm(ops[1])
    return v if isinstance(v, int) else None


def _constant_again(rows: FunctionRows, facts: Any, lo: int, hi: int, inside: List[int],
                    unit: str) -> Tuple[bool, int]:
    """(True, the row to write again) when the marker loop ``[lo, hi]`` leaves one constant in ``unit``
   : every write of ``unit`` in the loop is an unguarded constant move of the same value, and the loop
    is one block of regflow's CFG, so each pass runs every write. Else (False, the row that blocks it: the
    first that is no constant UMOV or sets another constant than the first)."""
    values = [_constant_write(rows.texts[r], unit) for r in inside]
    row = next((r for r, v in zip(inside, values) if v is None or v != values[0]), None)
    if row is None and facts.liveness.cfg.block_of[lo] == facts.liveness.cfg.block_of[hi]:
        return True, inside[-1]
    return False, inside[0] if row is None else row


def _context_live_after(rows: FunctionRows, lo: int, hi: int, facts: Any, unit: str,
                        steps: _CallSteps, *, skip: FrozenSet[int] = frozenset()) -> Tuple[str, Optional[int], str]:
    """Is ``unit`` read after the marker loop ``[lo, hi]`` on a path that enters each CALL's callee and comes
    back to that CALL's own next row? regflow's liveness joins every RET to every CALL's next row, so a
    value live after one call site of a callee is live at the callee's entry, and so before every other call
    site of it too, where nothing may read it. The walk starts where the live-after check looks (the row after
    the loop, and the loop's last block's other successors) and follows a path until a sure write of ``unit``
    ends it: an unguarded, @PT or @UPT row whose text names every unit regflow kills, or a form -plr proves
    whole, by sweep.full_write_kill's rule, which the block effect and the lane-glue sweep share. regflow's
    liveness, which decides whether the walk is asked, gives a masked MOV or UMOV, a UTCATOMSWS, a masked
    four-operand LDCU.256 and a five-operand LDG.256 no kill either.
    -> ("dead", None, "") when no path reads ``unit``; ("read", row, words) for the
    first read it finds; ("unknown", row, words) when it meets a row it cannot follow: a poisoned row, a CALL
    the matcher does not follow or whose return is unproven, a CALL inside a callee, or a path that leaves a
    callee other than by its RET (a RET met outside any callee it entered cannot happen, _CallSteps says why,
    and is refused rather than followed). Rows the patch deletes count as they are, which can only add
    reads. ``skip`` names region rows the walk steps over as if they neither read nor wrote, for a loop the
    kernel's own branch enters again: the rows the patch deletes without replaying them. The block in
    their place reads only its binders and its scratch, so a unit no binder holds is read again only by the
    rows ``skip`` leaves."""
    from . import regflow_edge as _redge
    from .sweep import full_write_kill
    bit = _redge.bits_of_names([unit], "live after")
    insts, liv = facts.program.insts, facts.liveness
    cfg = liv.cfg
    sys_rows = getattr(liv, "syscalls", frozenset()) or frozenset()
    sys_gen = getattr(liv, "_sys_gen", None) or {}

    def unknown(i: int, words: str) -> Tuple[str, Optional[int], str]:
        return ("unknown", i, f"A walk that follows each CALL to its own return stops at {steps._row(i)}: "
                              f"{words}. ")

    b_hi, b_lo = cfg.block_of[hi], cfg.block_of[lo]
    starts = [hi + 1] if hi + 1 < len(insts) else []
    starts += [cfg.blocks[s][0] for s, _k in cfg.succ[b_hi] if s != b_lo]
    # a loop inside a followed callee (a __noinline__ function's block) runs once for each of its CALLs, and
    # its RETs go back to that CALL's next row: one walk per CALL
    home = steps.callee_holding(lo)
    entered: List[Optional[int]] = list(steps.calls_into[home.entry]) if home is not None else [None]
    todo: List[Tuple[int, Optional[int]]] = [(r, c) for r in starts for c in entered]
    seen: Set[Tuple[int, Optional[int]]] = set()
    while todo:
        r, ctx = todo.pop()
        if (r, ctx) in seen:
            continue
        seen.add((r, ctx))
        body = steps.sites[ctx].body if ctx is not None else None
        b = cfg.block_of[r]
        nxt: Optional[List[Tuple[int, Optional[int]]]] = None
        for i in range(r, cfg.blocks[b][1]):
            if i in skip:
                continue
            ins = insts[i]
            if body is not None and i not in body:
                return unknown(i, f"the walk leaves the callee of the CALL at {steps._row(ctx)} other than by its RET")
            if ins.poison or (skip and ins.unknown):
                return unknown(i, "the row has no read and write rule")
            if ins.reads & bit or sys_gen.get(i, 0) & bit:
                via = f" in the callee of the CALL at {steps._row(ctx)}" if ctx is not None else ""
                return "read", i, f"The read that keeps it live is {steps._row(i)}{via}. "
            if full_write_kill(ins) & bit:
                nxt = []
                break
            if ins.root in _CALL_ROOTS and i not in sys_rows:
                why = "a callee calls again" if body is not None else steps.unfollowable(i)
                if why is not None:
                    return unknown(i, why)
                nxt = [(steps.sites[i].entry, i)]
                break
            if ins.root in _RET_ROOTS:
                if ctx is None:
                    return unknown(i, "the walk meets a RET that no CALL it entered reaches")
                # its own CALL's next row, and the row after a guarded RET
                nxt = [(ctx + 1, None)] + [(cfg.blocks[t][0], ctx) for t, _k in cfg.succ[b]
                                           if cfg.blocks[t][0] in body]
                break
        if nxt is None:
            nxt = [(cfg.blocks[t][0], ctx) for t, _k in cfg.succ[b]]
        todo.extend(nxt)
    return "dead", None, ""


def _reaching_defs(facts: Any, row: int, unit: str, steps: Optional[_CallSteps] = None,
                   why: Optional[List[Dict[str, Any]]] = None) -> Optional[List[int]]:
    """The rows whose write of ``unit`` may reach ``row`` over regflow's CFG, or None when a path from an
    entry reaches ``row`` with ``unit`` unwritten, or crosses a row whose writes the walk cannot see (a poisoned
    row, a RET, or a CALL that ``steps`` cannot step over; with no ``steps``, any CALL). A followed system call
    (a printf's vprintf) keeps the units its ABI keeps on the function's arch (regflow.syscall.kept_mask), so
    the walk crosses it for those. When the walk stops at a row, ``why`` gets ``{"row", "why", "call", "how"}``
    (first stop only; _guarded_marker reads the last two); a path from an entry adds nothing, since the
    definitions are then simply not the lane glue's.

    A ``row`` inside a followed callee (a block of a __noinline__ function, INLINE_SASS_CALLS.md §7) is walked
    in that callee's rows, and from its entry on above each of its CALLs, every CALL's definitions joined:
    regflow's CFG has no edge into a callee, which its CALLs alone enter. Any other edge out of the callee
    stops the walk."""
    from . import regflow_edge as _redge
    bit = _redge.bits_of_names([unit], "lane guard")
    insts, cfg = facts.program.insts, facts.liveness.cfg
    sys_rows = getattr(facts.liveness, "syscalls", frozenset())
    kept = sys_rows and bit & ~_redge.stall_mods()["syscall"].kept_mask(facts.program.arch) == 0

    def stop(r: int, words: str, call: Optional[int] = None, how: str = "inline") -> None:
        if why is not None and not why:
            why.append({"row": r, "why": words, "call": call, "how": how})
        return None

    def at(i: int) -> str:
        return steps._row(i) if steps is not None else f"row {i}"

    defs: Set[int] = set()
    seen: Set[int] = set()
    # each item: (block, the row to walk up from, the call site whose callee holds the block, or None)
    todo: List[Tuple[int, int, Optional[Any]]] = [
        (cfg.block_of[row], row - 1, steps.callee_holding(row) if steps is not None else None)]
    while todo:
        b, i, home = todo.pop()
        start = cfg.blocks[b][0]
        killed = False
        while i >= start:
            ins = insts[i]
            if kept and i in sys_rows:
                i -= 1
                continue
            if ins.poison:
                return stop(i, f"the walk meets {at(i)}, which has no read and write rule, so what it writes "
                               "is unknown")
            if ins.root in _CALL_OVERLAY:
                w = steps.why_not(i, bit, unit) if steps is not None and i in steps.syscalls else None
                return stop(i, f"the walk meets the {ins.root} at {at(i)}"
                               + (f", and {w[1]}" if w else ", which it cannot cross there"),
                            i if w else None, w[0] if w else "inline")
            if ins.writes & bit:
                defs.add(i)
                if ins.kill & bit:
                    killed = True
                    break
            i -= 1
        if killed:
            continue
        preds = cfg.pred.get(b) or []
        if home is not None:
            if not preds and start != home.entry:
                return stop(start, f"the walk meets {at(start)} in the callee of the CALL at {at(home.row)}, which "
                                   "no row of regflow's CFG leads to")
            if start == home.entry:
                for c in steps.calls_into[home.entry]:
                    cb = cfg.block_of[c]
                    if cb not in seen:
                        seen.add(cb)
                        todo.append((cb, c - 1, None))
            for pb, _kind in preds:
                last = cfg.blocks[pb][1] - 1
                if cfg.blocks[pb][0] not in home.body:
                    return stop(last, f"the walk leaves the callee of the CALL at {at(home.row)} for {at(last)} "
                                      "other than through a CALL")
                ret = insts[last].root in _RET_ROOTS
                if ret and last + 1 != start:
                    continue                 # a RET's edge to a return point, which is the caller's
                if pb not in seen:           # (a guarded RET that falls through writes nothing)
                    seen.add(pb)
                    todo.append((pb, last - 1 if ret else last, home))
            continue
        if not preds:
            return None
        call = None
        if steps is not None and start > 0 and insts[start - 1].root in _CALL_ROOTS \
                and not (start - 1 in sys_rows):
            call = start - 1
            w = steps.why_not(call, bit, unit)
            if w is not None:
                return stop(call, f"the walk crosses the CALL at {at(call)}, and {w[1]}", call, w[0])
        for pb, _kind in preds:
            last = cfg.blocks[pb][1] - 1
            if steps is not None and insts[last].root in _RET_ROOTS:
                if call is not None and call in steps.ret_owner.get(last, ()):
                    continue                 # the callee, stepped over at its CALL
                w = steps.ret_elsewhere(last, start)
                if w is not None:
                    return stop(last, w[1], w[0])
                continue                     # it returns to its own CALLs' next rows
            if call is not None and pb == cfg.block_of[call]:
                if pb not in seen:
                    seen.add(pb)
                    todo.append((pb, call - 1, None))
                continue
            if steps is not None and last in steps.bodies:
                return stop(last, f"the walk enters a callee at {at(last)} without its CALL")
            if pb not in seen:
                seen.add(pb)
                todo.append((pb, cfg.blocks[pb][1] - 1, None))
    return sorted(defs)


def _lane_value(facts: Any, rows: FunctionRows, row: int, unit: str, want: str,
                visiting: Set[Tuple[int, str]], steps: Optional[_CallSteps] = None,
                why: Optional[List[Dict[str, Any]]] = None) -> bool:
    """Every value of ``unit`` that reaches ``row`` comes from the lane glue: ``want`` "mask" is the lane mask
    (one bit set in every lane), "pred" its nonzero test (true in every lane). A pair already being proven
    counts as proven: a copy cycle adds no value that a write outside it does not, and _reaching_defs refuses
    a path on which the unit is never written. ``steps`` lets the walk cross a followed CALL whose callee
    leaves the unit alone; ``why`` gets the row the walk could not cross, if one stopped it."""
    if (row, unit) in visiting:
        return True
    visiting = visiting | {(row, unit)}
    defs = _reaching_defs(facts, row, unit, steps, why)
    if not defs:
        return False
    for d in defs:
        shape = _lane_shape(rows.texts[d])
        if shape is None or unit not in shape[1]:
            return False
        kind, dests, srcs = shape
        src = srcs[dests.index(unit)]
        if want == "mask":
            ok = kind == "mask" or (kind == "copy" and _lane_value(facts, rows, d, src, "mask", visiting,
                                                                   steps, why))
        else:
            ok = (kind == "pred" and _lane_value(facts, rows, d, src, "mask", visiting, steps, why)) \
                or (kind == "pcopy" and _lane_value(facts, rows, d, src, "pred", visiting, steps, why))
        if not ok:
            return False
    return True


def _glue_reads(rows: FunctionRows, manifest: Manifest, loops: Dict[Tuple[int, int], List[_MarkerRow]]
                ) -> Dict[int, Set[str]]:
    """Every marker-loop row of a lane_guard block that reads a unit only as lane glue -> those units:
    each guarded load's predicate, and what the lane rows test or copy. The patch deletes every such row, so
    regflow's liveness may ignore the reads (``region_facts(glue_reads=...)``), and a predicate ptxas holds
    for the guards across a block stays free to it. The shapes only; _lane_guards proves them or refuses."""
    out: Dict[int, Set[str]] = {}
    for (lo, hi), marks in loops.items():
        if not all(manifest.block(b).lane_guard for b in {mk.block_id for mk in marks}):
            continue
        loads = {mk.row: (mk.guard, set(_units(mk.data, mk.width))) for mk in marks
                 if mk.kind == "load" and mk.guard is not None and _P_RE.match(mk.guard)}
        for r, (guard, _us) in loads.items():
            out[r] = {guard}
        mrows = {mk.row for mk in marks}
        for i in range(lo, hi + 1):
            shape = None if i in mrows else _lane_shape(rows.texts[i])
            if shape is None or shape[0] == "mask":
                continue
            kind, dests, srcs = shape
            if kind == "copy" and not any(r > i and set(dests) <= us for r, (_g, us) in loads.items()):
                continue         # not an out's lane init, so maybe a binder's copy chain
            out[i] = set(srcs)
    return out


def _lane_guards(rows: FunctionRows, blk: Block, lo: int, hi: int, marks: List[_MarkerRow],
                 kinds: Dict[int, str], facts: Any, warnings: List[str],
                 consts: Optional[List[Dict[int, Any]]] = None, *, steps: "_CallSteps") -> None:
    """Each load marker is guarded by the lane predicate, so ptxas could not treat an out or inout as
    warp-uniform or constant, and the guard is true in every lane, so the patch may run the block unguarded.
    Each lane row in the region is the glue's: a guard (re)computed from the lane mask, or an out's register
    set to 0 (or, by REWRITER_VERSION 2's glue, to the mask) before its guarded load overwrites it. Without
    regflow only the guards' presence is checked. A legacy manifest (``lane_guard`` False) does not require the
    guards but still proves any."""
    loads = [mk for mk in marks if mk.kind == "load"]
    for mk in loads:
        if mk.guard is None and blk.lane_guard:
            raise InlineSassError(
                "lane_guard",
                f"function {rows.name}: load marker {rows.origin(mk.row)} {rows.texts[mk.row]!r} carries no lane "
                "guard, so ptxas may have treated its value as warp-uniform and folded the shuffles, votes or "
                "branches that read it. The fix: rebuild with this tree's rewriter; if it persists, "
                "report the kernel shape",
                detail={"function": rows.name, "row": mk.row})
    loads = [mk for mk in loads if mk.guard is not None]
    if facts is None:
        if loads:
            warnings.append(f"function {rows.name}: regflow checks disabled (regflow=False); the lane guards "
                            f"of the marker loop {rows.origin(lo)}..{rows.origin(hi)} were NOT proven")
        return
    steps.on(facts)
    for mk in loads:
        why: List[Dict[str, Any]] = []
        if not _lane_value(facts, rows, mk.row, mk.guard, "pred", set(), steps, why):
            raise _guarded_marker(rows, mk, why[0] if why else None)
    guarded = {mk.row: set(_units(mk.data, mk.width)) for mk in loads}
    from . import regflow_edge as _redge
    insts = facts.program.insts
    for i in range(lo, hi + 1):
        if kinds.get(i) != "lane":
            continue
        zero = _lane_zero(rows.texts[i], consts[i] if consts is not None else None)
        kind, dests, srcs = ("zero", zero, ()) if zero is not None else _lane_shape(rows.texts[i])
        if kind == "zero":
            # an out's start value: the first row after it that names each unit is a guarded load writing it
            ok = True
            for u in dests:
                bit = _redge.bits_of_names([u], "lane zero")
                first = next((j for j in range(i + 1, hi + 1) if (insts[j].reads | insts[j].writes) & bit), None)
                ok = ok and first in guarded and u in guarded[first]
        elif kind == "copy":
            # every unit set to the mask before one guarded load overwrites it, unread in between
            later = [r for r, us in guarded.items() if r > i and set(dests) <= us]
            bits = _redge.bits_of_names(list(dests), "lane init")
            ok = bool(later) and all(_lane_value(facts, rows, i, u, "mask", set(), steps) for u in srcs) \
                and not any(insts[j].reads & bits for j in range(i + 1, min(later)))
        elif kind == "pred":
            ok = _lane_value(facts, rows, i, srcs[0], "mask", set(), steps)
        elif kind == "pcopy":
            ok = _lane_value(facts, rows, i, srcs[0], "pred", set(), steps)
        else:
            ok = True
        if not ok:
            raise InlineSassError(
                "foreign_row_in_region",
                f"function {rows.name}: row {rows.origin(i)} {rows.texts[i]!r} inside the marker loop "
                f"{rows.origin(lo)}..{rows.origin(hi)} has the shape of the lane glue but is not "
                "proven to be it: a guard computed from the lane mask, or an out's register set to its start "
                "value before its guarded load. ptxas moved real work into the loop. The fix: bind that value with a "
                "binder so it stays outside, or rebuild",
                detail={"function": rows.name, "row": i, "text": rows.texts[i], "region": [lo, hi]})
