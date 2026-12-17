"""The dead-producer sweep of a patch (contract D20) and the rows it must keep."""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple


_SWEEP_SRC_OK = ("RZ", "URZ")


def _sweep_dead_producers(rows_fn, facts, deleted: Set[int],
                          warnings: List[str], who: str,
                          bound_units: Set[str] = frozenset(),
                          keep: Set[int] = frozenset()):
    """Dead marker-only producers (contract D20, exp6 FINDINGS §4) -> [(row, root)] ascending.

    An effect-free MOV/UMOV/IMAD.MOV outside the deleted regions dies with the patch when every reachable
    consumer is a deleted row (ptxas's interleaved shared-address bases). Every condition must be proven,
    to a fixpoint so copy chains fold. ``bound_units`` are never candidates: the inserted rows read binder
    registers directly and this walk cannot see them. ``keep`` rows (new branch targets, D21) stay."""
    from .calls import call_sites
    from .matcher import _parse_imm, _root, _split_row
    from . import regflow_edge as _redge
    if facts is None:
        warnings.append(f"{who}: dead-producer sweep skipped (regflow off)")
        return []
    from . import regflow_edge as _re2
    insts = facts.program.insts
    texts = rows_fn.texts
    n = len(texts)
    label_rows = set(rows_fn.labels.values()) | set(keep)
    bound_mask = 0
    for u in bound_units:
        if u not in ("RZ", "URZ"):
            bound_mask |= _re2.bits_of_names([u], "sweep bound_units")
    live = set(deleted)
    swept: List[Tuple[int, str]] = []
    # a followed CALL reads only what its callee's rows read
    calls = {s.row: s.body for s in call_sites(rows_fn)
             if s.why is None and s.body}

    def _src_ok(tok: str) -> bool:
        return tok in _SWEEP_SRC_OK or _parse_imm(tok) is not None

    def _whitelisted(r: int) -> Optional[str]:
        guard, op, ops = _split_row(texts[r])
        if guard is not None:
            return None
        root = _root(op)
        if root in ("UMOV", "MOV"):
            if len(ops) == 2 and all(_src_ok(t) for t in ops[1:]):
                return root
            return None
        if op.startswith("IMAD.MOV.U32") and len(ops) == 4                 and all(_src_ok(t) for t in ops[1:]):
            return "IMAD"
        return None

    changed = True
    while changed:
        changed = False
        reads_mask = 0
        for d in live:
            reads_mask |= insts[d].reads
        for r in range(n):
            if r in live or r in label_rows:
                continue
            inst = insts[r]
            if inst.writes & bound_mask:
                continue          # feeds a binder register the patch reads
            if inst.opaque or inst.poison or inst.unknown or not inst.kills:
                continue
            if not inst.writes or (inst.writes & inst.kill) != inst.writes:
                continue
            if not (inst.writes & reads_mask):
                continue
            root = _whitelisted(r)
            if root is None:
                continue
            units = _redge.defs_at(facts, r)
            if not units:
                continue
            outside, saw_deleted = _redge.outside_reader(facts, r, units, live, calls=calls)
            if outside is not None or not saw_deleted:
                continue
            if _redge.uniform_sibling_reader(facts, r, units, live,
                                             calls=calls) is not None:
                continue          # a diverged warp's other side reads it
            live.add(r)
            swept.append((r, root))
            changed = True
    return sorted(swept)


def _sweep_deleted(instances: Iterable[Any]) -> Set[int]:
    """The rows whose reads die with the patch, for _sweep_dead_producers: every region row but those the patch
    writes again in front of the block's body (region._REPLAYED_KINDS: a sunk input load, the frame row). A
    replayed row still reads its sources, so a hoisted `UMOV URn, imm` that only a replayed `IMAD.U32 Rd, RZ,
    RZ, URn` reads must stay, or the replay reads a stale URn."""
    from .region import _REPLAYED_KINDS
    rows: Set[int] = set()
    for inst in instances:
        lo, hi = inst.region
        kinds = getattr(inst, "row_kinds", None) or {}
        rows.update(r for r in range(lo, hi + 1) if kinds.get(r) not in _REPLAYED_KINDS)
    return rows


#: a CALL regflow's CFG does not enter reads every unit unless calls.call_sites follows it (as regflow_edge)
_CALL_ROOTS = ("CALL", "CALLU", "CALLA")
#: rows whose callee or return may read any unit: a block holding one reads everything
_BLOCK_CALL_ROOTS = ("CALL", "CALLU", "CALLA", "RET", "RETU", "LONGJMP", "BRX", "JMX")
_P2R_SAVE_RE = re.compile(r"^P2R (R\d+), PR, RZ, (0x[0-9a-fA-F]+|\d+)$")


#: (opcode, operand count) of forms nvdisasm -plr shows writing every unit regflow kills, more than their text
#: names, on every arch that assembles them: LDCU.64 and LDCU.128 on sm_100a to sm_120a, LDCU.256 with no mask on
#: sm_120a, ULDC.64 on sm_80 to sm_90a, and the 64-bit CS2R and the other R pairs and quads on sm_80 to sm_120a
#: (fix5/plr).
#: ptxas's pointer load LDC.64 often next writes a lane mask's register, which dies at its test (the
#: `shared` test kernel).
_WHOLE_BY_PLR = frozenset({("LDCU.64", 2), ("LDCU.256", 3), ("CS2R", 2), ("LDC.64", 2), ("IMAD.WIDE", 4),
                           ("IMAD.WIDE.U32", 4), ("DMUL", 3), ("DADD", 3), ("LDS.128", 2), ("LDCU.128", 2),
                           ("ULDC.64", 2)})


def full_write_kill(ri: Any) -> int:
    """The units regflow's row ``ri`` surely replaces whole, where _context_live_after's walk, _block_effect's
    head and _lane_glue_dead end a unit's life: regflow's kill of an unguarded, @PT or @UPT row whose text names
    every unit of it, or of a _WHOLE_BY_PLR form, since regflow's write sets over-claim for the scheduler (a
    masked .256 load's quads). The guard is _split_row's, which reads one after white space, as regflow's
    has since the reported case. A MOV or UMOV with a third operand (`MOV R0, RZ, 0x0` leaves R0) and a UTCATOMSWS kill
    nothing, and neither do the masked four-operand LDCU.256 and five-operand LDG.256, as in regflow's own
    kill since the reported case, nor does a load with a predicate operand after its address other than PT or UPT, which
    may skip its write."""
    from .matcher import _split_row
    from . import regflow_edge as _redge
    guard, op, ops = _split_row(ri.text)
    if guard not in (None, "PT", "UPT"):
        return 0
    named = set(re.findall(r"\b(?:UR|UP|R|P)\d+\b", " ".join(ops)))
    whole = (op, len(ops)) in _WHOLE_BY_PLR or set(_redge.stall_mods()["program"].names_of(ri.kill)) <= named
    partial = (ri.root in ("MOV", "UMOV") and len(ops) != 2) or ri.root == "UTCATOMSWS"
    return ri.kill if whole and not partial else 0


def _block_effect(inst: Any, bind: Any, arch: str
                  ) -> Tuple[Optional[FrozenSet[str]], FrozenSet[str], FrozenSet[str]]:
    """What one replaced region does to the units outside it -> (reads, kills, opcodes). ``reads``: every unit
    the patched block may read, None for any (a raw word, a call, or a row regflow cannot model exactly:
    unknown, poison, or opaque without exact sets). Each row's units come from regflow's model on ``arch``,
    the one liveness uses: sass_rw's classify leaves out the predicates a byte-selected bank move reads
    (P2R.B1/.B2/.B3, docs/INLINE_SASS.md §9), so a block's P2R.B1 would not read the lane test it saves.
    ``kills``: the units whose value from before the block dies there. They are the units bound only to out
    binders, which the binder proves the block writes, unpredicated, on every path before any read
    (bind_checks: missing_out_write, read_before_write), and the units the block's head writes before any row
    reads them, by a row whose write full_write_kill counts. The head runs from the block's entry to its
    first row that may transfer control or that the effect cannot model, so every path runs all of it in order
    (contract D27). A guarded EXIT does not end it: a lane that takes the EXIT ends there and reads only the
    guard, so a unit the rest of the head kills is dead on that lane's path too. Past the head, every unit a
    row touches counts as a read, so a scratch register the block writes first is over-counted, never missed.
    ``opcodes``: each row's root and opcode, the keys of the scheduler's issue floors."""
    from .matcher import _root, _split_row
    from . import regflow_edge as _redge
    ins: Set[str] = set()
    outs: Set[str] = set()
    for bv in inst.binders.values():
        if bv.role == "out":
            outs.update(bv.regs)
        else:
            ins.update(bv.regs)
            ins.update(bv.entry_regs or ())
    rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
    report = (getattr(bind, "report", None) if hasattr(bind, "rows") else bind.get("report")) or {}
    # each raw word's footprint by its source line, and the block's clobber list (bind_raw._raw_footprint); the
    # words on one line share the union of their footprints, so a later word never hides an earlier one's reads
    raw_foot: Dict[Any, Set[str]] = {}
    for w in report.get("raw_words") or ():
        raw_foot.setdefault(w.get("line"), set()).update(w.get("footprint") or ())
    clobber = sorted(set(report.get("raw_clobber") or ()))
    foot_bits: Dict[Any, int] = {}
    clob_bits: Optional[int] = None
    prog = _redge.stall_mods()["program"]
    opcodes: Set[str] = set()
    known = True
    # bitsets over regflow's units: what the block may read, and what its head kills before any read
    touched = 0
    first = 0
    head = True
    with _redge.TIER_LOCK:
        _redge.load_rw_tiers(arch)
        for row in rows:
            text = str(row.text if hasattr(row, "text") else row["text"])
            word = getattr(row, "word", None) if hasattr(row, "text") else row.get("word")
            guard, op, ops = _split_row(text)
            opcodes.update((op, _root(op)))
            if _root(op) in _BLOCK_CALL_ROOTS:
                known = head = False
                continue
            if word is not None and not head:
                known = False           # past the head a raw word changes nothing below, so it is not parsed
                continue
            try:
                ri = prog.Program([text], [0], arch=arch).insts[0]
            except Exception:
                known = head = False    # a row regflow cannot parse reads everything
                continue
            modeled = not (ri.unknown or ri.poison or (ri.opaque and not ri.exact))
            if word is not None:
                # A raw word ships opaque (docs/INLINE_SASS_RAW.md), so the block's reads are unknown. Its decode
                # transfers no control but by a raw EXIT, which ends the head here, and it touches only its
                # footprint, which the binder trusts too when it keeps the block's scratch away from it. It
                # never kills.
                known = False
                line = getattr(row, "source_line", None) if hasattr(row, "text") else row.get("source_line")
                head = head and modeled and line in raw_foot and ri.root in prog.CERTIFIED_NONCONTROL
                if head:
                    # each line's footprint once, however many words share it, and the clobber list once a block
                    if clob_bits is None:
                        clob_bits = _redge.bits_of_names(clobber, "raw footprint")
                    if line not in foot_bits:
                        foot_bits[line] = _redge.bits_of_names(sorted(raw_foot[line]), "raw footprint")
                    touched |= (foot_bits[line] | clob_bits | ri.reads | ri.writes) & ~first
                continue
            if not modeled:
                known = head = False
                continue
            # bind's own BSSY before a block that may split the warp arms a barrier and sends no lane
            # anywhere, so the head goes on past it (D21 keeps BSSY out of the person's rows)
            head = head and (ri.root in prog.CERTIFIED_NONCONTROL or ri.root == "EXIT" and guard is not None
                             or ri.root == "BSSY")
            if head:
                # the row reads before it writes; a write that may not happen (a guard) or may leave part of its
                # destination counts as a read
                kill = full_write_kill(ri)
                touched |= (ri.reads | (ri.writes & ~kill)) & ~first
                first |= kill & ~touched
            else:
                touched |= (ri.reads | ri.writes) & ~first
    reads = set(ins) | set(prog.names_of(touched))
    kills = (outs - ins) | (set(prog.names_of(first)) - ins)
    return (frozenset(reads) if known else None), frozenset(kills), frozenset(opcodes)


def _lane_glue_shape(rows_fn, facts, r: int) -> Optional[str]:
    """The root of row ``r`` when it is proven lane glue: the S2R of the lane mask, its test, a copy
    of either (region._lane_value proves where the value comes from), or a P2R that saves only lane tests.
    Only an unguarded row: a guard's own read would need a proof of its own."""
    from .matcher import _root, _split_row
    from .region import _lane_shape, _lane_value
    text = rows_fn.texts[r]
    guard, op, _ops = _split_row(text)
    if guard is not None:
        return None
    m = _P2R_SAVE_RE.match(text.strip().rstrip(";").strip())
    if m:
        bits = int(m.group(2), 0) & 0x7f
        preds = [f"P{i}" for i in range(7) if bits >> i & 1]
        if preds and all(_lane_value(facts, rows_fn, r, p, "pred", set()) for p in preds):
            return "P2R"
        return None
    shape = _lane_shape(text)
    if shape is None:
        return None
    kind, _dests, srcs = shape
    if kind == "mask":
        ok = True
    elif kind == "pred":
        ok = _lane_value(facts, rows_fn, r, srcs[0], "mask", set())
    elif kind == "pcopy":
        ok = _lane_value(facts, rows_fn, r, srcs[0], "pred", set())
    else:
        ok = all(_lane_value(facts, rows_fn, r, u, "mask", set()) for u in srcs)
    return _root(op) if ok else None


def _lane_glue_dead(rows_fn, facts, effects: Dict[Tuple[int, int], Tuple[Optional[FrozenSet[str]],
                                                                         FrozenSet[str], FrozenSet[str]]],
                    keep: Set[int], skip: Set[int] = frozenset()) -> List[Tuple[int, str]]:
    """Return the lane glue whose complete definitions have no surviving reader.

    A replaced block reads its declared effect; an unknown row or unfollowed call reads everything.
    Chosen rows and D20 deletes read nothing. Kept rows remain ordinary readers on every proof pass.
    """
    if facts is None:
        return []
    from .calls import call_sites
    from . import regflow_edge as _redge
    insts = facts.program.insts
    cfg = facts.liveness.cfg
    n = facts.program.n
    region_of: Dict[int, Tuple[int, int]] = {}
    for lo, hi in effects:
        for i in range(lo, hi + 1):
            region_of[i] = (lo, hi)
    label_rows = set(rows_fn.labels.values()) | set(keep) | set(skip)
    calls = {s.row: s.body for s in call_sites(rows_fn) if s.why is None and s.body}
    cands: Dict[int, Tuple[str, FrozenSet[str]]] = {}
    for r in range(min(n, len(rows_fn.texts))):
        if r in region_of or r in label_rows:
            continue
        inst = insts[r]
        # opaque but exact (P2R: its implicit PR operand defeats the per-register attribution) has exact sets
        if (inst.opaque and not inst.exact) or inst.poison or inst.unknown or not inst.kills \
                or not inst.writes or (inst.writes & inst.kill) != inst.writes:
            continue
        units = frozenset(_redge.defs_at(facts, r))
        if not units or not all(u[0] in "RP" and u[1:].isdigit() for u in units):
            continue          # R and P units only: a uniform register is shared across diverged lanes
        root = _lane_glue_shape(rows_fn, facts, r)
        if root is not None:
            cands[r] = (root, units)

    def succs(r: int) -> List[int]:
        b = cfg.block_of[r]
        if r + 1 < n and cfg.block_of[r + 1] == b:
            return [r + 1]
        return [cfg.blocks[sb][0] for sb, _k in cfg.succ.get(b, ())]

    def unread(r: int, units: FrozenSet[str], chosen: Set[int]) -> bool:
        bits = _redge.bits_of_names(sorted(units), "lane glue")
        seen: Set[int] = set()
        stack = succs(r)
        while stack:
            s = stack.pop()
            if s in seen:
                continue
            seen.add(s)
            reg = region_of.get(s)
            if reg is not None:
                reads, kills, _ops = effects[reg]
                if units <= kills:
                    continue
                if reads is None or units & reads:
                    return False
                stack.extend(succs(s))      # the block neither reads nor writes them: on to its exit
                continue
            if s in chosen or s in skip:
                stack.extend(succs(s))
                continue
            inst = insts[s]
            if inst.root in _CALL_ROOTS and s in calls:
                if any(insts[k].poison or insts[k].unknown or insts[k].reads & bits for k in calls[s]):
                    return False
                stack.extend(succs(s))
                continue
            if inst.poison or inst.unknown or inst.root in _CALL_ROOTS:
                return False
            if inst.reads & bits:
                return False
            if (full_write_kill(inst) & bits) == bits:
                continue
            stack.extend(succs(s))
        return True

    chosen: Set[int] = set()
    changed = True
    while changed:
        changed = False
        for r in sorted(cands):
            if r not in chosen and unread(r, cands[r][1], chosen):
                chosen.add(r)
                changed = True
    return sorted((r, cands[r][0]) for r in chosen)


def _call_keep_rows(rows_fn, first_edit: Optional[int] = None) -> Set[int]:
    """Each CALL's return point and the row that bakes its return pc: a patch must not delete them. With
    ``first_edit`` (the first marker region), every row at or above a CALL that returns above it too: the
    match did not prove that CALL's bake (matcher._call_proof_blockers), so it must not move at all."""
    from .calls import call_sites
    keep: Set[int] = set()
    n = len(rows_fn.texts)
    for s in call_sites(rows_fn):
        if s.row + 1 < n:
            keep.add(s.row + 1)
        if s.bake is not None:
            keep.add(s.bake)
        if first_edit is not None and s.row + 1 < first_edit:
            keep.update(range(s.row + 1))
    return keep


def _end_branch_rows(inst: Any, bind: Any) -> Set[int]:
    """The row after the region when the block branches to its end (D21, contract §7.2) or bind's own BSSY
    targets it: the patch must not delete it, even as the next block's dead glue."""
    report = (bind.get("report") if isinstance(bind, dict) else getattr(bind, "report", None)) or {}
    cfg = report.get("cfg") or {}
    return {inst.region[1] + 1} if cfg.get("to_end") or report.get("reconverge") else set()


def _region_tail_control(row: Dict[str, Any]) -> Tuple[int, int]:
    """The (stall, yield) the edit gives a recipe region row: a raw word's own, a pinned row's (yield
    defaults to 1, edits._replace_region_rows), the SCHED placeholder's stall 1 with yield 0, or an sb_only row's
    (an S- span, its stall the scheduler's): the placeholder stall 1 with yield 1 its recipe row gets
    (edits_region._recipe_region_rows)."""
    from rsi_core import ctrl as _ctrl
    if row.get("word") is not None:
        w = int(str(row["word"]), 16)
        return _ctrl.get(w, "stall"), _ctrl.get(w, "yield")
    c = row.get("control")
    if row.get("sb_only"):
        return 1, 1
    if c is None:
        return 1, 0
    return int(c["stall"]), int(c.get("yield", 1))
