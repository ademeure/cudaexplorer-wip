"""ktime point discovery: where a clock capture is worth a register, ranked."""
from __future__ import annotations

import bisect
import contextlib
import contextvars
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import attribute
from . import classes as classes_mod
from . import select as select_mod
from .blockers import call_bakes
from .facts import (_BAR_ROOTS, _CALL_ROOTS, _EXIT_ROOTS, _HEX_TGT_RE, _WGMMA_SYNC_ROOTS,
                    FunctionFacts, PointPlan, cfg_module, _pred_of, _split_row,
                    loop_exit_rows)
from .model import (BRACKET, LATENCY_DEFAULT, LATENCY_EXPOSED, LATENCY_MODES,
                    LATENCY_PRODUCER_CLASSES, MARK, NAMED_KINDS, POINT_KINDS,
                    SASS_BLOCK, SPAN_KINDS, KtimeError, Point, SHAPE_BRACKET,
                    SHAPE_SINGLE, WAIT_KINDS, add_note, row_ref, rows_list, rows_ref)


def _dominates_exits(facts: FunctionFacts, row: int) -> bool:
    """True when the row runs before every exit; False means a zero sentinel is needed."""
    cfgm = cfg_module()
    b = facts.cfg.block_of[row]
    for x in facts.exit_rows:
        # Every exit counts, reachable or not: an unreachable one is exactly one a path takes
        # around the row.
        if not cfgm.dominates(facts.idoms, b, facts.cfg.block_of[x]):
            return False
    return True


_PT_TOK_RE = re.compile(r"^!?U?PT$")

# Roots whose second operand, when a predicate, is a second predicate dest; any other root's
# second predicate is a source (VOTEU.ALL UP1, P0).
_TWO_PRED_DEST_ROOTS = frozenset({
    "ISETP", "UISETP", "FSETP", "DSETP", "HSETP2", "PSETP", "PLOP3",
    "UPLOP3", "SYNCS", "USYNCS"})


def _pred_dests(ops, root: str = "") -> Tuple[str, ...]:
    """The named predicates a row writes in its leading predicate slots."""
    out = []
    for o in ops[:2 if root in _TWO_PRED_DEST_ROOTS else 1]:
        o = o.strip()
        p = _pred_of(o)
        if p is not None:
            out.append(p)
        elif not _PT_TOK_RE.match(o):
            break
    return tuple(out)


def _trywait_preds(text: str, root: str) -> Tuple[str, ...]:
    """The predicates a SYNCS...TRYWAIT writes; its loop branch tests one of them."""
    _guard, _opc, ops = _split_row(text)
    return _pred_dests(ops, root)


def _branch_pred(text: str) -> Optional[str]:
    """The predicate a BRA tests, from its @-guard or an operand (``BRA.U !UP0, 0x210``)."""
    guard, _opc, ops = _split_row(text)
    if guard is not None:
        p = _pred_of(guard)
        if p is not None:
            return p
    for o in ops[:-1]:
        p = _pred_of(o)
        if p is not None:
            return p
    return None


def _branch_target_row(text: str,
                       addr_to_row: Dict[int, int]) -> Optional[int]:
    m = _HEX_TGT_RE.search(text.strip())
    return None if m is None else addr_to_row.get(int(m.group(1), 16))


def _skipped_before_warpsync(facts) -> set:
    """Rows a guarded forward branch lets some lanes skip before a later WARPSYNC gathers the warp
    again. No BSSY brackets them, so ``facts.divergent_rows`` does not hold them."""
    last = max((i for i, root in enumerate(facts.roots) if root == "WARPSYNC"), default=0)
    addr_to_row = {a: i for i, a in enumerate(facts.addrs)} if last else {}
    out: set = set()
    for i in range(last):
        text = facts.texts[i].strip()
        if facts.roots[i] == "BRA" and text.startswith("@"):
            out.update(range(i + 1, _branch_target_row(text, addr_to_row) or 0))
    return out


@dataclass
class MbarSite:
    """One mbarrier wait as the planner brackets it.

    ``head``/``back`` is the span; ``try_row`` the starting TRYWAIT; ``post_rows`` where
    the post stamp goes when the wait has several ways out (empty: after ``back``);
    ``blocked`` rows get no point of their own; ``retry_head`` starts the out-of-line retry
    loop."""
    head: int
    back: int
    try_row: int
    addr_text: str
    post_rows: Tuple[int, ...] = ()
    blocked: Tuple[int, ...] = ()
    retry_head: Optional[int] = None


def _writes_pred(text: str, pred: str, root: str) -> bool:
    """Does this row write ``pred`` in its leading predicate operands? (R2P is not seen.)"""
    _g, _opc, ops = _split_row(text)
    return pred in _pred_dests(ops, root)


def _trywait_operands(text: str, root: str = "SYNCS") -> Tuple[str, ...]:
    """A TRYWAIT's operands after its predicate dests: barrier address and phase. A retry
    loop is this wait's loop only if it polls the same barrier for the same phase,
    whichever predicates it writes."""
    _g, _opc, ops = _split_row(text)
    k = 0
    for o in ops[:2 if root in _TWO_PRED_DEST_ROOTS else 1]:
        o = o.strip()
        if _pred_of(o) is None and not _PT_TOK_RE.match(o):
            break
        k += 1
    return tuple(o.strip() for o in ops[max(k, 1):])


def _remote_spin(facts: FunctionFacts, t: int, try_row: int,
                 addr_to_row: Dict[int, int]) -> bool:
    """Rows from ``t`` are ``[YIELD;] TRYWAIT P, <same operands>; @!P BRA t``: the
    out-of-line retry loop of the try at ``try_row`` (ptxas adds the YIELD in divergent
    code)."""
    n = len(facts.texts)
    s = _retry_try_row(facts, t)
    if not (0 <= t and s + 1 < n):
        return False
    if facts.roots[s] not in attribute.MBAR_ROOTS \
            or ".TRYWAIT" not in facts.texts[s]:
        return False
    if _trywait_operands(facts.texts[s], facts.roots[s]) != \
            _trywait_operands(facts.texts[try_row], facts.roots[try_row]):
        return False
    preds = _trywait_preds(facts.texts[s], facts.roots[s])
    if not preds or facts.roots[s + 1] not in ("BRA", "JMP"):
        return False
    if _branch_pred(facts.texts[s + 1]) not in preds:
        return False
    return _branch_target_row(facts.texts[s + 1], addr_to_row) == t


def _retry_try_row(facts: FunctionFacts, t: int) -> int:
    """The TRYWAIT row of a retry loop headed at ``t`` (past a YIELD head)."""
    if 0 <= t < len(facts.roots) - 1 and facts.roots[t] == "YIELD":
        return t + 1
    return t


def mbar_spans(facts: FunctionFacts) -> List[MbarSite]:
    """Every mbarrier wait site, in the three shapes ptxas emits.

    1. Inline loop ``[TRYWAIT P; @!P BRA head]``: bracket outside it, body closed to points.
    2. Peeled try + out-of-line retry loop after the EXIT, polling the same barrier and
       phase. Its head is reached only by the forward branch, so the bracket is pre before
       the try and post after both the inline branch and the retry back edge (one home,
       one site fires). Both are closed to points.
    3. A lone TRYWAIT: a degenerate span (row, row), kept and labelled.
    """
    addr_to_row = {a: i for i, a in enumerate(facts.addrs)}
    out: List[MbarSite] = []
    consumed: set = set()
    # Branches into each row from anywhere (including a retry loop's own back edge).
    inbound: Dict[int, int] = {}
    for r, root in enumerate(facts.roots):
        if root in ("BRA", "JMP"):
            tr = _branch_target_row(facts.texts[r], addr_to_row)
            if tr is not None:
                inbound[tr] = inbound.get(tr, 0) + 1
    for i, root in enumerate(facts.roots):
        if root not in attribute.MBAR_ROOTS \
                or ".TRYWAIT" not in facts.texts[i]:
            continue
        if i in consumed:
            continue
        preds = _trywait_preds(facts.texts[i], root)
        addr_m = attribute.ADDR_RE.search(facts.texts[i])
        addr_text = addr_m.group(0) if addr_m else ""
        b = facts.cfg.block_of[i]
        last = facts.cfg.blocks[b][1] - 1
        site = MbarSite(i, i, i, addr_text)
        # The branch tests this try's predicate only if no row between rewrites it.
        pred = (_branch_pred(facts.texts[last])
                if facts.roots[last] in ("BRA", "JMP") else None)
        own_pred = (pred is not None and pred in preds
                    and not any(_writes_pred(facts.texts[r], pred,
                                             facts.roots[r])
                                for r in range(i + 1, last)))
        if own_pred:
            t = _branch_target_row(facts.texts[last], addr_to_row)
            if t is not None and t <= i:
                site = MbarSite(t, last, i, addr_text,
                                blocked=tuple(range(t + 1, last + 1)))
            elif t is not None and t > i and \
                    _retry_try_row(facts, t) not in consumed and \
                    _remote_spin(facts, t, i, addr_to_row) and \
                    sum(inbound.get(x, 0) for x in
                        range(t, _retry_try_row(facts, t) + 2)) == 2:
                # A retry loop belongs to one try only when that try's branch and the loop's
                # back edge are the only branches into its rows: two tries sharing a loop
                # would fire the first's post for the second. Then both stay lone tries.
                # The loop's own TRYWAIT is consumed, and head to back edge are the wait's.
                back = _retry_try_row(facts, t) + 1
                consumed.add(back - 1)
                site = MbarSite(i, back, i, addr_text,
                                post_rows=(last, back),
                                blocked=tuple(range(i + 1, last + 1))
                                + tuple(range(t, back + 1)),
                                retry_head=t)
        out.append(site)
    return out


def branch_pred_or_guard(text: str) -> bool:
    """Does this branch test a predicate (guard or operand), so it can fall through?"""
    return _branch_pred(text) is not None


# Rows leaving a span with no edge the CFG can check: an EXIT or KILL, a call or
# return, an indirect branch (a jump table's cases leave the span by design).
SPAN_LEAVING_ROOTS = (_EXIT_ROOTS | _CALL_ROOTS
                       | frozenset({"KILL", "BRX", "BRXU", "JMX", "JMXU"}))

# Edge kinds that fall to the next row. A ``br`` edge is taken even when it lands on the
# next row, and a ``call`` edge is a jump.
_FALL_KINDS = frozenset({"ft", "brft", "bsync", "sync"})


def _falls_straight_into(cfg, t: int, first: int, roots) -> bool:
    """Do rows ``t .. first-1`` run straight into ``first``, with no leaving row and only
    fall-through block ends?"""
    if any(roots[r] in SPAN_LEAVING_ROOTS for r in range(t, first)):
        return False
    for b, edges in cfg.raw_succ.items():
        src = cfg.blocks[b][1] - 1
        if t <= src < first and (not edges or any(
                kind not in _FALL_KINDS or cfg.blocks[s_][0] != src + 1
                for s_, kind in edges)):
            return False
    return True


def _nothing_falls_into(cfg, row: int) -> bool:
    """True when no CFG path falls into ``row``: every way in is a taken branch, which skips
    rows inserted before it, so a stamp there never runs (tma_ring's retry loop after an
    EXIT). A ``call`` edge counts as falling in."""
    succ, block_of = (getattr(cfg, "raw_succ", None),
                      getattr(cfg, "block_of", None))
    if row <= 0 or succ is None or block_of is None:
        return False  # a hand-built CFG has no edges to read
    b = block_of[row]
    if cfg.blocks[b][0] != row:
        return False
    above = block_of[row - 1]
    return not any((kind in _FALL_KINDS or kind == "call")
                   and cfg.blocks[s_][0] == row
                   for s_, kind in succ.get(above, ()))


def _unguarded_trap(text: str) -> bool:
    guard, opc, _ops = _split_row(text or "")
    return guard in (None, "PT", "UPT") and opc.startswith("BPT.TRAP")


#: why no stamp may follow an unguarded trap
TRAP_STAMP_WHY = ("a stamp after an unguarded trap runs only if a debugger resumes it, and rows "
                  "there would hide the layout by which sass_sched proves the trap never "
                  "returns, which its BSYNC pairing rests on")


def _stamp_after_a_trap(facts: FunctionFacts, kind: str, row: int, shape: str,
                        targets, span=None) -> bool:
    """Would ``kind``'s stamp at ``row`` sit after an unguarded trap: a span's post, after its
    last row; a bracket's post; or a single stamp at a branch target, which goes after its row
    (emit ``_single``)? A single stamp before a trap the lanes fall into is kept."""
    if kind in ("entry", "exit"):
        return False
    if span is not None:
        return _unguarded_trap(facts.texts[span[1]])
    return _unguarded_trap(facts.texts[row]) and (shape != SHAPE_SINGLE or row in targets)


def _stamp_before_is_dead(facts: FunctionFacts, kind: str, row: int,
                          shape: str, span=None) -> bool:
    """Would ``kind``'s stamp go before a row nothing falls into? Only span entries and
    control-flow rows keep a stamp before a branch target; others go after the row."""
    if kind in ("entry", "exit"):
        return False
    if span is None:
        from .emit import CF_ROOTS
        if facts.roots[row] not in CF_ROOTS:
            return False
    return _nothing_falls_into(facts.cfg, row)


def span_edge_why(cfg, first: int, last: int, roots,
                   noun: str = "block") -> Optional[str]:
    """Why span [first, last] has a way in or out other than its two stamps, or None.

    An edge out may only fall from ``last`` to ``last + 1``; an edge in may only fall from
    ``first - 1``: a taken branch skips the stamps inserted before its landing. One way out
    is kept: the latch of a loop whose body the span is, branching back to rows that run
    straight into ``first``, so every warp's last pass is timed (wait_scope: last_firing).
    """
    for b, edges in sorted(cfg.raw_succ.items()):
        src = cfg.blocks[b][1] - 1
        inside = first <= src <= last
        for s_, kind in edges:
            t = cfg.blocks[s_][0]
            fall = kind in _FALL_KINDS and t == src + 1
            if inside:
                if first <= t <= last or (fall and src == last):
                    continue
                if src == last and t < first \
                        and _falls_straight_into(cfg, t, first, roots):
                    continue
                return (f"{row_ref(src)} ({roots[src]}) leaves the span for "
                        f"{row_ref(t)}: a warp that takes it never reaches the exit "
                        f"stamp, so the {noun}'s time would cover only the "
                        "warps that fall through")
            if t == first and not fall:
                return (f"{row_ref(src)} branches straight to its first row from "
                        f"outside the span (a loop around the {noun}?): that "
                        "entry would skip the entry stamp")
            if first < t <= last:
                return (f"{row_ref(src)} enters the span at {row_ref(t)}, past its "
                        "first row: that path skips the entry stamp")
    return None


_COLLECTIVE_GATHER = re.compile(r"WARPSYNC\.COLLECTIVE R\d+, 0x([0-9a-fA-F]+)")
_COLLECTIVE_FILL = re.compile(r"NOP|ENDCOLLECTIVE")


def collective_gather_row(facts: FunctionFacts, c: int) -> Optional[int]:
    """The row an unguarded `WARPSYNC.COLLECTIVE Rmask, L` at ``c`` names, when it lies behind
    ``c`` with only unguarded NOP and ENDCOLLECTIVE rows between, else None. It is the form ptxas
    ends a kernel's last __syncwarp() with; the planner's and the exit sites' one reading of it."""
    m = _COLLECTIVE_GATHER.fullmatch(facts.texts[c].strip())
    if m is None:
        return None
    t = bisect.bisect_left(facts.addrs, int(m.group(1), 16))
    if t >= len(facts.addrs) or facts.addrs[t] != int(m.group(1), 16) or t <= c:
        return None
    fill = all(_COLLECTIVE_FILL.fullmatch(facts.texts[r].strip()) for r in range(c + 1, t))
    return t if fill else None


def collective_exit_rows(facts: FunctionFacts) -> set:
    """The rows of each `WARPSYNC.COLLECTIVE Rmask, L; NOP; ENDCOLLECTIVE; L: [BSYNC;] EXIT` from
    the WARPSYNC up to the EXIT. They get no point: a lane leaves the WARPSYNC by its literal or
    through the rows behind it, so a stamp there runs for some lanes only, and a counted EXIT's
    site sits in front of the WARPSYNC with no added row allowed between it and the EXIT
    (cfgfacts._site_copies). Kernels whose EXITs are all warp-uniform lose these points
    too."""
    rows: set = set()
    for c in range(len(facts.texts)):
        t = collective_gather_row(facts, c)
        if t is None:
            continue
        x = t + 1 if facts.roots[t] == "BSYNC" else t
        if x < len(facts.texts) and facts.roots[x] in _EXIT_ROOTS:
            rows.update(range(c, x))
    return rows


def collective_regions(facts: FunctionFacts) -> List[Tuple[int, int]]:
    """``(first, last)`` rows of each collective region: a WARPSYNC.COLLECTIVE, masked or .ALL, and
    the rows behind it up to and including the first ENDCOLLECTIVE. A lane leaves the WARPSYNC by
    its literal or into the rows behind it, and an ENDCOLLECTIVE may send it back to the WARPSYNC
    for another round (the edges inline_sass's matcher gives both), so a stamp in a region may run
    for some lanes only, or more than once a warp, and no GPU run has measured how often (a
    census found points could land in a body).

    A region is its rows in text order, not the rows a walk of its branches reaches: ptxas lays one
    out as a straight run, and a walk ran past a branch out of the body to the end of the kernel.
    Where the text leaves the region in doubt, it grows, because a row too many only
    loses a point, while a row too few can time some lanes only:
    - a WARPSYNC.COLLECTIVE inside an open region nests in it, and the region ends only at the
      unguarded ENDCOLLECTIVE that brings the count of open ones back to none; an
      ENDCOLLECTIVE that closes an outer collective too leaves the count above none, so
      that region runs on;
    - a guarded ENDCOLLECTIVE falls through when its guard is false, so it does not end a region;
    - a region with no unguarded ENDCOLLECTIVE to end it runs to the end of the function;
    - an ENDCOLLECTIVE with none open before it closes a region opened elsewhere (a body part laid
      out of line, which a branch in the body reaches, or a callee's), and a CALL or RET in a region
      runs rows elsewhere in it. Either way the rows in the region are whatever reaches them, so
      the whole function is one region, because a model of the edges into such an
      ENDCOLLECTIVE kept missing rows: an unguarded branch that falls
      through, a jump over the scan's stop row, a loop's back edge, a return, a uniform indirect
      jump.
    The census of the row counts the regions whose branches leave or enter their span, and the
    functions that are one region whole."""
    n = len(facts.roots)
    regions: List[Tuple[int, int]] = []
    first: Optional[int] = None
    open_count = 0
    for k, root in enumerate(facts.roots):
        if root == "WARPSYNC" and ".COLLECTIVE" in facts.texts[k]:
            if open_count == 0:
                first = k
            open_count += 1
        elif root == "ENDCOLLECTIVE":
            if open_count == 0:
                return [(0, n - 1)]
            if _split_row(facts.texts[k])[0] is None:
                open_count -= 1
                if open_count == 0:
                    regions.append((first, k))
    if open_count:
        regions.append((first, n - 1))
    if any(facts.roots[r] in _CALL_ROOTS for a, b in regions for r in range(a, b + 1)):
        return [(0, n - 1)]
    return regions


def collective_body_rows(facts: FunctionFacts) -> set:
    """Every row of every collective region (collective_regions) but an EXIT. They get no point.
    An EXIT in a region keeps its exit point, as on main: the exit block runs at every EXIT
    (exitkit takes them from facts.exit_rows), so the plan must keep that EXIT's point."""
    return {r for a, b in collective_regions(facts) for r in range(a, b + 1)
            if facts.roots[r] not in _EXIT_ROOTS}


def _span_why(facts: FunctionFacts, f: int, last: int, blocked, backs,
              cfg, noun: str, spin=None, region=None) -> Optional[str]:
    """Why span [f, last] cannot be timed exactly (one way in through the entry
    stamp, one way out through the exit stamp), or None. ``spin`` maps rows an mbarrier
    wait closes to its site. ``region``: the collective region rows (collective_body_rows and
    collective_exit_rows), which a caller timing many spans reads once."""
    inner = [r for r in range(f, last + 1)
             if facts.roots[r] in SPAN_LEAVING_ROOTS]
    if f not in facts.reachable_rows:
        return "its first row is unreachable from #1: it never runs"
    if inner:
        return (f"{row_ref(inner[0])} ({facts.roots[inner[0]]}) leaves the "
                f"span: a {noun} runs from its first row and falls "
                "through its last")
    if region is None:
        region = collective_body_rows(facts) | collective_exit_rows(facts)
    if f in blocked and f in region:
        return ("its first row is inside a collective region (a WARPSYNC.COLLECTIVE up to its "
                "ENDCOLLECTIVE): a clock read there may run for some lanes only, or more than "
                f"once a warp, so start the {noun} before the WARPSYNC or after the ENDCOLLECTIVE")
    if f in blocked:
        return ("its first row is inside an mbarrier spin loop or at a "
                "CALL: no clock read can sit before it")
    if last in blocked and last in region:
        return ("its last row is inside a collective region (a WARPSYNC.COLLECTIVE up to its "
                "ENDCOLLECTIVE): the exit stamp may run for some lanes only, or more than once "
                f"a warp, so end the {noun} before the WARPSYNC or after the ENDCOLLECTIVE")
    if last in blocked and last not in backs:
        return ("its last row is inside an mbarrier spin loop: the exit "
                "stamp would sit inside the loop")
    site = (spin or {}).get(last + 1)
    if site is not None and last not in backs:
        # The fall into the wait's closed rows is no CFG edge, so the edge rule cannot see it.
        after = ("" if site.post_rows else
                 f", or at {row_ref(site.back)}, after the whole wait")
        return (f"its exit stamp would sit inside the mbarrier wait at "
                f"{row_ref(site.head)}, in front of {row_ref(last + 1)}, "
                f"which ktime closes to stamps: end the {noun} before "
                f"{row_ref(site.head)}{after}")
    if facts.roots[last] in ("BRA", "JMP") \
            and not branch_pred_or_guard(facts.texts[last]):
        return ("its last row is an unconditional branch: nothing falls "
                "through it, so no exit stamp can fire")
    return span_edge_why(cfg, f, last, facts.roots, noun)


def _host_kind(facts: FunctionFacts, row: int, mbar_heads) -> Optional[str]:
    """Shared arrival: the wait kind ``row`` will hold, or None."""
    if row in mbar_heads:
        return "mbar_wait"
    if facts.roots[row] in _BAR_ROOTS:
        return "bar"
    if facts.roots[row] in _WGMMA_SYNC_ROOTS:
        return "bar"
    if facts.ctrl[row][4]:
        return "sb_wait"
    return None


def _span_name(p: Point) -> str:
    """How a note names a span point."""
    if p.kind == BRACKET:
        return f"bracket {p.label!r}"
    return f"SASS {(p.sass_block or {}).get('label') or 'block'}"


def _span_points(facts: FunctionFacts, sel, add, blocked, mbar_sites,
                 mark_recs: Dict[int, dict]) -> Tuple[List[dict], list]:
    """A ``sass_block`` point per block span and a ``bracket`` point per named
    bracket. -> (block records, [(record, point)] of timed brackets).

    A wait on a span's first row stays a wait (a bracket once took the top wait's row and
    lost the kernel's biggest stall): the span rides beside it, its entry stamp the wait's
    arrival stamp (the shared arrival). Blocks come first, in request order; malformed ones
    refuse ktime_selection, untimeable ones are dropped with a reason. Brackets may nest but
    never cross; two spans on one first row are one point when identical, else the later is
    not timed; a bracket on row 0 is not timed.
    """
    n = len(facts.texts)
    block_records: List[dict] = []
    # (kind, index, first, last, point or None, label) per span placed so far.
    taken: List[tuple] = []
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    backs = {site.back for site in mbar_sites}
    # Rows a wait will claim after the spans: a span there rides beside the wait.
    heads = {site.head for site in mbar_sites}
    spin = {r: site for site in mbar_sites for r in site.blocked}
    region = collective_body_rows(facts) | collective_exit_rows(facts)
    for i, sp in enumerate(sel.sass_blocks):
        where = f"points.sass_blocks[{i}]"
        if sp.why is not None:
            # Declared but not placeable (the serve found no rows): listed, never timed.
            label = sp.label or (f"block {sp.block}" if sp.block is not None
                                 else f"span {i}")
            rec = {"span": i, "label": label}
            if sp.block is not None:
                rec["block"] = sp.block
            if sp.lines is not None:
                rec["lines"] = list(sp.lines)
            rec.update(timed=False, why=sp.why)
            block_records.append(rec)
            continue
        f = select_mod.resolve_row(sp.first, facts.addrs, n, where + ".first")
        last = select_mod.resolve_row(sp.last, facts.addrs, n, where + ".last")
        if last < f:
            raise KtimeError(
                "ktime_selection",
                f"{where}: last row {row_ref(last)} is before first row "
                f"{row_ref(f)}; a span "
                f"runs forward", {"first": f, "last": last})
        if f == 0:
            raise KtimeError(
                "ktime_selection",
                f"{where}: a span cannot start at #1, the entry stamp's "
                f"row", {"first": f})
        for _k, j, a, b, _p, _l in taken:
            if not (last < a or f > b):
                raise KtimeError(
                    "ktime_selection",
                    f"{where} ({rows_ref(f, last)}) overlaps "
                    f"points.sass_blocks[{j}] ({rows_ref(a, b)}); spans are "
                    f"disjoint", {"first": f, "last": last})
        label = sp.label or (f"block {sp.block}" if sp.block is not None
                             else f"span {i}")
        rec = {"span": i, "label": label, "first_pc": facts.origin(f),
               "last_pc": facts.origin(last), "first_row": f,
               "last_row": last, "rows": last - f + 1}
        if sp.block is not None:
            rec["block"] = sp.block
        if sp.lines is not None:
            rec["lines"] = list(sp.lines)
        why = _span_why(facts, f, last, blocked, backs, cfg, "block",
                        spin, region)
        p = None
        if why is None:
            host = _host_kind(facts, f, heads)
            p = add(SASS_BLOCK, f, SHAPE_BRACKET, span=(f, last),
                    claim=host is None)
            if p is not None and host is not None:
                p.wait_bits = ()  # the row's wait is the wait's
            if p is None:
                why = "its first row already holds a point"
            else:
                # Named by the caller: no capacity rule drops it.
                p.pinned = True
                p.sass_block = {k: rec[k] for k in
                                ("label", "first_pc", "last_pc", "rows",
                                 "block", "lines") if k in rec}
                lines = (f", lines {sp.lines[0]}–{sp.lines[1]}"
                         if sp.lines else "")
                # pcs, not row indices: the SASS pane numbers rows from 1.
                p.note = (f"SASS {label}: {last - f + 1} rows, "
                          f"{rec['first_pc']}–{rec['last_pc']}{lines}, timed "
                          f"from its first row to the slot after its last")
        taken.append((SASS_BLOCK, i, f, last, p, f"SASS {label}"))
        rec["timed"] = why is None
        if why is not None:
            rec["why"] = why
        block_records.append(rec)
    brackets: list = []
    for i, mk in enumerate(sel.marks):
        if mk.kind != BRACKET:
            continue
        rec = mark_recs[i]
        if not mk.placed:
            rec.update(timed=False, why=mk.why)
            continue
        where = f"points.marks[{i}]"
        f = select_mod.resolve_row(mk.first, facts.addrs, n, where + ".first")
        last = select_mod.resolve_row(mk.last, facts.addrs, n, where + ".last")
        if last < f:
            raise KtimeError(
                "ktime_selection",
                f"{where} (bracket {mk.name!r}): last row {row_ref(last)} "
                f"is before first row {row_ref(f)}; a bracket runs forward",
                {"first": f, "last": last})
        for kind, j, a, b, _p, lab in taken:
            if (f < a <= last < b) or (a < f <= b < last):
                other = (f"points.sass_blocks[{j}]" if kind == SASS_BLOCK
                         else f"points.marks[{j}]")
                raise KtimeError(
                    "ktime_selection",
                    f"{where} (bracket {mk.name!r}, {rows_ref(f, last)}) "
                    f"crosses {other} ({lab}, {rows_ref(a, b)}): spans may "
                    f"nest, one inside the other, but never cross",
                    {"first": f, "last": last})
        rec.update(first_pc=facts.origin(f), last_pc=facts.origin(last),
                   first_row=f, last_row=last, rows=last - f + 1)
        why = None
        p = None
        same = next((t for t in taken if t[2] == f and t[4] is not None),
                    None)
        if f == 0:
            why = ("it starts on #1, where the entry stamp sits: start it "
                   "one row later")
        elif same is not None and same[3] == last:
            # The same span as an earlier one: one point, both names.
            p = same[4]
            rec["same_as"] = same[5]
        elif same is not None:
            why = (f"it starts on the same row as {same[5]} ({row_ref(f)}): "
                   "one row holds one point, so start it one row later")
        if why is None and p is None:
            why = _span_why(facts, f, last, blocked, backs, cfg, "bracket",
                            spin, region)
            if why is None:
                host = _host_kind(facts, f, heads)
                p = add(BRACKET, f, SHAPE_BRACKET, span=(f, last),
                        claim=host is None)
                if p is not None and host is not None:
                    p.wait_bits = ()  # the row's wait is the wait's
                if p is None:
                    why = "its first row already holds a point"
                else:
                    p.pinned = True
                    p.label = mk.name
                    p.note = (f"bracket {mk.name!r}: {rows_ref(f, last)} "
                              f"({last - f + 1} rows, {rec['first_pc']}–"
                              f"{rec['last_pc']}), timed from its first row "
                              f"to the slot after its last")
        if p is not None:
            br = dict(p.bracket or {"names": [], "first_pc": rec["first_pc"],
                                    "last_pc": rec["last_pc"],
                                    "rows": last - f + 1})
            br["names"] = list(br["names"]) + [mk.name]
            p.bracket = br
            brackets.append((rec, p))
        taken.append((BRACKET, i, f, last, p, f"bracket {mk.name!r}"))
        rec["timed"] = why is None
        if why is not None:
            rec["why"] = why
    return block_records, brackets


def _mark_nop_fix(facts: FunctionFacts, points, block_records: List[dict],
                  spans: tuple) -> None:
    """Set ``Point.nop_fix`` on each wait point whose row the person wrote and where a
    NOP right after the label a branch lands on takes that landing. That is a row inside a
    ``__sass__`` block the serve resolved: a span record with a block id whose span
    (``spans[rec["span"]]``, the selection's SassSpans) the serve marked ``served`` when it
    expanded ``points.sass_blocks: true`` and found the span's rows to be exactly one
    instance's rows in the apply's bind report (serve/ktime_blocks.py:reported_runs), which no
    request can mark. It lies below the block's first row, which compiled code may branch to
    with no label of the person's, and not right after a CALL, whose return lands there with no
    label, or a RET (_CALL_ROOTS names both). Every branch that lands on it leaves from a row of
    the same span, and at least one does (driver/cfgfacts.py:landing_from, which counts no fall
    and no BSYNC or WARPSYNC in-order resume as a landing): a branch from outside may
    reach a row with no label of the person's. An allow-list: any other row, and
    every row of a function with no CFG, gets no workaround in its note."""
    own = {r: (rec["first_row"], rec["last_row"]) for rec in block_records
           if rec.get("block") is not None and "first_row" in rec
           and spans[rec["span"]].served
           for r in range(rec["first_row"] + 1, rec["last_row"] + 1)}
    if not own:
        return
    from .driver import cfgfacts   # cfgfacts imports this module
    landings = cfgfacts.landing_from(facts) or {}
    for p in points:
        span = own.get(p.row)
        if span is None or p.kind not in WAIT_KINDS or facts.roots[p.row - 1] in _CALL_ROOTS:
            continue
        srcs = landings.get(p.row)
        if srcs and all(span[0] <= s <= span[1] for s in srcs):
            p.nop_fix = True


def _mark_record(i: int, mk) -> dict:
    """The record of requested mark ``i`` (summary.selection.marks[])."""
    rec = {"mark": i, "name": mk.name, "kind": mk.kind}
    for key in ("source", "id", "status", "note"):
        v = getattr(mk, key)
        if v is not None:
            rec[key] = v
    if mk.origin is not None:
        rec["origin"] = {"file": mk.origin[0], "line": mk.origin[1]}
    return rec


def mark_stamp_side(facts: FunctionFacts, p: Point, targets) -> str:
    """Where a mark's stamp sits against its row as the emitter will place it: "before",
    or "after" when branches landing on the row skip the slot before it. The emitter's
    placement is final (PlannedPoint.mark_stamp)."""
    if p.kind in ("entry", "exit") or p.span is not None:
        return "before"
    if p.shape == SHAPE_SINGLE and "post-only" in (p.note or ""):
        return "after"
    x = p.row
    if x in targets and facts.roots[x] not in _CF_BRANCH_ROOTS:
        return "after"
    return "before"


# Exactly emit.CF_ROOTS, spelled here so the plan need not import the emitter
# (test_ktime_marks_engine pins the two equal).
_CF_BRANCH_ROOTS = frozenset({"BRA", "BRX", "JMP", "JMX", "CAL", "CALL",
                              "RET", "EXIT", "BSYNC", "KILL", "BREAK"})


def _place_marks(facts: FunctionFacts, sel, add, claimed, blocked,
                 call_dead, mark_recs: Dict[int, dict]) -> list:
    """Every requested mark on its row -> [(record, point)] of the stamped marks.

    A free row gets a pinned single of kind ``mark``. A row holding a point gives the mark
    that point's first stamp, which then carries the name and is pinned. A region point
    becomes the mark. A row that can hold no point answers the mark with the reason, never
    a refusal; a pc that is no row refuses.
    """
    n = len(facts.texts)
    targets = facts.branch_target_rows()
    collective_rows = collective_body_rows(facts) | collective_exit_rows(facts)
    out = []
    for i, mk in enumerate(sel.marks):
        if mk.kind != MARK:
            continue
        rec = mark_recs[i]
        if not mk.placed:
            rec.update(timed=False, why=mk.why)
            continue
        row = select_mod.resolve_row(mk.at, facts.addrs, n,
                                     f"points.marks[{i}].at")
        rec.update(row=row, pc=facts.origin(row))
        why = None
        if row not in facts.reachable_rows:
            why = "its row is unreachable from #1: it never runs"
        elif row in call_dead:
            why = ("its row is a CALL, a RET or the row a call returns to: a "
                   "clock read there sits between the call and its return "
                   "and never runs")
        elif row in blocked and row in collective_rows:
            why = ("its row is inside a collective region (a WARPSYNC.COLLECTIVE up to its "
                   "ENDCOLLECTIVE): a clock read there may run for some lanes only, or more "
                   "than once a warp; mark the row before the WARPSYNC or after the ENDCOLLECTIVE")
        elif row in blocked:
            why = ("its row is inside an mbarrier spin loop (or its peeled "
                   "try): ktime keeps the loop body untouched; mark the loop's "
                   "first row, or the row after the loop")
        if why is not None:
            rec.update(timed=False, why=why)
            continue
        p = claimed.get(row)
        if p is None:
            p = add(MARK, row, SHAPE_SINGLE)
            if p is None:
                why = ("nothing falls into its row (the row above never "
                       "falls through) and it is control flow: a clock read "
                       "before it never runs; mark the row after it"
                       if _stamp_before_is_dead(facts, MARK, row, SHAPE_SINGLE)
                       else TRAP_STAMP_WHY
                       if _stamp_after_a_trap(facts, MARK, row, SHAPE_SINGLE, targets)
                       else "its row can hold no point")
                rec.update(timed=False, why=why)
                continue
            p.label, p.marks, p.pinned = mk.name, (mk.name,), True
            p.note = f"mark {mk.name!r}: one clock read at {p.pc}"
        elif p.kind == "region":
            p.kind, p.label, p.classes = MARK, mk.name, ()
            p.marks, p.pinned = (mk.name,), True
            p.note = (f"mark {mk.name!r}: one clock read at {p.pc}"
                      + (f"; {p.note}" if p.note else ""))
        else:
            p.marks = tuple(p.marks) + (mk.name,)
            p.pinned = True
            if p.kind != MARK:
                rec["host"] = p.kind
                what = ("stamp" if p.shape == SHAPE_SINGLE
                        else "pre stamp")
                p.note = add_note(p.note, f"mark {mk.name!r} names its {what}")
        rec["stamp"] = mark_stamp_side(facts, p, targets)
        rec["timed"] = True
        out.append((rec, p))
    return out


# THE COPY'S TWINS IN PLANNING: ``{row: record}``, the rows no stamp may sit at (the
# windows of the dual copy's twins of compiler-own pairs, dual.twin_keep_out). The driver
# sets it around a dual stage 2's plan.
_KEEP_OUT: contextvars.ContextVar = contextvars.ContextVar("ktime_plan_keep_out",
                                                           default=None)


@contextlib.contextmanager
def keeping_out(rows: Optional[Dict[int, dict]]):
    """Within the block, discover_points plans out every droppable point a stamp of which
    lands in ``rows`` (kept_out_by) and lists it NOT TIMED with its record (a refusal's shape,
    ``round`` 0), and withdraws a producer stamp that lands in them, keeping its wait timed."""
    tok = _KEEP_OUT.set(dict(rows) if rows else None)
    try:
        yield
    finally:
        _KEEP_OUT.reset(tok)


def _with_index_tails(rows: Optional[Dict[int, dict]], texts) -> Optional[Dict[int, dict]]:
    """``rows`` plus the index tail of each BRX (``kerneltools.sassedit.brx_index_tails``, read
    through ``inline_sass.patch``: its clamp row through the BRX). kerneltools proves where a BRX can jump only from an untouched tail, so a
    stamp inside one costs the BRX its landings, and the build then refuses (bh03 under loops
    'last': one sb_wait point in a five-row tail refused the whole build). A twin's record wins
    where the two overlap. A function with no BRX never imports kerneltools here."""
    if not any("BRX" in str(t) for t in texts):
        return rows
    from ..inline_sass import patch as _patch
    tails = {}
    for brx, clamp in _patch.brx_index_tails(texts).items():
        why = (f"a stamp here would sit in the jump-table index tail of the BRX at "
               f"{row_ref(brx)} ({rows_ref(clamp, brx)}): its landings are proven only from "
               f"an untouched tail")
        tails.update({r: {"why": why} for r in range(clamp, brx + 1)})
    return {**tails, **rows} if rows else (tails or None)


def kept_out_by(point, rows: Dict[int, dict], texts, branch_targets,
                tail=None) -> Optional[dict]:
    """The record of the window one of ``point``'s stamps lands in, else None.

    The stamps are the emitter's own sites (direct.sites), never the anchor alone: a spin
    loop anchored above a window stores its closing stamp after the loop's back edge.
    ``tail(site)`` (direct.tail_site) is where a site's store goes: a store deferred past a
    live reuse window may land inside a window its clock sits outside. A stamp is inside a
    window when the rows on both sides of its slot are the window's (before row r: r-1 and
    r; after it: r and r+1)."""
    from . import direct as direct_mod
    got, _notes = direct_mod.sites(point, texts, branch_targets)

    def inside(site):
        a, b = ((site.row - 1, site.row) if site.pos == "before"
                else (site.row, site.row + 1))
        return a in rows and b in rows
    for site in got:
        if inside(site):
            return rows[site.row]
        t = tail(site) if tail is not None else None
        if t is not None and inside(t):
            return rows[t.row]
    return None


def _stamp_refused(point, why, texts, branch_targets) -> Optional[dict]:
    """The NOT TIMED record of ``point`` when ``why(slots)`` refuses one of its stamps (direct.sites:
    hang mode's placement, the emitter's bracket rules without the wait-move; a producer stamp is
    checked apart), else None. A stamp before row r sits in slot r, one after it in slot r + 1."""
    from . import direct as direct_mod
    got, _notes = direct_mod.sites(point, texts, branch_targets)
    for site in got:
        slot = site.row if site.pos == "before" else site.row + 1
        said = why([slot])
        if said is not None:
            return {"why": said, "stamps": [{"role": site.role, "row": site.row,
                                             "pos": site.pos}]}
    return None


def _store_tails(facts, branch_targets):
    """``tail(site)``: where a stamp captured at ``site`` stores (direct.tail_site), over the
    reuse windows as the register planner reads them (same rows, stops, ports, successors)."""
    from types import SimpleNamespace
    from . import direct as direct_mod
    from .driver.cfgfacts import named_ports, reuse_successors
    from .liveness import _CF_ROOTS
    from .reuse import reuse_windows
    n = len(facts.texts)
    named = named_ports(facts)
    succ = reuse_successors(facts)
    inside = reuse_windows(
        list(facts.texts), [(int(h) >> 58) & 15 for h in facts.his],
        [facts.roots[i] in _CF_ROOTS or i in branch_targets for i in range(n)],
        named=list(named) if named is not None else None,
        succ=list(succ) if succ is not None else None)
    fl = SimpleNamespace(reuse_inside=inside, n=n, cfg=facts.cfg,
                         program=SimpleNamespace(insts=[SimpleNamespace(root=r)
                                                        for r in facts.roots]))
    return lambda site: direct_mod.tail_site(fl, site)


def discover_points(facts: FunctionFacts, *,
                    attribute_producers: bool = True,
                    selection=None,
                    latency: str = LATENCY_DEFAULT,
                    not_timed=None,
                    stamp_rule=None, window: Optional[Tuple[int, int]] = None,
                    producer_block: bool = False, stamp_dropped=None) -> PointPlan:
    """Find, rank and number every point in one function.

    Kinds, in claim order: entry (row 0), exit (every EXIT), mbar_wait (bracketed outside
    the spin loop), bar (BAR, UCGABAR_WAIT, wgmma sync rows), sb_wait (nonzero wait
    mask), region (each reachable block's first row). One point per row, first match wins;
    the row's wait bits go on whichever point claims it. The exception buys no stamp twice:
    a span on a wait's first row rides beside the wait (shared arrival). Unreachable
    rows get no point.

    Classes are computed before any register or shard is planned, so a point the
    class filter drops costs nothing. ``latency="total"`` names each wait's producer row,
    only one in the wait's own block under ``producer_block`` (capture_mode 'direct',
    assign_producer_stamps ``block_only``). ``not_timed`` ({row: record}) removes points an
    earlier build's refusal named, listed apart; naming no point or one never dropped (entry,
    exit, named or pinned) refuses ktime_sched_verify (not_timed_unplannable).
    ``stamp_rule(facts)`` is None or ``why(slots)``, which names why a stamp just before any row
    of ``slots`` may not be placed (a ring plan's TRY_ALLOC drain); every droppable point
    with such a stamp is listed NOT TIMED with that reason, as a keep-out is, and a producer
    stamp it refuses is not placed (the wait stays timed). ``window`` (a block range's
    timed rows ``[lo, hi)``): the only rows with points, the entry at ``lo``, and the span
    quick's priority and the anchors are measured over. ``stamp_dropped`` ({row: record}):
    waits whose held producer stamp an earlier build's refusal named, kept without it
    (assign_producer_stamps).
    """
    n = len(facts.texts)
    claimed: Dict[int, Point] = {}
    points: List[Point] = []

    spans = mbar_spans(facts)
    # The spin loop body stays untouched so its poll cost stays honest.
    blocked = {r for site in spans for r in site.blocked}
    # A CALL's return row is entered by the RET, never by fall-through, so a stamp before
    # it (or after the CALL) never runs.
    sys_rows = dict(getattr(facts, "syscalls", None) or {})
    call_rows = getattr(facts, "local_calls", None)
    if call_rows is None:  # a synthetic or already edited function
        call_rows = call_bakes(facts.function, facts.texts, facts.roots,
                               facts.addrs, facts.metas, syscalls=sys_rows,
                               labels=getattr(facts, "labels", None),
                               lines=getattr(facts, "lines", None), prove=False)
    call_dead = {i for c in call_rows for i in (c, c + 1)}
    # A system call gets no point (a stamp after it would time the routine); its return row
    # is ordinary, since the edit lane re-aims the LEPC.
    call_dead |= set(sys_rows)
    # A stamp after a RET lands in dead code.
    call_dead |= {i for i, r in enumerate(facts.roots) if r == "RET"}
    blocked |= call_dead
    # A block range's timed rows alone get points; the rest is the original's
    outside = (set() if window is None
               else set(range(window[0])) | set(range(window[1], n)))
    blocked |= outside
    gather = collective_exit_rows(facts)
    # The entry keeps its point, as on main and like an EXIT: it gives every clock its frame, and
    # dropping it would refuse the build. A block range's first row inside a region is warned of,
    # unless it is the WARPSYNC.COLLECTIVE that opens that region (a plain WARPSYNC opens
    # none). A kernel's first row runs once a warp before any collective, even when the whole
    # function is one region.
    entry_row = 0 if window is None else window[0]
    entry_opens = (facts.roots[entry_row] == "WARPSYNC"
                   and ".COLLECTIVE" in facts.texts[entry_row])
    entry_in_body = window is not None and any(
        a <= entry_row <= b and not (a == entry_row and entry_opens)
        for a, b in collective_regions(facts))
    body = collective_body_rows(facts) - gather - {entry_row}
    blocked |= gather | body
    dead_pre: List[Tuple[str, int]] = []  # (kind, row) add() refused
    dead_trap: set = set()  # the unguarded traps add() refused a stamp after
    targets = facts.branch_target_rows()

    def add(kind: str, row: int, shape: str, *, claim: bool = True,
            **kw) -> Optional[Point]:
        """A point on ``row``, or None. ``claim=False``: a span riding beside the wait that
        will hold its first row."""
        if row in claimed or row not in facts.reachable_rows:
            return None
        if row in blocked:
            return None
        if _stamp_before_is_dead(facts, kind, row, shape, kw.get("span")):
            # A stamp before it never runs: say so rather than time nothing.
            dead_pre.append((kind, row))
            return None
        if _stamp_after_a_trap(facts, kind, row, shape, targets, kw.get("span")):
            dead_trap.add(kw["span"][1] if kw.get("span") else row)
            return None
        p = Point(pid=-1, kind=kind, row=row, pc=facts.origin(row),
                  shape=shape, **kw)
        p.wait_bits = tuple(k for k in range(6)
                            if (facts.ctrl[row][4] >> k) & 1)
        p.loop_header = facts.loop_header_row[row]
        p.lane_varying = row in facts.divergent_rows
        p.dominates_exit = _dominates_exits(facts, row)
        if claim:
            claimed[row] = p
        points.append(p)
        return p

    add("entry", entry_row, SHAPE_SINGLE)

    for x in facts.exit_rows:
        p = add("exit", x, SHAPE_SINGLE)
        if p is not None and _split_row(facts.texts[x])[0] is not None:
            p.note = ("guarded EXIT: it falls through when the guard is "
                      "false, so the epilogue must carry the same guard")

    # SASS blocks and brackets go before any wait can claim a row; every
    # requested mark and bracket gets a record, in request order.
    sel_early = selection if selection is not None else select_mod.Selection()
    mark_recs: Dict[int, dict] = {i: _mark_record(i, mk)
                                  for i, mk in enumerate(sel_early.marks)}
    block_records, bracket_pts = ((_span_points(facts, sel_early, add,
                                                blocked, spans, mark_recs))
                                  if (sel_early.sass_blocks
                                      or sel_early.marks) else ([], []))

    for site in spans:
        head, back, try_row, addr_text = (site.head, site.back,
                                          site.try_row, site.addr_text)
        p = add("mbar_wait", head, SHAPE_BRACKET, span=(head, back),
                post_rows=site.post_rows)
        if p is None:
            continue
        if site.post_rows:
            p.note = (f"TRYWAIT {addr_text} peeled first try at "
                      f"{row_ref(try_row)}, out-of-line retry loop "
                      f"{rows_ref(site.retry_head, back)}: pre before the first "
                      f"try, post after both ways out of the wait (the "
                      f"branch at {row_ref(site.post_rows[0])} and the "
                      f"loop's back edge)")
        elif head == back:
            p.note = (f"TRYWAIT {addr_text} with no backward branch on its "
                      "own predicate (a lone try): the bracket is the row "
                      "itself, not a loop")
        else:
            p.note = (f"TRYWAIT {addr_text} spin loop {rows_ref(head, back)}: "
                      "the bracket goes OUTSIDE the loop so the 8 cy/iter "
                      "poll cost stays honest")
        if try_row != head:
            # The TRYWAIT's own mask matters, not the head's.
            p.wait_bits = tuple(k for k in range(6)
                                if (facts.ctrl[try_row][4] >> k) & 1)

    for i, root in enumerate(facts.roots):
        if root in _BAR_ROOTS or root in _WGMMA_SYNC_ROOTS:
            add("bar", i, SHAPE_BRACKET)

    for i in range(n):
        if facts.ctrl[i][4]:
            add("sb_wait", i, SHAPE_BRACKET)
    _mark_nop_fix(facts, points, block_records, sel_early.sass_blocks)

    # A span on a wait's row claimed nothing; map it to the wait that took the row.
    span_host: Dict[int, Point] = {}
    for p in list(points):
        if p.kind not in SPAN_KINDS:
            continue
        q = claimed.get(p.span[0])
        if q is None:
            claimed[p.span[0]] = p  # no wait came after all: the span's
        elif q is not p:
            span_host[id(p)] = q

    def rider_of(q: Point) -> Optional[Point]:
        return next((s for s in points if span_host.get(id(s)) is q), None)

    for b, (s, _e) in enumerate(facts.cfg.blocks):
        if s in facts.reachable_rows:
            add("region", s, SHAPE_SINGLE)

    # Attribution and classes run over every point before the caller's
    # filters, so the class note says what the function has.
    warnings = list(facts.warnings)
    for kind, row in dead_pre:
        if kind != MARK:  # a mark says it in its own record
            warnings.append(
                f"no {kind} point at {row_ref(row)}: nothing falls into "
                f"the row (the row above never falls through), so a stamp "
                f"before it would never run; its wait is not timed")
    if attribute_producers:
        warnings.extend(attribute.attribute_points(facts, points))
    else:
        warnings.append(
            "attribution was switched off: no point names a producer, and "
            "the ranking cannot give the variable-latency bonus, so the "
            "order is by kind, wait-bit count and loop depth only")
    table = classes_mod.class_table(facts.arch)
    if not table:
        warnings.append(
            f"no opcode catalogue (schemas/{facts.arch}/pipes.json) is "
            "reachable: point classes use the coarse latency classes, so a "
            "texture or tensor-memory producer may read as 'other'")
    branch = classes_mod.branch_rows(facts)
    for p in points:
        p.classes = classes_mod.point_classes(facts, p, table, branch)
    present = classes_mod.classes_present(points)

    sel = selection if selection is not None else select_mod.Selection()
    sel_notes: List[str] = []
    # Held by identity: Point is a mutable dataclass, neither hashable nor safely comparable.
    extra_anchors: List[Point] = []

    def is_extra(p: Point) -> bool:
        return any(q is p for q in extra_anchors)

    def drop_extra(p: Point) -> None:
        extra_anchors[:] = [q for q in extra_anchors if q is not p]

    def anchor_at(row: int, why: str) -> Optional[Point]:
        """Make the point at ``row`` an anchor, adding one if needed; None if it cannot hold one."""
        p = claimed.get(row)
        if p is None:
            p = add("region", row, SHAPE_SINGLE)
        if p is None:
            return None
        p.note = add_note(p.note, why)
        if not is_extra(p):
            extra_anchors.append(p)
        return p

    if sel.anchors.loop_exits:
        exits_of = loop_exit_rows(facts)
        for head_row, row in sorted(exits_of.items()):
            if row in outside:
                continue  # The original's loops, which no timed warp runs
            p = anchor_at(row, f"loop exit anchor (loop head {row_ref(head_row)})")
            if p is None:
                sel_notes.append(
                    f"the loop at {row_ref(head_row)} leaves to {row_ref(row)}, which "
                    f"can hold no point (unreachable, inside an mbarrier "
                    f"spin loop or a collective region, or an unguarded trap a stamp would "
                    f"follow): no loop "
                    f"exit anchor for it")
    for s_ in sel.anchors.pcs:
        row = select_mod.resolve_row(s_, facts.addrs, n,
                                     "points.anchors.pcs")
        p = anchor_at(row, "anchor asked for by the caller")
        if p is None:
            raise KtimeError(
                "ktime_selection",
                f"points.anchors.pcs: {row_ref(row)} can hold no point "
                f"(unreachable from #1, at a CALL, inside an "
                f"mbarrier spin loop or a collective region, or an unguarded trap a "
                f"stamp would follow)", {"row": row})
        # Named by row: wins over ranking anchors, never dropped. Loop-exit anchors
        # are the engine's choice and stay optional.
        p.pinned = True

    # Skip selectors resolve against one point list, so a point named twice goes once.
    skip_pts: List[Point] = []
    for s_ in sel.skip:
        p = select_mod.resolve_point(s_, points, facts.addrs, n,
                                     "points.skip")
        if p.kind in select_mod.ALWAYS_KINDS:
            raise KtimeError(
                "ktime_selection",
                f"points.skip names the {p.kind} point at {p.pc}. The "
                f"entry and every exit are always timed: the exit "
                f"epilogue stores every stamp, and the entry is the "
                f"frame every clock is measured from",
                {"row": p.row, "kind": p.kind})
        if not any(q is p for q in skip_pts):
            skip_pts.append(p)
    skipped_sel = []
    # Points a refused build named go the skip's way, listed apart.
    not_timed_recs = []
    nt_ids = set()
    keep_out = _with_index_tails(_KEEP_OUT.get(), facts.texts)
    stamp_why = stamp_rule(facts) if stamp_rule is not None else None
    # Force and mark rows are read here so the backstop sees them.
    some = bool(not_timed or keep_out or stamp_why)
    forced_ids = {id(select_mod.resolve_point(s_, points, facts.addrs, n,
                                              "points.force"))
                  for s_ in sel.force} if some else set()
    mark_rows = {select_mod.resolve_row(mk.at, facts.addrs, n, "points.marks")
                 for mk in sel.marks
                 if mk.kind == MARK and mk.placed} if some else set()
    if keep_out or stamp_why:
        # No stamp in a twin's window, where the waiver would refuse it, and none the
        # stamp rule refuses. A point the caller named, the entry and the exits stay, and the
        # build's own checks have the last word on them: the waiver, or for a stamp the drain
        # refuses, the identity gate when the scheduler must lengthen a kernel row.
        targets = facts.branch_target_rows()
        tail = _store_tails(facts, targets) if keep_out else None
        for p in list(points):
            if p.kind in (select_mod.ALWAYS_KINDS + (SASS_BLOCK, MARK, BRACKET)) \
                    or p.forced or id(p) in forced_ids or p.pinned \
                    or getattr(p, "marks", ()) or p.row in mark_rows:
                continue
            rec = (kept_out_by(p, keep_out, facts.texts, targets, tail=tail)
                   if keep_out else None)
            if rec is None and stamp_why:
                rec = _stamp_refused(p, stamp_why, facts.texts, targets)
            if rec is None:
                continue
            not_timed_recs.append(dict(rec, row=p.row, dropped=True, pc=p.pc,
                                       kind=p.kind, round=0))
            nt_ids.add(id(p))
            if not any(q is p for q in skip_pts):
                skip_pts.append(p)
    degrade_dropped = []
    for row, rec in sorted((not_timed or {}).items()):
        p = next((q for q in points if q.row == row
                  and q.kind == rec.get("kind")), None)
        if p is None or p.kind in (select_mod.ALWAYS_KINDS + (SASS_BLOCK, MARK,
                                                              BRACKET)) \
                or p.forced or id(p) in forced_ids or p.pinned \
                or getattr(p, "marks", ()) or p.row in mark_rows:
            raise KtimeError(
                "ktime_sched_verify",
                f"ktime was asked to leave the {rec.get('kind')} point at "
                f"{row_ref(row)} untimed, and "
                + ("no such point exists" if p is None else
                   "that point is never dropped (the entry, an exit, or a "
                   "point the caller named)"),
                {"reason": "not_timed_unplannable", "row": row,
                 "kind": rec.get("kind")})
        not_timed_recs.append(dict(rec, row=row, dropped=True, pc=p.pc,
                                   kind=p.kind))
        nt_ids.add(id(p))
        degrade_dropped.append((p, rec))
        if not any(q is p for q in skip_pts):
            skip_pts.append(p)
    for p in skip_pts:
        if id(p) not in nt_ids:
            skipped_sel.append({"pid": None, "row": p.row, "pc": p.pc,
                                "kind": p.kind, "why": "skipped by request"})
        points[:] = [q for q in points if q is not p]
        if claimed.get(p.row) is p:
            claimed.pop(p.row)
        rider = rider_of(p)
        if rider is not None and any(q is rider for q in points):
            # The wait a span rode beside is gone: the row is the span's.
            claimed[p.row] = rider
        drop_extra(p)

    forced_pts: List[Point] = []
    for s_ in sel.force:
        p = select_mod.resolve_point(s_, points, facts.addrs, n,
                                     "points.force")
        p.forced = True
        if not any(q is p for q in forced_pts):
            forced_pts.append(p)

    # Marks go after every point exists and before any filter; filters keep every
    # point a mark landed on.
    mark_pts = _place_marks(facts, sel, add, claimed, blocked, call_dead,
                            mark_recs)

    dropped_kind = []
    if tuple(sel.kinds) != POINT_KINDS:
        keep = []
        for p in points:
            # A pinned anchor survives its kind's filter, as a forced point does.
            asked = (p.kind in sel.kinds or p.forced or is_extra(p)
                     or p.kind in NAMED_KINDS)
            if asked or p.marks:
                # Kept only for the mark on it.
                p.mark_host = p.mark_host or not asked
                keep.append(p)
            else:
                dropped_kind.append({"row": p.row, "pc": p.pc,
                                     "kind": p.kind,
                                     "why": "kind not in points.kinds"})
                claimed.pop(p.row, None)
        points[:] = keep

    warnings += sel_notes
    for rec in block_records:
        if not rec["timed"]:
            rows = (f" ({rows_ref(rec['first_row'], rec['last_row'])})"
                    if "first_row" in rec else "")
            warnings.append(f"SASS {rec['label']}{rows} is not timed: "
                            f"{rec['why']}")
    for i in sorted(mark_recs):
        rec = mark_recs[i]
        if rec.get("timed"):
            continue
        at = (f" ({rows_ref(rec['first_row'], rec['last_row'])})"
              if "first_row" in rec else f" ({row_ref(rec['row'])})"
              if "row" in rec else "")
        warnings.append(f"{rec['kind']} \"{rec['name']}\"{at} is not "
                        f"timed: {rec['why']}")
    skipped = sum(1 for i in range(n) if i not in facts.reachable_rows)
    if skipped:
        warnings.append(
            f"{skipped} row(s) are unreachable from #1 (trailing padding "
            "or dead code) and got no point: a capture there cannot fire")
    if dead_trap:
        warnings.append(f"rows {rows_list(sorted(dead_trap))} got no point: {TRAP_STAMP_WHY}")
    dead = sorted(r for r in call_dead - set(sys_rows) if facts.ctrl[r][4])
    if dead:
        warnings.append(
            f"rows {rows_list(dead)} wait right at a CALL or at its return point and "
            "got no point: a stamp there would sit between the CALL and "
            "the row the RET comes back to, and never run")
    sys_dead = sorted(r for r in sys_rows if facts.ctrl[r][4])
    if sys_dead:
        warnings.append(
            f"rows {rows_list(sys_dead)} call a system routine (printf, assert) and "
            f"wait there; they get no point: a post stamp after the CALL "
            f"would time the routine itself, not a wait of this function")
    if gather:
        warnings.append(
            f"rows {rows_list(sorted(gather))} gather a warp right before an EXIT (the "
            "WARPSYNC.COLLECTIVE of a __syncwarp() that ends the kernel) and got no point: a stamp "
            "there would run for some of the lanes only")
    body_waits = sorted(r for r in body - outside - call_dead if facts.ctrl[r][4]
                        or facts.roots[r] in _BAR_ROOTS or facts.roots[r] in _WGMMA_SYNC_ROOTS)
    if entry_in_body:
        warnings.append(
            f"the block range's first row {row_ref(entry_row)} is inside a collective region and "
            "keeps its entry point, as before: its stamp may run for some lanes only, or more "
            "than once a warp, so start the range before the WARPSYNC.COLLECTIVE")
    if body_waits:
        warnings.append(
            f"rows {rows_list(body_waits)} wait inside a collective region (a "
            "WARPSYNC.COLLECTIVE up to its ENDCOLLECTIVE) and got no point: a stamp there may "
            "run for some lanes only, or more than once a warp")
    inside = sorted(r for r in blocked - call_dead - gather - body - outside
                    if facts.ctrl[r][4] or facts.roots[r] in _BAR_ROOTS)
    if inside:
        warnings.append(
            f"rows {rows_list(inside)} wait inside an mbarrier spin loop (or are its "
            "peeled try's branch) and got no point of their own: ktime keeps "
            "the loop body untouched, and the mbar_wait bracket outside "
            "the loop measures the whole wait")

    # The class filter. Anchors added above are region points the first pass missed.
    for p in points:
        if not p.classes and p.kind not in select_mod.ALWAYS_KINDS:
            p.classes = classes_mod.point_classes(facts, p, table, branch)
    dropped_class = []
    unmatched = [c for c in sel.classes if c not in present]
    # Types: producer opcodes present before any filter, and patterns matching none.
    ops_present = sorted({_producer_opcode(pr) for p in points
                          for pr in p.producers} - {""})
    ops_unmatched = [g for g in sel.opcodes
                     if not any(select_mod.opcode_matches(o, (g,))
                                for o in ops_present)]
    # The waits points.opcode_rule "own" left out that only another producer
    # matched, each with its selection.opcode_dropped entry. Those "any" would not time either
    # (outside every section or the block range's window) are pruned after the sections filter.
    own_left: List[Tuple[Point, dict]] = []
    if sel.classes or sel.opcodes:
        want = set(sel.classes)
        why_drop = ("class not in points.classes" if not sel.opcodes else
                    "no producer opcode matches points.opcodes"
                    if not sel.classes else
                    "neither a class in points.classes nor a producer "
                    "opcode in points.opcodes")
        keep = []
        for p in points:
            pick = opcode_pick(p, sel.opcodes, sel.opcode_rule) if sel.opcodes else None
            p.selected_by = selected_by_text(pick) if pick is not None else None
            # Entry and exit always stay; an explicit request beats a filter. With
            # both lists a point stays when it matches either.
            asked = (p.kind in select_mod.ALWAYS_KINDS
                     or want & set(p.classes)
                     or pick is not None
                     or p.forced or is_extra(p) or p.kind in NAMED_KINDS)
            if asked or p.marks:
                # Kept only for the mark on it.
                p.mark_host = p.mark_host or not asked
                keep.append(p)
            else:
                why = why_drop
                other = (opcode_pick(p, sel.opcodes, "any")
                         if sel.opcodes and sel.opcode_rule != "any" else None)
                if other is not None:
                    left = left_out_record(p, other)
                    own_left.append((p, left))
                    why = (left["why"] if not sel.classes
                           else "class not in points.classes; " + left["why"])
                dropped_class.append({"row": p.row, "pc": p.pc,
                                      "kind": p.kind,
                                      "classes": list(p.classes),
                                      "why": why})
                claimed.pop(p.row, None)
        points[:] = keep
        if ops_unmatched:
            # A note, never a refusal (as with classes).
            warnings.append(
                f"points.opcodes names {ops_unmatched}: no producer of this "
                "function matches " + ("that pattern" if len(ops_unmatched)
                                       == 1 else "those patterns")
                + "; the producer opcodes present are "
                + (", ".join(ops_present[:24]) or "none")
                + (f" (+{len(ops_present) - 24} more)"
                   if len(ops_present) > 24 else ""))
        if unmatched:
            # A note, never a refusal: this kernel just has no such wait.
            warnings.append(
                f"points.classes names {unmatched}: no point of this "
                "function is in " + ("that class" if len(unmatched) == 1
                                     else "those classes")
                + "; the classes present are "
                + (", ".join(present) or "none"))
    # Profiled sections: only points whose clock reads attach to rows inside a section
    # are timed; entry and exits stay. A named row outside refuses; others are listed with
    # the reason. Runs before producer stamps so none lands outside either.
    inside = None
    dropped_section: List[dict] = []
    section_recs: List[dict] = []

    def outside_rows(p: Point) -> List[int]:
        """The rows of ``p``'s clock reads outside every section (none without sections)."""
        rows = {p.row} | set(p.span or ()) | set(p.post_rows or ())
        return sorted(r for r in rows if inside is not None and r not in inside)

    def in_window(p: Point) -> bool:
        """``p`` and its span lie inside the block range's window, or there is none."""
        return window is None or (window[0] <= p.row < window[1] and all(
            window[0] <= r < window[1] for r in (p.span or ())))

    if sel.sections:
        spans_ = select_mod.resolve_sections(sel.sections, facts.addrs,
                                             facts.labels, n)
        inside = frozenset(r for lo, hi in spans_ for r in range(lo, hi + 1))
        sec_text = ", ".join(rows_ref(lo, hi) for lo, hi in spans_)
        for what, named in (("points.force", forced_pts),
                            ("points.anchors.pcs",
                             [p for p in extra_anchors if p.pinned])):
            for p in named:
                bad = outside_rows(p)
                if bad and p.kind not in select_mod.ALWAYS_KINDS:
                    raise KtimeError(
                        "ktime_selection",
                        f"{what} names the {p.kind} at {p.pc} "
                        f"({row_ref(p.row)}), outside every section of "
                        f"points.sections ({sec_text}); widen a section to "
                        f"hold {row_ref(bad[0])}, or drop it from {what}",
                        {"row": p.row, "sections": [list(x) for x in spans_]})
        named_recs = list(bracket_pts) + list(mark_pts)
        named_out: List[str] = []
        keep = []
        for p in points:
            bad = outside_rows(p)
            if p.kind in select_mod.ALWAYS_KINDS or not bad:
                keep.append(p)
                continue
            why = (f"outside every section (points.sections): its clock "
                   f"would sit at {row_ref(bad[0])}")
            dropped_section.append({"row": p.row, "pc": p.pc,
                                    "kind": p.kind, "why": why})
            if claimed.get(p.row) is p:
                claimed.pop(p.row)
            drop_extra(p)
            for rec, q in named_recs:
                if q is p and rec.get("timed"):
                    rec["timed"] = False
                    rec["why"] = why
                    named_out.append(f"{rec.get('kind', 'mark')} "
                                     f"\"{rec.get('name')}\"")
            for rec in block_records:
                if (rec.get("timed") and rec.get("first_row") == p.row
                        and p.kind == SASS_BLOCK):
                    rec["timed"] = False
                    rec["why"] = why
                    named_out.append(f"SASS {rec.get('label', 'block')}")
        points[:] = keep
        counts = [sum(1 for p in points
                      if p.kind not in select_mod.ALWAYS_KINDS
                      and lo <= p.row <= hi) for lo, hi in spans_]
        names = {select_mod.resolve_sections((sec,), facts.addrs,
                                             facts.labels, n)[0]: sec.name
                 for sec in sel.sections if sec.name is not None}
        for (lo, hi), c in zip(spans_, counts):
            rec = {"first_row": lo, "last_row": hi,
                   "first_pc": facts.origin(lo), "last_pc": facts.origin(hi),
                   "rows": rows_ref(lo, hi), "points": c}
            if (lo, hi) in names:
                rec["name"] = names[(lo, hi)]
            section_recs.append(rec)
        gaps, r = [], 0
        while r < n:
            if r in inside:
                r += 1
                continue
            start = r
            while r < n and r not in inside:
                r += 1
            gaps.append(rows_ref(start, r - 1))
        empty = [rec["rows"] for rec in section_recs if not rec["points"]]
        warnings.append(
            f"points.sections: {len(spans_)} section(s) ({sec_text}); "
            f"{len(dropped_section)} point(s) outside them are not timed"
            + (f" ({rows_list(sorted(d['row'] for d in dropped_section))})"
               if dropped_section else "")
            + (f"; not timed by name: {', '.join(named_out)}"
               if named_out else "")
            + "; the entry and the exits stay (the record's frame)"
            + (f"; no point inside {', '.join(empty)}" if empty else ""))
        section_gaps = ", ".join(gaps)
    # Only a wait "any" would time counts as one "own" left out; the others keep
    # their skipped reason, which says why "own" dropped them, but no opcode_dropped entry.
    opcode_dropped = [left for p, left in own_left if not outside_rows(p) and in_window(p)]
    if opcode_dropped:
        warnings.append(own_rule_warning(sel.opcodes, opcode_dropped))

    # Shared arrival, settled on the surviving points: a wait the filters dropped
    # leaves the span its own stamp.
    targets = facts.branch_target_rows()
    live = {id(p) for p in points}
    arrival: Dict[int, tuple] = {}  # id(span) -> (wait, shared)
    for p in points:
        host = span_host.get(id(p))
        if host is None or id(host) not in live:
            continue
        # A scoreboard or BAR wait on a branch-target row is timed after the row, so its
        # arrival is not the span's entry; an mbarrier wait's pre sits before the loop head.
        shared = host.kind == "mbar_wait" or p.span[0] not in targets
        arrival[id(p)] = (host, shared)
        name = _span_name(p)
        if shared:
            p.shares_arrival = host.shares_arrival = True
            p.note = add_note(
                p.note, f"it starts on the {host.kind} at {host.pc}: its "
                f"entry stamp is that wait's arrival (pre) stamp, one clock "
                f"read, and the wait stays a wait point")
            host.note = add_note(
                host.note, f"{name} starts here: its entry stamp is this "
                f"wait's arrival stamp")
        else:
            p.note = add_note(
                p.note, f"the {host.kind} at {host.pc} on its first row "
                f"stays a wait point of its own: a branch lands on the row, "
                f"so the wait is timed after it and the span keeps its own "
                f"entry stamp")
    # Producer stamps go only on points that survived every filter.
    if latency not in LATENCY_MODES:
        raise KtimeError("ktime_selection",
                         f"latency must be one of {list(LATENCY_MODES)}, "
                         f"not {latency!r}", {"option": "latency"})
    dropped_asked: List[dict] = []
    if latency != LATENCY_EXPOSED:
        # total-global: only a global-load producer is stamped.
        warnings.extend(assign_producer_stamps(
            facts, points, blocked, only=LATENCY_PRODUCER_CLASSES[latency],
            table=table, inside=inside, block_only=producer_block,
            stamp_dropped=stamp_dropped))
        if producer_block:
            # A wait an earlier round's degrade dropped
            # whole is still listed in selection.latency when the mode asks its producer.
            classes = LATENCY_PRODUCER_CLASSES[latency]
            dropped_asked = [{"row": p.row, "pc": p.pc, "why": rec.get("why")}
                             for p, rec in degrade_dropped
                             if _asks_producer(facts, p, classes, table)]
        if stamp_why or keep_out:
            # A producer stamp is a clock read right after its producer, so the stamp rule reads
            # that slot too (a load just above a TRY_ALLOC,
            # waited on past ptxas's retry loop), and a twin's window keeps it out by kept_out_by's
            # rule for a stamp after a row (where the waiver would refuse it). The wait
            # stays timed without it. The ring's producer sample (producer_ring_row) is a
            # clock read after its own row, so the same rule withdraws it.
            def refused(prow):
                said = stamp_why([prow + 1]) if stamp_why else None
                if said is None and keep_out and prow in keep_out and prow + 1 in keep_out:
                    said = keep_out[prow]["why"]
                return said

            for p in points:
                prow = p.producer_row
                said = refused(prow) if prow is not None else None
                if said is not None:
                    # the stamp withdrawn is the one after the producer row, not the wait's own
                    p.producer_row, p.producer_evidence = None, False
                    p.note = add_note(p.note, f"producer stamp after {row_ref(prow)} withdrawn, the "
                                              f"wait stays timed: {said}")
                    warnings.append(f"point at {row_ref(p.row)} ({p.pc}): its producer stamp after "
                                    f"{row_ref(prow)} is withdrawn, {said}")
                ring = p.producer_ring_row
                said = refused(ring) if ring is not None else None
                if said is not None:
                    p.producer_ring_row = None
                    p.note = add_note(p.note, f"ring producer sample after {row_ref(ring)} "
                                              f"withdrawn, the wait stays timed: {said}")

    partial = facts.divergent_rows | _skipped_before_warpsync(facts)
    for p in points:
        p.partial_stamp = any(row in partial for row in (p.row, p.producer_row, *p.post_rows, *(p.span or ())))
    if window is not None:
        points[:] = [p for p in points if in_window(p)]
    _rank(facts, points)
    # Forced points rank far above any natural score, so capacity rules reach them last.
    for p in points:
        if p.forced:
            p.rank += select_mod.FORCED_RANK
    points.sort(key=lambda p: (-p.rank, p.row))
    _mark_anchors(points, facts, top_waits=sel.anchors.top_waits)
    for p in extra_anchors:
        p.anchor = True
    select_mod.prioritize(points, sel, len(facts.texts) if window is None else window[1],
                          first_row=0 if window is None else window[0])
    points.sort(key=lambda p: (-p.rank, p.row))
    for pid, p in enumerate(points):
        p.pid = pid
    for rec in skipped_sel + dropped_kind + dropped_class + dropped_section:
        rec.pop("pid", None)
    record = {}

    def host_fields(rec: dict, p: Point) -> None:
        got = arrival.get(id(p))
        if got is not None:
            rec["host"] = got[0].kind
            rec["shares_arrival"] = got[1]

    if not sel.is_default():
        record = {
            "request": sel.request(),
            "skipped": (skipped_sel + dropped_kind + dropped_class
                        + dropped_section),
            "forced": [{"pid": p.pid, "row": p.row, "pc": p.pc,
                        "kind": p.kind} for p in forced_pts],
            "anchors_added": sorted(p.pc for p in extra_anchors),
        }
        if sel.classes:
            record["classes_present"] = present
            record["classes_unmatched"] = unmatched
        if sel.opcodes:
            record["opcodes_present"] = ops_present
            record["opcodes_unmatched"] = ops_unmatched
            record["opcode_dropped"] = opcode_dropped
        if section_recs:
            # Every section and every row no section holds: no silent gap.
            record["sections"] = section_recs
            record["sections_outside"] = section_gaps
        if block_records:
            for rec in block_records:
                if "first_row" not in rec:
                    continue  # a declared block with no span
                q = next((p for p in points if p.kind == SASS_BLOCK
                          and p.row == rec["first_row"]), None)
                if q is not None:
                    rec["pid"] = q.pid
                    host_fields(rec, q)
                elif rec["timed"]:
                    # A later filter (points.skip) removed it.
                    rec["timed"] = False
                    rec["why"] = "skipped by request"
            record["sass_blocks"] = block_records
        if mark_recs:
            # Every mark and bracket in request order, with its point's number.
            live = {id(p) for p in points}
            for rec, p in list(bracket_pts) + list(mark_pts):
                if id(p) in live:
                    rec["pid"] = p.pid
                    if rec.get("kind") == BRACKET:
                        host_fields(rec, p)
                elif rec.get("timed"):
                    rec["timed"] = False
                    rec["why"] = "skipped by request"
            record["marks"] = [mark_recs[i] for i in sorted(mark_recs)]
    return PointPlan(facts=facts, points=points, warnings=warnings,
                     selection=record, section_rows=inside,
                     not_timed=not_timed_recs, dropped_asked=dropped_asked,
                     unentered=[{"kind": kind, "row": row, "pc": facts.origin(row)}
                                for kind, row in dead_pre if kind not in NAMED_KINDS])


# Kinds whose wait can carry a producer stamp. An mbarrier wait's producers are arrive
# sites, often in another warp, so it gets none.
_PRODUCER_STAMP_KINDS = ("sb_wait", "bar")


def _producer_opcode(pr) -> str:
    """A producer's printed opcode, predicate dropped (``@P0 LDG.E.128 R4`` -> ``LDG.E.128``)."""
    parts = str(pr.text or "").split()
    if not parts:
        return ""
    op = parts[1] if parts[0].startswith("@") and len(parts) > 1 else parts[0]
    return op.rstrip(",;")


def _guard_of(text: str) -> Optional[str]:
    """A row's guard as printed (``@P0``, ``@!UP1``), or None when it always runs (none, @PT,
    @UPT, as attribute.py reads them)."""
    m = re.match(r"\s*(@!?U?P(?:T|\d+))\s", str(text or ""))
    return None if m is None or m.group(1) in ("@PT", "@UPT") else m.group(1)


def _no_stamp(p: Point, notes: List[str], why: str) -> None:
    """Record that wait ``p`` gets no producer stamp, and why (its note, latency.points, a
    plan warning)."""
    notes.append(f"point at {row_ref(p.row)} ({p.pc}): no producer stamp, {why}")
    p.note = add_note(p.note, f"no producer stamp: {why}")
    p.producer_why = why


def _stamp_dropped_why(rec: dict) -> str:
    """Why a wait has no producer stamp after a round dropped it, from the
    degrade record's reason."""
    reason = str(rec.get("why") or "").strip()
    if not reason:
        return "a gate refused its row"
    return (f"the scheduler of record refused its row ({reason}), so the build dropped the "
            f"stamp and kept the exposed wait")


def _window_why(window, rec: dict) -> str:
    """Why a wait has no producer stamp when its producer row lies in the window of a pair an
    earlier round refused on another wait's held stamp: a stamp there
    would be refused alike. Without a recorded reason the parenthesis goes."""
    a, b = window
    reason = str(rec.get("why") or "").strip()
    return (f"the scheduler of record refused a producer stamp between {row_ref(a)} and "
            f"{row_ref(b)}{f' ({reason})' if reason else ''}, where its producer sits, so the "
            f"build kept its exposed wait")


def _in_refused_window(row: int, stamp_dropped) -> Optional[tuple]:
    """``(window, record)`` of the first dropped stamp whose refused pair spans the gap behind
    producer row ``row`` (``a <= row < b``: the held CS2R would sit right after it), or None."""
    for rec in (stamp_dropped or {}).values():
        w = rec.get("window")
        if w and w[0] <= row < w[1]:
            return tuple(w), rec
    return None


def _armed_classes(facts: FunctionFacts, p: Point, table) -> List[str]:
    """The classes of the producers armed on wait ``p``'s wait bits."""
    return [classes_mod.root_class(facts.roots[pr.row], table) for pr in p.producers
            if pr.barrier in p.wait_bits and pr.barrier >= 0]


def _asks_producer(facts: FunctionFacts, p: Point, only, table) -> bool:
    """Does a latency mode that stamps producers of the classes ``only`` (None: any class) ask
    wait ``p``'s producer? The rule assign_producer_stamps sets ``producer_asked`` by."""
    if p.kind not in _PRODUCER_STAMP_KINDS or not p.wait_bits:
        return False
    if only is None:
        return True
    if table is None:
        table = classes_mod.class_table(facts.arch)
    return any(c in only for c in _armed_classes(facts, p, table))


# The opcode rule.
# Which producers of a wait points.opcodes reads, by the case that names them:
#   "arrive"     an mbarrier wait's arrives on its barrier (attribute.mbar_producers);
#   "no_arrive"  an mbarrier wait with no arrive found: all of its producers, so a wait the
#                analysis cannot explain keeps the older rule;
#   "proven"     a scoreboard or BAR wait's producers proven to arm one of the scoreboards it
#                waits on (Producer.write_completion True);
#   "may"        that wait's producers of a scoreboard none is proven to arm: all of them;
#   "other"      any other point: all of its producers (attribution gives none today);
#   "any"        points.opcode_rule "any": every point's producers, all of them.
# "Proven" is decided per scoreboard: a proven LDC on one scoreboard does
# not hide a guarded LDG that alone arms another. A loop's own re-arm (below the wait, over the
# back edge) is never proven, so it is read only when its scoreboard has no proven producer.

def own_producers(p: Point) -> list:
    """The producers of ``p`` that points.opcode_rule "own" reads, in the point's order."""
    prods = list(p.producers)
    if p.kind == "mbar_wait":
        arrives = [pr for pr in prods if pr.barrier == attribute.NO_BARRIER]
        return arrives or prods
    if p.kind in ("sb_wait", "bar"):
        proven_on = {pr.barrier for pr in prods if pr.write_completion is True}
        return [pr for pr in prods
                if pr.write_completion is True or pr.barrier not in proven_on]
    return prods


def own_case(p: Point, pr) -> str:
    """The case (above) under which "own" reads ``pr``, one of ``own_producers(p)``."""
    if p.kind == "mbar_wait":
        return "arrive" if pr.barrier == attribute.NO_BARRIER else "no_arrive"
    if p.kind in ("sb_wait", "bar") and pr.barrier >= 0:
        return "proven" if pr.write_completion is True else "may"
    return "other"          # (a producer with no scoreboard: the sentences name none)


@dataclass(frozen=True)
class OpcodePick:
    """Why points.opcodes selects a wait: the first pattern in request order that matches one of
    the producers the rule reads, the first such producer in the point's list, and the case."""
    pattern: str
    producer: object
    case: str


def opcode_pick(p: Point, patterns, rule: str) -> Optional[OpcodePick]:
    """How ``patterns`` select ``p`` under ``rule`` (``model.OPCODE_RULES``), or None."""
    prods = list(p.producers) if rule == "any" else own_producers(p)
    for pat in patterns:
        for pr in prods:
            if select_mod.opcode_matches(_producer_opcode(pr), (pat,)):
                return OpcodePick(pat, pr, "any" if rule == "any" else own_case(p, pr))
    return None


# The per-point line (Point.selected_by), one sentence a case; {b} is the producer's scoreboard.
_SELECTED_BY = {
    "arrive": "arrives on the mbarrier this wait waits on",
    "proven": "is proven to arm scoreboard {b}, which this wait waits on",
    "may": "may arm scoreboard {b}, which this wait waits on, and no producer of that "
           "scoreboard is proven to arm it",
    "any": "is one of this wait's producers",
    "no_arrive": "is one of this wait's producers, and no arrive on its mbarrier was found",
}


def selected_by_text(pick: OpcodePick) -> str:
    """The sentence naming the pattern and producer that selected a wait. A case the sentences
    above do not name ("other") takes the one template, which says only what holds of any."""
    pr = pick.producer
    words = _SELECTED_BY.get(pick.case)
    if words is not None:
        words = words.format(b=pr.barrier)
        return f"points.opcodes {pick.pattern}: row {row_ref(pr.row)} ({pr.text}) {words}"
    return (f"selected by points.opcodes {pick.pattern} through producer row {row_ref(pr.row)} "
            f"({pr.text}): one of its producers")


# Why "own" left out a wait that "any" keeps. Only an mbarrier wait with an arrive, and a
# scoreboard or BAR wait with a scoreboard that has a proven producer, read fewer producers
# than "any", so the wait's kind names the reason; the two reasons, in the warning's order.
_MBAR_WHY = ("an mbarrier wait counts only the arrives on its barrier, not the scoreboard "
             "producers of its TRYWAIT")
_SCOREBOARD_WHY = ("a scoreboard or BAR wait counts, on each scoreboard with a producer proven "
                   "to arm it, only such producers, not those that may arm it")
_WHY_ORDER = (_MBAR_WHY, _SCOREBOARD_WHY)
_LEFT_OUT_WHY = {"mbar_wait": _MBAR_WHY, "sb_wait": _SCOREBOARD_WHY, "bar": _SCOREBOARD_WHY}
_LEFT_OUT_UNNAMED = "only a producer other than its own matches points.opcodes"


def left_out_record(p: Point, other: OpcodePick) -> dict:
    """selection.opcode_dropped's entry for a wait "own" left out and "any" keeps through
    ``other``: the wait, the pattern and producer that matched, and why that producer does not
    count."""
    pr = other.producer
    return {"row": p.row, "pc": p.pc, "kind": p.kind, "pattern": other.pattern,
            "producer": pr.text, "producer_row": pr.row, "producer_pc": pr.pc,
            "why": _LEFT_OUT_WHY.get(p.kind, _LEFT_OUT_UNNAMED)}


def own_rule_warning(patterns, dropped: Sequence[dict]) -> str:
    """The one warning when "own" left out waits that "any" keeps (``dropped``:
    selection.opcode_dropped). It names each reason that holds of some left-out wait, in a fixed
    order; when some wait has neither reason it takes the shorter sentence, which names none."""
    whys = {d["why"] for d in dropped}
    if whys <= set(_WHY_ORDER):
        why = "; ".join(w for w in _WHY_ORDER if w in whys)
        return (f"points.opcodes {list(patterns)} selected waits by their own producers and left "
                f"out {len(dropped)} wait point(s) that only another producer matched "
                f"(rows {rows_list(sorted({d['row'] for d in dropped}))}): {why}; "
                "selection.opcode_dropped (and the summary_only reply's opcode_dropped) names "
                "each one's matching producer, and points.opcode_rule: \"any\" keeps a wait "
                "whenever any of its producers matches")
    return (f"points.opcodes {list(patterns)} left out {len(dropped)} wait point(s) at "
            f"rows {rows_list(sorted({d['row'] for d in dropped}))} that only a producer other "
            "than their own matched (selection.opcode_dropped says which); "
            "points.opcode_rule: \"any\" keeps them")


def assign_producer_stamps(facts: FunctionFacts, points: Sequence[Point],
                           blocked=frozenset(), only=None,
                           table=None, inside=None,
                           block_only: bool = False, stamp_dropped=None) -> List[str]:
    """Name, per scoreboard wait, the row its producer stamp follows, -> notes.

    The stamp is a clock read right after the producer, so post minus it is the wait's
    issue-to-consume latency. Among producers arming a waited bit and sitting before the
    waiting row, take the last that dominates the wait and that the wait post-dominates
    (both homes then hold the same last firing); else the last dominating one, else the
    last at all, both marked as evidence (a loop rerunning the producer and leaving before
    the wait leaves a producer stamp later than the wait). A loop-carried arm is never
    stamped under "last".

    The ring pairs a producer sample with the next firing, so ``producer_ring_row`` may
    be a loop-carried producer in the wait's innermost loop. ``only`` (total-global): the
    producer classes that may be stamped. ``inside``: producers outside the profiled
    sections get no stamp.

    ``block_only`` (capture_mode 'direct'): the stamp is held in a register from the
    producer to the wait's post store, so only an unguarded producer in the wait's own basic
    block is stamped. Every pass that runs the wait then ran that producer just before it, with
    no branch or CALL between (both end a block), so the held clock is never a stale one.

    ``stamp_dropped`` ({row: record}): waits whose held producer stamp the scheduler of
    record refused in an earlier build; each gets none and keeps its exposed wait.
    """
    cfgm = cfg_module()
    if only is not None and table is None:
        table = classes_mod.class_table(facts.arch)
    notes: List[str] = []
    loop_of = getattr(facts, "loop_header_row", None) or []

    def same_loop(a: int, b: int) -> bool:
        if a >= len(loop_of) or b >= len(loop_of):
            return False
        return loop_of[a] is not None and loop_of[a] == loop_of[b]

    for p in points:
        if p.kind not in _PRODUCER_STAMP_KINDS or not p.wait_bits:
            continue
        x = p.row
        others: List[str] = []
        if only is not None:
            kinds_of = _armed_classes(facts, p, table)
            if not any(c in only for c in kinds_of):
                continue  # not asked for: exposed only, silently
            others = sorted({c for c in kinds_of if c not in only})
        p.producer_asked = True
        dropped = (stamp_dropped or {}).get(p.row)
        if dropped is not None and dropped.get("kind") == p.kind:
            _no_stamp(p, notes, _stamp_dropped_why(dropped))
            continue
        usable = [pr for pr in p.producers
                  if pr.barrier in p.wait_bits and pr.barrier >= 0
                  and (only is None or classes_mod.root_class(
                      facts.roots[pr.row], table) in only)
                  and pr.row not in blocked
                  and pr.row in facts.reachable_rows
                  and facts.roots[pr.row] not in _CALL_ROOTS
                  and facts.roots[pr.row] not in ("BRA", "BRX", "JMP", "JMX",
                                                   "EXIT", "BSYNC", "KILL",
                                                   "BREAK")]
        cut = [pr for pr in usable if inside is not None and pr.row not in inside]
        usable = [pr for pr in usable if pr not in cut]
        cands = [pr for pr in usable if pr.row < x]
        carried = [pr for pr in usable if pr.row > x and same_loop(pr.row, x)]
        if carried:
            p.producer_ring_row = max(carried, key=lambda pr: pr.row).row
        if not cands:
            later = [pr for pr in p.producers
                     if pr.barrier in p.wait_bits and pr.row >= x
                     and (only is None or classes_mod.root_class(
                         facts.roots[pr.row], table) in only)]
            why = (f"its producer at {row_ref(cut[-1].row)} is outside "
                   f"every section (points.sections)" if cut and not carried
                   else "its only producer(s) sit after the waiting row (a "
                   "loop-carried arm)" if later else
                   "no producer row is known for its wait bits")
            if carried:
                why += (f", and the ring records it after "
                        f"{row_ref(p.producer_ring_row)} and pairs it with "
                        f"the next firing")
            _no_stamp(p, notes, why)
            continue
        xb = facts.cfg.block_of[x]
        dom = [pr for pr in cands
               if cfgm.dominates(facts.idoms, facts.cfg.block_of[pr.row], xb)]
        # Producer before the wait on every path and the wait after it on every path: both
        # homes keep the same last firing.
        both = [pr for pr in dom
                if cfgm.dominates(facts.ipdoms, xb, facts.cfg.block_of[pr.row])]
        pick = max(both or dom or cands, key=lambda pr: pr.row)
        if block_only:
            # The rows from a producer in the wait's block to the wait are one straight line,
            # so the last producer before the wait is in the block whenever one is.
            if facts.cfg.block_of[pick.row] != xb:
                _no_stamp(p, notes, f"its producer at {row_ref(pick.row)} is not in the "
                                    f"wait's basic block, and capture_mode 'direct' holds a "
                                    f"producer stamp only within one block")
                continue
            guard = _guard_of(facts.texts[pick.row])
            if guard is not None:
                _no_stamp(p, notes, f"its producer at {row_ref(pick.row)} is guarded "
                                    f"({guard}), and ktime's clock read after it would also "
                                    f"fire on a pass where it did not issue")
                continue
        hit = _in_refused_window(pick.row, stamp_dropped)
        if hit is not None:
            # A held stamp behind this producer would sit in a gap an earlier round's
            # refusal named, so the rebuild never places one there (no cascade of rounds).
            _no_stamp(p, notes, _window_why(*hit))
            continue
        p.producer_row = pick.row
        p.producer_evidence = not both
        if same_loop(pick.row, x) or not carried:
            # The ring follows the same producer unless only a loop-carried arm is in the loop.
            p.producer_ring_row = pick.row
        if not both:
            why = ("is in another block and does not dominate the wait"
                   if not dom else
                   "is in another block the wait does not post-dominate: a "
                   "path runs the producer again without reaching the wait, "
                   "and the report drops a warp whose producer stamp is "
                   "later than its wait")
            notes.append(
                f"point at {row_ref(x)} ({p.pc}): its producer stamp "
                f"follows {row_ref(pick.row)} ({pick.pc}), which {why}: the "
                f"total latency is evidence, not proof, that this row fed "
                f"the wait")
            p.note = add_note(p.note, f"producer stamp after "
                              f"{row_ref(pick.row)} ({pick.pc}): in another "
                              f"block, evidence not proof")
        elif len(cands) > 1:
            p.note = add_note(p.note, f"producer stamp after "
                              f"{row_ref(pick.row)} ({pick.pc}), the last "
                              f"of {len(cands)} producers")
        if others:
            # A mixed wait (LDCU + LDG): the stamp follows the global load.
            p.note = add_note(p.note, "also waits on " + ", ".join(others)
                              + ": hidden includes that")
    return notes


_ARRIVE = re.compile(r"\.(ARV|ARRIVE)\b")
# Kind value before any bonus: entry/exit ride in every shard, region fill at the bottom.
_KIND_BASE = {"entry": 200.0, "exit": 200.0, "mbar_wait": 100.0,
              "sb_wait": 100.0, "bar": 40.0, "region": 10.0,
              # Spans, marks and brackets the caller named outrank every natural point.
              SASS_BLOCK: 300.0, MARK: 300.0, BRACKET: 300.0}

# A producer in the variable-latency set (LDG/LDS/LDSM/MMA/TMA/SYNCS): the waits worth a register.
_VAR_LAT_BONUS = 60.0

# Constant-bank and special-register producers are variable-latency too, at half value.
_SLOW_BONUS = 30.0

_BIT_BONUS = 8.0  # per static wait bit

_DEPTH_BONUS = 25.0  # per enclosing natural loop


def _waits(facts: FunctionFacts, p: Point) -> bool:
    """Does the point wait? A barrier does unless it only arrives (BAR.ARV, WARPGROUP.ARRIVE)."""
    return p.kind in ("sb_wait", "mbar_wait") or (
        p.kind == "bar" and not _ARRIVE.search(facts.texts[p.row]))


def _rank(facts: FunctionFacts, points: Sequence[Point]) -> None:
    for p in points:
        r = _KIND_BASE[p.kind]
        classes = {pr.lat_class for pr in p.producers}
        if p.kind == "bar" and _waits(facts, p):
            # A CTA barrier waits on the CTA's slowest warp, a variable latency, so it ranks as
            # a wait on a load: at bar's base quick mode's one shard dropped it first, and a
            # tiled transpose's 4,900-cycle BAR.SYNC wait went unmeasured.
            r = _KIND_BASE["sb_wait"] + _VAR_LAT_BONUS
        elif classes & attribute.VAR_LAT_CLASSES:
            r += _VAR_LAT_BONUS
        elif classes & attribute.SLOW_CLASSES:
            r += _SLOW_BONUS
        r += _BIT_BONUS * len(p.wait_bits)
        r += _DEPTH_BONUS * facts.loop_depth[p.row]
        p.rank = r


def _mark_anchors(points: Sequence[Point], facts: FunctionFacts, top_waits: int = 3) -> None:
    """Anchors: entry, every exit and the top waits (a barrier that waits too) ride in
    every shard."""
    waits = 0
    for p in points:  # already in rank order
        if p.kind in ("entry", "exit"):
            p.anchor = True
        elif _waits(facts, p) and waits < top_waits:
            p.anchor = True
            waits += 1
