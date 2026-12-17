"""Reference vouching for a partial fill's records (O6).

A record whose whole window is word-identical to a reference window is
NVIDIA's own and hardware-validated: a fixed-latency record depends on the
window alone. An unguarded floor window must match its own origin, the
reference rows its rows came from (``own_rows``), never another place that
holds the same words, and every branch must read what the original's
read (``branches_turned``), since a branch before the window decides whether
the pair runs at all; a guarded one needs positional prefix
identity, and a scoreboard record whole-program identity or a closed prefix
no edge re-enters.

A record is matched by its fields, never by its note's wording: ``rule`` names the record
class, and a scoreboard record's walk fields (sched_constraints.scoreboard_record) name the
barrier walk's rule, hazard kind and note tokens. A scoreboard record without a walk rule or
kind is never vouched, since nothing then says what the walk found.
"""

from __future__ import annotations

import bisect
import collections
import contextlib
import dataclasses
import re

import analyze_deps
import barrier_flow
import verify_barriers as _vbar
import contract_guard
import stall_rows
from analyze_deps import classify_cached
from rsi_core.sass_text import guard_may_skip
from .words import REUSE_MASK


# transfers the CFG does not model (regflow refuses them): no pristine region
_UNMODELED_TRANSFER = frozenset(("CALL", "CALLU", "CALLA", "RET", "RETU",
                                 "LONGJMP"))
_UNMODELED_PREFIXES = ("BRX", "JMX", "JCAL")


def _unmodeled_transfer(root):
    return root in _UNMODELED_TRANSFER or root.startswith(_UNMODELED_PREFIXES)


def _unmodeled_rows(ctx, addrs, metas, lepc):
    """The rows whose transfer the CFG does not model, except each system call
    cfg.proven_syscalls proves (``lepc``: the texts' LEPC spelling): its routine returns to the
    row after it, the CALL's own edge, so the CALL is a row with a known successor."""
    rows = [k for k, meta in enumerate(metas) if _unmodeled_transfer(meta[3])]
    if not rows or lepc is None:
        return rows
    from .cfg import proven_call_rows
    calls = proven_call_rows(ctx, addrs, metas, lepc)
    return [k for k in rows if k not in calls]


def _prefix_back_edges(texts, addrs, metas, lepc=None):
    """Every CFG edge as (last row of source block, first row of target), or
    None when the CFG cannot vouch; proves a prefix is entered in straight line."""
    from .cfg import build_cfg
    ctx = [t.split(";", 1)[0].strip() for t in texts]
    if _unmodeled_rows(ctx, addrs, metas, lepc):
        return None
    if any(meta[3] == "WARPSYNC" and ".COLLECTIVE" in ctx[i]
           for i, meta in enumerate(metas)):
        return None
    st = collections.Counter()
    cfg = build_cfg(ctx, addrs, metas, stats=st)
    if st["bra_unresolved"] or st["term_indirect"] or st["bssy_unresolved"]:
        return None
    edges = [(e - 1, cfg.blocks[v][0])
             for b, (_s, e) in enumerate(cfg.blocks)
             for v, _k in cfg.succ[b]]
    # BSYNC resume edges follow bsync_pairs; before that every reused B0 was a back edge
    return edges


# the barrier walk's rules whose producer-less record is a one-row allocation infeasibility O6
# may grandfather
_ONE_ROW_RULES = frozenset(("S2", "S3", "S5", "S6"))

# the record classes the reference may vouch for: the fixed-latency floors, a read below its
# pair's contract, the barrier walk's scoreboard records and the TRY_ALLOC drain (tryalloc_drain)
_VOUCHED_RULES = frozenset(("raw", "waw", "war", "raw_or_dep", "scoreboard", "contract",
                            "alloc-drain"))
#: the loop-carried floor records (repair's and verify's), which only their loop's own rows
#: (path_rows, partial._loop_paths) vouch for
LOOP_RULES = frozenset(("loop_carried", "raw-loop", "waw-loop", "war-loop"))
#: the fixed-latency floor records a window at the stall cap can still leave short, which
#: drop_vouched never vouches for
_SATURABLE_RULES = frozenset(("raw", "raw_or_dep", "waw", "war", "contract",
                              "alloc-drain")) | LOOP_RULES

# a last row control cannot fall off (BRA.DIV / BRA.CONV can fall through)
_UNCONDITIONAL_END = re.compile(
    r"^(?:EXIT(?:\.[A-Z0-9_]+)*|BRA(?:\.U)?\s+(?:0x[0-9a-fA-F]+|`\([^)]*\)))\s*$")

# the barrier walk's rules a closed reference prefix may vouch for: only the cfg walk's
# S1 and S4 records are facts about paths into their rows
_PREFIX_RULES = frozenset(("S1", "S4"))

# warp-shared state a diverged lane can change under another
_WARP_SHARED = re.compile(r"UR(?:[0-9]+)|UP[0-6]")
# an unscoreboarded S4's tokens for an overwrite at or past its floor, or a held one (a
# source-hold reader has no floor, so only the reference's own window vouches for
# it)
_NOSB_SPACED = frozenset(("floor-met", "held"))


def _vouchable_nosb_s4(rec):
    """An unscoreboarded floor-met or held S4 record the inserted-window rule may vouch: not the
    held overflow summary's, which names only its newest folded row."""
    toks = rec.walk_tokens
    return rec.rule == "scoreboard" and rec.walk_rule == "S4" and \
        rec.walk_kind == "war-nosb" and any(t in _NOSB_SPACED for t in toks) and \
        not ("unsb-overflow" in toks and "held" in toks)


def join_rows(texts, addrs, metas, lepc=None):
    """The program's branch targets and join points, every row that control enters from a row other
    than the one before it, a CALL's return address among them, or None when a transfer may enter a
    row no edge names (cfg.join_rows). A CALL.ABS* or an LEPC must be one of ptxas's system-call
    pairs in the spelling ``lepc`` declares (cfg.proven_syscalls), whose callee returns to the
    call's next row; any other absolute call may have a call target or a return address at any
    row, whatever an LEPC's literal says, so it gives None. With no ``lepc`` (the default) no
    call is proven, so it gives None for a program with a CALL.ABS*, LEPC or ULEPC row, and the
    join points of a program with none, which has no call to prove."""
    from . import cfg as _cfg
    return _cfg.join_rows(texts, addrs, metas, lepc=lepc)


# rows an instrumenter may insert in a window without changing what its producer reads
_INSERTED_WINDOW_ROOTS = frozenset(("CS2R", "CS2UR", "R2UR", "S2UR", "UMOV", "MOV", "NOP"))
_PRED_REG = re.compile(r"U?P[0-6]")
_WINDOW_CONTROL_ROOTS = frozenset((
    "BRA", "EXIT", "BSYNC", "BSSY", "BREAK", "WARPSYNC", "YIELD", "KILL",
    "NANOSLEEP", "BPT", "RTT", "TRAP", "ACQBULK", "BMOV"))


def run_decided(texts, w0, w1, reg=None, metas=None):
    """Does something outside rows ``w0..w1`` decide whether their pair runs? The
    producer's or the consumer's guard, an interior guarded row that writes the pair's register
    ``reg`` (any guarded row, without ``reg`` and ``metas``), or an interior transfer that may go
    either way. The consumer's own transfer reads at issue, and @PT decides nothing."""
    def decides(k):
        t = texts[k].split(";", 1)[0].strip()
        skip = guard_may_skip(t)
        if k in (w0, w1):
            return skip
        if _vbar.opcode_tok(t).split(".", 1)[0].startswith(_TRANSFER_ROOTS):
            return skip or stall_rows.conditional_row(t.split(None, 1)[-1] if t[:1] == "@" else t)
        return skip and (reg is None or metas is None or reg in map(str, metas[k][1]))
    return any(decides(k) for k in range(w0, w1 + 1))


# the roots that move control (stall_rows.conditional_row's transfers), BPT, whose trap ends the
# run just as an EXIT does, and ENDCOLLECTIVE, which may send lanes back to their
# WARPSYNC.COLLECTIVE. The raise fallback's straight line (partial's leaves_line) ends at any of
# them; run_decided counts one only when it is guarded or conditional, as an unguarded
# ENDCOLLECTIVE is not
_TRANSFER_ROOTS = ("BRA", "JMP", "EXIT", "RET", "KILL", "CALL", "BRX", "JMX", "BPT",
                   "ENDCOLLECTIVE")


def _loose_rows(reference, n, addrs, lepc=None):
    """({edited row: reference row} on the rows a run reaches if every call that may return does,
    the same on the rows it reaches if every trap resumes as well), as :func:`own_rows` gives them
    on the reach proof, for drop_vouched's reach_kept rule.

    From KernelBox's row map they come from its one origin map, ``edited`` (each reference row's
    edited row, unfiltered), restricted to the reference rows ``held_if_returns`` and
    ``held_past_traps`` name, so no looser list can name a row the edit's own correspondence does
    not. The map is read only when ``edited`` names no edited row twice, ``rows`` (the strict
    map) is ``edited`` restricted to ``held``, and each held set holds the one before it; else the
    rule keeps nothing. For a whole-program reference in this frame they are the identity on
    cfg.reachable_rows' rows with ``calls_return``, and with ``traps_resume`` as well. A row behind
    a branch over it, or after a call whose callee has no path to a RET, is in neither."""
    x = reference[3] if len(reference) > 3 else None
    if isinstance(x, dict) and "rows" in x:
        nref = len(reference[0])
        edited = list(x.get("edited") or ())
        strict = list(x.get("rows") or ())
        held = [frozenset(x.get(key) or ()) for key in ("held", "held_if_returns",
                                                        "held_past_traps")]
        named = [k for k in edited if k is not None]
        if len(edited) != nref or len(strict) != nref or len(named) != len(set(named)) or \
                not held[0] <= held[1] <= held[2] or \
                strict != [edited[q] if q in held[0] else None for q in range(nref)]:
            return {}, {}
        return tuple({edited[q]: q for q in sorted(h) if 0 <= q < nref and edited[q] is not None}
                     for h in held[1:])
    ra = reference[2] if len(reference) > 2 else [16 * q for q in range(len(reference[0]))]
    if len(reference[0]) != n or list(ra) != list(addrs):
        return {}, {}
    from . import cfg as _cfg
    try:
        calls = _cfg.reachable_rows(list(reference[0]), list(ra), lepc=lepc, calls_return=True)
        traps = _cfg.reachable_rows(list(reference[0]), list(ra), lepc=lepc, calls_return=True,
                                    traps_resume=True)
    except Exception:  # noqa: BLE001 -- fail closed: no row is held
        return {}, {}
    return {k: k for k in range(n) if k in calls}, {k: k for k in range(n) if k in traps}


def _origin_map(reference, n, addrs):
    """(the original program's texts, their pcs, each edited row's original row or None) for rule
    (b)'s test, cfg.control_flow_change, else why there are none, in words. From KernelBox's row
    map they are its ``original`` (the whole pre-edit program, at pc 16 * row) and ``origin``,
    read only when each reference row is the original's row at its pc, word for word, and
    ``edited`` gives it the edited row whose origin that row is, so the test reads the same
    correspondence as the window. For a whole-program reference in this frame they are the
    reference and the identity."""
    rt = [t.split(";", 1)[0].strip() for t in reference[0]]
    ra = list(reference[2]) if len(reference) > 2 else [16 * q for q in range(len(rt))]
    x = reference[3] if len(reference) > 3 else None
    if isinstance(x, dict) and "rows" in x:
        orig, origin, edited = x.get("original"), x.get("origin"), x.get("edited")
        if not all(isinstance(v, (list, tuple)) for v in (orig, origin, edited)) or \
                len(origin) != n or len(edited) != len(rt) or len(ra) != len(rt):
            return "the fill reference's row map holds no whole original program"
        ot = [str(t).split(";", 1)[0].strip() for t in orig]
        for t, a, k in zip(rt, ra, edited):
            if not isinstance(a, int) or a % 16 or not 0 <= a // 16 < len(ot) or \
                    ot[a // 16] != t or not isinstance(k, int) or not 0 <= k < n or \
                    origin[k] != a // 16:
                return "the fill reference's origin map disagrees with its reference rows"
        return ot, [16 * q for q in range(len(ot))], list(origin)
    if len(rt) != n or ra != list(addrs):
        return "the fill reference is not the whole program and has no row map"
    return rt, ra, list(range(n))


def own_rows(reference, n, addrs, lepc=None):
    """{edited row: reference row} of the rows whose reference row is their own origin: the
    reference's fourth element ``{"rows": [...]}``, each reference row's edited row or None for
    none, else, when the reference is the whole program in this frame, the identity on the rows
    a run of it reaches if every proven system call returns (cfg.reachable_rows, which follows the
    return of each system call it proves under ``lepc``, the texts' LEPC spelling), else
    none."""
    ra = reference[2] if len(reference) > 2 else [16 * q for q in range(len(reference[0]))]
    x = reference[3] if len(reference) > 3 else None
    if isinstance(x, dict) and "rows" in x:
        return {k: q for q, k in enumerate(x["rows"] or ()) if k is not None}
    if len(reference[0]) != n or list(ra) != list(addrs):
        return {}
    # the identity holds only the rows a run of the reference reaches if every proven system call
    # returns
    from sass_sched import cfg as _cfg
    try:
        reach = _cfg.reachable_rows([t.split(";", 1)[0].strip() for t in reference[0]], list(ra),
                                    lepc=lepc)
    except Exception:  # noqa: BLE001 -- no proof is no reach
        return {}
    return {k: k for k in sorted(reach) if k < n}


def reference_reach(reference, lepc=None):
    """The reference rows a run reaches, or None when that is unknown: the rows the
    reference's row map ``{"rows": [...]}`` gives an edited row, else, when the reference is the
    whole program from pc 0, the rows cfg.reachable_rows says a run reaches if every proven system
    call returns (``lepc``: the reference texts' LEPC spelling; without it no return is followed).
    Like that reach, it may leave out a row that runs but never holds one that cannot."""
    x = reference[3] if len(reference) > 3 else None
    if isinstance(x, dict) and "rows" in x:
        return frozenset(q for q, k in enumerate(x["rows"] or ()) if k is not None)
    ra = reference[2] if len(reference) > 2 else [16 * q for q in range(len(reference[0]))]
    if list(ra) != [16 * q for q in range(len(ra))]:
        return None
    from sass_sched import cfg as _cfg
    try:
        return frozenset(_cfg.reachable_rows([t.split(";", 1)[0].strip() for t in reference[0]],
                                             list(ra), lepc=lepc))
    except Exception:  # noqa: BLE001 -- no proof is no reach
        return frozenset()


def _target_of(text):
    """(text with its target literal replaced, target) for a row whose trailing
    literal is an address the CFG reads, else (text, None)."""
    from rsi_core.sass_text import PCREL_RE
    from verify_barriers import BRANCH_TGT_RE, opcode_tok
    m = PCREL_RE.match(text)
    if m is not None:
        try:
            t = int(m.group("target"), 0)
        except ValueError:  # a symbolic label
            return text, None
        return m.group("head") + "<target>", t
    if opcode_tok(text).split(".", 1)[0] == "JMP":
        mj = BRANCH_TGT_RE.search(text)
        if mj is not None:
            return text[:mj.start()] + "<target>", int(mj.group(1), 16)
    return text, None


#: _pristine_region's ``facts`` when the caller gives none: it asks the proof itself
_FIND = object()


def _pristine_region(texts, addrs, metas, row_match, m, wrtdb, readb, watdb, lepc=None, facts=_FIND,
                     ref_tables=None):
    """(lo, hi) when rows [lo, hi) are the whole reference running exactly as
    it does: entered only at lo with a drained scoreboard, never left, and
    holding nothing the CFG does not model (a system call cfg.proven_syscalls
    proves under ``lepc`` is modeled: it returns to its next row, and so is a
    local call of the one form _local_calls allows: its callee runs inside the
    region and returns where the CALL's own edge goes, and a jump table whose
    landings the context proves, cfg.jump_table_landings, and that lands where
    the reference's own table does (``ref_tables``, _reference_landings): its
    row goes to each landing, which the walks below follow as edges).
    Every record inside is
    then NVIDIA's own (docs/SASS_TRACE.md); ``row_match`` also holds absolute
    targets to the reference's flow. ``facts``: the program's
    _return_facts (None: no call is modeled), found here when not given."""
    from .cfg import build_cfg, dead_transfer, indirect, proven_landings
    n = len(texts)
    if m == 0 or m >= n:
        return None
    ctx = [t.split(";", 1)[0].strip() for t in texts]
    head = None
    for o in range(n - m + 1):
        if row_match(o, 0) and all(row_match(o + q, q) for q in range(1, m)):
            head = o
            break
    if head is None:
        return None
    lo, hi = head, head + m
    at = {a: i for i, a in enumerate(addrs)}
    for i, meta in enumerate(metas):
        # only WARPSYNC.COLLECTIVE carries a target; one naming no row is followed by nothing
        if meta[3] != "WARPSYNC" or ".COLLECTIVE" not in ctx[i]:
            continue
        hxs = _vbar.HEXRE.findall(ctx[i])
        j = at.get(int(hxs[-1], 16)) if hxs else None
        if j is None or (lo <= i < hi) != (lo <= j < hi):
            return None
    st = collections.Counter()
    cfg = build_cfg(ctx, addrs, metas, stats=st)
    # build_cfg gives a jump table no edge and counts it unresolved; one whose every landing the context proves
    # is modeled here by those landings, and any other indirect transfer leaves the region open
    roots = ["NOP" if dead_transfer(meta[3], t) else meta[3] for meta, t in zip(metas, ctx)]
    tables = proven_landings(ctx, roots, at)
    switches = [e - 1 for _s, e in cfg.blocks if indirect(roots[e - 1])]
    if st["bra_unresolved"] or st["bssy_unresolved"] or any(k not in tables for k in switches) \
            or st["term_indirect"] != len(switches):
        return None
    # a switch anywhere is modeled only from a reference that starts at the original's first row (``ref_tables``
    # given); one the region runs lands where the reference's lands, row for row, and one outside enters the
    # region only at lo; build_cfg makes no landing a block's first row, so a landing midway enters a block there
    if switches and ref_tables is None:
        return None
    for k in switches:
        if lo <= k < hi:
            if ref_tables is None or ref_tables.get(k - lo) != tuple(t - lo for t in tables[k]):
                return None
        elif any(lo < t < hi for t in tables[k]):
            return None
    landed = {t for k in switches for t in tables[k]}
    jumps = collections.defaultdict(set)        # a switch's block -> its landings' blocks
    for k in switches:
        jumps[cfg.block_of[k]] |= {cfg.block_of[t] for t in tables[k]}
    jumped_from = collections.defaultdict(set)  # a landing's block -> the switches' blocks
    for b, vs in jumps.items():
        for v in vs:
            jumped_from[v].add(b)

    def succ(b):
        return [v for v, _k in cfg.succ[b]] + sorted(jumps.get(b, ()))

    def pred(b):
        return [u for u, _k in cfg.pred[b]] + sorted(jumped_from.get(b, ()))
    starts = {s for s, _e in cfg.blocks}
    if lo not in starts or (hi < n and hi not in starts):
        return None
    unmodeled = [k for k in _unmodeled_rows(ctx, addrs, metas, lepc) if k not in switches]
    # a landing on a local call's CALL or RET would skip the bake above the one or the zero above the other
    if landed & set(unmodeled):
        return None
    calls = {}
    if unmodeled:
        facts = _return_facts(ctx, addrs, lepc) if facts is _FIND else facts
        calls = _local_calls(ctx, addrs, metas, unmodeled, lo, hi, facts, cfg)
        if calls is None:
            return None

    def drained(s, e):
        for i in range(e - 1, s - 1, -1):
            if wrtdb[i] not in (None, 7) or readb[i] not in (None, 7):
                return False
            if (watdb[i] or 0) & 0x3F == 0x3F:
                return True
        return False
    for b, (s, _e) in enumerate(cfg.blocks):
        if not lo <= s < hi:
            continue
        for u in pred(b):
            us, ue = cfg.blocks[u]
            if lo <= us < hi:
                continue
            # drained from each row control enters u at: its first, and each landing midway
            if s != lo or not all(drained(x, ue) for x in [us] + sorted(t for t in landed if us < t < ue)):
                return None
    # a CALL's edge only falls through to the row its callee returns to, so each callee a
    # region CALL enters is walked from its first row as well
    seen = {cfg.block_of[lo]} | {cfg.block_of[t] for k, t in calls.items() if lo <= k < hi}
    stack = list(seen)
    while stack:
        b = stack.pop()
        for v in succ(b):
            if not lo <= cfg.blocks[v][0] < hi:
                return None
            if v not in seen:
                seen.add(v)
                stack.append(v)
    # build_cfg gives a fall-through off the program's end no edge, so a block the region runs that
    # ends the program must end in a row control cannot fall off (nvcc's padding past EXIT never runs)
    if any(cfg.blocks[b][1] == n for b in seen) and not _UNCONDITIONAL_END.match(ctx[-1]):
        return None
    # and a callee a CALL outside enters never runs into the region, which it would enter
    # other than through lo's drained entry
    seen = {cfg.block_of[t] for k, t in calls.items() if not lo <= k < hi}
    stack = list(seen)
    while stack:
        b = stack.pop()
        if lo <= cfg.blocks[b][0] < hi:
            return None
        for v in succ(b):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return lo, hi


def _local_calls(ctx, addrs, metas, rows, lo, hi, facts, cfg):
    """{CALL row: its callee's first row} of the program's CALLs, when every row of ``rows`` (the
    transfers _unmodeled_rows names, in the whole program) belongs to the one form of local call a
    pristine region [lo, hi) may hold, else None. That form is ptxas's call of a subroutine of its own
    function, such as the trap-only helpers around tcgen05.dealloc or an FP64 divide's slow path. It is
    an allow-list, and each clause must hold:

    1. every row is a CALL or a RET of that form: an unguarded ``CALL.REL <callee>`` with no predicate
       operand, and a ``RET.REL Rn <base>`` whose row straight above zeroes the address's high half
       R(n+1), with no edge of ``cfg`` into the RET but from that row and no CALL entering at the RET
       (so no path into the RET skips that zero; a RET may start a block of its own, as build_cfg takes
       its base literal for a landing);
    2. sass_sched.retaddr's proof (``facts``, _return_facts) ties each CALL to the bake straight above
       it, which nothing but the RET reads, and each RET to the rows after the CALLs of its callee;
    3. each CALL lies on the same side of the region as its bake, its callee's first row and the row
       after it, and each RET on the same side as every row it returns to.

    So no CALL crosses the region's edge and no callee returns across it. The caller walks each
    callee a region CALL enters as the region's own, and each callee a CALL outside enters, which
    must never run into the region."""
    if facts is None:
        return None
    bakes, rets = facts
    baked = {c: d for d, c in bakes.items()}
    row_of = {a: i for i, a in enumerate(addrs)}.get
    n = len(ctx)

    def one_side(*ks):
        return len({lo <= k < hi for k in ks}) == 1

    calls = {}
    for k in rows:
        if metas[k][3] == "CALL":
            m = _LOCAL_CALL.match(ctx[k])
            t = row_of(int(m.group(1), 16)) if m else None
            if t is None or k + 1 >= n or baked.get(k) != k - 1 or not one_side(k - 1, k, t, k + 1):
                return None
            calls[k] = t
        elif metas[k][3] != "RET":
            return None
    entries = set(calls.values())
    for k in rows:
        if metas[k][3] != "RET":
            continue
        # the zero above the RET runs on every path into it: no CALL enters at the RET and no edge but
        # the zero row's falls into it
        m, lands = _LOCAL_RET.match(ctx[k]), rets.get(k)
        # every edge build_cfg makes lands on a block's first row, so a RET inside its block is entered
        # only through the row above it, and a RET that starts its block only by the edges into that block
        b = cfg.block_of[k]
        only_above = cfg.blocks[b][0] != k or all(u == cfg.block_of[k - 1] for u, _kind in cfg.pred[b])
        z = _ZERO.match(ctx[k - 1]) if k and k not in entries and only_above else None
        if m is None or z is None or (z.group(1) or z.group(2)) != "R%d" % (int(m.group(1)) + 1) \
                or not lands or not one_side(k, *lands):
            return None
    return calls


#: the one local-call form a pristine region holds (_local_calls): an unguarded CALL.REL naming its
#: callee's first pc, with no predicate operand (``CALL.REL !PT`` never transfers), and a RET.REL through
#: Rn with a numeric base, whose row straight above zeroes the high half R(n+1)
_LOCAL_CALL = re.compile(r"^CALL\.REL(?:\.NOINC)?\s+(0x[0-9a-fA-F]+)$")
_LOCAL_RET = re.compile(r"^RET\.REL(?:\.NODEC)?\s+R(\d+)\s+-?0x[0-9a-fA-F]+$")
_ZERO = re.compile(r"^(?:IMAD\.MOV\.U32\s+(R\d+),\s*RZ,\s*RZ,\s*(?:0x0|RZ)|MOV\s+(R\d+),\s*(?:0x0|RZ))$")
#: ptxas's bake of a local call's return address, straight above the CALL: MOV Rn, <the pc after the CALL>
_RETURN_BAKE = re.compile(r"^MOV\s+(R\d+),\s*(0x[0-9a-fA-F]+)$")


def _calls_to_model(ctx, metas):
    """Whether the program has a CALL and every CALL and RET row is of the one form _local_calls models,
    so the proof (_return_facts, a walk of the whole program) is worth asking."""
    rows = [k for k, meta in enumerate(metas) if meta[3] in ("CALL", "RET")]
    return any(metas[k][3] == "CALL" for k in rows) and all(
        (_LOCAL_CALL if metas[k][3] == "CALL" else _LOCAL_RET).match(ctx[k]) for k in rows)


def _return_facts(ctx, addrs, lepc, landings=None):
    """({bake row: CALL row}, {RET row: the rows it returns to}) of the local calls sass_sched.retaddr
    proves in the program ``ctx`` at ``addrs`` (waiver_facts, the proof both re-bakers trust: the
    bake reaches its CALL, the callee carries it to the RET, and nothing reads it once the call
    returns), for the bakes straight above their CALL. None when no row is a local CALL, the program's
    first pc is not 0 (a bake is relative to it), ``lepc`` gives no reading of a RET.REL's base, or the
    proof raises: then no call is modeled. ``landings``: {BRX row: target rows}, the program's jump
    tables, which replace the context's entries for these texts (_reference_landings); None reads the
    context's and shares the proof's memo of each CALL."""
    if lepc not in ("absolute", "displacement") or not addrs or addrs[0] != 0 \
            or not any(_LOCAL_CALL.match(t) for t in ctx):
        return None
    from .retaddr import waiver_facts
    try:
        facts = waiver_facts(list(ctx), list(addrs), landings=landings, ret_base=lepc)
    except Exception:  # noqa: BLE001 -- a proof that raises proves nothing
        return None
    bakes = {d: c for d, c in facts["return_defs"].items() if d == c - 1}
    rets = {k: tuple(v) for k, v in facts["resolved"].items() if _LOCAL_RET.match(ctx[k])}
    return bakes, rets


#: The prefix of the function key under which ``reference_landings`` files the pre-edit program's own jump
#: tables in cfg.LANDINGS. Every reader of a program's own tables matches its function key exactly, so none reads
#: these (wait_keep's among them), while every cache keyed on cfg.context_key keys on them too.
_REFERENCE_KEY = "reference:"


@contextlib.contextmanager
def reference_landings(by_addr, texts):
    """File ``by_addr`` ({BRX byte address: (target byte addresses)}, the pre-edit cubin's records) as the jump
    tables of the reference program ``texts`` for the vouch in this block (_reference_landings)."""
    from .cfg import LANDINGS, function_key
    key = _REFERENCE_KEY + function_key(texts)
    val = {k: v for k, v in (LANDINGS.get() or {}).items() if k[0] != key}
    for b, ts in (by_addr or {}).items():
        val[(key, int(b))] = tuple(int(t) for t in ts)
    tok = LANDINGS.set(val or None)
    try:
        yield
    finally:
        LANDINGS.reset(tok)


def _reference_landings(reference, addrs):
    """{BRX row: target rows} of the reference's jump tables, or None: the tables ``reference_landings`` files
    for the pre-edit program (under the reference's "original" texts, at pc 16 * q; kerneltools' fill files the
    cubin's records there), on the reference's rows at ``addrs``, its pre-edit pcs. The reference leaves out
    the rows the edit changed or pinned, so its texts may differ from the original's. Without its tables the
    return-address proof of a reference with a switch fails, its call bakes read as constants, and a body moved
    whole behind new rows no longer matches its own reference; and a pristine region's switch has nothing to
    land like. None too when a table names a row the reference leaves out."""
    extra = reference[3] if len(reference) > 3 and isinstance(reference[3], dict) else {}
    original = extra.get("original")
    from .cfg import LANDINGS, function_key
    filed = LANDINGS.get() if original else None
    if not filed:
        return None
    key, at, out = _REFERENCE_KEY + function_key(original), {a: q for q, a in enumerate(addrs)}, {}
    for (k, b), ts in filed.items():
        if k != key:
            continue
        if b not in at or any(t not in at for t in ts):
            return None
        out[at[b]] = tuple(at[t] for t in ts)
    return out or None


def _returns_spelled(texts, addrs, tg, facts):
    """``tg`` (each row's _target_of) with the two literals of each local call the proof ties
    (``facts``, _return_facts) spelled by where they land, for _pristine_region's match: a bake names
    the row after its CALL as a branch names its target, and a tied RET's base, which the proof read as
    the function's first pc, reads ``<first>``. A move of the rows rewrites both literals, and the edit
    lane re-bakes them (retaddr). Every other row keeps its spelling."""
    out = list(tg)
    if facts is None:
        return out
    bakes, rets = facts
    for d, c in bakes.items():
        m = _RETURN_BAKE.match(texts[d])
        if m is not None and c + 1 < len(addrs) and int(m.group(2), 16) == addrs[c + 1] - addrs[0]:
            out[d] = ("MOV %s, <target>" % m.group(1), addrs[c + 1])
    for k in rets:
        out[k] = (texts[k].rsplit(None, 1)[0] + " <first>", None)
    return out


#: a literal, which may move with the rows
_HEX = re.compile(r"-?0x[0-9a-fA-F]+")
#: a copy of one register into another, as ptxas spells it (``MOV R22, R20``,
#: ``IMAD.MOV.U32 R22, RZ, RZ, R20``, ``IADD3 R22, R20, RZ, RZ``): its other operands are zeros
_COPY = re.compile(r"^(?:MOV|IMAD\.MOV(?:\.U32)?|IADD3|IADD)\s+(R\d+),\s*(.*)$")


def _copy_of(text):
    """(destination, source) when an unguarded ``text`` copies one register, else None."""
    m = _COPY.match(text)
    if m is None:
        return None
    ops = [o.strip() for o in m.group(2).split(",")]
    src = [o for o in ops if o not in ("RZ", "PT", "!PT")]
    return (m.group(1), src[0]) if len(src) == 1 and re.fullmatch(r"R\d+", src[0]) else None


#: a row's guard, ``@P0 `` or ``@!UP1 ``, or nothing
_GUARD_OF = re.compile(r"\s*(?:@!?U?P(?:[0-7]|T)\s+)?")
#: operands that read nothing an edit can change
_FIXED_READS = frozenset(("PT", "UPT", "RZ", "URZ"))
#: roots that load a register from memory, and roots that may write memory (stores, atomics,
#: reductions, surface and bulk or tensor copies)
_MEMORY_READS = ("LDG", "LDS", "LDL", "LD", "LDSM", "ATOM", "SULD", "SUATOM", "TEX", "TLD", "TXD",
                 "TMML")
_MEMORY_WRITES = ("ST", "ATOM", "RED", "SU", "UBLK", "UTMA", "LDGSTS", "UTC")


def _loads(root):
    # a constant bank load (LDC, LDCU) reads what no store writes
    return root in _MEMORY_READS or root.startswith(("ATOM", "SU", "TEX"))


def _stores(root):
    return root.startswith(_MEMORY_WRITES) and root != "REDUX"


def _reads_memory(text, root):
    """A load other than a constant bank's, or a call outside the program, whose callee reads what
    its arguments point to (vprintf's format string decides its result)."""
    from . import cfg as _cfg
    return _loads(root) or _cfg._outside_call(text, root)


#: the name :func:`branch_inputs` adds when a branch's operand is loaded from memory, so a store's
#: address and data, which no register names, decide the branch too
MEMORY = "memory"


#: the registers a call outside the program passes its arguments and its result in (the CUDA ABI's
#: R4 onward), which its metas leave out: a branch on vprintf's R4 depends on the arguments
_CALL_ABI = frozenset("R%d" % r for r in range(4, 16))


def _call_abi(texts, metas):
    """``metas`` with each call outside the program (cfg._outside_call) reading and writing its
    argument registers (:data:`_CALL_ABI`), so a branch on its result depends on its arguments."""
    from . import cfg as _cfg
    out = []
    for t, m in zip(texts, metas):
        if _cfg._outside_call(t, m[3]):
            m = (frozenset(m[0]) | _CALL_ABI, frozenset(m[1]) | _CALL_ABI) + tuple(m[2:])
        out.append(m)
    return out


#: the name a block-wide reduction (``BAR.RED.OR``, ``BAR.RED.POPC``) hands its result on under,
#: from the predicate each thread brings to the barrier to ``B2R.RESULT``, which no register names
BARRIER = "barrier.result"


def _barrier_result(texts, metas):
    """``metas`` with each ``BAR.RED`` writing, and each ``B2R.RESULT`` reading, :data:`BARRIER`
    (a turned ISETP feeding ``__syncthreads_or`` decides the branch on its result)."""
    out = []
    for t, m in zip(texts, metas):
        if m[3] == "BAR" and ".RED" in t:
            m = (frozenset(m[0]), frozenset(m[1]) | {BARRIER}) + tuple(m[2:])
        elif m[3] == "B2R" and ".RESULT" in t:
            m = (frozenset(m[0]) | {BARRIER}, frozenset(m[1])) + tuple(m[2:])
        out.append(m)
    return out


def branch_inputs(texts, metas):
    """The registers a transfer's operands (a guard, a BRX index, a RET address) are computed from,
    following every writer back through what it reads, by name and whatever the order, with every
    store's operands when one is loaded from memory, and then :data:`MEMORY` as well.
    ``metas``: cfg.metas_for(texts)."""
    metas = _barrier_result(texts, _call_abi(texts, metas))

    def reads(m):
        return {str(r) for r in m[0]} - _FIXED_READS
    turn = _TRANSFER_ROOTS + ("BSSY", "BSYNC", "BREAK")
    want = set().union(*(reads(m) for m in metas if m[3].startswith(turn)))
    writers = collections.defaultdict(list)
    for m in metas:
        for r in m[1]:
            writers[str(r)].append(m)

    def close():
        todo = list(want)
        while todo:
            for m in writers.get(todo.pop(), ()):
                new = reads(m) - want
                want.update(new)
                todo.extend(new)
    close()
    if any({str(r) for r in m[1]} & want and _reads_memory(t, m[3])
           for t, m in zip(texts, metas)):
        for m in metas:
            if _stores(m[3]):
                want.update(reads(m))
        close()
        want.add(MEMORY)
    return frozenset(want)


def rows_deciding_branches(texts, metas, rows):
    """The rows of ``rows`` that may decide where a branch of ``texts`` sends lanes: each writes a
    register a branch's operand is computed from, or is a store when one is loaded from memory
    (:func:`branch_inputs`)."""
    want = branch_inputs(texts, metas)
    return [k for k in rows if {str(r) for r in metas[k][1]} & want
            or (MEMORY in want and _stores(metas[k][3]))]


def _row_succ(texts, addrs, metas):
    """Each row's successor rows, None where they cannot be read (an indirect transfer, a literal
    that names no row, a call that may land in the program anywhere): sass_sched.cfg's blocks, row
    by row. A call into the program also goes to its callee's first row, so a branch that decides
    the call reaches the callee's pairs; a call outside the program falls through.
    A RET goes to the row after each call into the callee it belongs to (the RETs a path from the
    callee's first row reaches, stepping over the calls it makes), or after every call when that
    cannot be read, and a guarded one also falls through (ptxas's ``@P0 RET.REL.NODEC R2`` loop
    exit). One whose own return address the edit may have changed is judged by
    :func:`_reached`, which never follows it."""
    from . import cfg as _cfg
    g, at = _cfg.build_cfg(texts, addrs, metas), {a: k for k, a in enumerate(addrs)}
    succ = [[k + 1] for k in range(len(texts))]
    for b, (lo, hi) in enumerate(g.blocks):
        root, last = metas[hi - 1][3], _cfg._row_text(texts[hi - 1])
        succ[hi - 1] = sorted(g.blocks[c][0] for c, _kind in g.raw_succ[b])
        if _cfg.indirect(root) or (root in ("BRA", "JMP") and _HEX.search(last)
                                   and _target_of(last)[1] not in at):
            succ[hi - 1] = None
    n = len(texts)
    sites = sorted(k + 1 for k, m in enumerate(metas) if m[3].startswith("CALL") and k + 1 < n)
    calls = collections.defaultdict(set)    # a callee's first row: the rows its calls return to
    for k, (t, m) in enumerate(zip(texts, metas)):
        if m[3].startswith("CALL") and succ[k] is not None:
            callee = _target_of(_cfg._row_text(t))[1]
            if callee in at:
                succ[k] = sorted(set(succ[k]) | {at[callee]})
                if k + 1 < n:
                    calls[at[callee]].add(k + 1)
            elif not _cfg._outside_call(_cfg._row_text(t), m[3]):
                succ[k] = None
    # which first rows reach each row, stepping over the calls it makes and stopping at a RET: the
    # program's own entry (bit 0), whose RETs may return anywhere (a callee
    # entered by a branch carries another return address), and each callee's. Bit sets, first in
    # first out, so a shared epilogue is walked once
    entries = sorted(calls)
    reach = [0] * n
    if n:
        reach[0] = 1
    for i, e in enumerate(entries):
        reach[e] |= 2 << i
    # A row whose successors cannot be read (a BRX switch) may land on any callee's first row, so
    # then every RET returns to every call (a jump table landing on a callee
    # shipped a pair below the law; the vouch has no jump-table records to rule that out). That
    # pads a kernel with a switch and internal calls, but never ships below the law.
    loose = any(ss is None for ss in succ)
    todo, queued = collections.deque(range(n) if not loose else ()), [True] * n
    while todo:
        x = todo.popleft()
        queued[x] = False
        if metas[x][3].startswith("RET"):
            nxt = [x + 1] if texts[x].lstrip().startswith("@") and x + 1 < n else []
        elif metas[x][3].startswith("CALL"):
            nxt = [x + 1] if x + 1 < n else []      # (its callee returns to the row after it)
        else:
            nxt = succ[x] or ()
        for y in nxt:
            got = reach[y] | reach[x]
            if got != reach[y]:
                reach[y] = got
                if not queued[y]:
                    queued[y] = True
                    todo.append(y)
    for k, (t, m) in enumerate(zip(texts, metas)):
        if m[3].startswith("RET"):
            ft = {k + 1} if t.lstrip().startswith("@") and k + 1 < n else set()
            own, bits = set(), reach[k] >> 1      # (only the bits set)
            while bits:
                low = bits & -bits
                own |= calls[entries[low.bit_length() - 1]]
                bits ^= low
            succ[k] = sorted((set(sites) if loose or reach[k] & 1 or not reach[k] else own) | ft)
    return succ


def _inserted_reach(texts, addrs, metas, origin, want, memory, spread=None, *, _succ=None):
    """Each (why, the kept transfers an inserted row's value reaches) by which an inserted row may
    turn a branch, the transfers None when a successor cannot be read (as the pristine
    waiver's ``_inserted_reach``). Each inserted write of a register in ``want`` is followed along
    the paths from its row: a kept row that reads it passes it on to what that row writes (and, a
    store when a branch's operand is loaded from memory, to whatever a later load reads), an
    unguarded row that writes it again ends it, and a transfer that reads it is turned. Reads by
    inserted rows do not count, so an inline SASS block's own scratch registers and branches turn
    nothing; a row no lane reaches is skipped. A uniform register written on one side of a
    divergent branch and read on the other is a limit of a path walk.

    All inserted rows share one forward state-transition graph over ``(row, register or MEMORY)``
    states, collapsed via iterative Tarjan SCC condensation in reverse topological order so
    reachability is computed in linear time instead of once per inserted row."""
    succ = _row_succ(texts, addrs, metas) if _succ is None else _succ
    run = _run_rows(succ)
    n = len(texts)
    ins_rows = [k for k in range(n) if origin[k] is None and (run is None or k in run)]
    out, spread = [], {} if spread is None else spread
    if not ins_rows:
        return out

    reads, writes = _row_names(metas)
    turn = _TRANSFER_ROOTS + ("BSSY", "BSYNC", "BREAK")
    is_kept = [origin[k] is not None for k in range(n)]
    roots = [metas[k][3] for k in range(n)]
    is_turn = [roots[k].startswith(turn) for k in range(n)]
    is_reads_mem = [_reads_memory(texts[k], roots[k]) for k in range(n)]
    is_stores = [_stores(roots[k]) for k in range(n)]
    is_stl = [roots[k].startswith("STL") for k in range(n)]
    is_guarded = [texts[k].startswith("@") for k in range(n)]
    writes_want = [tuple(sorted(writes[k] & want)) for k in range(n)]
    turn_rows = [y for y in range(n) if is_kept[y] and is_turn[y]]
    turn_idx = {y: idx for idx, y in enumerate(turn_rows)}      # a turn row's bit is 1 << its index

    loads_by_addr = collections.defaultdict(list)
    if memory:
        for y in range(n):
            if is_kept[y] and _loads(roots[y]):
                pl = _place(texts[y], roots[y])
                if pl is not None:
                    loads_by_addr[pl[1]].append((pl[0], y))

    # Rows that only fall through and neither read nor rewrite a value pass it on as it is, so one state stands for
    # the whole run of them: the last row before something can happen to the value. On a kernel of 32,000 rows most
    # states were such rows.
    touched = collections.defaultdict(list)     # register or MEMORY -> the rows right before one that touches it
    for y in range(1, n):
        if is_kept[y]:
            for r in reads[y]:
                touched[r].append(y - 1)
            if is_reads_mem[y]:
                touched[MEMORY].append(y - 1)
        if not is_guarded[y]:
            for r in writes[y]:
                touched[r].append(y - 1)
    bend = list(range(n))                       # each row's first row from it on that does not just fall through
    for k in range(n - 2, -1, -1):
        if succ[k] == [k + 1]:
            bend[k] = bend[k + 1]

    def rest(k, r):
        """The state that stands for the value ``r`` after row ``k``."""
        rows = touched.get(r, ())
        i = bisect.bisect_left(rows, k)
        return (min(rows[i], bend[k]) if i < len(rows) else bend[k]), r

    # Collect each reachable inserted row's own seeds, and for a store the place it writes. The kept loads of
    # one place, their seeds and their turn bits, are collected once and shared by every store to that place:
    # a copy per store held stores x loads seeds when many stores and loads share an address.
    place_loads = {}            # (space, address) -> (the same-place kept loads' seeds, their turn bits)
    seed_entries = []
    all_seeds = []
    for k0 in ins_rows:
        seeds = [rest(k0, r) for r in writes_want[k0]]
        place = None
        if memory and is_stores[k0]:
            seeds.append(rest(k0, MEMORY))
            here = _place(texts[k0], roots[k0])
            if here is not None and here[0] != "L":
                place = here
                if place not in place_loads:
                    h_space, h_addr = here
                    p_seeds, p_hm = [], 0
                    for l_space, y in loads_by_addr.get(h_addr, ()):
                        if l_space == h_space or "" in (h_space, l_space):
                            if is_turn[y]:
                                p_hm |= 1 << turn_idx[y]
                            p_seeds.extend(rest(y, s) for s in writes_want[y])
                    place_loads[place] = (p_seeds, p_hm)
                    all_seeds.extend(p_seeds)
        if seeds:               # a store always seeds (k0, MEMORY), so a store with a place is never dropped
            seed_entries.append((k0, seeds, place))
            all_seeds.extend(seeds)

    if not seed_entries:
        return out

    # Discover all states reachable from any seed and build their transition graph.
    state_id = {}
    state_key = []
    adj = []
    st_unknown = []
    st_stored = []
    st_hit = []

    def get_state(st):
        u = state_id.get(st)
        if u is None:
            u = len(state_key)
            state_id[st] = u
            state_key.append(st)
            adj.append([])
            st_unknown.append(False)
            st_stored.append(False)
            st_hit.append(0)
            expand_todo.append(u)
        return u

    expand_todo = []
    for st in all_seeds:
        get_state(st)

    while expand_todo:
        u = expand_todo.pop()
        k, r = state_key[u]
        ss = succ[k]
        if ss is None:
            st_unknown[u] = True
            continue
        hm = 0
        st_flag = False
        nxt_states = adj[u]
        for y in ss:
            if is_kept[y] and (is_reads_mem[y] if r == MEMORY else r in reads[y]):
                if is_turn[y]:
                    hm |= 1 << turn_idx[y]
                for s in writes_want[y]:
                    nxt_states.append(get_state(rest(y, s)))
                if memory and is_stores[y]:
                    if is_stl[y]:
                        nxt_states.append(get_state(rest(y, MEMORY)))
                    else:
                        st_flag = True
            if r != MEMORY and r in writes[y] and not is_guarded[y]:
                continue
            nxt_states.append(get_state(rest(y, r)))
        st_hit[u] = hm
        st_stored[u] = st_flag

    # Iterative Tarjan's SCC over the active state graph; SCCs are popped in reverse topological order.
    num_states = len(state_key)
    index = [-1] * num_states
    lowlink = [0] * num_states
    on_stack = [False] * num_states
    comp_of = [-1] * num_states
    comp_unknown = []
    comp_stored = []
    comp_hit = []
    scc_stack = []
    dfs_stack = []
    cur_idx = 0

    for root in range(num_states):
        if index[root] != -1:
            continue
        index[root] = lowlink[root] = cur_idx
        cur_idx += 1
        scc_stack.append(root)
        on_stack[root] = True
        dfs_stack.append([root, 0])
        while dfs_stack:
            frame = dfs_stack[-1]
            u, edge_i = frame
            nbrs = adj[u]
            if edge_i < len(nbrs):
                frame[1] = edge_i + 1
                v = nbrs[edge_i]
                if index[v] == -1:
                    index[v] = lowlink[v] = cur_idx
                    cur_idx += 1
                    scc_stack.append(v)
                    on_stack[v] = True
                    dfs_stack.append([v, 0])
                elif on_stack[v] and index[v] < lowlink[u]:
                    lowlink[u] = index[v]
            else:
                dfs_stack.pop()
                if dfs_stack:
                    parent = dfs_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == index[u]:
                    cid = len(comp_unknown)
                    comp = []
                    while True:
                        w = scc_stack.pop()
                        on_stack[w] = False
                        comp_of[w] = cid
                        comp.append(w)
                        if w == u:
                            break
                    unk = False
                    st_c = False
                    hm_c = 0
                    for node in comp:
                        if st_unknown[node]:
                            unk = True
                        if st_stored[node]:
                            st_c = True
                        hm_c |= st_hit[node]
                        for v in adj[node]:
                            vc = comp_of[v]
                            if vc != cid:
                                if comp_unknown[vc]:
                                    unk = True
                                if comp_stored[vc]:
                                    st_c = True
                                hm_c |= comp_hit[vc]
                    if unk:
                        st_c = False
                        hm_c = 0
                    comp_unknown.append(unk)
                    comp_stored.append(st_c)
                    comp_hit.append(hm_c)

    def decode_mask(mask):
        if not mask:
            return frozenset()
        rows = []
        m = mask
        while m:
            lsb = m & -m
            rows.append(turn_rows[lsb.bit_length() - 1])
            m ^= lsb
        return frozenset(rows)

    def ensure_spread():
        if "hits" in spread:
            return spread["hits"]
        loads_all = [y for y in range(n) if is_kept[y] and is_reads_mem[y]]
        sp_hm = 0
        for y in loads_all:
            if is_turn[y]:
                sp_hm |= 1 << turn_idx[y]
        sp_seeds = [rest(y, s) for y in loads_all for s in writes_want[y]]
        sp_seen = set(sp_seeds)
        sp_todo = list(sp_seeds)
        while sp_todo:
            st = sp_todo.pop()
            existing = state_id.get(st)
            if existing is not None:
                cid = comp_of[existing]
                if comp_unknown[cid]:
                    spread["hits"] = None
                    return None
                sp_hm |= comp_hit[cid]
                continue
            k, r = st
            ss = succ[k]
            if ss is None:
                spread["hits"] = None
                return None
            for y in ss:
                if is_kept[y] and (is_reads_mem[y] if r == MEMORY else r in reads[y]):
                    if is_turn[y]:
                        sp_hm |= 1 << turn_idx[y]
                    for s in writes_want[y]:
                        nst = rest(y, s)
                        if nst not in sp_seen:
                            sp_seen.add(nst)
                            sp_todo.append(nst)
                    if memory and is_stores[y] and is_stl[y]:
                        nst = rest(y, MEMORY)
                        if nst not in sp_seen:
                            sp_seen.add(nst)
                            sp_todo.append(nst)
                if r != MEMORY and r in writes[y] and not is_guarded[y]:
                    continue
                nst = rest(y, r)
                if nst not in sp_seen:
                    sp_seen.add(nst)
                    sp_todo.append(nst)
        res = decode_mask(sp_hm)
        spread["hits"] = res
        return res

    mask_cache = {}

    def mask_to_set(mask):
        got = mask_cache.get(mask)
        if got is None:
            got = decode_mask(mask)
            mask_cache[mask] = got
        return got

    def summed(seeds, hm):
        """(unknown, stored, turn bits) over the components ``seeds`` reach, the bits starting at ``hm``."""
        stored = False
        for s in seeds:
            cid = comp_of[state_id[s]]
            if comp_unknown[cid]:
                return True, False, 0
            stored = stored or comp_stored[cid]
            hm |= comp_hit[cid]
        return False, stored, hm

    place_sum = {}              # place -> summed() over its kept loads, once per place
    # turn bits -> those rows with the spread's added: one set per distinct answer, as mask_cache keeps, not one per
    # stored store; the spread is one set for the whole call (ensure_spread keeps it)
    with_spread = {}

    for k0, seeds, place in seed_entries:
        unk, st_k0, hm = summed(seeds, 0)
        if not unk and place is not None:
            if place not in place_sum:
                place_sum[place] = summed(*place_loads[place])
            p_unk, p_stored, p_hm = place_sum[place]
            unk, st_k0, hm = p_unk, st_k0 or p_stored, hm | p_hm
        if unk:
            hit = None
        elif st_k0:
            sp = ensure_spread()
            if sp is None:
                hit = None
            else:
                hit = with_spread.get(hm)
                if hit is None:
                    base = mask_to_set(hm)
                    hit = with_spread[hm] = base | sp if sp else base
        else:
            hit = mask_to_set(hm)
        if hit is None:
            out.append(("row %d, %s, an inserted row, writes what a row whose successors cannot "
                        "be read may pass on to a branch" % (k0, texts[k0]), None))
        elif hit:
            out.append(("row %d, %s, an inserted row, writes what row %d, %s, reads to decide where "
                        "lanes go" % (k0, texts[k0], min(hit), texts[min(hit)]), hit))
    return out


def _run_rows(succ):
    """The rows a path from the entry reaches, None when one on the way may go anywhere."""
    run, todo = {0}, [0]
    while todo:
        ss = succ[todo.pop()]
        if ss is None:
            return None
        todo.extend(y for y in ss if y not in run)
        run.update(ss)
    return run


def _row_names(metas):
    """Each row's (registers it reads, :data:`_FIXED_READS` aside, registers it writes), by name,
    built once for the walks of one check rather than at every step of each."""
    return ([frozenset(str(x) for x in m[0]) - _FIXED_READS for m in metas],
            [frozenset(str(x) for x in m[1]) for m in metas])


def _value_reach(texts, metas, names, origin, succ, k0, want, memory, spread):
    """The kept transfers that what row ``k0`` writes (a register of ``want``, or memory when
    ``memory`` holds and the row stores) reaches, None when a successor on the way cannot be read.
    The value is followed along the paths from ``k0``: a kept row that reads it passes it on to
    what that row writes, and an unguarded row that writes it again ends it. A value a kept row
    stores reaches every kept load, wherever it sits, since another warp, block or launch may load
    it (a producer warp's flag that a consumer warp's branch polls); that is found
    once per check, in the dict ``spread``. The row's own store reaches only the loads along its
    paths: what an edit stores where the original never did is an aliasing class of its own
    (an inline block's debug store otherwise reached every load of the kernel)."""
    seeds = [(k0, r) for r in sorted(names[1][k0] & want)]
    hit = set()
    if memory and _stores(metas[k0][3]):
        seeds.append((k0, MEMORY))
        # and the kept loads of the same place, in the same space, wherever they sit: another
        # warp may poll it (an inserted STS [R4] of the flag a consumer's LDS
        # [R4] reads)
        here = _place(texts[k0], metas[k0][3])
        if here is not None and here[0] == "L":
            here = None     # (local memory is the thread's own: its paths cover it)
        turn = _TRANSFER_ROOTS + ("BSSY", "BSYNC", "BREAK")
        for y in range(len(texts)):
            if origin[y] is not None and here is not None and _loads(metas[y][3]) \
                    and _same_place(here, _place(texts[y], metas[y][3])):
                if metas[y][3].startswith(turn):
                    hit.add(y)
                seeds += [(y, s) for s in sorted(names[1][y] & want)]
    return _walk(texts, metas, names, origin, succ, seeds, hit, want, memory, spread)


def _place(text, root):
    """(memory space, address operands) of a load, store or atomic: ``("S", "[R4]")`` for
    ``STS [R4], R6``, ``LDS R5, [R4]`` and ``ATOMS.EXCH RZ, [R4], R6`` (a flag set
    by atomicExch), the space "" for a generic ``ST``, ``LD``, ``ATOM`` or ``RED``."""
    m = re.match(r"^(?:ST|LD|ATOM|RED)([SGL]?)", root)
    if m is None:
        return None
    return m.group(1), "".join(re.findall(r"\[[^\]]*\]", text))


def _same_place(a, b):
    return b is not None and a[1] == b[1] and (a[0] == b[0] or "" in (a[0], b[0]))


def _walk(texts, metas, names, origin, succ, seeds, hit, want, memory, spread):
    """:func:`_value_reach`'s walk from ``seeds`` ((row, register or MEMORY)), adding to ``hit``.
    ``names``: each row's register names (:func:`_row_names`)."""
    reads, writes = names
    turn = _TRANSFER_ROOTS + ("BSSY", "BSYNC", "BREAK")
    seen, todo, stored = set(seeds), list(seeds), False
    while todo:
        k, r = todo.pop()
        for y in (succ[k] if succ[k] is not None else [None]):
            if y is None:
                return None
            if origin[y] is not None and (_reads_memory(texts[y], metas[y][3]) if r == MEMORY
                                          else r in reads[y]):
                if metas[y][3].startswith(turn):
                    hit.add(y)
                nxt = [(y, s) for s in writes[y] & want]
                if memory and _stores(metas[y][3]):
                    # (a local store is the thread's own: only the loads along its paths
                    # read it)
                    if metas[y][3].startswith("STL"):
                        nxt.append((y, MEMORY))
                    else:
                        stored = True
                for st in nxt:
                    if st not in seen:
                        seen.add(st)
                        todo.append(st)
            if r != MEMORY and r in writes[y] and not texts[y].startswith("@"):
                continue
            if (y, r) not in seen:
                seen.add((y, r))
                todo.append((y, r))
    if stored:
        if "hits" not in spread:
            # every kept load, as the value a kept store wrote may reach any of them
            spread["hits"] = frozenset()        # (the walk below is that spread already)
            loads = [y for y in range(len(texts))
                     if origin[y] is not None and _reads_memory(texts[y], metas[y][3])]
            got = {y for y in loads if metas[y][3].startswith(turn)}
            spread["hits"] = _walk(texts, metas, names, origin, succ,
                                   [(y, s) for y in loads for s in sorted(writes[y] & want)],
                                   got, want, memory, spread)
        if spread["hits"] is None:
            return None
        hit |= spread["hits"]
    return frozenset(hit)


def _reached(texts, addrs, metas, starts):
    """``starts`` and the rows a path from one reaches; None when a successor on the way cannot be
    read, or a start is a RET (a turned one may return anywhere: its return address changed)."""
    if any(metas[k][3].startswith("RET") for k in starts):
        return None
    succ = _row_succ([t.split(";", 1)[0].strip() for t in texts], addrs, metas)
    seen, todo = set(starts), list(starts)
    while todo:
        ss = succ[todo.pop()]
        if ss is None:
            return None
        for y in ss:
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return frozenset(seen)


def branches_turned(reference, texts, addrs, metas):
    """None when every row of ``texts`` that decides where lanes go (a transfer, :data:`_TRANSFER_ROOTS`)
    reads only what the original's read, else why not, in words. ``metas``: each row's
    (reads, writes, _, root).

    A branch decides whether the rows past it run at all: an always-taken ``@P0 BRA`` over a pair
    hides it from every run of the original, and an edit that turns the ISETP setting P0 runs it for
    the first time, at a spacing nothing proved. So the branches are turned when a row the edit
    added or rewrote writes a register a transfer's operands are computed from, following every
    writer of such a register back through what it reads, by name and whatever the order; when an
    original row that wrote one is gone or rewritten; and when the edit adds, removes or rewrites a
    transfer (its reads or opcode, since its literal may move with the rows). The original is the
    row map's ``original`` with each edited row's ``origin``, which KernelBox's fill reference
    carries whenever every origin names a pre-edit row (kerneltools sched._fill_reference), else a
    whole-program reference in this frame. A reference with neither names no edited row's original
    word, so the test reads nothing there: only a hand-built reference lacks both."""
    n = len(texts)
    ra = list(reference[2]) if len(reference) > 2 else [16 * q for q in range(len(reference[0]))]
    x = reference[3] if len(reference) > 3 else None
    orig, origin = (x.get("original"), x.get("origin")) if isinstance(x, dict) else (None, None)
    if isinstance(orig, (list, tuple)) and isinstance(origin, (list, tuple)) and len(origin) == n:
        t0 = [str(t).split(";", 1)[0].strip() for t in orig]
        origin = [q if isinstance(q, int) and 0 <= q < len(t0) else None for q in origin]
    elif not (isinstance(x, dict) and "rows" in x) and len(reference[0]) == n and ra == list(addrs):
        t0 = [str(t).split(";", 1)[0].strip() for t in reference[0]]
        origin = list(range(n))
    else:
        return None
    # The test reads of ``metas`` only each row's register names and root, so it runs on just those,
    # and its answer is kept for the share scope on exactly what it reads, the landings and traps
    # the context files for cfg.build_cfg included: an audit's additive and reference fills ask it
    # the same question.
    from . import cfg as _cfg
    texts, addrs, t0, origin = tuple(texts), tuple(addrs), tuple(t0), tuple(origin)
    regset = analyze_deps.RegSet
    metas = tuple((regset(str(r) for r in m[0]), regset(str(r) for r in m[1]), None, m[3], None)
                  for _t, m in zip(texts, metas))  # none past the texts, as _call_abi's zip

    def key():
        if all(type(t) is str for t in texts) and all(type(a) is int for a in addrs) \
                and all(type(m[3]) is str for m in metas):
            return "vouch.branches_turned", texts, addrs, t0, origin, metas, _cfg.context_key()
        return None
    # Boxed, since the memo reads a kept None as nothing kept and None is the usual answer, and
    # unboxed here, since a call outside a scope gets compute()'s box itself.
    return barrier_flow.kept(key, lambda: (_branches_turned(t0, origin, texts, addrs, metas),),
                             lambda got: got)[0]


def _branches_turned(t0, origin, texts, addrs, metas):
    """:func:`branches_turned` on the original's bare texts ``t0`` and each row's ``origin`` (its row
    of ``t0``, None for a row the edit added). Its answer holds only strings and frozensets, so a
    kept one is returned as it is."""
    n = len(texts)
    from . import cfg as _cfg
    m0 = _barrier_result(t0, _call_abi(t0, _cfg.metas_for(t0)))
    bare = [t.split(";", 1)[0].strip() for t in texts]
    metas = _barrier_result(bare, _call_abi(bare, metas))

    def reads(m):
        return {str(r) for r in m[0]} - _FIXED_READS

    def transfer(m):
        # BSSY, BSYNC and BREAK decide where diverged lanes resume, so they decide what runs too
        return m[3].startswith(_TRANSFER_ROOTS + ("BSSY", "BSYNC", "BREAK"))

    at = {a: k for k, a in enumerate(addrs)}

    def _landing(k):
        # a landing on rows the edit inserted, none a transfer, is a landing on the first original
        # row past them: a row inserted at a label leaves the branch where it was
        while k < n and origin[k] is None and not transfer(metas[k]):
            k += 1
        return origin[k] if k < n else None

    def same(k, q):
        if transfer(metas[k]) or transfer(m0[q]):
            # its guard, opcode and operands, a literal aside, since a target or base moves with
            # the rows; and a target it names lands on the same row of the original
            te, tq = _target_of(_cfg._row_text(texts[k]))[1], _target_of(_cfg._row_text(t0[q]))[1]
            if (te is None) != (tq is None):
                return False
            if te is not None and (te % 16 or _landing(at[te]) != tq // 16 if te in at else True):
                return False
            return _HEX.sub("#", _cfg._row_text(texts[k])) == _HEX.sub("#", _cfg._row_text(t0[q]))
        a, b = _cfg._row_text(texts[k]), _cfg._row_text(t0[q])
        la, lb = _HEX.findall(a), _HEX.findall(b)
        if a != b and len(la) == len(lb) == 1 and _HEX.sub("#", a) == _HEX.sub("#", b) \
                and metas[k][3] == "MOV" and metas[k][3] == m0[q][3] \
                and {str(r) for r in metas[k][1]} & returns and returns_only(k):
            # a return address the rows moved (MOV R30, 0x6420 before a CALL.REL, which a RET
            # reads): the same while both name the same row of the original. Only
            # a plain MOV of the address whose value only RETs read (an IADD3 on
            # R20, or a MOV R4 an ISETP also compares, means a value, not a landing)
            te, tq = int(la[0], 16), int(lb[0], 16)
            return te in at and tq % 16 == 0 and _landing(at[te]) == tq // 16
        return a == b
    succ = _row_succ(bare, addrs, metas)

    def returns_only(k):
        # every row the value row k writes reaches along the paths from it reads it only as a
        # return address: a RET, or a copy handing it on (_copy_of) (matched by name
        # over the whole program, any later reuse of R20 refused every kernel with a call)
        seen = {(k, str(r)) for r in metas[k][1]}
        todo = list(seen)
        while todo:
            x, r = todo.pop()
            for y in (succ[x] if succ[x] is not None else [None]):
                if y is None:
                    return False
                if r in reads(metas[y]):
                    cp = _copy_of(bare[y])
                    if cp is not None and cp[1] == r:
                        new = [(y, cp[0])]
                    elif metas[y][3].startswith("RET"):
                        new = []
                    else:
                        return False
                    for st in new:
                        if st not in seen:
                            seen.add(st)
                            todo.append(st)
                if r in {str(w) for w in metas[y][1]} and not bare[y].startswith("@"):
                    continue
                if (y, r) not in seen:
                    seen.add((y, r))
                    todo.append((y, r))
        return True
    # the registers a kept RET's return address is computed from (the callee may copy it first)
    returns = set().union(*(reads(metas[k]) for k in range(n)
                            if origin[k] is not None and metas[k][3].startswith("RET")))
    todo = list(returns)
    while todo:
        r = todo.pop()
        for k in range(n):
            if origin[k] is not None and r in {str(x) for x in metas[k][1]}:
                new = reads(metas[k]) - returns
                returns |= new
                todo.extend(new)
    def within_run(k):
        # an inserted transfer whose target lies in its own run of inserted rows, or on the original
        # row that run falls into, adds no path between the original's rows: lanes leave the run only
        # where they did before (an inline SASS block's polling loop). One with no literal
        # target (an EXIT, a BRX, a RET) still counts
        lo, hi = k, k
        while lo > 0 and origin[lo - 1] is None:
            lo -= 1
        while hi < n and origin[hi] is None:
            hi += 1
        te = _target_of(_cfg._row_text(texts[k]))[1]
        return hi < n and te in at and lo <= at[te] <= hi
    changed = [k for k in range(n) if origin[k] is None or not same(k, origin[k])]
    # the slice is the kept rows': an inserted row is judged by where its write goes (below)
    own = [k for k in range(n) if origin[k] is not None]
    want = set().union(*(reads(metas[k]) for k in own if transfer(metas[k])))
    writers = collections.defaultdict(list)
    readers = collections.defaultdict(list)
    for k in own:
        for r in metas[k][1]:
            writers[str(r)].append(metas[k])
        for r in reads(metas[k]):
            readers[r].append(k)
    def close(want):
        todo = list(want)
        while todo:
            for m in writers.get(todo.pop(), ()):
                new = reads(m) - want
                want |= new
                todo.extend(new)
    close(want)
    # an operand loaded from memory follows whatever stored there, so every store's operands
    # (its data and address) join the slice, in either program
    memory = any({str(r) for r in m[1]} & want and _reads_memory(t, m[3])
                 for t, m in [(bare[k], metas[k]) for k in own] + list(zip(t0, m0)))
    if memory:
        for m in [metas[k] for k in own] + list(m0):
            if _stores(m[3]):
                want |= reads(m)
        close(want)
    loads = set().union(*({str(r) for r in metas[k][1]} for k in own
                          if _reads_memory(bare[k], metas[k][3])))
    kept_transfers = [k for k in own if transfer(metas[k])]

    def fed(regs, mem=False):
        # the kept transfers a change to ``regs`` (or to memory) may reach through the kept rows
        # that read it, whatever the order: the branches it may turn
        f, todo = set(regs) | (loads if mem else set()), list(regs) + (list(loads) if mem else [])
        while todo:
            for k in readers.get(todo.pop(), ()):
                out = {str(r) for r in metas[k][1]}
                if memory and _stores(metas[k][3]):
                    out |= loads
                new = out - f
                f |= new
                todo.extend(new)
        return frozenset(k for k in kept_transfers if reads(metas[k]) & f)
    turned = []     # (why, the transfers it may turn, None when it cannot say)
    for k in changed:
        if transfer(metas[k]) and not (origin[k] is None and within_run(k)):
            turned.append(("row %d, %s, is a transfer the edit added or rewrote" % (k, texts[k]),
                           frozenset((k,))))
    # the rows that set a branch's operands, and the branches, keep their order, so each branch
    # reads the definition it read before
    last = None
    for k in range(n):
        if origin[k] is not None and ({str(r) for r in metas[k][1]} & want or transfer(metas[k])
                                      or (memory and _stores(metas[k][3]))):
            if last is not None and origin[k] < last[1]:
                turned.append(("row %d, %s, moved above original row %d, %s, so a branch may read "
                               "another definition" % (k, texts[k], last[1], t0[last[1]]), None))
                break
            last = (k, origin[k])
    spread = {}
    pred = [[] for _ in range(n)]
    for x, ss in enumerate(succ):
        for y in ss or ():
            pred[y].append(x)
    defs_of = {}

    def ret_defs(t):
        # the rows whose values a RET's return address may be computed from, along the paths to
        # it; None when one is loaded from memory or a successor cannot be read
        if t not in defs_of:
            got, seen = set(), {(t, r) for r in reads(metas[t])}
            todo = list(seen)
            while todo and got is not None:
                x, r = todo.pop()
                for p in pred[x]:
                    nxt = [(p, r)]
                    if r in {str(w) for w in metas[p][1]}:
                        # (a load, or a read of a uniform register: one warp-wide value that
                        # lanes on another path may write)
                        if _reads_memory(bare[p], metas[p][3]) or any(
                                x.startswith(("UR", "UP")) for x in reads(metas[p])):
                            got = None
                            break
                        got.add(p)
                        nxt = [(p, r2) for r2 in reads(metas[p])] + \
                            ([(p, r)] if bare[p].startswith("@") else [])
                    for st in nxt:
                        if st not in seen:
                            seen.add(st)
                            todo.append(st)
            defs_of[t] = None if got is None or any(ss is None for ss in succ) else got
        return defs_of[t]
    for k in changed:
        hit = sorted({str(r) for r in metas[k][1]} & want)
        if hit and origin[k] is not None:
            # by name, whatever the order (a value crosses a barrier or a uniform register the
            # paths do not show), but a RET counts only where its return address
            # may come from the row (by name, a rewritten IADD3 R20 after a call
            # reached the callee's RET R20, and a turned RET reaches every row)
            got = frozenset(t for t in fed(hit) if not metas[t][3].startswith("RET")
                            or ret_defs(t) is None or k in ret_defs(t))
            turned.append(("row %d, %s, writes %s, which a branch's operand is computed from"
                           % (k, texts[k], hit[0]), got))
    turned.extend(_inserted_reach(bare, addrs, metas, origin, want, memory, spread, _succ=succ))
    kept = {origin[k] for k in range(n) if origin[k] is not None}
    gone = [q for q in range(len(t0)) if q not in kept] + \
        [origin[k] for k in changed if origin[k] is not None]
    # what a rewritten row still writes, under the same guard, is followed from it (above)
    still = {origin[k]: {str(r) for r in metas[k][1]} for k in changed
             if origin[k] is not None and _GUARD_OF.match(bare[k]).group(0)
             == _GUARD_OF.match(t0[origin[k]]).group(0)}
    # an operand loaded from memory follows whatever stored there: a store the edit rewrites or
    # removes turns it, wherever it sits (an inserted one, where it reaches such a load: above)
    if memory:
        for k in changed:
            if origin[k] is not None and _stores(metas[k][3]):
                turned.append(("row %d, %s, may write memory a branch's operand is loaded from"
                               % (k, texts[k]), fed((), True)))
        for q in gone:
            if _stores(m0[q][3]):
                turned.append(("original row %d, %s, which may write memory a branch's operand is "
                               "loaded from, is gone or rewritten" % (q, t0[q]), fed((), True)))
    at_q = sorted((origin[k], k) for k in own)

    def place(q):
        # where original row q's lanes now go: the first row of what stands in its place, the run
        # of inserted rows before the first kept row past it (the edit's end when none is)
        i = bisect.bisect_right(at_q, (q, n))
        e = at_q[i][1] if i < len(at_q) else n
        while e > 0 and origin[e - 1] is None:
            e -= 1
        return e
    for q in gone:
        if transfer(m0[q]):
            # it decided where lanes went from its own place only (an inline block's stand-in)
            turned.append(("original row %d, %s, a transfer, is gone or rewritten" % (q, t0[q]),
                           frozenset((place(q),)) if place(q) < n else None))
        hit = sorted({str(r) for r in m0[q][1]} & want - still.get(q, set()))
        if hit:
            turned.append(("original row %d, %s, which writes %s that a branch's operand is "
                           "computed from, is gone or rewritten" % (q, t0[q], hit[0]), fed(hit)))
    if not turned:
        return None
    rows = None if any(t is None for _w, t in turned) else frozenset().union(*(t for _w, t in turned))
    if rows is not None and memory:
        # a turned branch that decides a store decides what another warp, block or launch may
        # load, so every branch a load feeds may turn too, wherever it sits (a
        # producer warp's flag that a consumer warp polls)
        past = _reached(bare, addrs, metas, rows)
        if past is None:
            rows = None
        elif any(_stores(metas[y][3]) and not metas[y][3].startswith("STL") for y in past):
            # (a RET only where its own return address is loaded: by name, a big kernel's R30
            # is fed by some load somewhere, and a turned RET reaches every row)
            rows = rows | frozenset(t for t in fed((), True) if not metas[t][3].startswith("RET")
                                    or ret_defs(t) is None)
    return turned[0][0], rows


def drop_vouched(arch, texts, his, addrs, n, stalls, ylds, wrtdb, readb, watdb,
                 rmetas, fsig, reference, cons, path_rows, inserted_windows,
                 law_only=None, law_kept=None, lepc=None, reach_kept=None):
    """``cons.infeasibilities`` without the records the reference vouches for.

    ``reach_kept``: a list that receives each record that stands only because the reach proof does
    not hold its rows, as with a row past a call the reach does not follow or past a trap. Its
    window is the reference's own rows word for word, in place, on rows a run reaches if every
    call that may return does, or if every trap resumes as well (_loose_rows), with every row
    pinned, no guard or conditional row, nothing inside it deciding whether the pair runs, and the
    walk's spacing the sum of the window's own stalls, so the window is the path it was timed on,
    unless the fill's program is the original word for word and every RET a callee reaches
    returns where the return proof says, so every path the walk times is one the original's run
    takes (_routes_own). Rows behind a branch over them, or after a call whose callee has no path
    to a RET (cfg._callee_may_return), never count. In that narrow case
    the fill keeps such a pair at NVIDIA's spacing, as main does, when raising it to its floor
    does not fit, and only while the edit leaves the program's control flow as it was
    (cfg.control_flow_change), so every way into the window is the original's own. The record
    stays in the returned list, so the fill tries the raise first. When the control flow changed,
    the record stays with a note naming what changed (cfg.control_flow_refusal), and the fill
    refuses it as the reach proof refuses any pair it cannot prove.

    ``law_only``: a function telling whether a fixed-latency record is the timing law's clamp
    alone on an inferred bound (partial.PartialFill._law_only). Such a record on a window NVIDIA
    left unchanged is then kept rather than refused, and appended to ``law_kept``.
    ``lepc``: the LEPC spelling of ``texts`` and the reference's, "absolute" (nvdisasm's) or
    "displacement" (CUDA Explorer's decoder's); with it, a system call cfg.proven_syscalls proves is a
    row with a known successor to the reach, the pristine region and the closed prefix. Without
    it every CALL stays unmodeled."""
    rt2, rh2 = reference[0], reference[1]
    rtx = [t.split(";", 1)[0].strip() for t in rt2]
    ctx = [t.split(";", 1)[0].strip() for t in texts]
    # targets compare by where they land, not by literal
    rtg = [_target_of(t) for t in rtx]
    ctg = [_target_of(t) for t in ctx]
    rctl = [analyze_deps.decode_ctrl(h) for h in rh2]
    own = own_rows(reference, n, addrs, lepc=lepc)
    # _loose_rows, rule (b)'s control-flow test and whether every route through the fill's program
    # is the original's own (_routes_own), each found on first need (each reads the whole
    # program); refused: {id(record): why the test refused the pair}
    loose, flow, routes_own, refused, turned = [], [], [], {}, []

    ra2 = reference[2] if len(reference) > 2 else \
        [16 * q for q in range(len(rt2))]
    r_at = {a: q for q, a in enumerate(ra2)}
    c_at = {a: k for k, a in enumerate(addrs)}

    def _flow_in(k, q, k0, q0, ln, cg=ctg, rg=rtg):
        # each program's targets are in its own frame: in-span landings must match
        tk, tq = cg[k][1], rg[q][1]
        if tk is None and tq is None:
            return True
        if tk is None or tq is None:
            return False
        ck, rq = c_at.get(tk), r_at.get(tq)
        if ck is None or rq is None:
            return False  # a landing on no row: unknown
        in_c = ck is not None and k0 <= ck < k0 + ln
        in_r = rq is not None and q0 <= rq < q0 + ln
        if not in_c and not in_r:
            return True
        return in_c and in_r and ck - k0 == rq - q0

    def _seg_match(k0, q0, ln):
        # same words, stepping and flowing alike
        if q0 < 0 or q0 + ln > len(rtx) or k0 + ln > n:
            return False
        return all(_row_match(k, q0 + k - k0)
                   and (k == k0 or _stepped(k, q0 + k - k0))
                   and _flow_in(k, q0 + k - k0, k0, q0, ln)
                   for k in range(k0, k0 + ln))

    def _own_window(w0, w1):
        # rows w0..w1 are their own reference rows, in order, and match them
        q0 = own.get(w0)
        return q0 is not None and all(own.get(k) == q0 + k - w0 for k in range(w0, w1 + 1)) \
            and _seg_match(w0, q0, w1 - w0 + 1)

    def _own_window_loose(which, w0, w1):
        # as _own_window, on _loose_rows' rows if every call returns (which 0) or if every trap
        # resumes as well (which 1). The rows-in-order test backs up _loose_rows' checks: every
        # map built here keeps a window's rows in order
        if not loose:
            loose.extend(_loose_rows(reference, n, addrs, lepc=lepc))
        m = loose[which]
        q0 = m.get(w0)
        return q0 is not None and all(m.get(k) == q0 + k - w0 for k in range(w0, w1 + 1)) \
            and _seg_match(w0, q0, w1 - w0 + 1)

    def _flow_change():
        # None when the edit leaves the program's control flow as it was, else what it changed
        # (cfg.control_flow_change, against _origin_map's whole original); fails closed
        if not flow:
            got = _origin_map(reference, n, addrs)
            if isinstance(got, str):
                flow.append(got)
            else:
                from . import cfg as _cfg
                try:
                    flow.append(_cfg.control_flow_change(
                        got[0], list(texts), got[2], before_addrs=got[1], after_addrs=list(addrs),
                        lepc=lepc, arch=arch))
                except Exception as e:  # noqa: BLE001 -- fail closed: the flow may have changed
                    flow.append("the control flow cannot be compared (%s)" % type(e).__name__)
        return flow[0]

    def _flow_kept(rec):
        # a window that is its own reference rows says nothing of whether the branches
        # before it still send lanes there. An always-taken @P0 BRA over the pair hid it from every
        # run of the original, and an edit that turns the ISETP setting P0 runs it for the first
        # time, so NVIDIA's spacing below the law is kept only while every branch reads what the
        # original's read (branches_turned); else the record says what changed
        if not turned:
            try:
                t = branches_turned(reference, ctx, addrs, rmetas)
                # the rows a run may reach past a turned transfer, None for every row: only a pair
                # there may run where the original's never ran
                turned.append((t, None if t is None or t[1] is None else
                               _reached(ctx, addrs, rmetas, t[1])))
            except Exception as e:  # noqa: BLE001 -- fail closed: a branch may decide otherwise
                turned.append((("the branches cannot be compared (%s)" % type(e).__name__, None),
                               None))
        t, past = turned[0]
        if t is None:
            return True
        rows = path_rows.get(id(rec)) or range(min(rec.i, rec.j), max(rec.i, rec.j) + 1)
        if past is not None and not any(k in past for k in rows):
            return True
        refused[id(rec)] = t[0]
        return False

    def _routes_own():
        # the fill's program is the whole original word for word and in place: the edit adds,
        # removes, moves and rewrites no row, as when it only frees stalls (control_flow_change's
        # first case, .reuse flags aside). And every RET a callee here reaches is one ReturnProof
        # ties to the callee's CALLs (cfg.unknown_transfers' unproven is empty), the returns main's
        # reach follows. Every route the walk times through the program is then one the
        # original's run takes. A RET no proof ties to its CALLs, such as one that reads an R20 no
        # row writes, may return anywhere, so a route the walk times through it may be no run's
        # and its spacing no spacing NVIDIA shipped; main refuses that pair, and so does this
        # (test_b200_fuzz_laws' test_an_unproven_return_vouches_for_nothing)
        if not routes_own:
            got = _origin_map(reference, n, addrs)
            from . import cfg as _cfg
            same = (not isinstance(got, str) and len(got[0]) == n
                    and list(got[1]) == list(addrs) and list(got[2]) == list(range(n))
                    and all(_cfg._row_text(a) == _cfg._row_text(b)
                            for a, b in zip(got[0], texts)))
            if same:
                try:
                    same = not _cfg.unknown_transfers(ctx, list(addrs),
                                                      _cfg.metas_for(ctx)).unproven
                except Exception:  # noqa: BLE001 -- an unread program proves no route
                    same = False
            routes_own.append(same)
        return routes_own[0]

    def _own_row(k):
        # row k is its own reference row, word for word
        q = own.get(k)
        return q is not None and _row_match(k, q)

    def _own_target(k):
        # row k is its own reference row, word for word, and its branch target is that row's
        q = own.get(k)
        if q is None or not _row_match(k, q):
            return False
        ck, rq = c_at.get(ctg[k][1]), r_at.get(rtg[q][1])
        return ck is not None and rq is not None and own.get(ck) == rq

    def _stepped(k, q):
        # a reference that leaves rows out has a gap where they ran
        return ra2[q] - ra2[q - 1] == addrs[k] - addrs[k - 1]

    def _row_match(k, q, cg=ctg, rg=rtg):
        rc = rctl[q]
        return (cg[k][0] == rg[q][0] and stalls[k] == rc[0]
                and ylds[k] == rc[1] and wrtdb[k] == rc[2]
                and readb[k] == rc[3]
                and not (rc[4] & ~watdb[k])
                and (rh2[q] & REUSE_MASK) == (his[k] & REUSE_MASK))

    # the region reads a local call's return-address bake and its RET's base by where they land, in
    # each program as sass_sched.retaddr proves it on its own: a body moved whole behind new rows keeps
    # their meaning, and the edit lane re-bakes them. A call is modeled only when the reference starts
    # at the original's first row, so the region is the original run from its entry, and the proof is
    # asked only of a program whose calls all have the form
    facts_c = facts_r = None
    # a switch is modeled, like a call, only when the reference starts at the original's first row, so the region
    # is the original run from its entry and no row it waives is one the original skipped; then a reference with
    # no tables, or one that cannot be read, gives {}, which no switch inside the region matches
    ref_tables = (_reference_landings(reference, ra2) or {}) if ra2 and ra2[0] == 0 else None
    if ra2 and ra2[0] == 0 and _calls_to_model(ctx, rmetas):
        facts_c = _return_facts(ctx, addrs, lepc)
        if facts_c is not None and facts_c[0]:
            facts_r = _return_facts(rtx, ra2, lepc, landings=ref_tables or None)
    ctg_r = _returns_spelled(ctx, addrs, ctg, facts_c)
    rtg_r = _returns_spelled(rtx, ra2, rtg, facts_r)
    region = _pristine_region(
        texts, addrs, rmetas,
        lambda k, q: _row_match(k, q, ctg_r, rtg_r) and (q == 0 or _stepped(k, q))
        and _flow_in(k, q, k - q, 0, len(rtx), ctg_r, rtg_r),
        len(rtx), wrtdb, readb, watdb, lepc=lepc, facts=facts_c, ref_tables=ref_tables)
    _back = []

    def _closed_prefix_end(w1):
        # smallest w >= w1 whose prefix no later edge re-enters; None without a CFG
        if not _back:
            _back.append(_prefix_back_edges(texts, addrs, rmetas, lepc=lepc))
        edges = _back[0]
        if edges is None:
            return None
        spans = sorted((d, s - 1) for s, d in edges if d < s)
        w = w1
        for lo, hi in spans:
            if lo <= w <= hi:
                w = hi + 1
        return w if w < n else None

    def _outside_bssy_rearms(w):
        # a diverged lane's BSSY past w can move where a prefix BSYNC resumes,
        # an edge no closure test sees: compare with every later BSSY as a NOP
        if "bsync" not in touched:
            from .cfg import bsync_resume, proven_landings
            # read once: the NOP'd copy has another function_key
            touched["landings"] = proven_landings(
                ctx, [m[3] for m in rmetas],
                {a: i for i, a in enumerate(addrs)})
            touched["bsync"] = bsync_resume(
                ctx, addrs, rmetas, landings=touched["landings"])
        full = touched["bsync"]
        mine = {k: v for k, v in full.items() if k <= w}
        if not mine:
            return False
        # a BSSY that is its own reference row, whose target is its own reference row's target,
        # re-armed the BSYNC in the pre-edit kernel too: only the others count
        outside = [k for k in range(w + 1, n)
                   if rmetas[k][3] == "BSSY" and not _own_target(k)]
        if any(rmetas[k][3] == "CALL" and not _own_row(k) for k in range(w + 1, n)):
            # a new call's routine may re-arm B0 to B5 (the return cells measured only B6 to
            # B11 kept), so it may move where any prefix BSYNC resumes
            return True
        if not outside:
            return False
        from .cfg import bsync_resume
        nop = classify_cached("NOP")
        t2 = list(ctx)
        m2 = list(rmetas)
        for k in outside:
            t2[k], m2[k] = "NOP", nop
        alone = bsync_resume(t2, addrs, m2,
                             landings=touched["landings"])
        return any(alone.get(k) != v for k, v in mine.items())

    def _whole_program():
        # a reference that lost its entry rows would match by steps alone
        return len(rtx) == n and ra2[0] == addrs[0] and \
            _seg_match(0, 0, n)

    def _closed_prefix_vouches(hi):
        # the closed prefix holding hi must be the reference's own from its entry
        w = _closed_prefix_end(hi)
        return w is not None and w < len(rtx) and \
            ra2[0] == addrs[0] and _seg_match(0, 0, w + 1) and \
            not _outside_bssy_rearms(w) and \
            not _new_rows_write_shared(w)

    def _new_rows_write_shared(w):
        # a new row past the prefix can write a UR or predicate the prefix's
        # other lanes read; a new BSSY/BMOV/BREAK re-arms a prefix BSYNC's B-reg;
        # a new CALL may do either
        read = set()
        bsync = False
        for k in range(w + 1):
            read.update(x for x in rmetas[k][0]
                        if _WARP_SHARED.fullmatch(str(x)))
            bsync = bsync or rmetas[k][3] == "BSYNC"
        if not read and not bsync:
            return False
        ref_past = {rtg[q][0] for q in range(w + 1, len(rtg))}
        for k in range(w + 1, n):
            if cons.stall_pinned(k) and ctg[k][0] in ref_past:
                continue
            if rmetas[k][3] == "CALL":
                # a new call's routine writes what no row here shows: the ABI lets it write
                # uniform registers, uniform predicates and B0 to B5, and the return cells
                # measured only the R registers and B6 to B11 (CFG.md "System calls")
                return True
            if read & set(map(str, rmetas[k][1])):
                return True
            if bsync and rmetas[k][3] in ("BSSY", "BMOV", "BREAK"):
                return True
        return False

    def _below_contract(rec):
        # a floor record below its pair's strong contract
        if rec.rule not in ("raw", "raw_or_dep", "contract") or \
                rec.achieved is None or not (0 <= rec.i < n and
                                             0 <= rec.j < n):
            return False
        ct = contract_guard.pair_contract(
            arch, fsig[rec.i], fsig[rec.j], rec.reg)
        return ct is not None and rec.achieved < ct

    touched = {}

    def _inserted_run(k, dest, origin):
        # the edit's rows from row k up to the row whose origin is original row dest: rows the
        # edit added, each one _lengthened_nosb_war allows inside a window (an
        # _INSERTED_WINDOW_ROOTS root, no target, no predicate written). (dest, what they write),
        # or None when the run holds any other row or does not end on dest's row
        writes = set()
        while k is not None and 0 <= k < n and origin[k] is None:
            meta = rmetas[k]
            if meta[3] not in _INSERTED_WINDOW_ROOTS or ctg[k][1] is not None or \
                    any(_PRED_REG.fullmatch(str(x)) for x in meta[1]):
                return None
            writes |= set(meta[1])
            k += 1
        if k is None or not 0 <= k < n or origin[k] != dest:
            return None
        return dest, writes

    def _bridged_original():
        # KernelBox's reference leaves out a row whose words the edit changed, and a branch whose
        # span gained inserted rows changes its target literal: ktime's clock rows in a loop body
        # left the back edge out of demo_tensor_core_profiling's reference on sm_120a (10-31). The
        # row map's whole original program bridges such gaps only when the edit runs the
        # original's control flow, with straight-line rows added on its edges:
        # - the edit keeps every original row exactly once and in order, so no kept row moved or
        #   was copied past the window, which the alignment below w1 would not see;
        # - each of those rows is the original's word for word, its target literal aside, and
        #   each branch lands, across nothing but rows the window rule allows, on the row whose
        #   origin is the original's target. A kept branch whose displacement held over inserted
        #   rows lands elsewhere, though its re-expressed words match;
        # - no row the edit added is a control row (cfg.flow_row, the set rule (b)'s test reads)
        #   or names a target, so the edit adds no edge;
        # - a gap row's next row reaches the original's next row the same way;
        # - every row the edit added writes only registers and predicates dead at the next
        #   original row (_ref_live checks it once liveness is known), so the edit never changes
        #   a value an original row reads, a guard among them. Its own reads of what it wrote
        #   stay its own, as with no gap.
        # (the original's texts, their pcs, each reference row's original row, and the runs of
        # added rows as (the original row they reach, what they write)) or None
        from .cfg import flow_row
        x = reference[3] if len(reference) > 3 else None
        if not (isinstance(x, dict) and "original" in x):
            return None     # only a row map's original sits at pc 16 * row
        got = _origin_map(reference, n, addrs)
        if isinstance(got, str):
            return None
        ot, opcs, origin = got
        if [p for p in origin if p is not None] != list(range(len(ot))):
            return None
        have = {a // 16 for a in ra2}
        runs = []
        nxt = None      # the next original row at or after row k, walking back from the end
        reach = [None] * n
        for k in range(n - 1, -1, -1):
            nxt = origin[k] if origin[k] is not None else nxt
            reach[k] = nxt
        for k in range(n):
            p = origin[k]
            if p is None:
                root = rmetas[k][3]
                if ctg[k][1] is not None or _unmodeled_transfer(root) or \
                        root in _WINDOW_CONTROL_ROOTS or flow_row(root):
                    return None
                if reach[k] is not None:
                    runs.append((reach[k], set(rmetas[k][1])))
                continue
            words, target = _target_of(ot[p])
            if ctg[k][0] != words or (target is None) != (ctg[k][1] is None):
                return None
            if target is not None:
                if target % 16 or not 0 <= target // 16 < len(ot):
                    return None
                runs.append(_inserted_run(c_at.get(ctg[k][1]), target // 16, origin))
            if p not in have and p + 1 < len(ot):
                runs.append(_inserted_run(k + 1, p + 1, origin))
            if None in runs:
                return None
        return ot, opcs, [a // 16 for a in ra2], runs

    def _ref_live():
        # live_before[q]: registers a path from reference row q reads before a kill; None unknown
        if "live" in touched:
            return touched["live"]
        touched["live"] = None
        # needs the whole original program: from pc 0, ending in a terminator, with no gap or
        # every gap bridged by the row map's original (_bridged_original)
        if not rtx or ra2[0] != 0:
            return None
        if all(ra2[z] - ra2[z - 1] == 16 for z in range(1, len(ra2))):
            otx, opc, row_of, runs = rtx, ra2, list(range(len(rtx))), []
        else:
            got = _bridged_original()
            if got is None:
                return None
            otx, opc, row_of, runs = got
        last = len(otx) - 1
        while last > 0 and otx[last].startswith("NOP"):
            last -= 1
        if not _UNCONDITIONAL_END.match(otx[last]):
            return None
        from .cfg import build_cfg as _bc, metas_for as _mf
        st = collections.Counter()
        # the verifier's refined view
        rmf = _mf(otx)
        rcfg = _bc(otx, opc, rmf, stats=st)
        if st["bra_unresolved"] or st["term_indirect"] or st["bssy_unresolved"]:
            return None
        info = []
        for t, m in zip(otx, rmf):
            if m is None:
                return None
            info.append((set(m[0]), set(m[1]), t.startswith("@")))
        blocks = rcfg.blocks
        live_in = {b: set() for b in range(len(blocks))}

        def scan(b, out):
            lo, hi = blocks[b]
            live, before = set(out), {}
            for q in range(hi - 1, lo - 1, -1):
                rd, wr, guarded = info[q]
                if not guarded:
                    live -= wr
                live |= rd
                before[q] = set(live)
            return live, before

        changed = True
        while changed:
            changed = False
            for b in range(len(blocks) - 1, -1, -1):
                out = set()
                for v, _k in rcfg.succ.get(b, ()):
                    out |= live_in[v]
                new_in, _ = scan(b, out)
                if new_in != live_in[b]:
                    live_in[b] = new_in
                    changed = True
        before = {}
        for b in range(len(blocks)):
            out = set()
            for v, _k in rcfg.succ.get(b, ()):
                out |= live_in[v]
            before.update(scan(b, out)[1])
        # a bridge's added rows write only registers dead where they rejoin the original
        if any(writes & before.get(dest, writes) for dest, writes in runs):
            return None
        # by reference row, as the window reads them
        live = {q: before[p] for q, p in enumerate(row_of) if p in before}
        touched["live"] = live
        touched["block_of"] = [rcfg.block_of[p] for p in row_of]
        return live

    def _lengthened_nosb_war(rec):
        # Opt-in (ktime's apply-project, which owns control-flow identity): an
        # unscoreboarded floor-met or held S4 whose window is reference rows in
        # one block plus inserted clock/uniform moves. Inserts write only dead
        # registers and no predicate, touch no memory or branch, and only
        # lengthen spacing; a hazard they add is its own record.
        if not inserted_windows or not _vouchable_nosb_s4(rec):
            return False
        w0, w1 = sorted((rec.i, rec.j))
        if not (0 <= w0 < w1 < n) or w1 - w0 > 64:
            return False
        live = _ref_live()
        if live is None or any(_unmodeled_transfer(m[3]) for m in rmetas):
            return False
        for k in range(w0, w1 + 1):
            root = rmetas[k][3]
            if _unmodeled_transfer(root) or ctg[k][1] is not None or \
                    root in _WINDOW_CONTROL_ROOTS:
                return False
        aligned, q = {}, 0
        for k in range(w1 + 1):
            if q < len(rtx) and (q == 0 or ra2[q] - ra2[q - 1] == 16) \
                    and _row_match(k, q):
                aligned[k] = q
                q += 1
                continue
            meta = rmetas[k]
            writes = set(meta[1])
            # writes only registers dead before the next reference row, and no predicate
            if meta[3] not in _INSERTED_WINDOW_ROOTS or \
                    ctg[k][1] is not None or q not in live or \
                    (writes & live[q]) or \
                    any(_PRED_REG.fullmatch(str(x)) for x in writes):
                return False
        if w0 not in aligned or w1 not in aligned:
            return False
        bo = touched["block_of"]
        return bo[aligned[w0]] == bo[aligned[w1]]

    def _grandfathered(rec):
        if rec.rule == "scoreboard" and (rec.walk_rule is None or rec.walk_kind is None):
            # fail closed: a record not filed by scoreboard_record (built bare, read back from
            # JSON or from a pickle made before the fields) does not say what the walk found
            return False
        if _lengthened_nosb_war(rec):
            return True
        # a below-contract read is vouched like a raw floor record
        loop = rec.rule in LOOP_RULES
        if rec.rule not in _VOUCHED_RULES and not loop:
            return False
        if loop and id(rec) not in path_rows:
            return False    # a carried window wraps its back edge: only its loop's rows vouch
        if _below_contract(rec) and not all(
                cons.stall_pinned(k) for k in (
                    path_rows.get(id(rec)) or
                    range(min(rec.i, rec.j), max(rec.i, rec.j) + 1))
                if 0 <= k < n):
            # a free or edited row keeps a below-contract read checked
            return False
        i0, j0 = rec.i, rec.j
        one_row = False
        if (rec.rule == "scoreboard" and j0 == -1
                and rec.walk_rule in _ONE_ROW_RULES):
            one_row = True
            # an allocation record spans its row alone: only the pristine region
            # or the whole program vouch (cfg walk X3 records stay refused)
            j0 = i0
        if not (0 <= i0 < n and 0 <= j0 < n):
            return False
        if id(rec) in path_rows:
            # a path sum [i..j] does not bound: only the region or the whole program vouches
            rows = path_rows[id(rec)]
            if rec.rule == "alloc-drain" and not (
                    all(_own_row(k) for k in rows) and _routes_own()):
                # a drain window the walk timed along a route out of its rows (a branch, a call,
                # a RET) is spaced by that route, so it gets main's boundary for a pair timed
                # along a route (_reach_only): every row the route runs is its own reference row
                # on the reach proof, never a row behind a return no proof ties to its CALLs, and
                # the route is one the original's run takes (_routes_own: the original in place,
                # every RET proven). The region, the whole program and the closed prefix match
                # words; they say nothing of where a RET returns
                return False
            if region is not None and all(
                    region[0] <= k < region[1] for k in rows):
                # (a region lanes now reach through a turned branch ran nowhere before)
                return rec.rule == "scoreboard" or _flow_kept(rec)
            if _whole_program():
                return True
            return _closed_prefix_vouches(max(rows))
        w0, w1 = min(i0, j0), max(i0, j0)
        if region is not None and region[0] <= w0 and w1 < region[1]:
            return rec.rule == "scoreboard" or _flow_kept(rec)
        # a guarded or conditional row needs the positional prefix
        guarded = any(ctx[k].startswith("@")
                      or stall_rows.conditional_row(ctx[k])
                      for k in range(w0, w1 + 1))
        if rec.rule == "scoreboard":
            if _whole_program():
                return True
            if one_row or rec.walk_rule not in _PREFIX_RULES:
                return False
            return _closed_prefix_vouches(w1)
        if guarded:
            # with an edit after the window, the prefix must have no back edge into it
            if w1 >= len(rtx):
                return False
            # no edit anywhere: every guarded window is nvcc's own word
            if _whole_program():
                return True
            # a back edge from past w1 needs the whole loop: the closed prefix
            return _closed_prefix_vouches(w1)
        return _own_window(w0, w1) and _flow_kept(rec)

    def _law_only(rec):
        # the clamp holds every spacing the scheduler writes to the timing law, but a
        # compiler word below an inferred bound is NVIDIA's authority for its own code. A
        # straight RAW record on pinned rows that are their own reference window is the law's
        # alone when law_only says so. A window an edit touched is not its own reference
        # window, so the clamp holds there.
        if law_only is None or id(rec) in path_rows or not (
                rec.rule == "raw" or (rec.rule == "raw_or_dep" and rec.dep == "RAW")):
            return False
        w0, w1 = rec.i, rec.j
        if not (0 <= w0 < w1 < n) or not all(
                cons.stall_pinned(k) for k in range(w0, w1 + 1)):
            return False
        if not _own_window(w0, w1):
            return False
        # A guard's predicate is defined before the window, and a conditional transfer's
        # operand too, so equal words prove nothing about whether the pair runs: an edit to that
        # definition can make two exclusive rows run together, or a pair a constant-false guard
        # or an always-taken transfer kept apart run straight. The prefix must be the
        # reference's own from its entry, as _grandfathered asks.
        if run_decided(ctx, w0, w1, rec.reg, rmetas) and not (
                w1 < len(rtx) and (_whole_program() or _closed_prefix_vouches(w1))):
            return False
        return _flow_kept(rec) and law_only(rec)

    def _route_kept(rec):
        # rule (b) for a drain window the walk timed along a route (path_rows), as main keeps a
        # pair it timed along a route: only when the fill's program is the original in place
        # with every RET proven (_routes_own), so the route is one the original's run takes, and
        # then at the spacing the walk timed. Every row the route runs is pinned, NVIDIA's own
        # word in place, unguarded and no conditional transfer, on the rows a run reaches if
        # every call returns or every trap resumes as well (_loose_rows)
        rows = path_rows[id(rec)]
        if rec.floor is None or rec.achieved is None or not _routes_own():
            return False
        if not all(0 <= k < n and cons.stall_pinned(k) and not ctx[k].startswith("@")
                   and not stall_rows.conditional_row(ctx[k]) for k in rows):
            return False
        if not loose:
            loose.extend(_loose_rows(reference, n, addrs, lepc=lepc))
        if not any(all(m.get(k) is not None and m.get(k) == r_at.get(addrs[k])
                       and _row_match(k, m[k]) for k in rows) for m in loose):
            return False
        why = _flow_change()
        if why is not None:
            refused[id(rec)] = why
        return why is None

    def _reach_only(rec):
        # the reach alone keeps this pair from being NVIDIA's own (reach_kept). A record timed
        # along a route (path_rows) is spaced by the rows the route runs, not by its window, so
        # its window matching says nothing of it; _grandfathered decides every routed record
        # the checks and tests built first (by the region, the whole program or the closed
        # prefix), and this test backs that up. A TRY_ALLOC drain window is one more
        # fixed-latency record: straight, it is held as main's pairs are, and timed along a
        # route, as main's routed pairs are (_route_kept)
        if rec.rule == "alloc-drain" and id(rec) in path_rows:
            return _route_kept(rec)
        if rec.rule not in ("raw", "raw_or_dep", "war", "waw", "alloc-drain") or \
                id(rec) in path_rows or rec.floor is None or rec.achieved is None:
            return False
        w0, w1 = sorted((rec.i, rec.j))
        if not (0 <= w0 < w1 < n) or not all(cons.stall_pinned(k) for k in range(w0, w1 + 1)):
            return False
        # the walk timed the pair along its window's own rows (verify_schedule adds each row's
        # stall), so the window is the path its spacing was measured on. A pair it timed through a
        # call or a branch out of the window (a MOV R4 that a callee's RET R4 reads) is spaced by
        # the rows that path runs, which the window's match says nothing of, unless the fill's
        # program is the original itself and every return on it is proven (_routes_own): then
        # that path is the original's own, and the pair is kept at the spacing the walk timed, as
        # main keeps it (the unedited divide subroutine's MOV R4 ->
        # RET R4, 15 cycles under a law of 16, refused)
        if rec.achieved != sum(stalls[w0:w1]) and not _routes_own():
            return False
        # run_decided backs up the guard test: each row it flags is guarded or a conditional
        # transfer
        if any(ctx[k].startswith("@") or stall_rows.conditional_row(ctx[k])
               for k in range(w0, w1 + 1)) or run_decided(ctx, w0, w1, rec.reg, rmetas):
            return False
        # a record that reaches here is not _grandfathered, so its own window already failed;
        # the test backs that up
        if _own_window(w0, w1):
            return False
        if not (_own_window_loose(0, w0, w1) or _own_window_loose(1, w0, w1)):
            return False
        # rule (b) keeps the pair only while the edit leaves the control flow as it was, so every
        # way into the window is the original's own (CFG.md "Rows the reach cannot prove"); else
        # the record says what changed
        why = _flow_change()
        if why is not None:
            refused[id(rec)] = why
        return why is None

    def _saturated(rec):





        if rec.rule not in _SATURABLE_RULES or rec.floor is None or rec.achieved is None \
                or rec.achieved >= rec.floor:
            return False
        rows = path_rows.get(id(rec))
        if rows is not None:
            rows = [k for k in rows if k != rec.j]
        elif 0 <= rec.i < rec.j < n:
            rows = range(rec.i, rec.j)
        else:
            return False
        return bool(rows) and all(0 <= k < n and stalls[k] >= 15 for k in rows)

    out = []
    for r in cons.infeasibilities:
        if _saturated(r):
            out.append(r)
            continue
        if _grandfathered(r):
            continue
        if _law_only(r):
            if law_kept is not None:
                law_kept.append(r)
            continue
        if reach_kept is not None and _reach_only(r):
            reach_kept.append(r)
        elif id(r) in refused:
            from . import cfg as _cfg
            why = _cfg.control_flow_refusal(refused[id(r)])
            r = dataclasses.replace(r, note="%s; %s" % (r.note, why) if r.note else why)
        out.append(r)
    return out
