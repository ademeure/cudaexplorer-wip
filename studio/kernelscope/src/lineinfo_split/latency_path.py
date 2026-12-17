"""Latency-model inputs that need no class table: the SASS control bits of a record, and
the executed-path reconstruction (the block sequence one warp took, from value-trace
evidence), plus ptxas's own stall spacing as calibration data. latency re-exports them."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import sasstext
from .sasstext import base_opcode


# the control-word barrier index meaning "no barrier"
NO_BARRIER = 7

# scoreboard barriers per warp (SB0..SB5)
NUM_BARRIERS = 6


def _norm_barrier(v: Any) -> Optional[int]:
    """Barrier index from a ctrl field: 0..5 valid, 7/None/absent = none."""
    if v is None:
        return None
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if 0 <= v < NUM_BARRIERS else None


def _norm_wait(v: Any) -> Optional[Tuple[int, ...]]:
    """Wait set from a ctrl field: bitmask, iterable of indices, or None when absent
    (unknown, may be inferred, flagged) as opposed to ``()`` (known: no wait)."""
    if v is None:
        return None
    if isinstance(v, int):
        return tuple(b for b in range(NUM_BARRIERS) if v & (1 << b))
    if isinstance(v, (list, tuple, set, frozenset)):
        return tuple(sorted({int(b) for b in v if 0 <= int(b) < NUM_BARRIERS}))
    return None


@dataclass(frozen=True)
class Ctrl:
    """Normalized control bits for one instruction."""
    stall: int
    yield_: bool
    rbar: Optional[int]
    wbar: Optional[int]
    wait: Optional[Tuple[int, ...]]   # None = wait field absent from schema
    missing: bool                     # whole ctrl dict absent -> stall assumed
    stall_missing: bool


def read_ctrl(insn: Mapping[str, Any]) -> Ctrl:
    """Control bits of an artifact record; absences are recorded, never papered over."""
    c = insn.get("ctrl")
    if not isinstance(c, Mapping):
        return Ctrl(stall=1, yield_=False, rbar=None, wbar=None, wait=None,
                    missing=True, stall_missing=True)
    stall = c.get("stall")
    stall_missing = stall is None
    try:
        stall = 1 if stall is None else int(stall)
    except (TypeError, ValueError):
        stall, stall_missing = 1, True
    return Ctrl(stall=stall,
                yield_=bool(c.get("yield", False)),
                rbar=_norm_barrier(c.get("rbar")),
                wbar=_norm_barrier(c.get("wbar")),
                wait=_norm_wait(c.get("wait")),
                missing=False,
                stall_missing=stall_missing)


# the whole-path replay never chains more instructions; longer is truncated at a block
# boundary and flagged
MAX_PATH_INSNS = 20000

_MAX_ENUM = 500_000        # count-assignment enumeration cap (fail closed)
_MAX_WALK = 120_000        # walk step cap
_MAX_BACKTRACK = 4096      # walk choice-point cap
_MAX_LOOP_COUNT = 4096     # per-loop-block execution-count cap

# memory-access opcodes: each unpredicated firing performs its access, so SASS row counts x
# execution counts tie exactly to traced instance counts. Const-bank loads (LDC/ULDC/LDCU)
# are absent on purpose: they set up addresses and would fabricate instances.
_MEM_OPS = frozenset({
    "LDG", "LD", "LDS", "LDL", "LDSM",
    "STG", "ST", "STS", "STL",
    "ATOM", "ATOMG", "ATOMS", "RED", "LDGSTS",
})

_CALL_BASES = sasstext.CALL_ROOTS   # one copy — the drift that



_MAX_SOLUTIONS = 64        # candidate-path pool cap (fail closed beyond)

_EXIT_ROOTS = sasstext.EXIT_ROOTS

# rows with no source operation of their own, excluded by the flagged arith-evidence fallback
_SUPPORT_BASES = frozenset({
    "MOV", "UMOV", "NOP", "BSSY", "BSYNC", "BRA", "BREAK", "EXIT", "RET",
    "PLOP3", "UPLOP3", "P2R", "R2P", "S2R", "CS2R",
})

_WIDTH_SUFFIX = {"128": 16, "64": 8, "32": 4, "U8": 1, "S8": 1, "U16": 2, "S16": 2}


def _mem_row_units(sass: str, elem_bytes: int) -> int:
    """Traced source instances one firing of this memory row covers: access width (from the
    opcode's modifiers, default 32-bit) / element size."""
    tok = sasstext.strip_guard(sass).split(None, 1)[0]
    width = 4
    for m in reversed(tok.split(".")[1:]):
        if m in _WIDTH_SUFFIX:
            width = _WIDTH_SUFFIX[m]
            break
    return max(1, width // max(1, elem_bytes))


def _is_predicated(sass: str) -> bool:
    return sass.lstrip().startswith("@")


@dataclass
class ExecutedPath:
    """Evidence-grounded executed path; unresolved regions must use isolated blocks.

    sequence is visit order; counts covers the full reconstruction and sources labels
    trace-memory, assumed arithmetic, structural and inferred counts. flags explain
    ambiguity/divergence/missing evidence/caps. A truncated sequence is a prefix:
    replayed_insns/total_insns and visits quantify it; consumers must expose prefix
    issue timing rather than presenting it as a whole-path result."""
    resolved: bool
    sequence: List[int] = field(default_factory=list)
    counts: Dict[int, int] = field(default_factory=dict)
    sources: Dict[int, str] = field(default_factory=dict)
    evidence: List[dict] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    truncated: bool = False
    total_insns: int = 0
    replayed_insns: int = 0
    total_visits: int = 0            # block visits in the FULL walk (pre-cut)
    warp: Optional[int] = None


def _natural_loops(n_blocks: int, edges, reachable) -> Dict[int, set]:
    """header block -> natural-loop body blocks (header included), from RPO back edges."""
    preds: Dict[int, List[int]] = {b: [] for b in reachable}
    for u, v, _k in edges:
        if u in reachable and v in reachable:
            preds.setdefault(v, []).append(u)
    loops: Dict[int, set] = {}
    for u, v, k in edges:
        if k != "back" or u not in reachable or v not in reachable:
            continue
        body = loops.setdefault(v, {v})
        stack = [u]
        while stack:
            b = stack.pop()
            if b in body:
                continue
            body.add(b)
            stack.extend(p for p in preds.get(b, []) if p not in body)
    return loops


def _walk_counts(entry: int, counts: Dict[int, int],
                 succs: Dict[int, List[Tuple[int, str]]],
                 retire_ok, max_steps: int = _MAX_WALK,
                 avoid: Optional[List[int]] = None
                 ) -> Tuple[Optional[List[int]], Optional[str]]:
    """Realize ``counts`` as one warp's block walk from ``entry`` (bounded backtracking): its
    existence is single-warp flow feasibility. ``avoid``: return the next distinct walk,
    the caller's uniqueness probe (one count assignment can have several visit orders)."""
    rem = dict(counts)
    if rem.get(entry, 0) < 1:
        return None, "entry-count-zero"
    seq = [entry]
    rem[entry] -= 1
    trail: List[Tuple[int, dict, List[int], int]] = []   # (seq_len, rem, cands, next)
    steps = 0
    backtracks = 0
    cur = entry
    while True:
        steps += 1
        if steps > max_steps:
            return None, "walk-capped"
        cands = [v for v, _k in succs.get(cur, []) if rem.get(v, 0) > 0]
        # stay in the loop first (back-edge target first)
        back = {v for v, k in succs.get(cur, []) if k == "back"}
        cands.sort(key=lambda v: (v not in back, v))
        if cands:
            if len(cands) > 1:
                trail.append((len(seq), dict(rem), cands, 1))
            cur = cands[0]
            seq.append(cur)
            rem[cur] -= 1
            continue
        if all(c == 0 for c in rem.values()) and retire_ok(cur) \
                and (avoid is None or seq != avoid):
            return seq, None
        while trail:
            slen, srem, scands, nxt = trail[-1]
            if nxt >= len(scands):
                trail.pop()
                continue
            backtracks += 1
            if backtracks > _MAX_BACKTRACK:
                return None, "walk-capped"
            trail[-1] = (slen, srem, scands, nxt + 1)
            del seq[slen:]
            rem = dict(srem)
            cur = scands[nxt]
            seq.append(cur)
            rem[cur] -= 1
            break
        else:
            return None, "no-walk"


def executed_path(flow: Mapping[str, Any],
                  trace_summary: Mapping[str, Any],
                  insns: Optional[Sequence[Mapping[str, Any]]] = None,
                  max_insns: int = MAX_PATH_INSNS) -> ExecutedPath:
    """Reconstruct the block sequence one warp executed, from the CFG and the value trace's
    per-part evidence. ``trace_summary``: ``{"warp", "parts": {part_idx: {"trips",
    "trips_full", "rows", "cond", "elem_bytes", "divergent", "elided"}}}``.

    Rules (docs/LATENCY_MODEL.md §2.1): memory rows (LDC excluded) are exact equations
    over unpredicated rows, and counts must admit a single-warp walk; arithmetic rows are
    used only for loop blocks without memory evidence (flagged ``arith-evidence``); loops
    with no evidence get count <= 1 (``count-inferred``). Remaining ambiguity runs two
    labelled stages (``full-lane-disambiguation``, ``shortest-path-assumed``); still
    ambiguous is ``path-ambiguous``, no walk ``trace-cfg-disagree``, and the caller falls
    back to the isolated per-block model."""
    flags: List[str] = []
    evidence: List[dict] = []
    blocks = flow.get("blocks") or []
    edges = [tuple(e) for e in (flow.get("edges") or [])]
    if not blocks:
        return ExecutedPath(False, flags=["no-blocks"])
    if (flow.get("flags") or {}).get("indirect_branch_unresolved"):
        return ExecutedPath(False, flags=[
            "cfg-degraded-indirect: unresolved indirect branch(es) — the CFG "
            "is incomplete, no path can be grounded"])
    by_id = {b["id"]: b for b in blocks}
    entry = blocks[0]["id"]
    succs: Dict[int, List[Tuple[int, str]]] = {}
    for u, v, k in edges:
        succs.setdefault(u, []).append((v, k))
    reachable = set()
    stack = [entry]
    while stack:
        u = stack.pop()
        if u in reachable:
            continue
        reachable.add(u)
        stack.extend(v for v, _k in succs.get(u, []) if v not in reachable)
    loops = _natural_loops(len(blocks), edges, reachable)
    loop_blocks: Dict[int, set] = {}          # block -> headers of loops containing it
    for h, body in loops.items():
        for b in body:
            loop_blocks.setdefault(b, set()).add(h)
    block_of: Dict[int, int] = {}
    for b in blocks:
        for i in range(b["first"], b["last"] + 1):
            block_of[i] = b["id"]
    sass_of = {}
    if insns is not None:
        for local, ins in enumerate(insns):
            sass_of[int(ins.get("idx", local))] = str(ins.get("sass", ""))
    warp = trace_summary.get("warp")
    parts: Mapping[Any, Mapping[str, Any]] = trace_summary.get("parts") or {}
    eqs: List[dict] = []
    divergent_parts = []
    for pid, p in parts.items():
        rows = [r for r in (p.get("rows") or []) if r in block_of]
        if p.get("divergent"):
            divergent_parts.append(pid)
        if not rows or insns is None:
            continue
        elem = p.get("elem_bytes")
        lo: Dict[int, int] = {}
        pred: Dict[int, int] = {}
        skipped_unreachable = 0
        has_mem = False
        for r in rows:
            s = sass_of.get(r, "")
            if base_opcode(s) not in _MEM_OPS:
                continue
            has_mem = True
            if elem is None:
                break
            b = block_of[r]
            if b not in reachable:
                skipped_unreachable += 1
                continue
            units = _mem_row_units(s, elem)
            (pred if _is_predicated(s) else lo)[b] = \
                (pred if _is_predicated(s) else lo).get(b, 0) + units
        if not has_mem:
            continue
        if elem is None:
            flags.append("mem-part-skipped:p%s(unknown element width)" % pid)
            continue
        trips = int(p.get("trips", 0))
        tf = p.get("trips_full")
        eq = {"part": pid, "trip": trips,
              "trips_full": (None if p.get("elided") else tf),
              "lo": lo, "pred": pred}
        if skipped_unreachable:
            eq["rows_in_unreachable_blocks"] = skipped_unreachable
        if not lo and not pred:
            if trips > 0:
                return ExecutedPath(False, evidence=[eq], flags=flags + [
                    "trace-cfg-disagree:p%s traced %d instance(s) but its "
                    "memory rows are all unreachable" % (pid, trips)])
            continue
        eqs.append(eq)
        evidence.append(eq)
    # equation-derived bound per block (memory evidence, the only exact kind)
    eq_bound: Dict[int, int] = {}
    for eq in eqs:
        for b, c in eq["lo"].items():
            if c > 0:
                eq_bound[b] = min(eq_bound.get(b, eq["trip"] // c), eq["trip"] // c)
    domains: Dict[int, List[int]] = {}
    inferred_loops: List[int] = []
    arith_loops: Dict[int, int] = {}
    eq_blocks = {b for eq in eqs for b in list(eq["lo"]) + list(eq["pred"])}
    for b in sorted(reachable):
        if b in loop_blocks:
            bound = eq_bound.get(b)
            if bound is None:
                # no exact evidence: the loop's bound, then flagged arithmetic evidence,
                # then structural inference (<= 1, count-inferred)
                loop_bound = None
                for h in loop_blocks[b]:
                    for m in loops[h]:
                        if m in eq_bound:
                            loop_bound = max(loop_bound or 0, eq_bound[m])
                cand = _arith_loop_count(b, loop_blocks, loops, parts,
                                         block_of, sass_of, reachable,
                                         flags, evidence) \
                    if insns is not None else None
                if cand is not None:
                    arith_loops[b] = cand
                    # traced arithmetic rows prove the block ran: 0 stays out of the domain
                    domains[b] = [cand] if cand > 0 else [0]
                elif loop_bound is not None:
                    domains[b] = list(range(0, loop_bound + 1))
                else:
                    inferred_loops.append(b)
                    domains[b] = [0, 1]
                continue
            if bound > _MAX_LOOP_COUNT:
                flags.append("loop-count-capped:B%d(%d>cap %d)" % (b, bound, _MAX_LOOP_COUNT))
                bound = _MAX_LOOP_COUNT
            domains[b] = list(range(0, bound + 1))
        else:
            domains[b] = [0, 1]
    if entry in domains:
        domains[entry] = [v for v in domains[entry] if v >= 1] or [1]
    for b in inferred_loops:
        flags.append("count-inferred:B%d in a loop with no traced evidence — "
                     "count assumed <=1 (CFG structure only)" % b)
    # exact (always enforced): unpredicated firings <= trip <= all firings. Full-lane
    # (stage-2 filter only): sum(unpred) <= trips_full assuming no warp split.
    def eq_ok(eq, x: Mapping[int, int]) -> bool:
        lo = sum(c * x.get(b, 0) for b, c in eq["lo"].items())
        hi = lo + sum(c * x.get(b, 0) for b, c in eq["pred"].items())
        return lo <= eq["trip"] <= hi

    def full_ok(eq, x: Mapping[int, int]) -> bool:
        tf = eq["trips_full"]
        if tf is None:
            return True
        return sum(c * x.get(b, 0) for b, c in eq["lo"].items()) <= tf
    # interval propagation over the EXACT constraints only
    for _round in range(8):
        changed = False
        for eq in eqs:
            vars_in = sorted(set(eq["lo"]) | set(eq["pred"]))
            for b in vars_in:
                keep = []
                for v in domains.get(b, [0]):
                    lo_min = sum(eq["lo"].get(o, 0) * min(domains.get(o, [0]))
                                 for o in vars_in if o != b) \
                        + eq["lo"].get(b, 0) * v
                    hi_max = sum((eq["lo"].get(o, 0) + eq["pred"].get(o, 0))
                                 * max(domains.get(o, [0]))
                                 for o in vars_in if o != b) \
                        + (eq["lo"].get(b, 0) + eq["pred"].get(b, 0)) * v
                    if lo_min <= eq["trip"] and hi_max >= eq["trip"]:
                        keep.append(v)
                if keep != domains.get(b):
                    domains[b] = keep
                    changed = True
                if not keep:
                    return ExecutedPath(False, evidence=evidence, flags=flags + [
                        "trace-cfg-disagree:no execution count for B%d satisfies "
                        "p%s's traced instances (divergence/early exit/"
                        "predication)" % (b, eq["part"])])
        if not changed:
            break
    var_list = sorted(domains)
    n_assign = 1
    for b in var_list:
        n_assign *= max(1, len(domains[b]))
        if n_assign > _MAX_ENUM:
            return ExecutedPath(False, evidence=evidence, flags=flags + [
                "solver-capped:assignment space exceeds %d — CFG too complex "
                "for the evidence available" % _MAX_ENUM])

    def retire_ok(b: int) -> bool:
        if not succs.get(b):
            return True
        last = by_id[b]["last"]
        s = sass_of.get(last)
        if s is None:
            return True
        return base_opcode(s) in _EXIT_ROOTS
    import itertools
    solutions: List[Tuple[Dict[int, int], List[int]]] = []
    for combo in itertools.product(*(domains[b] for b in var_list)):
        x = dict(zip(var_list, combo))
        if not all(eq_ok(eq, x) for eq in eqs):
            continue
        seq, err = _walk_counts(entry, x, succs, retire_ok)
        if seq is None:
            if err == "walk-capped":
                return ExecutedPath(False, evidence=evidence,
                                    flags=flags + ["solver-capped:walk"])
            continue
        solutions.append((x, seq))
        if len(solutions) > _MAX_SOLUTIONS:
            return ExecutedPath(False, evidence=evidence, flags=flags + [
                "path-ambiguous:more than %d count assignments fit the "
                "evidence — refusing to guess" % _MAX_SOLUTIONS])
    if not solutions:
        return ExecutedPath(False, evidence=evidence, flags=flags + [
            "trace-cfg-disagree:no single-warp CFG walk is consistent with the "
            "traced instance counts (divergence or early exit not representable "
            "as one block sequence)"])
    # blocks whose count the EXACT evidence already pins (agrees everywhere)
    contested = sorted(b for b in var_list if len({x.get(b, 0) for x, _s in solutions}) > 1)
    assumed: Dict[int, str] = {}
    if len(solutions) > 1:
        # stage 2: full-lane filter (labelled assumption)
        s2 = [s for s in solutions if all(full_ok(eq, s[0]) for eq in eqs)]
        if s2 and len(s2) < len(solutions):
            dropped = {b for b in contested if len({x.get(b, 0) for x, _s in s2}) == 1}
            flags.append("full-lane-disambiguation:%d of %d candidate paths "
                         "kept — ASSUMES unpredicated memory rows fire "
                         "full-warp (a warp-split entry mask would violate "
                         "this); decided blocks %s"
                         % (len(s2), len(solutions), sorted(dropped)))
            for b in dropped:
                assumed[b] = "assumed:full-lane"
            solutions = s2
    if len(solutions) > 1:
        # stage 3: shortest consistent path (labelled: no block runs more than needed)
        totals = [sum(x.values()) for x, _s in solutions]
        m = min(totals)
        shortest = [s for s, t in zip(solutions, totals) if t == m]
        if len(shortest) == 1:
            still = sorted(b for b in var_list
                           if len({x.get(b, 0) for x, _s in solutions}) > 1)
            flags.append("shortest-path-assumed:blocks %s have no direct "
                         "evidence; the SHORTEST consistent path was chosen "
                         "(guard/slow legs assumed untaken) — the isolated "
                         "blocks[] stay authoritative for them" % still)
            for b in still:
                assumed[b] = "assumed:shortest-path"
            solutions = shortest
        else:
            diff = sorted(b for b in var_list if len({x.get(b, 0) for x, _s in solutions}) > 1)
            return ExecutedPath(False, evidence=evidence, flags=flags + [
                "path-ambiguous:%d count assignments fit the evidence "
                "(blocks %s differ) — refusing to guess"
                % (len(solutions), diff)])
    counts, seq = solutions[0]
    # a second distinct walk with the winning counts: the order is labelled, never "the"
    alt, alt_err = _walk_counts(entry, counts, succs, retire_ok, avoid=seq)
    if alt is not None:
        flags.append(
            "visit-order-assumed:the pinned per-block counts admit more than "
            "one interleaving; the deterministic stay-in-loop walk was chosen "
            "— cross-block scoreboard overlap may differ on other orders")
    elif alt_err == "walk-capped":
        flags.append(
            "visit-order-unverified:the second-interleaving search hit the "
            "walk cap — uniqueness of the chosen order is UNPROVEN")
    if divergent_parts:
        flags.append("divergence:partial-lane instances traced (parts %s) — "
                     "the path is a single serialized sequence; masked legs "
                     "replay at full issue width"
                     % ",".join(str(p) for p in sorted(divergent_parts)[:8]))
    retire_block = seq[-1]
    if succs.get(retire_block):
        flags.append("early-exit:B%d retires with unexecuted successors" % retire_block)
    calls = sorted({b for b in seq
                    if base_opcode(sass_of.get(by_id[b]["last"], "")) in
                    _CALL_BASES})
    if calls:
        flags.append("call-on-path:B%s terminate in CALL — callee cost is NOT "
                     "modeled (external code)" % ",B".join(map(str, calls)))
    sources: Dict[int, str] = {}
    for b in var_list:
        if b in assumed:
            sources[b] = assumed[b]
        elif b in eq_blocks:
            sources[b] = "trace:mem-rows"
        elif b in arith_loops:
            sources[b] = "trace:arith-rows(assumed)"
        elif b in inferred_loops:
            sources[b] = "count-inferred"
        else:
            sources[b] = "structural"
    total = sum(by_id[b]["last"] - by_id[b]["first"] + 1 for b in seq)
    total_visits = len(seq)
    truncated = False
    replayed = total
    if total > max_insns:
        acc = 0
        cut = len(seq)
        for i, b in enumerate(seq):
            n = by_id[b]["last"] - by_id[b]["first"] + 1
            if acc + n > max_insns:
                cut = i
                break
            acc += n
        seq = seq[:max(1, cut)]
        replayed = sum(by_id[b]["last"] - by_id[b]["first"] + 1 for b in seq)
        truncated = True
        flags.append("truncated:replaying %d of %d instructions "
                     "(bound %d) — counts still cover the full path"
                     % (replayed, total, max_insns))
    return ExecutedPath(True, sequence=seq, counts=counts, sources=sources,
                        evidence=evidence, flags=flags, truncated=truncated,
                        total_insns=total, replayed_insns=replayed,
                        total_visits=total_visits, warp=warp)


def _arith_loop_count(b: int, loop_blocks, loops, parts, block_of, sass_of,
                      reachable, flags: List[str],
                      evidence: List[dict]) -> Optional[int]:
    """Flagged fallback for loop blocks with no memory evidence: trips / op-rows of parts
    whose in-loop rows all sit in ``b``, when it divides evenly and every part agrees (a
    memory row outside the loop means peeled iterations). Assumes op rows map 1:1 to source
    instances, hence the flag."""
    headers = loop_blocks.get(b) or set()
    body = set().union(*(loops[h] for h in headers)) if headers else set()
    if b not in body:
        return None
    cands: Dict[int, List[Any]] = {}
    for pid, p in parts.items():
        if p.get("cond") or p.get("divergent") or p.get("elided"):
            continue
        rows = [r for r in (p.get("rows") or []) if r in block_of]
        if not rows:
            continue
        in_loop = [r for r in rows if block_of[r] in body]
        outside = [r for r in rows if block_of[r] not in body]
        if not in_loop or {block_of[r] for r in in_loop} != {b}:
            continue                     # absent from b, or spread in-loop
        if any(base_opcode(sass_of.get(r, "")) in _MEM_OPS for r in outside):
            continue                     # peeled memory instances outside
        op_rows = 0
        for r in in_loop:
            tok = sasstext.strip_guard(sass_of.get(r, "")).split(None, 1)[0]
            base = tok.split(".", 1)[0]
            if base in _SUPPORT_BASES or ".MOV" in tok:
                continue
            op_rows += 1
        trips = int(p.get("trips", 0))
        if op_rows < 1 or trips % op_rows != 0:
            continue
        cands.setdefault(trips // op_rows, []).append(pid)
    if len(cands) == 1:
        cnt, pids = next(iter(cands.items()))
        flags.append("arith-evidence:B%d=%d from parts %s (assumes SASS op "
                     "rows = source instances; unrolling not verifiable "
                     "without memory rows)" % (b, cnt, pids[:6]))
        evidence.append({"arith": {"block": b, "count": cnt, "parts": pids}})
        return cnt
    if len(cands) > 1:
        flags.append("trip-conflict:B%d arithmetic evidence disagrees (%s) — "
                     "falling back to count-inferred"
                     % (b, {k: v[:4] for k, v in cands.items()}))
    return None



@dataclass(frozen=True)
class DepDistance:
    """One producer->consumer observation: the consumer issues ``cycles`` after the
    producer by stall counts alone. For a fixed-latency producer with no barrier, ptxas
    guarantees ``cycles >= latency``, so ``min(cycles)`` over a corpus calibrates it."""
    producer_pos: int
    consumer_pos: int
    producer_op: str
    consumer_op: str
    reg: str
    cycles: int


def dependency_distances(insns: Sequence[Mapping[str, Any]]) -> List[DepDistance]:
    """Register RAW producer->consumer issue distances (stall cycles) of one scheduled
    sequence. Pure."""
    out: List[DepDistance] = []
    # stall chain only: we want ptxas's fixed-latency spacing
    t = 0
    issue: List[int] = []
    barrier_protected: List[bool] = []
    for insn in insns:
        ctrl = read_ctrl(insn)
        issue.append(t)
        barrier_protected.append(ctrl.wbar is not None or ctrl.rbar is not None)
        t += max(ctrl.stall, 1)
    last_writer: Dict[str, int] = {}
    for pos, insn in enumerate(insns):
        for r in insn.get("srcs") or []:
            w = last_writer.get(r)
            if w is not None and not barrier_protected[w]:
                out.append(DepDistance(
                    producer_pos=w, consumer_pos=pos,
                    producer_op=base_opcode(str(insns[w].get("sass", ""))),
                    consumer_op=base_opcode(str(insn.get("sass", ""))),
                    reg=r, cycles=issue[pos] - issue[w]))
        for r in insn.get("dests") or []:
            last_writer[r] = pos
    return out
