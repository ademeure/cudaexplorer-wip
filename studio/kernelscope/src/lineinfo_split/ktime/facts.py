"""The facts every ktime stage reads about one function: rows, CFG of record, loops (D2).

Also the one seam to the sass-isa tools/stall checkout. Yield convention: ``ctrl`` carries
sassflow's decoded ``y`` (1 = the warp yields); the raw bit is active-low, and ``his``
carries the raw words. Never let the two meet uninverted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import Point, row_ref


class KtimeUnavailable(RuntimeError):
    """A tool ktime needs is missing; not a statement about the kernel."""


def _unavailable(msg: str) -> KtimeUnavailable:
    return KtimeUnavailable(
        f"{msg}. Fix: point SASS_ISA_STALL at a sass-isa checkout's "
        "tools/stall (or run from the monorepo so the sibling resolves)")


def stall_modules(*names: str) -> Dict[str, Any]:
    """{name: module} from the resolved sass-isa/tools/stall checkout through the one seam
    (schedule.stall_modules: a stray copy earlier on sys.path is refused). Raises KtimeUnavailable,
    never a ktime refusal."""
    from .. import schedule
    return schedule.stall_modules(*names, unavailable=_unavailable)


def cfg_module():
    return stall_modules("cfg")["cfg"]


# A guarded EXIT falls through but is still an exit point (its note says so).
# A KILL ends its lanes as an EXIT does, so it is an exit point too, and its lanes run the record
# block before they end (C8).
_EXIT_ROOTS = frozenset({"EXIT", "KILL"})

# BAR.SYNC/ARV/SYNCALL and the cluster wait; UCGABAR_ARV is an arrive, not a wait.
_BAR_ROOTS = frozenset({"BAR", "UCGABAR_WAIT"})

# sm_90a wgmma sync rows (WARPGROUP.ARRIVE, WARPGROUP.DEPBAR.LE) wait where they issue, so
# they take a ``bar`` point of class ``mma``. Blackwell's tcgen05 completes through an
# mbarrier or LDTM's scoreboard instead.
_WGMMA_SYNC_ROOTS = frozenset({"WARPGROUP"})

# Any CALL/RET form refuses (D13): the insertion machinery cannot move a return PC.
_CALL_ROOTS = frozenset({"CALL", "RET"})

_GUARD_RE = re.compile(r"^@(!?)(\S+)\s+")

_PRED_TOK_RE = re.compile(r"^!?(U?P)(\d+)$")

_HEX_TGT_RE = re.compile(r"\b0x([0-9a-fA-F]+)\s*;?\s*$")


def _split_row(text: str) -> Tuple[Optional[str], str, List[str]]:
    t = text.strip().rstrip(";").strip()
    guard = None
    m = _GUARD_RE.match(t)
    if m:
        guard = m.group(0).strip()[1:]
        t = t[m.end():]
    parts = t.split(None, 1)
    if not parts:
        return guard, "", []
    opc = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    ops = [o.strip() for o in rest.split(",")] if rest else []
    return guard, opc, [o for o in ops if o]


def _pred_of(tok: str) -> Optional[str]:
    m = _PRED_TOK_RE.match(tok.strip())
    return None if m is None else f"{m.group(1)}{m.group(2)}"


@dataclass
class FunctionFacts:
    """Everything later ktime stages read about one function.

    Row indices skip labels. ``texts`` are hex-resolved (the shape sass_sched.cfg and
    regflow read); ``raw_texts`` keep nvdisasm's labels. ``ctrl[i]`` is [stall, y, wb, rb,
    wait, reuse] with decoded y; ``his[i]`` is the raw high word.
    """
    function: str
    arch: Optional[str]
    texts: List[str]
    raw_texts: List[str]
    addrs: List[int]
    lines: List[Optional[int]]
    ctrl: List[List[int]]
    ics: List[int]
    his: List[int]
    roots: List[str]
    metas: List[tuple]
    regcount: Optional[int]
    cfg: Any
    idoms: Dict[int, Optional[int]]
    ipdoms: Dict[int, Optional[int]]
    exit_rows: Tuple[int, ...]  # every EXIT and KILL row (_EXIT_ROOTS), guarded ones included
    exit_reachers: Dict[int, frozenset]  # exit row -> blocks reaching it
    reachable_rows: frozenset
    loop_header_row: List[Optional[int]]  # innermost natural loop header's first row
    loop_depth: List[int]
    divergent_rows: frozenset  # between a BSSY and its reconvergence target
    sb_edges: List[List[int]]  # [producer_row, waiter_row, barrier]
    sb_anomalies: List[List]
    warnings: List[str] = field(default_factory=list)
    cfg_calls: Any = None  # cfg plus call edges; None without a CALL
    # {header block: body blocks} of natural loops, callee blocks folded in: the one
    # source of loop membership.
    loop_bodies: Any = None
    reuse_ports: Any = None  # the port rule's first tier (driver.named_ports), lazily
    reuse_succ: Any = None
    # (branch targets, driver.cfgfacts._reuse_inside_rows's answer for them), lazily
    reuse_inside_kept: Any = None
    # each row's issue cycles as law-val D2 counts them (smemring._try_alloc_drain_why), lazily
    issue_gaps: Any = None
    # {CALL row: its LEPC row} for system-routine calls (printf, assert; D13).
    syscalls: Dict[int, int] = field(default_factory=dict)
    labels: Dict[str, int] = field(default_factory=dict)  # nvdisasm's label -> row
    # {BRX row: target rows}: compiler-proven indirect targets, carried in ``cfg`` as br
    # edges; ``brx_record`` is the cubin record the identity gate checks shards against.
    brx_targets: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    brx_record: Any = None
    # {CALL row: (its baked return pc, registers)}: the CALLs whose return address a kernel row may
    # read after the return, so every build writes it back into those registers right after the
    # CALL (blockers.call_bakes, Emitter._write_returns_back).
    call_restores: Dict[int, Tuple[int, Tuple[str, ...]]] = field(default_factory=dict)
    # Local CALL row to the row baking its return pc. None means the proof was not run.
    local_calls: Optional[Dict[int, int]] = None

    def origin(self, row: int) -> str:
        return "0x%x" % self.addrs[row]

    def block_of(self, row: int) -> int:
        return self.cfg.block_of[row]

    def branch_target_rows(self) -> frozenset:
        """Rows any branch can land on; before-inserts there are skipped by the landing.

        A CALL's callee entry and its RET's return row count (a before-insert at the
        callee entry runs after the caller's EXIT: k_dvid read a stale courier). A system
        call's return row does not: the edit lane re-aims its LEPC (D13). An 'ft' edge into
        a non-adjacent block is a jump (D111).
        """
        rows = set()
        cfg = self.cfg_calls if self.cfg_calls is not None else self.cfg
        sys_blocks = {cfg.block_of[c] for c in (self.syscalls or ())}
        for b, edges in cfg.succ.items():
            for s, kind in edges:
                if kind in ("ft", "brft") and s == b + 1:
                    continue
                if b in sys_blocks and kind in ("call", "sys", "back") and s == b + 1:
                    continue  # the routine's return: a fall-through, "back" in a rotated loop
                rows.add(cfg.blocks[s][0])
        return frozenset(rows)


@dataclass
class PointPlan:
    """Stage-1 output: ranked points and the facts they rest on."""
    facts: FunctionFacts
    points: List[Point]
    warnings: List[str] = field(default_factory=list)
    selection: dict = field(default_factory=dict)  # what the point selection asked and did
    # D2.5: the profiled sections' rows, None = whole kernel; loop modes need whole loops in it.
    section_rows: Optional[frozenset] = None
    # D7: points an earlier build's refusal named and this plan left out.
    not_timed: List[dict] = field(default_factory=list)
    # D17: those of them a direct latency mode asks the producer of ({row, pc, why}); they have
    # no pid, and selection.latency lists them (direct.latency_field).
    dropped_asked: List[dict] = field(default_factory=list)
    # D2.3: the waits that got no point because nothing falls into their row ({kind, row, pc}),
    # which a plan warning names; counters.not_counted lists them too.
    unentered: List[dict] = field(default_factory=list)


def _call_target(text: str) -> Optional[int]:
    """The address a CALL row names last, or None (also ktime/driver/cfgfacts.py's)."""
    parts = text.replace(";", "").split()
    if not parts:
        return None
    try:
        return int(parts[-1], 0)
    except ValueError:
        return None


def _cfg_with_calls(cfgm, cfg, texts: Sequence[str], roots: Sequence[str],
                    addrs: Sequence[int], warnings: List[str],
                    syscalls: Optional[Dict[int, int]] = None, regions=None):
    """The CFG of record plus the edges a call really takes: CALL block -> callee (kind
    "call") and every RET block -> every return-row block ("ret"). Without them the callee
    is unreachable and a register the caller needs after the return looks free inside it.
    Unchanged without a CALL or when a target does not resolve (a warning names it). A
    system call keeps its edge to the next row, relabelled "sys". ``regions``: row ranges
    ``[(lo, hi), ...]`` of bodies that call only themselves (D20: a block range's original and
    copy); a RET then joins only the return rows of its own range."""
    sys_rows = set(syscalls or ())
    calls = [i for i, r in enumerate(roots) if r == "CALL" and i not in sys_rows]
    if not calls:
        return cfg
    a2i = {a: i for i, a in enumerate(addrs)}
    edges = {b: list(es) for b, es in cfg.raw_succ.items()}
    for i in sys_rows:
        sb = cfg.block_of[i]
        edges[sb] = [(v, "sys" if k == "call" else k) for v, k in edges[sb]]
    ret_blocks: List[Tuple[int, int]] = []  # (return row, its block)
    for i in calls:
        tgt = _call_target(texts[i])
        row = a2i.get(tgt) if tgt is not None else None
        if row is None:
            warnings.append(
                f"{row_ref(i)} ({texts[i].strip()!r}): the CALL target does "
                "not resolve to a row, so the callee stays outside the "
                "CFG")
            return cfg
        cb = cfg.block_of[i]
        edges[cb] = [(s, k) for s, k in edges[cb] if k != "call"] \
            + [(cfg.block_of[row], "call")]
        if i + 1 < len(roots):
            ret_blocks.append((i + 1, cfg.block_of[i + 1]))
    for r in (i for i, x in enumerate(roots) if x == "RET"):
        rb = cfg.block_of[r]
        region = next(((lo, hi) for lo, hi in regions or () if lo <= r < hi), None)
        edges[rb] = list(edges[rb]) + [(b, "ret") for row, b in ret_blocks
                                       if (b, "ret") not in edges[rb]
                                       and (region is None or region[0] <= row < region[1])]
    nb = len(cfg.blocks)
    raw_succ, rpo, entries, _succ, _pred, _back = cfgm.rederive(nb, edges)
    # Loops come from the record CFG: with call edges in place the reverse postorder no
    # longer follows the program, so a return row's fall-through can retreat and invent a
    # loop header (dsv4_mhc, an HTTP 500), or a second call site inside a loop can skip its
    # header and lose the loop. Back edges keep their record classification, and a CALL
    # takes its callee into the loop only through loop_bodies.
    back = frozenset(cfg.back_edges)
    succ = {}
    pred = {b: [] for b in range(nb)}
    for u in range(nb):
        succ[u] = sorted({(v, "back" if (u, v) in back else k)
                          for v, k in edges[u]})
        for v, k in succ[u]:
            pred[v].append((u, k))
    for v in pred:
        pred[v].sort()
    return cfgm.CFG(cfg.blocks, succ, pred, cfg.leaders, rpo,
                    set(cfg.loop_headers), cfg.block_of, back, raw_succ,
                    entries, cfg.stats, cfg.n)


def _reachable_blocks(cfg, start: int) -> frozenset:
    seen = {start}
    stack = [start]
    while stack:
        b = stack.pop()
        for s, _k in cfg.succ[b]:
            if s not in seen:
                seen.add(s)
                stack.append(s)
    return frozenset(seen)


def _reaching_blocks(cfg, target: int) -> frozenset:
    seen = {target}
    stack = [target]
    while stack:
        b = stack.pop()
        for p, _k in cfg.pred[b]:
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return frozenset(seen)


def loop_bodies(cfgm, cfg, cfg_calls) -> Dict[int, frozenset]:
    """The loop view: {header block: body blocks} of the record CFG's natural loops, with
    every callee a CALL in the body reaches added (its rows iterate with the loop). Every
    reader of loop membership reads this one view."""
    callee_of: Dict[int, int] = {}
    if cfg_calls is not None and cfg_calls is not cfg:
        for u, es in cfg_calls.succ.items():
            for v, k in es:
                if k == "call":
                    callee_of[u] = v
    bodies: Dict[int, frozenset] = {}
    reach = _reachable_blocks(cfg, 0) if cfg.blocks else frozenset()
    for h in sorted(cfg.loop_headers):
        if h in reach and not any(
                (h, "back") in [tuple(e) for e in cfg.succ[u]]
                for u in reach):
            # A "back" edge only from unreachable rows (padding falling into a block appended
            # after the last EXIT, D18) is no loop.
            continue
        body = set(cfgm.loop_blocks(cfg, h))
        for cb in sorted(body):
            ce = callee_of.get(cb)
            if ce is not None:
                body |= _reachable_blocks(cfg, ce)
        bodies[h] = frozenset(body)
    return bodies


def loop_body_blocks(facts, header_block: int) -> frozenset:
    """The loop's blocks in the loop view, else the record CFG's natural loop."""
    bodies = getattr(facts, "loop_bodies", None)
    if bodies is not None and header_block in bodies:
        return bodies[header_block]
    return cfg_module().loop_blocks(facts.cfg, header_block)


def loop_rows(facts, header_row: int) -> set:
    cfg = facts.cfg
    rows: set = set()
    for b in loop_body_blocks(facts, cfg.block_of[header_row]):
        lo, end = cfg.blocks[b]
        rows.update(range(lo, end))
    return rows


def _loop_facts(cfg, n: int, bodies: Dict[int, frozenset]
                ) -> Tuple[List[Optional[int]], List[int]]:
    """(innermost loop header row, loop depth) per row; the innermost loop is the one with
    the fewest blocks."""
    header_row: List[Optional[int]] = [None] * n
    depth: List[int] = [0] * n
    if not bodies:
        return header_row, depth
    for i in range(n):
        b = cfg.block_of[i]
        holding = [h for h, body in bodies.items() if b in body]
        depth[i] = len(holding)
        if holding:
            inner = min(holding, key=lambda h: (len(bodies[h]), h))
            header_row[i] = cfg.blocks[inner][0]
    return header_row, depth


def loop_exit_rows(facts: "FunctionFacts") -> Dict[int, int]:
    """Loop head row -> the lowest row the loop leaves to (D6 loop anchors); a loop with no
    exit edge is left out."""
    cfg = facts.cfg
    out: Dict[int, int] = {}
    for h in sorted(getattr(cfg, "loop_headers", ()) or ()):
        body = loop_body_blocks(facts, h)
        targets = []
        for b in sorted(body):
            for s, _kind in cfg.succ.get(b, ()):
                if s not in body:
                    targets.append(cfg.blocks[s][0])
        if targets:
            out[cfg.blocks[h][0]] = min(targets)
    return out


def _divergent_rows(texts: Sequence[str], roots: Sequence[str],
                    addr_to_row: Dict[int, int]) -> frozenset:
    """Rows that may be lane-divergent: everything a BSSY brackets up to its target.

    Over-approximates (some brackets are warp-uniform in practice), which only adds the
    lane_varying caveat. Brackets, not branches: a uniform branch opens no region (ptxas
    brackets none of them), and one inside a bracket stays divergent.
    """
    out: set = set()
    for i, r in enumerate(roots):
        if r != "BSSY":
            continue
        m = _HEX_TGT_RE.search(texts[i].strip())
        if m is None:
            continue
        t = addr_to_row.get(int(m.group(1), 16))
        if t is None or t <= i:
            continue
        out.update(range(i + 1, t))
    return frozenset(out)
