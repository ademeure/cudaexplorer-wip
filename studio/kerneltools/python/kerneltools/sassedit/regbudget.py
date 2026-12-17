"""Check the register budget of a SASS edit.

Ordinary kernels can grow their declaration to fit a new register. A warp that
executes USETMAXREG may hold fewer registers than the kernel declares. Compare
the input and edited paths before judging new rows in such kernels.

See SASS_EDITING.md, "The register budget", for the rules on guarded changes,
retry loops, linked functions and branch edits."""
from __future__ import annotations

import re
import struct
from collections import Counter, defaultdict, deque
from typing import Iterable, NamedTuple, Optional, Sequence

from rsi_core import sass_text
from rsi_core.arches import WARP_SLOTS

# UR80..UR254 encode on the 8-bit-field arches and fault
UR_FILE = 80
# 64K registers per SM, per warp in 256-register chunks, in four sub-partitions (cuda_occupancy.h)
_REGS_PER_SM = 65536
_WARP_GRANULE = 256
_SUBPARTITIONS = 4
# a new row the R/W model has no rule for is assumed to reach this far above its highest register
# (a 256-bit memory op's eight); an MMA-family one refuses
_RULELESS_R_SPAN = 8
_RULELESS_UR_SPAN = 8
_STO_CUDA_ENTRY = 0x10


def _reserved() -> int:
    from kerneltools.sassedit.reschedule import RESERVED_TOP_REGS
    return RESERVED_TOP_REGS


def usable_top(declared: int) -> int:
    """The highest usable R index at a declared count (R(N-3))."""
    return declared - 1 - _reserved()


def need_for(r_max: int) -> int:
    """The declared count that makes R``r_max`` usable."""
    return r_max + 1 + _reserved()


def occupancy(regs: int, sm: Optional[int] = None) -> dict:
    """Warps per SM and the largest block a register count allows on its own, on SM ``sm`` (the
    cubin header's number, 120 for sm_120a). The warps are capped at the SM's warp slots
    (rsi_core.arches.WARP_SLOTS); an SM the table does not list, or None, gets the most slots any
    SM has (64)."""
    per_warp = -(-regs * 32 // _WARP_GRANULE) * _WARP_GRANULE
    by_regs = (_REGS_PER_SM // _SUBPARTITIONS) // per_warp * _SUBPARTITIONS
    warps = min(WARP_SLOTS.get(sm, max(WARP_SLOTS.values())), by_regs)
    # a block's warps must fit the sub-partitions too (102 registers -> 512 threads, cuda_occupancy.h)
    block = min(1024, by_regs * 32)
    return {"regs": regs, "warps_per_sm": warps, "max_block_threads": block}


def occupancy_note(before: dict, after: dict) -> str:
    """The cost of a raise, from the ``occupancy`` answers its record holds."""
    return ("registers alone now allow %d warps per SM (was %d) and blocks of at "
            "most %d threads (was %d); warp slots and shared memory may limit both "
            "further" % (after["warps_per_sm"], before["warps_per_sm"],
                         after["max_block_threads"], before["max_block_threads"]))


class _Use:
    def __init__(self):
        self.r = (-1, None, None)  # (index, row, text)
        self.r_new = (-1, None, None)  # over the edit's new rows only
        self.per_row: list[int] = []  # each row's highest R (-1: none)
        self.ur = (-1, None, None)
        self.ruleless: list[tuple[int, str, int, int]] = []  # (row, text, max R, max UR)

    def see(self, kind: str, idx: int, row: int, text: str) -> None:
        cur = self.r if kind == "R" else self.ur
        if idx > cur[0]:
            if kind == "R":
                self.r = (idx, row, text)
            else:
                self.ur = (idx, row, text)


def _scan(texts: list[str], new_rows: set[int]) -> _Use:
    from kerneltools.sassedit import defuse as _defuse
    rw = _defuse._load_sass_rw()
    with _defuse._DEFUSE_SCAN_LOCK:
        saved = getattr(rw, "LEARNED", None)
        if saved is not None:
            rw.LEARNED = {}
        try:
            infos = [_defuse._classify_analytic_cached(rw, t) for t in texts]
        finally:
            if saved is not None:
                rw.LEARNED = saved
    use = _Use()
    for i, (text, info) in enumerate(zip(texts, infos)):
        named = {(m.group(1), int(m.group(2))) for m in rw.REG_RE.finditer(text)
                 if m.group(2) not in ("Z", "T") and m.group(1) in ("R", "UR")}
        regs = set(named)
        for reg in list(info.reads) + list(info.writes):
            if reg.startswith("UR") and reg[2:].isdigit():
                regs.add(("UR", int(reg[2:])))
            elif reg.startswith("R") and reg[1:].isdigit():
                regs.add(("R", int(reg[1:])))
        top_r = max((x for k, x in regs if k == "R"), default=-1)
        if info.ruleless and top_r >= 0:  # no rule: taken at its widest
            top_r += _RULELESS_R_SPAN - 1
        use.per_row.append(top_r)
        for kind, idx in regs:
            use.see(kind, idx, i, text)
            if kind == "R" and i in new_rows and idx > use.r_new[0]:
                use.r_new = (idx, i, text)
        if info.ruleless and i in new_rows:
            use.ruleless.append((i, text,
                                 max((x for k, x in named if k == "R"), default=-1),
                                 max((x for k, x in named if k == "UR"), default=-1)))
    return use


def _row(text: Optional[str], row: Optional[int]) -> str:
    return "row %d `%s`" % (row, (text or "").strip().rstrip(";"))


def new_rows_of(words: list[int], base_words: Optional[list[int]]) -> set[int]:
    """Rows whose instruction bits (control aside) ``base_words`` lacks: told apart by bytes, never by
    text."""
    from rsi_core import ctrl as _ctrl
    keep = ~_ctrl.CTRL_MASK
    old = {w & keep for w in base_words or ()}
    return {i for i, w in enumerate(words) if w & keep not in old}


def _aim_form(text, rets: set) -> Optional[tuple]:
    """A row an edit re-aims when rows move, without its pc: a baked return address (`MOV R94, 0x2d50`
    before `CALL.REL.NOINC`, edits._rebake_return_word) or a `RET.REL R94 <offset>`; else None."""
    from kerneltools.sassedit import common as _common
    if not isinstance(text, str):
        return None
    m = _common.BAKED_RET_RE.match(text)
    if m and int(m.group("imm"), 0) in rets:
        return ("ret-pc", m.group("head"), m.group("tail"))
    m = _common.RET_REL_TARGET_RE.match(text)
    return ("ret-rel", m.group("head"), m.group("tail")) if m else None


def unaimed(words: list[int], texts: list[str], base_words: list[int],
            base_texts: list[str]) -> tuple[list[int], list[int]]:
    """``(words, base_words)`` with each re-aimed row (``_aim_form``) read as the input's first row of
    its form, on both sides: a row the edit only re-aimed is the input's, and a copy or a move of one
    still counts as one."""
    from kerneltools.sassedit import common as _common

    def forms(ts):
        rets = {16 * (i + 1) for i, t in enumerate(ts)
                if isinstance(t, str) and _common.CALL_RE.match(t)}
        return [_aim_form(t, rets) for t in ts]
    mine, theirs, first = forms(texts), forms(base_texts), {}
    for f, w in zip(theirs, base_words):
        if f is not None:
            first.setdefault(f, w)
    return ([first.get(f, w) if f is not None else w for f, w in zip(mine, words)],
            [first[f] if f is not None else w for f, w in zip(theirs, base_words)])


# a bare immediate only (``UR96`` is a register)
_SETMAXREG_IMM = re.compile(r"(?<![\w.])(0x[0-9a-fA-F]+|\d+)\s*;?\s*$")


def _setmaxreg_rows(texts: list[str]) -> list[int]:
    return [i for i, t in enumerate(texts) if isinstance(t, str) and "USETMAXREG" in t]


def _setmaxreg_size(text: str) -> Optional[int]:
    m = _SETMAXREG_IMM.search(text.strip())
    return int(m.group(1), 0) if m else None


_TRY_ALLOC = re.compile(r"USETMAXREG\.TRY_ALLOC\.CTAPOOL\s+(UP[0-6])\s*,")


def _retried(texts: list[str], t: int, cfg) -> bool:
    """ptxas's retry idiom around the TRY_ALLOC at row ``t``: its block begins with optional
    ``NOP ;`` rows up to the unguarded ``TRY_ALLOC``, ends in a single-condition negated-predicate
    branch back to the block start (optionally preceded by one unguarded ``PLOP3`` copy of ``TRY_ALLOC``'s
    predicate, with no ``USETMAXREG``, predicate-bank write, or conflicting predicate use inside),
    and leaves only to that loop or its fall-through block."""
    if sass_text.guard_may_skip(texts[t]):
        return False
    m = _TRY_ALLOC.search(texts[t])
    if m is None:
        return False
    loop = cfg.block_of[t]
    start, stop = cfg.blocks[loop]
    end = stop - 1
    if end <= t:
        return False
    if any(not re.fullmatch(r"\s*NOP\s*;?\s*", texts[j]) for j in range(start, t)):
        return False
    names = [m.group(1)]
    for j in range(t + 1, end):
        if "USETMAXREG" in texts[j]:
            return False
        cp = re.match(r"\s*PLOP3\.LUT (P[0-6]), PT, PT, PT, %s, 0x80, 0x0\b" % names[-1], texts[j])
        if cp and len(names) == 1:
            names.append(cp.group(1))
        elif any(re.search(r"\b%s\b" % p, texts[j]) for p in names) or re.search(
            r"\b(?:R2P|UR2UP|PR|UPR)\b", texts[j]
        ):
            return False
    pred = names[-1]
    if not re.fullmatch(
        r"\s*(?:BRA\.U !%s,|@!%s BRA(?:\.U)?)\s+[^,;\s]+\s*;?\s*" % (pred, pred), texts[end]
    ):
        return False
    after = {cfg.block_of[stop]} if stop < len(texts) else set()
    return {s for s, _k in cfg.succ.get(loop, ())} == ({loop} | after)


def _may_end_blocks(texts: list[str], cfg, metas) -> frozenset:
    """The blocks of ``cfg`` whose last row may end its warp or pass it on: an EXIT, RET or KILL, as the
    scheduler's classifier reads the row's root, that may fall through and is not a row that never runs.
    sass_sched.cfg.build_cfg gives such a row one fall-through edge, exactly as it gives a block that a
    label ends, so the graph alone does not tell the two apart, and the reported case's check must
    (``_low_reg_branches``)."""
    ends = set()
    for b, (_start, end) in enumerate(cfg.blocks):
        text, root = texts[end - 1].split(";", 1)[0].strip(), str(metas[end - 1][3])
        if root in ("EXIT", "RET", "KILL") and sass_text.may_fall_through(text, root) \
                and not sass_text.never_transfers(text, root):
            ends.add(b)
    return frozenset(ends)


def _block_allocations(cfg, initial, step, join, resumes=None):
    """Propagate allocations from the entry, revisiting only blocks whose input changed.

    Both walks only add possible allocations at a join, and the first walk can
    also lower a minimum. A row keeps those facts, adds a fixed allocation or
    replaces them with a constant. All facts come from the entry or a finite
    set of USETMAXREG rows, so even a back edge can change a block only finitely
    often. Blocks that no warp reaches have no entry in the result.
    """
    incoming = {cfg.block_of[0]: initial}
    pending = deque(incoming)
    queued = set(incoming)
    while pending:
        b = pending.popleft()
        queued.remove(b)
        value = incoming[b]
        for i in range(*cfg.blocks[b]):
            value = step(i, value)
        targets = [nxt for nxt, _kind in cfg.succ[b]]
        if resumes:
            targets.extend(resumes.get(b, ()))
        for nxt in targets:
            old = incoming.get(nxt)
            new = value if old is None else join(old, value)
            if new == old:
                continue
            incoming[nxt] = new
            if nxt not in queued:
                pending.append(nxt)
                queued.add(nxt)
    return incoming


def _row_ceilings_and_cfg(texts: list[str], declared: int, absolute: bool = False):
    """Also return the graph, reachable blocks, texts and classifier rows for the reported case's check."""
    sites = {i: _setmaxreg_size(texts[i]) for i in _setmaxreg_rows(texts)}
    low = min([(declared, -1)] + [(n, i) for i, n in sites.items() if n is not None])
    every = [low + (frozenset(),)] * len(texts)
    try:
        from kerneltools.sassedit import sched_check_flow
        from kerneltools.sassedit import text as _text
        # ``absolute``: the texts already name absolute targets (nvdisasm's), which the rewrite
        # would move again
        flow = list(texts) if absolute else _text._absolute_targets(texts)
        if None in sites.values():
            return every, False, None
        pair, _why = sched_check_flow._graph_with_metas(flow)
        cfg, metas = pair if pair is not None else (None, None)
    except Exception:  # noqa: BLE001 - no CFG: the smallest everywhere
        cfg = None
    if cfg is None:
        return every, False, None

    # a TRY_ALLOC may fail on its own row; past its retry branch it held
    held = {cfg.blocks[cfg.block_of[i]][1] - 1: sites[i] for i in sites
            if "TRY_ALLOC" in texts[i] and _retried(texts, i, cfg)}

    def step(i, v):
        if i in sites:
            # a TRY_ALLOC may fail and a guarded row may not run: then the warp keeps what it held
            kept = v[1] if "TRY_ALLOC" in texts[i] or sass_text.guard_may_skip(texts[i]) else frozenset()
            v = (min(v[0], (sites[i], i)), kept | {sites[i]})
        return (v[0], frozenset({held[i]})) if i in held else v

    def join(a, b):
        return min(a[0], b[0]), a[1] | b[1]

    inn = _block_allocations(cfg, ((declared, -1), frozenset({declared})), step, join)
    for b, (s, e) in enumerate(cfg.blocks):
        v = inn.get(b, (low, frozenset()))
        for i in range(s, e):
            before, v = v[1], step(i, v)
            every[i] = v[0] + (before if i in sites else v[1],)
    return every, True, (cfg, frozenset(inn), flow, metas)


def _local_word(text: str) -> Optional[tuple[str, int]]:
    """Only plain four-byte spills with a constant displacement from one register."""
    op = text[_GUARD.match(text).end():]
    m = re.match(r"(?:LDL\s+R\d+,\s*|STL\s+)\[(R\d+)(?:\+(-?0x[0-9a-fA-F]{1,6}))?\]", op)
    return (m[1], int(m[2] or "0", 0)) if m else None


def _predicate_rows(flow: list[str], cfg, metas, place, leads, high_rows, reachable) -> set[int]:
    """Find the allocations and the computations that can determine which
    warps get them or reach a high register."""
    from rsi_core import sass_memory

    pending = []

    def inputs(i):
        # BRA.DIV can select lanes with a register mask as well as a predicate.
        pending.extend((i, src) for src in metas[i][0]
                       if re.fullmatch(r"U?(?:R[0-9]+|P[0-6])", src))

    for b in place:
        inputs(cfg.blocks[b][1] - 1)
    rows = set()
    for i, text in enumerate(flow):
        # A guarded trap can stop one warp before the use without
        # ending a basic block in the scheduler's graph.
        root = metas[i][3]
        trap = root == "BPT" and "BPT.TRAP" in text and not sass_text.never_runs(text)
        if (root in ("USETMAXREG", "BSSY", "BSYNC") or trap) and cfg.block_of[i] in leads:
            rows.add(i)
            if root in ("BSSY", "BSYNC"):
                # The predicate operand can select lanes even without a guard.
                inputs(i)
        elif i not in high_rows:
            continue
        guard = _GUARD.match(text).group(1)
        pred = guard and re.search(r"\bU?P[0-6]\b", guard)
        if pred:
            # The use already has a mark. Rank the writes that reach its
            # guard so independent uses can still trade places.
            pending.append((i, pred.group()))

    def writer(i):
        rows.add(i)
        inputs(i)
        reads, _ = sass_memory.access_spaces(metas[i][3], flow[i])
        for space in reads:
            if space == "local":
                pending.append((i, _local_word(flow[i]) or space))
            else:
                # A producing warp can exit without reaching this load.
                pending.append((None, space))

    def memory_producers():
        by_space = defaultdict(list)
        for j, meta in enumerate(metas):
            _, spaces = sass_memory.access_spaces(meta[3], flow[j])
            if not spaces and meta[3] != "BAR":
                continue
            if cfg.block_of[j] not in reachable or sass_text.never_runs(flow[j]):
                continue
            # CTA barriers can order a writer against its reader even
            # when the stores themselves stay in the same order.
            if meta[3] == "BAR":
                writer(j)
            for space in spaces:
                by_space[space].append(j)
        return by_space

    # Walk registers and local memory backwards from each use. None in
    # place of a row requests all reachable writers, once per space.
    seen = defaultdict(set)
    producers = None
    while pending:
        i, source = pending.pop()
        if i in seen[source]:
            continue
        seen[source].add(i)
        if i is None:
            if producers is None:
                producers = memory_producers()
            for j in producers[source]:
                writer(j)
            continue
        slot = source if isinstance(source, tuple) else None
        local = slot is not None or source == "local"
        b = cfg.block_of[i]
        prevs = ((i - 1,) if i > cfg.blocks[b][0] else
                 (cfg.blocks[p][1] - 1 for p, _kind in cfg.pred.get(b, ()) if p in leads))
        for prev in prevs:
            if local:
                _, spaces = sass_memory.access_spaces(metas[prev][3], flow[prev])
                writes = "local" in spaces
            else:
                writes = source in metas[prev][1]
            if writes and not sass_text.never_runs(flow[prev]):
                other = _local_word(flow[prev]) if slot else None
                if not (slot and other and slot[0] == other[0] and abs(slot[1] - other[1]) >= 4):
                    writer(prev)
                # Only a full, unconditional write replaces the old value.
                # A store can miss the address or write only part of it.
                if (not local and not sass_text.guard_may_skip(flow[prev])
                        and source in sass_text.definite_writes(flow[prev], metas[prev][1])):
                    continue
            # Past even a conditional write to the base, earlier offsets
            # are incomparable. Keep every possible store on that path.
            pending.append((prev, "local" if slot and slot[0] in metas[prev][1] else source))
    return rows


class _MarkCounts:
    """Give equal collections of marks the same number in both kernels.

    A path can enter anywhere in a long tail. Copying and sorting the
    remaining marks at every such entry takes quadratic space and time.
    Instead, keep the counts in a shared binary tree. A mark's number
    gives its path from the root (low bit first, up to the leading 1).
    Adding it changes just the nodes on that path. Each distinct node
    gets one number, so a root compares all counts exactly, even when
    independent uses change order. The dictionary checks full node equality.
    """

    def __init__(self):
        self.marks = {}
        self.nodes = [(0, 0, 0)]  # zero denotes an empty subtree at any depth
        self.ids = {}

    def add(self, root, marks):
        for mark in marks:
            key = self.marks.setdefault(mark, len(self.marks) + 1)
            root = self._increment(root, key)
        return root

    def _increment(self, root, key):
        count, even, odd = self.nodes[root]
        if key == 1:
            count += 1
        elif key & 1:
            odd = self._increment(odd, key >> 1)
        else:
            even = self._increment(even, key >> 1)
        node = count, even, odd
        index = self.ids.setdefault(node, len(self.nodes))
        if index == len(self.nodes):
            self.nodes.append(node)
        return index


def _decision_ways(succ, marks, place, counts):
    """Share the part of a path that leads to its next decision across all starting blocks."""
    ways: dict[int, tuple] = {}

    def way(start: int) -> tuple:
        """Count each mark once up to and including the next decision block."""
        path, on_path = [], set()
        b = start
        while b not in ways and b not in place and b not in on_path:
            targets = {nxt for nxt, _kind in succ.get(b, ())}
            if len(targets) != 1:
                break
            path.append(b)
            on_path.add(b)
            b = targets.pop()

        if b not in ways:
            # A decision stops the walk. At a loop or a split outside
            # the decision list, collect each reachable block only once.
            seen, work, high, met = {b}, [b], 0, set()
            while work:
                cur = work.pop()
                high = counts.add(high, marks[cur])
                if cur in place:
                    met.add(place[cur])
                    continue
                for nxt, _kind in succ.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        work.append(nxt)
            ways[b] = high, tuple(sorted(met))
            # Every entrance to the same cycle sees the same marks.
            while path and path[-1] in seen:
                ways[path.pop()] = ways[b]

        high, met = ways[b]
        for cur in reversed(path):
            high = counts.add(high, marks[cur])
            ways[cur] = high, met
        return ways[start]

    return way


def _low_reg_branches(texts: list[str], words: list[int], keep: int, cfg_state,
                      high_rows: set[int], counts: _MarkCounts) -> Optional[list]:
    """Compare the paths to shared uses that some warps may be unable to run.

    A reachable block makes a decision if it can send warps to different
    blocks or end some warps at a guarded EXIT or KILL. Keep the decisions
    on paths to high uses and their inputs, even before an allocation.

    For the entry and each outgoing edge, record the marks up to the next
    decision, including that block, and the positions of the decisions
    reached. The marks cover allocations, traps, high uses and the inputs
    that decide which warps can reach them. Plain jumps can change layout.
    A guard that starts skipping another decision must change the result,
    even when the same instructions are reachable in the end.

    Preserve decision order because identical instructions can test
    different warps. The comparison can reject harmless reorderings and
    cannot prove predicate values or trace unmodelled memory operations.
    The register budget guide describes these limits. If the classifier
    rows are missing, return None so the caller refuses the edit.
    """
    cfg, reachable, flow, metas = cfg_state
    if metas is None:
        return None
    ends = _may_end_blocks(flow, cfg, metas)
    # Keep the edge kinds. Two retreating edges both carry the label
    # "back" in cfg.succ, which would hide a swap of the two arms.
    succ = cfg.raw_succ
    marks = [[] for _ in cfg.blocks]

    # Only reachable predecessors can supply a value. A skipped writer
    # must not change the order of the definitions that do reach a guard.
    leads = {cfg.block_of[i] for i in high_rows}
    work = list(leads)

    def decides(b: int) -> bool:
        # A branch can send a warp through the deallocation or past it.
        # All warps may still own enough registers at the branch itself.
        targets = {nxt for nxt, _kind in succ.get(b, ())}
        return (b in reachable and (len(targets) > 1 or b in ends)
                and not targets.isdisjoint(leads))

    while True:
        while work:
            for prev, _kind in cfg.pred.get(work.pop(), ()):
                if prev in reachable and prev not in leads:
                    leads.add(prev)
                    work.append(prev)
        place = {b: k for k, b in enumerate(b for b in range(len(cfg.blocks)) if decides(b))}
        predicates = _predicate_rows(flow, cfg, metas, place, leads, high_rows, reachable)
        # Revisit the graph when a load brings in a producer on a
        # separate path. Its branches can themselves depend on a load.
        work = list({cfg.block_of[i] for i in predicates} - leads)
        if not work:
            break
        leads.update(work)
    if not place and not predicates:
        return []

    # A BSYNC can have several resume edges and a fall-through, all
    # labelled "bsync". Remember the particular way each BSSY selects.
    # Compare the destination's contents below, so padding can move it.
    resumes = {16 * cfg.blocks[nxt][0]: nxt for edges in succ.values()
               for nxt, kind in edges if kind == "bsync"}
    arms = []

    # Number decisions' inputs, traps and allocations in a walk from the
    # entry, taking edges in kind order. A plain jump can lay a producer
    # after the join without changing execution order. Record each high
    # register use at the last such position. Independent uses can trade
    # places there but cannot move past a guarded DEALLOC with the same
    # possible sizes.
    visited, work, rank = set(), [cfg.block_of[0]], 0
    while work:
        b = work.pop()
        if b in visited or b not in leads:
            continue
        visited.add(b)
        for i in range(*cfg.blocks[b]):
            if i in predicates:
                rank += 1
                mark = (rank, "decision input", words[i] & keep)
                if metas[i][3] == "BSSY" and resumes:
                    match = sass_text.PCREL_RE.match(flow[i])
                    if match is None:
                        return None
                    try:
                        target = int(match.group("target"), 0)
                    except ValueError:
                        return None
                    if target in resumes:
                        mark = (rank, "arm", match.group("head").strip())
                        arms.append((rank, resumes[target]))
                marks[b].append(mark)
            if i in high_rows:
                marks[b].append((rank, "use", words[i] & keep))
        work.extend(n for n, _kind in sorted(succ.get(b, ()), key=lambda edge: (edge[1], edge[0])))

    way = _decision_ways(succ, marks, place, counts)
    sig: list = [way(cfg.block_of[0])]
    for b in place:
        row = re.sub(r"-?\b0x[0-9a-fA-F]+\b", "<T>", texts[cfg.blocks[b][1] - 1]).strip()
        # sorted tuples, not sets: sets compare by inclusion, which orders two edges of one kind by chance
        ways_out = []
        for nxt, kind in succ.get(b, ()):
            if kind == "bsync" and cfg.blocks[b][1] == cfg.blocks[nxt][0]:
                kind = "bsync fall-through"
            ways_out.append((str(kind),) + way(nxt))
        sig.append((row, tuple(sorted(ways_out))))
    sig.extend(("arm", rank, way(target)) for rank, target in arms)
    return sig


def _row_ceilings(texts: list[str], declared: int, absolute: bool = False
                  ) -> tuple[list[tuple[int, int, frozenset]], bool]:
    """The USETMAXREG register budget: each row's ``(registers its warp may hold there, the USETMAXREG row that set it or -1 for
    the declared count, the sizes its warp may hold there)`` and whether the control flow was followed.
    The entry runs at the declared count, a USETMAXREG row lowers it to its size from itself on (a
    TRY_ALLOC raise is never credited), a join keeps the smaller, and a block the entry cannot reach, or
    any row when the control flow cannot be followed, gets the smallest. The sizes tell apart roles a
    TRY_ALLOC raise would merge: a DEALLOC sets its size; a TRY_ALLOC adds its size to the old ones,
    and sets it past ptxas's retry branch (``_retried``) (an unreachable row has none; a USETMAXREG
    row has the sizes before it). A guarded USETMAXREG row (``_guarded``) may not run, since this
    check cannot read its predicate, so it only adds its size to the old ones, and a guarded
    TRY_ALLOC is never credited."""
    every, followed, _cfg_state = _row_ceilings_and_cfg(texts, declared, absolute)
    return every, followed


def row_ceilings(texts: list[str], declared: int, *, absolute: bool = False, why: bool = False,
                 kernel: str = "kernel", base: Optional[list[str]] = None):
    """The registers this check holds each row of a USETMAXREG kernel to, and whether it
    followed the control flow. A tool that places registers before the edit (ktime's homes and stamp
    kits) reads its floor here, so it keeps to the same answer :func:`judge` holds the edit to.
    ``absolute``: the texts name absolute branch targets (nvdisasm's), not our decoder's displacements.
    ``kernel`` names the kernel in the check's refusal, and with ``absolute`` it is the symbol by which a
    RET.REL base may name the function's start. ``base``: the input's rows, when the texts are an edit of
    them (ktime's retry-loop rule asks about a loop broken). The check then judges the texts as
    check_cubin judges an edit of that input, so path 2 refuses a USETMAXREG row that runs where none of
    its input copies ran (``_strict_floor``). Rows are told apart by their text here, where check_cubin
    reads their instruction bits, so two USETMAXREG rows whose words differ only in bits nvdisasm does not
    print count as one row here, and an edit check_cubin refuses can pass.
    None: the texts are their own input.

    It answers on the path the check takes for an edit of these rows (managed_floor's path decision).
    On path 1 it gives this walk's numbers. On path 2 it gives the smallest allocation path 2 holds each row
    to (_strict_ceilings), and on a row no warp reaches, the smallest allocation any warp holds. Where path 2
    cannot follow the control flow, or would refuse one of these rows, every row gets the smallest allocation
    any warp holds and followed is False; with why=True a third value carries the check's own refusal of an
    edit of ``base`` to these rows, with no base an edit that changes none of them (None where it refuses
    none). judge still checks every edit. It reads no cubin, so it does not see the reported case's function spans
    (``function_tops``): check_cubin sends an edit they cover to path 1 whatever its rows name, and
    judge's answer for such an edit can differ from this one."""
    texts, declared = list(texts), int(declared)
    base = texts if base is None else list(base)
    reasons = _path_decision(texts, base) if _setmaxreg_rows(texts) else ()
    if not reasons:
        # The limit, the check of moved rows and the check of new rows
        # must use the same graph. Rebuilding it in judge would interpret
        # nvdisasm's absolute branch targets as displacements.
        walk = _row_ceilings_and_cfg(texts, declared, absolute)
        every, followed, _cfg = walk
        caps = [c[0] for c in every]
        if not why:
            return caps, followed

    # A distinct text stands in for an instruction word. Path 2 needs
    # the verdict even for a request for limits alone.
    ids = {t: n for n, t in enumerate(dict.fromkeys(base + texts))}
    words, base_words = [ids[t] for t in texts], [ids[t] for t in base]
    new = new_rows_of(words, base_words)
    refusal = None
    try:
        if reasons:
            floor = _strict_floor(kernel, texts, words, base, base_words, declared, declared,
                                  reasons, absolute)
            _judge_strict(kernel, texts, declared, base, new, floor)
        else:
            floor = _managed_floor_main(kernel, texts, words, base, base_words, declared, declared,
                                        absolute=absolute, walk=walk)
            _judge_main(kernel, texts, declared, base_texts=base, new_rows=new,
                        managed_floor=floor, walk=walk)
    except ValueError as exc:
        refusal = str(exc)
    if reasons:
        sizes = [_setmaxreg_size(texts[i]) for i in _setmaxreg_rows(texts)]
        low = min([declared] + [n for n in sizes if n is not None])
        if refusal is None:
            caps, followed = [min(a)[0] if a else low for a in floor.allocs], True
        else:
            caps, followed = [low] * len(texts), False
    return (caps, followed, refusal) if why else (caps, followed)


# ── the path decision: from the rows' text alone ───────────────────────────────────────────

def _undecoded(text) -> bool:
    """A row the decoder could not read (as judge() reads one): no text, or nvdisasm's `<no-variant>`."""
    return not isinstance(text, str) or not text.strip() or text.startswith("<no-variant>")


class _RoutedWord(NamedTuple):
    """One entry of ``_ROUTED_WORDS``: a word, in capitals, and what path 2 does with it."""
    word: str
    prefix: bool   # it also decides every longer word that starts with it and that no other entry names
    models: bool   # True: path 2 models it where it stands as a row's mnemonic root; False: refused by name
    what: str      # what it is, in the words of its refusal and of SASS_EDITING.md


#: The routed words of the reported case: the one list that both the path decision
#: and path 2's walk read. A USETMAXREG kernel whose input or edit names one of these words anywhere in a
#: row's text takes path 2 (``_path_decision``). Path 2's walk then models each such word where it stands, or
#: refuses it by name, before it trusts any edge (``_routed_by_name``, ``_classifier_routed_why``). It models
#: only the CALL of a CALL.REL and a RET, which ``_leaf_calls`` proves or refuses, and such a CALL.REL or RET
#: that can never transfer (`CALL.REL.NOINC !PT`, `@!PT RET`) is modelled as the NOP every classifier reads it
#: as; any other form that can never transfer, a dead CALL.ABS among them, refuses by name as its live form
#: does. The words are the call and return roots the scheduler's classifier names (analyze_deps.CONTROL_ROOTS,
#: sass_sched.cfg's _OPAQUE_ROOTS and FLOW_EXTRA_ROOTS) and CAL, and the two prefix entries keep
#: an over-approximation, so every word that starts with CALL or RET routes. test_sass_regbudget.py
#: pins the list against the classifier's public constants (CONTROL_ROOTS and FLOW_EXTRA_ROOTS, which hold
#: every root of the private _OPAQUE_ROOTS today), against today's nine call and return roots and against
#: every SM's opcode table, and generates a test from each entry.
_ROUTED_WORDS = (
    _RoutedWord("CALL", False, True, "a call, which path 2's walk follows only as the root of a CALL.REL, "
                                     "the leaf call that _leaf_calls proves or refuses"),
    _RoutedWord("RET", False, True, "a return, which path 2's walk follows only where _leaf_calls proves "
                                    "that it returns after a CALL of its own callee"),
    _RoutedWord("CALLU", False, False, "a rarer call form"),
    _RoutedWord("CALLA", False, False, "a rarer call form"),
    _RoutedWord("RETU", False, False, "a rarer return form"),
    _RoutedWord("CAL", False, False, "an older spelling of a call"),
    _RoutedWord("JCAL", False, False, "an older call form"),
    _RoutedWord("LONGJMP", False, False, "a jump to a saved pc, which lands where a return does"),
    _RoutedWord("PRET", False, False, "a pre-return"),
    _RoutedWord("RTT", False, False, "the return from a trap, to a pc that no row's text names"),
    _RoutedWord("CALL", True, False, "a call form that starts with CALL and that no other entry names"),
    _RoutedWord("RET", True, False, "a return form that starts with RET and that no other entry names"),
)

#: a word of a row's text: a run of letters, digits and underscores, since every other character separates
_WORD = re.compile(r"[A-Za-z0-9_]+")

# a row's guard, however it is spaced (rsi_core.sass_text's _GUARD_RE tolerates a space after `@` or `!`)
_GUARD = re.compile(r"^\s*(@\s*!?\s*\S+\s+)?")

# how every refusal of a routed word ends, so that a reader of the refusal, and _walk_fix, can tell it
_BY_NAME = "so path 2 refuses it by name"


def _routed_entry(word: str) -> Optional[_RoutedWord]:
    """The entry of ``_ROUTED_WORDS`` that decides ``word``, a word in capitals: the entry that names it, else
    the prefix entry it starts with, else None, when the word routes nothing."""
    for entry in sorted(_ROUTED_WORDS, key=lambda e: e.prefix):   # the entries that name a word come first
        if word == entry.word or (entry.prefix and word.startswith(entry.word)):
            return entry
    return None


def _routed_words(text) -> list[tuple[str, _RoutedWord, Optional[str]]]:
    """The predicate of the reported case, which the path decision and path 2's walk both read. For each word of a row's
    text that ``_ROUTED_WORDS`` decides, in the row's order, it gives ``(the word, its entry, why path 2
    refuses it there)``, with None for the why where path 2 models the word as it stands. A word is any run
    of letters, digits and underscores, read in capitals, so no punctuation, case or spacing hides one
    (`RTT;`, `{CALL`, `@PT,CALL`, `call.rel`, `@ PT CALL`), and the whole text counts, a word past the row's
    `;` included. Only a letter, digit or underscore glued to a word hides it (`@P0CALL.REL` is the word
    P0CALL), and no reader takes such a row for a call either (a test pins it).
    Path 2 models a word only where its entry says it does and the word stands as the row's mnemonic root
    (the part of the mnemonic, past the guard, before its first "."), written in capitals as the decoder
    writes it, and it models a CALL only as the root of a CALL.REL. It refuses every other routed word by
    name. A row that is not text names nothing here (``_path_decision`` reads it as undecoded).

    This is the one raw-text read of control flow that test_raw_control_roots.py allows for the register
    budget. By itself it never grants: it only sends a kernel to path 2, or makes path 2 refuse. What path 2
    passes rests on path 2's walk being sound, and that walk follows the control flow only through the
    scheduler's classifier, which must read each modelled word's root the way this does
    (``_classifier_routed_why``). The read over-approximates on purpose, so a CALL or RET that can never
    transfer routes too. Where it is a CALL.REL or RET written as path 2 models it (`CALL.REL.NOINC !PT`,
    `@!PT RET`), the walk reads it as the NOP the classifier reads it as; any other such form refuses by
    name. It needs nothing but the text, so it reads no classifier and imports nothing that may
    fail."""
    if not isinstance(text, str):
        return []
    head = text.split(";", 1)[0]
    at = _GUARD.match(head).end()   # where the mnemonic starts
    mnemonic = (head[at:].split() or [""])[0]
    root = mnemonic.split(".")[0]
    found = []
    for m in _WORD.finditer(text):
        word = m.group().upper()
        entry = _routed_entry(word)
        if entry is None:
            continue
        if not entry.models:
            why = ", %s, which path 2's walk has no reading of, %s" % (entry.what, _BY_NAME)
        elif (m.start(), word) != (at, root):
            why = (" other than as its mnemonic's root, written in capitals as the decoder writes it, the "
                   "one place where path 2 models it, %s" % _BY_NAME)
        elif root == "CALL" and mnemonic.split(".")[1:2] != ["REL"]:
            why = (" as the root of %s, and path 2 models a CALL only as a CALL.REL, since any other "
                   "CALL, a CALL.ABS among them, calls code outside the kernel (ptxas's external "
                   "__assertfail call is one: a known limit), %s" % (mnemonic, _BY_NAME))
        else:
            why = None
        found.append((word, entry, why))
    return found


def _path_decision(texts: list[str], base_texts: Optional[list[str]]) -> tuple[str, ...]:
    """The one path decision of the reported case, which ``managed_floor`` makes once per judged edit and hands
    ``judge`` in its floor (``_StrictFloor``): why the edit takes path 2, one clause for each kernel, of the
    edit and the input, whose rows name a routed word (``_routed_words``) or hold a row that does not decode
    (``_undecoded``), such as ``("the input has calls",)``; ``()`` for path 1. It is a pure function of the
    rows' text and reads no classifier, so no failure of the classifier, lasting or one-off, can change the
    path of a kernel, and path 1 runs main's code with nothing read in front of it.
    That holds for each kernel. In one cubin (``check_cubin``), a kernel on path 2 makes more classifier reads
    than main makes for it, so a one-off failure may land in another kernel than it would on main; the verdict
    of each kernel on path 1 is still one that main's code gives under some one-off failure.
    ``managed_floor`` does not make this decision for an edit it is handed the reported case's function spans
    for (``function_tops``), which takes path 1."""
    out = []
    for name, rows in (("the edit", texts), ("the input", base_texts or ())):
        rows = list(rows)
        if any(_routed_words(t) for t in rows):
            out.append(name + " has calls")
        elif any(_undecoded(t) for t in rows):
            out.append(name + " has a row that does not decode")
    return tuple(out)


def path_reasons(texts: list[str]) -> tuple[str, ...]:
    """Why rows ``texts``, read as an edit's, send the register-budget check to path 2:
    ("the edit has calls",) when a row names a routed word (``_ROUTED_WORDS``), else ("the edit has a
    row that does not decode",) when a row does not decode, and () when they hold no USETMAXREG row or
    neither holds. An edit's input rows may send it there too, so a tool that inserts rows (ktime) asks
    with the input's rows, and its tests check with this function that its own rows leave the kernel
    on its path. It reads the rows alone, so it does not see the reported case's function spans (``function_tops``):
    an edit that ``check_cubin`` finds them for takes path 1 whatever this says."""
    texts = list(texts)
    return _path_decision(texts, None) if _setmaxreg_rows(texts) else ()


# ── path 2: the strict walk ─────────────────────────────────────────────────────────────────

# How path 2 reports a failed classifier read or graph construction to _walk_fix.
_UNREAD = "the scheduler's classifier could not be read"
_READ_FAILED = "reading it failed"


class _StrictFloor(int):
    """``managed_floor``'s answer on path 2, which carries its one path decision to ``judge``: the
    floor itself, an int as main's is, plus what ``judge`` needs from ``managed_floor``'s one walk, so it
    reads no classifier and walks nothing. ``allocs`` holds each row's allocations in the edit
    (``_strict_ceilings``), ``texts`` and ``declared`` the edit's rows and declared count, which ``judge``
    must be handed again, and ``why`` why the edit took path 2 (``_path_decision``'s clauses, joined), for
    its refusals. ``judge`` takes path 2 exactly when its floor is one of these. Arithmetic or ``int()`` on
    it gives a plain int, which ``judge`` reads as path 1, so a caller hands it on as it is (copy.copy and
    unpickling raise: its constructor needs what it carries)."""

    def __new__(cls, floor: int, allocs: list[frozenset], texts: list[str], declared: int, why: str):
        self = super().__new__(cls, floor)
        self.allocs, self.texts, self.declared, self.why = tuple(allocs), tuple(texts), declared, why
        return self


def _mma_family(text: str) -> bool:
    """Whether a row's mnemonic, read past its guard however spaced, is an MMA-family one."""
    root = (text[_GUARD.match(text).end():].split() or [""])[0].split(".")[0]
    return "MMA" in root


def _retried_exactly(texts: list[str], t: int, cfg) -> bool:
    """Is the TRY_ALLOC at row ``t`` inside ptxas's retry loop, exactly as ptxas emits it on sm_100a
    (bh08_epilogue, bh09_simpler, bh14_nvfp4)? Three unguarded rows that are one whole block:

        L:  NOP ;
            USETMAXREG.TRY_ALLOC.CTAPOOL UPn, size ;
            BRA.U !UPn, L ;

    whose only ways out are that branch back to L and the fall-through. The branch reads the predicate
    the TRY_ALLOC wrote on the row before, so a warp falls through only when its TRY_ALLOC succeeded,
    and a warp that loops runs only the NOP, which names no register, before it tries again. So the
    rows past the branch run on the TRY_ALLOC's size. Any other shape, an edit's own row inside the
    loop included, gets no credit: a proof built from a list of exclusions kept turning up
    holes, so only this pattern is allowed. Path 2 only; path 1 has ``_retried``,
    which since the reported case also credits ptxas's loop only, with leading NOPs, sm_90a's PLOP3 copy and an
    edit's rows that touch neither predicate allowed inside it."""
    if not (1 <= t and t + 1 < len(texts)):
        return False
    m = re.fullmatch(r"\s*USETMAXREG\.TRY_ALLOC\.CTAPOOL (UP[0-6]), (?:0x[0-9a-f]+|\d+)\s*;?\s*",
                     texts[t])
    if m is None or not re.fullmatch(r"\s*NOP\s*;?\s*", texts[t - 1]):
        return False
    if not re.fullmatch(r"\s*BRA\.U !%s, [^,;\s]+\s*;?\s*" % m.group(1), texts[t + 1]):
        return False
    loop = cfg.block_of[t]
    if tuple(cfg.blocks[loop][:2]) != (t - 1, t + 2):
        return False
    after = {cfg.block_of[t + 2]} if t + 2 < len(texts) else set()
    return {s for s, _k in cfg.succ.get(loop, ())} == {loop} | after


def _leaf_calls(texts: list[str], setmaxreg_rows: set[int]):
    """The register budget for a kernel with calls (ptxas's tcgen05 dealloc guardrails): ``((stand-in texts,
    {callee row: the CALL rows that enter it}), None)`` when its every CALL is a CALL.REL of a leaf
    callee in the kernel, ``(None, why)`` when one is not, and ``(None, None)`` when it holds no
    CALL.REL (``_strict_ceilings`` then names sass_sched.cfg's own reason).

    ``sched_check._call_graph`` proves each RET's returns, and ``_callee_why`` that each callee is entered
    only by CALLs and calls nothing. Each RET must return only to the row after a CALL of its own callee,
    and no callee may hold a USETMAXREG row, since one would change the caller's allocation behind the
    CALL. The proof (sass_sched.retaddr ``proven_transfers``) lists a RET's landings over every CALL whose
    callee reaches it, but holds only when each such CALL is unguarded and bakes its own return pc (an
    unguarded MOV or IMAD.MOV.U32 of it, in a straight run above the CALL with no row between touching
    that register), and the callee hands that same value, or a plain copy of it, to the RET on every
    path (a RET whose register may not hold it on some path, through a write guarded or not, refuses).
    So a warp comes back to the row after the CALL that entered it, holding what it held, never to
    another CALL's return row (a producer whose return register may hold a
    consumer's return pc is refused by the proof). The stand-in therefore turns each CALL into a NOP,
    which falls through to the row its callee returns to, and each callee RET into an EXIT:
    sass_sched.cfg vouches for the caller's rows, and each callee row is given what its CALLs ran
    under."""
    from kerneltools.sassedit import sched_check as _sc
    g, why = _sc._call_graph_why(texts)
    if g is None:
        return None, why
    why = _sc._callee_why(g, texts, ())
    if why is not None:
        return None, why
    if not g.calls:
        return None, None
    callers: dict[int, set[int]] = {}
    for call, entry in sorted(g.calls.items()):
        body, todo = set(), [entry]
        while todo:
            k = todo.pop()
            if k not in body:
                body.add(k)
                todo.extend(y for y in g.get(k, ()) if y not in g.rets.get(k, ()))
        rets = body & set(g.rets)
        if not rets:
            return None, "the callee of %s never returns" % _row(texts[call], call)
        if body & setmaxreg_rows:
            k = min(body & setmaxreg_rows)
            return None, ("the callee of %s holds %s, which would change its caller's allocation "
                          "behind the CALL" % (_row(texts[call], call), _row(texts[k], k)))
        for r in sorted(rets):
            if call + 1 not in g.rets[r] or any(
                    g.calls.get(back - 1) != entry for back in g.rets[r]):
                return None, ("%s, in the callee of %s, may return elsewhere than after a CALL of "
                              "that callee" % (_row(texts[r], r), _row(texts[call], call)))
        for k in body:
            callers.setdefault(k, set()).add(call)
    outside = sorted(set(g.rets) - set(callers))
    if outside:
        return None, "%s is a RET outside every callee" % _row(texts[outside[0]], outside[0])
    stand_in = list(texts)
    for k in g.calls:
        stand_in[k] = _GUARD.match(texts[k]).group(0) + "NOP ;"
    for k in g.rets:
        stand_in[k] = _GUARD.match(texts[k]).group(0) + "EXIT ;"
    return (stand_in, callers), None


def _routed_by_name(texts: list[str]) -> Optional[str]:
    """Path 2's first reading of the routed list, from the rows' text alone and before its walk trusts any
    edge: the refusal of the first routed word that path 2 does not model where it stands
    (``_routed_words``), naming the word and its row, or None."""
    for k, text in enumerate(texts):
        for word, _entry, why in _routed_words(text):
            if why is not None:
                return "%s names %s%s" % (_row(text, k), word, why)
    return None


def _classified(texts: list[str]):
    """``(metas, None)``, the scheduler's classifier's metas of ``texts`` (sass_sched.cfg.metas_for), through
    which alone path 2's walk follows a kernel, or ``(None, why)`` when it cannot read them: no sass_sched
    bundle on this host, a failed import, a row it guesses (a ruleless `CLMAD.LO` with no synth R/W tier
    loaded raises GuessedRWError), or any other exception."""
    try:
        from kerneltools.sassedit import sched as _sched
        if not _sched.stall_on_path():
            return None, "%s (the scheduler bundle is not on this host)" % _UNREAD
        from sass_sched import cfg as _scfg
        return _scfg.metas_for([t.split(";", 1)[0].strip() for t in texts]), None
    except Exception as exc:  # noqa: BLE001 - any failure: the walk cannot follow
        if type(exc).__name__ == "KeptAnswerDiffers":
            raise
        return None, "%s (%s: %s)" % (_UNREAD, type(exc).__name__, exc)


def _classifier_routed_why(texts: list[str], metas) -> Optional[str]:
    """Path 2's second reading of the routed list, against the scheduler's classifier (its ``metas`` of
    ``texts``), before its walk trusts any edge: why the classifier and a row's text disagree about a routed
    word, or None. A row whose text names a word that path 2 models, as its mnemonic root
    (``_routed_words``), must have that root in the metas too, or a NOP when the row can never transfer
    (rsi_core.sass_text.never_transfers), which is how every classifier reads such a row. A row whose root in
    the metas is a routed word must name that word so in its text. Then the walk, which follows the control
    flow only through the metas, follows exactly the routed rows the text says it models."""
    for k, (text, meta) in enumerate(zip(texts, metas)):
        root = str(meta[3])
        modelled = {word for word, _entry, why in _routed_words(text) if why is None}
        if modelled and root not in modelled and not (root == "NOP" and sass_text.never_transfers(text)):
            return ("%s names %s as its mnemonic's root, but the scheduler's classifier reads that root "
                    "as %s, and path 2 follows a routed word only where the classifier reads the same root "
                    "(or a NOP, for a row that can never transfer), %s"
                    % (_row(text, k), min(modelled), root, _BY_NAME))
        if root not in modelled and _routed_entry(root.upper()) is not None:
            return ("the scheduler's classifier reads the root of %s as %s, a routed word that the row's "
                    "text does not name as its mnemonic's root, %s" % (_row(text, k), root, _BY_NAME))
    return None


def _trap_resumes(texts: list[str], cfg) -> dict[int, set[int]]:
    """Map a block ending at a trap to the block that follows it.

    Even where the graph ends a path at BPT.TRAP, a debugger can resume
    the warp at the next row. Keep that edge as sched_check and
    stall_paths do. A graph with no such trap needs no classifier read.
    Otherwise any failure to read the classifier stops the walk.
    """
    if not cfg.stats["term_trap"]:
        return {}
    from sass_sched import cfg as _scfg
    ctx = [t.split(";", 1)[0].strip() for t in texts]
    traps = _scfg.noreturn_traps(ctx, [16 * i for i in range(len(ctx))], _scfg.metas_for(ctx))
    out: dict[int, set[int]] = {}
    for k in traps:
        if k + 1 < len(ctx):
            out.setdefault(cfg.block_of[k], set()).add(cfg.block_of[k + 1])
    return out


#: a RET.REL row as sass_sched.retaddr's _RET_DISP_RE reads one: an optional guard, RET.REL with an optional
#: .NODEC, its register, then its base, a literal or a label symbol, and an optional `;`
_RET_BASE = re.compile(r"^(\s*(?:@!?U?P[0-7T]\s+)?RET\.REL(?:\.NODEC)?\s+R\d+\s+)"
                       r"(-?0x[0-9a-fA-F]+|-?\d+|`\([^)]*\))(\s*;?\s*)$")


def _ret_bases_as_displacements(texts: list[str], kernel: Optional[str]) -> list[str]:
    """nvdisasm's ``texts`` with each RET.REL base re-spelled as our decoder spells it: a displacement from
    the RET's own pc, with row k at pc 16*k, as sched_check._call_graph_why places the rows. nvdisasm names
    the function's first pc there, as a number (`RET.REL.NODEC R2 0x0`) or as the function's own symbol, but
    path 2's return proof (sched_waiver._proven_transfers) reads every base as a displacement, so without
    this it proved no RET in ktime's texts. A symbol is the function's start only when it names ``kernel``;
    any other symbol, and a literal that int() cannot read, is left as it is, so the proof still finds no
    landing there."""
    out = list(texts)
    for k, text in enumerate(texts):
        m = _RET_BASE.match(text)
        if m is None:
            continue
        head, base, tail = m.groups()
        if base.startswith("`"):
            if base[2:-1] != kernel:
                continue
            disp = -16 * k
        else:
            try:
                disp = int(base, 0) - 16 * k
            except ValueError:
                continue
        out[k] = "%s%s%s" % (head, "-0x%x" % -disp if disp < 0 else "0x%x" % disp, tail)
    return out


def _strict_ceilings(texts: list[str], declared: int, absolute: bool = False, *, kernel: Optional[str] = None
                     ) -> tuple[Optional[list[frozenset]], Optional[str]]:
    """Path 2's walk: ``(allocations, None)``, each row's ``{(registers its warp may hold
    as it runs, the USETMAXREG row that set them or -1 for the declared count)}`` (empty for a row no
    warp reaches), or ``(None, why)`` when the control flow cannot be followed. The entry holds the
    declared count; a DEALLOC sets its size; a TRY_ALLOC, which may fail, adds its size, and sets it
    only past ptxas's exact sm_100a retry loop (``_retried_exactly``); a join keeps every allocation of
    the paths into it; a leaf callee's rows hold every allocation their CALLs ran under
    (``_leaf_calls``); and a warp passes on past a BPT.TRAP that sass_sched.cfg ends its path at, as a
    debugger may resume it there (``_trap_resumes``), so a row below the trap holds what the trap's warp
    held. Before it trusts any edge it reads the routed list (``_ROUTED_WORDS``) twice: every routed word it
    does not model where it stands refuses by name (``_routed_by_name``), and so does a routed row that the
    scheduler's classifier reads otherwise than its text (``_classifier_routed_why``). It follows the
    control flow only through that classifier, so it gives up, saying so, when the classifier cannot read the
    kernel (``_classified``), and also on a guarded USETMAXREG row (whether it runs depends on a predicate
    this check cannot read), a size held in a register, a USETMAXREG row that is neither a DEALLOC nor a
    TRY_ALLOC, a CALL or RET it cannot pair, a row that does not decode, any other control flow
    sass_sched.cfg does not vouch for, and a DEALLOC to more registers than its warp may hold, which PTX
    leaves undefined (main's walk reads one as setting its size). Any read of the classifier that fails, the
    first one included, either makes the walk give up or leaves it a graph that sass_sched.cfg vouches for,
    built from a later read that succeeded. ``absolute``: the texts already name
    absolute branch targets (nvdisasm's), which the rewrite would move again, and RET.REL bases that name the
    function's first pc, which it re-spells as the displacements the return proof reads
    (``_ret_bases_as_displacements``, where ``kernel`` is the function's own symbol)."""
    if not texts:
        return [], None
    # as judge() reads an undecoded row; its transfer and its registers are both unknown
    bad = next((i for i, t in enumerate(texts) if _undecoded(t)), None)
    if bad is not None:
        return None, ("row %d does not decode, so what it does to the control flow and which "
                      "registers it names are unknown" % bad)
    named = _routed_by_name(texts)
    if named is not None:
        return None, named
    sites = {i: _setmaxreg_size(texts[i]) for i in _setmaxreg_rows(texts)}
    for i in sorted(sites):
        if sass_text.guard_may_skip(texts[i]):
            return None, ("%s is guarded, so whether it changes its warp's registers depends on a "
                          "predicate this check cannot read" % _row(texts[i], i))
        if sites[i] is None:
            return None, ("%s sets a register size this check cannot read (not an immediate)"
                          % _row(texts[i], i))
        if ".DEALLOC" not in texts[i] and ".TRY_ALLOC" not in texts[i]:
            return None, ("%s is neither a DEALLOC nor a TRY_ALLOC, so what its warp holds past it "
                          "is unknown" % _row(texts[i], i))
    callers: dict[int, set[int]] = {}
    try:
        from kerneltools.sassedit import sched_check as _sc
        from kerneltools.sassedit import text as _text
        targets = (_ret_bases_as_displacements(list(texts), kernel) if absolute
                   else _text._absolute_targets(texts))
        metas, unread = _classified(targets)
        if unread is not None:
            return None, unread
        misread = _classifier_routed_why(targets, metas)
        if misread is not None:
            return None, misread
        walked = targets
        cfg, why = _sc._followed_cfg(targets)
        if cfg is None:
            leaf, leaf_why = _leaf_calls(targets, set(sites))
            if leaf is None:
                return None, leaf_why or why
            walked, callers = leaf
            cfg, why = _sc._followed_cfg(walked)
        resumes = _trap_resumes(walked, cfg) if cfg is not None else {}
    except Exception as exc:  # noqa: BLE001 - no CFG: path 2 refuses
        if type(exc).__name__ == "KeptAnswerDiffers":
            # SASS_SCHED_SHARE_CHECK's cache-key failure raised in this try stays loud, even though
            # sched_check's own callers swallow it
            raise
        return None, "%s (%s: %s)" % (_READ_FAILED, type(exc).__name__, exc)
    if cfg is None:
        return None, why

    # the BRA.U of ptxas's exact retry loop -> its TRY_ALLOC: past that branch every warp holds its size
    held = {i + 1: i for i in sites if _retried_exactly(texts, i, cfg)}

    def step(i, v):
        """What a warp that held ``v`` as it ran row ``i`` holds past it."""
        if i in held:
            return frozenset({(sites[held[i]], held[i])})
        if i not in sites:
            return v
        if ".TRY_ALLOC" in texts[i]:
            return v | {(sites[i], i)}  # it may fail, and then the warp keeps what it held
        return frozenset({(sites[i], i)})

    inn = _block_allocations(cfg, frozenset({(declared, -1)}), step, frozenset.union, resumes)
    allocs = [frozenset()] * len(texts)
    for b, v in inn.items():
        for i in range(*cfg.blocks[b]):
            allocs[i] = v
            v = step(i, v)
    # a leaf callee runs on the allocation its warp held at the CALL that entered it
    for k, calls in sorted(callers.items()):
        if cfg.block_of[k] in inn:
            # a callee row the stand-in reaches other than through a CALL (_callee_why refuses an
            # entry by a branch or fall-through first)
            return None, "%s, inside a callee, is reached other than through a CALL" % _row(texts[k], k)
        allocs[k] = frozenset().union(*(allocs[c] for c in calls))
    for i in sorted(sites):
        low = min((s for s, _r in allocs[i]), default=None)
        if ".DEALLOC" in texts[i] and low is not None and low < sites[i]:
            return None, ("%s is a DEALLOC to %d registers where its warp may hold only %d: a "
                          "setmaxnreg.dec to more than the warp holds, "
                          "which PTX leaves undefined" % (_row(texts[i], i), sites[i], low))
    return allocs, None


def _strict_fit(kernel: str, texts: list[str], allocs, rows: Iterable[int], use: _Use, new: set[int],
                why: str) -> None:
    """Path 2's one rule for every row it judges, the input's and the edit's new ones alike: a row fits
    the smallest allocation its warp may hold where it runs (``_strict_ceilings``), and a row no warp
    reaches passes; ValueError naming the first that does not. No row keeps main's same-sizes
    exemption, and none is held to a floor instead. A row a warp reaches with no R/W rule counts at
    its widest (``_scan``), and an MMA-family one, whose spans no bound covers, refuses, as judge()
    refuses a new one. ``new`` (the rows the edit adds) and ``why`` (why the edit took path 2) only
    word the refusal: a row of the input refuses too, edited or not."""
    rows = set(rows)

    def which(i):
        return "a row the edit adds" if i in new else "a row of the input"
    for row, text, r_named, _u in use.ruleless:
        if row in rows and allocs[row] and r_named >= 0 and _mma_family(text):
            raise ValueError(
                "register budget: %s: %s, %s, has no R/W rule, and an MMA-family row's register spans "
                "are wider than any bound this check can assume, while %s, so each row a warp reaches "
                "must fit where it runs%s; refused"
                % (kernel, _row(text, row), which(row), why,
                   "" if row in new else ", the input's unedited rows included: this check cannot pass "
                   "an edit of this kernel until the R/W model has a rule for that row"))
    ruleless = {row: r_named for row, _t, r_named, _u in use.ruleless if r_named >= 0}
    for i in sorted(rows):
        if not allocs[i]:
            continue
        have, by = min(allocs[i])
        if use.per_row[i] <= usable_top(have):
            continue
        named = ("R%d (it has no R/W rule, so it is taken to reach R%d)"
                 % (ruleless[i], use.per_row[i]) if i in ruleless else "R%d" % use.per_row[i])
        fix = ("use registers at or below R%d in that row" % usable_top(have) if i in new else
               "keep the input's rows where every warp that runs them holds the registers they name. "
               "On this path no input row keeps main's exemption, and a guard that keeps a smaller "
               "role off a row is not read, so when the input itself runs this row there, this check "
               "refuses every edit of the kernel")
        raise ValueError(
            "register budget: %s sets its warps' registers with USETMAXREG, and %s, so each row must fit "
            "the smallest allocation its warp may hold where it runs: %s, %s, names %s, and in the edit "
            "it runs where its warp may hold only %d registers (%s), so it may name only R0..R%d. The "
            "declared count is never raised (it is the CTA pool's base, not a warp's allocation). The "
            "fix: %s"
            % (kernel, why, _row(texts[i], i), which(i), named, have,
               "the declared count" if by < 0 else "set by " + _row(texts[by], by), usable_top(have),
               fix))


def _walk_fix(why_not: str) -> str:
    """The fix that a refusal of path 2's walk names, chosen by what stopped the walk (``_strict_ceilings``'s
    ``why``), so that a kernel sent to path 2 by a row that does not decode, or a walk that did not settle,
    is not told to edit its calls."""
    if why_not.startswith((_UNREAD, _READ_FAILED)):
        return ("run the edit where the sass_sched bundle loads and its classifier reads every row of both "
                "kernels")
    if re.match(r"row \d+ does not decode", why_not):
        return ("make every row the edit adds one the decoder reads; on this path an input row that does "
                "not decode refuses every edit of the kernel")
    if _BY_NAME in why_not:
        return ("name no routed word but the CALL of a leaf CALL.REL and a RET, each as its row's mnemonic "
                "root, as ptxas writes them (regbudget._ROUTED_WORDS lists what path 2 models and what it "
                "refuses); an input row that names another refuses every edit of the kernel")
    return ("edit a kernel whose calls are leaf CALL.RELs that each bake their own return pc right above "
            "them, and whose USETMAXREG rows are unguarded, with immediate sizes, as ptxas emits them")


def _strict_walk(kernel: str, why: str, which: str, texts: list[str], declared: int,
                 absolute: bool = False) -> list[frozenset]:
    """``_strict_ceilings`` of one kernel, ``which`` ("the edit" or "the input"), or a refusal naming it:
    no row is held to the smallest allocation in the place of a walk. ``why`` is why the edit took path 2."""
    allocs, why_not = _strict_ceilings(texts, declared, absolute, kernel=kernel)
    if why_not is not None:
        raise ValueError(
            "register budget: %s sets its warps' registers with USETMAXREG and %s; %s's control "
            "flow cannot be followed: %s. On this path the check judges each row only "
            "where it follows what the row's warp holds, and holds no row to the smallest "
            "allocation instead; refused. The fix: %s"
            % (kernel, why, which, why_not, _walk_fix(why_not)))
    return allocs


def _check_allocation_rows(kernel, first, sites, original, *, followed):
    """Compare USETMAXREG words with scheduling bits removed.

    A followed path can copy an instruction, provided each copy also
    passes the role check. Without a graph, keep the exact sequence.
    """
    if followed:
        before, after = Counter(original.values()), Counter(sites.values())
        kept = before.keys() == after.keys() and before <= after
    else:
        kept = list(original.values()) == list(sites.values())
    if not kept:
        raise ValueError(
            "register budget: %s: the edit adds, removes or changes a USETMAXREG row (%s); "
            "the register budget of each warp role follows those rows, and this check cannot "
            "re-derive it; refused. The fix: keep the input's USETMAXREG rows as they are"
            % (kernel, first))


def _check_allocation_role(kernel, texts, i, sizes, allowed):
    """A copy must run with the same incoming sizes as an original, including the empty set."""
    if sizes not in allowed:
        raise ValueError(
            "register budget: %s: %s runs where its warp may hold %s registers, and the "
            "input's runs where it may hold %s: a warp role's allocation follows that "
            "row; refused. The fix: keep the input's USETMAXREG rows where they ran"
            % (kernel, _row(texts[i], i), sorted(sizes),
               " or ".join(str(sorted(x)) for x in sorted(allowed, key=sorted))))


def _strict_floor(kernel: str, texts: list[str], words: list[int],
                  base_texts: Optional[list[str]], base_words: Optional[list[int]],
                  declared_now: Optional[int], declared_in: Optional[int],
                  reasons: tuple[str, ...], absolute: bool = False) -> _StrictFloor:
    """``managed_floor`` on path 2, for an edit with USETMAXREG rows that ``_path_decision`` sent there
    for ``reasons``. The smallest allocation any role holds, marked and carrying the edit's allocations
    (``_StrictFloor``), when the input is known, the count unchanged, both kernels followed
    (``_strict_ceilings``, which reads the scheduler's classifier and refuses, saying so, when it cannot),
    the input's USETMAXREG rows kept (a copy only where it runs under the sizes one of its input copies
    ran under), and every row of the edit, the input's and the new ones, fits where it runs
    (``_strict_fit``); else it refuses. ``judge`` reads this walk from the floor and walks nothing, so
    the gate gives a new row this one verdict. ``absolute``: both kernels' texts name absolute branch
    targets (nvdisasm's, from ``row_ceilings``)."""
    from rsi_core import ctrl as _ctrl
    why = " and ".join(reasons)
    rows = _setmaxreg_rows(texts)
    first = _row(texts[rows[0]], rows[0])
    if base_texts is None or base_words is None or declared_in is None:
        raise ValueError(
            "register budget: %s sets its warps' registers with USETMAXREG (%s), so its rows "
            "may name registers past the declared count, and without the input kernel this "
            "check cannot tell the edit's rows from the input's; refused. The fix: edit it "
            "from its dump (apply-project), so the input is known" % (kernel, first))
    if declared_now != declared_in:
        raise ValueError(
            "register budget: %s sets its warps' registers with USETMAXREG (%s) and %s, and the "
            "edit's declared count, %s, differs from the input's, %s: every warp starts at the declared "
            "count, and on this path the check judges each row against the allocations it follows "
            "from it, so it cannot take a changed count as given; refused. The fix: keep the input's "
            "declared count, %s"
            % (kernel, first, why, declared_now, declared_in, declared_in))
    allocs = _strict_walk(kernel, why, "the edit", texts, declared_now, absolute)
    base_allocs = _strict_walk(kernel, why, "the input", base_texts, declared_in, absolute)
    keep = ~_ctrl.CTRL_MASK
    sites = {i: words[i] & keep for i in rows}
    original = {i: base_words[i] & keep for i in _setmaxreg_rows(base_texts)}
    _check_allocation_rows(kernel, first, sites, original, followed=True)
    ran = defaultdict(set)
    for j, word in original.items():
        ran[word].add(frozenset(s for s, _r in base_allocs[j]))
    for i, word in sites.items():
        sizes = frozenset(s for s, _r in allocs[i])
        _check_allocation_role(kernel, texts, i, sizes, ran[word])
    every = set(range(len(texts)))
    _strict_fit(kernel, texts, allocs, every, _scan(texts, every), new_rows_of(words, base_words), why)
    return _StrictFloor(min([declared_now] + [_setmaxreg_size(texts[i]) for i in rows]),
                        allocs, texts, declared_now, why)


def _judge_strict(kernel: str, texts: list[str], declared: Optional[int], base_texts: Iterable[str],
                  new_rows: Optional[set[int]], floor: _StrictFloor) -> None:
    """``judge`` on path 2: each new row held to ``_strict_fit``'s rule over the allocations that
    ``floor`` carries from ``managed_floor``'s one walk, so it reads no classifier and walks nothing. It
    refuses a floor made for other rows or another declared count, and, with main's words, a uniform
    register past the file and a new row with no R/W rule that is MMA-family or whose uniform span may
    pass the file. Every row decodes here: the floor's walk refused a row that does not."""
    if (tuple(texts), declared) != (floor.texts, floor.declared):
        same_shape = (len(texts), declared) == (len(floor.texts), floor.declared)
        raise ValueError(
            "register budget: %s: judge was handed the floor managed_floor returned for other rows or "
            "another declared count (it was made for %d rows at %s registers, and %s): a path-2 floor "
            "carries the allocations of the rows it was made for, so it judges no others; "
            "refused. The fix: hand judge the floor managed_floor returned for these rows and this count"
            % (kernel, len(floor.texts), floor.declared,
               "these are as many rows at that count, but other rows" if same_shape else
               "these are %d rows at %s" % (len(texts), declared)))
    if new_rows is None:
        base = set(base_texts)
        new_rows = {i for i, t in enumerate(texts) if t not in base}
    use = _scan(texts, new_rows)
    ur_idx, ur_row, ur_text = use.ur
    if ur_idx >= UR_FILE:
        raise ValueError(
            "register budget: %s: %s names UR%d, and only UR0..UR%d exist on silicon "
            "(UR%d and up fault with CUDA_ERROR_ILLEGAL_INSTRUCTION; uniform registers "
            "never grow). The fix: use a uniform register below UR%d"
            % (kernel, _row(ur_text, ur_row), ur_idx, UR_FILE - 1, UR_FILE, UR_FILE))
    for row, text, r_named, ur_named in use.ruleless:
        if r_named >= 0 and _mma_family(text):
            raise ValueError(
                "register budget: %s: %s has no R/W rule, and an MMA-family row's "
                "register spans are wider than any bound this check can assume; "
                "refused" % (kernel, _row(text, row)))
        if ur_named >= 0 and ur_named + _RULELESS_UR_SPAN - 1 >= UR_FILE:
            raise ValueError(
                "register budget: %s: %s has no R/W rule, so its operand width is "
                "unknown, and UR%d with up to %d uniform registers may pass UR%d; "
                "refused. The fix: use a uniform register at or below UR%d"
                % (kernel, _row(text, row), ur_named, _RULELESS_UR_SPAN, UR_FILE - 1,
                   UR_FILE - _RULELESS_UR_SPAN))
    _strict_fit(kernel, texts, floor.allocs, new_rows, use, set(new_rows), floor.why)
    return None


# ── the gate: the path decided once, path 1 main's code over the reported case's fixed walk, with the reported case's refusal ──

def managed_floor(kernel: str, texts: list[str], words: list[int],
                  base_texts: Optional[list[str]], base_words: Optional[list[int]],
                  declared_now: Optional[int], declared_in: Optional[int], *,
                  function_tops: Sequence[tuple[int, int, int]] = ()) -> Optional[int]:
    """Check the retained rows and choose the allocation rule for judge().

    Pass the result and the same function spans to judge(). None asks it to
    check the whole kernel against its declaration. When a change to both
    the count and the instructions needs that check, this function also
    checks the new instructions against their warp allocations.

    A linked function span selects the ordinary walk. Otherwise a call,
    return or unreadable word in either version selects the strict walk.
    Its _StrictFloor carries the allocations into judge().
    """
    if not _setmaxreg_rows(texts):
        return None
    reasons = () if function_tops else _path_decision(texts, base_texts)
    if reasons:
        return _strict_floor(kernel, texts, words, base_texts, base_words, declared_now, declared_in,
                             reasons)
    return _managed_floor_main(kernel, texts, words, base_texts, base_words, declared_now, declared_in)


def judge(kernel: str, texts: list[str], declared: Optional[int], *,
          base_texts: Iterable[str] = (), entry: bool = True,
          new_rows: Optional[set[int]] = None,
          managed_floor: Optional[int] = None,
          sm: Optional[int] = None,
          function_tops: Sequence[tuple[int, int, int]] = ()) -> Optional[dict]:
    """Return None if the edit fits, or describe the required increase and occupancy cost.

    Raise ValueError for a row that cannot fit. Pass managed_floor()'s result
    unchanged so both checks use the same allocation rule. The strict walk
    carries its own allocations. Only the ordinary walk can use function_tops
    when it cannot follow a path.
    """
    if isinstance(managed_floor, _StrictFloor):
        return _judge_strict(kernel, texts, declared, base_texts, new_rows, managed_floor)
    return _judge_main(kernel, texts, declared, base_texts=base_texts, entry=entry, new_rows=new_rows,
                       managed_floor=managed_floor, sm=sm, function_tops=function_tops)


# Path 1 checks retained rows in _managed_floor_main and new ones in
# _judge_main. The text helper supplies its walk to both. The cubin
# editor decodes relative targets and may also supply linked function
# spans, which the text helper cannot see.

def _high_uses(words, use, ceilings, bar, keep):
    """Count uses above the kernel-wide limit and flag those a small warp must avoid."""
    counts, needs = Counter(), {}
    for i, word in enumerate(words):
        top = use.per_row[i]
        if top > bar:
            sizes = ceilings[i][2]
            counts[word & keep, sizes] += 1
            if sizes and top > usable_top(min(sizes)):
                needs[i] = word & keep
    return counts, needs


def _check_new_allocations(kernel, texts, new_rows, use, floor, ceilings, followed, function_tops=()):
    """Check each new row against the smallest allocation that can reach it."""
    ruleless = {row: r_named for row, _t, r_named, _u in use.ruleless if r_named >= 0}
    for i in sorted(new_rows):
        # without the control flow, every row is held to the caller's floor
        have, by = ceilings[i][:2] if followed else (floor, ceilings[i][1])
        if use.per_row[i] <= usable_top(have):
            continue
        if not followed and any(lo <= i < hi and use.per_row[i] <= top for lo, hi, top in function_tops):
            # only where the floor stands in for flow it could not follow: the function's own input
            # rows name the register, so every warp that runs the function holds it
            continue
        named = ("R%d (it has no R/W rule, so it is taken to reach R%d)"
                 % (ruleless[i], use.per_row[i]) if i in ruleless else "R%d" % use.per_row[i])
        raise ValueError(
            "register budget: %s sets its warps' registers with USETMAXREG, and %s may run "
            "in a warp that holds only %d registers (%s%s), so it may name only R0..R%d; it "
            "names %s. The declared count is never raised (it is the CTA pool's base, not "
            "a warp's allocation). The fix: use registers at or below R%d"
            % (kernel, _row(texts[i], i), have,
               "the declared count" if by < 0 else "set by " + _row(texts[by], by),
               "" if followed else "; the control flow cannot be followed, so every row is "
               "held to the smallest allocation any warp holds", usable_top(have), named,
               usable_top(have)))


def _managed_floor_main(kernel: str, texts: list[str], words: list[int],
                        base_texts: Optional[list[str]], base_words: Optional[list[int]],
                        declared_now: Optional[int], declared_in: Optional[int],
                        *, absolute: bool = False, walk=None) -> Optional[int]:
    """Check the roles of retained instructions and return the floor for judging new ones.

    An explicit count change needs both checks. Check new rows against their warp allocations
    here and leave the whole kernel to the ordinary declaration check in judge().
    """
    rows = _setmaxreg_rows(texts)
    if not rows:
        return None
    first = _row(texts[rows[0]], rows[0])
    if base_texts is None or base_words is None or declared_in is None:
        raise ValueError(
            "register budget: %s sets its warps' registers with USETMAXREG (%s), so its rows "
            "may name registers past the declared count, and without the input kernel this "
            "check cannot tell the edit's rows from the input's; refused. The fix: edit it "
            "from its dump (apply-project), so the input is known" % (kernel, first))
    changed_count = declared_now != declared_in
    if declared_now is None or (changed_count and words == base_words):
        return None
    from rsi_core import ctrl as _ctrl
    keep = ~_ctrl.CTRL_MASK
    if walk is None:
        walk = _row_ceilings_and_cfg(texts, declared_now, absolute)
    ceilings, edit_followed, cfg_state = walk
    # Compare the two instruction streams at the same entry size. A larger pool alone
    # does not move the first USETMAXREG to a different role.
    base_ceilings, base_followed, base_cfg_state = (
        walk if base_texts is texts else _row_ceilings_and_cfg(base_texts, declared_now, absolute))
    followed = edit_followed and base_followed
    sites = {i: words[i] & keep for i in rows}
    original = {i: base_words[i] & keep for i in _setmaxreg_rows(base_texts)}
    _check_allocation_rows(kernel, first, sites, original, followed=followed)
    sizes = []
    for i in rows:
        size = _setmaxreg_size(texts[i])
        if size is None:
            raise ValueError(
                "register budget: %s: %s sets a register size this check cannot read "
                "(not an immediate); refused" % (kernel, _row(texts[i], i)))
        sizes.append(size)
    floor = min([declared_now] + sizes)
    bar = usable_top(floor)
    new = new_rows_of(words, base_words) if changed_count else set()
    use = _scan(texts, new)
    if changed_count:
        _check_new_allocations(kernel, texts, new, use, floor, ceilings, edit_followed)
        floor = None  # judge() must still check the whole kernel against the new declaration.
    was = use if base_texts is texts else _scan(base_texts, set())
    if followed:
        # A row past ``bar`` the edit copies, or moves where its warp may hold other sizes, runs on the
        # smallest of them: a guard or a retry loop that kept the input row safe need not hold there.
        # A row above ``usable_top(min(last))`` is refused even when ``last`` matches the input's sizes
        # if the edit changed a decision that a too-small warp meets on its way there (a guarded branch
        # retargeted into it, a guarded EXIT dropped: ``_low_reg_branches``).
        # A USETMAXREG row runs where its warp may hold the sizes one of its input rows ran under.
        ran = defaultdict(set)
        for j, word in original.items():
            ran[word].add(base_ceilings[j][2])
        old, old_need = _high_uses(base_words, was, base_ceilings, bar, keep)
        now, now_need = _high_uses(words, use, ceilings, bar, keep)
        # Compare paths to shared instructions. A deleted use cannot affect
        # those paths just by being absent. The counts below and the new
        # row check cover added uses.
        shared = set(now_need.values()) & set(old_need.values())
        branch_changed = decisions_read = False
        if shared:
            # The numbers name exact counts within this pair of kernels.
            counts = _MarkCounts()
            decisions = _low_reg_branches(
                texts, words, keep, cfg_state,
                {i for i, word in now_need.items() if word in shared}, counts)
            base_decisions = _low_reg_branches(
                base_texts, base_words, keep, base_cfg_state,
                {j for j, word in old_need.items() if word in shared}, counts)
            decisions_read = decisions is not None and base_decisions is not None
            branch_changed = not decisions_read or decisions != base_decisions
        known = {w & keep for w in base_words}
        for i, w in enumerate(words):
            last = ceilings[i][2]
            if w & keep not in known:
                continue  # New instructions are checked against their own row limits.
            if i in sites:
                _check_allocation_role(kernel, texts, i, last, ran[sites[i]])
                continue
            key = (w & keep, last)
            if not last or use.per_row[i] <= bar or (now[key] <= old[key] and not (branch_changed and i in now_need)) \
                    or use.per_row[i] <= usable_top(min(last)):
                continue  # (a row no warp reaches passes)
            raise ValueError(
                "register budget: %s: %s names R%d, and the edit copies or moves it where its warp "
                "may hold only %d registers (a guard or a retry loop that kept the input's row safe "
                "need not hold there): it moved or copied it across a USETMAXREG row or into a "
                "TRY_ALLOC's retry loop, sent a new branch into it, changed a branch, exit, mask, "
                "guard computation or barrier order that kept its smaller warps off it, or left the "
                "TRY_ALLOC before it without ptxas's retry loop; refused. The fix: keep the input's rows that name R%d "
                "and up where they were%s"
                % (kernel, _row(texts[i], i), use.per_row[i], min(last), bar + 1,
                   # said only where the unread list alone refuses this row, not main's own count
                   " (the scheduler's classifier could not be read for this check, so it could not "
                   "tell whether a branch or an exit before this row changed)"
                   if branch_changed and not decisions_read and now[key] <= old[key] else ""))
        return floor

    def placed(ts, ws, scan, only=None):
        marks, n, out = set(_setmaxreg_rows(ts)), 0, Counter()
        for i, w in enumerate(ws):
            if i in marks:
                n += 1
            elif scan.per_row[i] > bar and (only is None or w & keep in only):
                out[(w & keep, n)] += 1
        return out

    moved = placed(texts, words, use, only={w & keep for w in base_words}) - placed(base_texts, base_words, was)
    if moved:
        (w, n), _c = next(iter(moved.items()))
        i = next(j for j, x in enumerate(words) if x & keep == w)
        raise ValueError(
            "register budget: %s: a row like %s names a register past R%d, and the edit moved "
            "or copied it across a USETMAXREG row (or duplicated it), so it may run under "
            "another warp allocation; refused. The fix: keep the input's rows that name R%d and "
            "up where they were" % (kernel, _row(texts[i], i), bar, bar + 1))
    return floor


def function_tops(data: bytes, base: bytes, kernel: str, base_texts: list[str], rows: Iterable[int],
                  words: list[int], base_words: list[int]) -> list[tuple[int, int, int]]:
    """``[(first row, past the last, top)]`` for each function inside ``kernel`` (a whole-program
    link's ``$<kernel>$<symbol>``) that holds one of ``rows`` and sits where it sat in the input, when
    the edit changed no instruction outside it and every USETMAXREG row lies outside every function:
    ``top`` is the highest R its input rows name (as written, a row without a rule not widened). ptxas
    compiles a called function for the smallest allocation among the warps whose paths reach its calls
    (megakernel split/README.md "Registers", measured), so every warp that runs it holds R``top``.
    With the callers' rows unchanged no other warp reaches it, and with no USETMAXREG inside a function
    no call inside it changes the allocation."""
    from rsi_core import ctrl as _ctrl
    from kerneltools.sassedit import linked
    if len(words) != len(base_words):
        return []
    try:
        def placed(blob):
            return {(f.symbol, f.offset, f.size) for f in linked.functions(blob)
                    if f.section == kernel and f.layout == linked.WHOLE_PROGRAM and f.size > 0}
        mine, theirs = placed(data), placed(base)
    except ValueError:
        return []
    marks = set(_setmaxreg_rows(base_texts))
    spans = [(off // 16, (off + size) // 16) for _sym, off, size in theirs]
    if any(lo <= m < hi for lo, hi in spans for m in marks):
        return []
    keep = ~_ctrl.CTRL_MASK
    changed = [i for i, (a, b) in enumerate(zip(words, base_words)) if (a ^ b) & keep]
    want, out = set(rows), []
    for _sym, off, size in sorted(mine & theirs, key=lambda f: f[1]):
        lo, hi = off // 16, (off + size) // 16
        if hi > len(base_texts) or not any(lo <= r < hi for r in want):
            continue
        if any(not lo <= i < hi for i in changed):
            continue
        out.append((lo, hi, _scan(base_texts[lo:hi], set(range(hi - lo))).r_new[0]))
    return out


def _judge_main(kernel: str, texts: list[str], declared: Optional[int], *,
                base_texts: Iterable[str] = (), entry: bool = True,
                new_rows: Optional[set[int]] = None,
                managed_floor: Optional[int] = None,
                sm: Optional[int] = None,
                function_tops: Sequence[tuple[int, int, int]] = (), walk=None) -> Optional[dict]:
    """None when the rows fit ``declared``; ``{"kernel", "before", "after", "register", "row", "text",
    "occupancy"}`` when the count must rise, its occupancy on SM ``sm`` (the cubin header's number);
    ValueError naming the row, register and fix when it cannot. With
    ``managed_floor`` (CUTLASS fmha bwd declares 128 and names R147 after TRY_ALLOC 0x98) only
    new rows are judged, each against what its warp may hold where it runs (``_row_ceilings``), and the
    count never rises: it is the CTA pool's base. ``function_tops`` (``function_tops()``): where the
    control flow cannot be followed, a new row inside such a function may also name up to the
    function's own top."""
    if new_rows is None:
        base = set(base_texts)
        new_rows = {i for i, t in enumerate(texts) if t not in base}
    for i in sorted(new_rows):
        if not isinstance(texts[i], str) or not texts[i].strip() or texts[i].startswith("<no-variant>"):
            raise ValueError(
                "register budget: %s: row %d does not decode, so the registers it "
                "names are unknown; refused" % (kernel, i))
    use = _scan(texts, new_rows)
    ur_idx, ur_row, ur_text = use.ur
    if ur_idx >= UR_FILE:
        raise ValueError(
            "register budget: %s: %s names UR%d, and only UR0..UR%d exist on silicon "
            "(UR%d and up fault with CUDA_ERROR_ILLEGAL_INSTRUCTION; uniform registers "
            "never grow). The fix: use a uniform register below UR%d"
            % (kernel, _row(ur_text, ur_row), ur_idx, UR_FILE - 1, UR_FILE, UR_FILE))
    r_idx, r_row, r_text = use.r
    if declared is None or declared < 1:
        if r_idx < 0:
            return None
        raise ValueError(
            "register budget: %s: its declared register count cannot be read "
            "(no EIATTR_REGCOUNT), so whether %s fits the kernel's allocation is "
            "unknown; refused" % (kernel, _row(r_text, r_row)))
    if managed_floor is not None:
        r_idx, r_row, r_text = use.r_new
    top, why = r_idx, None
    for row, text, r_named, ur_named in use.ruleless:
        root = next((t for t in text.split() if not t.startswith("@")), "").split(".")[0]
        if r_named >= 0 and "MMA" in root:
            raise ValueError(
                "register budget: %s: %s has no R/W rule, and an MMA-family row's "
                "register spans are wider than any bound this check can assume; "
                "refused" % (kernel, _row(text, row)))
        if r_named >= 0 and r_named + _RULELESS_R_SPAN - 1 > top:
            top = r_named + _RULELESS_R_SPAN - 1
            why = ("%s has no R/W rule, so R%d is taken to reach R%d (up to %d "
                   "registers)" % (_row(text, row), r_named, top, _RULELESS_R_SPAN))
            r_row, r_text = row, text
        if ur_named >= 0 and ur_named + _RULELESS_UR_SPAN - 1 >= UR_FILE:
            raise ValueError(
                "register budget: %s: %s has no R/W rule, so its operand width is "
                "unknown, and UR%d with up to %d uniform registers may pass UR%d; "
                "refused. The fix: use a uniform register at or below UR%d"
                % (kernel, _row(text, row), ur_named, _RULELESS_UR_SPAN, UR_FILE - 1,
                   UR_FILE - _RULELESS_UR_SPAN))
    if managed_floor is not None:
        ceilings, followed = walk[:2] if walk is not None else _row_ceilings(texts, declared)
        _check_new_allocations(kernel, texts, new_rows, use, managed_floor, ceilings, followed, function_tops)
        return None
    after = max(declared, need_for(top)) if top >= 0 else declared
    if after > 255:
        raise ValueError(
            "register budget: %s: %s names R%d%s; it needs a declared count of %d, and "
            "the most a kernel can declare is 255 (usable R0..R%d). The fix: use a "
            "register at or below R%d"
            % (kernel, _row(r_text, r_row), top, " (%s)" % why if why else "", after,
               usable_top(255), usable_top(255)))
    if after == declared:
        return None
    if not entry:
        raise ValueError(
            "register budget: %s: %s names R%d, past the R%d its declared %d registers "
            "allow, and %s is not a kernel entry: a device function runs on its "
            "callers' allocation, which this edit cannot raise. The fix: use a "
            "register at or below R%d"
            % (kernel, _row(r_text, r_row), top, usable_top(declared), declared,
               kernel, usable_top(declared)))
    return {"kernel": kernel, "before": declared, "after": after,
            "register": "R%d" % top, "row": r_row, "text": (r_text or "").strip(),
            **({"assumed": why} if why else {}),
            "occupancy": {"before": occupancy(declared, sm), "after": occupancy(after, sm)}}


def _words(blob: bytes) -> list[int]:
    return [int.from_bytes(blob[i:i + 16], "little") for i in range(0, len(blob) - 15, 16)]


def _decode(words: list[int], sm: Optional[int]) -> list[str]:
    from kerneltools.sassedit import session as _session
    from kerneltools.sassedit import text as _text
    try:
        with _session.material(sm):
            return _text._decode_words(words)
    except Exception as exc:  # no decode, no budget: refuse
        raise ValueError("register budget: the kernel's rows cannot be decoded "
                         "(%s: %s), so the registers they name are unknown; refused"
                         % (type(exc).__name__, exc)) from None


def _sm(data: bytes) -> Optional[int]:
    if len(data) >= 0x34 and data[:4] == b"\x7fELF" and data[0x31]:
        return data[0x31]
    return None


def _entry_kernels(data: bytes, kernels: list[str]) -> set[str]:
    """Read STO_CUDA_ENTRY once for the selected kernels. An unknown symbol grants no growth."""
    from rsi_core.elf_sections import sections as elf_sections
    from kerneltools.sassedit.reschedule import _kernel_symbols
    try:
        sections = elf_sections(data)
        indices = _kernel_symbols(data, sections, ".symtab", kernels)
        if not indices:
            return set()
        symtab = next(s for s in sections if s.name == ".symtab")
        return {k for k, idx in indices.items()
                if data[symtab.offset + idx * symtab.entsize + 5] & _STO_CUDA_ENTRY}
    except (ValueError, IndexError, StopIteration, struct.error):
        # An ambiguous symbol affects only the kernel it names.
        if len(kernels) == 1:
            return set()
        return {k for k in kernels if is_entry(data, k)}


def is_entry(data: bytes, kernel: str) -> bool:
    return kernel in _entry_kernels(data, [kernel])


def declared(data: bytes, kernel: str) -> Optional[int]:
    from kerneltools.sassedit.verdict import declared_regcount
    if data is None:
        return None
    n = declared_regcount(data, kernel)
    return n if n and n > 0 else None


def _kernel_edits(data, base, kernels=None):
    """Pair text and declarations from the two cubins in output order.

    A caller with an explicit list wants even unchanged kernels checked.
    Otherwise a header-only edit matters as much as a changed instruction.
    """
    from kerneltools.sassedit.verdict import declared_regcounts, text_sections
    secs = text_sections(data)
    if secs is None:
        if kernels is None:
            raise ValueError("register budget: the output is not a readable cubin")
        return
    if kernels is None and data == base:
        return
    names = ([s[6:] for s in secs] if kernels is None else [k for k in kernels if ".text." + k in secs])
    if not names:
        return
    old = (text_sections(base) if base is not None else None) or {}
    now = declared_regcounts(data, names)
    before = declared_regcounts(base, (k for k in names if ".text." + k in old)) if old else {}
    for k in names:
        words, original = secs[".text." + k], old.get(".text." + k)
        count, previous = now[k] or None, before.get(k) or None
        if kernels is not None or words != original or count != previous:
            yield k, words, original, count, previous if original else None


def changed_kernels(data: bytes, base: Optional[bytes]) -> list[str]:
    """Kernels whose words or declared count differ from the input."""
    return [k for k, *_ in _kernel_edits(data, base)]


def check_cubin(data: bytes, base: Optional[bytes], *,
                kernels: Optional[Iterable[str]] = None,
                grow: bool = True) -> tuple[bytes, list[dict]]:
    """Judge each changed kernel, raise the counts that need it -> ``(bytes, raised)``. ValueError on a
    refusal, and with ``grow`` False also for a needed raise."""
    from kerneltools.sassedit.reschedule import set_regcount_bytes
    edits = list(_kernel_edits(data, base, kernels))
    if not edits:
        return data, []
    sm = _sm(data) or (_sm(base) if base else None)
    entries = _entry_kernels(data, [edit[0] for edit in edits])
    raised = []
    for k, words, base_words, count, original_count in edits:
        w = _words(words)
        texts = _decode(w, sm)
        bw = _words(base_words) if base_words else None
        # the input is decoded only for a USETMAXREG kernel; there a re-aimed return address is the
        # input's row
        bt = _decode(bw, sm) if bw and _setmaxreg_rows(texts) else None
        raw, raw_base = w, bw   # (function_tops reads the words as written: a re-aimed address is a change)
        if bt is not None:
            w, bw = unaimed(w, texts, bw, bt)
        new_rows = new_rows_of(w, bw)
        # A linked function inherits its input's allocation only when the pool stays the same.
        tops = (function_tops(data, base, k, bt, new_rows, raw, raw_base)
                if bt is not None and new_rows and count == original_count else ())
        floor = managed_floor(k, texts, w, bt, bw, count, original_count, function_tops=tops)
        got = judge(k, texts, count, entry=k in entries, new_rows=new_rows,
                    managed_floor=floor, sm=sm, function_tops=tops)
        if not got:
            continue
        # Never undo an explicit reduction or grow an image inside a container.
        before = got["before"]
        reduced = original_count is not None and before < original_count
        if reduced or not grow:
            top = usable_top(before)
            change = f", fewer than the input's {original_count}" if reduced else ""
            alternative = (f", or use registers at or below R{top}" if top >= 0 else
                           f". A count of {before} leaves no usable register because the top {_reserved()} are reserved")
            exc = ValueError(
                f"register budget: {k} declares {before} register{'s' if before != 1 else ''}{change}. "
                f"The instruction at {_row(got['text'], got['row'])} names {got['register']}. "
                f"The count must rise to {got['after']}{alternative}")
            if reduced and words == base_words:
                exc.count_trial = (k, before)  # type: ignore[attr-defined]
            raise exc
        raised.append(got)
    for r in raised:
        data = set_regcount_bytes(data, r["after"], kernel=r["kernel"])
    return data, raised


def describe(raised: list[dict]) -> list[str]:
    """One line per raise, for a reply or the CLI narration."""
    out = []
    for r in raised:
        out.append(
            "register count raised: %s %d -> %d registers: %s names %s%s, and a kernel "
            "that declares N registers may use only R0..R(N-3); %s. To keep %d, use "
            "registers at or below R%d"
            % (r["kernel"], r["before"], r["after"], _row(r["text"], r["row"]),
               r["register"], " (%s)" % r["assumed"] if r.get("assumed") else "",
               occupancy_note(r["occupancy"]["before"], r["occupancy"]["after"]), r["before"],
               usable_top(r["before"])))
    return out
