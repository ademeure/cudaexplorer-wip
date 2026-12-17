"""Control- and data-flow facts over the base function: exits, reuse windows, divergence, descriptors."""
from __future__ import annotations

from types import SimpleNamespace
import bisect
import re
from typing import Dict, List, Optional

from rsi_core.sass_text import any_branch

from .. import emit as emit_mod
from .. import epilogue as epi_mod
from .. import preflight as preflight_mod
from .. import plan as plan_mod
from .. import points as points_mod
from .. import regplan as regplan_mod
from ..facts import _HEX_TGT_RE, _call_target
from ..model import row_ref, reuse_windows, schema_ports, KtimeError
# D19's callee rows moved to regsite/spill.py, which SASS trace's dead profile shares; the old name
# stays bound here for shardplan.
from ...regsite.spill import callee_rows as _callee_rows  # noqa: F401


def _loop_spans(facts) -> list:
    """Every textual loop span ``(target, branch)``: the scheduler's loop-carry check reads
    those rows linearly, so an inserted write inside one is a carried value."""
    cfg = facts.cfg
    spans = []
    for b, (lo, end) in enumerate(cfg.blocks):
        hi = end - 1
        for s, _k in cfg.succ[b]:
            t = cfg.blocks[s][0]
            if t <= lo:
                spans.append((t, hi))
    return spans


def _span_rows(spans, row: int) -> set:
    rows: set = set()
    for t, hi in spans:
        if t <= row <= hi:
            rows.update(range(t, hi + 1))
    return rows


def _exit_regions(facts, exit_rows) -> Dict[int, set]:
    """Rows whose registers the site rows at each EXIT must not touch: its block and every loop
    span covering it. Only a warp-uniform EXIT's site needs it: a counting site's own UR and UP
    are units no row touches (exitkit), so its copies need none."""
    cfg = facts.cfg
    spans = _loop_spans(facts)
    out = {}
    for x in exit_rows:
        lo, end = cfg.blocks[cfg.block_of[x]]
        out[x] = set(range(lo, end)) | _span_rows(spans, x)
    return out


def _exit_block_anchor(facts, host: int, force: bool = False) -> int:
    """A non-fallthrough row after which the shared block can live. ``force``: some EXIT is
    not warp-uniform, so nothing may fall into the block."""
    if not force and not _guard_of(facts.texts[host]):
        return host
    # A guarded EXIT can end a loop. Put the block after an unconditional BRA so
    # remaining warps cannot fall into it. Never in front of a callee row: KernelBox's re-bake
    # proof reads an inserted row as running into the next, which may hold a live return
    # address (a float divide's slow path after the last EXIT).
    callee = _callee_rows(facts)
    for row in range(host + 1, len(facts.texts) - 1):
        if re.fullmatch(r"BRA(?:\.U)? 0x[0-9a-fA-F]+", facts.texts[row]) and row + 1 not in callee:
            return row
    if force:
        why = (f"an EXIT of the function is not warp-uniform (lanes of a warp may leave there "
               f"while others go on), so the block that stores the clocks may not sit where a "
               f"lane can run into it; it needs an unconditional direct branch (BRA) after the "
               f"last unguarded EXIT ({facts.texts[host].strip()!r}), with a row after that "
               f"branch, and there is none")
    else:
        why = (f"the last EXIT ({facts.texts[host].strip()!r}) is guarded, so lanes that stay "
               f"can continue past it. The block that stores the clocks needs an unconditional "
               f"direct branch (BRA) after that EXIT to keep those lanes out. No such branch "
               f"has a row after the branch that is outside a called function")
    raise KtimeError("ktime_exit_block", f"{why}. Fix: " + (
        "report the kernel; a build whose EXITs every lane of a warp takes "
        "together times without this branch" if force else _UNGUARDED_EXIT_FIX))


# ptxas ends most kernels with an unguarded EXIT, so a rebuild is the step.
_UNGUARDED_EXIT_FIX = ("time a build whose SASS has an unguarded EXIT (ptxas ends most kernels "
                       "with one); if no rebuild of yours gives one, report the kernel")


def _host_exit(facts, exit_rows, function: str) -> int:
    """The final unguarded EXIT, or the last guarded EXIT with a safe anchor. Never a KILL
   : the block's own end is an EXIT."""
    exits = [x for x in exit_rows if re.match(r"(@!?U?P\w+\s+)?EXIT\b", facts.texts[x].strip())]
    host = next((x for x in reversed(exits) if not _guard_of(facts.texts[x])), None)
    if host is None and exits and re.fullmatch(r"@!?P[0-6] EXIT", facts.texts[exits[-1]]):
        # A guarded host makes the block terminal. Every EXIT then has its own
        # site, and only a vote or count that finishes the warp branches there.
        host = exits[-1]
        _exit_block_anchor(facts, host)
    if host is None:
        raise KtimeError("ktime_exit_block",
                         f"function {function!r} has no unguarded EXIT (exits: "
                         f"{[facts.texts[x] for x in exit_rows][:4]}): ktime stores each warp's "
                         f"clocks in one block in front of an EXIT every leaving warp reaches, "
                         f"and a guarded EXIT is not one. Fix: {_UNGUARDED_EXIT_FIX}")
    return host


_DESC_LOAD = re.compile(r"(?:LDCU|ULDC)\.64 UR(\d+), c\[0x0\]\[(0x[0-9a-f]+)\]")
# A memory op's ``desc[URn]``, not UTCHMMA/HGMMA's ``gdesc``/``idesc`` matrix descriptors.
_DESC_USE = re.compile(r"(?<![\w.])desc\[UR(\d+)\]")
_UR_COPY = re.compile(r"UMOV UR(\d+), UR(\d+)\s*$")
# A descriptor held in an R pair and moved to the uniform side (ptxas does this when the pair
# lives across a divergent loop, e.g. llm.c reduce_add_sum_kernel).
_DESC_LOAD_R = re.compile(r"^LDC\.64 R(\d+), c\[0x0\]\[(0x[0-9a-f]+)\]")
_R2UR_COPY = re.compile(r"^R2UR UR(\d+), R(\d+)(?:\.reuse)?\s*;?\s*$")
_R_DEST = re.compile(r"^(?:@!?U?P\w+\s+)?[A-Z][A-Z0-9_.]*\s+R(\d+)\b")
# The c[0x0] slot ptxas loads the default memory descriptor from, for a kernel whose own loads
# give no one answer: it has no desc[] use, two slots reach its uses, or a use reads a pair no
# load reaches. Every reader (the exit block, direct capture, hang capture, the ring's drain)
# loads the slot into a pair of its own, for stores to ktime's buffer of ordinary device
# memory. sm_100a: every kernel seen, and a probe on a B200. sm_103a: the same
# slot, by Inline SASS's measured table (``inline_sass.bind_raw._DEFAULT_DESC_SLOT``, which
# test_ktime_desc_stores holds these entries to); no B300 run has checked it. Without it such
# a kernel refused there in every capture mode, because the stores ktime adds all name the
# descriptor (``exitkit.DESC_STORE_ARCHES``, ``direct_rows.DESC_ARCHES``, hang's kit). sm_120a
#: the same slot by the same table. There a hang capture refused such a kernel, and a
# ``store_width "256"`` request for it quietly built 128-bit stores; nothing else read the
# offset, so no other build changes. sm_90a has no entry yet (that table holds ``ULDC.64`` and
# 0x208 for it), so a hang capture still refuses such a kernel there.
_DESC_BANK_DEFAULT = {"sm_100a": 0x358, "sm_103a": 0x358, "sm_120a": 0x358}
# The same on the hidden-descriptor arches (sm_80/86/87/89): ptxas's
# ``ULDC.64 URn, c[0x0][0x118]``, the pair every nvcc global memory op there reads (corpus
# scans with nvcc 13.4 -arch=sm_80 and sm_89 for LDG, STG, ATOMG and RED).
_HIDDEN_DESC_BANK = 0x118


def _desc_bank_default(arch: str, words: bool = True):
    """The offset of a kernel that loads no descriptor the flow can read. On a hidden-descriptor
    arch only the instruction words name the kernel's uses, so without them (``words`` False)
    the answer is None, never the default."""
    got = _DESC_BANK_DEFAULT.get(arch)
    if got is None and words and regplan_mod.hidden_desc_arch(arch):
        return _HIDDEN_DESC_BANK
    return got


def kernel_desc_bank(facts, arch: str) -> Optional[int]:
    """THE KERNEL'S DESCRIPTOR OFFSET, the one answer ktime's builds and SASS Trace's
    read: ``_desc_bank`` with the write sets, the CFG of record and the instruction words (on
    sm_80/sm_89 a global op's word names the pair its text does not print)."""
    return _desc_bank(facts.texts, arch, getattr(facts, "metas", None),
                      getattr(facts, "cfg", None), ics=getattr(facts, "ics", None))


def _desc_use_bases(texts, arch: str, ics=None) -> list:
    """Per row, the base UR of the descriptor pair it reads: its text's ``desc[URk]``, else,
    with the words on a hidden-descriptor arch, the pair its word reads unprinted
    (regflow ``program.hidden_desc_urs``); None for a row that reads none."""
    out = []
    for text in texts:
        m = _DESC_USE.search(text)
        out.append(int(m.group(1)) if m else None)
    if ics is not None:
        for i, k in enumerate(regplan_mod.hidden_desc_bases(texts, ics, arch)):
            if out[i] is None and k is not None:
                out[i] = k
    return out


def _desc_bank(texts, arch: str, metas=None, cfg=None, ics=None):
    """The c[0x0] offset of the memory descriptor the kernel's ``desc[URk]`` uses load, or the
    arch default, or None (the block then takes 128-bit stores).

    With ``cfg`` and ``metas`` it follows reaching definitions through UMOV and R2UR copies
    (``_desc_bank_flow``): two paths loading two descriptors into one UR must not resolve to
    the textually last. With ``ics`` (the rows' words) a hidden-descriptor arch's global op
    counts as a ``desc[]`` use of the pair its word reads."""
    uses = _desc_use_bases(texts, arch, ics)
    words = ics is not None
    if cfg is not None and metas is not None:
        got = _desc_bank_flow(texts, metas, cfg, uses)
        return got if got is not None else _desc_bank_default(arch, words)
    # One pass in text order; any disagreement is ambiguous without reaching definitions.
    loads: dict = {}
    rloads: dict = {}
    offsets: set = set()
    for i, text in enumerate(texts):
        t = text.strip()
        m = _DESC_LOAD.search(text)
        if m:
            loads[int(m.group(1))] = {int(m.group(2), 16)}
            continue
        m = _UR_COPY.search(text)
        if m and int(m.group(2)) in loads:
            loads[int(m.group(1))] = set(loads[int(m.group(2))])
            continue
        m = _DESC_LOAD_R.match(t)
        if m:
            rloads[int(m.group(1))] = {int(m.group(2), 16)}
            continue
        m = _R2UR_COPY.match(t)
        if m and int(m.group(2)) in rloads:
            loads[int(m.group(1))] = set(rloads[int(m.group(2))])
            continue
        if rloads:
            if metas is not None:
                written = set(metas[i][1])
                gone = [r for r in rloads if f"R{r}" in written or f"R{r + 1}" in written]
            else:
                # Without write sets, a write of up to four registers from Rd overlaps Rn.
                w = _R_DEST.match(t)
                d = int(w.group(1)) if w else None
                gone = [r for r in rloads if d is not None and d - 1 <= r <= d + 3]
            for r in gone:
                rloads.pop(r, None)
        if uses[i] is not None:
            offsets |= loads.get(uses[i], set())
    if len(offsets) == 1:
        return next(iter(offsets))
    return _desc_bank_default(arch, words)


_GUARDED = re.compile(r"^\s*@(?!PT\b|UPT\b)")
_GUARD_TOKEN = re.compile(r"^\s*@(!?)(U?P[0-6])\s")
_GUARD_PREFIX = re.compile(r"^@!?U?P[0-6T]\s+")
# The most (row, register) queries the descriptor flow follows before giving up.
_DESC_FLOW_NODES = 20000


def _desc_bank_flow(texts, metas, cfg, uses=None) -> Optional[int]:
    """``_desc_bank`` over reaching definitions (``uses``: ``_desc_use_bases``, the words'
    hidden pairs included); None when a use resolves to no load, two offsets, or a value
    defined another way."""
    blocks, block_of = cfg.blocks, cfg.block_of
    nb = len(blocks)
    ends: Dict[str, list] = {}
    # Every register's writing rows, ascending, so each query is a bisect.
    writers: Dict[str, list] = {}
    for i, meta in enumerate(metas):
        for name in meta[1]:
            writers.setdefault(name, []).append(i)

    def written(name: str, after: int, before: int) -> bool:
        rows = writers.get(name, ())
        k = bisect.bisect_right(rows, after)
        return k < len(rows) and rows[k] < before

    def block_ends(name: str) -> list:
        """Per block: the definitions of ``name`` reaching its end (-1: the entry value)."""
        got = ends.get(name)
        if got is not None:
            return got
        gen, kill = [set() for _ in range(nb)], [False] * nb
        for i in reversed(writers.get(name, ())):
            b = block_of[i]
            if kill[b]:
                continue  # hidden by a later plain def
            gen[b].add(i)
            if not _GUARDED.match(texts[i]):
                kill[b] = True
        out = [frozenset(g) for g in gen]
        entry = block_of[0]
        changed = True
        while changed:
            changed = False
            for b in range(nb):
                if kill[b]:
                    continue
                acc = set(gen[b])
                if b == entry:
                    acc.add(-1)
                for p in cfg.pred.get(b, ()):
                    acc |= out[p if isinstance(p, int) else p[0]]
                if acc != out[b]:
                    out[b] = frozenset(acc)
                    changed = True
        ends[name] = out
        return out

    def defs_at(row: int, name: str) -> set:
        b = block_of[row]
        lo = blocks[b][0]
        out = set()
        # A def under the use's own guard, with that predicate unwritten since, is the value
        # the use reads (llm.c layernorm_forward_kernel6).
        g = _GUARD_TOKEN.match(texts[row])
        rows = writers.get(name, ())
        j = bisect.bisect_left(rows, row) - 1
        while j >= 0 and rows[j] >= lo:
            i = rows[j]
            out.add(i)
            if not _GUARDED.match(texts[i]):
                return out
            gi = _GUARD_TOKEN.match(texts[i])
            if (g and gi and gi.group(0) == g.group(0) and not written(g.group(2), i, row)):
                return out
            j -= 1
        if b == block_of[0] and lo == 0:
            out.add(-1)
        for p in cfg.pred.get(b, ()):
            out |= block_ends(name)[p if isinstance(p, int) else p[0]]
        return out

    # A least fixpoint over query nodes (row, name): a node's value is the union of a load's
    # offset, a copy's source node, or "?". Built once per node and solved by a worklist, so
    # copy cycles add nothing and no chain is walked twice (a recursive walk grew
    # exponentially with guarded copy chains).
    base: Dict[tuple, set] = {}
    deps: Dict[tuple, list] = {}
    todo: list = []

    def node(row: int, name: str) -> tuple:
        key = (row, name)
        if key not in base:
            base[key], deps[key] = set(), []
            todo.append(key)
        return key

    def expand(key: tuple) -> None:
        row, name = key
        for d in defs_at(row, name):
            t = _GUARD_PREFIX.sub("", texts[d].strip()) if d >= 0 else ""
            m = _DESC_LOAD.search(t) if d >= 0 else None
            if m and name in (f"UR{m.group(1)}", f"UR{int(m.group(1)) + 1}"):
                base[key].add(int(m.group(2), 16))
                continue
            m = _DESC_LOAD_R.match(t) if d >= 0 else None
            if m and name in (f"R{m.group(1)}", f"R{int(m.group(1)) + 1}"):
                base[key].add(int(m.group(2), 16))
                continue
            m = _UR_COPY.search(t) if d >= 0 else None
            if m and name == f"UR{m.group(1)}":
                deps[key].append(node(d, f"UR{m.group(2)}"))
                continue
            m = _R2UR_COPY.match(t) if d >= 0 else None
            if m and name == f"UR{m.group(1)}":
                deps[key].append(node(d, f"R{m.group(2)}"))
                continue
            base[key].add("?")

    bases = uses if uses is not None else _desc_use_bases(texts, None)
    uses = []
    for i, k in enumerate(bases):
        if k is not None:
            uses.append((node(i, f"UR{k}"), node(i, f"UR{k + 1}")))
    if not uses:
        return None
    while todo:
        if len(base) > _DESC_FLOW_NODES:
            return None  # too many copies to follow
        expand(todo.pop())
    # Revisit a node only when a source's value grew: linear in the nodes (sweeping until no
    # change took 6.9 s at 3,200 copies).
    val = {k: set(v) for k, v in base.items()}
    users: Dict[tuple, list] = {}
    for k, ds in deps.items():
        for d in ds:
            users.setdefault(d, []).append(k)
    work = [k for k, v in val.items() if v]
    while work:
        d = work.pop()
        vd = val[d]
        for k in users.get(d, ()):
            if not vd <= val[k]:
                val[k] |= vd
                work.append(k)
    offsets: set = set()
    for halves in uses:
        for h in halves:
            offsets |= val[h] if val[h] else {"?"}
        if "?" in offsets or len(offsets) > 1:
            return None
    return next(iter(offsets)) if len(offsets) == 1 else None


def named_ports(facts, warnings: Optional[List[str]] = None):
    """THE PORT RULE's first tier: the (port, register) keys the schema names per row, cached
    on the facts. None when the schema is unreachable (windows then end on learned rows only)."""
    cached = getattr(facts, "reuse_ports", None)
    if cached is None:
        cached = schema_ports(getattr(facts, "arch", None),
                              list(getattr(facts, "ics", None) or ()))
        try:
            facts.reuse_ports = cached
        except AttributeError:  # a test's bare facts record
            pass
    named, why = cached
    if why and warnings is not None:
        msg = f"reuse ports: {why}; windows end on learned rows only"
        if msg not in warnings:
            warnings.append(msg)
    return named


def _cfg_with_call_skips(facts):
    """The call-aware CFG plus each predicated CALL's not-taken skip edge, which the call CFG
    lacks (a reuse window once lost that path). One place for uniformity and reuse."""
    cfg = getattr(facts, "cfg_calls", None) or getattr(facts, "cfg", None)
    if cfg is None or not hasattr(cfg, "blocks"):
        return None
    texts = facts.texts
    succ = {b: list(es) for b, es in cfg.succ.items()}
    pred = {b: list(es) for b, es in cfg.pred.items()}
    for b, (_lo, end) in enumerate(cfg.blocks):
        t = texts[end - 1].strip()
        if (t.startswith("@") and emit_mod._root(t).startswith("CALL") and end < len(texts)):
            nxt = cfg.block_of[end]
            if nxt not in {x for x, _k in succ.get(b, ())}:
                succ.setdefault(b, []).append((nxt, "skip"))
                pred.setdefault(nxt, []).append((b, "skip"))
    return SimpleNamespace(blocks=cfg.blocks, succ=succ, pred=pred, block_of=cfg.block_of)


def landing_from(facts) -> Optional[Dict[int, frozenset]]:
    """``{row: block-end rows whose branch edge lands there}``; None without a CFG."""
    cfg = _cfg_with_call_skips(facts)
    if cfg is None:
        return None
    out: Dict[int, set] = {}
    for b, (_s, e) in enumerate(cfg.blocks):
        for t, kind in cfg.succ.get(b, ()):
            # Falls to the next row (plan._FALL_KINDS) and skip edges are no landing.
            if (kind in plan_mod._FALL_KINDS or kind == "skip") and t == b + 1:
                continue
            out.setdefault(cfg.blocks[t][0], set()).add(e - 1)
    return {h: frozenset(v) for h, v in out.items()}


def reuse_successors(facts):
    """THE REUSE WINDOW's row successors from the call-aware CFG, cached; None without a CFG
    (the windows then fall back to the text scan)."""
    cached = getattr(facts, "reuse_succ", None)
    if cached is not None:
        return cached
    cfg = _cfg_with_call_skips(facts)
    if cfg is None:
        return None
    n = len(facts.texts)
    succ = [()] * n
    for b, (s, e) in enumerate(cfg.blocks):
        for r in range(s, e - 1):
            succ[r] = (r + 1,)
        succ[e - 1] = tuple(sorted({cfg.blocks[t][0] for t, _k in cfg.succ.get(b, ())}))
    succ = tuple(succ)
    try:
        facts.reuse_succ = succ
    except AttributeError:
        pass
    return succ


def _reuse_inside_rows(facts, branch_targets) -> List[bool]:
    """THE REUSE WINDOW with the emitter's stop set, so driver, planner and emitter refuse the
    same insertions. Cached on the facts for these branch targets: every trial of a plan asks
    (loop clocks, ring and immediate candidates), and the callers only read it."""
    cached = getattr(facts, "reuse_inside_kept", None)
    if cached is not None and cached[0] == branch_targets:
        return cached[1]
    n = len(facts.texts)
    inside = reuse_windows(facts.texts, [int(c[5]) if len(c) > 5 else True for c in facts.ctrl],
                           [emit_mod._root(facts.texts[i]) in emit_mod.CF_ROOTS
                            or i in branch_targets for i in range(n)], named=named_ports(facts),
                           succ=reuse_successors(facts))
    try:
        facts.reuse_inside_kept = (frozenset(branch_targets), inside)
    except AttributeError:  # a test's bare facts record
        pass
    return inside


def _user_wait_gains(facts, pf, origins, declared=None) -> Dict[int, int]:
    """``{base row: added wait bits}`` for the user rows, against the emitter's declared control
    where a row has one (the scheduler may put a wait-move's dropped bits back)."""
    base = [emit_mod.decode_his(h) for h in facts.his]
    patched = [emit_mod.decode_his(h) for h in pf.his]
    kept = [i for i, o in enumerate(origins) if o not in (None, "new")]
    if len(kept) != len(base):
        return {}
    out: Dict[int, int] = {}
    for b, k in enumerate(kept):
        want = (declared or {}).get(b, base[b])
        add = patched[k][4] & ~want[4]
        if add:
            out[b] = add
    return out


def syscall_rows(pf) -> frozenset:
    """Rows calling a system routine (an unguarded ``CALL.ABS.NOINC Rn``, plan._syscall_rows)."""
    return frozenset(i for i, (r, t) in enumerate(zip(pf.roots, pf.texts))
                     if r == "CALL" and _SYSCALL_CALL.match(t.strip()))


def call_edges(pf) -> Optional[Dict[int, list]]:
    """Extra CFG edges putting a CALL's callee into the dataflow (CALL -> callee, RET -> return
    rows); ``sass_sched.cfg`` treats a CALL as fall-through and a RET as exit, hiding the callee's
    arms. ``{}`` with no CALL; None when a target is unresolved. System calls keep their
    fall-through and count as arming everything (``arms_all``)."""
    roots = pf.roots
    sys_rows = syscall_rows(pf)
    calls = [i for i, r in enumerate(roots) if r == "CALL" and i not in sys_rows]
    if not calls:
        return {}
    addr_to_row = {a: i for i, a in enumerate(pf.addrs)}
    out: Dict[int, list] = {}
    ret_targets = []
    for i in calls:
        tgt = _call_target(pf.texts[i])
        row = addr_to_row.get(tgt) if tgt is not None else None
        if row is None:
            return None
        out.setdefault(pf.cfg.block_of[i], []).append((pf.cfg.block_of[row], "call"))
        if i + 1 < len(roots):
            ret_targets.append(pf.cfg.block_of[i + 1])
    for r in (i for i, x in enumerate(roots) if x == "RET"):
        out.setdefault(pf.cfg.block_of[r], []).extend((b, "ret") for b in ret_targets)
    return out


def barrier_idle_at(cfg, ctrl, row: int, bit: int, extra_succ: Optional[Dict[int, list]] = None,
                    arms_all: frozenset = frozenset()) -> bool:
    """Is scoreboard ``bit`` provably unarmed when ``row`` issues, on every path? Then a wait on
    it there drains nothing and moves no latency.

    Forward dataflow to a fixpoint: a row's wait mask clears the bit, its wr/rd fields set it.
    ``extra_succ`` adds ``call_edges``; ``arms_all`` rows may leave any scoreboard armed."""
    mask = 1 << bit
    nb = len(cfg.blocks)
    extra = extra_succ or {}

    def through(b: int, pending: bool) -> bool:
        lo, end = cfg.blocks[b]
        for r in range(lo, end):
            c = ctrl[r]
            if c[4] & mask:
                pending = False
            if c[2] == bit or c[3] == bit or r in arms_all:
                pending = True
        return pending

    pin = [False] * nb
    changed = True
    while changed:
        changed = False
        for b in range(nb):
            pout = through(b, pin[b])
            for s_, _kind in list(cfg.succ.get(b, ())) + list(extra.get(b, ())):
                if pout and not pin[s_]:
                    pin[s_] = True
                    changed = True
    b = cfg.block_of[row]
    pending = pin[b]
    lo, _end = cfg.blocks[b]
    for r in range(lo, row):
        c = ctrl[r]
        if c[4] & mask:
            pending = False
        if c[2] == bit or c[3] == bit or r in arms_all:
            pending = True
    return not pending


def idle_wait_allowance(facts, pf, origins, warnings: List[str], *,
                        why: str, declared=None) -> Dict[int, int]:
    """Wait bits a user row may gain, in any mode: ``{base row: bits}``.

    The scheduler of record sometimes orders user rows more conservatively around inserted
    rows (k_loop's ``LDCU.64 UR4`` gained a wait on barrier 2). Allowed only where
    ``barrier_idle_at`` proves the scoreboard unarmed on every path, callees included, so the
    wait drains nothing. ``why`` names what changed the scheduler's plan."""
    gains = _user_wait_gains(facts, pf, origins, declared)
    if not gains:
        return {}
    extra = call_edges(pf)
    if extra is None:
        warnings.append("gained wait bits lack a no-op proof: a CALL target could not be "
                        "resolved, so no no-op proof covers the callee")
        return {}
    kept = [i for i, o in enumerate(origins) if o not in (None, "new")]
    allow: Dict[int, int] = {}
    refused: List[str] = []
    arms = syscall_rows(pf)
    for brow, add in sorted(gains.items()):
        prow = kept[brow]
        ok = 0
        for bit in range(6):
            if add & (1 << bit) and barrier_idle_at(pf.cfg, pf.ctrl, prow, bit, extra, arms):
                ok |= 1 << bit
        if ok == add:
            allow[brow] = add
        elif add & ~ok:
            refused.append(f"{row_ref(brow)} (0x{add & ~ok:x})")
    if allow:
        warnings.append(f"{why}, and the scheduler-of-record added wait bits to "
                        + ", ".join(f"{row_ref(r)} (0x{b:x})" for r,
                                    b in sorted(allow.items())[:6])
                        + "; each of those scoreboards is provably unarmed when its row issues, "
                          "so the wait drains nothing (a no-op on silicon)")
    if refused:
        warnings.append("gained wait bits lack a no-op proof (an arm can be outstanding there, so "
                        "the wait may move latency): " + ", ".join(refused))
    return allow


def _guard_of(text: str) -> Optional[str]:
    t = text.strip()
    return t.split(None, 1)[0] if t.startswith("@") else None


# A transfer under a lane guard. The roots are prefixes, so BRXU, JMXU and any other variant
# count too: a lane-varying guard splits the warp whatever the target.
_LANE_BRANCH = re.compile(r"@(!?)P([0-6]) (?:BRA|BRX|JMX|JMP|CALL|RET)")
# A direct branch whose operand is a lane predicate (`BRA !P1, 0x...`) splits when that predicate varies.
_PRED_OP_BRANCH = re.compile(r"^(?:@!?U?P[0-6T]\s+)?(?:BRA|JMP)(?:\.\S+)?\s+(!?)P([0-6]),")
# An indirect branch and its target register: a BRX/JMX on a per-lane R splits the warp; a
# BRXU/JMXU on a UR takes one target per warp. An explicit predicate operand reads as a guard.
_INDIRECT_BRANCH = re.compile(r"^(?:@!?U?P[0-6T] )?(?:BRX|JMX)U?(?:\.\S+)?\s+"
                              r"(?:!?(U?P)([0-6T]),\s*)?(UR|R)(\d+)\b")
_INDIRECT_ROOT = re.compile(r"^(?:@!?U?P[0-6T] )?(?:BRX|JMX)")
# Indirect RET (e.g. `RET.REL.NODEC R20 0x0`, `RET.REL.NODEC P1, R20 0x0`, `RET.REL.NODEC UR4 0x0`).
_RET_REG_BRANCH = re.compile(r"^(?:@!?U?P[0-6T]\s+)?RET(?:\.\S+)?\s+(?:!?(U?P)([0-6T]),\s*)?(UR|R)(\d+)\b")
_BARE_RET = re.compile(r"^(?:@!?U?P[0-6T]\s+)?RET(?:\.\S+)?\s*;?\s*$")
# An unguarded copy of a constant or of a register, the forms ptxas sets and moves a return
# address in (`MOV R12, 0x450` before a CALL, `MOV R10, R12` before the callee's RET).
_COPY = re.compile(r"^(?:MOV\s+R\d+|IMAD\.MOV\.U32\s+R\d+,\s*RZ,\s*RZ),\s*"
                   r"(?:0x([0-9a-fA-F]+)|R(\d+))\s*;?\s*$")
_UNIFORM_SR = ("SR_CTAID", "SR_NCTAID", "SR_NTID", "SR_GRIDID", "SR_SWINLO",
               "SR_SWINHI", "SR_SMEMSZ", "SR_CLUSTERID", "SR_NCLUSTERID",
               "SR_CgaCtaId", "SR_LMEMLOSZ", "SR_LMEMHIOFF")
# Roots whose result may differ per lane even from uniform inputs. A global, shared or
# constant load with a uniform address reads one word for the warp, so it propagates.
_VARYING_ROOTS = ("ELECT", "MATCH", "SHFL", "ATOM", "SUATOM", "TEX", "TLD",
                  "TMML", "TXD", "TXQ", "SUL", "LDL", "LDSM", "LDTM", "LDGSTS")
_VARYING_EXACT = ("LD",)  # the generic load may be local
_SYSCALL_CALL = re.compile(r"^CALL\.ABS\.NOINC\s+R\d+\s*;?\s*$")
_TID_SHIFT = re.compile(r"SHF\.R\.U32\.HI R\d+, RZ, 0x([0-9a-f]+), R(\d+)\s*$")
_TID_AND = re.compile(r"LOP3\.LUT R\d+, R(\d+), 0x([0-9a-f]+), RZ, 0xc0, !PT\s*$")
_TID_CMP = re.compile(r"ISETP\.(GT|GE|LT|LE)\.U32\.AND P\d, PT, R(\d+), 0x([0-9a-f]+), PT\s*$")
# A WARPSYNC of the whole warp, unguarded: the one row besides a BSYNC that regroups lanes a branch
# split, and the only one that regroups lanes that slept apart (rsi_core.pristine_waiver's
# _regroup_key reads WARPSYNC the same way).
_WARPSYNC_ALL = re.compile(r"^(?:@U?PT\s+)?WARPSYNC(?:\.ALL\b(?!\.)|\s+0xffffffff\b)")
# Rows that end the straight run a BSSY opens (_Divergence._opening_run_end), or that a rejoin at a
# WARPSYNC.ALL may not cross (_Divergence._warpsync_rejoin): any transfer, any other point where
# lanes wait for each other or leave, and a call, whose callee may split the warp out of sight.
_RUN_ENDS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "KILL",
                       "BREAK", "BPT", "RTT", "BSSY", "BSYNC", "BMOV", "WARPSYNC", "BAR",
                       "ENDCOLLECTIVE"))
# Rows where a lane may give up its turn, after which a BSYNC no longer regroups it with lanes
# that did not (_Divergence._gives_up_turn): a sleep or a yield (the pair
# rsi_core.pristine_waiver's _GIVES_UP_TURN names), an mbarrier try-wait, which may suspend the
# lane as a sleep does, and a system call, whose routine may do either out of sight.
_GIVES_UP_TURN = frozenset(("NANOSLEEP", "YIELD"))
_TRYWAIT = re.compile(r"^(?:@!?U?P[0-6T]\s+)?SYNCS\.PHASECHK\.\S*TRYWAIT")
_LANE_GUARD = re.compile(r"^@!?P([0-6])\s")


class _Divergence:
    """Which rows may hold a lane-varying value and which branches may split the warp (D5).

    A least fixpoint from lane-varying roots over data dependence (through reaching definitions,
    so an unrelated earlier use of a register does not count; a predicated write keeps older
    definitions reaching) and control dependence (a definition only part of the warp may execute:
    inside a BSSY region past the straight run that opens it, or reachable from a varying branch
    before the lanes it split meet again at its region's BSYNC, if none of them slept on the way,
    or at a WARPSYNC of the whole warp).
    A ``.ANY`` branch never splits; a sleep or wait under a lane-varying guard does, and
    so does a RET whose lanes may hold different return addresses. URs
    and UPs never vary. Nothing is assumed about cycles, and no
    provisional answers are memoized (that made the verdict depend on query order).

    A row called uniform here that is not makes a wrong timeline with no error (D5), so each of
    the three narrowings above rests on a guarantee its method names. Without them every EXIT
    of mxfp8_chain_explained counted lanes, and the count found no URs."""

    def __init__(self, lv, facts, tid_aligned: bool = False):
        self.lv, self.facts = lv, facts
        self.cfg = _cfg_with_call_skips(facts)
        base = lv._prog_mod.CLASS_BASE
        self.lo_ur, self.lo_p, self.lo_up = base["UR"], base["P"], base["UP"]
        # Warps are 32-aligned in tid.x, so tid.x >> 5, tid.x & ~31 and compares against
        # multiples of 32 are uniform.
        self.tid_aligned = tid_aligned
        n = len(facts.texts)
        self.guard = [0] * n  # the lane predicate guarding the row
        self.kills = [True] * n  # does the row overwrite every lane?
        for i, text in enumerate(facts.texts):
            m = re.match(r"@(!?)(U?P[0-6T]) ", text.strip())
            if m:
                self.kills[i] = m.group(2) == "PT" and not m.group(1)
                if m.group(2)[0] == "P" and m.group(2) != "PT":
                    self.guard[i] = 1 << (self.lo_p + int(m.group(2)[1]))
        # BSSY regions: (open row, closing BSYNC row, target row). Lanes join at the BSYNC row,
        # so a branch landing past it on the target has not joined.
        addr_to_row = {a: r for r, a in enumerate(facts.addrs)}
        self.regions = []
        for i, root in enumerate(facts.roots):
            if root == "BSSY":
                m = re.search(r"(B\d+),.*0x([0-9a-fA-F]+)\s*;?\s*$", facts.texts[i].strip())
                t = addr_to_row.get(int(m.group(2), 16)) if m else None
                if t is None or t <= i:
                    continue
                close = next((r for r in range(t, i, -1) if facts.roots[r] == "BSYNC"
                              and re.search(rf"\b{m.group(1)}\b", facts.texts[r])), None)
                self.regions.append((i, close, t))
        # The rows of facts.divergent_rows that taint by row: all but those only in the straight
        # run that opens a bracket (_opening_run_end), each BSSY parsed as facts._divergent_rows
        # parses it. A row in no bracket parsed here keeps its taint (fail closed).
        runs, deep = set(), set()
        for o, root in enumerate(facts.roots):
            m = _HEX_TGT_RE.search(facts.texts[o].strip()) if root == "BSSY" else None
            t = addr_to_row.get(int(m.group(1), 16)) if m else None
            if t is None or t <= o:
                continue
            end = self._opening_run_end(o, t) if self.cfg is not None else o + 1
            runs.update(range(o + 1, end))
            deep.update(range(end, t))
        self.region_tainted = frozenset(facts.divergent_rows) - (runs - deep)
        self._reach_end_memo: Dict[int, list] = {}
        self._writers_of: Optional[Dict[int, list]] = None

    def _writers(self, unit: int) -> list:
        """The rows writing ``unit``, ascending: one read of every row serves every unit, where
        walking back to the block start per query was O(rows^2) on a long block."""
        if self._writers_of is None:
            w: Dict[int, list] = {}
            for i in range(len(self.facts.texts)):
                bits = self.lv.writes_at(i)
                while bits:
                    low = bits & -bits
                    w.setdefault(low.bit_length() - 1, []).append(i)
                    bits ^= low
            self._writers_of = w
        return self._writers_of.get(unit, ())

    def _defs_back(self, unit: int, lo: int, end: int, out: set) -> bool:
        """Add the writers of ``unit`` in rows ``[lo, end)``, last first, up to and including
        the first one that writes every lane; -> True when one did."""
        ws = self._writers(unit)
        k = bisect.bisect_left(ws, end) - 1
        while k >= 0 and ws[k] >= lo:
            out.add(ws[k])
            if self.kills[ws[k]]:
                return True
            k -= 1
        return False

    def _reach_end(self, unit: int) -> list:
        """Per block: the definitions of ``unit`` reaching its end, by iterative dataflow."""
        got = self._reach_end_memo.get(unit)
        if got is not None:
            return got
        cfg = self.cfg
        nb = len(cfg.blocks)
        gen, kill = [set() for _ in range(nb)], [False] * nb
        for b, (lo, end) in enumerate(cfg.blocks):
            kill[b] = self._defs_back(unit, lo, end, gen[b])
        out = [frozenset(g) for g in gen]
        changed = True
        while changed:
            changed = False
            for b in range(nb):
                if kill[b]:
                    continue
                acc = set(gen[b])
                for p in cfg.pred.get(b, ()):
                    acc |= out[p if isinstance(p, int) else p[0]]
                if acc != out[b]:
                    out[b] = frozenset(acc)
                    changed = True
        self._reach_end_memo[unit] = out
        return out

    def _defs_at(self, row: int, unit: int) -> frozenset:
        """Definitions of ``unit`` reaching ``row``."""
        b = self.cfg.block_of[row]
        out = set()
        if self._defs_back(unit, self.cfg.blocks[b][0], row, out):
            return frozenset(out)
        ends = self._reach_end(unit)
        for p in self.cfg.pred.get(b, ()):
            out |= ends[p if isinstance(p, int) else p[0]]
        return frozenset(out)

    def _varying_root(self, i: int) -> bool:
        root = self.facts.roots[i]
        if root == "S2R":
            return not any(sr in self.facts.texts[i] for sr in _UNIFORM_SR)
        if root == "CALL" and _SYSCALL_CALL.match(self.facts.texts[i].strip()):
            # A system routine runs outside the function; its CALL row stands for every write it
            # may make, and nothing says those are lane-uniform (vprintf returns per lane in R4).
            return True
        return root.startswith(_VARYING_ROOTS) or root in _VARYING_EXACT

    def _is_tid(self, row: int, r: int) -> bool:
        """Is R{r} at ``row`` exactly tid.x (only unguarded ``S2R R, SR_TID.X`` reach it)?"""
        defs = self._defs_at(row, r)
        return bool(defs) and all(
            self.facts.roots[d] == "S2R" and "SR_TID.X" in self.facts.texts[d]
            and not self.guard[d] and self.kills[d] for d in defs)

    def _tid_form(self, d: int) -> bool:
        """A row uniform because it only asks which 32-aligned warp tid.x is in."""
        if not self.tid_aligned or not self.kills[d]:
            return False
        t = self.facts.texts[d].strip()
        m = _TID_SHIFT.match(t)
        if m:
            return int(m.group(1), 16) >= 5 and self._is_tid(d, int(m.group(2)))
        m = _TID_AND.match(t)
        if m:
            return int(m.group(2), 16) & 0x1f == 0 and self._is_tid(d, int(m.group(1)))
        m = _TID_CMP.match(t)
        if m:
            imm = int(m.group(3), 16)
            edge = imm + 1 if m.group(1) in ("GT", "LE") else imm
            return edge % 32 == 0 and self._is_tid(d, int(m.group(2)))
        return False

    def _reads_tainted(self, i: int, tainted: set) -> bool:
        bits = self.lv.reads_at(i) | self.guard[i]
        unit = 0
        while bits:
            if bits & 1 and not (self.lo_ur <= unit < self.lo_p or unit >= self.lo_up):
                if self._defs_at(i, unit) & tainted:
                    return True
            bits >>= 1
            unit += 1
        return False

    def _branch_varies(self, row: int, tainted: set) -> bool:
        """May the branch at ``row`` send lanes different ways? An indirect branch whose
        register cannot be read, or that no definition reaches, splits (fail closed).

        A ``.ANY`` branch (``@!P1 BRA.U.ANY`` spinning on a try-wait) never splits: it widens
        its guard over the warp, so every active lane takes it or none does
        (rsi_core.sass_text.any_branch)."""
        t = self.facts.texts[row].strip()
        if any_branch(t):
            return False
        m = _LANE_BRANCH.match(t)
        if m and self._defs_at(row, self.lo_p + int(m.group(2))) & tainted:
            return True
        pm = _PRED_OP_BRANCH.match(t)
        if pm and self._defs_at(row, self.lo_p + int(pm.group(2))) & tainted:
            return True
        if self.facts.roots[row] == "RET":
            if _BARE_RET.match(t):
                return False
            rr = _RET_REG_BRANCH.match(t)
            if rr is None:
                return True
            if rr.group(1) == "P" and rr.group(2) != "T" and \
                    self._defs_at(row, self.lo_p + int(rr.group(2))) & tainted:
                return True
            if rr.group(3) == "UR" or self._one_address(row, int(rr.group(4))):
                return False
            defs = self._defs_at(row, int(rr.group(4)))
            return not defs or bool(defs & tainted)
        if not _INDIRECT_ROOT.match(t):
            return False
        r = _INDIRECT_BRANCH.match(t)
        if r is None:
            return True
        if r.group(1) == "P" and r.group(2) != "T" and \
                self._defs_at(row, self.lo_p + int(r.group(2))) & tainted:
            return True
        if r.group(3) == "UR":
            return False
        defs = self._defs_at(row, int(r.group(4)))
        return not defs or bool(defs & tainted)

    def _one_address(self, row: int, r: int) -> bool:
        """Does every lane reach the RET at ``row`` with one and the same address in R{r}? It
        does when every definition reaching it, followed back through register copies, sets one
        constant (_COPY), and no path reaches it without one (_maybe_unset), as ptxas returns
        from a divide's slow path: `MOV R12, 0x450; CALL`, and `MOV R10, R12; RET.REL.NODEC R10`
        in the callee (softmax_rows, k_fdiv). Those rows run inside the split the divide's check
        opens, so they are tainted, yet the RET takes every lane back to the row behind the one
        CALL, and the split still ends at its BSYNC. Two constants, any other definition, or a
        path that sets none leave the question to the taint (the reported case's fifth shape: a lane-varying
        write of another address in the callee). Only the address's low word R{r} is read: ptxas
        zeroes the high word in front of the RET, and every row of the function shares it, so
        lanes with one low word and different high words could not all return into the
        function."""
        values, seen, todo = set(), set(), [(row, r)]
        while todo:
            at, reg = todo.pop()
            defs = self._defs_at(at, reg)
            if not defs or self._maybe_unset(at, reg):
                return False
            for d in defs - seen:
                seen.add(d)
                m = _COPY.match(self.facts.texts[d].strip())
                if m is None:
                    return False
                if m.group(1) is None:
                    todo.append((d, int(m.group(2))))
                else:
                    values.add(int(m.group(1), 16))
        return len(values) == 1

    def _maybe_unset(self, row: int, unit: int) -> bool:
        """May a lane reach ``row`` on a path where no row writes ``unit`` in every lane, from the
        function's entry or a block nothing leads to? Such a lane holds a value no definition
        shows, which reaching definitions leave out, so _one_address must not trust them."""
        cfg = self.cfg
        b, entry = cfg.block_of[row], cfg.block_of[0]
        if self._defs_back(unit, cfg.blocks[b][0], row, set()):
            return False
        seen, todo = {b}, [b]
        while todo:
            x = todo.pop()
            preds = [p if isinstance(p, int) else p[0] for p in cfg.pred.get(x, ())]
            if x == entry or not preds:
                return True
            for p in preds:
                if p not in seen:
                    seen.add(p)
                    if not self._defs_back(unit, *cfg.blocks[p], set()):
                        todo.append(p)
        return False

    def _opening_run_end(self, o: int, t: int) -> int:
        """The first row past the straight run that opens the BSSY bracket ``(o, t)``.

        A row inside a BSSY region taints because only part of the warp may run it. That holds
        past the region's first transfer, but not in the straight run that opens it: a row that
        shares the BSSY's basic block, with no transfer, wait or call between them (_RUN_ENDS),
        is run by exactly the lanes that ran the BSSY, as long as no edge comes back into that
        block from inside the bracket (then the run is empty). Lanes split before the BSSY are
        another branch's to taint, by block. ptxas had hoisted `warp != EPI` (tid.x >> 5
        against 6) into such a run, which opened a copy loop's region."""
        cfg, roots = self.cfg, self.facts.roots
        b = cfg.block_of[o]
        if any(o < cfg.blocks[p if isinstance(p, int) else p[0]][0] < t
               for p in cfg.pred.get(b, ())):
            return o + 1
        r = o + 1
        while r < t and cfg.block_of[r] == b:
            r += 1
            if roots[r - 1] in _RUN_ENDS:
                break
        return r

    def _warpsync_rejoin(self, row: int) -> Optional[int]:
        """The block where every lane the direct branch at ``row`` splits meets the rest at a
        WARPSYNC of the whole warp, or None.

        One way of the branch goes straight to a block that opens with an unguarded
        ``WARPSYNC.ALL``, and the other ways run only rows with no transfer but a direct branch
        and no wait, sync, call, return or EXIT (_RUN_ENDS), never coming back to the branch's
        block, until they reach that block. bar.warp.sync makes each lane wait at it until
        every lane of the warp has run a bar.warp.sync of the same mask, and on these paths no
        lane can run any other, so all of them stand at this one row together (a lane that
        loops among these rows forever keeps the rest waiting there, so no row past it runs).
        On sm_70 and later a WARPSYNC of the whole warp regroups lanes (core/README.md, the
        pristine waiver's _regroup_key), lanes that slept on the way included, unlike a
        BSYNC. On a B200, an elected lane that slept up to 32090 cycles was
        back in a full warp after the WARPSYNC.ALL in all 37888 tries, while a BSYNC joining
        the same split left 1208640 of 1212416 lane-samples apart (test_ktime_exit_uniform). This is
        how ptxas lowers a warp-wide ``.sync.aligned`` op one lane carries out, such as
        ``tcgen05.alloc`` (``ELECT P0; @!P0 BRA w; <alloc, sleeping between tries>;
        w: WARPSYNC.ALL``), and ``if (elect_one_sync()) {...}`` with ``__syncwarp()``. Only a
        BRA qualifies: lanes a CALL splits come back through a RET that may send them apart
        again past the WARPSYNC."""
        cfg, roots, texts = self.cfg, self.facts.roots, self.facts.texts
        if roots[row] != "BRA":
            return None
        b = cfg.block_of[row]
        ways = sorted({s for s, _k in cfg.succ.get(b, ())})
        for w in ways:
            if not _WARPSYNC_ALL.match(texts[cfg.blocks[w][0]].strip()):
                continue
            seen, todo, joins = set(), [s for s in ways if s != w], True
            while todo and joins:
                x = todo.pop()
                if x == w or x in seen:
                    continue
                seen.add(x)
                lo, end = cfg.blocks[x]
                nxt = [s for s, _k in cfg.succ.get(x, ())]
                # a direct branch may end the block; nothing else of _RUN_ENDS may be in it
                joins = (x != b and bool(nxt) and roots[end - 1] not in _RUN_ENDS - {"BRA"}
                         and not any(roots[r] in _RUN_ENDS for r in range(lo, end - 1)))
                todo += nxt
            if joins:
                return w
        return None

    def _reach(self, row: int) -> frozenset:
        """Blocks part of the warp may run after the branch at ``row`` splits it, up to the block
        holding its own region's BSYNC, else up to the WARPSYNC of the whole warp where its lanes
        must meet (``_warpsync_rejoin``); with neither it never reconverges.

        A BSYNC does not regroup lanes when one of them gave up its turn on the way
        (_gives_up_turn), or may have in a callee the walk cannot enter, so such a split runs
        on past its BSYNC. On a B200, a BSYNC after an elected lane's sleep
        left 1208640 of 1212416 lane-samples apart, as one had on an A100 before (core/README.md,
        the pristine waiver's _splits_lanes)."""
        own = min((r for r in self.regions if r[0] < row < r[2]),
                  key=lambda r: r[2] - r[0], default=None)
        if own and own[1] is not None:
            bsync = self.cfg.block_of[own[1]]
            seen = self._walk(row, bsync)
            lo = self.cfg.blocks[bsync][0]
            prefix = range(lo, own[1])
            way = [row] + [r for x in seen for r in range(*self.cfg.blocks[x])] + list(prefix)
            # With the call CFG the walk enters every callee, so a sleep there is on the way.
            # Without it (facts.py hands back the record CFG over an unresolved target), any CALL
            # on the way, the splitting one included, may hide one, and so does a CALL in the
            # BSYNC block's prefix, whose callee the walk never enters.
            calls = getattr(self.facts, "cfg_calls", None)
            blind = calls is None or calls is getattr(self.facts, "cfg", None)
            if not any(self._gives_up_turn(r)
                       or (blind or r in prefix) and self.facts.roots[r] == "CALL" for r in way):
                return seen
        return self._walk(row, self._warpsync_rejoin(row))

    def _gives_up_turn(self, r: int) -> bool:
        """May the lane running row ``r`` give up its turn there (_GIVES_UP_TURN, _TRYWAIT, a
        system call)?"""
        t = self.facts.texts[r].strip()
        return (self.facts.roots[r] in _GIVES_UP_TURN or bool(_TRYWAIT.match(t))
                or "CALL.ABS.NOINC" in t)

    def _sleep_splits(self, i: int, tainted: set) -> bool:
        """Does row ``i`` send part of the warp to give up its turn alone? It gives up the
        turn (_gives_up_turn) under a lane-varying guard, as `if (lane == 0) __nanosleep(t)` does
        once ptxas predicates it, with no branch. The one exception is an unguarded WARPSYNC.ALL
        that follows in its block with nothing of _RUN_ENDS and no write between: the lanes meet
        there at once (a WARPSYNC.ALL regrouped slept lanes on a B200, _warpsync_rejoin), and
        no value was computed while they were apart (a vote of the active lanes may differ)."""
        m = _LANE_GUARD.match(self.facts.texts[i].strip())
        if not (m and self._gives_up_turn(i)
                and self._defs_at(i, self.lo_p + int(m.group(1))) & tainted):
            return False
        for r in range(i + 1, self.cfg.blocks[self.cfg.block_of[i]][1]):
            if _WARPSYNC_ALL.match(self.facts.texts[r].strip()):
                return False
            if self.facts.roots[r] in _RUN_ENDS or self.lv.writes_at(r):
                break
        return True

    def _walk(self, row: int, stop: Optional[int]) -> frozenset:
        """The blocks reachable from the branch at ``row`` without entering block ``stop``."""
        seen, todo = set(), [s for s, _k in self.cfg.succ.get(self.cfg.block_of[row], ())]
        while todo:
            x = todo.pop()
            if x in seen or x == stop:
                continue
            seen.add(x)
            todo += [s for s, _k in self.cfg.succ.get(x, ())]
        return frozenset(seen)

    def run(self) -> tuple:
        """``(varying branch row -> blocks it may split over, divergent blocks)``."""
        facts, lv, cfg = self.facts, self.lv, self.cfg
        n = len(facts.texts)
        # Region rows taint by row (a region may open mid-block); split reach taints by block.
        tainted = {i for i in range(n) if lv.writes_at(i)
                   and (self._varying_root(i) or i in self.region_tainted)}
        div: set = set()
        varying: Dict[int, frozenset] = {}
        # Rows that may split the warp: each block's last row (a branch) and a guarded sleep.
        ends = {end - 1 for _lo, end in cfg.blocks}
        splitters = sorted(ends | {i for i in range(n) if self._gives_up_turn(i)})
        while True:
            changed = True
            while changed:  # data
                changed = False
                for i in range(n):
                    if i in tainted or not lv.writes_at(i) or self._tid_form(i):
                        continue
                    if self._reads_tainted(i, tainted):
                        tainted.add(i)
                        changed = True
            grew = False  # control
            for row in splitters:
                if row in varying:
                    continue
                if self._sleep_splits(row, tainted):        # its whole block, and on
                    varying[row] = frozenset({cfg.block_of[row]}) | self._walk(row, None)
                elif row in ends and self._branch_varies(row, tainted):
                    varying[row] = self._reach(row)
                else:
                    continue
                new = varying[row] - div
                if new:
                    div |= new
                    # the rows of the new blocks, not every row once per branch
                    tainted |= {i for b in new for i in range(*cfg.blocks[b])
                                if lv.writes_at(i)}
                    grew = True
            if not grew:
                return varying, frozenset(div)


# The fix of a counted-exit refusal (D5): with every EXIT warp-uniform nothing is counted.
_COUNTED_EXIT_FIX = ("move the return it comes from out of the branch or region named (for "
                     "example, finish the loop or branch first and return after it), then rebuild; "
                     "if the kernel has to return there, report it")


def _counted_exit_words(facts, why_not) -> str:
    bad = [(x, why) for x, why in why_not.items() if why]
    named = "; ".join(f"the EXIT at {facts.addrs[x]:#x} ({row_ref(x)}) is "
                      f"{why}" for x, why in bad[:2])
    more = f" (+{len(bad) - 2} more)" if len(bad) > 2 else ""
    return (f"{len(bad)} EXIT(s) are not warp-uniform, so part of a warp may leave while the rest "
            f"goes on: {named}{more}")


def _counted_exit_detail(facts, why_not) -> list:
    return [{"row": x, "pc": f"{facts.addrs[x]:#x}", "why": why}
            for x, why in why_not.items() if why]


def _fix_words(*fixes: str, gain: str = "counts no lanes at the EXITs") -> str:
    """"Fix: ..." for a refusal the probe build answers (a counted exit; request.py's
    loops='immediate' with no uniform store): the probe build first where this deployment runs
    it, else the fixes and then why the probe build may not run here; the fixes alone where
    probe mode is known not to serve the request (preflight.probe_known).
    ``gain``: what the probe build does that the refused capture could not."""
    if preflight_mod.is_probe_ruled_out():
        return "Fix: " + "; or ".join(fixes)
    state = preflight_mod.probe_capability()
    probe = preflight_mod.probe_clause(state, gain=gain)
    if state[0] == preflight_mod.PROBE_YES:
        return "Fix: " + "; or ".join((probe, *fixes))
    return f"Fix: {'; or '.join(fixes)} ({probe})"


def _counted_exit_refusal(facts, why_not, what: str, row: int, *fixes: str) -> KtimeError:
    """A counted-exit refusal (D5): what happened, why ktime counts, then the fixes, the
    uniform-EXIT rebuild last."""
    bad = [x for x, why in why_not.items() if why]
    who = (f"the EXIT at {facts.addrs[bad[0]]:#x} ({row_ref(bad[0])})" if len(bad) == 1
           else "each EXIT named")
    return KtimeError("ktime_exit_block",
                      f"{what}. ktime counts the lanes leaving at every EXIT because "
                      f"{_counted_exit_words(facts, why_not)}. "
                      + _fix_words(*fixes, f"make {who} one whole warps take: {_COUNTED_EXIT_FIX}"),
                      {"exits": _counted_exit_detail(facts, why_not), "row": row})


# A row that may send lanes along an edge: its guard, its opcode and modifiers, and a predicate
# operand (`BRA.U !UP0, 0x..`, `BRA !P1, 0x..`), which takes a lane only where it holds too.
_EDGE_ROW = re.compile(r"(?:(@!?U?P[0-6T])\s+)?([A-Z]+)((?:\.[A-Z0-9_]+)*)"
                       r"(?:\s+(!?U?P[0-6T])\s*,)?(?:\s+.*)?")
# Branch modifiers that take a lane on a condition the row's text does not hold: BRA.DIV and
# BRA.CONV branch on which lanes of the warp are active, against a mask in a UR, and BRA.ANY and
# BRA.ALL on the guard's value in the other lanes.
_LANE_SET_MODS = frozenset({"DIV", "CONV", "ANY", "ALL"})


def edge_condition(facts, c: int, kind: str):
    """C8: the condition under which row ``c`` sends a lane along its CFG edge of ``kind``, as
    ``(guards, "")``, the guards a lane must pass all at once (``("@P0", "@!UP0")``; ``()`` for
    every lane that runs ``c``), or ``(None, why)`` where ktime cannot compute it exactly at
    ``c``. A copy of a counting site in front of ``c`` ballots under it, joined with the EXIT's
    guard, so it counts exactly the lanes that take the edge and leave (the reported case, C8).

    Exact: a BRA, BRA.U or JMP to a fixed target and a CALL, under any guard, P or UP, negated
    or not, and any predicate operand; a RET where the function has one CALL, so every lane
    returns to the row behind it. Not: BRA.DIV and BRA.CONV, whose condition is the warp's active
    mask against a UR, BRA.ANY and BRA.ALL, whose condition is a vote of the guard over the warp
   , a RET of a function with several CALLs, which returns each lane by
    its own address, and BRX and JMX, which take each lane to the table entry its index picks
   ."""
    text = facts.texts[c].strip()
    m = _EDGE_ROW.fullmatch(text)
    if m is None:
        return None, f"ktime cannot read {text!r} as a branch"
    guard, op, operand = m.group(1), m.group(2), m.group(4)
    mods = set(m.group(3).split(".")) - {""}
    guards = tuple(g for g in (guard, "@" + operand if operand else None) if g)
    if op in ("BRX", "JMX", "BRXU", "JMXU"):
        return None, ("it is an indirect branch, which takes each lane to the jump-table entry "
                      "its index picks, and ktime does not yet test which entry a lane "
                      "takes")
    if op in ("BRA", "JMP") and mods & _LANE_SET_MODS:
        return None, (f"a {op}.{'.'.join(sorted(mods & _LANE_SET_MODS))} branches on which lanes "
                      f"of the warp are active, and ktime does not compute that condition")
    if kind == "br" and op in ("BRA", "JMP") and mods <= {"U"}:
        return guards, ""
    if kind == "call" and op == "CALL" and not operand:
        return guards, ""
    if kind == "ret" and op == "RET" and not operand:
        sys_rows = syscall_rows(facts)
        calls = [i for i, r in enumerate(facts.roots) if r == "CALL" and i not in sys_rows]
        if len(calls) != 1:
            return None, (f"a RET returns each lane to the CALL it came from, by an address the "
                          f"lane holds, and with {len(calls)} CALLs ktime does not test which")
        return guards, ""
    return None, f"ktime computes no taken condition for a {kind!r} edge out of {op}"


def _both(*conds: tuple) -> Optional[tuple]:
    """The guards of several conditions a lane must pass all at once, each once, in order; None
    where no lane can (``@!PT``, or a guard and its negation)."""
    out = tuple(g for g in dict.fromkeys(g for c in conds for g in c) if g not in ("@PT", "@UPT"))
    if ({"@!PT", "@!UPT"} & set(out)
            or any(f"@!{g[1:]}" in out for g in out if not g.startswith("@!"))):
        return None
    return out


def _reads_up(guards: tuple) -> bool:
    """Does a ballot under ``guards`` read a UP? A UP is the whole warp's (regflow_edge), so
    while one group of a diverged warp waits at a BSYNC, a group that arrives later may rewrite
    it: a site in front of the BSYNC must not ballot under a UP that a row behind it reads."""
    return any(g.lstrip("@!").startswith("UP") and g.lstrip("@!") != "UPT" for g in guards)


def _resumes_only_at(facts, cfg, c: int, row: int) -> bool:
    """Does every lane leaving the BSYNC at ``c`` go on at ``row``? It must be unguarded, the
    CFG's only edge out of it must reach ``row`` (every BSSY that may arm it targets ``row``),
    and the CFG must have paired every BSYNC of the function, since it drops what it cannot.
    An edge the CFG labels "back" is read again by _edge_kind (a rotated loop's BSYNC)."""
    stats = getattr(facts.cfg, "stats", None)
    b = cfg.block_of[c]
    out = [(s, _edge_kind(facts, cfg, b, k, cfg.blocks[s][0])) for s, k in cfg.succ.get(b, ())]
    return (not _guard_of(facts.texts[c]) and stats is not None
            and not stats.get("bssy_unresolved")
            and out == [(cfg.block_of[row], "bsync")])


# What is known of a WARPSYNC.COLLECTIVE in front of a counted EXIT that _gathers_only_into does
# not cover. The covered form is a __syncwarp() right before the kernel's end (in one kernel,
# the one at the end of its cleanup helper, not the `return` first blamed).
_COLLECTIVE_WHY = (
    ". A WARPSYNC.COLLECTIVE gathers a warp the compiler could not prove whole, and some lanes go "
    "straight to the row it names, past the site. ktime counts the one form seen from ptxas so "
    "far, for a __syncwarp() right before the kernel's end: an unguarded `WARPSYNC.COLLECTIVE "
    "Rmask, L` that names the BSYNC in front of the EXIT, with only NOP and ENDCOLLECTIVE between "
    "and no other way into or out of those rows. This one differs in one of those. If the source "
    "ends in a __syncwarp() or another warp-wide wait, dropping that last wait or moving it to "
    "where the whole warp is present may avoid the row")


def _gathers_only_into(facts, cfg, c: int, row: int) -> bool:
    """Does every lane that runs the WARPSYNC.COLLECTIVE at ``c`` go on at ``row``, the row it
    names, and nowhere else? ptxas ends a __syncwarp() right before a kernel's end, in a warp it
    cannot prove whole, as `WARPSYNC.COLLECTIVE Rmask, L; NOP; ENDCOLLECTIVE; L: BSYNC; EXIT`. A
    lane leaves the WARPSYNC by its literal, or through the rows behind it, which fall into the
    same row, so a site in front of the WARPSYNC counts each lane once, where a site in front of
    ``row`` would miss those the literal takes. Beyond points.collective_gather_row's reading of
    the rows, nothing else may enter the rows between or ``row``, and they may lead nowhere but
    back to the WARPSYNC and on to ``row`` (an ENDCOLLECTIVE that also closes an outer collective
    leads further)."""
    if points_mod.collective_gather_row(facts, c) != row:
        return False
    inside = {cfg.block_of[r] for r in range(c + 1, row)}
    own = {cfg.block_of[c]} | inside
    ends = own | {cfg.block_of[row]}
    return (all(p in own for b in inside | {cfg.block_of[row]} for p, _kind in cfg.pred.get(b, ()))
            and all(s in ends for b in own for s, _kind in cfg.succ.get(b, ())))


def _site_copies(facts, x: int, targets, why_not) -> Dict[int, tuple]:
    """Where counted EXIT ``x``, a branch target, takes its counting site and the copies of it
    (C8): ``{row: guards}``, each row a site goes in front of and the guards
    its ballot needs all at once, the EXIT's own site first. The own site goes in front of ``x``,
    or in front of the BSYNC or WARPSYNC.COLLECTIVE it moves behind, and ballots under the EXIT's
    guard. Refuses when some lanes would get past every site, naming the edge they take.

    THE RULE (C8): every edge into a row a site stands in front of, other than the fall-through,
    lands past that site, so it takes a copy in front of its source row ``c``, which ballots
    under the edge's taken condition (edge_condition) joined with the EXIT's guard: exactly the
    lanes that take the edge and leave. No row of the function runs between ``c`` and the
    landing, and none between the landing and the EXIT but a BSYNC, a WARPSYNC, a NOP or an
    ENDCOLLECTIVE, so every predicate reads at ``c`` as at the EXIT. Where ``c`` is a landing
    too, the edges into ``c`` take copies the same way, under both conditions; a cycle of such
    landings refuses. An EXIT whose only way in is the BSYNC right in front of it, which resumes
    there, takes its own site in front of that BSYNC instead: the warp goes on from a BSYNC at the
    next row or at the BSSY's target, and those are both the EXIT only while no row of ours sits
    between the two.

    A site in front of a BSYNC or WARPSYNC.COLLECTIVE reads the EXIT's guard before the warp's
    groups gather there, and the EXIT reads it after. A vector P is each lane's own, so it reads
    the same, but a UP is the whole warp's and a group that arrives later may rewrite it
    (_reads_up). So an EXIT under a UP refuses to move its site in front of one."""
    def refuse(why: str, site: int, more: str = "") -> KtimeError:
        landing = ("that EXIT" if site == x
                   else f"the {facts.roots[site]} at {row_ref(site)} in front of that EXIT")
        return _counted_exit_refusal(
            facts, why_not, f"the EXIT at {facts.addrs[x]:#x} ({row_ref(x)}) is a branch "
            f"target, and {why}, so the warp would never read as finished and its record would "
            f"never be written{more}", x, f"keep branches off {landing}")

    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    if list(cfg.blocks) != list(facts.cfg.blocks):
        raise refuse("ktime cannot list every way into it, because the CFG with call edges "
                     "splits the function's blocks differently from the record CFG", x)
    exit_guard = tuple(g for g in (_guard_of(facts.texts[x]),) if g)
    copies: Dict[int, tuple] = {}

    def skip_words(c: int, row: int) -> str:
        where = "it" if row == x else f"the {facts.roots[row]} at {row_ref(row)}"
        return (f"the lanes that reach {where} from {row_ref(c)} ({facts.texts[c].strip()}) "
                f"skip the counting site ktime puts in front of {where}")

    def copy_for(c: int, kind: str, row: int, then: tuple, seen: frozenset, site: int):
        """The copy in front of ``c`` for its ``kind`` edge onto ``row``, whose lanes go on to
        leave under ``then``; and, where ``c`` is a landing too, the copies for the edges into it."""
        taken, why = edge_condition(facts, c, kind)
        if taken is None:
            raise refuse(f"{skip_words(c, row)}, and a copy in front of {row_ref(c)} cannot count "
                         f"them: {why}", site)
        guards = _both(then, taken)
        if guards is None:
            return  # no lane that takes the edge leaves there
        if copies.get(c, guards) != guards:
            raise refuse(f"{skip_words(c, row)}, and a copy in front of {row_ref(c)} would have "
                         f"to count two ways out of it at once", site)
        copies[c] = guards
        if c not in targets:
            return
        if c in seen:
            raise refuse(f"{skip_words(c, row)}, and the branches that would take copies of the "
                         f"site land on each other in a cycle", site)
        for p, k in cfg.pred.get(cfg.block_of[c], ()):
            c2, k = cfg.blocks[p][1] - 1, _edge_kind(facts, cfg, p, k, c)
            if not _falls_into(facts, cfg, p, k, c2, c):
                copy_for(c2, k, c, guards, seen | {c}, site)

    site, edges, gathered = x, [], range(0)
    while site in targets:
        b, behind = cfg.block_of[site], None
        for p, kind in cfg.pred.get(b, ()):
            c, kind = cfg.blocks[p][1] - 1, _edge_kind(facts, cfg, p, kind, site)
            text = facts.texts[c].strip()
            if c in gathered:
                # The ENDCOLLECTIVE of the region this WARPSYNC.COLLECTIVE opens comes back to the
                # WARPSYNC itself, past the site in front of it, which those lanes ran on the way in.
                continue
            if _gathers_only_into(facts, cfg, c, site):
                # the site moves in front of the WARPSYNC.COLLECTIVE, for every way out of it
                behind, gathered = c, range(c + 1, site)
                continue
            if _falls_into(facts, cfg, p, kind, c, site):
                continue
            if kind == "bsync" and p == b - 1 and _resumes_only_at(facts, cfg, c, site):
                behind = c
            elif ".COLLECTIVE" in text or kind not in ("br", "call", "ret"):
                raise refuse(skip_words(c, site), site,
                             _COLLECTIVE_WHY if ".COLLECTIVE" in text else "")
            else:
                edges.append((c, kind, site))
        if behind is None:
            break
        site = behind
    if site != x and _reads_up(exit_guard):
        raise refuse(f"its counting site would stand in front of {row_ref(site)} "
                     f"({facts.texts[site].strip()}), where the warp's groups may arrive one "
                     f"after another, and its guard {exit_guard[0]} is a UP, the whole warp's, "
                     f"which a later group may rewrite after an earlier group's site read it", x)
    copies[site] = exit_guard
    for c, kind, row in edges:
        copy_for(c, kind, row, exit_guard, frozenset({x, site}), row)
    return copies


# What a retreating edge is, by the root of the row that ends its block (_edge_kind)
_BACK_KINDS = {"CALL": "call", "RET": "ret", "BSYNC": "bsync", "WARPSYNC": "sync"}


def _edge_kind(facts, cfg, p: int, kind: str, row: int) -> str:
    """The kind of block ``p``'s edge into ``row``, a block's first row. The CFG labels every
    edge that retreats in its reverse postorder "back", whatever takes it: a branch back to a
    loop's top, but also the fall-through into a rotated loop's header laid out behind its body,
    or out of rows no path reaches. The row ending ``p`` says which it is: a BRA or JMP naming
    ``row`` branches ("br"; where it also falls into ``row`` those lanes run the site anyway), a
    CALL, RET, BSYNC or WARPSYNC takes its own kind, and otherwise a block right in front of
    ``row`` falls into it. Anything else stays "back", which _site_copies refuses (C8).

    A system call's return into the row behind it falls into ``row`` whatever the CFG calls the
    edge ("call", "sys" or "back"): the edit lane re-aims the call's LEPC at the first row ktime
    inserts there (KTIME_PLAN.md, THE RETURN ADDRESS), so the lanes the routine returns run the
    site. A copy in front of the CALL instead would send a warp whose last lanes pass the
    EXIT's guard to the record block before the routine ran (a printf lost)."""
    if (kind in ("call", "sys", "back") and cfg.block_of[row] == p + 1
            and any(cfg.block_of[s] == p for s in facts.syscalls or ())):
        return "ft"
    if kind != "back":
        return kind
    c = cfg.blocks[p][1] - 1
    root = facts.roots[c]
    if root in ("BRA", "JMP") and _call_target(facts.texts[c]) == facts.addrs[row]:
        return "br"
    if root in _BACK_KINDS:
        return _BACK_KINDS[root]
    if p == cfg.block_of[row] - 1 and root not in ("BRX", "BRXU", "JMX", "JMXU"):
        return "brft" if root in ("BRA", "JMP") else "ft"
    return kind


def _falls_into(facts, cfg, p: int, kind: str, c: int, row: int) -> bool:
    """Does every lane on block ``p``'s ``kind`` edge into ``row`` run the site in front of
    ``row``? The fall-through does, and a plain WARPSYNC's: its literal is a lane mask, not a
    row (verify.canon_target), so every lane leaving it goes on at the next row."""
    if p != cfg.block_of[row] - 1:
        return False
    return kind in ("ft", "brft") or (kind == "sync" and ".COLLECTIVE" not in facts.texts[c])


def _refuse_counted_exit_targets(facts, why_not, exit_rows) -> Dict[int, Dict[int, tuple]]:
    """D5's two refusals of a counted exit: row 0 is a branch target, or an EXIT is and some
    way into it cannot take a copy of its site. -> {EXIT row: _site_copies' {row: guards}} for
    the EXITs that are branch targets; any other EXIT's one site goes right in front of it."""
    targets = facts.branch_target_rows()
    if 0 in targets:
        raise _counted_exit_refusal(
            facts, why_not, "row 0 (#1) is a branch target, so the row ktime adds at entry to "
            "count the warp's launched lanes would run again for the part of the warp that "
            "branches back to it, and the count would be wrong (D5)", 0)
    return {x: _site_copies(facts, x, targets, why_not) for x in exit_rows if x in targets}


def exit_sites(facts, copies, x: int) -> Dict[int, tuple]:
    """``{row: guards}`` of counted EXIT ``x``'s sites (_site_copies), or its one site right in
    front of it, under its own guard."""
    return copies.get(x) or {x: tuple(g for g in (_guard_of(facts.texts[x]),) if g)}


def site_wait_rows(sites: Dict[int, tuple], x: int, targets) -> Dict[int, tuple]:
    """``{row: rows}``: for each of counted EXIT ``x``'s sites (exit_sites), the kernel rows whose
    wait masks the site takes. A predicate's scoreboarded writer (a DSETP, a SYNCS try-wait) is
    waited on by the row that reads it, and a site reads the guards of the rows a lane would run
    on its way to ``x``: the site's own row, the rows from the own site to ``x`` (a BSYNC, a
    WARPSYNC.COLLECTIVE and the rows it gathers), and, for a copy in a chain of copies, each
    landing that is the source of the next edge. A copy takes every landing of ``x``'s chains,
    not only those on its own path: a wait is only ever spent early, and a chain is rare (C8)."""
    own = next(iter(sites))
    tail = set(range(own, x + 1))
    landings = {r for r in sites if r != own and r in targets}
    return {r: tuple(sorted(tail if r == own else tail | landings | {r})) for r in sites}


def lane_split_rows(facts, lv, block=(1, 1, 1)) -> frozenset:
    """The rows part of a warp may run apart from the rest: each BSSY region's
    (facts.divergent_rows) and every block a lane-varying branch or a guarded sleep may split
    before its lanes meet again (_Divergence, read as _uniform_exits reads it). D22 names a
    counted point there, whose pre stamp's UR and slot are per warp."""
    bx, by, bz = (tuple(block) + (1, 1, 1))[:3]
    _varying, div = _Divergence(lv, facts,
                                tid_aligned=(by == 1 and bz == 1) or bx % 32 == 0).run()
    block_of = facts.cfg.block_of
    return frozenset(facts.divergent_rows) | frozenset(
        r for r in range(len(facts.texts)) if block_of[r] in div)


def _uniform_exits(facts, lv, exit_rows, block=(1, 1, 1)) -> Dict[int, Optional[str]]:
    """EXIT row -> None when warp-uniform (every remaining lane reaches it together), else why
    not. A branch on a predicate no lane-varying value reaches splits nothing."""
    bx, by, bz = (tuple(block) + (1, 1, 1))[:3]
    varying, div = _Divergence(lv, facts, tid_aligned=(by == 1 and bz == 1) or bx % 32 == 0).run()
    cfg = facts.cfg
    out: Dict[int, Optional[str]] = {}
    for x in exit_rows:
        if x in facts.divergent_rows:
            out[x] = "inside a BSSY region"
        elif cfg.block_of[x] in div:
            row = next(r for r, blocks in varying.items() if cfg.block_of[x] in blocks)
            text = facts.texts[row].strip()
            if facts.roots[row] in _GIVES_UP_TURN or _TRYWAIT.match(text) or "CALL.ABS.NOINC" in text:
                out[x] = (f"behind the lane-varying sleep or wait at {row_ref(row)} ({text}), "
                          f"after which its lanes may run apart")
            else:
                out[x] = (f"behind the lane-varying branch at {row_ref(row)} ({text}) with no "
                          f"BSYNC of its own region reached with no lane asleep, or whole-warp "
                          f"WARPSYNC, where its lanes meet between")
        else:
            out[x] = None
    return out
