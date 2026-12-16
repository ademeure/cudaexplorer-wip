#!/usr/bin/env python3
"""regflow.liveness: per-unit live bitsets and reaching-def webs.

Liveness is a backward fixpoint over sass_sched.cfg's CFG, one int bitset over
all units. The never-under rules (DESIGN.md): predicated defs never kill;
poison rows never kill and gen everything, rule-exact opaque rows are exact;
CALL/RET gen everything unless a leaf-callee or system-call summary replaces
the fence; unresolved or unknown indirect control makes the whole function
live everywhere, unless compiler-proven BRX targets resolve it
(``apply_brx_overlay``); predicate-operand terminators and RET-class returns
get their edges back (``apply_cfg_overlay``).

Webs are the rename unit: a per-unit reaching-defs union-find where each use
joins every reaching def and a predicated def joins what it merges through.
A value function entry can reach gets a virtual ENTRY def and is unrenameable.
"""

import bisect
import collections.abc
import copyreg
import operator
import os
import re
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import barrier_flow as _bf  # noqa: E402
from sass_sched.cfg import (build_cfg, run_dataflow, unknown_transfers,  # noqa: E402
                            rederive)
from verify_barriers import BOUNDARY_ROOTS  # noqa: E402
from rsi_core.sass_text import may_fall_through  # noqa: E402
from regflow.program import (ALL_MASK, CLASS_BASE, CLASS_SIZE, N_UNITS,  # noqa: E402
                             name_of, units_of)
from regflow import regflow_native  # noqa: E402

ENTRY = -1   # virtual entry-def instruction index (a literal in the Rust webs: regflow_native.BAKED)


# RET-class roots and the call roots whose next row may be a return
# continuation (block_of[i+1] covers split CALL and unsplit CALLU/CALLA)
_RET_ROOTS = frozenset({"RET", "RETU", "LONGJMP"})
_CALL_ROOTS = frozenset({"CALL", "CALLU", "CALLA"})


def apply_brx_overlay(cfg, program):
    """Attach the compiler-proven BRX/BRXU/JMX edges -> (cfg', resolved).
    resolved only when program.brx_targets passed validation and every check
    below holds; otherwise the original cfg keeps the `cfg_unresolved` refusal.
    Blocks are split at every proven target first (42% of trainB BRX functions
    have a mid-block target, whose live-in the rows above would otherwise mask),
    then each site gets a 'br' edge per target, as nvdisasm -bbcfg derives.
    Derived fields are recomputed with cfg.py's post-processing."""
    tg = program.brx_targets
    if not tg:
        return cfg, False
    # every site must terminate its block (true for _RESOLVABLE_INDIRECT roots)
    ends = {e - 1 for _s, e in cfg.blocks}
    if not all(i in ends for i in tg):
        return cfg, False

    st = cfg.stats
    old_starts = [s for s, _e in cfg.blocks]
    starts = sorted(set(old_starts)
                    | {j for ts in tg.values() for j in ts})
    seg_ends = starts[1:] + [cfg.n]
    block_of = [0] * cfg.n
    for b, (s, e) in enumerate(zip(starts, seg_ends)):
        for i in range(s, e):
            block_of[i] = b
    st["overlay_brx_splits"] += len(starts) - len(old_starts)

    # sub-blocks of an old block chain by 'ft'; the old out-edges leave from
    # the last sub-block, and every old target is still a block start
    nb = len(starts)
    edges = [[] for _ in range(nb)]
    for ob, (s, e) in enumerate(cfg.blocks):
        first, last = block_of[s], block_of[e - 1]
        for b in range(first, last):
            edges[b] = [(b + 1, "ft")]
        edges[last] = [(block_of[cfg.blocks[v][0]], k)
                       for v, k in cfg.raw_succ[ob]]
    for i, ts in tg.items():
        b = block_of[i]
        new = {(block_of[j], "br") for j in ts}
        add = new - set(edges[b])
        edges[b] = sorted(set(edges[b]) | new)
        for _v, k in add:
            st["edge_" + k] += 1
            st["overlay_brx_edges"] += 1

    # -- derived fields via build_cfg's shared post-processing ------------
    raw_succ, rpo, entries, succ, pred, back = regflow_native.run(
        "cfg_rederive", rederive, nb, edges)
    return cfg._replace(blocks=list(zip(starts, seg_ends)), succ=succ,
                        pred=pred, leaders=set(starts), rpo=rpo,
                        loop_headers={v for _u, v in back},
                        block_of=block_of, back_edges=back,
                        raw_succ=raw_succ, entries=entries), True


def apply_cfg_overlay(cfg, program):
    """Restore two edge classes cfg.py drops (adding edges is monotonically
    safe: more live, more merging).

    1. Predicate-operand conditional terminators (`BRA.U !UP0, 0x440`, `EXIT
       P0`) get a 'brft' fall-through wherever may_fall_through says so and no
       fall-through edge exists; the superset gate found unders there.
    2. RET-class returns (section-local helpers called by LEPC + CALL.ABS and
       ending in RET.REL.NODEC) get 'call' edges to every call continuation in
       the function; without calls a RET stays an exit.

    Derived fields are recomputed with cfg.py's own post-processing."""
    nb = len(cfg.blocks)
    add = {}                      # block -> set[(succ, kind)] to add
    conts = sorted({cfg.block_of[i + 1] for i in range(program.n - 1)
                    if program.insts[i].root in _CALL_ROOTS})
    for b, (_s, e) in enumerate(cfg.blocks):
        i = e - 1
        root = program.insts[i].root
        if (b + 1 < nb
                and root in BOUNDARY_ROOTS
                and not any(v == b + 1 for v, _k in cfg.raw_succ[b])
                and may_fall_through(program.texts[i], root)):
            add.setdefault(b, set()).add((b + 1, "brft"))
        if root in _RET_ROOTS and conts:
            have = {v for v, _k in cfg.raw_succ[b]}
            for c in conts:
                if c not in have:
                    add.setdefault(b, set()).add((c, "call"))
    if not add:
        return cfg
    edges = [list(cfg.raw_succ[b]) for b in range(nb)]
    st = cfg.stats
    for b, new in add.items():
        edges[b] = sorted(set(edges[b]) | new)
        for _v, k in new:
            st["edge_" + k] += 1
            st["overlay_" + k] += 1
    # -- derived fields via build_cfg's shared post-processing ------------
    raw_succ, rpo, entries, succ, pred, back = regflow_native.run(
        "cfg_rederive", rederive, nb, edges)
    return cfg._replace(succ=succ, pred=pred, rpo=rpo,
                        loop_headers={v for _u, v in back},
                        back_edges=back, raw_succ=raw_succ,
                        entries=entries)


def _backward(cfg, gen, kill):
    """Solve bitset liveness, composing each block once as (surviving input |
    generated bits); callers supply their own gen/kill sets."""
    live_in, live_out = [0] * len(gen), [0] * len(gen)
    if not gen:
        return {}, {}, live_in, live_out
    summaries = []
    for start, end in cfg.blocks:
        generated = killed = 0
        for i in range(end - 1, start - 1, -1):
            generated = (generated & ~kill[i]) | gen[i]
            killed |= kill[i]
        summaries.append((generated, killed))

    def transfer(block, value):
        generated, killed = summaries[block]
        return (value & ~killed) | generated

    def join(incoming):
        value = 0
        for _source, _kind, bits in incoming:
            value |= bits
        return value

    block_in, block_out = run_dataflow(
        cfg, transfer, join, 0, direction="backward")
    for block, (start, end) in enumerate(cfg.blocks):
        value = block_out[block]
        for i in range(end - 1, start - 1, -1):
            live_out[i] = value
            value = (value & ~kill[i]) | gen[i]
            live_in[i] = value
    return block_in, block_out, live_in, live_out


def _definitions(bits):
    # Bit zero is ENTRY; instruction i occupies bit i + 1.
    return (position - 1 for position in units_of(bits))


_ELECT_RE = re.compile(r"^ELECT\s+P([0-6])\s*,\s*\S+\s*,\s*PT\s*;?\s*$")
_ELECT_R2UR_RE = re.compile(r"^@P([0-6])\s+R2UR\b")


def elect_waterfall_kills(program, cfg):
    '``{row: UR bits}`` of each `@Pn R2UR URk, Rs` that surely writes URk, because\n    `ELECT Pn, <lane>, PT` set Pn earlier in the same block and nothing wrote Pn between them.'
    p_base = CLASS_BASE["P"]
    ur_mask = ((1 << CLASS_SIZE["UR"]) - 1) << CLASS_BASE["UR"]
    kills = {}
    for start, end in cfg.blocks:
        elected = set()                 # predicates a guardless ELECT over PT set in this block
        for i in range(start, end):
            inst = program.insts[i]
            m = _ELECT_R2UR_RE.match(inst.text)
            if m and int(m.group(1)) in elected and inst.root == "R2UR" and not inst.opaque \
                    and not inst.poison:
                kills[i] = inst.writes & ur_mask
            e = _ELECT_RE.match(inst.text)
            elected = set() if inst.poison else {
                p for p in elected if not (inst.writes >> (p_base + p)) & 1}
            if e and inst.root == "ELECT":
                elected.add(int(e.group(1)))
    return kills


class Liveness:
    """Per-unit live bitsets. ``syscalls``: rows the caller declares as calls
    to a system routine (kernelscope's sasstrace.slots.syscall_sites); their
    gen is what the routine reads (regflow.syscall.gen_of) and they still kill
    nothing. What the routine may overwrite is the caller's busy set
    (regflow.syscall.clobber_mask), not liveness. ``elect_waterfall``: this
    analysis counts a proven ELECT waterfall's R2UR as a kill of its UR
    (``elect_waterfall_kills``); the Program is left as it was."""

    def __init__(self, program, syscalls=(), elect_waterfall=False):
        self.program = program
        self.syscalls = frozenset(int(i) for i in syscalls)
        if self.syscalls:
            from regflow import syscall as _syscall
            _syscall.check_rows(program, self.syscalls)
        # the BSSY pairing follows the proven jump-table landings, or a case's
        # own BSSY/BSYNC pairs with nothing (bssy_unresolved)
        land = program.brx_targets or None
        metas = program.metas()
        with _bf.memo_scope():
            raw = build_cfg(program.texts, program.addrs, metas,
                            landings=land)
            base, self.brx_resolved = apply_brx_overlay(raw, program)
            self.cfg = apply_cfg_overlay(base, program)
            self._elect_kill = (elect_waterfall_kills(program, self.cfg)
                                if elect_waterfall else {})
            st = self.cfg.stats
            # Refuse the function for indirect sites without proven targets, any
            # unresolved direct branch, a BSYNC whose resume edge build_cfg drops,
            # any other dropped transfer, and a callee RET no proof carries (D99).
            # B registers are warp state with no units (D107); build_cfg's resume
            # edges keep a value live where a sibling's re-arm sends the BSYNC.
            unk = unknown_transfers(program.texts, program.addrs,
                                    metas, cfg=raw, landings=land)
        proven = set(program.brx_targets or ()) if self.brx_resolved \
            else set()
        self.unresolved = bool(
            st["bra_unresolved"] or st["bssy_unresolved"]
            or set(unk.rows) - proven or unk.unproven
            or ((st["term_indirect"] or program.indirect_roots)
                and not self.brx_resolved))
        n = program.n
        self.live_in = [0] * n
        self.live_out = [0] * n
        nb = len(self.cfg.blocks)
        # Leaf-callee summary (regflow.callret): where every barrier is a
        # resolvable leaf CALL.REL.NOINC or a RET, the CALL gens the callee's
        # real footprint F instead of ALL_MASK, which forbade every rename
        # target before the call. Sound: F over-approximates the callee and the
        # kill is unchanged. `base` lets the callee walk see RET as an exit;
        # only unit liveness changes (Webs and mobility keep the fence).
        self.callret_qualifies = False
        self.callret_F = 0
        self._callret_gen = None
        if not self.unresolved and any(
                x.root == "CALL" and i not in self.syscalls
                for i, x in enumerate(program.insts)):
            from regflow import callret
            cq, cf = callret.footprint(program, base,
                                       syscalls=self.syscalls)
            if cq:
                self.callret_qualifies = True
                self.callret_F = cf
                self._callret_gen = {i: cf for i, x
                                     in enumerate(program.insts)
                                     if x.root == "CALL"
                                     and i not in self.syscalls}
                # the summarized callee's RET reads only its link register(s):
                # the return edges carry what callers need, and ALL_MASK left
                # nothing free inside the callee (no ktime stamp in a divide)
                self._callret_gen.update(
                    {i: x.reads for i, x in enumerate(program.insts)
                     if x.root == "RET"})
        # the system-call summary: reads what the routine reads, kills nothing
        self._sys_gen = {}
        if self.syscalls:
            from regflow import syscall as _syscall
            for i in self.syscalls:
                self._sys_gen[i] = _syscall.gen_of(program.insts[i])
        if regflow_native.mode() != "0":
            regflow_native.register_liveness(self)
        if self.unresolved:
            self.live_in = [ALL_MASK] * n
            self.live_out = [ALL_MASK] * n
            self.block_in = {b: ALL_MASK for b in range(nb)}
            self.block_out = {b: ALL_MASK for b in range(nb)}
            return
        (self.block_in, self.block_out, self.live_in,
         self.live_out) = self._solve(self._sys_gen)

    def syscall_crossing(self):
        """``{declared call row: units}`` read after a system call, before
        being written, in units the routine may overwrite (other than R4).
        Solved with each call reading only its address pair, R1 and R20:R21,
        since the ABI's R4..R15 read would make a later call's unused argument
        look kept across this one. Not a refusal; the names are regflow's own
        over-approximations (regflow.syscall has the ABI evidence)."""
        if not self.syscalls or self.unresolved:
            return {}
        from regflow import syscall as _syscall
        exact = {i: _syscall.gen_of(self.program.insts[i], args=False)
                 for i in self.syscalls}
        _bi, _bo, _li, live_out = self._solve(exact)
        out = {}
        for i in sorted(self.syscalls):
            bad = _syscall.crossing(live_out[i], self.program.arch)
            if bad:
                out[i] = bad
        return out

    def _solve(self, sys_gen):
        """``(block_in, block_out, live_in, live_out)`` with every summary in
        place and ``sys_gen`` as the system calls' reads."""
        gen = []
        for i, inst in enumerate(self.program.insts):
            value = None if self._callret_gen is None else self._callret_gen.get(i)
            if value is None:
                value = sys_gen.get(i, inst.gen)
            gen.append(value)
        kill = [inst.kill | self._elect_kill.get(i, 0) for i, inst in enumerate(self.program.insts)]
        return regflow_native.run("backward", _backward, self.cfg, gen, kill)

    def check_structural(self):
        """Structural invariant: live_out[i] covers live_in of every successor
        instruction, overlay edges included. Covers what the oracle gate cannot
        (RET rows, live_out at defs). Returns [(i, missing_bits)]; [] holds."""
        return regflow_native.run(
            "check_structural", _check_structural_py,
            self.cfg, self.live_in, self.live_out)


def _check_structural_py(cfg, live_in, live_out):
    """LEGACY: check_structural's Python body."""
    out = []
    for b, (s, e) in enumerate(cfg.blocks):
        for i in range(s, e):
            if i < e - 1:
                need = live_in[i + 1]
            else:
                need = 0
                for v, _k in cfg.succ[b]:
                    need |= live_in[cfg.blocks[v][0]]
            miss = need & ~live_out[i]
            if miss:
                out.append((i, miss))
    return out


def live_in_names(texts, addrs, arch, landings=None, encodings=None,
                  rw=None, require_read=False):
    """Each row's live-in register names (a LiveNames: a sequence of
    frozensets, each made when its row is asked), or None when the
    function is unresolved (every register live everywhere). ``landings``:
    proven jump-table landings ``{row: rows}``; ``encodings``: the
    ``(lo64, hi64)`` words, needed on the hidden-descriptor arches; ``rw``: a
    ``sass_sched.row_rw`` reader whose R/W tables the rows are read with (its
    ``module.activate()``), else the live ones. ``require_read``: raise
    ValueError when a row's text could not be classified (classify or the
    analytic rule's cross-check raised), which is otherwise read as opaque,
    so a caller that keeps the answer keeps none a failed reading made. This
    is the liveness ktime plans its registers on, which
    rsi_core.pristine_waiver may trust (``Program.sched_live_in``)."""
    import contextlib
    from regflow.program import Program, is_hidden_desc_arch
    if encodings is None and is_hidden_desc_arch(arch):
        return None             # (a global op reads a UR pair its text omits)
    tables =({int(addrs[k]): tuple(sorted(int(addrs[t]) for t in ts))
               for k, ts in landings.items()} if landings else None)
    act = getattr(getattr(rw, "module", None), "activate", None)
    with act() if act is not None else contextlib.nullcontext():
        prog = Program(list(texts), list(addrs), arch=arch,
                       branch_targets=tables, encodings=encodings)
        if require_read and any(x.failed for x in prog.insts):
            raise ValueError("a row's text could not be classified")
        live = Liveness(prog)
    if live.unresolved:
        return None
    return LiveNames(live.live_in)


class LiveNames(collections.abc.Sequence):
    """live_in_names' answer: ``names[i]`` is ``frozenset(names_of(rows[i]))``, row i's live-in
    register names, made when the row is first asked. Its reader asks a few rows (the pristine
    waiver), and a set for every row costs the most where rows hardly repeat a live set: 68,772
    distinct over 81,832 rows took 572 MiB. Rows of one live set share its frozenset (the largest
    pool kernel holds 348 sets over its 112,496 rows), and each set is the union of per-byte name
    sets kept by (byte position, byte value), because rows still share most bytes.

    The rows' bits are copied in as a tuple of ints and every unit's name is taken when the answer
    is built, so a row's names rest on nothing outside the answer, and the row answers the same
    whenever it is asked. A bit outside the unit space, which Liveness never sets, is an
    IndexError when its row is asked. The answer compares equal to any sequence of the same sets,
    as the list it replaces did."""

    __slots__ = ("_rows", "_unit_names", "_sets", "_byte_names")

    def __init__(self, rows):
        self._rows = tuple(rows)
        self._unit_names = tuple(name_of(unit) for unit in range(N_UNITS))
        self._sets = {}             # a row's bits -> its names, for the values asked so far
        self._byte_names = {}       # (byte position, byte value) -> its names

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._names(bits) for bits in self._rows[i]]
        return self._names(self._rows[i])

    def __eq__(self, other):
        if not isinstance(other, collections.abc.Sequence) or isinstance(other, (str, bytes)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None

    def _names(self, bits):
        names = self._sets.get(bits)
        if names is None:
            parts, unit_names = [], self._unit_names
            for at, byte in enumerate(bits.to_bytes((bits.bit_length() + 7) // 8, "little")):
                if byte:
                    part = self._byte_names.get((at, byte))
                    if part is None:
                        part = self._byte_names[at, byte] = frozenset(
                            unit_names[8 * at + k] for k in range(8) if byte >> k & 1)
                    parts.append(part)
            names = self._sets[bits] = frozenset().union(*parts)
        return names


class Web:
    __slots__ = ("id", "defs", "uses", "units", "insts", "has_entry")

    def __init__(self):
        self.id = None
        self.defs = []  # (inst, unit), real defs only
        self.uses = []  # (inst, unit)
        self.units = set()
        self.insts = set()   # real instruction indices touched
        self.has_entry = False


# pickling a slotted class caches __slotnames__ on it; cache it here, at import, so no thread can change
# Web after regflow_native's stamp takes its snapshot of the class
copyreg._slotnames(Web)


class WebLiveRows:
    """LEGACY: the web liveness as the legacy Python pass answers it, one int per row
    (bit k: web k is live), behind the questions WebLiveFlips answers without those ints."""

    def __init__(self, web_live_in, web_live_out):
        self.web_live_in, self.web_live_out = web_live_in, web_live_out

    def live_in(self, row, web):
        return bool((self.web_live_in[row] >> web) & 1)

    def live_out(self, row, web):
        return bool((self.web_live_out[row] >> web) & 1)

    def webs_in(self, row):
        return self.web_live_in[row]

    def webs_out(self, row):
        return self.web_live_out[row]

    def rows_live_in(self, webs):
        mask = 0
        for k in webs:
            mask |= 1 << k
        return {row for row, bits in enumerate(self.web_live_in) if bits & mask}

    def runs(self):
        start, prev = {}, 0
        for row, cur in enumerate(self.web_live_in):
            changed = cur ^ prev
            while changed:
                low = changed & -changed
                k = low.bit_length() - 1
                if cur & low:
                    start[k] = row
                else:
                    yield k, start.pop(k), row - 1
                changed ^= low
            prev = cur
        for k, first in start.items():
            yield k, first, len(self.web_live_in) - 1


class WebLiveFlips:
    """The web liveness as libregflow hands it back: for each row, the webs whose live-in bit
    differs from the row before (row 0 from none live), and for each block, the webs whose bit
    differs between its last row's live-in and the block's live-out. A kernel's rows hold a few
    such changes each, while a row's int holds a bit for every web of the kernel, so this takes
    a few MiB where the ints take hundreds.

    ``live_in(row, web)`` and ``live_out(row, web)`` answer one bit, ``rows_live_in(webs)`` the
    rows where any of ``webs`` is live-in, ``runs()`` every (web, first row, last row) run of
    rows a web is live into, and ``webs_in(row)`` and ``webs_out(row)`` the int that
    ``web_live_in[row]`` and ``web_live_out[row]`` were. A row is 0..n-1 and a web 0..n_webs-1:
    these methods do not check, and the views, which do, are for a caller that may be out of range.

    ``u32`` is one array('I'): the offsets of each row's changes (n + 1), of each web's rows
    (n_webs + 1) and of each block's changes (blocks + 1), then the rows' changed webs, the webs'
    changing rows and the blocks' changed webs, each ascending."""

    STRIDE = 64      # webs_in keeps every STRIDE-th row's bits and replays the rows between

    def __init__(self, u32, n, n_webs, blocks):
        self.n, self.n_webs = n, n_webs
        self._u32, self._blocks = u32, blocks
        self._last_row = {e - 1: b for b, (s, e) in enumerate(blocks) if e > s}
        self._web_at = n + 1
        self._out_at = self._web_at + n_webs + 1
        self._row_flips = self._out_at + len(blocks) + 1
        n_flips = u32[n]
        self._web_rows = self._row_flips + n_flips
        self._out_flips = self._web_rows + n_flips
        self._kept = None

    def __reduce__(self):
        return (WebLiveFlips, (self._u32, self.n, self.n_webs, self._blocks))

    def _block_flips(self, block):
        """Where ``u32`` holds the webs whose bit differs between ``block``'s last row's live-in
        and its live-out -> (start, end)."""
        u32, at = self._u32, self._out_at + block
        return self._out_flips + u32[at], self._out_flips + u32[at + 1]

    def live_in(self, row, web):
        # the web's bit starts clear and flips at each of its rows up to this one
        u32, at = self._u32, self._web_at + web
        lo, hi = self._web_rows + u32[at], self._web_rows + u32[at + 1]
        return bool((bisect.bisect_right(u32, row, lo, hi) - lo) & 1)

    def live_out(self, row, web):
        block = self._last_row.get(row)
        if block is None:
            return self.live_in(row + 1, web)
        u32 = self._u32
        lo, hi = self._block_flips(block)
        at = bisect.bisect_left(u32, web, lo, hi)
        return self.live_in(row, web) != (at < hi and u32[at] == web)

    def _runs_of(self, web):
        """[(first row, last row)] of each run of rows ``web`` is live into."""
        u32, at = self._u32, self._web_at + web
        rows = u32[self._web_rows + u32[at]:self._web_rows + u32[at + 1]].tolist()
        if len(rows) & 1:
            rows.append(self.n)
        return [(rows[j], rows[j + 1] - 1) for j in range(0, len(rows), 2)]

    def rows_live_in(self, webs):
        rows = set()
        for k in webs:
            for first, last in self._runs_of(k):
                rows.update(range(first, last + 1))
        return rows

    def runs(self):
        for k in range(self.n_webs):
            for first, last in self._runs_of(k):
                yield k, first, last

    def _flipped(self, bits, flips):
        for k in flips:
            bits[k >> 3] ^= 1 << (k & 7)
        return bits

    def _bits_in(self, row):
        """Row ``row``'s live-in webs as a bytearray of bits."""
        u32, size = self._u32, (self.n_webs + 7) // 8
        if self._kept is None:
            # every STRIDE-th row as an int, which is as long as its highest live web only
            bits, kept = bytearray(size), []
            for at in range(0, self.n, self.STRIDE):
                first = at - self.STRIDE + 1 if at else 0
                self._flipped(bits, u32[self._row_flips + u32[first]:self._row_flips + u32[at + 1]])
                kept.append(int.from_bytes(bits, "little"))
            self._kept = kept
        at = row - row % self.STRIDE
        return self._flipped(bytearray(self._kept[at // self.STRIDE].to_bytes(size, "little")),
                             u32[self._row_flips + u32[at + 1]:self._row_flips + u32[row + 1]])

    def webs_in(self, row):
        return int.from_bytes(self._bits_in(row), "little")

    def webs_out(self, row):
        block = self._last_row.get(row)
        if block is None:
            return self.webs_in(row + 1)
        lo, hi = self._block_flips(block)
        return int.from_bytes(self._flipped(self._bits_in(row), self._u32[lo:hi]), "little")


class WebLiveView(collections.abc.Sequence):
    """``web_live_in`` or ``web_live_out`` over a WebLiveFlips, read as the list of ints it was:
    it indexes, slices, iterates and compares with a list, but is no list (isinstance, +, sort).
    It keeps no ints, so each read replays up to WebLiveFlips.STRIDE rows; a reader of many rows
    asks ``Webs.live``. It pickles as itself, with its WebLiveFlips."""

    __slots__ = ("live", "out")

    def __init__(self, live, out):
        self.live, self.out = live, out

    def __len__(self):
        return self.live.n

    def __getitem__(self, row):
        n = self.live.n
        if isinstance(row, slice):
            return [self[j] for j in range(*row.indices(n))]
        row = operator.index(row)
        if row < 0:
            row += n
        if not 0 <= row < n:
            raise IndexError("list index out of range")
        return self.live.webs_out(row) if self.out else self.live.webs_in(row)

    def __eq__(self, other):
        if not isinstance(other, (list, WebLiveView)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None


class Webs:
    """Reaching-defs union-find over def nodes (inst, unit), ENTRY nodes
    (-1, unit): def_web/use_web map nodes to webs, plus ``barrier_reach``
    (values reaching a CALL/RET, whose callee may read them even when backward
    liveness calls them dead), ``poison_reach`` (values entering a
    register-touching opaque row) and the per-web liveness ``live`` (so a
    CALL's all-ones unit gen does not put every CALL in every web's region).
    ``live`` answers what regflow asks of it without one int per row (WebLiveFlips);
    ``web_live_in[i]`` and ``web_live_out[i]`` still read as those ints."""

    def __init__(self, program, cfg):
        """libregflow answers it (regflow_native); _webs_py is the Python body it follows."""
        self.program = program
        (self.webs, self.def_web, self.use_web, self.barrier_reach, self.poison_reach,
         self.web_live_in, self.web_live_out) = regflow_native.run("webs", _webs_py, program, cfg)
        # LEGACY: the legacy pass answers two lists of ints, libregflow two views of one WebLiveFlips
        self.live = (self.web_live_in.live if isinstance(self.web_live_in, WebLiveView)
                     else WebLiveRows(self.web_live_in, self.web_live_out))


def _webs_py(program, cfg):
    """LEGACY: Webs' Python body, the reference the Rust follows -> (webs, def_web,
    use_web, barrier_reach, poison_reach, web_live_in, web_live_out)."""
    insts = program.insts
    # sparse unit -> definition bits; a missing unit carries ENTRY only
    def transfer(block, incoming):
        start, end = cfg.blocks[block]
        state = dict(incoming)
        for i in range(start, end):
            inst = insts[i]
            definition = 1 << (i + 1)
            for unit in units_of(inst.writes):
                state[unit] = (definition if (inst.kill >> unit) & 1
                               else state.get(unit, 1) | definition)
        return state

    def join(incoming):
        values = [value for _source, _kind, value in incoming]
        result = {}
        for unit in set().union(*(value.keys() for value in values)):
            bits = 0
            for value in values:
                bits |= value.get(unit, 1)
            result[unit] = bits
        return result

    in_map = (run_dataflow(cfg, transfer, join, {}, direction="forward")[0]
              if program.n else {})

    parent = {}

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    def add(x):
        if x not in parent:
            parent[x] = x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            # deterministic root: smaller node wins (ENTRY < any inst)
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra

    def_nodes, use_nodes = set(), []
    fence_nodes = {}                  # fence inst -> {(def, unit)}
    for b, (s, e) in enumerate(cfg.blocks):
        state = dict(in_map[b])
        for i in range(s, e):
            inst = insts[i]
            if inst.barrier or inst.poison:
                # a value entering a CALL/RET or a register-touching opaque
                # row makes its whole web unrenameable
                here = set()
                for u, definitions in state.items():
                    here.update((d, u) for d in _definitions(definitions & ~1))
                fence_nodes[i] = here
            for u in units_of(inst.reads):
                anchor = None
                for d in _definitions(state.get(u, 1)):
                    node = (d, u)
                    add(node)
                    if anchor is None:
                        anchor = node
                    else:
                        union(anchor, node)
                use_nodes.append(((i, u), anchor))
            for u in units_of(inst.writes):
                node = (i, u)
                add(node)
                def_nodes.add(node)
                if (inst.kill >> u) & 1:
                    state[u] = 1 << (i + 1)
                else:
                    # predicated/opaque def: the merged-through value joins this web
                    for d in _definitions(state.get(u, 1)):
                        add((d, u))
                        union(node, (d, u))
                    state[u] = state.get(u, 1) | (1 << (i + 1))

    groups = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    root_pos = {}
    webs = []
    # union keeps the smaller node as root, so web ids are deterministic
    for root in sorted(groups):
        w = Web()
        for j, u in sorted(groups[root]):
            w.units.add(u)
            if j == ENTRY:
                w.has_entry = True
            elif (j, u) in def_nodes:
                w.defs.append((j, u))
                w.insts.add(j)
        w.id = len(webs)
        root_pos[root] = w.id
        webs.append(w)
    def_web = {}
    for node in def_nodes:
        def_web[node] = root_pos[find(node)]
    use_web = {}
    for (node, anchor) in use_nodes:
        k = root_pos[find(anchor)]
        use_web[node] = k
        w = webs[k]
        w.uses.append(node)
        w.units.add(node[1])
        w.insts.add(node[0])
    for w in webs:
        w.uses.sort()

    # -- web-value facts (see the Webs docstring) ---------------------------
    fence_gen = {}
    b_reach, p_reach = set(), set()
    for i, nodes in fence_nodes.items():
        m = 0
        sink = b_reach if insts[i].barrier else p_reach
        for node in sorted(nodes):
            k = root_pos[find(node)]
            sink.add(k)
            m |= 1 << k
        fence_gen[i] = m

    unit_webs = {}
    for w in webs:
        for u in w.units:
            unit_webs[u] = unit_webs.get(u, 0) | (1 << w.id)
    gen = [0] * program.n
    kill = [0] * program.n
    for i, inst in enumerate(insts):
        g = fence_gen.get(i, 0)
        for u in units_of(inst.reads):
            g |= 1 << use_web[(i, u)]
        for u in units_of(inst.writes):
            if not (inst.kill >> u) & 1:
                # predicated def: the merged-through value stays live into it
                g |= 1 << def_web[(i, u)]
        gen[i] = g
        k = 0
        for u in units_of(inst.kill):
            k |= unit_webs.get(u, 0)
        kill[i] = k

    _in, _out, web_live_in, web_live_out = _backward(cfg, gen, kill)
    return (webs, def_web, use_web, frozenset(b_reach), frozenset(p_reach),
            web_live_in, web_live_out)
