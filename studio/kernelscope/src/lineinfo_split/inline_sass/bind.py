"""Binding: one matched instance + its block body -> concrete SASS rows (docs/INLINE_SASS_CONTRACT.md §7).

Step 9: a row adopts the assembler's canonical spelling only when it differs from the user's text by
elided null operands (``IADD3 R5, R2, R4, RZ`` -> ``IADD3 R5, PT, PT, R2, R4, RZ``): the lane's readback
gate compares against the request, so the shorthand would otherwise be refused. Refusal codes: BIND_CODES.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import hashlib
import inspect
import io
import itertools
import os
import pickle
import re
import time
import weakref
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from rsi_core import serve_mode
from rsi_core.sass_text import any_branch, never_runs

from .errors import InlineSassError
from .manifest import Block
from . import arrays, cycles, force, hidden_desc, immediates, ldgsts_guard, rawword, syntax
from .bind_checks import _cfg_report, _exit_before_barrier, _static_checks, unreadable_r
from .bind_core import (BIND_CODES, _BANK_MOVERS, _DESC_AUTO, _MODES, _SCRATCH_RE, _UNIT_RE, BindResult, BlockRow,
                        _canonical_text,
                        _classify_guarded, _pool_parsers, _redge, _refuse, _render_row, _sass_rw, _signed_hex,
                        _split_live, _check_operand_widths, _sub_units, _touched_idx, _unit_class, canonical_adoptable)
from .bind_raw import (_check_raw, _fence_note, _hidden_desc_block, _hidden_desc_writes, _raw_footprint,
                       _raw_tokens, _resolve_desc)
from .syntax import BinderList, BinderSpec, ParsedRow, canonical_mode
from .. import vsass, vsass_expand

__all__ = ["BlockRow", "BindResult", "bind_instance", "BIND_CODES", "canonical_adoptable", "block_splits_warp",
           "uniform_units", "hold_beside", "spells_raw"]


# Each virtual group probes at the base of its own window; the 8 units above it are a guard no other operand
# uses, so an octet read cannot spill into the next group's window (design §5).
_ALLOC_WINDOWS = {"R": range(240, -1, -16), "UR": range(48, -1, -16)}


def _allocation_rw(text, preds=False):
    """R/UR read and write names of a pre-placement row, each virtual group probed in its own window. With
    ``preds``, P/UP names too, each virtual predicate probed on a predicate the row does not touch.

    It raises ValueError where the R/W model gives no footprint, or no probe is left. Ownership and definite
    assignment still run on the final allocation."""
    code = text.split("//")[0]
    masked = vsass.VPRED_RE.sub(lambda m: "UPT" if m[1] == "UVP" else "PT", code)
    masked = vsass.VREG_RE.sub(lambda m: "URZ" if vsass.CLASS_FILE[m[1]] == "UR" else "RZ", masked)
    mcls = _classify_guarded(_sass_rw(), masked)
    if mcls is None or mcls.unknown:
        raise ValueError("unknown or guessed allocation footprint")
    used = {"R": _touched_idx(masked, mcls, "R"), "UR": _touched_idx(masked, mcls, "UR")}
    mapped, inverse = {}, {}
    guard: Set[str] = set()
    groups = {}
    for m in vsass.VREG_RE.finditer(code):
        cls, n = m.group(1), int(m.group(2))
        size = vsass.CLASS_SIZE[cls]
        groups[(cls, n - n % size)] = size
    for (cls, base), size in sorted(groups.items()):
        kind = vsass.CLASS_FILE[cls]
        at = next((i for i in _ALLOC_WINDOWS[kind] if not used[kind].intersection(range(i, i + 16))), None)
        if at is None:
            raise ValueError("no disjoint allocation probe window")
        used[kind].update(range(at, at + 16))
        guard.update(f"{kind}{at + k}" for k in range(size, 16))
        for k in range(size):
            name, physical = f"{cls}{base+k}", f"{kind}{at+k}"
            mapped[name] = physical
            inverse[physical] = name
    if preds:
        for kind, vclass in (("P", "VP"), ("UP", "UVP")):
            spare = [f"{kind}{i}" for i in range(7) if i not in _touched_idx(masked, mcls, kind)]
            for token in sorted({m[0] for m in vsass.VPRED_RE.finditer(code) if m[1] == vclass}):
                if not spare:
                    raise ValueError("no spare predicate to probe with")
                mapped[token] = spare.pop(0)
                inverse[mapped[token]] = token
    code = vsass.VPRED_RE.sub(lambda m: mapped.get(m[0], "UPT" if m[1] == "UVP" else "PT"), code)
    code = vsass.VREG_RE.sub(lambda m: mapped[m[0]], code)
    cls = _classify_guarded(_sass_rw(), code)
    if cls is None or cls.unknown:
        raise ValueError("unknown or guessed allocation footprint")
    units = r"(?:U?R|U?P)\d+" if preds else r"(?:R|UR)\d+"
    def names(found):
        # a unit in a window's guard is a spill, never a register of the row
        return {inverse.get(u, u) for u in found if re.fullmatch(units, u) and u not in guard}
    return names(cls.reads), names(cls.writes)




def _pending_rows(lines, controls, *, successors=None):
    """The rows after which an async access of each token is still pending on some CFG path, as a bit mask: the
    token stays reserved there, until its access retires. A token is a register, a scratch name or a virtual
    predicate, the row's guard included, since two virtual predicates may share one.

    Destinations retire on W, sources on R or W; waits run before SETs, and a predicated wait proves
    nothing. A preference only: the scheduler's hazard checks still run."""
    n = len(lines)
    if successors is None:
        successors = [[j + 1] for j in range(n)]
    events, retire_masks = [], [0] * 6
    gen, kill = [0] * n, [0] * n
    for j, (text, control) in enumerate(zip(lines, controls)):
        if control is None:
            continue
        w, rd = control.get("wr_barrier", 7), control.get("rd_barrier", 7)
        if not (0 <= w < 6 or 0 <= rd < 6):
            continue
        try:
            reads, writes = _allocation_rw(text, preds=True)
        except ValueError:
            # A preference must not invent a footprint: use the conservative union.
            rs, urs = vsass.parse_registers(text)
            reads = {f"R{x}" for x in rs} | {f"UR{x}" for x in urs}
            for m in vsass.VREG_RE.finditer(text.split("//")[0]):
                cls, num = m[1], int(m[2])
                width = vsass.CLASS_SIZE[cls]
                reads.update(f"{cls}{k}" for k in range(num//width*width, num//width*width+width))
            reads.update(m[0] for m in vsass.VPRED_RE.finditer(text.split("//")[0]))
            writes = reads
        for tokens, bars in [(reads, {x for x in (w, rd) if 0 <= x < 6}),
                             (writes, {w} if 0 <= w < 6 else set())]:
            if not tokens or not bars:
                continue
            bit = 1 << len(events)
            events.append(tokens)
            gen[j] |= bit
            for bar in bars:
                retire_masks[bar] |= bit
    for j, (text, control) in enumerate(zip(lines, controls)):
        guard = text.split(None, 1)[0] if text.lstrip().startswith("@") else None
        if control is not None and guard in (None, "@PT", "@UPT"):
            for bar in range(6):
                if control.get("wait_mask", 0) & (1 << bar):
                    kill[j] |= retire_masks[bar]
    incoming, outgoing = [0] * n, [0] * n
    visited, queued = set(), {0} if n else set()
    work = deque(queued)
    while work:
        j = work.popleft()
        queued.remove(j)
        value = (incoming[j] & ~kill[j]) | gen[j]
        first = j not in visited
        visited.add(j)
        if not first and value == outgoing[j]:
            continue
        outgoing[j] = value
        for nxt in successors[j]:
            if nxt == n:
                continue
            new = incoming[nxt] | value
            if new != incoming[nxt] or nxt not in visited:
                incoming[nxt] = new
                if nxt not in queued:
                    queued.add(nxt)
                    work.append(nxt)
    # An event is pending after each row whose outgoing set holds it. An unconditional wait permits reuse ON
    # that row, before its SET.
    rows: Dict[str, int] = {}
    for j in range(n):
        bits = outgoing[j]
        while bits:
            bit = bits & -bits
            bits ^= bit
            for token in events[bit.bit_length() - 1]:
                rows[token] = rows.get(token, 0) | 1 << j
    return rows


def _live_rows(lines: List[str], successors: List[List[int]]) -> Dict[str, int]:
    """Each scratch token's busy rows as a bit mask over ``lines``: the rows it is live into or out of on the
    block's own CFG (``successors``, where ``len(lines)`` is the block's end), and the rows that name it.

    A token is live from each row that may read it back to the rows that surely write it. Those are the
    unguarded rows the R/W model says write it, the writes bind_checks.check_scratch counts as definite, which
    refuses a read that no such write reaches on every path. A row whose footprint the model cannot give with
    the names in place reads and writes every name on it and kills none, and a row that moves a predicate bank
    reads every virtual predicate. So no token counts as dead while a row may still read it. A token is busy
    only on rows that one of its writes reaches, because before them it holds no value of its own (a read
    under the guard of the write before it is live back to the block's first row otherwise).

    A row that reads its sources late (the scheduler's ``barrier_rules.reads_late``, such as a guarded UTMALDG)
    may read them after later rows have issued, and without a read scoreboard no wait covers that. So a virtual
    predicate such a row names stays busy to the block's end, as every virtual predicate did before the reported case.

    Two tokens whose rows never meet can share a register: a loop's temporary and a later one, and the names
    of two ways of a branch that do not rejoin inside the block, such as two roles behind one dispatch. A name
    that is live across a branch is live on every way that may read it, so it keeps its one register there."""
    n = len(lines)
    bit_of: Dict[str, int] = {}

    def bits(tokens) -> int:
        out = 0
        for token in tokens:
            out |= 1 << bit_of.setdefault(vsass.canonical_token(token), len(bit_of))
        return out

    reads_late = _redge().stall_mods()["barrier_rules"].reads_late
    use, kill, may_write, named, bank_rows, late = [0] * n, [0] * n, [0] * n, [0] * n, [], 0
    for j, text in enumerate(lines):
        code = text.split("//")[0]
        groups = {f"{m[1]}{k}" for m in vsass.VREG_RE.finditer(code)
                  for k in _group_members(m[1], int(m[2]))}
        preds = {m[0] for m in vsass.VPRED_RE.finditer(code)}
        words = code.split()
        guard = words[0] if words and words[0].startswith("@") else None
        opcode = words[1 if guard else 0:][:1]
        if opcode and opcode[0].split(".")[0] in _BANK_MOVERS:
            bank_rows.append(j)
        if opcode and reads_late(opcode[0].split(".")[0], " ".join(words[1 if guard else 0:])):
            late |= bits(preds)
        if not groups and not preds:
            continue
        try:
            reads, writes = _allocation_rw(text, preds=True)
            scratch = lambda found: {t for t in found if _SCRATCH_RE.match(t)}  # noqa: E731
            reads, writes = scratch(reads), scratch(writes)
            surely = writes if guard in (None, "@PT", "@UPT") else set()
        except ValueError:
            reads = writes = groups | preds
            surely = set()
        use[j], kill[j], may_write[j] = bits(reads), bits(surely), bits(writes)
        named[j] = use[j] | may_write[j] | bits(preds) | bits(m[0] for m in vsass.VREG_RE.finditer(code))
    every_pred = bits(t for t in list(bit_of) if vsass.VPRED_RE.fullmatch(t))
    for j in bank_rows:
        use[j] |= every_pred
        kill[j] &= ~every_pred
    before: List[List[int]] = [[] for _ in range(n)]
    for j, after in enumerate(successors):
        for s in after:
            if s < n:
                before[s].append(j)
    live_in = [0] * n
    work, queued = deque(range(n - 1, -1, -1)), set(range(n))
    while work:
        j = work.popleft()
        queued.discard(j)
        out = 0
        for s in successors[j]:
            if s < n:
                out |= live_in[s]
        new = use[j] | (out & ~kill[j])
        if new != live_in[j]:
            live_in[j] = new
            for p in before[j]:
                if p not in queued:
                    queued.add(p)
                    work.append(p)
    # written[j]: the tokens some row on a way into row j may have written
    written = [0] * n
    work, queued = deque(range(n)), set(range(n))
    while work:
        j = work.popleft()
        queued.discard(j)
        out = written[j] | may_write[j]
        for s in successors[j]:
            if s < n and out & ~written[s]:
                written[s] |= out
                if s not in queued:
                    queued.add(s)
                    work.append(s)
    tokens = sorted(bit_of, key=bit_of.get)
    rows = dict.fromkeys(tokens, 0)
    for j in range(n):
        busy = (live_in[j] & written[j]) | named[j]     # a token live out of a row that writes it is named there
        while busy:
            low = busy & -busy
            busy ^= low
            rows[tokens[low.bit_length() - 1]] |= 1 << j
    for k, token in enumerate(tokens):
        if late >> k & 1 and rows[token]:
            rows[token] |= (1 << n) - (rows[token] & -rows[token])      # from its first row to the block's end
    return rows


def _group_members(cls: str, n: int) -> range:
    """The flat numbers of every member of the group that scratch token ``cls`` ``n`` belongs to."""
    size = vsass.CLASS_SIZE[cls]
    return range(n - n % size, n - n % size + size)


def _entry_copies(inst, who: str) -> List[Tuple[str, str, str, str]]:
    """Inout entry->exit copies (MOV/UMOV), ordered so no copy clobbers a later copy's source."""
    pending: List[Tuple[str, str, str]] = []
    for name, bv in inst.binders.items():
        if bv.entry_regs is None:
            continue
        for dst, src in zip(bv.regs, bv.entry_regs):
            if dst == src:
                continue
            if dst in ("RZ", "URZ"):
                continue               # a write to RZ vanishes; nothing to copy
            others = sorted(o for o, obv in inst.binders.items() if o != name and dst in obv.regs)
            if others:
                raise _refuse(
                    "prefix_copy_clobbers",
                    f"{who}: the inout entry copy for '{name}' writes {dst}, but binder(s) "
                    f"{', '.join(others)} own {dst} in this instance (ptxas aliasing); the "
                    "copy would overwrite a value the block still reads. The fix: rebuild; "
                    "if it persists, make the aliased variables distinct",
                    binder=name, unit=dst, owners=others)
            pending.append((dst, src, name))
    ordered: List[Tuple[str, str, str, str]] = []
    while pending:
        srcs = {s for _d, s, _b in pending}
        pick = next(((d, s, b) for d, s, b in pending if d not in srcs), None)
        if pick is None:
            raise _refuse(
                "prefix_copy_cycle",
                f"{who}: the inout entry->exit copies form a swap cycle "
                f"({', '.join('%s<-%s' % (d, s) for d, s, _ in pending)}); no MOV order "
                "is safe. The fix: rebuild; if it persists, report the kernel shape",
                copies=[[d, s, b] for d, s, b in pending])
        d, s, b = pick
        d_cls, s_cls = _unit_class(d), _unit_class(s)
        if d_cls not in ("R", "UR") or s_cls != d_cls:
            raise _refuse(
                "prefix_copy_class",
                f"{who}: the inout entry copy for '{b}' pairs {d} with {s}; a copy needs two R units "
                "(MOV) or two UR units (UMOV). The fix: rebuild; if it persists, report the kernel shape",
                binder=b, dest=d, src=s)
        ordered.append(("UMOV" if d_cls == "UR" else "MOV", d, s, b))
        pending.remove(pick)
    return ordered


def bind_instance(*args, **kwargs) -> "BindResult":
    """Bind under the shared-tier lock for the whole call: every classify reads sass_rw's one set of module
    globals, so another thread loading a second arch mid-bind would swap the R/W model (RLock: nests).

    A bind whose every input equals an earlier one's returns a copy of that bind's result and replays its force
    records (_reuse_parts says what the inputs are)."""
    from .regflow_edge import TIER_LOCK
    call = _BIND_SIGNATURE.bind(*args, **kwargs)
    call.apply_defaults()
    block = call.arguments["block"]
    with TIER_LOCK, force.in_block(getattr(block, "id", None)):
        try:
            t0 = time.perf_counter()
            parts, assembler = _reuse_parts(**call.arguments)
            kept = _REUSED.hit(parts + (_sass_rw().rw_generation(),)) if parts is not None else None
            if kept is not None and kept[0] is assembler and _schema_unchanged(assembler):
                result, records = copy.deepcopy(kept[1:])
                _add_records(records)
                ms = round((time.perf_counter() - t0) * 1e3, 3)
                result.report["timings_ms"] = {"reused": ms, "total": ms}
                return result
            with _own_records() as records:
                result = _bind_instance_locked(*call.args, **call.kwargs)
            if parts is not None and _widths_held(call.arguments["arch"], parts):
                # keyed on the R/W generation the bind left, which a later lookup sees
                _REUSED.put(parts + (_sass_rw().rw_generation(),),
                            (assembler, copy.deepcopy(result), copy.deepcopy(records)), max_items=REUSE_MAX)
            return result
        except InlineSassError as exc:
            exc.detail.setdefault("block", getattr(block, "id", None))
            raise


# ── reusing a bind ──
# A patch that leaves a block alone binds it again with the same inputs (18 of the 24 binds of each patch on a
# six-kernel build, about 1.8 s a patch). The key holds everything a bind reads besides the code itself:
#   - the block and the instance (its facts, binders and function rows) by their pickled bytes, and the other
#     arguments. The whole function's regflow program and liveness, which every instance of the function shares,
#     go in by object, as a token each (_inputs_digest);
#   - the R/W model: the sass_rw module and its generation (the generation the bind leaves is the one kept, so
#     a bind after another arch's load binds afresh);
#   - the process environment (sass_rw reads its knobs live), whether nvdisasm may run (a raw word decodes
#     through it), and the stat of the schema file the operand widths come from (widths.kind_index);
#   - the force context's whole coverage (a check may record for another block), and whether this is the forced
#     re-run;
#   - the assembler check: its code and the assembler it runs, by identity. The driver's check says which
#     assembler that is as ``.assembler``, a promise that its verdicts depend on nothing but that assembler and
#     the texts, and a reuse first asks the assembler whether its schema files still hold the bytes it read
#     (_schema_unchanged).
# Whatever cannot be keyed binds afresh: an input that does not pickle, an argument that is no string, a check
# with no ``.assembler`` (a test's own), or a widths schema changed within the racy window; and a bind during which
# the widths schema's stamp changed is not kept (_widths_held). Only a bind that returned is kept, so a refusal
# is always computed, and a reused report's timings_ms are the reuse's own. Kept in this process, newest last,
# under TIER_LOCK; a table of visitors' rows, so a guest build's worker drops what goes unused (serve_mode.LastUse).
REUSE_MAX = 128


def _tier_lock():
    from .regflow_edge import TIER_LOCK
    return TIER_LOCK


_REUSED = serve_mode.LastUse(lock=_tier_lock)


def reuse_clear() -> None:
    """Forget every kept bind (a test that changes the binder's code or tables between binds)."""
    with _tier_lock():
        _REUSED.clear()


def _schema_unchanged(assembler) -> bool:
    """Whether the assembler's schema files hold the bytes it read: its own settle check, one stat a file.
    A refusal, or an assembler with no such check, means bind afresh, which meets the refusal itself."""
    settle = getattr(assembler, "_settle", None)
    if settle is None or getattr(assembler, "schema_changed", False):
        return False
    try:
        settle()
    except Exception:  # noqa: BLE001 -- the fresh bind raises it the usual way
        return False
    return True


def _widths_schema_stamp(arch: str):
    """The schema file widths.kind_index reads, as (real path, stat signature), or None with no schema (it rereads on
    a change)."""
    from .widths import schema_stamp
    return schema_stamp(arch)


def _widths_held(arch: str, parts) -> bool:
    """Whether the widths schema still has the stamp ``parts`` was keyed on. The bind reads the schema again
    through widths.kind_index, which resolves its path anew, so a schema rewritten or swapped during the bind (a
    link switched to another file included) leaves a bind that is not kept."""
    try:
        return _widths_schema_stamp(arch) == parts[_SCHEMA_PART]
    except Exception:  # noqa: BLE001 -- a schema unread now is never compared
        return False


# A token for each regflow Program and Liveness object, by the object itself: a number no other object of this
# process is given. regflow_edge._function_flow builds both whole (its writes to the rows' read sets happen before it
# returns) and nothing writes them afterwards, so the same object means the same content, and a rebuilt function is a
# new object with a new token. Hashing their content instead cost about 0.2 s of a cold patch's bind on
# mxchain_lab_epi, and it would buy no reuse: an edited function's rows differ anyway, and the kept binds live in
# this process, where an unchanged function's match (and so its flow) is the one object.
_FLOW_TOKENS: "weakref.WeakKeyDictionary[Any, bytes]" = weakref.WeakKeyDictionary()
_NEXT_TOKEN = itertools.count()


def _flow_token(obj) -> bytes:
    """The object's token; one that takes no weak reference (a test's stand-in) is keyed by its content instead."""
    try:
        token = _FLOW_TOKENS.get(obj)
    except TypeError:
        return hashlib.sha256(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)).digest()
    if token is None:
        token = b"flow object %d" % next(_NEXT_TOKEN)
        _FLOW_TOKENS[obj] = token
    return token


class _KeyPickler(pickle.Pickler):
    """Pickles as pickle.dumps does, but writes each of the given objects as its token."""

    def __init__(self, file, flow):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.flow = {id(obj): obj for obj in flow}

    def persistent_id(self, obj):
        return _flow_token(obj) if id(obj) in self.flow else None


def _inputs_digest(block, inst) -> bytes:
    """sha256 of the pickled (block, instance), with the instance's program and liveness as their tokens. Pickled whole
    for every bind, as every instance of a function shares them, they made each key cost 21.7 ms on mxchain_lab_epi.
    Called under TIER_LOCK, which guards _FLOW_TOKENS."""
    facts = getattr(inst, "facts", None)
    flow = [x for x in (getattr(facts, "program", None), getattr(facts, "liveness", None)) if x is not None]
    buf = io.BytesIO()
    _KeyPickler(buf, flow).dump((block, inst))
    return hashlib.sha256(buf.getvalue()).digest()


_SCHEMA_PART = 8    # the widths schema's stamp, in the key _reuse_parts returns


def _reuse_parts(block, inst, *, arch, mode, assembler_check=None, on_pressure="auto", raw_in_function=False):
    """(the key less the R/W generation, the assembler) of a bind, or (None, None) when it cannot be keyed."""
    from rsi_core import nvdisasm, treewalk
    assembler = getattr(assembler_check, "assembler", None)
    code = getattr(assembler_check, "__code__", None)
    if assembler is None or code is None or not all(isinstance(a, str) for a in (arch, mode, on_pressure)):
        return None, None
    try:
        inputs = _inputs_digest(block, inst)
        schema = _widths_schema_stamp(arch)
        settled = schema is None or treewalk.is_settled(schema[1])
    except Exception:  # noqa: BLE001 -- an input with no plain bytes, or a schema unread, is never compared
        return None, None
    if not settled:
        # changed within the racy window, where a same-size rewrite in the same clock tick keeps the stamp, as
        # widths.kind_index reads past its own memo then (rsi_core.identity's guard, RACY_NS)
        return None, None
    environment = repr(sorted(os.environ.items())).encode()
    ctx = force.current()
    coverage = None if ctx is None else (ctx.build, frozenset(ctx.blocks))
    return ((inputs, arch, mode, on_pressure, bool(raw_in_function), _sass_rw(),
             hashlib.sha256(environment).digest(), nvdisasm.runs_refused(), schema, coverage, force.running(),
             code), assembler)


@contextlib.contextmanager
def _own_records():
    """The force records the bind makes, collected apart and then added to the build's as force.allow would
    have added them, so a reuse can replay exactly these."""
    ctx = force.current()
    mine: List[Dict[str, Any]] = []
    if ctx is None:
        yield mine
        return
    outer, ctx.records = ctx.records, mine
    try:
        yield mine
    finally:
        ctx.records = outer
        _add_records(mine)


def _add_records(records: List[Dict[str, Any]]) -> None:
    """Add each record unless the build has one with its code and message (force.allow's rule)."""
    ctx = force.current()
    if ctx is None:
        return
    for rec in records:
        if all((r["code"], r["message"]) != (rec["code"], rec["message"]) for r in ctx.records):
            ctx.records.append(rec)


# auto: try strict, then raise the register count (reported). strict: never raise it (occupancy held
# fixed). grow: raise it without trying strict; diagnostic only.
ON_PRESSURE = ("auto", "strict", "grow")


def _instance_facts(inst, arch: str, mode: str, who: str):
    mode = canonical_mode(mode)
    if mode not in _MODES:
        raise _refuse(
            "sched_mode",
            f"{who}: mode {mode!r} is not a binding mode; use one of "
            f"{', '.join(_MODES)} (ultra/risky are env postures of sass_sched)",
            mode=mode)
    facts = inst.facts
    if facts is None:
        raise _refuse(
            "unavailable",
            f"{who}: the instance has no regflow facts (matched with regflow=False); "
            "binding needs the free sets. The fix: match with regflow=True")
    if facts.arch != arch:
        raise _refuse(
            "arch_mismatch",
            f"{who}: arch {arch!r} does not match the instance's facts ({facts.arch!r}); the "
            "free sets would be wrong. The fix: pass the arch the cubin was matched with",
            arch=arch, facts_arch=facts.arch)
    return facts


def _parse_block(block: Block, arch: str, who: str, warnings: List[str]):
    """The body as block-CFG rows: raw words decoded, the LDGSTS guard (docs/INLINE_SASS.md §21) inserted as
    ordinary rows, labels resolved (D21). Returns (cfg, raw_block, guard_ids, guard_lines)."""
    bl = BinderList(binders=[
        BinderSpec(role=b.role, name=b.name, width=b.width, suffix=None,
                   expr=b.expr, declared=b.declared, text=b.name,
                   array=None if b.array is None else syntax.ArraySpec(**b.array))
        for b in block.binders])
    body_all = syntax.parse_body(block.body, binders=bl, where=who)
    raw_block = rawword.has_words(body_all)
    if raw_block:
        want = (block.options or {}).get("arch")
        if want is None or rawword.canonical_arch(want) != rawword.canonical_arch(arch):
            raise _refuse(
                "raw_arch_mismatch",
                f"{who}: the block's raw words are written for {want!r}, and this build is "
                f"for {arch!r}; the same bits decode differently on each arch. The fix: "
                f"build for {want}, or rewrite the words for {arch} and change arch(...)",
                arch=arch, block_arch=want)
        body_all = rawword.resolve_rows(body_all, arch, where=who)
        for r in body_all:
            if r.word is not None and r.pasted and \
                    " ".join(r.pasted.split()) != " ".join(r.text.split()):
                warnings.append(
                    f"{who}: line {r.line}: the pasted text says {r.pasted!r}, and the word "
                    f"decodes to {r.text!r}; the word ships, the pasted text is ignored")
    if _redge().is_hidden_desc_arch(arch):
        # sm_80/89: a global-memory row written plain (as nvdisasm prints it there) means the function's
        # descriptor, as desc[AUTO] does; the row rules refuse here, before anything is placed (§22)
        body_all = hidden_desc.spell_rows(body_all, arch, who)
    # cycles(t): the timing rows are ordinary rows around the body (cycles.py)
    body_all = cycles.wrap_rows(block, body_all, bl, who, warnings)
    guarded, guard_rows = ldgsts_guard.insert(body_all)
    if guard_rows and (block.options or {}).get("no_ldgsts_guard"):
        # the author's removal refuses unless forced; then only the inserted rows drop
        n = len(guard_rows) // ldgsts_guard.COUNT
        force.check(_refuse(
            "ldgsts_guard_removed",
            f"{who}: no_ldgsts_guard drops the LDGSTS guard before {n} LDGSTS row(s) (line(s) "
            f"{', '.join(str(guard_rows[k].line) for k in range(0, len(guard_rows), ldgsts_guard.COUNT))}): "
            f"without ptxas's three {ldgsts_guard.FILLER_TEXT} rows an earlier shared-memory "
            "store to the same address can land over the copy. The fix: drop no_ldgsts_guard, "
            "or build with force to ship the rows unguarded",
            line=guard_rows[0].line))
        dropped = {id(r) for r in guard_rows}
        guard_rows = []
        body_all = [r for r in guarded if id(r) not in dropped]
    else:
        body_all = guarded
    guard_lines = [guard_rows[k].line for k in range(0, len(guard_rows), ldgsts_guard.COUNT)]
    for n in guard_lines:
        warnings.append(
            f"{who}: inserted the LDGSTS guard before line {n}: three {ldgsts_guard.FILLER_SPAN} "
            f"{ldgsts_guard.FILLER_TEXT} rows, as ptxas emits them; without them an earlier "
            "shared-memory store to the same address can land over the copy")
    # branch targets become per-instance displacements, so no label name reaches the recipe
    cfg = syntax.block_cfg(body_all, where=who)
    return cfg, raw_block, {id(r) for r in guard_rows}, guard_lines


def _cfg_warnings(cfg: "syntax.BlockCfg", who: str) -> List[str]:
    out: List[str] = []
    body_rows = cfg.insns
    bar_warn = _exit_before_barrier(cfg)
    if bar_warn is not None:
        e, b = bar_warn
        out.append(
            f"{who}: the EXIT on line {body_rows[e].line} can fire before the {body_rows[b].opcode} "
            f"on line {body_rows[b].line} (a path reaches the EXIT without passing the barrier). The "
            "threads that stay then wait at the barrier with ones that left: as with CUDA's early "
            "return before __syncthreads(), the EXIT's condition must be the same for the whole CTA")
    # B0-B15 are warp state (KNOWN_DEFECTS D107): a BMOV is allowed but warned about.
    for r in body_rows:
        if (r.opcode or "").split(".", 1)[0] == "BMOV":
            out.append(
                f"{who}: line {r.line}: {r.opcode} touches a convergence barrier register (B0-B15). "
                "Those are warp state, not per-thread: a write changes where every thread of the warp "
                "resumes at a BSYNC on that register, including threads on other paths. Nothing here "
                "checks that; make sure no BSSY region of that register is live across the block")
    return out


def _unit_map(block: Block, inst, who: str) -> Dict[str, Tuple[str, ...]]:
    """Each binder's units by name; an array's under each element's or group's name (docs/INLINE_SASS.md §26)."""
    unit_map: Dict[str, Tuple[str, ...]] = {}
    shapes = getattr(inst, "arrays", None) or {}
    for b in block.binders:
        shape = shapes.get(b.name) if b.array is not None else None
        for name in (shape.unit_names() if shape is not None else (b.name,)):
            bv = inst.binders.get(name)
            if bv is None:
                raise _refuse(
                    "binder_unbound",
                    f"{who}: binder '{name}' has no matched registers in this instance. The "
                    "fix: rebuild; the manifest and the match must come from the same build",
                    binder=name)
            unit_map[name] = tuple(bv.regs)
    return unit_map


def _materialize_desc(body_rows: List[ParsedRow], inst, ur_pool: Set[int], arch: str, who: str,
                      prefix: List[BlockRow]):
    """desc[AUTO]'s descriptor: a resolved UR pair, or a virtual UD pair vsass places with the other uniform
    groups (design §5), held to the block's end; a materializing load joins ``prefix``. Returns
    (desc_ur, materialized, desc_pair, desc_tok)."""
    if not any(r.has_desc_auto for r in body_rows):
        return None, False, set(), None
    raw_ur = {int(t[2:]) for r in body_rows for t in r.raw_regs if t.startswith("UR")}
    # past every numbered UD pair (a named one is no number to count past)
    udv = [int(m.group(2)) for r in body_rows for m in vsass.VREG_RE.finditer(r.text)
           if vsass.VREG_ALIASES.get(m.group(1), m.group(1)) == "UD" and int(m.group(2)) // 2 < vsass.NAMED_BASE]
    desc_tok: Optional[str] = f"UD{(max(udv) // 2 + 1) * 2 if udv else 0}"
    desc_ur, materialized, dtext = _resolve_desc(inst, ur_pool, who, avoid=raw_ur, arch=arch, token=desc_tok)
    desc_pair: Set[str] = set()
    if desc_ur is not None:
        desc_pair = {f"UR{desc_ur}", f"UR{desc_ur + 1}"}
        desc_tok = None
    # desc_tok is numbered past the spelled UDV tokens, but an interpolated UDV{expr} could become it
    if desc_tok is not None and any(
            re.search(r"(?<![\w$.])(?:UDV|UD)\{", r.text) for r in body_rows):
        raise _refuse(
            "syntax",
            f"{who}: desc[AUTO] loads its descriptor into a virtual UD pair, and this block also names "
            f"a UD pair by an interpolated number (UD{{...}}), which could be the same pair. The fix: "
            "write that UD pair's number literally (e.g. UD2), or pass the descriptor through a binder",
            shown=True)
    if dtext is not None:
        # sm_80/89: the text never names the descriptor a global-memory op reads there, so the load is
        # pinned to keep its readers away (hidden_desc.pin, 4 on sm_80; the spacing is checked after apply)
        pin = hidden_desc.pin(arch) if _redge().is_hidden_desc_arch(arch) else None
        prefix.append(BlockRow(text=dtext, control=pin, source_line=None, note="desc materialize"))
    return desc_ur, materialized, desc_pair, desc_tok


def _render_body(cfg: "syntax.BlockCfg", unit_map, inst, facts, who: str, warnings: List[str],
                 desc_text: Optional[str]) -> Tuple[List[str], Dict[str, int]]:
    """Each row on its binders' units, a branch label as a row displacement. Returns the rows and the '!'
    releases (unit -> body-row index of the ! row)."""
    releases: Dict[str, int] = {}

    def on_release(row_idx: int, row: ParsedRow):
        def cb(kind, name, touched):
            if kind != "!":
                return
            for u in touched:
                if u in ("RZ", "URZ"):
                    warnings.append(
                        f"{who}: '!' on '{name}' frees nothing: the binder "
                        "folded to the zero register in this instance")
                    continue
                if _unit_class(u) not in ("R", "UR"):
                    raise _refuse(
                        "release_class",
                        f"{who}: row {row_idx} releases {u} ('!' on '{name}'), but the release "
                        "timeline tracks R and UR units only in v1. The fix: drop the '!'",
                        line=row.line, unit=u, binder=name)
                other = [o for o in inst.binders if o != name and u in inst.binders[o].regs]
                if other:
                    raise _refuse(
                        "release_aliased",
                        f"{who}: row {row_idx} releases {u} ('!' on '{name}'), but "
                        f"binder(s) {', '.join(other)} share that register (ptxas "
                        "aliasing); they still read it. The fix: drop the '!'",
                        line=row.line, unit=u, binder=name, aliases=other)
                if u in facts.live_in_after:
                    raise _refuse(
                        "release_live_out",
                        f"{who}: row {row_idx} releases {u} ('!' on '{name}'), but {u} is "
                        "live after the region (the CUDA code still reads the variable). "
                        "The fix: drop the '!', or stop using the variable after the block",
                        line=row.line, unit=u, binder=name)
                releases.setdefault(u, row_idx)
        return cb

    rendered: List[str] = []
    for j, row in enumerate(cfg.insns):
        txt = _render_row(row, unit_map, who, on_ref=on_release(j, row), arrays=getattr(inst, "arrays", None))
        if row.has_desc_auto:
            txt = txt.replace(_DESC_AUTO, desc_text)
        if row.branch_target is not None:
            # Position-independent within the inserted run; a label on the last row is ordinal n. The
            # condition operands before it (`BRA.U !UP0, L`) stay.
            disp = (cfg.branch_ord[j] - j) * 16
            label = row.branch_target
            if not txt.endswith(label):
                raise _refuse(
                    "syntax", f"{who}: row {j} ({syntax._source_row(row)!r}) does not end in "
                    f"its label '{label}'; the branch cannot be rendered",
                    line=row.line, shown=True)
            txt = txt[:len(txt) - len(label)] + _signed_hex(disp)
        rendered.append(txt)
    return rendered, releases


#: a replayed input load's note; ``input constant load (y)`` names the binder it loads for
INPUT_LOAD_NOTE = "input constant load"


_LOAD_DEST_RE = re.compile(r"(U?R)(\d+)$")


def _input_load_note(text: str, inst) -> str:
    """The note of a replayed input load: it names the in or inout binder whose registers the load
    writes, so patch._rows_of tags the row with that binder's line (contract §13 D7). A load that fills
    two binders' registers (an LDC.64 across R4 and R5) names neither, and takes the block's anchor."""
    ops = text.split(None, 1)
    if ops and ops[0].startswith("@"):
        ops = ops[1].split(None, 1) if len(ops) > 1 else []
    opcode = ops[0] if ops else ""
    dest = ops[1].split(",", 1)[0].strip() if len(ops) > 1 else ""
    m = _LOAD_DEST_RE.match(dest)
    width = 4 if ".128" in opcode else 2 if ".64" in opcode else 1
    written = {f"{m.group(1)}{int(m.group(2)) + k}" for k in range(width)} if m else {dest}
    names = [name for name, bv in inst.binders.items()
             if bv.role in ("in", "inout") and written & set(bv.entry_regs or bv.regs)]
    return f"{INPUT_LOAD_NOTE} ({names[0]})" if len(names) == 1 else INPUT_LOAD_NOTE


def _used_input_loads(prefix: List[BlockRow], rendered: List[str], facts, foot, who: str) -> List[BlockRow]:
    """A marker mentions every declared input; keep only the loads something reads, earliest consumer first
    so a long-lived input does not take its only clean scoreboard. The entry copies follow."""
    used_r, used_ur, _, _ = _split_live(set(facts.live_in_after))
    try:
        copies = [p for p in prefix if not p.note.startswith(INPUT_LOAD_NOTE)]
        uses = [foot(text)[:2] for text in [p.text for p in copies] + rendered]
        for rs, urs in uses:
            used_r.update(rs)
            used_ur.update(urs)
        loads = [p for p in prefix if p.note.startswith(INPUT_LOAD_NOTE)
                 and any(a & b for a, b in zip(foot(p.text)[:2], (used_r, used_ur)))]

        def first_use(p):
            dest = foot(p.text)[:2]
            return next((i for i, use in enumerate(uses) if any(a & b for a, b in zip(dest, use))), len(uses))
        return sorted(loads, key=first_use) + copies
    except vsass.VsassError as e:
        raise _refuse("vsass", f"{who}: {e}", shown=True) from None


def _vsass_refusal(e: "vsass.VsassError", facts, desc_tok: Optional[str], who: str, *,
                   line: Optional[int] = None, grow: Optional[str] = None, anywhere: bool = False,
                   to_end: bool = False) -> InlineSassError:
    """``grow``: "tried" (the last placement could grow R) or "helps" (growth would place the dry R name).
    ``anywhere``: the same allocation binds with nothing outside the block held, so a move of the block can help.
    ``to_end``: a branch of the block may split the warp, so each uniform name is held to the block's end
    (``_split_hold``), and a dry UP pool says so."""
    # the width rules and uniform pressure carry their own code (design §4-§5)
    code = e.code or ("scratch_pool_dry" if str(e).startswith("no ")
                      else "vsass")
    # a dry pool names a CALL or a row after the block that regflow counts as reading every register
    # (INLINE_SASS_CALLS.md §1)
    note = _fence_note(facts) if code in ("scratch_pool_dry", "uniform_pressure") else ""
    msg = str(e)
    dry = dict(getattr(e, "detail", None) or {})
    mine = dry.pop("caller_held", 0)
    if desc_tok:
        # the materialized descriptor pair is bind's, not the user's (`UDV1.y` included): named and counted apart
        pair = re.compile(r"\b%s(?:\.y)?\b" % re.escape(vsass.show(desc_tok)))
        msg = pair.sub("the desc[AUTO] descriptor pair", msg)
        if dry.get("class") == "UR":
            dry.update(desc_held=mine, held=dry["held"] - mine, asked=dry["asked"] - 2)
            if pair.fullmatch(dry["name"]):
                dry["name"] = "the desc[AUTO] descriptor pair"
    line = line or getattr(e, "line", None)
    if dry.get("class") in ("R", "UR", "P", "UP"):
        # of the units not free at the name's row, those live across the block, held by a binder or held for an
        # earlier row's late read
        unit = re.compile(rf"{dry['class']}\d+")
        free = set(dry.pop("free_units", ()))
        bound = {u for u in facts.bound_units if unit.fullmatch(u)} - free
        live = {u for u in facts.live_in_lo | facts.live_in_after if unit.fullmatch(u)} - bound - free
        late = {u for u in getattr(facts, "late_held", None) or () if unit.fullmatch(u)} - bound - free - live
        diverged = {u for u in {*(getattr(facts, "diverged_uniform", None) or ()),
                                *(getattr(facts, "beside_held", None) or ())} if unit.fullmatch(u)} \
            - bound - free - live - late
        dry.update(live_across=len(live), anywhere=anywhere, **({"late": len(late)} if late else {}),
                   **({"diverged": len(diverged)} if diverged else {}))
        if to_end and dry["class"] == "UP":
            dry["to_end"] = True
        if dry["class"] in ("R", "UR"):  # a predicate is never bound
            dry.update(binders=len(bound))
        if dry["class"] == "R":
            dry["regcount"] = facts.regcount
            # in a function that names registers past its count (USETMAXREG), where every place free for the name is
            # followed by a register the block may not read, growth is not offered: a grown place may be followed by a
            # register the function names too, and the read check refuses that read
            if grow == "helps" and dry.get("reads_past") and facts.grow_floor > facts.regcount - 3:
                grow = None
            dry.update({"grow": grow} if grow else {})
            # the one place left reads past the name only into the count's reserve, which the function never names
            past = {int(u[1:]) for u in dry.get("read_past", ())}
            if past and past <= set(facts.reserve) and facts.max_r_index < min(past):
                dry["in_reserve"] = True
    else:
        dry = {}
    return _refuse(code, f"{who}: {msg}.{note}", line=line, shown=True, **dry)


def _refused(exp_lines: List[str], attempts, modes: List[str], holds, desc_hold, **kw) -> Optional[Exception]:
    """The VsassError _allocate raises, or None where it binds."""
    try:
        _allocate(exp_lines, attempts, modes, holds, desc_hold, **kw)
    except vsass.VsassError as e:
        return e
    return None


def _follows(lines: List[str], widths, keep: Optional[str], dry: str, attempts, modes, holds, desc_hold, kw):
    """``split`` of a dry R or UR name ``dry`` (docs/INLINE_SASS.md, "A dry pool's reply"): bind follows the route
    itself with the allocation ``_allocate`` refused, and ``keep`` is its descriptor pair."""
    width: Dict[Tuple[str, int], int] = {}
    for ln in map(vsass.canonical_token, lines):
        for m in vsass.VREG_RE.finditer(ln.split("//")[0]):
            key = (m[1], int(m[2]) - int(m[2]) % vsass.CLASS_SIZE[m[1]])
            width[key] = max(width.get(key, 1), getattr(widths(ln).get(m[0]), "width", 1))
    top = max((n for c, n in width if n // vsass.CLASS_SIZE[c] < vsass.NAMED_BASE), default=0) // 8 * 8 + 8  # past the numbered
    mine = {k for k in width if vsass.show(f"{k[0]}{k[1]}") == dry and f"{k[0]}{k[1]}" != keep}

    def bound(to):
        order = {k: j for j, k in enumerate(to)}

        def one(m):
            n = int(m[2]) % vsass.CLASS_SIZE[m[1]]
            key = (m[1], int(m[2]) - n)
            return f"{to[key]}{top + 8 * order[key] + n}" if key in to else m[0]
        ren = lambda text: vsass.VREG_RE.sub(one, vsass.canonical_token(text))  # noqa: E731
        rows = [ren(ln) for ln in lines]
        back = dict(zip(rows, map(vsass.canonical_token, lines)))  # a name never changes an operand's width
        # a block that splits the warp holds its uniform names under their new spelling too
        split = {} if kw.get("block_hold") is None else {"block_hold": _split_hold(rows)}
        return _refused(rows, [(p, {ren(t): k for t, k in h.items()}) for p, h in attempts], modes, holds, desc_hold,
                        **dict(kw, widths=lambda ln: {ren(t): w for t, w in widths(back.get(ln, ln)).items()},
                               **split)) is None
    narrow = {k: c for k, w in sorted(width.items()) if (c := vsass.fitting_class(vsass.CLASS_FILE[k[0]], w)) != k[0]
              and f"{k[0]}{k[1]}" != keep and (k in mine or k[0] not in ("E", "O"))}
    alone = {k: c for k, c in narrow.items() if k in mine}
    tries = [alone] * bool(alone) + [narrow] * (narrow != alone)
    split = next((t for t in tries if bound(t)), False if tries else None)
    return {"split": split and {vsass.show(f"{c}{n}"): v for (c, n), v in split.items()}}


def block_splits_warp(block: Block) -> bool:
    """Whether a row of ``block`` may send the warp's lanes different ways (``regflow_edge.may_split_lanes``)."""
    return bool(block.body) and any(_redge().may_split_lanes(row.text) for row in syntax.parse_body(block.body))


def spells_raw(block: Block) -> bool:
    """Whether ``block`` spells a raw register of any file (R, UR, P or UP): in a row, as an interpolation such as
    `R{22}`, or in its ``clobber`` list. A raw word's registers show only once it is decoded for an arch, so a block
    with a raw word counts."""
    rows = syntax.parse_body(block.body) if block.body else []
    names = [t for row in rows for t in _raw_tokens(row)] + list((getattr(block, "options", None) or {}).get("clobber")
                                                                  or ())
    return (rawword.has_words(rows) or any(_UNIT_RE.match(t) for t in names)
            or any(m.group(1) in ("R", "UR", "P", "UP") for row in rows for m in vsass.INTERP_RE.finditer(row.text))
            or any(vsass.BARE_RE.search(row.text) for row in rows))


_UP_BANK = re.compile(r"(?<![\w.])UPR\b")
_BANK_MASK = re.compile(r",\s*(0x[0-9a-fA-F]+|\d+)\s*;?\s*$")


def _bank_members(code: str) -> Set[str]:
    """The UPs a row that names the predicate bank UPR touches: those its mask, the last operand of `UR2UP UPR, URx,
    mask` and `UP2UR URx, UPR, URy, mask`, selects, or all seven when the mask is not a number."""
    m = _BANK_MASK.search(code)
    mask = int(m.group(1), 0) if m else 0x7f
    return {f"UP{i}" for i in range(7) if mask >> i & 1}


def uniform_units(result: BindResult) -> Set[str]:
    """Every UR and UP the bound block's rows read or write, a wide operand's every member included, and the
    uniform units its raw words declare (``clobber``). A row that names the predicate bank UPR (`UR2UP`, `UP2UR`)
    touches the UPs its mask selects (``_bank_members``), which the R/W model does not
    report."""
    rw = _sass_rw()
    out: Set[str] = set()
    for row in result.rows:
        try:
            r = rw.classify(row.text)
            names = set(r.reads) | set(r.writes)
        except Exception:                                    # noqa: BLE001 - a row the model cannot read: its
            names = set()                                    # names and each one's neighbour, as if 64-bit
            for m in re.finditer(r"\bU(R|P)(\d+)\b", row.text):
                names |= {f"U{m[1]}{m[2]}", f"U{m[1]}{int(m[2]) + 1}"}
        code = row.text.split("//")[0]
        if _UP_BANK.search(code):
            names |= _bank_members(code)
        out |= {n for n in names if re.fullmatch(r"U[RP]\d+", n)}
    out |= {u for u in (getattr(result, "report", None) or {}).get("raw_clobber") or ()
            if re.fullmatch(r"U[RP]\d+", u)}
    return out


def hold_beside(facts, earlier, split_blocks=()) -> Any:
    """``facts`` with the uniform units held that an earlier-bound block of the function which may run beside this
    one uses. ``earlier``: (its facts, ``uniform_units`` of its bind, its name) per block bound so far;
    ``split_blocks``: (its facts, its name) per block of the function whose own branch may split the warp
    (``block_splits_warp``), bound yet or not.

    Two blocks run beside each other where a compiled branch that may split the warp reaches one from above the
    other (two arms of an if), or where a block that splits the warp reaches both: its lanes leave it at different
    times, so it runs beside every block reachable from its exits, and those run beside each other (for
    example, block A split, and blocks B and C after it both took UR0). A unit this block is bound
    to stays its own: ptxas placed both. A block on a cycle that such a block reaches gets ``self_beside``: two
    groups of lanes may run it in different passes at once (``regflow_edge.loop_reason``)."""
    rf = _redge()
    me = (facts.lo, facts.hi)
    regions = [me] + [(other.lo, other.hi) for other, _units, _name in earlier]
    # each splitting block with the regions its lanes may be in at different times: its own and its exits'
    skewed = [(name, (z.lo, z.hi), rf.regions_beside(z, regions)[1] | {(z.lo, z.hi)}) for z, name in split_blocks]
    held: Dict[str, str] = {}
    for other, units, name in earlier:
        them = (other.lo, other.hi)
        if not (them in rf.regions_beside(facts, [them])[0] or me in rf.regions_beside(other, [me])[0]
                or any(me in reach and them in reach for _z, _at, reach in skewed)):
            continue
        for u in sorted(units - set(facts.bound_units)):
            held.setdefault(u, f"{name} (rows {them[0]}..{them[1]}) may run beside this block on another group of the "
                               f"warp's lanes and uses {u}, and a uniform register is the whole warp's")
    self_beside = next((f"{z} (rows {at[0]}..{at[1]}) may split the warp and sends its lanes on to this block, which "
                        "runs in a loop, so two groups of lanes may run it in different passes at once, and a uniform "
                        "register is the whole warp's"
                        for z, at, reach in skewed if at != me and me in reach), "") \
        if getattr(facts, "on_cycle", False) else ""
    if not held and not self_beside:
        return facts
    return dataclasses.replace(
        facts, free_ur=[u for u in facts.free_ur if f"UR{u}" not in held],
        free_up=[u for u in facts.free_up if f"UP{u}" not in held],
        beside_held={**(getattr(facts, "beside_held", None) or {}), **held},
        self_beside=self_beside or getattr(facts, "self_beside", ""))


_FILES = ("R", "UR", "P", "UP")


def _register_counts(pool: "vsass.ScratchPool", facts, bound: Set[str]) -> Dict[str, Any]:
    """A block's register room, per file, for the dry run's report: ``free`` is the scratch pool the block's names
    may take (under the function's count, less the reserve, and not live into or after the block, nor held beside
    it), ``bound`` the units the block's binders hold, and ``live_across`` the other units live into or after the
    block, which the block must leave alone. ``live_across`` counts what the ``scratch_pool_dry`` refusal counts."""
    live = _split_live((set(facts.live_in_lo) | set(facts.live_in_after)) - bound)
    return {"free": dict(zip(_FILES, (len(pool.r), len(pool.ur), len(pool.p), len(pool.up)))),
            "bound": dict(zip(_FILES, map(len, _split_live(bound)))),
            "live_across": dict(zip(_FILES, map(len, live))),
            "regcount": facts.regcount}


def _check_split_exit(body_rows, facts, bound: Set[str], split_exit: Dict[str, int], who: str) -> None:
    """Refuse a block that may split the warp and spells, or is bound to, a uniform unit the code after it writes
    (``RegionFacts.exit_uniform``): the lanes that leave first may overwrite it while the rest still use it. Force
    admits the name, as it admits any raw name (the code after may write the value it already holds, such as a
    reloaded descriptor)."""
    seen: Set[str] = set()
    for row in body_rows:
        for tok in _raw_tokens(row):
            if tok in split_exit and tok not in seen:
                seen.add(tok)
                force.check(_refuse(
                    "raw_register_not_free",
                    f"{who}: {syntax._source_row(row)!r} names {tok}, but {_redge().exit_reason(facts, tok)}. "
                    "The fix: a UV scratch name, or a branch whose lanes all go one way",
                    line=row.line, register=tok))
    for u in sorted(bound):
        if u in split_exit and u not in seen:
            force.check(_refuse(
                "raw_register_not_free",
                f"{who}: a binder holds {u}, but {_redge().exit_reason(facts, u)}. The fix: keep the value in a "
                "per-lane register, or a branch whose lanes all go one way",
                register=u))


def _check_in_loop(body_rows, bound: Set[str], why: str, who: str) -> None:
    """Refuse a block that two groups of the warp may run in different passes of its loop at once
    (``regflow_edge.loop_reason``) and that keeps a value of its own in a uniform register: the other pass writes
    the same register. A uniform scratch name has no register then; force admits a uniform register the block
    names, as it admits any raw name. A unit a binder holds stays the block's (ptxas placed it), and the
    descriptor desc[AUTO] loads is the same in every pass, so neither is refused."""
    names: Dict[str, None] = {}
    for row in body_rows:
        code = row.text.split("//")[0]
        for m in vsass.VREG_RE.finditer(code):
            if vsass.CLASS_FILE.get(vsass.VREG_ALIASES.get(m.group(1), m.group(1))) == "UR":
                names[m.group(0)] = None
        names.update((m.group(0), None) for m in vsass.VPRED_RE.finditer(code) if m.group(1).startswith("U"))
    if names:
        first = next(row for row in body_rows if any(re.search(rf"(?<![\w$]){re.escape(n)}\b", row.text)
                                                     for n in names))
        raise _refuse("uniform_pressure",
                      f"{who}: {why}, so the block's uniform scratch ({', '.join(names)}) has no register. The fix: "
                      "per-lane V and VP names, or a loop whose lanes all go round together", line=first.line)
    seen: Set[str] = set()
    for row in body_rows:
        for tok in _raw_tokens(row):
            if re.fullmatch(r"U[RP]\d+", tok) and tok not in bound and tok not in seen:
                seen.add(tok)
                force.check(_refuse(
                    "raw_register_not_free",
                    f"{who}: {syntax._source_row(row)!r} names {tok}, but {why}. The fix: keep the value in a "
                    "per-lane register, or a loop whose lanes all go round together",
                    line=row.line, register=tok))


def _split_hold(exp_lines: List[str]) -> Dict[str, int]:
    """Every uniform scratch name of a block whose own branch may split the warp, held to the block's end.
    A uniform register is the whole warp's, and the groups of a split may interleave (two that hand off through a
    flag in memory do), so a uniform name of one arm must not share a register with one of the other arm, however
    their rows lie in the text; bind skips uniform releases then too. A uniform virtual predicate is held the
    same way."""
    end = len(exp_lines)
    hold: Dict[str, int] = {}
    for line in exp_lines:
        code = line.split("//")[0]
        for m in vsass.VREG_RE.finditer(code):
            cls = vsass.VREG_ALIASES.get(m.group(1), m.group(1))
            if vsass.CLASS_FILE.get(cls) == "UR":
                hold[f"{m.group(1)}{m.group(2)}"] = hold[f"{cls}{m.group(2)}"] = end
        hold.update((m.group(0), end) for m in vsass.VPRED_RE.finditer(code) if m.group(1) == "UVP")
    return hold


def _whole_rows(live: Dict[str, int], held: Dict[str, int]) -> Dict[str, int]:
    """The rows of the fit before the reported case, for each register token of ``live``: every row from the first on which
    a member of its group is busy to the last on which one is busy or has an async access pending (``held``).
    So a group keeps its registers between two uses, as it did when a lifetime ran from the first reference to
    the last or to the row where its hold ended. A pending row above the group's first row adds nothing, as it
    added nothing then: such a row lies behind a branch back from a step placed out of line, and holding it
    would cost a register that the binder before the reported case did not use. A virtual predicate gets no rows here, and
    the allocator then gives it a predicate of its own."""
    group, span, until = {}, {}, {}
    for token, busy in live.items():
        m = vsass.VREG_RE.fullmatch(token)
        if m:
            key = group[token] = (m[1], _group_members(m[1], int(m[2])).start)
            span[key] = span.get(key, 0) | busy
            until[key] = max(until.get(key, 0), held.get(token, 0).bit_length())
    whole = {key: (1 << max(rows.bit_length(), until[key])) - (rows & -rows) if rows else 0
             for key, rows in span.items()}
    return {token: whole[key] for token, key in group.items()}


def _within(pool: "vsass.ScratchPool", alloc: "vsass.Allocation", *, r: bool) -> "vsass.ScratchPool":
    """``pool`` without the uniform registers and predicates that ``alloc`` gives to no name, and with ``r``
    without such R registers too: what is left of each file's free and released registers. R may still grow
    where the pool lets it, so ``r`` is for an ``alloc`` that keeps the count."""
    touched = {file: {int(reg[len(file):]) for reg in alloc.mapping.values() if reg.rstrip("0123456789") == file}
               for file in ("R", "UR", "P", "UP")}
    cut = dataclasses.replace(
        pool, ur=pool.ur & touched["UR"], p=pool.p & touched["P"], up=pool.up & touched["UP"],
        release_ur={unit: row for unit, row in pool.release_ur.items() if unit in touched["UR"]})
    return cut if not r else dataclasses.replace(
        cut, r=pool.r & touched["R"],
        release_r={unit: row for unit, row in pool.release_r.items() if unit in touched["R"]})


def _allocate(exp_lines: List[str], attempts, modes: List[str], holds, desc_hold, *, reserve_r: Set[int],
              grown_reserve: Set[int], unreadable: Callable[[bool], Set[int]],
              block_hold: Optional[Dict[str, int]] = None, successors: List[List[int]], **kw):
    """vsass.allocate over each (pool, pending rows) attempt in each pressure mode, and the first fit wins. Every
    attempt gives a name the rows it is live on by the block's own control flow (``_live_rows`` over
    ``successors``), and an attempt with pending rows (``_pending_rows``) keeps it reserved on those too. A name
    takes the free register farthest from every other name's rows (``vsass.REUSE_GAP``), but never at the price of
    a register or of the fit: the block is first fitted as before the reported case, by each group's first and last row
    (``_whole_rows``), and the fits by liveness are bounded by that answer (the comment at the end). Each of the
    two runs the attempts and modes in order and takes the first that fits, and where that raises the count it
    runs once more in grow mode under ``grown_reserve`` (what is left of ``reserve_r`` once the count rises),
    where the lower count wins (``vsass.lowest_count``). Returns (alloc, alloc_mode, async_holds, loop_reuse),
    where alloc_mode is the mode of the attempt that gave the winning fit, so in auto "grow" means that strict
    found no fit or that the second run gave the lower count, and loop_reuse says that the block has a fit only
    with its registers reused inside a loop (the last rung, at the end). Where nothing fits it raises the first
    fit by liveness's VsassError of the last attempt and mode under ``reserve_r``, of the last rung tried.
    ``block_hold`` holds more names to a row (``_split_hold``) without counting them as the caller's own.
    ``unreadable(growing)`` gives each pool its ``unreadable_r``."""
    live = _live_rows(exp_lines, successors)
    row_next = [sum(1 << j for j in set(succ)) for succ in successors]     # per row, the rows that may run next

    def ladder(reserve, by_liveness, old=None, loose=()):
        """(alloc, mode, async_holds, attempt index) of the first attempt and mode that fit under ``reserve``: by
        each group's first and last row, or ``by_liveness``. ``old`` is the answer before the reported case, and bounds a
        fit by liveness as the comment below says. ``loose`` names are not held over their loops' whole spans
        (``vsass.allocate``'s ``free_in_loops``), and then only the first attempt is tried, which keeps every
        pending row: the attempt after it drops them and leaves a pending access to the scheduler's waits, and
        without the whole-loop hold that would be new for an access still pending when the back edge is taken."""
        kept = old is not None and old[0].regcount_after == old[0].regcount_before
        # the reuse distance first, and lowest-first where that fails or raises the count. Where the old answer
        # grows, a fit by liveness is wanted only for its lower count, so it spreads over no register for the
        # distance.
        gaps = (0,) if not by_liveness or old is not None and not kept else (vsass.REUSE_GAP, 0)
        last_error = None
        for k, (pool, pending) in enumerate(attempts[:1] if loose else attempts if old is None
                                            else attempts[:old[3] + 1]):
            held: Dict[str, int] = {}
            for token, busy in pending.items():
                key = vsass.canonical_token(token)
                held[key] = held.get(key, 0) | busy
            rows = ({token: busy | held.get(token, 0) for token, busy in live.items()} if by_liveness
                    else _whole_rows(live, held))
            for mode in modes if reserve is reserve_r else ["grow"]:
                scratch = dataclasses.replace(pool, grow_above=kw["regcount"] - 2 if mode == "grow" else None,
                                              unreadable_r=unreadable(mode == "grow"))
                found, first = [], None
                for reuse_gap in gaps:
                    try:
                        found.append(vsass.allocate(
                            exp_lines, on_pressure=mode, reserve_r=reserve, row_next=row_next, reuse_gap=reuse_gap,
                            pool=scratch if old is None else _within(scratch, old[0], r=kept), live_rows=rows,
                            hold_until={**(block_hold or {}), **desc_hold}, caller_tokens=desc_hold,
                            free_in_loops=loose, **kw))
                    except vsass.VsassError as e:
                        first = first or e
                        continue
                    if found[-1].regcount_after == found[-1].regcount_before:
                        break
                if old is not None:
                    found = [new for new in found if new.regcount_after < old[0].regcount_after
                             or kept and new.regcount_after == old[0].regcount_after]
                if found:
                    return (min(found, key=lambda a: a.regcount_after), mode,      # the earliest of the lowest count
                            "honored" if pending else "pressure_fallback" if holds else "none", k)
                last_error = first or last_error
        raise last_error or vsass.VsassError("no fit by liveness is better than the earlier fit")

    def lowest(by_liveness, old=None, loose=()):
        return vsass.lowest_count(lambda reserve: ladder(reserve, by_liveness, old, loose), reserve_r,
                                  grown_reserve, allocation=lambda fit: fit[0])

    # First the binder's answer before the reported case, with each group reserved from its first row to its last. Then the
    # fits by liveness, bounded by that answer: they take no uniform register or predicate that it leaves
    # untouched, and where it keeps the count no R register of the pool that it leaves untouched either
    # (``_within``), and they try no attempt after its own. One replaces the old answer only where it keeps the
    # count as the old answer does, or needs a lower count. So liveness and the reuse distance never cost the
    # kernel a register that ktime or a later block could have had. A block with no fit before the reported case has the
    # whole pool.
    try:
        old = lowest(False)
    except vsass.VsassError:
        try:
            return lowest(True)[:3] + (False,)
        except vsass.VsassError:
            # The last rung, only for a block with a loop that has no fit by any rung above. Each rung above holds
            # a name that touches a loop over the loop's whole span, which is more than its liveness asks. Here a
            # scratch register is busy only where ``_live_rows`` says so, inside a loop too, so a temporary of one
            # iteration frees its register for another name of the same loop. The names under a hold keep the
            # whole span (``vsass.allocate``'s ``free_in_loops``), and so does every virtual predicate, because a
            # hold to the block's end counts rows from the name's first row and says nothing about the loop's
            # rows above it. The rung also never drops a pending row (``ladder``). In a block with a step placed
            # out of line it frees little, because that block's ``widen_lifetime`` still applies and takes in
            # the loop spans that a name's range touches.
            # A block that fits by any rung above never comes here, so its registers and bytes stay as they are.
            # Where this rung has no fit either, its refusal is the one raised: its counts are of the names that
            # are live together, and it does not say that the loop holds them.
            loose = {token for token in live if vsass.VREG_RE.fullmatch(token)} if kw.get("loop_spans") else set()
            if not loose:
                raise
            return lowest(True, loose=loose)[:3] + (True,)
    try:
        return lowest(True, old)[:3] + (False,)
    except vsass.VsassError:
        return old[:3] + (False,)


def _retry_spellings(text: str, arch: str) -> Dict[str, str]:
    # CUDA 13.5 emits this row.col PTX MMA with explicit layouts on sm_89 and
    # implicit ones on sm_120a. IMMA retains the modifiers on both.
    if arch == "sm_120a" and re.fullmatch(
            r"(?:@!?P[0-6]\s+)?QMMA\.16832\.F32\.E4M3\.E4M3\s+R\d+,\s*"
            r"R\d+\.ROW,\s*R\d+\.COL,\s*R(?:\d+|Z)", text):
        return {text.replace(".ROW", "").replace(".COL", ""):
                "sm_120a encodes this QMMA's row and column layouts implicitly"}
    return dict(immediates.variants(text))


def _assemble(rows_out: List[BlockRow], assembler_check, who: str, arch: str = "") -> List[Dict[str, Any]]:
    """Assembler seam: per row None (assembles), an error text, or the result dict whose canonical spelling the
    row may adopt (module docstring); the user's text stays in source_text. Returns the respelled rows."""
    canonicalized: List[Dict[str, Any]] = []
    # raw words are never assembled (R3f)
    asm_idx = [i for i, r in enumerate(rows_out) if r.word is None]
    got = assembler_check([rows_out[i].text for i in asm_idx])
    verdicts = [None] * len(rows_out)
    for i, v in zip(asm_idx, got):
        verdicts[i] = v
    bad: List[Tuple[int, str]] = []
    for i, v in enumerate(verdicts):
        if v is None:
            continue
        if isinstance(v, dict):
            canon = _canonical_text(v.get("sass"))
            row = rows_out[i]
            if canon is not None and canon != row.text \
                    and canonical_adoptable(row.text, canon):
                canonicalized.append({"row": i, "from": row.text, "to": canon})
                row.source_text = row.text
                row.text = canon
            continue
        bad.append((i, v))          # an AsmRefusal (a str) keeps the assembler's reasons for asm_rule
    if not bad:
        return canonicalized
    # Retry equivalent spellings in one batch, only for rows the assembler refused.
    tries = {i: _retry_spellings(rows_out[i].text, arch) for i, _e in bad}
    probes = {i: immediates.bits_probes(rows_out[i].text) for i, _e in bad}
    flat = [t for i, _e in bad for t in (*tries[i], *probes[i])]
    res: Dict[str, bool] = {}
    if flat:
        uniq = list(dict.fromkeys(flat))
        res = {t: v is None or isinstance(v, dict) for t, v in zip(uniq, assembler_check(uniq))}
    still: List[Tuple[int, str]] = []
    for i, e in bad:
        hit = next((t for t in tries[i] if res.get(t)), None)
        if hit is None:
            still.append((i, e))
            continue
        row = rows_out[i]
        row.source_text = row.text
        canonicalized.append({
            "row": i, "from": row.text, "to": hit,
            "note": tries[i][hit]})
        row.text = hit
    if still and arch and _redge().is_hidden_desc_arch(arch):
        for i, e in still:
            root = hidden_desc.row_root(rows_out[i].text)
            gap = (hidden_desc.desc_gap(rows_out[i].text, lambda ts: [
                v is None or isinstance(v, dict) for v in assembler_check(ts)])
                if root in hidden_desc.DESC_ROOTS and root not in hidden_desc.INSTEAD else None)
            if gap is not None:
                plain, mods = gap
                without = " or ".join(f".{m}" for m in mods)
                raise _refuse(
                    "hidden_desc_encoding",
                    f"{who}: row {i} ({rows_out[i].text!r}): on {arch} a global-memory row's word is built "
                    f"from its desc[UR] spelling ({e}). Its plain spelling {plain!r} assembles, so the arch's "
                    "schema has no desc[UR] encoding of this row: a gap in the schema, not in the block"
                    + (f"; without {without} the desc[UR] spelling assembles" if mods else "")
                    + ". The fix: " + (f"drop {without} if the load does not need it, or keep the load in "
                                       "CUDA around the block" if mods else
                                       "keep the load in CUDA around the block"),
                    line=rows_out[i].source_line, row=i, plain=plain, without=mods)
            if root in hidden_desc.DESC_ROOTS:
                # its desc[URk] spelling is how the encoding finds ptxas's word (docs/INLINE_SASS.md §22)
                raise _refuse(
                    "hidden_desc_encoding",
                    f"{who}: row {i} ({rows_out[i].text!r}): on {arch} a global-memory row's word is built "
                    "from its desc[UR] form, which the arch's schema has no encoding of here: "
                    f"{e}. The fix: "
                    + hidden_desc.INSTEAD.get(root, f"the spelling nvdisasm prints for this op on {arch}, or "
                                                    "keep it in CUDA"),
                    line=rows_out[i].source_line, row=i)
    if still:
        i0, e0 = still[0]
        hint = immediates.why(rows_out[i0].text, res if flat else {})
        from .asm_rule import explain
        rule = explain(rows_out[i0].text, getattr(e0, "reasons", ()), arch) if arch else None
        raise _refuse(
            "assemble",
            f"{who}: {len(still)} row(s) do not assemble; first: row {i0} ({rows_out[i0].text!r}): {e0}"
            + (f". Immediate: {hint}" if hint else "") + (f". {rule}" if rule else ""),
            line=rows_out[i0].source_line, **({"operand_rule": rule} if rule else {}),
            problems=[{"line": rows_out[i].source_line, "message": f"{rows_out[i].text}: {e}"}
                      for i, e in still],
            rows={i: e for i, e in still[:8]})
    return canonicalized


#: a convergence barrier register named in a row (BSSY, BSYNC, BMOV, BREAK, WARPSYNC): B0..B15
_BARRIER_TOKEN = re.compile(r"(?<![\w.$])B(\d{1,2})\b")
#: a system call (printf, malloc, free, assert), as ptxas writes one
_SYSTEM_CALL_TOKEN = re.compile(r"\bCALL\.ABS\.NOINC\b")
#: the barriers bind takes in a function with a system call: B6 to B11, the ones ptxas itself keeps
#: across a system call (637,018 of 637,095 in the reported case's census). The B registers are warp state (KNOWN_DEFECTS
#: D107), and a system routine may run its own BSSY on B0 to B5 while the pair's lanes wait at its BSYNC.
#: sassedit's return-address guard frees a pair beside a system call only on these (edits._SYSTEM_CALL_BARRIERS)
_SYSTEM_CALL_BARRIERS = range(6, 12)
#: the note on bind's own BSSY and BSYNC rows around a block that may split the warp
RECONVERGE_NOTE = "reconverge (bind's own row around the block)"


#: rows after which a BSYNC may let the lanes waiting at it go on without these (``_reconverge``). On an A100 no
#: BSYNC regrouped lanes that had run a NANOSLEEP: not bind's, not ptxas's own around a __nanosleep loop, not a
#: nested pair around the sleeping loop; the same block with a NOP for the NANOSLEEP regrouped in every pass,
#: its loop run up to 71 times (analysis/inline_sass_split_3456/controls/). YIELD gives up the turn the same
#: way and is refused with it, untested.
_GIVES_UP_TURN = frozenset(("NANOSLEEP", "YIELD"))


def _widen_in_body(cfg: "syntax.BlockCfg", prefix_len: int) -> Callable[[int, int], Tuple[int, int]]:
    """``BlockCfg.widen_range`` over the allocator's rows, which are bind's prefix rows and then the body's. The
    prefix runs straight into the body's first row, so a range that starts in the prefix keeps its start."""
    def widen(first: int, last: int) -> Tuple[int, int]:
        if last < prefix_len:
            return first, last
        lo, hi = cfg.widen_range(max(first - prefix_len, 0), last - prefix_len)
        return min(first, lo + prefix_len), hi + prefix_len
    return widen


def _reconverge(cfg: "syntax.BlockCfg", facts, who: str) -> Optional[Dict[str, Any]]:
    """Bind's own BSSY before a block that may split the warp and BSYNC after it, or None when no row
    of the block may split it (``may_split_lanes``).

    The hardware does not rejoin the lanes a block's branch split at the block's end: on an A100 and an L4
    the warp was still split at the first instruction after such a block
    (analysis/inline_sass_split_3456/), so ptxas's code after it, emitted for one converged warp, ran with
    part of it. A BSYNC there waits for every lane that ran the BSSY and has not exited. The rows are bind's,
    outside the person's rows, which stay as written; a block cannot carry its own pair (D21 refuses BSSY
    and BSYNC in a block). The barrier is the lowest one no row of the function or the block names: ptxas
    gives a callee barriers its callers do not hold across the CALL rather than saving them (sm_89: a
    caller's B0 live across `CALL` and the callee's own B1), and the function's rows hold its subroutines. In
    a function with a system call that may run it is the lowest of ``_SYSTEM_CALL_BARRIERS``, since
    the system's routine is no row of the function. Every bind of the function may take the same one, as
    ptxas reuses B1 in two arms of an if. The B registers are warp state (KNOWN_DEFECTS D107), though, so
    whether two of bind's pairs on one barrier may meet is open, and sassedit's return-address guard
    frees neither.
    The scheduler accepts the pair while no kept row names its barrier
    (``pristine_waiver._run_reconverges``). A block in which a sleep may run after a row that may split the warp
    refuses ``reconverge``: no BSYNC regrouped lanes that had slept while split (``_GIVES_UP_TURN``)."""
    body_rows = cfg.insns
    # a row that may split the warp: @!PT never runs (`@!PT BRA P0, done`), and every active
    # lane takes a .ANY branch together (may_split_lanes counts it)
    splits = [j for j, row in enumerate(body_rows)
              if _redge().may_split_lanes(row.text) and not never_runs(row.text)
              and not any_branch(row.text)]
    if not splits:
        return None
    split_at = splits[0]
    # a row that may sleep: @!PT never runs
    sleeps = [j for j, row in enumerate(body_rows) if hidden_desc.row_root(row.text) in _GIVES_UP_TURN
              and not never_runs(row.text)]
    # a sleep that may run after a split, while the warp may be split (a loop's back edge counts)
    both = next(((j, z) for j in splits for z in sleeps if z in cfg.reach_after[j]), None)
    if both is not None:
        j, z = both
        raise _refuse("reconverge", (
            f"{who}: the block's row {j} ({syntax._source_row(body_rows[j])!r}) may split the warp and row {z} "
            f"({syntax._source_row(body_rows[z])!r}) gives up the lanes' turn after it, while the warp may be "
            "split. "
            "bind reconverges a block that splits the warp with a BSSY before it and a BSYNC after it, "
            "but on an A100 no BSYNC regrouped lanes that had run a NANOSLEEP while the warp was split, not "
            "even ptxas's own around a __nanosleep loop, so the code after this block may run with part of the "
            "warp (a YIELD is refused the same way, untested). The fix: branch "
            "on a warp-wide predicate (UP, UVP) in a block that sleeps, or keep the sleep off the paths of a "
            "branch that splits the warp"), line=body_rows[z].line)
    named: Set[int] = set()
    for text in list(facts.program.texts) + [row.text for row in body_rows]:
        named.update(int(n) for n in _BARRIER_TOKEN.findall(str(text).split("//")[0]))
    # a system call that never runs (`@!PT CALL.ABS.NOINC`) runs no routine
    system_call = any(_SYSTEM_CALL_TOKEN.search(t) and not never_runs(t)
                      for t in (str(text).split("//")[0].strip() for text in facts.program.texts))
    free = [b for b in (_SYSTEM_CALL_BARRIERS if system_call else range(16)) if b not in named]
    if not free:
        taken = ("the function calls the system (printf, malloc, free or assert: a CALL.ABS.NOINC), so bind "
                 "takes one of B6..B11, the barriers ptxas itself keeps across a system call, and the function "
                 "or the block names all six" if system_call else
                 "the function names all 16 convergence barriers (B0..B15)")
        raise _refuse("reconverge", (
            f"{who}: the block's row {split_at} ({syntax._source_row(body_rows[split_at])!r}) may split the "
            "warp, and bind reconverges such a block with a BSSY before it and a BSYNC after it, but "
            f"{taken}, so none is free. The fix: branch on "
            "a warp-wide predicate (UP, UVP) or none in this block"), line=body_rows[split_at].line)
    n = len(body_rows)
    return {
        "barrier": f"B{free[0]}",
        # its target is the row after the BSYNC, as ptxas's are: the BSYNC sits n + 1 rows on, past the block
        "bssy": f"BSSY B{free[0]}, {_signed_hex((n + 2) * 16)}",
        "bsync": f"BSYNC B{free[0]}",
        "split_row": split_at,
        "why": (f"the block's row {split_at} ({syntax._source_row(body_rows[split_at])!r}) may send the "
                "warp's lanes different ways, and the hardware does not rejoin them at the block's end, so "
                "the code after the block would run with part of the warp")}


def _bind_instance_locked(block: Block, inst, *, arch: str, mode: str,
                          assembler_check: Optional[
                              Callable[[List[str]], List[Optional[str]]]] = None,
                          on_pressure: str = "auto",
                          raw_in_function: bool = False,
                          ) -> BindResult:
    """Bind one block body to one matched instance (contract §7). ``raw_in_function``: whether any block of the
    function spells a raw register (`spells_raw`, which the driver passes)."""
    t0 = time.perf_counter()
    timings: Dict[str, float] = {}
    warnings: List[str] = []
    who = f"{inst.function} block {block.id} instance {inst.index}"
    facts = _instance_facts(inst, arch, mode, who)
    _redge().load_rw_tiers(arch)

    cfg, raw_block, guard_ids, guard_lines = _parse_block(block, arch, who, warnings)
    body_rows = cfg.insns
    timings["parse"] = round((time.perf_counter() - t0) * 1e3, 3)
    warnings += _cfg_warnings(cfg, who)

    unit_map = _unit_map(block, inst, who)
    bound: Set[str] = set()
    for bv in inst.binders.values():
        bound.update(u for u in bv.regs if u != "RZ")
        if bv.entry_regs:
            bound.update(u for u in bv.entry_regs if u != "RZ")
    _hidden_desc_block(body_rows, facts, bound, arch, who)

    # Replay compiler-sunk input loads before the entry copies; the scheduler assigns their controls.
    prefix = [BlockRow(text=t, control=None, source_line=None, note=_input_load_note(t, inst))
              for t in inst.input_loads]
    for cop, dst, csrc, bname in _entry_copies(inst, who):
        prefix.append(BlockRow(text=f"{cop} {dst}, {csrc}", control=None,
                               source_line=None, note=f"prefix copy ({bname})"))
    # A block whose own branch may split the warp lets its lanes leave at different times, so a uniform unit the code
    # after it writes is never the block's: not scratch, not the descriptor pair, not a name it spells.
    splits = any(_redge().may_split_lanes(row.text) for row in body_rows)
    split_exit = dict(getattr(facts, "exit_uniform", None) or {}) if splits else {}
    ur_pool: Set[int] = set(facts.free_ur) - {int(u[2:]) for u in split_exit if u.startswith("UR")}
    desc_ur, desc_materialized, desc_pair, desc_tok = _materialize_desc(
        body_rows, inst, ur_pool, arch, who, prefix)
    rendered, releases = _render_body(cfg, unit_map, inst, facts, who, warnings,
                                      f"desc[{desc_tok}]" if desc_tok else f"desc[UR{desc_ur}]")
    timings["render"] = round((time.perf_counter() - t0) * 1e3, 3)

    # Raw words' footprint plus the clobber list is reserved from the pool (INLINE_SASS_RAW.md R3).
    raw_foot: Set[str] = set()
    raw_report: List[Dict[str, Any]] = []
    clob: List[str] = []
    if raw_block:
        clob = list((block.options or {}).get("clobber") or [])
        raw_foot, raw_report = _raw_footprint(body_rows, rendered, clob, bound, who)
        for row in body_rows:
            if row.word is not None:
                row.raw_regs = list(dict.fromkeys(list(row.raw_regs) + clob))
    raw_grow, raw_admitted = _check_raw(body_rows, facts, bound, who)
    if split_exit:
        _check_split_exit(body_rows, facts, bound, split_exit, who)
    in_loop = _redge().loop_reason(facts, splits)
    if in_loop:
        _check_in_loop(body_rows, bound, in_loop, who)

    live_r, live_ur, live_p, live_up = _split_live(set(facts.live_in_lo) | set(facts.live_in_after))
    parse, parse_preds, foot = _pool_parsers(live_r, live_ur, live_p, live_up)
    # Input-load pruning also reads the body. Check its register use while each
    # rendered instruction still has its authored source location.
    for row, text in zip(body_rows, rendered):
        try:
            foot(text)
        except vsass.VsassError as e:
            raise _vsass_refusal(e, facts, desc_tok, who, line=row.line) from None
    # Operand widths from this arch's R/W model and schema (design §4), under the tier lock.
    from .widths import width_fn
    # the module whose tiers load_rw_tiers loaded above, not another seam's copy
    widths = width_fn(arch, rw=_redge().stall_mods()["sass_rw"])
    try:
        _check_operand_widths(body_rows, unit_map, widths,
                              f"desc[{desc_tok}]" if desc_tok else f"desc[UR{desc_ur}]", arch, who,
                              arrays=getattr(inst, "arrays", None))
    except vsass.VsassError as e:
        raise _vsass_refusal(e, facts, desc_tok, who) from None
    if inst.input_loads:
        prefix = _used_input_loads(prefix, rendered, facts, foot, who)
    prefix_len = len(prefix)
    lines = [p.text for p in prefix] + rendered
    # The rows are already flat member tokens (vsass.scratch_to_flat); expand must not read them as v2.
    exp_lines, _env = vsass_expand.expand("\n".join(lines), flat=True)
    if len(exp_lines) != len(lines):
        raise _refuse(
            "syntax",
            f"{who}: the vsass dynamic layer changed the row count ({len(lines)} -> "
            f"{len(exp_lines)}); directives and .repeat are not supported inside a __sass__ block")

    # A bound input dead outside the region is recycled after its last physical use, without a '!'.
    # Virtual scratch is erased by foot(), so it never keeps its eventual target alive.
    last_bound_use = {u: -1 for units in unit_map.values() for u in units
                      if _UNIT_RE.fullmatch(u) and u.startswith(("R", "UR"))
                      and u not in facts.live_in_after and u not in desc_pair}
    for j, text in enumerate(exp_lines):
        try:
            rs, urs, _ps, _ups = foot(text)
        except vsass.VsassError as e:
            raise _vsass_refusal(e, facts, desc_tok, who) from None
        for u in ({f"R{n}" for n in rs} | {f"UR{n}" for n in urs}):
            if u in last_bound_use:
                last_bound_use[u] = j - prefix_len
    # A named wide binder keeps every claimed member, even ones classify does not report.
    for j, row in enumerate(body_rows):
        for ref in row.refs:
            _owner, value, sub = arrays.ref_units(unit_map, getattr(inst, "arrays", None), ref.name, ref.idx,
                                                  ref.sub, ref.text, row.line)
            _reg, touched = _sub_units(value, sub, ref.text, row.line, who)
            for u in touched:
                if u in last_bound_use:
                    last_bound_use[u] = max(last_bound_use[u], j)
    # A raw word's footprint is reserved for the whole block, never released (docs/INLINE_SASS.md §20).
    releases = {u: k for u, k in releases.items() if u not in raw_foot}
    auto_releases = {u: cfg.widen_release(k) if k >= 0 else k
                     for u, k in last_bound_use.items()
                     if u not in releases and u not in raw_foot}
    releases_eff: Dict[str, int] = {u: cfg.widen_release(k) for u, k in releases.items()}
    releases_eff.update(auto_releases)
    rel_r: Dict[int, int] = {}
    rel_ur: Dict[int, int] = {}
    # a unit an earlier row still reads late is never reused, even once the block is done with it,
    # nor is a uniform unit a diverged group of the warp may use beside the block
    held = {**(getattr(facts, "late_held", None) or {}), **(getattr(facts, "diverged_uniform", None) or {}),
            **(getattr(facts, "beside_held", None) or {})}
    split_hold = _split_hold(exp_lines) if splits else None
    for u, k in releases_eff.items():
        um = _UNIT_RE.match(u)
        if u in held or (splits and um.group(1) == "UR"):
            continue
        (rel_r if um.group(1) == "R" else rel_ur)[int(um.group(2))] = prefix_len + k + 1
    foot_r, foot_ur, foot_p, foot_up = _split_live(raw_foot)
    pool = vsass.ScratchPool(
        r=set(facts.free_r) - foot_r, ur=ur_pool - foot_ur,
        p=set(facts.free_p) - foot_p,
        up=set(facts.free_up) - foot_up - {int(u[2:]) for u in split_exit if u.startswith("UP")},
        release_r={n: k for n, k in rel_r.items() if n not in foot_r},
        release_ur={n: k for n, k in rel_ur.items() if n not in foot_ur})
    rc = facts.regcount
    registers = _register_counts(pool, facts, bound)

    if on_pressure not in ON_PRESSURE:
        raise _refuse("sched_mode",
                      f"{who}: on_pressure {on_pressure!r} is not one of {'/'.join(ON_PRESSURE)}")

    controls = [None] * prefix_len + [None if row.stall_only else row.control for row in body_rows]
    successors = ([[j + 1] for j in range(prefix_len)] + [[n + prefix_len for n in ss] for ss in cfg.succ])
    pending = _pending_rows(exp_lines, controls, successors=successors)
    holds = {token: rows.bit_length() for token, rows in pending.items()}
    # Try the async-hold reservations first: a name stays reserved on the rows where its async access is still
    # pending. Under pressure, reuse by liveness alone is still legal and the scheduler adds the anti-dependency
    # waits.
    held_pool = dataclasses.replace(
        pool,
        release_r={n: max(k, holds.get(f"R{n}", 0))
                   for n, k in pool.release_r.items()},
        release_ur={n: max(k, holds.get(f"UR{n}", 0))
                    for n, k in pool.release_ur.items()})
    modes = (["grow"] if on_pressure == "grow" else ["strict"]
             if on_pressure == "strict" or not facts.grow_allowed
             else ["strict", "grow"])
    attempts = ([(held_pool, pending)] if pending else []) + [(pool, {})]
    # The materialized descriptor pair lives to the block's end: no scratch may recycle it.
    desc_hold: Dict[str, int] = {}
    if desc_tok:
        n = int(desc_tok[2:])
        desc_hold = {f"UD{n}": len(exp_lines), f"UD{n + 1}": len(exp_lines)}
    # A raw value that one block of the function writes and a later block reads crosses the blocks between them, and
    # the liveness of the compiled program does not see it there. Opening R(N-2) and R(N-1) changes this block's
    # allocation: it can put a name on such a register, in them, or above the count where a wide group moves lower, or
    # make another attempt win and move the uniform and predicate names too. So where any block of the function spells
    # a raw register of any file, growth keeps them reserved, and the first run,
    # under main's reserve, stands.
    opened = facts.grow_allowed and not raw_in_function
    kw = dict(regcount=rc, reserve_r=set(facts.reserve) | foot_r,
              grown_reserve=vsass.reserved_r(rc, grown=opened, highest_named=facts.max_r_index) | foot_r,
              unreadable=functools.partial(unreadable_r, facts, unit_map, raw_admitted),
              parse=parse, parse_preds=parse_preds,
              reuse_vregs=True, loop_spans=[(a + prefix_len, b + prefix_len) for a, b in cfg.loop_spans],
              parse_refs=lambda line: foot(line)[:2], widths=widths, arch=facts.arch, block_hold=split_hold)
    if cfg.detours:                         # only a block with a step out of line changes the allocator's call
        kw["widen_lifetime"] = _widen_in_body(cfg, prefix_len)
    kw["successors"] = successors        # the block's own control flow, which gives each name its live rows
    try:
        alloc, alloc_mode, async_holds, loop_reuse = _allocate(exp_lines, attempts, modes, holds, desc_hold, **kw)
    except vsass.VsassError as e:
        row = getattr(e, "row", None)
        authored = row - prefix_len if isinstance(row, int) else -1
        line = body_rows[authored].line if 0 <= authored < len(body_rows) else None
        grow = "tried" if modes[-1] == "grow" else None
        if grow is None and facts.grow_allowed and e.detail.get("class") == "R":
            # name growth only where it places the dry name: the same allocation grown binds or stops later
            g = _refused(exp_lines, attempts, ["grow"], holds, desc_hold, **kw)
            grow = "helps" if g is None or g.detail.get("name") != e.detail.get("name") else None
        # a move can help only where the same allocation binds with nothing outside the block held: every unit
        # below the function's ceilings free but the reserved ones, the hidden descriptor's and the block's raw ones
        _r, hidden_ur, _p, _up = _split_live(set(facts.hidden_desc_units))
        bare = vsass.ScratchPool(
            r=set(range(facts.budget["max_index"] + 1)) - set(pool.release_r), release_r=pool.release_r,
            ur=set(range(facts.ur_max_index + 1)) - hidden_ur - foot_ur - set(pool.release_ur),
            release_ur=pool.release_ur, p=set(range(7)) - foot_p, up=set(range(7)) - foot_up)
        anywhere = _refused(exp_lines, [(bare, {})], modes, {}, desc_hold,  # the rows' own footprints, no live sets
                            **dict(kw, parse=kw["parse_refs"], parse_preds=lambda ln: foot(ln)[2:],
                                     unreadable=lambda growing: {n for n in kw["unreadable"](growing)
                                                                 if n == 1 or n > facts.budget["max_index"]})) is None
        e.detail.update(_follows(exp_lines, widths, desc_tok, e.detail["name"], attempts, modes, holds, desc_hold, kw)
                        if e.detail.get("class") in ("R", "UR") else {})
        raise _vsass_refusal(e, facts, desc_tok, who, line=line, grow=grow, anywhere=anywhere,
                             to_end=bool(split_hold)) from None
    timings["allocate"] = round((time.perf_counter() - t0) * 1e3, 3)

    if desc_tok:
        desc_ur = int(alloc.mapping[desc_tok][2:])
        desc_pair = {f"UR{desc_ur}", f"UR{desc_ur + 1}"}
    concrete = alloc.lines
    body_concrete = concrete[prefix_len:]
    _hidden_desc_writes(body_rows, body_concrete, facts, arch, who)
    # the scratch probes re-render the rows as they were before placement
    spill_grow = _static_checks(body_rows, body_concrete, inst, unit_map,
                                releases_eff, alloc.mapping, facts, desc_pair,
                                raw_admitted, who, cfg=cfg,
                                body_pre=exp_lines[prefix_len:],
                                bind_scratch=set(desc_hold))
    timings["checks"] = round((time.perf_counter() - t0) * 1e3, 3)

    rows_out = [BlockRow(text=concrete[i], control=prefix[i].control, source_line=None,
                         note=prefix[i].note) for i in range(prefix_len)]
    # a block that may split the warp is reconverged at its end by bind's own rows around it
    reconverge = _reconverge(cfg, facts, who)
    if reconverge:
        rows_out.append(BlockRow(text=reconverge["bssy"], control=None, source_line=None, note=RECONVERGE_NOTE))
        warnings.append(
            f"{who}: bind added its own `{reconverge['bssy']}` before the block and `{reconverge['bsync']}` "
            f"after it, because {reconverge['why']}; the block's rows are unchanged"
            + (". The block loops, so if a lane waits in it for a lane past the block (a hand-off through "
               "memory), it now waits forever: that lane waits at the BSYNC" if cfg.loop_spans else ""))
    body_at = len(rows_out)         # the person's first row
    for row, txt in zip(body_rows, body_concrete):
        rows_out.append(BlockRow(
            # a raw word ships; keep nvdisasm's spelling so kernelbox's decode check compares like with like
            text=row.text if row.word is not None else txt,
            control=row.control, source_line=row.line,
            note=ldgsts_guard.NOTE if id(row) in guard_ids else None,
            word=row.word,
            stall_only=row.stall_only, sb_only=row.sb_only))
    if reconverge:
        rows_out.append(BlockRow(text=reconverge["bsync"], control=None, source_line=None, note=RECONVERGE_NOTE))
    canonicalized = (_assemble(rows_out, assembler_check, who, arch) if assembler_check is not None else [])
    timings["total"] = round((time.perf_counter() - t0) * 1e3, 3)

    # vsass owns the highest+3 growth law; never re-apply it here
    want = max(alloc.regcount_after or 0, raw_grow or 0, spill_grow or 0)
    regcount_after = want if want > rc else None

    # Binder keys always use the authored dollar namespace. Scratch keys remain
    # allocator tokens, so a binder and scratch with the same name cannot collide.
    mapping: Dict[str, str] = {"$" + n: ",".join(u) for n, u in unit_map.items()}
    mapping.update({n: r for n, r in alloc.mapping.items() if n not in desc_hold})
    pool_source = {n: r for n, r in alloc.pool_source.items() if n not in desc_hold}
    released_out = {u: body_at + k + 1 for u, k in releases.items()}
    report: Dict[str, Any] = {
        "function": inst.function, "block": block.id, "index": inst.index,
        "arch": arch, "mode": mode,
        "block_sched": (block.options or {}).get("sched"),
        # the block asked the build to set its .reuse flags (patch._rows_of marks its rows); only when set
        **({"auto_reuse": True} if (block.options or {}).get("auto_reuse") else {}),
        "alloc_mode": alloc_mode if (alloc.mapping or alloc_mode == "grow")
        else "none",
        "prefix_rows": prefix_len,
        "regcount": {"before": rc, "after": regcount_after},
        "desc": {"ur": desc_ur, "materialized": desc_materialized},
        "released": dict(released_out),
        "auto_released": {u: body_at + k + 1
                          for u, k in auto_releases.items()},
        # bind's own BSSY and BSYNC around a block that may split the warp, and why
        "reconverge": ({"barrier": reconverge["barrier"], "rows": [body_at - 1, len(rows_out) - 1],
                        "why": reconverge["why"]} if reconverge else None),
        "scratch_reuse": True,
        "scratch_loop_reservations": bool(cfg.back_spans),
        # only on a block that has no fit unless a scratch register is reused inside a loop (_allocate's last rung)
        **({"scratch_loop_reuse": True} if loop_reuse else {}),
        "async_holds": async_holds,
        "hold_until": holds if async_holds == "honored" else {},
        "pool_source": dict(pool_source),
        "canonicalized": canonicalized,
        "cfg": _cfg_report(cfg),
        "raw_words": raw_report,
        # every raw word may also touch these (sweep._block_effect)
        "raw_clobber": clob,
        "ldgsts_guard": guard_lines,
        "registers": registers,
        "warnings": warnings,
        "timings_ms": timings,
    }
    if getattr(inst, "arrays", None):
        # each array's length and element width as the compile fixed them (docs/INLINE_SASS.md §26)
        report["arrays"] = arrays.describe(list(inst.arrays.values()))
    return BindResult(
        rows=rows_out, mapping=mapping, released=released_out,
        regcount_after=regcount_after, desc_ur=desc_ur,
        desc_materialized=desc_materialized,
        pool_source=dict(pool_source), report=report,
        binder_lines={name: bv.home_line for name, bv in inst.binders.items()
                      if getattr(bv, "home_line", None) is not None})


_BIND_SIGNATURE = inspect.signature(_bind_instance_locked)
