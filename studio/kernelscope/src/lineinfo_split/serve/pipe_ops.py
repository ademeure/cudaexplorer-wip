"""``POST /api/sass_pipe``: the SM pipeline model of one posted SASS listing
(``lineinfo_split.pipemodel``; docs/PIPELINE_VIEW.md). Per row: the one-warp
walk's issue cycle, unit and busy time, readiness, guard, barriers, registers
and operand reads by bank. Pure and bounded. ``mem_cycles`` sets the 32-bit global load
latency (default the arch's measured L1 hit); ``head`` answers the first rows
early with the values the whole reply gives them. An arch without a pipe law is
answered ``calibration: "uncalibrated"`` with a warning. Answers are kept by
what they are computed from, in process and in the serve's work dir
(``pipe_memo.py``), so a listing modelled once is answered again without the
model by the serve and its workers, a restart included.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import threading
from rsi_core import distribution, forksafe
import time
from collections import OrderedDict
from concurrent.futures import Future, TimeoutError
from itertools import repeat
from operator import add, and_
from typing import Optional, Tuple

from rsi_core import identity, serve_mode

from .. import bank_timing, bankmodel, items, pipecells, pipemodel, pipewalk, product_cache
from ..occupancy import canon_arch
from . import bank_ops, listing_src, long_function, pipe_memo, pipe_text
from .op_reads import checked_read, hand_back
from .validate import _ARCH_RE, _MAX_BODY, _OpConfig, _exc_payload, _ms, _req_name, keys_hint, refuse, \
    unknown_keys

_KEYS = frozenset({"arch", "function", "ic", "sass", "rw", "regs", "blocks",
                   "edges", "mem_cycles", "warps", "bank_stall_hides", "switch",
                   "guard_off", "guard_on", "head",
                   "name", "patch_id", "generation", "rows", "format", "section",
                   "block_line", "instance", "src_lines", "loop_iters", "perspectives",
                   "save_tsv", "tsv_path"})
# reply forms: the pane's columns, one text line a row, one object a row, or atomic TSV
_FORMATS = ("json", "text", "rows", "tsv")
_TEXT_KEEP = ("ok", "schema", "arch", "n", "calibration", "silicon", "warning", "mem_cycles",
              "mem_default", "mem_source", "warps", "bank_law_arch", "bank_absent", "listing_sha256",
              "function", "name", "patch_id", "listing", "tail_hidden", "stale_warning", "elapsed_ms", "section")
# what blocks: "sass" keeps of the walk it shares, besides each block's summary
_BLOCKS_PROV = ("calibration", "silicon", "warning", "mem_cycles", "mem_default", "mem_source", "warps",
                "bank_law_arch", "bank_absent")
PIPES_SCHEMA = "kernelscope/sass_pipes@1"
# no timing law: the serve's sass-isa checkout (root CLAUDE.md rule 2)
_TIMING_HINT = ("the serve's sass-isa checkout has no timing law (sass-isa/timing/resolve.py): "
                "point SASS_ISA_ROOT at a current sass-isa checkout and restart the serve")
_MAX_REGS = 1024
# register marks per row: real rows name up to 86, and a tcgen05 load writes up to 128
_MAX_MARKS = 256
_MAX_TEXT = 512
_MAX_HEAD = 4096
_HEX32 = re.compile(r"^[0-9a-fA-F]{1,32}$")

_MEMO_CAP = 6
# and at most this many bytes across kept replies, as reply_bytes counts them; a reply larger than
# the whole budget is not kept here (the work dir's memo can still keep it)
_MEMO_BYTES = 200 << 20
_MEMO: "OrderedDict[tuple, dict]" = OrderedDict()
_MEMO_SIZE: "dict[tuple, int]" = {}
# whole answers the work dir gave once (_read_again)
_READ_ONCE: "OrderedDict[tuple, None]" = OrderedDict()
_READ_ONCE_CAP = 64
_MEMO_LOCK = forksafe.fresh(threading.Lock())
_RETAIN_LOCK = forksafe.fresh(threading.RLock())
_MEMO_EPOCH = 0
# heads are kept apart, so small replies never push a whole one out
_HEAD_MEMO: "OrderedDict[tuple, dict]" = OrderedDict()
# answers being computed, by key: another ask of the same answer (the serve's prime, a second page) waits for it
# and reads it kept instead of running the model again
_INFLIGHT: "dict[tuple, Future]" = {}
#: how long an ask waits for another's computation before it runs the model itself
_JOIN_S = 120.0
#: the one pipeline model a page's ask runs in the serve at a time (op_reads.pipe_page_read), as the prime runs one:
#: another ask that would model waits for it as long as a join waits (_JOIN_S), then goes to the kernel's lane
_SERVE_MODEL = forksafe.fresh(threading.Lock())


def _memory(name, shared):
    return product_cache.memory_memo((__name__, name), shared)



def pipe_caps() -> dict:
    """``/api/status`` ``sass_pipe``: archs with a measured timing law (others get a warning), and
    the most bytes a posted listing may take, so a page refuses a bigger one before it uploads it."""
    laws = pipemodel.known_laws()
    return {"available": True, "laws": laws, "schema": pipemodel.SCHEMA,
            "law_sha": pipemodel.law_digest(),
            "pipes": PIPES_SCHEMA, "max_request_bytes": _MAX_BODY}


_SEND = ("send {name, function} to read the listing the SASS pane shows (an agent's way), or post "
         "the listing as the flow ships it: arch, ic (hex per flow idx), sass (text per flow idx), "
         "rw, regs, blocks, edges")


def _needs_section(rows: int, subject: str = "this listing") -> Tuple[int, dict]:
    """A long listing's refusal; webui/sasspipe.js shows the same error without asking."""
    return long_function.needs_section(
        rows, subject, "the pipeline model",
        "send 'section': [lo, hi] with the name (flow idx of whole blocks, at most "
        f"{long_function.LONG_FUNCTION_ROWS:,} rows), or post one section's own ic, sass, rw, regs, blocks and "
        "edges; a 'rows' window is no section")


def _bad(error: str, hint: str = _SEND) -> Tuple[int, dict]:
    """A malformed request; ``hint`` defaults to how to send a listing."""
    return refuse(400, "request", "bad_request", error, hint=hint)


def _section(body: dict):
    """A request by name with 'section': its body cut to those whole blocks (listing_src.cut_section), and
    'rows' moved from flow idx into the section. -> ``(body, cut, None)`` or ``(None, None, refusal)``."""
    whole = [k for k in ("switch", "guard_off", "guard_on") if k in body]
    if whole:
        return None, None, _bad(f"{', '.join(whole)} name rows of the whole function: send them without "
                                "'section'")
    body, cut, err = listing_src.cut_section(body, body["section"])
    if err is not None:
        return None, None, err
    rows = body.get("rows")
    if isinstance(rows, list) and len(rows) == 2 and all(type(v) is int for v in rows):
        if not cut["lo"] <= rows[0] < cut["hi"]:
            return None, None, _bad(f"'rows' starts at idx {rows[0]}, outside the section "
                                    f"[{cut['lo']}, {cut['hi']}]",
                                    hint="send 'rows' inside the section, or omit it for all its rows")
        body["rows"] = [rows[0] - cut["lo"], rows[1] - cut["lo"]]
    return body, cut, None


def _bank_law(canon: str):
    """(law, mode, law arch, why there is none) via bank_ops.resolve_bank_law."""
    r = bank_ops.resolve_bank_law(canon)
    return r.law, r.mode, r.law_arch, r.why


def _bank(canon: str, law, mode: str, listing, head=None):
    """The bank model's subset the view draws, or (None, why); ``head`` keeps its ``head_cut`` check."""
    if law is None:
        return None, f"no register-bank law for {canon}"
    try:
        ports_of = bankmodel.schema_ports(canon, law)
    except bankmodel.PortsUnavailable as e:
        return None, str(e)
    try:
        res = bankmodel.analyze(law, listing, ports_of, hit_rows=True, head=head,
                                items=mode == "marginal")
    except Exception as e:
        return None, f"the bank model failed: {type(e).__name__}: {e}"
    # hset: the row that set each hit's entry; held_at/held/entries: the reuse entries before
    # each row's reads (the view's reuse cache); why/reasons: an unknown row's reason
    keep = ["banks", "kind", "flags", "reads", "at", "ops", "hset", "held_at", "held", "entries",
            "why", "reasons",
            # stale-reuse hazards, named by the bank column's hover
            "hazards", "head_cut"]
    if mode == "marginal":
        # prefetch: the walk's own input (pipewalk._Prefetch), never part of the reply
        keep += ["conf", "stall", "free", "prefetch"]
    out = {k: res[k] for k in keep if k in res}
    # the walk's stall-1 gap where no timing law measured one (pipewalk.Walk)
    out["floor"] = list(law.floor)
    # an IMAD.WIDE's two half-rows read in their own cycles (pipebank.row_reads' peak)
    split_wide = law.split_wide
    lawsum = res.get("law") or {}
    out["law"] = {k: lawsum.get(k) for k in ("arch", "silicon", "status", "rule",
                                             "clear_on_yield", "merge", "law_from")
                  if k in lawsum}
    out["law"]["split_wide"] = split_wide
    return out, None


def _head_bank(canon: str, law, mode: str, listing, m: int):
    """The bank answer for the first ``m`` rows, each the whole listing's value.
    A shorter cut than the straight-line region is taken only when nothing those
    rows got looked past it (no live reuse entry, no ``marginal`` walk off it)."""
    n = len(listing.ics)
    end = next((j for j in range(m, n) if listing.reset[j]), n)
    cut = min(end, m + bank_timing.WALK + 1)
    while True:
        blist = bankmodel.Listing(listing.ics[:cut], listing.reads[:cut], listing.writes[:cut],
                                  listing.reset[:cut])
        bank, why = _bank(canon, law, mode, blist, head=m)
        hc = (bank or {}).pop("head_cut", None) if bank else None
        if bank is None or cut >= end or (
                hc is not None and (hc["live_min"] is None or hc["live_min"] >= m)
                and not (mode == "marginal" and hc["edge"])):
            return bank, why
        cut = min(end, 2 * cut)


def _class_table(canon: str):
    """latency.py's class table (estimates for variable-latency rows) and its digest, read once for
    the key and the model alike, so an answer is the table its key names; (None, None) when it
    does not read (the model then reads it itself)."""
    try:
        from .. import latency as _lat
        tbl = _lat.calibrated_class_table(canon) or {}
        return tbl, hashlib.sha256(repr(sorted(
            (k, getattr(v, "completion", None), getattr(v, "read_release", None),
             getattr(v, "provenance", None)) for k, v in tbl.items())).encode()).hexdigest()[:16]
    except Exception:
        return None, None


# the model's lookups by form, shared by the calls of one arch and data (pipewalk.Memos): a new listing
# of the same kernel reuses them. Two contexts; one that grows past its cap starts over (a megakernel
# listing fills about 24k of it; at about 900 bytes an entry, some 45 MB per context)
_SHARED: "OrderedDict[tuple, pipewalk.Memos]" = OrderedDict()
_SHARED_CAP = 2
_SHARED_MAX = 48_000


def _shared_memos(ctx: tuple, *, epoch=None) -> "pipewalk.Memos":
    shared = _memory('walks', _SHARED)
    with _MEMO_LOCK:
        if shared is None or epoch is not None and epoch != _MEMO_EPOCH:
            return pipewalk.Memos()
        m = shared.get(ctx)
        if m is None or m.size() > _SHARED_MAX:
            m = shared[ctx] = pipewalk.Memos()
        shared.move_to_end(ctx)
        while len(shared) > _SHARED_CAP:
            shared.popitem(last=False)
    return m


def _drop_shared(ctx: tuple) -> None:
    shared = _memory('walks', _SHARED)
    with _MEMO_LOCK:
        if shared is not None:
            shared.pop(ctx, None)


_SMALL_INTS = range(-5, 257)
_INTS, _STRS = {int, bool}, {str}
_LIST0, _DICT0 = sys.getsizeof([]), sys.getsizeof({})
#: what reply_bytes says for a reply holding a type it does not count: more than any budget
UNCOUNTED = 1 << 62


#: from this size up, glibc may give an allocation pages of its own (its mmap threshold starts at
#: 128 KiB and only grows)
_PAGED = 1 << 16


def _alloc(n: int) -> int:
    """The bytes an allocation of ``n`` takes from CPython's allocator and glibc's malloc (without
    transparent huge pages): rounded to 16 bytes, with malloc's header (at most 16 after rounding)
    above 512 bytes, and in whole 4 KiB pages with that header from 64 KiB."""
    if n >= _PAGED:
        return (n + 16 + 4095) & ~4095
    return ((n + 15) & ~15) + (16 if n > 512 else 0)


def _allocs(sizes) -> int:
    """:func:`_alloc` summed over ``sizes``, in C but for the rare paged ones."""
    sizes = list(sizes)
    big = list(filter((_PAGED - 1).__lt__, sizes))
    return (sum(map(and_, map(add, sizes, repeat(15)), repeat(-16)))
            + 16 * sum(map((512).__lt__, sizes))
            + sum(_alloc(n) - ((n + 15) & ~15) - 16 for n in big))


def reply_bytes(reply) -> int:
    """At least the bytes a reply holds, counting every object it reaches as its own (a shared one
    is counted at each place it is reached), or UNCOUNTED when it holds anything but dicts, lists,
    tuples, strings, ints, floats, booleans and None. A list's items and a dict's table are
    allocations of their own beside the object. A list of ints or of strings is counted in C."""
    size = sys.getsizeof
    total, todo = 0, [reply]
    while todo:
        v = todo.pop()
        t = type(v)
        if t is list or t is tuple:
            n = size(v)
            if t is tuple:
                total += _alloc(n)
            else:
                total += _alloc(_LIST0) + (_alloc(n - _LIST0) if n > _LIST0 else 0)
            if not v:
                continue
            kinds = set(map(type, v))
            if kinds <= _INTS and -(1 << 60) < min(v) and max(v) < 1 << 60:
                # every int outside the interpreter's shared small ones is an object of its own,
                # 28 or 32 bytes below 2**60
                total += 32 * (len(v) - sum(map(_SMALL_INTS.__contains__, v)))
            elif kinds == _STRS:
                total += _allocs(map(size, v))
            else:
                todo.extend(v)
        elif t is dict:
            # 16 bytes spare for a split table's values, an allocation of their own
            n = size(v)
            total += _alloc(_DICT0) + (_alloc(n - _DICT0) + 16 if n > _DICT0 else 0)
            todo.extend(v)
            todo.extend(v.values())
        elif t is str or t is float:
            total += _alloc(size(v))
        elif t is int:
            if v not in _SMALL_INTS:
                total += _alloc(size(v))
        elif v is not None and t is not bool:
            return UNCOUNTED
    return total


def _read_again(key: tuple) -> bool:
    """Whether the work dir answered ``key`` before in this process. Only a second read keeps the
    answer in the process, so a restart that reads many answers once counts none of them."""
    read_once = _memory('read_once', _READ_ONCE)
    if read_once is None:
        return False
    with _MEMO_LOCK:
        if key in read_once:
            del read_once[key]
            return True
        read_once[key] = None
        while len(read_once) > _READ_ONCE_CAP:
            read_once.popitem(last=False)
        return False


def _keep(memo: OrderedDict, key: tuple, hit: dict, *, epoch=None) -> None:
    if memo is None:
        return
    whole = _memory('replies', _MEMO)
    heads = _memory('heads', _HEAD_MEMO)
    sizes = _memory('sizes', _MEMO_SIZE)
    size = reply_bytes(hit) if memo is whole else 0
    with _MEMO_LOCK:
        if epoch is not None and epoch != _MEMO_EPOCH:
            return
        if size > _MEMO_BYTES:
            return
        memo[key] = hit
        while heads is not None and len(heads) > _MEMO_CAP:
            heads.popitem(last=False)
        if memo is not whole:
            return
        sizes[key] = size
        for k in [k for k in sizes if k not in whole]:
            del sizes[k]
        while len(whole) > _MEMO_CAP or sum(sizes.get(k, size) for k in whole) > _MEMO_BYTES:
            sizes.pop(whole.popitem(last=False)[0], None)


def _claim(key: tuple):
    """The pending computation and whether this caller owns it."""
    inflight = _memory('inflight', _INFLIGHT)
    if inflight is None:
        return Future(), True
    with _MEMO_LOCK:
        pending = inflight.get(key)
        if pending is not None:
            return pending, False
        pending = inflight[key] = Future()
        return pending, True


def _claim_served(key: tuple, deadline: float):
    """A page's ask in the serve (op_reads.pipe_page_read): ``(pending, owner, slot)``. It joins a computation of
    ``key`` already running and holds no slot, or owns the computation and holds the serve's one model slot,
    decided under one lock so no owner runs without the slot; ``(None, False, False)`` when the slot stayed taken
    past ``deadline`` (time.monotonic)."""
    inflight = _memory('inflight', _INFLIGHT)
    slot = False
    while True:
        with _MEMO_LOCK:
            pending = inflight.get(key) if inflight is not None else None
            if pending is not None:
                if slot:
                    _SERVE_MODEL.release()
                return pending, False, False
            if slot or _SERVE_MODEL.acquire(blocking=False):
                pending = Future()
                if inflight is not None:
                    inflight[key] = pending
                return pending, True, True
        if not _SERVE_MODEL.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return None, False, False
        slot = True


def _release(key: tuple) -> None:
    inflight = _memory('inflight', _INFLIGHT)
    with _MEMO_LOCK:
        if inflight is not None:
            inflight.pop(key, None)


def _columns(cfg, body, **options):
    """Use the same validation, work limits, model and memo for every variant."""
    keys = ("arch", "function", "ic", "sass", "rw", "regs", "blocks", "edges", "mem_cycles",
            "warps", "bank_stall_hides", "switch", "guard_off", "guard_on")
    req = {k: body[k] for k in keys if k in body}
    status, result = op_sass_pipe(cfg, dict(req, **options))
    return (result, None) if result.get("ok") else (None, (status, result))


def _most_warps(body) -> int:
    """The most warps a request walks, its perspectives' included (``true`` holds the built-in 8-warp row).
    Read before the checks, so a value they will refuse counts as one warp."""
    ws = [body.get("warps", 1)]
    p = body.get("perspectives")
    if p is True:
        ws.append(8)
    elif isinstance(p, list):
        ws += [item.get("warps", 1) for item in p if isinstance(item, dict)]
    return max((w for w in ws if isinstance(w, int) and not isinstance(w, bool)), default=1)


def _sass_blocks(cfg, listing, body, canon, fmt, t0):
    """Summarize the first shipped copy of each source block, sharing each covering walk."""
    from . import pipe_scope
    blocks, err = pipe_scope.resolve_sass_blocks(cfg, listing.name, listing)
    if err:
        return err
    sections = {}
    for b in blocks:
        spans = b.pop("spans")
        b.update(instances=len(spans), instance_spans=spans, rows=spans[0] if spans else None)
        if not spans:
            continue
        section = (0, listing.n)
        if listing.n > long_function.LONG_FUNCTION_ROWS:
            section = tuple(pipe_scope.covering_section(body["blocks"], *spans[0]))
        sections.setdefault(section, []).append(b)
    if not sections:
        # no block shipped in this function: one walk still gives the reply the model's provenance (its load
        # baseline and an uncalibrated arch's warning)
        sections[(0, listing.n) if listing.n <= long_function.LONG_FUNCTION_ROWS
                 else (0, body["blocks"][0]["last"] + 1)] = []
    prov = {}
    for (lo, hi), group in sections.items():
        sub = body
        if (lo, hi) != (0, listing.n):
            sub, _, err = listing_src.cut_section(body, [lo, hi])
            if err:
                return err
        result, err = _columns(cfg, sub)
        if err:
            return err
        # the model's provenance (an uncalibrated arch's warning, the load baseline and its source) rides along,
        # as on every other form
        prov = prov or {k: result[k] for k in _BLOCKS_PROV if k in result}
        held = pipe_text.setters(result, sub["sass"])
        for b in group:
            first, end = b["rows"]
            b["summary"] = pipe_scope.summarize_slice(result, sub["sass"], first - lo, end - lo,
                                                       base=lo, blockers_limit=3, held=held)
    mc = prov.get("mem_cycles", body.get("mem_cycles"))
    warps = prov.get("warps", body.get("warps", 1))
    reply = dict(listing.head(), ok=True, schema=pipemodel.SCHEMA)
    reply.update(prov)
    reply.update(mem_cycles=mc, warps=warps, n=listing.n, blocks_count=len(blocks), elapsed_ms=_ms(t0))
    if (warps or 1) > 1:
        reply["note"] = ("each block's cycles are the one-warp walk; the several-warp timing is in a "
                         "block_line request's format json")
    if fmt == "tsv":
        return pipe_scope.tsv_reply(cfg, body, reply, pipe_scope.format_sass_blocks_tsv(blocks))
    text = pipe_scope.format_sass_blocks_text(blocks, f"{listing.name} {listing.function}", canon,
                                              "default" if mc is None else mc, warps)
    if prov.get("warning"):
        text += f"\nwarning: {prov['warning']}"
    reply.update(sass_blocks=blocks, text=text)
    return 200, reply


def op_sass_pipe(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """SM pipeline model of one SASS listing: per row, the issue cycle of a
    one-warp straight-line walk, the unit and its busy time, when the result
    can be used, the guard predicate, the barriers, the registers written and
    the operand reads by port and bank, under the arch's measured pipe law
    (docs/PIPELINE_VIEW.md)."""
    t0 = time.monotonic()
    served = checked_read(body)           # the pane's own ask, answered in the serve (op_reads.pipe_page_read)
    with _MEMO_LOCK:
        memo_epoch = _MEMO_EPOCH
    if "mem_level" in body:
        # the memory-level model is gone: say what replaced it
        return refuse(400, "request", "unknown_key",
                      "/api/sass_pipe: 'mem_level' was removed on 2026-09-29 with the memory-level "
                      "model; send 'mem_cycles' instead: the baseline cycles a 32-bit global load takes "
                      f"to return its data, an integer {pipemodel.MEM_CYCLES_MIN}..{pipemodel.MEM_CYCLES_MAX} "
                      "(default: the arch's measured L1-hit latency)",
                      hint=keys_hint("sass_pipe"),
                      detail={"unknown": ["mem_level"], "allowed": sorted(_KEYS)})
    err = unknown_keys(body, _KEYS, "sass_pipe")
    if err:
        return err
    from . import pipe_scope
    block_line = body.get("block_line")
    instance = body.get("instance", 0)
    src_lines = body.get("src_lines")
    sass_blocks_mode = body.get("blocks") == "sass"
    loop_iters = body.get("loop_iters", 1)
    persp_raw = body.get("perspectives")
    if "block_line" in body and (isinstance(block_line, bool) or not isinstance(block_line, int) or block_line < 1):
        return _bad("'block_line' must be a source line number >= 1")
    if "instance" in body and (isinstance(instance, bool) or not isinstance(instance, int) or instance < 0):
        return _bad("'instance' must be an integer >= 0")
    if "instance" in body and "block_line" not in body:
        return _bad("'instance' requires 'block_line'")
    if "src_lines" in body and (not isinstance(src_lines, list) or len(src_lines) != 2
                                or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in src_lines)
                                or src_lines[0] > src_lines[1]):
        return _bad("'src_lines' must be [lo, hi] inclusive source lines (1 <= lo <= hi)")
    if "loop_iters" in body and (isinstance(loop_iters, bool) or not isinstance(loop_iters, int)
                                 or not 1 <= loop_iters <= pipe_scope.MAX_LOOP_ITERS):
        return _bad(f"'loop_iters' must be an integer 1..{pipe_scope.MAX_LOOP_ITERS}")
    save_tsv = body.get("save_tsv", False)
    if not isinstance(save_tsv, bool):
        return _bad("'save_tsv' must be true or false")
    raw_tsv_path = body.get("tsv_path")
    if "tsv_path" in body and (not isinstance(raw_tsv_path, str) or not raw_tsv_path.strip()):
        return _bad("'tsv_path' must be a non-empty file path string")
    scope_selectors = [k for k, on in (("block_line", "block_line" in body),
                                      ("src_lines", "src_lines" in body),
                                      ("blocks: \"sass\"", sass_blocks_mode),
                                      ("section", "section" in body)) if on]
    if len(scope_selectors) > 1:
        return _bad(f"send only one of {', '.join(scope_selectors)}")
    L = cut = None
    sass_block_info = src_lines_info = None
    if any(k in body for k in ("src_lines", "block_line")) or sass_blocks_mode:
        if "rows" in body:
            return _bad("'rows' cannot override a source selection")
    if (loop_iters > 1 or sass_blocks_mode) and any(k in body for k in ("guard_on", "guard_off", "switch")):
        return _bad("trace row overrides require a single walk of the original listing")
    if sass_blocks_mode and (loop_iters > 1 or persp_raw is not False and "perspectives" in body):
        return _bad("select a 'block_line' for 'loop_iters' or 'perspectives'")
    if listing_src.by_name(body):
        posted = sorted(k for k in ("arch", "ic", "sass", "rw", "regs", "blocks", "edges")
                        if k in body and not (k == "blocks" and sass_blocks_mode))
        if posted:
            return _bad(f"send the listing by 'name' or post it, not both (posted: {posted})")
        L, err = listing_src.load(cfg, body, "sass_pipe")
        if err is not None:
            return err
        if served and L.n > _PRIME_ROWS:
            # the serve models in its own process only the listings its prime takes (op_reads.pipe_page_read)
            return hand_back(f"{L.n:,} rows, more than the {_PRIME_ROWS:,} the serve models itself")
        req_extras = {k: v for k, v in body.items()
                      if k not in listing_src.KEYS and not (k == "blocks" and sass_blocks_mode)}
        if block_line is not None:
            sass_block_info, err = pipe_scope.resolve_block_line(cfg, L.name, L, block_line, instance)
        elif src_lines is not None:
            src_lines_info, err = pipe_scope.resolve_src_lines(cfg, L.name, L, src_lines)
        if err is not None:
            return err
        scope = sass_block_info or src_lines_info
        if scope:
            # A short function is walked whole, so the selection keeps what earlier blocks leave in flight, as
            # blocks: "sass" does (docs/LATENCY_MODEL.md). A long one is cut to the covering section, and so is
            # one the multi-warp walk could not take whole at the most warps the request walks.
            if (L.n > long_function.LONG_FUNCTION_ROWS
                    or pipemodel.mw_work_error(_most_warps(body), L.n)):
                req_extras["section"] = scope["section"]
            req_extras["rows"] = scope["rows"]
        body = dict(listing_src.post_body(L), **req_extras)
        if "section" in body:
            body, cut, err = _section(body)
            if err is not None:
                return err
    elif "patch_id" in body or "section" in body or "block_line" in body or "src_lines" in body or sass_blocks_mode:
        which = next(k for k in ("patch_id", "section", "block_line", "src_lines", "blocks") if k in body)
        return _bad(f"'{which}' reads a listing by name: send it with 'name' and 'function'")
    fmt = body.get("format", "tsv" if (save_tsv or raw_tsv_path is not None) else ("text" if L is not None else "json"))
    if fmt not in _FORMATS:
        return _bad(f"'format' must be one of {', '.join(_FORMATS)}, got {pipemodel.shown(fmt)}",
                    hint="text: one line a row (default by name); tsv: atomic columns + optional tsv_path spillover; "
                         "rows: one object a row; json: the pane's columns (default posted)")
    if (save_tsv or raw_tsv_path is not None) and fmt != "tsv":
        return _bad("'save_tsv' and 'tsv_path' are only supported with format \"tsv\"")
    if fmt != "json" and "head" in body:
        return _bad("'head' is the pane's bank-column prefix (format json); "
                    "the text, TSV and rows forms take 'rows': [lo, hi]",
                    hint="drop 'head' and send 'rows': [lo, hi] for a window of rows")
    arch = body.get("arch")
    if arch is None and L is None:
        return _bad("'arch' is required with a posted listing (the SM arch it was built for, "
                    "like sm_120a); a request by name reads it from the artifact")
    canon = canon_arch(arch) if isinstance(arch, str) else None
    if canon is None or not _ARCH_RE.match(canon):
        return _bad(f"'arch' must name an SM arch like sm_120a, got {pipemodel.shown(arch)}",
                    hint="GET /api/status sass_pipe.laws lists the archs with a measured "
                         "pipeline law; any other sm_<N> is answered uncalibrated")
    ic, sass, rw, regs = (body.get("ic"), body.get("sass"), body.get("rw"),
                          body.get("regs"))
    blocks, edges = body.get("blocks"), body.get("edges")
    # absent: the arch's measured L1 hit, never a constant
    mem_cycles = body.get("mem_cycles")
    why = pipemodel.mem_cycles_error(mem_cycles) if "mem_cycles" in body else None
    if why:
        try:
            d = pipemodel.mem_default(canon)
            dflt = f"{canon}'s, {d['value']} cycles ({d['status']})"
        except Exception:                        # the model refuses the table
            dflt = f"{canon}'s L1-hit latency"
        return refuse(400, "request", "bad_request", why,
                      hint=f"mem_cycles is the 32-bit global-load baseline; wider LDG adds its width cost; omit it for the "
                           f"default, {dflt}")
    warps = body.get("warps", 1)
    why = pipemodel.warps_error(warps)
    if why:
        return refuse(400, "request", "bad_request", why,
                      hint="warps is the warps per SMSP the SM runs; omit it for one warp alone")
    why = pipemodel.mw_arch_error(canon, warps)
    if why:
        return refuse(400, "request", "bad_request", why,
                      hint=f"the multi-warp walk takes {', '.join(pipemodel.MW_ARCHES)}; "
                           f"omit warps for one warp alone")
    hides = body.get("bank_stall_hides", False)
    if not isinstance(hides, bool):
        return refuse(400, "request", "bad_request",
                      f"'bank_stall_hides' must be true or false, got {pipemodel.shown(hides)}",
                      hint="true: one warp alone, a stall lets earlier bank reads drain; "
                           "omit it (false) and nothing hides a bank conflict")
    head = body.get("head")
    if isinstance(head, int) and not isinstance(head, bool) and 1 <= head <= _MAX_HEAD:
        if not (serve_mode.keep_nothing()):
            _HEAD_ASKED[0] = head
    if "head" in body and (isinstance(head, bool) or not isinstance(head, int)
                           or not 1 <= head <= _MAX_HEAD):
        return refuse(400, "request", "bad_request",
                      f"'head' must be an integer 1..{_MAX_HEAD} (the bank column's first rows), "
                      f"got {pipemodel.shown(head)}",
                      hint="omit head for the whole reply")
    if head is not None and warps != 1:
        return refuse(400, "request", "bad_request",
                      "'head' answers one warp's bank column: send it without 'warps'",
                      hint="ask the several-warp walk without head")
    if not isinstance(ic, list) or not ic:
        got = ("an empty list: the listing has no rows" if ic == [] else "none" if ic is None else
               {str: "a string", dict: "an object", bool: "a boolean"}.get(type(ic), "a number"))
        return _bad(f"'ic' must be a non-empty list of encodings, one per flow idx; got {got}")
    if len(ic) > long_function.LONG_FUNCTION_ROWS and not sass_blocks_mode:
        return _needs_section(len(ic), "this section" if cut else "this listing")
    window, err = listing_src.rows_window(body, len(ic))
    if err is not None:
        return err
    if window is not None and fmt == "json":
        return _bad("'rows' cuts the text and rows forms and also works with TSV. "
                    "The JSON columns always cover the whole listing.",
                    hint="add format \"tsv\" or \"text\" (or \"rows\"), or drop 'rows' for the whole json reply")
    persp_specs = None
    if "perspectives" in body and persp_raw is not False:
        persp_specs, err = pipe_scope.normalize_perspectives(persp_raw, body.get("mem_cycles"))
        if err:
            return err
    if fmt not in ("text", "tsv") and (persp_specs or loop_iters > 1 or sass_blocks_mode):
        return _bad("use format 'text' or 'tsv' for perspectives, loop iterations or __sass__ blocks")
    if sass_blocks_mode:
        return _sass_blocks(cfg, L, body, canon, fmt, t0)
    width = window[1] - window[0] if window else len(ic)
    work = width * loop_iters if loop_iters > 1 else len(ic)
    if work > long_function.LONG_FUNCTION_ROWS:
        return _needs_section(work, "this repeated loop")
    why = pipemodel.mw_work_error(warps, work)
    if why:
        return refuse(400, "request", "bad_request", why,
                      hint="send one block or loop body, or fewer warps")
    if not isinstance(sass, list) or len(sass) != len(ic):
        return _bad("'sass' must be a list with one text (or null) per 'ic' row")
    if not isinstance(rw, list) or len(rw) != len(ic):
        return _bad("'rw' must be a list with one entry per 'ic' row")
    for i, marks in enumerate(rw):
        # more marks than _MAX_MARKS is not a listing and would unbound the kept reply
        if marks is not None and (not isinstance(marks, list) or len(marks) > _MAX_MARKS):
            return _bad(f"rw[{i}] must be a list of at most {_MAX_MARKS} register marks")
    if not isinstance(regs, list) or len(regs) > _MAX_REGS \
            or not all(isinstance(r, str) for r in regs):
        return _bad(f"'regs' must be a list of at most {_MAX_REGS} names")
    if not isinstance(blocks, list) or not blocks \
            or not isinstance(edges, list):
        return _bad("'blocks' must be a non-empty list and 'edges' a list (the function's "
                    "flow.blocks and flow.edges)")
    base = cut["lo"] if cut else 0
    rlo, rhi = window or (0, len(ic))
    original_blocks, original_n = blocks, len(ic)
    if loop_iters > 1:
        # the repeat replaces the flow and keeps only the loop's rows, so the posted rows and flow are checked
        # first, as a single walk checks them
        bad = next((i for i, h in enumerate(ic)
                    if h is not None and not (isinstance(h, str) and _HEX32.match(h))), None)
        if bad is not None:
            return _bad(f"ic[{bad}] must be up to 32 hex digits or null")
        try:
            bankmodel.listing_from_flow([int(h, 16) if isinstance(h, str) and _HEX32.match(h) else None for h in ic],
                                        rw, regs, blocks, edges)
        except ValueError as e:
            return _bad(f"the posted flow is malformed: {e}")
        body = pipe_scope.loop_body_from_slice(body, rlo, rhi, loop_iters)
        ic, sass, rw, blocks, edges = (body[k] for k in ("ic", "sass", "rw", "blocks", "edges"))
    ics = []
    for i, h in enumerate(ic):
        if h is None:
            ics.append(None)
        elif isinstance(h, str) and _HEX32.match(h):
            ics.append(int(h, 16))
        else:
            return _bad(f"ic[{i}] must be up to 32 hex digits or null")
    switch = body.get("switch")
    why = pipemodel.switch_error(switch, ics) if "switch" in body else None
    if why:
        return refuse(400, "request", "bad_request", why,
                      hint="send 'switch' only for a listing that is a path the warp followed (a trace): "
                           "the model never guesses divergence from the code; omit it for none")
    for i, s in enumerate(sass):
        if s is not None and (not isinstance(s, str) or len(s) > _MAX_TEXT):
            return _bad(f"sass[{i}] must be a text of at most {_MAX_TEXT} "
                        f"characters or null")
        if ics[i] is not None and not (isinstance(s, str) and s.strip()):
            # an encoded row without text would vanish from the walk
            return _bad(f"sass[{i}] is missing: ic[{i}] has an encoding, so the row needs its "
                        f"text (the walk reads the opcode from it); send both, or null in both "
                        f"for an idx with no instruction")
    gkeys = {}
    for k_, o_ in (("guard_off", "guard_on"), ("guard_on", None)):
        if k_ in body:
            # rows a path says are off or on for every active lane: never both
            why = pipemodel.guard_error(k_, body[k_], ics, sass,
                                        body.get(o_) if o_ and isinstance(body.get(o_), list) else None)
            if why:
                return refuse(400, "request", "bad_request", why,
                              hint="send '%s' only for a listing that is a path the warp followed (a trace): "
                                   "the model never guesses a guard's value; omit it for none" % k_)
            gkeys[k_] = body[k_]
    try:
        digest = hashlib.sha256(json.dumps(
            [ic, sass, rw, regs, blocks, edges], separators=(",", ":"),
            sort_keys=True).encode()).hexdigest()
    except (TypeError, ValueError) as e:
        return _bad(f"the posted listing is not plain JSON: {e}")
    blaw, mode, bank_arch, no_law = _bank_law(canon)
    # every input the answer depends on, files by their content; the first five (the arch and its
    # data) are what the model's lookups by form depend on
    classes, class_digest = _class_table(canon)
    key = (canon, pipe_memo.data_stamp(canon), getattr(blaw, "digest", None) or no_law, class_digest,
           pipe_memo.by_content(pipemodel.contract_stamp()), digest,
           mem_cycles, warps, hides, None if switch is None else tuple(sorted(set(switch))),
           *(None if k_ not in gkeys else tuple(sorted(set(gkeys[k_]))) for k_ in ("guard_off", "guard_on")),
           head)
    memo = _memory('replies', _MEMO) if head is None else _memory('heads', _HEAD_MEMO)
    with _MEMO_LOCK:
        hit = memo.get(key) if memo is not None else None
        if hit is not None:
            memo.move_to_end(key)
    private = serve_mode.keep_nothing()
    disk = pipe_memo.disk_dir(cfg) if hit is None and not private else None
    dk = pipe_memo.disk_key(key) if disk else None
    if dk is not None:
        hit = pipe_memo.get(disk, dk)
        if hit is not None and (head is not None or _read_again(key)):
            _keep(memo, key, hit, epoch=memo_epoch)
    def model():
        """The answer computed and kept, or a refusal."""
        try:
            listing = bankmodel.listing_from_flow(ics, rw, regs, blocks, edges)
        except ValueError as e:
            return None, _bad(f"the posted flow is malformed: {e}")
        if blaw is None:
            bank, why = None, no_law or f"no register-bank law for {canon}"   # the resolver's reason
        elif head is None:
            bank, why = _bank(canon, blaw, mode, listing)
        else:
            bank, why = _head_bank(canon, blaw, mode, listing, min(head, len(ics)))
        try:
            hit = pipemodel.analyze(canon, sass, ics, rw, regs, blocks,
                                    bank=bank, bank_mode=mode if bank else "none", edges=edges, classes=classes,
                                    bank_reset=listing.reset,
                                    mem_cycles=mem_cycles, warps=warps, bank_stall_hides=hides,
                                    switch=switch, head=head, _memos=_shared_memos(key[:5], epoch=memo_epoch), **gkeys)
        except pipemodel.TimingUnavailable as e:
            return None, refuse(200, "timing", "timing_unavailable", str(e),
                                hint=_TIMING_HINT)
        except Exception as e:
            # the model's failure, not the request's: a code and what to do
            return None, (200, _exc_payload("model", e, code="model_error", hint=(
                "the pipeline model failed on this listing (not a malformed request); the same "
                "request reproduces it: report it with the request (the whole listing is walked, "
                "whatever 'rows' window is asked)")))
        if head is not None and bank:
            bank = {"hazards": [h for h in bank.get("hazards") or ()
                                if h.get("row", -1) < hit["n"] or h.get("set_at", -1) < hit["n"]],
                    "law": bank.get("law")}
        hit["bank"] = {k: v for k, v in bank.items() if k != "prefetch"} if bank else bank
        # no bank data: every t after a fixed row's reads is a lower bound
        pipemodel.bound_unbanked(hit)
        # each row's bank cycles, None where unknown (never the model's padded 0): what the page draws
        hit["bcy"] = pipecells.bank_cells(hit)
        hit["bank_law_arch"] = bank_arch if bank else None
        # `bank_why` is the bank column's reason table
        hit["bank_absent"] = why
        hit["listing_sha256"] = digest
        if pipe_memo.data_stamp(canon) != key[1] or pipe_memo.by_content(pipemodel.contract_stamp()) != key[4]:
            # a data file changed while the model ran: its lookups may hold either version
            _drop_shared(key[:5])
        # a lookup that failed for a reason the data does not explain may read next time, so the
        # answer is kept nowhere
        failed = classes is None or (blaw is not None and not bank and pipe_memo.has_port_map(canon)) \
            or pipe_memo.contract_failed(hit)
        # A raw-row ask names no family, so deletion may finish while it computes. Its answer
        # still belongs to that caller, but cannot refill either memo after deletion cleared it.
        with _RETAIN_LOCK:
            if memo_epoch == _MEMO_EPOCH:
                if not failed:
                    _keep(memo, key, hit, epoch=memo_epoch)
                if dk is not None and pipe_memo.keepable(hit, failed, canon, key, dk):
                    pipe_memo.put(disk, dk, hit)
        return hit, None

    if hit is None:
        # A page's ask in the serve joins a computation of the same answer (the prime's, most often), or models
        # in the one serve slot, queued behind another page's model as the prime queues its own; its wait for the
        # slot and its join share one _JOIN_S, and past it the ask goes to the kernel's lane.
        slot = False
        deadline = time.monotonic() + _JOIN_S
        if served:
            pending, owner, slot = _claim_served(key, deadline)
            if pending is None:
                return hand_back("another page's pipeline model kept the serve's slot too long")
        else:
            pending, owner = _claim(key)
        try:
            if owner:
                try:
                    # Another computation may have finished between the lookup and this claim.
                    with _MEMO_LOCK:
                        hit = memo.get(key) if memo is not None else None
                    hit, refusal = model() if hit is None else (hit, None)
                    pending.set_result((hit, refusal))
                except BaseException as exc:
                    pending.set_exception(exc)
                    raise
                finally:
                    _release(key)
            else:
                try:
                    hit, refusal = pending.result(
                        timeout=max(0.0, deadline - time.monotonic()) if served else _JOIN_S)
                except TimeoutError:
                    if served:
                        return hand_back("the computation it joined did not finish in time")
                    # An abandoned prime must not keep an interactive request waiting indefinitely.
                    hit, refusal = model()
        finally:
            if slot:
                _SERVE_MODEL.release()
        if refusal is not None:
            return refusal
    out = dict(hit, ok=True, elapsed_ms=_ms(t0))
    if isinstance(body.get("function"), str):
        out["function"] = body["function"]
    if L is not None:
        out.update(L.head())
    if cut is not None:
        out["section"] = cut                     # the json columns count from cut["lo"]
    if fmt == "json":
        return 200, out
    slim = {k: out[k] for k in _TEXT_KEEP if k in out}
    slim["window"] = [base + rlo, base + rhi] if window else None
    # a scope names its covering section only when the walk was cut to it
    if sass_block_info:
        slim["sass_block"] = {k: v for k, v in sass_block_info.items() if k != "section" or cut is not None}
    if src_lines_info:
        slim["src_lines_scope"] = {k: v for k, v in src_lines_info.items() if k != "section" or cut is not None}
    guard_on = gkeys.get("guard_on", ())
    loop_info = None
    if loop_iters > 1:
        base += rlo
        window = None
        loop_info = pipe_scope.summarize_loop_res(out, sass, width, loop_iters, slice_base=base)
        slim.update(cold_cycles=loop_info["cold_cycles"], steady_cycles=loop_info["steady_cycles"])
    persp_rows = None
    if persp_specs:
        def evaluate(**options):
            return _columns(cfg, body, **options)
        persp_rows = pipe_scope.evaluate_perspectives(
            persp_specs, canon, evaluate, sass, rlo=0 if loop_info else rlo, rhi=None if loop_info else rhi,
            base=base, guard_on=guard_on, loop_iters=loop_iters, loop_slice_len=width)
    slim["elapsed_ms"] = _ms(t0)
    if (out.get("warps") or 1) > 1:
        slim["note"] = ("t is the one-warp walk; the several-warp timing (mw, own, share, "
                        "wall) is in format json")
    if fmt == "tsv":
        src, ids = pipe_scope.row_src_and_blocks(L, original_blocks, original_n, base=cut["lo"] if cut else 0)
        if loop_info:
            src, ids = src[rlo:rhi] * loop_iters, ids[rlo:rhi] * loop_iters
        table = pipe_text.tsv(out, sass, window, guard_on, base=base, src_lines=src,
                              block_ids=ids, iteration_width=width if loop_info else None)
        summary = pipe_scope.format_perspectives_tsv(persp_rows, loop_iters=loop_iters) if persp_rows else None
        return pipe_scope.tsv_reply(cfg, body, slim, table, summary)
    # Text describes the first iteration and reports the remaining iterations below it.
    rws = pipe_text.rows(out, sass, (0, width) if loop_info else window, guard_on, base=base)
    if fmt == "rows":
        slim["rows"] = rws
    else:
        txt_out = pipe_text.text(out, rws, window, out, base=base)
        extra_blocks = []
        if sass_block_info is not None:
            extra_blocks.append(
                f"__sass__ block [{sass_block_info['open_line']}..{sass_block_info['close_line']}] "
                f"instance {sass_block_info['instance']}/{sass_block_info['instances']} "
                f"(all instances: {', '.join(f'[{a},{z})' for a, z in sass_block_info['instance_spans'])})")
        if loop_info is not None:
            extra_blocks.append(pipe_scope.format_loop_text(loop_info))
        if persp_rows:
            extra_blocks.append(pipe_scope.format_perspectives_text(persp_rows, loop_iters=loop_iters))
        if extra_blocks:
            txt_out = txt_out + "\n" + "\n".join(extra_blocks) + "\n"
        slim["text"] = txt_out
    return 200, slim


# The prime: the serve models a listing as it hands it to a page (a build's parts view as it lands,
# the artifact's rows by GET /api/artifact_slice, a patch's rows by latency_recompute), so the page's
# own ask finds the answer kept or on its way (_claim). The pane draws a listing once its bank column's
# first rows are in (sassbank.js asks a head of the rows a window shows, then the whole answer), so
# the heads go first, at the size pages last asked. One thread, the newest listing handed first, at
# most _PRIME_CAP waiting (the oldest go) and none past _PRIME_ROWS rows.
_PRIME_CAP = 16
_PRIME_ROWS = 16384
_PRIME_ARTIFACT_BYTES = 8 << 20
_PRIME_Q: "OrderedDict[tuple, tuple]" = OrderedDict()
_PRIME_LOCK = forksafe.fresh(threading.Lock())
_PRIMING = [False]
#: the workspace ``(workdir, data root)`` of the prime running now, which the close of its last serve
#: waits out (serve_closed); notified under _PRIME_LOCK as each prime ends
_PRIME_RUNNING = [None]
_PRIME_ENDED = forksafe.fresh(threading.Condition(_PRIME_LOCK))
#: how many serves of this process are open on each workspace, and the workspaces whose last serve
#: closed, for which nothing is queued until a serve opens them again (serve_opened, serve_closed)
_SERVES_OPEN: "dict[tuple, int]" = {}
_PRIME_CLOSED: "set[tuple]" = set()
#: how many _enqueue calls are past their closed check on each workspace, which a close waits for too
_ENQUEUING: "dict[tuple, int]" = {}
#: the head the pages last asked for (sassbank.js HEAD_MIN until one asks)
_HEAD_ASKED = [100]
#: the global-load cycles a page sends when its viewer never chose any (webui/sasspipe.js MEM_DEFAULT, the SM Latency
#: Model's Default Estimate), so a prime models the answer the page asks for. A request without mem_cycles, as an
#: API or MCP call sends, still gets the arch's own default (pipemodel.mem_default).
PAGE_MEM_CYCLES = 500


def prime(cfg, bodies, *, kernel=None) -> None:
    """Model these posted listings (``{arch, function, ic, sass, rw, regs, blocks, edges}``, as the
    pane posts them, with the page's default ``mem_cycles``) in the background: each one's head (when
    it is longer), then each whole answer, the first listing first. Each waits under ``(arch, function,
    rows, its first ic, head)``, so a listing handed twice is modelled once."""
    bodies = [dict(b, mem_cycles=PAGE_MEM_CYCLES) for b in bodies if isinstance(b, dict)
              and isinstance(b.get("ic"), list) and 0 < len(b["ic"]) <= _PRIME_ROWS]
    m = _HEAD_ASKED[0]
    asks = [dict(b, head=m) for b in bodies if len(b["ic"]) > m] + bodies
    requests = []
    for body in asks:
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).digest()
        requests.append((("rows", digest), body))
    _enqueue(cfg, requests, kernel=kernel)


def _prime_kernel(name):
    if not isinstance(name, str) or not name:
        return None
    return name.removesuffix(".json").removesuffix(".fast")


def _cfg_workspace(cfg) -> tuple:
    work = os.path.realpath(cfg.workdir) if getattr(cfg, 'workdir', None) else None
    root = os.path.realpath(cfg.data_dir) if getattr(cfg, 'data_dir', None) else None
    return work, root


def _enqueue(cfg, requests, *, kernel=None) -> None:
    if serve_mode.keep_nothing():
        return
    from .. import items
    ws = _cfg_workspace(cfg)
    with _PRIME_LOCK:
        if ws in _PRIME_CLOSED:
            return     # its serves closed: nothing of the workspace is touched, not even a family lock file
        _ENQUEUING[ws] = _ENQUEUING.get(ws, 0) + 1
    try:                # the count goes down however this ends, and a waiting close is told
        with items.family.hold(cfg.data_dir,[kernel] if kernel else [],blocking=False,what='queue a pipeline view'):
            if kernel and not items.heads.alive(cfg.data_dir,kernel):
                return
            _queue(cfg,requests,kernel)
    except items.ItemError:
        pass
    finally:
        with _PRIME_LOCK:
            left = _ENQUEUING[ws] - 1
            if left:
                _ENQUEUING[ws] = left
            else:
                del _ENQUEUING[ws]
            _PRIME_ENDED.notify_all()


def _queue(cfg, requests, kernel) -> None:
    work, root = _cfg_workspace(cfg)
    with _PRIME_LOCK:
        if (work, root) in _PRIME_CLOSED:
            return                   # its serves closed: a prime would write a workspace nobody serves
        for key, task in reversed(requests):
            key = (work, root, kernel, key)
            _PRIME_Q.pop(key,None)
            _PRIME_Q[key] = (cfg,task,kernel)
            while len(_PRIME_Q) > _PRIME_CAP:
                _PRIME_Q.popitem(last=False)
        if _PRIMING[0] or not _PRIME_Q:
            return
        _PRIMING[0] = True
    try:
        threading.Thread(target=_prime_run,name='sass-pipe-prime',daemon=True).start()
    except BaseException:
        with _PRIME_LOCK:
            _PRIME_Q.clear()
            _PRIMING[0] = False
        raise


def _prime_run() -> None:
    while True:
        with _PRIME_LOCK:
            if not _PRIME_Q:
                _PRIMING[0] = False
                return
            key, (cfg, body, kernel) = _PRIME_Q.popitem()
            _PRIME_RUNNING[0] = key[:2]
        try:
            _prime_one(cfg, body, kernel)
        finally:
            del body
            with _PRIME_LOCK:
                _PRIME_RUNNING[0] = None
                _PRIME_ENDED.notify_all()


def _prime_one(cfg, body, kernel) -> None:
    from .. import items
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(items.family.hold(cfg.data_dir, [kernel] if kernel else [], blocking=False))
            if kernel and not items.heads.alive(cfg.data_dir, kernel):
                return
            held.enter_context(product_cache.scope(cfg.data_dir, cfg.workdir, kernel))
            if isinstance(body, tuple):
                _prime_artifact(cfg, *body)
            elif isinstance(body, bytes):
                prime_rows(cfg, json.loads(body), kernel=kernel)
            else:
                op_sass_pipe(cfg, dict(body, format="json"))
        except Exception:                  # noqa: BLE001
            pass             # the page's own ask runs the model again and reports what failed


def _workspace(workdir: str, data_dir: str) -> tuple:
    return os.path.realpath(workdir), os.path.realpath(data_dir)


def serve_opened(workdir: str, data_dir: str) -> None:
    """Count a serve of this process open on a workspace, which may queue primes for it again. A serve
    calls it as the last step of its construction, so a serve that refused to start is never counted."""
    ws = _workspace(workdir, data_dir)
    with _PRIME_LOCK:
        _SERVES_OPEN[ws] = _SERVES_OPEN.get(ws, 0) + 1
        _PRIME_CLOSED.discard(ws)


def serve_closed(workdir: str, data_dir: str, deadline: float) -> bool:
    """A serve of this process closed on a workspace -> whether no prime of that workspace runs now.

    The prime thread belongs to the process, not to the serve whose requests queued its work, and
    a prime is known by its workspace alone, as is everything it writes: the kernels' ``.products``
    and the family locks. So the primes stop when the last serve of this process on the workspace
    closes, and not before, since until then another serve still uses that workspace and its primes
    are that serve's as much. From then on nothing can be queued for the workspace (_queue), not
    even the rows primes that a running artifact prime queues as it ends, the queued ones go, and the
    running one is waited for until ``deadline`` (time.monotonic), and so is an _enqueue already past
    its closed check, which may still take a family lock. A prime that went on would write
    a workspace that its serve no longer owns, which a test's restore of it in place then raced
   ."""
    ws = _workspace(workdir, data_dir)
    with _PRIME_LOCK:
        left = _SERVES_OPEN.get(ws, 0) - 1
        if left > 0:
            _SERVES_OPEN[ws] = left
            return True
        _SERVES_OPEN.pop(ws, None)
        _PRIME_CLOSED.add(ws)
        for key in [k for k in _PRIME_Q if k[:2] == ws]:
            _PRIME_Q.pop(key)
        while _PRIME_RUNNING[0] == ws or _ENQUEUING.get(ws):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _PRIME_ENDED.wait(remaining)
    return True


def priming(workdir: str, data_dir: str) -> bool:
    """Whether a prime of this workspace runs, is queued, or is being queued."""
    ws = _workspace(workdir, data_dir)
    with _PRIME_LOCK:
        return _PRIME_RUNNING[0] == ws or bool(_ENQUEUING.get(ws)) or any(k[:2] == ws for k in _PRIME_Q)


def forget(cfg, kernels) -> None:
    """Drop queued user listings and view memos after a family is deleted exclusively.

    Active named primes hold their family, so deletion cannot race their reads or late writes.
    """
    _forget_scope(os.path.realpath(cfg.data_dir))
    pipe_memo.clear(cfg)


@items.on_forget_scope
def _forget_scope(root=None):
    global _MEMO_EPOCH
    with _PRIME_LOCK:
        for key in list(_PRIME_Q):
            if root is None or key[1] == root:
                _PRIME_Q.pop(key)
    with _RETAIN_LOCK, _MEMO_LOCK, _FORMS_LOCK:
        _MEMO_EPOCH += 1
        for memo in (_MEMO, _MEMO_SIZE, _HEAD_MEMO, _READ_ONCE, _SHARED, _FORMS):
            memo.clear()


def prime_artifact(cfg, name: str, function=None) -> None:
    """Queue an artifact read on the bounded prime worker, so parsing never delays its HTTP response."""
    if getattr(cfg, "private_workspace", False):
        return       # the shared primer thread has no private workspace lifetime
    _enqueue(cfg, [(("artifact", name, function), (name, function))],
             kernel=_prime_kernel(name))


def _prime_artifact(cfg, name: str, function=None) -> None:
    """Prime the listings of artifact ``name`` (or its build's parts view, ``<name>.fast``) the pane
    shows: every function's (or ``function``'s), when the shown cubin is the artifact's own (a patch's
    rows are primed when they are read)."""
    try:
        from .patches import _load_patches
        pj = _load_patches(cfg.workdir, name[:-len(".fast")] if name.endswith(".fast") else name)
        if pj.get("stack") and int(pj["stack"][-1]) != 0:
            return
        # a version's artifact may be stored gzip-encoded: the limit measures the decoded bytes
        path = listing_src.current_file(getattr(cfg, "data_dir", None), name)
        if not path or items.payload_exceeds(path, _PRIME_ARTIFACT_BYTES):
            return
        fns = [function] if function else listing_src._artifact_function(path, "")[3]
        bodies = []
        for fn in fns:
            arch, insns, flow = listing_src._artifact_function(path, fn)[:3]
            canon = canon_arch(arch) if isinstance(arch, str) else None
            if insns and isinstance(flow, dict) and flow.get("blocks") and canon \
                    and 0 < len(flow.get("rw") or ()) <= _PRIME_ROWS:
                bodies.append(listing_src.post_body(listing_src.of_rows(name, fn, canon, 0, "artifact",
                                                                        insns, flow)))
        prime(cfg, bodies, kernel=_prime_kernel(name))
    except Exception:                          # noqa: BLE001
        pass                         # a prime is a head start, never an answer


def prime_slice(cfg, payload: bytes, *, name=None) -> None:
    """Prime a selected artifact slice without parsing the much larger whole artifact."""
    if len(payload) <= _PRIME_ARTIFACT_BYTES:
        _enqueue(cfg, [(("slice", hashlib.sha256(payload).digest()), payload)],
                 kernel=_prime_kernel(name))


def prime_rows(cfg, payload, *, kernel=None) -> None:
    """Prime the rows a latency_recompute reply hands the page (a patch's listing)."""
    try:
        arch = canon_arch(payload.get("arch")) if isinstance(payload.get("arch"), str) else None
        pid = int((payload.get("target") or {}).get("patch_id") or 0)
        bodies = []
        for fn, e in (payload.get("functions") or {}).items():
            insns = (e.get("insns") or e.get("split_insns")) if isinstance(e, dict) else None
            if arch and insns and isinstance(e.get("flow"), dict) and e["flow"].get("blocks") \
                    and 0 < len(e["flow"].get("rw") or ()) <= _PRIME_ROWS:
                bodies.append(listing_src.post_body(listing_src.of_rows(
                    str(payload.get("name") or ""), fn, arch, pid, "latency_recompute", insns, e["flow"])))
        prime(cfg, bodies, kernel=kernel or _prime_kernel(payload.get("name")))
    except Exception:                          # noqa: BLE001
        pass


# POST /api/sass_pipes: the SASS pane's pipe column

_PIPES_KEYS = frozenset({"arch", "ops", "name"})
_MAX_OPS = 4096
_MAX_OP = 128

# per resolved path: ((mtime_ns, size), forms), from the artifact's one shared parse (artifact_parse)
_FORMS: "OrderedDict[str, tuple]" = OrderedDict()
_FORMS_CAP = 16
_FORMS_LOCK = forksafe.fresh(threading.Lock())


def artifact_forms(path: str) -> list:
    """Every form in the artifact's ``split_insns`` and ``orig_insns``, first seen first; kept by
    the file's full stat, and only when the file did not move while it was read."""
    memo = _memory('forms', _FORMS)
    with _MEMO_LOCK:
        epoch = _MEMO_EPOCH
    ident = identity.stat_sig(os.stat(path))
    with _FORMS_LOCK:
        hit = memo.get(path) if memo is not None else None
        if hit is not None and hit[0] == ident:
            memo.move_to_end(path)
            return hit[1]
    from .artifact_parse import load
    art = load(path)
    forms, seen = [], set()
    fns = art.get("functions") if isinstance(art, dict) else None
    for F in (fns.values() if isinstance(fns, dict) else ()):
        if not isinstance(F, dict):
            continue
        for sec in ("split_insns", "orig_insns"):
            rows = F.get(sec)
            for row in (rows if isinstance(rows, list) else ()):
                t = row.get("sass") if isinstance(row, dict) else None
                if not isinstance(t, str) or not t.strip():
                    continue
                op = pipemodel.mnemonic_of(t)[0]
                if op and len(op) <= _MAX_OP and op not in seen:
                    seen.add(op)
                    forms.append(op)
    if memo is not None and identity.file_sig(path) == ident:
        with _FORMS_LOCK:
            if epoch == _MEMO_EPOCH:
                memo[path] = (ident, forms)
                while len(memo) > _FORMS_CAP:
                    memo.popitem(last=False)
    return forms


def op_sass_pipes(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The pipe of each posted form (``ops``: the mnemonics with their
    modifiers, ``LDG.E.128``) from the arch's pipe catalog (sass-isa
    ``schemas/<arch>/pipes.json``, through ``pipemodel.catalog_pipe``):
    ``pipes`` holds per op ``{pipe, label, subpipe, provenance}`` or null
    when no entry names a pipe (the column then says "no pipe data").
    Where the timing law covers the arch, an entry also carries ``units``
    (``pipemodel.physical_unit``: the physical units it issues to, the mode
    and the measured steering order) and the reply ``unit_labels``; the pipe
    stats panel counts a form where a law rule (``law`` true) places it. A form
    NCU gives no pipe (``control``) takes the unit a law rule gives the same
    form on another arch, on every arch, with ``from_arch`` naming it.
    ``name`` (an artifact of the data dir) adds every form of every function
    of that artifact, so a page can ask before the artifact's bytes arrive;
    ``ops`` in the reply names what ``pipes`` answers, in order."""
    t0 = time.monotonic()
    err = unknown_keys(body, _PIPES_KEYS, "sass_pipes")
    if err:
        return err
    arch = body.get("arch")
    canon = canon_arch(arch) if isinstance(arch, str) else None
    if canon is None or not _ARCH_RE.match(canon):
        return refuse(400, "request", "bad_request",
                      "'arch' is required: the SM arch whose pipe catalog answers, like sm_120a"
                      if arch is None else
                      f"'arch' must name an SM arch like sm_120a, got {pipemodel.shown(arch)}",
                      hint="send {arch, ops: [\"LDG.E.128\", ...]} or {arch, name}")
    ops = body.get("ops")
    if (ops is not None or "name" not in body) and (
            not isinstance(ops, list) or not 0 < len(ops) <= _MAX_OPS or not all(
                isinstance(o, str) and 0 < len(o) <= _MAX_OP for o in ops)):
        return refuse(400, "request", "bad_request",
                      f"'ops' must be a list of 1..{_MAX_OPS} mnemonics (at most {_MAX_OP} "
                      "characters each), e.g. [\"LDG.E.128\", \"BRA\"]; or send 'name' "
                      "(an artifact) for every form of it"
                      + ("; got an empty list" if ops == [] else "; got none" if ops is None else ""),
                      hint="a form is the mnemonic with its modifiers, the guard dropped "
                           "(\"@P0 LDG.E.128 R4, ...\" -> \"LDG.E.128\")")
    forms = list(ops or [])
    truncated = None
    if "name" in body:
        raw = body.get("name")
        name, bad = _req_name(body)
        if bad is not None or not name:
            return refuse(400, "request", "bad_request",
                          "'name' must be an artifact's name (its file without .json)",
                          hint="GET /api/status lists the catalog under `kernels`")
        path = listing_src.current_file(getattr(cfg, "data_dir", None), name)
        if path is None:
            said = "" if name == raw else f" ({raw!r} reads as {name!r})"
            return refuse(404, "request", "unknown_artifact",
                          f"no artifact {name!r} in the data dir{said}",
                          hint="GET /api/status lists the catalog under `kernels`")
        try:
            extra = artifact_forms(path)
        except (OSError, ValueError) as e:
            return refuse(400, "request", "bad_artifact",
                          f"artifact {name!r} could not be read: {type(e).__name__}: {e}",
                          hint="send the forms as 'ops' instead")
        seen = set(forms)
        forms += [f for f in extra if f not in seen]
        truncated = len(forms) > _MAX_OPS
        forms = forms[:_MAX_OPS]
    present = pipemodel.catalog_path(canon) is not None
    out = []
    try:
        # the physical units come from the timing law, which covers only some arches; a form NCU gives
        # no pipe takes the unit a law rule gives it on another arch
        labels = pipemodel.law_units(canon) if present else None
        for o in forms:
            # a pasted row reads as its mnemonic with modifiers; `ops` keeps what was asked
            e = pipemodel.catalog_pipe(canon, _form_of(o)) if present else None
            ctl = e is not None and e.get("pipe") == "control"
            phys = pipemodel.physical_unit(canon, _form_of(o), borrow=ctl) if e is not None and (labels or ctl) \
                else None
            out.append(dict(e, units=phys) if phys else e)
    except pipemodel.TimingUnavailable as e:
        return refuse(200, "timing", "timing_unavailable", str(e), hint=_TIMING_HINT)
    reply = {"ok": True, "schema": PIPES_SCHEMA, "arch": canon, "catalog": present,
             "ops": forms, "pipes": out, "elapsed_ms": _ms(t0)}
    if labels:
        reply["unit_labels"] = labels
    warning = _pipes_warning(canon, present, forms, out)
    if warning:
        reply["warning"] = warning
    if truncated is not None:
        reply["truncated"] = truncated
        if labels and distribution.SOURCE_DISTRIBUTION:
            _warm_open_listing(canon)
    return 200, reply


def _form_of(op: str) -> str:
    """``@P0 LDG.E R4, [R2.64];`` -> ``LDG.E``; a bare form stays."""
    s = op.strip()
    return pipemodel.mnemonic_of(s)[0] or s


def _pipes_warning(arch: str, present: bool, forms: list, pipes: list):
    """Why a pipe is null: no catalog for the arch, or no pipe for these forms."""
    if not present:
        have = pipemodel.catalog_archs()
        base = re.sub(r"[af]$", "", arch)
        near = [a for a in have if a != arch and re.sub(r"[af]$", "", a) == base]
        return (f"{arch}: no pipe catalog, so every pipe is null; the archs with one: "
                f"{', '.join(have) or 'none (no sass-isa checkout)'}"
                + (f". Did you mean {' or '.join(repr(a) for a in near)}?" if near else ""))
    miss = [f for f, p in zip(forms, pipes) if p is None]
    if not miss:
        return None
    shown_ = ", ".join(miss[:8]) + (f" and {len(miss) - 8} more" if len(miss) > 8 else "")
    return (f"no pipe data for {shown_}: the {arch} pipe catalog names no pipe for "
            f"{'that form' if len(miss) == 1 else 'those forms'} (the SASS pane's column says "
            f"\"no pipe data\")")


# serve-start warm-up: the first ask is answered warm

_WARM_LOCK = forksafe.fresh(threading.Lock())
_WARMED = False
_WARMED_FULL = False
_WARMED_ARCHS: set = set()
_WARMED_MODEL_ARCHS: set = set()
_OPEN_WARMS: set = set()


def _warm_open_listing(canon: str) -> None:
    """Overlap the selected model's first load with the editor opening its listing.

    A named catalog request precedes the walk. A plain lookup, including the warm
    thread's own NOP, needs no model. Queue at most one thread per measured arch.
    """
    if os.environ.get("KERNELSCOPE_NO_PREWARM"):
        return
    with _WARM_LOCK:
        if canon in _WARMED_MODEL_ARCHS or canon in _OPEN_WARMS:
            return
        _OPEN_WARMS.add(canon)
    try:
        start_prewarm_pipes(archs=[canon])
    except (RuntimeError, OSError):
        # The request can still compute the model synchronously.
        with _WARM_LOCK:
            _OPEN_WARMS.discard(canon)


def starting_archs(arch) -> list:
    """The archs whose pipeline model a person's first kernels read: the serve's own and each arch a starting kernel is
    pinned to (starting_kernels.toml's ``arch``, the megakernel's sm_100a), canonical, each once. A person's warm
    template loads them before it forks (zygote._warm_pipes)."""
    archs = [arch] if arch else []
    try:
        from .. import starting_kernels
        archs += [r.arch for r in starting_kernels.rows() if r.arch]
    except Exception:                            # noqa: BLE001 - the serve's own arch alone
        pass
    return _canon_prewarm_archs(archs)


def _canon_prewarm_archs(archs) -> list:
    out, seen = [], set()
    for a in archs:
        c = canon_arch(a) if isinstance(a, str) else a
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def prewarm_pipes(archs=None) -> dict:
    """Warm ``/api/sass_pipes`` (one ``NOP`` per arch) and, per arch with a
    timing law, ``/api/sass_pipe``. When ``archs`` is given, warm only those
    arches; when ``None``, warm all catalog and law arches once per process.
    Best effort: ``{archs, models, ms, error}``, or ``{skipped}`` when already warm."""
    global _WARMED, _WARMED_FULL
    explicit = archs is not None
    req = _canon_prewarm_archs(archs) if explicit else None
    with _WARM_LOCK:
        if not _WARMED and _WARMED_FULL:
            # A caller/test monkeypatched _WARMED=False to force a fresh warm.
            _WARMED_ARCHS.clear()
            _WARMED_MODEL_ARCHS.clear()
            _WARMED_FULL = False
        if not explicit:
            if _WARMED:
                return {"skipped": "already warm"}
            _WARMED = True
            _WARMED_FULL = True
    t0 = time.monotonic()
    out: dict = {"archs": [], "models": [], "ms": 0.0, "error": None}
    try:
        pipemodel.timing()
    except pipemodel.TimingUnavailable as e:
        out["error"] = f"timing_unavailable: {e}"
    except Exception as e:                       # never fails the boot
        out["error"] = f"{type(e).__name__}: {e}"
    if out["error"] is None:
        pipe_caps()                              # /api/status reads the law list and digest
        cat_all = pipemodel.catalog_archs()
        law_all = pipemodel.known_laws()
        cat_set, law_set = set(cat_all), set(law_all)
        if explicit:
            cat_targets = [a for a in req if a in cat_set]
            law_targets = [a for a in req if a in law_set]
            with _WARM_LOCK:
                cat_targets = [a for a in cat_targets if a not in _WARMED_ARCHS]
                law_targets = [a for a in law_targets if a not in _WARMED_MODEL_ARCHS]
                if not cat_targets and not law_targets and req:
                    return {"skipped": "already warm"}
                _WARMED_ARCHS.update(cat_targets)
                _WARMED_MODEL_ARCHS.update(law_targets)
        else:
            with _WARM_LOCK:
                cat_targets = [a for a in cat_all if a not in _WARMED_ARCHS]
                law_targets = [a for a in law_all if a not in _WARMED_MODEL_ARCHS]
                _WARMED_ARCHS.update(cat_targets)
                _WARMED_MODEL_ARCHS.update(law_targets)
        for arch in cat_targets:
            try:
                code, reply = op_sass_pipes(None, {"arch": arch, "ops": ["NOP"]})
            except Exception as e:
                code, reply = 500, {"error": f"{type(e).__name__}: {e}"}
            if code == 200 and reply.get("ok"):
                out["archs"].append(arch)
            else:
                out["error"] = f"{arch}: {reply.get('code') or ''} {reply.get('error')}".strip()
                with _WARM_LOCK:                 # not warm: a later warm-up (a forked serve's boot) tries again
                    _WARMED_ARCHS.discard(arch)
        # One arch after another, on this thread. Warming them on four threads was measured no
        # faster (2.1 to 3.0 s against 2.2 to 2.5 s), and a request that arrived during the warm
        # then took 1.9 s where it takes 0.8 s.
        for arch in law_targets:
            try:
                code, reply = op_sass_pipe(None, {
                    "arch": arch, "ic": ["0"], "sass": ["NOP"], "rw": [[]], "regs": [],
                    "blocks": [{"id": 0, "first": 0, "last": 0}], "edges": []})
            except Exception as e:
                code, reply = 500, {"error": f"{type(e).__name__}: {e}"}
            if code == 200 and reply.get("ok"):
                out["models"].append(arch)
            else:
                out["error"] = f"{arch} model: {reply.get('code') or ''} {reply.get('error')}".strip()
                with _WARM_LOCK:
                    _WARMED_MODEL_ARCHS.discard(arch)
    out["ms"] = _ms(t0)
    return out


def start_prewarm_pipes(archs=None):
    """:func:`prewarm_pipes` on a daemon thread; ``KERNELSCOPE_NO_PREWARM=1`` skips it (None)."""
    import sys
    if os.environ.get("KERNELSCOPE_NO_PREWARM"):
        return None

    def _run():
        try:
            r = prewarm_pipes(archs=archs) if archs is not None else prewarm_pipes()
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"}
        if r.get("skipped"):
            return
        if r.get("archs"):
            print(f"[serve] pipe catalogs warm in {r.get('ms')} ms: {', '.join(r['archs'])}"
                  + (f"; pipeline model: {', '.join(r['models'])}" if r.get("models") else "")
                  + (f" ({r['error']})" if r.get("error") else ""), file=sys.stderr, flush=True)
        else:
            print(f"[serve] pipe catalogs not warmed: {r.get('error') or 'no pipe catalog'}; "
                  "/api/sass_pipes loads them on the first ask", file=sys.stderr, flush=True)

    t = threading.Thread(target=_run, daemon=True, name="pipe-prewarm")
    t.start()
    return t
