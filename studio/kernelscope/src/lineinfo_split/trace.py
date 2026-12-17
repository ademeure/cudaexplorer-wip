"""Value-trace data layer, separate from any viewer.

Split and instrument a kernel, generate a driver with seeded inputs, compile,
run, read the probe buffer, then join each record's sub_id with the splitter's
provenance.  The result is a self-describing ``trace@1`` dict that viewers,
LLM projections and diff tools consume.  The capture is opt-level-agnostic and
exact by construction: the recorded value IS the sub-expression result."""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
from rsi_core.mathmode import with_default_math

from . import cuda_shim
from .source_text import read_text as read_source   # UTF-8 only, else SourceNotUtf8
from .splitter import safe_kind, split_source

_RUNTIME = os.path.join(os.path.dirname(__file__), "runtime")
_REC = struct.Struct("<IIiiQ")   # seq u32, tid u32, sub_id i32, type i32, bits u64
# numpy mirror of LisRecord (lis_probe.cuh) for vectorized parsing
_REC_DT = np.dtype([("seq", "<u4"), ("tid", "<u4"), ("sub_id", "<i4"),
                    ("type", "<i4"), ("bits", "<u8")])
_TYPE = {0: "i32", 1: "u32", 2: "i64", 3: "u64", 4: "f32", 5: "f64", 6: "bool", 7: "raw",
         8: "f16", 9: "bf16", 10: "i8", 11: "u8", 12: "i16", 13: "u16",
         14: "ptr_global", 15: "ptr_shared", 16: "ptr_local", 17: "ptr"}
# a lane's numpy dtype (bf16 widens to f32 by its bits; raw lanes are 8-byte words)
_LANE_DT = {0: "<i4", 1: "<u4", 2: "<i8", 3: "<u8", 4: "<f4", 5: "<f8", 6: "u1", 7: "<u8",
            8: "<f2", 9: "<u2", 10: "i1", 11: "u1", 12: "<i2", 13: "<u2",
            14: "<u8", 15: "<u8", 16: "<u8", 17: "<u8"}
_PART_BIT = np.uint32(0x00FF0000)     # the type word's part index (lis_probe.cuh __lis_word)


# Vectorized record parsing, iteration indexing and loop collapse: a livelock yields up to
# LIS_TRACE_CAPACITY records, so pathological loops collapse before any Python dict exists.

def _parse_blob(blob: bytes, block_threads: int = 0):
    """[u32 n][n * LisRecord] -> seq-sorted column arrays in their narrow dtypes.
    ``block_threads``: physical warps are block-local (a 48-thread block owns two warps), so
    when it is not a multiple of 32 ``tid >> 5`` would merge warps across blocks."""
    (n,) = struct.unpack_from("<I", blob, 0)
    n = min(n, (len(blob) - 4) // _REC_DT.itemsize)          # defensive vs short file
    if n >= 2**31:
        raise ValueError(f"trace too large ({n} records)")   # int32 indexing bound
    a = np.frombuffer(blob, dtype=_REC_DT, count=n, offset=4)
    # record k lives in slot k: a slot whose seq is not its index was never written (a hang's
    # live read holds reserved slots as zeros), so it is no record, and the rest are in order
    written = a["seq"] == np.arange(n, dtype=np.uint32)
    if not written.all():
        a = a[written]
    seq = np.ascontiguousarray(a["seq"])                     # u32
    tid = np.ascontiguousarray(a["tid"])                     # u32
    sub = np.ascontiguousarray(a["sub_id"])                  # i32
    typ = np.ascontiguousarray(a["type"])                    # i32
    bits = np.ascontiguousarray(a["bits"])                   # u64
    if block_threads and block_threads % 32:
        bt = np.uint32(block_threads)
        wpb = np.uint32((block_threads + 31) // 32)
        blk = tid // bt
        inblk = tid - blk * bt
        warp = blk * wpb + (inblk >> np.uint32(5))
        lane = inblk & np.uint32(31)
    else:
        warp = tid >> np.uint32(5)
        lane = tid & np.uint32(31)
    return seq, tid, sub, typ, bits, warp, lane


def _repeat_ranges(starts, lens):
    """Vectorized concat of [arange(s, s+l) for s, l in zip(starts, lens)]."""
    tot = int(lens.sum())
    cs = np.cumsum(lens, dtype=np.int32)
    off = np.repeat(cs - lens, lens)
    return np.repeat(starts, lens) + (np.arange(tot, dtype=np.int32) - off)


def _index_runs(sub, warp, lane):
    """Per-warp loop-iteration indexing. One probe firing is a run of consecutive same-sub_id
    records whose lanes strictly ascend (lane k writes at base + its rank), so a lane that
    does not ascend starts the next firing, and the Nth run of a sub_id is iteration N.
    Without the lane test a one-probe loop body never collapsed and every record past the
    first firing carried a fabricated ``wave`` 0. Two divergent halves of one instance
    (lanes 0-15, then 16-31) read as one run.

    Returns ``it`` (iteration per record), ``ow`` (warp-grouping permutation, None when
    sorted), ``rstart``/``rlen`` (run bounds in that order) and ``r_warp``/``r_sub``/
    ``r_iter``."""
    n = len(sub)
    if n == 0:
        z = np.zeros(0, np.int32)
        return z, None, z, z, z, z, z
    ow = None
    sub_w, warp_w, lane_w = sub, warp, lane
    if np.any(warp[1:] < warp[:-1]):
        ow = np.argsort(warp, kind="stable")          # radix; stable keeps seq order
        sub_w, warp_w, lane_w = sub[ow], warp[ow], lane[ow]
    new_run = np.ones(n, bool)
    new_run[1:] = ((sub_w[1:] != sub_w[:-1]) | (warp_w[1:] != warp_w[:-1])
                   | (lane_w[1:] <= lane_w[:-1]))
    run_id = np.cumsum(new_run, dtype=np.int32) - 1   # run index per record
    rstart = np.flatnonzero(new_run).astype(np.int32)
    rlen = np.diff(np.append(rstart, np.int32(n)))
    r_warp, r_sub = warp_w[rstart], sub_w[rstart]
    nr = len(rstart)
    # a run's iteration is its ordinal among (warp, sub_id) runs; run-level, so cheap
    ro = np.lexsort((np.arange(nr), r_sub, r_warp))
    kw, ks = r_warp[ro], r_sub[ro]
    grp_new = np.ones(nr, bool)
    grp_new[1:] = (kw[1:] != kw[:-1]) | (ks[1:] != ks[:-1])
    gstart = np.maximum.accumulate(np.where(grp_new, np.arange(nr), 0))
    r_iter = np.empty(nr, np.int32)
    r_iter[ro] = (np.arange(nr) - gstart).astype(np.int32)
    it_w = r_iter[run_id]
    if ow is None:
        return it_w, ow, rstart, rlen, r_warp, r_sub, r_iter
    it = np.empty(n, np.int32)
    it[ow] = it_w
    return it, ow, rstart, rlen, r_warp, r_sub, r_iter


def _collapse_loops(typ, bits, lane, runinfo, threshold: int, keep_k: int):
    """Bound pathological loops (over ``threshold`` iterations) per (warp, sub_id). The
    first and last ``keep_k`` iterations stay per-iteration, so a re-evaluated spin
    condition never looks loop-invariant; the middle is RLE'd over identical per-lane value
    vectors, or dropped (the first tail record carrying ``elided``) when that leaves more
    than ``keep_k`` entries. Returns (keep_mask, count, kind[0/1run/2head/3tail], elided,
    in_patho, collapsed_any) aligned with the inputs. ``in_patho`` marks every record of a
    pathological group, so the caller picks one iteration model per group."""
    n = len(typ)
    _, ow, rstart, rlen, r_warp, r_sub, r_iter = runinfo
    keep = np.ones(n, bool)
    count = np.zeros(n, np.int64)
    kind = np.zeros(n, np.int8)
    elided = np.zeros(n, np.int64)
    in_patho = np.zeros(n, bool)
    if n == 0:
        return keep, count, kind, elided, in_patho, False
    nr = len(rstart)
    ro = np.lexsort((r_iter, r_sub, r_warp))
    kw, ks = r_warp[ro], r_sub[ro]
    gchg = np.ones(nr, bool)
    gchg[1:] = (kw[1:] != kw[:-1]) | (ks[1:] != ks[:-1])
    grp = np.cumsum(gchg) - 1                          # group id per run (ro order)
    niter = np.bincount(grp)                           # iterations per (warp,sub_id)
    patho = niter > threshold
    if not patho.any():
        return keep, count, kind, elided, in_patho, False
    psel = np.flatnonzero(patho[grp])                  # pathological runs, ro order
    p_grp = grp[psel]
    st, ln = rstart[ro[psel]], rlen[ro[psel]]
    # pathological records grouped by (warp, sub_id, iter): instance i is [istart[i],
    # istart[i]+ln[i]) of `rec`, in seq order
    pos_w = _repeat_ranges(st, ln)                     # into warp-grouped order
    rec = pos_w if ow is None else ow[pos_w].astype(np.int32)
    ninst = len(psel)
    m = len(rec)
    block = np.repeat(np.arange(ninst, dtype=np.int32), ln)
    l_g = lane[rec]
    # canonical lane order inside each instance (skipped when already in order)
    bchg = np.zeros(m, bool)
    bchg[1:] = block[1:] != block[:-1]
    if not np.all(bchg[1:] | (l_g[1:] >= l_g[:-1])):
        if ninst < (1 << 26):                          # radix key fits u32
            key = (block.astype(np.uint32) << np.uint32(5)) | l_g
        else:
            key = (block.astype(np.int64) << 5) | l_g
        o2 = np.argsort(key, kind="stable")
        rec, l_g = rec[o2], l_g[o2]
    b_g, t_g = bits[rec], typ[rec]
    istart = np.cumsum(ln, dtype=np.int64) - ln
    # adjacent-instance equality, exact and elementwise
    eq_prev = np.zeros(ninst, bool)
    same_grp = np.zeros(ninst, bool)
    same_grp[1:] = p_grp[1:] == p_grp[:-1]
    cand = np.flatnonzero(same_grp & np.concatenate(([False], ln[1:] == ln[:-1])))
    for L in np.unique(ln[cand]).tolist():
        c = cand[ln[cand] == L]
        if len(c) * L * 4 > m:
            # dominant length: one contiguous shift-compare, windowed sums by cumsum
            eqel = (l_g[L:] == l_g[:-L]) & (b_g[L:] == b_g[:-L]) & (t_g[L:] == t_g[:-L])
            cs = np.concatenate(([0], np.cumsum(eqel, dtype=np.int64)))
            eq_prev[c] = (cs[istart[c]] - cs[istart[c] - L]) == L
        else:
            idx = istart[c][:, None] + np.arange(L)
            pv = idx - L
            eq = (l_g[idx] == l_g[pv]) & (b_g[idx] == b_g[pv]) & (t_g[idx] == t_g[pv])
            eq_prev[c] = eq.all(axis=1)
    # head and tail iterations never merge: an entry starts at every boundary and edge
    it_ord = r_iter[ro[psel]]                          # iteration ordinal per instance
    ntot = niter[p_grp]                                # group's total iterations
    edge = (it_ord < keep_k) | (it_ord >= ntot - keep_k)
    prev_edge = np.zeros(ninst, bool)
    prev_edge[1:] = edge[:-1]
    new_e = (~eq_prev) | edge | prev_edge
    entry = np.cumsum(new_e) - 1                       # global entry id per instance
    ecnt = np.bincount(entry)                          # iterations merged per entry
    rep = np.flatnonzero(new_e)                        # first instance of each entry
    e_grp = p_grp[rep]                                 # group of each entry
    e_edge = edge[rep]                                 # edge entries are singletons
    keep[rec] = False                                  # drop all pathological records…
    # re-keep each kept entry's representative: edge singletons, and the middle only when
    # it compressed to keep_k entries or fewer
    ne = len(rep)
    gid = np.unique(e_grp, return_inverse=True)[1]     # dense group index per entry
    ngrp = int(gid.max()) + 1
    mid_cnt = np.bincount(gid[~e_edge], minlength=ngrp)
    keep_mid = mid_cnt <= keep_k
    kept = e_edge | keep_mid[gid]
    ke = np.flatnonzero(kept)
    insts = rep[ke]
    st2, ln2 = istart[insts], ln[insts]
    ridx = rec[_repeat_ranges(st2, ln2)]               # surviving records (seq order)
    keep[ridx] = True
    cnt_e = ecnt[ke]
    count[ridx] = np.repeat(cnt_e, ln2)
    kind_e = np.where(e_edge[ke],
                      np.where(it_ord[insts] < keep_k, np.int8(2), np.int8(3)),
                      (cnt_e > 1).astype(np.int8))
    kind[ridx] = np.repeat(kind_e.astype(np.int8), ln2)
    # dropped middle iterations, on each group's first tail entry
    omitted = np.zeros(ne, np.int64)
    dropped = ~kept
    if dropped.any():
        om_per_grp = np.zeros(ngrp, np.int64)
        np.add.at(om_per_grp, gid[dropped], ecnt[dropped])
        tail_e = e_edge & (it_ord[rep] >= ntot[rep] - keep_k)
        idx = np.arange(ne)
        gstart = np.flatnonzero(np.concatenate(([True], gid[1:] != gid[:-1])))
        ft = np.minimum.reduceat(np.where(tail_e, idx, ne), gstart)
        has_tail = ft < ne                             # per group (gid-ordered)
        omitted[ft[has_tail]] = om_per_grp[np.flatnonzero(has_tail)]
    elided[ridx] = np.repeat(omitted[ke], ln2)
    in_patho[rec] = True
    return keep, count, kind, elided, in_patho, True


def _join_parts(seq, tid, sub, typ, bits):
    """A vector, or a value wider than 8 bytes, is k records in consecutive slots, one per
    8-byte part (lis_probe.cuh __lis_word). Keep one row per value -> ``(rows, groups)``:
    ``rows`` indexes the kept records (None: no such value, all kept), ``groups`` maps a
    head's type word to (positions among the rows, its parts as u64[m, k]). A value missing
    a part (cut by the capacity, read mid-write in a hang) drops whole: a part joins only
    the head of its own thread and sub-expression one slot before it."""
    t = typ.view(np.uint32)
    k = (t >> np.uint32(24)) & np.uint32(0x7F)
    if not k.any():
        return None, {}
    keep = k == 0                                      # bare scalars
    heads = np.flatnonzero((k > 0) & ((t & _PART_BIT) == 0))
    found = []
    for kk in np.unique(k[heads]).tolist():
        h = heads[(k[heads] == kk) & (heads + kk <= len(t))]
        idx = h[:, None] + np.arange(kk)
        ok = (((t[idx] & ~_PART_BIT) == t[h][:, None]).all(1)
              & ((t[idx] & _PART_BIT) >> np.uint32(16) == np.arange(kk, dtype=np.uint32)).all(1)
              & (tid[idx] == tid[h][:, None]).all(1) & (sub[idx] == sub[h][:, None]).all(1)
              & (seq[idx] == seq[h][:, None] + np.arange(kk, dtype=np.uint32)).all(1))
        keep[h[ok]] = True
        found.append((h[ok], bits[idx[ok]]))
    rows = np.flatnonzero(keep)
    groups = {}
    for h, parts in found:
        for w in np.unique(t[h]).tolist():
            m = t[h] == w
            groups[w] = (np.searchsorted(rows, h[m]), parts[m])
    return rows, groups


def _type_name(word: int) -> str:
    """``f32x4`` for a vector's word (``rawx3``: three raw words), the bare name otherwise."""
    w = word & 0xFFFFFFFF
    if not (w >> 24) & 0x7F:                           # no parts: a bare type
        return _TYPE.get(word, "raw")
    return f"{_TYPE.get(w & 0xFF, 'raw')}x{(w >> 8) & 0xFF}"


def _lanes(word: int, parts) -> list:
    """Each value's lanes, decoded from its parts (u64[m, k]) -> a list of lists."""
    lane = word & 0xFF
    dt = np.dtype(_LANE_DT.get(lane, "<u8"))
    n = min((word >> 8) & 0xFF, parts.shape[1] * 8 // dt.itemsize)
    raw = np.ascontiguousarray(parts, dtype="<u8").view(np.uint8)
    a = np.ascontiguousarray(raw[:, :n * dt.itemsize]).view(dt)
    if lane == 9:                                      # bf16: the high half of an f32
        a = (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    elif lane == 6:
        a = a != 0
    return a.tolist()


def _value_key(bits, groups):
    """``bits`` with each multi-part value replaced by an exact id of its parts: equal ids
    are equal values within one type word, and a type word differs from every scalar's."""
    key = bits
    for pos, parts in groups.values():
        if parts.shape[1] > 1:
            key = key.copy() if key is bits else key
            key[pos] = np.unique(parts, axis=0, return_inverse=True)[1].reshape(-1).astype(
                np.uint64)
    return key


def _decode_column(typ, bits):
    """Vectorized value decode to an object array of JSON-safe scalars."""
    vals = np.empty(len(bits), dtype=object)
    lo = (bits & np.uint64(0xFFFFFFFF)).astype(np.uint32)

    def put(mask, arr):
        if mask.any():
            vals[mask] = np.array(arr[mask].tolist(), dtype=object)
    put(np.ones(len(bits), bool), bits)                    # default: raw bits
    put(typ == 0, lo.view(np.int32))
    put(typ == 1, lo)
    put(typ == 2, bits.view(np.int64))
    put(typ == 4, lo.view(np.float32))
    put(typ == 5, bits.view(np.float64))
    put(typ == 6, (bits & np.uint64(1)).astype(bool))
    put(typ == 8, lo.astype(np.uint16).view(np.float16))
    put(typ == 9, (lo << np.uint32(16)).view(np.float32))
    return vals


_KIND_NAME = {1: "run", 2: "head", 3: "tail"}


def _lane_ordinals(sub, warp, lane):
    """Per-(warp, sub_id, lane) firing ordinal: the lane's Nth firing is its iteration N.
    The warp-level run ordinal turned one ``out[i] = acc`` after a divergent loop into four
    8-lane "iterations"; per-lane ordinals make it one instance."""
    n = len(sub)
    if n == 0:
        return np.zeros(0, np.int32)
    o = np.lexsort((np.arange(n), lane, sub, warp))
    kw, ks, kl = warp[o], sub[o], lane[o]
    gnew = np.ones(n, bool)
    gnew[1:] = (kw[1:] != kw[:-1]) | (ks[1:] != ks[:-1]) | (kl[1:] != kl[:-1])
    gstart = np.maximum.accumulate(np.where(gnew, np.arange(n), 0))
    out = np.empty(n, np.int32)
    out[o] = (np.arange(n) - gstart).astype(np.int32)
    return out


def normalize_lane_iters(t: dict) -> dict:
    """Legacy-trace shim: rewrite ``iter`` to the per-lane ordinal (the old value kept as
    ``wave`` where it differs). Idempotent; a collapsed trace is left alone, its arithmetic
    being run-based (webui/waveform.js normalizeLaneIters does the same)."""
    if not isinstance(t, dict) or t.get("lane_iters") or t.get("collapsed"):
        return t
    seen: dict = {}
    for r in t.get("records") or []:
        if (r.get("lane") is None or r.get("sub_id") is None
                or r.get("kind") or r.get("elided")
                or (r.get("count") or 1) > 1):
            continue
        k = (r.get("warp") or 0, r["sub_id"], r["lane"])
        o = seen.get(k, 0)
        seen[k] = o + 1
        if r.get("iter", 0) != o:
            r["wave"] = r.get("iter", 0)
            r["iter"] = o
    t["lane_iters"] = True
    return t


# the frontier's tid-indexed map is used while the captured tid span stays this close to
# the record count; past that it sorts
_FRONTIER_DENSE_SLACK = 4


def _build_records(blob: bytes, collapse_threshold: int, collapse_keep: int,
                   block_threads: int = 0, stats: Optional[dict] = None):
    """blob -> (records, frontier, n_captured, collapsed); ``n_captured`` counts the probe's
    slots, a value of several parts (:func:`_join_parts`) one record from here on, and
    ``stats["values"]`` (when given a dict) the values those slots held, before the collapse."""
    seq, tid, sub, typ, bits, warp, lane = _parse_blob(blob, block_threads)
    n_slots = len(seq)
    rows, groups = _join_parts(seq, tid, sub, typ, bits)
    if rows is not None:
        seq, tid, sub, typ, bits, warp, lane = (a[rows] for a in
                                                (seq, tid, sub, typ, bits, warp, lane))
    n = len(seq)
    if stats is not None:
        stats["values"] = n
    runinfo = _index_runs(sub, warp, lane)
    it = runinfo[0]
    itl = _lane_ordinals(sub, warp, lane)
    # the frontier before collapse: each thread's last record, where it is stuck on a hang
    frontier = []
    if n:
        # a tid-indexed map costs O(largest tid) (429 MB at tid 50M), so it covers only the
        # captured span, and a span far wider than the records sorts instead
        tlo = int(tid.min())
        span = int(tid.max()) - tlo + 1
        if span <= _FRONTIER_DENSE_SLACK * n + 1024:
            rel = (tid - np.uint32(tlo)).astype(np.intp)
            li_map = np.zeros(span, np.int64)   # sequential scatter: last write wins,
            li_map[rel] = np.arange(n)          # records are in seq order
            present = np.zeros(span, bool)
            present[rel] = True
            li = li_map[np.flatnonzero(present)]    # ascending tid
        else:
            # first occurrence in the REVERSED order = each tid's last record
            _, first = np.unique(tid[::-1], return_index=True)
            li = (n - 1) - first                    # ascending tid
        # the physical warp each record carries, not `tid >> 5`
        frontier = [{"tid": t, "warp": w, "sub_id": s, "seq": q}
                    for t, w, s, q in zip(tid[li].tolist(), warp[li].tolist(),
                                          sub[li].tolist(), seq[li].tolist())]
    keep, count, kind, elided, in_patho, collapsed = _collapse_loops(
        typ, _value_key(bits, groups), lane, runinfo, collapse_threshold, collapse_keep)
    sel = np.flatnonzero(keep)                # ascending = seq order
    vals = _decode_column(typ[sel], bits[sel])
    cut = []                                  # values wider than their parts (bit 31)
    for word, (pos, parts) in groups.items():
        kept = keep[pos]
        at = np.searchsorted(sel, pos[kept]).tolist()
        for i, v in zip(at, _lanes(word, parts[kept])):
            vals[i] = v
        if word >> 31:
            cut += at
    names = {ty: _type_name(ty) for ty in np.unique(typ[sel]).tolist()}
    # iter is the lane's own ordinal for a plain group, the run ordinal for a collapsed one
    # (its arithmetic is run-based); where they differ the run ordinal survives as ``wave``
    plain = ~in_patho[sel]
    cols = (seq[sel].tolist(), tid[sel].tolist(), sub[sel].tolist(), typ[sel].tolist(),
            warp[sel].tolist(), lane[sel].tolist(), it[sel].tolist(),
            count[sel].tolist(), kind[sel].tolist(), elided[sel].tolist(),
            itl[sel].tolist(), plain.tolist())
    records = []
    for i, (q, t, s, ty, w, ln_, itr, c, k, e, itn, pl) in enumerate(zip(*cols)):
        r = {"seq": q, "tid": t, "sub_id": s, "type": names[ty],
             "value": vals[i], "warp": w, "lane": ln_,
             "iter": itn if pl else itr}
        if pl and itn != itr:
            r["wave"] = itr
        if c > 1:
            r["count"] = c
        if k:
            r["kind"] = _KIND_NAME[k]
        if e:
            r["elided"] = e
        records.append(r)
    for i in cut:
        records[i]["truncated"] = True
    return records, frontier, n_slots, collapsed


def _canon_type_spelling(p) -> str:
    """Canonical param-type spelling with typedefs resolved (``u32`` -> ``unsigned int``),
    else the sugar spelling."""
    try:
        s = p.type.get_canonical().spelling
        if s and "unnamed" not in s:
            return s
    except Exception:
        pass
    return p.type.spelling


def _kernel_params(source_path: str, kernel: str, includes: List[str],
                   defines: Optional[List[str]] = None):
    """Parameter types and names for a source name or an exact C++ kernel symbol.
    A source name picks the first definition in a shim-mode parse, in pre-order. A
    symbol supplies concrete types and needs one matching declaration for names."""
    from . import clang_setup
    src = read_source(source_path, source_path)
    if kernel.startswith("_Z"):
        # A template's types can depend on its arguments. Take concrete types from the
        # selected symbol and names only from its unambiguous source definition. The
        # runner still requires this very symbol in the instrumented cubin.
        from . import entries
        signature = entries.parse_demangled(entries.demangle([kernel])[kernel])
        if signature is not None:
            definitions = entries.list_global_entries(source_path, includes=includes,
                                                       defines=defines, src=src)["entries"]
            exact = entries.ast_entry_by_symbol(definitions, kernel)
            params = (exact["params"] if exact is not None else
                      entries.ast_params_for(definitions, signature["qualified_name"]))
            if params is None or len(params) != len(signature["params"]):
                return None
            return [(t, p["name"]) for t, p in zip(signature["params"], params)]
    args = (cuda_shim.clang_args() + [a for d in includes for a in ("-I", d)]
            + ["-D" + t for t in defines or ()])
    # A local index skips the shim's precompiled declarations. A name the
    # header also defines needs the full pre-order walk to decide which wins.
    index = (clang_setup.get_local_index() if clang_setup.pch_enabled(args, shim=True)
             else clang_setup.get_index())
    inputs = (source_path, args, [(source_path, src)], 0)
    tu = clang_setup._index_parse(index, *inputs, shim=True)
    facts = clang_setup.tu_pch_facts(tu)
    if clang_setup.tu_pch_unread(tu) or (facts is not None and (
            facts.shim_definitions is None or kernel in facts.shim_definitions)):
        tu = clang_setup._index_parse(clang_setup.get_index(), *inputs, shim=True)
    c = _first_definition(tu, kernel)
    if c is None:
        return None
    return [(_canon_type_spelling(p), p.spelling) for p in c.get_children()
            if safe_kind(p) == "PARM_DECL"]


def _first_definition(tu, name: str):
    """A local index also lists template instantiations that the full walk omits."""
    from clang import cindex
    from . import clang_setup, split_collect
    local = clang_setup.tu_is_local(tu)

    def matches(child, parent):
        return child.spelling == name and not (
            local and parent._kind_id == cindex.CursorKind.TRANSLATION_UNIT.value
            and split_collect._instantiated_at_top(child))

    return clang_setup.visit_function_definitions(tu, matches)


# integer buffer bases v1 drivers seeded with zeros: they take the lis ramp now, so such a
# kernel is generator v2 and its v1 captures must not pair with new ones
_V1_ZERO_SEEDED = frozenset({
    "unsigned", "long long", "unsigned long", "unsigned long long", "size_t",
    "char", "unsigned char", "short", "unsigned short"})
# integer scalars v1 crossval passed 1 where the source trace passes the thread count: v2
_V1_ONE_SCALARS = frozenset({"long long", "unsigned long", "unsigned long long"})


def deterministic_input_model(params) -> dict:
    """The seeded launch inputs shared by source and SASS capture (geometry and parameter
    names excluded: they change neither ABI order nor the per-position fill)."""
    parameter_types = [
        " ".join(str(type_spelling).split())
        for type_spelling, _name in (params or [])
    ]
    reseeded = any(
        (t.replace("const", "").replace("*", "").strip() or "char")
        in _V1_ZERO_SEEDED
        if t.endswith("*") or "[" in t
        else t.replace("const", "").strip() in _V1_ONE_SCALARS
        for t in parameter_types)
    identity = {
        "schema": "lineinfo-split/deterministic-input@1",
        "generator": ("trace-driver-seeded-v2" if reseeded
                      else "trace-driver-seeded-v1"),
        "parameter_types": parameter_types,
    }
    identity["sha256"] = hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()).hexdigest()
    return identity


# type qualifiers never change seed bytes: fixed-type fills strip ``const`` and take no other
_TYPE_QUALIFIERS = frozenset({"const", "volatile", "__restrict__", "__restrict", "restrict"})
_TYPE_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|\S")


def _unqualified(spelling: str) -> str:
    """A parameter type without its qualifiers (``const float *`` and ``float *__restrict``
    read ``float *``); only whole tokens count."""
    return " ".join(t for t in _TYPE_TOKEN.findall(spelling) if t not in _TYPE_QUALIFIERS)


def _qualifier_only_change(am: dict, bm: dict) -> Optional[str]:
    """The first parameter whose type qualifiers alone tell two identities apart, as
    ``param i: A <type>, B <type>``; None when anything else differs, or nothing."""
    ta, tb = am.get("parameter_types"), bm.get("parameter_types")
    rest_a = {k: v for k, v in am.items() if k not in ("sha256", "parameter_types")}
    rest_b = {k: v for k, v in bm.items() if k not in ("sha256", "parameter_types")}
    if (rest_a != rest_b or not isinstance(ta, list)
            or not isinstance(tb, list) or len(ta) != len(tb)
            or not all(isinstance(t, str) for t in ta + tb)):
        return None
    moved = [i for i, (x, y) in enumerate(zip(ta, tb)) if x != y]
    if not moved or any(_unqualified(ta[i]) != _unqualified(tb[i]) for i in moved):
        return None
    i = moved[0]
    more = f"; {len(moved) - 1} more" if len(moved) > 1 else ""
    return f"param {i}: A {ta[i]}, B {tb[i]}{more}"


def input_identity(a: Optional[dict], b: Optional[dict]) -> Tuple[bool, str]:
    """Whether two captures ran on one set of inputs -> ``(same, why)``, by their
    ``input_model`` fingerprints: equal values of a v1 and a v2 capture prove nothing. A
    capture without one predates the fingerprint; it never pairs with one that has an
    identity, and two such share the legacy model (said in ``why``). An empty or malformed
    identity is incomplete, never legacy. Fingerprints that differ only in parameter-type
    qualifiers are the same inputs (``why`` names the parameter). The one rule the value
    wave, the trace diff and the part matcher all ask."""
    am = (a or {}).get("input_model")
    bm = (b or {}).get("input_model")
    if am is None and bm is None:
        return True, ("both captures predate explicit input fingerprints and "
                      "use the legacy deterministic trace input model")
    if am is None or bm is None:
        return False, ("deterministic input identity is missing on one side "
                       f"({'A' if am is None else 'B'} records none)")
    afp = am.get("sha256") if isinstance(am, dict) else None
    bfp = bm.get("sha256") if isinstance(bm, dict) else None
    if not (isinstance(afp, str) and afp and isinstance(bfp, str) and bfp):
        return False, "deterministic input fingerprint is incomplete"
    if afp == bfp:
        return True, "same deterministic input fingerprint"
    qualified = _qualifier_only_change(am, bm)
    if qualified:
        return True, ("same deterministic inputs: the parameter types differ "
                      f"in qualifiers only ({qualified})")
    # the generators name the usual cause: a capture from before a seed change
    ga, gb = am.get("generator"), bm.get("generator")
    detail = ("" if not (ga or gb) else f" (both {ga})" if ga == gb
              else f" (A {ga or 'unnamed'}, B {gb or 'unnamed'})")
    return False, "deterministic input fingerprints differ" + detail


# kernels run on the boundary (docs/KBOX_BOUNDARY.md); the seed formulas live in
# trace_inputs.seed_array and sasspatch's shared fill


def _prepare_instrumented(source_path: str, kernel: str, arch: str,
                          includes: Optional[List[str]],
                          split_builtin_reads: bool = False,
                          split_inline_helpers: bool = False,
                          disable_keys=None, defines: Optional[List[str]] = None,
                          symbol: Optional[str] = None):
    """Front half of every trace runner: split and instrument, then locate the kernel's
    parameters (None when not found or unparseable). ``disable_keys`` replays the artifact's
    salvage; ``defines`` (``NAME=value`` tokens) are the build's."""
    if includes is None:
        includes = [os.path.dirname(os.path.abspath(source_path))]
    res = split_source(source_path,
                       arch=int("".join(c for c in arch if c.isdigit())) * 10,
                       extra_includes=includes, comments=True, instrument=True,
                       instrument_keep=kernel,
                       split_builtin_reads=split_builtin_reads,
                       split_inline_helpers=split_inline_helpers,
                       disable_keys=disable_keys, defines=defines)
    params = _kernel_params(source_path, symbol or kernel, includes, defines)
    return res, params, includes


def split_replay(res, asked) -> Optional[dict]:
    """The trace's ``split_replay``: how the instrument split replayed the artifact's
    salvage, or None."""
    if res is None or not asked:
        return None
    out = {"asked": len(asked), "applied": res.disable_keys_applied}
    stray = res.disable_keys_unmatched or []
    if stray:
        out["unmatched"] = len(stray)
        out["note"] = (
            f"{len(stray)} of the {len(asked)} statement(s) the artifact's "
            "verified split kept whole match no statement of the instrument "
            "split's parse, so none was kept whole here: the trace "
            "instruments the plain split and may not join the artifact's "
            "parts (rebuild the artifact, then trace again)")
    return out


def part_subexpr(sub_id: int, p) -> dict:
    """The ``trace@1`` ``subexprs`` row of one instrument split part, probed as ``sub_id``. Its
    source range ends at ``end_line``/``end_col``, which a verbatim build's statement join reads
    (match.statement_join)."""
    s = {"id": sub_id, "temp": p.temp, "op": p.op, "text": p.text,
         "line": p.start_line, "col": p.start_col,
         "end_line": p.end_line, "end_col": p.end_col}
    for k in ("dtype", "alias", "probe", "not_recorded",
              "arith", "load", "cast", "cond", "assign", "decl"):
        v = getattr(p, k)
        if v:
            s[k] = v
    return s


def _assemble_trace(res, source_path: str, kernel: str, arch: str, grid, block,
                    blob: bytes, total: int, status: int,
                    collapse_threshold: int, collapse_keep: int,
                    runner: str, params=None, subexprs=None,
                    source_text=None) -> dict:
    """Back half of every trace runner: the probe blob becomes the ``trace@1`` artifact; the
    wire format and post-processing are the same whichever backend ran (``runner`` says)."""
    # a record's ``iter`` is the lane's own firing ordinal (a statement run once per lane is
    # one instance, ``wave`` keeping the scheduler ordinal); collapsed loops stay
    # run-indexed; cross-warp re-convergence is out of scope
    stats: dict = {}
    records, frontier, n, collapsed = _build_records(
        blob, collapse_threshold, collapse_keep,
        block_threads=block[0] * block[1] * block[2], stats=stats)
    cut = sum(1 for r in records if r.get("truncated"))
    # subexprs mirror the instrument split's parts (id == part index); ``probe`` marks an
    # instrument-only subexpr a consumer joining to the artifact must skip. A caller that
    # passes ``subexprs`` (the block trace) owns provenance, and ``res`` may be None.
    if subexprs is None:
        subexprs = [part_subexpr(i, p) for i, p in enumerate(res.parts)]
    else:
        subexprs = list(subexprs)
    out = {
        "schema": "lineinfo-split/trace@1",
        "kernel": kernel, "arch": arch, "grid": list(grid), "block": list(block),
        # the source a viewer shows: ``source_text`` overrides the file (the block trace's
        # rewritten twin must show the user's text)
        "source": (source_text if source_text is not None
                   else read_source(source_path, source_path)),
        "subexprs": subexprs,
        "records": records,
        "frontier": frontier,
        "total": total, "captured": n, "overflow": total > n,
        "lane_iters": True,     # iter == per-lane ordinal (normalize_lane_iters)
        # 2: a __half, a bfloat16 and a vector are typed (f16, f32x4, ...); 1 (absent) held
        # each as one raw word, which a diff across the two cannot compare.
        # 3: a pointer names its memory space (ptr_global, ptr_shared, ...), where 2 held a raw word
        "value_encoding": VALUE_ENCODING,
        "collapsed": collapsed,
        "collapse": {"threshold": collapse_threshold, "keep": collapse_keep},
        "cap_reached": status == 3,
        "deadlock": status == 1, "status": status,
        "runner": runner,
    }
    if stats["values"] != n:
        out["values"] = stats["values"]     # a wide value is one value of several slots
    if cut:
        out["truncated_values"] = cut       # wider than their slots: the first bytes only
    if params is not None:
        out["input_model"] = deterministic_input_model(params)
    return out


def run_trace(source_path: str, kernel: str, arch: Optional[str] = None,
              grid: Tuple[int, int, int] = (1, 1, 1),
              block: Tuple[int, int, int] = (32, 1, 1),
              workdir: Optional[str] = None,
              # a list of dirs: a str would expand to one -I per character
              includes: Optional[List[str]] = None,
              timeout: float = 5.0,
              capacity: Optional[int] = None,
              collapse_threshold: int = 256, collapse_keep: int = 32,
              device_iter_cap: Optional[int] = None,
              split_builtin_reads: bool = False,
              split_inline_helpers: bool = False,
              warp: Optional[int] = 0, *,
              gpu_type: Optional[str] = None, dims: Optional[dict] = None,
              smem: int = 0, finalize_args=None,
              pack_groups: Optional[dict] = None,
              cooperative: bool = False,
              gpu_count: int | str = 1, multi_gpu: Optional[bool] = None,
              nvcc_flags: Optional[List[str]] = None, warps=None,
              symbol: Optional[str] = None, launch_attrs: Optional[dict] = None,
              cluster: Optional[List[int]] = None) -> Optional[dict]:
    """Capture and post-process a value trace on the boundary (``mcp_trace.run_trace_mcp``;
    same artifact and ``None`` / ``{"error": ...}`` outcomes).

    For a template, ``kernel`` names the definition to instrument and ``symbol`` names
    the instantiation to launch. ``arch`` None resolves as the CLI's ``--arch`` does.
    ``gpu_type``, ``dims``, ``smem``, ``finalize_args``, ``pack_groups``, ``cooperative``,
    ``launch_attrs`` and ``cluster`` pass through (a ``--plan-file`` launch rides them).
    Livelock bounds (runtime/lis_probe.cuh): ``capacity`` is the global
    record cap (-DLIS_TRACE_CAPACITY, default 4M records); ``collapse_threshold`` /
    ``collapse_keep`` collapse a pathological loop's middle (:func:`_collapse_loops`);
    ``device_iter_cap`` stops each (warp, sub_id) after K firings on the device."""
    from . import mcp_trace
    if arch is None:
        from . import arch_resolve
        try:
            arch = arch_resolve.resolve(None, gpu_type=gpu_type, live=True).arch
        except arch_resolve.ArchUnresolved as e:
            return {"error": f"no arch: {e}"}
    extra = {"cooperative": True} if cooperative else {}
    extra.update({key: value for key, value in (("symbol", symbol), ("launch_attrs", launch_attrs),
                                                ("cluster", cluster)) if value is not None})
    return mcp_trace.run_trace_mcp(
        source_path, kernel, arch=arch, grid=grid, block=block,
        workdir=workdir, includes=includes, timeout=timeout,
        capacity=capacity, collapse_threshold=collapse_threshold,
        collapse_keep=collapse_keep, device_iter_cap=device_iter_cap,
        split_builtin_reads=split_builtin_reads,
        split_inline_helpers=split_inline_helpers, warp=warp, warps=warps,
        gpu_type=gpu_type, dims=dims, smem=smem, finalize_args=finalize_args,
        pack_groups=pack_groups,
        gpu_count=gpu_count, multi_gpu=multi_gpu,
        # the build's flags; None: the fast-math default every surface compiles with
        nvcc_flags=with_default_math(None) if nvcc_flags is None else list(nvcc_flags), **extra)


def _is_bad(v):
    """NaN or Inf, in a scalar or in any lane of a vector."""
    if isinstance(v, list):
        return any(_is_bad(x) for x in v)
    return isinstance(v, float) and (v != v or v in (float("inf"), float("-inf")))


_FLOAT_DTYPES = {"float", "double", "long double", "__half", "half", "f32", "f64", "f16"}


def _fmt_val(v, dtype: str = "") -> str:
    """Value formatting for every textual projection: a float always has a point or
    exponent, a float-typed value renders as a float even if it arrived as an int, and
    non-finite tokens pass through. A vector prints its lanes, ``[1.0, 2.0]``."""
    if isinstance(v, list):
        return "[" + ", ".join(_fmt_val(x, dtype) for x in v) + "]"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return "NaN"
        if v == float("inf"):
            return "+inf"
        if v == float("-inf"):
            return "-inf"
        s = repr(v)
        return s if ("." in s or "e" in s or "E" in s) else s + ".0"
    if isinstance(v, int) and dtype in _FLOAT_DTYPES:
        return _fmt_val(float(v))
    return str(v)


def _sub_label(s: dict) -> str:
    """Label for a sub-expression: alias, temp, the probed text of an instrument-only probe,
    or the operator token."""
    return (s.get("alias") or s.get("temp")
            or (s.get("text", "") if s.get("probe") else "")
            or s.get("op") or "?")


#: the calls calls_not_recorded_lines names one by one
_TEXT_CALLS_MAX = 20


def calls_not_recorded(trace: dict) -> List[dict]:
    """The ``subexprs`` rows of the calls that say in ``not_recorded`` why they have no record
    (split_nodes.Part.not_recorded), in source order. A trace captured before that field existed
    names none."""
    return sorted((s for s in trace.get("subexprs") or [] if s.get("not_recorded")),
                  key=lambda s: (s["line"], s.get("col") or 0, s["id"]))


def call_place(s: dict) -> str:
    """Where a call that is not recorded stands: ``line 5: `sq(a)` ``."""
    return f"line {s['line']}: `{' '.join(s['text'].split())}`"


def calls_not_recorded_lines(trace: dict) -> List[str]:
    """calls_not_recorded as list items, each naming the call and why, for to_text and explain."""
    calls = calls_not_recorded(trace)
    out = [f"  - {call_place(s)} is not recorded: {s['not_recorded']}"
           for s in calls[:_TEXT_CALLS_MAX]]
    if len(calls) > _TEXT_CALLS_MAX:
        out.append(f"  - and {len(calls) - _TEXT_CALLS_MAX} more")
    return out


def to_text(trace: dict, tids: Optional[List[int]] = None, max_threads: int = 3) -> str:
    """Text projection of a trace: per-thread waveforms by source line, plus anomaly and
    divergence summaries, to find where a value first goes wrong."""
    sub = {s["id"]: s for s in trace["subexprs"]}
    by_tid: dict = {}
    for r in trace["records"]:
        by_tid.setdefault(r["tid"], []).append(r)
    all_tids = sorted(by_tid)
    if tids is None:
        tids = all_tids[:max_threads]
    if trace.get("total_saturated"):
        # the slot counter stops at 2^31 (__lis_reserve): `total` is a floor
        over = ("  (OVERFLOW: the probe counter saturated at 2^31 firings, "
                "so the true total is unknown; increase LIS_TRACE_CAPACITY "
                "or narrow the capture)")
    elif trace.get("overflow"):
        over = "  (OVERFLOW: increase LIS_TRACE_CAPACITY)"
    else:
        over = ""
    cut = trace.get("truncated_values") or 0
    out = [f"# value trace: {trace['kernel']}  grid={trace['grid']} block={trace['block']}",
           f"# {trace['captured']} records"
           + (f" ({trace['values']} values)" if trace.get("values") is not None else "")
           + f" over {len(all_tids)} threads" + over
           + ("  (pathological loops collapsed)" if trace.get("collapsed") else "")
           + (f"  ({cut} value{'s' if cut > 1 else ''} wider than {'their' if cut > 1 else 'its'}"
              " probe's slots: the first bytes only)" if cut else ""),
           ""]
    if trace.get("cap_reached"):
        out.append("## CAPTURE CAP HIT — LIS_TRACE_CAPACITY reached while the kernel was"
                   " still running (livelock?); trace is a bounded prefix")
        out.append("")
    dc = trace.get("device_cap") or {}
    if dc.get("truncated"):
        least = "at least " if dc.get("saturated") else ""
        out.append(f"## DEVICE CAP — each warp recorded only the first {dc.get('k')} "
                   f"firings of a sub-expression; {least}{dc.get('suppressed')} warp "
                   "firings beyond that were dropped, so later loop iterations are "
                   "missing")
        out.append("")
    # deadlock: the last sub-expression each thread reached
    if trace.get("deadlock"):
        out.append("## DEADLOCK — kernel did not complete; showing where each warp is stuck")
        bywarp: dict = {}
        for fr in trace.get("frontier", []):
            bywarp_key = fr["warp"]
            bywarp.setdefault(bywarp_key, {}).setdefault(fr["sub_id"], []).append(fr["tid"])
        for warp in sorted(bywarp):
            for sub_id, tids_at in sorted(bywarp[warp].items()):
                s = sub[sub_id]
                rng = f"{min(tids_at)}-{max(tids_at)}" if len(tids_at) > 1 else str(tids_at[0])
                out.append(f"  warp {warp}: threads {rng} last reached line {s['line']} "
                           f"`{s['text']}` ({_sub_label(s)})")
        out.append("")
    # anomalies across ALL threads, where correctness usually breaks first
    bad = [(r["tid"], sub[r["sub_id"]]) for r in trace["records"] if _is_bad(r["value"])]
    if bad:
        out.append(f"## anomalies: {len(bad)} NaN/Inf values")
        seen = set()
        for tid, s in bad:
            key = (s["id"],)
            if key in seen:
                continue
            seen.add(key)
            out.append(f"  - first at line {s['line']}: `{s['text']}` ({_sub_label(s)})")
        out.append("")
    unrecorded = calls_not_recorded_lines(trace)
    if unrecorded:
        out += [f"## calls not recorded ({len(calls_not_recorded(trace))})", *unrecorded, ""]
    for tid in tids:
        recs = sorted(by_tid.get(tid, []), key=lambda r: r["seq"])
        out.append(f"## thread {tid}")
        last_line = None
        for r in recs:
            s = sub[r["sub_id"]]
            if r.get("elided"):
                out.append(f"    … {r['elided']} iterations omitted …")
                last_line = None
            if s["line"] != last_line:
                out.append(f"  line {s['line']}:")
                last_line = s["line"]
            mark = "  <-- NaN/Inf" if _is_bad(r["value"]) else ""
            label = _sub_label(s) + (f"#{r['iter']}" if r.get("iter") else "")
            note = f"  ×{r['count']} (constant)" if r.get("count", 1) > 1 else ""
            val = _fmt_val(r["value"], s.get("dtype", ""))
            if s.get("dtype"):
                val = f"{val} [{s['dtype']}]"
            out.append(f"    {label:8} = {val:18} {s['text']}{mark}{note}")
        out.append("")
    return "\n".join(out)


# Trace diff: align two value traces on (tid, sub_id, iter, occurrence), sub_ids matched
# across edits on (temp, text, line, col), and find where they first diverge, bitwise with
# NaN == NaN. The output is a tdiff artifact.

def _sub_key(s):
    """Content identity of a sub-expression across edits; the column keeps two probes of one
    variable in one condition apart. A block trace's binder point is what it is (its block, name, side
    and place), not its label, so captures whose labels are worded differently still align."""
    if s.get("trace_kind") == "binder":
        return ("binder", s.get("block"), s.get("block_kind", "sass"), s.get("name"), s.get("phase"), s.get("line"),
                s.get("col"))
    return (s.get("temp", ""), s.get("text", ""), s.get("line"), s.get("col"))


def _align_subexprs(a_subs, b_subs):
    """Map A sub_id -> B sub_id: identity for identical tables, else a content match on keys
    unique on both sides; the rest stays unmatched and reported."""
    from collections import defaultdict
    a_by = {s["id"]: s for s in a_subs}
    b_by = {s["id"]: s for s in b_subs}
    if set(a_by) == set(b_by) and all(_sub_key(a_by[i]) == _sub_key(b_by[i]) for i in a_by):
        return {i: i for i in a_by}, [], [], "identical"
    b_index = defaultdict(list)
    for s in b_subs:
        b_index[_sub_key(s)].append(s["id"])
    a2b, used_b = {}, set()
    for s in a_subs:
        cands = [bid for bid in b_index.get(_sub_key(s), []) if bid not in used_b]
        if len(cands) == 1:
            a2b[s["id"]] = cands[0]
            used_b.add(cands[0])
    unmatched_a = [i for i in a_by if i not in a2b]
    unmatched_b = [i for i in b_by if i not in used_b]
    return a2b, unmatched_a, unmatched_b, "content (temp,text,line,col)"


def _pair_functions(a: dict, b: dict):
    """Two kernels of one file share its sub-expression table, and each trace reaches only its own
    function's (and its callees') entries. What both reach pairs as itself; what one side alone
    reaches pairs in source order on what it computes (text, operator, probe role, condition), so
    A/B kernels written side by side diff like two versions of one. Entries neither reaches are
    another kernel's and stay out."""
    import difflib
    sub = {s["id"]: s for s in a["subexprs"]}
    reach_a = {r["sub_id"] for r in a["records"]}
    reach_b = {r["sub_id"] for r in b["records"]}

    def own(reach, other):
        return sorted(reach - other, key=lambda i: (sub[i]["line"], sub[i].get("col") or 0, i))

    def key(i):
        s = sub[i]
        return (s["text"], s.get("op", ""), s.get("probe") or "", bool(s.get("cond")))
    own_a, own_b = own(reach_a, reach_b), own(reach_b, reach_a)
    a2b = {i: i for i in sorted(reach_a & reach_b)}
    sm = difflib.SequenceMatcher(None, [key(i) for i in own_a], [key(i) for i in own_b],
                                 autojunk=False)
    for m in sm.get_matching_blocks():
        a2b.update(zip(own_a[m.a:m.a + m.size], own_b[m.b:m.b + m.size]))
    paired = set(a2b.values())
    return (a2b, [i for i in own_a if i not in a2b], [i for i in own_b if i not in paired],
            f"function position ({a.get('kernel')} vs {b.get('kernel')})")


# values of different kinds never compare equal, whatever their bits (i64 -1 / u64 2^64-1,
# True / 1, 0 / 0.0)
_KIND_INT, _KIND_NEG, _KIND_BOOL, _KIND_FLOAT, _KIND_OTHER = range(5)


def _val_bits(value):
    """(uint64 bits, isnan, kind) of a value: floats pack as f64 bits (-0.0 != 0.0), every
    NaN canonicalizes (NaN == NaN), bool is tested before int; a vector, lane by lane."""
    if isinstance(value, list):
        return tuple(_val_bits(x) for x in value), False, _KIND_OTHER
    if isinstance(value, bool):
        return (1 if value else 0), False, _KIND_BOOL
    if isinstance(value, float):
        if value != value:
            return 0, True, _KIND_FLOAT
        return struct.unpack("<Q", struct.pack("<d", value))[0], False, _KIND_FLOAT
    if isinstance(value, int):
        return (value & 0xFFFFFFFFFFFFFFFF, False, _KIND_NEG if value < 0 else _KIND_INT)
    return hash(str(value)) & 0xFFFFFFFFFFFFFFFF, False, _KIND_OTHER


_TYPED_SINCE_2 = re.compile(r"f16|bf16|[a-z]+\d*x\d+")


def _recoded(ra: dict, rb: dict) -> bool:
    """A raw word on one side where value encoding 2 types the other (f16, f32x2, ...): a capture from before the
    typing, not a difference of the kernels. A pointer is no such pair: its raw word was its whole address
    (same_value)."""
    ta, tb = ra.get("type"), rb.get("type")
    return (ta != tb and "raw" in (ta, tb)
            and bool(_TYPED_SINCE_2.fullmatch(str(tb if ta == "raw" else ta))))


def comparable(ra: dict, rb: dict, encodings: Tuple[int, int]) -> bool:
    """Whether two records are compared at all: across two value encodings a raw word and its typed lanes are set
    aside (_recoded), never read as a difference of the kernels. Every comparer asks this before
    same_value."""
    return encodings[0] == encodings[1] or not _recoded(ra, rb)


WINDOWED_POINTERS = ("ptr_shared", "ptr_local")

# the value encoding run_trace writes; from 3 on a pointer is typed by its space, so a raw word is never one
VALUE_ENCODING = 3


def value_encoding(trace: Optional[dict]) -> int:
    """A capture's value encoding: 1 when it predates the field."""
    return int((trace or {}).get("value_encoding", 1))


def compare_key(value, typ):
    """What same_value compares of a value of type ``typ``: a generic shared or local pointer's offset in its
    window (whose base moves from one launch to the next), any other value's bits (_val_bits)."""
    if typ in WINDOWED_POINTERS:
        try:
            return (int(value, 0) if isinstance(value, str) else int(value)) & _WINDOW_MASK
        except (TypeError, ValueError):
            pass
    return _val_bits(value)


def same_value(ra: dict, rb: dict, encodings: Tuple[int, int] = (VALUE_ENCODING, VALUE_ENCODING)) -> bool:
    """Whether two records hold the same value: equal bits and kind and one recorded
    ``type`` (an untyped legacy record compares by value). A pointer (a ``ptr_*`` type, lis_probe.cuh __lis_meta)
    equals only a pointer into the same space: a generic shared or local address by its offset in the window, whose
    base moves from one launch to the next, any other exactly (both builds of a trace get the same buffers).
    ``encodings`` are the two records' captures' (value_encoding). A raw word from a capture before pointers were
    typed (below 3) held the whole address, so it reads by its partner's rule; from 3 on a raw word is an opaque
    value, such as a struct, and never equals a pointer."""
    ta, tb = ra.get("type"), rb.get("type")
    if ta in _POINTER_TYPES or tb in _POINTER_TYPES:
        va, vb = ra.get("value"), rb.get("value")
        if ta == "raw" and encodings[0] < VALUE_ENCODING:
            ta = tb
        elif tb == "raw" and encodings[1] < VALUE_ENCODING:
            tb = ta
        if ta != tb or not isinstance(va, int) or not isinstance(vb, int):
            return False
        return compare_key(va, ta) == compare_key(vb, tb) if ta in WINDOWED_POINTERS else va == vb
    return (_val_bits(ra.get("value")) == _val_bits(rb.get("value"))
            and (ta is None or tb is None or ta == tb))


def _diff_index(records, sub_map):
    """Named occurrence keys in record order, with an index into the artifact: duplicate
    firings pair nth to nth; values stay in the records for ``same_value``."""
    dtype = [(name, "<i8") for name in ("tid", "sub", "iter", "seq", "occ", "record")]
    index = np.fromiter(
        ((r["tid"], sub_map[r["sub_id"]], r.get("iter", 0), r["seq"], 0, j)
         for j, r in enumerate(records) if r["sub_id"] in sub_map), dtype=dtype)
    if len(index):
        group = ["tid", "sub", "iter"]
        order = np.argsort(index[group + ["seq"]], kind="stable")
        keys = index[group][order]
        new = np.ones(len(index), bool)
        new[1:] = keys[1:] != keys[:-1]
        positions = np.arange(len(index))
        starts = np.maximum.accumulate(np.where(new, positions, 0))
        index["occ"][order] = positions - starts
    return index


def _is_int(v) -> bool:
    """An int that fits the diff's int64 columns (a bool is not one)."""
    return (isinstance(v, int) and not isinstance(v, bool) and -(1 << 63) <= v < (1 << 63))


def _is_str(v) -> bool:
    return isinstance(v, str)


# the trace@1 fields diff_traces reads: (field, required, check, type in words). Optional
# ones, when present, feed numpy int columns, dict keys or labels, so their type matters.
_TRACE_SUBEXPR_FIELDS = (
    ("id", True, _is_int, "an int64"),
    ("text", True, _is_str, "a string"),
    ("line", True, _is_int, "an int64"),
    ("temp", True, lambda v: isinstance(v, (str, bool)), "a string"),
    ("op", False, _is_str, "a string"),
    ("col", False, lambda v: v is None or _is_int(v), "an int64"),
    ("dtype", False, _is_str, "a string"),
    ("alias", False, _is_str, "a string"),
    ("not_recorded", False, _is_str, "a string"),
    ("probe", False, _is_str, "a string"),
    ("cond", False, lambda v: isinstance(v, bool), "a bool"),
)
_TRACE_RECORD_FIELDS = (
    ("sub_id", True, _is_int, "an int64"),
    ("tid", True, _is_int, "an int64"),
    ("seq", True, _is_int, "an int64"),
    ("value", True, lambda v: True, "a value"),
    ("type", False, _is_str, "a string"),
    ("iter", False, _is_int, "an int64"),
    ("count", False, _is_int, "an int64"),
    ("elided", False, _is_int, "an int64"),
    ("lane", False, lambda v: v is None or _is_int(v), "an int64"),
    ("warp", False, lambda v: v is None or _is_int(v), "an int64"),
)


def trace_diff_problem(t) -> Optional[str]:
    """Why ``t`` cannot be diffed as a trace@1 artifact (a missing or mistyped field), or
    None; refused in words, not a KeyError. The caller checks ``schema`` first."""
    if not isinstance(t, dict):
        return f"a trace is a JSON object, not {type(t).__name__}"
    for key in ("subexprs", "records"):
        if key not in t:
            return f"missing required field {key!r}"
        if not isinstance(t[key], list):
            return (f"{key!r} must be a list (got "
                    f"{type(t[key]).__name__})")
    for key, fields in (("subexprs", _TRACE_SUBEXPR_FIELDS),
                        ("records", _TRACE_RECORD_FIELDS)):
        for i, row in enumerate(t[key]):
            if not isinstance(row, dict):
                return (f"{key}[{i}] must be an object (got "
                        f"{type(row).__name__})")
            for name, required, ok, want in fields:
                if name not in row:
                    if required:
                        return f"{key}[{i}] has no {name!r}"
                    continue
                if not ok(row[name]):
                    return (f"{key}[{i}].{name} must be {want} (got "
                            f"{type(row[name]).__name__} {row[name]!r:.40})")
    ids = {s["id"] for s in t["subexprs"]}
    for i, r in enumerate(t["records"]):
        if r["sub_id"] not in ids:
            return f"records[{i}].sub_id {r['sub_id']} names no subexpr"
    return None


def capture_flags(t: dict) -> dict:
    """The partial-capture fields a catalog row carries: ``overflow``, ``cap_reached``,
    ``deadlock``, and ``total_saturated`` / ``device_cap`` when present."""
    row = {"overflow": bool(t.get("overflow")),
           "cap_reached": bool(t.get("cap_reached")),
           "deadlock": bool(t.get("deadlock"))}
    if t.get("total_saturated"):
        row["total_saturated"] = True
    if t.get("device_cap"):
        row["device_cap"] = t["device_cap"]
    if t.get("truncated_values"):
        row["truncated_values"] = t["truncated_values"]
    return row


def partial_reasons(t: dict) -> List[str]:
    """Why a capture holds fewer firings than the kernel made, in words (empty when none):
    a diff covers only kept records. A loop folded into runs is no loss; one that dropped its middle
    iterations is, and diff_traces says so (dropped_middles), since only its head and tail were kept."""
    why = []
    total, captured = t.get("total"), t.get("captured")
    if t.get("total_saturated"):
        # the counter stops at 2^31, and exactly that many firings reads the same: a floor
        why.append(f"captured {captured} of at least {total} firings "
                   "(the probe's slot counter saturated)")
    elif t.get("overflow"):
        why.append(f"captured {captured} of {total} firings")
    dc = t.get("device_cap") or {}
    if dc.get("truncated"):
        least = "at least " if dc.get("saturated") else ""
        why.append(f"the device cap (the first {dc.get('k')} firings per warp "
                   f"and sub-expression) dropped {least}{dc.get('suppressed')} "
                   "warp firings")
    if t.get("truncated_values"):
        why.append(f"{t['truncated_values']} value(s) wider than their probe's slots kept only "
                   "their first bytes")
    if t.get("cap_reached"):
        why.append("the capture cap was hit while the kernel still ran")
    if t.get("deadlock"):
        why.append("the kernel did not complete")
    return why


# Why a diff whose records pair up compared none of them (summary n_paired > 0, n_compared 0), when its summary
# carries no verdict to say so
NOTHING_COMPARED = ("every paired record holds one raw word in one capture and typed values in the other (a capture "
                    "from before value typing), so none was compared: capture the older side again")
_POINTER_TYPES = frozenset({"ptr_global", "ptr_shared", "ptr_local", "ptr"})
_WINDOW_MASK = (1 << 32) - 1


def _capture_iters(t: dict) -> Optional[int]:
    """The firings per point a stored block trace's capture kept (1: the last firing), or None."""
    it = ((t.get("block_trace") or {}).get("capture") or {}).get("iters")
    return int(it) if it else None


_FIRST_N_MODEL = re.compile(r"first (\d+) firings")


def _kept_firings(t) -> Optional[int]:
    """The firings per point a block trace's capture kept, from its ``iters`` or else its
    ``iteration_model`` words (blocktrace.iteration_model): 1 is the last firing, N > 1 the first N.
    None when the capture names neither in a form read here (a plain trace, or an older capture)."""
    cap = ((t.get("block_trace") or {}).get("capture") or {}) if isinstance(t, dict) else {}
    it = cap.get("iters") if isinstance(cap, dict) else None
    if isinstance(it, int) and not isinstance(it, bool) and it >= 1:
        return it
    model = cap.get("iteration_model") if isinstance(cap, dict) else None
    if not isinstance(model, str):
        return None
    if model.startswith("last firing"):
        return 1
    m = _FIRST_N_MODEL.match(model)
    return int(m.group(1)) if m and int(m.group(1)) > 1 else None


def iteration_models_differ(a: dict, b: dict) -> Optional[str]:
    """Why two stored block traces cannot be diffed record by record, or None. Under iters 1 a capture
    keeps each point's last firing as iter 0, and under iters N it keeps the first N as iter 0..N-1, so
    captures with different iters keep different firings: a last firing pairs with a first one, and of two
    first-N captures only the shorter one's firings have partners. A trace whose capture says neither
    (a plain trace, or one stored before captures said) passes."""
    kept = [_kept_firings(t) for t in (a, b)]
    if None in kept or kept[0] == kept[1]:
        return None
    what = ["last firing (iters 1)" if n == 1 else f"first {n} firings (iters {n})" for n in kept]
    return (f"A kept each point's {what[0]} and B its {what[1]}, so their records cannot be paired one "
            "for one: capture both with the same iters")


def _exited_by_tid(t: dict) -> Dict[int, dict]:
    """``t``'s lanes that EXITed inside a ``__sass__`` block (blocktrace.exited_lanes), by thread id, each
    with its block's first in-point (from the trace's own probe rows when the entry does not name it) and
    ``kept``, the firings per point the capture kept (1: the last firing; an entry stored without it reads
    the capture's)."""
    first = {}
    for sx in t.get("subexprs") or []:
        if sx.get("probe") == "block" and sx.get("phase") == "in" and sx.get("block") is not None:
            first[sx["block"]] = min(sx["id"], first.get(sx["block"], sx["id"]))
    out = {}
    for e in t.get("exited") or []:
        if isinstance(e, dict) and "tid" in e:
            out[int(e["tid"])] = dict(e, first_in=e.get("first_in", first.get(e.get("block"))),
                                      kept=int(e.get("kept") or _capture_iters(t) or 1))
    return out


def _past_exit(tids, subs, iters, seqs, other: Dict[int, dict], to_own: Dict[int, int], aside=frozenset(),
               kept=None):
    """Three masks over one side's records, for lanes that EXITed on the other side on their k-th entry
    into a block. ``past``: the record comes after this side's k-th entry, so the other side made none like
    it. ``unplaced``: this side's k-th entry was not kept (a loop past the kept firings, or the last firing
    kept from another entry), so a record after the latest kept entry cannot be placed before or after the
    EXIT. Both apply to unmatched records only. ``held``: its (tid, sub_id) kept values of different firings
    on the two sides (blocktrace.exit_aside). ``kept``: this side's firings kept per point, which number its
    records (None: the exited entry's, as in a block trace's own diff, whose two sides keep alike)."""
    past = np.zeros(len(tids), bool)
    unplaced = np.zeros(len(tids), bool)
    held = np.zeros(len(tids), bool)
    if not other and not aside:
        return past, unplaced, held
    tl, il, ql = tids.tolist(), iters.tolist(), seqs.tolist()
    latest: Dict[int, int] = {}
    kth: Dict[int, int] = {}
    for tid, sid, it, q in zip(tl, subs, il, ql):
        e = other.get(tid)
        if e is None or e.get("first_in") is None or to_own.get(e["first_in"]) != sid:
            continue
        latest[tid] = max(q, latest.get(tid, -1))
        k = int(e.get("entered", 1))
        # kept from the first firing on, iter i is entry i + 1; the last firing kept is entry k when both
        # sides fired the in-point k times (else exit_aside named it)
        if (it == k - 1 if (kept or e["kept"]) > 1 else (tid, sid) not in aside):
            kth[tid] = q
    for n, (tid, sid, q) in enumerate(zip(tl, subs, ql)):
        held[n] = (tid, sid) in aside
        if tid in kth:
            past[n] = q > kth[tid]
        elif tid in latest:
            unplaced[n] = q > latest[tid]
    return past, unplaced, held


# The one verdict of a value-trace compare. Every reader prints it rather than
# judging `identical` itself. "not_compared" is neither a pass nor a failure, as a refusal is not a pass.
VERDICT_OUTCOMES = ("equal", "differs", "not_compared")


def _clip_value(v, limit: int = 40) -> str:
    s = str(v)
    return s if len(s) <= limit else s[:limit - 1] + "…"


def trace_verdict(summary: Optional[dict], reference: Optional[dict] = None) -> dict:
    """``{outcome, reason, text, paired, total, first}`` for a tdiff summary, or for a block trace that built no
    reference (``summary`` None, ``reference`` its ``{built, why}``). ``outcome`` is one of
    :data:`VERDICT_OUTCOMES`; ``reason`` a code (None for a plain "equal"); ``paired`` of ``total`` counts the
    larger capture's values; ``first`` the first differing value, when one does."""
    if not isinstance(summary, dict):
        return {"outcome": "not_compared", "reason": "no_reference",
                "text": "not compared: this block has no reference", "why": (reference or {}).get("why"),
                "paired": 0, "total": None, "first": None}
    s = summary
    paired, total = s.get("n_paired"), s.get("n_total")
    out = {"paired": paired, "total": total, "first": None}

    def said(outcome, reason, text):
        return dict(out, outcome=outcome, reason=reason, text=text)
    if (s.get("inputs") or {}).get("same") is False:
        return said("not_compared", "inputs_differ", "not compared: the two captures ran on different inputs")
    fd = s.get("first_diff")
    if fd:
        out["first"] = {k: fd.get(k) for k in ("tid", "line", "text", "iter", "a_value", "b_value")}
        return said("differs", "values", f"differs: first at line {fd.get('line')}, {fd.get('text')}: "
                    f"A {_clip_value(fd.get('a_value'))}, B {_clip_value(fd.get('b_value'))}")
    if s.get("exit_moved"):
        n = s["exit_moved"]
        return said("differs", "exits", f"differs: {n} lane{'s' if n != 1 else ''} exited differently")
    # nothing compared says so before any one-sided record does, as the CLI's exit code always has
    if not s.get("n_compared"):
        if paired:
            # a pair is set aside at a lane's EXIT, or holds a raw word against typed values (an older capture)
            older = "one capture is from an older version (raw words against typed values)"
            if "n_aside" not in s and s.get("after_exit"):
                # a row from before n_aside: after_exit also counts unpaired records past an EXIT, so it cannot say
                # which
                why = "they were set aside at a lane's EXIT, or " + older
            else:
                why = "all were set aside at a lane's EXIT" if s.get("n_aside") and s["n_aside"] >= paired else older
            return said("not_compared", "nothing_compared",
                        f"not compared: {paired} value{' pairs' if paired == 1 else 's pair'} up, but {why}")
        return said("not_compared", "nothing_paired", "not compared: no value of one capture pairs with the other's")
    if s.get("trip_mismatch"):
        return said("differs", "trips", "differs: equal values, but a loop ran a different number of times")
    if s.get("a_only") or s.get("b_only"):
        n = int(s.get("a_only") or 0) + int(s.get("b_only") or 0)
        return said("differs", "firings", f"differs: {n} value{'s' if n != 1 else ''} recorded on one side only")
    subs = s.get("subexprs") or {}
    unmatched = int(subs.get("unmatched_a") or 0) + int(subs.get("unmatched_b") or 0)
    if unmatched:
        # lines an edit moved or changed were never compared, even when they recorded nothing here
        if s.get("unpaired_records"):
            of = f"{paired} of {total}" if isinstance(total, int) else f"{paired}"
            return said("not_compared", "partly_paired", f"not compared: {of} paired, all equal, the rest not "
                        "paired because their lines moved or changed")
        return said("not_compared", "partly_paired", f"not compared: every recorded value paired and was equal, but "
                    f"{unmatched} sub-expression{'s' if unmatched != 1 else ''} did not pair because their lines "
                    "moved or changed")
    # count what was compared: a pair set aside at a lane's EXIT is paired but not compared
    # every record past a lane's EXIT, paired or not, went uncompared, as the text diff and the CLI say
    n, aside = s.get("n_compared"), s.get("after_exit")
    rest = f", all equal ({aside} record{'s' if aside != 1 else ''} past a lane's EXIT not compared)" if aside \
        else ", all equal"
    if s.get("complete") is False:
        return said("equal", "partial", f"equal over the captured records only: {n} compared{rest}")
    return said("equal", None, f"equal: {n} compared{rest}")


def nothing_compared_words(s: dict) -> str:
    """Why nothing was compared although records paired, in the verdict's words when the summary has one: a
    lane's EXIT set them aside, or one capture is older (so that a reader does not blame an older capture
    for an EXIT)."""
    text = (s.get("verdict") or trace_verdict(s)).get("text") or ""     # a row from before the verdict: work it out
    return text.split(": ", 1)[-1] if text.startswith("not compared: ") else NOTHING_COMPARED


def diff_traces(a: dict, b: dict, aside=None) -> dict:
    """Align traces A and B on (tid, sub_id, iter, occurrence), sub_ids mapped across edits,
    and find the first divergence per thread and globally. Only materialized records are
    compared; collapsed regions are noted, never fabricated. Captures of different inputs
    are never identical. ``aside``: (tid, A sub_id) pairs not to compare, a block trace's points that
    an exited lane fired a different number of times on the two sides (blocktrace.exit_aside). Returns
    a ``lineinfo-split/tdiff@1`` artifact (additive fields since @1)."""
    # legacy inputs: align on the per-lane iteration model
    a = normalize_lane_iters(a)
    b = normalize_lane_iters(b)
    a2b, un_a, un_b, method = _align_subexprs(a["subexprs"], b["subexprs"])
    if method == "identical" and a.get("kernel") != b.get("kernel"):
        a2b, un_a, un_b, method = _pair_functions(a, b)
    a_sub = {s["id"]: s for s in a["subexprs"]}
    b_sub = {s["id"]: s for s in b["subexprs"]}
    a_recs, b_recs = a["records"], b["records"]
    ai = _diff_index(a_recs, a2b)
    bj = _diff_index(b_recs, {sid: sid for sid in a2b.values()})
    ta, ia, qa, oa, ja = (ai[name] for name in ("tid", "iter", "seq", "occ", "record"))
    tb, ib, ob, jb = (bj[name] for name in ("tid", "iter", "occ", "record"))
    # occurrence makes each key unique, so the keys intersect directly
    fields = ["tid", "sub", "iter", "occ"]
    _, amatch, bmatch = np.intersect1d(ai[fields], bj[fields],
                                     assume_unique=True, return_indices=True)
    bi = np.full(len(ai), -1, np.int64)
    bi[amatch] = bmatch
    found = bi >= 0
    eq, trip = np.zeros(len(ai), bool), np.zeros(len(ai), bool)
    pairs = [(a_recs[int(ja[x])], b_recs[int(jb[y])]) for x, y in zip(amatch, bmatch)]
    encodings = (value_encoding(a), value_encoding(b))
    eq[amatch] = np.fromiter((same_value(x, y, encodings) for x, y in pairs), bool)
    addressed = np.zeros(len(ai), bool)
    addressed[amatch] = np.fromiter((x.get("type") in _POINTER_TYPES or y.get("type") in _POINTER_TYPES
                                     for x, y in pairs), bool, len(pairs))
    # across two value encodings a raw word and its typed lanes are set aside, never compared (comparable)
    recoded = np.zeros(len(ai), bool)
    recoded[amatch] = np.fromiter((not comparable(x, y, encodings) for x, y in pairs), bool, len(pairs))
    # A lane that EXITed in one side's __sass__ block made no record past the EXIT while the other side's
    # lane ran on: those records are set aside as after the exit, neither missing nor different. A point
    # an exited lane's entry names `aside` kept values of different firings on the two sides.
    ex_a, ex_b = _exited_by_tid(a), _exited_by_tid(b)
    # A lane EXITed on one side while the other's ran on is set aside only when the other side does not model
    # the EXIT: it lists no exit in that block and is no block trace's reference (whose code EXITs a lane only
    # by its own asm "exit;"). Otherwise, or when the lane EXITed on both sides but on another entry or in
    # another block, it took another path: a difference itself, and none of its records is set aside.
    # A capture that never recorded the thread (one outside its window) or never traced the EXIT's block says
    # nothing either way.
    blocks = ({e.get("block") for e in ex_a.values()}, {e.get("block") for e in ex_b.values()})
    traced = tuple({sx.get("block") for sx in t_.get("subexprs") or []} for t_ in (a, b))
    seen = (({int(r["tid"]) for r in a_recs}, {int(r["tid"]) for r in b_recs}) if (ex_a or ex_b)
            else (set(), set()))

    def _moved(t):
        ea, eb = ex_a.get(t), ex_b.get(t)
        if ea and eb:
            return ((ea.get("block"), ea.get("entered")) != (eb.get("block"), eb.get("entered"))
                    and (ea.get("block") in traced[1] or eb.get("block") in traced[0]))
        e, t_own, theirs, k = (ea, a, blocks[1], 1) if ea else (eb, b, blocks[0], 0)
        return (t in seen[k] and e.get("block") in traced[k]
                and ((t_own.get("block_trace") or {}).get("side") == "ref" or e.get("block") in theirs))
    moved = {t for t in ex_a.keys() | ex_b.keys() if _moved(t)}
    sa, sb = ({t: e for t, e in ex.items() if t not in moved} for ex in (ex_a, ex_b))
    b2a = {v: k for k, v in a2b.items()}
    aside = {(int(t), int(sid)) for t, sid in (aside or ()) if int(t) not in moved}
    marks = bool(sa or sb or aside)
    past_a, loose_a, aside_a = _past_exit(ta, [a_recs[int(j)]["sub_id"] for j in ja] if marks else [], ia, qa,
                                          sb, b2a, aside, _capture_iters(a))
    past_b, loose_b, aside_b = _past_exit(tb, [b_recs[int(j)]["sub_id"] for j in jb] if marks else [], ib,
                                          bj["seq"], sa, a2b, {(t, a2b[sid]) for t, sid in aside if sid in a2b},
                                          _capture_iters(b))
    if len(amatch):
        aside_a[amatch] |= aside_b[bmatch]
        aside_b[bmatch] |= aside_a[amatch]
    compared = found & ~recoded & ~aside_a
    eq &= compared
    trip[amatch] = np.fromiter(
        (int(a.get("count", 1)) != int(b.get("count", 1))
         or int(a.get("elided", 0)) != int(b.get("elided", 0))
         for a, b in pairs), bool)
    trip &= ~aside_a
    past_a &= ~found
    loose_a &= ~found
    after_a = past_a | loose_a | aside_a
    diverged, a_only = compared & ~eq, ~found & ~after_a
    b_only = np.ones(len(bj), bool)
    b_only[bmatch] = False
    past_b &= b_only
    loose_b &= b_only
    after_b = past_b | loose_b | aside_b
    b_only &= ~after_b
    # the records set aside, a matched pair once
    held_b = np.zeros(len(bj), bool)
    held_b[bmatch] = True
    n_after = int(after_a.sum()) + int((after_b & ~held_b).sum())
    ea, eb = (np.fromiter((bool(records[int(j)].get("elided")
                               or records[int(j)].get("kind")) for j in indices), bool)
              for records, indices in ((a_recs, ja), (b_recs, jb)))

    def _first(mask):
        # the earliest record of ``mask`` in A's issue order, None when empty
        idxs = np.flatnonzero(mask)
        return int(idxs[np.argmin(qa[idxs])]) if len(idxs) else None

    def _rec_diff(k):
        # bi[k] selects the matched B key; jb locates its original record
        arec, brec = a_recs[int(ja[k])], b_recs[int(jb[int(bi[k])])]
        s = a_sub[arec["sub_id"]]
        return {"tid": int(ta[k]), "sub_id": arec["sub_id"], "iter": int(ia[k]),
                "occ": int(oa[k]),
                "a_value": arec["value"], "b_value": brec["value"],
                "a_type": arec.get("type"), "b_type": brec.get("type"),
                "text": s["text"], "line": s["line"], "op": s.get("op", ""),
                "temp": s["temp"], "seq": int(qa[k])}

    def _trip_diff(k):
        arec, brec = a_recs[int(ja[k])], b_recs[int(jb[int(bi[k])])]
        s = a_sub[arec["sub_id"]]
        return {"tid": int(ta[k]), "sub_id": arec["sub_id"], "iter": int(ia[k]),
                "occ": int(oa[k]),
                "text": s["text"], "line": s["line"], "op": s.get("op", ""),
                "temp": s["temp"],
                "a_count": int(arec.get("count", 1)), "b_count": int(brec.get("count", 1)),
                "a_elided": int(arec.get("elided", 0)), "b_elided": int(brec.get("elided", 0)),
                "seq": int(qa[k])}
    # per-thread rollup; the thread set is bounded to a few warps
    # a moved lane is a thread of the diff even when no probe of its records aligns
    all_tids = np.unique(np.concatenate([ta, tb, np.fromiter(moved, np.int64, len(moved))]).astype(np.int64))
    per_thread = []
    for t in all_tids.tolist():
        am = ta == t
        bm = tb == t
        f = compared & am
        dm = diverged & am
        k = _first(dm)
        fd = None if k is None else _rec_diff(k)
        fdseq = None if fd is None else fd["seq"]
        tm = trip & am
        k = _first(tm)
        first_trip = None if k is None else _trip_diff(k)
        per_thread.append({
            "tid": int(t), "n_compared": int(f.sum()), "n_equal": int((eq & f).sum()),
            "first_diff_seq": fdseq, "first_diff": fd,
            "a_only": int((a_only & am).sum()),
            "b_only": int((b_only & (tb == t)).sum()) if len(tb) else 0,
            "trip_mismatch": int(tm.sum()), "first_trip": first_trip,
            "elided": int((ea[am].astype(bool)).sum())})
        for side, ex in (("a", ex_a), ("b", ex_b)):
            if t in ex and "exited" not in per_thread[-1]:
                e = ex[t]
                per_thread[-1]["exited"] = {"side": side, "block": e.get("block"), "line": e.get("line"),
                                            "entered": e.get("entered"), "came_out": e.get("came_out")}
                per_thread[-1]["after_exit"] = int((after_a & am).sum() + (after_b & ~held_b & bm).sum())
        if t in moved:
            # the entry on which each side EXITed (None: it never did)
            per_thread[-1]["exit_moved"] = {k: (ex.get(t) or {}).get("entered") for k, ex in (("a", ex_a), ("b", ex_b))}
    k = _first(diverged)
    global_first = None if k is None else _rec_diff(k)
    # edited sub-expressions pair on (line, operator token, probe role, is-condition): a
    # probe never pairs with a real part, a condition never with a plain expression
    from collections import defaultdict

    def _ekey(s):
        return (s["line"], s.get("op", ""), s.get("probe") or "", bool(s.get("cond")))
    b_un_by = defaultdict(list)
    for bid in un_b:
        b_un_by[_ekey(b_sub[bid])].append(bid)
    edited, paired_b = [], set()
    for aid in un_a:
        s = a_sub[aid]
        cand = b_un_by.get(_ekey(s), [])
        # a sole candidate is consumed: a B sub-expression pairs at most once
        bid = cand.pop(0) if len(cand) == 1 else None
        if bid is not None:
            paired_b.add(bid)
        edited.append({"a_id": aid, "b_id": bid, "op": s.get("op", ""),
                       "line": s["line"],
                       "temp": s["temp"], "a_text": s["text"],
                       "b_text": b_sub[bid]["text"] if bid is not None else None})
    a_only_n, b_only_n = int(a_only.sum()), (int(b_only.sum()) if len(tb) else 0)
    trip_n = int(trip.sum())
    values_identical = (global_first is None and a_only_n == 0
                        and b_only_n == 0 and trip_n == 0
                        and not un_a and not un_b and not moved)
    # equal records of two different inputs are no identity
    same_inputs, inputs_note = input_identity(a, b)
    identical = values_identical and same_inputs

    def _meta(t):
        return {k: t.get(k) for k in ("kernel", "arch", "grid", "block", "captured",
                                      "total", "overflow", "total_saturated",
                                      "device_cap", "cap_reached", "collapsed",
                                      "deadlock", "status", "input_model")}
    partial = {"a": partial_reasons(a), "b": partial_reasons(b)}
    # a collapsed loop that dropped its middle iterations kept only its head and tail, and its first tail record
    # carries `elided` (the iterations dropped, one record per lane), so a difference in that middle goes unseen
    #; a loop folded into runs (`kind` run, head or tail with no `elided`) keeps every value
    dropped = {side: sum(1 for r in recs if int(r.get("elided") or 0) > 0)
               for side, recs in (("a", a_recs), ("b", b_recs))}
    for side in ("a", "b"):
        if dropped[side]:
            partial[side].append(f"{dropped[side]} collapsed loop(s), counted once per lane, dropped their middle "
                                 "iterations, which were not compared")
    # a lane that EXITed on one side while the other side's ran on: what the other side recorded past the
    # EXIT was not compared, so no verdict covers those lanes' later values
    for side, past, tids in (("a", past_b, tb), ("b", past_a, ta)):
        if past.any():
            lanes = len(set(tids[past].tolist()))
            partial[side].append(
                f"{lanes} lane(s) EXITed in a __sass__ block here while the other capture's lanes ran on, so "
                f"the other capture's {int(past.sum())} record(s) past the EXIT were not compared")
    for side, loose, tids, ex in (("a", loose_b, tb, sa), ("b", loose_a, ta, sb)):
        if loose.any():
            lanes = sorted(set(tids[loose].tolist()))
            # one iteration kept is the last firing again, so placing any entry keeps at least 2
            most = max([2] + [int(ex[t].get("entered", 1)) for t in lanes])
            partial[side].append(
                f"{len(lanes)} lane(s) EXITed on an entry into their block that the capture did not keep, so the "
                f"other capture's {int(loose.sum())} record(s) after the last kept entry cannot be placed before "
                f"or after the EXIT and were not compared: keep at least {most} loop iterations to place them")
    if aside_a.any():
        partial["a"].append(
            f"{int(aside_a.sum())} record(s) of lanes that EXITed were kept from different firings on the two "
            "sides (each keeps its last firing), so they were not compared: a trace that keeps more loop "
            "iterations compares them")
    if recoded.any():
        older = "a" if a.get("value_encoding", 1) < b.get("value_encoding", 1) else "b"
        partial[older].append(
            f"{int(recoded.sum())} record(s) hold one raw word here and typed lanes on the "
            "other side (a capture from before value typing), so they were not "
            "compared: capture this side again")
    subexpr_map = {
        "method": method,
        "matched": [[aid, a2b[aid]] for aid in sorted(a2b)],
        "unmatched_a": [{"id": i, **{k: a_sub[i].get(k)
                                     for k in ("temp", "op", "text", "line")}}
                        for i in un_a],
        "unmatched_b": [{"id": i, **{k: b_sub[i].get(k)
                                     for k in ("temp", "op", "text", "line")}}
                        for i in un_b],
        "edited": edited,
    }
    def _div_entry(k):
        arec, brec = a_recs[int(ja[k])], b_recs[int(jb[int(bi[k])])]
        e = {"tid": int(ta[k]), "sub": arec["sub_id"], "iter": int(ia[k]),
             "occ": int(oa[k]), "b": brec["value"]}
        if brec.get("type") != arec.get("type"):
            e["b_type"] = brec.get("type")     # the B value means another type
        return e
    # viewer overlay: A-space sub_ids with occurrence ordinals; `b_absent` holds the
    # B-only records, addressable in b_trace
    overlay = {
        "unmatched_subs": list(un_a),
        "diverged": [_div_entry(k) for k in np.flatnonzero(diverged).tolist()],
        "absent": [{"tid": int(ta[k]), "sub": a_recs[int(ja[k])]["sub_id"],
                    "iter": int(ia[k]), "occ": int(oa[k])}
                   for k in np.flatnonzero(a_only).tolist()],
        "b_absent": [{"tid": int(tb[k]), "sub": b_recs[int(jb[k])]["sub_id"],
                      "iter": int(ib[k]), "occ": int(ob[k])}
                     for k in np.flatnonzero(b_only).tolist()],
        "first": [{"tid": p["tid"], "sub": p["first_diff"]["sub_id"],
                   "iter": p["first_diff"]["iter"], "occ": p["first_diff"]["occ"]}
                  for p in per_thread if p["first_diff"]],
        "global_first": (None if global_first is None else
                         {"tid": global_first["tid"], "sub": global_first["sub_id"],
                          "iter": global_first["iter"], "occ": global_first["occ"]}),
        # the records set aside at an EXIT, each in its side's sub_ids, ``why``: "past" the EXIT, "unplaced"
        # (not placeable before or after it) or kept from different "firing"s
        "after_exit": [{"side": side, "tid": int(tids[k]), "sub": recs[int(js[k])]["sub_id"],
                        "iter": int(its[k]), "occ": int(occs[k]),
                        "why": "firing" if held[k] else "past" if past[k] else "unplaced"}
                       for side, tids, recs, js, its, occs, past, held, after in (
                           ("a", ta, a_recs, ja, ia, oa, past_a, aside_a, after_a),
                           ("b", tb, b_recs, jb, ib, ob, past_b, aside_b, after_b))
                       for k in np.flatnonzero(after).tolist()],
    }
    summary = {
        "identical": identical,
        # pointer records, compared by their space and offset (same_value)
        "pointers_compared": int((addressed & compared).sum()),
        # records with a partner on the other side, compared or set aside (recoded)
        "n_paired": int(found.sum()),
        # `identical` speaks for compared records; `complete` and `partial` qualify it
        "complete": not (partial["a"] or partial["b"]),
        "partial": partial,
        # different inputs are never identical; `values_identical` keeps the records'
        # own verdict
        "inputs": {"same": same_inputs, "note": inputs_note},
        "values_identical": values_identical,
        "threads_compared": sum(1 for p in per_thread if p["n_compared"] > 0 or p.get("exit_moved")),
        "threads_diverged": sum(1 for p in per_thread if p["first_diff"] is not None or p.get("exit_moved")),
        "n_compared": int(compared.sum()), "n_equal": int((eq & compared).sum()),
        "a_only": a_only_n, "b_only": b_only_n,
        # lanes that EXITed in a __sass__ block on either side, and the records past their EXIT or
        # kept from different firings that were set aside (a matched pair once), neither missing
        # nor compared
        "exited": {"a": len(ex_a), "b": len(ex_b)},
        "after_exit": n_after,
        # paired records set aside at a lane's EXIT (after_exit also counts unpaired ones past it)
        "n_aside": int((found & aside_a & ~recoded).sum()),
        # lanes that EXITed on both sides but on another entry into their block, or in another block
        "exit_moved": len(moved),
        # equal values with a different loop trip, repeat or elided count
        "trip_mismatch": trip_n,
        "threads_trip": sum(1 for p in per_thread if p["trip_mismatch"] > 0),
        # records whose collapsed loop dropped its middle iterations (one per lane and loop): those middles
        # were never compared, so either side's count makes the diff partial
        "dropped_middles": dropped,
        # compared records inside a collapsed loop (the middles were not diffed)
        "elided": {"a": int(ea.astype(bool).sum()) if len(ea) else 0,
                   "b": int(eb.astype(bool).sum()) if len(eb) else 0},
        "subexprs": {"matched": len(a2b), "unmatched_a": len(un_a), "unmatched_b": len(un_b)},
        "first_diff": global_first,
        # the larger capture's values, the verdict's "n of m paired", and the records of sub-expressions with no
        # partner (an edit moved or changed their line), which were never compared
        "n_total": max(len(a_recs), len(b_recs)),
        "unpaired_records": len(a_recs) - len(ai) + len(b_recs) - len(bj),
    }
    summary["verdict"] = trace_verdict(summary)
    return {
        "schema": "lineinfo-split/tdiff@1",
        "a_meta": _meta(a), "b_meta": _meta(b),
        "subexpr_map": subexpr_map,
        "per_thread": per_thread,
        "summary": summary,
        "a_trace": a,
        "b_trace": b,
        "overlay": overlay,
    }


def _diff_context(tdiff, tid, upto_seq, window=8):
    """The first-diff thread's sub-expressions up to the divergence: `=` equal, `!`
    diverges, `?` only in A, `~` changed and not compared; from a_trace and the overlay
    alone (an overlay without `occ` keeps the three-part key)."""
    a, ov = tdiff["a_trace"], tdiff["overlay"]
    sub = {s["id"]: s for s in a["subexprs"]}
    div_occ = {(c["tid"], c["sub"], c["iter"], c["occ"]): c
               for c in ov["diverged"] if "occ" in c}
    div_legacy = {(c["tid"], c["sub"], c["iter"]): c for c in ov["diverged"] if "occ" not in c}
    absent_occ = {(c["tid"], c["sub"], c["iter"], c["occ"])
                  for c in ov["absent"] if "occ" in c}
    absent_legacy = {(c["tid"], c["sub"], c["iter"]) for c in ov["absent"] if "occ" not in c}
    unm = set(ov["unmatched_subs"])
    # the per-key ordinal before the context window, or earlier duplicates shift it
    counts = {}
    recs = []
    for r in sorted((x for x in a["records"]
                     if x["tid"] == tid and x["seq"] <= upto_seq),
                    key=lambda x: x["seq"]):
        key3 = (tid, r["sub_id"], r.get("iter", 0))
        occ = counts.get(key3, 0)
        counts[key3] = occ + 1
        recs.append((r, key3, (*key3, occ)))
    recs = recs[-window:]
    lines = []
    for r, key3, key4 in recs:
        s = sub[r["sub_id"]]
        label = _sub_label(s)
        dt = s.get("dtype", "")
        if r["sub_id"] in unm:
            lines.append(f"   ~ {label:5} {s['text']:30} changed vs B (not compared)")
        elif key4 in div_occ or key3 in div_legacy:
            c = div_occ[key4] if key4 in div_occ else div_legacy[key3]
            av, bv = _fmt_val(r["value"], dt), _fmt_val(c["b"], dt)
            if "b_type" in c:                  # the two values have two types
                av, bv = f"{av} [{r.get('type')}]", f"{bv} [{c['b_type']}]"
            lines.append(f"   ! {label:5} {s['text']:30} A={av}  B={bv}")
        elif key4 in absent_occ or key3 in absent_legacy:
            lines.append(f"   ? {label:5} {s['text']:30} A={_fmt_val(r['value'], dt)}  (no B counterpart)")
        else:
            lines.append(f"   = {label:5} {s['text']:30} {_fmt_val(r['value'], dt)}")
    return lines


def _exited_text(s: dict) -> List[str]:
    """The text diff's lines on lanes that EXITed in a ``__sass__`` block, or none."""
    ex = s.get("exited") or {}
    if not any(ex.values()):
        return []
    out = ["", f"## exited — {ex.get('a', 0)} lane(s) of A and {ex.get('b', 0)} of B EXITed inside a __sass__ "
               f"block; {s.get('after_exit', 0)} record(s) were set aside at an EXIT (past it, not placeable "
               "before or after it, or kept from different firings), neither missing nor compared"]
    if s.get("exit_moved"):
        out.append(f"   {s['exit_moved']} lane(s) EXITed differently in A and B (on another entry, in another block, "
                   "or on one side only while the other models the EXIT): a difference")
    return out


def to_text_diff(tdiff: dict, per_thread_max: Optional[int] = None) -> str:
    """Text projection of a tdiff: the first divergence with context, the edited
    sub-expressions and a per-thread summary (diverging threads first, ``per_thread_max``
    lines). IDENTICAL when they agree; INPUTS DIFFER first when the inputs differ."""
    s, sm = tdiff["summary"], tdiff["subexpr_map"]
    a, b = tdiff["a_meta"], tdiff["b_meta"]
    out = [f"# trace diff: A = {a['kernel']} ({a['arch']})   vs   B = {b['kernel']} ({b['arch']})",
           f"# grid={a['grid']} block={a['block']}  ·  aligned by {sm['method']}"
           f"  ·  subexprs matched {s['subexprs']['matched']}"
           f" (A-only {s['subexprs']['unmatched_a']}, B-only {s['subexprs']['unmatched_b']})",
           ""]
    if sm["unmatched_a"] or sm["unmatched_b"]:
        out.append("## sub-expressions changed (kernel edited) — not value-compared:")
        for e in sm["edited"]:
            if e["b_text"] is not None:
                out.append(f"  - line {e['line']}: `{e['a_text']}`  →  `{e['b_text']}`")
            else:
                out.append(f"  - line {e['line']}: `{e['a_text']}`  (A only)")
        for u in sm["unmatched_b"]:
            if u["id"] not in {e["b_id"] for e in sm["edited"] if e["b_id"] is not None}:
                out.append(f"  - line {u['line']}: `{u['text']}`  (B only)")
        out.append("")
    el = s.get("elided", {"a": 0, "b": 0})
    if el["a"] or el["b"]:
        out.append(f"note: collapsed loops present — {el['a']}/{el['b']} compared records (A/B) "
                   f"lie in run/head/tail entries; elided middles are not diffed.")
        out.append("")
    part = s.get("partial") or {}
    lost = [f"  - {side.upper()}: {why}" for side in ("a", "b")
            for why in part.get(side) or ()]
    if lost:
        out.append("note: partial capture — not every record was compared:")
        out += lost
        out.append("")
    inputs = s.get("inputs") or {}
    am, bm = a.get("input_model"), b.get("input_model")
    if inputs.get("same") is True and am is None and bm is None:
        # the legacy rule is an assumption, so it is said
        out.append(f"note: neither capture records an input fingerprint "
                   f"({inputs.get('note')}).")
        out.append("")
    elif (inputs.get("same") is True and isinstance(am, dict)
          and isinstance(bm, dict) and am.get("sha256") != bm.get("sha256")):
        out.append(f"note: {inputs.get('note')}.")
        out.append("")
    if inputs.get("same") is False:
        out.append(f"## INPUTS DIFFER — {inputs.get('note')}. Values of two "
                   f"different inputs are no verdict on the kernels, so none "
                   f"is given.")
        if s.get("values_identical"):
            out.append(f"   {s['threads_compared']} threads, {s['n_compared']} "
                       f"records compared, all bitwise-equal (NaN==NaN), which "
                       f"says nothing here: capture both sides on one input "
                       f"model to compare them.")
            return "\n".join(out)
        out.append("   The differences below may come from the inputs alone.")
        out.append("")
    if s.get("n_compared") == 0 and s.get("n_paired") and not s.get("exit_moved"):
        out.append(f"## NOTHING COMPARED — {nothing_compared_words(s)}.")
        return "\n".join(out)
    if s.get("n_compared") == 0 and not s.get("exit_moved"):
        n = {k: len((tdiff.get(f"{k}_trace") or {}).get("records") or ()) for k in "ab"}
        out.append(f"## NOTHING PAIRED — none of A's {n['a']} records has a partner among B's "
                   f"{n['b']}: no sub-expression of one trace pairs with the other's, so there "
                   "is no verdict (not a difference, and no identity).")
        return "\n".join(out)
    if s["identical"]:
        if lost:
            out.append(f"## IDENTICAL OVER THE CAPTURED RECORDS ONLY — "
                       f"{s['threads_compared']} threads, {s['n_compared']} records "
                       f"compared, all bitwise-equal (NaN==NaN); a capture is "
                       f"partial, so this is not a verdict on the whole run.")
        else:
            out.append(f"## IDENTICAL — {s['threads_compared']} threads, {s['n_compared']} records "
                       f"compared, all bitwise-equal (NaN==NaN). No divergence.")
        return "\n".join(out + _exited_text(s))
    fd = s["first_diff"]
    if fd is None and (s.get("verdict") or {}).get("reason") == "partly_paired":
        out.append(f"## NOT COMPARED — {s['verdict']['text'].split(': ', 1)[-1]}; no verdict.")
    elif fd is None and (s.get("verdict") or {}).get("reason") in ("trips", "exits"):
        out.append(f"## DIFFERS — {s['verdict']['text'].split(': ', 1)[-1]}.")
    elif fd is None:
        out.append(f"## no VALUE divergence on matched sub-expressions "
                   f"({s['n_equal']}/{s['n_compared']} equal); the differences are structural "
                   f"(changed sub-expressions above, or records present in only one trace: "
                   f"A-only {s['a_only']}, B-only {s['b_only']}).")
    else:
        fsub = {x["id"]: x for x in tdiff["a_trace"]["subexprs"]}.get(fd["sub_id"], {}) \
            if tdiff.get("a_trace") else {}
        fdt = fsub.get("dtype", "")
        out.append(f"## FIRST DIVERGENCE — thread {fd['tid']}, line {fd['line']}: "
                   f"`{fd['text']}` ({_sub_label(fsub) if fsub else (fd['temp'] or fd.get('op') or '?')})"
                   + (f"  iter {fd['iter']}" if fd["iter"] else ""))
        at, bt = fd.get("a_type"), fd.get("b_type")
        if at is not None and bt is not None and at != bt:
            # the bits may agree: the recorded types are what differ
            out.append(f"     A = {_fmt_val(fd['a_value'], fdt)} [{at}]      "
                       f"B = {_fmt_val(fd['b_value'], fdt)} [{bt}]")
        else:
            out.append(f"     A = {_fmt_val(fd['a_value'], fdt)}      B = {_fmt_val(fd['b_value'], fdt)}"
                       + (f"      [{fdt}]" if fdt else ""))
        out.append(f"     {s['threads_diverged']} of {s['threads_compared']} threads diverge; "
                   f"{s['n_equal']}/{s['n_compared']} matched records equal overall.")
        out.append("")
        out.append(f"### context — thread {fd['tid']} dataflow into the divergence "
                   f"(= equal in both, ! diverges, ~ changed):")
        out += _diff_context(tdiff, fd["tid"], fd["seq"])
    if s.get("trip_mismatch"):
        out.append("")
        out.append(f"## trip-count differs — {s['trip_mismatch']} matched record(s) with "
                   f"identical values but a different iteration/repeat count "
                   f"(collapsed-loop metadata; not a value divergence)")
        for p in tdiff["per_thread"]:
            ft = p.get("first_trip")
            if not ft:
                continue
            eld = (f"  (elided middles {ft['a_elided']} vs {ft['b_elided']})"
                   if ft["a_elided"] != ft["b_elided"] else "")
            out.append(f"  thread {p['tid']}: same values but ×{ft['a_count']} vs ×{ft['b_count']}"
                       f" iterations at line {ft['line']} `{ft['text']}`{eld}")
    out += _exited_text(s)
    out.append("")
    out.append("## per-thread")
    rows = tdiff["per_thread"]
    if per_thread_max is not None and len(rows) > per_thread_max:
        # the threads that diverge first, then the rest in their order
        keep = sorted(range(len(rows)), key=lambda i: (
            not (rows[i]["first_diff"] or rows[i]["a_only"] or rows[i]["b_only"]
                 or rows[i].get("trip_mismatch") or rows[i].get("exit_moved")), i))[:per_thread_max]
        cut = len(rows) - per_thread_max
        rows = [rows[i] for i in sorted(keep)]
    else:
        cut = 0
    for p in rows:
        bits = []
        if p["a_only"] or p["b_only"]:
            bits.append(f"+{p['a_only']} A-only, +{p['b_only']} B-only")
        if p.get("trip_mismatch"):
            bits.append(f"{p['trip_mismatch']} trip-count")
        if p.get("exit_moved"):
            m = p["exit_moved"]
            bits.append("EXITed " + " and ".join(f"on entry {m[k]} in {k.upper()}" if m[k] is not None
                                                 else f"never in {k.upper()}" for k in sorted(m, key=lambda k: m[k] is None))
                        + ": a difference")
        elif p.get("exited"):
            e = p["exited"]
            bits.append(f"exited in {e['side'].upper()} at the EXIT on line {e['line']} of block {e['block']}, "
                        f"{p.get('after_exit', 0)} record(s) past it not compared")
        extra = f"  ({'; '.join(bits)})" if bits else ""
        if p["first_diff"]:
            f = p["first_diff"]
            out.append(f"  thread {p['tid']:3}: {p['n_equal']}/{p['n_compared']} equal — first diff "
                       f"line {f['line']} `{f['text']}`  A={_fmt_val(f['a_value'])} B={_fmt_val(f['b_value'])}"
                       + extra)
        else:
            verdict = ("differs" if p.get("exit_moved") else
                       "identical" if p["n_compared"] else "no comparable records")
            out.append(f"  thread {p['tid']:3}: {p['n_equal']}/{p['n_compared']} equal — {verdict}" + extra)
    if cut:
        out.append(f"  … {cut} more thread(s) not shown (the diverging ones come first)")
    return "\n".join(out)
