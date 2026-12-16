"""Bank-port timing of one straight-line region, for the register-bank model (bankmodel.py).

Two overlap rules, both in integer ticks (``UNIT`` per cycle, so a 2.67-cycle gap is exact):

- ``queue_region``: the queue rule. Row j issues at ``max(issue[j-1] + gap[j-1], end[j-k])``
  with ``k`` collectors; each read takes one cycle on its bank's port.
- ``prefetch_region``: the prefetch1 rule. An item's reads take the earliest free cycles of a
  window that opens ``early`` cycles before issue; overflow holds the next item back.

Both also give each blamed row's marginal cost: the run is redone from the state before the
row with its reads capped at one per bank until it rejoins the real run, and the row takes
the issue shift. A walk stops after ``WALK`` rows (counted as unsettled) or at the region's
end (reported through ``edge`` for a head cut)."""
from __future__ import annotations

import array
import ctypes
import struct
from typing import Dict, List, Optional, Sequence

from . import _kscope_native

#: ticks per cycle: every gap (2.67 included) is whole, so the queue is exact
UNIT = 100
#: max rows a counterfactual walks before taking its shift (real listings rejoin in ~30);
#: serve/pipe_ops.py sizes a head cut by it
WALK = 256
#: prefetch1: skip walks of rows that provably cost nothing (tests turn it off)
SHORTCUT = True


def ticks(cy: float) -> int:
    return int(round(cy * UNIT))


def cycles(t: int):
    """Ticks as cycles: an int when whole, else rounded to two places."""
    q, r = divmod(t, UNIT)
    return q if r == 0 else round(t / UNIT, 2)


def _queue_region_py(q: Sequence[int], gaps: Sequence[int], k: int, nb: int,
                     blame: Sequence[int], lim: Optional[int], base: int):
    edge_rows: List[int] = []
    edge_arg = (lim, edge_rows, base) if lim is not None else None
    issues, waits, ends, pfh, t_end = _queue_forward(q, gaps, k, nb, any(blame))
    costs = [0] * len(gaps)
    unsettled = 0
    for j, b in enumerate(blame):
        if b:
            costs[j], stuck = _queue_shift(j, q, gaps, k, nb, issues, ends, pfh, t_end, edge_arg)
            unsettled += stuck
    return waits, costs, t_end, unsettled, edge_rows


def _queue_region_native(q: Sequence[int], gaps: Sequence[int], k: int, nb: int,
                         blame: Sequence[int], lim: Optional[int], base: int):
    lib = _kscope_native.library()
    n = len(gaps)
    q_arr = array.array("q", q)
    g_arr = array.array("q", gaps)
    if len(blame) == n:
        b_bytes = bytes(1 if b else 0 for b in blame)
    elif not blame:
        b_bytes = b"\x00" * n
    else:
        b_bytes = bytes(1 if (j < len(blame) and blame[j]) else 0 for j in range(n))
    q_ptr = (ctypes.c_int64 * len(q_arr)).from_buffer(q_arr) if q_arr else ctypes.POINTER(ctypes.c_int64)()
    g_ptr = (ctypes.c_int64 * len(g_arr)).from_buffer(g_arr) if g_arr else ctypes.POINTER(ctypes.c_int64)()
    b_ptr = (ctypes.c_uint8 * len(b_bytes)).from_buffer_copy(b_bytes) if b_bytes else ctypes.POINTER(ctypes.c_uint8)()
    edge_lim = -1 if lim is None else int(lim)

    h = _kscope_native.Handle(lib.ks_bank_queue_free)
    try:
        lib.ks_bank_queue_region(
            q_ptr, g_ptr, b_ptr, n, k, nb, UNIT, WALK, edge_lim, h.ref,
        )
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_bank_queue_region returned no handle")
        s = lib.ks_bank_queue_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_bank_queue_region failed (status {s.status})")
        waits = list(struct.unpack(f"<{s.waits_len}q", ctypes.string_at(s.waits_ptr, s.waits_len * 8))) if s.waits_len else []
        costs = list(struct.unpack(f"<{s.costs_len}q", ctypes.string_at(s.costs_ptr, s.costs_len * 8))) if s.costs_len else []
        edge_rows = [
            base + j for j in struct.unpack(f"<{s.edge_len}I", ctypes.string_at(s.edge_ptr, s.edge_len * 4))
        ] if s.edge_len else []
        return waits, costs, int(s.t_end), int(s.unsettled), edge_rows
    finally:
        h.free()


def queue_region(q: Sequence[int], gaps: Sequence[int], k: int, nb: int,
                 blame: Sequence[int], edge=None):
    """Run one region through the queue. Row j reads ``q[j*nb + b]`` registers in bank b.
    -> (issue wait, marginal cost, next issue, rows whose walk hit ``WALK``), in ticks.
    ``edge`` (lim, out, base) collects blamed rows below ``lim`` whose walk ran off the end."""
    lim = edge[0] if edge is not None else None
    base = edge[2] if edge is not None else 0
    waits, costs, t_end, unsettled, edge_rows = _kscope_native.run(
        "bank_timing.queue_region",
        lambda: _queue_region_py(q, gaps, k, nb, blame, lim, base),
        lambda: _queue_region_native(q, gaps, k, nb, blame, lim, base),
        lambda a, b: None if a == b else f"queue_region differs: py={a[2:]} vs nat={b[2:]}",
    )
    if edge is not None and edge_rows:
        edge[1].extend(edge_rows)
    return waits, costs, t_end, unsettled


def _queue_forward(q, gaps, k: int, nb: int, want: bool):
    """The real run -> (issues, waits, ends, port-free times before each row, next issue).
    The port-free history (only when a row is blamed) is a walk's start and rejoin target."""
    n = len(gaps)
    u = UNIT
    issues = [0] * n
    waits = [0] * n
    ends = [0] * n
    pfh = [0] * ((n + 1) * nb) if want else None
    pf = [0] * nb
    nxt = 0                          # the earliest next issue
    for j in range(n):
        o = j * nb
        if want:
            pfh[o:o + nb] = pf
        iss = nxt
        if j >= k and ends[j - k] > iss:
            iss = ends[j - k]
        end = iss
        for b in range(nb):
            r = q[o + b]
            if r:
                s = pf[b]
                if s < iss:
                    s = iss
                s += r * u
                pf[b] = s
                if s > end:
                    end = s
        issues[j] = iss
        waits[j] = iss - nxt
        ends[j] = end
        nxt = iss + gaps[j]
    t_end = nxt
    if n >= k and ends[n - k] > t_end:
        t_end = ends[n - k]
    if want:
        pfh[n * nb:] = pf
    return issues, waits, ends, pfh, t_end


def _queue_shift(j: int, q, gaps, k: int, nb: int, issues, ends, pfh, t_end: int, edge):
    """Row j's marginal cost: rerun from the state before it with its reads capped at one per
    bank until the run rejoins the real one. -> (cost, 1 when the walk hit ``WALK``)."""
    n = len(gaps)
    u = UNIT
    o = j * nb
    cpf = pfh[o:o + nb]
    iss = issues[j]                  # a row's reads never move its issue
    cends = ends[max(0, j - k + 1):j]
    m = j
    stuck = 0
    while True:
        end = iss
        for b in range(nb):
            r = q[o + b]
            if r:
                s = cpf[b]
                if s < iss:
                    s = iss
                s += r * u if m > j else u      # row j's own reads capped at one
                cpf[b] = s
                if s > end:
                    end = s
        cends.append(end)
        if len(cends) > k:
            del cends[0]
        ri = issues[m]
        o = (m + 1) * nb
        # rejoined: every port-free time and collector end matches the real run's,
        # relative to issue (anything before issue counts as 0)
        same = True
        for b in range(nb):
            a = cpf[b] - iss
            c = pfh[o + b] - ri
            if (a if a > 0 else 0) != (c if c > 0 else 0):
                same = False
                break
        if same:
            lo = m + 1 - len(cends)
            for x in range(len(cends)):
                a = cends[x] - iss
                c = ends[lo + x] - ri
                if (a if a > 0 else 0) != (c if c > 0 else 0):
                    same = False
                    break
        if same or m - j >= WALK:
            d = ri - iss
            stuck = 0 if same else 1
            break
        m += 1
        iss += gaps[m - 1]
        if len(cends) == k and cends[0] > iss:
            iss = cends[0]
        if m == n:
            if edge is not None and j < edge[0]:
                edge[1].append(edge[2] + j)
            d = t_end - iss
            break
        o = m * nb
    return (d if d > 0 else 0), stuck


def _p1_try(t: int, o: int, r, e, lt, busy, nb: int, u: int, early: int,
            loff: int, cap: bool, noe: bool = False):
    """Port cycles of one item issued at tick ``t``: -> (read starts per bank, carry), or None.

    A bank's reads take the earliest free cycles of ``[t - early, t + 1]`` (early only when
    ``e`` allows: no hit, no repeated register); a late read takes exactly ``t + loff``;
    overflow past ``t + 1`` holds the next item back. Starts are ticks, so a 2.65-cycle gap
    moves later rows off the whole-cycle grid. ``noe`` forbids the early cycle."""
    got = []
    carry = 0
    for b in range(nb):
        bl = busy[b]
        take = []
        late = lt[o + b]
        if late:
            if late > 1:
                return None
            c = t + loff * u
            for s in bl:
                if -u < c - s < u:
                    return None
            take.append(c)
        k = r[o + b]
        if cap:
            # one read per bank in all: a late read is that bank's one read
            k = 0 if late else min(k, 1)
        if k:
            lo = -early if (e[o + b] and not noe) else 0
            hi = lo + k - 1
            if hi < 1:
                hi = 1
            # a late read inside the window takes one of its cycles, so a window it leaves too
            # short stretches by one (a three-slot register beside other reads of its bank,
            # reads.distinct triple_late)
            if late and lo <= loff <= hi and hi - lo < k:
                hi += 1
            if hi - 1 > carry:
                carry = hi - 1
            c = t + lo * u
            end = t + hi * u
            need = k
            while c <= end:
                if c not in take:
                    for s in bl:
                        if -u < c - s < u:
                            break
                    else:
                        take.append(c)
                        need -= 1
                        if not need:
                            break
                c += u
            if need:
                return None
        got.append(take)
    return got, carry


def _p1_issue(tmin: int, o: int, r, e, lt, busy, nb: int, u: int,
              early: int, loff: int, cap: bool, noe: bool = False):
    """-> (issue tick, carry, last read start, any read before issue): the first whole cycle
    from ``tmin`` at which the item's reads fit."""
    lim = tmin - (early + 1) * u
    for bl in busy:
        if bl and bl[0] <= lim:
            bl[:] = [s for s in bl if s > lim]
    for t in range(tmin, tmin + 64 * u, u):
        res = _p1_try(t, o, r, e, lt, busy, nb, u, early, loff, cap, noe)
        if res is not None:
            for b, got in enumerate(res[0]):
                if got:
                    busy[b].extend(got)
                    busy[b].sort()
            starts = [s for got in res[0] for s in got]
            return t, res[1], max(starts, default=None), any(s < t for s in starts)
    raise RuntimeError("bank model: an item found no issue cycle in 64")


def _p1_key(busy, t: int, g: int, carry: int, early: int, u: int):
    """State after an item that later items can see, relative to its issue: two runs with
    equal keys go on identically."""
    lim = t + g + carry * u - (early + 1) * u
    return (carry, tuple([tuple([s - t for s in bl if s > lim])
                          for bl in busy]))


class _P1Run:
    """The real prefetch run of items ``x0 .. x1 - 1``, kept for the walks that rejoin it."""
    __slots__ = ("issue", "waits", "keys", "pre", "carries", "reach", "snaps", "t_end")


def _prefetch_region_py(x0: int, x1: int, r, e, lt, g, irow, blame, nb: int, early: int,
                        late_offset: int, cap_all: bool, pf, want_pf_out: bool,
                        edge_lim: Optional[int]):
    pf = pf or ()
    run = _p1_forward(x0, x1, r, e, lt, g, irow, blame, pf, nb, early, late_offset, cap_all)
    m = x1 - x0
    costs: Dict[int, int] = {}
    pf_rows: Dict[int, int] = {}
    edge_rows: List[int] = []
    unsettled = 0
    for x, snap in run.snaps.items():
        row = irow[x0 + x]
        y = x + 1
        while y < m and irow[x0 + y] == row:
            y += 1
        if row in pf and want_pf_out and any(run.pre[x:y]):
            d = _p1_walk(x, y, x0, x1, snap, r, e, lt, g, run, nb, early, late_offset,
                         cap=False)[0]
            if d < 0:
                pf_rows[row] = -d
        if row not in blame:
            continue
        free, at_end = _p1_costs_nothing(x, y, m, run, early) if SHORTCUT else (False, False)
        d = stuck = 0
        if not free:
            d, stuck, at_end = _p1_walk(x, y, x0, x1, snap, r, e, lt, g, run, nb, early,
                                        late_offset, cap=True)
        if at_end and edge_lim is not None and row < edge_lim:
            edge_rows.append(row)
        unsettled += stuck
        costs[row] = max(d, 0)
    return run.waits, costs, run.t_end, unsettled, pf_rows, edge_rows


def _prefetch_region_native(x0: int, x1: int, r, e, lt, g, irow, blame, nb: int, early: int,
                            late_offset: int, cap_all: bool, pf, want_pf_out: bool,
                            edge_lim: Optional[int]):
    lib = _kscope_native.library()
    m = x1 - x0
    lo_b = x0 * nb
    hi_b = x1 * nb
    r_arr = array.array("q", r[lo_b:hi_b])
    e_bytes = bytes(1 if v else 0 for v in e[lo_b:hi_b])
    lt_arr = array.array("q", lt[lo_b:hi_b])
    g_arr = array.array("q", g[x0:x1])
    row_slice = irow[x0:x1]
    row_arr = array.array("q", row_slice)
    bset = set(blame)
    pset = set(pf or ())
    b_bytes = bytes(1 if row in bset else 0 for row in row_slice)
    p_bytes = bytes(1 if row in pset else 0 for row in row_slice)

    def i64p(arr):
        return (ctypes.c_int64 * len(arr)).from_buffer(arr) if arr else ctypes.POINTER(ctypes.c_int64)()

    def u8p(buf):
        return (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf) if buf else ctypes.POINTER(ctypes.c_uint8)()

    h = _kscope_native.Handle(lib.ks_bank_prefetch_free)
    try:
        lib.ks_bank_prefetch_region(
            i64p(r_arr), u8p(e_bytes), i64p(lt_arr), i64p(g_arr), i64p(row_arr),
            u8p(b_bytes), u8p(p_bytes),
            m, nb, early, late_offset, UNIT, WALK,
            1 if cap_all else 0,
            1 if SHORTCUT else 0,
            1 if want_pf_out else 0,
            -1 if edge_lim is None else int(edge_lim),
            h.ref,
        )
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_bank_prefetch_region returned no handle")
        s = lib.ks_bank_prefetch_summary(h.ptr).contents
        if s.status == 2:
            raise RuntimeError("bank model: an item found no issue cycle in 64")
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_bank_prefetch_region failed (status {s.status})")
        waits = list(struct.unpack(f"<{s.waits_len}q", ctypes.string_at(s.waits_ptr, s.waits_len * 8))) if s.waits_len else []
        costs = dict(struct.iter_unpack("<qq", ctypes.string_at(s.costs_ptr, s.costs_len * 16))) if s.costs_len else {}
        pf_rows = dict(struct.iter_unpack("<qq", ctypes.string_at(s.pf_out_ptr, s.pf_out_len * 16))) if s.pf_out_len else {}
        edge_rows = list(struct.unpack(f"<{s.edge_len}q", ctypes.string_at(s.edge_ptr, s.edge_len * 8))) if s.edge_len else []
        return waits, costs, int(s.t_end), int(s.unsettled), pf_rows, edge_rows
    finally:
        h.free()


def prefetch_region(x0: int, x1: int, r, e, lt, g, irow, blame, nb: int, early: int,
                    late_offset: int, cap_all: bool = False, pf=None, pf_out=None, edge=None):
    """Run items ``x0 .. x1 - 1`` through the prefetch window. -> (issue wait, cost per blamed
    row, next issue, rows whose walk hit ``WALK``), in ticks.

    Item x issues at the first cycle from ``issue[x-1] + gap[x-1] + carry[x-1]`` where its reads
    fit. ``pf`` rows rerun without their early cycle (another warp's) and record the added
    delay in ``pf_out``. ``cap_all`` caps everything (the conflict-free reference)."""
    edge_lim = edge[0] if edge is not None else None
    want_pf_out = pf_out is not None
    waits, costs, t_end, unsettled, pf_rows, edge_rows = _kscope_native.run(
        "bank_timing.prefetch_region",
        lambda: _prefetch_region_py(x0, x1, r, e, lt, g, irow, blame, nb, early, late_offset,
                                    cap_all, pf, want_pf_out, edge_lim),
        lambda: _prefetch_region_native(x0, x1, r, e, lt, g, irow, blame, nb, early, late_offset,
                                        cap_all, pf, want_pf_out, edge_lim),
        lambda a, b: None if a == b else f"prefetch_region differs: py={a[2:]} vs nat={b[2:]}",
    )
    if pf_out is not None and pf_rows:
        pf_out.update(pf_rows)
    if edge is not None and edge_rows:
        edge[1].extend(edge_rows)
    return waits, costs, t_end, unsettled


def _p1_forward(x0: int, x1: int, r, e, lt, g, irow, blame, pf, nb: int, early: int,
                loff: int, cap_all: bool) -> _P1Run:
    """The real run; with blamed or ``pf`` rows it also keeps each row's starting state
    (``snaps``) and every item's rejoin key, carry and last read start."""
    u = UNIT
    eu = (early + 1) * u
    m = x1 - x0
    busy: List[List[int]] = [[] for _ in range(nb)]
    run = _P1Run()
    run.issue = issue = [0] * m
    run.waits = waits = [0] * m
    want = bool(blame) or bool(pf)
    run.keys = keys = [None] * m if want else []
    run.pre = pre = [False] * m if pf else []
    run.carries = carries = [0] * m if want else []
    run.reach = reach = [0] * m if want else []   # the item's last read start
    run.snaps = snaps = {}
    nxt = c_prev = 0                 # the earliest next issue before the carry, and the carry
    for x in range(m):
        base = nxt
        if want:
            row = irow[x0 + x]
            if (row in blame or row in pf) and (x == 0 or irow[x0 + x - 1] != row):
                snaps[x] = ([list(bl) for bl in busy], base, c_prev)
        t, carry, last, early_read = _p1_issue(base + c_prev * u, (x0 + x) * nb, r, e,
                                               lt, busy, nb, u, early, loff, cap_all)
        if pf:
            pre[x] = early_read
        issue[x] = t
        waits[x] = t - base
        nxt, c_prev = t + g[x0 + x], carry
        if want:
            carries[x] = carry
            reach[x] = t if last is None else last
            # _p1_key, inlined: this runs once per item
            lim = nxt + carry * u - eu
            keys[x] = (carry, tuple([tuple([s - t for s in bl if s > lim])
                                     for bl in busy]))
    run.t_end = nxt + c_prev * u
    return run


def _p1_costs_nothing(x: int, y: int, m: int, run: _P1Run, early: int):
    """Exact shortcut -> (the row costs nothing, the proof ran to the region's end).

    A row that waited for nothing and carries nothing frees only cycles no one wanted when
    capped, so every item issues as before. ``top`` is the last read placed since the row; an
    item whose earliest issue is past it by more than the window sees none of them."""
    eu = (early + 1) * UNIT
    issue, waits, carries, reach = run.issue, run.waits, run.carries, run.reach
    top = max(reach[x:y])
    for z in range(x, m):
        if z >= y and issue[z] - waits[z] > top + eu:
            return not waits[z], False
        if waits[z] or (z < y and carries[z]):
            return False, False
        if reach[z] > top:
            top = reach[z]
    return True, True


def _p1_walk(x: int, y: int, x0: int, x1: int, snap, r, e, lt, g, run: _P1Run, nb: int,
             early: int, loff: int, cap: bool):
    """Rerun row items ``x .. y - 1`` from ``snap`` until the state rejoins the real run:
    ``cap`` caps their reads at one per bank (a marginal cost), else they lose the early cycle
    (``pf``). -> (real issue minus rerun issue, 1 when the walk hit ``WALK``, ran off the end)."""
    u = UNIT
    m = x1 - x0
    sb, base, cp = snap
    cb = [list(bl) for bl in sb]
    z = x
    while True:
        t, carry, _l, _p = _p1_issue(base + cp * u, (x0 + z) * nb, r, e, lt, cb, nb, u,
                                     early, loff, cap and z < y, not cap and z < y)
        if z >= y - 1:
            if _p1_key(cb, t, g[x0 + z], carry, early, u) == run.keys[z]:
                return run.issue[z] - t, 0, False
            if z - (y - 1) >= WALK:
                return run.issue[z] - t, (1 if cap else 0), False
        z += 1
        if z == m:
            return run.t_end - (t + g[x0 + z - 1] + carry * u), 0, True
        base, cp = t + g[x0 + z - 1], carry
