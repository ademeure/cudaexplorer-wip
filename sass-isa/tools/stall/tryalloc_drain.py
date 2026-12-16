"""The TRY_ALLOC drain as a floor checked on every control-flow path.

USETMAXREG.TRY_ALLOC resizes the warp's register file, and a write still in flight when it
issues can land in the resized file, which corrupts it silently. So every write the scoreboard
does not track, one with no write barrier or with a barrier that is a value no-op on the arch,
must issue at least TRYALLOC_L[root] cycles before a TRY_ALLOC it reaches, on every path:
with the NOP in between or not, across a branch, into a branch target. kernel_predict charges
the law for the one ``[X][NOP][TRY_ALLOC]`` shape along straight rows. The solve,
Scheduler.verify and fill_partial check it here on the stall walks' control flow, in issue
cycles (analyze_deps.effective_issue_gap, as the guard law counts them), pad the rows of each
short window (raise-only) and report what no pad reaches. A transfer whose landing is not
proven (a jump table's landings are given to the scheduler, cfg.jump_table_landings) may land
on the TRY_ALLOC itself, so the window through it ends at the transfer.

A writer the table does not list takes TRYALLOC_L_MAX (26), the slowest listed class. That
bound is ptxas's practice (no unlisted writer closer than 26 in 1,223 windows),
not a measurement. A refusal could not do better: one that stops at 26 cycles accepts exactly
what the floor accepts, and one that reaches further refuses ptxas's own setmaxnreg retry
loop, whose PLOP3 issues 27 cycles before the TRY_ALLOC. A value-no-op writer takes the later
of 26 and the cycle its result lands by in the timing law (sm_120a's IMMA: 26, measured), and
a fixed-family fp64 D-op, which lands by 8 where the law has measured it, takes 26. Any other
value-no-op writer has no known landing, so a kernel where one reaches a TRY_ALLOC on any path
refuses (TryAllocDrainUnknown).
"""
import heapq

from stall_laws import TRYALLOC_L, TRYALLOC_L_MAX
from stall_paths import running_preds
from stall_rows import _never_runs

#: the record kind, api.Hazard kind and fill_partial infeasibility rule
ALLOC_DRAIN = "alloc-drain"


class TryAllocDrainUnknown(RuntimeError):
    """A write whose drain before a TRY_ALLOC nobody measured reaches one."""

    def __init__(self, arch, sites):
        self.arch = arch
        self.sites = list(sites)        # [(writer row, TRY_ALLOC row, writer root)]
        super().__init__(
            "the register-file drain before USETMAXREG.TRY_ALLOC is unknown on %s for %s: "
            "its write barrier orders nothing and the timing law gives no cycle its result "
            "lands by (rows %s); refusing rather than guessing"
            % (arch, ", ".join(sorted({r for _w, _a, r in self.sites})),
               ", ".join("%d -> %d" % (w, a) for w, a, _r in self.sites[:8])))


class DrainRecord(tuple):
    """``(kind, TRY_ALLOC addr, writer sig, TRY_ALLOC sig, reg, spacing, floor, writer row)``
    with ``path``, its shortest short path's rows (writer .. TRY_ALLOC)."""

    def __new__(cls, rec, path):
        self = super().__new__(cls, rec)
        self.path = tuple(path)
        return self


def is_try_alloc(text):
    """A USETMAXREG with the TRY_ALLOC modifier, by the parsed opcode (a row that never
    runs is none)."""
    if not text or "USETMAXREG" not in text or _never_runs(text):
        return False
    import sass_rw
    _guard, _opc, root, mods, _ops = sass_rw.parse_inst(text)
    return root == "USETMAXREG" and "TRY_ALLOC" in mods


#: the timing law's result-landing fields (a warp MMA lands by row-half)
_LANDING = ("raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1")


def landing(arch, form):
    """The latest cycle after issue by which the timing law says ``form``'s result lands
    (each field's value or NVIDIA's contract spacing), or None when it says none."""
    import stall_laws
    try:
        r = stall_laws._timing_resolve().resolve(arch, form)
    except Exception:       # a form or arch the law does not resolve: no landing
        return None
    got = [v for k in _LANDING for v in ((r.get(k) or {}).get("value"),
                                        (r.get(k) or {}).get("contract"))
           if isinstance(v, int) and not isinstance(v, bool)]
    return max(got) if got else None


def _writer_floors(arch, texts, metas, wrtdb, fsig):
    """``(floors, unknown)``: the drain floor of every row whose write the scoreboard does
    not track, and the rows whose drain is unknown."""
    from sass_sched.barrier_rules import fp64_stall_only, sb_value_noop
    floors, unknown = {}, []
    for w, (t, m) in enumerate(zip(texts, metas)):
        root = m[3]
        if not m[1] or root == "USETMAXREG" or _never_runs(t):
            continue
        noop = sb_value_noop(arch, root)
        if wrtdb[w] != 7 and not noop:
            continue
        fl = TRYALLOC_L.get(root)
        if fl is None and noop:
            lands = landing(arch, fsig[w])
            if lands is None and not fp64_stall_only(arch, root):
                unknown.append(w)
                continue
            fl = max(TRYALLOC_L_MAX, lands or 0)
        floors[w] = TRYALLOC_L_MAX if fl is None else fl
    return floors, unknown


def alloc_drain_records(arch, texts, metas, stalls, ylds, wrtdb, addrs=None, fsig=None,
                        rows=None):
    """The writes that issue closer to a TRY_ALLOC they reach than their drain floor: one
    DrainRecord per (writer, TRY_ALLOC) at its shortest short path, in issue cycles from the
    writer's issue to the TRY_ALLOC's.  ``rows``: only windows whose path or TRY_ALLOC holds
    one of them (fill_partial's free rows when it has no reference: a window of pinned rows
    alone is then the caller's own words).  Raises TryAllocDrainUnknown where
    a writer with no known drain reaches a TRY_ALLOC on any path."""
    from analyze_deps import effective_issue_gap
    allocs = [a for a, t in enumerate(texts) if is_try_alloc(t)]
    if not allocs:
        return []
    n = len(texts)
    addrs = addrs if addrs is not None else [16 * i for i in range(n)]
    if fsig is None:
        from mine_floors_strict import full_sig
        fsig = [full_sig(t) for t in texts]
    floors, unknown = _writer_floors(arch, texts, metas, wrtdb, fsig)
    if not floors and not unknown:
        return []
    # an unresolved transfer may land on the TRY_ALLOC itself, the closest any landing can be
    preds, _calls = running_preds(metas, texts, addrs, landings=allocs)
    if unknown:
        _refuse_unknown(arch, allocs, preds, frozenset(unknown), metas)
    if not floors:
        return []
    horizon = max(floors.values())
    out = []
    for a in allocs:
        # a window counts when a free row times it or the TRY_ALLOC is itself free (new)
        f0 = rows is None or a in rows
        best, par, heap = {(a, f0): 0}, {}, [(0, a, f0)]
        found = {}
        while heap:
            d, v, f = heapq.heappop(heap)
            if best.get((v, f)) != d:
                continue
            fl = floors.get(v)
            if v != a and fl is not None and d < fl and f and (
                    v not in found or d < found[v][0]):
                found[v] = (d, fl, (v, f))
            for q in preds[v]:
                nd = d + effective_issue_gap(stalls[q], ylds[q])
                nf = f or q in rows
                if nd < horizon and nd < best.get((q, nf), horizon):
                    best[(q, nf)] = nd
                    par[(q, nf)] = (v, f)
                    heapq.heappush(heap, (nd, q, nf))
        for w in sorted(found):
            d, fl, st = found[w]
            path = [w]
            while st in par:
                st = par[st]
                path.append(st[0])
            reg = min(str(r) for r in metas[w][1])
            out.append(DrainRecord((ALLOC_DRAIN, addrs[a], fsig[w], fsig[a], reg, d, fl, w),
                                   path))
    return out


def _refuse_unknown(arch, allocs, preds, unknown, metas):
    """Raise TryAllocDrainUnknown when a row of ``unknown`` reaches a TRY_ALLOC on any path."""
    sites = []
    for a in allocs:
        seen, todo = {a}, list(preds[a])
        while todo:
            q = todo.pop()
            if q in seen:
                continue
            seen.add(q)
            if q in unknown:
                sites.append((q, a, metas[q][3]))
            todo.extend(preds[q])
    if sites:
        raise TryAllocDrainUnknown(arch, sorted(sites))

