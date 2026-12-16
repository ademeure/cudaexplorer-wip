"""ktime sharding: split points across K instrumented variants (docs/KTIME_PLAN.md D6).

Non-anchor points go in program order, cut into K contiguous runs, so neighbouring points
share a shard: a wait inside one shard is exact, but a delta across shards is only as good as
the launch-to-launch residual, and neighbours are the pair a reader compares. Anchors (entry,
exits, top waits) ride every shard so the merge can measure drift. Capacity counts homes
(timestamp registers): a pair point owns two.
"""
from __future__ import annotations

from bisect import bisect_left

from .model import KtimeError, Point

# A SASS block span (D2.3) and a bracket (D2.4) are pairs too.
PAIR_KINDS = ("sb_wait", "mbar_wait", "bar", "sass_block", "bracket")


def weight(p: Point, stamps: bool = True) -> int:
    """Homes a point costs. An exit costs none (the shared exit block stores its stamp); a wait
    with a producer stamp (D4.6) costs one more when ``stamps``, though a stamp riding a
    neighbour's home costs nothing, which the fitter cannot know. The driver's fitter drops
    stamps first (``driver._fit_shards``): a stamp always goes before a wait."""
    if p.kind == "exit":
        return 0
    w = 2 if p.kind in PAIR_KINDS else 1
    if stamps and getattr(p, "producer_row", None) is not None:
        w += 1
    return w


def _min_runs(w: list[int], room: int) -> list[int]:
    """``out[i]``: the fewest contiguous runs holding ``w[i:]`` within ``room``. Greedy from the
    left is optimal for a contiguous split, so one right-to-left walk answers every start.
    A weight-only bound would say three weight-2 points fit two runs of 3; they do not, since
    a pair cannot straddle a cut."""
    n = len(w)
    out = [0] * (n + 1)
    # The greedy run from ``i`` ends at the largest ``end`` within ``room``, and that end never
    # moves right as ``i`` moves left: one sliding window finds every end.
    end, load = n, 0
    for i in range(n - 1, -1, -1):
        load += w[i]  # the window is w[i:end]
        while load > room and end > i:
            end -= 1
            load -= w[end]
        # end == i: this point alone does not fit the room.
        out[i] = 1 + out[end if end > i else i + 1]
    return out


def _cut_runs(ordered: list[Point], k: int, room: int, stamps: bool = True,
              w: list[int] = None):
    """Row-ordered points -> exactly ``k`` contiguous runs within ``room``, or None. For each
    run, among the ends that fit and leave a tail the remaining runs can hold, the biggest row
    gap wins (the widest hole in the program), the end nearest an even split breaking ties."""
    n = len(ordered)
    if w is None:  # the caller's weights of ``ordered``
        w = [weight(p, stamps) for p in ordered]
    suffix = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1] + w[i]
    need = _min_runs(w, room)
    runs: list[list[Point]] = []
    s = 0
    for left in range(k, 1, -1):
        target = suffix[s] / left  # an even split of what is left
        best = None
        load = 0
        # Every later run keeps at least one point, so this run ends by index n - left.
        for e in range(s, n - left + 1):
            load += w[e]
            if load > room:
                break
            if need[e + 1] > left - 1:
                continue  # the tail cannot fit the runs left
            gap = ordered[e + 1].row - ordered[e].row
            key = (-gap, abs(load - target), e)
            if best is None or key < best[0]:
                best = (key, e)
        if best is None:
            return None
        runs.append(ordered[s:best[1] + 1])
        s = best[1] + 1
    if suffix[s] > room:
        return None
    runs.append(ordered[s:])
    return runs


def _marked(p: Point) -> bool:
    """D2.4: a point a mark names (its first stamp is the mark's instant)."""
    return bool(getattr(p, "marks", ()))


def _mark_runs(ordered: list[Point], room: int, stamps: bool = True):
    """D2.4 mark shard: every marked point in one run, so intervals between marks are
    same-launch, filled with the unmarked points nearest them; the rest cut as usual. None
    when the marked points alone overflow the room."""
    group = [p for p in ordered if _marked(p)]
    if sum(weight(p, stamps) for p in group) > room:
        return None
    load = sum(weight(p, stamps) for p in group)
    rows = sorted(p.row for p in group)

    def dist(p):
        i = bisect_left(rows, p.row)
        return min(abs(p.row - rows[j]) for j in (i - 1, i)
                   if 0 <= j < len(rows))
    taken = {id(p) for p in group}
    for p in sorted((q for q in ordered if id(q) not in taken),
                    key=lambda q: (dist(q), q.row, q.pid)):
        w = weight(p, stamps)
        if load + w <= room:
            load += w
            taken.add(id(p))
    first = [p for p in ordered if id(p) in taken]
    rest = [p for p in ordered if id(p) not in taken]
    if not rest:
        return [first]
    w = [weight(p, stamps) for p in rest]
    k = max(1, -(-sum(w) // room), _min_runs(w, room)[0])
    tail = _cut_runs(rest, min(k, len(rest)), room, stamps)
    if tail is None:
        tail = [[p] for p in rest]
    return [first] + tail


def runs_floor(points: list[Point], capacity: int,
               stamps: bool = True, unstamped=frozenset()):
    """The fewest shards :func:`assign_shards` returns: its K (the weight bound raised to
    ``_min_runs``), padded with anchor-only shards when short. None when two or more points are
    marked (the mark shard may return fewer) or the anchors alone do not fit. K never grows
    when a non-anchor point leaves or a producer stamp goes (the driver's fitter relies on it).
    ``unstamped``: ids of points weighed as if their producer stamp were gone."""
    def wt(p):
        return weight(p, stamps and id(p) not in unstamped)
    anchors = [p for p in points if p.anchor]
    rest = [p for p in points if not p.anchor]
    aw = sum(wt(p) for p in anchors)
    if capacity < aw + (1 if rest else 0):
        return None
    if not rest:
        return 1
    if sum(1 for p in rest if _marked(p)) > 1:
        return None
    room = capacity - aw
    ordered = sorted(rest, key=lambda q: (q.row, q.pid))
    w = [wt(p) for p in ordered]
    return max(1, -(-sum(w) // room), _min_runs(w, room)[0])


def weight_floor(points: list[Point], capacity: int, unstamped=frozenset()):
    """A floor under :func:`assign_shards`' count that holds with marked points too: the homes
    over the room. The mark shard holds at most a room, so its other runs still need the rest's
    weight over the room. None when the anchors do not fit or a point alone overflows the room
    (a cut then falls back to a point a shard). Never grows as a producer stamp goes."""
    def wt(p):
        return weight(p, id(p) not in unstamped)
    aw = sum(wt(p) for p in points if p.anchor)
    w = [wt(p) for p in points if not p.anchor]
    room = capacity - aw
    if room < 1 or any(x > room for x in w):
        return None
    return max(1, -(-sum(w) // room))


def assign_shards(points: list[Point], capacity: int,
                  stamps: bool = True,
                  limit: int = None) -> list[list[Point]]:
    """``capacity``: homes one variant holds. Refuses ``ktime_no_budget`` when the anchors alone
    exceed it (such a shard measures nothing comparable). ``stamps=False`` packs without
    producer stamps. D2.4: marked points share one shard when they fit, even at one more launch,
    but never past ``limit`` (then the driver warns the marks span launches)."""
    anchors = [p for p in points if p.anchor]
    rest = [p for p in points if not p.anchor]
    aw = sum(weight(p, stamps) for p in anchors)
    if capacity < aw + (1 if rest else 0):
        raise KtimeError(
            "ktime_no_budget",
            f"anchor points alone need {aw} timestamp homes"
            + (" (+1 for any further point)" if rest else "")
            + f" but the register budget holds {capacity}; drop anchors "
              f"or free registers")
    if not rest:
        return [sorted(anchors, key=lambda q: q.row)]
    room = capacity - aw
    # Program order with a stable tie-break, so one point set always gives the same shards.
    ordered = sorted(rest, key=lambda q: (q.row, q.pid))
    w = [weight(p, stamps) for p in ordered]
    rw = sum(w)
    # The weight bound raised to what a contiguous split needs (they differ when a pair owns two
    # homes of an indivisible room).
    k = max(1, -(-rw // room), _min_runs(w, room)[0])
    runs = _cut_runs(ordered, min(k, len(ordered)), room, stamps, w)
    if runs is None:
        runs = [[p] for p in ordered]  # last resort: one point a shard
    marked = {id(p) for p in ordered if _marked(p)}
    if len(marked) > 1 and not any(
            marked <= {id(p) for p in run} for run in runs):
        alt = _mark_runs(ordered, room, stamps)
        if alt is not None and len(alt) <= max(len(runs), k) + 1 \
                and (limit is None or len(alt) <= limit):
            runs, k = alt, len(alt)
    # More runs than points (one point can want two homes and the room hold one): the extra
    # shards carry anchors alone, an honest cost max_shards must see; the driver drops them
    # before launch.
    while len(runs) < k:
        runs.append([])
    return [sorted(anchors + run, key=lambda q: q.row) for run in runs]
