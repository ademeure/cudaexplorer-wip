"""A stored ktime run's waits split by a warp fact: ``ktime_report {group_by}``.

Canned queries over the run's ``kernelscope/ktime_db@1`` database (ktime_db.py). For every
``group_by`` but ``mark`` the figure is each kept firing's wait of a point (``stamps.wait`` where
``home = 1``, the firing the report and the warp table read), grouped by the warp's
``warp_in_cta``, its SM, its die side or its CTA's rank in its cluster, for the ``top`` points by
total wait. For ``mark`` it is each mark firing's step to the same warp's next mark firing
(``mark_steps``, exact steps within one launch only), grouped by the next mark, for the ``top``
marks by total step.

Each group gives n, mean, p50 (the median), p90 and p99, ranked as ``pctl`` ranks and as
ktime/report_stats.py's wait_stats does, in cycles and, at the run's measured SM clock, in µs.
"""
from __future__ import annotations

from typing import List, Optional

from . import ktime_db
from .ktime import report_stats
from .ktime_sides import sm_sides
from .ktime_sqlguard import deadline

GROUP_BY = ("warp_in_cta", "sm", "die", "cluster_rank", "mark")
FIGURES = ("n", "mean", "p50", "p90", "p99")
# the time limit of the report's own reads, which are not an agent's SQL
QUERY_TIMEOUT_S = 30.0

# the sum, not avg(): the mean is rounded from the exact sum as wait_stats rounds it
_STATS = "count({x}), sum({x}), median({x}), pctl({x}, 90), pctl({x}, 99)"


def _dims(value) -> Optional[List[int]]:
    """``value`` as [x, y, z] when it is 1 to 3 positive ints, else None."""
    if isinstance(value, list) and 1 <= len(value) <= 3 and all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 1 for d in value):
        return list(value) + [1] * (3 - len(value))
    return None


def cluster_dims(doc: dict) -> Optional[List[int]]:
    """The run's cluster dims: the launch's (a plan's cluster), else the dims the serve wrote
    into the cubin (``cluster_injected``); None when neither is recorded."""
    launch = doc.get("launch") if isinstance(doc.get("launch"), dict) else {}
    return _dims(launch.get("cluster")) or _dims(doc.get("cluster_injected"))


def launch_grid(doc: dict) -> Optional[List[int]]:
    """The launch grid as [x, y, z], or None when the run records none."""
    launch = doc.get("launch") if isinstance(doc.get("launch"), dict) else {}
    return _dims(launch.get("grid"))


def die_sql(raw: bytes) -> str:
    """The die side of ``w.sm`` by the chip's measured sm_side map; NULL for an SM it lacks."""
    sides = sm_sides(raw)
    one = ",".join(str(sm) for sm, side in sides.items() if side == 1) or "NULL"
    zero = ",".join(str(sm) for sm, side in sides.items() if side == 0) or "NULL"
    return f"CASE WHEN w.sm IN ({one}) THEN 1 WHEN w.sm IN ({zero}) THEN 0 END"


def cluster_rank_sql(grid: List[int], cluster: List[int]) -> str:
    """The CTA's rank in its cluster (%cluster_ctarank) from its linear id ``w.cta``: the CTA's
    x, y and z in the grid, each modulo the cluster's, x fastest. NULL for a CTA id that is not
    one integer."""
    gx, gy, _gz = grid
    cx, cy, cz = cluster
    x, y, z = f"(w.cta % {gx})", f"((w.cta / {gx}) % {gy})", f"(w.cta / {gx * gy})"
    return (f"CASE WHEN typeof(w.cta) = 'integer' THEN ({x} % {cx}) + ({y} % {cy}) * {cx} "
            f"+ ({z} % {cz}) * {cx * cy} END")


def _num(x):
    if isinstance(x, float):
        return int(x) if x.is_integer() else round(x, 1)
    return x


def _row(value, stats, ghz) -> list:
    """One group: its value, n, mean, p50, p90 and p99, then the last four in µs with a clock."""
    n, total, p50, p90, p99 = stats
    mean = report_stats.mean_of(total, n) if n else None
    cycles = [mean, _num(p50), p90, p99]
    out = [value, n, *cycles]
    if ghz:
        out += [None if c is None else round(c / ghz / 1000.0, 3) for c in cycles]
    return out


def _point_groups(con, expr: str, top: int, ghz) -> list:
    tops = con.execute("SELECT point, sum(wait) AS total FROM stamps WHERE home = 1 "
                       "AND wait IS NOT NULL GROUP BY point ORDER BY total DESC, point "
                       "LIMIT ?", (top,)).fetchall()
    if not tops:
        return []
    ids = [pid for pid, _total in tops]
    holes = ",".join("?" * len(ids))
    about = {pid: (kind, row, text) for pid, kind, row, text in con.execute(
        f"SELECT id, kind, row, text FROM points WHERE id IN ({holes})", ids)}
    rows: dict = {pid: [] for pid in ids}
    # grouped by position: a name such as "grp" would bind to the warps table's own column of
    # that name before the alias, and put every firing in one group
    for pid, value, *stats in con.execute(
            f"SELECT s.point, {expr}, {_STATS.format(x='s.wait')} FROM stamps s "
            f"JOIN warps w ON w.warp = s.warp WHERE s.home = 1 AND s.wait IS NOT NULL "
            f"AND s.point IN ({holes}) GROUP BY 1, 2 ORDER BY 1, 2", ids):
        rows[pid].append(_row(value, stats, ghz))
    out = []
    for pid, total in tops:
        kind, row, text = about.get(pid, (None, None, None))
        out.append({"point": pid, "kind": kind, "row": row, "text": text,
                    "total_cycles": total, "rows": rows[pid]})
    return out


def _mark_groups(con, top: int, ghz) -> tuple:
    """``(marks, steps across launches)``: each of the top marks with a row per next mark."""
    across = con.execute("SELECT count(*) FROM mark_steps WHERE same_launch = 0").fetchone()[0]
    tops = con.execute("SELECT from_mark, sum(cycles) AS total FROM mark_steps "
                       "WHERE same_launch = 1 GROUP BY from_mark ORDER BY total DESC, from_mark "
                       "LIMIT ?", (top,)).fetchall()
    if not tops:
        return [], across
    names = [name for name, _total in tops]
    holes = ",".join("?" * len(names))
    rows: dict = {name: [] for name in names}
    for name, value, *stats in con.execute(
            f"SELECT from_mark, to_mark, {_STATS.format(x='cycles')} FROM mark_steps "
            f"WHERE same_launch = 1 AND from_mark IN ({holes}) GROUP BY from_mark, to_mark "
            f"ORDER BY from_mark, to_mark", names):
        rows[name].append(_row(value, stats, ghz))
    return [{"mark": name, "total_cycles": total, "rows": rows[name]}
            for name, total in tops], across


def group_waits(db: str, by: str, top: int, ghz, expr: Optional[str] = None) -> dict:
    """The groups of ``by`` over the run's database ``db``. ``expr`` is the SQL of a warp's group
    value (``w`` is its ``warps`` row), which ``mark`` does not use; ``ghz`` is the run's SM clock,
    or None for cycles only. Raises ValueError or sqlite3.Error as ktime_db's readers do."""
    columns = ["value", *FIGURES] + (["mean_us", "p50_us", "p90_us", "p99_us"] if ghz else [])
    out = {"by": by, "columns": columns, "clock_ghz": ghz}
    con = ktime_db.connect(db)
    try:
        with deadline(con, QUERY_TIMEOUT_S):
            if by == "mark":
                out["marks"], across = _mark_groups(con, top, ghz)
                if across:
                    out["across_launches"] = across
            else:
                out["points"] = _point_groups(con, expr, top, ghz)
    finally:
        con.close()
    return out


def render_groups(groups: dict) -> List[str]:
    """The report's text section of ``groups``: each point or mark, then one line per group."""
    by, ghz = groups["by"], groups.get("clock_ghz")
    unit = (f"in cycles, then in us at {ghz:.3f} GHz" if ghz else "in cycles")
    if by == "mark":
        L = [f"## mark steps by the next mark (each mark firing to the same warp's next mark "
             f"firing; columns {', '.join(groups['columns'])}; {unit})"]
        for m in groups.get("marks") or []:
            L.append(f"mark {m['mark']}: {m['total_cycles']:,} cy in all")
            L += ["  " + "\t".join("-" if v is None else str(v) for v in r) for r in m["rows"]]
        if groups.get("across_launches"):
            L.append(f"{groups['across_launches']} step(s) between two launches' marks are left "
                     "out, because they are aligned rather than measured in one launch")
        return L
    L = [f"## waits by {by} (each kept firing's wait of the points with the most wait; columns "
         f"{', '.join(groups['columns'])}; {unit})"]
    for p in groups.get("points") or []:
        L.append(f"point {p['point']} {p['kind']} row {p['row']} {p['text']}: "
                 f"{p['total_cycles']:,} cy in all")
        L += ["  " + "\t".join("-" if v is None else str(v) for v in r) for r in p["rows"]]
    return L
