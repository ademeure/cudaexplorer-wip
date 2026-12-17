"""What a request that leaves the choice open stamps, and in which capture mode: the default on a
kernel with mbarrier waits, and the mode pick.

A request that names no capture mode and selects no points stamps a kernel's mbarrier waits alone,
where it has any, in Detailed's early + recent ring: on a warp-specialized megakernel that stamps
its waits for 0.3 % of its time, where every point in Direct costs 46 %. Its waits all spin, so the
ring can take none of them (D9) and each keeps its last firing, which the words then say
(planned_note). A request
that names every kind of point and no mode runs as Direct where Detailed would time fewer than half
of them: Detailed keeps each stamp in a register until the warp exits, so a build times as many
points as the kernel leaves registers for, and a kernel that uses nearly every register leaves room
for few (167 of the 562 points of one, in eight builds). Direct stores each stamp as it is taken, so
one build can time every point that has a register free around it. Each count comes from one decode
and its analysis, and the mode pick's from one register plan each, with none of a plan's search,
shards or build.
"""
from __future__ import annotations

from typing import Optional

from ... import abi as _abi_mod
from .. import direct as direct_mod
from .. import epilogue as epi_mod
from .. import pristine_cache
from .. import regcount as regcount_mod
from .. import reghome as reghome_mod
from .. import shard as shard_mod
from ..model import LOOP_LAST
from . import planner, trial
from .request import PlanRequest, resolve_request

#: The page's short sentence, six words at most, for a capture that ran as Direct because it times more points:
#: Detailed keeps each stamp in a register, so a kernel with few free registers is why Direct was picked, and the
#: line says so (the counts go in the detail).
MORE_WAITS_WORDS = "Direct: too few registers for Detailed."
#: The page's short sentence for a capture of the mbarrier waits that the request did not name.
MBARRIER_WORDS = "Mbarrier waits only, early + recent."
#: The same where the plan could ring none of the waits, so each keeps its last firing (planned_note).
MBARRIER_LAST_WORDS = "Mbarrier waits only, last firing."
#: What the default stamps on a kernel with mbarrier waits: the request keys it runs with.
MBARRIER_REQUEST = {"capture_mode": "detailed", "loops": "ring", "kinds": ["mbar_wait"]}


def _analysed(cubin: bytes, function: str, *, arch: str, grid, block, capture_mode: str,
              max_shards: int = 8, readback_bytes: Optional[int] = None,
              homes: str = reghome_mod.HOMES_AUTO,
              register_mode: str = regcount_mod.REGISTER_MODE_DEFAULT, **asked):
    """``(ctx, req)``: the request's decode and analysis in ``capture_mode`` with the last
    iteration, which every count here starts from."""
    request = PlanRequest(
        settle_ns=0, wait_shape="auto", loops=LOOP_LAST, max_shards=max_shards,
        max_registers=asked.get("max_registers"), register_mode=register_mode,
        points=asked.get("points"), quick=False, warps=asked.get("warps"),
        exit_yield=epi_mod.EXIT_YIELD_DEFAULT, homes=homes, shmem=asked.get("shmem", 0),
        ring_bytes=None, ur_capture=asked.get("ur_capture", "auto"),
        cooperative=asked.get("cooperative", False), num_sms=asked.get("num_sms"),
        latency=asked.get("latency"), timebase=asked.get("timebase", "on"),
        store_cache="normal", store_width="auto", capture_mode=capture_mode, not_timed=None,
        log_overflow="ring", dual=None)
    with _abi_mod.readback_budget(readback_bytes):
        req = resolve_request(request, arch=arch, grid=grid, block=block)
        pp = planner._decode(cubin, function, arch, None, req)
        ctx, _warnings, _census = planner._analyse(cubin, function, arch, grid, block, req, pp)
    return ctx, req


def points_timed(cubin: bytes, function: str, *, capture_mode: str, **planning) -> tuple:
    """``(points, timed)``: the points the request reaches, and about how many of them a capture in
    ``capture_mode`` times at the largest register declaration the request allows. A Direct capture
    is one build, so its register plan says which. Detailed needs ``shard.runs_floor`` builds for
    them all, each with the anchors every build repeats, and makes at most ``max_shards``."""
    with pristine_cache.plan_scope():
        ctx, req = _analysed(cubin, function, capture_mode=capture_mode, **planning)
        with _abi_mod.readback_budget(planning.get("readback_bytes")):
            ceiling = planner._Search(ctx, [], selection={}).ceiling
            points, plan = trial.capacity_plan(ctx, ceiling)
    if req.direct:
        return len(points), len(points) - len(plan.leftover)
    # producer stamps are the first thing a full plan drops, so none is counted
    builds = shard_mod.runs_floor(points, plan.slots, stamps=False) if plan.leftover else 1
    if builds is None:                  # two marked points, or anchors that do not fit: no floor
        return len(points), len(points)
    return len(points), min(len(points), len(points) * req.max_shards // builds)


def mbarrier_waits(cubin: bytes, function: str, **planning) -> int:
    """How many of the points the request reaches are mbarrier waits (one decode and its analysis)."""
    with pristine_cache.plan_scope():
        ctx, _req = _analysed(cubin, function, capture_mode="detailed", **planning)
    return sum(1 for q in ctx.pristine_points if q.kind == "mbar_wait")


def mbarrier_instead(cubin: bytes, function: str, **planning) -> Optional[dict]:
    """``capture_fallback`` of a request that leaves both the mode and the points open, on a kernel
    with mbarrier waits: its capture stamps those alone, in Detailed's early + recent ring
    (``MBARRIER_REQUEST``). None where the kernel has none: the request runs as it is."""
    n = mbarrier_waits(cubin, function, **planning)
    if not n:
        return None
    return {"asked": {}, "picked": "mbarrier", "words": MBARRIER_WORDS, "waits": n,
            "detail": _mbarrier_detail(n, ring=True)}


def _mbarrier_detail(n: int, ring: bool) -> str:
    """The hover text of the mbarrier pick on a kernel with ``n`` mbarrier waits: what the ring
    keeps of each, or where the plan rings none (``ring`` False), the last firing it keeps."""
    kept = ("keeps each wait's early firings and its most recent ones in a shared-memory ring, "
            "which costs the kernel little. Where a wait fires more often than the ring holds, the "
            "capture says how many firings between were overwritten. " if ring else
            "keeps the last firing of each wait it stamps, on each warp: the plan could put none "
            "of them in the shared-memory ring (its notes say why), so earlier firings are not "
            "kept. ")
    return (f"This kernel waits on mbarriers at {n} {'place' if n == 1 else 'places'}. With no "
            f"points chosen, the Warp timeline stamps only those waits, beside each warp's entry "
            f"and exit, and {kept}Stamps: \"loop passes\" adds the branches that count each "
            f"loop's passes, and \"every point\" times every wait.")


def planned_note(note: Optional[dict], summary: Optional[dict]) -> Optional[dict]:
    """``note`` (a reply's or capture's ``capture_fallback``) as the plan whose ``summary`` it
    goes with keeps it: where the serve picked the mbarrier waits for Detailed's ring and the plan
    rings none of them (on a megakernel whose every wait spins, each wait's two stamps sit in
    different blocks, D9), the words say each wait keeps its last firing instead of promising the
    ring's early and recent ones. None is ringed where the loops ran as 'last', or where the ring
    holds only other points (a mark's). Any other note, a summary without its loops, or a plan
    with no point in a loop, whose waits each fire once, is kept as it is."""
    if not note or note.get("picked") != "mbarrier" or not isinstance(note.get("waits"), int):
        return note
    capture = (summary or {}).get("capture") or {}
    loops = (capture.get("selection") or {}).get("loops") or {}
    if loops.get("requested") != "ring" or ((summary or {}).get("loops") or {}).get("in_loops") == 0:
        return note
    waits = {d.get("pid") for d in capture.get("dispositions") or ()
             if isinstance(d, dict) and d.get("kind") == "mbar_wait"}
    ringed = waits & set(loops.get("ring_points") or ())
    if loops.get("effective") != LOOP_LAST and (not waits or ringed):
        return note
    return dict(note, words=MBARRIER_LAST_WORDS, detail=_mbarrier_detail(note["waits"], ring=False))


def direct_instead(cubin: bytes, function: str, **planning) -> Optional[dict]:
    """``capture_fallback`` of a request for every point that names no capture mode and whose
    Detailed capture would time fewer than half of them while Direct times more, or None: Detailed
    runs, as it does for nearly every kernel, and as it must on a GPU that Direct does not build for."""
    if planning.get("arch") not in direct_mod.DIRECT_ARCHES:
        return None
    points, detailed = points_timed(cubin, function, capture_mode="detailed", **planning)
    if 2 * detailed >= points:
        return None
    _points, direct = points_timed(cubin, function, capture_mode="direct",
                                   **{**planning, "max_shards": 1})
    if direct <= detailed:
        return None
    return {"asked": {"capture_mode": "detailed"}, "picked": "direct", "words": MORE_WAITS_WORDS,
            "detail": f"Direct can time {direct} of this kernel's {points} points in one build. "
                      f"Detailed keeps each stamp in a register until the warp exits, and this "
                      f"kernel leaves room for about {detailed} in {planning.get('max_shards', 8)} "
                      f"builds. Direct measures the exposed wait unless the request names another "
                      f"latency. To use Detailed on this kernel, choose it."}
