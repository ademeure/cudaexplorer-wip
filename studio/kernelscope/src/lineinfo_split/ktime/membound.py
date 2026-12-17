"""The memory bound of ktime's shard builds (docs/KTIME_PLAN.md D12 cost).

A build runs one sassedit batch per shard, up to ``driver.build_jobs`` at once, beside the
resident planning process; on a memory-limited box that sum is what the OOM killer sees (a run
died with exitcode -9 while building 9 shards, and nothing said why). The bound reads the
headroom (the container's, else MemAvailable), estimates one build and caps concurrency to
what fits. It never refuses (one build at a time is the floor); when even one may not fit, a
warning names the estimate, the headroom and the knobs. An explicit ``KTIME_BUILD_JOBS`` is
the user's word and is not capped.

Estimates (sm_100a, Llama-1B megakernel, 8,442 rows): a shard build is a process tree, the
worker plus its regen-rs ``sass`` children, measured at 5.6 GiB PSS with the driver at 3.4 GiB
beside it, later 5.65. So one tree is BASE_BYTES + ROW_BYTES per row (~6.9 GiB here, 1.23x the
measured), and ``jobs_cap`` first keeps DRIVER_GROWTH_BYTES back for the driver.
"""
from __future__ import annotations

import contextvars
import functools
import sys
from typing import Callable, Optional

__all__ = ["BASE_BYTES", "ROW_BYTES", "DRIVER_GROWTH_BYTES", "PEAK_MARGIN",
           "per_process_bytes", "headroom_bytes", "jobs_cap", "jobs_for_peak", "note",
           "announce", "said_once", "measured_note"]

GIB = 1 << 30
# One build process before its rows (the engines and the rowrw fleet).
BASE_BYTES = 11 * GIB // 4
# Per row of the function it edits (one shard tree).
ROW_BYTES = 512 * 1024
# What the driver may still grow by after the cap is taken.
DRIVER_GROWTH_BYTES = 3 * GIB
# A metered first round sizes the rest at this multiple of its largest peak (jobs_for_peak):
# the row model's own margin over the tree it was fitted to (1.23x). The peak is RSS, which
# counts shared pages in every process: 4.2 GiB at 62k rows against 2.3-2.6 GiB PSS.
PEAK_MARGIN = 1.25


def per_process_bytes(rows: int) -> int:
    """The estimate for one build process of a ``rows``-row function."""
    return BASE_BYTES + ROW_BYTES * max(0, int(rows))


def _mem_available() -> Optional[int]:
    try:
        from rsi_core import proc
    except ImportError:  # pragma: no cover
        return None
    return proc.mem_available_bytes()


def headroom_bytes(reserve_bytes: Optional[int] = None) -> Optional[int]:
    """What this process may still take in bytes, or None: the tighter of the container's
    headroom (``rsi_core.proc``) and the host's MemAvailable (processes outside the cgroup can
    leave the host short)."""
    seen = []
    try:
        from rsi_core import proc
    except ImportError:  # pragma: no cover
        proc = None
    for name in ("container_headroom_bytes", "cgroup_memory_headroom"):
        fn: Optional[Callable] = getattr(proc, name, None) if proc else None
        if fn is None:
            continue
        try:
            got = (fn() if reserve_bytes is None
                   or name != "container_headroom_bytes"
                   else fn(reserve_bytes=reserve_bytes))
        except Exception:  # noqa: BLE001
            continue
        if got is not None:
            seen.append(int(got))
            break
    avail = _mem_available()
    if avail is not None:
        seen.append(avail)
    return min(seen) if seen else None


def jobs_cap(rows: int, *, headroom: Optional[int] = None) -> Optional[int]:
    """How many builds fit at once (at least 1), or None when memory is unknown."""
    room = headroom_bytes() if headroom is None else headroom
    if room is None:
        return None
    room -= DRIVER_GROWTH_BYTES
    return max(1, int(room // per_process_bytes(rows)))


def note(rows: int, wanted: int, used: int, *,
         headroom: Optional[int] = None) -> Optional[str]:
    """The warning for a build the bound held back or could not fit; None otherwise."""
    room = headroom_bytes() if headroom is None else headroom
    if room is None:
        return None
    total = room
    room -= DRIVER_GROWTH_BYTES  # as jobs_cap reckons it
    one = per_process_bytes(rows)
    if room < one and used > 1:
        # An explicit KTIME_BUILD_JOBS: the bound was not applied, say so.
        return (f"memory headroom is {total / GIB:.1f} GiB ({max(0, room) / GIB:.1f} GiB for builds after {DRIVER_GROWTH_BYTES // GIB} GiB kept for the driver), below one shard "
                f"build's estimate of {one / GIB:.1f} GiB ({rows} rows), and "
                f"KTIME_BUILD_JOBS runs {used} builds at a time: the run may "
                "be killed. Lower KTIME_BUILD_JOBS, raise the container's "
                "memory, or build fewer shards (max_shards, quick)")
    if room >= one and used > 1 and used * one > room:
        # An explicit KTIME_BUILD_JOBS above what fits: not capped, but said.
        return (f"memory headroom is {total / GIB:.1f} GiB ({max(0, room) / GIB:.1f} GiB for builds after {DRIVER_GROWTH_BYTES // GIB} GiB kept for the driver) and one shard "
                f"build is estimated at {one / GIB:.1f} GiB ({rows} rows), "
                f"but KTIME_BUILD_JOBS runs {used} builds at a time "
                f"(~{used * one / GIB:.1f} GiB): the run may be killed. "
                "Lower KTIME_BUILD_JOBS, raise the container's memory, or "
                "build fewer shards (max_shards, quick)")
    if room < one:
        return (f"memory headroom is {total / GIB:.1f} GiB ({max(0, room) / GIB:.1f} GiB for builds after {DRIVER_GROWTH_BYTES // GIB} GiB kept for the driver), below one shard "
                f"build's estimate of {one / GIB:.1f} GiB ({rows} rows): "
                "building one shard at a time, which may still be killed. "
                "Raise the container's memory, or build fewer shards "
                "(max_shards, quick)")
    if used < wanted:
        return (f"memory headroom is {total / GIB:.1f} GiB ({max(0, room) / GIB:.1f} GiB for builds after {DRIVER_GROWTH_BYTES // GIB} GiB kept for the driver) and one shard build "
                f"is estimated at {one / GIB:.1f} GiB ({rows} rows), so "
                f"{used} of {wanted} builds run at a time. KTIME_BUILD_JOBS "
                "sets the number (it is not capped)")
    return None


# Inside a :func:`said_once` build, whether its note was printed yet.
_SAID: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "ktime_membound_said", default=None)


def said_once(build):
    """Decorate a build so that :func:`announce` prints at most once in it, however often its
    degrade loop and late-guard rebuild start the shard builds again (up to four times)."""
    @functools.wraps(build)
    def run(*args, **kwargs):
        if _SAID.get() is not None:          # a nested build (the dual copy's fallback)
            return build(*args, **kwargs)
        tok = _SAID.set([False])
        try:
            return build(*args, **kwargs)
        finally:
            _SAID.reset(tok)
    return run


def announce(rows: int, wanted: int, used: int) -> Optional[str]:
    """:func:`note`'s warning, also printed to stderr at once, once per :func:`said_once` build.
    The run's warnings reach the user only when the build finishes, so a driver the OOM killer
    takes would otherwise lose the words that name the estimate, the headroom and the knobs
   ."""
    text = note(rows, wanted, used)
    said = _SAID.get()
    if text and not (said and said[0]):
        print(f"[ktime memory] {text}", file=sys.stderr, flush=True)
        if said is not None:
            said[0] = True
    return text


def jobs_for_peak(peak: Optional[int], want: int, *,
                  headroom: Optional[int] = None) -> Optional[int]:
    """How many of ``want`` builds fit at once when one build's process tree peaked at ``peak``
    bytes (at least 1), or None when the peak or the headroom is unknown: the row model is far
    above what a build takes on big functions (33 GiB estimated at 62k rows, 2.3-2.6 GiB PSS
    measured), so a metered round sizes the rest. PEAK_MARGIN covers shards that peak higher."""
    room = headroom_bytes() if headroom is None else headroom
    if not peak or peak <= 0 or room is None:
        return None
    return max(1, min(int(want), int((room - DRIVER_GROWTH_BYTES) // int(peak * PEAK_MARGIN))))


def measured_note(peak: int, wanted: int, used: int, rows: int, *,
                  headroom: Optional[int] = None) -> Optional[str]:
    """The warning for builds a measured peak still held back; None when all fit."""
    if used >= wanted:
        return None
    room = headroom_bytes() if headroom is None else headroom
    total = room or 0
    return (f"memory headroom is {total / GIB:.1f} GiB "
            f"({max(0, total - DRIVER_GROWTH_BYTES) / GIB:.1f} GiB for builds after "
            f"{DRIVER_GROWTH_BYTES // GIB} GiB kept for the driver) and the first round's "
            f"builds peaked at {peak / GIB:.1f} GiB ({rows} rows; sized with a {PEAK_MARGIN:g}x "
            f"margin), so {used} of {wanted} builds ran at a time after it. KTIME_BUILD_JOBS "
            "sets the number (it is not capped)")
