"""Checks needing no GPU time and no shard build, run while planning: a blocker found here
costs seconds, not a register plan plus a shard build per round trip. Each returns a
``KtimeError`` or None, so a caller can collect every blocker of a pass.
"""
from __future__ import annotations

import contextlib
import contextvars
from collections import Counter
from typing import Callable, List, Optional, Sequence

from .model import PROBE_SOURCE_NEEDS, RING_LOOP_MODES, KtimeError
from rsi_core import mcp as _mcp

__all__ = ["reasons_grouped", "no_measurable", "probe_capability",
           "probe_clause", "probe_note", "probe_known", "is_probe_ruled_out", "probe_keeps_blocks",
           "PROBE_RULED_OUT", "PROBE_KEEPS_BLOCKS", "PROBE_BLOCKS_NEED",
           "PROBE_YES", "PROBE_NO", "PROBE_UNKNOWN",
           "after_plan", "run_after_plan", "probe_words", "probe_state_scope",
           "outputs_counted", "outputs_share", "outputs_cliff"]

_NAMED = 3
# The left-out records kept in ``detail``.
_DETAIL_CAP = 50


def reasons_grouped(left_out: Sequence[dict], named: int = _NAMED) -> str:
    """``"the register budget did not reach it x175; ..."``: left-out reasons by count, most
    common first, at most ``named``."""
    counts = Counter(str(r.get("why") or "no reason recorded") for r in left_out)
    if not counts:
        return "no reason recorded"
    shown = [f"{why} (x{n})" if n > 1 else why
             for why, n in counts.most_common(named)]
    rest = len(counts) - len(shown)
    return "; ".join(shown) + (f"; +{rest} more reason(s)" if rest > 0 else "")


def timed_points(points: Sequence) -> list:
    """The points other than entry and exit: the waits, barriers and marks a detailed capture
    measures, and the only points a loop mode records per firing."""
    return [q for q in points if q.kind not in ("entry", "exit")]


def loop_points(points: Sequence) -> list:
    """The timed points inside a loop: an EXIT inside a loop records nothing per firing."""
    return [q for q in timed_points(points) if q.loop_header is not None]


def no_measurable(points: Sequence, planned_ids: set, left_out: Sequence[dict],
                  capture_mode: str = "detailed", loops: Optional[str] = None,
                  *, ring_here: bool = True,
                  blocked: Optional[dict] = None) -> Optional[KtimeError]:
    """Wait, barrier and mark points were selected but none is planned, so only entry and exit
    would be timed (the build would run and report "no measurable waits captured"). None when
    one is planned, none was selected, or the capture mode takes no wait points.
    ``ring_here``: can the ring plan on this arch; the ring is advised only when neither
    ``loops`` nor the arch says no. ``blocked``: {"why", "fix"}, the constraint that kept the
    register knobs from homing the points."""
    if capture_mode != "detailed":
        return None
    wanted = timed_points(points)
    if not wanted or any(q.pid in planned_ids for q in wanted):
        return None
    dropped = [r for r in left_out if r.get("kind") not in ("entry", "exit")]
    why = reasons_grouped(dropped)
    blocked = dict(blocked or {})
    lead = (blocked["fix"] + "; else, " if blocked.get("fix") else "")
    probe = probe_clause()
    waits = ("to measure waits, free registers at the source (the register "
             "budget is what dropped them)"
             + (", or use loops \"ring\" where the shared-memory ring fits"
                if loops not in RING_LOOP_MODES and ring_here else "")
             + (f"; {probe}" if probe else ""))
    return KtimeError(
        "ktime_no_budget",
        f"nothing but entry and exit would be measured: all {len(wanted)} "
        f"wait, barrier or mark point(s) selected were left out ({why})."
        + (f" {blocked['why']}" if blocked.get("why") else "")
        + " A run would build the shards and time the kernel, then report "
        f"'no measurable waits captured'. Fix: {lead}to time only the entry "
        "and exit, select just those (points.kinds [\"entry\", \"exit\"], or "
        f"capture_mode \"lifetime\"); {waits}. detail.left_out has every "
        "point and its reason",
        detail={"selected": len(wanted), "reasons": dict(Counter(
                    str(r.get("why")) for r in left_out)),
                **({"blocked": blocked} if blocked else {}),
                "left_out": list(left_out)[:_DETAIL_CAP],
                "omitted_records": max(0, len(left_out) - _DETAIL_CAP)})


# Can capture_mode "probe" run on this deployment?

PROBE_YES, PROBE_NO, PROBE_UNKNOWN = "yes", "no", "unknown"


# One request's capability answer: each read can be an MCP round trip.
_PROBE_STATE: contextvars.ContextVar = contextvars.ContextVar(
    "ktime_probe_state", default=None)


@contextlib.contextmanager
def probe_state_scope():
    """Within the block, :func:`probe_capability` asks once."""
    token = _PROBE_STATE.set({})
    try:
        yield
    finally:
        _PROBE_STATE.reset(token)


def probe_capability():
    """:func:`_probe_capability`, read once per :func:`probe_state_scope`."""
    memo = _PROBE_STATE.get()
    if memo is None:
        return _probe_capability()
    if "state" not in memo:
        memo["state"] = _probe_capability()
    return memo["state"]


def _probe_capability():
    """``(state, why)``: can probe capture run on the selected KernelBox, from its cached
    capability list (a status call at most, never a dispatch)? ``yes``: it advertises
    PROBE_CAPABILITY; ``no``: it answered without it (needs a redeploy); ``unknown``: offline,
    unconfigured or silent. Never raises."""
    try:
        from .. import kbox_client, mcp_exec
        cap = mcp_exec.PROBE_CAPABILITY
        if _mcp.offline_reason() is not None:
            return PROBE_UNKNOWN, f"offline here, so unknown whether the KernelBox has {cap}"
        ok, _why = _mcp.configured()
        if not ok:
            return PROBE_UNKNOWN, f"no KernelBox is configured, so {cap} is unknown"
        caps = kbox_client.capabilities() or {}
        if not caps:
            return PROBE_UNKNOWN, (f"the KernelBox did not report its capabilities, so "
                                   f"{cap} is unknown")
        if caps.get(cap) is True:
            return PROBE_YES, f"the KernelBox advertises {cap}"
        # A cached "no" is asked again first (at most once a minute), so an upgraded server is
        # not refused.
        yes, failed = mcp_exec.capability_supported(cap)
        if yes:
            return PROBE_YES, f"the KernelBox advertises {cap}"
        if failed:
            return PROBE_UNKNOWN, f"the KernelBox did not answer, so {cap} is unknown"
        return PROBE_NO, f"the KernelBox lacks {cap} (a redeploy adds it)"
    except Exception as e:  # noqa: BLE001
        return PROBE_UNKNOWN, (f"the KernelBox capability read failed "
                               f"({type(e).__name__}: {str(e)[:60]})")


# What the serve's ktime op knows of probe mode for this request, which every probe advice
# of its refusals follows: None, nothing that changes the words; PROBE_RULED_OUT, probe mode does
# not serve it; or PROBE_KEEPS_BLOCKS, probe mode's own source check passed on a source that keeps
# __sass__ blocks, whose probe build then goes through inline SASS's checks.
PROBE_RULED_OUT, PROBE_KEEPS_BLOCKS = "ruled_out", "keeps_blocks"
_PROBE_KNOWN: contextvars.ContextVar = contextvars.ContextVar("ktime_probe_known", default=None)

# The need the probe clause names where probe mode's source check passed on a source with __sass__
# blocks. Their probe build goes through inline SASS, which refuses one whose timed kernel reaches
# no block (D16), and the build record counts blocks per file, not per kernel, so the serve
# cannot tell. Inline SASS's other checks of the blocks it patches apply as well.
PROBE_BLOCKS_NEED = "needs a __sass__ block the timed kernel reaches"


@contextlib.contextmanager
def probe_known(known: Optional[str]):
    """Within the block, ``known`` is what the caller knows of probe mode for the request.

    PROBE_RULED_OUT: probe mode does not serve it (its source check refuses the source or finds
    none, or the request names a saved state, whose frozen build probe mode does not time). These
    then leave their probe advice out: :func:`probe_clause` and :func:`probe_note` are empty, so
    the Fixes of :func:`no_measurable` and of driver/cfgfacts._fix_words (the counted-exit
    refusals, and loops='immediate' with no uniform store) name no probe capture;
    :func:`probe_words` and refusal_text.probe_pointer drop every SASS-level probe pointer; ktime
    {check: true} names no probe path for a register wall and drops the pointers from its
    blockers' words; the register-wall note a run writes into its capture
    (ktime_lens.note_register_wall) offers none; and the serve's path hint names no probe request.
    The build memo keys it (memo.key_material).

    PROBE_KEEPS_BLOCKS: probe mode's source check passed on a source that keeps __sass__ blocks,
    so the probe build goes through inline SASS's checks. The probe clause then names
    :data:`PROBE_BLOCKS_NEED` (the need behind the reported case, which no record shows before the build) in
    place of model.PROBE_SOURCE_NEEDS, the serve's path hint adds it, and the run's register-wall
    note, which a later read cannot word again, offers no probe. The pointers
    (model.PROBE_POINTER) hold for any source and keep their words, so the memo does not key it.

    None (the default): the probe clause names every need (model.PROBE_SOURCE_NEEDS). The summary
    sentences ktime_coverage writes when a stored capture is read do not read it. Only the serve's
    ktime op sets it (ktime_ops._probe_known), and never for a probe request, whose own blockers
    say why probe cannot run (check.py)."""
    token = _PROBE_KNOWN.set(known)
    try:
        yield
    finally:
        _PROBE_KNOWN.reset(token)


def is_probe_ruled_out() -> bool:
    """Whether probe mode is known not to serve the request (:func:`probe_known`)."""
    return _PROBE_KNOWN.get() == PROBE_RULED_OUT


def probe_keeps_blocks() -> bool:
    """Whether probe mode's source check passed on a source that keeps __sass__ blocks
    (:func:`probe_known`)."""
    return _PROBE_KNOWN.get() == PROBE_KEEPS_BLOCKS


def probe_clause(state=None, gain: str = "needs no free register") -> str:
    """The probe advice for a refusal, true for this deployment; ``gain`` says what the probe
    build does that the refused capture could not. It names what probe mode needs of the source,
    every need where nothing checked it, and where the serve's check passed the one that only
    inline SASS's patch of the probe build can find (:func:`probe_known`). It is empty where
    probe mode is known not to serve the request."""
    if is_probe_ruled_out():
        return ""
    st, why = state if state is not None else probe_capability()
    if st != PROBE_YES:
        return probe_note((st, why))
    need = PROBE_BLOCKS_NEED if probe_keeps_blocks() else f"needs {PROBE_SOURCE_NEEDS}"
    return f"for __mark__ points, capture_mode \"probe\" (a real store per firing) {gain}, and {need}"


def probe_note(state=None) -> str:
    """One sentence: probe capture cannot (or may not) run here, and why; empty when it can, or
    where probe mode is known not to serve the request (:func:`probe_known`)."""
    if is_probe_ruled_out():
        return ""
    st, why = state if state is not None else probe_capability()
    if st == PROBE_YES:
        return ""
    if st == PROBE_NO:
        return f"capture_mode \"probe\" cannot run here: {why}"
    return f"capture_mode \"probe\" may not run here: {why}"


# The caller's checks between the plan and the build.

# A ``(InstrumentationPlan) -> Optional[KtimeError]`` the build runs before any shard.
_AFTER_PLAN: contextvars.ContextVar = contextvars.ContextVar(
    "ktime_after_plan", default=None)


@contextlib.contextmanager
def after_plan(check: Callable):
    """Within the block every build runs ``check(plan)`` right after planning and refuses with
    what it returns: a dispatch refusal then costs the plan, not the shard builds."""
    token = _AFTER_PLAN.set(check)
    try:
        yield
    finally:
        _AFTER_PLAN.reset(token)


def after_plan_installed() -> bool:
    """Whether a caller installed an after-plan check (:func:`after_plan`) for this block."""
    return _AFTER_PLAN.get() is not None


def run_after_plan(plan) -> None:
    """The build's hook: raise what the caller's check returns."""
    check = _AFTER_PLAN.get()
    if check is None:
        return
    err = check(plan)
    if err is not None:
        raise err


# The numeric gate's outputs' bytes in the run's one dispatch, counted before planning.
_OUTPUTS: contextvars.ContextVar = contextvars.ContextVar(
    "ktime_outputs_share", default=None)


@contextlib.contextmanager
def outputs_counted(nbytes: Optional[int], cliff: Optional[int] = None, by_launch=None,
                    whole_by_launch=None):
    """Within the block, outputs_share() is ``nbytes``: the read-back the numeric gate needs
    for the plan's outputs (check.budget_count), a share of the budget the record weighs. An
    over-budget record refusal then names the bytes both need and sizes its range in the room
    the outputs leave (the record's refusal said readback_bytes N, then the outputs
    refused N). ``cliff``: the worker's inline cliff, past which a record rides its volume and
    is weighed alone; None: every record rides inline beside the outputs. ``by_launch``:
    ``[base, step]``, the outputs a dispatch of n instrumented launches reads back, base + n *
    step (``check.preplan_refusal``'s ``outputs_by_launch``), which the ring drain sizes its
    buffers beside; None: not counted. ``whole_by_launch``: the same with every output read
    whole, beside which a clock buffer takes its share of the ceiling (:func:`outputs_whole`).
    With no outputs to read inline (``nbytes`` 0) the share is None as before, and the cliff and
    ``by_launch`` still hold."""
    held = (int(nbytes) if nbytes else None, cliff, by_launch, whole_by_launch)
    token = _OUTPUTS.set(held if any(v is not None for v in held) else None)
    try:
        yield
    finally:
        _OUTPUTS.reset(token)


def clock_spare(budget: int, ceiling: int, whole: Optional[int] = None) -> int:
    """The bytes a dispatch's clock buffers may hold together past the read-back budget:
    where the dispatch may bring back more than the budget (``abi.readback_ceiling_bytes``: behind
    Modal's web front with no budget named, 32 MiB against 8 MiB), what the ceiling holds past
    the outputs, their bytes read whole (``whole``) and never less than one budget, which holds
    them cut; else 0. So the outputs and every clock buffer still fit the ceiling together, and
    the gate reads the outputs as it read them (a larger record never turns a whole read lean)."""
    return max(0, int(ceiling) - max(int(budget), int(whole or 0)))


def clocks_fit(budget: int, ceiling: int, sizes: Sequence[int], whole: Optional[int] = None) -> bool:
    """Do a dispatch's clock buffers of ``sizes`` bytes each fit the run path: every one
    within the read-back budget, as before the ceiling, or all of them together within
    :func:`clock_spare`. Every dispatch an even share of the spare held fits too, so nothing that
    ran before is refused."""
    sizes = [int(b) for b in sizes]
    return all(b <= int(budget) for b in sizes) or sum(sizes) <= clock_spare(budget, ceiling, whole)


def clock_share(budget: int, ceiling: int, per_warp: Sequence[int], whole: Optional[int] = None,
                head: int = 0) -> int:
    """The bytes the largest of a dispatch's clock buffers may hold, where each holds
    ``per_warp`` bytes a warp past ``head`` bytes and all capture the same warps (the size law
    narrows them together): its part of :func:`clock_spare` in proportion to its bytes a warp, so
    the others fit beside it (:func:`clocks_fit`), and a record past the budget keeps every warp
    where it kept the first CTAs, since a hang can be in any warp. A small duration shard leaves
    the measurement shard most of the spare, where an even share halved it (on B200,
    131,070 of 163,840 warps for a 15 MiB record). A share no larger than the budget is the
    budget, as before."""
    per_warp = [int(b) for b in per_warp if b] or [1]
    spare = clock_spare(budget, ceiling, whole) - int(head) * len(per_warp)
    room = int(head) + max(0, spare) * max(per_warp) // sum(per_warp)
    return room if room > int(budget) else int(budget)


def outputs_whole(launches: int) -> Optional[int]:
    """The bytes the gate's outputs take read whole in a dispatch of ``launches`` instrumented
    launches (``outputs_counted``'s ``whole_by_launch``), or None where none were counted."""
    got = _OUTPUTS.get()
    if not got or got[3] is None:
        return None
    base, step = got[3]
    return int(base) + int(launches) * int(step)


def outputs_share(launches: Optional[int] = None) -> Optional[int]:
    """The outputs' share outputs_counted set, or None (none counted, or none read inline).
    ``launches``: the instrumented launches of the dispatch, for the outputs all of them and the
    base read back, as the ring drain needs (fix A): base + n * step from ``by_launch``.
    Without it (a count made before ``by_launch``, or a caller that passes none), at most the
    one-launch share for the base and for each launch, since that share holds the base and one
    launch and the timed launch reads no more than a launch does."""
    got = _OUTPUTS.get()
    if not got:
        return None
    if launches is None:
        return got[0]
    if got[2] is not None:
        base, step = got[2]
        return int(base) + int(launches) * int(step)
    return None if got[0] is None else (int(launches) + 1) * got[0]


def outputs_cliff() -> Optional[int]:
    """The inline cliff outputs_counted set, or None (every record rides inline)."""
    got = _OUTPUTS.get()
    return got[1] if got else None


def probe_words(text: str, state=None) -> str:
    """``text`` with every probe pointer the engine wrote made true for this deployment: kept
    where probe can run, else replaced by :func:`probe_note`, and dropped wherever probe mode is
    known not to serve the request (:func:`probe_known`)."""
    if not text or "probe" not in text:
        return text
    from .model import PROBE_POINTER as _MP
    from .refusal_text import PROBE_POINTER as _RP
    if is_probe_ruled_out():
        # each pointer goes, with the brackets an engine refusal puts around it
        return text.replace(_RP, "").replace(f" ({_MP})", "").replace(_MP, "")
    st = state if state is not None else probe_capability()
    if st[0] == PROBE_YES:
        return text
    note = probe_note(st)
    return text.replace(_RP, "\n" + note).replace(_MP, note)
