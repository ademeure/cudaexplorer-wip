"""The Timing tab's phased-timing choice on a timed request (docs/design/PHASED_TIMING.md section
10.1): one function every serve path calls to turn the bench a request resolves to into the
run_cubin@1 ``benchmark`` block, so sassrun, an edit's run, an early run, project_run,
ref_compare and bench_pair resolve ``phased_timing`` alike.

``plan_eval.resolve_phased_timing`` holds the rules. This module adds what only the serve knows:
whether the selected KernelBox server runs phased timing (``mcp_exec.phased_timing_capable``, the
answer ``mcp_exec._check_phased`` judges the dispatch by, so the two never disagree; a dry run
only peeks at the cached capabilities), and the bounds that server advertised
(``mcp_exec.served_phased_spec``, from the cache, never fetched)."""
from __future__ import annotations

from typing import Optional, Tuple

from ..plan_eval import PHASED_TIMING_KEY, check_phased_timing, wire_phased_timing

__all__ = ["PHASED_TIMING_KEY", "choice_refusal", "wire_bench"]


def _refusal(why: str) -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "code": "bad_request", "error": why}


def choice_refusal(body: dict) -> Optional[Tuple[int, dict]]:
    """A 400 when ``body`` carries a ``phased_timing`` that is no choice at all, else None.
    For a request that may never wire a bench (an untimed one) but must still not take
    nonsense."""
    why = check_phased_timing(body.get(PHASED_TIMING_KEY)) if isinstance(body, dict) else None
    return None if why is None else _refusal(why)


def wire_bench(body: dict, bench: dict, *, plan_wire: Optional[dict] = None, from_plan: bool = False
               ) -> Tuple[Optional[dict], Optional[str], Optional[Tuple[int, dict]]]:
    """``bench`` (the table the request resolves to: its own object, the plan's table for
    ``bench: true``, or DEFAULT_BENCH) under ``body``'s ``phased_timing`` -> ``(benchmark
    block, bench_note or None, None)`` or ``(None, None, refusal)``. ``plan_wire`` (the
    request's evaluated plan) names the keys bench_wire implied for the plan's table
    (``bench_implied``), which "off" takes out again. ``from_plan`` comes from the resolver's
    ownership of this benchmark; equal request values never acquire the plan's settings."""
    value = body.get(PHASED_TIMING_KEY) if isinstance(body, dict) else None
    from .. import mcp_exec
    capable, why = True, None
    implied = (plan_wire or {}).get("bench_implied") if from_plan and isinstance(plan_wire, dict) else None
    # a plan whose bench holds Perf's settings beside Power's phases (plan_eval.split_bench):
    # its evaluation keeps the phases apart, and they apply when the table is the plan's own
    plan_phased = None
    if from_plan and isinstance(plan_wire, dict) and plan_wire.get("bench_phased") is not None:
        plan_phased = plan_wire["bench_phased"]
    if (value == "plan" or value is None and plan_phased is not None) and "phased" not in bench:
        capable, why = mcp_exec.phased_timing_capable(peek=bool(body.get("dry_run")))
    try:
        wired, note = wire_phased_timing(
            bench, value, capable=capable, why_not=why, spec=mcp_exec.served_phased_spec(),
            implied=tuple(implied) if isinstance(implied, list) else (),
            plan_phased=plan_phased)
    except ValueError as e:
        return None, None, _refusal(str(e))
    return wired, note, None
