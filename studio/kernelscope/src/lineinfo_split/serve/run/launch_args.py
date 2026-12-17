"""One launch's arguments, inputs and plan layers: the step every GPU verb takes between resolving
its launch and building what it dispatches.

A check meant for every launch goes here once. ``_RULES`` is the whole of how the five verbs differ
in it, and what is special to one verb stays in that verb and reaches the step through a hook. The
plan reader has its own copy of this order for the CLI, with the worker's caps
(``plan_file.py:args_spec``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional

from .base import req400
from .inputs import resolve_inputs, total_alloc_refusal
from .plan_layers import apply_plan_pack, apply_plan_place, apply_plan_tol, two_tier_refusal
from .readback import resolve_args


@dataclass(frozen=True)
class _Rules:
    """Where one verb's launch-arguments step differs from the plain one."""
    # Buffer values come back to judge, so the read-back budget and the plan's tolerances apply.
    returns_values: bool = True
    # The per-buffer caps once the fills are final (launch/layers.py:two_tier_refusal).
    two_tier: bool = True
    # The total allocation once packs and placement have landed; resolve_args has already checked
    # the total before them for every verb.
    total_alloc: bool = True
    # Why this verb cannot launch a packed buffer, or None when it can.
    no_pack: Optional[str] = None


_RULES = {
    # The run adds more layers after this step, so its prepare_launch checks the total after them.
    "run": _Rules(total_alloc=False),
    "sass_trace": _Rules(),
    "ktime": _Rules(),
    # Neither of the next two reads buffer values back. Profile has never had the two-tier check
    # or the final total, and the trace has never had the two-tier check. Nobody recorded why, so
    # they stay off: this table keeps what each verb accepts, and a change to it is a decision.
    "profile": _Rules(returns_values=False, two_tier=False, total_alloc=False,
                      no_pack="NCU profiling does not support packed buffers; use an unpacked "
                              "plan"),
    "trace": _Rules(returns_values=False, two_tier=False),
}


class LaunchArguments(NamedTuple):
    """The step's result: the final spec and signature, the effective inputs, the plan's
    tolerance per parameter (empty when no values come back) and a dropped pack group's note."""
    spec: list
    meta: list
    inputs: Optional[list]
    tol: dict
    pack_note: Optional[str]


def launch_arguments(cfg, spec: list, meta: list, *, verb: str, args, inp, plan: dict, layers=None,
                     after_inputs: Optional[Callable] = None, collect: Optional[Callable] = None,
                     notes: Optional[list] = None):
    """The request's ``args``, then everything :func:`launch_inputs` does ->
    ``(LaunchArguments, None)`` or ``(None, refusal)``. A ``collect`` of arguments that cannot
    resolve goes on with no arguments."""
    rules = _RULES[verb]
    spec, meta, err = resolve_args(spec, meta, args, returns_values=rules.returns_values)
    if err is not None:
        if collect is None:
            return None, err
        collect(err)
        spec, meta = [], []
    if rules.no_pack is not None and (plan.get("pack") or any(a.get("pack") for a in spec)):
        return None, req400(rules.no_pack)
    # the request's run .h5 loads fetch their whole buffers through the serve (launch/inputs.py
    # h5_loads), each with a wait of its own (_EachLoadWaits); inside prepare_launch its own
    # scope stands
    from ...launch.inputs import h5_loads
    with h5_loads(inspect=False, fetch=_EachLoadWaits()):
        return launch_inputs(cfg, spec, meta, verb=verb, inp=inp, plan=plan, layers=layers,
                             after_inputs=after_inputs, collect=collect, notes=notes)


class _EachLoadWaits:
    """serve/h5_fetch.py for the loads of ktime, profile, trace and sass_trace, with no deadline
    shared by the request: ``deadline()`` is None, so each load's ``h5_fetch.full`` waits as it
    did before a scope handed the fetch in, up to h5_fetch.READ_WAIT_S on the serve's fetch
    thread, and in a worker with none within run_h5's upgrade budget. A run's loads share one
    deadline (prepare_launch's scope)."""

    def __getattr__(self, name):
        from .. import h5_fetch
        return getattr(h5_fetch, name)

    @staticmethod
    def deadline():
        return None


def launch_inputs(cfg, spec: list, meta: list, *, verb: str, inp, plan: dict, layers=None,
                  after_inputs: Optional[Callable] = None, collect: Optional[Callable] = None,
                  notes: Optional[list] = None):
    """The inputs and the plan's layers onto resolved arguments, in the order the checks must run
    -> ``(LaunchArguments, None)`` or ``(None, refusal)``.

    ``plan`` holds the ``tol``, ``pack``, ``packs`` and ``place`` layers. ``after_inputs(spec, meta)``
    runs once the fills are final and before the layers, and its refusal stops the step.
    ``collect(refusal)``, a check's mode, takes the size and input refusals and the step goes on, so
    a check can list them all; a placement refusal stops it either way. A dropped pack group's note
    joins ``notes`` as soon as it is known, so a refusal after it can still say it."""
    rules = _RULES[verb]
    spec, inputs, err = resolve_inputs(spec, meta, inp, cfg, layers=layers)
    if err is not None:
        if collect is None:
            return None, err
        collect(err)
        spec, meta, inputs = [], [], []
    if rules.two_tier:
        err = two_tier_refusal(spec, meta)
        if err is not None:
            if collect is None:
                return None, err
            collect(err)
    if after_inputs is not None:
        err = after_inputs(spec, meta)
        if err is not None:
            return None, err
    tol = apply_plan_tol(spec, meta, plan.get("tol")) if rules.returns_values else {}
    # before placement and the allocation gate: a packed member cannot be placed, and a group is
    # one allocation
    pack_note = apply_plan_pack(spec, meta, plan.get("pack"), plan.get("packs"))
    if pack_note and notes is not None:
        notes.append(pack_note)
    # before the allocation gate: a placed buffer rounds up to whole locality allocations
    err = apply_plan_place(spec, meta, plan.get("place"))
    if err is not None:
        return None, err
    if rules.total_alloc:
        err = total_alloc_refusal(spec, meta)
        if err is not None:
            if collect is None:
                return None, err
            collect(err)
    return LaunchArguments(spec, meta, inputs, tol, pack_note), None
