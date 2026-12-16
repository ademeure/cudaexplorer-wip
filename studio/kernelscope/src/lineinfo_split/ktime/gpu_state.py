"""The GPU state before each captured launch (docs/KTIME_PLAN.md D12, ``gpu_state``).

A short kernel's capture otherwise starts from whatever the GPU was doing (clocked down after
a gap, or ramping). ``off`` (default) does nothing; ``idle`` waits ``gpu_state_ms`` with one
sleeping warp so clocks may fall; ``load`` runs a heavy FMA/tensor/smem kernel on every SM
first, for working clocks and power.

KernelBox's kernel (``kerneltools.gpu_state``) runs as plan step 0 of each measured item, after
its L2 preparation on the same stream. Each measured shard and the duration control get their
own (they are compared cycle for cycle and merged); the base run and discarded warm-ups get
none. The document's ``gpu_state`` records the mode, the asked ms, and per launch the
achieved ms, CTAs and the SM clock over the state's first and last window, measured on the SM.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

from .model import KtimeError

# The request vocabulary; ``off`` is the default.
MODES = ("off", "idle", "load")
DEFAULT_MODE = "off"
# How long the state runs when a mode is named without ms.
DEFAULT_MS = 200
# kerneltools.gpu_state's bounds, restated so a request is judged without importing KernelBox
# (pinned to them by tests/test_ktime_gpu_state.py).
MIN_MS = 1
MAX_MS = 2000

_DOC = "the ktime tool's gpu_state key doc"


@dataclasses.dataclass(frozen=True)
class GpuState:
    """A validated request: ``mode`` and, when it is not off, ``ms``."""
    mode: str = DEFAULT_MODE
    ms: Optional[int] = None

    @property
    def on(self) -> bool:
        return self.mode != "off"

    def request(self) -> dict:
        """The request echo: ``{mode}``, plus ``requested_ms`` when on."""
        return ({"mode": self.mode, "requested_ms": self.ms} if self.on
                else {"mode": "off"})


OFF = GpuState()


def validate(mode=None, ms=None) -> GpuState:
    """A request's ``gpu_state`` and ``gpu_state_ms`` -> GpuState, or ``ktime_selection``. ``ms``
    needs a running mode; a running mode without ``ms`` runs DEFAULT_MS."""
    if isinstance(mode, GpuState):
        if ms is not None:
            raise KtimeError("ktime_selection",
                             "gpu_state_ms rides beside a gpu_state name, not a "
                             "validated state", {"option": "gpu_state_ms"})
        return mode
    mode = DEFAULT_MODE if mode is None else mode
    if mode not in MODES:
        raise KtimeError(
            "ktime_selection",
            f"gpu_state must be one of {', '.join(map(repr, MODES))}; got "
            f"{mode!r} (see {_DOC})", {"option": "gpu_state", "value": mode})
    if ms is not None and (isinstance(ms, bool) or not isinstance(ms, int)
                           or not MIN_MS <= ms <= MAX_MS):
        raise KtimeError(
            "ktime_selection",
            f"gpu_state_ms must be an int from {MIN_MS} to {MAX_MS} (ms of "
            f"the state before each captured launch); got {ms!r} (see "
            f"{_DOC})", {"option": "gpu_state_ms", "value": ms})
    if mode == "off":
        if ms is not None:
            raise KtimeError(
                "ktime_selection",
                f"gpu_state_ms ({ms}) is how long the GPU-state kernel runs, "
                "and gpu_state is off: name the state (gpu_state idle or "
                f"load) or leave gpu_state_ms out (see {_DOC})",
                {"option": "gpu_state_ms", "value": ms})
        return OFF
    return GpuState(mode, DEFAULT_MS if ms is None else int(ms))


def from_body(body: dict) -> GpuState:
    """A serve body's ``gpu_state`` / ``gpu_state_ms``; an explicit null is refused."""
    allowed = {"gpu_state": "one of " + ", ".join(map(repr, MODES)),
               "gpu_state_ms": f"an int from {MIN_MS} to {MAX_MS}"}
    for key, words in allowed.items():
        if key in body and body[key] is None:
            raise KtimeError(
                "ktime_selection",
                f"{key} must be {words} or absent; got None (see {_DOC})",
                {"option": key, "value": None})
    return validate(body.get("gpu_state"), body.get("gpu_state_ms"))


def hang_refusal(state: GpuState) -> None:
    """A hang capture (D15) times nothing: refuse a state that runs."""
    if state.on:
        raise KtimeError(
            "ktime_selection",
            f"gpu_state {state.mode!r} sets the GPU state before a TIMED "
            "launch, and a hang capture times nothing (it reads where each "
            f"warp stopped): leave gpu_state out of a hang capture (see {_DOC})",
            {"option": "gpu_state", "value": state.mode})


def probe_refusal(state: GpuState) -> None:
    """A probe capture does not run the state: refuse one that runs, never ignore it."""
    if state.on:
        raise KtimeError(
            "ktime_selection",
            f"gpu_state {state.mode!r} is not read by a probe capture (its "
            "launches are not the timed ones): leave gpu_state out of a "
            f"capture_mode 'probe' request (see {_DOC})",
            {"option": "gpu_state", "value": state.mode})


def pre_launch(state: GpuState, arch: str):
    """The PreLaunch of ``state`` for a build of ``arch``, or ``ktime_run_failed`` when
    KernelBox's kernel cannot be built."""
    from .. import mcp_exec
    try:
        from kerneltools import gpu_state as kb_state
    except ImportError as e:
        raise KtimeError(
            "ktime_run_failed",
            f"gpu_state {state.mode!r} needs KernelBox's GPU-state kernel "
            f"(kerneltools.gpu_state), which does not import here: "
            f"{type(e).__name__}: {e}; ask gpu_state off") from None
    try:
        cubin = kb_state.state_cubin(arch)
        spec = kb_state.launch(state.mode, int(state.ms))
    except kb_state.GpuStateError as e:
        raise KtimeError("ktime_run_failed",
                         f"gpu_state {state.mode!r}: {e}") from None
    return mcp_exec.PreLaunch(
        cubin=bytes(cubin), function=kb_state.STATE_KERNEL,
        grid=tuple(spec["grid"]), block=tuple(spec["block"]),
        params=tuple(spec["params"]), record_words=kb_state.RECORD_WORDS)


def _range(values) -> Optional[dict]:
    xs = [v for v in values if isinstance(v, (int, float))]
    if not xs:
        return None
    return {"min": min(xs), "max": max(xs)}


def document(state: GpuState, pre, launches, *, gpu: Optional[dict] = None
             ) -> dict:
    """The document's ``gpu_state`` block from each launch's ``(role, RunResult)`` and the
    batch's ``gpu`` block; ``ktime_run_failed`` when a record says the state did not run as
    asked."""
    if not state.on:
        return state.request()
    from kerneltools import gpu_state as kb_state
    rows = []
    for role, res in launches:
        rec = getattr(res, "pre_launch", None)
        if not isinstance(rec, dict):
            raise KtimeError(
                "ktime_run_failed",
                f"the GPU-state kernel's record of {_who(role)} did not come "
                "back, so the state it ran in is unknown")
        got = kb_state.decode_record(rec.get("words"))
        why = got.get("why")
        if got["ok"]:
            # The record must echo this request: its mode, ms and window.
            asked = kb_state.launch(state.mode, int(state.ms))["params"]
            echo = (got["mode"], got["requested_ms"], got["window_ms"])
            want = (state.mode, float(state.ms), asked[1]["value"] / 1e6)
            if echo != want:
                why = (f"its record says {echo[0]} {echo[1]} ms (window "
                       f"{echo[2]} ms), not the {want[0]} {want[1]:g} ms "
                       f"(window {want[2]:g} ms) asked")
        if why:
            raise KtimeError(
                "ktime_run_failed",
                f"the GPU-state kernel before {_who(role)} did not run as "
                f"asked ({state.mode}, {state.ms} ms): {why}")
        rows.append({**role,
                     "achieved_ms": got["achieved_ms"],
                     "ctas": got["ctas"],
                     "sm_clock_ghz": got["sm_clock_ghz"],
                     "window_ms": got["window_ms"],
                     "iterations": got["iterations"], "smid": got["smid"],
                     "end_ns": got["end_ns"]})
    out = {**state.request(),
           "kernel": {"function": pre.function,
                      "cubin_sha256": pre.ident()[1],
                      "grid": list(pre.grid), "block": list(pre.block)},
           "applied_to": ("each measured launch (every shard and the duration "
                          "control), as plan step 0 on its stream after the L2 "
                          "preparation, with no host wait before the captured "
                          "step; not the base run or the discarded warm-up "
                          "launches"),
           "launches": rows,
           "achieved_ms": _range(r["achieved_ms"] for r in rows),
           "sm_clock_ghz_last": _range(r["sm_clock_ghz"]["last"] for r in rows),
           "sm_clock_ghz_first": _range(r["sm_clock_ghz"]["first"] for r in rows)}
    clocks = (gpu or {}).get("clocks_mhz") if isinstance(gpu, dict) else None
    out["nvml"] = {
        "clocks_mhz": clocks if isinstance(clocks, dict) else None,
        "note": ("NVML is read once per batch after its launches (scope "
                 "post_batch), not around each state, and a run item reports "
                 "no power: the per-launch numbers are the SM clock windows "
                 "above, measured on the SM")}
    return out


def _who(role: dict) -> str:
    if role.get("role") == "duration":
        return "the duration control"
    if role.get("shard") is not None:
        return f"shard {role['shard']}"
    return "a launch"


def summary_words(block) -> Optional[str]:
    """One line: ``load 200 ms (achieved 200.0 ms, SM 2.61 GHz at its end)``; None for off."""
    if not isinstance(block, dict) or block.get("mode") in (None, "off"):
        return None
    words = f"{block['mode']} {block.get('requested_ms')} ms"
    ach = block.get("achieved_ms") or {}
    clk = block.get("sm_clock_ghz_last") or {}
    bits = []
    for rng, fmt, unit in ((ach, "{:.1f}", "achieved {} ms"),
                           (clk, "{:.2f}", "SM {} GHz at its end")):
        if isinstance(rng.get("min"), (int, float)):
            lo, hi = fmt.format(rng["min"]), fmt.format(rng.get("max", rng["min"]))
            bits.append(unit.format(lo if lo == hi else f"{lo}-{hi}"))
    return words + (f" ({', '.join(bits)})" if bits else "")
