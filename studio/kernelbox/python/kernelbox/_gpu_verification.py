"""Pure-Python helpers shared by the GPU evaluators: the one sanitize-and-cap rule for
agent-visible tracebacks, tensor extraction from arbitrary returns (never iterating str or
bytes, which would split a message into characters), and per-call container metadata. ``torch``
comes in as ``torch_ref``, so this imports without CUDA."""
from __future__ import annotations

import time


_MAX_TRACEBACK_BYTES = 1500


def _scrubbed_tb_tail(traceback_module=None) -> str:
    """Scrub container paths from the last ``_MAX_TRACEBACK_BYTES`` of the current traceback:
    unscrubbed tails leaked ``/opt/kernelbox`` paths into results. ``traceback_module`` serves
    callers whose import path lacks kernelbox."""
    if traceback_module is None:
        import traceback as traceback_module
    from .nvrtc import _scrub_paths_in_text
    scrubbed = _scrub_paths_in_text(traceback_module.format_exc())
    return scrubbed[-_MAX_TRACEBACK_BYTES:]


def _iter_tensors(torch_ref, value):
    """Extract tensors from arbitrary return values: the one implementation, which
    runner_and_capture delegates to (iterate keeps a looser variant for test inputs)."""
    from collections.abc import Iterable as _Iterable
    if value is None:
        return []
    if isinstance(value, torch_ref.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, torch_ref.Tensor)]
    if isinstance(value, dict):
        return [v for v in value.values()
                 if isinstance(v, torch_ref.Tensor)]
    if hasattr(value, "__dict__"):
        return [v for v in value.__dict__.values()
                 if isinstance(v, torch_ref.Tensor)]
    if isinstance(value, _Iterable) and not isinstance(value, (str, bytes)):
        return [v for v in value if isinstance(v, torch_ref.Tensor)]
    return []


def mark_call(evaluator, kind: str, *, boot: bool = False) -> dict:
    """The container block a GPU evaluator puts under its first result's ``timings["container"]``
    (the router copies a warm reply's onto every other result, _gpu_client._share_container_block):
    which container ran the call, how long it had been up, and whether an earlier real call ran
    on it. A boot input (an empty batch, from gpu_warm boot or a capture's renewals) is counted
    in ``boot_calls`` and takes no call index, so ``reused`` stays false for the first real call
    after a boot. The router adds ``warm_at_submit`` and ``ready_lead_s``
    (``_gpu_client._stamp_warm_at_submit``); their absence means unknown. One nested dict,
    because a reader that folds every number in ``timings`` as a stage time must not read a call
    index or an age as one. A class with a snapshot phase adds ``boot``
    (kernelbox._gpu_snapshot): whether this container was restored from a memory snapshot, took
    one, or started without (``snapshot``), the phase's ``load_s`` (in a restored container, the
    snapshotting container's), the driver step's ``driver_s`` and the ``libcuda`` it mapped."""
    with evaluator._container_call_lock:
        if boot:
            evaluator._container_boot_calls += 1
        else:
            evaluator._container_call_count += 1
            setattr(evaluator, f"_{kind}_call_count",
                    getattr(evaluator, f"_{kind}_call_count", 0) + 1)
        total_index = evaluator._container_call_count
        kind_index = getattr(evaluator, f"_{kind}_call_count", 0)
        boot_calls = evaluator._container_boot_calls
    block = {
        "id": evaluator._container_id,
        "age_s": round(time.monotonic() - evaluator._container_ready_t0, 4),
        "enter_s": evaluator._container_enter_s,
        "ready_epoch": evaluator._container_ready_epoch,
        "call_index": total_index,
        f"{kind}_call_index": kind_index,
        "boot_calls": boot_calls,
        "reused": total_index > 1,
    }
    boot = getattr(evaluator, "_boot", None)
    if boot is not None:
        block["boot"] = dict(boot)
    return block
