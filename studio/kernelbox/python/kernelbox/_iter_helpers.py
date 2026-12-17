"""Iterate's run helpers: the pass counter, the benchmark of a passing run (a worker-event
replay of its recorded launches, else a labelled torch-event fallback that includes IPC and
staging), and the input snapshot that protects repeated runs from kernels that write their
inputs."""
from __future__ import annotations

import sys
import time

import torch

from . import _display
from ._l2_flush import _l2_flush
from ._bench_format import _format_bench_result


class _IterStats:
    """Tracks iteration timing and pass/fail counts."""

    def __init__(self):
        self.n = 0
        self.n_pass = 0
        self._recent = []  # last N elapsed times
        self._cap = 20

    def record(self, elapsed_ms, passed):
        self.n += 1
        if passed:
            self.n_pass += 1
        self._recent.append(elapsed_ms)
        if len(self._recent) > self._cap:
            self._recent.pop(0)

    def summary(self):
        avg = sum(self._recent) / len(self._recent)
        return (f"#{self.n}  {self.n_pass}/{self.n} passed  "
                f"avg {avg:.1f}ms (last {len(self._recent)})")


# Says the numbers include IPC and staging; parsers key on min=/max=/median=/mean=.
_WALL_FALLBACK_LABEL = "GPU-wall (fallback, includes IPC/staging): "


def _benchmark_run(run_fn, inputs, warmup=10, iters=None, benchtime=None,
                   wall_time=True, l2_flush=0, l2_flush_per_iter=0,
                   l2_dirty=False, label=None):
    """Benchmark run_fn(inputs) with torch CUDA events, the fallback: they bracket the whole
    worker round trip (IPC, ~1.6 ms/GiB of staging), not kernel time, hence
    ``label=_WALL_FALLBACK_LABEL``. :func:`_replay_bench_run` is the kernel-time path."""
    if iters is None and benchtime is None:
        iters = 100
    if label is None:
        _display._log("Benchmarking...", _display._CYAN)
    else:
        _display._log("Benchmarking (GPU-wall fallback: torch events around run(); "
                      "includes IPC + input staging)...", _display._CYAN)

    for _ in range(warmup):
        run_fn(inputs)
        torch.cuda.synchronize()

    if l2_flush:
        _l2_flush(count=l2_flush, dirty=l2_dirty)

    gpu_times = []
    wall_times = []
    t_wall_start = time.monotonic()
    i = 0
    while True:
        if l2_flush_per_iter:
            _l2_flush(count=l2_flush_per_iter, dirty=l2_dirty)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        if wall_time:
            torch.cuda.synchronize()
            t0 = time.monotonic()
        start.record()
        run_fn(inputs)
        end.record()
        torch.cuda.synchronize()
        gpu_times.append(start.elapsed_time(end))
        if wall_time:
            wall_times.append((time.monotonic() - t0) * 1000)
        i += 1
        if iters is not None and i >= iters:
            break
        if benchtime is not None and (
                time.monotonic() - t_wall_start) >= benchtime:
            break

    result = _format_bench_result(gpu_times, wall_times, wall_time, label=label)
    if result and (l2_flush or l2_flush_per_iter):
        # The sweep's plain loads leave evict_last lines in L2: never a cold state.
        result["l2_prep"] = "fallback"
    return result


def _make_recording_run_fn(run_fn, session, recorded):
    """Record the launches of one verification call (earlier records cleared); the recorder is
    removed after the call, whatever it raised."""
    def _verify_fn(run_inputs):
        recorded.clear()
        session._launch_recorder = recorded
        try:
            return run_fn(run_inputs)
        finally:
            session._launch_recorder = None
    return _verify_fn


def _replay_unfit_reason(recorded):
    """Why a recording cannot replay through benchmark_steps (None: it can). Data-dependent host
    work between launches is undetectable; tests needing it set ``bench_replay: False``."""
    if not recorded:
        return "no launches recorded on the session during run()"
    first = recorded[0]
    in_sig = tuple(id(t) for t in first['inputs'])
    for rec in recorded:
        if rec['time_launch']:
            return "run() uses time_launch"
        if tuple(id(t) for t in rec['inputs']) != in_sig:
            return "launches use differing input tensor sets"
        if rec['out_dtype'] != first['out_dtype']:
            return "launches use differing out_dtype"
        if rec.get('out_specs') != first.get('out_specs'):
            # benchmark_steps sizes the outputs once, from one n
            return "launches use differing output sizes"
    return None


def _replay_bench_run(session, recorded, warmup=10, iters=None,
                      benchtime=None, wall_time=False, l2_flush=None,
                      l2_flush_per_iter=None, l2_dirty=False):
    """Benchmark by replaying the verified launches through ``session.benchmark_steps``
    (worker-side events, clean L2 per iteration) -> the result, or None when not replayable."""
    reason = _replay_unfit_reason(recorded)
    if reason is not None:
        _display._log(f"Bench replay unavailable ({reason}); "
                      "falling back to GPU-wall timing.", _display._DIM)
        return None
    steps = [{
        'kernel': rec['kernel_index'],
        'n': rec['n'],
        'grid': rec['grid'],
        'block': rec['block'],
        'smem': rec['smem'],
        'params': rec['params'],
        'sync': rec['sync'],
        'clear_outputs': rec['clear_outputs'],
        # A cooperative launch replayed plainly drops every grid barrier: a different kernel.
        'cooperative': rec.get('cooperative', False),
    } for rec in recorded]
    kw = {}
    if l2_flush is not None:
        kw['l2_flush'] = l2_flush
    if l2_flush_per_iter is not None:
        kw['l2_flush_per_iter'] = l2_flush_per_iter
    scrub_n = 1 if l2_flush_per_iter is None else l2_flush_per_iter
    scrub = ("per-iter dirty L2 scrub" if (scrub_n and l2_dirty) else
             "per-iter clean L2 scrub" if scrub_n else "no per-iter L2 scrub")
    _display._log(f"Benchmarking (replay: {len(steps)} recorded launch(es), "
                  f"worker events, {scrub})...", _display._CYAN)
    # n is the verified launch's; inputs are restaged per replay, since a kernel writing an input
    # would otherwise be timed on what earlier replays left.
    return session.benchmark_steps(
        steps, *recorded[0]['inputs'], warmup=warmup, iters=iters,
        benchtime=benchtime, n=recorded[0]['n'],
        out_dtype=recorded[0]['out_dtype'],
        wall_time=wall_time, l2_dirty=l2_dirty, refresh_inputs=True, **kw)


def _bench_after_pass(run_fn, inputs, session, recorded, **bench_kw):
    """Replay verified launches for worker timing; otherwise use labeled GPU-wall fallback.
    ``bench_kw``: warmup, iters, benchtime, wall_time and the L2 options both paths take."""
    result = None
    if session is not None:
        result = _replay_bench_run(session, recorded, **bench_kw)
    if result is None:
        result = _benchmark_run(run_fn, inputs, label=_WALL_FALLBACK_LABEL, **bench_kw)
    return result


_SNAPSHOT_MAX_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB


def _tensor_inputs(inputs):
    if isinstance(inputs, dict):
        return ((key, value) for key, value in inputs.items()
                if isinstance(value, torch.Tensor))
    if isinstance(inputs, (list, tuple)):
        return enumerate(value for value in inputs if isinstance(value, torch.Tensor))
    return iter(())


def _snapshot_inputs(inputs):
    """Clone every tensor in inputs (list or dict). Returns snapshot or None: past
    `_SNAPSHOT_MAX_BYTES` (8 GiB) the snapshot is skipped with a stderr warning, since cloning a
    40 GiB input every iteration ran sessions out of memory."""
    if not isinstance(inputs, (dict, list, tuple)):
        return None
    tensors = list(_tensor_inputs(inputs))
    total = sum(value.numel() * value.element_size() for _, value in tensors)
    if total > _SNAPSHOT_MAX_BYTES:
        print(
            f"[iterate] input snapshot skipped: total {total/2**30:.1f} "
            f"GiB exceeds {_SNAPSHOT_MAX_BYTES/2**30:.0f} GiB cap. "
            "Pass restore_inputs=False to suppress this warning, or "
            "shrink the input tensors.",
            file=sys.stderr, flush=True)
        return None
    if isinstance(inputs, dict):
        return {k: v.clone() for k, v in tensors}
    return [t.clone() for _, t in tensors]


def _can_restore(t):
    # torch refuses copy_ into a broadcast view (stride 0 with more than one element). Such inputs
    # are read-only in practice (torch_graph replay), so skip them with a warning.
    return not any(s == 0 and n > 1 for s, n in zip(t.stride(), t.shape))


def _restore_inputs(inputs, snapshot):
    """Copy the snapshot back asynchronously; no sync."""
    if snapshot is None:
        return
    skipped = []
    mapping = isinstance(inputs, dict)
    for key, value in _tensor_inputs(inputs):
        if mapping and key not in snapshot:
            continue
        if _can_restore(value):
            value.copy_(snapshot[key])
        else:
            skipped.append(str(key) if mapping else f"arg{key}")
    if skipped:
        print(
            f"[iterate] did not restore overlapping broadcast inputs: "
            f"{', '.join(skipped)}. If the kernel wrote to them, later "
            "comparisons see the changed values.",
            file=sys.stderr, flush=True)


def _is_cuda_error(exc):
    """Check if an exception indicates a corrupted CUDA context."""
    msg = str(exc).lower()
    return ("cuda" in msg
            and ("illegal" in msg
                 or "device-side assert" in msg
                 or "an error was encountered" in msg
                 or "not ready" in msg
                 or "context is destroyed" in msg))
