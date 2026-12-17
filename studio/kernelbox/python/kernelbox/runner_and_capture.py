"""How to run a kernel, apart from what to run: input-tensor extraction, kernel_mode payload
files, the isolated runner (launch steps cached per shape, data resolved fresh per case) and a
tee writer for iterate's diagnostic capture."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch

from .isolated_kernel_mode import build_isolated_kernel_mode_plan
from ._gpu_verification import _iter_tensors


def iter_input_tensors(value):
    """Extract tensors from arbitrary return values (the one implementation is
    _gpu_verification._iter_tensors)."""
    return _iter_tensors(torch, value)


def _candidate_file(kernel_mode_code=None, kernel_mode_path=None):
    if bool(kernel_mode_code) == bool(kernel_mode_path):
        raise ValueError(
            "Specify exactly one of kernel_mode_code or kernel_mode_path")
    if kernel_mode_path is not None:
        path = Path(kernel_mode_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"kernel_mode_path does not exist: {path}")
        return str(path), None

    tmp = tempfile.NamedTemporaryFile(
        prefix="kbox_kernel_mode_", suffix=".py", delete=False)
    # The caller never sees the cleanup path on failure: unlink here or orphans pile up.
    try:
        try:
            tmp.write(kernel_mode_code.encode("utf-8"))
            tmp.flush()
        except BaseException:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass  # surfacing the write error matters more
            raise
        return tmp.name, tmp.name
    finally:
        tmp.close()


def _build_isolated_runner(session, kernel_mode_path):
    # Steps depend on shape, not data; inputs are recomputed every call.
    steps_cache = {}

    def _get_steps(tensor_inputs):
        norm_inputs, out_specs, n, _, _, _, _ = \
            session._resolve_inputs_and_outputs(tensor_inputs)
        key = (
            tuple((tuple(t.shape), t.dtype) for t in norm_inputs),
            tuple(out_specs),
            n,
        )
        cached_steps = steps_cache.get(key)
        if cached_steps is not None:
            return norm_inputs, cached_steps

        norm_inputs, out_specs, n, steps = build_isolated_kernel_mode_plan(
            session, kernel_mode_path, tensor_inputs)
        steps_cache[key] = steps
        return norm_inputs, steps

    def run_fn(run_inputs):
        tensor_inputs = iter_input_tensors(run_inputs)
        norm_inputs, steps = _get_steps(tensor_inputs)
        return session.run_steps(steps, *norm_inputs)

    def bench_fn(bench_inputs, warmup=10, iters=None, benchtime=None,
                 l2_flush=1, l2_flush_per_iter=1, l2_dirty=False,
                 wall_time=False):
        tensor_inputs = iter_input_tensors(bench_inputs)
        norm_inputs, steps = _get_steps(tensor_inputs)
        return session.benchmark_steps(
            steps, *norm_inputs, warmup=warmup, iters=iters,
            benchtime=benchtime, l2_flush=l2_flush,
            l2_flush_per_iter=l2_flush_per_iter,
            l2_dirty=l2_dirty, wall_time=wall_time)

    return run_fn, bench_fn


class _TeeWriter:
    __slots__ = ("_a", "_b")

    def __init__(self, a, b):
        self._a, self._b = a, b

    def write(self, s):
        self._a.write(s)
        self._b.write(s)
        return len(s)

    def flush(self):
        self._a.flush()
        self._b.flush()

    def fileno(self):
        return self._a.fileno()

    def isatty(self):
        return False
