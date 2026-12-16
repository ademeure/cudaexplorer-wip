"""One load of an iterate test file, resolved into an `IterRuntime`.

A test file defines ``init()`` (fresh state every load) or ``init_once()`` (state kept across
reloads); ``run(inputs[, kernel|kernels])`` or ``kernel_mode(...)`` (a cached launch plan); and
optionally ``post(outputs, state)`` and ``reference(inputs)``. `load_iter_runtime` reads one load:
the state, the KernelSession the state names (reused while its premises hold), the h5 data it
points at, the options, and the entrypoints. Start there."""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable

import torch

from . import h5 as _h5
from ._display import _YELLOW, _log
from ._file_watch import _iter_suite_signature
from ._inline_sass_prestep import inline_sass_hook
from .nvrtc import resolve_math
from ._isolated_serde import tensor_metadata
from ._per_kernel import expand_per_kernel
from ._test_suite import TestSuite, load_tests
from ._worker_helpers import _bind_kernel_mode_kwargs
from ._worker_ipc import _default_kernel_timeout_s
from .dev import KernelSession


@dataclass(frozen=True, slots=True)
class IterDefaults:
    """The option values a test file's state does not set."""
    atol: float = 1e-5
    rtol: float = 1e-5
    bench: bool = False
    wall_time: bool = True
    timeout: float | None = None
    warmup: int = 10
    iters: int | None = None
    benchtime: float | None = None
    l2_flush: int | None = None
    l2_flush_per_iter: int | None = None
    l2_dirty: bool = False


@dataclass(slots=True)
class IterRuntime:
    """One load of a test file: what to run, on what, and how to judge and time it."""
    mod: ModuleType
    state: dict
    suite: TestSuite | None
    inputs: Any
    expected: Any
    run_fn: Callable | None
    bench_fn: Callable | None
    post_fn: Callable | None
    atol: float
    rtol: float
    bench: bool
    wall_time: bool
    restore_inputs: bool
    bench_suite_per_case: bool
    # False when run() does data-dependent host work between launches that a replay would skip
    bench_replay: bool
    warmup: int
    iters: int | None
    benchtime: float | None
    l2_flush: int | None
    l2_flush_per_iter: int | None
    l2_dirty: bool
    kernel_scratch_mib: int

    def bench_kwargs(self) -> dict:
        """The options a bench call takes. An unset L2 flush is left out, so the callee's
        default holds."""
        flushes = {"l2_flush": self.l2_flush, "l2_flush_per_iter": self.l2_flush_per_iter}
        set_flushes = {key: value for key, value in flushes.items() if value is not None}
        return dict(warmup=self.warmup, iters=self.iters, benchtime=self.benchtime,
                    wall_time=self.wall_time, **set_flushes, l2_dirty=self.l2_dirty)


DEFAULTS = IterDefaults()


def load_iter_runtime(test_path, previous_state=None, defaults=DEFAULTS, *,
                      isolated_kernel_benchmark=False, require_entrypoint=True,
                      inline_sass=None, allowed_paths=None, math=None) -> IterRuntime:
    """Load ``test_path`` and resolve its contract. ``previous_state`` is the last load's state
    (None on the first). ``inline_sass``: None follows ``KBOX_INLINE_SASS``. ``allowed_paths``
    confines the paths the state names (None allows every path). ``math``: the session's
    ``KernelSession(math=...)`` (None: its default, fast math)."""
    test_dir = os.path.dirname(test_path)
    mod = ITER_MODULES.load(test_path)
    _check_hooks(mod, require_entrypoint)
    state = _init_state(mod, previous_state)
    _bind_session(state, test_dir, defaults.timeout, inline_sass, allowed_paths, math)
    _reload_data_files(state, test_dir, allowed_paths)
    suite, inputs, expected = _cases(state)
    run_fn, bench_fn = _entrypoints(mod, state.get("_session"), test_path, isolated_kernel_benchmark)
    post_fn = getattr(mod, "post", None)
    return IterRuntime(
        mod=mod, state=state, suite=suite, inputs=inputs, expected=expected,
        run_fn=run_fn, bench_fn=bench_fn, post_fn=post_fn if callable(post_fn) else None,
        atol=state.get("atol", defaults.atol),
        rtol=state.get("rtol", defaults.rtol),
        bench=bool(state.get("benchmark", defaults.bench)),
        wall_time=bool(state.get("wall_time", defaults.wall_time)),
        restore_inputs=bool(state.get("restore_inputs", True)),
        bench_suite_per_case=bool(state.get("bench_suite_per_case", False)),
        bench_replay=bool(state.get("bench_replay", True)),
        warmup=state.get("warmup", defaults.warmup),
        iters=state.get("iters", defaults.iters),
        benchtime=state.get("benchtime", defaults.benchtime),
        l2_flush=state.get("l2_flush", defaults.l2_flush),
        l2_flush_per_iter=state.get("l2_flush_per_iter", defaults.l2_flush_per_iter),
        l2_dirty=bool(state.get("l2_dirty", defaults.l2_dirty)),
        kernel_scratch_mib=state.get("kernel_scratch_mib", 0))


# -- the test module ----------------------------------------------------------------------------

class IterModuleLoader:
    """Loads the test file as ``_kbox_test`` and evicts the helper modules it imported, so the
    next load re-reads an edited helper. Process-wide, as ``sys.modules`` is.

    A reload drops references instead of clearing the old module's ``__dict__``: a closure still
    held elsewhere (state, a plan cache, atexit) would raise NameError on its next globals lookup
    (test_iterate_reload)."""

    def __init__(self):
        self.module = None
        self.helpers = {}  # {module name: file path} of the user modules the test file imported
        # the data files those modules read, as each lists them in its ``watch_files``
        # (ref_kernels/_assets.py lists the .cu and .json assets the registries loaded)
        self.helper_data = []

    def load(self, path) -> ModuleType:
        self.module = None
        for name in list(self.helpers):
            sys.modules.pop(name, None)
        self.helpers = {}
        self.helper_data = []
        sys.modules.pop("_kbox_test", None)

        before = set(sys.modules)
        spec = importlib.util.spec_from_file_location("_kbox_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules.pop("_kbox_test", None)

        self.helpers = {name: os.path.abspath(sys.modules[name].__file__)
                        for name in sys.modules.keys() - before if _is_user_module(name)}
        self.helper_data = [os.path.abspath(data) for name in self.helpers
                            for data in getattr(sys.modules[name], "watch_files", ())]
        self.module = mod
        return mod

    def followed_files(self):
        """The helper modules' files and the data files they read: a change to one reloads the
        test file, so the helpers run again on the edited file."""
        return [*self.helpers.values(), *self.helper_data]


ITER_MODULES = IterModuleLoader()


def _is_user_module(name):
    filepath = getattr(sys.modules.get(name), "__file__", None)
    if filepath is None:
        return False
    filepath = os.path.abspath(filepath)
    return not any(marker in filepath for marker in ("/site-packages/", "/dist-packages/"))


def _has_hook(mod, name):
    return callable(getattr(mod, name, None))


def _check_hooks(mod, require_entrypoint):
    """Refuse a test file without exactly one of init() and init_once(), or (when required)
    without run() or kernel_mode()."""
    init, init_once = _has_hook(mod, "init"), _has_hook(mod, "init_once")
    if init and init_once:
        raise ValueError(
            "test file must define 'init' OR 'init_once', not both.\n"
            "  init()      — called before every run (fresh inputs each time)\n"
            "  init_once() — called once (inputs persist across file changes)")
    if not init and not init_once:
        raise ValueError(
            "test file must define 'init' or 'init_once'\n"
            "  def init_once(): return {'inputs': [...], 'expected': [...]}\n"
            "  def init(): return {'inputs': [...], 'expected': [...]}\n"
            "  def run(inputs): ...")
    if require_entrypoint and not _has_hook(mod, "run") and not _has_hook(mod, "kernel_mode"):
        raise ValueError("test file must define 'run' or 'kernel_mode'")
    if hasattr(mod, "init_reload"):
        _log("Warning: init_reload() is no longer supported and will be ignored. "
             "Use init() for per-run re-init or init_once() for persistent state.", _YELLOW)


def _init_state(mod, previous):
    """The state this load runs on: init() on every load, init_once() on the first load and on a
    switch from init(). A switch of mode releases the old session's persistent VMM."""
    mode = "always" if _has_hook(mod, "init") else "once"
    previous_mode = previous.get("_init_mode") if previous is not None else None
    if previous_mode not in (None, mode) and isinstance(previous.get("_session"), KernelSession):
        previous["_session"]._release_persistent()
    if mode == "always":
        state = mod.init()
    elif previous is None or previous_mode == "always":
        state = mod.init_once()
    else:
        state = previous
    if not isinstance(state, dict):
        raise TypeError("init()/init_once() must return a dict")
    state["_init_mode"] = mode
    return state


# -- paths the state names ----------------------------------------------------------------------

def resolve_test_relative(path, test_dir):
    """A relative path names a file beside the test file when one is there, else under the cwd.
    The result is absolute and normalised (an absolute path only loses its ``..``), so one file
    has one spelling: session reuse compares these paths."""
    test_rel = os.path.abspath(os.path.join(test_dir, path))
    return test_rel if os.path.exists(test_rel) else os.path.abspath(path)


def _check_mcp_path_allowed(path, field, allowed_paths):
    """Re-apply the MCP path allowlist to a path init()/init_once() returned (``kernel``,
    ``h5``, ``h5_suite``). ``allowed_paths`` None (local dev, the CLI) allows everything; it is
    passed explicitly because finding it by import once allowed every path on ImportError."""
    if allowed_paths is None:
        return
    from kernelbox.mcp.auth import path_allowed
    if not path_allowed(path, allowed_paths):
        raise PermissionError(
            f"state[{field!r}] path {path!r} is outside the allowed "
            f"directories. Wave 234: the MCP path allowlist applies "
            f"to paths returned by test files too.")


def _reload_data_files(state, test_dir, allowed_paths):
    """Load ``h5`` (a test file) and ``h5_suite`` (a directory of them) when the path or the
    files changed, or the loaded data is missing."""
    if isinstance(state.get("h5"), str):
        h5_path = resolve_test_relative(state["h5"], test_dir)
        _check_mcp_path_allowed(h5_path, "h5", allowed_paths)
        h5_mtime = os.path.getmtime(h5_path) if os.path.exists(h5_path) else None
        if (state.get("_h5_path") != h5_path
                or state.get("_h5_mtime") != h5_mtime
                or "inputs" not in state):
            inputs, expected = _h5.load_test(h5_path)
            state.update(inputs=inputs, expected=expected, _h5_path=h5_path, _h5_mtime=h5_mtime)
    if isinstance(state.get("h5_suite"), str):
        suite_path = resolve_test_relative(state["h5_suite"], test_dir)
        _check_mcp_path_allowed(suite_path, "h5_suite", allowed_paths)
        suite_sig = _iter_suite_signature(suite_path)
        if (state.get("_h5_suite_path") != suite_path
                or state.get("_h5_suite_sig") != suite_sig
                or "_h5_suite_files" not in state
                or "suite" not in state):
            state.update(suite=load_tests(suite_path), _h5_suite_path=suite_path, _h5_suite_sig=suite_sig,
                         _h5_suite_files=[os.path.join(suite_path, name) for name, _mtime in suite_sig])


def _cases(state):
    """(suite, inputs, expected): a TestSuite, or one inputs/expected pair."""
    suite = state.get("suite")
    if suite is not None:
        if not isinstance(suite, TestSuite):
            raise TypeError("'suite' must be a TestSuite (from kbox.h5.load_tests)")
        return suite, None, None
    inputs = state.get("inputs", state.get("input"))
    expected = state.get("expected")
    if inputs is None or expected is None:
        raise ValueError(
            "init()/init_once() must return 'inputs'+'expected', 'h5', 'h5_suite', or 'suite'\n"
            "  return {'inputs': [...], 'expected': [...]}\n"
            "  return {'h5': 'path/to/data.h5'}\n"
            "  return {'h5_suite': 'path/to/cases/'}")
    return None, inputs, [expected] if isinstance(expected, torch.Tensor) else expected


# -- the KernelSession the state names ----------------------------------------------------------

# the state key that names the kernel -> the KernelSession argument that takes it
_SOURCE_ARGS = {"kernel": "kernel_path", "kernel_source": "kernel_source", "triton_kernel": "triton_fn"}


def _kernel_source(state, test_dir, allowed_paths):
    """(key, value) of the one kernel source the state names, or None; ``kernel`` paths come back
    resolved and checked against the allowlist."""
    keys = [key for key in _SOURCE_ARGS if key in state]
    if len(keys) > 1:
        raise ValueError(
            f"init()/init_once() must return exactly one of 'kernel', 'kernel_source', "
            f"or 'triton_kernel', got: {keys}")
    if not keys:
        return None
    key, value = keys[0], state[keys[0]]
    if key == "kernel":
        value = ([resolve_test_relative(v, test_dir) for v in value]
                 if isinstance(value, (list, tuple)) else resolve_test_relative(value, test_dir))
        for path in value if isinstance(value, list) else [value]:
            if isinstance(path, str):
                _check_mcp_path_allowed(path, "kernel", allowed_paths)
    return key, value


def _premises(session, option):
    """What a reused session must match: per kernel its path, Triton flag, compile option
    (``defines`` or ``triton_constexprs``) and func_name; then its outputs and scratch size."""
    per_kernel = [(entry["kernel_path"], entry["triton_mode"], entry[option], entry["func_name_override"])
                  for entry in session._entries]
    return per_kernel, session._raw_outputs, session._user_scratch_mib


def _bind_session(state, test_dir, default_timeout, inline_sass, allowed_paths, math=None):
    """Put the session the state names in ``state["_session"]``: the last load's while it meets
    every premise (a reused kernel_source or Triton session takes the new source), else a new one.
    Per-kernel option lists of the wrong length refuse before anything is built."""
    source = _kernel_source(state, test_dir, allowed_paths)
    if source is None:
        return
    key, value = source
    count = len(value) if isinstance(value, (list, tuple)) else 1
    triton = key == "triton_kernel"
    option = "triton_constexprs" if triton else "defines"
    option_value = state.get(option, {} if triton else None)
    paths = (value if isinstance(value, list) else [value]) if key == "kernel" else [None] * count
    per_kernel = list(zip(paths, [triton] * count,
                          expand_per_kernel(option_value, count, option, (list, tuple)),
                          expand_per_kernel(state.get("func_name"), count, "func_name", (list, tuple))))
    outputs, scratch_mib = state.get("outputs", 1), state.get("kernel_scratch_mib", 0)
    timeout = default_timeout or state.get("timeout", _default_kernel_timeout_s())
    launch = dict(grid=state.get("grid"), block=state.get("block"),
                  smem=state.get("smem"), out_dtype=state.get("out_dtype"))
    from kerneltools.launch_limits import resolve_gpu_count
    gpu_count = resolve_gpu_count(state)
    if gpu_count == "auto":
        import torch
        gpu_count = resolve_gpu_count(state, available=torch.cuda.device_count())
    session = state.get("_session")
    if (isinstance(session, KernelSession)
            and getattr(session, "gpu_count", 1) == gpu_count
            and _premises(session, option) == (per_kernel, outputs, scratch_mib)):
        if key == "kernel_source":
            (session.update_source if count == 1 else session.update_sources)(value)
        elif triton:
            (session.update_triton_fn if count == 1 else session.update_triton_fns)(value, option_value)
    else:
        source_kwargs = {_SOURCE_ARGS[key]: value, option: option_value}
        if not triton:
            # one hook per load; None when the pre-step is off
            source_kwargs["prebuilt_cubin_hook"] = inline_sass_hook(
                inline_sass, math_flags=None if math is None else resolve_math(math))
            if math is not None:
                source_kwargs["math"] = math
        session = KernelSession(**source_kwargs, func_name=state.get("func_name"), outputs=outputs,
                                timeout=timeout, **launch, kernel_scratch_mib=scratch_mib,
                                gpu_count=gpu_count)
    session._timeout = timeout
    session.update_defaults(**launch)
    state["_session"] = session


# -- the entrypoints ----------------------------------------------------------------------------

def _require_session(session, hook):
    if not isinstance(session, KernelSession):
        raise ValueError(f"{hook} requires init()/init_once() to return "
                         "'kernel', 'kernel_source', or 'triton_kernel'")


def _entrypoints(mod, session, test_path, isolated):
    """(run_fn, bench_fn). kernel_mode() replaces run(); run(inputs, kernel[s]) gets the session's
    kernels; a bench_fn exists only for kernel_mode()."""
    if _has_hook(mod, "kernel_mode"):
        _require_session(session, "kernel_mode()")
        planner = _KernelModePlanner(session, mod.kernel_mode, test_path, isolated)
        return planner.run, planner.bench
    if not _has_hook(mod, "run"):
        return None, None
    params = list(inspect.signature(mod.run).parameters)
    if not (len(params) >= 2 and params[1] in ("kernel", "kernels")):
        return mod.run, None
    _require_session(session, "run(inputs, kernel)")
    kernel = session.kernels if session.kernel_count > 1 or params[1] == "kernels" else session
    run = mod.run
    if "scratch_ptr" in params:
        def run_with_scratch(run_inputs):
            _ensure_pointer_layout(session, run_inputs)
            return run(run_inputs, kernel, scratch_ptr=session.scratch_ptr)
        return run_with_scratch, None
    return (lambda run_inputs: run(run_inputs, kernel)), None


def _input_tensors(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, dict):
        return [v for v in value.values() if isinstance(v, torch.Tensor)]
    if hasattr(value, "__dict__"):
        return [v for v in value.__dict__.values() if isinstance(v, torch.Tensor)]
    return list(value)


def _ensure_pointer_layout(session, run_inputs):
    """Bind the worker mappings for these inputs, so the session's pointers are real."""
    norm_inputs, out_specs, n, _, _, _, _ = \
        session._resolve_inputs_and_outputs(_input_tensors(run_inputs))
    session._ensure_persistent_layout(list(norm_inputs), out_specs, n,
                                      scratch_mib=session._user_scratch_mib)
    return norm_inputs, out_specs, n


# the loop's words for a parameter kernel_mode() may not ask for (the isolated path has its own)
_UNKNOWN_PARAM = ("kernel_mode() parameter {name!r} is not supported.\n"
                  "  Supported names: kernel, kernels, scratch_ptr, input_ptrs, output_ptrs, "
                  "input_meta (or inputs_meta), output_meta (or outputs_meta), n")


class _KernelModePlanner:
    """kernel_mode() plans for one load, cached per input buffers, output specs and n.
    ``isolated`` plans in the GPU-less planner subprocess (isolated_kernel_mode), else in this
    process."""

    def __init__(self, session, kernel_mode_fn, test_path, isolated):
        self.session = session
        self.kernel_mode_fn = kernel_mode_fn
        self.test_path = test_path
        self.isolated = isolated
        self._plans = {}

    def plan(self, run_inputs):
        """(normalized inputs, steps)."""
        session = self.session
        norm_inputs, out_specs, n = _ensure_pointer_layout(session, run_inputs)
        key = (tuple((t.data_ptr(), tuple(t.shape), t.dtype) for t in norm_inputs), tuple(out_specs), n)
        if key in self._plans:
            return norm_inputs, self._plans[key]
        if self.isolated:
            # imported here: iterate keeps no edge into the task/eval layer it belongs to
            from .isolated_kernel_mode import build_isolated_kernel_mode_plan
            norm_inputs, _specs, _n, steps = build_isolated_kernel_mode_plan(
                session, self.test_path, norm_inputs)
        else:
            inputs_meta, outputs_meta = tensor_metadata(norm_inputs, out_specs)
            steps = self.kernel_mode_fn(**_bind_kernel_mode_kwargs(
                self.kernel_mode_fn, session.kernels, session.scratch_ptr, session.input_ptrs,
                session.output_ptrs, inputs_meta, outputs_meta, n, error_cls=ValueError,
                unknown=_UNKNOWN_PARAM))
            if not isinstance(steps, (list, tuple)):
                raise TypeError("kernel_mode() must return a list/tuple of step specs")
        self._plans[key] = list(steps)
        return norm_inputs, self._plans[key]

    def run(self, run_inputs):
        norm_inputs, steps = self.plan(run_inputs)
        return self.session.run_steps(steps, *norm_inputs)

    def bench(self, bench_inputs, **bench_kwargs):
        """benchmark_steps over the plan; an option the caller leaves out (an unset L2 flush)
        keeps benchmark_steps' default."""
        norm_inputs, steps = self.plan(bench_inputs)
        return self.session.benchmark_steps(steps, *norm_inputs, **bench_kwargs)
