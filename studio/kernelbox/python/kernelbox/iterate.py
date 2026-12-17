"""Iterate mode: run a kernel on fixed inputs, verify, benchmark, and do it again on every save.

`iterate(fn, inputs, expected)` loops over a callable or a KernelSession; `watch_file(test_path)`
loops over a test file (its contract is `_iter_runtime`), hot-reloading it, its helper modules,
its data and its kernel sources. A CUDA error that corrupts the context restarts the process
(execv); two worker timeouts in a row wait for the next file change."""
from __future__ import annotations

import contextlib
import dataclasses
import itertools
import os
import sys
import time
import traceback
from dataclasses import dataclass

import torch

from ._display import _BOLD, _CYAN, _DIM, _GREEN, _RED, _YELLOW, _log, _preview
from ._bench_format import WorkerTimeoutError
from ._file_watch import _Watcher
from ._iter_helpers import (
    _IterStats, _WALL_FALLBACK_LABEL, _bench_after_pass, _benchmark_run, _is_cuda_error,
    _make_recording_run_fn, _restore_inputs, _snapshot_inputs,
)
from ._iter_runtime import ITER_MODULES, IterDefaults, load_iter_runtime
from ._verify import _as_tensor, _verify, verdict_word
from .dev import KernelSession


# -- process health -----------------------------------------------------------------------------

class _RunHealth:
    """What the last runs say about this process. A corrupted CUDA context is lost for the life
    of the process, so only a restart recovers it; one worker timeout is retried, two in a row
    wait for a file change."""

    def __init__(self):
        self.cuda_dead = False
        self.timeouts = 0  # consecutive worker timeouts


_HEALTH = _RunHealth()


def _restart_process():
    """Restart the current process to recover from CUDA context corruption."""
    os.environ["_KBOX_CUDA_RETRY"] = "1"
    _log("Restarting process...", _YELLOW + _BOLD)
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _note_failure(exc):
    """Log a run that raised, and record what it says about the process."""
    if _is_cuda_error(exc):
        _HEALTH.cuda_dead = True
        _log(f"CUDA CRASH: {exc}", _RED + _BOLD)
        _log("CUDA context is corrupted. Will restart on next file change.", _RED)
    elif isinstance(exc, WorkerTimeoutError):
        _HEALTH.timeouts += 1
        _log(f"TIMEOUT: {exc}", _RED + _BOLD)
        if _HEALTH.timeouts >= 2:
            _log("Timed out twice in a row. Waiting for file change...", _RED)
    else:
        _log(f"ERROR: {exc}", _RED + _BOLD)
        traceback.print_exc(file=sys.stderr)


# -- one verified run ---------------------------------------------------------------------------

@contextlib.contextmanager
def _iteration_inputs(inputs, restore_inputs, label):
    """Yield restore(), which puts the inputs back before verification; a run that never called it
    (it failed) gets them back on exit while CUDA is alive. The caller classifies errors inside."""
    snap = [None]
    try:
        snap[0] = _snapshot_inputs(inputs) if restore_inputs else None
    except Exception as exc:
        print(f"[iterate] _snapshot_inputs failed ({label}): "
              f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def restore():
        _restore_inputs(inputs, snap[0])
        snap[0] = None
    try:
        yield restore
    finally:
        if snap[0] is not None and not _HEALTH.cuda_dead:
            with contextlib.suppress(Exception):
                _restore_inputs(inputs, snap[0])


def _timed_call(fn, inputs, restore):
    """(result, elapsed ms); inputs are restored before the result is judged."""
    torch.cuda.synchronize()
    t0 = time.monotonic()
    result = fn(inputs)
    torch.cuda.synchronize()
    elapsed = (time.monotonic() - t0) * 1000
    restore()
    return result, elapsed


def _as_outputs(result):
    """A run's result as a list of outputs, or the dict it returned."""
    if isinstance(result, torch.Tensor):
        return [result]
    if not isinstance(result, (dict, list, tuple)):
        return list(result)
    return result


_VERDICT_COLOR = {"PASS": _GREEN, "FAIL": _RED, "NOT VERIFIED": _YELLOW}


def _dump_diff(path, expected, result, inputs, mode, atol, rtol, indent=""):
    """Dump ``expected``, the values _verify compared (its ``used``): a sequence, or a dict whose
    keys name the outputs."""
    try:
        from .h5 import dump_diff
        names = None
        if isinstance(expected, dict) and isinstance(result, dict):
            names = list(expected)
            expected, result = list(expected.values()), [result.get(k) for k in names]
        expected = [e if isinstance(e, torch.Tensor) else _as_tensor(e) for e in expected]
        dump_diff(path, expected=expected, actual=list(result), names=names,
                  inputs=inputs, mode=mode, atol=atol, rtol=rtol)
        _log(f"{indent}Diff dumped to {path}", _YELLOW)
    except Exception as de:
        _log(f"{indent}Dump failed: {de}", _DIM)


def run_and_compare(fn, inputs, expected, atol, rtol, dump=None, dump_mode=None,
                    stats=None, restore_inputs=True, coverage=None):
    """Call fn(inputs), compare to expected and print -> (ok, outputs or None). ``dump`` writes an
    HDF5 diff on failure; ``coverage`` gets whether every returned output was compared."""
    with _iteration_inputs(inputs, restore_inputs, "run_and_compare") as restore:
        try:
            result, elapsed = _timed_call(fn, inputs, restore)
            _HEALTH.timeouts = 0
            result = _as_outputs(result)
            _log(f"Ran in {elapsed:.1f}ms", _DIM)
            outputs = result.items() if isinstance(result, dict) else enumerate(result)
            for key, out in outputs:
                _log(f"  output[{key}]: {_preview(out)}", _DIM)

            covered, used = [], []
            ok, msg = _verify(result, expected, inputs, atol=atol, rtol=rtol, coverage=covered,
                              used=used)
            if coverage is not None:
                coverage.extend(covered)
            word = verdict_word(ok, all(covered))
            _log(f"{word}: {msg}", _VERDICT_COLOR[word] + _BOLD)
            if stats is not None:
                stats.record(elapsed, ok)
                _log(stats.summary(), _DIM)
            if not ok and dump and used:
                _dump_diff(dump, used[0], result, inputs, dump_mode, atol, rtol)
            return ok, result
        except Exception as e:
            _note_failure(e)
            if stats is not None:
                stats.record(0, False)
            return False, None


def run_suite(fn, suite, atol, rtol, dump=None, dump_mode=None, stats=None,
              restore_inputs=True, case_results=None, case_coverage=None):
    """Run fn on every case of a TestSuite -> (all passed, None). ``case_results`` and
    ``case_coverage`` get one bool per case (False when fn raised)."""
    n_cases = len(suite)
    n_pass = n_unverified = 0
    t_total = 0
    for i, (name, inputs, expected) in enumerate(suite.cases):
        _log(f"[{i+1}/{n_cases}] {name}", _CYAN)
        with _iteration_inputs(inputs, restore_inputs,
                               f"run_suite case {i+1}/{n_cases}") as restore:
            try:
                result, elapsed = _timed_call(fn, inputs, restore)
                t_total += elapsed
                result = _as_outputs(result)
                covered, used = [], []
                ok, msg = _verify(result, expected, inputs, atol=atol, rtol=rtol,
                                  coverage=covered, used=used)
                if case_coverage is not None:
                    case_coverage.extend(covered)
                word = verdict_word(ok, all(covered))
                _log(f"  {word} ({elapsed:.1f}ms): {msg}",
                     _VERDICT_COLOR[word] + ("" if ok else _BOLD))
                if case_results is not None:
                    case_results.append(bool(ok))
                if word == "PASS":
                    n_pass += 1
                elif ok:
                    n_unverified += 1
                elif dump and used:
                    base, ext = os.path.splitext(dump)
                    case_dump = f"{base}_{os.path.splitext(name)[0]}{ext}"
                    _dump_diff(case_dump, used[0], result, inputs, dump_mode, atol, rtol,
                               indent="  ")
            except Exception as e:
                for flags in (case_results, case_coverage):
                    if flags is not None and len(flags) == i:
                        flags.append(False)
                _log(f"  ERROR: {e}", _RED + _BOLD)
                traceback.print_exc(file=sys.stderr)

    # No case failed; a case that compared nothing is not a pass, and the line says so.
    all_ok = n_pass + n_unverified == n_cases
    unverified = f", {n_unverified} not verified" if n_unverified else ""
    _log(f"Suite: {n_pass}/{n_cases} passed{unverified} ({t_total:.1f}ms total)",
         (_GREEN if all_ok and not n_unverified else _YELLOW if all_ok else _RED) + _BOLD)
    if stats is not None:
        stats.record(t_total, all_ok)
        _log(stats.summary(), _DIM)
    return all_ok, None


# -- iterate(): a loop over a callable ----------------------------------------------------------

def _cu_files_in(directory):
    return [os.path.abspath(os.path.join(directory, f)) for f in sorted(os.listdir(directory))
            if f.endswith((".cu", ".cuh"))]


def iterate(fn, inputs, expected, watch=None, atol=1e-5, rtol=1e-5,
            interval=0.3, dump=None, once=False,
            bench=False, warmup=10, iters=None, benchtime=None):
    """Fast iteration loop: inputs and expected stay on the GPU; only ``fn`` re-runs on each
    file change. ``fn`` may be a :class:`KernelSession` (auto-wrapped, its kernel file watched);
    ``watch`` defaults to every ``.cu`` in the cwd; ``dump`` writes an HDF5 diff on failure;
    ``once`` runs once; ``bench`` benchmarks each passing run. Example:
    ``kbox.iterate(kbox.KernelSession("scale.cu"), inputs=[x], expected=[x * 2.5])``."""
    watch = list(watch or [])
    session = fn if isinstance(fn, KernelSession) else None
    if session is not None:
        if session.kernel_count != 1:
            raise ValueError(
                "iterate(KernelSession) only supports single-kernel sessions. "
                "Wrap multi-kernel sessions in a function or use kernel_mode().")
        num_out = session.num_outputs
        fn = lambda inputs: _as_list(session(*inputs), num_out)  # noqa: E731
    # the session's kernel file, then every .cu/.cuh in the cwd
    for path in [*(session.kernel_paths if session is not None else ()), *_cu_files_in(".")]:
        if path not in [os.path.abspath(w) for w in watch]:
            watch.append(path)
    n_in, n_exp = _tensor_count(inputs), _tensor_count(expected)

    # record the verified run's launches for bench replay when fn wraps one KernelSession;
    # otherwise the bench times GPU wall
    recorded = []
    verify_fn = _make_recording_run_fn(fn, session, recorded) if bench and session is not None else fn
    stats = _IterStats()

    def run():
        ok, _outputs = run_and_compare(verify_fn, inputs, expected, atol, rtol, dump=dump,
                                       stats=stats)
        if bench and ok:
            _bench_after_pass(fn, inputs, session, recorded, warmup=warmup, iters=iters,
                              benchtime=benchtime, wall_time=True)
        return ok

    if once:
        return run()
    # a context manager, so the inotify fd is always released
    with _Watcher(watch, interval=interval) as watcher:
        _log("Iterating (Ctrl+C to stop)", _YELLOW + _BOLD)
        if watch:
            _log(f"Watching: {', '.join(os.path.basename(f) for f in watch)}", _DIM)
        _log(f"Inputs: {n_in} tensor(s), Expected: {n_exp} tensor(s)", _DIM)
        _log(f"Watch mode: {watcher.mode}", _DIM)
        if dump:
            _log(f"Dump on failure: {dump}", _DIM)
        print()
        run()
        try:
            while True:
                changed = watcher.wait()
                print()
                for f in changed:
                    _log(f"Changed: {os.path.basename(f)}", _YELLOW)
                run()
        except KeyboardInterrupt:
            print()
            _log("Stopped.", _DIM)


def _tensor_count(values):
    if isinstance(values, dict):
        return sum(1 for v in values.values() if isinstance(v, torch.Tensor))
    return len(values)


def _as_list(result, num_out):
    return [result] if num_out == 1 else list(result)


# -- watch_file(): a loop over a test file ------------------------------------------------------

def _data_files(state):
    """The h5 data the last load read; a change to one reloads the test file."""
    paths = [state.get("_h5_path"), state.get("_h5_suite_path"), *state.get("_h5_suite_files", [])]
    return [path for path in paths if path]


class _WatchList:
    """The files a watch_file loop follows, in the order they were found."""

    def __init__(self, test_path):
        self.test_dir = os.path.dirname(test_path)
        self.paths = []
        self.add([test_path])

    def add(self, paths):
        """Follow ``paths`` too -> the ones not followed before."""
        n_before = len(self.paths)
        for path in map(os.path.abspath, paths):
            if path not in self.paths:
                self.paths.append(path)
        return self.paths[n_before:]

    def collect(self, rt):
        """Follow the files this load names -> the new ones: watch_files (module and state), its h5
        data, its sessions' kernel sources, and the helper modules it imported with the data files
        they read (ITERATE.md)."""
        named = [*getattr(rt.mod, "watch_files", ()), *rt.state.get("watch_files", [])]
        # join keeps an absolute name as it is
        paths = [os.path.join(self.test_dir, w) for w in named] + _data_files(rt.state)
        for val in vars(rt.mod).values():
            if isinstance(val, KernelSession):
                paths += val.kernel_paths
        return self.add(paths + ITER_MODULES.followed_files())

    def discover_sources(self):
        """Follow the .cu/.cuh files beside the test file and every followed file -> the new ones."""
        dirs = sorted({self.test_dir, *(os.path.dirname(w) for w in self.paths)})
        return self.add([path for d in dirs if os.path.isdir(d) for path in _cu_files_in(d)])


@dataclass(frozen=True, slots=True)
class _PassChecks:
    """What watch_file does with a run beyond verifying it."""
    dump: str | None
    dump_mode: str | None
    fuzz_seeds: int
    probe: bool
    verify_precision: bool


def _zero_scratch(rt):
    session = rt.state.get("_session") if rt.kernel_scratch_mib > 0 else None
    if session is None:
        return
    try:
        session.zero_scratch()
    except RuntimeError:
        pass  # scratch not yet allocated (first call)
    except Exception as exc:
        # anything else would run on stale scratch silently
        print(f"[iterate] zero_scratch failed: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)


def _reference_for(rt, label, missing="no reference() function in test file"):
    """The test file's reference() when the ``label`` check can use it, else None (said why)."""
    ref_fn = getattr(rt.mod, "reference", None)
    if ref_fn is not None and isinstance(rt.inputs, (list, tuple)):
        return ref_fn
    _log(f"{label}: skipped ({missing if ref_fn is None else 'dict inputs not supported'})", _DIM)
    return None


def _adversarial_sweep(rt, tag, noun, ref_fn, variants):
    """Run and verify every (label, inputs) variant against ``ref_fn`` -> all passed."""
    total = n_fail = 0
    for label, variant in variants:
        total += 1
        try:
            sweep_expected = ref_fn(variant)
            snap = _snapshot_inputs(variant) if rt.restore_inputs else None
            sweep_result = rt.run_fn(variant)
            _restore_inputs(variant, snap)              # a None snapshot restores nothing
            sweep_ok, sweep_msg = _verify(sweep_result, sweep_expected, variant,
                                          atol=rt.atol, rtol=rt.rtol)
            if not sweep_ok:
                n_fail += 1
                _log(f"  {tag} FAIL {label}: {sweep_msg}", _RED)
        except Exception as e:
            n_fail += 1
            _log(f"  {tag} ERROR {label}: {e}", _RED)
    _log(f"{tag.capitalize()}: {total - n_fail}/{total} passed ({total} {noun})",
         (_GREEN if n_fail == 0 else _RED) + _BOLD)
    return n_fail == 0


def _log_precision(ref_fn, inputs, outputs):
    try:
        from .error import compute_errors, error_summary
        ref_out = ref_fn(inputs)
        ref_out = ref_out if isinstance(ref_out, (list, tuple)) else [ref_out]
        test_out = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    except Exception as e:
        _log(f"  Precision: error: {e}", _RED)
        return
    if len(test_out) != len(ref_out):
        _log(f"  Precision: {len(test_out)} outputs but the reference returned {len(ref_out)}; "
             f"only the first {min(len(test_out), len(ref_out))} are compared", _YELLOW)
    for idx, (t, r) in enumerate(zip(test_out, ref_out)):
        if not isinstance(t, torch.Tensor):
            _log(f"  Precision[{idx}]: not compared (not a tensor)", _YELLOW)
            continue
        try:
            s = error_summary(*compute_errors(t, r), expected=r)
        except Exception as e:
            _log(f"  Precision[{idx}]: error: {e}", _RED)
            continue
        if s['n_total'] == 0:
            _log(f"  Precision[{idx}]: not compared (0 elements)", _YELLOW)
            continue
        zero_ref = (f"  ({s['n_zero_ref']} differ from a zero reference)"
                    if s['n_zero_ref'] else "")
        _log(f"  Precision[{idx}]: rms={s['rms_abs']:.2e}  "
             f"max_rel={s['max_rel']:.2e}  "
             f"exact={s['n_exact']}/{s['n_total']}{zero_ref}", _DIM)


def _extra_checks(rt, checks, outputs):
    """The checks after a passing single-case run: fuzzed inputs, special-value probes (both fail
    the pass), and a precision report. Each needs reference() and list inputs."""
    ok = True
    if checks.fuzz_seeds and (ref_fn := _reference_for(rt, "Fuzz")) is not None:
        from .fuzz import fuzz_inputs
        ok = _adversarial_sweep(rt, "FUZZ", "variants", ref_fn,
                                fuzz_inputs(rt.inputs, seeds=checks.fuzz_seeds))
    if ok and checks.probe and (ref_fn := _reference_for(rt, "Probe")) is not None:
        from .probe import probe_elements, probe_inputs
        ok = _adversarial_sweep(rt, "PROBE", "probes", ref_fn,
                                itertools.chain(probe_inputs(rt.inputs), probe_elements(rt.inputs)))
    if ok and checks.verify_precision and (
            ref_fn := _reference_for(rt, "Precision", "no reference() in test file")) is not None:
        _log_precision(ref_fn, rt.inputs, outputs)
    return ok


def _bench(rt, inputs, session=None, recorded=()):
    """kernel_mode()'s bench_fn when it returns a result; else a replay of the launches recorded
    on ``session``, else the labelled GPU-wall fallback."""
    if rt.bench_fn is None or rt.bench_fn(inputs, **rt.bench_kwargs()) is None:
        _bench_after_pass(rt.run_fn, inputs, session, recorded, **rt.bench_kwargs())


def _bench_suite(rt):
    """Per case (aaabbbccc) with bench_suite_per_case, else every case back to back as one
    iteration (abcabcabc)."""
    if rt.bench_suite_per_case:
        for name, case_inputs, _expected in rt.suite.cases:
            _log(f"Benchmarking {name}...", _CYAN)
            _bench(rt, case_inputs)
        return
    all_inputs = [case_inputs for _name, case_inputs, _expected in rt.suite.cases]

    def suite_run_fn(_unused):
        for case_inputs in all_inputs:
            rt.run_fn(case_inputs)
    _benchmark_run(suite_run_fn, None, label=_WALL_FALLBACK_LABEL, **rt.bench_kwargs())


def _run_pass(rt, checks, stats):
    """Run and verify one load once, then its extra checks and bench -> passed."""
    _zero_scratch(rt)
    if rt.suite is not None:
        ok, _ = run_suite(rt.run_fn, rt.suite, rt.atol, rt.rtol, dump=checks.dump,
                          dump_mode=checks.dump_mode, stats=stats, restore_inputs=rt.restore_inputs)
        if rt.bench and ok:
            _bench_suite(rt)
        return ok
    # record run()'s launches so a passing bench can replay them through benchmark_steps
    # (worker events, per-iteration L2 scrub) instead of timing the round trip
    session = rt.state.get("_session")
    replay = rt.bench and rt.bench_fn is None and rt.bench_replay and isinstance(session, KernelSession)
    recorded = []
    verify_fn = _make_recording_run_fn(rt.run_fn, session, recorded) if replay else rt.run_fn
    ok, outputs = run_and_compare(verify_fn, rt.inputs, rt.expected, rt.atol, rt.rtol,
                                  dump=checks.dump, dump_mode=checks.dump_mode,
                                  stats=stats, restore_inputs=rt.restore_inputs)
    if rt.post_fn and outputs is not None:
        try:
            rt.post_fn(outputs, rt.state)
        except Exception as e:
            _log(f"post() error: {e}", _RED + _BOLD)
    ok = ok and _extra_checks(rt, checks, outputs)
    if rt.bench and ok:
        _bench(rt, rt.inputs, session if replay else None, recorded)
    return ok


def _log_compiled(rt):
    """The new session's compile and its math, naming iterate's opt-out."""
    s = rt.state.get("_session")
    if not isinstance(s, KernelSession) or s.math is None:
        return
    ms = sum(e["compile_ms"] for e in s._entries)
    what = ", ".join(os.path.basename(p) for p in s.kernel_paths) or s.func_name
    _log(f"Compiled {what} in {ms:.1f}ms{s._math_note('--no-fast-math')}", _CYAN)


def _log_cases(rt):
    def tinfo(t):
        return f"{t.dtype}{list(t.shape)}"

    def describe(values):
        if isinstance(values, dict):
            return ", ".join(f"{k}:{tinfo(v)}" for k, v in values.items()
                             if isinstance(v, torch.Tensor))
        return ", ".join(tinfo(t) for t in values)

    if rt.suite is not None:
        _log(f"Suite:    {len(rt.suite)} cases from "
             f"{os.path.basename(rt.suite.directory)}/", _DIM)
        _log(f"Inputs:   {', '.join(rt.suite.input_keys)}", _DIM)
        _log(f"Expected: {rt.suite.n_expected} output(s) per case", _DIM)
    else:
        _log(f"Inputs:   {describe(rt.inputs)}", _DIM)
        _log(f"Expected: {describe(rt.expected)}", _DIM)


def watch_file(test_path, atol=1e-5, rtol=1e-5, interval=0.3, dump=None,
               dump_mode=None, once=False, bench=False, warmup=10, iters=None,
               benchtime=None, timeout=None, l2_flush=None,
               l2_flush_per_iter=None, l2_dirty=False,
               isolated_kernel_benchmark=False, fuzz_seeds=0,
               probe=False, verify_precision=False, inline_sass=None, math=None):
    """Load a test file once, then iterate on every change.

    Hooks: ``init_once()`` (inputs persist) or ``init()`` (fresh each run); ``run(inputs[,
    kernel|kernels])``; ``kernel_mode(...)`` (a cached launch plan, replacing ``run``);
    ``post(outputs, state)``. A ``.py`` change hot-reloads ``run``; a ``.cu`` change
    recompiles; an ``.h5``/``.pt`` change reloads data.

    Args: test_path; atol, rtol; interval (poll seconds); dump (HDF5 diff path on failure)
    and dump_mode ("min": only the failing outputs; else all); once (no watching); bench, warmup, iters,
    benchtime; timeout (per-launch worker timeout); l2_flush, l2_flush_per_iter, l2_dirty;
    isolated_kernel_benchmark (plan kernel_mode() in a GPU-less subprocess); fuzz_seeds
    (rerun on N fuzzed input sets of special and random values, see fuzz.py); probe (inject NaN/Inf/subnormal/extremes after a clean pass);
    verify_precision (log per-output rel-err distributions); inline_sass (None:
    auto-detect ``__sass__`` blocks, False: off, True: on regardless of
    ``KBOX_INLINE_SASS``; refusals end the build); math (the session's
    ``KernelSession(math=...)``: None is fast math, "ieee" turns it off)."""
    test_path = os.path.abspath(test_path)
    _log(f"Loading {os.path.basename(test_path)}...", _CYAN)
    loop = _TestFileLoop(
        test_path,
        IterDefaults(atol=atol, rtol=rtol, bench=bench, timeout=timeout, warmup=warmup,
                     iters=iters, benchtime=benchtime, l2_flush=l2_flush,
                     l2_flush_per_iter=l2_flush_per_iter, l2_dirty=l2_dirty),
        dict(isolated_kernel_benchmark=isolated_kernel_benchmark, inline_sass=inline_sass,
             math=math),
        _PassChecks(dump=dump, dump_mode=dump_mode, fuzz_seeds=fuzz_seeds, probe=probe,
                    verify_precision=verify_precision))

    is_retry = os.environ.pop("_KBOX_CUDA_RETRY", None) == "1"
    if is_retry:
        _log("Restarted after CUDA crash", _YELLOW + _BOLD)
    if once:
        return loop.run_once()
    loop.run()
    if _HEALTH.cuda_dead:
        if is_retry:
            _log("Crashed again after restart. Waiting for file change...", _RED + _BOLD)
        else:
            _restart_process()
    loop.watch(interval)


class _TestFileLoop:
    """One test file under watch: its current load, the files it follows, and its run stats."""

    def __init__(self, test_path, defaults, load_options, checks):
        self.test_path = test_path
        self.defaults = defaults
        self.load_options = load_options
        self.checks = checks
        self.stats = _IterStats()
        self.rt = load_iter_runtime(test_path, None, defaults, **load_options)
        _log_compiled(self.rt)
        self.files = _WatchList(test_path)
        self.files.collect(self.rt)
        discovered = self.files.discover_sources()
        if discovered:
            _log(f"Auto-discovered: {', '.join(os.path.basename(w) for w in discovered)}", _DIM)
        _log_cases(self.rt)

    def run_once(self):
        return _run_pass(self.rt, self.checks, self.stats)

    def run(self):
        """Run; a first timeout is retried once."""
        self.run_once()
        if _HEALTH.timeouts == 1:
            _log("Retrying after timeout...", _YELLOW)
            self.run_once()

    def needs_reload(self, changed):
        """A change to the test file, a helper module it imported or a data file one read (a
        ref_kernels .cu or plan asset), or its h5 data reloads it; a kernel source change only
        re-runs (the session recompiles it)."""
        reloads = {self.test_path, *ITER_MODULES.followed_files(), *_data_files(self.rt.state)}
        return not reloads.isdisjoint(os.path.abspath(path) for path in changed)

    def reload(self):
        """Load the test file again, with the last load's resolved tolerances and bench
        switches as the defaults, and follow any new files it names."""
        t0 = time.monotonic()
        rt = self.rt
        self.rt = load_iter_runtime(
            self.test_path, rt.state,
            dataclasses.replace(self.defaults, atol=rt.atol, rtol=rt.rtol, bench=rt.bench,
                                wall_time=rt.wall_time),
            **self.load_options)
        if self.rt.state.get("_session") is not rt.state.get("_session"):
            _log_compiled(self.rt)
        t_reload = (time.monotonic() - t0) * 1000
        added = self.files.collect(self.rt)
        if added:
            _log(f"Watching new paths: {', '.join(os.path.basename(w) for w in added)}", _DIM)
        return t_reload

    def watch(self, interval):
        """Re-run on every change until Ctrl+C."""
        # every reload replaces the watcher; the ExitStack closes every one
        with contextlib.ExitStack() as stack:
            watcher = stack.enter_context(_Watcher(self.files.paths, interval=interval))
            _log(f"Watching: {', '.join(os.path.basename(f) for f in self.files.paths)}", _DIM)
            _log(f"Watch mode: {watcher.mode}", _DIM)
            if self.checks.dump:
                _log(f"Dump on failure: {self.checks.dump}", _DIM)
            _log("Ctrl+C to stop", _YELLOW + _BOLD)
            print()
            try:
                while True:
                    _wait_out_bad_health(watcher)
                    changed = watcher.wait()
                    print()
                    for f in changed:
                        _log(f"Changed: {os.path.basename(f)}", _YELLOW)
                    if self.needs_reload(changed):
                        try:
                            t_reload = self.reload()
                            watcher.close()
                            watcher = stack.enter_context(
                                _Watcher(self.files.paths, interval=interval))
                            _log(f"Reloaded runtime in {t_reload:.1f}ms", _DIM)
                        except Exception as e:
                            _log(f"Reload error: {e}", _RED + _BOLD)
                            continue
                    self.run()
            except KeyboardInterrupt:
                print()
                _log("Stopped.", _DIM)


def _wait_out_bad_health(watcher):
    """A lost CUDA context restarts on the next change; repeated timeouts wait for one."""
    if _HEALTH.cuda_dead:
        _log("Waiting for file change to restart...", _YELLOW)
        watcher.wait()
        _restart_process()
    if _HEALTH.timeouts >= 2:
        _log("Waiting for file change after repeated timeouts...", _YELLOW)
        watcher.wait()
        _HEALTH.timeouts = 0
