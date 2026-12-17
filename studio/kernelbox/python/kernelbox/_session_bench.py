"""KernelSession's launch, replay and benchmark loops."""
from __future__ import annotations

import contextlib
import math
import time

from ._bench_format import _format_bench_result
from ._kernel_time import count_kernel_report, note_unreported
from ._worker_proto import _split_global_reads


@contextlib.contextmanager
def _timed(profile, key):
    """Record a region's elapsed seconds when it succeeds; None disables timing."""
    if profile is None:
        yield
        return
    t0 = time.monotonic()
    yield
    profile[key] = round(time.monotonic() - t0, 4)


def _bench_l2(l2_start, l2_mode, l2_dirty, l2_read_only, l2_flush,
              l2_flush_per_iter):
    """Resolve a benchmark's L2 arguments -> (l2_flush, l2_flush_per_iter,
    l2_dirty, l2_read_only, warm). ``l2_start`` and ``l2_mode`` are the public
    spellings, one at a time; the legacy flags stay for old callers."""
    if l2_start is None and l2_mode is None:
        return l2_flush, l2_flush_per_iter, l2_dirty, l2_read_only, False
    from rsi_core.l2_policy import resolve_l2
    if l2_start is not None and l2_mode is not None:
        raise ValueError("use l2_start or l2_mode, not both")
    if l2_dirty or l2_read_only is not None:
        raise ValueError("use %s or legacy L2 flags, not both"
                         % ("l2_start" if l2_start is not None else "l2_mode"))
    state, mode = resolve_l2({"l2_start": l2_start} if l2_start is not None
                             else {"l2_mode": l2_mode})
    if mode == "none":
        l2_flush = l2_flush_per_iter = 0
    elif l2_start is not None and not l2_flush_per_iter:
        # the state is every timed launch's, so it needs the per-iteration prep
        raise ValueError(
            "l2_start %r prepares every timed launch, and l2_flush_per_iter=0 "
            "prepares none after the first: drop l2_flush_per_iter, or ask "
            "l2_start 'none'" % (l2_start,))
    return (l2_flush, l2_flush_per_iter, mode == "memset", mode == "read",
            state == "warm")


BENCH_LAUNCH_WINDOW_US = 200.0


# below the session auto-flush threshold: one sample is one write
BENCH_MAX_LAUNCH_RUNS = 1024


L2_BETWEEN_LAUNCHES = ("the L2 and the outputs the launch before it left "
                       "(only a sample's first launch starts from l2_start)")


def _event_resolution_us(raw_ms):
    """The timer's visible resolution in us (32 ns on an RTX PRO 6000), or None."""
    vals = sorted({round(float(x) * 1e6) for x in raw_ms})   # ns
    gaps = [b - a for a, b in zip(vals, vals[1:]) if b > a]
    return (min(gaps) / 1000.0) if gaps else None


def _counted(launch):
    """``launch`` counting its calls in ``launch.count``: the pre-steps' launcher, whose count the
    result echoes (benchmark.pre_steps.launches), so a reply says how often they ran."""
    def counted(first_clear=True):
        launch(first_clear=first_clear)
        counted.count += 1
    counted.count = 0
    return counted


def _bench_timer_report(result, raw_ms, launches, auto):
    """Per-launch timer facts and the chained-launch start state."""
    if not result:
        return result
    res = _event_resolution_us(raw_ms)
    result["launches_per_sample"] = int(launches)
    result["timer"] = {
        "kind": "cuda-events",
        "resolution_us": res,
        "per_launch_resolution_us": (res / launches) if res else None,
    }
    if launches > 1:
        result["l2_between_launches"] = L2_BETWEEN_LAUNCHES
    if auto is not None:
        result["launches_auto"] = auto
    return result


def _bench_l2_report(result, *, l2_flush, l2_flush_per_iter, l2_dirty,
                     l2_read_only, warm):
    """The per-sample preparation that actually ran; an initial-only sweep is none."""
    from rsi_core.l2_policy import L2_PREP, resolve_l2
    mode = ("none" if not (l2_flush or l2_flush_per_iter) else
            "memset" if l2_dirty else "read" if l2_read_only else "memset_read")
    result["l2_mode"] = mode
    if mode != "none":
        result["l2_prep"] = L2_PREP
    result["l2_start"] = ("warm" if warm else "none" if not l2_flush_per_iter
                          else resolve_l2({"l2_mode": mode})[0])
    return result


def _prepare_plans(session, step_plans, inputs, profile, **resolve_kw):
    """Normalize and compile every plan, then bind one layout that holds them all -> (resolved
    inputs, out_specs, normalized plans, scratch MiB). Each plan's scratch includes the user's."""
    with _timed(profile, "prepare_s"):
        prepared = [session._prepare_step_sequence(steps, inputs, **resolve_kw)
                    for steps in step_plans]
    inputs_r, out_specs = prepared[-1][:2]
    plans = [normalized for _, _, normalized, _ in prepared]
    scratch_mib = max(scratch for _, _, _, scratch in prepared)
    if profile is not None:
        profile["step_count"] = sum(len(plan) for plan in plans)
    layout_profile = {} if profile is not None else None
    with _timed(profile, "ensure_layout_s"):
        session._ensure_persistent_layout(list(inputs_r), out_specs, plans[0][0]['n'],
                                          scratch_mib=scratch_mib, profile=layout_profile)
    if profile is not None:
        profile["ensure_layout"] = layout_profile
    if getattr(session, 'gpu_count', 1) > 1 and any(st.get('background') for plan in plans for st in plan):
        modules = {}
        for plan in plans:
            for st in plan:
                index = st['kernel_index']
                cubin = bytes(session._entry_value(index, 'cubin'))
                modules.setdefault(cubin, set()).add(session._entry_func_name(index))
        if len(modules) > 64:
            raise ValueError("multi-GPU background plans exceed the worker's 64-module cache")
        # Loading a helper function can synchronize its context. Resolve every
        # function before starting a background kernel that needs a stop flag.
        for cubin, names in modules.items():
            session._phased_load(cubin, sorted(names))
    return inputs_r, out_specs, plans, scratch_mib


def _tag_launch(exc, index, step):
    """The failed launch's index and step on its exception; only an attribute refusal blocks it."""
    with contextlib.suppress(AttributeError, TypeError):
        exc.kernel_launch_index = index
        exc.kernel_launch_step = step


class _BenchMixin:
    """Launching, replaying and timing a session's kernels."""

    def _launch_active(self, *inputs, n=None, grid=None, block=None, smem=None,
                       out_dtype=None, params=None, extra_params=None,
                       sync=True, clear_outputs=True, time_launch=False,
                       cooperative=False):
        """Launch the kernel on ``inputs`` in the isolated worker daemon.

        ``n`` defaults to the first input's numel. ``params`` replaces the
        whole argument list; ``extra_params`` appends to the standard
        ``(in0.., out0.., n)`` layout. Either takes ``kernel.in_ptr(i)``,
        ``kernel.out_ptr(i)``, numpy scalars or ``('I', val)`` tuples.
        ``sync=False`` returns at once (outputs valid after sync()).
        ``clear_outputs=False`` keeps the previous outputs. ``cooperative``
        makes ``this_grid().sync()`` a real barrier; the grid must co-reside
        (size it from ``num_sms``), and Triton kernels cannot use it."""
        inputs, out_specs, n, grid, block, smem, params = \
            self._resolve_inputs_and_outputs(
                inputs, n=n, out_dtype=out_dtype, grid=grid, block=block,
                smem=smem, params=params, extra_params=extra_params)

        if self._launch_recorder is not None:
            # recorded for the worker-event benchmark replay
            self._launch_recorder.append({
                'kernel_index': self._active_kernel_index,
                'inputs': inputs,
                'out_dtype': out_dtype,
                'out_specs': out_specs,
                'n': n, 'grid': grid, 'block': block, 'smem': smem,
                'params': params,
                'sync': sync,
                'clear_outputs': clear_outputs,
                'time_launch': time_launch,
                'cooperative': cooperative,
            })

        t0 = time.monotonic()
        outs = self._dispatch_to_worker(
            list(inputs), out_specs, n, grid, block, smem,
            params=params, sync=sync, clear_outputs=clear_outputs,
            time_launch=time_launch, cooperative=cooperative)
        self._launch_ms = (time.monotonic() - t0) * 1000

        return outs[0] if len(outs) == 1 else outs

    def __call__(self, *inputs, **launch_kw):
        """One launch of a single-kernel session: _launch_active's arguments."""
        self._require_one_kernel()
        return self._launch_active(*inputs, **launch_kw)

    def _require_one_kernel(self, plan_method="run_steps"):
        if self.kernel_count != 1:
            raise RuntimeError(
                "This session contains multiple kernels. Use session.kernels[i](...) "
                f"or session.{plan_method}(...).")

    def _prepare_step_sequence(self, steps, inputs, n=None, out_dtype=None,
                               output_context=None, output_vars=None):
        """Normalize a multi-kernel plan and compile its kernels."""
        inputs, out_specs, default_n, _, _, _, _ = self._resolve_inputs_and_outputs(
            inputs, n=n, out_dtype=out_dtype,
            output_context=output_context, output_vars=output_vars)
        if not steps:
            raise ValueError("kernel_mode() must return at least one step")

        normalized = []
        max_scratch_mib = self._user_scratch_mib
        for i, step in enumerate(steps):
            info = self._normalize_step_spec(
                step, default_n=default_n, default_clear_outputs=(i == 0))
            self._select_kernel(info['kernel_index'])
            params = info['params']
            if info['extra_params'] is not None:
                _, _, _, _, _, _, params = self._resolve_inputs_and_outputs(
                    inputs, n=info['n'], out_dtype=out_dtype,
                    params=None, extra_params=info['extra_params'],
                    output_context=output_context, output_vars=output_vars)
                info['params'] = params
                info['extra_params'] = None
            self._recompile_cubin(input_tensors=list(inputs),
                                  out_specs=out_specs, params=params)
            max_scratch_mib = max(max_scratch_mib, self._kernel_scratch_mib)
            normalized.append(info)

        return inputs, out_specs, normalized, max_scratch_mib

    def run_steps(self, steps, *inputs, n=None, out_dtype=None, sync=True,
                  output_context=None, output_vars=None, profile=None):
        profile_t0 = time.monotonic()
        _, out_specs, (normalized,), _ = _prepare_plans(
            self, [steps], inputs, profile, n=n, out_dtype=out_dtype,
            output_context=output_context, output_vars=output_vars)

        result = None
        step_profiles = [] if profile is not None else None
        # read in step order; a later read of a name wins
        self.last_global_reads = {}
        self.last_global_reads_by_step = []
        for i, step in enumerate(normalized):
            self._select_kernel(step['kernel_index'])
            background = bool(step.get('background'))
            step_sync = (step['sync'] or (sync and i == len(normalized) - 1)) \
                and not background
            step_t0 = time.monotonic()
            # the failed launch's index and step ride its exception, for reproducers
            launch_step = {key: step[key] for key in
                           ("kernel_index", "grid", "block", "smem", "n", "cooperative")}
            self._tape_step = (i, launch_step)
            try:
                result = self._run_persistent(
                    out_specs, step['n'], grid=step['grid'], block=step['block'],
                    smem=step['smem'], params=step['params'], sync=step_sync,
                    clear_outputs=step['clear_outputs'],
                    poison_clear=step['poison_clear'],
                    cooperative=step['cooperative'],
                    globals_ops=step.get('globals'), background=background)
                if getattr(self, '_last_global_reads', None):
                    self.last_global_reads.update(self._last_global_reads)
                    self.last_global_reads_by_step.append((i, dict(self._last_global_reads)))
            except Exception as exc:
                _tag_launch(exc, i, dict(launch_step))
                raise
            if step_profiles is not None:
                step_profiles.append({
                    "index": i,
                    "kernel_index": step["kernel_index"],
                    "n": step["n"],
                    "grid": step["grid"],
                    "block": step["block"],
                    "smem": step["smem"],
                    "sync": step_sync,
                    "clear_outputs": step["clear_outputs"],
                    "cooperative": step["cooperative"],
                    "wall_s": round(time.monotonic() - step_t0, 4),
                    "worker_ms": round(float(self._launch_ms), 4),
                })

        # A background plan is not synced: that would join the noise kernel before
        # the caller can set its stop flag. The last foreground RUN already waited.
        any_background = any(st.get('background') for st in normalized)
        if sync and normalized and not normalized[-1]['sync'] and not any_background:
            with _timed(profile, "final_sync_s"):
                self.sync()
                result = self._current_outputs(out_specs)
        elif result is None:
            with _timed(profile, "current_outputs_s"):
                result = self._current_outputs(out_specs)
        if profile is not None:
            profile["steps"] = step_profiles[:16] if step_profiles else []
            profile["total_s"] = round(time.monotonic() - profile_t0, 4)
        return result[0] if len(result) == 1 else result

    # The launch tape replays resolved request bytes, skipping normalization,
    # layout and param packing on repeated runs of a plan.

    def tape_start(self):
        """Record the worker requests of the next launch."""
        self._wire_tape = []
        self._wire_tape_seq0 = getattr(self, '_wire_seq', 0)

    def tape_stop(self):
        """The tape since tape_start, or None when not replayable (a queued,
        timed or background launch, fd passing, or any unrecorded request)."""
        tape = getattr(self, '_wire_tape', None)
        self._wire_tape = None
        if tape is None:
            return None
        seen = getattr(self, '_wire_seq', 0) - self._wire_tape_seq0
        if any(e is None for e in tape) or seen != len(tape):
            return None
        return tape

    def replay_tape(self, tape, *, skip_sync=False, before_run=None):
        """Re-send a tape's requests -> ``[(ordinal, step, {name: bytes})]`` of
        module-global reads, also set as ``last_global_reads`` like run_steps.
        ``skip_sync`` drops SYNCs, which are bare round trips without a
        background step. ``before_run()`` precedes each RUN (a per-step tape's
        input refresh)."""
        if not self._persistent_setup:
            raise RuntimeError("Cannot replay a tape without prior SETUP")
        by_step = []
        self.last_global_reads = {}
        ordinal = 0
        for e in tape:
            if e[0] == "sync":
                if not skip_sync:
                    self.sync()
                continue
            _, step, step_info, cfg, extra, read_total, read_names = e
            if before_run is not None:
                before_run()
            if getattr(self, "gpu_count", 1) > 1 and self._replicate_pending:
                from ._worker_proto import _replicate_cfg
                cfg = _replicate_cfg(cfg)
                self._replicate_pending = False
            note_unreported(self)          # until the RUN's reply reports it
            read_bytes = b""
            try:
                if read_total:
                    status, elapsed_ms, read_bytes = self._worker_send_recv(
                        cfg, extra_data=extra, recv_extra=read_total)
                else:
                    status, elapsed_ms = self._worker_send_recv(
                        cfg, extra_data=extra)
                if status != 0:
                    self._handle_worker_status_error(
                        status, "Kernel execution failed in worker")
            except Exception as exc:
                _tag_launch(exc, step, step_info)
                raise
            count_kernel_report(self, elapsed_ms)    # a tape holds synchronous RUNs only
            self._launch_ms = 0.0
            reads = {}
            if read_total:
                reads = _split_global_reads(read_bytes, read_names)
                self.last_global_reads.update(reads)
                by_step.append((ordinal, step, reads))
            self._last_global_reads = reads
            ordinal += 1
        self.last_global_reads_by_step = [(st, rd) for _, st, rd in by_step]
        return by_step

    def _prepare_bench_launchers(self, step_plans, inputs=(), *, warmup=0,
                                 n=None, out_dtype=None, output_context=None,
                                 output_vars=None, profile=None,
                                 refresh_inputs=False, reset_outputs=None,
                                 warmup_times=None, pre_steps=None):
        """Normalize and compile every plan into one maximum-size layout; warmup
        launches refresh inputs and reset outputs outside the events.
        ``warmup_times``, a list, gains each warmup launch's GPU time in ms, in
        launch order; None leaves the warmups untimed. ``pre_steps``
        (benchmark.pre_steps, resolved) share the layout, run before every warmup
        launch, outside its events, and ride each launcher as ``pre_launch``."""
        plans = list(step_plans) + ([pre_steps] if pre_steps else [])
        inputs_r, out_specs, prepped, max_scratch_mib = _prepare_plans(
            self, plans, inputs, profile, n=n, out_dtype=out_dtype,
            output_context=output_context, output_vars=output_vars)

        if reset_outputs is not None and self.gpu_count > 1:
            reset_original = reset_outputs
            def reset_outputs():
                reset_original()
                self._replicate_pending = True

        def _launcher(normalized):
            def _launch_once(first_clear=True):
                # when the prep already cleared step 0, the timed RUN must not clear after its sweep
                for k, step in enumerate(normalized):
                    self._select_kernel(step['kernel_index'])
                    self._run_persistent(
                        out_specs, step['n'], grid=step['grid'],
                        block=step['block'], smem=step['smem'],
                        params=step['params'], sync=False,
                        clear_outputs=step['clear_outputs'] and (first_clear or k > 0),
                        poison_clear=step['poison_clear'],
                        cooperative=step['cooperative'], want_outputs=False)
            _launch_once.first_clear = (bool(normalized[0]['clear_outputs']),
                                        bool(normalized[0]['poison_clear']))
            # phased timing hands these normalized steps to the worker's PHASED request
            _launch_once.steps = normalized
            if inputs_r and refresh_inputs:
                # the refresh waits for its own copies before the sample's L2 prep
                _launch_once.refresh_inputs = (
                    lambda: self.refresh_inputs(inputs_r))
            _launch_once.reset_outputs = reset_outputs
            if inputs_r:
                # warm timing restores inputs after the untimed launch, so it reads the checked bytes
                _launch_once.restore_inputs = lambda: self._ensure_persistent_layout(
                    list(inputs_r), out_specs, prepped[0][0]['n'],
                    scratch_mib=max_scratch_mib)
            return _launch_once

        launchers = [_launcher(p) for p in prepped]
        pre_launch = _counted(launchers.pop()) if pre_steps else None
        with _timed(profile, "warmup_s"):
            for launch_once in launchers:
                launch_once.pre_launch = pre_launch
                refresh = getattr(launch_once, "refresh_inputs", None)
                for _ in range(max(0, warmup)):
                    if reset_outputs is not None:
                        reset_outputs()
                    if refresh is not None:
                        refresh()
                    if pre_launch is not None:
                        pre_launch(first_clear=False)
                    if warmup_times is None:
                        launch_once()
                        self.sync()
                    else:
                        self.start_timing()
                        launch_once()
                        warmup_times.append(self.end_timing(sync=True))
        return launchers

    def _bench_timed_loop(self, launch_once, *, iters, benchtime,
                          l2_flush, l2_flush_per_iter, wall_time,
                          l2_dirty=False, profile=None, l2_read_only=None,
                          warm=False, launches=1, check=None, power=None,
                          after_sample=None, after_samples=None, before_timed=None):
        """The one timing policy for single and step benchmarks.

        Preparation runs outside the events: memset/read prep leaves clean
        unreachable lines, dirty mode sweeps evict_last before its memset
       , warm runs the plan first and restores the start state. N
        chained launches share one event pair (time / N) and skip the reset
        between them; chaining divides the 2.05 us completion tick of an RTX
        PRO 6000. ``check`` adds one checked launch after the samples. ``power``
        and ``after_sample`` cover the timed samples only, outside the budget.
        ``after_samples(samples, launches)`` runs once after the last timed sample,
        before the check launch, on the outputs the last timed launch left.
        ``before_timed`` (benchmark.pre_steps' launcher) is queued on the worker's
        stream after the prep and any warm launch, right before each sample's start
        event, the check launch's included."""
        launches = int(launches)
        if launches < 1:
            raise ValueError(f"launches must be >= 1, got {launches}")
        if l2_read_only and l2_dirty:
            raise ValueError("l2_dirty and l2_read_only cannot both be true")
        l2_flush_kw = {"clean_only": True} if l2_read_only else {}
        if l2_flush:
            with _timed(profile, "initial_l2_flush_s"):
                self.l2_flush(count=l2_flush, clean=not l2_dirty, **l2_flush_kw)

        # The output clear moves into the prep, before its sweep: dirty zero lines
        # cost 17% on a 128 MiB B300 copy. Restores also precede the prep, so the
        # sweep evicts their writes.
        refresh = getattr(launch_once, "refresh_inputs", None)
        restore = getattr(launch_once, "restore_inputs", None) if warm else None
        reset = getattr(launch_once, "reset_outputs", None)
        clear_spec = getattr(launch_once, "first_clear", None)
        move_clear = bool(clear_spec and clear_spec[0] and l2_flush_per_iter
                          and not l2_dirty)
        clear_kw = ({"clear_outputs": True, "poison_outputs": clear_spec[1]}
                    if move_clear else {})
        # the warm launch takes the prep's clear; then the timed launch clears its own
        warm_kw = {"first_clear": False} if move_clear else {}
        timed_kw = {} if warm else warm_kw

        wall_times = []
        raw_ms = []            # each event pair's time, before the / N
        acc = {"l2_flush_s": 0.0, "warm_launch_s": 0.0, "timed_launch_s": 0.0}

        def _sample(n_launch, prepare=None):
            # the check restores the start state before warm and timed launches
            if reset is not None and (prepare is None or warm):
                reset()               # before the prep: its sweep evicts it
            if prepare is not None and not warm:
                prepare()             # before the prep: its sweep evicts it
            if refresh is not None:
                refresh()
            if l2_flush_per_iter:
                t0 = time.monotonic()
                self.l2_flush(count=l2_flush_per_iter, clean=not l2_dirty, **l2_flush_kw, **clear_kw)
                acc["l2_flush_s"] += time.monotonic() - t0
            if warm:
                t0 = time.monotonic()
                launch_once(**warm_kw)
                if restore is not None or prepare is not None \
                        or reset is not None:
                    # the queued warm launch's late writes would corrupt the timed start state
                    self.sync()
                if restore is not None:
                    restore()
                if reset is not None and prepare is None:
                    reset()           # the start state, after the warm run
                acc["warm_launch_s"] += time.monotonic() - t0
                if prepare is not None:
                    prepare()         # the start state, after the warm run
            if before_timed is not None:
                before_timed(first_clear=False)
            if wall_time:
                self.sync()
                t0 = time.monotonic()
            self.start_timing()
            t_launch = time.monotonic()
            launch_once(**timed_kw)
            for _ in range(n_launch - 1):
                # a chained sample shares one event pair and keeps the previous output
                launch_once(first_clear=False)
            elapsed = self.end_timing(sync=True)
            acc["timed_launch_s"] += time.monotonic() - t_launch
            wall = ((time.monotonic() - t0) * 1000 / n_launch
                    if wall_time else None)
            return elapsed, wall

        if power is not None:
            try:
                power.start()
            except Exception:                       # noqa: BLE001 — advisory
                power = None   # its report says it never ran; timing goes on
        t_wall_start = time.monotonic()
        checks_s = 0.0            # after_sample's time, outside the budget
        i = 0
        try:
            while True:
                elapsed, wall = _sample(launches)
                raw_ms.append(elapsed)
                if wall_time:
                    wall_times.append(wall)
                if after_sample is not None:
                    # outside events and budget, so picked samples do not change the count
                    t_after = time.monotonic()
                    after_sample(i)
                    checks_s += time.monotonic() - t_after
                i += 1
                if iters is not None and i >= iters:
                    break
                if benchtime is not None and (time.monotonic() - t_wall_start
                                              - checks_s) >= benchtime:
                    break
        finally:
            if power is not None:
                with contextlib.suppress(Exception):  # advisory: a sampler that fails to stop
                    power.stop()
        gpu_times = [elapsed / launches for elapsed in raw_ms]
        self._bench_raw_ms = raw_ms
        if after_samples is not None:
            after_samples(i, launches)
        if check is not None:
            with _timed(profile, "check_launch_s"):
                check["ms"], _wall = _sample(1, prepare=check["prepare"])
        if profile is not None:
            profile["timed_iters"] = i
            profile["timed_loop_s"] = round(time.monotonic() - t_wall_start, 4)
            profile["timed_l2_flush_s"] = round(acc["l2_flush_s"], 4)
            if warm:
                profile["timed_warm_launch_s"] = round(acc["warm_launch_s"], 4)
            profile["timed_launch_wall_s"] = round(acc["timed_launch_s"], 4)
            profile["gpu_ms_sum"] = round(sum(float(x) for x in gpu_times), 4)
        return gpu_times, wall_times

    def benchmark_steps(self, steps, *inputs, warmup=10, iters=100, n=None,
                        out_dtype=None, l2_flush=1, l2_flush_per_iter=1,
                        l2_dirty=False, wall_time=False, benchtime=None,
                        output_context=None, output_vars=None, profile=None,
                        include_samples=False, l2_read_only=None, l2_mode=None,
                        l2_start=None, launches=1, launch_window_us=None,
                        check=None, refresh_inputs=False, reset_outputs=None,
                        power=None, after_sample=None, after_samples=None,
                        pre_steps=None):
        """Benchmark a multi-kernel launch plan.

        ``l2_start`` (full-clean default, full-dirty, warm, none) is the L2
        state every timed launch starts from; warm runs the plan once, untimed,
        before each. ``launches`` is per sample, an int or "auto" (two pilots
        aim one sample at ``launch_window_us``). ``refresh_inputs`` re-stages
        inputs before every warmup launch and sample, so a plan that writes an
        input is timed from the bytes it was checked on; ``reset_outputs``
        restores outputs likewise. ``check``, ``power``, ``after_sample`` and
        ``after_samples`` are _bench_timed_loop's. ``pre_steps`` (resolved steps,
        benchmark.pre_steps) run before every timed launch, outside the events."""
        l2_flush, l2_flush_per_iter, l2_dirty, l2_read_only, warm = _bench_l2(
            l2_start, l2_mode, l2_dirty, l2_read_only, l2_flush,
            l2_flush_per_iter)
        if iters is None and benchtime is None:
            iters = 100
        if pre_steps:
            # the payload's rules (_run_bench_spec, _run_launch) for a direct caller too: the
            # launches of a sample run back to back, and a clearing first step would wipe what
            # the pre-steps wrote
            if launches not in (1, "auto"):
                raise ValueError("pre_steps run before each timed launch: give launches 1")
            launches = 1
            if steps and steps[0].get("clear_outputs", True):
                raise ValueError("pre_steps: the plan's first step clears the outputs, which "
                                 "would wipe what the pre-steps wrote: give it clear_outputs false")
            if any(st.get("clear_outputs") or st.get("globals") or st.get("globals_ops")
                   for st in pre_steps):
                raise ValueError("pre_steps clear no output and carry no globals ops, which the "
                                 "benchmark's launchers never send")
        profile_t0 = time.monotonic()
        # the samples ask for every launch's time, the warmups' included
        warmup_ms = [] if include_samples else None
        (_launch_once,) = self._prepare_bench_launchers(
            [steps], inputs, warmup=warmup, n=n, out_dtype=out_dtype,
            output_context=output_context, output_vars=output_vars,
            profile=profile, refresh_inputs=refresh_inputs,
            reset_outputs=reset_outputs, warmup_times=warmup_ms, pre_steps=pre_steps)
        loop_kw = dict(l2_flush=l2_flush, l2_flush_per_iter=l2_flush_per_iter,
                       l2_dirty=l2_dirty, l2_read_only=l2_read_only, warm=warm,
                       before_timed=getattr(_launch_once, "pre_launch", None))
        auto = None
        if launches == "auto":
            launches, auto = self._auto_launches(
                _launch_once, len(steps), loop_kw,
                window_us=launch_window_us or BENCH_LAUNCH_WINDOW_US)
        pre_launch = getattr(_launch_once, "pre_launch", None)
        pre_before = pre_launch.count if pre_launch is not None else 0

        gpu_times, wall_times = self._bench_timed_loop(
            _launch_once, iters=iters, benchtime=benchtime,
            wall_time=wall_time, profile=profile, launches=launches,
            check=check, power=power, after_sample=after_sample,
            after_samples=after_samples, **loop_kw)
        if profile is not None:
            profile["total_s"] = round(time.monotonic() - profile_t0, 4)
        result = _format_bench_result(gpu_times, wall_times, wall_time,
                                      include_samples=include_samples)
        if warmup_ms is not None and result:
            result["warmup_samples_ms"] = warmup_ms
        _bench_timer_report(result, getattr(self, "_bench_raw_ms", []),
                            launches, auto)
        if check is not None and "ms" in check:
            result["check_launch_us"] = check["ms"] * 1000.0
        if pre_launch is not None and result:
            # every warmup launch, timed sample and check launch ran them once; the timed ones
            # (the samples and the check launch) apart, which the echo rule holds to iters
            result["pre_steps_launches"] = pre_launch.count
            result["pre_steps_timed"] = pre_launch.count - pre_before
        return _bench_l2_report(result, l2_flush=l2_flush,
                                l2_flush_per_iter=l2_flush_per_iter,
                                l2_dirty=l2_dirty, l2_read_only=l2_read_only,
                                warm=warm)

    def _auto_launches(self, launch_once, n_steps, loop_kw, *, window_us):
        """Pilots -> (N, report): three single launches, then two at the
        suggested chain; at most BENCH_MAX_LAUNCH_RUNS RUNs per sample."""
        from kerneltools.ab_verdict import median_of
        cap = max(1, BENCH_MAX_LAUNCH_RUNS // max(1, int(n_steps)))
        one, _ = self._bench_timed_loop(launch_once, iters=3, benchtime=None,
                                        wall_time=False, launches=1, **loop_kw)
        t1 = median_of(sorted(one)) * 1000.0
        rep = {"window_us": float(window_us), "pilot_one_launch_us": t1}
        if t1 >= window_us:
            rep["why"] = "one launch already spans the window"
            return 1, rep
        n1 = min(cap, max(2, math.ceil(window_us / max(t1, 1e-3))))
        chain, _ = self._bench_timed_loop(launch_once, iters=2, benchtime=None,
                                          wall_time=False, launches=n1,
                                          **loop_kw)
        tc = median_of(sorted(chain)) * 1000.0
        n = min(cap, max(1, math.ceil(window_us / max(tc, 1e-3))))
        rep.update(pilot_chain_launches=n1, pilot_chain_per_launch_us=tc)
        if n == cap and n * tc < window_us:
            rep["capped"] = (f"{cap} launches per sample (at most "
                             f"{BENCH_MAX_LAUNCH_RUNS} worker RUNs); a sample "
                             f"spans ~{n * tc:.0f} us")
        return n, rep

    def benchmark(self, *inputs, warmup=10, iters=100, n=None,
                  l2_flush=1, l2_flush_per_iter=1, l2_dirty=False,
                  wall_time=False, benchtime=None, l2_read_only=None, l2_mode=None,
                  l2_start=None, clear_outputs=True, time_launch=False, cooperative=False,
                  grid=None, block=None, smem=None, out_dtype=None, params=None,
                  extra_params=None):
        """Benchmark via worker-side CUDA events -> {min,max,mean,median}_{ms,us}
        (plus wall_* with ``wall_time``), ``l2_start`` and ``l2_mode``.

        ``l2_start`` is the L2 state every timed launch starts from: full-clean
        (default), full-dirty, warm (one untimed launch right before each timed
        one, then inputs re-copied and outputs cleared; kbox_help('l2_start'))
        or none. ``l2_mode`` spells the preparation instead; give one. The
        launch keywords are _launch_active's."""
        l2_flush, l2_flush_per_iter, l2_dirty, l2_read_only, warm = _bench_l2(
            l2_start, l2_mode, l2_dirty, l2_read_only, l2_flush,
            l2_flush_per_iter)
        if warm and time_launch:
            # TIME_LAUNCH would record the warm launches too
            raise ValueError("time_launch cannot be combined with l2_start "
                             "'warm': it would time the warm launch too")
        self._require_one_kernel("benchmark_steps")
        if warmup is not None and warmup < 0:
            raise ValueError(
                f"benchmark warmup must be >= 0, got {warmup!r}")
        if iters is not None and iters <= 0:
            raise ValueError(
                f"benchmark iters must be > 0 (or None for benchtime-only), "
                f"got {iters!r}")
        if benchtime is not None and benchtime <= 0:
            raise ValueError(
                f"benchmark benchtime must be > 0 seconds (or None for "
                f"iters-only), got {benchtime!r}")
        # Compile and bind before any prep; the input refresh precedes the prep
        # and waits for its copies, so no dirty input lines sit between sweep and launch.
        inputs_r, out_specs, n_r, grid, block, smem, params = self._resolve_inputs_and_outputs(
            inputs, n=n, out_dtype=out_dtype, grid=grid, block=block, smem=smem, params=params,
            extra_params=extra_params)
        self._recompile_cubin(input_tensors=list(inputs_r),
                              out_specs=out_specs, params=params)
        self._ensure_persistent_layout(list(inputs_r), out_specs, n_r)

        def _refresh_inputs():
            self._ensure_persistent_layout(list(inputs_r), out_specs, n_r)

        def _launch(first_clear=True):
            # the timed loop cleared outputs inside its prep, before the sweep
            self._run_persistent(
                out_specs, n_r, grid, block, smem, params=params, sync=False,
                clear_outputs=bool(clear_outputs) and first_clear,
                time_launch=time_launch, cooperative=bool(cooperative),
                want_outputs=False)
        _launch.first_clear = (bool(clear_outputs), False)
        _launch.refresh_inputs = _refresh_inputs
        _launch.restore_inputs = _refresh_inputs      # after a warm launch

        for _ in range(warmup):
            _launch()
        self.sync()
        gpu_times, wall_times = self._bench_timed_loop(
            _launch,
            iters=iters, benchtime=benchtime, l2_flush=l2_flush,
            l2_flush_per_iter=l2_flush_per_iter, wall_time=wall_time,
            l2_dirty=l2_dirty, l2_read_only=l2_read_only, warm=warm)
        result = _format_bench_result(gpu_times, wall_times, wall_time)
        return _bench_l2_report(result, l2_flush=l2_flush,
                                l2_flush_per_iter=l2_flush_per_iter,
                                l2_dirty=l2_dirty, l2_read_only=l2_read_only,
                                warm=warm)
