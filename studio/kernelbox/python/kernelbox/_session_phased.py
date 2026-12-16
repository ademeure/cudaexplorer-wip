"""KernelSession's two worker calls for phased timing (protocol v11, docs/design/PHASED_TIMING.md
§6.2): ``_phased_load`` and ``_phased_run``, plus facade re-exports from ``_phased_stats``,
``_phased_hooks``, and ``_phased_runner``."""
from __future__ import annotations

import math
import socket
import time

from ._bench_format import WorkerTimeoutError
from ._phased_hooks import (  # noqa: F401
    BASELINE_TAKE_S, BASELINE_WAIT_S, EDGE_WAIT_S, QUIET_SLOW_SAMPLES, SETTLE_CHECK_S,
    SLOW_CADENCE_S, _BASELINES, _DevHooks, _cadence_s, _edge_still_busy, _fresh_allowed_s,
    _lowered_baseline, _newest_driver_t, _phased_baseline, _phased_pre, _quiet, _settle_now,
    _stale_s,
)
from ._phased_runner import (  # noqa: F401
    PILOT_MAX_DOUBLINGS, PILOT_MIN_MS, POOL_WAIT_S, _phased_load_modules, _phased_pilot,
    benchmark_phased,
)
from ._phased_stats import (  # noqa: F401
    GT_DRIFT_MAX_PPM, GT_STEP_BOUND_SHARE, TRAILING_SPACING_US, PhasedRefused, _QUIET,
    _checksum, _clocks_locked, _counter_window, _counter_word, _flat_power, _host_s,
    _idle_end_ns, _late_markers, _phase, _phased_block, _quantile, _raw_extra, _shared,
    _side_intervals, _sm_clock_of, _starvation, event_timer, fit_point_err_ns, float_step_us,
    globaltimer_step, gt_step_bound_us, interval_resolution_us, phased_classic, phased_counts,
    phased_intervals, side_marker_block, side_marker_times, start_event_time,
    start_gap_bound_us, usable_fit, window_cleared,
)
from ._run_bench_spec import DEV_KEY, DEV_KEYS, check_dev  # noqa: F401
from ._session_bench import _tag_launch
from ._worker_ipc import PREEMPT_EVENT, _fnv1a, _ipc_send_all, _receive_exact
from ._worker_proto import (
    _PHASED_REC_ERROR, _PHASED_REC_FINAL, _PHASED_REC_PROGRESS, _PHASED_REC_RESET_DONE,
    _WORKER_FLAG_COOPERATIVE, _WORKER_FLAG_KERNEL_PARAMS, _WORKER_FLAG_NO_MEMSET,
    _WORKER_FLAG_PASS_SCRATCH, _WORKER_FLAG_POISON_CLEAR, _WORKER_LOAD_MAX_FUNCS,
    _WORKER_MAX_FUNC_NAME_LEN, _WORKER_REQ_PHASED, PhasedReplyError, _name_bytes,
    _pack_load_request, _pack_phased_idle, _pack_phased_request, _pack_phased_stall,
    _pack_phased_step, _pack_worker_cfg, _parse_load_states, _parse_phased_error,
    _parse_phased_final, _parse_phased_progress, _parse_phased_reset_done, _phased_record_header,
)

#: calibration markers run before and again after the measured phase when caller names none
PHASED_DEFAULT_MARKERS = 8
#: how far the worker's own PHASED deadline sits past the parent's
PHASED_WORKER_MARGIN_MS = 1000
#: while trailing events complete, the worker sends a record at least this often
PHASED_RECORD_CADENCE_S = 0.25
PHASED_CADENCE_MARGIN_S = 0.25

# the step fields a failed launch's exception carries, as run_steps tags them
_LAUNCH_STEP_KEYS = ("kernel_index", "grid", "block", "smem", "n", "cooperative")


def _read_phased_record(sock, budget_s):
    """One reply record -> ``(type, payload)``, held to ``budget_s`` seconds from now."""
    deadline = None if budget_s is None else time.monotonic() + budget_s
    if deadline is None:
        sock.settimeout(None)
    event = PREEMPT_EVENT.get()
    rtype, length = _phased_record_header(_receive_exact(sock, 8, event=event, deadline=deadline))
    return rtype, (_receive_exact(sock, length, event=event, deadline=deadline)
                   if length else b"")


def _reset_words(error):
    """The worker's context reset for an error message."""
    if error.get("reset_lost_s") is not None:
        return (f" [the worker's context reset outlasted its {error['reset_lost_s']:.3f} s "
                "deadline, so the worker was stopped by its pid]")
    if error.get("reset_closed"):
        return (" [the worker closed its socket inside its context reset, so it was stopped by "
                "its pid]")
    ms = error.get("reset_ms")
    if ms is None:
        return ""
    if error.get("reset_failed"):
        return f" [the worker's context reset failed after {ms:g} ms, so the worker was stopped]"
    return f" [the worker's context reset took {ms:g} ms]"


def _check_final_echo(final, asked):
    """Refuse a FINAL that does not echo the request it answers."""
    wrong = [f"{k} {final.get(k)!r} for {v!r}" for k, v in asked.items() if final.get(k) != v]
    if wrong:
        raise PhasedReplyError("PHASED FINAL does not echo its request: " + ", ".join(wrong))


def _load_batches(names) -> list:
    """``names`` split into LOAD requests within the worker's caps."""
    batches, cur, size = [], [], 0
    for name in names:
        need = len(_name_bytes(name, "LOAD function")) + 1
        if need > _WORKER_MAX_FUNC_NAME_LEN:
            raise ValueError(
                f"LOAD cannot take the function name {name[:60]!r}... ({need - 1} bytes): with "
                f"its NUL it passes the worker's {_WORKER_MAX_FUNC_NAME_LEN}-byte LOAD name "
                "table, although RUN takes it")
        if cur and (len(cur) == _WORKER_LOAD_MAX_FUNCS or size + need > _WORKER_MAX_FUNC_NAME_LEN):
            batches.append(cur)
            cur, size = [], 0
        cur.append(name)
        size += need
    if cur:
        batches.append(cur)
    return batches


class _PhasedMixin:
    """LOAD and PHASED, the worker requests of phased timing."""

    def _phased_load(self, cubin, func_names):
        """LOAD ``cubin`` into the worker's module cache and force its code to load."""
        names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in func_names]
        states, load_ms = {}, 0.0
        for batch in _load_batches(names):
            cfg, extra = _pack_load_request(cubin, batch, timeout_ms=self._worker_timeout_ms())
            status, ms, raw = self._worker_send_recv(cfg, extra_data=extra,
                                                     recv_extra=4 * len(batch))
            got = _parse_load_states(raw, batch)
            states.update(got)
            load_ms += float(ms)
            if status != 0:
                failed = {n: s for n, s in got.items() if s not in ("loaded", "unloaded")}
                self._handle_worker_status_error(
                    status, f"Worker LOAD failed for {failed or 'the module'}")
        cubin_hash = _fnv1a(bytes(cubin))
        self._sender_cache.insert(cubin_hash)
        return {"cubin_hash": cubin_hash, "states": states,
                "loaded": {n: s == "loaded" for n, s in states.items()},
                "load_ms": load_ms}

    @staticmethod
    def _phased_reset_done(sock, error, budget_s) -> bool:
        """Read RESET_DONE after an ERROR with context reset -> whether worker is reusable."""
        try:
            rtype, body = _read_phased_record(sock, budget_s)
        except socket.timeout:
            error["reset_lost_s"] = budget_s
            return False
        except ConnectionError:
            error["reset_closed"] = True
            return False
        if rtype != _PHASED_REC_RESET_DONE:
            raise PhasedReplyError(f"PHASED ERROR with a context reset was followed by a record "
                                   f"of type {rtype}, not RESET_DONE")
        done = _parse_phased_reset_done(body)
        error["reset_ms"] = done["reset_ms"]
        if not done["ok"]:
            error["reset_failed"] = True
        return done["ok"]

    def _phased_idle_step(self, cubin_hash, mode, ms, *, num_sms=None, max_ms=None):
        """Build the idle step descriptor for a PHASED request."""
        from kerneltools import gpu_state
        from .safe_eval import SafeEvalError, safe_eval_int
        spec = (gpu_state.launch(mode, ms) if max_ms is None
                else gpu_state.launch(mode, ms, max_ms=int(max_ms)))
        ctx = {} if num_sms is None else {"num_sms": int(num_sms)}
        try:
            grid = tuple(safe_eval_int(g, ctx) for g in spec["grid"])
        except SafeEvalError as e:
            raise ValueError(f"the {mode} idle kernel's grid {spec['grid']!r} needs num_sms: "
                             f"{e}") from None
        dur_ns, win_ns, mode_code, sink = (int(p["value"]) for p in spec["params"])
        return {"func_hash": int(cubin_hash), "func_name": gpu_state.STATE_KERNEL,
                "mode": mode_code, "grid": grid, "block": tuple(spec["block"]),
                "dur_ns": dur_ns, "win_ns": win_ns, "sink": sink}

    def _phased_steps(self, steps):
        """Pack normalized plan steps into PHASED step records."""
        from .dev import _grid_for_params
        records = []
        for i, step in enumerate(steps):
            if step.get('globals') or step.get('background'):
                raise ValueError(
                    f"step {i}: phased timing cannot run a step with module-global operations or "
                    "background: true, as no benchmark can")
            self._select_kernel(step['kernel_index'])
            cooperative = bool(step.get('cooperative'))
            if cooperative and self._triton_mode:
                raise ValueError(
                    f"step {i}: cooperative=True is not supported for Triton kernels, which "
                    "launch through the param-buffer ABI the driver refuses for cooperative "
                    "launches")
            block, smem = step['block'], step['smem']
            if self._triton_mode:
                if block is None or block == 0:
                    block = self._triton_num_warps * 32
                if smem is None or smem == 0:
                    smem = self._triton_shared
            grid_block = self._pack_grid_block(step['grid'], block)
            params = step['params']
            param_buf, kernel_params = b'', False
            if params is not None or self.gpu_count > 1:
                self._run_n = step['n']
                param_buf, kernel_params = self._pack_params(params, cooperative)
                grid_block = _grid_for_params(step['n'], grid_block)
            flags = 0
            if not step['clear_outputs']:
                flags |= _WORKER_FLAG_NO_MEMSET
            elif step.get('poison_clear'):
                flags |= _WORKER_FLAG_POISON_CLEAR
            if cooperative:
                flags |= _WORKER_FLAG_COOPERATIVE
            if kernel_params:
                flags |= _WORKER_FLAG_KERNEL_PARAMS
            if self._kernel_scratch_mib > 0 and params is None:
                flags |= _WORKER_FLAG_PASS_SCRATCH
            triton_scratch = self._triton_global_scratch_size + self._triton_profile_scratch_size
            cubin_hash = self._active_cubin_hash()
            if not self._sender_cache.contains(cubin_hash):
                raise RuntimeError(
                    f"step {i}: its cubin (hash {cubin_hash:016x}) is not in the worker's module "
                    "cache; LOAD it with _phased_load, or run the plan once, before PHASED")
            records.append(_pack_phased_step(
                func_hash=cubin_hash, func_name=self.func_name, params=param_buf,
                grid=grid_block[:3], block=grid_block[3:], smem=smem or 0, flags=flags,
                n=int(step['n']),
                scratch_zero_offset=self._triton_scratch_offset if triton_scratch > 0 else 0,
                scratch_zero_bytes=triton_scratch))
        return records

    def _phased_run(self, steps, *, launches_per_interval, intervals, trailing_every, pilot_s,
                    markers=PHASED_DEFAULT_MARKERS, idle=None, sampled_queries=False,
                    on_progress=None, stall=None, hold_s=0.0, boundary="event"):
        """Run one phased measurement in the worker and return the FINAL record."""
        self._refuse_if_poisoned()
        if not self._persistent_setup:
            raise RuntimeError("PHASED needs a bound layout: run or bind the plan first")
        pilot_s = float(pilot_s)
        if not pilot_s >= 0.0:
            raise ValueError(f"pilot_s must be a time of 0 s or more, not {pilot_s!r}")
        if boundary not in ("event", "side_marker"):
            raise ValueError(f"boundary must be \"event\" or \"side_marker\", not {boundary!r}")
        records = self._phased_steps(steps)
        idle_s = 0.0
        idle_rec = None
        if idle is not None:
            idle_rec = _pack_phased_idle(**idle)
            idle_s = int(idle["dur_ns"]) / 1e9
        stall_rec = None
        stall_s = 0.0
        if stall is not None:
            stall_rec = _pack_phased_stall(**stall)
            stall_s = max(int(stall.get("stall_ns", 0)), int(stall.get("max_ns", 0))) / 1e9
        hold_s = max(0.0, float(hold_s or 0.0))
        payload = _pack_phased_request(
            records, intervals=intervals, launches_per_interval=launches_per_interval,
            trailing_every=trailing_every, markers=markers, pilot_ns=round(pilot_s * 1e9),
            sampled_queries=sampled_queries, idle=idle_rec, stall=stall_rec,
            side_markers=boundary == "side_marker")
        echo = {"intervals": intervals, "launches_per_interval": launches_per_interval,
                "steps": len(records), "trailing_every": trailing_every, "markers": markers,
                "query_mode": "sampled_queries" if sampled_queries else "every_launch",
                "idle": idle is not None, "boundary": boundary}
        worker_ms = self._worker_timeout_ms()
        if worker_ms:
            worker_ms = min(worker_ms + PHASED_WORKER_MARGIN_MS + math.ceil(hold_s * 1e3),
                            0xFFFFFFFF)
        cfg = _pack_worker_cfg(_WORKER_REQ_PHASED, timeout_ms=worker_ms,
                               param_buffer_len=len(payload))
        if self._recv_queue:
            self._check_worker_results(
                self.flush(), "Worker request failed while draining the queue")
        self._settle_copybacks()
        self._wire_seq = getattr(self, '_wire_seq', 0) + 1
        self._ensure_connection()
        sock = self._sock
        restore_timeout = sock.gettimeout()
        watchdog = float(self._timeout or 0.0)
        final = error = None
        seen = 0
        longest_gap_ns = 0
        finished = False
        budget = None
        try:
            with self._worker_round_trip():
                _ipc_send_all(sock, cfg)
                _ipc_send_all(sock, payload)
                sent_ns = last_ns = time.monotonic_ns()
                while final is None and error is None:
                    budget = None
                    if watchdog > 0:
                        budget = (max(watchdog, PHASED_RECORD_CADENCE_S + PHASED_CADENCE_MARGIN_S)
                                  + pilot_s + stall_s + (idle_s if seen == 0 else 0.0))
                    rtype, body = _read_phased_record(sock, budget)
                    now_ns = time.monotonic_ns()
                    if seen:
                        longest_gap_ns = max(longest_gap_ns, now_ns - last_ns)
                    seen += 1
                    last_ns = now_ns
                    if rtype == _PHASED_REC_PROGRESS:
                        record = _parse_phased_progress(body)
                        if on_progress is not None:
                            on_progress(record)
                    elif rtype == _PHASED_REC_FINAL:
                        final = _parse_phased_final(body)
                        _check_final_echo(final, echo)
                        if (final["stall"] is not None) != (stall is not None):
                            raise PhasedReplyError(
                                "PHASED FINAL does not echo its request: a dev stall was "
                                + ("asked and not echoed" if stall is not None
                                   else "echoed and not asked"))
                    elif rtype == _PHASED_REC_ERROR:
                        error = _parse_phased_error(body)
                    else:
                        raise PhasedReplyError(f"PHASED reply record of type {rtype} before its "
                                               "FINAL or ERROR")
                if error is not None and error["context_reset"] and error["reason"] != "timeout":
                    finished = self._phased_reset_done(sock, error, (
                        None if watchdog <= 0 else
                        max(watchdog, PHASED_RECORD_CADENCE_S + PHASED_CADENCE_MARGIN_S)
                        + idle_s + intervals * launches_per_interval * pilot_s + stall_s))
                else:
                    finished = True
        except WorkerTimeoutError as exc:
            if budget is None:
                raise
            raise WorkerTimeoutError(
                f"{exc} No PHASED record came within its {budget:.3f} s deadline: the "
                f"{watchdog:g} s watchdog (at least the worker's {PHASED_RECORD_CADENCE_S:g} s "
                f"record cadence plus {PHASED_CADENCE_MARGIN_S:g} s), plus the pilot's "
                f"{pilot_s * 1e3:.3f} ms per launch"
                + (f", plus the {idle_s:g} s idle kernel" if seen == 0 and idle_s else "")
                + f", after {seen} records.") from None
        except PhasedReplyError:
            self._fire_error_hook("the worker's PHASED reply was malformed")
            raise
        finally:
            if not finished:
                self._stop_worker(force=True)
            elif self._sock is sock:
                sock.settimeout(restore_timeout)
        if error is not None and error["reason"] == "timeout":
            self._fire_hang_hook("before_kill")
            self._stop_worker(force=True)
            self._fire_hang_hook("after_kill")
            exc = WorkerTimeoutError(
                f"Phased run timed out in the worker ({error['message']}, after "
                f"{error['launch']} launches). Worker has been killed and will respawn on "
                "next call." + _reset_words(error))
            exc.phased_error = error
            raise exc
        if error is not None:
            where = [f"after {error['launch']} launches"]
            if error["step"] is not None:
                where.insert(0, f"step {error['step']}")
            if error["interval"] is not None:
                where.insert(0, f"interval {error['interval']}")
            try:
                self._handle_worker_status_error(
                    1, f"Phased run failed in worker ({error['reason']}): {error['message']} "
                       f"({', '.join(where)})" + _reset_words(error))
            except RuntimeError as exc:
                exc.phased_error = error
                step_i = error["step"]
                if step_i is not None and step_i < len(steps):
                    _tag_launch(exc, step_i,
                                {key: steps[step_i].get(key) for key in _LAUNCH_STEP_KEYS})
                raise
        final["parent"] = {"request_sent_ns": sent_ns, "final_read_ns": last_ns,
                           "records": seen, "longest_record_gap_ns": longest_gap_ns}
        return final
