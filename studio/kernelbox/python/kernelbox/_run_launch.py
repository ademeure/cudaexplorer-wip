"""One run_cubin@1 item on a ready session (``_launch_and_report``), which items
may share a session (``_group_key``), the batch's progress and seed memo, and the
error envelope of a failing item."""
from __future__ import annotations

import base64
import hashlib
import json
import time
import struct
import traceback

from typing import Any

from ._worker_ipc import infra_error_fields
from . import _hang_salvage, _kernel_time, _page_side_run, _run_per_gpu
from ._gpu_verification import _scrubbed_tb_tail
from .launch_plan import validate_plan
from .locality import exec_session_kwargs
from .one_off_eval import _coerce_scratch, _transform_echo_fields
from ._run_buffers import (
    _BatchSeedMemo, _RUN_PAYLOAD_KEYS, _numscope_first_runs, _numscope_snapshot,
    _run_numscope, zero_cuda_tensors,
)
from ._run_returns import (
    _compare_output, _expected_bytes, _normalize_outputs, _output_return,
    _return_policy,
)
from ._run_gpu import _cubin_sm_version, eval_timeout_max_s, gpu_provenance
from ._run_repeat import (
    _bytes_view, _coop_launch_count, _kept_outputs, _numscope_preflight, _plan_launcher,
    _reference_only, _refs_keep, _register_reference, _repeat_judged, _repeat_phase,
    reference_compares,
)
from ._bench_span import check_span_launch
from ._kernel_time import gpu_active_mark, gpu_active_since
from ._run_bench_spec import (
    _fill_arena_slack, _first_launch_from, _keep_seeds, _seeded_outputs,
    normalize_bench_pre_steps, normalize_run_benchmark, normalize_run_warm_steps,
    refuse_bench_combos,
)
from ._run_bench import (
    _attach_bench_l2_note, _benchmark_phase, _bytes_fingerprint,
    _kernel_buffer_bytes, _launched_kernel_names, _role_input_fingerprints,
    _role_input_written_warnings, _sample_rows, _tensor_bytes, _tma_offset_count,
)


def _read_output(torch, i, o, t, *, total_returned, acct):
    """Output ``i``'s result entry and its compare against ``expected`` (None without one) ->
    ``(entry, compare, total_returned)``."""
    seed = o.get("seed")
    if _page_side_run.is_fill(seed):
        # These small tables describe this allocation. A reference can
        # legitimately have different bytes, so check the first launch
        # against its own measurement, even when the caller reads nothing.
        view = _bytes_view(torch, t)
        measured, _ = _page_side_run.resolved_bytes(
            seed, nbytes=view.numel(), label=f"outputs[{i}].seed")
        if view.cpu().numpy().tobytes() != measured:
            raise ValueError(f"outputs[{i}]: the measured {seed['fill']} table "
                             "changed during the first launch")
    entry, total_returned = _output_return(
        torch, t, _return_policy(o), total_returned=total_returned,
        label=f"outputs[{i}].return", acct=acct, spec=o.get("spec"))
    exp_spec = o.get("expected")
    if exp_spec is None:
        return entry, None, total_returned
    if not isinstance(exp_spec, dict):
        raise ValueError(f"outputs[{i}].expected must be a dict")
    exp_raw = _expected_bytes(exp_spec, nbytes=entry["nbytes"],
                              label=f"outputs[{i}].expected")
    cmp = _compare_output(
        torch, t, exp_raw,
        atol=float(exp_spec.get("atol", 1e-5)),
        rtol=float(exp_spec.get("rtol", 1e-5)),
        label=f"outputs[{i}].expected", exp_spec=exp_spec)
    return entry, (cmp, exp_raw), total_returned


def _launch_and_report(torch, session, payload: dict[str, Any], **kw) -> dict[str, Any]:
    """``_launch_report`` with the item's ``launch_attrs`` set around every launch and echoed
    (_launch_attrs.py). A cluster key that no launch could carry fails the item by name. The
    item's ``timings.gpu_active_s`` is the GPU-active time the worker counted for its launches
    between two marks (_kernel_time.gpu_active_mark): kernel execution plus launch latency, about
    10 us a launch on an L4. Null when it is unknown, and absent with KBOX_TIME_SPLIT=0."""
    from . import _launch_attrs
    mark = gpu_active_mark(session)
    with _launch_attrs.applied(session, payload, n_inputs=len(kw["ni"])) as echo:
        result = _launch_report(torch, session, payload, **kw)
    if _kernel_time.TIME_SPLIT_ON:
        kw["timings"]["gpu_active_s"] = gpu_active_since(session, mark)
    if echo is not None:
        result[_launch_attrs.KEY] = echo
        if why := _launch_attrs.unused_cluster_keys(echo):
            result.update(ok=False, error=why, error_type="LaunchAttrsNotApplied")
    return result


def _launch_report(torch, session, payload: dict[str, Any], *,
                   plan: dict, ni, os_, n, per_step: bool,
                   warm_plan: dict | None = None, pre_plan: dict | None = None,
                   outputs_norm: list, bench, seeds: list,
                   seed_echo: list, inputs_transform: list,
                   input_digest: dict | None = None,
                   kernel_provenance, timings: dict, views=None,
                   security_extra: dict | None = None,
                   _seed_resolver=None, _refs=None) -> dict[str, Any]:
    """Launch ``plan`` on a laid-out session and build its run_cubin_result@1.
    Shared by the isolated and grouped paths; the grouped one passes a
    remapped plan, its fixed output ``views`` and ``security_extra``."""
    from ._session_bench import _timed
    from .launch_plan import resolve_plan

    def current():
        return views if views is not None else session._current_outputs(os_)

    # before any launch: the benchmark keys the rest of the item cannot honour
    refuse_bench_combos(payload, outputs_norm)

    # the watchdog salvages these outputs; armed through every launch of the item
    _hang_salvage.arm(
        session, _hang_salvage.normalize_salvage(
            payload.get("salvage"), n_outputs=len(outputs_norm)),
        outputs_norm, os_, views, torch)
    coop_before = _coop_launch_count(session)
    l2_start = payload.get("l2_start")
    l2_state = l2_warm = None
    seeded = _seeded_outputs(outputs_norm, os_)
    # seeded outputs' start bytes: which of them does the plan write?
    seed_fps = None
    if bench is not None and seeded:
        t_fp = time.monotonic()
        cur0 = current()
        seed_fps = {i: _bytes_fingerprint(torch, cur0[i]) for i in seeded}
        timings["bench_seed_fp_s"] = round(time.monotonic() - t_fp, 4)
    # role "input" outputs with a seed: the result warns when the first launch changed them
    role_in_fps = _role_input_fingerprints(torch, outputs_norm, current,
                                           seed_fps, timings)
    # judged on the first launch alone: a repeat puts the seeds back first
    iu_fps0 = {}
    if isinstance(bench, dict) and isinstance(bench.get("inputs_unchanged"),
                                              dict):
        cur_iu = current()
        iu_fps0 = {i: _bytes_fingerprint(torch, cur_iu[i])
                   for i in bench["inputs_unchanged"].get("outputs") or []
                   if isinstance(i, int) and 0 <= i < len(cur_iu)}
    # every GPU's role-input copies, read after the replication and before the first launch
    per_gpu = _run_per_gpu.wanted(payload)
    per_gpu_before: dict = {}
    if per_gpu:
        with _timed(timings, "per_gpu_inputs_s"):
            per_gpu_before = _run_per_gpu.capture_inputs(torch, session, outputs_norm, current(),
                                                          per_gpu)
    with _timed(timings, "run_s"):
        resolved = resolve_plan(plan, session, list(ni), os_, n)
        warm_resolved = (resolve_plan(warm_plan, session, list(ni), os_, n)
                         if warm_plan is not None and l2_start is not None else None)
        pre_resolved = (resolve_plan(pre_plan, session, list(ni), os_, n)
                        if pre_plan is not None and bench is not None else None)
        if isinstance(bench, dict) and isinstance(bench.get("span"), dict):
            # before the first launch, which would write past a short span buffer; the warm and
            # pre-steps launch their own grids on the same buffers
            check_span_launch(bench["span"], resolved, os_,
                              names=_launched_kernel_names(session, resolved),
                              gpu_count=int(getattr(session, "gpu_count", 1) or 1),
                              also=(warm_resolved or []) + (pre_resolved or []))
        default_clear_off = (bool(seeded) and bool(resolved)
                             and "clear_outputs" not in resolved[0])
        clear_warnings = _keep_seeds(resolved, seeded,
                                     same_steps=len(resolved) == len(plan["steps"]))
        if pre_resolved and resolved[0].get("clear_outputs", True):
            # under warm, none or full-dirty the step's clear runs after the pre-steps
            raise ValueError("benchmark.pre_steps: the plan's first step clears the outputs, "
                             "which would wipe what the pre-steps wrote before the timed launch: "
                             "give it \"clear_outputs\": false; nothing was run")
        tma_offset_maps = _tma_offset_count(resolved)
        launch, reads_box = _plan_launcher(
            torch, session, payload, resolved, per_step, plan.get("vars"),
            ni, n, lambda: session._current_outputs(os_))
        if isinstance(payload.get("benchmark"), dict) and \
                payload["benchmark"].get("refresh_inputs") is True:
            # the first launch starts from the slack every timed one starts from
            _fill_arena_slack(session)
        if l2_start is None:
            out = launch()
        else:
            # nested, overlapping run_s: never in _RESIDUAL_KEYS
            l2_profile: dict[str, Any] = {}
            timings["l2_start_profile"] = l2_profile
            warm_launch = None
            if warm_resolved is not None:
                clear_warnings += _keep_seeds(
                    warm_resolved, seeded, label="warm_steps",
                    same_steps=len(warm_resolved) == len(warm_plan["steps"]))
                warm_launch, _warm_reads = _plan_launcher(
                    torch, session, {}, warm_resolved,
                    (bool(payload["per_step_dispatch"])
                     if payload.get("per_step_dispatch") is not None
                     else len(warm_resolved) > 1),
                    warm_plan.get("vars"), ni, n,
                    lambda: session._current_outputs(os_))
            out, l2_state, l2_warm = _first_launch_from(
                torch, session, l2_start, launch=launch, resolved=resolved,
                views=current(),
                seeds=seeds, seed_resolver=_seed_resolver, profile=l2_profile,
                restore_inputs=(
                    (lambda: session._ensure_persistent_layout(
                        list(ni), os_, n, scratch_mib=session._user_scratch_mib))
                    if len(ni) else None),
                warm_launch=warm_launch, warm_resolved=warm_resolved,
                out_specs=os_,
                refill_slack=((lambda: _fill_arena_slack(session))
                              if isinstance(payload.get("benchmark"), dict)
                              and payload["benchmark"].get("refresh_inputs")
                              is True else None))
    launched_cooperatively = _coop_launch_count(session) > coop_before
    if not isinstance(out, tuple):
        out = (out,)
    if len(out) != len(outputs_norm):
        raise RuntimeError(
            f"run returned {len(out)} outputs, payload declared "
            f"{len(outputs_norm)}")

    results = []
    compares = []
    any_expected = False
    all_pass = True
    total_returned = 0
    ret_acct = {"wire": 0, "trial": 0}
    # numscope pairs are collected during readback and analysed after it, so
    # readback_s keeps meaning readback.
    from ._numscope_hook import NumscopeCollector
    _ns = NumscopeCollector(payload.get("numscope"))
    ns_pairs: list = []
    ns_live: dict = {}          # output index -> its live view (no copy)
    # numscope.truth {item: k}: these outputs compare with item k's first run
    ns_truth = _numscope_preflight(payload, outputs_norm, _refs) if _ns else None
    with _timed(timings, "readback_s"):
        for i, (o, t) in enumerate(zip(outputs_norm, out)):
            entry, judged, total_returned = _read_output(
                torch, i, o, t, total_returned=total_returned, acct=ret_acct)
            results.append(entry)
            if judged is None:
                compares.append(None)
                if ns_truth is not None and i in ns_truth["outputs"]:
                    ns_pairs.append((i, _numscope_snapshot(t), None, None))
                    ns_live[i] = t
                continue
            any_expected = True
            cmp, exp_raw = judged
            compares.append(cmp)
            all_pass = all_pass and cmp["ok"]
            if _ns:
                # snapshot now: t is a live view that repeat and benchmark
                # relaunches overwrite before the analysis runs
                ns_pairs.append((i, _numscope_snapshot(t), exp_raw, cmp["ok"]))
                ns_live[i] = t

    ref_compares = None
    if any(o.get("reference") is not None for o in outputs_norm):
        # every element against the earlier item's, before a repeat or a benchmark relaunches
        with _timed(timings, "reference_compare_s"):
            ref_compares = reference_compares(torch, _refs, outputs_norm, out, os_)

    per_gpu_blocks = None
    if per_gpu:
        # every GPU's copies after the first launch, before a repeat or a benchmark relaunches
        with _timed(timings, "per_gpu_outputs_s"):
            per_gpu_blocks, total_returned = _run_per_gpu.capture_outputs(
                torch, session, outputs_norm, current(), per_gpu_before, per_gpu,
                total_returned=total_returned, acct=ret_acct)

    repeat_result = None
    post = None
    verify_bench = bench is not None and bench.get("verify", True)
    first_fps = first_rows = None
    if payload.get("repeat") is not None or _refs_keep(_refs):
        # first-run bytes for the repeat or a later item's reference; only the
        # judged outputs, since copying all would double GPU memory
        keep = _kept_outputs(_refs, _repeat_judged(payload, outputs_norm))
        post, unavailable = [], {}
        for i, v in enumerate(current()):
            if keep is not None and i not in keep:
                post.append(None)
                continue
            try:
                post.append(_bytes_view(torch, v).clone())
            except Exception as exc:
                if not (_reference_only(_refs, payload) and _out_of_memory(exc)):
                    raise
                # only a later item's compare needed it: that compare says so
                post.append(None)
                unavailable[i] = (
                    f"the reference's copy of its outputs[{i}] ({int(v.numel() * v.element_size())} "
                    "bytes) did not fit in GPU memory beside its run")
        first_reads = dict(reads_box)
    if verify_bench:
        with _timed(timings, "bench_first_fp_s"):
            first_rows = _sample_rows(torch, current())
            if post is None or any(p is None for p in post):
                # the check launch only needs equality with the first launch: a fingerprint,
                # not a copy
                first_fps = [_bytes_fingerprint(torch, v) for v in current()]
    iu_first_changed = []
    if iu_fps0:
        cur_iu = current()
        iu_first_changed = sorted(i for i, fp in iu_fps0.items()
                                  if _bytes_fingerprint(torch, cur_iu[i]) != fp)
    poison_first = {}
    if isinstance(bench, dict) and isinstance(bench.get("poison_outputs"), dict):
        # the first launch's bytes tell an element left at its poison from one written
        cur_pf = current()
        for i in bench["poison_outputs"].get("outputs") or []:
            if isinstance(i, int) and 0 <= i < len(cur_pf):
                poison_first[i] = (post[i] if post is not None
                                   and post[i] is not None
                                   else _bytes_view(torch, cur_pf[i]).clone())
    written_seeded: list = []
    if seed_fps is not None:
        # the seeded outputs the first launch changed: the benchmark restores these
        t_fp = time.monotonic()
        cur1 = current()
        written_seeded = [
            i for i in seeded
            if (first_fps[i] if first_fps is not None
                else _bytes_fingerprint(torch, cur1[i])) != seed_fps[i]]
        timings["bench_seed_fp_s"] = round(
            timings["bench_seed_fp_s"] + time.monotonic() - t_fp, 4)
    clear_warnings += _role_input_written_warnings(
        torch, role_in_fps, current, first_fps, timings, plan_clears=bool(resolved) and (
            bool(resolved[0].get("clear_outputs", True))
            or any(st.get("clear_outputs") for st in resolved[1:])))
    # the GPU-active time (kernels plus launch latency) inside the repeat and benchmark phases the
    # item asked for, so the rest of their time is their own overhead (bench_overhead_s), not setup
    asked = payload.get("repeat") is not None or bench is not None
    phases_mark = gpu_active_mark(session) if asked else None
    if payload.get("repeat") is not None:
        with _timed(timings, "repeat_s"):
            repeat_result = _repeat_phase(
                torch, session, payload, os_=os_, seeds=seeds,
                outputs_norm=outputs_norm, post=post, launch=launch,
                reads_box=reads_box, plan=plan, refs=_refs,
                _seed_resolver=_seed_resolver, timings=timings,
                seed_echo=seed_echo)
    if post is not None:
        # registered only now: an item whose repeat faulted must not be a reference
        _register_reference(_refs, post, first_reads, resolved, os_, unavailable)

    benchmark = None
    timed_read = None
    if isinstance(bench, dict) and bench.get("readback_last_launch") is True:
        timed_read = {}

        def timed_readback(views_now):
            # the last timed launch's outputs replace the first launch's, before the check launch
            got, total = [], 0
            acct = {"wire": 0, "trial": 0}
            for i, (o, t) in enumerate(zip(outputs_norm, views_now)):
                entry, judged, total = _read_output(torch, i, o, t, total_returned=total,
                                                    acct=acct)
                got.append((entry, None if judged is None else judged[0]))
            timed_read["outputs"] = got
    if bench is not None:
        with _timed(timings, "benchmark_s"):
            benchmark = _benchmark_phase(
                torch, session, payload, bench, plan=plan, resolved=resolved,
                ni=ni, os_=os_, n=n, current=current, seeds=seeds, seeded=seeded,
                written_seeded=written_seeded,
                default_clear_off=default_clear_off, verify_bench=verify_bench,
                outputs_norm=outputs_norm, post=post, first_fps=first_fps,
                first_rows=first_rows, poison_first=poison_first,
                iu_first_changed=iu_first_changed,
                _seed_resolver=_seed_resolver,
                readback_last=timed_readback if timed_read is not None else None,
                pre_resolved=pre_resolved,
                profile=timings.setdefault("benchmark_profile", {}))   # benchmark_steps' parts
    kernels = gpu_active_since(session, phases_mark) if asked else None
    if kernels is not None:             # unknown kernel time leaves the call's setup unknown too
        phases_s = float(timings.get("repeat_s") or 0.0) + float(timings.get("benchmark_s") or 0.0)
        timings["bench_overhead_s"] = round(max(0.0, phases_s - kernels), 4)
    if timed_read and timed_read.get("outputs"):
        results = [e for e, _ in timed_read["outputs"]]
        compares = [c for _, c in timed_read["outputs"]]
        if any_expected:
            all_pass = all(c["ok"] for c in compares if c is not None)

    # Echo discipline for this and every echo below: the key is present
    # whenever the worker supports the feature, so its absence is the only
    # reliable sign of an older worker, and a client that asked must refuse.
    # take() is since-last-take, so a grouped item's logs are its own.
    logs = _logs_from_session(session)

    bench_wrong = (isinstance(benchmark, dict)
                   and (benchmark.get("verify") or {}).get("ok") is False)
    result: dict[str, Any] = {
        "kind": "run_cubin_result@1",
        "ok": (all_pass if any_expected else True)
              and not (repeat_result or {}).get("wrong", False)
              and not bench_wrong,
        # a "clear_outputs": true step zeroed a seeded output: the inputs may not be real
        **({"warnings": clear_warnings} if clear_warnings else {}),
        "outputs": results,
        **({"logs": logs} if logs is not None else {}),
        # one per input (null = untransformed)
        **_transform_echo_fields(inputs_transform),
        # sha256 of each input's bytes as the kernel got them
        **(input_digest or {}),
        # the seed forms applied, one per output
        "seeds": seed_echo,
        # the L2 state the first launch started from, only when asked
        **({"l2_start": l2_state} if l2_state is not None else {}),
        # what the warm launch ran: its own warm_steps, or the plan
        **({"l2_warm": l2_warm} if l2_warm is not None else {}),
        # only when a launch really carried WORKER_FLAG_COOPERATIVE
        **({"cooperative": True} if launched_cooperatively else {}),
        # tensor maps at a buffer offset: an older worker encodes at the base
        **({"tma_offset_maps": tma_offset_maps} if tma_offset_maps else {}),
        "gpu": gpu_provenance(torch),
        "kernels": kernel_provenance,
        "timings": timings,
        "mode": "gpu_run_cubin",
        "security": {
            "gpu_executes_user_python": False,
            # the deployed class stamps the container string
            "container": "single_use_restricted_modal_gpu",
            **(security_extra or {}),
        },
    }
    if getattr(session, "gpu_count", 1) > 1 or getattr(session, "_report_gpu_count", False):
        result["multi_gpu"] = {"count": session.gpu_count, "stride_bytes": 1 << 40,
                               "observed_device": 0}
    if per_gpu_blocks is not None:
        result["per_gpu"] = per_gpu_blocks
    if any_expected:
        result["compare"] = {"pass": all_pass, "outputs": compares}
    if ref_compares is not None:
        # judged by the caller: an output outside the reference's tolerance leaves `ok` alone
        result["reference_compare"] = {"outputs": ref_compares}
    if benchmark is not None:
        result["benchmark"] = benchmark
        if bench_wrong:
            result["benchmark_withheld"] = True
        _attach_bench_l2_note(
            result, input_bytes=_tensor_bytes(ni),
            buffer_bytes=_kernel_buffer_bytes(session, plan, ni),
            roles=[o.get("role") for o in outputs_norm])
    if repeat_result is not None:
        result["repeat"] = repeat_result
    # after `ok` is fixed: an analyzer failure never flips the verdict
    try:
        if _ns:
            with _timed(timings, "numscope_s"):
                _run_numscope(_ns, torch, _numscope_first_runs(
                    ns_pairs, ns_live, post,
                    relaunched=repeat_result is not None or benchmark is not None),
                    result, truth=ns_truth, refs=_refs)
    finally:
        # Zero temporary parent CUDA allocations before returning blocks to torch's allocator.
        # Keep `post` when _refs_keep(_refs) registered it in _refs[0]["references"] for later items.
        # A poison_first entry can be post[i] itself, so such an entry follows post's rule: zeroing
        # it here would wipe the reference a later item compares against.
        temp_cuda = [snap for _i, snap, _er, _ok in ns_pairs if getattr(snap, "is_cuda", False)]
        in_post = {id(p) for p in post or () if p is not None}
        temp_cuda.extend(t for t in poison_first.values() if id(t) not in in_post)
        if post is not None and not _refs_keep(_refs):
            temp_cuda.extend(p for p in post if p is not None)
        bf16 = getattr(torch, "bfloat16", None)
        if bf16 is not None:
            temp_cuda.extend(t for t in out if getattr(t, "dtype", None) == bf16)
        zero_cuda_tensors(torch, temp_cuda, sync=True)
    # before the caller closes the session, which frees the placed buffers
    result["mlop"] = placement_block(session)
    # present exactly when the worker ran in a green context on one locality domain
    side = getattr(session, "exec_side_echo", lambda: None)()
    if side is not None:
        result["exec_side"] = side
    # every launch finished inside its watchdog
    _hang_salvage.disarm(session)
    return result


def placement_block(session) -> dict:
    """The result's ``mlop`` block (its name predates the locality route): ``placed``, each placed
    buffer with the driver's read-back side, and ``placed_backend`` "locality", only when buffers
    were placed; else empty."""
    placed = getattr(session, "placed_buffer_report", lambda: [])() if session is not None else []
    return {"placed": placed, "placed_backend": "locality"} if placed else {}


class _ItemProgress(dict):
    """Results by item index; each new result notes ``item_done`` to the
    dispatch's progress watcher so batch_status shows items_done.
    ``on_done(index)`` runs once per item, after its result is stored."""

    def __init__(self, total: int, on_done=None) -> None:
        super().__init__()
        self.total = int(total)
        self.on_done = on_done
        from ._progress import note
        note("item_done", done=0, total=self.total)

    def __setitem__(self, key, value) -> None:
        new = key not in self
        super().__setitem__(key, value)
        if new:
            if self.on_done is not None:
                self.on_done(key)
            from ._progress import note
            note("item_done", done=len(self), total=self.total)


def _seed_memo_for(payloads_json: list):
    """``(memo, shared)``: the dispatch's shared memo inside a gpu_session seed
    scope (every chunk of a background batch), else one for this call."""
    from . import gpu_session
    scope = gpu_session.current_seed_scope()
    if scope is not None:
        return scope.memo_for(_BatchSeedMemo), True
    return _BatchSeedMemo(payloads_json), False


def _stamp_seed_memo_dicts(results: list, secs: float) -> list:
    """Record this batch's seed-memo duration on the first dict result carrying ``timings``."""
    stamped = round(max(0.0, secs), 4)
    for res in results:
        if isinstance(res, dict) and isinstance(res.get("timings"), dict):
            res["timings"]["seed_memo_s"] = stamped
            return results
    return results


def _stamp_seed_memo(results: list, secs: float) -> list:
    """Put this call's seed-memo seconds on the shortest result with timings
    (cheap to re-encode); the server books them apart from batch_glue_s."""
    order = sorted(range(len(results)),
                   key=lambda i: len(results[i])
                   if isinstance(results[i], (str, bytes)) else 0)
    for i in order:
        if isinstance(results[i], dict):
            res = results[i]
            if isinstance(res.get("timings"), dict):
                res["timings"]["seed_memo_s"] = round(max(0.0, secs), 4)
                return results
            continue
        try:
            res = json.loads(results[i])
        except Exception:
            continue
        if isinstance(res, dict) and isinstance(res.get("timings"), dict):
            res["timings"]["seed_memo_s"] = round(max(0.0, secs), 4)
            try:
                encoded = json.dumps(res)
            except Exception:
                return results
            results = list(results)
            results[i] = encoded
            return results
    return results


# The echo shares the ~2 MB result leg with the readback and JSON escapes
# control bytes up to 6x, so it keeps less than the session's 64 KiB tail.
_STDOUT_ECHO_BYTES = 16384


def _logs_from_session(session) -> dict[str, Any] | None:
    """The printf-capture echo, or None when the session does not capture.
    One implementation for every envelope: `logs` present means captured."""
    take = getattr(session, "take_worker_stdout", None) if session else None
    got = take() if callable(take) else None
    if got is None:
        return None
    from .nvrtc import _scrub_paths_in_text
    text, truncated = got
    raw = text.encode("utf-8", errors="replace")
    if len(raw) > _STDOUT_ECHO_BYTES:
        text = raw[-_STDOUT_ECHO_BYTES:].decode("utf-8", errors="replace")
        truncated = True
    logs: dict[str, Any] = {"stdout_tail": _scrub_paths_in_text(text)}
    if truncated:
        logs["stdout_truncated"] = True
    return logs


def _attach_logs_to_exc(exc: BaseException, session) -> None:
    """Stash session diagnostics before teardown for the error envelope."""
    try:
        side = getattr(session, "exec_side_echo", lambda: None)()
        if side is not None:
            exc._kbox_exec_side = side
    except Exception:
        pass
    # the watchdog's salvage reads; disarms the session either way
    _hang_salvage.attach_to_exc(exc, session)
    if getattr(exc, "_kbox_salvage", None) is not None:
        # KernelScope verifies an sm_side map against the chip, as on success
        try:
            import torch
            exc._kbox_gpu = gpu_provenance(torch)
        except Exception:
            pass
    try:
        logs = _logs_from_session(session)
        if logs is not None:
            exc._kbox_logs = logs
    except Exception:
        pass
    try:
        exc._kbox_mlop = placement_block(session)
    except Exception:
        pass


# Diagnostics a failing evaluation stashed on its exception, in envelope order.
_EXC_FIELDS = (
    ("_kbox_logs", "logs", dict), ("_kbox_sanitizer", "sanitizer", dict),
    ("_kbox_coredump", "coredump", dict), ("_kbox_mlop", "mlop", dict),
    ("_kbox_exec_side", "exec_side", dict),
    ("_kbox_salvage", "salvage", dict), ("_kbox_gpu", "gpu", dict),
    ("_kbox_compiled", "compiled", dict), ("_kbox_teardown", "teardown_error", str),
    ("_kbox_page_side", "page_side", dict),
    ("_kbox_sm_side", "sm_side", dict),
    ("_kbox_sm_supplemental", "sm_supplemental", dict),
    ("_kbox_worker_request", "worker_request", str),
)


def note_seed_s(exc: BaseException, timings: dict) -> None:
    """Carry the item's input seeding time (``seed_s``) on its exception, for a watchdog cut's
    words (:func:`_seeding_words`)."""
    seed_s = timings.get("seed_s")
    if isinstance(seed_s, (int, float)) and not isinstance(seed_s, bool):
        try:
            exc._kbox_seed_s = float(seed_s)
        except Exception:                                # noqa: BLE001 - a frozen exception
            pass


def _seeding_words(exc: BaseException) -> str:
    """For a worker timeout (the per-launch watchdog, or a phased record's deadline) in an item that
    seeded its inputs: how long the seeding took, which ran before the launch and so outside the
    watchdog's time. Else ""."""
    from ._bench_format import WorkerTimeoutError
    seed_s = getattr(exc, "_kbox_seed_s", None)
    if not isinstance(exc, WorkerTimeoutError) or not isinstance(seed_s, float):
        return ""
    return (f" Seeding this item's inputs took {seed_s:.2f} s before the launch, and the watchdog "
            "did not count that time.")


def _error_result(exc: BaseException) -> dict[str, Any]:
    """The structured error envelope for one failed payload. Call it inside
    the ``except`` block: the traceback tail reads the live exception."""
    error = {
        "kind": "run_cubin_result@1",
        "ok": False,
        "error": f"{type(exc).__name__}: {exc}",
        "error_type": type(exc).__name__,
        "traceback": _scrubbed_tb_tail(traceback),
        "outputs": [],
        "mode": "gpu_run_cubin_error",
    }
    error["error"] += _seeding_words(exc)
    error.update(infra_error_fields(exc))
    for attr, key, kind in _EXC_FIELDS:
        value = getattr(exc, attr, None)
        if isinstance(value, kind):
            error[key] = value
        elif key == "mlop":
            error["mlop"] = {}                  # validation can fail before a session exists
    _add_ptx_jit_hint(error, exc)
    return error


def _add_ptx_jit_hint(error: dict, exc: BaseException) -> None:
    """``hint`` when the error shows the driver refusing PTX from a newer
    toolkit, else next steps for a device exception. The error text
    is never changed."""
    from ._cuda_hints import (add_ptx_jit_hint, device_exception_hint,
                              exception_diagnostics)
    logs = error.get("logs")
    add_ptx_jit_hint(error, error.get("error"), *exception_diagnostics(exc),
                     logs.get("stdout_tail") if isinstance(logs, dict) else None)
    # never on a compile error, a timeout or wrong outputs
    if "hint" not in error:
        hint = device_exception_hint(
            [error.get("error"), *exception_diagnostics(exc)],
            sanitized=isinstance(error.get("sanitizer"), dict),
            coredumped=isinstance(error.get("coredump"), dict))
        if hint:
            error["hint"] = hint


def _cubin_fnv(data: bytes) -> int:
    """The worker cubin cache's key (64-bit FNV-1a). A shared hash in one
    group means shared device globals, or on a collision the wrong kernel."""
    from ._worker_ipc import _fnv1a
    return _fnv1a(data)


# Only these non-overlapping phases are subtracted from container_total_s.
# Nested profiles hold overlapping totals and byte counts; group_teardown_s
# and group_prep_s fall outside the item's window. A new _timed phase must be
# classified here, or it is counted twice (a test checks every literal).
_EXCLUDED_FROM_RESIDUAL = frozenset({
    "group_teardown_s",     # after the last item's window closes
    "group_prep_s",         # before the item's window opens
    # nested seed_profile diagnostics
    "resolve_s", "host_stage_s", "to_device_call_s", "write_call_s", "sync_s", "end_check_s",
    # nested l2_start_profile diagnostics, inside run_s
    "l2_prep_s", "warm_launch_s", "warm_restore_s",
    # nested repeat diagnostics, inside repeat_s
    "repeat_restore_s", "repeat_launch_s", "repeat_run_s",
    "repeat_readback_s", "repeat_judge_s",
    "input_sha256_s",
    # the GPU-active time inside run_s, repeat_s and benchmark_s, and the rest of the last two: no
    # phases
    "gpu_active_s", "bench_overhead_s",
})


# teardown_s is the isolated path's own close(), inside its window.
_RESIDUAL_KEYS = frozenset({
    "inputs_s", "session_s", "layout_s", "init_outputs_s", "seed_s",
    "run_s", "readback_s", "reference_compare_s", "benchmark_s", "teardown_s",
    "input_zero_s",
    "numscope_s",
    "repeat_s",
    "compiled_s",
    "page_side_s", "sm_side_s",
    "bench_seed_fp_s", "bench_first_fp_s",
    "role_input_fp_s",
    "per_gpu_inputs_s", "per_gpu_outputs_s",
    "scrub_s", "arena_clear_s",
})


def _out_of_memory(exc) -> bool:
    """A device allocation that failed (torch.OutOfMemoryError, or an older torch's words)."""
    return "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()


def _unattributed_s(timings: dict, container_total_s: float) -> float:
    """container_total_s minus the listed phases, clamped at zero (a clamp
    engaging would itself be an accounting bug)."""
    acct = sum(v for k, v in timings.items()
               if k in _RESIDUAL_KEYS
               and isinstance(v, (int, float)) and not isinstance(v, bool))
    return round(max(0.0, container_total_s - acct), 4)


def _group_key(payload: Any) -> tuple:
    """``(key, None)`` when the payload may share a session, ``(None, reason)``
    when it must run isolated.

    State-equivalence contract (GPU_POSTURE_REFACTOR.md §5): env, defines,
    kernel_scratch_mib, eval_timeout_s (frozen into KernelSession._timeout),
    per_step_dispatch, arch, and exec_side match. Buffer shapes, output specs,
    vars, n, and placements may vary across items in one group because
    _eval_in_group rebinds per item, zeroes every mapped arena slot and placed
    buffer whole before each item after the first, and initializes every output
    buffer per item. When in doubt,
    start a new group. A false group is a silently wrong number."""
    if not isinstance(payload, dict):
        return None, "payload_not_dict"
    if any(k not in _RUN_PAYLOAD_KEYS for k in payload):
        return None, "unknown_payload_keys"
    if payload.get("sanitizer") is not None and payload.get("sanitizer") is not False:
        # the wrap is per worker process, and two sanitized items could not share a log
        return None, "sanitizer"
    if payload.get("coredump") is not None and payload.get("coredump") is not False:
        # per worker process too, and a shared core could not say which item faulted
        return None, "coredump"
    if payload.get("return_compiled") not in (None, False):
        # built by the isolated path only; grouping would drop it silently
        return None, "return_compiled"
    plan = payload.get("plan")
    steps = plan.get("steps") if isinstance(plan, dict) else None
    if isinstance(steps, list) and any(isinstance(st, dict) and st.get("background") for st in steps):
        # A noise kernel on the worker's second stream is joined only under background_stop, so
        # it can outlive its item and write a module's globals or race the next item's launches
        # and the scrub; and a globals reset is not ordered against it either way.
        return None, "background_step"
    try:
        normalize_run_benchmark(payload.get("benchmark"))
    except ValueError:
        return None, "benchmark_invalid"
    cubins = payload.get("cubins_b64")
    if not isinstance(cubins, list) or not cubins:
        return None, "not_cubin_payload"
    try:
        cubin_bytes = [base64.b64decode(c) for c in cubins]
    except Exception:
        return None, "cubin_b64_undecodable"
    func_names = payload.get("func_names")
    if (not isinstance(func_names, list)
            or len(func_names) != len(cubin_bytes)
            or not all(isinstance(f, str) and f for f in func_names)):
        return None, "func_names_mismatch"
    arches = frozenset(_cubin_sm_version(bytes(c)) for c in cubin_bytes)
    if None in arches:
        return None, "unparsable_cubin_arch"
    from . import _group_scrub
    try:
        if any(_group_scrub.runtime_calls(bytes(c)) for c in cubin_bytes):
            # malloc's heap and device-side launches live as long as the context
            return None, "device_runtime_state"
    except (ValueError, struct.error):
        return None, "unparsable_cubin_symbols"
    plan = payload.get("plan")
    from kerneltools.launch_limits import resolve_gpu_count
    if not isinstance(plan, dict):
        return None, "plan_not_dict"
    try:
        validate_plan(plan)
        multi_gpu = resolve_gpu_count(plan) != 1
    except Exception:
        return None, "plan_invalid"     # the isolated path refuses this item alone
    if multi_gpu:
        return None, "multi_gpu_private_session"
    for step in plan.get("steps") or []:
        if step["kernel"] >= len(cubin_bytes):
            return None, "kernel_index_out_of_range"
    # warm steps and pre-steps index the same cubins; a bad one goes to the isolated path to be
    # refused
    try:
        normalize_run_warm_steps(payload)
    except Exception:
        return None, "warm_steps_invalid"
    try:
        normalize_bench_pre_steps(payload)
    except Exception:
        return None, "pre_steps_invalid"
    try:
        outputs_norm = _normalize_outputs(payload.get("outputs"))
    except Exception:
        return None, "outputs_invalid"
    # salvage changes nothing the session is built on
    try:
        _hang_salvage.normalize_salvage(payload.get("salvage"),
                                        n_outputs=len(outputs_norm))
    except ValueError:
        return None, "salvage_invalid"
    spec_strings = tuple(o["spec"] for o in outputs_norm)
    from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
    from ._spec_parse import _DTYPE_MAP
    for s in spec_strings:
        tok = s.split(";")[0].strip()
        dt = _DTYPE_MAP.get(tok)
        if dt is None or dt not in TORCH_DTYPE_TO_TYPESTR:
            return None, "output_dtype_not_zero_copy"
    # items share a session only on the same locality domain's same SMs
    side_key = tuple(sorted(exec_session_kwargs(payload).items()))
    try:
        scratch = _coerce_scratch(payload.get("kernel_scratch_mib"))
    except Exception:
        return None, "scratch_invalid"
    eval_timeout = payload.get("eval_timeout_s")
    eval_timeout_f = None
    if eval_timeout is not None:
        try:
            eval_timeout_f = max(0.05, min(eval_timeout_max_s(payload), float(eval_timeout)))
        except Exception:
            return None, "timeout_invalid"
    n_ctx = payload.get("n", 1)
    if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx < 1:
        return None, "n_invalid"
    # the launch ABI does not change the session: shape-check only, not in the key
    if not isinstance(payload.get("cooperative", False), bool):
        return None, "cooperative_invalid"
    # changes how a payload joins a group, not the group's state: not in the key
    if not isinstance(payload.get("share_identical_cubins", False), bool):
        return None, "share_identical_cubins_invalid"
    if payload.get("own_session") not in (None, False):
        # the caller's word that this item must share no CUDA context, as a compare's two sides
        # must when one may read local memory or registers the other left
        return None, "own_session"
    per_step = payload.get("per_step_dispatch")
    if per_step is None:
        per_step = len(plan.get("steps") or []) > 1
    per_step = bool(per_step)
    try:
        defines_key = json.dumps(payload.get("defines"), sort_keys=True)
        json.dumps(plan.get("vars"), sort_keys=True)
        json.dumps(payload.get("inputs") or [], sort_keys=True)
    except Exception:
        return None, "unserializable_fields"
    # Shapes, output specs, inputs, vars, n, and placements may vary within a
    # group; _eval_in_group zeroes every arena whole before each later item
    # and _run_group sizes the session upfront from _estimate_group_arena_hwm.
    key = (defines_key, scratch, eval_timeout_f, per_step, arches, side_key)
    return key, None
