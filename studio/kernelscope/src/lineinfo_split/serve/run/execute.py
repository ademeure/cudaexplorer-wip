"""/api/sassrun: dispatch a prepared launch, judge it and publish the result."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Optional, Tuple


from ... import acceptance, stages, versions
from ...mcp_result import plain_run_words
from ...stamps import utc_stamp
from ...abi import HEAD_ELEMS as _HEAD_ELEMS, caps_from_cache as _caps_from_cache
from .. import run_digests, run_outcome, sanitize_ops, sol_ops
from ..ledger_ops import _ledger_entries_from_run, _record_bench_run
from ...launch_times import note_withheld as note_withheld_launch_times
from .readback import saved_caps_of
from ..run_h5 import (in_flight as h5_in_flight, input_set_words,
                      reply_fields as h5_reply_fields, write_run_h5)
from ..validate import _OpConfig, _ms, _req_name, refuse
from ..verdict import schedule_warning
from .. import launch_spec as _launch_spec_mod
from .base import (RUN_DEFAULT_TOL, _RUN_SCHEMA, bad_request, codeless_refusal,
                   _remember_launch_spec, req400)
from .gpu import name_the_pin, preflight_refusal, where_block
from .readback import (_apply_run_readback_shrinks, _compare_capture_refusal, cut_of, readback_kw,
                       reply_params, run_side_payload, readback_note, trim_compare_values, mark_held,
                       trim_default_values, exact_outputs, compare_side0_args, storage_reply,
                       stages_rest, storage_ran, storage_used)
from ..math_ab import lead_with_math_warning
from .verdict import (SWEEP_COMPARE_SEAM, artifact_nvcc_flags, attach_output_verdicts,
                      compare_outputs, expected_row, expected_verdict, _name_not_sent,
                      _numscope_tier2, outcome_row, _pinned_plan_refusal, _present_buffer_names,
                      publish_numscope_reports,
                      _sweep_judged, _sweep_predicate, _tier2_rows, tier2_wanted,
                      compare_build_note, compare_side_labels, lead_with_sanitizer)
from .plan_layers import probe_names, probe_block
from ... import code_cold
from .records import (artifact_version_id, attach_run_payload, new_run_id, persist_run_record,
                      run_row_persisted, measured_build, store_table, table_of)
from .entry import _dispatch_note, _role_warning, _wire_args
from .resolve import _remembered_body, launch_plan_of
from .default_launch import warning_first
from .gates import (_base_cubin_sha, _pending_base_rule, phase_a_snapshot_mark,
                    release_phase_a_snapshots)
from .prepare import (CaptureSubject, GuardedLaunch, LaunchContext, _CONTEXT_REQUEST_FIELDS, _dry_launch_reply,
                      _numscope_salt, _preview_arch_refusal, _request_launch_context,
                      _side_launch_view, prepare_launch, read_capture_subject, static_audit_block)


# reply.code_cold: the code-cold prologue's record among a side's probe buffers, read with the
# rates of the GPU the side ran on (LAUNCH_PLAN.md 1.11d)
def _code_cold(rr, outputs, prepared) -> Optional[dict]:
    raw = getattr(rr, "mcp_result", None)
    gpu = raw.get("gpu") if isinstance(raw, dict) else None
    return code_cold.block(outputs, probe_names(prepared.args, prepared.params), prepared.gpu_type,
                           gpu.get("device_name") if isinstance(gpu, dict) else None)


def _beside(fn):
    """Start ``fn`` on a thread -> a join that waits for it, returns the ms it waited and raises
    what ``fn`` raised (``quiet``: raises nothing, for a caller that is already raising). The thread
    runs in a copy of this thread's context, so it reads the op's own memo scope (the verdict store),
    tool roots and boundary session, which outlive it only because the caller joins it on every
    path. toolbox.carry is for a thread that outlives its op: it would open a memo scope and, on a
    personal serve, a boundary session of its own. The thread records no stage when this thread
    records none (an early run beside a build)."""
    import contextvars
    import threading
    raised = []
    detached = stages.detached_here()
    context = contextvars.copy_context()

    def run():
        try:
            with stages.detached() if detached else contextlib.nullcontext():
                context.run(fn)
        except BaseException as e:      # raised at the join, on the op's own thread
            raised.append(e)
    t = threading.Thread(target=run, name="run-verdict-stamp", daemon=True)
    t.start()

    def join(quiet: bool = False) -> float:
        t0 = time.monotonic()
        t.join()
        if raised and not quiet:
            raise raised[0]
        return (time.monotonic() - t0) * 1000.0
    return join


def _current_nvcc_flags(cfg, name):
    """The nvcc flags kernel ``name``'s current artifact was built with, or None."""
    try:
        return artifact_nvcc_flags(versions.artifact_path(cfg.data_dir, name))
    except OSError:
        return None


def _sassrun_backend():
    """(runner_label, run_fn, why): no run_fn, and a why, while KernelBox is unconfigured."""
    from ... import mcp_exec
    ok, why = mcp_exec.available()
    if ok:
        return mcp_exec.RUNNER_NAME, mcp_exec.run_cubin_mcp, None
    return mcp_exec.RUNNER_NAME, None, why


def run_launch(cfg: _OpConfig, body: dict, *, context=None) -> Tuple[int, dict]:
    """Run a live artifact's original or patched cubin on a remote GPU -> per-lane buffers."""
    # one run reads its same_as baseline's rindex row once (run_digests.run_memo); a dry run reads
    # the KernelBox's cap from the client's cache only, because it never touches the boundary
    with run_digests.run_memo(), _caps_from_cache(body.get("dry_run") is True):
        if isinstance(context, GuardedLaunch) and context.pending_cancelled is not None:
            # Both the sm_side probe and the run can wait for admission inside KernelBox.
            from ... import kbox_batch
            with kbox_batch.check_before_retry(context.check_pending):
                return _run_launch(cfg, body, context=context)
        return _run_launch(cfg, body, context=context)


def _run_launch(cfg: _OpConfig, body: dict, *, context=None) -> Tuple[int, dict]:
    # dry_run "submit": nothing runs; the reply is the run_cubin item KernelBox's
    # submit_cubin_batch takes verbatim.
    if body.get("dry_run") == "submit":
        if body.get("static_audit") is True:
            return bad_request("'static_audit' audits the cubin a run sends, and dry_run \"submit\" sends "
                               "nothing here: ask dry_run: true with static_audit: true for the audit")
        from ..launch_request_ops import SUBMIT_SHARES, export_request
        # for the agent to send as its own client: every staged blob is named by a shared copy,
        # except in a program run's steps, which this serve sends itself (SUBMIT_SHARES)
        return export_request(cfg, {k: v for k, v in body.items()
                                     if k not in ("dry_run", "same_as", "same_as_outputs")},
                              context=context, share=SUBMIT_SHARES.get())
    if body.get("cubins") is not None:
        return refuse(400, "request", "bad_request",
                      "'cubins' shapes an exported item: it goes with dry_run: \"submit\" (a run "
                      "here stages its cubins itself)")
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    # same_as and sol refuse before the GPU is spent.
    why = run_digests.check_request(body, getattr(cfg, "data_dir", None))
    if why is not None:
        return refuse(400, "request", "same_as_unusable", why)
    sol_req = body.get("sol")
    if sol_req is not None:
        why = sol_ops.check_request(sol_req)
        if why is not None:
            return req400(why)
    # `session` is the per-request local batch-session flag, riding a ContextVar
    # into kbox_client.run_cubin_batch.
    session_opt = body.get("session")
    if session_opt is not None and not isinstance(session_opt, bool):
        return bad_request("'session' must be true, false or absent (the local batch-session "
                            "flag)")
    if not isinstance(body.get("static_audit", False), bool):
        return bad_request("'static_audit' must be true, false or absent (a CPU audit of the cubin "
                           "before it reaches a GPU)")
    from ... import kbox_client as _kc
    _session_tok = _kc.set_session_opt(session_opt)
    # a run whose batch waits in the GPU queue is not charged that wait
    _queue_tok = _kc.set_queue_credit(_kc.RUN_QUEUE_CREDIT_MAX_S)
    # a nested dry run (a plan evaluated in place) releases only what it took
    _snap_mark = phase_a_snapshot_mark()
    try:
        code, payload = _complete_on_the_maps_chip(cfg, body, context)
        from ..run_follow import is_submitted
        if is_submitted(payload):
            return code, payload        # its follow job finishes the reply (serve/run_follow.py)
        return reply_tail(sol_req, code, payload)
    finally:
        _kc.reset_session_opt(_session_tok)
        _kc.reset_queue_credit(_queue_tok)
        release_phase_a_snapshots(_snap_mark)


def reply_tail(sol_req, code: int, payload) -> Tuple[int, dict]:
    """What a run's reply gets once its result is in: its speed of light (``sol_req``, the request's ``sol``), its
    outcome, and its warnings first."""
    # Advisory: the GPU already ran, so a bug here is said on the reply, never a failed run.
    if sol_req is not None and isinstance(payload, dict) \
            and payload.get("ok") is True and not payload.get("dry_run"):
        tb = payload.get("timing")
        try:
            if isinstance(tb, dict) and tb.get("timing_withheld"):
                # a withheld round: its pooled time is no one's speed
                tb["sol"] = {"why": tb["timing_withheld"]}
            elif isinstance(tb, dict):
                tb["sol"] = sol_ops.sol_block(
                    sol_req, tb.get("median_us"), (payload.get("execution") or {}).get("gpu"),
                    (payload.get("run") or {}).get("gpu_type"),
                    l2_note=bool(((payload.get("execution") or {}).get("benchmark")
                                  or {}).get("l2_note")))
            else:
                payload["sol_note"] = ("sol needs a timed run: pass bench: true with it")
        except Exception as e:
            payload["sol_note"] = f"sol could not be computed: {e!r}"[:200]
    # The one reading of this reply the agent and the UI both render.
    try:
        run_outcome.attach(payload)
    except Exception as e:
        if isinstance(payload, dict):
            payload["outcome"] = {"state": "unknown", "n": 0, "differ": 0, "worst": None,
                                  "sampled": 0, "note": f"outcome failed: {e!r}"[:80]}
    if isinstance(payload, dict):
        payload = warning_first(run_digests.to_front(payload))
    return code, payload


def op_sassrun(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Public run adapter; acquisition and execution belong to run_launch."""
    context = _request_launch_context(body)
    request = {k: v for k, v in body.items() if k not in _CONTEXT_REQUEST_FIELDS}
    # hang_snapshot: true runs ktime's hang capture instead (serve/hang_snapshot.py); without it
    # that module is never imported and the run is what it was before the key existed
    if request.get("hang_snapshot") is None or request.get("hang_snapshot") is False:
        request.pop("hang_snapshot", None)
        return run_launch(cfg, request, context=context)
    from .. import hang_snapshot
    return hang_snapshot.run(cfg, request, context=context)


def _export_prepared_launch(prepared):
    if not prepared.dry_run:
        return None, req400("the CompileIQ export is a dry run")
    import base64
    from ...mcp_exec import _SpecError, build_run_item, run_timeout_kw
    raw, stale = read_capture_subject(prepared.subject, verb="run")
    if stale is not None:
        return None, stale
    as_request = prepared.context.export_kind == b"launch_request"
    if as_request:
        # exactly what the single-run dispatch sends: its readback shrinks and its cut too
        _apply_run_readback_shrinks(
            prepared.args, prepared.params, prepared.expected,
            **dict(readback_kw(prepared), compare=prepared.context.judge is SWEEP_COMPARE_SEAM,
                   sides=1))
        build_kw = dict(
            **run_timeout_kw(prepared.timeout, bool(prepared.bench)),
            benchmark=prepared.bench, expected=prepared.expected or None,
            **({"readback_storage": prepared.readback_storage}
               if prepared.readback_storage != "full" else {}),
            # Off stages no rest of any buffer (readback.stages_rest)
            **({"stage_rest": False} if not stages_rest(prepared) else {}))
    else:
        build_kw = dict(benchmark=compileiq_bench(prepared.bench))
    try:
        item, ctx = build_run_item(raw, prepared.symbol, prepared.launch_wire,
                                   _wire_args(prepared.args, prepared.entry),
                                   inline_cubins=True, **build_kw)
        if as_request and getattr(prepared, "repeat", None) is not None:
            # the determinism check rides the exported item, over the buffers its sweep judges: a
            # compare sweep's pair judges a written input under a pinned predicate, a plain
            # sweep's row judges as a plain run does (judge_run_result reads no predicate)
            from ...mcp_exec import _ask_repeat
            _pred = (_sweep_predicate(prepared.cfg, prepared.subject.name, prepared.context)
                     if prepared.context.judge is SWEEP_COMPARE_SEAM else None)
            _ask_repeat(item, ctx, prepared.symbol,
                        repeat_ask(prepared, _pred if isinstance(_pred, dict) else None))
    except _SpecError as e:
        rr = e.args[0]
        return None, bad_request(getattr(rr, "reason", None) or str(rr))
    if prepared.context.export_kind == b"compileiq":
        item["cubins"] = [base64.b64encode(raw).decode()]
    checked = set()
    for pi in ctx["buf_params"]:
        # Byte-exact: every buffer the kernel writes by its signature; never a probe.
        if prepared.params[pi].get("sig_role", prepared.params[pi].get("role")) != "input" \
                and not prepared.params[pi].get("measured") \
                and not prepared.args[pi].get("probe"):
            oi = ctx["out_index"][pi]
            checked.add(oi[0] if isinstance(oi, tuple) else oi)
    if not checked and not as_request:
        return None, req400("CompileIQ needs at least one writable output "
                             "buffer to check the candidates against")
    judge = None
    if as_request and _sweep_judged(prepared.context.judge):
        # what judge_run_result needs to read the item's result: the sweep dispatches it itself
        _accj = _sweep_predicate(prepared.cfg, prepared.subject.name, prepared.context)
        judge = {"symbol": prepared.symbol, "wire_args": _wire_args(prepared.args, prepared.entry),
                 "ctx": ctx, "args_spec": prepared.args, "meta": prepared.params,
                 "expected_map": prepared.expected, "patch_id": prepared.subject.patch_id,
                 "tol_by_param": prepared.tolerances,
                 # the "Saved outputs" caps a bench_pair side's .h5 is written under, from its own
                 # plan and the settings, as a run's (pair_ops._store)
                 "saved_caps": saved_caps_of(prepared),
                 "strict_whole": prepared.param_bytes is not None,
                 "predicate": _accj if isinstance(_accj, dict) else None,
                 "runner": "kbox-mcp",
                 # the chip whose sm_side map the item carries: the sweep checks the chip that ran
                 "sm_side_uuid": prepared.sm_side_uuid,
                 # the point's resolved dims, which a sweep's sol expressions are worked out over
                 "dims": prepared.dims,
                 # where the work-defining keys came from (plan, request, launch_spec,
                 # default), which bench_pair's ledger rows keep (serve/ledger_ops.py)
                 "launch_from": {k: v for k, v in (prepared.resolution.launch_from or {}).items()
                                 if k in ("args", "input", "dims")},
                 # run's compare gate: a compare sweep refuses the point as a compare run does
                 "capture_off": (lambda r: r[1] if r else None)(
                     _compare_capture_refusal(
                         prepared.args, prepared.params,
                         probes=(prepared.resolution.plan or {}).get("probes"),
                         pinned=isinstance(_accj, dict))
                     or (_pinned_plan_refusal(prepared.args, prepared.params)
                         if isinstance(_accj, dict) else None)),
                 "numscope": {"cfg": prepared.cfg, "name": prepared.subject.name,
                              "salt": _numscope_salt(prepared.symbol, prepared.launch,
                                                     prepared.subject.patch_id) + "|sweep"}}
    return {"item": item,
                 **({"cluster_injected": ctx["cluster_injected"]}
                    if as_request and ctx.get("cluster_injected") else {}),
                 # the storage the item's returns take, as a run's reply states it
                 **({"readback_storage": storage_reply(prepared)} if as_request else {}),
                 **({"_judge": judge} if judge is not None else {}),
                 **({"default_launch": prepared.default_launch} if prepared.default_launch else {}),
                 "compare_outputs": sorted(checked),
                 # the count a grid of num_sms was sized from under [exec], which a CompileIQ
                 # case holds the worker's grant to (kernelbox compileiq.checked_result)
                 **({"host_sm_count": ctx["exec_side"]["host_sm_count"]}
                    if not as_request and (ctx.get("exec_side") or {}).get("host_sm_count")
                    else {}),
                 "gpu_type": prepared.gpu_type, "params": prepared.params,
                 "launch": prepared.launch, "patch_id": prepared.subject.patch_id,
                 # A pair can export a frozen version with no working patch id.
                 **(schedule_warning(prepared.subject.look.desc.get("lineage"))
                    if as_request and prepared.subject.look is not None else {}),
                 # patch 0 of an inline SASS kernel exports its active patch, and a pair says so
                 **({"patch_note": prepared.promotion_note} if prepared.promotion_note else {}),
                 # what the phased-timing choice or the plan's phases did to the bench, as a run says
                 **({"bench_note": prepared.bench_note} if prepared.bench_note else {}),
                 "expected": sorted(int(k) for k in (prepared.expected or {})),
                 **prepared.plan_reply}, None


def export_launch(cfg, body, *, kind, context=None):
    """Acquire run's actual export facts without an HTTP success envelope."""
    if kind not in ("launch_request", "compileiq"):
        raise ValueError(f"unknown launch export kind {kind!r}")
    context = replace(context or LaunchContext(), export_kind=kind.encode("ascii"))
    prepared, refusal = prepare_launch(
        cfg, dict(body, dry_run=True, remember=False), context=context)
    if refusal is not None:
        return None, refusal
    return _export_prepared_launch(prepared)


def _execution_record(prepared, execution, runner, elapsed_ms):
    execution = execution or {}
    return {"runner": runner, "gpu_type": prepared.gpu_type,
            "gpu": execution.get("gpu"),
            **({"mlop": execution["mlop"]} if execution.get("mlop") else {}),
            "submission_id": execution.get("submission_id"),
            "elapsed_ms": elapsed_ms, "launch": prepared.launch}


def _plan_warning_row(prepared) -> dict:
    """The run's ``launch_plan_mismatch`` for its stored row, so a re-read says it again."""
    got = (prepared.plan_reply or {}).get("launch_plan_mismatch")
    return {"launch_plan_mismatch": got} if got else {}


def side_smem_reach(prepared, side) -> Optional[dict]:
    """The shared extent warning (run/smem_reach.py) for a failed run's ``side``: a compare's
    side 0 ("original") runs its own cubin at its own shmem, so its fault quotes its own
    (prepared.reference_smem_reach); any other run quotes the reply's. None when there is none.
    Side 0 runs first, so bh09 in a compare faulted there and its reply named no shared memory
   ."""
    if side == "original":
        return prepared.reference_smem_reach
    return (prepared.plan_reply or {}).get("smem_reach")


def _power_items(ran: list, br, sides) -> list:
    """The power store's view of a dispatch's items (serve/power_store.py): each RunResult's
    untrimmed benchmark, with its side and round from ``bench_rounds`` (a Compare), else
    ``sides`` in order, one round."""
    from ..power_store import Item
    def bench_of(rr):
        return (getattr(rr, "mcp_result", None) or {}).get("benchmark")
    if isinstance(br, dict) and isinstance(br.get("items"), list):
        out = []
        for e in br["items"]:
            i = e.get("item") if isinstance(e, dict) else None
            if isinstance(i, int) and 0 <= i < len(ran):
                r = e.get("round") or 0
                out.append(Item(i, e.get("side"), r, bench_of(ran[i]),
                                order="AB" if r % 2 == 0 else "BA"))
        return out
    return [Item(i, s, 0, bench_of(rr)) for i, (s, rr) in enumerate(zip(sides, ran))]


def _keep_power(prepared, payload, run_id, items, *, sides=None, execution_side=None):
    """Store the run's power payloads and trim the reply's blocks (serve/power_store.py) ->
    the run record's ``power`` fields. Advisory: a failure keeps the reply whole, untrimmed."""
    from .. import power_store
    ex = payload.get("execution") or (payload.get("run") or {}).get("execution") or {}
    try:
        handles = power_store.keep(
            prepared.cfg, prepared.subject.name, run_id, payload, items, sides=sides,
            execution_side=execution_side, boundary=ex.get("boundary"),
            endpoint_id=ex.get("endpoint_id"))
    except Exception as e:                          # noqa: BLE001 - the GPU already ran
        payload["power_note"] = power_store.not_kept(e)
        return {}
    return power_store.record_fields(payload, handles, sides=sides)


def _own_file_read(cfg, path):
    """The run's .h5 read as /api/h5_meta reads it with ``fetch: false`` (serve/h5_ops.py), or None
    when that read fails. The page paints a run once its file's read is in (outputpane.js
    acceptResult), so the reply carries this first read and the page skips a round trip of
    100 to 250 ms per run. The background fetch starts only after this reply is built
    (dispatch.py h5_fetch.after_op), so the read is never torn; a file still waiting for its full
    buffers says so (``full_pending``), and the page reads it again through h5_meta."""
    try:
        from ..h5_ops import _op_h5_meta
        code, read = _op_h5_meta(cfg, {"path": path, "fetch": False})
    except Exception:                               # noqa: BLE001 - the page asks h5_meta itself
        return None
    if code != 200 or not isinstance(read, dict) or read.get("ok") is not True \
            or read.get("kind") != "file" or not isinstance(read.get("datasets"), list):
        return None
    return read


def _publish_completed_launch(prepared, payload, run_rec, shown_pid, file_id, runs, per_gpu=None,
                              held=None, caps=None):
    """Publish the held readback (.h5), launch provenance and remembered geometry. ``held`` gets
    the buffers a reader can fetch whole from the .h5 (run_h5.write_run_h5), and ``caps`` the
    "Saved outputs" cap the .h5 was written under (run_h5.saved_caps). The .h5 is written
    under ``file_id``, which the caller marks in flight (run_h5.in_flight) until the run is stored,
    from ``runs``' own values (one RunResult per side, readback.exact_outputs).

    ``per_gpu`` is the run's ``RunResult.per_gpu`` (the plan's h5_every_gpu): the .h5 also holds
    those copies, and the reply says what they added as ``per_gpu_h5``. Plan-owned keys and a
    symbolic grid are never remembered as literal launch parameters."""
    if prepared.compare:
        mode = "compare"
        sides = [("reference" if prepared.reference_meta is not None else "original",
                  payload["original"]["outputs"]),
                 ("patched", payload["patched"]["outputs"])]
    else:
        mode, sides = "single", [("run", payload["outputs"])]
    sides = [(label, exact_outputs(outs, rr)) for (label, outs), rr in zip(sides, runs, strict=True)]
    attrs = {"function": prepared.function, "mode": mode, "patch_id": shown_pid,
             "pending_apply": True if prepared.subject.pending is not None else None}
    if not prepared.compare and prepared.subject.look is not None:
        attrs.update(measured_version_id=prepared.subject.look.vid, measured_from="look")
    attrs.update(gpu_type=prepared.gpu_type,
                 device_name=(payload.get("execution", {}).get("gpu") or {}).get("device_name"),
                 tol=run_rec.get("tol") or None)
    _set = payload.get("input_set") or {}
    attrs.update(input_set=_set.get("label"),
                 input_sets_other=", ".join(_set.get("others") or ()) or None)
    per_gpu_report: dict = {}
    stored: set = set()
    saved = saved_caps_of(prepared)
    rel, error = write_run_h5(
        prepared.cfg, prepared.subject.name, file_id,
        prepared.params, sides, prepared.args, attrs=attrs, per_gpu=per_gpu,
        per_gpu_report=per_gpu_report, held=stored, saved=saved)
    if caps is not None:
        caps.update(saved)
    if per_gpu_report:
        payload["per_gpu_h5"] = per_gpu_report
    payload.update(h5_reply_fields(prepared.cfg, rel, error))
    if held is not None and (payload.get("h5_path") or payload.get("h5_file")):
        held.update(stored)
    if rel and not prepared.subject.phase_a:
        # a stored run's .h5 is its payload item; a phase-A run's moves there when its build's
        # verify stores the run, and a pending apply's stays scratch
        with stages.span("h5:attach"):
            kept = attach_run_payload(prepared.cfg, payload.get("run_id"), prepared.subject.name,
                                      "h5", rel)
        if kept:
            payload["h5_path"] = kept
    # the page's: an MCP reply leaves it out (mcp_binding.slim_reply)
    if rel and not prepared.subject.phase_a and isinstance(payload.get("h5_path"), str):
        payload["h5_read"] = _own_file_read(prepared.cfg, payload["h5_path"])
        if payload["h5_read"] is None:
            del payload["h5_read"]
    if prepared.resolution.stored_used:
        payload["stored_launch"] = prepared.resolution.stored_used
    if prepared.resolution.plan_used:
        payload["plan_launch"] = prepared.resolution.plan_used
    payload.update(prepared.plan_reply)
    if prepared.pack_note:
        payload["pack_note"] = prepared.pack_note
    if getattr(prepared, "bench_note", None):
        payload["bench_note"] = prepared.bench_note
    payload["launch_from"] = prepared.resolution.launch_from
    if prepared.default_launch:
        default = prepared.default_launch
        if prepared.compare and prepared.reference_launch is not None:
            default = dict(default, side="patched",
                           **({"reference_side": {
                               k: prepared.reference_default_launch[k]
                               for k in ("grid", "block", "smem", "defaulted")}}
                              if prepared.reference_default_launch else {}))
        payload["default_launch"] = default


def _remember_completed_launch(prepared, before=None):
    """Remember the run's launch; ``before``: ``(store,)`` as a follow job's submit read it, which the store
    must still hold (launch_spec.remember)."""
    if prepared.use_stored and prepared.remember:
        _remember_launch_spec(
            prepared.cfg.workdir, prepared.subject.name, prepared.function,
            _remembered_body(prepared.resolution.body, prepared.resolution.plan_used,
                             prepared.grid_symbol, prepared.resolution,
                             meta=prepared.params), prepared.cfg,
            before=before[0] if before is not None else _launch_spec_mod.ANY_STORE)


_PENDING_NOTE = ("pending-apply run: catalogued nothing — the oracle verdict decides this cubin's "
                 "identity")


def _auto_same_as(prepared, kernel: str, digests: dict, ikey, iprints, run_id) -> dict:
    """same_as "auto"'s block: the outputs this run hashed whole against the last comparable run's
    (run_digests.auto_baseline), marked ``auto`` with that run's patch and time and the outputs it could
    not compare (``not_compared``), or state "none" and why when there is none. Inputs are never
    compared, only their prints matched. It says "same as" or "changed", never that the outputs are
    right."""
    hashed, unhashed = run_digests.output_cover(_wire_args(prepared.args, prepared.entry), prepared.params,
                                                digests)
    measured = run_digests.has_measured_input(prepared.args)
    row, why = run_digests.auto_baseline(prepared.cfg.data_dir, kernel, prepared.function, hashed, iprints,
                                         ikey, run_id=run_id, measured=measured)
    cover = {"not_compared": unhashed} if unhashed else {}
    if row is None:
        return {"auto": True, "state": run_digests.NO_BASELINE, "why": why, **cover}
    out = run_digests.same_as_verdict({"run_id": row.get("id")}, row, digests, ikey,
                                      missing_why=f"{row.get('id')} recorded no output digests",
                                      probes=probe_names(prepared.args, prepared.params), outputs=hashed,
                                      inputs=iprints, measured=measured)
    return dict(out, auto=True, **cover,
                **{k: row[k] for k in ("patch_id", "created_at") if row.get(k) is not None})


def _work_key(prepared):
    """pair_verdict.work_key of the args this run sent (each buffer's element type and
    starting fill, each scalar's value), which its ledger rows are matched on. None when it
    cannot be read: the ledger then reads the run's inputs as unknown and makes no call
    across runs, and the time the GPU already measured is still answered."""
    from ..pair_verdict import work_key_of
    try:
        return work_key_of({"args_spec": prepared.args, "meta": prepared.params})
    except Exception:                       # noqa: BLE001 - None is the no-call answer
        # a fault here makes every call across runs INPUTS_UNKNOWN, so the log names it
        logging.getLogger("kscope.work_key").exception("the work key of a timed run")
        return None


def _cubin_row(subject, rr, matches):
    pending = subject.pending is not None
    return {"patch_id": None if pending else subject.patch_id, "sha256": rr.cubin_sha256,
            "recorded_sha256": (subject.patch_record or {}).get("sha256"),
            "matches_stack": matches, **_dispatch_note(rr),
            **({"pending_apply": True} if pending else {})}


def _sm_side_check(prepared, results):
    """``(refusal, note)`` for the launches of one call that read the sm_side map: each must
    have read its own chip's map, all on one chip and one map per fill (smside_ops.check_maps).
    A map measured in place becomes the run's buffer bytes, so its digests hash what the kernel
    read, and ``note`` is the reply's ``sm_side_remeasured``. A wrong chip is run again by
    :func:`_complete_on_the_maps_chip`; the worker's own refusal is not."""
    from .. import smside_ops
    return smside_ops.checked_maps(
        getattr(prepared.cfg, "data_dir", None), prepared.gpu_type, prepared.sm_side_uuid,
        smside_ops.launches(results), prepared.args)


def _compare_maps_check(prepared, set_results, side0_kept, prov, rounds=()):
    """:func:`_sm_side_check` over every side that read the map: each input set's pair
    (side 1 of the first pair alone let a re-run pass with another side on another
    chip). A side 0 is skipped when it is kept (``ref_side.joins`` reuses one only on side 1's
    chip) or when its reference takes no map parameter, and a side that failed and
    names no chip is left to the compare's own failure handling. A reference that takes fewer
    maps is compared on the maps it takes. ``rounds`` are the timed round copies as ``(result,
    side)``: their times are pooled with the compare's own, so they are held to the same map
   ."""
    from ...smside_cache import worker_refusal
    not_sent = set((prepared.reference_binding or {}).get("not_sent") or ())
    maps = {m.get("name") for m in prepared.params or () if m.get("sm_side_uuid")}
    side0_reads = bool(maps - not_sent)
    sides = [(rr_, i % 2, i == 0) for i, rr_ in enumerate(set_results)]
    checked = []
    for rr_, side, first in sides + [(rr_, s, False) for rr_, s in rounds]:
        if side == 0 and (not side0_reads or (first and side0_kept)):
            continue
        refused = getattr(rr_, "ok", True) is not True
        if refused and not (prov(rr_).get("gpu") or {}).get("uuid") \
                and not worker_refusal(getattr(rr_, "mcp_result", None)):
            # a failed side that names no chip; one that names the wrong chip is checked
            # (a further set's reference that faulted on it left the set unchecked, and the
            # compare passed), and so is one whose map the worker could not measure
            continue
        checked.append(rr_)
    return _sm_side_check(prepared, checked)


def _complete_on_the_maps_chip(cfg, body, context):
    """:func:`complete_launch`, run again while it refuses because its sm_side map was measured
    on another chip than the one the kernel ran on (smside_ops.on_the_maps_chip)."""
    import copy
    from .. import smside_ops
    pristine = copy.deepcopy(body)          # preparing a launch may change the body it reads

    def again(payload):
        # a collected early run made its own attempts (it is a run_launch) and was consumed:
        # running again cannot help
        return (smside_ops.missed_its_chip(payload)
                and not (payload.get("early_run") or {}).get("collected"))
    return smside_ops.on_the_maps_chip(
        getattr(cfg, "data_dir", None),
        lambda n: complete_launch(cfg, body if n == 0 else copy.deepcopy(pristine),
                                  context=context), again)


def compileiq_bench(bench) -> dict:
    """The benchmark a CompileIQ case times: the run's own, or a short default, never a pre-phase,
    because the case carries one kernel from one baseline cubin."""
    return {k: v for k, v in (bench or {"benchtime": 0.1, "warmup": 10}).items() if k != "pre"}


def whole_compare_ask(prepared, side0) -> Optional[dict]:
    """``run_cubin_batch_mcp``'s ``whole_compare`` for a compare whose two sides run together
    (:func:`whole_compare_params`, a pinned reference's order kept). None when there is none."""
    order = (prepared.reference_order
             if prepared.reference_order is not None and side0 == prepared.reference_path
             else None)
    params = whole_compare_params(prepared.args, prepared.params, prepared.tolerances,
                                  getattr(prepared, "predicate", None), order)
    return {"reference": 0, "run": 1, "params": params} if params else None


def repeat_ask(prepared, predicate=None) -> dict:
    """The determinism check's ask for the run under test (``mcp_exec._ask_repeat``): its runs,
    the buffers a compare would judge under ``predicate`` (default the run's own), and the other
    buffers the kernel may write by its signature (an output the run does not judge, a work space
    the plan calls an input), whose pack group is then left unjudged."""
    judged = sorted(whole_compare_params(
        prepared.args, prepared.params, prepared.tolerances,
        predicate if predicate is not None else getattr(prepared, "predicate", None)))
    # a measured table (page_side, side_hash) is an input the worker fills, as the export reads it
    skip = [pi for pi, (a, m) in enumerate(zip(prepared.args, prepared.params))
            if a.get("kind") == "buffer" and pi not in judged
            and m.get("sig_role", m.get("role")) != "input" and not m.get("measured")]
    return {"runs": prepared.repeat, "params": judged, "skip": skip}


def repeat_reply(rr, params) -> Optional[dict]:
    """The reply's ``repeat`` from the run under test's determinism check (``RunResult.repeat``):
    ``{runs, stable, judged, unstable, first_unstable_run}``, buffers by name, ``unstable`` only
    those whose words differed from the first run (``runs`` of the later runs, ``words`` summed
    over them); ``packed`` the members judged as their whole pack group, ``not_judged`` those
    left out because their group holds a buffer the run does not judge, and
    ``unstable_globals`` the module globals the kernel reads that moved. None when the run
    asked for none."""
    rep = getattr(rr, "repeat", None)
    if not isinstance(rep, dict):
        return None
    by_pi = rep["params"]

    def name(pi):
        return params[pi]["name"] if 0 <= pi < len(params) else f"#{pi}"
    out = {"runs": rep["runs"], "stable": rep["stable"],
           "judged": [name(pi) for pi in sorted(by_pi)],
           "unstable": {name(pi): {"runs": v["unstable_runs"], "words": v["unstable_words"]}
                        for pi, v in sorted(by_pi.items()) if v["unstable_runs"]},
           "first_unstable_run": rep.get("first_unstable_run")}
    if rep.get("globals"):
        out["unstable_globals"] = {g: {"runs": v["unstable_runs"], "words": v["unstable_words"]}
                                   for g, v in sorted(rep["globals"].items())}
    packed = [name(pi) for pi, v in sorted(by_pi.items()) if v.get("packed")]
    if packed:
        out["packed"] = packed
    if rep.get("skipped"):
        out["not_judged"] = [name(pi) for pi in rep["skipped"]]
    return out


def whole_compare_params(args, params, tolerances, predicate, order=None) -> dict:
    """``{param: (side 0's param, atol, rtol, elem, argmax_row)}``: every buffer a compare judges,
    with its tolerance, paired with side 0's by its position there (``order``: a reference whose
    order differs), and the row length whose argmax a ``compare: "summary"`` run compares too (None
    for none, plan_layers.mark_argmax_rows). A compare run and each point of a compare sweep ask
    KernelBox to judge these on the GPU."""
    out = {}
    for pi, (a, m) in enumerate(zip(args, params)):
        # a pinned predicate judges every written buffer, a written "input" included
        if a.get("kind") != "buffer" or m.get("probe") or m.get("not_judged") \
                or not acceptance.judged_as_output(m, predicate):
            continue
        pi0 = (order.index(pi) if order is not None and pi in order
               else None if order is not None else pi)
        if pi0 is None:
            continue                    # the reference does not take it: nothing to pair
        t = (tolerances or {}).get(pi) or {}
        out[pi] = (pi0, float(t.get("atol", RUN_DEFAULT_TOL)),
                   float(t.get("rtol", RUN_DEFAULT_TOL)), a["elem"], m.get("argmax_row"))
    return out


class _Sent(SimpleNamespace):
    """What a run read and built before its dispatch, which judging and publishing its results needs
    (:func:`finish_dispatched`). A pending run's submit pickles it into its snapshot for the follow job
    (serve/run_follow.py), so nothing here may hold a lock, a thread or an open file."""


def _follows(prepared) -> bool:
    """Whether this run's dispatch is a submit its follow job collects (serve/run_follow.py): a pending
    sassrun the serve asked to split (``cfg.follow_split``, its run id), except where collecting needs the worker that
    sent it: a pending apply or a phase-A run (their bytes are the worker's), an early run, a run that reads
    an sm_side map (a wrong chip prepares it again), a run on a person's own GPU through their page, and a
    private workspace's run."""
    cfg, subject = prepared.cfg, prepared.subject
    return bool(getattr(cfg, "follow_split", False)) and subject.pending is None \
        and not subject.phase_a and prepared.context.early is None \
        and prepared.context.export_kind is None and prepared.sm_side_uuid is None \
        and not any(m.get("sm_side_uuid") for m in prepared.params or ()) \
        and not getattr(cfg, "page_gpu", False) and not getattr(cfg, "private_workspace", False)


def _stamp_verdict(prepared, uv_kw: dict, ran: dict) -> None:
    """Judge each side's checked bytes in the same scope, with its own schedule warning."""
    from ..cubin_ref import schedule_fields
    subject = prepared.subject
    rec = subject.look.desc.get("lineage") if subject.look is not None else subject.patch_record
    with stages.span("verdict"):
        uv_kw.update(schedule_fields(ran["executed"], rec, frozen=subject.look is not None))
        ref = prepared.reference_meta
        if ref is not None:
            ref.update(schedule_fields(ran["original"], ref, frozen=True))


def _unproven_note(prepared, version_id) -> dict:
    """``{"split_unproven": ...}`` when a side's cubin is the unproven line-split rewrite of
    a verify "off" build, not nvcc's compile, else {}. A phase-A run dispatches phase
    A's unsplit compile, which is nvcc's, so it names no version."""
    from .. import look_measure
    subject = prepared.subject
    mine = None if subject.phase_a else (subject.look.vid if subject.look is not None
                                         else version_id)
    if prepared.compare:
        ref = ((prepared.reference_meta or {}).get("version_id")
               if prepared.reference_meta is not None else version_id)
        sides = (("original", ref), ("patched", mine))
    else:
        sides = (("run", mine),)
    note = look_measure.unproven_note(prepared.cfg, subject.name, sides)
    return {"split_unproven": note} if note else {}


def _listing_doc(prepared):
    """The kernel's current listing, which maps a sanitizer's faults to the user's lines, or None."""
    from ... import items
    from ..listing_src import current_file
    path = current_file(getattr(prepared.cfg, "data_dir", None), prepared.subject.name)
    if path:
        try:
            return json.loads(items.read_payload(path))
        except (OSError, ValueError):
            pass
    return None


def _dispatch(s, runs):
    """Dispatch ``runs`` (a compare's sides and its further input sets, or the one run) in one batch."""
    from . import input_checks
    from ... import kbox_client, mcp_exec
    prepared, side0, n_sets = s.prepared, s.side0, s.n_sets
    # with side 0 in this dispatch, KernelBox judges every element of side 1 against it
    ask = (whole_compare_ask(prepared, side0)
           if prepared.compare and len(runs) == 2 * n_sets else None)
    # one ask per input set: each run is judged against the side 0 just before it
    whole = ([dict(ask, reference=2 * i, run=2 * i + 1) for i in range(n_sets)]
             if ask and n_sets > 1 else ask)
    # the run under test is last even when a kept reference removes side 0
    per_run = ({(1 if n_sets > 1 else len(runs) - 1): {"per_gpu": prepared.per_gpu_plan}}
               if prepared.per_gpu_plan else {})
    # the further sets are judged, not timed. Each loads its modules afresh, so a kernel's
    # __device__ state never carries over from an earlier set, unless neither side keeps any
    # state in its context, or the KernelBox clears it between a session's items: then they
    # reuse the first pair's modules, and a set costs its launch alone
    plain = len(runs) < 2 or input_checks.may_share_context(runs[:2])
    # only a pair that may not share asks the box what it can do, so a plain pair never
    # probes; it reads what this process already knows, for the word below
    caps = {} if len(runs) < 2 else (kbox_client._caps_peek() if plain
                                     else kbox_client.capabilities())
    knows_key = caps.get("run_cubin_own_session") is True
    box_scrubs = caps.get("run_cubin_session_scrub") is True
    # correct only because the box clears the session, so every result must say it did
    cleared = (not plain and box_scrubs
               and input_checks.may_share_context(runs[:2], box_scrubs=True))
    # one input set shares no modules, but its pair still runs grouped on such a box, so its
    # results must say the box cleared the session too
    share = len(runs) > 2 and (plain or cleared)
    # A grouping KernelBox (Modal's warm class always groups) would run a pair's two sides in
    # one CUDA context even when they may not share one, and an edit could then read the
    # local memory the reference left and pass. Each run asks for a session of its
    # own, and a result that ran in a grouped one is refused, as a box too old to know the
    # key would answer.
    apart = not plain and not cleared
    for i in range(2, len(runs)):
        per_run[i] = {"benchmark": None, **({"share_identical_cubins": True} if share else {})}
    if getattr(prepared, "repeat", None) is not None:
        # the determinism check runs the run under test again; side 0 and further sets are not
        at = 1 if n_sets > 1 else len(runs) - 1
        per_run[at] = {**per_run.get(at, {}), "repeat": repeat_ask(prepared)}
    for i in range(len(runs)):
        if cleared:
            per_run[i] = {**per_run.get(i, {}), "require_session_scrub": True}
        if apart:
            per_run[i] = {**per_run.get(i, {}), "require_own_session": True,
                          **({"own_session": True} if knows_key else {})}
        elif knows_key and len(runs) >= 2:
            # this gate's word that they may share, or the box lists the bytes again
            per_run[i] = {**per_run.get(i, {}), "own_session": False}
    # a local KernelBox reuses modules only inside one grouped session, which an untimed
    # compare asks for; a timed one keeps its pair's modules loaded as they were
    # (a lone pair too: one context costs 2 module loads, against 2 contexts' worth without it)
    grouped = len(runs) > 1 and (plain or cleared)
    token = (kbox_client.set_session_opt(True)
             if grouped and not prepared.bench and kbox_client.session_opt() is None else None)
    try:
        # Check after staging and capability reads, including on a retry with both sides.
        if isinstance(prepared.context, GuardedLaunch) and prepared.context.pending is not None:
            prepared.context.check_pending()
        return mcp_exec.run_cubin_batch_mcp(
            runs, gpu_type=prepared.gpu_type,
            **({"whole_compare": whole} if whole else {}),
            **mcp_exec.run_timeout_kw(prepared.timeout, bool(prepared.bench)),
            benchmark=prepared.bench, expected=prepared.expected or None,
            sanitizer=prepared.sanitize,
            **({"bench_rounds": s.rounds} if prepared.compare else {}),
            **({"readback_storage": prepared.readback_storage}
               if prepared.readback_storage != "full" else {}),
            # Off stages no rest of any buffer (readback.stages_rest)
            **({"stage_rest": False} if not stages_rest(prepared) else {}),
            **({"per_run": per_run} if per_run else {}))
    finally:
        if token is not None:
            kbox_client.reset_session_opt(token)


def unconfigured_refusal(why) -> Tuple[int, dict]:
    """A run's refusal while no KernelBox boundary is configured (``why``: mcp_exec.available's)."""
    from ...kbox_client import unconfigured_words
    why, hint = unconfigured_words(why)
    return codeless_refusal(200, "mcp-config", "/api/sassrun executes cubins on a Modal GPU through "
                                               "the KernelBox MCP boundary, which is not configured: "
                                               f"{why}", hint=hint)


def _ready_to_send(prepared):
    """The half of a run before its dispatch -> the :class:`_Sent` its dispatch and :func:`finish_dispatched`
    read, or the refusal that ends the run first. Everything the run reads of its kernel is read here."""
    subject = prepared.subject
    from . import input_checks
    checks = getattr(prepared, "input_checks", None)
    follows = _follows(prepared)
    # the steps up to the item build each have a span, as prepare_launch's do
    from . import ref_side
    with stages.span("backend"):
        from .. import look_measure
        from ... import mcp_exec
        runner_name, _mcp_run_fn, mcp_why = _sassrun_backend()
    if _mcp_run_fn is None:
        return unconfigured_refusal(mcp_why)
    only_set = getattr(prepared, "only_set", None)
    # a box that cannot write NaN and Inf would run plain seeded inputs under this set's label
    if only_set and only_set.get("nonfinite") \
            and not mcp_exec.capability_supported(input_checks.NONFINITE_CAP)[0]:
        return refuse(400, "request", "input_set_refused",
                      f"{input_checks.label(only_set)} cannot run: the GPU server is older and "
                      "cannot add NaN and Inf. Choose several seeds or your inputs.")

    # Shrinks run after the dry return, so previews pay no boundary probe.
    with stages.span("readback_shrinks"):
        # every GPU's copies share the result leg with GPU zero's readback as it now ships (a
        # head glimpse, not its pre-shrink length); past the budget the readback is cut, the
        # copies first, and the reply says what was kept
        _apply_run_readback_shrinks(prepared.args, prepared.params, prepared.expected,
                                    **readback_kw(prepared))
    readback_cut = cut_of(prepared.args, prepared.params, prepared.per_gpu_plan,
                          stages_rest(prepared))
    capture_note = None
    if prepared.capture_by_default and prepared.capture_mode == "outputs":
        _glimpsed = [m["name"] for a, m in zip(prepared.args, prepared.params)
                     if a.get("kind") == "buffer" and m.get("role") == "input"
                     and a.get("glimpse_only")]
        if _glimpsed:
            capture_note = (
                f"inputs {', '.join(_glimpsed)} kept a {_HEAD_ELEMS}-value glimpse (MCP runs "
                "default to capture \"outputs\"; inputs are reproducible seeds); capture: \"both\" "
                "or readback_elements {inputs: ...} reads them back")

    # stack_version names the executed bytes; stack_top is context.
    top_id = subject.patches["stack"][-1] if subject.patches["stack"] else 0
    # A pending apply's bytes have no stack identity until the oracle gate and
    # history activation land.
    stack_version = ("pending" if subject.pending is not None
                     else "frozen" if subject.look is not None
                     else (f"p{subject.patch_id}" if subject.patch_id else "original"))
    # a pending apply's bytes have no patch id yet (never 0, the original)
    shown_pid = None if subject.pending is not None else subject.patch_id
    subject.patch_record = (subject.patches.get("patches", {}).get(str(subject.patch_id))
                            if subject.patch_id else None)

    run_rec = {"schema": _RUN_SCHEMA, "kernel": prepared.function, "symbol": prepared.symbol,
               "launch": prepared.launch, "input": {"resolved": prepared.inputs},
               "stack_version": stack_version, "stack_top": f"p{top_id}" if top_id else "original",
               "runner": runner_name}
    if prepared.reference_launch is not None:
        run_rec["ref_launch"] = prepared.reference_launch
    if prepared.param_bytes is not None:
        run_rec["param_bytes"] = prepared.param_bytes
    if prepared.gpu_type is not None:
        run_rec["gpu_type"] = prepared.gpu_type
    # what the dispatch keeps of these buffers: "selected" or "full" (readback.storage_used)
    run_rec["readback_storage"] = storage_used(prepared.readback_storage, prepared.args)
    if prepared.tolerances:
        # By name, for every output buffer: the verdict used these numbers.
        run_rec["tol"] = {prepared.params[pi]["name"]: dict(t)
                          for pi, t in prepared.tolerances.items()}
    if prepared.expected_meta:
        run_rec["expected"] = {"outputs": prepared.expected_meta,
                               "atol": {n: prepared.expected[pi]["atol"] for pi, n
                                        in zip(prepared.expected, prepared.expected_meta)},
                               "rtol": {n: prepared.expected[pi]["rtol"] for pi, n
                                        in zip(prepared.expected, prepared.expected_meta)}}
    if prepared.resolution.plan_used:
        run_rec["plan"] = {"keys": prepared.resolution.plan_used,
                           **(launch_plan_of((prepared.resolution.plan or {})) or {})}
        if "hash8" not in run_rec["plan"]:
            # an older wire without a plan identity: name the subject
            _pid = ((prepared.resolution.plan or {}).get("plan_id")
                    if isinstance((prepared.resolution.plan or {}), dict) else None)
            _pref = prepared.resolution.body.get("plan")
            run_rec["plan"]["name"] = (
                f"{_pref.get('project')} · {_pref.get('target')}"
                if isinstance(_pref, dict) else f"{subject.name} · {prepared.function}")
            if isinstance(_pid, dict) and isinstance(_pid.get("hash"), str):
                run_rec["plan"]["hash8"] = _pid["hash"][:8]
    with stages.span("version_id"):
        _version_id = artifact_version_id(prepared.cfg, subject.name)
    # A pending apply's bytes, and a phase-A run's, belong to no committed version yet.
    if _version_id is not None and subject.pending is None and not subject.phase_a:
        run_rec["version_id"] = _version_id
    if subject.look is not None:
        run_rec.update(subject.look.record())

    # the bytes each side dispatched ("original": a compare's side 0), and the saved state the
    # executed bytes are, judged before the dispatch
    _ran = {}
    side0 = _rounds = None

    with stages.span("preflight"):
        # read before anything is sent, so an audit that finds a jump table costs no GPU
        static_audit = static_audit_block(prepared)
        from .gpu import gpu_arch_lock_refusal
        _lock = gpu_arch_lock_refusal(
            prepared.gpu_type, (prepared.resolution.plan or {}).get("allowed_arches"))
        if _lock is not None:
            return _lock
        _pre = preflight_refusal(prepared.gpu_type, subject.path)
        if _pre is None and prepared.compare:
            _side0 = prepared.reference_path or subject.base
            if _side0 and os.path.realpath(_side0) != os.path.realpath(subject.path):
                _pre = preflight_refusal(
                    prepared.gpu_type, _side0, "the comparison's reference cubin (side 0)")
    if _pre is not None:
        _pre = name_the_pin(_pre, prepared.resolution.launch_from)
        return 200, (dict(_pre, static_audit=static_audit) if static_audit is not None else _pre)
    if subject.pending is not None and (subject.pending_patch or {}).get("base_sha256"):
        # The base again, after the launch was resolved from it: a rebuild in between
        # would pair the old bytes with the new build's arguments.
        from ..patches import _load_patches as _lp
        moved = _pending_base_rule(
            prepared.cfg, subject.name, _lp(prepared.cfg.workdir, subject.name),
            subject.pending_patch, _base_cubin_sha(prepared.cfg, subject.name))
        if moved is not None:
            return moved

    held = ({} if subject.pending is not None else {subject.path: prepared.subject})
    if subject.pending is None and subject.path == subject.base:
        subject.base_read = True
    if subject.base not in held:
        held[subject.base] = CaptureSubject(
            subject.name, subject.base, subject.base, subject.patches, subject.patch_id, None,
            subject.judged, subject.phase_a, base_read=True)
    if prepared.reference_path is not None:
        held[prepared.reference_path] = CaptureSubject(
            subject.name, subject.base, prepared.reference_path,
            subject.patches, subject.patch_id, None, None,
            reference_sha=prepared.reference_sha, reference_token=prepared.reference_token)
    def _cubin_bytes(path):
        return read_capture_subject(held[path], verb="run")

    layout_sides = []
    with stages.span("cubin_read"):
        if prepared.compare:
            side0 = prepared.reference_path or subject.base
            side0_bytes, stale = _cubin_bytes(side0)
            if stale is not None:
                return stale
            layout_sides.append(("the comparison's side 0", side0_bytes))
        run_bytes = subject.pending
        if run_bytes is None:
            run_bytes, stale = _cubin_bytes(subject.path)
            if stale is not None:
                return stale
    layout_sides.append(("the cubin this run launches", run_bytes))
    audited = (static_audit or {}).get("sha256")
    if audited is not None and audited != hashlib.sha256(run_bytes).hexdigest():
        # the audit read the file before this checked read, which took other bytes
        static_audit = {"error": "the cubin changed between the audit and this run's read of it, so the "
                                 "audit is not of the bytes sent; audit it again"}
    with stages.span("layout_gate"):
        from ..import_verbs import dispatched_layout_refusal
        lay_refusal = dispatched_layout_refusal(prepared.args, prepared.symbol,
                                                tuple(layout_sides))
    if lay_refusal is not None:
        return lay_refusal
    if prepared.compare:
        _ran["original"] = side0_bytes
    _ran["executed"] = run_bytes
    # A checked request sends its state's bytes. Otherwise the alias is judged now, because a
    # build that lands while the run waits for a GPU moves it, but the bytes sent stay the same.
    _ran["measured_version_id"] = subject.expect.vid if subject.expect else measured_build(
        prepared.cfg, subject.name, subject.patch_id, run_bytes)["measured_version_id"]
    t0r = time.monotonic()
    if prepared.compare:
        side0_args = compare_side0_args(prepared)
        # ABBA rounds cancel order effects; a sanitizer run is timed by itself. A phased Compare on a
        # KernelBox that caps each phase runs fewer rounds (mcp_bench.compare_rounds).
        from .. import timing_verdict as _tv
        from ...mcp_bench import compare_rounds
        _rounds = (compare_rounds(prepared.bench, _tv.COMPARE_ROUNDS)
                   if prepared.bench and prepared.sanitize is None else None)
        items = [(side0_bytes,
                  (prepared.reference_symbol if side0 == prepared.reference_path
                   else prepared.symbol),
                  prepared.reference_wire, side0_args)]
        # after a SASS edit side 0 sends what it sent last time, so its kept result may stand in (ref_side.py)
        side0_key = ref_side.key(prepared, side0_bytes, items[0][1], side0_args)
        # A run its follow job collects sends side 0 along: a kept one that did not join side 1 would need a
        # second dispatch from the serve, outside the run's cancel and hand-over, and the follow job's process could
        # not keep this run's side 0 for the worker's next run anyway.
        kept = None if follows else ref_side.take(side0_key)
    else:
        items, side0_key, kept = [], None, None
    items.append((run_bytes, prepared.symbol, prepared.launch_wire,
                  _wire_args(prepared.args, prepared.entry)))
    judged_whole = []
    if checks and "pairs" in checks:
        _ask = whole_compare_ask(prepared, side0)
        judged_whole = [(pi, prepared.params[pi]["name"]) for pi in (_ask or {}).get("params", {})]
        checks = prepared.input_checks = input_checks.fit(
            checks, judged=judged_whole,
            stats_pinned=tier2_wanted(prepared.predicate, [n for _pi, n in judged_whole]),
            supported=lambda cap: mcp_exec.capability_supported(cap)[0])
    n_sets = len(checks["pairs"]) if checks and "pairs" in checks else 1
    if n_sets > 1:
        # each further input set is one more (side 0, run) pair after the compare's own, so
        # every side 0 runs here and a kept one cannot stand in
        kept = None
        for pair in checks["pairs"][1:]:
            args = input_checks.variant(prepared.args, pair)
            if prepared.reference_order is not None and side0 == prepared.reference_path:
                from ..ref_signature import ref_spec
                ref_args = ref_spec(args, prepared.reference_order)
            else:
                ref_args = _wire_args(args, prepared.entry, ref=side0 == prepared.reference_path)
            items += [(*items[0][:3], ref_args), (*items[1][:3], _wire_args(args, prepared.entry))]

    if isinstance(prepared.context, GuardedLaunch) and prepared.context.check_build is not None:
        moved = prepared.context.check_build()
        if moved is not None:
            return moved
    return _Sent(
        prepared=prepared, runner_name=runner_name, checks=checks, only_set=only_set,
        readback_cut=readback_cut, capture_note=capture_note, stack_version=stack_version,
        shown_pid=shown_pid, uv_kw={}, run_rec=run_rec, version_id=_version_id, ran=_ran,
        side0=side0, side0_key=side0_key, kept=kept, items=items, n_sets=n_sets,
        judged_whole=judged_whole, rounds=_rounds, t0r=t0r, follows=follows,
        # the whole-buffer storage each side's buffers take, which the reply states
        storage=storage_reply(prepared, items[0][3] if prepared.compare else None),
        # a submit's id is the one its dispatch drew (cfg.follow_split), which removes the snapshot of a submit that
        # never answered
        run_id=(prepared.cfg.follow_split if follows else new_run_id()) if subject.pending is None else None,
        unproven=_unproven_note(prepared, _version_id),
        defines=look_measure.measured_defines(prepared.cfg, subject.name, subject.look),
        # what only a follow job reads after the kernel may have moved on, read now for it
        nvcc_flags=(_current_nvcc_flags(prepared.cfg, subject.name),) if follows and prepared.compare else None,
        listing=(_listing_doc(prepared),) if follows and prepared.sanitize is not None else None,
        launch_before=((_launch_spec_mod.read_before(prepared.cfg.workdir, subject.name),)
                       if follows and prepared.use_stored and prepared.remember else None),
        plan_hash8=(run_rec.get("plan") or {}).get("hash8"), static_audit=static_audit)


def with_static_audit(s: _Sent, reply):
    """``reply`` (code, payload) of the run ``s`` sent, with the static_audit block its preflight read, if any."""
    code, payload = reply
    # a _Sent built by hand (a test's stand-in) may have no such field
    audit = getattr(s, "static_audit", None)
    if audit is not None and isinstance(payload, dict):
        payload["static_audit"] = audit
    return code, payload


def _execute_prepared_launch(prepared):
    """Dispatch and publish one prepared launch through KernelBox. A pending run's submit (_follows) sends
    its batch and ends with it still waiting for a GPU: its follow job collects the batch and publishes
    the result with :func:`finish_dispatched` (serve/run_follow.py)."""
    s = _ready_to_send(prepared)
    if not isinstance(s, _Sent):
        return s
    from ... import kbox_client
    from .. import run_preboot
    # The verdict store's word on these bytes only labels the reply, and reading it walks the
    # verifier's trees twice (55 ms on a quiet serve), so it is read while the dispatch waits on
    # the GPU rather than before the dispatch.
    stamped = _beside(lambda: _stamp_verdict(prepared, s.uv_kw, s.ran))
    try:
        # once the batch is sent, a GPU boot a build began for a Run of this kernel on this pool at that
        # KernelBox, in any worker, stops before its next send: the Run's own batch keeps the container from
        # there (serve/run_preboot.py; it never raises)
        with run_preboot.stamping_send(prepared.cfg, prepared.subject.name, prepared.gpu_type), \
                (kbox_client.submitting() if s.follows else contextlib.nullcontext()):
            results = _dispatch(s, s.items[1:] if s.kept is not None else s.items)
    except kbox_client.Submitted as e:
        from .. import run_follow
        return run_follow.submitted(s, e.sub, lambda: stamped() / 1000.0)
    except BaseException:
        stamped(quiet=True)             # never left running past the op's scopes
        raise
    # a stamp that outlasts the dispatch is no time of the run's
    s.t0r += stamped() / 1000.0
    return with_static_audit(s, finish_dispatched(s, results))


def _nvcc_flags_of(s: _Sent):
    """The nvcc flags of the kernel's current build, as a follow job's submit read them."""
    if s.nvcc_flags is not None:
        return s.nvcc_flags[0]
    return _current_nvcc_flags(s.prepared.cfg, s.prepared.subject.name)


def finish_dispatched(s: _Sent, results):
    """The half of a run after its dispatch: judge ``results`` (one RunResult per dispatched run) and publish
    them. A follow job (serve/run_follow.py) calls it in the serve with the results of a submit that did not
    wait; it reads what the run was sent with from ``s`` and never the kernel's state now, which may have moved
    on, so every file it writes is the submitted version's."""
    from . import input_checks, ref_side
    from .. import look_measure, timing_verdict as _tv
    from ...json_indent import json_sanitize
    from ... import mcp_exec
    prepared, runner_name, checks, only_set = s.prepared, s.runner_name, s.checks, s.only_set
    subject = prepared.subject
    readback_cut, capture_note, stack_version = s.readback_cut, s.capture_note, s.stack_version
    shown_pid, _uv_kw, run_rec, _version_id, _ran = s.shown_pid, s.uv_kw, s.run_rec, s.version_id, s.ran
    stored_schedule = {**_uv_kw, **schedule_warning(_uv_kw, brief=True)}
    if prepared.compare:
        _uv_kw = stored_schedule
    side0, side0_key, kept, items, n_sets = s.side0, s.side0_key, s.kept, s.items, s.n_sets
    judged_whole, _rounds, t0r = s.judged_whole, s.rounds, s.t0r
    # a follow job may collect a submit whose snapshot predates the storage block
    storage = getattr(s, "storage", None)

    def dispatch(runs):
        return _dispatch(s, runs)

    def _stack_match(actual_sha):
        if not subject.patch_id or subject.patch_record is None:
            return None
        recorded = subject.patch_record.get("sha256")
        return None if recorded is None else (
            str(recorded).lower() == str(actual_sha or "").lower())

    def _prov(rr_):
        raw = getattr(rr_, "mcp_result", None)
        return mcp_exec.run_provenance(raw) if raw else {}

    def _side_ms(rr_, total_ms):
        raw = getattr(rr_, "mcp_result", None)
        t = (raw or {}).get("timings") or {}
        if isinstance(t.get("container_total_s"), (int, float)):
            return round(t["container_total_s"] * 1000.0, 1)
        return total_ms


    def _name_measured(payload_):
        # the saved state the dispatched bytes are, which a client echoes as expect_version
        # (serve/expect_version.py); None when no saved state holds them, as for a pending build
        if "executed" in _ran:
            payload_.setdefault("measured_version_id", _ran["measured_version_id"])

    def _san_block(rr_, side=None):
        """A side's sanitizer report, faults mapped to SASS by the bytes dispatched, not re-read."""
        rep = getattr(rr_, "sanitizer", None)
        if not rep:
            return None
        rep = sanitize_ops.annotate(
            rep, cubin_bytes=_ran.get(
                "original" if side == "original" else "executed"),
            symbol=prepared.symbol)
        # the executed line info names the split copy's lines: map to the user's
        if isinstance(rep, dict) and rep.get("faults"):
            rep = sanitize_ops.original_lines(rep, _san_artifact(), symbol=prepared.symbol)
        return rep

    _san_art: dict = {}

    def _san_artifact():
        if "doc" not in _san_art:
            # a follow job's is the listing as the run was sent
            _san_art["doc"] = s.listing[0] if s.listing is not None else _listing_doc(prepared)
        return _san_art["doc"]

    def _unproven():
        return s.unproven

    def _run_fail(rr_, ms_, side=None, withhold=None):
        """The failure reply of one side; ``withhold`` is why no time of the dispatch stands."""
        p = {"ok": False, "stage": rr_.detail.get("stage", "run"), "code": rr_.code,
             "error": plain_run_words(rr_.reason), "detail": json_sanitize(rr_.detail), "name": subject.name,
             "function": prepared.function, "patch_id": shown_pid, "elapsed_ms": ms_,
             "runner": runner_name, **_uv_kw, **_unproven()}
        if only_set:
            p["input_set"] = input_checks.input_set_of(only_set, None, compare=prepared.compare)
        if rr_.detail.get("hint"):
            p["hint"] = rr_.detail["hint"]
        _san = _san_block(rr_, side)
        if _san is not None:
            p["sanitizer"] = json_sanitize(_san)
            _head = sanitize_ops.headline(_san)
            if _head:
                p["sanitizer_headline"] = _head
        ex = _prov(rr_)
        _eb = ex.get("benchmark") if isinstance(ex, dict) else None
        if isinstance(_eb, dict) and "withheld" not in _eb and withhold:
            from .. import timing_verdict as _tv
            ex["benchmark"] = _tv.withheld_block(_eb, withhold)
        elif isinstance(_eb, dict) and "withheld" not in _eb \
                and (_eb.get("verify") or {}).get("ok") is False:
            # a failed verify's time reaches no reader, on a failed run too
            from .. import timing_verdict as _tv
            ex["benchmark"] = _tv.withheld_block(
                _eb, "the benchmark verify failed (its check launch did not "
                     "reproduce the outputs), so no time stands")
        if ex:
            p["execution"] = ex
        if side is not None:
            p["side"] = side
            # what the page's debug offer calls that side
            p["compared_with"] = "reference" if prepared.reference_meta is not None else "original"
            if prepared.reference_meta is not None:
                p["reference"] = prepared.reference_meta
        _side_dl = (prepared.reference_default_launch if side == "original"
                    else prepared.default_launch)
        if _side_dl:
            # the reference side is judged on its own ref_launch, per dim
            p["default_launch"] = _side_dl
        _side_reach = side_smem_reach(prepared, side)
        if _side_reach:
            # the shared extent the side's launch did not give: the likely fault
            p["smem_reach"] = _side_reach
        p = lead_with_sanitizer(p)
        p["where"] = where_block(prepared.gpu_type, subject.path)
        return 200, p
    if kept is not None:
        if results[0].ok and not ref_side.joins(kept, results[0]):
            kept, results = None, dispatch(items)    # another chip or other inputs: both sides again, in one dispatch
        else:
            results = [kept, *results]
    if prepared.compare:
        # the compare's own pair, then the further input sets' pairs, then its ABBA copies
        set_results = results[:2 * n_sets]
        rr0, rr1, rr_rounds = results[0], results[1], results[2 * n_sets:]
        if kept is None and not s.follows:
            # as it ran, before the remap below: side 0's params in its own order
            _order0 = (prepared.reference_order if prepared.reference_order is not None
                       and side0 == prepared.reference_path else None)
            ref_side.keep(side0_key, rr0, prepared,
                          [prepared.params[i] for i in _order0] if _order0 is not None
                          else prepared.params)
        if prepared.reference_order is not None and side0 == prepared.reference_path and rr0.ok:
            from ..ref_signature import remap_result as _remap
            _remap(rr0, prepared.reference_order, len(prepared.args))
            for r in set_results[2::2]:
                if r.ok:
                    _remap(r, prepared.reference_order, len(prepared.args))
        total_ms = _ms(t0r)
        ms0, ms1 = _side_ms(rr0, total_ms), _side_ms(rr1, total_ms)
        # a failed side's reply keeps no time of a dispatch split across chips either
        from ...mcp_result import batch_gpus
        _all = [*set_results, *rr_rounds]
        _gpus = batch_gpus([getattr(r, "mcp_result", None) for r in _all],
                           [bool(getattr(r, "ok", False)) for r in _all])
        _split = (_tv.split_gpus_why(_gpus["uuids"]) if prepared.bench and _gpus["same_gpu"] is False
                  else None)
        if not rr0.ok and not (not rr1.ok and (rr0.detail or {}).get("sibling")):
            return _run_fail(rr0, ms0, "original", withhold=_split)
        if not rr1.ok:
            return _run_fail(rr1, ms1, "patched", withhold=_split)
        executed, dispatch_ms = rr1, total_ms
    else:
        (rr,) = results
        elapsed_ms = _ms(t0r)
        if not rr.ok:
            return _run_fail(rr, elapsed_ms)
        executed, dispatch_ms = rr, elapsed_ms
    # the reply and the record say the storage each side's dispatch used, which its encoder
    # decides from the capabilities it reads then, not what prepare expected (readback.storage_ran)
    storage = storage_ran(storage, executed, rr0 if prepared.compare else None)
    if storage:
        run_rec["readback_storage"] = storage["used"]
    # A pending verdict holds only for the bytes whose digest came back.
    if subject.pending is not None and executed.cubin_sha256 != \
            hashlib.sha256(subject.pending).hexdigest():
        return 200, {"ok": False, "stage": "pending-drift",
                     "name": subject.name, "function": prepared.function,
                     "error": "dispatched bytes drifted from the applied cubin",
                     "elapsed_ms": dispatch_ms}

    _input_set = input_checks.input_set_of(only_set, checks, compare=prepared.compare)
    if prepared.compare:
        matches = None if subject.pending is not None else _stack_match(rr1.cubin_sha256)
        orig_rec = {"patch_id": 0, "sha256": rr0.cubin_sha256, **_dispatch_note(rr0), **ref_side.note(rr0)}
        if prepared.reference_meta is not None:
            orig_rec["ref_version_id"] = prepared.reference_meta["version_id"]
        if prepared.reference_binding is not None:
            orig_rec["ref_binding"] = prepared.reference_binding
        run_rec["cubins"] = {"original": orig_rec, "patched": _cubin_row(subject, rr1, matches)}
        if _dispatch_note(rr1):
            run_rec["cluster_injected"] = _dispatch_note(rr1)["cluster_injected"]
        _not_sent = (prepared.reference_binding or {}).get("not_sent") or ()
        # Judged on raw floats, before NaN/Inf become strict JSON tokens.
        with stages.span("compare"):    # a Python pass over every read-back value
            compare_raw = compare_outputs(rr0, rr1, prepared.params, prepared.tolerances,
                                           strict_whole=prepared.param_bytes is not None,
                                           predicate=prepared.predicate, not_sent=_not_sent)
            run_rec["compare"] = json_sanitize(compare_raw)
        executed_ref = (prepared.reference_meta or {}).get("version_id")
        if prepared.predicate is None or executed_ref is None:
            predicate_stale = None
        elif prepared.authored_for is None:
            predicate_stale = True
        else:
            predicate_stale = prepared.authored_for != executed_ref
        numscope_block = ns_summary = None
        ns_reports: list = []                   # published as the run's once it is stored
        if prepared.numscope or tier2_wanted(
                prepared.predicate, [c["name"] for c in compare_raw
                            if acceptance.judged_as_output(c, prepared.predicate)]):
            with stages.span("numscope"):
                numscope_block, ns_summary = _numscope_tier2(
                    prepared.cfg, subject.name, rr0, rr1,
                    _tier2_rows(compare_raw, prepared.predicate),
                    salt=_numscope_salt(prepared.symbol, run_rec.get("launch"), subject.patch_id,
                                        run_rec.get("ref_launch"),
                                        prepared.reference_wire.get("grid_expr")),
                    report_sink=ns_reports, data_words=input_set_words(
                        _input_set.get("label"), ", ".join(_input_set.get("others") or ())))
        _meta_by = {m.get("name"): m for m in prepared.params}
        verdict = acceptance.evaluate(
            compare_raw, predicate=prepared.predicate, numscope_summary=ns_summary,
            # Only unconsumed reference inputs may drop out; a missing written row fails closed.
            expected_outputs=[
                n for n in _present_buffer_names(rr0, rr1, prepared.params)
                if n not in _not_sent or (
                    prepared.predicate is not None and acceptance.judged_as_output(
                        _meta_by.get(n) or {}, prepared.predicate))])
        _name_not_sent(verdict, _not_sent, prepared.args, prepared.params)
        if checks:
            def evaluate_set(left, right, rows, names):
                # each output judged whole must have its row; an input read back nothing has none
                return acceptance.evaluate(rows, predicate=prepared.predicate,
                                           expected_outputs=names)
            verdict = input_checks.judge(prepared, set_results, verdict, compare_raw,
                                         judged=judged_whole, evaluate=evaluate_set)
        verdict["predicate_stale"] = predicate_stale
        verdict["authored_for_version_id"] = prepared.authored_for
        execution = _prov(rr1)
        if execution:
            run_rec["execution"] = execution
        from ...mcp_bench import abba_plan
        _copies = (abba_plan(prepared.bench, 1 + len(rr_rounds) // 2)[1]
                   if rr_rounds and prepared.bench else [])
        wrong_chip, in_place = _compare_maps_check(
            prepared, set_results, kept is not None, _prov,
            [(rr_, side) for rr_, (side, _b) in zip(rr_rounds, _copies)])
        if wrong_chip is not None:
            return wrong_chip
        # Reference defines are shown only when known and different.
        _reply_defines = s.defines
        # both sides' frozen define sets when they differ: the call is between two programs
        _built = look_measure.built_defines(
            prepared.cfg, subject.name,
            (prepared.reference_meta or {}).get("version_id"), _version_id)
        with stages.span("side_payload"):
            _side0 = dict(run_side_payload(rr0, 0, prepared.params, ms0), **ref_side.note(rr0))
            _side1 = run_side_payload(rr1, shown_pid, prepared.params, ms1)
        payload = {"ok": True, "stage": "done", "mode": "compare", "name": subject.name,
                   "function": prepared.function, "symbol": prepared.symbol,
                   "patch_id": shown_pid, "params": reply_params(prepared.params),
                   "run": run_rec, "runner": runner_name,
                   "original": _side0, "patched": _side1,
                   **(_reply_defines or {}),
                   **({"ref_defines": prepared.reference_defines}
                      if prepared.reference_defines
                      and prepared.reference_defines != (_reply_defines or {}).get("defines")
                      else {}),
                   **({"built_defines": _built} if _built else {}),
                   **_unproven(),
                   "verdict": json_sanitize(verdict),
                   **({"ref_launch": prepared.reference_launch}
                      if prepared.reference_launch else {}),
                   **({"input_set": _input_set} if _input_set else {}),
                   **_uv_kw,
                   "work_key": _work_key(prepared),
                   "elapsed_ms": total_ms}
        _trunc = [dict(t, side=_side_k)
                  for _side_k in ("original", "patched")
                  for t in payload[_side_k].get("readback_truncated") or ()]
        if _trunc:
            run_rec["readback_truncated"] = _trunc
            payload["readback_truncated"] = _trunc
            payload["readback_note"] = readback_note(_trunc)
        if capture_note:
            payload["capture_note"] = capture_note
        if readback_cut:
            payload["readback_cut"] = readback_cut
            run_rec["readback_cut"] = readback_cut
        if prepared.symbolic_view:
            for _side_k in ("original", "patched"):
                _sl = payload[_side_k].get("launch")
                if isinstance(_sl, dict):
                    payload[_side_k]["launch"] = _side_launch_view(
                        _sl, prepared.symbolic_view,
                        (prepared.reference_launch_request
                         if isinstance(prepared.reference_launch_request, dict) else None)
                        if _side_k == "original" else None)
        if numscope_block is not None:
            # with no `ref`, both sides are builds of this artifact
            _cur_flags = _nvcc_flags_of(s)
            _bnote = compare_build_note(
                _cur_flags, prepared.reference_nvcc_flags if prepared.reference_meta is not None
                else _cur_flags)
            if _bnote:
                numscope_block["build_note"] = _bnote
            payload["numscope"] = numscope_block
        # racecheck/initcheck report on runs that succeed too
        for _side_k, _side_rr, _side_tag in (("original", rr0, "original"), ("patched", rr1, None)):
            _san = _san_block(_side_rr, _side_tag)
            if _san is not None:
                payload[_side_k]["sanitizer"] = json_sanitize(_san)
                _head = sanitize_ops.headline(_san, failed=False)
                if _head:
                    payload[_side_k]["sanitizer_headline"] = _head
        if payload.get("patched", {}).get("sanitizer") is not None:
            payload["sanitizer"] = payload["patched"]["sanitizer"]
            if payload["patched"].get("sanitizer_headline"):
                payload["sanitizer_headline"] = payload["patched"]["sanitizer_headline"]
        _rep = repeat_reply(rr1, prepared.params)
        if _rep is not None:
            payload["repeat"] = run_rec["repeat"] = _rep
        if prepared.expected:
            for _side, _rr in (("original", rr0), ("patched", rr1)):
                payload[_side]["expected_verdict"] = expected_verdict(
                    _rr, prepared.params, prepared.args, prepared.expected)
                attach_output_verdicts(payload[_side])
            payload["expected_verdict"] = payload["patched"]["expected_verdict"]
        if prepared.reference_meta is not None:
            payload["reference"] = prepared.reference_meta
        if getattr(prepared, "expected_skipped", False):
            payload["expected_skipped"] = True
        if prepared.reference_binding is not None:
            payload["ref_binding"] = prepared.reference_binding
        _sides = compare_side_labels(
            prepared.reference_meta, _version_id if subject.pending is None else "(pending build)",
            shown_pid)
        payload["sides"] = _sides
        if in_place:
            payload["sm_side_remeasured"] = in_place
        for _k, _rr in (("original", rr0), ("patched", rr1)):
            _b = (getattr(_rr, "mcp_result", None) or {}).get("benchmark")
            if _b:
                payload[_k]["benchmark"] = (dict(_b, side=_sides[_k])
                                            if isinstance(_b, dict) else _b)
            _wt = (getattr(_rr, "mcp_result", None) or {}).get("timings")
            if isinstance(_wt, dict):
                payload[_k]["worker_timings"] = json_sanitize(_wt)
        if _rounds:
            _br = _tv.bench_rounds_block(rr0, rr1, rr_rounds, prepared.bench)
            payload["bench_rounds"] = _br
            for _k in ("original", "patched"):
                _pooled = _tv.pool_side([
                    it["benchmark"] for it in _br["items"]
                    if it["side"] == _k and it.get("ok")
                    and isinstance(it.get("benchmark"), dict)])
                _b0 = payload[_k].get("benchmark")
                if _pooled is not None and isinstance(_b0, dict):
                    # the side's time over every round it ran, in the worker's block shape
                    payload[_k]["benchmark"] = dict(_b0, **_pooled, side=_sides[_k])
                    if isinstance(_b0.get("pre_steps"), dict) \
                            and isinstance(_pooled.get("pre_steps"), dict):
                        # round 0's echo (its when), with the counts over every round
                        payload[_k]["benchmark"]["pre_steps"] = dict(_b0["pre_steps"],
                                                                     **_pooled["pre_steps"])
        # a withheld round or a failed benchmark verify: no time of this run reaches any reader
        _tv.withhold_times(payload)
        # the interval tables and series go to the run's payloads, the reply keeps summaries
        _rid = s.run_id
        _power_rec = _keep_power(prepared, payload, _rid,
                                 _power_items([rr0, rr1, *rr_rounds], payload.get("bench_rounds"),
                                              ("original", "patched")),
                                 sides=_tv.COMPARE_SIDES, execution_side=("patched", 0))
        _pb = probe_block(prepared.args, prepared.params,
                          (payload["patched"].get("benchmark")
                           if isinstance(payload.get("patched"), dict) else None))
        if _pb is not None:
            payload["probes"] = _pb
            for _k, _rr in (("original", rr0), ("patched", rr1)):
                if isinstance(payload.get(_k), dict):
                    _cc = _code_cold(_rr, payload[_k].get("outputs"), prepared)
                    if _cc is not None:
                        payload[_k]["code_cold"] = _cc
        _rw = _role_warning([("original", rr0), ("patched", rr1)], prepared.params, prepared.args,
                        getattr(prepared.resolution, "plan", None))
        if _rw:
            payload["role_warning"] = _rw
        if execution:
            payload["execution"] = execution
        _dig = run_digests.output_digests(payload["patched"]["outputs"], prepared.params)
        payload["digests"] = run_digests.short(_dig)
        if storage:
            payload["readback_storage"] = storage
        if subject.pending is not None:
            payload["pending_apply"] = True
            payload["persisted"] = False
            payload["persist_note"] = _PENDING_NOTE
        else:
            if prepared.promotion_note:
                payload["patch_note"] = prepared.promotion_note
            with stages.span(stages.PERSIST):
                from .. import look_measure
                _subj_defines = s.defines
                payload["run_id"] = persist_run_record(prepared.cfg, {
                    "kind": "sassrun", "mode": "compare", "artifact": subject.name,
                    "function": prepared.function, "patch_id": subject.patch_id,
                    "stack_version": stack_version, "ok": True, **_uv_kw,
                    "digests": _dig, "inputs_key": run_digests.inputs_key(prepared.args),
                    # the storage each side's dispatch used, as the reply states it
                    **({"readback_storage": storage["used"]} if storage else {}),
                    **({"side0_readback_storage": storage["side0_used"]}
                       if storage and storage.get("side0_used") else {}),
                    "version_id": _version_id, "cubin_sha256": rr1.cubin_sha256,
                    "original_cubin_sha256": rr0.cubin_sha256,
                    **({"ref_version_id": prepared.reference_meta["version_id"],
                        "reference": prepared.reference_meta}
                       if prepared.reference_meta is not None else {}),
                    **(_subj_defines or {}),
                    # absent ref_defines means same or unknown, never cleared
                    **({"ref_defines": prepared.reference_defines}
                       if prepared.reference_defines
                       and prepared.reference_defines != (_subj_defines or {}).get("defines")
                       else {}),
                    **({"built_defines": _built} if _built else {}),
                    **({"split_unproven": payload["split_unproven"]}
                       if payload.get("split_unproven") else {}),
                    "acceptance": {
                        "pass": bool(verdict.get("pass")), "tier": verdict.get("tier"),
                        "reasons": [str(r)[:200] for r in (verdict.get("reasons") or [])][:4],
                        "predicate": prepared.predicate is not None,
                        "predicate_stale": predicate_stale,
                        # a pass on a sample says so in history too
                        **({"notes": [str(n)[:200] for n in verdict["notes"]][:4]}
                           if verdict.get("notes") else {}),
                    },
                    **_execution_record(prepared, execution, runner_name, total_ms),
                    **expected_row(payload.get("expected_verdict"),
                                    (prepared.resolution.plan or {})),
                    **_plan_warning_row(prepared),
                    **outcome_row(payload), **_power_rec}, run_id=_rid)
            payload["persisted"] = run_row_persisted(prepared.cfg, payload["run_id"])
            if payload["persisted"] and _power_rec:
                from .. import power_store
                power_store.mirror(prepared.cfg, payload["run_id"], subject.name)
            if not payload["persisted"]:
                payload["persist_warning"] = (
                    "this run could NOT be catalogued in rindex.json: the acceptance verdict in "
                    "this response is real but exists only here, so it will not appear in the "
                    "experiment tree or any other later reader — re-run to record it")
        # the run judged is stored now, so its numscope report is its capture and goes with it
        publish_numscope_reports(prepared.cfg, subject.name, ns_reports,
                                 payload.get("run_id") if payload.get("persisted") else None)
        _h5_held: set = set()
        _h5_caps: dict = {}
        _file_id = payload.get("run_id") or new_run_id()
        # in flight until the publish has stored it, so no other run's .h5 rule removes it first
        with h5_in_flight(prepared.cfg, (_file_id,)), stages.span("h5"):
            _publish_completed_launch(prepared, payload, run_rec, shown_pid, _file_id, (rr0, rr1),
                                      per_gpu=rr1.per_gpu, held=_h5_held, caps=_h5_caps)
        mark_held(payload, _h5_held, compare_raw, _h5_caps)
        _remember_completed_launch(prepared, s.launch_before)
        if matches is False:
            payload["stale_warning"] = (
                f"the p{subject.patch_id} cubin on disk (sha256 {rr1.cubin_sha256[:12]}) no "
                f"longer matches the patch-stack record "
                f"({(subject.patch_record or {}).get('sha256', '?')[:12]}) — the stack changed "
                "since this cubin was written; this verdict is for the ON-DISK "
                "cubin, not the recorded stack state")
        # pending runs read timing history but write no row
        _timing = _record_bench_run(
            prepared.cfg, subject.name, payload if payload.get("persisted", True)
            else {**payload, "run_id": None}, write=subject.pending is None)
        if _timing is not None:
            payload["timing"] = _timing
        # The reply carries a head of each buffer the .h5 holds whole (8 MB for three 1024x1024
        # buffers otherwise), unless the request asked for every value.
        if prepared.readback_mode != "all":
            trim_compare_values(payload, _h5_held, compare_raw)
        if payload.get("persisted"):
            # The Overview's buffer table, stored beside the run once the trim has left the
            # original side whole where the .h5 does not hold it (records.py table_of).
            store_table(prepared.cfg, subject.name, payload["run_id"], table_of(payload))
        if prepared.reference_meta is not None:
            # a pinned reference built with other math is not this edit's baseline
            payload = lead_with_math_warning(
                payload, prepared.reference_nvcc_flags,
                _nvcc_flags_of(s), ("reference", "current"))
        _name_measured(payload)
        return 200, payload

    matches = None if (subject.phase_a or subject.pending is not None) \
        else _stack_match(rr.cubin_sha256)
    run_rec["cubins"] = {"executed": _cubin_row(subject, rr, matches)}
    if _dispatch_note(rr):
        run_rec["cluster_injected"] = _dispatch_note(rr)["cluster_injected"]
    execution = _prov(rr)
    if execution:
        run_rec["execution"] = execution
    wrong_chip, in_place = _sm_side_check(prepared, [rr])
    if wrong_chip is not None:
        return wrong_chip
    with stages.span("side_payload"):
        side = run_side_payload(rr, shown_pid, prepared.params, elapsed_ms)
    if side.get("readback_truncated"):
        run_rec["readback_truncated"] = side["readback_truncated"]
    payload = {"ok": True, "stage": "done", "name": subject.name,
               "function": prepared.function, "symbol": prepared.symbol, "patch_id": shown_pid,
               **({"input_set": _input_set} if _input_set else {}),
               "launch": dict(rr.launch, **prepared.symbolic_view),
               "params": reply_params(prepared.params), "outputs": side["outputs"],
               "stdout": side["stdout"],
               "cubin_sha256": rr.cubin_sha256, "run": run_rec,
               **(s.defines or {}),
               **_unproven(),
               "runner": runner_name, **_uv_kw,
               "work_key": _work_key(prepared),
               "elapsed_ms": elapsed_ms}
    if in_place:
        payload["sm_side_remeasured"] = in_place
    if getattr(prepared, "expected_skipped", False):
        payload["expected_skipped"] = True
    if side.get("readback_truncated"):
        payload["readback_truncated"] = side["readback_truncated"]
        payload["readback_note"] = readback_note(side["readback_truncated"])
    if capture_note:
        payload["capture_note"] = capture_note
    if readback_cut:
        payload["readback_cut"] = readback_cut
        run_rec["readback_cut"] = readback_cut
    _dig = run_digests.output_digests(side["outputs"], prepared.params)
    _ikey = run_digests.inputs_key(prepared.args)
    _iprints = run_digests.input_fingerprints(prepared.args, prepared.params)
    payload["digests"] = run_digests.short(_dig)
    if storage:
        payload["readback_storage"] = storage
    _san = _san_block(rr)
    if _san is not None:
        payload["sanitizer"] = json_sanitize(_san)
        _head = sanitize_ops.headline(_san, failed=False)
        if _head:
            payload["sanitizer_headline"] = _head
    _rep = repeat_reply(rr, prepared.params)
    if _rep is not None:
        payload["repeat"] = run_rec["repeat"] = _rep
    _b = (getattr(rr, "mcp_result", None) or {}).get("benchmark")
    if _b:
        payload["benchmark"] = _b
    _pb = probe_block(prepared.args, prepared.params, _b)
    if _pb is not None:
        payload["probes"] = _pb
        _cc = _code_cold(rr, side["outputs"], prepared)
        if _cc is not None:
            payload["code_cold"] = _cc
    _rw = _role_warning([(None, rr)], prepared.params, prepared.args,
                        getattr(prepared.resolution, "plan", None))
    if _rw:
        payload["role_warning"] = _rw
    if prepared.expected:
        payload["expected_verdict"] = expected_verdict(rr, prepared.params, prepared.args,
                                                        prepared.expected)
        attach_output_verdicts(payload)
    if prepared.numscope:
        # tier 2 differences two sides; a single run has nothing to compare against
        payload["numscope"] = {"stage": "unavailable",
                               "why": "tier-2 evidence compares two sides — pass 'compare': true "
                                      "(optionally with 'ref')"}
    if execution:
        payload["execution"] = execution

    # A failed benchmark verify: no time of this run reaches any reader (run_outcome.py), and
    # then the interval tables and series go to the run's payloads, the reply keeps summaries.
    from .. import timing_verdict as _tv
    _tv.withhold_times(payload)
    _rid = s.run_id
    # in flight from its power files on, until the run is stored: by the publish, or for a
    # phase-A run by its hold below, which stores it at once when its build's verify has landed.
    # Neither another run's .h5 rule nor the size rule's scratch tier takes its files meanwhile
    # (run_h5.in_flight), and an early run's thread may hold no family lease.
    _marks = contextlib.ExitStack()
    with _marks:
        if _rid is not None:
            _marks.enter_context(h5_in_flight(prepared.cfg, (_rid,)))
        _power_rec = _keep_power(prepared, payload, _rid, _power_items([rr], None, ("run",)))

        _same_as = prepared.resolution.body.get("same_as")
        if _same_as == run_digests.AUTO:
            # the last comparable run, only where the plan's [expected] does not judge this one
            if payload.get("expected_verdict") is None:
                payload["same_as"] = _auto_same_as(prepared, subject.name, _dig, _ikey, _iprints, _rid)
        elif isinstance(_same_as, str):
            # before the record and the ledger: outcome reads it, and a differ is no win
            payload["same_as"] = run_digests.same_as_block(
                prepared.cfg.data_dir, _same_as, _dig, _ikey,
                position_salted=run_digests.position_salted(prepared.args, prepared.params),
                probes=probe_names(prepared.args, prepared.params),
                outputs=prepared.resolution.body.get("same_as_outputs"), inputs=_iprints,
                measured=run_digests.has_measured_input(prepared.args))

        def _single_record(version_id):
            return {
                "kind": "sassrun", "mode": "single", "artifact": subject.name,
                "function": prepared.function, "patch_id": subject.patch_id,
                "stack_version": stack_version, "ok": True, **stored_schedule,
                "digests": _dig, "inputs_key": _ikey,
                # the storage its digests came from: a same_as naming this run says why they are null
                **({"readback_storage": storage["used"]} if storage else {}),
                # per-name input prints: same_as_outputs' shared-inputs rule
                **({"inputs": _iprints} if _iprints else {}),
                "version_id": version_id,
                "cubin_sha256": rr.cubin_sha256,
                **(subject.look.record() if subject.look is not None else {}),
                **(s.defines or {}),
                **({"split_unproven": payload["split_unproven"]}
                   if payload.get("split_unproven") else {}),
                **_execution_record(prepared, execution, runner_name, elapsed_ms),
                **expected_row(payload.get("expected_verdict"), (prepared.resolution.plan or {})),
                # a phase-A run's record is stored when its build lands, and keeps the warning too
                **_plan_warning_row(prepared), **_power_rec, "table": table_of(payload),
                # the outcome and withheld time, as a compare's record keeps them
                **outcome_row(dict(payload, run_id=payload.get("run_id") or _rid))}

        held_record = None
        if subject.phase_a:
            payload["phase_a"] = True
            # The id now, so the reply and the .h5 export name the run; the record when the build's
            # verify lands, since only then does the build have a version id (serve/phase_a_runs.py).
            payload["run_id"] = _rid
            held_record = dict(_single_record(None), phase_a=True,
                               created_at=utc_stamp())
        elif subject.pending is not None:
            payload["pending_apply"] = True
            payload["persisted"] = False
            payload["persist_note"] = _PENDING_NOTE
        else:
            if prepared.promotion_note:
                payload["patch_note"] = prepared.promotion_note
            with stages.span(stages.PERSIST):
                # the version read before the dispatch: a build that lands while the run waits
                # for a GPU moves the alias, but the bytes sent were still the old version
                payload["run_id"] = persist_run_record(
                    prepared.cfg, _single_record(_version_id), run_id=_rid)
            if _power_rec:
                from .. import power_store
                power_store.mirror(prepared.cfg, payload["run_id"], subject.name)
        _file_id = payload.get("run_id") or new_run_id()
        if _file_id != _rid:                # a pending apply's file, or a run that was not stored
            _marks.enter_context(h5_in_flight(prepared.cfg, (_file_id,)))
        _h5_held: set = set()
        _h5_caps: dict = {}
        with stages.span("h5"):
            _publish_completed_launch(prepared, payload, run_rec, shown_pid, _file_id, (rr,),
                                      per_gpu=rr.per_gpu, held=_h5_held, caps=_h5_caps)
        mark_held(payload, _h5_held, saved=_h5_caps)
        _remember_completed_launch(prepared, s.launch_before)
        if matches is False:
            payload["stale_warning"] = (
                f"the p{subject.patch_id} cubin on disk no longer matches the patch-stack "
                "record — the stack changed since this cubin was written")
        if subject.look is not None:
            payload.update(subject.look.record())
        # a phase-A run's rows wait with its record: the rows this reply would have written
        held_rows = _ledger_entries_from_run(payload) if held_record is not None else None
        _timing = _record_bench_run(prepared.cfg, subject.name, payload,
                                    write=not subject.phase_a and subject.pending is None)
        if _timing is not None:
            if subject.look is not None:
                _timing.update(look_measure.timing_note())
            payload["timing"] = _timing
            # a Compare draws no launch times (timing_block), so only a single run says they went
            note_withheld_launch_times(prepared.bench, _timing)
        if held_record is not None:
            payload.update(_hold_phase_a_run(prepared, payload, held_record, held_rows))
        # The default window's values live in the .h5; the reply keeps its glimpse, as when it
        # rode as one, unless the request asked for every value.
        if prepared.readback_mode != "all":
            trim_default_values(payload, _h5_held, prepared.params)
    _name_measured(payload)
    return 200, payload


def _hold_phase_a_run(prepared, payload, record, rows) -> dict:
    """File a phase-A run's record and bench rows under its build's token -> the reply's
    ``persisted``, ``persist_pending`` and ``persist_note`` (serve/phase_a_runs.py)."""
    from .. import phase_a_runs
    from .gates import snapshot_token
    subject = prepared.subject
    try:
        from ... import sassflow
        # the code image a failed proof compares with the persisted cubin's
        code_sha = sassflow._nondebug_sha(subject.path)
    except Exception:
        code_sha = None
    try:
        st = phase_a_runs.hold(
            prepared.cfg, subject.name, snapshot_token(subject.path), payload["run_id"], record,
            rows or [], early=prepared.context.early is not None, code_sha=code_sha,
            h5=payload.get("h5_path"))
    except Exception as e:
        st = {"state": "unheld", "why": f"{type(e).__name__}: {e}"[:200]}
    return phase_a_runs.reply_fields(st)


def complete_launch(cfg: _OpConfig, body: dict, *, context=None) -> Tuple[int, dict]:
    """Prepare and consume one launch without entering an HTTP handler."""
    prepared, reply = prepare_launch(cfg, body, context=context)
    if reply is not None:
        return reply
    if prepared.context.export_kind is not None:
        facts, refusal = _export_prepared_launch(prepared)
        return refusal if refusal is not None else (200, {"ok": True, **facts})
    if prepared.dry_run:
        if getattr(prepared.subject, "expect", None) is not None \
                and prepared.subject.pending is None:
            from .. import expect_version
            moved = expect_version.check_file(prepared.subject.expect, prepared.subject.path,
                                              prepared.subject.name, prepared.subject.patch_id)
            if moved is not None:
                return moved
        if getattr(prepared.subject, "built", None) is not None:
            from .. import expect_version
            moved = expect_version.check_built_file(
                prepared.subject.built, prepared.subject.base, prepared.subject.name,
                prepared.subject.patch_id) or expect_version.check_built_apply(
                prepared.subject.built, prepared.subject.patch_record, prepared.subject.name,
                prepared.subject.patch_id, prepared.subject.patches)
            if moved is not None:
                return moved
        reply = _preview_arch_refusal(prepared)
        if reply is None:
            return _dry_launch_reply(prepared)
        # a dry run's refusal carries the audit as a run's preflight refusal does: it is bounded and small
        audit = static_audit_block(prepared)
        return reply if audit is None else (reply[0], dict(reply[1], static_audit=audit))
    return _execute_prepared_launch(prepared)
