"""``ktime {time}``: one timed launch of the uninstrumented cubin in the capture's dispatch
(docs/KTIME_PLAN.md D12 "time").

The runner sends it after the shards (``ktime.runner.TimedBase``), so the GPU is warm and the
capture costs one dispatch, not two. Here the request's value is checked, ``true`` takes the
plan's bench table as ``/api/sassrun {bench: true}`` does, and the launch that ran is stored
as a timed /api/sassrun of the same cubin stores it: a ``sassrun``/``single`` row in the run
index and its bench-ledger row. ``runs {run_id}`` answers it; the Timing tab's stored timing
reads the ledger row. The reply's ``base_run`` carries its id, the worker's ``benchmark``
block, the ``timing`` verdict against the previous like-for-like run, and what that verdict
matched on: ``launch_key`` (geometry, buffer sizes, scalars, inputs), ``subject`` (function,
mode, L2 policy, unverified flag) and ``gpu`` (uuid, model, label). The capture's document
keeps a pointer (``base_run.timed``).

Its outputs are not read back and the plan's ``expected`` values are not applied: KernelBox's
benchmark verify checks the check launch against the item's first launch, and a failed verify
withholds the time (``timing_withheld``), as on /api/sassrun.

A phased or power-sampled launch keeps its interval table and raw series as run payloads under
its run id (serve/power_store.py), as a /api/sassrun run does: ``base_run.benchmark`` and the
run row carry the compact phased summary and a ``power_get`` handle (docs/design/PHASED_TIMING.md
section 11).
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

from .run import req400
from .validate import Refusal

#: capture modes whose dispatch has no base launch the runner can time
_NOT_TIMED_MODES = ("hang", "probe")


def _work_key(args):
    """pair_verdict.work_key of the capture's args, as a timed /api/sassrun records it; None
    (inputs unknown, so no call across runs) when it cannot be read."""
    from .pair_verdict import work_key_of
    try:
        return work_key_of({"args_spec": args.args_spec, "meta": args.meta})
    except Exception:                       # noqa: BLE001 - None is the no-call answer
        # a fault here makes every call across runs INPUTS_UNKNOWN, so the log names it
        logging.getLogger("kscope.work_key").exception("the work key of a ktime base run")
        return None


def validate(value, capture_mode: str):
    """``time``'s request value -> None (off), True (the plan's bench table, else the
    default) or a bench wire dict; anything else refuses 400."""
    if value is None or value is False:
        return None
    if capture_mode in _NOT_TIMED_MODES:
        raise Refusal(req400(f"'time' times the base launch of a SASS-level capture; "
                              f"capture_mode {capture_mode!r} has none in its dispatch: time "
                              "the kernel with run {bench: true}"))
    if value is True:
        return True
    if isinstance(value, dict):
        return _wire(value, "time")
    from ..plan_eval import DEFAULT_BENCH
    raise Refusal(req400(
        "'time' must be true (the plan's bench table, else benchtime "
        f"{DEFAULT_BENCH['benchtime']} s and warmup {DEFAULT_BENCH['warmup']}), an object of "
        "bench settings (run's bench keys), false, or absent"))


def bench_of(value, plan_wire) -> Optional[dict]:
    """The KernelBox ``benchmark`` the timed launch carries, or None when not asked."""
    return bench_and_note(value, plan_wire)[0]


def bench_and_note(value, plan_wire) -> Tuple[Optional[dict], Optional[str]]:
    """:func:`bench_of` and what the plan's phases did to its table (the ``bench_note`` a
    timed /api/sassrun gives, such as the last-launch keys a phased launch leaves out), which
    :func:`record` puts on ``base_run``."""
    if value is None:
        return None, None
    if value is not True:
        return _without_named(value, None)
    from ..plan_eval import DEFAULT_BENCH
    table = plan_wire.get("bench") if isinstance(plan_wire, dict) else None
    if isinstance(table, dict):
        from .phased_timing_bench import wire_bench
        wired, note, bad = wire_bench({}, table, plan_wire=plan_wire, from_plan=True)
        if bad:
            raise Refusal(bad)
        return _without_named(wired, note)
    return _wire(dict(DEFAULT_BENCH), "time"), None


def _without_named(bench, note):
    """``(bench, note)`` without ``span``, which names a buffer parameter, and ``pre``, which
    names a function, and the note saying so: the base launch's item binds no names
    (mcp_exec._span_param, _pre_steps)."""
    from ..plan_eval import PRE_KEY, SPAN_KEY
    dropped = [k for k in (SPAN_KEY, PRE_KEY) if isinstance(bench, dict) and k in bench]
    if not dropped:
        return bench, note
    said = (f"{' and '.join('bench.' + k for k in dropped)} {'is' if len(dropped) == 1 else 'are'} "
            "left out: ktime's timed base launch times the kernel alone, by events, and run "
            f"{{bench: true}} honours {'it' if len(dropped) == 1 else 'them'}")
    return ({k: v for k, v in bench.items() if k not in dropped},
            f"{note}; {said}" if note else said)


def _wire(bench: dict, what: str) -> dict:
    from ..plan_eval import bench_wire
    try:
        return bench_wire(bench)
    except ValueError as e:
        raise Refusal(req400(f"{what}: {e}"))


def record(cfg, cap, timed, *, ktime_run_id: str, version_id, doc: dict) -> dict:
    """``timed`` (a ``TimedBase`` after the run) -> the reply's ``base_run``. A launch that ran
    is stored (run index, then bench ledger, as /api/sassrun orders them); one that did not
    is only reported. Storage is advisory: the capture stands whatever happens here."""
    rr = timed.result
    if rr is None:
        out = {"ok": False, "stage": "dispatch",
               "error": timed.left_out or "the timed launch did not run"}
    elif not rr.ok:
        out = {"ok": False, "stage": (rr.detail or {}).get("stage", "run"),
               "error": rr.reason}
    else:
        out = _stored(cfg, cap, rr, ktime_run_id=ktime_run_id, version_id=version_id)
    note = getattr(cap, "time_note", None)
    if note:
        out["bench_note"] = note
    if isinstance(doc.get("base_run"), dict):
        bench = out.get("benchmark") if isinstance(out.get("benchmark"), dict) else {}
        doc["base_run"]["timed"] = {k: v for k, v in (
            ("run_id", out.get("run_id")), ("ok", out["ok"]),
            ("median_us", bench.get("median_us")), ("error", out.get("error")),
            ("timing_withheld", out.get("timing_withheld"))) if v is not None}
    return out


def _stored(cfg, cap, rr, *, ktime_run_id: str, version_id) -> dict:
    from .. import mcp_exec
    from . import look_measure, run_digests
    from . import timing_verdict as tv
    from .ledger_ops import _record_bench_run
    from .run import new_run_id, persist_run_record
    from .run.verdict import expected_row
    target, args = cap.target, cap.args
    pid, look = target.held.patch_id, target.look
    raw = getattr(rr, "mcp_result", None) or {}
    execution = mcp_exec.run_provenance(raw) if raw else {}
    patch = (((target.held.patches or {}).get("patches") or {}).get(str(pid))
             if pid else None)
    uv = patch.get("unverified_schedule") if isinstance(patch, dict) else None
    uv_kw = {"unverified_schedule": uv} if uv else {}
    rid = new_run_id()
    # the reply a timed /api/sassrun of this cubin would give, as far as the ledger and the
    # timing verdict read one; nothing was read back
    payload = {"ok": True, "stage": "done", "mode": "single", "name": target.name,
               "function": target.function, "symbol": args.symbol, "patch_id": pid,
               "launch": dict(rr.launch), "params": args.meta, "outputs": [],
               "cubin_sha256": rr.cubin_sha256, "run_id": rid, "runner": mcp_exec.RUNNER_NAME,
               "run": {"gpu_type": target.gpu_type, "version_id": version_id,
                       "launch": cap.cubin.launch, **(look.record() if look else {})},
               **({"benchmark": raw["benchmark"]} if raw.get("benchmark") else {}),
               **({"execution": execution} if execution else {}), **uv_kw,
               "work_key": _work_key(args)}
    # a failed benchmark verify: no time of this launch reaches any reader
    tv.withhold_times(payload)
    # the interval table and raw series become run payloads, and the reply's blocks their
    # compact summary and power_get handle (a withheld launch keeps phased_settings only)
    power_rec = _keep_power(cfg, target.name, rid, payload, raw.get("benchmark"), execution)
    out = {"run_id": rid, "ok": True, "benchmark": payload.get("benchmark"),
           # what the ledger's timing verdict matches a baseline on, so the page can tell this
           # launch from another and compare like with like (timing_verdict.timing_block)
           "launch_key": tv.launch_key(payload, payload.get("benchmark")),
           "subject": tv.subject_of(payload, payload.get("benchmark")),
           "gpu": tv.gpu_of(payload),
           **({"power_note": payload["power_note"]} if payload.get("power_note") else {})}
    try:
        persist_run_record(cfg, {
            "kind": "sassrun", "mode": "single", "artifact": target.name,
            "function": target.function, "patch_id": pid,
            "stack_version": cap.stack_version, "ok": True, **uv_kw,
            "inputs_key": run_digests.inputs_key(args.args_spec),
            "version_id": version_id, "cubin_sha256": rr.cubin_sha256,
            **(look.record() if look else {}), **(cap.defines or {}),
            "runner": mcp_exec.RUNNER_NAME, "gpu_type": target.gpu_type,
            "gpu": execution.get("gpu"),
            "submission_id": execution.get("submission_id"), "launch": cap.cubin.launch,
            # the capture whose dispatch carried it
            "ktime_run_id": ktime_run_id,
            **({"launch_plan_mismatch": cap.subject["launch_plan_mismatch"]}
               if cap.subject.get("launch_plan_mismatch") else {}),
            **expected_row(None, args.plan_wire), **power_rec}, run_id=rid)
    except Exception as e:
        payload["run_id"] = None
        out.update(run_id=None, persisted=False,
                   persist_warning=f"the timed launch was not stored: {e!r}"[:300])
    if out["run_id"] is not None and power_rec:
        from .power_store import mirror
        mirror(cfg, rid, target.name)
    timing = _record_bench_run(cfg, target.name, payload, write=out["run_id"] is not None)
    if timing is not None:
        if look is not None:
            timing.update(look_measure.timing_note())
        out["timing"] = timing
    if payload.get("timing_withheld"):
        out["timing_withheld"] = payload["timing_withheld"]
    return out


def _keep_power(cfg, name: str, rid: str, payload: dict, bench, execution: dict) -> dict:
    """The timed launch's payloads under ``rid`` and ``payload`` trimmed (serve/power_store.py)
    -> the run row's ``power`` fields. Advisory, as the rest of the storage is: a failure keeps
    the reply whole and says so."""
    from . import power_store
    try:
        handles = power_store.keep(
            cfg, name, rid, payload, [power_store.Item(0, power_store.SINGLE, 0, bench)],
            boundary=(execution or {}).get("boundary"),
            endpoint_id=(execution or {}).get("endpoint_id"))
    except Exception as e:                          # noqa: BLE001 - the GPU already ran
        payload["power_note"] = power_store.not_kept(e)
        return {}
    return power_store.record_fields(payload, handles)
