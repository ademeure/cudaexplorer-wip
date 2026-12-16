"""The GPU run tools (run_cubin, run_cubin_batch, run_harness) and their dispatch."""
import asyncio
import collections
import copy
import inspect
import logging
import math
import time
import uuid
from typing import Annotated, Any

from pydantic import Field, WithJsonSchema

from kernelbox import _kernel_time
from kernelbox import returns_store as _returns_store
from kernelbox.mcp import auth
from kernelbox.mcp import cpu_pool
from kernelbox.mcp import ephemeral_stores
from kernelbox.mcp.batch_jobs import TableFull
from kernelbox.mcp import limits
from kernelbox.mcp import pending
from kernelbox.mcp import sched
from kernelbox.mcp import spend
from kernelbox.mcp import gpu_broker
from kernelbox.mcp import gpu_queue
from kernelbox.mcp import usage_log
from kernelbox.mcp import validate
from kernelbox.mcp import vs_reference
from kernelbox.mcp.run_summary import (_compact_envelope, _compact_result, _dict,
                                       _is_num, _slice_of)
from kernelbox.mcp.tools import artifacts as artifact_tools
from kernelbox.mcp.tools.registry import tool

log = logging.getLogger("kbox.mcp")

# Parameter descriptions the run tools share (submit_cubin_batch and profile too).
_GPU_TYPE = Field(description="A GPU label from gpu_catalog. Omitted: the server's "
                              "default_gpu_type; the result's gpu.device_name names "
                              "the GPU that ran.")
_GPU_TASK_TIMEOUT = Field(description=validate.GPU_TASK_TIMEOUT_DESCRIPTION)
_SESSION = Field(description="Local backend: run the batch in one grouped worker "
                             "session (default: the server's setting).")
_PRIORITY = Field(description="'background' (or llm, low, defer) queues behind "
                              "interactive work; nothing else is accepted.")
_WAIT_S = Field(description=pending.WAIT_S_DOC)
_POSTURE = Field(description=validate.POSTURE_DESCRIPTION)
_MATH = Field(description='kernel_source only: "ieee" turns fast math off; absent or "fast": '
                          "--use_fast_math (the default). The result's math names it.")
_KEEP_WARM_S = Field(description="On trusted Modal runs, keep the GPU warm and billed "
                                 "for 0..600 s after the run. Modal applies a 2 s floor "
                                 "and shutdown may add billed time. Other values are "
                                 "refused with keep_warm_out_of_range.")
# keep_warm_s is declared Any and checked by hand (modal_sandbox.keep_warm_s_ok), because the tool's
# argument model would turn true, "60" and 60.0 into an int, past the named refusal. The schema it
# publishes stays integer-or-null. Write it as Annotated[Any, <its Field>, KEEP_WARM_SCHEMA].
KEEP_WARM_SCHEMA = WithJsonSchema({"anyOf": [{"type": "integer"}, {"type": "null"}]})
_BATCH_ITEMS = Field(description="run_cubin items (the item keys of "
                                 "kbox_help('run_cubin')), up to 64, run in one dispatch.")
_BATCH_NUMSCOPE = Field(description="The numscope of every item that names none: true "
                                    "or {max_cases, html, bitwise, truth: {item: k}} "
                                    "(truth: item k's first run is the truth; "
                                    "kbox_help('numscope')).")


def _maybe_store_numscope_html(st, result: dict, *, owner: str, task_name: str,
                               submission_id: str) -> None:
    """Swap transient numscope HTML for a stored artifact reference."""
    ns = result.get("numscope")
    if not isinstance(ns, dict):
        return
    html = ns.pop("html_payload", None)
    if not isinstance(html, str) or not html:
        return
    try:
        artifact = artifact_tools._write_artifact_json(
            st, owner=owner, kind="numscope_html", label=f"numscope {task_name}",
            payload={"task_name": task_name, "submission_id": submission_id,
                     "case": ns.get("html_case"), "html": html})
    except Exception as exc:                 # noqa: BLE001 — a busy store never fails the run
        artifact = {"stored": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    ns["artifact"] = artifact
    if artifact.get("stored") is False and "html_error" not in ns:
        ns["html_error"] = artifact.get("error")


def _power_raw_block(result) -> dict | None:
    from kernelbox import power_sampler as _power
    b = result.get("benchmark") if isinstance(result, dict) else None
    p = b.get(_power.RESULT_KEY) if isinstance(b, dict) else None
    raw = p.get(_power.RAW_RESULT_KEY) if isinstance(p, dict) else None
    return raw if isinstance(raw, dict) and "data" in raw else None


def _store_power_raw(st, results: list, owner: str, label: str,
                     submission_id: str) -> None:
    """Store every item's raw power readings in one artifact; on failure the
    inline data stays, with the reason."""
    from kernelbox import power_sampler as _power
    items = []
    for i, r in enumerate(results):
        raw = _power_raw_block(r)
        if raw is None:
            continue
        try:
            items.append(dict(_power.decode_raw(raw), item=i))
        except ValueError as exc:
            raw["store_error"] = str(exc)[:200]
    if not items:
        return
    try:
        artifact = artifact_tools._write_artifact_json(
            st, owner=owner, kind=_power.ARTIFACT_KIND, label=label,
            payload={"kind": _power.RAW_KIND, "submission_id": submission_id,
                     "items": items})
    except Exception as exc:                 # noqa: BLE001 — never fail the run
        artifact = {"stored": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    for body in items:
        i = body["item"]
        p = results[i]["benchmark"][_power.RESULT_KEY]
        if artifact.get("stored") is False:
            p[_power.RAW_RESULT_KEY]["store_error"] = artifact.get("error")
            continue
        # an @2 body (a phased item) counts its polled rows inside its polled block
        rows = body.get("rows", (body.get("polled") or {}).get("rows"))
        p[_power.RAW_RESULT_KEY] = {"artifact": artifact, "item": i, "rows": rows}
        phased = results[i]["benchmark"].get("phased")
        if isinstance(phased, dict) and "schema" in phased:
            # benchmark.phased.raw names the same series (PHASED_TIMING.md Appendix A.2)
            phased["raw"] = {"artifact": artifact, "item": i, "rows": rows}


def _gpu_eval_callable(gpu, name: str):
    return getattr(gpu, f"{name}_async", getattr(gpu, name))


def _timed_gpu_callable(fn, box: dict):
    """``fn``, sync or async as it was, recording its wall time in ``box``, less the time it waited
    between items for a broker turn (gpu_broker.TURN_WAIT), which is queue time."""
    if inspect.iscoroutinefunction(fn):
        async def _call_async(*args, **kwargs):
            t = time.monotonic()
            try:
                return await fn(*args, **kwargs)
            finally:
                box["backend_s"] = time.monotonic() - t
        return _call_async

    def _call(*args, **kwargs):
        t = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            box["backend_s"] = (time.monotonic() - t
                                - gpu_broker.waited_s(gpu_broker.TURN_WAIT.get()))
    return _call


# Batch-wide values repeated on every item: never sum them across items.
_ITEM_TIMING_SPLIT_KEYS = ("server_s", "handoff_s", "clock_sample_s",
                           "seed_memo_s", "batch_glue_s")


def _stamp_server_split(envelope: dict, results: list, *, tool_t0: float,
                        duration: float, queue_wait: float,
                        backend_s: float | None) -> None:
    """handler = worker + server; duration = queue + handoff + backend;
    backend = worker + clock_sample + seed_memo + batch_glue
    (docs/BATCH_ENVELOPE_TIMING.md)."""
    handler = time.monotonic() - tool_t0
    worker = 0.0
    sample = None
    memo = None
    for r in results:
        if not isinstance(r, dict):
            continue
        t = r.get("timings")
        if isinstance(t, dict) and isinstance(
                t.get("container_total_s"), (int, float)):
            worker += float(t["container_total_s"])
        if isinstance(t, dict) and isinstance(t.get("seed_memo_s"), (int, float)) \
                and not isinstance(t.get("seed_memo_s"), bool):
            memo = (memo or 0.0) + float(t["seed_memo_s"])
        gpu = r.get("gpu")
        if sample is None and isinstance(gpu, dict):
            clocks = gpu.get("clocks_mhz")
            if isinstance(clocks, dict) and isinstance(
                    clocks.get("sampling_ms"), (int, float)):
                sample = float(clocks["sampling_ms"]) / 1000.0
    split = {
        "handler_duration_s": round(handler, 4),
        "worker_s": round(worker, 4),
        "server_s": round(max(0.0, handler - worker), 4),
    }
    if backend_s is not None:
        split["backend_s"] = round(backend_s, 4)
        split["handoff_s"] = round(
            max(0.0, duration - queue_wait - backend_s), 4)
        split["batch_glue_s"] = round(
            max(0.0, backend_s - worker - (sample or 0.0) - (memo or 0.0)), 4)
    if sample is not None:
        split["clock_sample_s"] = round(sample, 4)
    if memo is not None:
        split["seed_memo_s"] = round(memo, 4)
    envelope.update(split)
    for r in results:
        if isinstance(r, dict) and isinstance(r.get("timings"), dict):
            for key in _ITEM_TIMING_SPLIT_KEYS:
                if key in split:
                    r["timings"][key] = split[key]


# The call's time split, on every GPU tool's envelope (docs/BATCH_ENVELOPE_TIMING.md):
# total_s = gpu_active_s + modal_queue_s + kbox_queue_s + setup_s, where gpu_active_s is kernel
# execution plus launch latency (about 10 us a launch on an L4), and bench_overhead_s is the
# part of setup_s spent in the benchmark and repeat phases the call asked for. A time_warning line
# says when the rest of setup, or the two queues together, reach these.
SETUP_WARN_S = 0.25
QUEUE_WARN_S = 1.0
TIME_SPLIT_KEYS = ("total_s", "gpu_active_s", "modal_queue_s", "kbox_queue_s", "setup_s",
                   "bench_overhead_s", "time_warning")


def _stamp_time_split(envelope: dict, results: list, *, total_s: float, queue_wait: float,
                      kernel_time: bool = True) -> None:
    """Put the time split and its warning on ``envelope``. ``kernel_time`` is False for a tool
    with no GPU-active time for the whole call (profile_cubin, run_harness): gpu_active_s and
    setup_s are null there, rather than a made-up figure. No part is larger than what the parts
    before it left of total_s, in this order: the server's own queue (its clock is total_s's), the
    GPU's events, then Modal's two-clock queue. With KBOX_TIME_SPLIT=0 it adds nothing."""
    if not _kernel_time.TIME_SPLIT_ON:
        return
    # rounded first and held after, each to what is left rounded down, so the rounded parts
    # never add up to more than the rounded total
    total = round(max(0.0, float(total_s)), 4)
    kbox = min(round(max(0.0, float(queue_wait)), 4), total)
    active = _results_gpu_active_s(results) if kernel_time else None
    active = None if active is None else min(round(max(0.0, active), 6), _down(total - kbox, 6))
    modal = _results_modal_queue_s(results)
    modal = (None if modal is None
             else min(round(max(0.0, modal), 4), _down(total - kbox - (active or 0.0), 4)))
    setup = (None if active is None or modal is None
             else _down(total - kbox - active - modal, 4))
    bench = (None if setup is None
             else min(round(_results_sum(results, "bench_overhead_s"), 4), setup))
    split = {"total_s": total, "gpu_active_s": active, "modal_queue_s": modal,
             "kbox_queue_s": kbox, "setup_s": setup, "bench_overhead_s": bench}
    envelope.update(split)
    warning = _time_warning(**split)
    if warning:
        envelope["time_warning"] = warning


def _down(x: float, digits: int) -> float:
    """``x`` rounded down to ``digits`` decimals, and never below 0. The nudge keeps a float just
    under a decimal (0.3 - 0.2 is 0.09999999999999998) from losing that decimal."""
    scale = 10 ** digits
    return max(0.0, math.floor(x * scale + 1e-6) / scale)


def _results_gpu_active_s(results: list) -> float | None:
    """The items' timings.gpu_active_s summed; None when an item that did not fail has none (an
    older worker, a launch it could not time) or no item has one. A failed item adds what it
    measured, or nothing."""
    total, seen = 0.0, False
    for r in results:
        if not isinstance(r, dict):
            continue
        t = r.get("timings")
        v = t.get("gpu_active_s") if isinstance(t, dict) else None
        if _is_num(v):
            total, seen = total + float(v), True
        elif not r.get("error"):
            return None
    return total if seen else None


def _results_sum(results: list, key: str) -> float:
    """The items' numeric timings[key] summed (a missing one adds 0)."""
    return sum(float(r["timings"][key]) for r in results
               if isinstance(r, dict) and isinstance(r.get("timings"), dict)
               and _is_num(r["timings"].get(key)))


def _results_modal_queue_s(results: list) -> float | None:
    """Modal's part of the wait (_gpu_client._modal_queue_s), summed over the call's Modal
    dispatches (a yielding batch makes several), once each, although _dispatch_batch stamps it
    on every result of its dispatch, with the dispatch's own id. 0 off Modal, None when a
    dispatch lacks it or a Modal result lacks its dispatch id."""
    per_dispatch: dict = {}
    for r in results:
        t = r.get("timings") if isinstance(r, dict) else None
        if not isinstance(t, dict) or "modal_wait_s" not in t:
            continue
        dispatch = t.get("modal_dispatch_id")
        if dispatch is None:
            return None
        v = t.get("modal_queue_s")
        if _is_num(v) or dispatch not in per_dispatch:
            per_dispatch[dispatch] = float(v) if _is_num(v) else None
    if any(v is None for v in per_dispatch.values()):
        return None
    return sum(per_dispatch.values())


def _seconds(v) -> str:
    return "unknown" if v is None else f"{v * 1e3:.3g} ms" if v < 0.1 else f"{v:.2f} s"


def _time_warning(*, total_s, gpu_active_s, modal_queue_s, kbox_queue_s, setup_s,
                  bench_overhead_s) -> str | None:
    """One line when setup outside the asked-for benchmark and repeat reaches SETUP_WARN_S, or the
    queues reach QUEUE_WARN_S; else None."""
    queues = (modal_queue_s or 0.0) + kbox_queue_s
    bench = bench_overhead_s or 0.0
    parts = []
    if setup_s is not None and setup_s - bench >= SETUP_WARN_S:
        parts.append(f"setup took {setup_s:.2f} s" + (
            f" ({setup_s - bench:.2f} s outside the asked-for benchmark and repeat)"
            if bench >= 0.005 else ""))
    if queues >= QUEUE_WARN_S:
        modal = "unknown" if modal_queue_s is None else f"{modal_queue_s:.2f} s"
        parts.append(f"queues took {queues:.2f} s (Modal {modal}, KernelBox {kbox_queue_s:.2f} s)")
    if not parts:
        return None
    return (f"{' and '.join(parts)} of this call's {total_s:.2f} s; "
            f"GPU active {_seconds(gpu_active_s)}")


def copy_time_split(envelope: dict, result: dict) -> None:
    """A one-item tool's result carries its envelope's time split and warning, and
    ``lease_undrained`` when its timings ran beside a co-tenant (_batch_envelope)."""
    for key in TIME_SPLIT_KEYS + ("lease_undrained",):
        if key in envelope:
            result[key] = envelope[key]


def trusted_posture_granted(st) -> bool:
    """True iff the server lists this server-authenticated agent for the
    trusted lane. Anonymous is never authenticated, even if listed, and a studio's
    token (KBOX_MCP_STUDIO_AGENTS) carries every user's work, so it never gets the
    lane, even where a Secret lists it on both (settings.trusted_posture_refusal)."""
    agent = auth.agent_id_var.get()
    if auth.page_caller():
        return True                 # the page link's own agent (mcp/page_link.py), never a header
    return bool(agent) and agent != "anonymous" \
        and agent in st.settings.trusted_posture_agents \
        and agent not in st.settings.studio_agents


def resolve_posture(st, posture: str | None) -> tuple[str, dict]:
    """-> (effective posture, the decision echo). An omitted posture is the agent's own lane:
    trusted for a server-authenticated listed agent (echoed), else untrusted with no echo, so
    a listed agent never lands on the single-use lane by forgetting to ask; 'untrusted' opts
    one call out. Anonymous is never trusted."""
    granted = trusted_posture_granted(st)
    if posture is None:
        return ("trusted", {"posture": "trusted"}) if granted \
            else ("untrusted", {})
    if posture not in validate._POSTURES:
        raise ValueError(
            f"posture must be {' or '.join(map(repr, validate._POSTURES))}, "
            f"got {posture!r} (omit it for your default lane: "
            "server_status().your_posture)")
    if posture == "untrusted":
        return "untrusted", {"posture": "untrusted"}
    agent = auth.agent_id_var.get()
    if not agent or agent == "anonymous":
        log.warning("posture: 'trusted' refused for unauthenticated "
                    "identity %r; downgraded to untrusted", agent)
        return "untrusted", {"posture": "untrusted",
                             "posture_downgraded": True,
                             "posture_requested": "trusted"}
    if granted:
        log.info("posture: 'trusted' honoured for agent=%s", agent)
        return "trusted", {"posture": "trusted"}
    log.warning("posture: 'trusted' refused for agent=%s (not in "
                "KBOX_TRUSTED_POSTURE_AGENTS, or a studio's token); downgraded to untrusted",
                agent)
    return "untrusted", {"posture": "untrusted",
                         "posture_downgraded": True,
                         "posture_requested": "trusted"}


def _stamp_batch_results(results: list, gpu_type: str | None) -> bool:
    """-> whether every item is strictly ok; then normalizes ok and stamps
    the requested GPU identity."""
    ok = bool(results) and all(r.get("ok") is True for r in results)
    asked, backend = _asked_gpu_type(gpu_type)
    for r in results:
        r["ok"] = r.get("ok") is True
        if gpu_type:
            r.setdefault("gpu", {})["gpu_type_requested"] = gpu_type
        gpu = r.get("gpu")
        if asked and isinstance(gpu, dict):
            # a board other than the catalog's for the asked type: say so in the result
            from kerneltools.gpu_catalog import board_mismatch_note
            note = board_mismatch_note(asked, gpu.get("device_name"),
                                       backend=backend,
                                       default=not gpu_type)
            if note:
                gpu["note"] = note
    return ok


def _log_result_gpu(tool: str, submission_id: str, results: list, gpu_type: str | None) -> None:
    """Tie the boards reported by the worker to their submission, including failed batches."""
    from kerneltools.gpu_catalog import result_gpu_name
    asked, _backend = _asked_gpu_type(gpu_type)
    devices = dict.fromkeys(result_gpu_name(asked, g["device_name"])
                            for r in results if isinstance(g := r.get("gpu"), dict)
                            and isinstance(g.get("device_name"), str) and g["device_name"].strip())
    log.info("%s results sid=%s gpu=%s", tool, submission_id,
             ", ".join(devices) or "<unknown>")


def _asked_gpu_type(gpu_type: str | None) -> tuple[str | None, str | None]:
    """-> (asked label, backend): an omitted GPU asks for the Modal default,
    a fixed backend for none."""
    try:
        from kernelbox.backends import get_config
        cfg = get_config()
    except Exception:                                    # noqa: BLE001
        return gpu_type, None
    if gpu_type:
        return gpu_type, cfg.gpu
    return (cfg.modal_gpu_type if cfg.gpu == "modal" else None), cfg.gpu


def _not_ok_causes(results: list) -> str:
    parts = not_ok_parts(results)
    return f" (not ok: {', '.join(parts)})" if parts else ""


def not_ok_parts(results: list) -> list[str]:
    """Count each item's cause once: a worker error, an output mismatch, or a
    wrong-vs-reference repeat (not a worker fault)."""
    wrong = mismatch = unexplained = 0
    errors: dict[str, int] = {}
    for r in results:
        if not isinstance(r, dict) or r.get("ok") is True:
            continue
        if r.get("error") or r.get("error_type"):
            name = str(r.get("error_type") or "error")
            errors[name] = errors.get(name, 0) + 1
            continue
        cmp_ = r.get("compare")
        rep = r.get("repeat")
        missed = isinstance(cmp_, dict) and cmp_.get("pass") is False
        differed = isinstance(rep, dict) and bool(rep.get("wrong"))
        mismatch += missed
        wrong += differed
        unexplained += not (missed or differed)
    parts = []
    if wrong:
        parts.append(f"{wrong} wrong vs reference")
    if mismatch:
        parts.append(f"{mismatch} output mismatch")
    if unexplained:
        parts.append(f"{unexplained} unexplained")
    if errors:
        parts.append(f"{sum(errors.values())} error: " + " + ".join(
            name if n == 1 else f"{name} x{n}" for name, n in sorted(errors.items())))
    return parts


def _batch_envelope(results: list, *, ok: bool, submission_id: str,
                    agent: str, duration: float,
                    queue_wait: float) -> dict[str, object]:
    """The batch envelope of the run and profile tools, with its notices and what the co-tenant
    lease noted about the dispatch (``lease_undrained``, recorded by sched for every tool)."""
    out = {
        "ok": ok,
        "results": results,
        "count": len(results),
        "submission_id": submission_id,
        "duration_s": round(duration, 3),
        "queue_wait_s": round(queue_wait, 3),
        "agent": agent,
    }
    files = []
    heads = 0
    capped = 0
    short = 0
    short_slices = 0
    for r in results:
        entries = list((r.get("outputs") or []) if isinstance(r, dict) else [])
        salvage = r.get("salvage") if isinstance(r, dict) else None
        if isinstance(salvage, dict):
            for snap in salvage.get("snapshots") or []:
                if isinstance(snap, dict):
                    entries += list(snap.get("outputs") or [])
        for e in entries:
            if not isinstance(e, dict):
                continue
            if e.get("truncated") is True:
                if _slice_of(e) is not None:
                    short_slices += 1
                else:
                    short += 1
            full = e.get("full") if isinstance(e.get("full"), dict) else None
            if e.get("encoding") == "volume" and e.get("file"):
                files.append(e["file"])
            elif full and full.get("file"):
                # return.mode "head": the glimpse rode inline, the rest is here
                files.append(full["file"])
                heads += 1
            elif e.get("encoding") == "capped":
                capped += 1
    if files:
        out["next"] = (f"fetch_blob('{files[0]}') pages a volume output (loop on offset "
                       f"until eof); {len(files)} output(s) went to the volume. "
                       f"promote_blob('{files[0]}') copies it to staging/ with no "
                       "download, so a later run can name it as an output's "
                       "expected.file (or a seed or input); in one batch, "
                       "numscope.truth {item: k} needs neither")
        if heads:
            out["next"] += (
                f"; {heads} of them are mode 'head', which keeps the bytes up "
                "to max_bytes there for fetch_blob, while {'mode': 'inline', "
                "'max_bytes': n} returns just a prefix and writes no blob")
    if capped:
        from kernelbox.one_off_run import DEFAULT_INLINE_CAP_BYTES
        out["capped"] = (
            f"{capped} output(s) named no 'return' and were over the "
            f"{DEFAULT_INLINE_CAP_BYTES // 1024} KiB inline cap: each came "
            "back as head + sha256 + nbytes (encoding 'capped'). "
            "outputs[i].return = {'mode': 'full'} returns all of it")
    if short:
        out["truncated"] = (
            f"{short} output(s) came back as a prefix (truncated: true; "
            "returned or fetchable bytes < nbytes; full_sha256 is the whole "
            "buffer's digest). All of it: outputs[i].return = {'mode': "
            "'volume', 'max_bytes': nbytes} (up to 256 MiB)")
    if short_slices:
        out["truncated"] = ((out["truncated"] + " ") if short else "") + (
            f"{short_slices} return.offset slice(s) stopped short of what "
            "was asked (truncated: true): the bytes are buffer[return_offset:"
            "return_end], cut by the default cap. Name return.max_bytes (or "
            "use mode 'volume'), or ask for the next slice from return_end")
    out.update(gpu_queue._lease_notes_var.get() or {})
    return out


def _restate_headlines(results: list) -> None:
    """Re-judge a cold one-launch headline with the board's facts; unknown
    facts keep the worker's words."""
    from kerneltools import ab_verdict as rr
    from kernelbox._bench_format import FIRST_CALL_USE, first_call_use, plan_steps
    for r in results:
        b = r.get("benchmark") if isinstance(r, dict) else None
        h = b.get("headline") if isinstance(b, dict) else None
        if not isinstance(h, str) or FIRST_CALL_USE not in h:
            continue
        med = b.get("median_us")
        if not _is_num(med) and _is_num(b.get("median_ms")):
            med = b["median_ms"] * 1e3
        gpu = r.get("gpu") if isinstance(r.get("gpu"), dict) else {}
        try:
            over = rr.isolated_overhead_us(rr.gpu_facts(gpu))
        except Exception:                                    # noqa: BLE001
            over = None
        use = first_call_use(med, over, plan_steps(h) or 1)
        if use != FIRST_CALL_USE:
            b["headline"] = h.replace(FIRST_CALL_USE, use)


_BYTE_COUNTS_JUDGED = (
    "byte differences from item {k}, not failures: wrong_runs counts runs "
    "with any differing byte, wrong_words and first_run_wrong_words count "
    "32-bit words that differ; tolerance.ok is the verdict, and wrong (so "
    "ok) follows it")
_BYTE_COUNTS_UNJUDGED = (
    "not judged (reference.judge false): tolerance and the byte counts are "
    "stats only (wrong_runs counts runs with any differing byte, wrong_words "
    "and first_run_wrong_words count 32-bit words that differ from item "
    "{k}'s)")


def _lead_repeat_with_tolerance(results: list) -> None:
    """Put repeat's tolerance verdict first; the byte-count keys stay, named
    as before for existing clients."""
    for r in results:
        rep = r.get("repeat") if isinstance(r, dict) else None
        tol = rep.get("tolerance") if isinstance(rep, dict) else None
        if not isinstance(tol, dict):
            continue
        first = "ok" if "ok" in tol else "judged" if "judged" in tol else None
        if first is not None:
            tol = {first: tol[first], **{k: v for k, v in tol.items() if k != first}}
        k = _dict(rep.get("reference")).get("item", "?")
        note = (_BYTE_COUNTS_UNJUDGED if "ok" not in tol else _BYTE_COUNTS_JUDGED)
        lead = {"tolerance": tol}
        if "wrong" in rep:
            lead["wrong"] = rep["wrong"]
        lead["byte_counts"] = note.format(k=k)
        r["repeat"] = {**lead, **{key: v for key, v in rep.items() if key not in lead}}


def _bg_merge_target_s(st, payloads: list) -> float:
    """Only a grouped worker-session batch merges chunks (docs/KBOX_PREEMPTION.md)."""
    target = float(st.settings.bg_chunk_s or 0.0)
    if target <= 0:
        return 0.0
    from kernelbox import gpu_session
    if not gpu_session.local_batch_session_requested():
        return 0.0
    return target


def _stamp_person_limits(results: list, person_limits: "list | None") -> None:
    """Put on each result the limits that held its item (sched._hold_person_launches), paired by
    position, so a person's client can word a cut by the number that applied. A result list of
    another length pairs with nothing, and gets none."""
    if person_limits is None or len(results) != len(person_limits):
        return
    for result, limit in zip(results, person_limits):
        if isinstance(result, dict) and limit is not None:
            result["person_limit"] = limit


async def _dispatch_run_cubin(st, payloads: list[dict], *, gpu_type: str | None,
                              gpu_task_timeout_s, tool: str,
                              posture: str = "untrusted",
                              posture_meta: dict | None = None,
                              session: bool | None = None,
                              charge_rate_limit: bool = True,
                              submission_id: str | None = None,
                              tool_t0: float | None = None) -> dict:
    """``posture`` must be the server-authorized one; a submitted job has charged its quota
    already (``charge_rate_limit=False``)."""
    await sched.person_kernels_stay_on_device()     # before the rate charge: nothing would run
    if charge_rate_limit:
        limits._check_rate_limit(st)  # after validation
    submission_id = submission_id or uuid.uuid4().hex[:12]
    agent = auth.agent_id_var.get()
    timeout = validate._coerce_gpu_task_timeout_override(st, gpu_task_timeout_s)
    # a person's whole call, a batch's every chunk included, holds the GPU at most this long
    timeout, call_ceiling = sched.person_call_timeout(st, timeout)
    log.info("%s agent=%s sid=%s n=%d gpu_type=%s%s", tool, agent,
             submission_id, len(payloads), gpu_type or "<default>",
             auth._client_log_suffix())
    # The pool it goes to as well, so a stop of a warm pool finds its row (mcp/pool_stop.py).
    _job_desc_token = gpu_queue._gpu_job_desc_var.set(
        {"tool": tool, "submission_id": submission_id, "items": len(payloads),
         "gpu_type": gpu_type, "posture": posture})
    # Queued and running, the job keeps every staged blob it names from eviction, and binding an
    # artifact is a use of it, which renews its age.
    from kernelbox.mcp.tools import blobs as blob_tools
    staged = blob_tools.hold(st, payloads)
    failure_record = None
    try:
        await blob_tools.renew(st, staged)
        t0 = time.monotonic()
        if tool_t0 is None:
            tool_t0 = t0
        backend_box: dict = {}
        yield_info: dict | None = None
        capped = sched._cap_eval_timeouts(st, payloads)
        person_limits = capped.pop("person_limits") if capped and "person_limits" in capped else None
        if capped:
            log.info("%s sid=%s: eval_timeout_s capped to %.2fs on %d item(s) "
                     "(background caller)", tool, submission_id,
                     capped["eval_timeout_cap_s"], capped["eval_timeout_capped_items"])
        try:
            from kernelbox.backends import get_gpu
            gpu = get_gpu()
            # Only a nondefault posture travels: untrusted keeps the plain backend call.
            extra = {"posture": "trusted"} if posture == "trusted" else {}
            # The session preference reaches asyncio.to_thread through a ContextVar.
            from kernelbox import gpu_session as _gs
            _tok = _gs.set_session_opt(session)
            # The run's returns count toward its client's share of the returns store.
            _own = _returns_store.own(auth._client_key())
            try:
                # Even one unsplittable chunk takes this path: it can still be preempted.
                chunks = (sched._batch_chunks(payloads, st.settings.bg_chunk_items)
                          if sched._batch_yield_active(st, len(payloads)) else None)
                if chunks is not None:
                    results, queue_wait, yinfo = await sched._run_batch_with_gpu_yielding(st,
                        _gpu_eval_callable(gpu, "run_cubin_batch"), payloads, chunks,
                        gpu_type=gpu_type, timeout=timeout,
                        label=f"{tool} sid={submission_id}", lease_wait=True,
                        merge_s=_bg_merge_target_s(st, payloads), **extra)
                    backend_box["backend_s"] = yinfo["backend_s"]
                    queue_wait += yinfo.get("turn_wait_s", 0.0)     # waits for a broker turn
                    if yinfo["yields"] or yinfo["preempts"]:
                        # Re-admission waits are queue time; killed work is preempt waste.
                        queue_wait += yinfo["yield_wait_s"]
                        yield_info = {"yields": yinfo["yields"],
                                      "yield_wait_s": round(yinfo["yield_wait_s"], 3),
                                      "backend_calls": yinfo["calls"]}
                        if yinfo["preempts"]:
                            yield_info["preempts"] = yinfo["preempts"]
                            yield_info["preempt_wasted_s"] = round(
                                yinfo["preempt_wasted_s"], 3)
                else:
                    results, queue_wait = await sched._run_with_gpu(st,
                        _timed_gpu_callable(
                            _gpu_eval_callable(gpu, "run_cubin_batch"), backend_box),
                        payloads, gpu_type=gpu_type, timeout=timeout, lease_wait=True, **extra)
            finally:
                _returns_store.disown(_own)
                _gs.reset_session_opt(_tok)
        except BaseException as exc:
            # A cancellation is not a failed result: only an Exception is tracked.
            duration = time.monotonic() - t0
            usage_log.record_failure(st, tool, exc, end_s=duration, gpu_type=gpu_type,
                                     posture=posture)
            if call_ceiling is not None and isinstance(exc, sched.EvaluationTimeout):
                cut = sched.person_call_cut(exc, call_ceiling)
                failure_record = (duration, str(cut))
                raise cut from exc
            if isinstance(exc, Exception):
                failure_record = (duration, str(exc))
            raise
        duration = time.monotonic() - t0
        if not isinstance(results, list):
            results = [results]
        _stamp_person_limits(results, person_limits)
        validate._page_side_batch_gate(results, payloads)
        validate._sm_supplemental_batch_gate(results, payloads)
        validate._repeat_tolerance_batch_gate(results, payloads)
        validate._return_offset_batch_gate(results, payloads)
        validate._power_batch_gate(results, payloads,
                                   server_off=not st.settings.power_samples)
        validate._phased_batch_gate(results, payloads)
        validate._numscope_truth_batch_gate(results, payloads)
        validate._launch_attrs_batch_gate(results, payloads)
        ok = _stamp_batch_results(results, gpu_type)
        _log_result_gpu(tool, submission_id, results, gpu_type)
        vs_reference.stamp(results, payloads)
        _restate_headlines(results)
        _lead_repeat_with_tolerance(results)
        # Neither an ordinary envelope nor the tracker may hold inline HTML; a storeless server's
        # and a person token's HTML and raw power readings ride in the result instead.
        store = not ephemeral_stores.stores_off(st)
        if store and any(isinstance(r.get("numscope"), dict)
                         and r["numscope"].get("html_payload") for r in results):
            def _store_numscope_html() -> None:
                for idx, r in enumerate(results):
                    _maybe_store_numscope_html(st,
                        r, owner=agent, task_name=f"{tool}#{idx}",
                        submission_id=submission_id)
            await asyncio.to_thread(_store_numscope_html)
        if store and any(_power_raw_block(r) for r in results):
            await asyncio.to_thread(_store_power_raw, st, results, agent,
                                    f"{tool} {submission_id}", submission_id)
        envelope = _batch_envelope(
            results, ok=ok, submission_id=submission_id, agent=agent,
            duration=duration, queue_wait=queue_wait)
        if yield_info:
            envelope.update(yield_info)
        if capped:
            envelope.update(capped)
        # The first result's dispatch costs are the call's.
        if results and isinstance(results[0], dict):
            _dt = results[0].get("timings")
            if isinstance(_dt, dict):
                for _k in ("modal_spawn_s", "modal_wait_s",
                           "modal_sched_s", "modal_return_s",
                           "modal_function_call_id", "dispatch",
                           "session_lane_s"):
                    if _dt.get(_k) is not None:
                        envelope[_k] = _dt[_k]
        if posture_meta:
            envelope.update(posture_meta)
        _stamp_server_split(envelope, results, tool_t0=tool_t0,
                            duration=duration, queue_wait=queue_wait,
                            backend_s=backend_box.get("backend_s"))
        _stamp_time_split(envelope, results, total_s=envelope["handler_duration_s"],
                          queue_wait=queue_wait)
        usage_log.record_op(st, tool, envelope, results, gpu_type=gpu_type, posture=posture)
    finally:
        blob_tools.release(st, staged)
        gpu_queue._gpu_job_desc_var.reset(_job_desc_token)
        if failure_record is not None:
            limits.record_call(st, agent, submission_id, tool, ok=False,
                               duration_s=failure_record[0], error=failure_record[1])
    _record_result(st, agent, submission_id, tool,
                   ok=ok, duration_s=duration)
    why = "" if ok else _not_ok_causes(results)
    if yield_info:
        log.info("%s done sid=%s ok=%s %.2fs (yielded the slot %dx, %.2fs; "
                 "items killed for a human %dx, %.2fs)%s",
                 tool, submission_id, ok, duration, yield_info["yields"],
                 yield_info["yield_wait_s"], yield_info.get("preempts", 0),
                 yield_info.get("preempt_wasted_s", 0.0), why)
    else:
        log.info("%s done sid=%s ok=%s %.2fs%s", tool, submission_id, ok,
                 duration, why)
    sub = auth._client_sub_var.get()
    advice = _batching_advice(st, f"{agent}/{sub}" if sub else agent,
                              len(payloads), posture)
    if advice:
        envelope["advice"] = advice
    return envelope


# Spot an agent's many small GPU run calls. Each Modal batch pays a dispatch.
SMALL_CALL_WINDOW_S = 600
SMALL_CALL_ITEMS = 2
SMALL_CALL_COUNT = 6
SMALL_CALL_AGENTS = 256                 # histories kept; the oldest goes


def _batching_advice(st, agent: str | None, n_items: int,
                     posture: str) -> str | None:
    """Advice once this call is small and the agent has made
    SMALL_CALL_COUNT calls of at most SMALL_CALL_ITEMS items within
    SMALL_CALL_WINDOW_S (st.recent_run_calls); None otherwise."""
    now = time.monotonic()
    with st.recent_run_calls_lock:
        hist = st.recent_run_calls
        calls = hist.pop(agent or "anonymous", None) \
            or collections.deque(maxlen=64)
        hist[agent or "anonymous"] = calls         # most recent last
        while len(hist) > SMALL_CALL_AGENTS:
            hist.pop(next(iter(hist)))
        calls.append((now, n_items))
        while calls and now - calls[0][0] > SMALL_CALL_WINDOW_S:
            calls.popleft()
        small = sum(1 for _, n in calls if n <= SMALL_CALL_ITEMS)
    if n_items > SMALL_CALL_ITEMS or small < SMALL_CALL_COUNT:
        return None
    from kernelbox.backends import get_gpu
    lane = (", and each untrusted Modal batch starts a single-use GPU "
            "container" if posture == "untrusted"
            and type(get_gpu()).__name__ == "ModalGPU" else "")
    return (f"{small} GPU calls of at most {SMALL_CALL_ITEMS} items in "
            f"{SMALL_CALL_WINDOW_S // 60} min. Each call pays a dispatch{lane}. "
            "Put many cells in one item (one plan with many steps, or one "
            "launch that loops over configs) and many items in one "
            "run_cubin_batch (up to 64). kbox_help('batching')")


async def _offload_if_large(st, size_bytes: int, fn, *args, **kwargs):
    """Run CPU-heavy validation/summarization on st.cpu_pool once payload crosses 64 KiB."""
    pool = getattr(st, "cpu_pool", None)
    if pool is None or getattr(pool, "_closed", False):
        return fn(*args, **kwargs)
    return await pool.run_if_large(size_bytes, fn, *args, **kwargs)


def _validate_single_run_cubin(st, item: dict, gpu_type: "str | None") -> dict:
    payload = validate.validate_run_cubin_item(st, item, label="run_cubin")
    ephemeral_stores.check(st, "run_cubin", [payload])
    validate._refuse_placement_off_locality_arch(payload, "run_cubin", gpu_type)
    validate._refuse_page_side_without_l2_sides(payload, "run_cubin", gpu_type)
    if validate.numscope_truth_of(payload) is not None:
        raise ValueError(
            "run_cubin.numscope.truth names a batch item, and run_cubin runs "
            "one item: put the truth item and this one in one "
            "run_cubin_batch call (kbox_help('numscope'))")
    return payload


@tool(name="run_cubin", structured_output=True)
async def run_cubin_tool(st,
                         plan: Annotated[dict | str, Field(
                             description="Launch plan {steps: [{kernel, grid, block, "
                                         "smem?, params: [...]}], constants?, vars?}; "
                                         "kbox_help('plan'). Its n is the item's n. "
                                         "A KernelScope TOML plan (a string) is "
                                         "refused with its converter.")],
                         outputs: Annotated[list, Field(
                             description="Buffers the kernel writes, one per output: "
                                         "'float32;n=4096' or {spec, seed?, return?, "
                                         "expected?}. No return = inline up to 64 KiB "
                                         "(plus 'values', the numbers, up to 128 "
                                         "elements within 3 KiB), else head + "
                                         "sha256.")],
                         cubins: Annotated[list[str | dict] | None, Field(
                             description="Pre-built cubins: base64, {data_z64, sha256} "
                                         "or a staged {file, sha256}. Exactly one of "
                                         "cubins / kernel_source.")] = None,
                         kernel_source: Annotated[str | list[str] | None, Field(
                             description="CUDA source (or one per kernel) compiled on "
                                         "the worker with the pinned NVRTC. Exactly "
                                         "one of cubins / kernel_source. CUDA's own "
                                         "headers work (cuda_fp16.h, cuda_bf16.h, "
                                         "<cuda/std/cstdint>); C and C++ standard "
                                         "headers (<cstdint>, <stdint.h>, <cmath>) do "
                                         "not: use <cuda/std/cstdint> or unsigned int "
                                         "/ unsigned long long. INFINITY and NAN are not "
                                         "defined: write __int_as_float(0x7f800000) / "
                                         "__int_as_float(0x7fffffff), or include "
                                         "<cuda/std/cmath>.")] = None,
                         func_names: Annotated[list[str] | None, Field(
                             description="Kernel entry symbols: one per cubin "
                                         "(required with cubins), optional with "
                                         "kernel_source: one per source, or up "
                                         "to 16 distinct kernels of ONE source "
                                         "(compiled once; plan 'kernel': i is "
                                         "func_names[i]). A template or namespaced "
                                         "kernel (not extern \"C\"): its mangled "
                                         "symbol (_Z...); a kernel_source name the "
                                         "build lacks is refused with its entries "
                                         "listed.")] = None,
                         inputs: Annotated[list | None, Field(
                             description="Input tensors [{dtype, shape, distribution "
                                         "(default randn), ...}], generated from "
                                         "`seed`; rand is uniform [low, high), "
                                         "default [-1, 1). Every range: "
                                         "kbox_help('run_cubin').")] = None,
                         n: Annotated[int, Field(
                             description="The plan's and spec strings' n (default 1): "
                                         "set it, it is not the first input's size.")] = 1,
                         seed: Annotated[int, Field(
                             description="Seed for generated inputs: equal seeds give "
                                         "equal inputs across items.")] = 0,
                         defines: Annotated[dict | list | None, Field(
                             description="NVRTC -D macros for kernel_source: {NAME: "
                                         "value}, or a list with one per source.")] = None,
                         kernel_scratch_mib: Annotated[int | None, Field(
                             description="MiB of scratch a plan param {'ptr': "
                                         "'scratch'} points at (default 0).")] = None,
                         eval_timeout_s: Annotated[float | None, Field(
                             description="Per-launch watchdog in seconds (default "
                                         "0.75, the worker's, 30 with sanitizer; <= 60; "
                                         "an llm-class token on a priority "
                                         "scheduler is capped at 2).")] = None,
                         benchmark: Annotated[dict | None, Field(
                             description="Time the plan: {benchtime: seconds <= 10, "
                                         "warmup?, wall_time?, launches?, l2_start: "
                                         "full-clean (default) | full-dirty | warm | "
                                         "none}; kbox_help('l2_start'). Outputs near "
                                         "the L2 size: one launch can stop the timer "
                                         "with writes still in L2, so set launches "
                                         "N >= 2 on buffers larger than the L2 "
                                         "for a DRAM figure ('auto' gives 1 "
                                         "for a kernel longer than "
                                         "launch_window_us). A time that is "
                                         "not a DRAM figure says so in "
                                         "benchmark.l2_note.")] = None,
                         l2_start: Annotated[str | None, Field(
                             description="The L2 state the returned launch starts "
                                         "from: full-clean, full-dirty, warm (the "
                                         "kernel's own previous run) or none; "
                                         "absent = no preparation. Echoed as "
                                         "l2_start.")] = None,
                         warm_steps: Annotated[list | None, Field(
                             description="With l2_start warm: the plan steps the "
                                         "warm launch runs instead of the plan "
                                         "(e.g. the uninstrumented kernel); echoed "
                                         "as l2_warm.")] = None,
                         per_step_dispatch: Annotated[bool | None, Field(
                             description="true: each plan step is its own request, the "
                                         "host waits after it and inputs are copied "
                                         "again; false: one request, steps back to "
                                         "back. Default: true for a multi-step plan; "
                                         "benchmark is not affected "
                                         "(kbox_help('plan')).")] = None,
                         cooperative: Annotated[bool | None, Field(
                             description="Launch every step cooperatively "
                                         "(grid.sync()); the result echoes "
                                         "cooperative: true only when it did.")] = None,
                         numscope: Annotated[dict | bool | None, Field(
                             description="Accuracy stats for outputs with `expected`: "
                                         "true or {max_cases, html, bitwise} "
                                         "(kbox_help('numscope')).")] = None,
                         sanitizer: Annotated[dict | bool | None, Field(
                             description="Run under compute-sanitizer: true (memcheck) "
                                         "or {tool} "
                                         "(capabilities.run_cubin_sanitizer_tools). "
                                         "memcheck cannot see small overruns inside "
                                         "the buffer arena: kbox_help('sanitizer').")] = None,
                         coredump: Annotated[dict | bool | None, Field(
                             description="On a device exception, a GPU core summarized "
                                         "by cuda-gdb: true or {memory, keep_file}. "
                                         "Not a first step: kbox_help('coredump').")] = None,
                         repeat: Annotated[dict | None, Field(
                             description="{runs, outputs?, reference?: {item, "
                                         "atol?, rtol?}, digests?}: relaunch from "
                                         "the same start state and compare on the "
                                         "GPU (bytes, or floats within atol/rtol); "
                                         "kbox_help('repeat').")] = None,
                         background_stop: Annotated[dict | None, Field(
                             description="{output: i}: filled with 0x01 after every "
                                         "launch, the stop flag a background plan step "
                                         "polls.")] = None,
                         gpu_type: Annotated[str | None, _GPU_TYPE] = None,
                         gpu_task_timeout_s: Annotated[float | None, _GPU_TASK_TIMEOUT] = None,
                         session: Annotated[bool | None, _SESSION] = None,
                         posture: Annotated[str | None, _POSTURE] = None,
                         priority: Annotated[str | None, _PRIORITY] = None,
                         whole_step: Annotated[bool | None, Field(
                             description="true only if this call's results are by themselves enough "
                                         "for you to resume your work (one run, one A/B, one ktime "
                                         "capture). A background call of at most "
                                         "KBOX_MCP_SCHED_SHORT_ITEMS (8) items then goes ahead of "
                                         "queued bulk batches. Never split a larger step into "
                                         "several whole_step calls.")] = None,
                         exec_side: Annotated[int | str | None, Field(
                             description="Run on one locality domain's SMs (0 or 1, a "
                                         "B200/B300 die), or \"any\" for every domain's "
                                         "guaranteed SMs; kbox_help('exec_side').")] = None,
                         exec_supplemental: Annotated[bool | None, Field(
                             description="With exec_side: add the domain's supplemental "
                                         "SMs (driver API 13050).")] = None,
                         exec_sm_count: Annotated[int | None, Field(
                             description="With exec_side: run on this many of its SMs (an "
                                         "even count).")] = None,
                         exec_coschedule: Annotated[int | None, Field(
                             description="With exec_side: the split's coscheduledSmCount "
                                         "(even, at most 32).")] = None,
                         return_compiled: Annotated[dict | None, Field(
                             description="kernel_source only: {cubin, sass: "
                                         "'spans'|'plain', resources} adds result "
                                         "'compiled' (bytes, SASS, register and smem "
                                         "use).")] = None,
                         math: Annotated[str | None, _MATH] = None,
                         compact: Annotated[bool, Field(
                             description="Fold each result's timings, security and "
                                         "clock sample into one 'meta' line (identity "
                                         "echoes stay whole).")] = False,
                         wait_s: Annotated[float | None, _WAIT_S] = None
                         ) -> dict[str, object]:
    """Run pre-built cubins or CUDA source on a GPU under a declarative
    launch plan and get the outputs back, with optional seeded inputs, an
    expected-value check, benchmark, repeat, numscope, compute-sanitizer and
    return_compiled (each argument says what it does). An output with no
    'return' comes back inline up to 64 KiB (with 'values', its numbers, up
    to 128 elements within 3 KiB), else as head + sha256 + nbytes.
    Reply: the ONE item's result (run_cubin_result@1) with submission_id,
    duration_s, queue_wait_s, agent and handler_duration_s on it, plus the
    batch envelope's notices when present (next, capped,
    eval_timeout_cap_s, yields, preempts); prefer run_cubin_batch for more
    than one item. kbox_help('run_cubin') is the item schema (a first item,
    then its sections), kbox_help('ab') a worked A/B, kbox_help('traps')
    the footguns. A long run may answer
    {pending: true, submission_id} (wait_s); batch_result collects it."""
    tool_t0 = time.monotonic()
    _admit_run(st, compact=compact, priority=priority,
               whole_step=whole_step, blocking=True, wait_s=wait_s)
    gpu_type = validate._coerce_open_gpu_type(gpu_type)
    # The item keys only; an explicit None stays except on the two absence-sensitive L2 keys.
    item = {key: value for key, value in locals().items()
            if key in validate._RUN_CUBIN_ITEM_KEYS
            and (value is not None or key not in ("l2_start", "warm_steps"))}
    payload = await _offload_if_large(
        st, cpu_pool.approx_payload_bytes(item),
        _validate_single_run_cubin, st, item, gpu_type)

    posture, posture_meta = resolve_posture(st, posture)
    await gpu_queue.async_set_line_call(
        "run_cubin", payload, gpu_type, cpu_pool=getattr(st, "cpu_pool", None))

    async def body(submission_id):
        envelope = await _dispatch_run_cubin(st,
            [payload], gpu_type=gpu_type,
            gpu_task_timeout_s=gpu_task_timeout_s, tool="run_cubin",
            posture=posture, posture_meta=posture_meta,
            session=session, tool_t0=tool_t0, submission_id=submission_id)
        result = envelope["results"][0] if envelope["results"] else {
            "ok": False, "error": "empty result from GPU backend",
            "error_type": "RuntimeError"}
        for key in ("submission_id", "duration_s", "queue_wait_s", "agent"):
            result[key] = envelope[key]
        result["handler_duration_s"] = envelope["handler_duration_s"]
        copy_time_split(envelope, result)
        for key in _RUN_CUBIN_NOTICES:
            if key in envelope:
                result.setdefault(key, envelope[key])
        return result
    return await pending.run_blocking(
        st, "run_cubin", body, wait_s=wait_s, n_items=1, gpu_type=gpu_type,
        compact=compact, compactor=_compact_result)


_RUN_CUBIN_NOTICES = ("next", "capped", "truncated", "eval_timeout_cap_s",
                      "eval_timeout_capped_items",
                      "yields", "yield_wait_s", "preempts", "preempt_wasted_s",
                      "posture", "posture_downgraded",
                      "posture_requested", "advice")


@tool(name="run_cubin_batch", structured_output=True)
async def run_cubin_batch_tool(st,
                               items: Annotated[list[dict], _BATCH_ITEMS],
                               numscope: Annotated[dict | bool | None, _BATCH_NUMSCOPE] = None,
                               gpu_type: Annotated[str | None, _GPU_TYPE] = None,
                               gpu_task_timeout_s: Annotated[float | None, _GPU_TASK_TIMEOUT] = None,
                               posture: Annotated[str | None, _POSTURE] = None,
                               session: Annotated[bool | None, _SESSION] = None,
                               keep_warm_s: Annotated[Any, _KEEP_WARM_S, KEEP_WARM_SCHEMA] = None,
                               priority: Annotated[str | None, _PRIORITY] = None,
                               whole_step: Annotated[bool | None, Field(
                                   description="true only if this call's results are by themselves enough "
                                   "for you to resume your work (one run, one A/B, one ktime "
                                   "capture). A background call of at most "
                                   "KBOX_MCP_SCHED_SHORT_ITEMS (8) items then goes ahead of "
                                   "queued bulk batches. Never split a larger step into "
                                   "several whole_step calls.")] = None,
                               compact: Annotated[bool, Field(
                                   description="Fold each result's timings, security "
                                               "and clock sample into one 'meta' line "
                                               "(identity echoes stay whole; a gpu or "
                                               "kernels block every item shares is "
                                               "printed once, under 'shared'; SASS is "
                                               "left out, with its size).")] = False,
                               wait_s: Annotated[float | None, _WAIT_S] = None
                               ) -> dict[str, object]:
    """Batch form of run_cubin: N independent run_cubin items in ONE GPU
    dispatch (serial on one worker; suite runs, A/B pairs). Each item takes
    the run_cubin item keys, up to 64 items per call; a tool-level numscope
    is the default for items that name none, and an item's
    repeat.reference may name an earlier item. Reply: {ok, results: [one
    per item], count, submission_id, duration_s, queue_wait_s, agent} and
    the server's time split; with keep_warm_s, the keep-warm state under
    'gpu_warm'. A whole output of at most 128 elements within 3 KiB also
    carries 'values', its numbers. A long run may answer {pending: true,
    submission_id}; batch_result collects it. Minutes-long runs, or a cold
    GPU (its wait is not charged to the run): submit_cubin_batch. See
    kbox_help('run_cubin')."""
    tool_t0 = time.monotonic()
    _admit_run(st, compact=compact, priority=priority,
               whole_step=whole_step, blocking=True, wait_s=wait_s)
    prep = await prepare_run_cubin_batch(st,
        items, numscope=numscope, gpu_type=gpu_type, posture=posture,
        keep_warm_s=keep_warm_s, tool="run_cubin_batch", line_call=True)

    async def body(submission_id):
        return await _dispatch_prepared_run_cubin_batch(
            st, prep, gpu_task_timeout_s=gpu_task_timeout_s, session=session,
            tool_t0=tool_t0, submission_id=submission_id)
    return await pending.run_blocking(
        st, "run_cubin_batch", body, wait_s=wait_s,
        n_items=len(prep["payloads"]), gpu_type=prep["gpu_type"],
        compact=compact, compactor=_compact_envelope)


def _admit_run(st, *, compact, priority, whole_step, blocking=False,
               wait_s=None) -> None:
    if not isinstance(compact, bool):
        raise ValueError(f"compact must be true or false, got {compact!r}")
    if blocking:
        pending.admit(st, wait_s)
    # Before any task is created: its copied context carries the hints.
    auth._submit_priority_var.set(validate._priority_arg(priority))
    auth._submit_whole_step_var.set(validate._whole_step_arg(whole_step))


async def _dispatch_prepared_run_cubin_batch(st, prep, **dispatch_options):
    envelope = await _dispatch_run_cubin(
        st, prep["payloads"], gpu_type=prep["gpu_type"],
        tool="run_cubin_batch", posture=prep["posture"],
        posture_meta=prep["posture_meta"], **dispatch_options)
    if prep["warm_meta"] is not None:
        envelope["gpu_warm"] = prep["warm_meta"]
    return envelope


async def prepare_run_cubin_batch(st, items, *, numscope, gpu_type, posture,
                                   keep_warm_s, tool: str = "run_cubin_batch",
                                   line_call: bool = False) -> dict:
    """Validation, posture and keep-warm, shared by the blocking and submitted batch; ``tool``
    names the caller to the store table (ephemeral_stores.check)."""
    size_est = (cpu_pool.INLINE_THRESHOLD_BYTES
                if isinstance(items, list) and len(items) >= 3
                else cpu_pool.approx_payload_bytes(items))
    prep = await _offload_if_large(
        st, size_est, validate_run_cubin_batch,
        st, items, numscope=numscope, gpu_type=gpu_type, posture=posture,
        keep_warm_s=keep_warm_s, tool=tool)
    if line_call:
        await gpu_queue.async_set_line_call(
            tool, prep["payloads"], prep["gpu_type"],
            cpu_pool=getattr(st, "cpu_pool", None))
    await warm_run_cubin_batch(st, prep, keep_warm_s)
    return prep


def validate_run_cubin_batch(st, items, *, numscope, gpu_type, posture, keep_warm_s,
                             tool: str = "run_cubin_batch") -> dict:
    """The validation and posture of :func:`prepare_run_cubin_batch`, which only refuse: a submission
    meets the GPU line for all people after them and before its keep-warm (tools/batch.py)."""
    refuse_bad_keep_warm(keep_warm_s)
    if not isinstance(items, list) or not items:
        raise ValueError("items must be a non-empty list")
    if len(items) > validate._MAX_RUN_CUBIN_ITEMS:
        raise ValueError(
            f"items too long: {len(items)} > {validate._MAX_RUN_CUBIN_ITEMS}"
            f": one call takes at most {validate._MAX_RUN_CUBIN_ITEMS} items; "
            "split them across several calls")
    gpu_type = validate._coerce_open_gpu_type(gpu_type)
    # Only the authorized top-level posture reaches dispatch, never an item's.
    posture_eff, posture_meta = resolve_posture(st, posture)
    # A default for items that name none, never an override of an item's false.
    batch_numscope = validate._normalize_numscope_options(numscope, label="numscope")
    payloads = []
    for i, it in enumerate(items):
        payload = validate.validate_run_cubin_item(st, it, label=f"items[{i}]")
        validate._refuse_placement_off_locality_arch(payload, f"items[{i}]",
                                                     gpu_type)
        validate._refuse_page_side_without_l2_sides(payload, f"items[{i}]",
                                                   gpu_type)
        inherited = batch_numscope is not None and it.get("numscope") is None
        if inherited:
            payload["numscope"] = copy.deepcopy(batch_numscope)
        ref = (payload.get("repeat") or {}).get("reference")
        if ref is not None and not (0 <= ref["item"] < i):
            span = (f"0..{i - 1}" if i
                    else "none here: items[0] is the first item")
            raise ValueError(
                f"items[{i}].repeat.reference.item must name an EARLIER item "
                f"of this batch ({span}), got {ref['item']}: put the reference "
                "item before the items that compare with it")
        payloads.append(payload)
        validate._refuse_repeat_reference_outputs(payloads, i, f"items[{i}]")
        validate._refuse_output_references(payloads, i, f"items[{i}]")
        validate._refuse_numscope_truth(payloads, i, f"items[{i}]",
                                        inherited=inherited)
    ephemeral_stores.check(st, tool, payloads)
    return {"payloads": payloads, "gpu_type": gpu_type,
            "posture": posture_eff, "posture_meta": posture_meta,
            "warm_meta": None}


async def warm_run_cubin_batch(st, prep: dict, keep_warm_s) -> None:
    """The keep-warm of :func:`prepare_run_cubin_batch`: the window ``keep_warm_s`` asks for, set and
    priced in ``prep["warm_meta"]``."""
    warm_meta = _req_keep_warm(keep_warm_s)
    if warm_meta is not None and warm_meta.get("supported", True):
        posture_eff, gpu_type = prep["posture"], prep["gpu_type"]

        def apply():
            return asyncio.to_thread(
                _apply_req_keep_warm, posture_eff, gpu_type, keep_warm_s)
        # Under a spend cap a shared pool's window counts as billed idle time (mcp/spend.py).
        warm_meta = await spend.charged_window(st, posture_eff, gpu_type, keep_warm_s, apply)
        if isinstance(warm_meta, dict):
            add_idle_tail(warm_meta)        # the batch reply's gpu_warm block prices it too
    prep["warm_meta"] = warm_meta


def refuse_bad_keep_warm(keep_warm_s) -> None:
    """Refuse a keep_warm_s that is given and not an integer from 0 to 600 (true, "60" and 60.0
    included) by its code, keep_warm_out_of_range."""
    if keep_warm_s is None:
        return
    from kernelbox import _gpu_warm as eg        # not modal_sandbox: a local server has no Modal
    if not eg.keep_warm_s_ok(keep_warm_s):
        raise eg.KeepWarmOutOfRange(keep_warm_s)


def add_idle_tail(res: dict) -> None:
    """Price one run's idle tail on a pool that keeps a window (kerneltools.gpu_catalog's
    idle_tail_cost, the line the KernelScope page and the CLIs print), so an agent sees the cost
    of the window it set or reads: gpu_warm's set and status replies, and the gpu_warm block of a
    batch that asked for keep_warm_s. A single-use pool, or a reply naming no window, gets none."""
    window = res.get("window_s")
    if res.get("supported") is False or isinstance(window, bool) or not isinstance(window, int):
        return
    asked = res.get("keep_warm_s")
    if isinstance(asked, int) and not isinstance(asked, bool) and 0 <= asked < window:
        window = asked          # 0 or 1, held at Modal's 2 s floor: the line says the GPU goes
    from kerneltools.gpu_catalog import idle_tail_cost
    res["idle_tail_usd"], res["idle_tail_text"] = idle_tail_cost(res.get("gpu_type"), window)


def _req_keep_warm(keep_warm_s):
    if keep_warm_s is None:
        return None
    refuse_bad_keep_warm(keep_warm_s)
    from kernelbox.backends import get_gpu
    if type(get_gpu()).__name__ != "ModalGPU":
        return {"ok": True, "supported": False,
                "why": "backend has no container lifetime to tune; "
                       "keep_warm_s applies only to the Modal backend"}
    return {"ok": True, "supported": True}


def _apply_req_keep_warm(posture_eff: str, gpu_type: str | None,
                         keep_warm_s: int) -> dict:
    from kernelbox import modal_sandbox as ms
    from kernelbox.backends import get_config
    # The window goes on the pool this batch's runs use, which the backend picks from the
    # settings' default when the batch names no GPU type (Atlas 4 catalogue 9.8).
    gpu_type = gpu_type or get_config().modal_gpu_type
    log.info("run_cubin_batch keep_warm_s=%s agent=%s posture=%s gpu=%s",
             keep_warm_s, auth.agent_id_var.get(), posture_eff,
             gpu_type or "<default>")
    return ms.gpu_warm_set(posture=posture_eff, gpu_type=gpu_type, keep_warm_s=keep_warm_s)


_HARNESS_MODAL_ONLY_MSG = (
    "run_harness executes posted Python and is Modal-sandbox-only; a "
    "local/kbox-mcp GPU server never runs posted Python on its host. "
    "On this server, run the kernel with run_cubin and a launch plan "
    "(kbox_help('plan')), or call run_harness on a Modal-backed server")


def _harness_backend_guard():
    """Posted Python runs only in a single-use ModalGPU container, never on the router or a GPU host."""
    import kernelbox.backends as _backends
    cfg = _backends.get_config()
    if getattr(cfg, "gpu", None) != "modal":
        raise RuntimeError(_HARNESS_MODAL_ONLY_MSG)
    gpu = _backends.get_gpu()
    if not isinstance(gpu, _backends.ModalGPU) \
            or not hasattr(gpu, "run_harness_batch"):
        raise RuntimeError(_HARNESS_MODAL_ONLY_MSG)
    return gpu


HARNESS_ADMIN_ONLY = ("run_harness is admin-only on this deployment: it needs "
                      "an admin token. Your tier can check a kernel with "
                      "run_cubin_batch instead (capabilities.unavailable_instead"
                      ".run_harness says how).")
HARNESS_OFF = ("run_harness is turned off on this deployment, for every "
               "caller. Check a kernel with run_cubin_batch instead "
               "(capabilities.unavailable_instead.run_harness says how).")


def _harness_policy_refusal(st) -> "str | None":
    policy = getattr(st.settings, "harness", "on")
    if policy == "off":
        return HARNESS_OFF
    if policy == "admin" and not auth._is_admin():
        return HARNESS_ADMIN_ONLY
    return None


#: run_harness posts Python whose build cache and spills live on the task store.


def _refuse_harness_where_stores_are_off(st) -> None:
    ephemeral_stores.check(st, "run_harness")   # the store table holds the one refusal text


def _harness_unavailable(st) -> "str | None":
    """The refusal run_harness would give, for server_status to advertise."""
    try:
        _refuse_harness_where_stores_are_off(st)
    except ephemeral_stores.StoreRefusal as exc:
        # a storeless server's and a person token's refusal: its build cache is stored
        return str(exc)
    if st.settings.package == "fast":
        from kernelbox.release_package import NO_HARNESS_REFUSAL
        return NO_HARNESS_REFUSAL
    why = _harness_policy_refusal(st)
    if why:
        return why
    try:
        _harness_backend_guard()
    except RuntimeError as exc:
        return str(exc)
    return None


def _harness_provenance(st, payload: dict, *, submission_id: str,
                        gpu_type: str | None) -> dict:
    """run_harness_provenance@1, written by the router: posted code cannot author it."""
    import datetime

    from kernelbox.harness_eval import harness_payload_digest
    asked, _backend = _asked_gpu_type(gpu_type)
    return {
        "kind": "run_harness_provenance@1",
        "submission_id": submission_id,
        "agent": auth.agent_id_var.get(),
        "client": auth._client_sub_var.get(),
        "tier": auth._agent_tier_var.get(),
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "code_version": dict(getattr(st, "code_version", None) or {}),
        "package": getattr(st.settings, "package", ""),
        "gpu_type": asked,
        "payload": harness_payload_digest(payload),
        "trust": ("written by the router; the result's gpu, console, timings "
                  "and verdict come from the container that ran the posted "
                  "Python, and gpu.read says when its uuid was read"),
    }


def _provenance_row(prov: dict) -> dict:
    """Identity only: full file lists would bloat every persisted history rewrite."""
    pay = prov.get("payload") or {}
    return {"kind": prov.get("kind"), "submission_id": prov.get("submission_id"),
            "at": prov.get("at"),
            "commit": (prov.get("code_version") or {}).get("commit"),
            "test_source_sha256": (pay.get("test_source") or {}).get("sha256"),
            "files": len(pay.get("files") or []),
            "files_bytes": sum(int(f.get("bytes") or 0) for f in pay.get("files") or [])}


async def _dispatch_run_harness(st, payload: dict, *, gpu_type: str | None,
                                gpu_task_timeout_s,
                                submission_id: str | None = None,
                                ext_cache: bool = False) -> dict:
    """``ext_cache`` only for the caller's own posted code: the cache keys
    tenant code reports are unsafe for a judge or reference harness."""
    from kernelbox.harness_ext_cache import CONFIG_FIELD
    # The container parent trusts this field, so a tenant may never set it.
    if CONFIG_FIELD in payload:
        payload = {k: v for k, v in payload.items() if k != CONFIG_FIELD}
    gpu = _harness_backend_guard()
    submission_id = submission_id or uuid.uuid4().hex[:12]
    agent = auth.agent_id_var.get()
    timeout = validate._coerce_gpu_task_timeout_override(st, gpu_task_timeout_s)
    # Hashes up to 48 MiB: off the event loop.
    provenance = await asyncio.to_thread(
        _harness_provenance, st, payload, submission_id=submission_id, gpu_type=gpu_type)
    log.info("run_harness agent=%s sid=%s gpu_type=%s want_plan=%s files=%d src_sha=%s",
             agent, submission_id, gpu_type or "<default>",
             payload.get("want_plan"), len(payload.get("files") or {}),
             provenance["payload"]["test_source"]["sha256"][:16])
    ext_session, ext_kw = ((await _ext_cache_session(st, gpu_type)) if ext_cache
                           else (None, {}))
    if ext_session is not None:
        payload = dict(payload, **{CONFIG_FIELD: ext_kw.pop("config")})
    desc_token = gpu_queue._gpu_job_desc_var.set(
        {"tool": "run_harness", "submission_id": submission_id, "items": 1})
    t0 = time.monotonic()
    try:
        results, queue_wait = await sched._run_with_gpu(st,
            _gpu_eval_callable(gpu, "run_harness_batch"),
            [payload], gpu_type=gpu_type, timeout=timeout, **ext_kw)
    except BaseException as exc:            # a cancel too: the posted code may have run
        duration = time.monotonic() - t0
        usage_log.record_failure(st, "run_harness", exc, end_s=duration, gpu_type=gpu_type,
                                 posture="untrusted")
        limits.record_call(st, agent, submission_id, "run_harness",
                           ok=False, duration_s=duration,
                           error=str(exc) or type(exc).__name__,
                           provenance=_provenance_row(provenance))
        raise
    finally:
        gpu_queue._gpu_job_desc_var.reset(desc_token)
    duration = time.monotonic() - t0
    if not isinstance(results, list):
        results = [results]
    for r in results:
        if isinstance(r, dict):
            r["provenance"] = provenance           # the router's, never the container's
            if not isinstance(r.get("gpu"), dict):  # absent, null or malformed
                r["gpu"] = {"uuid": None, "why": "the container returned no gpu block"}
    ok = _stamp_batch_results(results, gpu_type)
    _log_result_gpu("run_harness", submission_id, results, gpu_type)
    envelope = _batch_envelope(
        results, ok=ok, submission_id=submission_id, agent=agent,
        duration=duration, queue_wait=queue_wait)
    ext = _ext_build_stats(results)
    cost = _harness_cost(results, gpu_type, ext)
    envelope.update(cost)
    cache_row: dict = {}
    if ext_session is not None:
        from kernelbox.harness_ext_cache import ext_cache_stats
        envelope["ext_cache"] = ext_cache_stats(results)
        cache_row = {"ext_hits": envelope["ext_cache"].get("hits", 0),
                     "ext_stored": envelope["ext_cache"].get("stored", 0)}
    _record_result(st, agent, submission_id, "run_harness",
                   ok=ok, duration_s=duration, provenance=_provenance_row(provenance),
                   **ext, **cost, **cache_row)
    log.info("run_harness done sid=%s ok=%s %.2fs ext_builds=%d ext_build_s=%.1f "
             "est_gpu_usd=%s ext_build_usd=%s%s", submission_id, ok, duration,
             ext.get("ext_builds", 0), ext.get("ext_build_s", 0.0),
             cost.get("est_gpu_usd", "?"), cost.get("ext_build_usd", 0),
             "".join(f" {k}={v}" for k, v in cache_row.items()))
    return envelope


async def _ext_cache_session(st, gpu_type):
    store = getattr(st, "ext_cache_store", None)
    if store is None:
        return None, {}
    from kernelbox.harness_ext_cache import DispatchSession
    session = DispatchSession(store, auth._client_key(),
                              gpu_type=_asked_gpu_type(gpu_type)[0])
    try:
        config = await asyncio.to_thread(session.prepare)
    except Exception as exc:                             # noqa: BLE001
        log.warning("run_harness: the build cache store failed (%s: %s); "
                    "this run builds", type(exc).__name__, exc)
        return None, {}
    return session, {"ext_cache": session, "config": config}


@tool(name="run_harness", structured_output=True)
async def run_harness_tool(st,
                           test_source: Annotated[str, Field(
                               description="The harness Python (init()/init_once() + "
                                           "run() or kernel_mode()); it runs only in a "
                                           "single-use Modal container.")],
                           files: Annotated[dict | None, Field(
                               description="Files staged beside the harness for a "
                                           "relative open(): {name: {data_b64, "
                                           "encoding: b64 | zlib+b64}} (<= 32 files, "
                                           "<= 48 MiB decoded in total).")] = None,
                           kernel_mode_code: Annotated[str | None, Field(
                               description="Code that replaces the harness's "
                                           "kernel_mode().")] = None,
                           wall_time: Annotated[bool, Field(
                               description="Time with the wall clock instead of CUDA "
                                           "events.")] = False,
                           eval_timeout_s: Annotated[float | None, Field(
                               description="Per-launch watchdog in seconds (default "
                                           "20; a value outside 1..120 is clamped "
                                           "into it).")] = None,
                           benchmark: Annotated[dict | None, Field(
                               description="Overrides the harness's benchmark: "
                                           "{warmup: 0..1000, iters: 1..1000000, "
                                           "benchtime: seconds in (0, 10]}, each "
                                           "optional.")] = None,
                           want_plan: Annotated[bool, Field(
                               description="With kernel_mode: also return the "
                                           "serialized plan and a run_cubin template.")] = False,
                           return_files: Annotated[list[str] | None, Field(
                               description="Files the harness writes into its directory to "
                                           "send back as result.files {name: {data_b64, "
                                           "sha256, bytes}} (<= 8 relative names, <= 2 MiB "
                                           "in all), e.g. a capture bundle")] = None,
                           gpu_type: Annotated[str | None, _GPU_TYPE] = None,
                           gpu_task_timeout_s: Annotated[float | None, _GPU_TASK_TIMEOUT] = None,
                           priority: Annotated[str | None, _PRIORITY] = None,
                           wait_s: Annotated[float | None, _WAIT_S] = None
                           ) -> dict[str, object]:
    """Run your own Python test file (init()/init_once() + run() or
    kernel_mode(), plus optional files) in a fresh single-use Modal GPU
    container: it checks your kernel against a PyTorch reference and times
    it. Modal backend only. The result's passed is the check's verdict
    (null: some output was not compared) and its console holds what
    the file printed. The file's contract, an example and what the benchmark
    times: kbox_help('harness'). A long run may answer
    {pending: true, submission_id} (wait_s); batch_result collects it.

    The test file's contract, a worked example, what a launch's n means
    and what the benchmark's "timed" key says: kbox_help('harness').

    Run a FULL posted kernelbox iterate-style harness on a fresh
    hardened single-use Modal GPU container (contract
    run_harness@1). It takes POSTED
    content, so it works on the serverless deploy. Payload: test_source (init()/init_once()
    state dict with kernel_source/kernel + inputs/expected/
    outputs/atol/rtol, plus run(inputs) or kernel_mode(...)),
    optional files {name: {data_b64, encoding: b64|zlib+b64}}
    staged next to the harness for relative open() (cubins, PTX,
    .h5; <=32 files, <=48 MiB decoded total), kernel_mode_code
    override, wall_time, eval_timeout_s (clamp 1..120, default
    20), benchmark {warmup, iters, benchtime}, want_plan, return_files.
    Result run_harness_result@1: ok (it ran, nothing failed), passed
    (the outputs matched expected: true / false / null when some output
    was not compared), console (what the harness printed: the last 3 KiB),
    benchmark (with "timed": kernel
    launches only, or the whole run() call round trip), suite,
    suite_cases, timings, metadata, gpu, staging, error?, files (with
    return_files: the named files the harness left, base64), and
    with want_plan on a kernel_mode harness a plan_bundle:
    serialized wire-form steps + raw inputs/expected (zlib+b64) +
    out_specs + kernel_sources (per-slot kind/name/sha256/file) +
    a run_cubin@1-composable run_cubin_template whose cubin slots
    are '@slot:<i>' placeholders. kernel_mode always plans in the
    isolated no-GPU subprocess. SECURITY: the harness Python only
    ever executes inside the single-use HarnessGpuEvaluator Modal
    container — the tool refuses non-Modal backends (a local GPU
    server never runs posted Python on its host).
    """
    tool_t0 = time.monotonic()                      # the call's total_s starts here
    _refuse_harness_where_stores_are_off(st)       # before any work
    if st.settings.package == "fast":      # no HarnessGpuEvaluator is deployed: refuse before any work
        from kernelbox.release_package import NO_HARNESS_REFUSAL
        raise RuntimeError(NO_HARNESS_REFUSAL)
    why = _harness_policy_refusal(st)      # the operator's KBOX_MCP_HARNESS: before any work too
    if why:
        if why is HARNESS_ADMIN_ONLY:
            log.warning("tier: run_harness rejected (KBOX_MCP_HARNESS=admin) for agent=%s tier=%s",
                        auth.agent_id_var.get(), auth._agent_tier_var.get())
            raise PermissionError(why)
        raise RuntimeError(why)
    auth._submit_priority_var.set(validate._priority_arg(priority))
    from kernelbox.harness_eval import validate_harness_payload
    # The cheap gates first: a refused call must not cost the decode of its files.
    _harness_backend_guard()
    pending.admit(st, wait_s)               # before the rate-limit token
    limits._check_rate_limit(st)
    raw_harness = {
        "test_source": test_source, "files": files,
        "kernel_mode_code": kernel_mode_code, "wall_time": wall_time,
        "eval_timeout_s": eval_timeout_s, "benchmark": benchmark,
        "want_plan": want_plan, "return_files": return_files,
    }
    try:
        payload = await _offload_if_large(
            st, cpu_pool.approx_payload_bytes(raw_harness),
            validate_harness_payload, raw_harness, label="run_harness")
    except cpu_pool.CpuPoolBusy:
        limits._refund_token_rate_limit(st)
        raise
    gpu_type = validate._coerce_open_gpu_type(gpu_type)  # same policy as run_cubin

    async def body(submission_id):
        envelope = await _dispatch_run_harness(st,
            payload, gpu_type=gpu_type, gpu_task_timeout_s=gpu_task_timeout_s,
            submission_id=submission_id, ext_cache=True)   # the caller's own code
        result = envelope["results"][0] if envelope["results"] else {
            "ok": False, "error": "empty result from GPU backend",
            "error_type": "RuntimeError"}
        for key in ("submission_id", "duration_s", "queue_wait_s", "agent"):
            result[key] = envelope[key]
        for key in ("est_gpu_usd", "ext_build_usd"):    # what the run cost
            if key in envelope:
                result[key] = envelope[key]
        # from the tool's entry to the recorded result; the harness's own Python launches its
        # kernels, untimed, so the call has no GPU-active time
        _stamp_time_split(envelope, envelope["results"], total_s=time.monotonic() - tool_t0,
                          queue_wait=envelope["queue_wait_s"], kernel_time=False)
        usage_log.record_op(st, "run_harness", envelope, envelope["results"], gpu_type=gpu_type,
                            posture="untrusted")
        copy_time_split(envelope, result)
        return result
    try:
        return await pending.run_blocking(
            st, "run_harness", body, wait_s=wait_s, n_items=1, gpu_type=gpu_type)
    except TableFull:
        # charged above, before its job: no one caller filled the table, so the token's charge comes back and
        # the caller's own stays, as for a submit (tools/batch.py)
        limits._refund_token_rate_limit(st)
        raise


def _record_result(st, agent: str, submission_id: str, tool: str,
                   *, ok: bool, duration_s: float, **extra) -> None:
    limits.record_call(st, agent, submission_id, tool, ok=ok, duration_s=duration_s, **extra)


def _ext_build_stats(results) -> dict:
    """Container-reported (untrusted) extension builds, clamped: statistics only."""
    count, secs = 0, 0.0
    for r in results:
        eb = r.get("ext_builds") if isinstance(r, dict) else None
        if not isinstance(eb, dict):
            continue
        n = eb.get("count")
        if isinstance(n, int) and not isinstance(n, bool) and 0 < n < 10_000:
            count += n
        secs += _finite_s(eb.get("seconds"))
    return {"ext_builds": count, "ext_build_s": round(secs, 1)} if count else {}


def _finite_s(v) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return 0.0
    try:
        f = float(v)
    except OverflowError:
        return 0.0
    return f if math.isfinite(f) and 0 <= f < 86_400 else 0.0


def _harness_cost(results, gpu_type, ext: dict) -> dict:
    """Catalog-priced GPU and extension-build seconds: a lower bound (container startup is not counted)."""
    from kerneltools import gpu_catalog
    asked, _ = _asked_gpu_type(gpu_type)
    try:
        rate = float(gpu_catalog.gpu_entry(asked)["price_per_hour_usd"]) / 3600.0
    except Exception:                                    # noqa: BLE001
        return {}
    secs = sum(_finite_s((r.get("timings") or {}).get("container_total_s"))
               for r in results
               if isinstance(r, dict) and isinstance(r.get("timings"), dict))
    out = {"est_gpu_usd": round(secs * rate, 5)}
    if ext:
        out["ext_build_usd"] = round(ext["ext_build_s"] * rate, 5)
    return out
