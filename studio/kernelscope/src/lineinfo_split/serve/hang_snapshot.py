"""run {hang_snapshot: true}: the run as one ktime hang capture, and where each warp stopped
(docs/HANG_DEBUGGING.md "From a run").

The run hands its kernel and launch to the ktime op with ``capture_mode: "hang"``: one launch of a
build that stores every stamp as it is taken, which KernelBox's salvage reads while the kernel
hangs and after its watchdog kills it (ktime/hang). The reply keeps a failed run's shape and adds
``hang_snapshot``, a compact reading of that capture: each warp's last stamp (its SASS row and
source line), the wait it never left, its lane masks and its state, and the grid's verdict. The
whole capture is stored as a ktime run, which ``ktime_get {run_id}`` and the Warp timeline open.

A run without the key never imports this module (run/execute.py:op_sassrun), so it sends KernelBox
what it sent before the key existed."""
from __future__ import annotations

import json
import math
from typing import Optional, Tuple

from .run.base import bad_request
from .validate import _OpConfig, refuse

Reply = Tuple[int, dict]

#: what every snapshot is, and is not (the maintainer's terms for the row): a hang's, a fault's, and the
#: block of a launch that finished, which holds no warp positions
_HOLDS = ("read from ktime's hang capture of it: each warp's last stamp (its SASS row and source "
          "line), the wait it never left, its lanes (launched, and left through an EXIT) and its "
          "state. It holds no barrier state and no register values, and it is not a core dump.")
WHAT = "Where each warp of this launch was when the watchdog fired, " + _HOLDS
WHAT_FAULT = "Where each warp of this launch was when the kernel faulted, " + _HOLDS
WHAT_COMPLETED = ("ktime's hang capture of this launch, which finished, so no warp stopped and "
                  "this block lists no warp positions; ktime_get {run_id} opens the stored "
                  "capture.")
INSTRUMENTED = ("The kernel ran instrumented: hang mode adds 4 or 5 registers, which may lower "
                "occupancy, and a store at every stamp, which changes timing, so a hang that "
                "depends on timing may not reproduce here, or may look different.")
NO_HANG = ("No hang: the instrumented launch finished inside its watchdog, so there is nothing to "
           "snapshot. Its outputs were not judged; run again without hang_snapshot for a judged run.")

#: the run's keys the capture takes as they are: which kernel, which launch, which GPU
PASSED = ("name", "function", "patch_id", "version_id", "expect_version", "plan", "shape",
          "grid", "block", "shmem", "dims", "args", "input", "gpu_type", "timeout",
          "cooperative", "stored_launch", "placement_wait_s")
#: the run's keys that only shape a judged run's reply or its dispatch wait, which this run has not
UNUSED = ("hang_snapshot", "dry_run", "readback", "readback_elements", "readback_storage",
          "capture", "remember", "session", "download_files", "wait_s", "phased_timing", "expected")
_TIMED = ("a time of an instrumented launch is not the kernel's time: hang mode adds registers "
          "and a store at every stamp")
_ONE = "a snapshot follows one launch of one kernel"
#: the run's keys that ask for what one instrumented, unjudged launch cannot give, and why
REFUSED = {
    "bench": _TIMED, "sol": _TIMED,
    "compare": _ONE, "ref": _ONE, "ref_launch": _ONE, "numscope": _ONE, "repeat": _ONE,
    "input_checks": _ONE,
    "sanitize": "compute-sanitizer would instrument the launch a second time",
    "same_as": "the capture judges no outputs", "same_as_outputs": "the capture judges no outputs",
    "static_audit": "the audit reads the cubin a run sends, and this sends ktime's build of it",
    "phase_a": "the capture builds from the saved kernel, not a pending build",
    "early_run_token": "the capture builds from the saved kernel, not a pending build",
    "cubins": "it shapes an exported item, and this run exports none",
}

#: the state words of the block, from the analysis's (ktime/hang/analysis.py:analyze)
STATE_WORDS = {"stuck": "stuck", "progressing": "spinning", "exited": "exited",
               "never_started": "never started", "in_flight": "in flight"}
_ORDER = {"stuck": 0, "spinning": 1, "in flight": 2, "exited": 3, "never started": 4}
#: the most rows a block lists; the stored capture holds every warp
ROWS_MAX = 32
#: the reply fields taken from the capture's reply as they are
CARRIED = ("name", "function", "symbol", "patch_id", "stack_version", "launch", "launch_from",
            "stored_launch", "launch_plan", "launch_plan_mismatch", "plan_evaluated",
            "gpu_type", "measured_version_id", "cubin_sha256", "execution", "default_launch",
            "warning")


def run(cfg: _OpConfig, body: dict, *, context=None) -> Reply:
    """The run of ``body`` (whose ``hang_snapshot`` is set) as one ktime hang capture -> the
    run's reply with ``hang_snapshot``; a dry run is the plain dry run plus what would run."""
    if body.get("hang_snapshot") is not True:
        return bad_request("'hang_snapshot' must be true, false or absent (true: run the kernel "
                           "once as ktime's hang capture and say where each warp stopped)")
    refusal = _refusal(body, context)
    if refusal is not None:
        return refusal
    if body.get("dry_run") is True:
        return _dry_run(cfg, body, context)
    from .. import mcp_exec
    from .run.execute import unconfigured_refusal
    ok, why = mcp_exec.available()
    if not ok:
        return unconfigured_refusal(why)
    ok, why = mcp_exec.salvage_supported()
    if not ok:
        return refuse(200, "hang_snapshot", "salvage_unsupported",
                      "hang_snapshot needs a KernelBox server that advertises run_cubin_salvage, "
                      "which reads the hung launch's record before and after its watchdog kills "
                      f"it, and the selected one does not: {why}",
                      hint="pick a boundary whose KernelBox advertises run_cubin_salvage (the "
                           "KernelBox MCP's server_status lists its capabilities), or run "
                           "without hang_snapshot")
    from .op_table import op_handler
    code, payload = op_handler("ktime")(cfg, ktime_body(body))
    return _reply(code, payload)


def _refusal(body: dict, context) -> Optional[Reply]:
    """What the request asks beside hang_snapshot that one instrumented launch cannot give."""
    asked = sorted(k for k in body if k in REFUSED and body[k] is not None and body[k] is not False)
    if asked:
        if "bench" in asked:
            lead = ("hang_snapshot cannot go with bench: the kernel runs instrumented, so a "
                    "benchmark of it would not time your kernel. Time it in a run without "
                    "hang_snapshot.")
        else:
            lead = f"hang_snapshot cannot go with {', '.join(asked)}."
        why = "; ".join(f"{k}: {REFUSED[k]}" for k in asked)
        return refuse(400, "request", "hang_snapshot_refused", f"{lead} ({why})",
                      hint="send hang_snapshot with the kernel's launch keys alone",
                      detail={"keys": asked})
    dry = body.get("dry_run")
    if dry is not None and not isinstance(dry, bool):     # 1 == True, so test the type
        return refuse(400, "request", "hang_snapshot_refused",
                      "hang_snapshot takes dry_run true or false: dry_run \"submit\" exports a plain "
                      "run's item, and dry_run: true says what the capture would run")
    # default_capture is the MCP run tool's capture default (mcp_binding.MCP_PLAN_YIELDS), which
    # every MCP run carries: no other op's evidence, and the capture reads nothing back by it
    if context is not None and any(v is not None for k, v in vars(context).items()
                                   if k != "default_capture"):
        return refuse(400, "request", "hang_snapshot_refused",
                      "hang_snapshot runs the saved kernel from a request of its own; a run "
                      "made inside another op (a pending apply, an early run, phase A, an "
                      "export) cannot take it")
    if "timeout" in body:
        # the run's own range (its dry run checks the same), and at least 1 s for the live reads
        from .run.prepare import launch_timeout
        t, bad = launch_timeout(body)
        if bad is not None:
            return bad
        if t < 1.0:
            return bad_request("with hang_snapshot the run's 'timeout' is the capture's watchdog: "
                               "at least 1 s, so the live reads have a kernel to read")
    return None


def ktime_body(body: dict) -> dict:
    """The ktime request of the capture: the run's kernel and launch keys, in hang mode, asking
    for its points' source lines."""
    from .ktime_refusals import HANG_LINES_KEY
    return {**{k: body[k] for k in PASSED if k in body}, "capture_mode": "hang",
            HANG_LINES_KEY: True}


def _watchdog_s(body: dict) -> float:
    """The capture's watchdog: the run's timeout, else hang mode's default."""
    from ..ktime import hang
    return float(body.get("timeout", hang.DEFAULT_TIMEOUT_S))


def _dry_run(cfg: _OpConfig, body: dict, context) -> Reply:
    """The plain dry run of the kernel (what would launch), plus what the capture would run.
    Nothing is built, and KernelBox is not asked: its salvage capability is read from this
    client's cache. An arch hang capture cannot store on refuses as the capture would."""
    from .. import kbox_client
    from ..ktime import hang
    from ..ktime.hang import kit
    from ..ktime.model import KtimeError
    from .run.execute import run_launch
    plain = {k: v for k, v in body.items() if k != "hang_snapshot"}
    code, payload = run_launch(cfg, plain, context=context)
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return code, payload
    arch = (payload.get("where") or {}).get("cubin_arch")
    try:
        if arch:
            kit.refuse_arch(arch)
    except KtimeError as e:
        return _reply(200, {"ok": False, "stage": "ktime", "code": e.code, "error": str(e),
                            "detail": e.detail, "dry_run": True, "name": payload.get("name"),
                            "function": payload.get("function")})
    caps = kbox_client._caps_peek() or {}
    salvage = ("advertised" if caps.get("run_cubin_salvage") is True
               else "not advertised: a run would refuse" if caps
               else "not known: a dry run does not ask KernelBox")
    payload["hang_snapshot"] = {
        "would_run": (f"one launch of ktime's hang-mode build of this kernel (capture_mode "
                      f"\"hang\") under a {_watchdog_s(body):g} s watchdog, with KernelBox's "
                      f"salvage reading its record {hang.DEFAULT_SNAPSHOTS} times "
                      f"{hang.capture.DEFAULT_INTERVAL_S:g} s apart and once after the kill. The reply "
                      "would carry hang_snapshot, the capture would be stored as a ktime run, and "
                      "the outputs would not be judged."),
        "run_cubin_salvage": salvage, "what": WHAT, "instrumented": INSTRUMENTED}
    return code, payload


def _reply(code: int, payload) -> Reply:
    """The capture's reply -> the run's: a hang or a fault is a failed run with the snapshot, a
    launch that finished is a run with nothing judged, and a refusal keeps its words."""
    from ..mcp_exec import RUNNER_NAME
    from .run.execute import reply_tail
    if not isinstance(payload, dict):
        return code, payload
    doc = payload.get("ktime")
    if payload.get("ok") is not True or not isinstance(doc, dict):
        why = (payload.get("error") if payload.get("ok") is not True
               else "its reply carried no ktime document")
        # a request the capture refused stays a request refusal, which no failed-run list keeps
        stage = payload.get("stage")
        out = dict(payload, ok=False, stage="request" if stage == "request" else "hang_snapshot",
                   error=f"the hang capture could not run: {why}")
        if stage and stage != "request":
            out["capture_stage"] = stage
        return code, out
    hs = doc.get("hang") if isinstance(doc.get("hang"), dict) else {}
    out = {k: payload[k] for k in CARRIED if k in payload}
    out["runner"] = RUNNER_NAME
    run_id = payload.get("run_id")
    outcome = hs.get("outcome")
    if outcome == "completed":
        out.update(ok=True, stage="done",
                   hang_snapshot={"verdict": "completed", "note": NO_HANG, "what": WHAT_COMPLETED,
                                  "instrumented": INSTRUMENTED, "run_id": run_id})
    else:
        block = snapshot(doc, run_id)
        out.update(ok=False, stage="run", hang_snapshot=block,
                   hint=f"hang_snapshot says where each warp is; ktime_get {{run_id: \"{run_id}\"}} "
                        "opens the whole capture, as the Warp timeline does")
        if outcome == "fault":
            err = f" ({hs['error']})" if hs.get("error") else ""
            out.update(code="kernel_fault", error=f"the kernel faulted{err}: {block['headline']}")
        else:
            out.update(code="kernel_hang",
                       error=f"the kernel did not finish inside its {block['watchdog_s']:g} s "
                             f"watchdog: {block['headline']}")
    out["elapsed_ms"] = payload.get("elapsed_ms")
    if payload.get("_ktime_retire_worker"):
        out["_ktime_retire_worker"] = True      # op_runner retires the worker, as for a ktime
    return reply_tail(None, 200, out)


def snapshot(doc: dict, run_id: Optional[str] = None) -> dict:
    """The compact ``hang_snapshot`` of a hang capture's ktime@1 document: the verdict, and one
    row per place where warps stopped, each with its warps (global indexes as ranges), state,
    last stamp, the wait it never left and its lane masks."""
    hs = doc.get("hang") if isinstance(doc.get("hang"), dict) else {}
    rows = _rows(doc, hs)
    block = {"what": WHAT_FAULT if hs.get("outcome") == "fault" else WHAT,
             "instrumented": INSTRUMENTED,
             "verdict": hs.get("verdict"),
             "headline": (doc.get("summary") or {}).get("headline"),
             "watchdog_s": float(hs.get("timeout_s") or 0.0),
             "live_reads": hs.get("live_reads"),
             "states": {STATE_WORDS.get(k, k): n for k, n in (hs.get("states") or {}).items()},
             "warps_total": doc.get("warps_total"),
             "warps_per_cta": _warps_per_cta(doc),
             "warps": rows[:ROWS_MAX], "run_id": run_id}
    if len(rows) > ROWS_MAX:
        block["rows_left_out"] = len(rows) - ROWS_MAX
    if not isinstance(doc.get("warps"), list):
        block["warps_note"] = ("the capture's warp records did not travel in its reply: "
                               "ktime_get {run_id, warps_page} pages them")
    for key in ("uncounted_exits", "not_captured", "salvage_errors", "limit"):
        if hs.get(key):
            block[key] = hs[key]
    if doc.get("warnings"):
        # the build's own words first: the registers it raised, a CTA it could not capture
        block["build_notes"] = [str(w)[:300] for w in doc["warnings"][:3]]
    return block


def _warps_per_cta(doc: dict) -> Optional[int]:
    """Warps per CTA of the launch, so a global warp index w is CTA w // warps_per_cta."""
    block = (doc.get("launch") or {}).get("block")
    try:
        dims = block if isinstance(block, (list, tuple)) else [block]
        return math.ceil(math.prod(int(x) for x in dims) / 32)
    except (TypeError, ValueError):
        return None


def _rows(doc: dict, hs: dict) -> list:
    """The warps grouped by everything the block says of each, stopped warps first."""
    lines = hs.get("lines") or {}
    pts = {p.get("id"): p for p in doc.get("points") or () if isinstance(p, dict)}
    by_pc = {(p.get("pc"), p.get("kind")): p for p in pts.values()}
    rows: dict = {}
    entered = set()
    for w in doc.get("warps") or ():
        if not isinstance(w, dict):
            continue
        entered.add(w.get("slot"))
        state = STATE_WORDS.get(w.get("hang_state"), str(w.get("hang_state")))
        last = _place(w.get("last"), pts, by_pc, lines)
        wait = _place(w.get("waiting_in"), pts, by_pc, lines)
        ln = w.get("lanes") or {}
        lanes = {"launched": ln.get("launched_mask"), "left": ln.get("left_mask")}
        if ln.get("exits"):
            lanes["left_through"] = [x.get("pc") for x in ln["exits"]]
        row = {"state": state, **({"last": last} if last else {}),
               **({"waiting_in": wait} if wait else {}), "lanes": lanes}
        key = json.dumps(row, sort_keys=True)
        rows.setdefault(key, dict(row, warps=[]))["warps"].append(w.get("slot"))
    nc = hs.get("not_captured") or {}
    captured = nc.get("captured_warps", doc.get("warps_total"))
    if isinstance(captured, int) and isinstance(doc.get("warps"), list):
        unborn = [s for s in range(captured) if s not in entered]
        if unborn:
            rows["never"] = {"state": STATE_WORDS["never_started"], "warps": unborn}
    out = sorted(rows.values(), key=lambda r: (_ORDER.get(r["state"], 5), -len(r["warps"]),
                                               min(r["warps"])))
    for r in out:
        r["count"] = len(r["warps"])
        r["warps"] = _ranges(r["warps"])
    return out


def _place(rec, pts: dict, by_pc: dict, lines: dict) -> Optional[dict]:
    """A warp's ``last`` or ``waiting_in`` as the block names a place: pc, SASS row and text,
    source line, and ``at_or_after`` where the record cannot tell the wait from a row past it."""
    if not isinstance(rec, dict) or rec.get("pc") is None:
        return None
    pt = pts.get(rec.get("pid")) or by_pc.get((rec.get("pc"), rec.get("kind"))) or {}
    out = {"pc": rec["pc"], "kind": rec.get("kind")}
    if rec.get("stamp"):
        out["stamp"] = rec["stamp"]
    if pt.get("row") is not None:
        out["row"] = pt["row"]
    if pt.get("text"):
        out["sass"] = pt["text"]
    if lines.get(rec["pc"]):
        out["line"] = lines[rec["pc"]]
    if rec.get("past_unknown"):
        out["at_or_after"] = True
    return out


def _ranges(slots) -> str:
    """Sorted warp indexes as ``0-3,8,10-11``."""
    spans: list = []
    for s in sorted(slots):
        if spans and s == spans[-1][1] + 1:
            spans[-1][1] = s
        else:
            spans.append([s, s])
    return ",".join(f"{a}-{b}" if b > a else str(a) for a, b in spans)
