"""The shapes of KernelBox's answers, read without a call: the cached capability and
config keys, the server version, catalog validity and a catalog's row for a GPU label,
deadlines, lost submissions and the operator words a refusal drops. kbox_client re-exports
the transport's names, and launch/gpu.py the catalog lookups."""
from __future__ import annotations

import asyncio
import math
import os
import re
from typing import Optional

from rsi_core.mcp import KboxMcpError


def _valid_catalog(cat) -> Optional[dict]:
    """The catalog if it is shaped like one, else None: a bad file is "no catalog"."""
    if not isinstance(cat, dict):
        return None
    gpus = cat.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        return None
    if not all(isinstance(g, dict) and g.get("gpu_type") for g in gpus):
        return None
    return cat


def listed_label(labels, gpu_type) -> Optional[str]:
    """The label of ``labels`` (one catalog's gpu_type labels) that names ``gpu_type``, or None. That is
    ``gpu_type`` itself when the catalog lists it, else the label an old spelling names now when the catalog lists
    that: KernelBox's "H100" asks Modal for its strict H100 since the "H100!" spelling was retired, while a KernelBox
    on an older bundle still lists "H100!". Lookup only: the person's label goes on to KernelBox as written, and each
    KernelBox reads it in its own spelling."""
    if not isinstance(gpu_type, str) or not gpu_type:
        return None
    labels = [x for x in labels or () if isinstance(x, str)]
    if gpu_type in labels:
        return gpu_type
    try:
        old = in_tree_catalog().OLD_GPU_LABELS
    except ImportError:         # a plan's sandboxed evaluation without the library: exact labels only
        return None
    now = old.get(gpu_type.strip().upper())
    return now if now in labels else None


def catalog_row(gpus, gpu_type) -> Optional[dict]:
    """The row of ``gpus`` (one catalog's GPU list) that names ``gpu_type`` (:func:`listed_label`), or None."""
    if not isinstance(gpus, list):
        return None
    rows = [g for g in gpus if isinstance(g, dict)]
    gt = listed_label([g.get("gpu_type") for g in rows], gpu_type)
    return next((g for g in rows if g.get("gpu_type") == gt), None) if gt else None


def in_tree_catalog():
    """The in-tree GPU catalog module (``kerneltools.gpu_catalog``), which the catalog lookups
    here and in launch/gpu.py read. It raises ImportError when the library does not import
    here, and each caller turns that into its own answer."""
    ensure_kerneltools_path()
    from kerneltools import gpu_catalog
    return gpu_catalog


def ensure_kerneltools_path() -> None:
    """Make ``import kerneltools`` resolvable from the repo layout, without an ambient
    PYTHONPATH: when the library is not findable, its root in this checkout goes on sys.path.
    KernelScope imports the library and never KernelBox (KERNELTOOLS step 1b), so KernelBox
    never goes on the path."""
    import importlib.util
    import sys
    try:
        if importlib.util.find_spec("kerneltools") is not None:
            return
    except (ImportError, ValueError):
        pass
    studio = os.path.abspath(os.path.join(
        os.path.dirname(__file__), os.pardir, os.pardir, os.pardir))
    cand = os.path.join(studio, "kerneltools", "python")
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)


# server_status.config values carried in the cached capability dict under client-only
# dotted keys, so they share its cache, version invalidation and disk seed
_TASK_TIMEOUT_KEY = "config.gpu_task_timeout_s"
_PLACEMENT_KEY = "config.placement_s"
# KernelBox's whole deadline for one dispatch at the default task timeout (c23 on)
_DEADLINE_KEY = "config.dispatch_deadline_s"
# the same for a submit_cubin_batch job, whose placement wait is the router's async allowance
_ASYNC_DEADLINE_KEY = "config.async_dispatch_deadline_s"
# the router's own allowance inside it, which a job's placement_wait_s replaces
_ASYNC_PLACEMENT_KEY = "config.async_placement_s"
_SUBMISSION_KEY = "config.submission_timeout_s"
# the dispatch deadline when the boundary has not said it: above the live Modal deadline
# (300 s task + 300 s placement). The one copy of this number.
DISPATCH_DEADLINE_FALLBACK_S = 660.0

#: how long a KernelBox answer of ``storeless: true`` holds for the private remote transport
#: (kbox_client._mode_fact_ttl_s). It is not rsi_core.mcp.DOWN_MEMO_S, which is how long a proven
#: absence of the endpoint is remembered, although both are 30 s today.
MODE_FACT_TTL_S = 30.0
#: how far ahead the mode fact must reach when a run is sent (kbox_client reads it): it covers the
#: run's way to KernelBox and the re-sends of a run that failed before it was sent, at the default
#: two retries with fast failures (the original report is the rest)
MODE_SEND_MARGIN_S = 6.0


# KernelBox's refusals that say its mode is no longer the one this client's cached answer named:
# a store a storeless server keeps none of (code ``storeless``, kernelbox/mcp/ephemeral_stores.py),
# or a person's call on a server that keeps runs (code ``person_tier``)
_MODE_REFUSAL_RE = re.compile(
    r"\bstoreless: [^\n]*? is off: this server keeps no store"
    r"|\bperson_tier: a person token's calls are off here: this server keeps runs")


_STORELESS_REFUSAL_RE = re.compile(r"\bstoreless: [^\n]*? is off: this server keeps no store")


def storeless_refusal(text) -> bool:
    """Whether ``text`` (a refusal's words) is KernelBox saying it is storeless."""
    return isinstance(text, str) and _STORELESS_REFUSAL_RE.search(text) is not None


def mode_refusal(text) -> bool:
    """Whether ``text`` (a refusal's words) is KernelBox saying its mode differs from what this
    client cached (:data:`_MODE_REFUSAL_RE`)."""
    return isinstance(text, str) and _MODE_REFUSAL_RE.search(text) is not None


def _positive(v) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not 0 < v < float("inf"):
        return None
    return float(v)


#: the client-only capability key that says a server_status reported ``storeless: true``: a KernelBox
#: that keeps no store, so nothing rides its volume and its NCU reports and power series come back
#: inline (kbox_client.inline_only)
STORELESS_KEY = "status.storeless"
# the server_status ``locality`` block (kernelbox.locality_facts), which /api/status passes on
LOCALITY_KEY = "status.locality"
# the capabilities that need KernelBox's volume or stores, which a storeless server has none of,
# whatever its status lists
_STORE_CAPS = ("stage_blob", "fetch_blob", "promote_blob", "share_blob", "artifact_store",
               "run_cubin_seed_file", "run_cubin_seed_artifact",
               "run_cubin_expected_file", "run_cubin_cubin_file", "run_cubin_return_volume",
               "run_cubin_return_head")


def _caps_of(status) -> dict:
    """A server_status's ``capabilities`` (a copy) plus its config timeouts, and
    :data:`STORELESS_KEY` with the server's ``storeless`` answer whenever it gives one: every
    KernelBox since that mode says it, so a record without the key is an older server's. A
    storeless server's also has every volume path off and only the inline report sink."""
    caps = status.get("capabilities") if isinstance(status, dict) else None
    caps = dict(caps) if isinstance(caps, dict) else {}
    if isinstance(status, dict) and "storeless" in status:
        caps[STORELESS_KEY] = status.get("storeless") is True
    if isinstance(status, dict) and isinstance(status.get("locality"), dict):
        caps[LOCALITY_KEY] = dict(status["locality"])
    if caps.get(STORELESS_KEY) is True:
        caps.update(dict.fromkeys(_STORE_CAPS, False))
        sinks = caps.get("profile_cubin_report_sinks")
        if isinstance(sinks, list):
            caps["profile_cubin_report_sinks"] = [s for s in sinks if s != "volume"]
    cfg = status.get("config") if isinstance(status, dict) else None
    t = cfg.get("gpu_task_timeout_s") if isinstance(cfg, dict) else None
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        caps[_TASK_TIMEOUT_KEY] = float(t)
    p = cfg.get("placement_s") if isinstance(cfg, dict) else None
    if isinstance(p, (int, float)) and not isinstance(p, bool):
        caps[_PLACEMENT_KEY] = float(p)
    for key, name in ((_DEADLINE_KEY, "dispatch_deadline_s"),
                      (_ASYNC_DEADLINE_KEY, "async_dispatch_deadline_s"),
                      (_ASYNC_PLACEMENT_KEY, "async_placement_s"),
                      (_SUBMISSION_KEY, "submission_timeout_s")):
        v = cfg.get(name) if isinstance(cfg, dict) else None
        if _positive(v) is not None:
            caps[key] = float(v)
    return caps


# The kind each capability value KernelScope reads must have, as KernelBox's server_status builds it
# (kernelbox mcp/tools/meta.py). A value of another kind is a malformed answer, never a feature: a
# string "false" is truthy, and a list of objects cannot be a set of names. A key not listed here is
# one nothing here reads, so it is not checked.
_CAP_FLAGS = frozenset((
    "run_cubin_repeat", "run_cubin_salvage", "run_cubin_salvage_on_error",
    "gpu_warm_boot", "run_cubin_bench_poison", "run_cubin_bench_refresh",
    "run_cubin_bench_verify_sample", "run_cubin_cubin_file", "run_cubin_cubin_z64",
    "run_cubin_expected_file", "run_cubin_probe_outputs", "run_cubin_return_bounded",
    "run_cubin_return_head", "run_cubin_return_volume", "run_cubin_seed_file",
    "run_cubin_seed_artifact", "run_cubin_tma_offset",
    "stage_blob", "fetch_blob", "precompile_kernels", "profile_cubin", "profile_cubin_report",
    "profile_cubin_param_bytes", "profile_cubin_seed_patterns", "profile_cubin_tma_desc",
    "run_harness", "priority_hint", "whole_step_hint", "input_transform",
    "run_cubin_power_samples", "run_cubin_bench_verify_last_launch",
    "run_cubin_bench_readback_last_launch", "run_cubin_bench_span", "run_cubin_bench_pre_steps"))
_CAP_NAMES = frozenset((
    "run_cubin_seed_patterns", "run_cubin_seed_tuning", "run_cubin_seed_digests",
    "run_cubin_grid_symbols", "run_cubin_place", "run_cubin_l2_start",
    "profile_cubin_cache_controls", "profile_cubin_clock_controls", "profile_cubin_report_sinks",
    "profile_cubin_sets"))
_CAP_COUNTS = frozenset(("max_run_cubin_items", "max_plan_step_params", "max_return_total_bytes",
                         "profile_cubin_report_max_bytes"))
_CAP_MAPS = frozenset(("blob_store_policy", "run_cubin_phased_timing"))
# a sentence KernelBox gives when it cannot do something (present only then)
_CAP_WORDS = frozenset(("profile_unavailable",))
_CAP_SECONDS = frozenset(("submission_timeout_s", "sync_pending_s", "placement_wait_s"))


def caps_shape_error(caps) -> Optional[str]:
    """Why a capability block (``_caps_of``'s) is malformed, naming the first bad value, or None
    when every value KernelScope reads has its kind, so the probe never acts on a value of the wrong
    kind."""
    if not isinstance(caps, dict):
        return "the capabilities are not an object"
    for key in sorted(k for k in caps if isinstance(k, str)):
        v = caps[key]
        if key in _CAP_FLAGS and not isinstance(v, bool):
            return f"capability {key} is {v!r}, not true or false"
        if key in _CAP_NAMES and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            return f"capability {key} is {v!r}, not a list of names"
        if key in _CAP_COUNTS and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
            return f"capability {key} is {v!r}, not a count"
        if key in _CAP_MAPS and not isinstance(v, dict):
            return f"capability {key} is {v!r}, not an object"
        if key in _CAP_WORDS and not isinstance(v, str):
            return f"capability {key} is {v!r}, not a sentence"
        if key in _CAP_SECONDS and v is not None and (
                isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < float("inf")):
            return f"capability {key} is {v!r}, not a number of seconds"
    if any(not isinstance(k, str) for k in caps):
        return "the capabilities have a key that is not a name"
    return None


def status_caps_error(status) -> Optional[str]:
    """Why a server_status's capabilities are malformed, or None: a ``capabilities`` value that is
    there but not an object (which ``_caps_of`` would read as none), else ``caps_shape_error`` of
    ``_caps_of(status)``. A status with no ``capabilities`` at all is an older server's, not a bad one."""
    if isinstance(status, dict) and "capabilities" in status \
            and not isinstance(status["capabilities"], dict):
        return f"its capabilities are {status['capabilities']!r}, not an object"
    return caps_shape_error(_caps_of(status))


def _server_version(status) -> Optional[str]:
    """What the server calls itself (``code_version.commit``, ``-dirty`` marked, else a flat
    ``version`` / ``server_version`` / ``build``), or None: then only the TTL invalidates."""
    if not isinstance(status, dict):
        return None
    cv = status.get("code_version")
    if isinstance(cv, dict):
        commit = cv.get("commit")
        if isinstance(commit, str) and commit.strip():
            commit = commit.strip()
            return commit + "-dirty" if cv.get("dirty") is True else commit
    for k in ("version", "server_version", "build"):
        v = status.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
    return None


def _is_timeout(e: Optional[BaseException]) -> bool:
    """Is ``e``, or anything it wraps, a deadline? The MCP SDK wraps an httpx.ReadTimeout
    in an ExceptionGroup, so the walk covers members, ``__cause__`` and ``__context__``."""
    seen: set = set()
    todo = [e]
    while todo:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, KboxMcpError):
            if x.stage == "mcp-timeout":
                return True
        elif isinstance(x, (TimeoutError, asyncio.TimeoutError)):
            return True
        elif any("Timeout" in c.__name__ for c in type(x).__mro__):
            return True            # httpx.TimeoutException, httpcore's, ...
        elif not isinstance(x, BaseExceptionGroup) and \
                "timed out" in str(x).lower():
            return True
        if isinstance(x, BaseExceptionGroup):
            todo.extend(x.exceptions)
        todo.extend((x.__cause__, x.__context__))
    return False


# KernelBox's unknown-id refusal: the server restarted or was redeployed
_LOST_SID_RE = re.compile(r"Unknown or inaccessible submission_id")
LOST_TWICE = ("KernelBox lost this run twice (ids {ids}): it was most likely "
              "restarted or redeployed while the run waited. Nothing came "
              "back; run it again once KernelBox answers")
RESUBMITTED = "resubmitted after a server restart"


class _NoSubmitTool(Exception):
    """The server refused submit_cubin_batch as a tool it does not have."""


# an MCP server's refusal of submit_cubin_batch as an unknown tool
_NO_SUBMIT_RE = re.compile(
    r"(?i)(unknown tool|tool not found|no such tool)\W+\S*submit_cubin_batch"
    r"|submit_cubin_batch\W+(?:is )?not (?:found|a known tool)")


class _LostSubmission(Exception):
    """KernelBox answered "unknown submission_id" for a job it accepted."""

    def __init__(self, sid: str, error: Optional[BaseException] = None):
        super().__init__(sid)
        self.sid = sid
        self.error = error


# KernelBox's words for a run that ended and whose result it dropped, by its full table or its byte budget
# (batch_jobs.RESULT_DROPPED). A table drop's words begin as an unknown id's, but the run is over, so it is not
# lost and KernelBox's own words say what happened and to run it again.
_DROPPED_RE = re.compile(r"result was dropped")


def _is_dropped(e: BaseException) -> bool:
    return isinstance(e, KboxMcpError) and e.stage == "mcp-tool" \
        and bool(_DROPPED_RE.search(str(e)))


def _is_lost(e: BaseException) -> bool:
    return isinstance(e, KboxMcpError) and e.stage == "mcp-tool" \
        and bool(_LOST_SID_RE.search(str(e))) and not _is_dropped(e)


# KernelBox's refusal when the GPU line for all people is full (kernelbox/mcp/gpu_queue.py
# _check_queue_admission): the persons' token's own cap on its GPU jobs running or waiting, which counts every
# person together, so nothing of the refused call was queued. Only KernelBox's own refusal matches: a tool's
# failure (rsi_core.mcp "MCP tool <tool> failed:", FastMCP's "Error executing tool <tool>:" maybe after it) that
# starts with the cap's words and goes on to "this one was not queued". Another stage, or other words that quote
# the sentence, never match, nor does a person's own share ("GPU limit per person reached"). Its number is the
# runs in that line (kbox_client.waiting_for_a_place).
LINE_FULL_RE = re.compile(
    r"MCP tool \w+ failed: (?:Error executing tool \w+: )?Per-agent GPU cap exceeded for '[^']*' \(cap=\d+\): "
    r"the GPU line for all people on this machine is full, as everyone together has (\d+) GPU request\(s\) "
    r"running or waiting; this one was not queued\.")
# The sentence kbox_client adds to that refusal once a call has waited for a place as long as it may, which the
# web pane's words read back (serve/boundary_words.py)
LINE_WAITED = "This run waited {s:.0f} s for a place in that line, the most CUDA Explorer waits."
LINE_WAITED_RE = re.compile(r"This run waited (\d+) s for a place in that line\b")
# What kbox_client adds after it when earlier GPU calls of the same run got past the line, so the run did start
LINE_RAN = "Its earlier GPU calls had got past the line."
LINE_RAN_RE = re.compile(re.escape(LINE_RAN))


def line_full_count(e: BaseException) -> Optional[int]:
    """The runs in the GPU line for all people when ``e`` is KernelBox's own refusal for that line being full
    (LINE_FULL_RE), else None."""
    if not isinstance(e, KboxMcpError) or e.stage != "mcp-tool":
        return None
    m = LINE_FULL_RE.match(str(e))
    return int(m.group(1)) if m else None


# KernelBox's refusal when its table of batch submissions is full, or its free slots are held for callers refused
# before (kernelbox/mcp/batch_jobs.py TABLE_FULL_MSG): nothing of the call was kept, and KernelBox keeps its place
# in line for a slot while it is sent again within 15 s, in the one line it keeps for the GPU line for all people
# too. Only KernelBox's own
# refusal matches, as for LINE_FULL_RE. Its number is the table's size.
TABLE_FULL_RE = re.compile(
    r"MCP tool \w+ failed: (?:Error executing tool \w+: )?the server holds \d+ of its (\d+) batch submissions, and "
    r"gives each slot it frees to the caller refused longest ago\b")


def place_refusal(e: BaseException) -> Optional[tuple]:
    """``("line", runs)`` when ``e`` is KernelBox's own refusal for the GPU line for all people being full
    (:func:`line_full_count`), ``("table", slots)`` for its table of batch submissions being full (TABLE_FULL_RE),
    else None. Either way nothing of the call was kept, and it waits for a place (kbox_client.waiting_for_a_place)."""
    runs = line_full_count(e)
    if runs is not None:
        return "line", runs
    if not isinstance(e, KboxMcpError) or e.stage != "mcp-tool":
        return None
    m = TABLE_FULL_RE.match(str(e))
    return ("table", int(m.group(1))) if m else None


_SIGNAL_KEYS = ("status", "state", "terminal", "elapsed_s", "in_state_s",
                "gpu_queue", "modal", "timed_out", "gpu_wait")
_SIGNAL_HISTORY = 8


def _placed_after_s(st) -> Optional[float]:
    """KernelBox's ``placed_after_s`` (seconds from submission to a GPU
    taking the batch) from a status or a result, top level or in its
    ``timeline`` / ``batch.timeline``; None when the server sends none."""
    if not isinstance(st, dict):
        return None
    for d in (st, st.get("timeline"), (st.get("batch") or {}).get("timeline")
              if isinstance(st.get("batch"), dict) else None):
        v = d.get("placed_after_s") if isinstance(d, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool) \
                and 0 <= v < float("inf"):
            return float(v)
    return None


# an env-var parenthetical the transport appends to a deadline: operator words
_ENV_PAREN_RE = re.compile(r"\s*\((?:KBOX|MODAL)_[A-Z0-9_]+\)")
# KernelBox's trailing "(operator: KBOX_... sets ...)" sentence
_OPERATOR_PAREN_RE = re.compile(r"\s*\(operator: [^()]*\)")
#: operator advice a web user or an agent cannot act on
_OPERATOR_WORDS_RE = re.compile(
    r"KBOX_[A-Z0-9_]+|MODAL_[A-Z0-9_]+|`?modal (?:app|container|deploy|run|"
    r"profile)\b|kernelbox\.deploy")
_PLAIN_HINTS = {
    "mcp-timeout": ("the GPU is busy or starting, or KernelBox is slow to "
                    "answer: retry in a minute (status shows the GPU queue)"),
    "mcp-connect": ("KernelBox did not answer: it may be restarting or "
                    "redeploying (retry in a minute), or this serve's GPU "
                    "boundary is set up wrong (status {full: true} shows "
                    "execution.boundaries)"),
}


# KernelBox's refusal when the agent has its cap of unfinished batch submissions
_AGENT_CAP_RE = re.compile(r"has \d+ unfinished batch submissions")
TOO_MANY_RUNS = ("too many unfinished GPU runs: collect or cancel an earlier "
                 "run (run_result / cancel)")


_ENVELOPE_TIMING_KEYS = ("handler_duration_s", "worker_s", "server_s",
                         "backend_s", "handoff_s", "batch_glue_s",
                         "clock_sample_s", "seed_memo_s")


def _seconds(value):
    return type(value) in (int, float) and 0 <= value < 1e12 and math.isfinite(value)


def _container_ms(stamps):
    """Count a container invocation once, even if all its items repeat its clock.

    Use the clocks behind KernelBox's usage log. Only durations leave this function.
    The time after a container's last call is unknown here.
    """
    calls = {}
    for t in stamps:
        c = t.get("container")
        start, end = t.get("fn_start_epoch"), t.get("fn_end_epoch")
        if not (isinstance(c, dict) and isinstance(c.get("id"), str) and c["id"]
                and _seconds(start) and _seconds(end) and start <= end):
            return {}
        boot = None
        if c.get("cold") is False:
            boot = 0
        elif c.get("cold") is True and isinstance(c.get("boot"), dict):
            b = c["boot"]
            first = b.get("enter_epoch" if b.get("snapshot") == "restored" else "proc_start_epoch")
            if _seconds(first) and first <= start:
                boot = start - first
        key = (c["id"], start)
        times = (end - start, boot)
        if calls.setdefault(key, times) != times:
            return {}
    out = {"container_calls": len(calls),
           "container_ms": round(sum(s for s, _ in calls.values()) * 1000, 3)}
    if all(b is not None for _, b in calls.values()):
        out["boot_ms"] = round(sum(b for _, b in calls.values()) * 1000, 3)
    return out


def batch_timing(env, results):
    """Totals for the entire dispatch, including warmups and any dither reference.

    KernelBox reports the event, queue and benchmark totals in the envelope. An
    item's seed, readback and launch timers belong to that item alone. Omit a
    subtotal if one item lacks its clock. None of these fields includes idle time.
    """
    out = {}
    for name in ("gpu_active", "bench_overhead", "modal_queue"):
        v = env.get(name + "_s")
        if _seconds(v):
            out[name + "_ms"] = round(1000 * v, 3)
    stamps = [r.get("timings") for r in results]
    if stamps and all(isinstance(t, dict) for t in stamps):
        out.update(_container_ms(stamps))
        # KernelBox still emits worker_s when it skipped missing item clocks.
        if _seconds(env.get("worker_s")) and all(_seconds(t.get("container_total_s")) for t in stamps):
            out["worker_ms"] = round(1000 * env["worker_s"], 3)
        for name in ("seed", "run", "readback", "benchmark", "layout"):
            seconds = [t.get(name + "_s") for t in stamps]
            if all(_seconds(v) for v in seconds):
                out[name + "_ms"] = round(1000 * sum(seconds), 3)
    if out:
        out["items"] = len(results)
    return out


def sum_batch_timing(held: list[dict], dispatches: int) -> dict:
    """Only clocks every dispatch reported. Each dispatch already totaled its items."""
    groups = [p.get("batch_timing") for p in held]
    if not dispatches or len(groups) != dispatches or not all(isinstance(g, dict) for g in groups):
        return {}
    totals = {}
    for k in groups[0]:
        values = [g.get(k) for g in groups]
        if all(type(v) in (int, float) and 0 <= v < 1e15 for v in values):
            totals[k] = round(sum(values), 3)
    return {"batch_timing": totals} if totals else {}
