"""Which ops need a GPU, and the cpu-only refusal (KG_CPU_ONLY, rsi_core.serve_mode).

A cpu-only server runs nothing on a GPU and never contacts KernelBox. Every op is listed here
once, as GPU work, as GPU work only for some bodies, or as CPU work, so the HTTP dispatch and the
MCP binding refuse the same requests before a lane or a worker starts. A new op must be added to
one of the three sets (tests/test_cpu_only.py walks the op table and the MCP's named tools).
"""
from __future__ import annotations

import contextlib
import threading
from rsi_core import forksafe
from typing import Optional, Tuple

from rsi_core import serve_mode as _serve_mode

from .validate import ktime_check_asked

# GPU work for every body: a run, a time, a trace, a profile, a value capture, or a KernelBox call
GPU_OPS = frozenset({
    "sassrun", "trace", "project_trace", "project_run", "profile", "sass_trace", "sass_capture",
    "crossval", "ref_compare", "bench_pair", "sweep", "gpu_queue_cancel", "put_artifact",
    "compileiq_apply", "compileiq_cancel", "compileiq_capabilities", "compileiq_list",
    "compileiq_prepare", "compileiq_result", "compileiq_servers", "compileiq_start",
    "compileiq_status", "compileiq_validate",
})

# CompileIQ's ops, which call KernelBox. A public serve refuses them (page_surface.public_refusal),
# because their campaigns would sit in its one shared workspace under its one KernelBox credential.
COMPILEIQ_OPS = frozenset(op for op in GPU_OPS if op.startswith("compileiq_"))

# GPU work only for some bodies (see gpu_use)
BODY_OPS = frozenset({"ktime", "recompile", "recompile_upgrade", "inline_sass", "sass_textedit",
                      "climb"})

# CPU work: builds, views, edits, diffs, history and readers of what is already stored
CPU_OPS = frozenset({
    "rebuild",
    "agent_workspace", "artifact_delete", "bench_ledger", "bookmark", "checkout", "checkout_repair",
    "compare", "comparison_get", "compile_advisor", "correlate", "crossval_asm", "crossval_rw",
    "defines_list", "diff", "exp_tree", "guest_build", "h5_accuracy", "h5_case_compare", "h5_diff", "h5_list",
    "h5_meta", "h5_slice", "h5_stats", "import_binary", "import_ir", "import_launch",
    "inline_sass_optimize", "inline_sass_ref", "inline_sass_words", "isa_skim", "kbox_reschedule",
    "kernel_delete", "kernel_meta", "kernel_new",
    "kernel_text_search",
    "ktime_diff",
    "ktime_get", "ktime_marks", "ktime_query", "ktime_report", "latency_recompute",
    "launch_preview", "launch_spec", "library_source", "library_symbol", "load_export", "numscope_diff", "patch_history", "plan",
    "plan_convert", "plan_eval", "plan_generate", "plan_header", "plan_header_clone", "plan_trust",
    "power_get", "profile_diff", "profile_get", "profile_source", "project_build",
    "project_build_upgrade", "project_delete", "project_entries", "project_load", "project_meta",
    "project_save", "projects", "readback_preview", "ref_config", "ref_set", "reset",
    "retention",
    "run_result", "run_status", "runs", "sass_atlas", "sass_banks", "sass_check", "sass_deps", "sass_diagnose",
    "sass_diff", "sass_lint",
    "sass_pane", "sass_pipe", "sass_pipes", "sass_provenance", "sass_range", "sass_sb_queues",
    "sass_trace_get",
    "share_create",
    "source_preprocessed", "split_refine",
    "stage_ledger", "state",
    "store_export", "store_import", "sweep_get", "sweep_list", "sweep_plan_edit", "trace_diff", "trace_explain",
    "trace_get", "trace_list", "tutorial_offer", "undo_list", "workspace_free", "workspace_rules",
    "workspace_usage", "workspaces",
})

# The MCP's named tools that are not op-table ops: the ones that run an op, the one whose body
# may need KernelBox, and the CPU ones
MCP_NAMED_OPS = {"run": "sassrun", "propose_version": "recompile"}
MCP_NAMED_BODY = frozenset({"get_version"})
MCP_NAMED_CPU = frozenset({"list_kernels", "help", "status", "settings",
                           "cancel", "artifact_slice", "patches", "get_page", "page_settings"})

# Tools the MCP surface no longer offers, each with where an agent goes instead.
# tools/list leaves them out under every profile, and a
# call of one is refused as an unknown tool whose error says the replacement. The ops that are still
# in the op table stay reachable over HTTP, because the web page posts them.
RETIRED = {
    "recompile": "call propose_version, which builds the same way",
    "sassrun": "call run, which runs the same op",
    "ktime_check": "call ktime with check: true",
    "artifact_delete": "call kernel_delete",
    "projects": "call list_kernels, which lists every project, one with no target too",
    "list_projects": "call list_kernels (docs: true adds the doc texts and notes), "
                     "or project_load {id} for one project's whole document",
    "plan_header_clone": "use the web page's Launch pane clone button, its only caller",
    "compileiq_capabilities": "call compileiq_servers, whose row for each server says the same",
    "guest_build": "call propose_version: guest_build is the web page's compile-only preview for visitors",
}


def gpu_use(op: str, body) -> Optional[str]:
    """What in this request needs a GPU, in a few words, or None when it is CPU work."""
    op = MCP_NAMED_OPS.get(op, op)
    b = body if isinstance(body, dict) else {}
    if op in GPU_OPS:
        return op
    if op == "ktime":
        # ktime's own CPU modes: check (every blocker, no build, no GPU) and plan_only (dry_run)
        if ktime_check_asked(b) or b.get("plan_only") is True or b.get("dry_run") is True:
            return None
        return "ktime"
    if op in ("recompile", "recompile_upgrade"):
        # recompile reads only an object as a run request (recompile.py), so false or null is none
        return f"{op} with early_run" if isinstance(b.get("early_run"), dict) else None
    if op in ("inline_sass", "sass_textedit"):
        return f"{op} with run" if b.get("run") is not None else None
    if op == "climb":
        # init and try time on a GPU; load only builds, and the rest read the journal
        return f"climb {b['action']}" if b.get("action") in ("init", "try") else None
    if op == "get_version":
        inc = b.get("include")
        if isinstance(inc, (list, tuple)) and "cubin_ref" in inc:
            return "get_version with cubin_ref"
        return None
    return None


def cpu_only_refusal(op: str, body) -> Optional[Tuple[int, dict]]:
    """``(403, payload)`` when this server is cpu-only and the request needs a GPU, else None."""
    if not _serve_mode.cpu_only():
        return None
    what = gpu_use(op, body)
    if what is None:
        return None
    payload = _serve_mode.refusal(what, code=_serve_mode.CPU_ONLY_CODE)
    payload["stage"] = "cpu_only"
    return 403, payload


# The GPU requests this serve process is answering now, by the person each counts for
# (principal.person_of, None for nobody). dispatch.py holds a request here from its start to its
# answer, a pending run's own thread included, so a stop of the warm GPU (serve/gpu_warm_stop.py)
# knows whether it would cut someone else's run. A person's own serve counts in its own process.
_IN_FLIGHT: dict = {}
_IN_FLIGHT_LOCK = forksafe.fresh(threading.Lock())


@contextlib.contextmanager
def in_flight(actor):
    """Count a GPU request of ``actor``'s person while the block runs."""
    from .principal import person_of
    person = person_of(actor)
    with _IN_FLIGHT_LOCK:
        _IN_FLIGHT[person] = _IN_FLIGHT.get(person, 0) + 1
    try:
        yield
    finally:
        with _IN_FLIGHT_LOCK:
            left = _IN_FLIGHT[person] - 1
            if left:
                _IN_FLIGHT[person] = left
            else:
                del _IN_FLIGHT[person]


def others_in_flight(actor) -> int:
    """How many GPU requests of anyone but ``actor``'s person are in flight; a caller who is nobody
    counts every request, since none is known to be theirs."""
    from .principal import person_of
    person = person_of(actor)
    with _IN_FLIGHT_LOCK:
        return sum(n for p, n in _IN_FLIGHT.items() if person is None or p != person)
