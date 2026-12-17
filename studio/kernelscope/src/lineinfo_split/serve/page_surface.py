"""What a public serve's page may ask: its own ops, its own keys, and no path outside its files.

A public normal serve (``KSCOPE_PUBLIC=1``, server.py:public_switch) answers only its page, because
/mcp is off there. So it takes from an ``/api/<op>`` POST only what the page itself sends, and
``public_refusal`` sorts each one before any lane, worker or cache lookup (handler.py:do_POST):

- an op outside ``PAGE_OPS`` gets 403 ``not_a_page_op``;
- a key outside ``PAGE_KEYS[op]`` and ``GLOBAL_KEYS`` gets 400 ``not_a_page_key``, and so does a path
  key the page never sends (``UNSENT_PATH_KEYS``, ``UNSENT_PATH_KEYS_BY_OP``) on every op; the reply
  names the key but never its value;
- a path key the page does send keeps its key but has its value confined (``CONFINED``): a single name,
  a relative path or map of them inside the serve's own files, or an H5 path the serve returned.
  A value outside its rule gets 400 ``not_a_page_path``, again by key and never by value;
- inside a value, the same holds at every depth (``PAGE_NESTED``): an object the page sends has its own
  key set, a list of objects the same set for each item, and an object keyed by data (a file path, a
  parameter name) a rule for its keys and values. An object where the page sends none, or a key outside
  its set, gets 400 ``not_a_page_key`` with the key's dotted path (``a.dims``), never its value.

The page's ``GET /api/ktime_marks`` hands its query to the same op, so ``get_refusal`` applies the same
key rule to it (``GET_OPS``). A personal serve confines its clients' host paths by the same rules
(``personal_paths_refusal``, dispatch.py), without limiting their other keys.

Where the lists come from: ``PAGE_OPS``, ``PAGE_KEYS``, ``GLOBAL_KEYS`` and ``PATH_KEYS`` are the audits
of the page's code (``webui/index.html`` and the scripts it loads): every
literal ``"api/<op>"``, every helper that builds ``"api/" + op`` (app_state.js ``wfhPost``, catalog.js
``post``, compileiq.js, launchpane.js ``postJson``, project.js ``api``, refcompare.js ``leg``,
outputpane.js ``post``, pairloop.js ``FETCH`` and the rest), and every body those helpers build
(sassedit.js ``runRequestBody``, ``ktimeBody`` and ``sassTraceBody``, launchrules.js ``paramsFor``,
project.js ``mergeBag``, benchpair.js ``pairRequest``, livebuild.js's build body and the rest). When a
page change starts sending an op or a key, add it here in the same change, or the page gets
``not_a_page_op`` or ``not_a_page_key`` for it; when the page stops sending one, take it out. A new key
whose value names a file also goes in ``PATH_KEYS`` and in one of ``UNSENT_PATH_KEYS_BY_OP``,
``CONFINED`` or ``NESTED_PATH_KEYS``, and a key whose value is an object or a list of objects needs a
``PAGE_NESTED`` spec, or the page gets ``not_a_page_key`` for the first key inside it.
``tests/test_page_surface.py`` checks all of
this against the op table.
"""
from __future__ import annotations

import posixpath
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple
from urllib.parse import parse_qs, unquote

from rsi_core.optimize_features import FEATURES as _OPT_FEATURES

# the op-table ops the page POSTs (the module docstring says how to keep this current)
PAGE_OPS = frozenset({
    "rebuild",
    "agent_workspace", "artifact_delete", "bench_ledger", "bench_pair", "bookmark",
    "checkout", "checkout_repair", "compare", "compile_advisor", "compileiq_apply",
    "compileiq_cancel", "compileiq_list", "compileiq_prepare", "compileiq_result",
    "compileiq_servers", "compileiq_start", "compileiq_status", "compileiq_validate",
    "crossval", "crossval_asm", "crossval_rw", "exp_tree", "gpu_queue_cancel", "guest_build", "h5_accuracy",
    "h5_diff",
    "h5_list", "h5_meta", "h5_slice", "h5_stats", "import_binary", "import_launch", "inline_sass",
    "inline_sass_optimize", "inline_sass_ref", "inline_sass_words", "isa_skim", "kbox_reschedule",
    "kernel_delete", "kernel_meta", "kernel_new", "kernel_text_search", "ktime", "ktime_diff", "ktime_get",
    "ktime_marks", "latency_recompute", "launch_spec", "library_source", "library_symbol", "numscope_diff",
    "patch_history",
    "plan", "plan_convert", "plan_eval", "plan_generate", "plan_header", "plan_header_clone",
    "power_get", "profile", "profile_diff", "profile_get", "profile_source", "project_build",
    "project_build_upgrade", "project_delete", "project_entries", "project_load",
    "project_meta", "project_run", "project_save", "project_trace", "projects",
    "readback_preview", "recompile",
    "recompile_upgrade", "ref_compare", "ref_config", "ref_set", "reset", "retention",
    "run_result", "run_status", "runs", "sass_atlas", "sass_banks", "sass_check", "sass_diagnose", "sass_diff", "sass_lint", "sass_pane", "sass_pipe",
    "sass_pipes", "sass_textedit", "sass_trace", "sass_trace_get",
    "sassrun", "share_create", "source_preprocessed", "split_refine", "store_export", "store_import", "sweep",
    "sweep_get", "sweep_list", "sweep_plan_edit", "trace",
    "trace_diff",
    "trace_get", "trace_list", "undo_list", "workspace_free", "workspace_usage",
})

# transport keys the page sends with every op: a request id and a cancel id (the other two transport
# keys, boundary and lock_wait, go only with the ops whose PAGE_KEYS name them)
GLOBAL_KEYS = frozenset({"cancel_id", "req_id"})

# the top-level keys the page sends to each op
PAGE_KEYS = {
    "rebuild": frozenset({"items", "original", "verify"}),
    "workspace_usage": frozenset(),
    "kernel_text_search": frozenset({"kernels", "q"}),
    "workspace_free": frozenset({"dry_run", "lines", "older_than_days"}),
    "agent_workspace": frozenset({"files", "function", "gpu_type", "id", "main", "name"}),
    "artifact_delete": frozenset({"dry_run", "expect_fingerprint", "name"}),
    "kernel_delete": frozenset({"dry_run", "expect_fingerprint", "name"}),
    "bench_ledger": frozenset({"function", "limit", "name", "pair", "vs"}),
    "bench_pair": frozenset({"a", "b", "bench", "gpu_type", "name", "outputs", "phased_timing"}),
    "bookmark": frozenset({"label", "name", "remove", "rename", "state"}),
    "checkout": frozenset({"expect", "name", "version_id", "via"}),
    "checkout_repair": frozenset({"id", "name"}),
    "compare": frozenset({"a", "b", "format", "limit"}),
    "compile_advisor": frozenset({"name"}),
    "compileiq_apply": frozenset({"boundary", "campaign_id", "function", "name"}),
    "compileiq_cancel": frozenset({"boundary", "campaign_id"}),
    "compileiq_list": frozenset({"boundary"}),
    "compileiq_prepare": frozenset({"bandwidth", "boundary", "budget", "function", "name",
        "search_space", "version_id"}),
    "compileiq_result": frozenset({"boundary", "campaign_id", "include_request"}),
    "compileiq_servers": frozenset({"fresh"}),
    "compileiq_start": frozenset({"bandwidth", "boundary", "budget", "function", "name",
        "search_space", "version_id"}),
    "compileiq_status": frozenset({"after", "boundary", "campaign_id"}),
    "compileiq_validate": frozenset({"boundary", "budget", "campaign_id"}),
    "crossval": frozenset({"arch", "include_wave", "kernel", "name"}),
    "crossval_asm": frozenset({"name"}),
    "crossval_rw": frozenset({"name"}),
    "exp_tree": frozenset({"limit", "name", "select"}),
    "gpu_queue_cancel": frozenset({"boundary", "id"}),
    "guest_build": frozenset({"arch", "compiler", "cuda", "label", "share", "source", "split", "unroll"}),
    "h5_accuracy": frozenset({"dataset_a", "dataset_b", "path_a", "path_b"}),
    "h5_diff": frozenset({"atol", "dataset_a", "dataset_b", "path_a", "path_b", "reference", "rtol", "worst_k"}),
    "h5_list": frozenset({"root"}),
    "h5_meta": frozenset({"fetch", "path"}),
    "h5_slice": frozenset({"col_count", "count", "dataset", "exact", "offset", "path", "shape", "stride"}),
    "h5_stats": frozenset({"bins", "dataset", "path"}),
    # a capture bundle the page uploads whole (one inline bundle; no chunked upload, no server path)
    "import_binary": frozenset({"bundle_b64", "subject"}),
    # a captured launch the page uploads for a kernel it imported, with its content files
    "import_launch": frozenset({"files", "launch", "subject"}),
    "inline_sass": frozenset({"expect", "force", "function", "name", "on_pressure", "pred_live_out", "run",
        "sb_scope", "verify"}),
    "inline_sass_ref": frozenset({"inspect", "name"}),
    "inline_sass_optimize": frozenset({"features", "force", "line", "name", "source"}),
    "inline_sass_words": frozenset({"action", "line", "mode", "name", "single_instance_only", "source"}),
    "kbox_reschedule": frozenset({"features", "force", "function", "regcount", "effort", "categories",
                                   "name", "region", "sched"}),
    "kernel_meta": frozenset({"archived", "name"}),
    "kernel_new": frozenset({"arch", "copy_from", "files", "gpu_type", "main", "name",
        "source", "template", "verify"}),
    "ktime": frozenset({"args", "block", "capture_mode", "dims", "exit_yield", "expect_version",
        "function", "gpu_type", "grid", "homes", "input", "latency", "loops", "max_registers",
        "max_shards", "name", "patch_id", "persistent", "plan", "plan_only", "points", "quick",
        "readback_bytes", "register_mode", "ring_bytes", "schedule", "settle_ns", "shmem", "store_cache",
        "store_width", "stored_launch", "time", "timebase", "timeout", "total_timeout", "version_id",
        "wait_s", "wait_shape", "warp_format", "warps"}),
    "ktime_diff": frozenset({"ref_run_id", "run_id"}),
    "ktime_get": frozenset({"function", "list_only", "name", "patch_id", "run_id", "summary_only",
        "warp_format", "warps_page"}),
    "ktime_marks": frozenset({"cubin_sha256", "function", "mark", "name", "op", "patch_id", "prewarm",
        "sass_sha256"}),
    # sections: [] from sassedit.js latRecomputeAction, which needs only the patched listing
    "latency_recompute": frozenset({"capture_file", "function", "name", "patch_id", "sections"}),
    "launch_spec": frozenset({"build", "name", "source_hints"}),
    "numscope_diff": frozenset({"diff_h5"}),
    "patch_history": frozenset({"expect", "name", "op", "patch_id", "via"}),
    "plan": frozenset({"allow_broken", "comments", "format", "function", "name", "plan_name",
        "project", "source", "target", "update"}),
    "plan_convert": frozenset({"function", "name", "project", "target", "to", "write"}),
    "plan_eval": frozenset({"function", "name", "project", "target"}),
    "plan_generate": frozenset({"comments", "format", "function", "name", "project", "target", "write"}),
    "plan_header": frozenset({"function", "header", "name", "project", "scope", "source", "target"}),
    "plan_header_clone": frozenset({"function", "header", "name", "project", "target"}),
    "power_get": frozenset({"name", "part", "round", "run_id", "side"}),
    # metrics: the NCU card's "Count instructions" (ncusource.js offersHtml, sassedit_ktime.js runProfile)
    "profile": frozenset({"args", "block", "clock_control", "download_files", "expect_version",
        "function", "gpu_type", "grid", "input", "measure_clock", "metrics", "name", "patch_id", "phase_a",
        "plan", "profile", "report", "shmem", "stored_launch", "version_id", "wait_s"}),
    "profile_diff": frozenset({"name", "ref_run_id", "run_id", "vs"}),
    "profile_get": frozenset({"function", "name", "patch_id", "run_id"}),
    "profile_source": frozenset({"function", "name", "run_id", "sass_sha256"}),
    "project_build": frozenset({"arch", "base_sha256", "fast_function", "fast_sections", "files",
        "gpu_type", "id", "inline_artifact", "inline_slice", "need_ptx", "phased",
        "run_follows", "target", "verify", "verify_kernels", "_fallback_of"}),
    "project_build_upgrade": frozenset({"id", "inline_artifact", "inline_slice", "panes_if_changed",
        "target", "upgrade_token"}),
    "project_delete": frozenset({"dry_run", "expect_doc_sha256", "id"}),
    "project_entries": frozenset({"id"}),
    "project_load": frozenset({"id"}),
    "project_meta": frozenset({"archived", "category", "id"}),
    "project_run": frozenset({"args", "bench", "block", "dry_run", "function", "gpu_type", "grid",
        "id", "input", "phased_timing", "readback_elements", "readback_storage", "shmem", "target", "verify"}),
    "project_save": frozenset({"expect_updated_ns", "id", "project"}),
    "project_trace": frozenset({"args", "block", "function", "gpu_type", "grid", "id", "input",
        "shmem", "target", "verify", "warp", "warps"}),
    "projects": frozenset({"loading_ok"}),
    "recompile": frozenset({"arch", "columns", "early_run", "expect_version", "fast_function", "fast_sections",
        "files", "gpu_type", "inline_artifact", "inline_slice", "main", "name", "need_ptx", "phased",
        "preempt", "run_follows", "source", "split", "verify", "_fallback_of"}),
    "recompile_upgrade": frozenset({"inline_artifact", "inline_slice", "name", "panes_if_changed",
        "upgrade_token"}),
    "ref_compare": frozenset({"args", "bench", "block", "expected", "function", "gpu_type", "grid",
        "input", "input_checks", "name", "numscope", "phased_timing", "readback_elements", "ref",
        "remember", "sass", "shmem", "stored_launch", "values"}),
    "ref_config": frozenset({"acceptance", "clear", "name"}),
    "ref_set": frozenset({"clear", "function", "name", "version", "_stated"}),
    "reset": frozenset({"expect", "file", "name", "to"}),
    "retention": frozenset({"at_most", "dry_run", "limit", "log"}),
    "run_result": frozenset({"id", "wait_s"}),   # sassedit.js collectPress: held until the run ends
    "run_status": frozenset({"name"}),         # sassedit.js resumePresses: a kernel's unread presses
    "runs": frozenset({"format", "function", "history", "kind", "kinds", "limit", "name", "offset",
        "rows_limit", "run_id", "version_id"}),
    "sass_diff": frozenset({"a", "b"}),
    "sass_lint": frozenset({"base_sha256", "function", "lines", "lock_wait", "name"}),
    # warps: the SM Latency Timeline's 4w and 8w (latency.js, sasspipe_api.js)
    "sass_pipe": frozenset({"arch", "bank_stall_hides", "blocks", "edges", "format", "function",
        "generation", "head", "ic", "mem_cycles", "name", "patch_id", "regs", "rw", "sass", "section", "warps"}),
    "sass_pane": frozenset({"arch", "flow", "focus", "function", "generation", "insns", "name",
        "patch_id"}),
    "sass_pipes": frozenset({"arch", "name", "ops"}),
    "sass_atlas": frozenset({"chapter", "recipe", "arch", "format"}),
    "sass_banks": frozenset({"format", "function", "name", "patch_id", "rows", "suggest"}),
    "sass_check": frozenset({"arch", "context", "format", "lines", "reg_cap", "text"}),
    "sass_diagnose": frozenset({"block_dim", "format", "function", "max_hotspots", "name", "patch_id", "rows", "shmem_bytes"}),
    "isa_skim": frozenset({"kind", "op", "family", "search", "diff", "line", "producer",
        "consumer", "recipe", "intent", "arch", "arch_b", "all_arches", "format"}),
    # the SASS editor's apply anyway (sched_force) and its other-presets check (sched_presets with the applied
    # patch's cubin_sha256): sasseditor.js apply, sasseditchecks.js askPresets
    "sass_textedit": frozenset({"base", "base_sha256", "check_only", "ctrl", "cubin_sha256", "dump_only", "edits", "function",
        "force_words", "import_format", "name", "run", "sched_force", "sched_presets", "text", "vsass"}),
    # address_map and address_log: the Memory addresses setting (launchrules.js); export: Export map CSV
    # (sassedit_sasstrace.js fetchSassTracePage)
    "sass_trace": frozenset({"address_log", "address_map", "args", "block", "capture_mode", "dims",
        "expect_version", "fence",
        "function", "gpu_type", "grid", "input", "keep", "lanes", "name", "patch_id", "plan", "plan_only",
        "profile", "range", "ranges", "reads", "sass_blocks",
        "readback_bytes", "ring_bytes", "shmem", "stored_launch", "timeout", "total_timeout",
        "version_id", "warps"}),
    "sass_trace_get": frozenset({"as", "collapse_uniform", "dest", "document", "export", "format", "function",
        "lanes", "limit", "list_only", "name", "offset", "opcode", "patch_id", "rows", "run_id", "warp"}),
    "sassrun": frozenset({"args", "bench", "block", "capture", "compare", "early_run_token",
        "expected", "input_checks",
        "expect_version", "function", "gpu_type", "grid", "input", "name", "patch_id", "phase_a",
        "phased_timing", "plan", "readback", "readback_elements", "readback_storage", "ref",
        "remember", "same_as", "sanitize", "shmem", "stored_launch", "version_id", "wait_s"}),
    # the save line's answer for the run body sassedit.js:runRequestBody builds
    # (outputpane_insass.js:previewBody keeps these keys of it), and own_gpu (true) under Your Modal
    # GPU (outputpane_insass.js previewAsk), which only sizes the answer to Modal's budget
    "readback_preview": frozenset({"args", "block", "capture", "compare", "expected", "function", "gpu_type",
        "grid", "input", "name", "own_gpu", "patch_id", "plan", "readback", "readback_elements",
        "readback_storage", "ref", "shmem", "stored_launch", "version_id"}),
    "share_create": frozenset({"name", "label"}),
    "source_preprocessed": frozenset({"name"}),
    # webui: the header a line info stack's frame opens
    "library_source": frozenset({"name", "path"}),
    # webui/srcide.js: Go to Definition's library headers that declare a name
    "library_symbol": frozenset({"name", "symbol", "class"}),
    # webui/splitrefine.js: whether a finer split of the kernel on screen is ready
    "split_refine": frozenset({"name"}),
    # the workspace as a .kscopepack for the browser to save, and one brought back
    "store_export": frozenset(),
    "store_import": frozenset({"pack_b64"}),
    # the Sweep tab (sweeppane.js): its points, timed as the Time verb times (bench: true, the plan's
    # bench block else the serve's default) on the GPU a run picks (Boundary.resolveRunGpu), the patch on
    # screen and a build to compare it with (the active patch against the original, as benchpair.js
    # sends a side's patch_id), and the rows it pages
    "sweep": frozenset({"bench", "compare", "function", "functions", "gpu_type", "limit", "name", "patch_id",
        "points", "ref", "reference"}),
    # the rows it pages, and the same rows judged against another reference row (no GPU run)
    "sweep_get": frozenset({"limit", "name", "offset", "reference", "sweep_id"}),
    # the Sweep tab's list of the kernel's stored sweeps, a page at a time
    "sweep_list": frozenset({"before", "function", "limit", "name"}),
    # the Sweep tab's axis editor (sweepedit.js): a preview of the sweep it asks for, and a save of that
    # preview's text by its sha256 and version; the main plan only, and no inline artifact (the page reloads
    # the kernel)
    "sweep_plan_edit": frozenset({"base_sha256", "function", "name", "save", "sweep", "version_id"}),
    "trace": frozenset({"args", "block", "blocks", "gpu_type", "grid", "input", "iters", "kernel",
        "lines", "name", "ops", "plan_only", "reference", "scope", "smem", "stored_launch", "version_id",
        "warp", "warps"}),
    "trace_diff": frozenset({"a", "b", "store"}),
    "trace_get": frozenset({"format", "function", "id", "iter", "lanes", "limit", "lines", "name",
        "offset", "parts", "side", "warp"}),
    "trace_list": frozenset({"format", "function", "kind", "limit", "name"}),
    "undo_list": frozenset({"name"}),
}

# The keys of the page's ops whose value is a path or a file name on the server, per op. Each one is
# refused outright (UNSENT_PATH_KEYS_BY_OP), confined by value (CONFINED), or a nested document the
# gate does not parse (NESTED_PATH_KEYS).
PATH_KEYS = {
    "agent_workspace": frozenset({"files", "main"}),
    "compare": frozenset({"a", "b"}),
    "h5_accuracy": frozenset({"path_a", "path_b", "path_x"}),
    "h5_diff": frozenset({"path_a", "path_b"}),
    "h5_list": frozenset({"root"}),
    "h5_meta": frozenset({"path"}),
    "h5_slice": frozenset({"path"}),
    "h5_stats": frozenset({"path"}),
    "import_binary": frozenset({"path"}),
    "import_launch": frozenset({"files"}),
    "kernel_new": frozenset({"copy_from", "files", "main"}),
    "launch_spec": frozenset({"build"}),
    "numscope_diff": frozenset({"candidate", "diff_h5", "reference"}),
    "plan": frozenset({"copy_from", "plan_name"}),
    "plan_convert": frozenset({"plan_name"}),
    "plan_eval": frozenset({"plan_name"}),
    "plan_generate": frozenset({"plan_name"}),
    "plan_header": frozenset({"header"}),
    "plan_header_clone": frozenset({"header"}),
    "project_build": frozenset({"base_sha256", "files"}),
    "project_save": frozenset({"project"}),
    "recompile": frozenset({"files", "include_dirs", "lineinfo_files", "main", "project_root", "split"}),
    "reset": frozenset({"file"}),
    "sass_pipe": frozenset({"tsv_path"}),
}

# Path keys the page never sends, refused on every op whatever PAGE_KEYS says: an H5 file
# (h5_accuracy's path_x), numscope's candidate bundle, the -I directories, line-info files and include
# root of a recompile, and h5_case_compare's suite directory.
UNSENT_PATH_KEYS = frozenset({"path_x", "candidate", "include_dirs", "lineinfo_files",
                              "project_root", "suite_dir"})
# The audit's path keys that the page never sends, per op. The ones that are paths on every op are in
# UNSENT_PATH_KEYS too; the rest are names that other ops use for something the page does send
# (trace's reference is a flag, kernel_new's copy_from and plan's plan_name are sent).
UNSENT_PATH_KEYS_BY_OP = {
    "h5_accuracy": frozenset({"path_x"}),
    # a bundle under the serve's import roots or inbox: the page uploads the bundle's bytes instead
    "import_binary": frozenset({"path"}),
    "numscope_diff": frozenset({"candidate", "reference"}),
    "plan": frozenset({"copy_from"}),
    "plan_convert": frozenset({"plan_name"}),
    "plan_eval": frozenset({"plan_name"}),
    "plan_generate": frozenset({"plan_name"}),
    "recompile": frozenset({"include_dirs", "lineinfo_files", "project_root"}),
    # a TSV file the serve writes where the client names: a spilled table still lands in its products folder
    "sass_pipe": frozenset({"tsv_path"}),
}

# How a path value the page does send is confined:
#   NAME     a single name: no "/", no "\\", no "..", no NUL and no leading "~"
#   REL      a relative path inside the serve's own files: no leading "/", no "\\", no NUL, and no
#            part that is empty, "." or ".."
#   REL_MAP  an object whose every key is a REL (a file tree, or its files' digests)
#   H5       a path the serve itself returned (an h5_list entry, a run's h5_path, h5_meta's path),
#            which may be absolute: no NUL, no "\\", no ".." part and no leading "~". The op confines it
#            to its allowed roots (h5_ops.py:_confined, numscope_ops.py:_checked_path, both through
#            launch/roots.py).
NAME, REL, REL_MAP, H5, FLAGS, DIR = ("name", "relpath", "relpath map", "h5 path", "nvcc flags",
                                      "tree dir")
_RULE_WORDS = {NAME: "a single name", REL: "a relative path", REL_MAP: "a map of relative paths",
               H5: "an H5 path the server gave", FLAGS: "a list of nvcc flags that names no path",
               DIR: "a directory of the project tree (\".\" or a relative path)"}
CONFINED = {
    "agent_workspace": {"files": REL_MAP, "main": REL},
    "compare": {"a": NAME, "b": NAME},
    "h5_accuracy": {"path_a": H5, "path_b": H5},
    "h5_diff": {"path_a": H5, "path_b": H5},
    "h5_list": {"root": H5},
    "h5_meta": {"path": H5},
    "h5_slice": {"path": H5},
    "h5_stats": {"path": H5},
    "kernel_new": {"copy_from": REL, "files": REL_MAP, "main": REL},
    "numscope_diff": {"diff_h5": H5},
    "plan": {"plan_name": NAME},
    "plan_header": {"header": NAME},
    "plan_header_clone": {"header": NAME},
    "project_build": {"base_sha256": REL_MAP, "files": REL_MAP},
    "recompile": {"files": REL_MAP, "main": REL},
    # a project file's path as the project lists it, which may name a subdirectory (src/a.cu), so a
    # relative path rather than a single name
    "reset": {"file": REL},
}
# Path keys whose value is a nested document, confined inside by its PAGE_NESTED spec: the project
# document (its files, targets, main and include_dirs), the launch spec's build (extra_flags can hold
# -I) and a recompile's split.
NESTED_PATH_KEYS = {
    # a launch's content files, by their names inside the launch (launch/<n>.bin)
    "import_launch": frozenset({"files"}),
    "launch_spec": frozenset({"build"}),
    "project_save": frozenset({"project"}),
    "recompile": frozenset({"split"}),
}


# ---- nested values ----
#
# A spec says what may sit inside one value the page sends:
#   Obj(keys, children)   an object with only these keys; a key in children holds that spec
#   Map(value, key_rule)  an object whose keys are data (a file path, a parameter or buffer name):
#                         each key fits key_rule (when one is given) and each value fits value
#   Each(item)            a list whose items each fit item
#   Either(obj, list)     an object that fits the first, or a list that fits the second
#   NAME, REL, H5, DIR    a string confined by that rule (see CONFINED; DIR is "." or a REL)
#   FLAGS                 nvcc flags, a list of strings (or one string) where no token names a path
#   None                  scalars, or lists of scalars, and nothing else
# A scalar fits an Obj, Map or Each too, because many keys take either (bench: true, plan: "x").
# FLAGS also refuses what the serve's own nvcc policy refuses first under "safe", the only policy a
# public serve starts with (server.py refuses "arbitrary"): nvcc_policy.py's allow-list
# admits no -I, -isystem, -include, -L or -o in any spelling, and even "arbitrary" keeps -o.

@dataclass(frozen=True)
class Obj:
    keys: frozenset
    children: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Map:
    value: Any = None
    key_rule: Optional[str] = None


@dataclass(frozen=True)
class Each:
    item: Any = None


@dataclass(frozen=True)
class Either:
    """A value that is an object (``when_object``) or a list (``when_list``), as points.marks is."""
    when_object: Any = None
    when_list: Any = None


def obj(*keys: str, **children) -> Obj:
    """An Obj of ``keys`` plus ``children``, whose specs are given by keyword."""
    return Obj(frozenset(keys) | frozenset(children), dict(children))


# Shared shapes, with where the page builds each one (webui/ unless named otherwise)
_EXPECT = obj("version", "patch_version", "patch", "state")   # app_state.js checkoutState; a reply's working
_INLINE_SLICE = obj("function", "sections")         # app_load.js:516-530, livebuild.js:785-787
_FILE_MAP = Map(None, REL)                          # {relative path: text or sha256}
# a timing: the plan reply's resolved bench copied (launchrules.js:801-806), then edited at :812-838;
# its keys are plan_eval.BENCH_KEYS, phased's are kerneltools.phased.KEY_NAMES (a Power press keeps it)
_PHASES = obj("pre_ms", "idle_ms", "measure_ms", "interval_ms", "post_ms")
_BENCH = obj("benchtime", "warmup", "wall_time", "launches", "launch_window_us", "l2_start", "l2_mode",
             "l2_flush", "l2_dirty", "l2_read_only", "power", "launch_times", "verify_last_launch",
             "readback_last_launch", "span", phased=_PHASES,
             pre=obj("function", "grid", "block", "smem"))    # plan_eval.bench_wire's table
_BENCH0 = Obj(_BENCH.keys - {"phased"},             # a timing no Power press reaches
              {k: v for k, v in _BENCH.children.items() if k != "phased"})
# the plan's bench table as benchform.js:updateFor writes it: a timing's keys plus the "Time plain runs"
# switch (plan_eval.PLAN_BENCH_KEYS), which no run request takes
_PLAN_BENCH = Obj(_BENCH.keys | {"timed"}, dict(_BENCH.children))
_READBACK = obj("inputs", "outputs")                # launchrules.js:842
# a run sub-body: sassedit.js pendingRunParams (inline_sass, sass_textedit) or runRequestBody (early_run)
# over paramsOf("run"). Both would copy a grid, block or smem from the launch bag, and launchrules.js
# paramsFor puts none there, so the page sends none and a public serve takes none. expected: false is
# the launch pane's unchecked [expected] (launchrules.js paramsFor, sassedit_press.js runRequestBody);
# same_as: "auto" holds a single run to the last one (sassedit_press.js runRequestBody, pendingRunParams)
_RUN = obj("readback_storage", "gpu_type", "expected", "same_as", readback_elements=_READBACK, bench=_BENCH0,
           phased_timing=_PHASES, input_checks=obj("seeds", "nonfinite", "seed", only=obj("seed", "nonfinite")))
# a bench_pair side: benchpair.js pairRequest (b names a saved state too when a go times against one:
# timeAgainstState from pairloop.js pairTime), or the ledger's same-board pair
# (serve/ledger_ops.py:_pair_side_of) as timeBoth forwards it at :907-916; plan is a named plan
_SIDE = obj("function", "patch_id", "version_id", "shape", "grid", "block", "shmem", plan=NAME)
_TOLERANCE = ("exact_pct", "max_abs", "max_rel", "max_ulp", "post_quant")   # acceptance.py:_TOL_KEYS
_COMPILEIQ_BUDGET = obj("holdout_rounds", "min_speedup", "seconds", "trials")            # compileiq.js:540
_COMPILEIQ_SPACE = obj("init_with_true_random_threshold", "mutate_rate", "pool_size", "tag")  # :543-549
_COMPILEIQ_BANDWIDTH = obj("basis", "bytes_per_launch", "peak_gbps")                     # :550-552
# A project@2 document as project_load returned it (project_ops.py:399-411), edited by project.js
# (dims :853-879, a target's main :883), projectdialog.js (files and targets :150-423), livemerge.js
# :254-266 and liveedit.js :646, or project.js:1428-1431's new one. Its key sets are the serve's own
# (project2_store.py:validate_project2); args and input, which the serve keeps unread until a run, take
# the launch package's (launch/args.py, launch/inputs.py), with an H5 fill's path confined.
_LAUNCH_ARG = obj("count", "read_back", "elem", "value", "gpu_id", "num_gpu",
                  pack=obj("group", "offset", "bytes"))
_FILL = obj("pattern", "dataset", "exact", "buffer", "count", "seed", "salt", "value", "sha256", "digest",
            "elem", "fast", "wrap", "block", "cols", "frac", "group", "hi", "lo", "pair", "signed",
            "std", "mean", path=H5)
_INPUT = obj("seed", "salt", "pattern", "value", "fast", "wrap", per_buffer=Map(_FILL))
_DOC_LAUNCH = obj("grid", "block", "shmem")
_DOC_RUN = dict(launch=_DOC_LAUNCH, args=Map(_LAUNCH_ARG), input=_INPUT)
_PROJECT = obj(
    "schema", "id", "name", "nvcc_flags", "gpu_type", "notes", "category", "archived", "created_ns",
    "updated_ns",
    files=Map(obj("content"), REL),
    # group: the heading a lesson's target is listed under (project2_store.py), kept by a save of that project
    targets=Each(obj("id", "defines", "group", main=REL, include_dirs=Each(DIR),
                     split=obj("mode", "builtin_reads", files=Each(REL)))),
    dims=Map(None),
    defaults=obj(**_DOC_RUN),
    entries=Map(obj(dims=Map(None), **_DOC_RUN)),
    # workspace_ops.py:77, and the files a pair's go add made (pairloop.js addFiles)
    extra=obj(agent_workspace=obj("schema", "target", "function"), agent_files=Each(REL)))

# A captured launch record (lineinfo-split/import-launch@1) as the capture writes it and the page
# uploads it, with the key sets of its one validator (capture/kscope_capture/launch_schema.py
# _TOP_REQUIRED and the sets below it, which check every value again); a buffer's content names a file
# of the launch's own (launch/<n>.bin), never a server path.
_LAUNCH_ATTRS = ("cooperative", "programmatic_stream_serialization", "launch_completion_event",
                 "programmatic_event", "device_updatable_kernel_node", "cluster_dim",
                 "preferred_cluster_dim", "cluster_scheduling_policy", "priority", "mem_sync_domain",
                 "preferred_smem_carveout", "mem_sync_domain_map", "nvlink_util_centric_scheduling",
                 "portable_cluster_size_mode")
_LAUNCH = obj(
    "schema", "subject", "cubin_sha256", "symbol", "grid", "block", "smem_dynamic", "param_bytes",
    captured=obj("at", "via", "api", "sm", "host", "gpu", "driver", "call"),
    params=Each(obj("offset", "bytes")),
    buffers=Each(obj("name", "bytes", "align", "source", "role", "arg", "dtype", "shape", "not_recorded",
                     content=obj("sha256", path=REL))),
    patches=Each(obj("at", "buffer", "offset", "kind", "align")),
    unresolved=Each(obj("at", "value", "why")),
    pointer_tables=Each(obj("buffer", "hits", "first")),
    scalars=Each(obj("at", "bytes", "type", "value")),
    attrs=obj(*_LAUNCH_ATTRS, access_policy_window=obj("base", "num_bytes", "hit_ratio", "hit_prop",
                                                        "miss_prop")))

# What may sit inside each value the page sends that holds an object; a key that has none here takes
# scalars and lists of scalars only. The page never builds args, input or dims for a launch
# (launchrules.js:798-904 puts none in the launch bag), nor plan as an object, so those have no spec.
PAGE_NESTED = {
    ("rebuild", "items"): Each(Obj(frozenset({"name", "version_id"}), {"name": NAME})),
    ("agent_workspace", "files"): _FILE_MAP,                    # pairfolder.js createWorkspace
    ("kernel_new", "files"): _FILE_MAP,                         # catalog.js:955
    ("recompile", "files"): _FILE_MAP,                          # livebuild.js:758-761
    ("project_build", "files"): _FILE_MAP,                      # livebuild.js:752-755
    ("project_build", "base_sha256"): _FILE_MAP,                # livebuild.js:757
    ("checkout", "expect"): _EXPECT,
    ("inline_sass", "expect"): _EXPECT,
    ("patch_history", "expect"): _EXPECT,
    ("reset", "expect"): _EXPECT,
    ("ktime_get", "warps_page"): obj("offset", "limit"),        # a go file's args (pairloop.js:1099)
    # sassmarks.js:307-327 and its callers :674-919
    ("ktime_marks", "mark"): obj("at", "first", "id", "kind", "last", "name"),
    ("sass_textedit", "ctrl"): obj("mode", "spans"),            # sasseditchecks.js:285, sassdraft.js:46
    ("sass_textedit", "vsass"): obj("dry_run"),                 # sasseditchecks.js:86
    # the optimizer's switches (sassedit.js optAsked), whose names come from their one table
    ("kbox_reschedule", "features"): obj(*(f.name for f in _OPT_FEATURES)),
    ("inline_sass_optimize", "features"): obj(*(f.name for f in _OPT_FEATURES)),
    ("compileiq_prepare", "budget"): _COMPILEIQ_BUDGET,
    ("compileiq_start", "budget"): _COMPILEIQ_BUDGET,
    ("compileiq_prepare", "search_space"): _COMPILEIQ_SPACE,
    ("compileiq_start", "search_space"): _COMPILEIQ_SPACE,
    ("compileiq_prepare", "bandwidth"): _COMPILEIQ_BANDWIDTH,
    ("compileiq_start", "bandwidth"): _COMPILEIQ_BANDWIDTH,
    ("compileiq_validate", "budget"): obj("holdout_rounds", "min_speedup", "seconds"),  # :588-590
    # launchpaint.js:192-196 and benchform.js:updateFor (the Timing tab's Perf & power settings);
    # places and args are keyed by the plan's argument names
    ("plan", "update"): obj("gpu_count", "multi_gpu", "h5_every_gpu", places=Map(None),
                            args=Map(obj("gpu_id", "num_gpu")), bench=_PLAN_BENCH),
    # the JSON typed into refcompare.js:1068-1085, as acceptance.py:validate_predicate reads it
    ("ref_config", "acceptance"): obj(tolerance=obj(*_TOLERANCE, per_output=Map(obj(*_TOLERANCE)))),
    # compilepane.js:295-304, :408-413 and app_source.js:836-837; defines are keyed by macro name
    ("launch_spec", "build"): obj("compiler", "cuda", "nvcc_policy", "unroll", defines=Map(None),
                                  extra_flags=FLAGS),
    ("recompile", "split"): obj("verify_kernels"),              # livebuild.js:808
    # app_sass.js sassColumnsAsk, sassbank.js askNext (serve/reply_columns.py)
    ("recompile", "columns"): obj("function", "sass_pane", "profile_source",
                                  sass_pipe=obj("head", "mem_cycles", "bank_stall_hides")),
    ("recompile", "inline_slice"): _INLINE_SLICE,
    ("recompile_upgrade", "inline_slice"): _INLINE_SLICE,
    ("project_build", "inline_slice"): _INLINE_SLICE,
    ("project_build_upgrade", "inline_slice"): _INLINE_SLICE,
    ("sass_lint", "lines"): Each(obj("n", "text")),             # sassdraft.js:425, atlaspane.js:1011
    # the artifact's flow the serve returned, forwarded (sasspipe.js:172-188); edges, rw and sass
    # are lists of scalars and lists
    ("sass_pipe", "blocks"): Each(obj("first", "id", "label", "last", "loop_header")),
    # the listing the SASS pane draws and its flow's fields (sasspane.js bodyOf), and a scoreboard chip
    ("sass_pane", "insns"): Each(obj("idx", "ic", "label", "sass")),
    ("sass_pane", "flow"): obj("calls", "ctrl", "edges", "sb_deps",
                               blocks=Each(obj("first", "id", "label", "last", "loop_header")),
                               cfg_notes=obj("bra_unresolved", "term_indirect"),
                               flags=obj("indirect_branch_unresolved")),
    ("sass_pane", "focus"): obj("at", "kind", "sbs"),
    ("sassrun", "bench"): _BENCH,                               # sassedit.js:681, lookmeasure.js:34
    ("sweep", "bench"): obj(),                                  # sweeppane.js sends bench: true, never a table
    ("sweep", "reference"): obj("function", "point"),           # sweeppane.js: the row every other is judged by
    # sweepedit.js askedSweep: the points, the axes by name with their values, and the most points
    ("sweep_plan_edit", "sweep"): obj("points", "max_points", product=Map(None)),
    # sweeppane.js: Use as reference, from the record or (sweep_id) from another stored sweep
    ("sweep_get", "reference"): obj("function", "point", "sweep_id"),
    ("sassrun", "input_checks"): obj("seeds", "nonfinite", "seed", only=obj("seed", "nonfinite")),
    ("ref_compare", "input_checks"): obj("seeds", "nonfinite", "seed", only=obj("seed", "nonfinite")),
    ("sassrun", "phased_timing"): _PHASES,                      # sassedit.js:683; launchrules.js:777
    ("sassrun", "readback_elements"): _READBACK,                # sassedit.js:667
    ("readback_preview", "readback_elements"): _READBACK,       # outputpane_insass.js:previewBody
    ("project_run", "bench"): _BENCH,                           # project.js:1034
    ("project_run", "phased_timing"): _PHASES,                  # project.js:1036
    ("project_run", "readback_elements"): _READBACK,            # project.js:1037
    ("ref_compare", "bench"): _BENCH,                           # refcompare.js:713-715
    ("ref_compare", "phased_timing"): _PHASES,                  # refcompare.js:717
    ("ref_compare", "readback_elements"): _READBACK,            # refcompare.js:728
    ("bench_pair", "a"): _SIDE,
    ("bench_pair", "b"): _SIDE,
    ("bench_pair", "bench"): _BENCH0,                           # benchpair.js:347, 760-782
    ("bench_pair", "phased_timing"): _PHASES,                   # benchpair.js:348
    # liveinline.js:317 sends the bag inlineSassRunBag builds (:526); a reference-checked Run that rides the
    # patch keeps compare and ref (:561, a reported case: the reference's frozen cubin is side 0)
    ("inline_sass", "run"): Obj(_RUN.keys | {"compare", "ref"}, _RUN.children),
    ("sass_textedit", "run"): Obj(_RUN.keys | {"compare"}, _RUN.children),   # sasseditor.js:816-824
    ("sass_textedit", "edits"): Each(obj("row", "replace", "ctrl", "after", "insert", "delete")),
    ("recompile", "early_run"): Obj(_RUN.keys | {"function"}, _RUN.children),  # livebuild.js:822-838
    # the Run a build sends after its reply where none rides it: its function and GPU, and whether it reads the
    # kernel's launch record (livebuild.js runFollows)
    ("recompile", "run_follows"): obj("function", "gpu_type", "stored_launch"),
    ("project_build", "run_follows"): obj("function", "gpu_type", "stored_launch"),
    # the go loop's timed ktime (pairloop.js:1456-1462 to sassedit.js:838): the plan's bench
    ("ktime", "time"): _BENCH0,
    # the page's controls (launchrules.js:498-523, 668-677) and the points JSON typed in
    # launchktime.js:303, as ktime/select.py reads it (_POINTS_KEYS, _ANCHOR_KEYS, _SPAN_KEYS,
    # _SECTION_KEYS, _MARK_KEYS); marks is true, {except}, or a list of marks
    ("ktime", "points"): obj(
        "force", "skip", "kinds", "classes", "opcodes", "opcode_rule", "quick_priority",
        anchors=obj("loop_exits", "top_waits", "pcs"),
        sass_blocks=Each(obj("first", "last", "block", "label", "lines", "why")),
        sections=Each(obj("first", "last", "name")),
        marks=Either(obj("except"), Each(obj("name", "kind", "at", "first", "last", "why", "source",
                                             "id", "status", "note", "origin")))),
    # the page's controls (launchrules.js:382-404) and the warp JSON typed in launchktime.js:306, as
    # ktime/select.py:_WARPS_KEYS reads it
    ("ktime", "warps"): obj("early", "late", "max_warps", "warp_in_cta", "ctas", "smids", "unit", "by",
                            "tail_ctas", "warp_ranges", "cta_ranges"),
    ("sass_trace", "warps"): obj("first", "count", "cta", "warp", "blocks", "in_block"),   # launchrules.js:95-106
    # the page sends the text form (launchrules.js parseWarpSet); the object is warp_select.KEYS
    ("trace", "warps"): obj("blocks", "smids", "in_block", "blocks_per_sm", "one_block_per_sm"),
    ("project_trace", "warps"): obj("blocks", "smids", "in_block", "blocks_per_sm", "one_block_per_sm"),
    ("project_save", "project"): _PROJECT,
    ("import_launch", "launch"): _LAUNCH,
    ("import_launch", "files"): Map(None, REL),                 # {"launch/<n>.bin": base64}
}

# the reads that run an op on their query, and the op they run
GET_OPS = {
    "/api/ktime_marks": "ktime_marks",
    "/api/sass_atlas.md": "sass_atlas",
    "/api/isa_skim": "isa_skim",
}

_KEY_MAX = 64          # the longest key name a refusal repeats


def _named(key) -> str:
    key = str(key)
    return key if len(key) <= _KEY_MAX else key[:_KEY_MAX] + "\u2026"


def _key_refusal(op: str, key: str, why: str) -> Tuple[int, dict]:
    name = _named(key)
    return 400, {"ok": False, "stage": "request", "code": "not_a_page_key", "key": name,
                 "error": f"{op} takes no key {name!r} from this server's page: {why}",
                 "hint": "send only what the page sends"}


def _path_refusal(op: str, key: str, rule: str) -> Tuple[int, dict]:
    name = _named(key)
    where = "" if rule == FLAGS else ", inside this session's own files"
    return 400, {"ok": False, "stage": "request", "code": "not_a_page_path", "key": name,
                 "error": f"{op}'s {name!r} must be {_RULE_WORDS[rule]}{where}",
                 "hint": "send the name or path the server gave the page"}


def _bad_name(v: str) -> bool:
    return (not v or "/" in v or "\\" in v or ".." in v or "\x00" in v or v.startswith("~"))


def _bad_rel(v: str) -> bool:
    return (not v or v.startswith("/") or "\\" in v or "\x00" in v
            or any(part in ("", ".", "..") for part in v.split("/")))


def _bad_h5(v: str) -> bool:
    return (not v or "\\" in v or "\x00" in v or v.startswith("~")
            or any(part == ".." for part in v.split("/")))


def _bad_flag(v: str) -> bool:
    # an absolute path or a parent step in any spelling: -I/x, -isystem=/x, -include ../x, a bare /x
    return "/" in v or "\\" in v or ".." in v or "\x00" in v or v.startswith("~")


def _fits(rule: str, value) -> bool:
    if value is None:
        return True                      # absent, as the op reads it
    if rule == DIR:
        return value == "." or (isinstance(value, str) and not _bad_rel(value))
    if rule == FLAGS:
        tokens = value.split() if isinstance(value, str) else value
        return isinstance(tokens, list) and all(
            isinstance(t, str) and not _bad_flag(t) for t in tokens)
    if rule == REL_MAP:
        return isinstance(value, dict) and not any(
            not isinstance(k, str) or _bad_rel(k) for k in value)
    if not isinstance(value, str):
        return False
    return not {NAME: _bad_name, REL: _bad_rel, H5: _bad_h5}[rule](value)


def _at(where: str, key) -> str:
    return f"{where}.{_named(key)}"


def _walk(spec, value, where: str) -> Optional[Tuple[str, str]]:
    """The first place in ``value`` that ``spec`` does not admit, as ``(rule, dotted path)``, where
    rule is "key" for a key outside its set; or None."""
    if isinstance(spec, Either):
        spec = spec.when_object if isinstance(value, dict) else spec.when_list
    if isinstance(value, dict):
        if isinstance(spec, Obj):
            for k, v in value.items():
                if k not in spec.keys:
                    return "key", _at(where, k)
                bad = _walk(spec.children.get(k), v, _at(where, k))
                if bad is not None:
                    return bad
            return None
        if isinstance(spec, Map):
            for k, v in value.items():
                if spec.key_rule is not None and not _fits(spec.key_rule, k):
                    return spec.key_rule, _at(where, "<key>")
                bad = _walk(spec.value, v, _at(where, k))
                if bad is not None:
                    return bad
            return None
        # an object where the page sends none
        return ("key", _at(where, next(iter(value)))) if value else None
    if isinstance(value, list):
        if spec == FLAGS:
            return None if _fits(FLAGS, value) else (FLAGS, where)
        item = spec.item if isinstance(spec, Each) else None
        for i, v in enumerate(value):
            bad = _walk(item, v, f"{where}[{i}]")
            if bad is not None:
                return bad
        return None
    if isinstance(spec, str) and spec != REL_MAP and not _fits(spec, value):
        return spec, where
    return None


def _nested_refusal(op: str, bad: Tuple[str, str]) -> Tuple[int, dict]:
    rule, where = bad
    if rule == "key":
        return _key_refusal(op, where, "the page never sends it")
    return _path_refusal(op, where, rule)


def refusal(op: str, body) -> Optional[Tuple[int, dict]]:
    """``(code, reply)`` refusing an ``/api/<op>`` POST the page would not send, or None."""
    if op not in PAGE_OPS:
        return 403, {"ok": False, "stage": "request", "code": "not_a_page_op",
                     "error": "this server answers only the page's own requests",
                     "hint": "the page offers this through its own controls, or not at all"}
    if not isinstance(body, dict):
        return None                      # the handler refuses a body that is not an object
    allowed = PAGE_KEYS[op]
    unsent = UNSENT_PATH_KEYS_BY_OP.get(op, frozenset())
    confined = CONFINED.get(op, {})
    for key in body:
        if key in UNSENT_PATH_KEYS or key in unsent:
            return _key_refusal(op, key, "it names a file on the server")
        if key not in allowed and key not in GLOBAL_KEYS:
            return _key_refusal(op, key, "the page never sends it")
        rule = confined.get(key)
        if rule is not None and not _fits(rule, body[key]):
            return _path_refusal(op, key, rule)
        bad = _walk(PAGE_NESTED.get((op, key)), body[key], _named(key))
        if bad is not None:
            return _nested_refusal(op, bad)
    return None


def personal_paths_refusal(op: str, body) -> Optional[Tuple[int, dict]]:
    """Confine personal clients' host paths without restricting their non-page operation keys.

    The same file trees and compiler flags as the page are accepted; H5 readers additionally
    use their private PlanContext roots, so an operator's shared read roots grant them nothing.
    """
    if not isinstance(body, dict):
        return None
    unsent = UNSENT_PATH_KEYS_BY_OP.get(op, frozenset())
    confined = CONFINED.get(op, {})
    for key in PATH_KEYS.get(op, ()):
        if key not in body:
            continue
        if key in UNSENT_PATH_KEYS or key in unsent:
            return _key_refusal(op, key, "personal workspaces read only their own files")
        rule = confined.get(key)
        if rule is not None and not _fits(rule, body[key]):
            return _path_refusal(op, key, rule)
        spec = PAGE_NESTED.get((op, key))
        if spec is not None:
            bad = _walk(spec, body[key], _named(key))
            if bad is not None:
                return _nested_refusal(op, bad)
    return None


#: what a public normal serve (KSCOPE_PUBLIC=1, server.py:public_switch) refuses although the page
#: sends it: the deletes, because a public serve is one shared workspace, so one person must not delete
#: another's project or kernel; version retention, the store's export and import (the whole shared
#: store), and the imports of a capture bundle or launch (an unconfined parse of an uploaded cubin into
#: the shared workspace), except a bundle's import on a person's own serve (page_imports);
#: plan_trust, because a public serve runs no Python plan; share_create, because
#: its anonymous clients would publish the shared workspace's kernels under one actor's limits (its status
#: says share_links false, so the page does not offer it), except on a person's serve whose front keeps links
#: (public_refusal); and CompileIQ (gpu_ops.py:COMPILEIQ_OPS, refused in public_refusal), whose campaigns would sit
#: in that shared workspace under the serve's one KernelBox credential
PUBLIC_ONLY_FORBIDDEN_OPS = frozenset({"project_delete", "artifact_delete", "kernel_delete", "retention", "store_export",
                                       "store_import", "import_binary", "import_launch", "plan_trust",
                                       "share_create", "inline_sass_optimize"})
#: the GET routes a public serve refuses although they take no path: the whole store as a pack,
#: which the page never asks for
PUBLIC_FORBIDDEN_GETS = frozenset({"/api/store_export"})
#: the parts of the data dir that are not the shared workspace's: each person's unbuilt drafts, every
#: kernel's heads (``heads/``: each person's refs, positions and bookmark labels, and the rest only
#: the serve reads; the page reads the views rendered from them, index.json and kernel_meta.json),
#: an older serve's subject-graph database (``store/``: no code here writes it, but a data dir an
#: older serve opened after this one stamped it can hold one), the actors' refs and the serve's own
#: settings (the page reads none of them), so a public serve answers them as missing files, and
#: lists no directory. A dotted name anywhere (``.views/`` locks, ``items/.stage``,
#: ``items/.trash``) and any lock file are private too.
PUBLIC_PRIVATE_DATA_DIRS = frozenset({"drafts", "heads", "store"})
PUBLIC_PRIVATE_DATA_FILES = frozenset({"actor_refs.json", "settings.json"})
#: the item kinds (items.KINDS) whose files a public reader may fetch under ``items/``: the ones a
#: public view's rows refer the page to (versions in vindex, runs and their payloads in rindex,
#: history events in xindex, captures and compares in tindex, sindex and mindex). Every other kind,
#: and any kind added later, is private: run notes, failed tries, build keys, retention's log and
#: late verdict notes, which main kept out of the served tree.
PUBLIC_ITEM_KINDS = frozenset({"version", "run", "payload", "event", "capture", "compare"})


def never_served_data(rel: str) -> bool:
    """Whether ``rel`` (a decoded path under /data/) is one no serve hands out as a file: the workspace's
    database and its journals, lock files and hidden files. The page reads none of them, and a workspace
    leaves through the store_export route."""
    parts = [p for p in rel.split("/") if p]
    return bool(parts) and (".sqlite" in parts[-1] or parts[-1].endswith(".lock")
                            or any(p.startswith(".") for p in parts))


def public_private_data(rel: str) -> bool:
    """Whether ``rel`` (a decoded path under /data/) is one a public serve keeps private."""
    parts = [p for p in rel.split("/") if p]
    return (not parts or parts[0] in PUBLIC_PRIVATE_DATA_DIRS or "/".join(parts) in PUBLIC_PRIVATE_DATA_FILES
            or (parts[0] == "items" and (len(parts) < 3 or parts[1] not in PUBLIC_ITEM_KINDS))
            or any(p.startswith(".") for p in parts) or parts[-1].endswith(".lock"))
#: the POST routes outside the op table that a public serve refuses: the server's own settings and
#: the serve-side file watch
PUBLIC_FORBIDDEN_POSTS = frozenset({"/api/settings", "/api/watch", "/api/gpu_warm_stop"})
#: the ones of them the serve's owner (an admin, principal.resolve_role) may still post, because
#: what they change bills the owner: the settings save, for the GPU keep-warm window alone
#: (handler_api._settings_update), and the stop of the warm GPU (serve/gpu_warm_stop.py)
PUBLIC_OWNER_POSTS = frozenset({"/api/settings", "/api/gpu_warm_stop"})


#: what a public serve answers for its owner's console alone: the console (a self-host install's
#: front door, studio/cloud/selfhost/kernelgod.py:Supervisor.delete_kernels) signs these calls as
#: the actor KSCOPE_OWNER_CONSOLE_ACTOR names, which the door never signs for a browser, so no
#: tester can make one, and it logs each as an owner action; under retention personal it also lists and
#: removes people's workspaces (people_ops.py, the workspaces op), and it installs starting kernels into
#: the shared workspace (Supervisor.starting_kernels, the tutorial_offer op)
OWNER_CONSOLE_OPS = frozenset({"artifact_delete", "tutorial_offer", "workspaces"})


def owner_console(actor: "str | None") -> bool:
    """Whether ``actor`` is this serve's owner console: ``human:<KSCOPE_OWNER_CONSOLE_ACTOR>``, a
    name only the front door's signing key can sign. Unset, there is no console."""
    import os
    name = (os.environ.get("KSCOPE_OWNER_CONSOLE_ACTOR") or "").strip()
    return bool(name) and actor == "human:" + name


def page_imports(public: bool) -> bool:
    """Whether a serve's page may import a cubin with import_binary: on every serve that is not public, and on a
    public one only in a process that belongs to one person (serve_mode.is_private_backend), a person's own serve
    under a page-only front, which imports into that person's own workspace alone. There the page sends only its one
    inline bundle (PAGE_KEYS: no chunk and no server path, so 6,000,000 bytes at most), the front charges each one a
    build of the person's hour (person_budget._COMPILES), and a full workspace refuses it (usage.grows). The guest
    serve belongs to no one person and answers only its guest paths (personal_backend: person.paths), so no import
    reaches it. A shared public serve keeps refusing, because its anonymous clients share one workspace."""
    from rsi_core import serve_mode
    return not public or serve_mode.is_private_backend()


#: The scheduling presets a public serve's kbox_reschedule refuses for their CPU cost, and the one switch for it:
#: the page greys these (status arch_support.kbox_reschedule.public_refused_sched). Empty, because none costs far
#: more than the default refill the public site already runs. Measured 2026-12-15 on sm_120a, a whole-function
#: control-word refill, median CPU of three runs: hardware took 12.6 s and 9.3 s where the default took 7.7 s and
#: 4.3 s (tensor_variance, 632 rows, and gemm_f32, 320 rows), 1.6 and 2.2 times.
PUBLIC_REFUSED_SCHED: frozenset = frozenset()


def public_refusal(op: str, body) -> Optional[Tuple[int, dict]]:
    """``refusal`` for a public normal serve, which also refuses heavy optimizer options, PUBLIC_ONLY_FORBIDDEN_OPS
    and CompileIQ (gpu_ops.COMPILEIQ_OPS) with 403 ``public_serve``. The two exceptions apply only in a process
    that belongs to one person (serve_mode.is_private_backend), so neither opens in a front or a shared serve:
    - share_create on a person's serve whose people front keeps links (share_ops.FRONT_KEEPS_LINKS, which only
      personal_backend sets): a person's serve under a page-only front is public too, because it inherits the front's
      KSCOPE_PUBLIC, and there share_create is the front's ask for the bytes of the person's own kernel, which
      the front keeps as the link (serve/person_links.py);
    - import_binary of the page's one inline bundle into the person's own workspace (page_imports)."""
    from rsi_core import serve_mode
    from .gpu_ops import COMPILEIQ_OPS
    from .share_ops import FRONT_KEEPS_LINKS
    if op == "share_create" and FRONT_KEEPS_LINKS and serve_mode.is_private_backend():
        return refusal(op, body)
    if op == "import_binary" and page_imports(True):
        return refusal(op, body)
    if op in PUBLIC_ONLY_FORBIDDEN_OPS or op in COMPILEIQ_OPS:
        return 403, public_post_refusal()
    if op == "kbox_reschedule" and isinstance(body, dict):
        # Resolve omitted switches and the older rename override exactly as the handler does.
        from .kbox_resched import optimizer_features
        features, bad = optimizer_features(body)
        if body.keys() & {"max_threads", "regcount", "effort", "categories"} or (features and any(features.values())):
            return 403, {**public_post_refusal(),
                         "error": "this server is public, so it only reschedules control words. "
                                  "Reordering rows and renaming registers take too much CPU."}
        preset = str(body.get("sched") or "").strip().lower()
        if preset in PUBLIC_REFUSED_SCHED:
            return 403, {**public_post_refusal(),
                         "error": f"this server is public, so it does not run the {preset} schedule, which takes "
                                  "more CPU than the public site allows."}
        if bad:
            return refusal(op, body) or bad
    return refusal(op, body)


def public_post_refusal() -> dict:
    return {"ok": False, "stage": "request", "code": "public_serve",
            "error": "this server is public, so it does not offer this",
            "hint": "run your own server for it"}


def canonical(path: str) -> str:
    """``path`` decoded once and normalised the way the static file server resolves it
    (``SimpleHTTPRequestHandler.translate_path``), without its query or fragment, so a check on it
    holds for every spelling that reaches the same file: ``/%64ata/x``, ``//data/x``,
    ``/data/./x`` and ``/api/../data/x`` are all ``/data/x``, and ``/data/`` is ``/data``."""
    raw = path.split("#", 1)[0].split("?", 1)[0]
    try:
        p = unquote(raw, errors="surrogatepass")
    except UnicodeDecodeError:
        p = unquote(raw)
    # a leading "//" survives posixpath.normpath (POSIX keeps it), and translate_path drops it
    return posixpath.normpath("/" + p.lstrip("/"))


def get_refusal(path: str, query: str) -> Optional[Tuple[int, dict]]:
    """``refusal`` for a read that runs an op on its query (``GET_OPS``), with the query read as the
    stock route reads it (``handler_api.py:_ktime_marks_get``: blank values dropped); None for every
    other read."""
    op = GET_OPS.get(canonical(path))
    if op is None:
        return None
    try:
        q = parse_qs(query or "", keep_blank_values=True)
    except ValueError:
        return None                      # the route answers a query it cannot read
    return refusal(op, {k: v[0] for k, v in q.items() if v and v[0] != ""})
