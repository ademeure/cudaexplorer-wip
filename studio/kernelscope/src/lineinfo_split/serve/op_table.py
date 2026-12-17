"""The op table every dispatch surface derives from (/api/<op>, /mcp, GET /api/ops), and the
per-op policy read off it: hermetic flags, process placement, hard-timeout tiers, key gates."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

from . import run_pending as _run_pending
from .artifact_ops import op_artifact_delete
from .bank_ops import _op_sass_banks
from .bookmarks import _op_bookmark
from .capture_ops import _op_sass_capture
from .workspace_ops import _op_agent_workspace
from .catalog_ops import _op_kernel_meta, _op_kernel_new, _op_project_meta
from .checkout_ops import _op_checkout, _op_checkout_repair
from .climb_ops import _op_climb
from .compare_ops import _op_compare, _op_comparison_get
from .compile_advisor import _op_compile_advisor
from .compileiq_ops import (
    _op_compileiq_apply, _op_compileiq_cancel, _op_compileiq_capabilities,
    _op_compileiq_list, _op_compileiq_prepare, _op_compileiq_result,
    _op_compileiq_servers, _op_compileiq_start, _op_compileiq_status, _op_compileiq_validate)
from .correlation_ops import _op_correlate
from .crossval_ops import _op_crossval, _op_crossval_asm, _op_crossval_rw
from .defines_ops import _op_defines_list
from .exptree import _op_exp_tree
from .guest_build import _op_guest_build
from .h5_ops import (_op_h5_accuracy, _op_h5_case_compare, _op_h5_diff, _op_h5_list,
                     _op_h5_meta, _op_h5_slice, _op_h5_stats)
from .history_ops import _op_diff, _op_state
from .import_ops import _op_import_binary, _op_import_ir, _op_import_launch
from .inline_sass_ops import _op_inline_sass
from .inline_sass_ref import _op_inline_sass_ref
from .inline_words_ops import _op_inline_sass_words
from .kernel_delete import op_kernel_delete
from .kbox_resched import _op_inline_sass_optimize, _op_kbox_reschedule
from .ktime_diff_ops import _op_ktime_diff
from .ktime_marks import _op_ktime_marks
from .ktime_get_ops import _op_ktime_get
from .ktime_ops import _op_ktime
from .ktime_query_ops import _op_ktime_query
from .ktime_report_ops import _op_ktime_report
from .latency_ops import _op_latency_recompute
from .launch_preview import _op_launch_preview
from .readback_preview import _op_readback_preview
from .load_export_ops import _op_load_export
from .launch_spec import _op_launch_spec
from .ledger_ops import _op_bench_ledger
from .numscope_ops import _op_numscope_diff
from .pair_ops import _op_bench_pair
from .patches import _op_patch_history
from .listing_src import by_name
from .pipe_ops import op_sass_pipe, op_sass_pipes
from .sass_atlas_ops import _op_isa_skim, _op_sass_atlas
from .sass_diagnose_ops import _op_sass_check, _op_sass_diagnose
from .plan_header import _op_plan_header, _op_plan_header_clone
from .plan_ops import (_op_plan, _op_plan_convert, _op_plan_eval, _op_plan_generate, _op_plan_trust)
from .preprocess_ops import _op_source_preprocessed
from .profile_ops import _op_profile, _profile_wait_s
from .profile_read_ops import _op_profile_diff, _op_profile_get, _op_profile_source
from .power_ops import _op_power_get
from .profile_request import _profile_deadline_s
from .project2 import (_op_project_build, _op_project_build_upgrade, _op_project_entries,
                       _op_project_trace, project_run)
from .project_ops import (_op_project_delete, _op_project_load, _op_project_save, _op_projects)
from .library_ops import _op_library_source, _op_library_symbol
from .provenance_ops import _op_sass_provenance
from .put_artifact import _op_put_artifact
from .recompile import _op_recompile, _op_recompile_upgrade
from .rebuild_ops import op_rebuild
from .ref_compare_ops import _op_ref_compare
from .ref_ops import _op_ref_config, _op_ref_set
from .run import op_sassrun, op_trace
from .run import with_noted_default_launch as _with_noted_default_launch
from .runs_ops import _op_runs
from .sass_pane_ops import op_sass_pane
from .sass_query_ops import _op_sass_deps, _op_sass_range
from .sassdiff_ops import _op_sass_diff
from .sasslint import _op_sass_lint
from .sasstrace_ops import _op_sass_trace, _op_sass_trace_get
from .smside_ops import op_on_the_maps_chip
from .sbqueue_ops import _op_sass_sb_queues
from .share_ops import _op_share_create
from .stage_ledger import _op_stage_ledger
from .store_ops import _op_store_export, _op_store_import
from .sweep_ops import _op_sweep, _op_sweep_get, _op_sweep_list
from .sweep_plan_edit import op_sweep_plan_edit
from .textedit import _op_sass_textedit
from .trace_ops import _op_trace_diff, _op_trace_explain, _op_trace_get, _op_trace_list
from .reset_ops import _op_reset
from .people_ops import _op_workspaces
from .retention import _op_retention
from .tutorial_ops import _op_tutorial_offer
from .gpu_queue_ops import _op_gpu_queue_cancel
from .split_refine import _op_split_refine
from .undo_list import _op_undo_list
from .usage import _op_workspace_free, _op_workspace_rules, _op_workspace_usage
from .textsearch_ops import _op_kernel_text_search
from .validate import ktime_check_asked, unknown_keys
from .op_reads import READ_REQUESTS, checked_read
from rsi_core import mcp as _mcp

@dataclass(frozen=True)
class _Operation:
    """``hermetic`` and ``bulk`` may be predicates over the body.  ``process``: worker
    (artifact lane), serve (server read gate), remote (no gate) or named (serve unless a
    listing is read by name).  ``serve_read``, on a worker or named op, is the predicate of
    the requests that only read: those run in the serve process like ``serve`` ops, so a
    page's reads never wait for a lane, a capacity slot or a worker
    spawn, and the rest keep the op's lane.  ``parses_artifact``, on a serve op or a serve_read, says it may
    parse the named artifact whole: when that parse is big and the kernel's worker can take
    it at once, the dispatcher runs it there (dispatch.py:_parse_on_warm_lane)."""

    fn: Callable
    hermetic: Any
    keys: str
    process: str = "worker"
    bulk: Any = False
    ui_verbs: Tuple[str, ...] = ()
    serve_read: Optional[Callable[[dict], bool]] = None
    parses_artifact: bool = False


def _dry_run(body: dict) -> bool:
    return isinstance(body, dict) and body.get("dry_run") is True


_OPERATIONS = {
    "rebuild": _Operation(op_rebuild, False, "rebuild_ops:REBUILD_KEYS", bulk=True),
    "recompile": _Operation(_op_recompile, False, "recompile:RECOMPILE_KEYS"),
    "recompile_upgrade": _Operation(_op_recompile_upgrade, False,
                                    "recompile:RECOMPILE_UPGRADE_KEYS"),
    # a read of a status file: in the serve, so the page's poll never waits for the kernel's lane
    "split_refine": _Operation(_op_split_refine, True, "split_refine:SPLIT_REFINE_KEYS",
                               process="serve"),
    "trace": _Operation(_with_noted_default_launch(op_trace), False, "run:_TRACE_KEYS",
                        ui_verbs=("trace",)),
    "patch_history": _Operation(_op_patch_history, True, "patches:PATCH_HISTORY_KEYS"),
    "sassrun": _Operation(op_sassrun, False, "run:SASSRUN_KEYS", ui_verbs=("run", "time")),
    "run_status": _Operation(_run_pending.op_run_status, True, "run_pending:RUN_STATUS_KEYS",
                             process="remote"),
    "run_result": _Operation(_run_pending.op_run_result, True, "run_pending:RUN_RESULT_KEYS",
                             process="remote"),
    "profile": _Operation(_with_noted_default_launch(op_on_the_maps_chip(_op_profile)), False,
                          "profile_ops:PROFILE_KEYS", ui_verbs=("profile",)),
    "profile_diff": _Operation(_op_profile_diff, True, "profile_read_ops:PROFILE_DIFF_KEYS"),
    "profile_source": _Operation(_op_profile_source, True,
                                 "profile_read_ops:_PROFILE_SOURCE_KEYS",
                                 serve_read=READ_REQUESTS["profile_source"]),
    "profile_get": _Operation(_op_profile_get, True, "profile_read_ops:PROFILE_GET_KEYS"),
    # a run's stored power payloads (serve/power_store.py); never calls KernelBox
    "power_get": _Operation(_op_power_get, True, "power_ops:POWER_GET_KEYS"),
    "ktime": _Operation(_with_noted_default_launch(op_on_the_maps_chip(_op_ktime)),
                        lambda body: _is_ktime_check("ktime", body),
                        "ktime_ops:_KTIME_KEYS", ui_verbs=("ktime",)),
    # the list of stored runs (the ktime tab's read) runs in the serve, on the shared catalog
    # parse; a document stays on the lane
    "ktime_get": _Operation(_op_ktime_get, True, "ktime_get_ops:_KTIME_GET_KEYS",
                            serve_read=READ_REQUESTS["ktime_get"]),
    "ktime_report": _Operation(_op_ktime_report, True, "ktime_report_ops:KTIME_REPORT_KEYS",
                               bulk=True),
    "ktime_diff": _Operation(_op_ktime_diff, True, "ktime_diff_ops:KTIME_DIFF_KEYS",
                             bulk=True),
    "ktime_query": _Operation(_op_ktime_query, True, "ktime_query_ops:KTIME_QUERY_KEYS",
                              bulk=True),
    "ktime_marks": _Operation(_op_ktime_marks, True, "ktime_marks:_KEYS", process="serve",
                              parses_artifact=True),
    "sass_trace": _Operation(_with_noted_default_launch(op_on_the_maps_chip(_op_sass_trace)), False,
                             "sasstrace_ops:_SASS_TRACE_KEYS", ui_verbs=("sass_trace",)),
    "sass_trace_get": _Operation(_op_sass_trace_get, True,
                                 "sasstrace_ops:_SASS_TRACE_GET_KEYS", process="serve"),
    "sass_textedit": _Operation(_op_sass_textedit, False, "textedit:_TOP_VOCAB"),
    "sass_lint": _Operation(_op_sass_lint, True, "sasslint:_TOP_VOCAB"),
    "inline_sass": _Operation(_op_inline_sass, False, "inline_sass_ops:_TOP_VOCAB"),
    "inline_sass_ref": _Operation(_op_inline_sass_ref, False, "inline_sass_ref:_REF_VOCAB"),
    # a read: it answers the source with the blocks' control spans pinned or stripped, and writes nothing
    "inline_sass_words": _Operation(_op_inline_sass_words, True, "inline_words_ops:INLINE_WORDS_KEYS"),
    "kbox_reschedule": _Operation(_op_kbox_reschedule, False,
                                  "kbox_resched:RESCHEDULE_KEYS"),
    # it answers one block's optimized source and keeps no file, but it runs the reschedule engine, so a
    # release's drain refuses it (drain._NOT_READS)
    "inline_sass_optimize": _Operation(_op_inline_sass_optimize, True, "kbox_resched:INLINE_OPTIMIZE_KEYS"),
    "crossval": _Operation(_op_crossval, False, "crossval_ops:CROSSVAL_KEYS"),
    "crossval_rw": _Operation(_op_crossval_rw, True, "crossval_ops:CROSSVAL_RW_KEYS"),
    "crossval_asm": _Operation(_op_crossval_asm, True, "crossval_ops:CROSSVAL_ASM_KEYS"),
    # only a body as_read found a persisted snapshot answers (op_reads.py, latency_ops.snapshot_read)
    "latency_recompute": _Operation(_op_latency_recompute, True,
                                    "latency_ops:_LATENCY_KEYS", serve_read=checked_read),
    "sass_banks": _Operation(_op_sass_banks, True, "bank_ops:_KEYS", process="named"),
    # the model walks the whole stored listing a name reads, whatever window is asked: cold, a
    # composed kernel's 190,152 rows took 64 s, past the hermetic tier (a posted listing is bounded
    # by the request size). The SASS pane's own ask by name is a read the serve answers, as its prime
    # models the listing (op_reads.pipe_page_read), with a big artifact's cold parse placed as every page
    # read's is (parses_artifact); one longer than the prime takes goes back to the lane.
    "sass_pipe": _Operation(op_sass_pipe, True, "pipe_ops:_KEYS", process="named", bulk=by_name,
                            serve_read=checked_read, parses_artifact=True),
    "sass_pipes": _Operation(op_sass_pipes, True, "pipe_ops:_PIPES_KEYS", process="serve",
                             parses_artifact=True),
    "sass_atlas": _Operation(_op_sass_atlas, True, "sass_atlas_ops:SASS_ATLAS_KEYS", process="serve"),
    "isa_skim": _Operation(_op_isa_skim, True, "sass_atlas_ops:ISA_SKIM_KEYS", process="serve"),
    # always a stored listing by name, and the whole pipe model over it, as sass_pipe by name: on its lane,
    # with the bulk tier, since the cold model alone took 64 s on a 190,152-row kernel
    "sass_diagnose": _Operation(_op_sass_diagnose, True, "sass_diagnose_ops:DIAGNOSE_KEYS", process="named",
                                bulk=True),
    # a worker op, as inline_sass: a cold ISA atlas is about 0.7 GB and seconds to load, kept out of the serve
    "sass_check": _Operation(_op_sass_check, True, "sass_diagnose_ops:CHECK_KEYS"),
    "sass_range": _Operation(_op_sass_range, True, "sass_query_ops:RANGE_KEYS"),
    "sass_deps": _Operation(_op_sass_deps, True, "sass_query_ops:DEPS_KEYS"),
    "sass_sb_queues": _Operation(_op_sass_sb_queues, True, "sbqueue_ops:_KEYS",
                                 process="serve"),
    # the SASS pane's own analyses of the listing it posts (no artifact, so no lane)
    "sass_pane": _Operation(op_sass_pane, True, "sass_pane_ops:_KEYS", process="serve"),
    "numscope_diff": _Operation(_op_numscope_diff, False,
                                "numscope_ops:NUMSCOPE_DIFF_KEYS"),
    "compare": _Operation(_op_compare, True, "compare_ops:_COMPARE_KEYS", bulk=True),
    "comparison_get": _Operation(_op_comparison_get, True,
                                 "compare_ops:COMPARISON_GET_KEYS", bulk=True),
    "trace_list": _Operation(_op_trace_list, True, "trace_ops:TRACE_LIST_KEYS",
                             process="serve"),
    "trace_get": _Operation(_op_trace_get, True, "trace_ops:TRACE_GET_KEYS", bulk=True),
    "trace_diff": _Operation(_op_trace_diff, True, "trace_ops:TRACE_DIFF_KEYS", bulk=True),
    "trace_explain": _Operation(_op_trace_explain, True, "trace_ops:TRACE_EXPLAIN_KEYS",
                                bulk=True),
    "import_ir": _Operation(_op_import_ir, True, "import_ops:IMPORT_IR_KEYS"),
    "sass_diff": _Operation(_op_sass_diff, True, "sassdiff_ops:SASS_DIFF_KEYS"),
    "sass_provenance": _Operation(_op_sass_provenance, True,
                                  "provenance_ops:_PROVENANCE_KEYS"),
    # a page read: it never waits for the kernel's lane, and a big cold parse goes to the warm worker
    "library_source": _Operation(_op_library_source, True, "library_ops:LIBRARY_SOURCE_KEYS", process="serve",
                                 parses_artifact=True),
    # a page read too: a Ctrl over a library name never queues ahead of, or holds up, a build of the kernel
    "library_symbol": _Operation(_op_library_symbol, True, "library_ops:LIBRARY_SYMBOL_KEYS", process="serve"),
    "source_preprocessed": _Operation(_op_source_preprocessed, False,
                                      "preprocess_ops:SOURCE_PREPROCESSED_KEYS"),
    "defines_list": _Operation(_op_defines_list, False, "defines_ops:DEFINES_LIST_KEYS"),
    # a build when it may build this source's reference (the page's "_stated" call, version "stated"), as recompile
    # is: a serve that builds nothing refuses it, and it takes a build's deadline
    "ref_set": _Operation(_op_ref_set,
                          lambda body: not (body.get("_stated") is True or body.get("version") == "stated"),
                          "ref_ops:REF_SET_KEYS", serve_read=READ_REQUESTS["ref_set"]),
    "ref_config": _Operation(_op_ref_config, True, "ref_ops:REF_CONFIG_KEYS"),
    "launch_spec": _Operation(_op_launch_spec, True, "launch_spec:LAUNCH_SPEC_KEYS"),
    "launch_preview": _Operation(_op_launch_preview, True,
                                 "launch_preview:LAUNCH_PREVIEW_KEYS"),
    "readback_preview": _Operation(_op_readback_preview, True,
                                   "readback_preview:READBACK_PREVIEW_KEYS"),
    "plan": _Operation(
        _op_plan,
        lambda body: (body.get("source") is None
                      and body.get("copy_from") is None)
                     or body.get("format") == "toml",
        "plan_ops:PLAN_KEYS",
        bulk=lambda body: (body.get("source") is not None
                           or body.get("copy_from") is not None
                           or body.get("update") is not None),
        # only a read of a saved TOML plan that as_read checked (op_reads.py, plan_ops.serve_read_subject)
        serve_read=checked_read),
    "plan_generate": _Operation(
        _op_plan_generate,
        lambda body: not body.get("write") or body.get("format") == "toml",
        "plan_ops:PLAN_GENERATE_KEYS", bulk=lambda body: bool(body.get("write"))),
    "plan_eval": _Operation(_op_plan_eval, lambda body: body.get("format") == "toml",
                            "plan_ops:PLAN_EVAL_KEYS", bulk=lambda body: True),
    "plan_trust": _Operation(_op_plan_trust, False, "plan_ops:PLAN_TRUST_KEYS"),
    "plan_convert": _Operation(
        _op_plan_convert,
        lambda body: not body.get("write") or body.get("to") == "toml",
        "plan_ops:PLAN_CONVERT_KEYS", bulk=lambda body: bool(body.get("write"))),
    "plan_header": _Operation(_op_plan_header, lambda body: body.get("source") is None,
                              "plan_header:HEADER_REQ_KEYS"),
    "plan_header_clone": _Operation(_op_plan_header_clone, False,
                                    "plan_header:HEADER_CLONE_KEYS"),
    "correlate": _Operation(_op_correlate, True, "correlation_ops:_CORRELATE_KEYS",
                            bulk=True),
    "sass_capture": _Operation(_with_noted_default_launch(_op_sass_capture), False,
                               "capture_ops:SASS_CAPTURE_KEYS"),
    "h5_list": _Operation(_op_h5_list, True, "h5_ops:H5_LIST_KEYS", bulk=True,
                         serve_read=READ_REQUESTS["h5_list"]),
    # only a body as_read checked on its real paths (op_reads.py)
    "h5_meta": _Operation(_op_h5_meta, True, "h5_ops:H5_META_KEYS", bulk=True,
                         serve_read=checked_read),
    "h5_slice": _Operation(_op_h5_slice, True, "h5_ops:H5_SLICE_KEYS", bulk=True,
                         serve_read=checked_read),
    "h5_stats": _Operation(_op_h5_stats, True, "h5_ops:H5_STATS_KEYS", bulk=True,
                         serve_read=checked_read),
    "h5_diff": _Operation(_op_h5_diff, True, "h5_ops:H5_DIFF_KEYS", bulk=True,
                         serve_read=checked_read),
    "h5_accuracy": _Operation(_op_h5_accuracy, True, "h5_ops:H5_ACCURACY_KEYS", bulk=True,
                         serve_read=checked_read),
    "h5_case_compare": _Operation(_op_h5_case_compare, True,
                                  "h5_ops:H5_CASE_COMPARE_KEYS", bulk=True),
    # stages a dataset on KernelBox, so a serve that runs nothing (--no-allow-run) refuses it
    "put_artifact": _Operation(_op_put_artifact, False, "put_artifact:PUT_ARTIFACT_KEYS"),
    # A delete runs in the serve, so it can stop the kernel's runs and forget the serve's own
    # records of it, under the read gate: it takes its families exclusively and never waits
    # behind an op (items.family.exclusive), so an op of another kernel runs beside it
    "artifact_delete": _Operation(op_artifact_delete, True,
                                  "artifact_ops:ARTIFACT_DELETE_KEYS", process="serve"),
    "kernel_delete": _Operation(op_kernel_delete, True, "kernel_delete:KERNEL_DELETE_KEYS",
                                process="serve"),
    "agent_workspace": _Operation(_op_agent_workspace, True, "workspace_ops:WORKSPACE_KEYS", process="serve"),
    "kernel_new": _Operation(_op_kernel_new, False, "catalog_ops:_NEW_KEYS"),
    "kernel_meta": _Operation(_op_kernel_meta, True, "catalog_ops:_META_KEYS",
                              process="serve"),
    "project_meta": _Operation(_op_project_meta, True, "catalog_ops:_PMETA_KEYS",
                               process="serve"),
    "project_save": _Operation(_op_project_save, True, "project_ops:PROJECT_SAVE_KEYS"),
    # a visitor's compile-only build: one file, kept nowhere, on its two slot lanes, whose workers serve visitors'
    # builds for up to an hour. It compiles, so a serve that runs nothing (--no-allow-run) refuses it, but it runs
    # nothing on a GPU, so its hard timeout is the hermetic tier's 60 s (_op_tier_kind)
    "guest_build": _Operation(_op_guest_build, False, "guest_build:GUEST_BUILD_KEYS"),
    # in the serve process: its per-user and per-address limits are counted in this process's memory
    "share_create": _Operation(_op_share_create, True, "share_ops:SHARE_CREATE_KEYS",
                               process="serve"),
    "projects": _Operation(_op_projects, True, "project_ops:PROJECTS_KEYS",
                           process="serve"),
    "project_load": _Operation(_op_project_load, True, "project_ops:PROJECT_LOAD_KEYS"),
    "project_delete": _Operation(_op_project_delete, True,
                                 "project_ops:PROJECT_DELETE_KEYS"),
    "project_build": _Operation(_op_project_build, False, "project2:PROJECT_BUILD_KEYS"),
    "project_build_upgrade": _Operation(_op_project_build_upgrade, False,
                                        "project2:PROJECT_BUILD_UPGRADE_KEYS"),
    "project_entries": _Operation(_op_project_entries, True,
                                  "project2:PROJECT_ENTRIES_KEYS"),
    "project_run": _Operation(project_run, False, "project2:PROJECT_RUN_KEYS",
                              ui_verbs=("run", "time")),
    "project_trace": _Operation(_with_noted_default_launch(_op_project_trace), False,
                                "project2:PROJECT_TRACE_KEYS", ui_verbs=("trace",)),
    "bench_ledger": _Operation(_op_bench_ledger, True, "ledger_ops:BENCH_LEDGER_KEYS",
                               process="serve"),
    "ref_compare": _Operation(_op_ref_compare, False, "ref_compare_ops:REF_COMPARE_KEYS"),
    "sweep": _Operation(_op_sweep, False, "sweep_ops:SWEEP_KEYS"),
    # two kernels in one dispatch (docs/SAME_BOARD_COMPARE.md): a GPU op, on the worker,
    # in the exec tier
    "bench_pair": _Operation(_op_bench_pair, False, "pair_ops:PAIR_KEYS"),
    "sweep_get": _Operation(_op_sweep_get, True, "sweep_ops:SWEEP_GET_KEYS",
                            process="serve"),
    "sweep_list": _Operation(_op_sweep_list, True, "sweep_ops:SWEEP_LIST_KEYS",
                             process="serve"),
    # the Sweep tab's axis editor (docs/PLAN_SWEEPS.md): a preview reads, and a save writes the plan file or
    # rebuilds the kernel once with its edited #plan block, so it is an exec-tier worker op like recompile
    "sweep_plan_edit": _Operation(op_sweep_plan_edit, False, "sweep_plan_edit:SWEEP_PLAN_EDIT_KEYS"),
    # a select checks a node out (moves the actor's ref); a run_id may settle a held record
    "exp_tree": _Operation(_op_exp_tree, True, "exptree:EXP_TREE_KEYS",
                           serve_read=READ_REQUESTS["exp_tree"]),
    "runs": _Operation(_op_runs, True, "runs_ops:RUNS_KEYS",
                       serve_read=READ_REQUESTS["runs"]),
    "tutorial_offer": _Operation(_op_tutorial_offer, False, "tutorial_ops:OFFER_KEYS"),
    "stage_ledger": _Operation(_op_stage_ledger, True, "stage_ledger:STAGE_LEDGER_KEYS"),
    "store_export": _Operation(_op_store_export, True, "store_ops:STORE_EXPORT_KEYS",
                               bulk=True),
    "store_import": _Operation(_op_store_import, True, "store_ops:STORE_IMPORT_KEYS",
                               bulk=True),
    "checkout": _Operation(_op_checkout, False, "checkout_ops:CHECKOUT_KEYS"),
    "reset": _Operation(_op_reset, False, "reset_ops:RESET_KEYS"),
    "retention": _Operation(_op_retention, True, "retention:RETENTION_KEYS", process="serve"),
    "workspaces": _Operation(_op_workspaces, True, "people_ops:WORKSPACES_KEYS", process="serve"),
    # the page's workspace popover: a walk of the workspace's files, in the serve like status
    "workspace_usage": _Operation(_op_workspace_usage, True, "usage:WORKSPACE_USAGE_KEYS",
                                  process="serve"),
    # the workspace rules' dry run now, kernel by kernel (serve/space_rules.py:plan): a walk, as above
    "workspace_rules": _Operation(_op_workspace_rules, True, "usage:WORKSPACE_RULES_KEYS",
                                  process="serve"),
    # the kernel search's text half: in the serve, which only hands the query to its idle-priority searcher
    # process and waits, so no lane, capacity slot or read gate is held while the searcher reads
    "kernel_text_search": _Operation(_op_kernel_text_search, True,
                                     "textsearch_ops:KERNEL_TEXT_SEARCH_KEYS", process="remote"),
    # the popover's free: {} deletes each kernel's caches under its family, as deletes run
    # (serve/space.py:free); {older_than_days: N} also deletes old runs and captures, a person's
    # call only (serve/usage.py:_person_frees), and with dry_run deletes nothing
    # (serve/space.py:free_old)
    "workspace_free": _Operation(_op_workspace_free, False, "usage:WORKSPACE_FREE_KEYS",
                                 process="serve"),
    "checkout_repair": _Operation(_op_checkout_repair, False,
                                  "checkout_ops:CHECKOUT_REPAIR_KEYS"),
    "undo_list": _Operation(_op_undo_list, True, "undo_list:UNDO_LIST_KEYS",
                            serve_read=READ_REQUESTS["undo_list"]),
    "state": _Operation(_op_state, True, "history_ops:STATE_KEYS", serve_read=READ_REQUESTS["state"]),
    "diff": _Operation(_op_diff, True, "history_ops:DIFF_KEYS", bulk=True),
    "bookmark": _Operation(_op_bookmark, True, "bookmarks:BOOKMARK_KEYS", process="serve"),
    "compile_advisor": _Operation(_op_compile_advisor, False,
                                  "compile_advisor:COMPILE_ADVISOR_KEYS"),
    "import_binary": _Operation(_op_import_binary, False, "import_ops:IMPORT_KEYS"),
    "import_launch": _Operation(_op_import_launch, False, "import_ops:IMPORT_LAUNCH_KEYS"),
    "load_export": _Operation(_op_load_export, True, "load_export_ops:LOAD_EXPORT_KEYS"),
    "compileiq_servers": _Operation(_op_compileiq_servers, True,
                                    "compileiq_ops:SERVERS_KEYS", process="remote"),
    "compileiq_capabilities": _Operation(_op_compileiq_capabilities, True,
                                         "compileiq_ops:CAPABILITIES_KEYS",
                                         process="remote"),
    "compileiq_status": _Operation(_op_compileiq_status, True, "compileiq_ops:STATUS_KEYS",
                                   process="remote"),
    "compileiq_list": _Operation(_op_compileiq_list, True, "compileiq_ops:LIST_KEYS",
                                 process="remote"),
    "compileiq_result": _Operation(_op_compileiq_result, True, "compileiq_ops:RESULT_KEYS",
                                   process="remote"),
    "compileiq_prepare": _Operation(_op_compileiq_prepare, False,
                                    "compileiq_ops:PREPARE_KEYS"),
    "compileiq_start": _Operation(_op_compileiq_start, False, "compileiq_ops:PREPARE_KEYS"),
    "compileiq_validate": _Operation(_op_compileiq_validate, False,
                                     "compileiq_ops:VALIDATE_KEYS", process="remote"),
    "compileiq_cancel": _Operation(_op_compileiq_cancel, False, "compileiq_ops:CANCEL_KEYS",
                                   process="remote"),
    "compileiq_apply": _Operation(_op_compileiq_apply, False, "compileiq_ops:APPLY_KEYS"),
    "gpu_queue_cancel": _Operation(_op_gpu_queue_cancel, False,
                                   "gpu_queue_ops:GPU_QUEUE_CANCEL_KEYS", process="remote"),
    # kbox climb in a subprocess (climb_ops.py): a try is GPU work on the kernel's lane, a read is not
    "climb": _Operation(_op_climb, READ_REQUESTS["climb"], "climb_ops:CLIMB_KEYS",
                        serve_read=READ_REQUESTS["climb"]),
}


def _operation_policy() -> dict:
    """Read-only UI facts; request predicates remain server-owned."""
    verbs = {}
    operations = {}
    for name, op in _OPERATIONS.items():
        for verb in op.ui_verbs:
            verbs.setdefault(verb, []).append(name)
        dynamic = callable(op.hermetic) or callable(op.bulk)
        tier = "request" if dynamic else _op_tier_kind(name)
        operations[name] = {"process": "request" if op.serve_read is not None or op.parses_artifact
                                       else op.process,
                            "hermetic": "request" if callable(op.hermetic)
                                         else op.hermetic,
                            "timeout_tier": tier}
    return {"schema": "kernelscope/op-policy@1", "verb_ops": verbs, "operations": operations}


# Projections of the table.  _OPS stays mutable: callers may register a handler for a probe.
_OPS = {name: (op.fn, op.hermetic) for name, op in _OPERATIONS.items()}
_BULK_OPS = frozenset(name for name, op in _OPERATIONS.items() if op.bulk is True)
_PLAN_EVALUATES = {name: op.bulk for name, op in _OPERATIONS.items() if callable(op.bulk)}
_SERVE_PROCESS_OPS = frozenset(name for name, op in _OPERATIONS.items()
                               if op.process in ("serve", "remote", "named"))
_REMOTE_ONLY_OPS = frozenset(name for name, op in _OPERATIONS.items() if op.process == "remote")
_NAMED_IN_LANE_OPS = frozenset(name for name, op in _OPERATIONS.items() if op.process == "named")
_PARSES_ARTIFACT_OPS = frozenset(name for name, op in _OPERATIONS.items() if op.parses_artifact)
# Ops with no worker and no checkpoint: a cancel by id refuses one not yet running and
# reports one running as ``running_unstoppable``.
_UNSTOPPABLE_OPS = _SERVE_PROCESS_OPS


def op_handler(name: str):
    """The function that serves op ``name``, for a caller that runs ops in process with no
    server (the tutorial's seeding). Raises KeyError for an op the table does not hold."""
    return _OPS[name][0]


def _is_ktime_check(op_name: str, body) -> bool:
    return op_name == "ktime" and ktime_check_asked(body)


def _op_is_hermetic(op_name: str, body) -> bool:
    herm = _OPS.get(op_name, (None, False))[1]
    return bool(herm(body)) if callable(herm) else bool(herm)


def _serve_read(op_name: str) -> bool:
    """Is ``op_name`` a worker op whose reads run in the serve (``_Operation.serve_read``)?"""
    op = _OPERATIONS.get(op_name)
    return op is not None and op.serve_read is not None


def _in_serve_process(op_name: str, body) -> bool:
    """Does this request run in the serve process (no lane, no worker)?"""
    if op_name not in _SERVE_PROCESS_OPS:
        op = _OPERATIONS.get(op_name)
        return (op is not None and op.serve_read is not None and isinstance(body, dict)
                and bool(op.serve_read(body)))
    if op_name in _NAMED_IN_LANE_OPS and isinstance(body, dict) \
            and body.get("name") not in (None, ""):
        # a listing read by name runs on its artifact's lane, but for a read the serve checked (serve_read)
        op = _OPERATIONS[op_name]
        return op.serve_read is not None and bool(op.serve_read(body))
    return True


def _unstoppable(rec: dict) -> bool:
    if rec.get("in_serve"):
        return True                      # a worker op's read, run in the serve (serve_read)
    op = rec.get("op")
    if op in _NAMED_IN_LANE_OPS and rec.get("name") not in (None, ""):
        return False                     # a by-name listing runs on its artifact's lane
    return op in _UNSTOPPABLE_OPS


# The unknown-key gate, shared by both bindings: an op takes exactly the keys its handler
# declares (op_schemas.ACCEPTED_KEYS_AT) plus the transport keys.  KSCOPE_OPEN_KEYS=1
# restores the old behaviour, where an op with no check of its own ignored unknown keys.
OPEN_KEYS_ENV = "KSCOPE_OPEN_KEYS"


def _unknown_key_refusal(srv, op_name: str, body) -> Optional[Tuple[int, dict]]:
    """The refusal of a request key ``op_name`` does not read, or None.  An op with no
    declared set, or a stand-in handler (srv.op_fn overridden by a test), stays open."""
    if not isinstance(body, dict) \
            or os.environ.get(OPEN_KEYS_ENV, "").strip().lower() in ("1", "true", "yes"):
        return None
    fn = srv.op_fn(op_name)
    if fn is None:                          # not an op: the dispatch's own 404
        return None
    # an op this serve will not run answers its 403 whatever the body, so that stays first
    if not getattr(srv, "allow_run", True) and not _op_is_hermetic(op_name, body):
        return None
    from . import op_schemas
    keys = op_schemas.accepted_keys(op_name, fn)
    if keys is None:
        return None
    return unknown_keys(body, keys, op_name)


# The request keys a unique version-id prefix may fill (versions.resolve_prefix).  Strict
# keys only ever name a version; lenient keys also take a name, ``patch:…`` or ``ref``, and
# a token that names no version is left for the op.
_VERSION_KEYS_ANY_OP = ("version_id",)
_VERSION_KEYS_BY_OP = {"state": ("at",), "diff": ("a", "b"), "bookmark": ("state",)}
_LENIENT_KEYS_ANY_OP = ("ref",)
_LENIENT_KEYS_BY_OP = {"sass_diff": ("a", "b"), "compare": ("a", "b"),
                       "ref_set": ("version",), "sass_capture": ("version",),
                       "reset": ("to",)}


def _resolve_version_prefixes(data_dir: Optional[str], op_name: str,
                              body) -> Optional[Tuple[int, dict]]:
    """Expand each version key holding a unique prefix to the full id, in place, so
    replies carry full ids; an unreadable prefix refuses here, naming the key."""
    if not isinstance(body, dict) or not data_dir:
        return None
    from ..versions import resolve_prefix
    keys = [(k, True) for k in _VERSION_KEYS_ANY_OP + _VERSION_KEYS_BY_OP.get(op_name, ())]
    keys += [(k, False) for k in _LENIENT_KEYS_ANY_OP + _LENIENT_KEYS_BY_OP.get(op_name, ())]
    for key, strict in keys:
        if key not in body:
            continue
        full, err = resolve_prefix(data_dir, body[key], strict=strict)
        if err is not None:
            code, out = err
            return code, dict(out, key=key, error=f"'{key}': {out['error']}")
        body[key] = full
    return None


# Hard-timeout tiers: one flat 600 s let a wedged hermetic op hold its lane for ten
# minutes.  An explicit --op-timeout caps every tier.  There is no default cap: a flat
# 600 s equalled KernelBox's Modal dispatch deadline, so the serve killed its worker at the
# moment KernelBox would have said why.
_TIMEOUT_HERMETIC = 60.0
# A ktime check's backstop past its own 60 s target (ktime/check.py CHECK_TARGET_S); the
# hermetic 60 s killed a cold Llama check mid-planner.
_TIMEOUT_KTIME_CHECK = 150.0
_TIMEOUT_BULK = 300.0
_TIMEOUT_EXEC = 300.0
# A SASS edit's work is on this host, rescheduling and checking a whole kernel, so a GPU boundary's
# short dispatch deadline says nothing about it: every apply of a 9,856-row kernel died at the exec
# tier's 300 s floor, on a boundary with no longer deadline to lift it. The floor stays 120 s
# under the 900 s the repo's MCP clients wait (.mcp.json), because the worker's clock starts after the
# request queued for its lane (up to lock_wait's 60 s) and read its history, and the timeout's own reply
# takes a moment to send; a reply sent after the client gave up is lost while the edit carries on.
_TIMEOUT_SASS_EDIT = 780.0
_SASS_EDIT_OPS = frozenset(("sass_textedit", "inline_sass", "kbox_reschedule"))


def _sass_edit_work(op_name: str, body=None) -> bool:
    """Whether the request schedules a SASS edit on this host; a sass_textedit dump only reads."""
    return op_name in _SASS_EDIT_OPS and not (
        op_name == "sass_textedit" and isinstance(body, dict) and bool(body.get("dump_only")))
# An exec op's tier is its GPU dispatch wait plus this much host work, and never
# under KernelBox's dispatch deadline plus _DISPATCH_REPLY_MARGIN_S plus the host work: the
# serve must outlast the moment KernelBox says what happened.  No ceiling: KernelBox
# accepts deadlines up to a day, and a ceiling under it is the same bug again.
_EXEC_HOST_S = 60.0
_DISPATCH_REPLY_MARGIN_S = 60.0


def _hermetic_tier_s(op_name: str, body=None) -> float:
    return _TIMEOUT_KTIME_CHECK if _is_ktime_check(op_name, body) else _TIMEOUT_HERMETIC


def _op_tier_kind(op_name: str, body=None) -> str:
    """``"bulk"``, ``"hermetic"`` or ``"exec"``: the hard-timeout tier for ``body``."""
    if op_name == "guest_build":
        return "hermetic"
    herm = _OPS.get(op_name, (None, False))[1]
    if callable(herm):
        herm = bool(herm(body)) if isinstance(body, dict) else False
    evaluates = _PLAN_EVALUATES.get(op_name)
    if op_name in _BULK_OPS or (evaluates is not None
                                and isinstance(body, dict)
                                and evaluates(body)):
        return "bulk"
    return "hermetic" if herm else "exec"


def _exec_tier_s(op_name: str, boundary: Optional[str] = None, body=None,
                 polled: bool = False, placement_wait_s: Optional[float] = None) -> float:
    """The exec tier for ``op_name`` on ``boundary``, read off the cached capabilities and
    never fetched; an unknown deadline is DISPATCH_DEADLINE_FALLBACK_S. ``polled``: the op
    sent a submit_cubin_batch job, which may wait longer for a placement, as long as
    ``placement_wait_s`` (else the body's) asks, where the boundary takes it."""
    from .. import kbox_client as _kc
    from .validate import placement_wait_of
    asked = placement_wait_s if placement_wait_s is not None else placement_wait_of(body)
    try:
        with _mcp.using(boundary):
            wait = (_profile_wait_s() if op_name == "profile"
                    else _kc._gpu_wait_s(polled=polled, placement_wait_s=asked))
            deadline, _src = (_profile_deadline_s() if op_name == "profile"
                              else _kc.dispatch_deadline_s(polled=polled, placement_wait_s=asked))
    except Exception:                       # noqa: BLE001 — never fatal
        wait, deadline = 0.0, _kc.DISPATCH_DEADLINE_FALLBACK_S
    return max(_TIMEOUT_SASS_EDIT if _sass_edit_work(op_name, body) else _TIMEOUT_EXEC,
               wait + _EXEC_HOST_S, deadline + _DISPATCH_REPLY_MARGIN_S + _EXEC_HOST_S)


# A ktime that asks for more than its exec tier gets it, up to this ceiling: min'd with the
# tier alone, 1800 s silently became 480 s and a 10K-row build could never finish.
KTIME_TIMEOUT_MAX_ENV = "KSCOPE_KTIME_TIMEOUT_MAX_S"
KTIME_TIMEOUT_MAX_DEFAULT_S = 1800.0
# The kill waits this long past ktime's own deadline: the worker enforces that deadline and
# answers naming its phase, and a kill at the same instant lost that answer.
_KTIME_REPLY_GRACE_S = 10.0


def ktime_timeout_max_s() -> float:
    raw = os.environ.get(KTIME_TIMEOUT_MAX_ENV, "").strip()
    try:
        v = float(raw) if raw else KTIME_TIMEOUT_MAX_DEFAULT_S
    except ValueError:
        v = KTIME_TIMEOUT_MAX_DEFAULT_S
    return v if v == v and 0 < v < float("inf") else KTIME_TIMEOUT_MAX_DEFAULT_S


def _ktime_asked_s(body) -> Optional[float]:
    v = body.get("total_timeout") if isinstance(body, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if v == v and 0 < v < float("inf") else None


def _ktime_tier_s(tier: float, body) -> float:
    """ktime's exec tier: the ``total_timeout`` it asks for when longer, up to the
    ceiling; never below the tier, which its GPU dispatch still needs."""
    asked = _ktime_asked_s(body)
    if asked is None or asked <= tier:
        return tier
    return max(tier, min(asked, ktime_timeout_max_s()))


def ktime_deadline_record(asked: Optional[float], effective: float,
                          tier: float, op_timeout: Optional[float]) -> dict:
    """The reply's ``deadline``: the seconds the ktime was given from the moment the serve
    read it, what it asked for, and why the two differ. ``tier``: its limit
    (``_op_timeout_for``); the most it may ask for, ``max_s``, is the longer of that and
    KSCOPE_KTIME_TIMEOUT_MAX_S, because its GPU dispatch's wait comes first."""
    out = {"effective_s": round(effective, 1), "asked_s": asked,
           "max_s": max(ktime_timeout_max_s(), tier)}
    why = None
    if asked is None:
        why = (f"no total_timeout was sent: the serve's limit for this ktime "
               f"is {tier:.0f} s (its GPU dispatch deadline plus margins); "
               f"total_timeout asks for up to {out['max_s']:.0f} s (the longer of that "
               f"limit and {KTIME_TIMEOUT_MAX_ENV})")
    elif effective + 0.5 < asked:
        if op_timeout is not None and effective >= op_timeout - 0.5 \
                and op_timeout < min(asked, out["max_s"]):
            why = (f"total_timeout {asked:g} s was capped at {effective:.0f} s by "
                   f"this server's operation timeout ({op_timeout:g} s)")
        else:
            why = (f"total_timeout {asked:g} s was capped at {effective:.0f} s: the "
                   f"most one ktime may run on this serve, the longer of {KTIME_TIMEOUT_MAX_ENV} "
                   f"(default {KTIME_TIMEOUT_MAX_DEFAULT_S:.0f} s; set on the serve to raise it) "
                   f"and its GPU dispatch deadline plus margins")
    if why:
        out["why"] = why
    return out
