"""Execution ops: /api/trace, /api/sassrun and the launch they share.

resolve (which layer supplies each launch field), prepare (one launch validated
in run order) and execute (dispatch and publish) are the spine; the other
modules are the layers they apply. The names below are the package's surface."""
from __future__ import annotations

from .base import (  # noqa: F401
    _launch_spec_path, _load_launch_specs, size_text, _remember_launch_spec, req400,
    RUN_MAX_TOTAL_BYTES, _RUN_SCHEMA)
from .kernel_source import (  # noqa: F401
    _ART_FACTS, artifact_function_names, source_base_name, cubin_function_names,
    declares_extern_shared, _instance_symbol, kernel_region, kernel_region_parts,
    kernel_region_text, launch_spec_key, _mangled_function_name, _needs_2d_block,
    needs_dynamic_smem, no_trace_source, pick_trace_kernel, read_source_text,
    region_needs_2d_block, source_kernel_candidates, TemplateDefs, kernel_definition,
    build_unit)
from .gpu import (  # noqa: F401
    arch_accepts, cubin_arch, gpu_for_arch, _gpu_for_cubin, in_tree_sm_arch,
    literal_grid_value, name_the_pin, num_sms_for, _preflight_hint, preflight_refusal,
    _resolve_symbolic_grid, validated_gpu_type, where_block, _worker_grid_symbols)
from .inputs import (  # noqa: F401
    alloc_total_bytes, apply_sm_side, _dispatch_probe,
    normalize_arg_keys, page_side_in_effective, parse_fill, resolve_inputs,
    sm_side_in_effective, total_alloc_refusal)
from .readback import (  # noqa: F401
    _apply_head_readback, _apply_outputs_only, _compare_capture_refusal, _HEAD_ELEMS,
    cut_of, cut_to_budget, readback_note, readback_why, resolve_args,
    _RUN_MAX_BUF_ELEMS, _RUN_MAX_GEN_BUF_BYTES, _RUN_MAX_READBACK,
    run_side_payload)
from .verdict import (  # noqa: F401
    attach_output_verdicts, compare_build_note, compare_outputs, compare_side_labels,
    expected_row, expected_verdict, _first_diffs_from_worker, host_expected_verdict,
    judge_run_pair, judge_run_result, lead_with_sanitizer, _numscope_tier2, _present_buffer_names,
    SWEEP_COMPARE_SEAM, SWEEP_SEAM, _tier2_rows, tier2_wanted)
from .plan_layers import (  # noqa: F401
    _apply_plan_outputs, apply_plan_pack, apply_plan_place, _apply_plan_probes,
    apply_plan_tensor_maps, apply_plan_tol, bind_plan_tensor_maps, _load_expected,
    _mark_plan_not_judged, _PLACES, plan_args_renamed, plan_signature_check,
    _probe_expected_refusal, two_tier_refusal)
from .launch_args import launch_arguments, LaunchArguments, launch_inputs  # noqa: F401
from .records import (  # noqa: F401
    artifact_version_id, load_runs, measured_build, MEASURED_KEYS,
    attach_run_payload, new_run_id, persist_run_record, run_row_persisted)
from .entry import (  # noqa: F401
    apply_plan_param_bytes, built_signature_facts, _find_source, IMPORT_VERBS_LIVE,
    imported_needs_launch, serve_entry_args, role_warning_text, _wire_args)
from .resolve import (  # noqa: F401
    dims_needs_plan, launch_plan_of, launch_plan_reply, LAUNCH_VERBS, LaunchResolution,
    _MAX_TRACE_SMEM, merge_input_layers, normalize_plan_ref, plan_exact_input, PLAN_INFO_KEYS,
    plan_layer, plan_reply_of, _remembered_body, resolve_launch, trace_input_rule,
    _trace_launch_for, _trace_remembered, unresolved_smem_refusal)
from .default_launch import (  # noqa: F401
    default_launch_block, default_launch_warning, hoist_default_launch, note_default_launch,
    _PRE_LAUNCH_STAGES, signal_default_launch, trace_default_launch, warning_first,
    with_noted_default_launch)
from .gates import (  # noqa: F401
    active_patch_id, _build_generation, _early_result_deliverable, gate_base,
    inline_sass_block_count, inline_sass_compiled_out, _inline_sass_store_path,
    _inline_sass_twin_refusal, _judge_base,
    judged_base_bytes, pending_inline_sass_blocks, pending_twin_refusal, _phase_a_snapshot, phase_a_snapshot_mark,
    _PHASE_A_SNAPSHOTS, _promotion_note, recorded_cubin_bytes, release_phase_a_snapshots,
    resolve_marker_twin_pid, unfinished_build_refusal)
from .trace import (  # noqa: F401
    block_kernel_trace_hint, finalize_trace_inputs, long_trace_refusal, op_trace, persist_trace, _trace_backend,
    _TRACE_KEYS, _trace_pack_groups, trace_plan_gpu, trace_split_flags, trace_split_replay, verbatim_whole_retry,
    verify_trace_execution, with_split_replay)
from .prepare import (  # noqa: F401
    acquire_capture_subject, _launch_benchmark, LaunchContext, launch_geometry, _numscope_salt,
    plan_launch_facts, prepare_launch, preview_launch_facts, read_capture_subject, SASSRUN_KEYS,
    _side_launch_view, source_launch_facts)
from .execute import (  # noqa: F401
    complete_launch, _execute_prepared_launch, export_launch, op_sassrun, _record_bench_run,
    run_launch, _sassrun_backend, write_run_h5)

# The serve's op table finds these handlers' key sets at "run:<ATTR>" and trusts only a
# handler of that module (op_schemas.accepted_keys), so they answer as the package.
op_sassrun.__module__ = op_trace.__module__ = __name__
