"""regflow: register freedom and instruction mobility for SASS kernels.

DESIGN.md is the spec and holds the safety argument. Like every tools/ CLI,
regflow is not in pyproject: its modules put tools/stall on sys.path.

  program            kernel loading, probe-attributed InstRegs
  liveness           per-unit live bitsets and reaching-def webs
  rename, budget     the rename engine; the R-register ceiling it targets
  oracle             nvdisasm -plr liveness parser and SASS recovery
  oracle_gate        the liveness superset gate
  pairs, scan        the joint pair/vectorization solver; its candidate scan
  memdeps            memory and side-effect classes and edges
  mobility, mover    within-block mobility; the as-early/as-late cone mover
  movable, noncontrol  schema-derived root allowlists
  depcheck           reaching-def-graph purity checker
  dualpath           dual-path dynamic load combining
  brtargets          compiler-proven BRX/JMX targets
  callret, syscall   leaf-callee footprints; system-routine call summaries
  costmodel          advisory perf ranking of candidate transforms
  regflow_native     libregflow, the Rust twin of the hot passes (default on)
  emit_checks        the checks on an emitted cubin (kerneltools.regflow_emit
                     drives the SASS editor)
  cli                the CLI
"""
from __future__ import annotations

import importlib

_PUBLIC_EXPORTS = {
    # program
    "Program": ("program", "Program"),
    "CLASS_BASE": ("program", "CLASS_BASE"),
    "CLASS_SIZE": ("program", "CLASS_SIZE"),
    "CLASS_ORDER": ("program", "CLASS_ORDER"),
    "R1_UNIT": ("program", "R1_UNIT"),
    "N_UNITS": ("program", "N_UNITS"),
    "ALL_MASK": ("program", "ALL_MASK"),
    "CERTIFIED_CONTROL": ("program", "CERTIFIED_CONTROL"),
    "CERTIFIED_NONCONTROL": ("program", "CERTIFIED_NONCONTROL"),
    "is_hidden_desc_arch": ("program", "is_hidden_desc_arch"),
    "hidden_desc_urs": ("program", "hidden_desc_urs"),
    "hidden_desc_word": ("program", "hidden_desc_word"),
    "name_hidden_desc": ("program", "name_hidden_desc"),
    "kernel_encodings": ("program", "kernel_encodings"),
    "class_of": ("program", "class_of"),
    "name_of": ("program", "name_of"),
    "names_of": ("program", "names_of"),
    "unit_of": ("program", "unit_of"),
    "units_of": ("program", "units_of"),
    "load_pool": ("program", "load_pool"),
    "select_kernel": ("program", "select_kernel"),
    "from_pool": ("program", "from_pool"),
    "from_sass": ("program", "from_sass"),
    # liveness
    "Liveness": ("liveness", "Liveness"),
    "LiveNames": ("liveness", "LiveNames"),
    "Webs": ("liveness", "Webs"),
    "live_in_names": ("liveness", "live_in_names"),
    # rename
    "KernelAnalysis": ("rename", "KernelAnalysis"),
    # mobility
    "MobilityAnalysis": ("mobility", "MobilityAnalysis"),
    "request_move": ("mobility", "request_move"),
    # pairs
    "merge_loads": ("pairs", "merge_loads"),
    "pair_ffma2": ("pairs", "pair_ffma2"),
    "window_query": ("pairs", "window_query"),
    # regflow_native
    "Unusable": ("regflow_native", "Unusable"),
    # dualpath
    "build_rows": ("dualpath", "build_rows"),
    "checked_plan": ("dualpath", "checked_plan"),
    "parse_cubin": ("dualpath", "parse_cubin"),
    "plan_dual_path": ("dualpath", "plan_dual_path"),
    "ptxas_program": ("dualpath", "ptxas_program"),
    "refuse": ("dualpath", "refuse"),
    "schedule_plan": ("dualpath", "schedule_plan"),
    "verify_barriers_gate": ("dualpath", "verify_barriers_gate"),
    "verify_interim_listing": ("dualpath", "verify_interim_listing"),
    # emit_checks
    "assert_ctrl_legal": ("emit_checks", "assert_ctrl_legal"),
    "check_dup_text_signatures": ("emit_checks", "check_dup_text_signatures"),
    "extract_sass": ("emit_checks", "extract_sass"),
    "norm": ("emit_checks", "norm"),
    "packed_stalls_yields": ("emit_checks", "packed_stalls_yields"),
    "plan_packed_his": ("emit_checks", "plan_packed_his"),
    "refuse_indirect_rows": ("emit_checks", "refuse_indirect_rows"),
    "repin_labels": ("emit_checks", "repin_labels"),
    "strip_reuse_row": ("emit_checks", "strip_reuse_row"),
    "strip_reuse_text": ("emit_checks", "strip_reuse_text"),
    "texts_match": ("emit_checks", "texts_match"),
    "validate_rewrites": ("emit_checks", "validate_rewrites"),
    "verify_encoded_ctrl": ("emit_checks", "verify_encoded_ctrl"),
    "verify_encoded_targets": ("emit_checks", "verify_encoded_targets"),
    # costmodel
    "FIXUP_PATH_FREQ_DEFAULT": ("costmodel", "FIXUP_PATH_FREQ_DEFAULT"),
    "effective_branchy_stall_delta": ("costmodel", "effective_branchy_stall_delta"),
    "score_traffic": ("costmodel", "score_traffic"),
    # cli
    "cli_query": ("cli", "query"),
}

__all__ = sorted(_PUBLIC_EXPORTS)


def __getattr__(name: str):
    spec = _PUBLIC_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = importlib.import_module("." + mod_name, __name__)
    return getattr(mod, attr)
