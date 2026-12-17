"""sass_sched: SASS control-word scheduling as a library.

Fills the control fields ptxas emits and nvdisasm hides (stall, yield and, on
request, scoreboard barriers). Barrier generation fails closed: trust a plan
only when ``KernelSchedule.barrier_hazards`` is empty. README.md has the module
map, quickstart, bundle layout and knobs; ../STATUS.md the accuracy numbers.
"""

import os
import sys

# The package imports its tools/stall siblings, so put them on sys.path.
_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOLS = os.path.dirname(_HERE)
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from .api import (  # noqa: E402
    __version__,
    ArtifactBundle,
    Hazard,
    KernelSchedule,
    InstrModeDiff,
    LADDER_TIERS,
    ModeDiff,
    PartialFillResult,
    FillReport,
    Scheduler,
    fill_cubin,
    diagnostic_scope,
    ladder_pins,
    strip_barrier_bits,
    may_branch,
    fastload_ready,
)
from .barriers import BarrierPlan, generate_barriers  # noqa: E402
try:  # the barriers import and plan v1 without the CFG module (test_barrier_merge)
    from .cfg import given_traps, jump_table_landings  # noqa: E402
except ImportError:
    pass
from .loader import (Unavailable, adopt, bundle_problem, engines, is_warm, load,  # noqa: E402
                     prewarm, resident)
from .posture import fork_locks, kept_answer_key, share_scope  # noqa: E402
from .rowrw import bake_row_evidence, row_evidence_pending, row_rw  # noqa: E402
from .rowrw import forget_readers as forget_row_readers  # noqa: E402
from unsafe_rows import Grant  # noqa: E402  (unsafe_measured's capability)
# a patch's fill: the stall repair's work budget and its refusal
from repair_parts import RepairBudgetExceeded  # noqa: E402
from repair_parts import walk_budget as repair_walk_budget  # noqa: E402
from repair_parts import walk_state as repair_walk_state  # noqa: E402
from repair_parts import optional_attempt as repair_optional_attempt  # noqa: E402

# The tools/stall names other units read, so that none imports a flat module of this folder by its
# bare name (catalogue 12.13). Each resolves on every read, so a caller sees the module's current
# attribute, as an import of the module would; an attribute of None names the module itself. A caller
# that needs another one adds it here. A test patches the source module, never these names, so setting
# one refuses (_Door): monkeypatch's undo would leave a stale copy here that hides the source.
_DOOR = {
    "KeptAnswerDiffers": ("barrier_flow", "KeptAnswerDiffers"),
    "bundle_pins": ("bundle_pins", None),
    "census_arches": ("hardware_timing", "census_arches"),
    "contract_floors": ("contract_guard", "contract_floors"),
    "contract_refresh": ("contract_guard", "contract_refresh"),
    "contract_violations": ("contract_guard", "contract_violations"),
    "floor_memo": ("floor_memo", None),
    "full_sig": ("mine_floors_strict", "full_sig"),
    "load_unsafe_rows": ("unsafe_rows", "load_rows"),
    "positions_path": ("verify_schedule", "positions_path"),
    "artifact_aliases": ("artifact_io", "alias_paths"),
    "resolve_artifact": ("artifact_io", "resolve"),
    "rw_schemas_root": ("sass_rw", "schemas_root"),
    "silicon_rules_data": ("silicon_rules", "data"),
    "slices_only": ("floor_shards", "slices_only"),
    "timing_module": ("verify_schedule", "timing_module"),
    "unsafe_explains": ("unsafe_rows", "explains"),
    "yield_hard_rule": ("yield_predict", "hard_rule"),
}


def __getattr__(name):
    if name not in _DOOR:
        raise AttributeError(f"module 'sass_sched' has no attribute {name!r}")
    module, attr = _DOOR[name]
    import importlib
    module = importlib.import_module(module)
    return module if attr is None else getattr(module, attr)


class _Door(type(sys)):
    def __setattr__(self, name, value):
        if name in _DOOR:
            module, attr = _DOOR[name]
            raise AttributeError(f"sass_sched.{name} is read from {module}"
                                 f"{'' if attr is None else '.' + attr} on every use: patch that "
                                 "instead, because a value set here would outlive its undo")
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Door


def native_walk_counts() -> dict[str, dict[str, int]]:
    """Process totals of native answers and refusals for the editor.

    A completed round counts as a repair answer. A refusal starting the
    handle or running a round sends the remaining work to Python. Compare
    snapshots in an isolated worker, since a child has its own counters.
    The timing count covers ordinary kernel checks. Focused deletion
    junction probes have a separate path.
    """
    import cfgwalk_native
    import sassrw_native
    import stallwalk_native

    def totals(site):
        return {"answered": site.get("answered", 0), "refused": site.get("refused", 0)}

    sites = stallwalk_native.STATS.sites
    repair = totals(sites.get("repair_schedule:round", {}))
    repair["refused"] += sites.get("repair_schedule", {}).get("refused", 0)
    # A row outside the port's domain and a failed native call both go
    # back to Python. Only the former is an expected handoff.
    stats = sassrw_native.STATS
    rows = stats.sites.get("classify", {}).copy()
    classify = totals(rows)
    classify["handoffs"] = sum(
        n for key, n in rows.items()
        if key.startswith("refused: ") and stats.expected_refusal(key.removeprefix("refused: ")))
    return {
        "classify": classify,
        "repair_round": repair,
        "verify_kernel": totals(sites.get("verify_kernel", {})),
        "verify_barriers": totals(cfgwalk_native.STATS),
    }


def native_libs() -> list:
    """[(name, path)] of the native libraries the scheduler loads, whether or not a file is there
    yet: the native walks' three, and the Rust scheduler's, which it loads unless SASS_SCHED_RS=0.
    kerneltools' verdict identity hashes each by content. The Rust scheduler's is listed whatever
    the switch says, so that the identity never has to know the switch's default, and a rebuilt
    library can never leave an older verified record standing."""
    import cfgwalk_native
    import sassrw_native
    import sched_rs_bridge
    import stallwalk_native
    return [("libstallwalk", stallwalk_native.LIB.path()), ("libcfgwalk", cfgwalk_native.lib_path()),
            ("libsassrw", sassrw_native.lib_path()), ("libsass_sched_rs", sched_rs_bridge.library_path())]


__all__ = [
    "__version__",
    "ArtifactBundle",
    "Hazard",
    "KernelSchedule",
    "InstrModeDiff",
    "LADDER_TIERS",
    "ModeDiff",
    "PartialFillResult",
    "FillReport",
    "Scheduler",
    "fill_cubin",
    "diagnostic_scope",
    "ladder_pins",
    "strip_barrier_bits",
    "may_branch",
    "fastload_ready",
    "BarrierPlan",
    "generate_barriers",
    "given_traps",
    "jump_table_landings",
    "row_rw",
    "row_evidence_pending",
    "bake_row_evidence",
    "forget_row_readers",
    "share_scope",
    "kept_answer_key",
    "fork_locks",
    "KeptAnswerDiffers",
    "Grant",
    "RepairBudgetExceeded",
    "repair_walk_budget",
    "repair_walk_state",
    "repair_optional_attempt",
    "bundle_pins",
    "census_arches",
    "contract_floors",
    "contract_refresh",
    "contract_violations",
    "floor_memo",
    "full_sig",
    "native_libs",
    "native_walk_counts",
    "positions_path",
    "artifact_aliases",
    "resolve_artifact",
    "rw_schemas_root",
    "silicon_rules_data",
    "slices_only",
    "timing_module",
    "unsafe_explains",
    "load_unsafe_rows",
    "yield_hard_rule",
    "Unavailable",
    "bundle_problem",
    "engines",
    "is_warm",
    "load",
    "prewarm",
    "resident",
]
if "given_traps" not in globals():  # no CFG module: export only what imported
    __all__ = [n for n in __all__ if n not in ("given_traps", "jump_table_landings")]
