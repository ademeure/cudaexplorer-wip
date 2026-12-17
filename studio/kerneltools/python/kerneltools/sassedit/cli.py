"""The sass_workflow command line: options, `batch`, `sched-baseline`, the
parser and main()."""
from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import sys
from pathlib import Path
from kerneltools.sassedit import session as _session
from rsi_core import ctrl as _ctrl


CLI_DESCRIPTION = (
    "QuickRunCUDA SASS project workflow. QRC handles bundles, guards, recipes, "
    "whole-cubin import/export, apply, and redump; sass_isa handles "
    "instruction decode/encode."
)

# the 9 public workflow verbs; `kbox sass` also carries edit_cli's 14 cubin-edit verbs
WORKFLOW_PUBLIC_COMMANDS = (
    "locate", "schema-check", "dump", "status", "edit", "apply-project", "export-cubins",
    "import-cubins", "batch",
)
EDIT_COMMANDS = ("info", "disasm", "analyze", "diff", "cost", "lookup", "control", "text",
                 "asm", "insert", "delete", "text-edit", "reschedule", "ab")
PUBLIC_COMMANDS = WORKFLOW_PUBLIC_COMMANDS + EDIT_COMMANDS
ALL_COMMANDS = (
    "locate", "schema-check", "dump", "session-info", "apply", "apply-redump", "project-plan",
    "apply-project", "verify-applied", "validate", "changes", "status", "list", "list-cubins",
    "export-cubins", "inspect-cubin", "decompile-bin", "decompile-all", "verify-workspace", "edit",
    "assemble-all", "decompile-dump", "install-bin", "install-cubin", "import-cubins",
    "assemble-text", "dehumanize-text", "insert-sass", "replace-sass", "delete-sass",
    "retarget-branches", "batch", "sched-baseline",
) + EDIT_COMMANDS
COMMAND_HELP = {
    "locate": "show selected local toolchain paths, hashes, and capability probes",
    "schema-check": "validate required sass_isa schema capabilities",
    "dump": "create a project bundle from a cubin, fatbin, or host binary",
    "status": "report project state, conflicts, and optional workspace verification",
    "edit": "apply a guarded JSON recipe to workspace SASS sources",
    "apply-project": "assemble, apply, redump, and byte-verify a project bundle",
    "export-cubins": "export every cubin payload from a project for external editing",
    "import-cubins": "stage externally edited cubins back into a project bundle",
    "batch": "run a list of workflow commands in ONE process, sharing the caches",
    "sched-baseline": ("the scheduler-of-record's drift on an untouched program: "
                       "every row pinned, the wait bits it adds per row (one "
                       "sched-baseline@1 JSON line)"),
    "session-info": "compare recorded and current workflow/toolchain fingerprints",
    "apply": "low-level apply of staged dump changes without an automatic redump",
    "apply-redump": "low-level apply plus explicit redump byte checks",
    "verify-applied": ("run the verification an `apply-project --defer-verify` "
                       "staged: re-dump the applied output, byte-verify it "
                       "against the staged expectations, and oracle-gate the "
                       "bytes"),
    "project-plan": "non-mutating final apply-project preview",
    "validate": "low-level staged dump validation before apply",
    "changes": "low-level staged dump change report",
    "list": "low-level kernel listing from a dump manifest",
    "list-cubins": "low-level cubin-slot listing from a dump manifest",
    "inspect-cubin": "inspect raw replacement cubin metadata",
    "decompile-bin": "low-level single-kernel JSONL export through sass_isa",
    "decompile-all": "low-level workspace source generation for an existing dump",
    "verify-workspace": "verify workspace sources and dry assembly plans",
    "assemble-all": "assemble changed workspace sources into staged .bin/.map files",
    "decompile-dump": "low-level one-kernel export from a dump directory",
    "install-bin": "stage one externally assembled kernel body",
    "install-cubin": "stage one whole-cubin replacement",
    "assemble-text": "assemble one JSONL kernel source to bytes and a provenance map",
    "dehumanize-text": "convert the temporary human .hsass view back to JSONL",
    "insert-sass": (
        "low-level JSONL instruction insertion helper (without explicit "
        "--stall/--wait/--wrbar/--rdbar flags the inserted rows are marked "
        "SCHED and apply-project regenerates their control words via sass_sched)"
    ),
    "replace-sass": "low-level JSONL instruction replacement helper",
    "delete-sass": "low-level JSONL instruction deletion helper",
    "retarget-branches": "low-level branch/label retargeting helper",
}


def add_control_options(parser: argparse.ArgumentParser) -> None:
    control = parser.add_argument_group(
        "control-word options",
        "explicit scheduling fields; any of --stall/--wait/--wrbar/--rdbar pins the "
        "row and opts it out of apply-project's sass_sched rescheduling",
    )
    control.add_argument("--stall", type=lambda x: int(x, 0), help="stall count (cycles, 0-15)")
    control.add_argument("--yield-flag", type=lambda x: int(x, 0), dest="yield_flag",
                         help="RAW yield bit (0/1): 1 = keep issuing, 0 = the warp may yield "
                              "(a span's Y); alone, it does not pin scheduling")
    control.add_argument("--wrbar", type=lambda x: int(x, 0), help="write scoreboard to SET (0-5; 7 = none)")
    control.add_argument("--rdbar", type=lambda x: int(x, 0), help="read scoreboard to SET (0-5; 7 = none)")
    control.add_argument("--wait", type=lambda x: int(x, 0), help="scoreboard wait mask (6 bits)")


def sched_spelling(allowed=None, where="--sched-mode"):
    """An argparse ``type`` for a scheduling preset: it refuses a spelling this package does not run
    (``allowed``: the canonical spellings this flag takes, default every one) and keeps the spelling as
    typed, so the result can say which old name was used."""
    def check(value: str) -> str:
        try:
            spelled = _sched.parse_mode(value, where=where)
            if allowed is not None and spelled.spelling not in allowed:
                raise ValueError("%r is not offered by %s: want one of %s"
                                 % (value, where, ", ".join(allowed)))
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
        return value.strip()
    check.__name__ = "preset"  # argparse names the type in its error
    return check


def add_sched_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group(
        "scheduling options",
        "how SCHED-marked rows get their control words from the scheduler-of-record (sass_sched)",
    )
    group.add_argument(
        "--sched-max-tier",
        dest="sched_max_tier",
        choices=_sched.SCHED_LADDER_TIERS,
        default=None,
        help="cap the reschedule ladder at this tier (default: the full ladder "
             + " -> ".join(_sched.SCHED_LADDER_TIERS)
             + "); minimal-pin keeps every untouched row's scoreboard SETs, the "
             "deeper tiers regenerate them kernel-wide",
    )
    group.add_argument(
        "--sched-min-tier",
        dest="sched_min_tier",
        choices=_sched.SCHED_LADDER_TIERS,
        default=None,
        help="start the reschedule ladder at this tier instead of "
             "minimal-pin. The ladder stops at the first tier that verifies, "
             "and minimal-pin nearly always does, so this is how you ASK for "
             "kernel-wide scoreboard SETs rather than accept them only as a "
             "fallback. Rows with explicit control words stay pinned in every "
             "tier",
    )
    group.add_argument(
        "--sched-prune-stale",
        dest="sched_prune_stale",
        action="store_true",
        help="drop a SCHED row's planned wait bit when every event it "
             "waits for is already retired by an earlier wait on that "
             "index on every path (it would only drain a newer event); "
             "untouched and pinned rows keep every bit, and a tier the "
             "pruned fill fails is retried without it (sass_sched "
             "fill_ladder prune_stale)",
    )
    group.add_argument(
        "--sched-merge-opt",
        dest="sched_merge_opt",
        action="store_true",
        help="under index pressure, merge a SCHED row's scoreboard event "
             "onto the live index whose pending wait comes at or after "
             "its own (a store nothing waits on onto one no wait is "
             "pending on) instead of the lowest index of its kind; pinned "
             "rows keep their SETs (sass_sched fill_ladder merge_opt, the "
             "'merge' optimizer)",
    )
    group.add_argument(
        "--sched-vouch-inserted-windows",
        dest="sched_vouch_inserted_windows",
        action="store_true",
        help="for a caller that owns control-flow identity (ktime): vouch for "
             "an unscoreboarded S4 (WAR) floor-met or held window of the reference's "
             "own rows that only INSERTED clock/uniform-move rows lengthen "
             "(sass_sched fill_ladder inserted_windows)",
    )
    group.add_argument(
        "--sched-allow-fence-reorder",
        dest="sched_allow_fence_reorder",
        action="store_true",
        help="ship a hand REORDER that moves a kept row across a fence "
             "(sass_sched.fast.row_fences: a control, sync or state row such "
             "as USETMAXREG, a clock read, a branch landing), which is "
             "refused by default: no floor or scoreboard gate sees what such "
             "a move changes. The output is stamped: a 'fence-reorder-"
             "allowed:' line and the fence_reorder_allowed session fact",
    )
    group.add_argument(
        "--sched-waive-pristine",
        dest="sched_waive_pristine",
        action="store_true",
        help="for a caller that owns the proof that the pre-edit kernel is "
             "unedited compiler output (ktime, from source it compiled): "
             "waive a verifier hazard that the PRE-EDIT program also has "
             "(same class, register and rows), when the edit covers it no "
             "worse (rsi_core.pristine_waiver). Each waived pair is a "
             "'sched-waived:' line; a structural unknown is never waived",
    )
    group.add_argument(
        "--sched-waive-pristine-floors",
        dest="sched_waive_pristine_floors",
        action="store_true",
        help="--sched-waive-pristine, and the fixed-latency floor records "
             "too (a RAW/WAW/WAR whose producer takes no scoreboard: "
             "ptxas's own pair below the scheduler's floor), with a "
             "function's CALL/RET and jump tables read through the landings "
             "the scheduler's CFG proves. For a caller whose pre-edit "
             "kernel is compiler output and that reads the 'sched-waived:' "
             "lines (inline SASS)",
    )
    # inline SASS always passes this (inline_sass/patch.py) and no request reaches it; a text edit passes it
    # only for its second try under conservative_edits on a serve's own compile (textedit_cubin's
    # input_compiled), so every other text edit keeps its gate (core/README.md, "Accepting the compiler's
    # own pairs")
    group.add_argument("--sched-accept-pristine-pairs", dest="sched_accept_pristine_pairs",
                       action="store_true", help=argparse.SUPPRESS)
    # ktime's schedule "force" alone passes this: when no tier proves, a minimal-pin fill whose
    # every blocker is a pair of the compiler's own rows ships unproven, on a 'sched-forced:' line, and
    # the build is never recorded verified
    group.add_argument("--sched-force-unproven", dest="sched_force_unproven",
                       action="store_true", help=argparse.SUPPRESS)
    # ktime's schedule "repair" and "reschedule" alone pass this: a row a recipe freed with
    # schedule: true keeps its stall as the floor the fill may raise but never lower, because exact
    # mode checks no latency floor (sass_sched fill_ladder stall_floor)
    group.add_argument("--sched-freed-stall-floor", dest="sched_freed_stall_floor",
                       action="store_true", help=argparse.SUPPRESS)
    # every apply-project of a SASS edit a person or agent writes tries the kept-words record first, which
    # keeps ptxas's word on every row the edit does not touch (kept_words.py). The instrumenters (ktime, SASS Trace,
    # inline SASS, regflow) pass this and run today's record (ruling)
    group.add_argument("--no-sched-kept-words", dest="sched_kept_words", default=True,
                       action="store_false", help=argparse.SUPPRESS)
    # Accepted and ignored. Before d83fe8eeba the instrumenters named themselves here for a stopgap that
    # refused every sm_80 reschedule, which that commit reverted. The flag stays so that a caller from a
    # release before it keeps working through a hot update; delete it once no deployed release passes it.
    group.add_argument("--sched-instrumenter", metavar="NAME", default=argparse.SUPPRESS,
                       help=argparse.SUPPRESS)
    group.add_argument(
        "--sched-inserted-stores-private",
        dest="sched_inserted_stores_private",
        action="store_true",
        help="with --sched-waive-pristine: the caller proves every inserted "
             "store writes memory no kernel row reads (ktime: its record "
             "buffer and its shared-memory ring), so the waiver's guard rule "
             "does not count a value only an inserted store reads as live "
             "(rsi_core.pristine_waiver Program.inserted_stores_private). "
             "Never for inline SASS: its blocks may store to the kernel's "
             "memory",
    )
    group.add_argument(
        "--sched-mode",
        dest="sched_mode",
        type=sched_spelling(),
        default=None,
        metavar="PRESET",
        help="scheduling preset (rsi_core.sched_presets): nvidia_mimicry (the default: "
             "NVIDIA's predicted spacing plus the raise-only evidence floor walk), "
             "conservative (never tighter than NVIDIA's observed spacing), exact (best "
             "ptxas match, no floor layer; can under-stall a pair ptxas never emitted), or "
             "the lowerings hardware and nvidia_mimicry+rows, which need the grant "
             "kerneltools.sassedit.run(..., unsafe_measured=) carries (an inline-SASS "
             "build, or one text-edit or insert that names it) and refuse from this CLI. "
             "The old names (exact_safe, unsafe_measured) still work. Unset: "
             "KG_SCHED_DEFAULT, then nvidia_mimicry",
    )


def add_defuse_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--strict-defuse",
        dest="strict_defuse",
        action="store_true",
        help="fail (instead of warn) when the static def-use safety check finds an inserted "
             "row reading a register with no reaching def, or an implicit wide-dest clobber "
             "of a value pristine code still reads",
    )


def add_allow_undecoded_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-undecoded", action="store_true",
        help="allow exact-byte undecoded rows when sass_isa cannot route/decode an original instruction",
    )


def add_preflight_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--skip-map-identity-check", action="store_true",
        help="bypass qrc map source-identity preflight; intended only for low-level parser/debug workflows",
    )
    parser.add_argument(
        "--skip-map-syntax-check", action="store_true",
        help="bypass qrc map grammar preflight and let cuda-edit parse maps directly",
    )
    parser.add_argument(
        "--skip-indirect-branch-safety-check",
        action="store_true",
        help="bypass the indirect-branch preflight (a surviving BRX/JMX whose jump-table target the map deletes); "
        "cuda-edit apply regenerates .nv.constant2 for moved targets and still refuses what it cannot",
    )


def add_manifest_expectation_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--expect-cubins", type=int,
        help="fail unless the dump manifest has exactly this many cubins",
    )
    parser.add_argument(
        "--expect-kernels", type=int,
        help="fail unless the dump manifest has exactly this many kernels",
    )
    parser.add_argument(
        "--expect-kernel-names",
        help="fail unless the dump manifest kernel names exactly match this comma-separated multiset; use '-' for none",
    )


def add_change_expectation_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fail-if-empty", action="store_true", help="fail unless at least one cubin or kernel changed")
    parser.add_argument(
        "--expect-changed-cubins",
        help="fail unless changed whole-cubin ids exactly match this comma-separated list; use '-' for none",
    )
    parser.add_argument(
        "--expect-changed-kernels",
        help="fail unless changed kernel ids exactly match this comma-separated list of CUBIN_DIR:KERNEL; use '-' for none",
    )


def add_redump_expectation_options(parser: argparse.ArgumentParser, *, planning: bool = False) -> None:
    detail = (
        "include and validate an explicit post-apply redump {kind} expectation in the plan"
        if planning
        else "after dumping the applied artifact, require the redumped {kind} to match PATH exactly"
    )
    parser.add_argument(
        "--expect-redump-cubin", action="append", default=[], metavar="CUBIN_DIR=PATH",
        help=detail.format(kind="cubin_dir/cubin.cubin"),
    )
    parser.add_argument(
        "--expect-redump-kernel", action="append", default=[], metavar="[CUBIN_DIR:]KERNEL=PATH",
        help=detail.format(kind="kernel body"),
    )


def add_session_preflight_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--require-session-match", action="store_true",
        help=f"fail unless {_common.WORKFLOW_LOCK_NAME} matches the current wrapper and dependency fingerprints",
    )


def add_timing_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--timings", action="store_true", help="include per-phase runtime timings")


def _command_metavar(show_all: bool) -> str:
    commands = ALL_COMMANDS if show_all else (*PUBLIC_COMMANDS, "...")
    return "{" + ",".join(commands) + "}"


def _command_help(name: str, show_all: bool) -> str | None:
    if name in PUBLIC_COMMANDS or show_all:
        return COMMAND_HELP.get(name, "low-level debug/test command")
    return None


BATCH_PLAN_FORMAT = "kbox-sass-workflow-batch-v1"
BATCH_REPORT_FORMAT = "kbox-sass-workflow-batch-report-v1"


def _refuse(message: str) -> int:
    _session.note_error(ValueError(message))
    _session.emit(message, file=sys.stderr)
    return 1


def cmd_batch(args: argparse.Namespace) -> int:
    """Run several workflow commands in one process, each parsed and dispatched exactly as the CLI does,
    sharing the per-process costs (schema load, assembler server, capability report, program memos).
    The plan: `{"format": "kbox-sass-workflow-batch-v1", "steps": [{"args": [...], "what": ...}]}`. The
    report keeps each step's stdout, stderr and return code; `--report PATH` writes it to a file, since
    a step's cuda-edit child writes to stdout too. A failing step stops the batch unless
    `"stop_on_error": false`; the return code is the first non-zero one."""
    plan_path = Path(args.plan)
    try:
        plan = json.loads(plan_path.read_text())
    except (OSError, ValueError) as exc:
        return _refuse(f"error: {plan_path}: {exc}")
    try:
        report_obj = run_batch_plan(plan, str(plan_path))
    except ValueError as exc:
        return _refuse(f"error: {exc}")
    if args.report:
        _session.note_json(report_obj)
        Path(args.report).write_text(json.dumps(report_obj) + "\n")
    else:
        _common.emit_json(report_obj)
        if report_obj["returncode"]:
            _session.note_error(ValueError(json.dumps(report_obj)))
    return int(report_obj["returncode"])


SCHED_BASELINE_TAG = "sched-baseline@1"


def cmd_sched_baseline(args: argparse.Namespace) -> int:
    """The scheduler of record's drift on an untouched program: fill with every row pinned, in
    ``--sched-mode``, and report the wait bits the engine adds per row (other changed rows under
    ``other``). Input ``{"arch", "texts", "his", "addrs"}`` (a file or ``-``), plus optional
    ``"landings"`` ({BRX address: [targets]}; without them every BRX stays unresolved). Output: one line
    ``sched-baseline@1 {"ok", "gain": {row: bits}, "other": [rows]}`` (+ ``"why"`` when not ok).
    KernelScope's ktime identity gate reads it (KTIME_PLAN.md D7 gate 2). The texts are nvdisasm's
    rows with their labels made pcs, as ktime's baseline_gain sends them, so an LEPC's literal is the
    pc it names (sched.NVDISASM_LEPC)."""
    try:
        if args.input == "-":
            d = json.load(sys.stdin)
        else:
            with open(args.input, encoding="utf-8") as f:
                d = json.load(f)
        arch = str(d["arch"])
        texts = [str(t) for t in d["texts"]]
        his = [int(h) for h in d["his"]]
        addrs = [int(a) for a in d["addrs"]]
        landings = {int(b): tuple(int(t) for t in ts) for b, ts in (d.get("landings") or {}).items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return _refuse(f"error: sched-baseline input: {exc}")
    n = len(texts)
    if not n or len(his) != n or len(addrs) != n:
        return _refuse("error: sched-baseline input: texts, his and addrs must be "
                       "non-empty and equal in length")
    try:
        engine = _sched.load_sched_engine(arch, args.sched_mode)
        with _sched._ENGINE_LOCK, _sched.jump_table_landings_for_texts(landings, texts):
            # the untouched program is its own reference, as in apply-project's minimal-pin tier: without
            # it the exact model refused the compiler's own windows (verify_barriers S1/S4: llm.c
            # fused_classifier_kernel4, dsv4 synth_chain fp8). In exact mode it changes only
            # the O6 verdict.
            result = engine.fill_partial(texts, his, addrs,
                                         stall_pin=[True] * n, bar_pin=[True] * n,
                                         reference=(texts, his, addrs),
                                         **_sched._lepc_kw(engine, "fill_partial",
                                                           spelling=_sched.NVDISASM_LEPC))
            new = [int(h) for h in result.packed_his(list(his))]
    except ValueError as exc:
        return _refuse(f"error: {exc}")
    wait_mask = _ctrl.field_mask("wait", hi=True)
    gain: dict[str, int] = {}
    other: list[int] = []
    for i in range(n):
        if new[i] == his[i]:
            continue
        w0 = _ctrl.get(his[i], "wait", hi=True)
        w1 = _ctrl.get(new[i], "wait", hi=True)
        if (his[i] & ~wait_mask) == (new[i] & ~wait_mask) and not (w0 & ~w1):
            gain[str(i)] = w1 & ~w0
        else:
            other.append(i)
    out: dict[str, object] = {"ok": bool(result.ok), "gain": gain, "other": other}
    if not result.ok:
        # rendered against these rows, so a refusing caller can say why
        out["why"] = ([inf.render(texts)
                       for inf in result.infeasibilities[:16]]
                      + [str(v) for v in result.pin_violations[:8]])
    _session.emit(SCHED_BASELINE_TAG + " " + json.dumps(out))
    return 0


def run_batch_plan(plan: object, plan_path: str = "<plan>") -> dict[str, object]:
    """Run a ``kbox-sass-workflow-batch-v1`` plan in this process -> the batch report dict; ``cmd_batch``
    and the resident worker both call it. A malformed plan raises ValueError naming the step."""
    if not isinstance(plan, dict) or plan.get("format") != BATCH_PLAN_FORMAT:
        raise ValueError(f"{plan_path}: not a {BATCH_PLAN_FORMAT} plan")
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{plan_path}: plan has no steps")
    stop_on_error = plan.get("stop_on_error", True)
    # a resident worker serves every client: the plan says whose nvdisasm slot line holds for its steps
    prio = plan.get("nvdisasm_priority")
    if prio is not None and prio not in ("interactive", "background"):
        raise ValueError(f"{plan_path}: nvdisasm_priority must be "
                         f"'interactive' or 'background', not {prio!r}")
    # and whether its steps may fork speculations (fair forks): ``speculate`` False forbids it, and
    # ``fork_gate`` names the serve's gate file, asked at every fork (rsi_core.speculate.carrier). They
    # add to the words already in force, so a nested batch that names neither keeps its outer batch's
    spec = plan.get("speculate")
    if spec is not None and not isinstance(spec, bool):
        raise ValueError(f"{plan_path}: speculate must be true or false, not {spec!r}")
    gate = plan.get("fork_gate")
    if gate is not None and not (isinstance(gate, str) and os.path.isabs(gate)):
        raise ValueError(f"{plan_path}: fork_gate must be a gate file's absolute path, not {gate!r}")
    # the file the batch names each step in as it starts it, so its caller can say where a long batch is
    progress = plan.get("progress")
    if progress is not None and not (isinstance(progress, str) and os.path.isabs(progress)):
        raise ValueError(f"{plan_path}: progress must be a file's absolute path, not {progress!r}")
    from rsi_core import serve_mode
    from rsi_core import speculate as _speculate
    local = plan.get("local_memo")
    local_scope = contextlib.nullcontext()
    if local is not None:
        if not isinstance(local, dict) or set(local) != {"directory", "max_bytes"}:
            raise ValueError(f"{plan_path}: local_memo must name directory and max_bytes")
        directory = local["directory"]
        if directory is not None and (not isinstance(directory, str) or not os.path.isabs(directory)):
            raise ValueError(f"{plan_path}: local_memo needs an absolute directory or null")
        current = serve_mode.local_memo_owner()
        if current is not None and directory != current[0]:
            raise ValueError(f"{plan_path}: local_memo cannot leave its current owner")
        budget = local["max_bytes"]
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError(f"{plan_path}: local_memo needs a nonnegative byte budget")
        if current is not None and budget > current[1]:
            raise ValueError(f"{plan_path}: local_memo cannot increase its current budget")
        local_scope = serve_mode.local_memo_scope(directory, budget)
    # the batch is one request's work: a request that keeps nothing memoizes the scheduler's
    # answers for the batch only, and its Session ends with the batch
    with local_scope, _session.request_batch(), \
            _speculate.allow(spec, _speculate.gate_admit(gate) if gate else None), \
            _nvdisasm_priority(prio), _peak_tree_rss() as peak:
        # progress only when the plan asks for it: the seam keeps its three arguments for every other plan
        report = _run_batch_steps(steps, plan_path, stop_on_error,
                                  **({"progress": progress} if progress else {}))
    if peak[0]:
        # what this batch's process tree held at most: ktime sizes its parallel builds by it
        report["peak_tree_rss_bytes"] = peak[0]
    return report


# How often a batch samples its process tree's resident memory. ktime sizes its parallel builds by
# the peak, so a sample is made cheaper, never rarer.
_TREE_SAMPLE_S = 0.2
# A kept /proc file stays bound to the process or thread it was opened for. Its read fails once that
# process has gone, and then every kept file of the process is let go, but a gone thread's children
# file reads empty with no error. A tid freed and taken again by a new thread of the same process
# would so read as the old one, and so would a pid taken again by a new process whose statm and task
# list were read by name while its leader's children file stayed kept. An id comes back only once the
# kernel's pid counter has come round all of pid_max (4,194,304 on the build box) since it was first given, and
# a file a sample does not reach is let go after it, so this needs the old one to go and the new one
# to take its id between two samples (0.2 s apart, plus a sample's own time). Every this many samples
# all the kept files are opened again by name, so a reading low for a reused id lasts at most that
# many samples (5 s plus their own time).
_TREE_REOPEN_EVERY = 25
_OUT_OF_DESCRIPTORS = (errno.EMFILE, errno.ENFILE)
# The read failures that leave a process out of a sample, as main's read by name does: it has gone
# (ENOENT by name, ESRCH through a kept file), or this process may not read it. Any other failure
# (short of descriptors, ENOMEM near the cap, EIO) is no sign the process has gone, so the sample is
# lost rather than read without it.
_COUNTED_OUT = (errno.ENOENT, errno.ESRCH, errno.EACCES, errno.EPERM)


class _TreeRss:
    """Resident bytes of a process and its live descendants, sampled again and again. The /proc
    files a sample reads (each process's statm and task list, each thread's children) stay open for
    the next one and are read again from their start, because opening them by name was most of a
    sample's cost: a 10,056-row kernel's shard build spent 36 s of thread time sampling in 252 s of
    wall, two thirds of it listing threads and opening their children files. A kept file that a
    sample no longer reaches is closed after it. At most min(256, a sixteenth of the open files the
    process may have) stay open; past that a file is read by name, as main reads every one, and
    when a read by name fails for want of descriptors, all the kept files are let go and it is read
    again (see _read), so the sampler's own files never make a process count low. They do come out
    of the process's own limit, so a batch within that many descriptors of its limit runs short
    sooner than on main. A forked speculation child opens its inherited copies again
    (speculate.drop_inherited_fds): one sample's opens a fork. Children come from each thread's
    ``task/<tid>/children``, or, where the kernel has no such file (gVisor), from every process's
    parent pid, and then no file is kept. RSS, not PSS: a shared page counts in every process, so
    the sum errs high."""

    def __init__(self, pid: int, proc: str = "/proc"):
        import resource
        self.pid, self.proc = pid, proc
        self.page = os.sysconf("SC_PAGE_SIZE")
        self.by_parent = not os.path.exists(f"{proc}/{pid}/task/{pid}/children")
        # The parent-pid scan opens a file of every process, and kept files could leave it short,
        # so it keeps none: such a sample reads as main's does.
        self.keep_max = 0 if self.by_parent else min(
            256, resource.getrlimit(resource.RLIMIT_NOFILE)[0] // 16)
        self.fds: dict = {}         # path -> its descriptor, open since an earlier sample
        self.reached: set = set()   # the kept paths this sample has read
        self.samples = 0

    def sample(self) -> int | None:
        """Resident bytes of the tree now, or None when its root cannot be read."""
        self.samples += 1
        if self.samples % _TREE_REOPEN_EVERY == 0:
            self.close()
        self.reached = set()
        parents = _parents(self.proc) if self.by_parent else None
        total, todo, seen = 0, [self.pid], set()
        while todo:
            p = todo.pop()
            if p in seen:
                continue
            seen.add(p)
            fields = (self._read(p, "statm", _read_whole) or "").split()
            if len(fields) < 2 or not fields[1].isdigit():
                if p == self.pid:
                    return None
                continue                # it exited since it was listed
            total += int(fields[1]) * self.page
            if parents is not None:
                todo += parents.get(p, ())
                continue
            for tid in self._read(p, "task", os.listdir, os.O_DIRECTORY) or ():
                kids = (self._read(p, f"task/{tid}/children", _read_whole) or "").split()
                todo += [int(c) for c in kids if c.isdigit()]
        for path in [path for path in self.fds if path not in self.reached]:
            self._close(path)       # its process left the tree, or it exited
        return total

    def close(self) -> None:
        for path in list(self.fds):
            self._close(path)

    def _read(self, p: int, rel: str, read, flags: int = 0):
        """``read`` of ``/proc/<p>/<rel>`` (``read`` takes a descriptor or a path), or None when
        its process or thread has gone or may not be read (_COUNTED_OUT). Three ways, in turn:

        1. the descriptor kept since an earlier sample. One that fails may be bound to a process
           that has gone and whose pid is another's now, or the process may be short of
           descriptors (``os.listdir`` of a descriptor takes a second one), so every kept file of
           ``p`` is let go and the file is read afresh;
        2. a descriptor opened now and kept, while there is room;
        3. the path by name, as main reads it. When even that fails for want of descriptors,
           every kept file is let go and it is read by name once more, holding none, so the
           sampler's own files never make it read less than main does. Any failure but those
           (_COUNTED_OUT) is raised, being no sign that ``p`` has gone: still short of descriptors
           holding none, or ENOMEM near the cap. The caller loses the sample rather than read it
           without ``p``."""
        path = f"{self.proc}/{p}/{rel}"
        fd = self.fds.get(path)
        if fd is not None:                                              # 1. kept
            self.reached.add(path)
            try:
                return read(fd)
            except OSError:
                self._forget(p)
        if len(self.fds) < self.keep_max:                               # 2. opened and kept
            try:
                fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | flags)
            except OSError as e:
                if e.errno in _COUNTED_OUT:
                    return None
            else:
                try:
                    got = read(fd)
                except OSError as e:
                    os.close(fd)
                    if e.errno in _COUNTED_OUT:
                        return None
                else:
                    self.fds[path] = fd
                    self.reached.add(path)
                    return got
        while True:                                                     # 3. by name
            try:
                return read(path)
            except OSError as e:
                if e.errno in _COUNTED_OUT:
                    return None
                if e.errno not in _OUT_OF_DESCRIPTORS or not self.fds:
                    raise           # no sign that p has gone: this sample is lost
            self.close()

    def _forget(self, p: int) -> None:
        """Let go of every kept file of process ``p``, so each is opened by name again."""
        mine = f"{self.proc}/{p}/"
        for path in [path for path in self.fds if path.startswith(mine)]:
            self._close(path)

    def _close(self, path: str) -> None:
        self.reached.discard(path)
        os.close(self.fds.pop(path))


def _read_whole(file) -> str:
    """The file (a descriptor, or a path to open) from its start to its end: a /proc file gives at
    most a page each read, so it is read until a read comes back empty."""
    if isinstance(file, str):
        fd = os.open(file, os.O_RDONLY | os.O_CLOEXEC)
        try:
            return _read_whole(fd)
        finally:
            os.close(fd)
    fd, chunks, offset = file, [], 0
    while True:
        chunk = os.pread(fd, 1 << 16, offset)
        if not chunk:
            return b"".join(chunks).decode()
        chunks.append(chunk)
        offset += len(chunk)


def _tree_rss_bytes(pid: int, proc: str = "/proc") -> int | None:
    """Resident bytes of ``pid`` and its live descendants, or None when ``pid`` cannot be read
    (one :class:`_TreeRss` sample). Raises OSError when this process has no descriptor to spare."""
    tree = _TreeRss(pid, proc)
    try:
        return tree.sample()
    finally:
        tree.close()


def _parents(proc: str) -> dict:
    """{parent pid: [child pids]} from every process's stat. Raises OSError when a stat cannot be
    read for a reason but those that leave a process out (_COUNTED_OUT), such as want of
    descriptors: the sample is lost, rather than that process's subtree left out."""
    out: dict = {}
    for name in os.listdir(proc):
        if name.isdigit():
            try:
                with open(f"{proc}/{name}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            except OSError as e:
                if e.errno not in _COUNTED_OUT:
                    raise
                continue                # it exited since it was listed, or is not ours to read
            except (ValueError, IndexError):
                continue
            out.setdefault(ppid, []).append(int(name))
    return out


@contextlib.contextmanager
def _peak_tree_rss():
    """Sample this process tree's RSS while the block runs; yields a one-item list holding the
    peak in bytes (0: not measured)."""
    import threading
    peak, done = [0], threading.Event()

    def _sample():
        tree = _TreeRss(os.getpid())
        try:
            while True:
                try:
                    got = tree.sample()
                except OSError as e:
                    if e.errno in (errno.ENOENT, errno.ENOTDIR):
                        return      # no /proc to list (not Linux): nothing measured
                    # short of descriptors, or a passing failure (ENOMEM near the cap): that sample
                    # is lost, not every later one
                    got = 0
                if got is None:
                    return              # this process's own statm unreadable: nothing measured
                peak[0] = max(peak[0], got)
                if done.wait(_TREE_SAMPLE_S):
                    return
        finally:
            tree.close()

    sampler = threading.Thread(target=_sample, name="kbox-batch-rss", daemon=True)
    sampler.start()
    try:
        yield peak
    finally:
        done.set()
        sampler.join(1.0)


@contextlib.contextmanager
def _nvdisasm_priority(prio):
    """Set ``NVDISASM_PRIORITY`` to ``prio`` for the block (unchanged when None)."""
    if prio is None:
        yield
        return
    old = os.environ.get("NVDISASM_PRIORITY")
    os.environ["NVDISASM_PRIORITY"] = prio
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("NVDISASM_PRIORITY", None)
        else:
            os.environ["NVDISASM_PRIORITY"] = old


def _run_batch_steps(steps: list, plan_path: str, stop_on_error,
                     progress: str | None = None) -> dict[str, object]:
    results: list[dict[str, object]] = []
    first_failure = 0
    parser = build_parser()
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or not isinstance(step.get("args"), list):
            raise ValueError(f"{plan_path}: step {index} has no args list")
        step_args = [str(item) for item in step["args"]]
        what = str(step.get("what") or " ".join(step_args[:1]))
        if progress:
            try:
                Path(progress).write_text(what)
            except OSError:
                pass  # only a progress line reads it
        from kerneltools.sassedit import service
        result = service.invoke(step_args, parser=parser, errors="batch",
                                unsafe_measured=_session.unsafe_grant())
        code = result.rc
        rec = result
        result = {"index": index, "what": what, "args": step_args,
                  "returncode": code, "stdout": rec.stdout, "stderr": rec.stderr}
        # a failed fill's refusal as data, deduped across tiers (stderr lists each record once per tier)
        if code and rec.facts.get("sched_refusal"):
            result["sched_refusal"] = rec.facts["sched_refusal"]
        # why the jump tables kept no landing, behind an unresolved BRX or BSYNC refusal
        if code and rec.facts.get("landings_refusal"):
            result["landings_refusal"] = list(rec.facts["landings_refusal"])
        results.append(result)
        if code:
            first_failure = first_failure or int(code)
            if stop_on_error:
                break
    return {"format": BATCH_REPORT_FORMAT, "returncode": first_failure, "steps": results}


# tools/kbox.c dispatches to tools/kbox_sass.py; ``python -m kerneltools.sassedit`` is the same parser
PROG = "kbox sass"


class _ArgumentParser(argparse.ArgumentParser):
    """Argument diagnostics belong to the operation that parsed them."""

    def _print_message(self, message, file=None):
        if message:
            _session.emit(message, end="", file=file or sys.stderr)

    def exit(self, status=0, message=None):
        if status and message:
            _session.note_error(ValueError(message.strip()))
        super().exit(status, message)


def build_parser(*, show_all: bool = False, edit_verbs: bool = True) -> argparse.ArgumentParser:
    """The `kbox sass` parser; ``edit_verbs=False`` skips the 14 cubin-edit verbs a workflow verb need
    not pay for."""
    p = _ArgumentParser(
        prog=PROG,
        description=CLI_DESCRIPTION,
        epilog=(
            "Public commands: "
            + ", ".join(PUBLIC_COMMANDS)
            + ". Lower-level debug/test commands remain available by name; "
            + "use --help-all to list them."
        ),
    )
    p.add_argument("--help-all", action="store_true", help="show public and low-level debug/test commands")
    sub = p.add_subparsers(dest="cmd", required=True, metavar=_command_metavar(show_all))

    def add_command(name: str) -> argparse.ArgumentParser:
        help_text = _command_help(name, show_all)
        if help_text is None:
            return sub.add_parser(name)
        return sub.add_parser(name, help=help_text)

    sp = add_command("locate")
    sp.add_argument("--json", action="store_true", help="emit dependency capability metadata as JSON")
    sp.set_defaults(func=_provenance.cmd_locate)

    sp = add_command("schema-check")
    sp.add_argument("--schema", help="schema.json override for this capability probe")
    sp.add_argument("--warn-only", action="store_true", help="print schema capability failures but return success")
    sp.set_defaults(func=_asm.cmd_schema_check)

    sp = add_command("dump")
    sp.add_argument("input", help="cubin, fatbin, or host binary to dump")
    sp.add_argument("dir", help="project bundle directory to create")
    sp.add_argument(
        "--decompile-sass", action="store_true", dest="decompile_sass",
        help=f"write labeled per-kernel .sass.jsonl/.hsass files and {_common.WORKSPACE_MANIFEST_NAME} (default)",
    )
    sp.add_argument(
        "--no-decompile", action="store_false", dest="decompile_sass",
        help="only run cuda-edit dump; do not generate workspace SASS",
    )
    sp.add_argument(
        "--decompile-no-labels", action="store_true",
        help="with workspace SASS generation, omit branch/target labels",
    )
    sp.add_argument(
        "--decompile-no-indirect-targets", action="store_true",
        help="with workspace SASS generation, do not label EIATTR_INDIRECT_BRANCH_TARGETS entries",
    )
    add_allow_undecoded_option(sp)
    sp.add_argument(
        "--overwrite", action="store_true",
        help="replace existing generated dump/workspace files in the destination bundle",
    )
    add_timing_option(sp)
    sp.set_defaults(decompile_sass=True)
    add_manifest_expectation_options(sp)
    sp.set_defaults(func=_project.cmd_dump)

    sp = add_command("session-info")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--json", action="store_true", help="emit recorded/current workflow metadata as JSON")
    sp.add_argument("--warn-only", action="store_true", help="print mismatches but return success")
    sp.set_defaults(func=_project.cmd_session_info)

    sp = add_command("apply")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("out", help="patched output binary to write")
    sp.add_argument("--force", action="store_true",
                    help="proceed even if the dumped input binary changed on disk since dump")
    add_change_expectation_options(sp)
    add_session_preflight_options(sp)
    add_preflight_options(sp)
    sp.set_defaults(func=_apply.cmd_apply)

    sp = add_command("apply-redump")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("out", help="patched output binary to write")
    sp.add_argument("redump_dir", help="directory for the verification re-dump of the applied artifact")
    sp.add_argument("--force", action="store_true",
                    help="proceed even if the dumped input binary changed on disk since dump")
    add_redump_expectation_options(sp)
    add_manifest_expectation_options(sp)
    add_change_expectation_options(sp)
    add_session_preflight_options(sp)
    add_preflight_options(sp)
    sp.set_defaults(func=_apply.cmd_apply_redump)

    sp = add_command("project-plan")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--json", action="store_true", help="emit the non-mutating final apply plan as JSON")
    sp.add_argument("--force", action="store_true",
                    help="proceed even if the dumped input binary changed on disk since dump")
    add_redump_expectation_options(sp, planning=True)
    add_manifest_expectation_options(sp)
    add_change_expectation_options(sp)
    add_session_preflight_options(sp)
    add_preflight_options(sp)
    add_timing_option(sp)
    sp.set_defaults(func=_redump.cmd_project_plan)

    sp = add_command("apply-project")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("out", help="patched output binary to write")
    sp.add_argument("redump_dir", help="directory for the verification re-dump of the applied artifact")
    sp.add_argument("--force", action="store_true",
                    help="proceed even if the dumped input binary changed on disk since dump")
    add_redump_expectation_options(sp)
    add_manifest_expectation_options(sp)
    add_change_expectation_options(sp)
    add_session_preflight_options(sp)
    add_preflight_options(sp)
    add_defuse_options(sp)
    add_sched_options(sp)
    sp.add_argument(
        "--oracle-gate",
        dest="oracle_gate",
        action="store_true",
        help="check the applied cubin or every embedded CUDA image with nvdisasm during the "
             "verification re-dump. A rejection discards the candidate and its re-dump "
             "and restores any previous output. A pass "
             "reports the SHA-256 of the complete output so a caller holding those same bytes "
             "can reuse the encoding verdict",
    )
    sp.add_argument(
        "--line-map",
        dest="line_map",
        action="store_true",
        help="build a cuda-edit/line-map@1 JSON per changed kernel (new_addr = 16*row index; "
             "old_addr from the workspace old_pc; file/line from the SRC= tags a replace_region "
             "recipe row's line/file fields set), write it beside <out>, and rewrite the applied "
             "output's DWARF line tables via `cuda-edit line-map` BEFORE the oracle gate and the "
             "verification re-dump — so the gate judges the final bytes and the redump kernel "
             "byte-verify (widened to EVERY kernel, untouched ones included) proves the rewrite "
             "left every .text byte unchanged. A kernel with "
             "untagged new rows prints 'line map skipped: N untagged new row(s) in <id>' and "
             "keeps its stale tables (never a half-tagged table); a cuda-edit binary without "
             "the subcommand prints a named note and skips the rewrite; a per-kernel rewrite "
             "the rewriter refuses (no -lineinfo build, unsupported line-program opcode) "
             "prints 'line map: rewrite refused for <id>: <why>' and keeps that kernel's "
             "current bytes — the apply itself still lands",
    )
    sp.add_argument(
        "--defer-verify",
        dest="defer_verify",
        action="store_true",
        help="skip the in-apply oracle gate and verification re-dump; stage the "
             "byte-verify plan (expectation bytes included) in the bundle instead. "
             "The applied output is UNVERIFIED until `verify-applied <dir> "
             "<redump_dir>` runs the exact same checks. Mutually exclusive with "
             "--oracle-gate",
    )
    sp.add_argument(
        "--set-regcount",
        dest="set_regcount",
        action="append",
        default=[],
        metavar="KERNEL=N",
        help="stamp KERNEL's declared register count to N (1..255) in the applied "
             "output (EIATTR_REGCOUNT + the .text header's sh_info byte) "
             "right after cuda-edit apply — BEFORE the line-map rewrite, "
             "the oracle gate and the verification re-dump, so one gate "
             "judges the final bytes. Repeatable",
    )
    add_timing_option(sp)
    sp.set_defaults(func=_apply.cmd_apply_project)

    sp = add_command("verify-applied")
    sp.add_argument("dir", help="project bundle directory holding a staged "
                                "--defer-verify plan")
    sp.add_argument("redump_dir", help="directory for the verification re-dump (must not exist)")
    add_timing_option(sp)
    sp.set_defaults(func=_apply.cmd_verify_applied)

    sp = add_command("validate")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    add_session_preflight_options(sp)
    add_preflight_options(sp)
    sp.set_defaults(func=_cubins.cmd_validate)

    sp = add_command("changes")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--json", action="store_true", help="emit the change report as JSON")
    sp.add_argument("--force", action="store_true",
                    help="proceed even if the dumped input binary changed on disk since dump")
    add_change_expectation_options(sp)
    add_session_preflight_options(sp)
    add_preflight_options(sp)
    sp.set_defaults(func=_changes.cmd_changes)

    sp = add_command("status")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--json", action="store_true", help="emit combined project or verification status as JSON")
    sp.add_argument("--verify", action="store_true", help="verify workspace SASS instead of printing combined project status")
    sp.add_argument(
        "--write-files", action="store_true",
        help=f"write {_common.PROJECT_STATUS_NAME} and {_common.PROJECT_PLAN_NAME}; incompatible with --verify",
    )
    sp.add_argument("--instructions", action="store_true", help="with --verify, include per-instruction records in JSON output")
    sp.add_argument("--force", action="store_true", help="allow verification/status to account for staged current-bin overwrites")
    add_manifest_expectation_options(sp)
    add_change_expectation_options(sp)
    add_session_preflight_options(sp)
    add_preflight_options(sp)
    add_timing_option(sp)
    sp.set_defaults(func=_status.cmd_status)

    sp = add_command("list")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--json", action="store_true", help="emit kernel rows as JSON")
    sp.set_defaults(func=_cubins.cmd_list)

    sp = add_command("list-cubins")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--json", action="store_true", help="emit cubin-slot rows as JSON")
    sp.set_defaults(func=_cubins.cmd_list_cubins)

    sp = add_command("export-cubins")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("out", help="directory to export cubin payloads into")
    sp.add_argument("--overwrite", action="store_true", help="allow replacing files in an existing export directory")
    sp.add_argument("--json", action="store_true", help=f"emit the generated {_common.CUBIN_SET_MANIFEST_NAME} manifest")
    add_session_preflight_options(sp)
    add_timing_option(sp)
    sp.set_defaults(func=_cubins.cmd_export_cubins)

    sp = add_command("inspect-cubin")
    sp.add_argument("cubin", help="raw cubin file to inspect")
    sp.add_argument("--json", action="store_true", help="emit inspection metadata as JSON")
    sp.set_defaults(func=_cubins.cmd_inspect_cubin)

    sp = add_command("decompile-bin")
    sp.add_argument("input", help="raw 16-byte-instruction kernel .bin to decompile")
    sp.add_argument("out", help="JSONL SASS file to write")
    sp.add_argument("--labels", action="store_true", help="emit branch/target labels in output")
    add_allow_undecoded_option(sp)
    sp.add_argument(
        "--indirect-targets-cubin", metavar="CUBIN",
        help="read EIATTR_INDIRECT_BRANCH_TARGETS from CUBIN and label BRX/JMX table targets",
    )
    sp.add_argument("--kernel", help="kernel name (source metadata and --indirect-targets-cubin); defaults to the dump manifest's name for this .bin, else the input stem")
    sp.set_defaults(func=_cubins.cmd_decompile_bin)

    sp = add_command("decompile-all")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--overwrite", action="store_true", help="replace existing per-kernel .sass.jsonl/.hsass files")
    sp.add_argument("--no-labels", action="store_true", help="omit branch/target labels from generated .sass.jsonl")
    add_allow_undecoded_option(sp)
    sp.add_argument(
        "--no-indirect-targets", action="store_true",
        help="do not read EIATTR_INDIRECT_BRANCH_TARGETS for label emission",
    )
    sp.add_argument("--json", action="store_true", help=f"print the generated {_common.WORKSPACE_MANIFEST_NAME}")
    add_session_preflight_options(sp)
    sp.set_defaults(func=_cubins.cmd_decompile_all)

    sp = add_command("verify-workspace")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--json", action="store_true", help="emit the workspace verification report as JSON")
    sp.add_argument("--instructions", action="store_true", help="include per-instruction records in JSON output")
    sp.add_argument("--force", action="store_true", help="verify as if assemble-all --force would overwrite current bins")
    sp.add_argument(
        "--expect-changed-kernels", metavar="CUBIN_DIR:KERNEL[,CUBIN_DIR:KERNEL...]",
        help="require the workspace SASS sources to differ from the current dump kernel bins; use '-' for none",
    )
    sp.add_argument("--fail-if-empty", action="store_true", help="fail if no workspace SASS changes are detected")
    add_session_preflight_options(sp)
    add_timing_option(sp)
    sp.set_defaults(func=_plan.cmd_verify_workspace)

    sp = add_command("edit")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("recipe", help=f"JSON {_common.WORKSPACE_RECIPE_FORMAT} workspace edit recipe")
    sp.add_argument("--dry-run", action="store_true", help="parse and stage the recipe without writing .sass.jsonl files")
    sp.add_argument("--json", action="store_true", help="emit the recipe application report as JSON")
    sp.add_argument("--verify", action="store_true", help="run verify-workspace after writing the edited .sass.jsonl files")
    sp.add_argument("--instructions", action="store_true", help="with --verify, include per-instruction records in JSON output")
    sp.add_argument("--force", action="store_true", help="with --verify, verify as if assemble-all --force would overwrite current bins")
    sp.add_argument(
        "--expect-changed-kernels", metavar="CUBIN_DIR:KERNEL[,CUBIN_DIR:KERNEL...]",
        help="require the recipe-edited workspace source ids to exactly match this comma-separated list; use '-' for none",
    )
    sp.add_argument("--fail-if-empty", action="store_true", help="fail if the recipe produces no workspace SASS changes")
    sp.add_argument(
        "--no-report",
        dest="refresh_reports",
        action="store_false",
        default=True,
        help=f"skip the {_common.PROJECT_STATUS_NAME}/{_common.PROJECT_PLAN_NAME} refresh after the edit; that refresh "
             "schedules and assembles every pending row with the default ladder and mode and "
             "disassembles the result, which apply-project redoes with its own flags. The edited "
             ".sass.jsonl/.hsass files are still written; the stored reports stay as the dump "
             "left them until apply-project rewrites them (default: refresh)",
    )
    add_session_preflight_options(sp)
    add_timing_option(sp)
    sp.set_defaults(func=_plan.cmd_edit)

    sp = add_command("assemble-all")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("--dry-run", action="store_true", help="assemble and report without writing .bin/.map files")
    sp.add_argument("--force", action="store_true", help="overwrite existing dump changes from workspace sources")
    sp.add_argument("--json", action="store_true", help="emit the assemble report as JSON")
    sp.add_argument("--fail-if-empty", action="store_true", help="fail if no workspace SASS changes are detected")
    add_session_preflight_options(sp)
    add_defuse_options(sp)
    add_timing_option(sp)
    sp.set_defaults(func=_plan.cmd_assemble_all)

    sp = add_command("decompile-dump")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("kernel", help="kernel name to decompile")
    sp.add_argument("out", help="JSONL SASS file to write")
    sp.add_argument("--cubin-dir", help="select a specific cubin directory when kernel names are ambiguous")
    sp.add_argument("--labels", action="store_true", help="emit branch/target labels in output")
    add_allow_undecoded_option(sp)
    sp.add_argument(
        "--no-indirect-targets", action="store_true",
        help="do not read EIATTR_INDIRECT_BRANCH_TARGETS for label emission",
    )
    sp.set_defaults(func=_cubins.cmd_decompile_dump)

    sp = add_command("install-bin")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("kernel", help="kernel name whose body is replaced")
    sp.add_argument("bin", help="externally assembled kernel .bin to stage")
    sp.add_argument("--map", help="provenance map to install beside the kernel bin")
    sp.add_argument("--cubin-dir", help="select a specific cubin directory when kernel names are ambiguous")
    sp.add_argument(
        "--expect-current-sha256",
        help="only install if the current dump kernel .bin has this sha256",
    )
    sp.add_argument(
        "--expect-bin-sha256",
        help="only install if the replacement kernel .bin has this sha256",
    )
    sp.set_defaults(func=_cubins.cmd_install_bin)

    sp = add_command("install-cubin")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument("cubin_dir", help="manifest cubin directory to replace, e.g. cubin1")
    sp.add_argument("cubin", help="raw replacement cubin")
    sp.add_argument(
        "--expect-current-sha256",
        help="only install if the current dump cubin.cubin has this sha256",
    )
    sp.add_argument(
        "--expect-replacement-sha256",
        help="only install if the replacement cubin has this sha256",
    )
    sp.add_argument(
        "--expect-replacement-kernels", metavar="KERNEL[,KERNEL...]",
        help="only install if the replacement cubin exports exactly these kernel names; use '-' for none",
    )
    sp.set_defaults(func=_cubins.cmd_install_cubin)

    sp = add_command("import-cubins")
    sp.add_argument("dir", help="project bundle directory (created by dump)")
    sp.add_argument(
        "replacements",
        help="directory containing cubinN.cubin files or cubinN/cubin.cubin replacement directories",
    )
    sp.add_argument("--dry-run", action="store_true", help="validate and report replacements without writing cubin.cubin files")
    sp.add_argument("--json", action="store_true", help="emit the batch import report as JSON")
    sp.add_argument("--expect-count", type=int, help="fail unless this many replacement candidates are discovered")
    sp.add_argument("--fail-if-empty", action="store_true", help="fail unless at least one replacement differs")
    add_timing_option(sp)
    sp.set_defaults(func=_cubins.cmd_import_cubins)

    sp = add_command("assemble-text")
    sp.add_argument("input", help="JSONL SASS source file")
    sp.add_argument("out", help="raw 16-byte-instruction kernel .bin to write")
    sp.add_argument("--map", help="also write a provenance map for the assembled .bin to this path")
    sp.add_argument("--regcount", type=lambda x: int(x, 0), help="write regcount header to the provenance map")
    sp.add_argument("--shared", type=lambda x: int(x, 0), help="write shared-memory byte header to the provenance map")
    sp.add_argument("--frame", type=lambda x: int(x, 0), help="write frame-size header to the provenance map")
    sp.set_defaults(func=_cubins.cmd_assemble_text)

    sp = add_command("dehumanize-text")
    sp.add_argument("input", help="human-facing .hsass file")
    sp.add_argument("source", help="source QRC .sass.jsonl file that provides exact unchanged words")
    sp.add_argument("out", help="QRC .sass.jsonl file to write")
    sp.add_argument("--overwrite", action="store_true", help="overwrite an existing output file")
    sp.add_argument("--labels", action="store_true", help="emit branch/target labels in output")
    sp.add_argument("--new-attrs", default="", help="offset-list attrs to attach to [NEW] instructions")
    sp.add_argument("--ctrl-mode", choices=tuple(_common.CTRL_MODES) + ("check",), default="auto",
                    help="how {control spans} are honoured: auto = ignored (scheduler fills changed rows), "
                         "pins = changed/! spans pin their rows, manual = every row pinned as written; "
                         "check = every span present pins its row (the no-write scheduler check)")
    sp.add_argument("--report", help="write the control-span report (mode, pinned_rows, spans_ignored) as JSON here")
    sp.add_argument("--pin-origins", default="",
                    help="comma-separated origins (0x1d0,...) whose span pins the row as written in every "
                         "ctrl mode, when the row keeps its word; text-edit names a deleted row's neighbours")
    sp.set_defaults(func=_text.cmd_dehumanize_text)

    sp = add_command("insert-sass")
    sp.add_argument("input", help="JSONL SASS source file")
    sp.add_argument("out", help="edited JSONL SASS file to write")
    sp.add_argument("--sass", required=True, action="append",
                    help="SASS text to insert (repeatable; newline-separated lines allowed per value)")
    sp.add_argument("--at-offset", help="insert before the instruction at this byte offset (hex ok)")
    sp.add_argument("--at-index", type=int, help="insert before this instruction index")
    sp.add_argument("--expect", help="refuse unless the instruction at the insertion point decodes to contain this substring")
    sp.add_argument("--attrs", default="", help="offset-list attrs to attach to the inserted rows")
    add_control_options(sp)
    add_defuse_options(sp)
    sp.set_defaults(func=_edits.cmd_insert_sass)

    sp = add_command("replace-sass")
    sp.add_argument("input", help="JSONL SASS source file")
    sp.add_argument("out", help="edited JSONL SASS file to write")
    sp.add_argument("--sass", required=True, help="replacement SASS instruction text")
    sp.add_argument("--at-offset", help="select the instruction at this byte offset (hex ok)")
    sp.add_argument("--at-index", type=int, help="select this instruction index")
    sp.add_argument("--at-origin", help="select by original PC origin, e.g. 0x120 (must match exactly one row)")
    sp.add_argument("--expect", help="refuse unless the selected instruction decodes to contain this substring")
    sp.add_argument("--preserve-control", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the replaced instruction's control word (use --no-preserve-control to assemble fresh)")
    add_control_options(sp)
    add_defuse_options(sp)
    sp.set_defaults(func=_edits.cmd_replace_sass)

    sp = add_command("delete-sass")
    sp.add_argument("input", help="JSONL SASS source file")
    sp.add_argument("out", help="edited JSONL SASS file to write")
    sp.add_argument("--at-offset", help="select the instruction at this byte offset (hex ok)")
    sp.add_argument("--at-index", type=int, help="select this instruction index")
    sp.add_argument("--at-origin", help="select by original PC origin, e.g. 0x120 (must match exactly one row)")
    sp.add_argument("--expect", help="refuse unless the selected instruction decodes to contain this substring")
    sp.add_argument("--reclaim-stall", dest="reclaim_stall", action="store_true",
                    help="do NOT absorb the deleted row's stall/yield into the predecessor "
                         "(reclaims its issue cycles; UNSAFE unless you re-verify cross-seam "
                         "fixed-latency spacing yourself)")
    add_defuse_options(sp)
    sp.set_defaults(func=_edits.cmd_delete_sass)

    sp = add_command("retarget-branches")
    sp.add_argument("input", help="JSONL SASS source file")
    sp.add_argument("out", help="edited JSONL SASS file to write")
    sp.add_argument("--labels", action="store_true", help="emit labels in output")
    sp.add_argument(
        "--strict", action="store_true",
        help="fail when a branch target origin is missing (default; kept for compatibility)",
    )
    sp.add_argument("--allow-skips", action="store_true", help="write output even when some targets cannot be retargeted")
    sp.add_argument("--expect-changed", type=int, help="fail unless exactly this many branches are retargeted")
    sp.add_argument("--json", action="store_true", help="emit the retarget report (retargeted/skipped counts) as JSON")
    sp.add_argument("--syscall-at", action="append", metavar="ORIGIN",
                    help="an origin pc the function's EIATTR_SYSCALL_OFFSETS lists (repeatable): "
                         "the only CALL.ABS rows whose LEPC return address may be re-aimed")
    sp.add_argument("--indirect-targets-cubin", metavar="CUBIN",
                    help="the cubin the text's origins are pcs of: its EIATTR_INDIRECT_BRANCH_TARGETS "
                         "(the jump tables) name each BRX's landings for the return-address proof of a "
                         "CALL beside a switch (the text's own indirect_targets metadata is read too)")
    sp.add_argument("--kernel", help="kernel name for --indirect-targets-cubin")
    sp.set_defaults(func=_edits.cmd_retarget_branches)

    sp = add_command("batch")
    sp.add_argument("plan", help=f"{BATCH_PLAN_FORMAT} JSON file listing the steps")
    sp.add_argument("--report", help="write the JSON report here instead of stdout "
                                     "(a step's own subprocesses still write to stdout)")
    sp.set_defaults(func=cmd_batch)

    sp = add_command("sched-baseline")
    sp.add_argument("input", help="JSON {arch, texts, his, addrs} of the untouched program; - for stdin")
    sp.add_argument("--sched-mode", dest="sched_mode",
                    type=sched_spelling(_sched.SCHED_MODES), metavar="PRESET",
                    default="exact",
                    help="the mode the instrumented build was filled in "
                         "(default %(default)s, ktime's probe mode)")
    sp.set_defaults(func=cmd_sched_baseline)

    if tuple(_edit_cli.EDIT_COMMANDS) != EDIT_COMMANDS:
        raise RuntimeError("internal command table mismatch: edit_cli.EDIT_COMMANDS")
    if edit_verbs:
        _edit_cli.add_commands(sub)        # the 14 cubin-edit verbs

    registered = set(sub.choices)
    listed = set(ALL_COMMANDS) - (set() if edit_verbs else set(EDIT_COMMANDS))
    if registered != listed:
        missing = ", ".join(sorted(registered - listed)) or "-"
        extra = ", ".join(sorted(listed - registered)) or "-"
        raise RuntimeError(f"internal command table mismatch: missing={missing}; extra={extra}")
    public_unregistered = set(PUBLIC_COMMANDS) - registered - (
        set() if edit_verbs else set(EDIT_COMMANDS))
    if public_unregistered:
        missing = ", ".join(sorted(public_unregistered))
        raise RuntimeError(f"internal public command table mismatch: missing={missing}")
    order = {name: idx for idx, name in enumerate(ALL_COMMANDS if show_all else PUBLIC_COMMANDS)}
    sub._choices_actions.sort(key=lambda action: order.get(action.dest, len(order)))  # type: ignore[attr-defined]
    return p


def main(argv: list[str], *, session: "_session.Session | None" = None) -> int:
    """Present one direct operation, retaining the CLI's exception policy. A libidwalk that is missing
    or stale, met anywhere below (an apply's scheduler key reads the verifier identity), is the one
    exception said here: its text, which names the fix, and rc 1, never a traceback."""
    from kerneltools.sassedit import api, service
    from rsi_core.idwalk import Unusable
    result = api.VerbResult(argv=list(argv), rc=0)
    result._present_to = {"stdout": sys.stdout, "stderr": sys.stderr}
    try:
        return service.invoke(argv, session=session, result=result, errors="raise").rc
    except Unusable as e:
        _session.emit("error: %s" % e, file=sys.stderr, flush=True)
        return 1


class _Discard:
    def write(self, text) -> int:
        return len(text)

    def flush(self) -> None:
        pass


class _OperatorQuiet:
    """``sys.stderr`` of a quiet command line when the real stream takes no attribute."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self.operator_stream = _Discard()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def command_line(argv: list[str]) -> int:
    """The ``kbox sass`` process entry. Agents read its stderr, so the scheduler's operator lines go
    nowhere unless ``KBOX_VERBOSE=1``. ``SASS_SCHED_QUIET`` is not used: the verifier identity reads
    it, so it would key these verdicts apart from a serve's."""
    import os
    import sys
    if os.environ.get("KBOX_VERBOSE", "").strip().lower() in ("", "0", "off", "no", "false"):
        try:
            sys.stderr.operator_stream = _Discard()
        except (AttributeError, TypeError):
            sys.stderr = _OperatorQuiet(sys.stderr)
    return main(argv)


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import provenance as _provenance  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import status as _status  # noqa: E402
from kerneltools.sassedit import cubins as _cubins  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import plan as _plan  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import redump as _redump  # noqa: E402
from kerneltools.sassedit import apply as _apply  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import edit_cli as _edit_cli  # noqa: E402
