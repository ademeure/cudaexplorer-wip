"""The lineinfo-split argument parser: one builder per verb."""
from __future__ import annotations

import argparse
import os
import re
import sys

from . import __version__, cli
from . import keep_warm as _keep_warm

#: The KernelScope package root (``studio/kernelscope/``), holding ``webui/`` and ``work/``. The
#: serve's state defaults anchor here, absolute, so a serve started from another directory finds
#: the same artifacts and build trees instead of silently making a fresh, empty state.
_KSCOPE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _retention_policy(value: str) -> str:
    """One --retention value. Before KernelScope's no-retention serve went, `none` named one shared workspace
    kept forever, and installs may still pass it, so it reads as `shared` with a warning. No code past the
    parser sees the old spelling."""
    if value != "none":
        return value
    print("[serve] warning: --retention none is a deprecated spelling of --retention shared, "
          "so pass --retention shared instead.", file=sys.stderr, flush=True)
    return "shared"


class _NamedLatency(argparse.Action):
    """``--latency`` that also records that it was given (``latency_named``): capture_mode
    'direct' honours the default latency only where ktime.direct.direct_latency says."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.latency_named = True


def add_l2_start(p, *, what: str) -> None:
    from rsi_core.l2_policy import L2_STARTS
    p.add_argument("--l2-start", dest="l2_start", choices=L2_STARTS, default=None,
                   help=f"the L2 state {what} start(s) from: full-clean (default: memset scratch, then a "
                        f"read sweep), full-dirty (a read sweep, then the memset), warm (the kernel's own "
                        f"previous run: one uncaptured launch right before) or none (no preparation). The "
                        f"result records it")


_TRACE_DIFF_EPILOG = """\
exit codes:
  0  identical: every record compared equal, over complete captures of one
     input
  1  the traces differ: a value, a record one side lacks, a loop trip count
     or a lane that exited differently
  2  error: an unreadable or malformed trace, or a capture that failed
  4  identical over the captured records only: a capture dropped firings (an
     overflow, the device cap, a hang), and those were never compared
  5  the captures ran on different inputs, or an input fingerprint is
     missing on one side or incomplete: no verdict, whatever the values say
  6  not compared: no record of one trace has a partner in the other (two
     kernels whose sub-expressions do not pair), or the values that paired
     were all equal but an edit moved or changed the lines of the rest, so no
     verdict; for `trace --scope block`, also a block with no else reference
     (unless --no-reference asked for none)
"""

_EXPLAIN_EPILOG = ("with --against, the exit code is trace-diff's; alone (one kernel's anomaly bundle), 0, "
                   "or 2 on an error.\n" + _TRACE_DIFF_EPILOG
                   + "A STRUCTURAL-ONLY verdict exits 1: the two versions differ (records only one side "
                     "has) even where no matched value diverged. The bundle was written.\n")


def _series_selector(text: str) -> dict:
    match = re.fullmatch(r"([ab]):([0-9]+)", text or "")
    if not match:
        raise argparse.ArgumentTypeError("expected SIDE:SERIES, for example a:17 or b:4")
    return {"side": match.group(1), "series": int(match.group(2))}


def _idx_window(text: str):
    try:
        lo, hi = (int(v) for v in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LO:HI (0-based idx, HI exclusive), not {text!r}")
    if not 0 <= lo < hi:
        raise argparse.ArgumentTypeError(f"need 0 <= LO < HI, not {text!r}")
    return (lo, hi)


def _non_negative_int(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        n = -1
    if n < 0:
        raise argparse.ArgumentTypeError(f"expected an integer >= 0, got {text!r}")
    return n


_EPILOG = """\
artifacts & catalogs (all written under --out, default webui/data — the dir the
bundled web UI serves, so writing there feeds the live UI directly):
  <kernel>.json          line-part + SASS view      (pipeline) -> index.json
  <kernel>.trace.json    runtime value trace        (trace)    -> tindex.json
  <name>.tdiff.json      two-trace value diff        (trace-diff --data) -> tindex.json ("tdiffs")
  <a>__vs__<b>.match.json cross-version SASS diff     (match)    -> mindex.json
  <kernel>__<variant>.json alternative compilation    (variants) -> index.json
                         (+ a <kernel>__vs__<kernel>__<variant>.match.json diff
                          vs the base -> mindex.json)
each artifact is registered in its per-kind catalog (index/tindex/mindex.json)
so the web UI lists it. (documentation only — nothing is renamed.)

exit codes:
  0  ok  (or: SASS identical / traces identical)
  1  a difference was found  (SASS diverged, or traces diverged)
  2  error  (bad arguments, missing input file, compile/tool failure)
  3  refused by name (ktime, sass-trace: the planner, the instrumenter or the runner
     refused the work; --error-file carries {schema, code, stage, message})
  4  trace-diff, explain: identical over the captured records only (a capture
     dropped firings)
  5  trace-diff, explain: the two captures ran on different inputs, so no
     verdict  (`trace-diff --help` lists its codes)
  6  trace-diff, explain: nothing paired (no record of one capture has a
     partner in the other), so no verdict
"""

_OUT_HELP = ("artifact output dir (default webui/data, the dir the live "
             "web UI serves — write there to feed the UI directly)")
_DATA_HELP = "the serve's data dir, where a run id is catalogued (default webui/data)"
_STORED_KTIME_HELP = "a <kernel>.ktime.json, or a stored run id (rn_...) in --data"
_CAPTURE_PLAN_HELP = ("a TOML launch plan (args by name, fills, dims, packs, "
                      "tolerances; `plan-new` writes a default) instead of --args: it resolves to the args, "
                      "launch and GPU the serve's plan gives. A --grid, --block, --shmem, --gpu-type or "
                      "--timeout given here outranks it")


def _add_arch(p, live=False) -> None:
    p.add_argument("--arch", default=None,
                   help="GPU arch to compile for (default: the GPU of an explicitly selected KernelBox MCP "
                        "boundary, else the default boundary's GPU, the GPU the work runs on; one stderr "
                        "line says which, and the command stops if no GPU resolves)")
    _add_boundary(p)
    p.set_defaults(_arch_resolve=True, _arch_live=live)


def _add_boundary(p) -> None:
    p.add_argument("--boundary", default=None, metavar="NAME",
                   help="the KernelBox MCP boundary (a boundaries.json name) this command's GPU work goes to "
                        "and its default --arch comes from (default: KBOX_MCP_BOUNDARY, else the registry "
                        "default)")


def _add_parse_mode(p) -> None:
    p.add_argument("--parse-mode", choices=["auto", "cuda", "shim"], default="auto", dest="parse_mode",
                   help="how libclang parses the .cu: 'cuda' = real CUDA headers (cooperative_groups etc. "
                        "splittable; needs a system libclang with matching resource dir), 'shim' = "
                        "header-shim host-C++ parse, 'auto' (default) = cuda when available")


def _add_project_root(p) -> None:
    p.add_argument("--project-root", default=None, dest="project_root",
                   help="split device code in every file under this directory (shadow-tree multi-file mode; "
                        "project headers included). Default: the source file's directory. Library/toolkit "
                        "headers are never rewritten.")


def _add_shadow_dir(p) -> None:
    p.add_argument("--shadow-dir", dest="shadow_dir",
                   help="directory for the rewritten file tree (default work/<name>.shadow)")


def _add_grid_block(p) -> None:
    p.add_argument("--grid", default=None, help="grid dim, e.g. 1 or 2,1,1 (default 1, or the plan's)")
    p.add_argument("--block", default=None, help="block dim, e.g. 32 or 8,4,1 (default 32, or the plan's)")


def _add_shmem(p) -> None:
    p.add_argument("--shmem", type=int, default=None,
                   help="dynamic shared-memory bytes per block (default 0, or the plan's)")


def _add_shape(p) -> None:
    p.add_argument("--shape", default=None, metavar="NAME",
                   help="with --plan-file: the plan's named shape to launch (default: its default_shape, "
                        "else its first)")


def _add_include(p, help: str) -> None:
    p.add_argument("-I", "--include", action="append", metavar="DIR", help=help)


def _add_no_fast_math(p) -> None:
    p.add_argument("--no-fast-math", dest="no_fast_math", action="store_true",
                   help="build with IEEE math (nvcc's defaults: no flush to zero, precise / and "
                        "sqrt); the default is --use_fast_math, as on every surface")


def _add_capture_arguments(p, args_help: str) -> None:
    group = p.add_mutually_exclusive_group()
    group.add_argument("--args", default=None, help=args_help)
    group.add_argument("--args-file", dest="args", type=lambda path: "@" + path,
                       help="read the argument JSON list from a file (same as --args @file)")
    group.add_argument("--plan-file", dest="plan_file", default=None, metavar="K.TOML",
                       help=_CAPTURE_PLAN_HELP)
    _add_shape(group)


def _add_capture_source(p) -> None:
    p.add_argument("--source", default=None, metavar="K.CU",
                   help="with --plan-file and a .cubin target: the .cu the cubin was built from "
                        "(a plan binds parameters by name, and the names come from the source)")


def _add_plan_or_build(p, plan_help: str, build_help: str) -> None:
    group = p.add_mutually_exclusive_group()
    group.add_argument("--plan", "--plan-only", dest="plan_only", action="store_true", help=plan_help)
    group.add_argument("--build-only", dest="build_only", action="store_true", help=build_help)


def _capture_live(a) -> bool:
    return not (a.plan_only or a.build_only)


def _add_build_verbs(sub) -> None:
    ps = sub.add_parser("split", help="split a source (+ its project headers), emit a shadow tree + JSON map")
    ps.add_argument("source", help="the .cu/.cpp source to split (one op per line)")
    ps.add_argument("-o", "--output", help="also write the split MAIN .cu here "
                                           "(the full tree goes to --shadow-dir)")
    ps.add_argument("-m", "--map", help="write JSON mapping here")
    _add_shadow_dir(ps)
    ps.add_argument("--no-comments", action="store_true",
                    help="don't append // original-sub-expression comments")
    ps.add_argument("--no-verify", action="store_true",
                    help="skip SASS-equivalence verification (faster; output not guaranteed)")
    _add_arch(ps)
    _add_parse_mode(ps)
    _add_project_root(ps)
    _add_no_fast_math(ps)
    ps.set_defaults(func=cli.cmd_split, _infiles=["source"])
    pv = sub.add_parser("verify", help="prove SASS equivalence + report granularity")
    pv.add_argument("source", help="the .cu/.cpp source to split and verify")
    pv.add_argument("--kernel", dest="kernels", action="append", metavar="SYM",
                    help="KERNEL-SCOPED verification: compare only this mangled kernel symbol (repeatable). "
                         "Skips the TU-global sections and their control compile; the TU's other kernels "
                         "stay UNVERIFIED and the report says so. Default: the whole TU.")
    _add_shadow_dir(pv)
    _add_arch(pv)
    _add_parse_mode(pv)
    _add_project_root(pv)
    _add_no_fast_math(pv)
    pv.set_defaults(func=cli.cmd_verify, _infiles=["source"])
    pd = sub.add_parser("disasm", help="disassemble a cubin with line info")
    pd.add_argument("cubin", help="path to a compiled cubin (nvcc -cubin -lineinfo)")
    pd.set_defaults(func=cli.cmd_disasm, _infiles=["cubin"])
    pp = sub.add_parser("pipeline", help="build web-UI artifacts for one or more kernels")
    pp.add_argument("sources", nargs="+", help="one or more .cu sources (globs ok)")
    pp.add_argument("--out", default="webui/data", help=_OUT_HELP)
    pp.add_argument("--ptxas", default="-O3", help="ptxas opt level (default -O3)")
    pp.add_argument("--workdir", default="work", help="where each kernel's build files go (default ./work)")
    pp.add_argument("--replace-index", action="store_true",
                    help="rewrite index.json with only this run's kernels "
                         "(default: merge them in, keeping every other row)")
    _add_arch(pp)
    _add_project_root(pp)
    _add_no_fast_math(pp)
    pp.set_defaults(func=cli.cmd_pipeline, _infiles=["sources"])


def _add_trace(sub) -> None:
    pt = sub.add_parser("trace", help="capture a runtime value trace of every sub-expression (the CUDA "
                                      "trace; incl. deadlocks)")
    pt.add_argument("source", help="the .cu to instrument, run and trace")
    pt.add_argument("--kernel", help="source name or exact cubin symbol for one template instantiation "
                                     "or overload (default: all non-template __global__ kernels)")
    pt.add_argument("--out", default="webui/data", help=_OUT_HELP)
    _add_grid_block(pt)
    pt.add_argument("--gpu-type", help="KernelBox GPU label for the trace and the plan's num_sms grid. "
                                      "Overrides the plan's gpu even with an explicit --arch.")
    pt.add_argument("--plan-file", dest="plan_file", default=None, metavar="K.TOML",
                    help="a TOML launch plan (`plan-new` writes a default): the traced "
                         "launch (both twins of --scope block) takes its args, fills, dims, grid, block, "
                         "shared bytes, gpu and trace.warp, as a serve's trace does. A --grid, --block or "
                         "--warp given here outranks it")
    _add_shape(pt)
    pt.add_argument("--timeout", type=float, default=5.0,
                    help="seconds before declaring a deadlock and dumping the partial trace")
    pt.add_argument("--text", action="store_true", help="also print the LLM-friendly text projection")
    pt.add_argument("--warp", type=int, default=None,
                    help="the warp recorded (global index; default 0, the first, or the "
                         "plan's trace.warp); -1 = every warp (a block trace: every thread)")
    pt.add_argument("--warps", default=None, metavar="SET",
                    help="a set of warps in place of --warp: 'blocks=0,17,40 in_block=0,3' (warps 0 and 3 "
                         "of blocks 0, 17 and 40), or by SM, 'smids=0,1 in_block=0 one_block_per_sm=true'; also the plan's "
                         "trace.warps. --scope block records one warp, so there the set names one")
    pt.add_argument("--scope", choices=["parts", "block"],
                    help="By default trace CUDA operations and any inline blocks in one capture. "
                         "Use parts to request the plain CUDA splitter or block to compare the "
                         "instrumented kernel with its else reference ("
                         "exit codes as trace-diff's).")
    pt.add_argument("--blocks", default=None, metavar="ID[,ID]",
                    help="--scope block: the blocks traced, 0-based in source order (default all)")
    pt.add_argument("--no-marks", dest="no_marks", action="store_true",
                    help="--scope block: leave out the __trace__ points")
    pt.add_argument("--iters", type=int, default=None,
                    help="--scope block: firings kept per point and thread, 1..64 (default 1, "
                         "the last; more adds a load the patched schedule must cover)")
    pt.add_argument("--no-ops", dest="no_ops", action="store_true",
                    help="--scope block: leave out the kernel's CUDA operations (the blocks and "
                         "__trace__ points only)")
    pt.add_argument("--lines", default=None, metavar="FIRST-LAST",
                    help="--scope block: record only the CUDA operations on these source lines")
    pt.add_argument("--no-reference", dest="no_reference", action="store_true",
                    help="--scope block: trace the SASS side only (no else twin, no diff); without it, a block "
                         "with no else exits 6, not compared")
    pt.add_argument("--sb-scope", dest="sb_scope", default=None,
                    choices=["block", "program", "program+stalls"],
                    help="--scope block: the scheduler scope of the SASS side (default: block, then program, then program+stalls)")
    _add_no_fast_math(pt)
    _add_include(pt, "include dir, repeatable — REQUIRED for a source whose kernels live in headers "
                     "reachable only through -I (a tree artifact): without it they are reported as not "
                     "found. Defaults to the source's own directory.")
    add_l2_start(pt, what="the traced launch")
    _add_arch(pt, live=True)
    _keep_warm.add_argument(pt, "sent with the traced launch's batch")
    pt.set_defaults(func=cli.cmd_trace, _infiles=["source", "plan_file"])


def _add_ktime(sub) -> None:
    from .ktime.model import DUAL_COPY_MODES, LATENCY_DEFAULT
    from .ktime import schedule as _schedule
    pk = sub.add_parser("ktime",
                        help="automated SASS timing: clock reads around every scoreboard/mbarrier wait, "
                             "measured on the GPU")
    pk.add_argument("target", help="a .cu source (compiled here) or a .cubin")
    pk.add_argument("--kernel", help="kernel symbol as it appears in the cubin")
    pk.add_argument("--out", default="webui/data",
                    help="output dir for <kernel>.ktime.json (default webui/data)")
    _add_grid_block(pk)
    _add_shmem(pk)
    pk.add_argument("--cooperative", action="store_true",
                    help="cooperative grid launch, required by grid.sync() kernels")
    pk.add_argument("--num-sms", type=int, default=None,
                    help="the GPU's SM count (default: the GPU catalog's count for --gpu-type); "
                         "--register-mode same-waves counts the grid's waves with it, and with "
                         "--cooperative and --register-mode lower-occupancy, loops=ring proves the "
                         "grown grid still co-resides (D14.1)")
    _add_capture_arguments(pk,
                           "JSON list or @file of run_cubin@1 args_spec entries, one per kernel parameter "
                           "(buffers: kind/elem/count/init/read_back; scalars: kind/ctype/value). The HTTP "
                           "ops' `args` is a different shape (per-parameter overrides by index; a serve "
                           "resolves buffers from the launch plan)")
    _add_capture_source(pk)
    pk.add_argument("--gpu-type", dest="gpu_type", default=None,
                    help="KernelBox GPU label (default: the plan's gpu, else the GPU the arch was resolved "
                         "from, else the arch's part — T4 for sm_75, A100-40GB for sm_80, L4 for sm_89, H100 "
                         "for sm_90a, B200 for sm_100a, B300 for sm_103a, RTX-PRO-6000 for sm_120a)")
    pk.add_argument("--persistent", action="store_true",
                    help="persistent kernel: a ~1 ms NANOSLEEP chain before the exit stores so they do not "
                         "perturb other warps (detailed capture only: direct stores as it goes, and hang and "
                         "lifetime run no settle; the API's settle_ns sets it explicitly)")
    pk.add_argument("--wait-shape", dest="wait_shape", default="auto",
                    choices=["auto", "bracket", "waitmove"],
                    help="how a wait is measured (D4): waitmove = the wait moves onto the second clock read, "
                         "right before the waiting row; bracket = clock before and after the waiting row; "
                         "auto (default) = bracket, and waitmove where the waiting row has no post slot "
                         "(control flow, last row, branch target after it)")
    pk.add_argument("--exit-yield", dest="exit_yield", default="free-warp",
                    choices=["work-first", "free-warp"],
                    help="yield policy of the exit store block (D5): free-warp (default) makes the block "
                         "issue back to back so the warp slot frees soonest; work-first lets other warps "
                         "issue while a warp stores its record (persistent kernels, busy SMs)")
    pk.add_argument("--capture-mode", default="detailed",
                    choices=["detailed", "lifetime", "hang", "direct", "counters"],
                    help="lifetime: each warp's duration, entry and exit global timers, SM and entry clock "
                         "low bits in one 128-bit store; counters: the lifetime record plus, per warp, "
                         "the sum and count of (post - pre) clock cycles at each bracket, SASS block "
                         "and mbar_wait, never waits or a timeline (D22); hang: every stamp stored as it is taken, so a "
                         "kernel that deadlocks or livelocks still shows where every warp is; direct: every stamp stored as it is taken, in registers "
                         "dead around its point, all in one shard, for kernels at the register cap (D17)")
    pk.add_argument("--store-width", default="auto", choices=["auto", "128", "256"],
                    help="exit store packing: auto amortizes descriptor setup, 128 caps width, 256 prefers "
                         "wide stores")
    pk.add_argument("--store-cache", default="normal", choices=["normal", "evict-first", "evict-last"],
                    help="L2 eviction priority of the exit stores, a cache hint: evict-first marks every one, "
                         "evict-last only 256-bit ones (--store-width 256)")
    pk.add_argument("--homes", default="auto", choices=["auto", "auto-unsafe", "uniform", "register"],
                    help="where a stamp lives until the exit (D3): auto (default) picks the cheapest home "
                         "and prefers a uniform register inside a lane-divergent region (the rows a BSSY "
                         "brackets; a uniform branch such as BRA.U opens none); auto-unsafe keeps the "
                         "cheapest home even under divergence; uniform forces every stamp into a uniform "
                         "register (the fix when only some lanes run a capture; a point that cannot is left "
                         "out by name); register keeps every stamp in an ordinary register (cheapest "
                         "capture)")
    # D8: no argparse choices, so a removed mode ("stats", "totals") reaches the driver's named
    # refusal (ktime_loop_mode_removed) instead of a bare usage error.
    pk.add_argument("--loops", default="last", metavar="{last,immediate,ring,early}",
                    help="how a loop-resident point is stored (D8): last = its home register keeps the LAST "
                         "firing, and every loop holding a point records its start clock and iteration "
                         "count (the Warp timeline's loop box: how long the iterations before the last "
                         "took); immediate = every firing of a loop point goes to a ring in the ktime "
                         "buffer; ring = early + recent per-warp ring (default shared memory); "
                         "early = keep early iterations and overwrite the last slot once full")
    pk.add_argument("--log-overflow", dest="log_overflow", default="ring", choices=["ring", "cap"],
                    help="capture_mode direct with loops immediate (D17 phase 2): what the warp's firing log "
                         "keeps when it is full. ring (default) keeps the last K entries (entry = count & "
                         "(K-1)); cap keeps the first K-1 entries and the latest (entry = min(count, K-1)); "
                         "a point with a pre and a post stamp takes two entries a firing, three when "
                         "--latency total or total-global gives it a producer stamp, and a "
                         "single-stamp point one. The count itself is never clamped. cap is refused "
                         "with any other capture mode or loops value")
    pk.add_argument("--log-k", dest="log_k", type=int, default=None,
                    help="capture_mode direct with loops immediate (D17): the firing log's "
                         "K, its entries per warp, a power of two from 16 to 4096, fixed (never refit to "
                         "the read-back budget); a record that cannot hold it refuses, naming the largest K "
                         "that fits. Absent, K is the largest whose log fits half the read-back budget, so "
                         "a larger --readback-bytes raises it. Refused with any other capture mode or loops "
                         "value")
    pk.add_argument("--no-spill", dest="spill", action="store_false", default=None,
                    help="capture_mode direct or hang (D19): no spill, whatever KTIME_SPILL says")
    pk.add_argument("--spill", dest="spill", action="store_true", default=None,
                    help="capture_mode direct (D19): where a site has too few dead registers, spill live "
                         "ones to slots in the thread's stack frame (an STL before the site, an LDL behind "
                         "it; the frame grows by the slots' bytes) instead of leaving the point not timed. "
                         "Off by default (KTIME_SPILL=1 turns it on; --no-spill beats it); refused with any "
                         "other capture mode")
    pk.add_argument("--dual-copy", dest="dual_copy", default=None, choices=DUAL_COPY_MODES,
                    help="capture_mode direct with a warp filter (D18): auto (default) builds the dual "
                         "copy, the original body for the warps outside the filter, and falls back to the "
                         "single copy when it refuses; on makes the dual copy's refusal the build's; off "
                         "builds the single copy, every warp running the instrumented rows. Refused with "
                         "any other capture mode")
    pk.add_argument("--schedule", default=None, choices=_schedule.VALUES,
                    help="what of your kernel ktime may change when the scheduler cannot prove that "
                         "its clock rows keep every pair of the kernel's rows in order. proven: "
                         "only ktime's own rows, and an unproven pair refuses the build. "
                         f"{_schedule.DEFAULT} (the default): the same while every pair proves; "
                         "otherwise ktime frees that pair's own rows (stall, barriers, waits), builds "
                         "again, and labels the run as measured on a changed kernel. reschedule: the "
                         "scheduler may re-solve the kernel's control words, labelled the same way. "
                         "force: an unproven pair of the compiler's own rows ships, and the run is "
                         "labelled unverified")
    pk.add_argument("--ring-bytes", type=int, default=None,
                    help="loops=ring|early only (D14): ring bytes per warp, a power of two from 64 "
                         "to 131072 (shared memory) or 64 to 1048576 (global); absent, the plan sizes it; "
                         "same-occupancy halves it until the resident CTAs per SM are unchanged")
    pk.add_argument("--ring-storage", dest="ring_storage", choices=("smem", "global"), default="smem",
                    help="loops=ring|early only (D14): where each warp's ring lives: smem (default, "
                         "shared memory copied at EXIT) or global (direct STG.E.EF global-memory ring, "
                         "sm_90a+, no shared memory, no exit copy, refuses counted warps, disables ring_drain with a warning)")
    pk.add_argument("--ring-scope", dest="ring_scope", choices=("loops", "all"), default="loops",
                    help="loops=ring|early only (D14): which timed points enter the ring: loops "
                         "(default, only points inside loops) or all (all non-anchor timed points, even "
                         "in loop-free kernels)")
    pk.add_argument("--readback-bytes", type=int, default=None,
                    help="this request's result-leg budget in bytes for the ktime buffer (default: "
                         "KSCOPE_READBACK_TOTAL_BYTES, else 64 MiB held under the cap the KernelBox advertises, 32 MiB from one that advertises none, or 8 MiB on a Modal-hosted KernelBox); a 4 KiB ring over 2 368 warps needs ~11 MiB")
    pk.add_argument("--register-mode",
                    choices=("no-change", "same-occupancy", "same-waves", "lower-occupancy"),
                    default=None,
                    help="register growth: keep the declaration, preserve register occupancy, "
                         "keep the grid's number of waves on the GPU's SMs (default; a grid of one "
                         "wave, such as a persistent kernel, may grow to the most registers that "
                         "still co-reside, and without an SM count or with clusters it keeps the "
                         "occupancy), or allow lower occupancy (the default of --capture-mode "
                         "hang, which needs four fresh registers)")
    pk.add_argument("--timebase", choices=("on", "off"), default="on",
                    help="on (default) = the exit store block reads the global timer (SR_GLOBALTIMERLO) "
                         "beside its start and end clock stamps, so the document carries the SM clock rate "
                         "(summary.clock_ghz) and every warp's entry time in ns (warps[].t0_ns): one time "
                         "base across SMs, the timeline's absolute / CTA / SM views; off = two rows and two "
                         "words fewer per shard, warps compare on their own SM only (D5)")
    pk.add_argument("--gpu-state", dest="gpu_state", choices=("off", "idle", "load"), default=None,
                    help="the GPU state right before every measured launch (each shard and the duration "
                         "control; D12): off (default) = nothing; idle = wait --gpu-state-ms with the GPU "
                         "almost idle, so its clocks may fall; load = run a heavy kernel on every SM for "
                         "--gpu-state-ms first, so the GPU is at working clocks and power. The document's "
                         "gpu_state says what ran: achieved ms and the SM clock at its start and end")
    pk.add_argument("--gpu-state-ms", dest="gpu_state_ms", type=int, default=None,
                    help="how long --gpu-state runs before each measured launch, "
                         "1..2000 ms (default 200); needs --gpu-state idle or load")
    pk.add_argument("--latency", action=_NamedLatency, choices=("exposed", "total", "total-global"),
                    default=LATENCY_DEFAULT,
                    help="what a wait measures (D4.6): exposed = the cycles the warp stood still (post - "
                         "pre); total = also stamp the clock right after the row that armed the scoreboard, "
                         "so the report gives the issue-to-consume latency and the part hidden under other "
                         "work (one more home per wait; a short budget drops the producer stamp first, never "
                         "the wait); total-global = the same for waits on a global load only (LDG, LDGSTS, "
                         "generic LD), every other wait stays exposed (the default). capture_mode direct "
                         "measures the exposed wait unless --latency names total or total-global")
    pk.add_argument("--ur-capture", choices=("auto", "courier"), default="auto",
                    help="uniform homes: 'auto' writes them by CS2UR where the arch's schema has the opcode "
                         "(sm_120a), 'courier' keeps the CS2R + R2UR path everywhere")
    pk.add_argument("--max-registers", type=int, default=None,
                    help="maximum total register declaration per thread (3..255); may reduce shards; cannot "
                         "shrink the original kernel. Upper bound within --register-mode")
    pk.add_argument("--max-shards", dest="max_shards", type=int, default=8,
                    help="most instrumented variants to build when the points do not fit one register budget")
    pk.add_argument("--points", default=None,
                    help="JSON point selection (D5/D6): {\"force\": [\"0x310\"], \"skip\": [40], \"kinds\": "
                         "[\"sb_wait\"], \"classes\": [\"global-load\"], \"anchors\": {\"loop_exits\": true, "
                         "\"top_waits\": 3, \"pcs\": [\"0x20\"]}}. force and skip name the WAITING row by PC "
                         "(hex string) or row index. A forced point ranks first and no capacity rule drops "
                         "it. Default: the engine's own ranking")
    pk.add_argument("--classes", default=None, metavar="CLASSES",
                    help="time only the points that wait on these classes (D2.2), comma-separated: "
                         "global-load, shared-load, constant-load, local-load, texture, mma, mbarrier, "
                         "barsync, branch, store, other. Entry and exit always stay. The filter runs before "
                         "any register is planned, so the other points cost nothing. Same as points.classes "
                         "in --points; an empty value is every class")
    pk.add_argument("--sections", default=None, metavar="RANGES",
                    help="time only these SASS sections (D2.5), comma-separated inclusive ranges: PCs "
                         "(0x120-0x180), rows as the SASS pane's # column shows them (#40..#52) or nvdisasm "
                         "labels (.L_x_3-.L_x_5); several may be given and may not overlap. Points outside "
                         "every section are listed, not timed; the entry and the exits stay. Same as "
                         "points.sections in --points; absent = the whole kernel")
    pk.add_argument("--quick", action="store_true",
                    help="build ONE shard only (entry, exits, the anchors and the highest-ranked waits that "
                         "fit its register budget), and no duration control shard (the overhead is then "
                         "modelled, not measured), as the serve's quick. It is the speed lever: one dump, "
                         "edit and apply instead of N + 1")
    pk.add_argument("--warps", default=None,
                    help="JSON warp filter (D11): which warps the document keeps and which are the EARLY / "
                         "LATE groups, e.g. {\"smids\": [0, 3], \"early\": 2, \"late\": 2, \"unit\": "
                         "\"cta\", \"by\": \"entry\"}. ctas = an inclusive range of linear block ids (the "
                         "buffer holds the range only); smids = an inclusive range of SM ids; early / late = "
                         "the first M and last N units (unit: warp | cta) to start (by: entry) or to finish "
                         "(by: exit), per SM with smids, grid-wide otherwise; max_warps = COUNTED mode, only "
                         "the first N warps to finish store. The fields AND together. warp_ranges / "
                         "cta_ranges (capture_mode direct only, alone) = up to 4 sorted, disjoint [lo, hi] "
                         "ranges of global warp indices / linear block ids, e.g. {\"warp_ranges\": [[0, 31], "
                         "[2048, 2079]]}. Default: every warp")
    pk.add_argument("--timeout", type=float, default=None,
                    help="seconds for the one GPU dispatch (base + shards); default 120, "
                         "or 5 for --capture-mode hang (its watchdog)")
    _add_plan_or_build(pk, "write a CPU planning preview; no instrumentation or GPU run",
                       "plan + instrument + verify host-side; no GPU")
    pk.add_argument("--keep-work", dest="keep_work", action="store_true",
                    help="keep the per-shard work dirs (recipes, cubins)")
    pk.add_argument("--pristine-cubin", dest="pristine_cubin", action="store_true",
                    help="a .cubin target is unedited compiler output (a .cu target ktime compiles is "
                         "always): a verifier hazard that ptxas's own schedule also has is then waived when "
                         "the instrumentation covers it no worse, and reported as a warning")
    pk.add_argument("--no-degrade", dest="no_degrade", action="store_true",
                    help="all or nothing: refuse the build when the scheduler of record cannot prove a "
                         "shard, instead of leaving the stamps its refusal names untimed and building again")
    pk.add_argument("-v", "--verbose", action="store_true",
                    help="print each stage as it starts (stderr) and the per-stage time breakdown at the end")
    pk.add_argument("--deadline", type=float, default=None, help=argparse.SUPPRESS)
    pk.add_argument("--total-timeout", type=float, default=None, metavar="SECONDS",
                    help="whole-operation budget, including compile, plan, build and GPU waits")
    pk.add_argument("--error-file", dest="error_file", default=None, metavar="PATH",
                    help="on a refusal (exit 3) write it here as JSON {schema: kernelscope/ktime_error@1, "
                         "code, stage: plan|build|run, message} for a calling program; removed first, never "
                         "written on success. kernelbox.ktime passes a fresh private path")
    pk.add_argument("--summary-file", dest="summary_file", default=None, metavar="PATH",
                    help="after a capture, write the lens and the per-point table here as compact JSON "
                         "{schema: kernelscope/ktime_summary@1, path, summary, points}; removed first, "
                         "written only on success (kernelbox.ktime(return_doc=False) reads it)")
    _add_include(pk, "include dir for the source compile, repeatable")
    _add_no_fast_math(pk)
    pk.add_argument("--arch", default=None,
                    help="target arch for a .cu; a .cubin's arch. ktime builds for every fleet arch from "
                         "sm_80 to sm_120a. Default: a .cubin's own arch, else the GPU of an explicitly "
                         "selected boundary (--boundary, KBOX_MCP_BOUNDARY), else the default boundary's "
                         "GPU, the GPU the run goes to (one stderr line says which); `--arch sm_103a` is the "
                         "old default")
    _add_boundary(pk)
    add_l2_start(pk, what="every launch of the capture (base, shards)")
    _keep_warm.add_argument(pk, "sent with the capture's batch")
    pk.set_defaults(func=cli.cmd_ktime, _arch_resolve=True, _arch_live=_capture_live,
                    _infiles=["target", "plan_file", "source"], _exit_early=True)


def _add_sass_trace_verbs(sub) -> None:
    pst = sub.add_parser("sass-trace",
                         help="SASS trace: every destination write of every SASS instruction of a warp "
                              "range, per lane, recorded on the GPU")
    pst.add_argument("target", help="a .cu source (compiled here) or a .cubin")
    pst.add_argument("--kernel", help="kernel symbol as it appears in the cubin")
    pst.add_argument("--out", default="webui/data",
                     help="output dir for <kernel>.sasstrace.json + .bin (default webui/data)")
    pst.add_argument("--arch", default=None,
                     help="target arch for a .cu; a .cubin's arch. Default as ktime's: "
                          "a .cubin's own arch, else the selected boundary's GPU, else "
                          "the default boundary's (`--arch sm_103a` is the old default)")
    _add_boundary(pst)
    _add_grid_block(pst)
    _add_shmem(pst)
    pst.add_argument("--warps", default=None,
                     help="the traced warp range, global warp index: FIRST or FIRST,COUNT (default: every "
                          "warp of block 0, up to 8, in whole warpgroups for a warpgroup-MMA kernel; a range "
                          "must hold whole warpgroups)")
    pst.add_argument("--cta", default=None, metavar="X[,Y[,Z]]",
                     help="trace warps of this block instead of --warps: its linear "
                          "index, or X,Y,Z (with --warp)")
    pst.add_argument("--warp", default="0", metavar="N|all",
                     help="with --cta: the warp in the block (default 0), or all")
    pst.add_argument("--capture-mode", dest="capture_mode", default="checked", choices=["checked", "crash"],
                     help="checked: base runs and the numeric gate (default); crash: one traced launch, read "
                          "even if the kernel faults or hangs")
    pst.add_argument("--fence", default="none", choices=["none", "gpu", "sys"],
                     help="after each recorded row's records, the __threadfence() (gpu) "
                          "or __threadfence_system() (sys) sequence: every record is in "
                          "memory before the next instruction runs (default none)")
    pst.add_argument("--ring-bytes", dest="ring_bytes", type=int, default=None,
                     help="ring bytes per traced warp, a power of two (default: sized from the program, "
                          "32 passes of its records when it cannot loop and 256 when it may, at most the "
                          "largest ring whose buffer fits the readback budget)")
    pst.add_argument("--range", default=None, metavar="LO,HI",
                     help="record only the rows LO <= idx < HI (the volume lever)")
    pst.add_argument("--profile", default="auto", choices=["auto", "vector", "ustgr", "dead"],
                     help="how a record reaches memory: vector = per-lane STG, 7 "
                          "fresh registers; ustgr = uniform USTGR metadata, 4 fresh registers, but slower "
                          "release stores that order the warp's memory traffic; dead = no fresh register "
                          "(sm_100a, sm_103a, sm_120a): each record writes registers dead at its row, a row "
                          "without enough of them saves live ones to the stack around the record, and a row "
                          "even that cannot cover is not traced; auto = vector, then ustgr, then dead, "
                          "each only when the one before cannot get its registers")
    pst.add_argument("--reads", default=None, choices=["memory", "all", "none"],
                     help="the source registers each recorded row records BEFORE it runs: memory (default) = a memory row's address and "
                          "data registers, and each lane's address where its form is exact; all = every "
                          "source R, P and UR; none = destination writes only")
    pst.add_argument("--address-map", dest="address_map", action="store_true",
                     help="an address map instead of a trace: every warp of the grid "
                          "runs, and each memory row sets the bits of the bytes it reads or writes in a "
                          "bitmap per buffer; the document's addrmap holds each buffer's ranges")
    pst.add_argument("--address-log", dest="address_log", action="store_true",
                     help="the address log instead of a full trace: each memory row "
                          "records only its address registers, no destination, so every execution's address "
                          "is written to KERNEL.sasstrace.addresses.csv, one line a lane; without --warps or --cta it "
                          "records every warp of as many whole blocks as the read-back budget holds (at most "
                          "64 warps)")
    pst.add_argument("--sass-blocks", dest="sass_blocks", default=None, metavar="REPORT.json[:IDS]",
                     help="record only the rows of the __sass__ blocks: REPORT.json "
                          "is the `inline-sass --json` report written beside the traced cubin; :IDS (e.g. "
                          ":0,2) names blocks, default every block the patch bound in --kernel")
    pst.add_argument("--keep", default=None, choices=["first", "newest"],
                     help="which records a full ring keeps: first (the default "
                          "for --capture-mode checked) stops filling a warp's ring and counts what it "
                          "dropped; newest (the default for crash) rolls over the oldest records")
    _add_capture_arguments(pst, "JSON list or @file of run_cubin@1 args_spec entries, one per kernel "
                                "parameter (the HTTP op's `args` is a different shape: per-parameter "
                                "overrides by index over the launch plan)")
    _add_capture_source(pst)
    pst.add_argument("--gpu-type", dest="gpu_type", default=None,
                     help="KernelBox GPU label (default: the plan's gpu, else the GPU the "
                          "arch was resolved from, else the arch's part)")
    _add_no_fast_math(pst)
    pst.add_argument("--include", "-I", action="append", default=None,
                     help="extra include dir for the compile (repeatable)")
    pst.add_argument("--timeout", type=float, default=None,
                     help="seconds for the one GPU dispatch (base x2 + traced; default "
                          "120, or 10 in crash mode)")
    _add_plan_or_build(pst, "plan only: the slots, the registers and the layout; no instrumentation, no GPU",
                       "build and gate the instrumented cubin host-side; no GPU")
    pst.add_argument("--keep-work", dest="keep_work", action="store_true",
                     help="keep the work dir (recipe, cubins)")
    pst.add_argument("--readback-bytes", dest="readback_bytes", type=int, default=None,
                     help="this request's result-leg budget in bytes for the trace buffer (default "
                          "128 MiB where KernelBox returns through a volume)")
    pst.add_argument("--total-timeout", type=float, default=None, metavar="SECONDS",
                     help="whole-operation budget, including compile, build and GPU waits")
    pst.add_argument("--error-file", dest="error_file", default=None, metavar="PATH",
                     help="on a refusal (exit 3) write it here as JSON "
                          "{schema: kernelscope/sasstrace_error@1, code, stage, message}")
    add_l2_start(pst, what="the base and traced launches")
    _keep_warm.add_argument(pst, "sent with the capture's batch")
    pst.set_defaults(func=cli.cmd_sass_trace, _arch_resolve=True, _arch_live=_capture_live,
                     _infiles=["target", "plan_file", "source"])
    pstg = sub.add_parser("sass-trace-get",
                          help="records of a stored SASS trace (<kernel>.sasstrace.json + .bin): one warp, "
                               "chosen lanes, one page, as rows (JSON), csv, columns or a table")
    pstg.add_argument("doc", help="the <kernel>.sasstrace.json a sass-trace run wrote")
    pstg.add_argument("--warp", type=int, default=None,
                      help="global warp index (default: the first traced warp)")
    pstg.add_argument("--lanes", default=None, help="lanes to show: 0-7, 0,5,31 or all (default all)")
    pstg.add_argument("--offset", type=int, default=0, help="first record (default 0)")
    pstg.add_argument("--limit", type=int, default=1024, help="records per page (default 1024, max 16384)")
    pstg.add_argument("--format", default="table", choices=["rows", "jsonl", "csv", "columns", "table"],
                      help="rows = JSON, one object per record (for a script or an agent); jsonl = the same "
                           "as compact JSON lines, a {\"page\": ...} header first; csv; columns = the UI's "
                           "wire form; table (default) for a terminal")
    pstg.add_argument("--dest", default=None, metavar="REG[,REG]",
                      help="only records that write these registers: R12, UR4, P0, UP1")
    pstg.add_argument("--rows", default=None, metavar="LO:HI",
                      help="only records of rows LO <= row < HI (original row indices, as sass-trace --range "
                           "counts them), or of pcs 0xLO:0xHI; an end may be left empty")
    pstg.add_argument("--op", default=None, metavar="OP[,OP]",
                      help="only records of rows with this opcode: LDG keeps every LDG.*, "
                           "LDG.E.128 that spelling and longer ones")
    pstg.add_argument("--as", dest="as_", default=None,
                      choices=["auto", "hex", "u32", "i32", "f32", "f16x2", "bf16x2"],
                      help="show R / UR words as numbers (the SASS trace tab's value formats; "
                           "auto picks by the row's opcode; x2 formats give [low, high] "
                           "halves); default: raw u32 words (hex in csv and table)")
    pstg.add_argument("--collapse-uniform", dest="collapse_uniform", action="store_true",
                      help="a record whose stored lanes all hold one word is printed once "
                           "(uniform + stored_lanes) instead of per lane (rows, jsonl, table)")
    pstg.add_argument("--compact", action="store_true",
                      help="write rows / columns JSON with compact separators instead of indent=1")
    pstg.add_argument("--out", default=None, help="write here instead of stdout")
    pstg.add_argument("--list", action="store_true", help="list the captured warps and stop")
    pstg.add_argument("--export", default=None, choices=["addresses", "map"],
                      help="the whole capture as CSV instead of a page: addresses = an address log's every "
                           "address, cut by --rows, --op, --lanes and --warp (default "
                           "every warp); map = an address map's ranges (§3e)")
    pstg.set_defaults(func=cli.cmd_sass_trace_get, _infiles=["doc"])


def _add_ktime_store_verbs(sub) -> None:
    pkr = sub.add_parser("ktime-report",
                         help="an agent's digest of a stored ktime capture: the lens, the per-point table, "
                              "the median warp timeline, warps alive and in each wait over time, the load "
                              "returns over time, the occupancy accounting, and the marks, loop rings and "
                              "dependency edges (marks tagged 'x >edge' / 'x <edge': slack, busy in, "
                              "critical chain) when the capture has them (no GPU)")
    pkr.add_argument("doc", help=_STORED_KTIME_HELP)
    pkr.add_argument("--data", default="webui/data", help=_DATA_HELP)
    pkr.add_argument("--buckets", type=int, default=None,
                     help="time buckets of the population table (default 24, max 200)")
    pkr.add_argument("--top", type=int, default=None,
                     help="wait series in the population table, the largest first (default 4)")
    pkr.add_argument("--by", choices=["class", "point"], default="class",
                     help="class: waits by what they wait on, as the Timeline's activity graph "
                          "draws them (default); point: one series per wait point")
    pkr.add_argument("--exit-block", dest="exit_block", action="store_true",
                     help="keep each warp alive through its exit store block in the population "
                          "(the Timeline's 'include exit store block'); the occupancy accounting "
                          "shows the block apart either way")
    pkr.add_argument("--cap-warps", dest="cap_warps", type=int, default=None,
                     help="warps per SM the occupancy accounting takes as the capacity "
                          "(default: the plan's register limit)")
    pkr.add_argument("--bytes", dest="bytes_moved", type=int, default=None,
                     help="the bytes the kernel reads from and writes to DRAM in one "
                          "launch, as you count them: the speed section states the achieved "
                          "GB/s over the capture's grid span (a capture of every warp)")
    pkr.add_argument("--roof-gbs", dest="roof_gbs", type=float, default=None,
                     help="the device's DRAM bandwidth roof in GB/s for %% of roof (default: the GPU "
                          "catalog's device facts for the board the capture names, when it has them)")
    pkr.add_argument("--sm", type=int, default=None, metavar="K",
                     help="one SM's own curves in the population table and the load returns "
                          "(default: the per-SM average over the grid)")
    pkr.add_argument("--load-window", dest="load_window", type=float, default=None, metavar="CY",
                     help="the load returns' rolling window in cycles, 1..1e7 (the Timeline's 'rolling "
                          "cycles'; default: the bucket width)")
    pkr.add_argument("--load-warp", dest="load_warp", type=int, default=None, metavar="N",
                     help="the load returns of one warp (the Timeline's 'bandwidth warp')")
    pkr.add_argument("--load-timing", dest="load_timing", choices=["aligned", "reference"], default=None,
                     help="aligned: every launch's waits on the aligned timeline (default); reference: the "
                          "reference launch's only (the Timeline's 'load timing')")
    pkr.add_argument("--warp-table", dest="warp_table", nargs="?", const="default", default=None,
                     metavar="SEL",
                     help="print individual warps instead of the report: TSV, one row per warp (entry, exit, "
                          "cycles, one cell per point, waits per class, exit block) under a short legend. "
                          "SEL joins slowest:N, fastest:N, median:N, sample:N (evenly in entry time), "
                          "latest:N (last exits), sm:K[-L], cta:A[-B], all (at most 256) and warp ids with "
                          "commas (default slowest:6,median:6,fastest:6); all@OFFSET alone is the page of "
                          "all from OFFSET (all@0, all@256, ...: every warp once)")
    pkr.add_argument("--warp-cols", dest="warp_cols", choices=["gap", "at", "wait"], default=None,
                     help="the point cells: gap (default) = cycles from the previous point column's last "
                          "stamp, so a warp's extra cycles show in the one segment that took them; at = "
                          "cycles from the warp's entry to the point's first stamp (the median timeline's "
                          "frame); wait = the point's wait, post - pre - its clock constant (blank: one "
                          "stamp)")
    pkr.add_argument("--warp-points", dest="warp_points", default=None, metavar="all|ID,ID",
                     help="the point columns: all, or point ids (default: every fired point "
                          "up to 10, else the exits and the largest median gaps)")
    pkr.add_argument("--warp-long", dest="warp_long", action="store_true",
                     help="with --warp-table: after the table, one TSV row per kept firing of each loop "
                          "point column of each listed warp (warp, point, fire, iter, mark, c0, c1, wait)")
    pkr.add_argument("--by-sm", dest="by_sm", action="store_true",
                     help="add one row per SM (alone: only them): warps, CTAs, first entry, last exit, busy "
                          "share of the grid span, mean warps alive, slowest warp")
    pkr.add_argument("--json", action="store_true",
                     help="the report as compact JSON (kernelscope/ktime_report@1); with --warp-table / "
                          "--by-sm the table (kernelscope/ktime_warps@1: columns + rows)")
    pkr.set_defaults(func=cli.cmd_ktime_report)
    pkg = sub.add_parser("ktime-get",
                         help="a stored ktime capture's lens (what `ktime` printed after the "
                              "run), its per-point table and its early/late warp groups (no GPU)")
    pkg.add_argument("doc", help=_STORED_KTIME_HELP)
    pkg.add_argument("--data", default="webui/data", help=_DATA_HELP)
    pkg.add_argument("--points", action="store_true",
                     help="add the per-point table: waiting row, producer, median/p95/max, share")
    pkg.add_argument("--warps", choices=["early", "late"], default=None,
                     help="add one warp group of a run that chose them (ktime --warps "
                          "'{\"early\": M, \"late\": N}'): its per-point medians and its warps")
    pkg.add_argument("--loops", action="store_true",
                     help="add the loop points' per-iteration numbers of a capture stored "
                          "under the removed stats or totals modes: trips, the first full "
                          "iteration's wait, the last firing's, and (totals) the mean and max "
                          "of every firing")
    pkg.add_argument("--json", action="store_true",
                     help="compact JSON (kernelscope/ktime_summary@1): {path, summary, points?, "
                          "loops?, group?}")
    pkg.set_defaults(func=cli.cmd_ktime_get)
    pkd = sub.add_parser("ktime-db",
                         help="export a stored ktime capture to SQLite: every warp, point and "
                              "kept firing as tables (kernelscope/ktime_db@1; no GPU)")
    pkd.add_argument("doc", help=_STORED_KTIME_HELP)
    pkd.add_argument("--data", default="webui/data", help=_DATA_HELP)
    pkd.add_argument("-o", "--out", default=None, metavar="DB",
                     help="write the database here (default: beside the document, "
                          "<doc>.sqlite, reused while the document is unchanged)")
    pkd.add_argument("--force", action="store_true", help="rebuild even when it is fresh")
    pkd.set_defaults(func=cli.cmd_ktime_db)
    pks = sub.add_parser("ktime-sql",
                         help="one read-only SQL query over a stored ktime capture (its "
                              "database built and cached on first use), as TSV (no GPU)")
    pks.add_argument("doc", help="a <kernel>.ktime.json, a stored run id (rn_...) in --data, "
                                 "or a .sqlite from ktime-db")
    pks.add_argument("sql", nargs="?", default=None,
                     help="one SELECT (or WITH) statement; .schema prints the tables and views "
                          "with a line per column. Functions: median(x), pctl(x, q), us(cy)")
    pks.add_argument("--data", default="webui/data", help=_DATA_HELP)
    pks.add_argument("--schema", action="store_true",
                     help="print the tables and views, a one-line meaning per column")
    pks.add_argument("--limit", type=int, default=50,
                     help="rows printed (default 50, max 2000); a last # line counts the rest: "
                          "page with LIMIT/OFFSET")
    pks.add_argument("--timeout", type=float, default=10.0,
                     help="the query's time limit in seconds (default 10, max 120)")
    pks.set_defaults(func=cli.cmd_ktime_sql)


def _add_trace_store_verbs(sub) -> None:
    ptg = sub.add_parser("trace-get",
                         help="read a stored value trace: its verdict (hang, NaN/Inf, "
                              "where warps stopped), then the waveform as text")
    ptg.add_argument("trace", help="a .trace.json (lineinfo-split/trace@1)")
    ptg.add_argument("--warp", type=int, default=None, help="the warp (default: the first with records)")
    for flag, what in (("--lanes", "lanes, 0-7,16"), ("--lines", "source lines, 12-20"),
                       ("--parts", "sub-expression ids"), ("--iter", "iterations, 0-3")):
        ptg.add_argument(flag, default=None, help=f"only these {what}")
    ptg.add_argument("--offset", type=int, default=0, help="first instance (default 0)")
    ptg.add_argument("--limit", type=int, default=64, help="instances shown (default 64)")
    ptg.add_argument("--format", choices=("matrix", "json", "threads"), default="matrix",
                     help="matrix: one line an instance, its lanes' values (default); "
                          "json: the instances as objects; threads: each lane's records")
    ptg.set_defaults(func=cli.cmd_trace_get, _infiles=["trace"])
    ptd = sub.add_parser("trace-diff",
                         help="diff two value traces; locate where values first diverge per thread",
                         epilog=_TRACE_DIFF_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    ptd.add_argument("a", nargs="?", help="trace A json (omit when using --run)")
    ptd.add_argument("b", nargs="?", help="trace B json (omit when using --against)")
    ptd.add_argument("--run", help="capture trace A from this kernel.cu (instead of a prebuilt json)")
    ptd.add_argument("--against", help="capture trace B from this kernel.cu")
    ptd.add_argument("--kernel", help="kernel in --run file (default: the sole __global__ kernel)")
    ptd.add_argument("--against-kernel", dest="against_kernel",
                     help="kernel in --against file (default: the sole __global__ kernel)")
    ptd.add_argument("--grid", default="1", help="grid dim for --run/--against (e.g. 1 or 2,1,1)")
    ptd.add_argument("--block", default="32", help="block dim for --run/--against (e.g. 32)")
    ptd.add_argument("--timeout", type=float, default=5.0, help="per-trace deadlock timeout (s)")
    ptd.add_argument("--text", action="store_true", help="print the LLM-friendly diff projection")
    ptd.add_argument("-o", "--out",
                     help="write a copy of the tdiff artifact json here, a path outside any data dir")
    ptd.add_argument("--data", metavar="DIR",
                     help="list the diff in this data dir, as a compare item its tindex.json shows, so "
                          "the viewer lists it (webui/data for the live UI)")
    _add_arch(ptd, live=True)
    ptd.set_defaults(func=cli.cmd_trace_diff, _parser=ptd, _infiles=["a", "b", "run", "against"])
    pc = sub.add_parser("compare",
                        help="build a symmetric comparison@1 from two existing artifact@1 files, optionally "
                             "joining source/direct-SASS traces (offline; no compilation or GPU execution)")
    pc.add_argument("a", help="reference (A) artifact@1 JSON")
    pc.add_argument("b", help="candidate (B) artifact@1 JSON")
    pc.add_argument("--trace-a", help="optional reference trace@1 JSON")
    pc.add_argument("--trace-b", help="optional candidate trace@1 JSON")
    pc.add_argument("--sass-trace-a", help="optional reference sass-trace@1 JSON")
    pc.add_argument("--sass-trace-b", help="optional candidate sass-trace@1 JSON")
    pc.add_argument("--label-a", help="reference version label")
    pc.add_argument("--label-b", help="candidate version label")
    pc.add_argument("--name", help="comparison display name")
    pc.add_argument("-o", "--output", help="write comparison@1 JSON here (default stdout)")
    pc.set_defaults(func=cli.cmd_compare,
                    _infiles=["a", "b", "trace_a", "trace_b", "sass_trace_a", "sass_trace_b"])
    pcor = sub.add_parser("correlate",
                          help="bounded one-to-many correlation across any waveform series in a "
                               "comparison@1/value-wave@1 artifact")
    pcor.add_argument("comparison", help="comparison@1 or value-wave@1 JSON")
    pcor.add_argument("--anchor", required=True, type=_series_selector, metavar="SIDE:SERIES",
                      help="anchor series, for example a:17")
    pcor.add_argument("--against", choices=["a", "b", "both"], default="both",
                      help="candidate side when --candidate is absent (default both)")
    pcor.add_argument("--candidate", action="append", type=_series_selector, metavar="SIDE:SERIES",
                      help="explicit candidate series (repeatable)")
    pcor.add_argument("--top-k", type=int, default=32, help="maximum ranked results (default 32)")
    pcor.add_argument("--min-common", type=int, default=3, help="minimum exact-domain cells (default 3)")
    pcor.add_argument("--raw-interpretation", default="auto",
                      choices=["auto", "none", "unsigned", "signed", "f16", "f32", "f64"],
                      help="numeric interpretation for raw bit series (default auto)")
    pcor.add_argument("--include-self", action="store_true",
                      help="include the anchor itself among candidates")
    pcor.add_argument("-o", "--output", help="write correlation@1 JSON here (default stdout)")
    pcor.set_defaults(func=cli.cmd_correlate, _infiles=["comparison"])
    from .provenance import BY as BY_PROVENANCE
    ppv = sub.add_parser("provenance",
                         help="where each SASS instruction comes from: its inline source stack and its rank "
                              "k/N in each group of rows sharing a sub-expression or line (reads the "
                              "artifact only)")
    ppv.add_argument("artifact", help="artifact@1 JSON (lineinfo-split pipeline)")
    ppv.add_argument("--function",
                     help="the kernel, a key of the artifact's functions (required when it has several)")
    ppv.add_argument("--by", choices=list(BY_PROVENANCE), default="part",
                     help="group frames by sub-expression (part, default) or by source line")
    ppv.add_argument("--plain", action="store_true",
                     help="the plain -lineinfo listing (orig_insns) instead of the split one")
    ppv.add_argument("--key",
                     help="only the instructions of this group (a key from the groups list, e.g. p:12)")
    ppv.add_argument("--tail", action="store_true",
                     help="keep the dead branch trap and NOP pad that end the function, which the listing "
                          "leaves out as the SASS pane does")
    ppv.add_argument("--groups-only", action="store_true",
                     help="the groups alone, no per-instruction rows: the cheap "
                          "first read (then --key or --rows)")
    ppv.add_argument("--rows", type=_idx_window, metavar="LO:HI",
                     help="only the instructions with LO <= idx < HI (0-based, "
                          "HI exclusive; the UI's # is idx + 1)")
    ppv.add_argument("--opcodes", action="store_true",
                     help="count the instructions instead of listing them: per group, the rows attributed to "
                          "it by mnemonic (with --key or --rows: those rows only)")
    ppv.add_argument("--json", action="store_true",
                     help="print the kernelscope/sass-provenance@2 document instead of text")
    ppv.add_argument("--top", type=_non_negative_int, default=20,
                     help="text: how many groups to list (default 20)")
    ppv.set_defaults(func=cli.cmd_provenance, _infiles=["artifact"])
    pe = sub.add_parser("explain",
                        help="one self-contained debug bundle (markdown) for a kernel, optionally vs a "
                             "reference kernel — first divergence + dependency chain, ready for a human or "
                             "an LLM", epilog=_EXPLAIN_EPILOG,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    pe.add_argument("source", help="kernel .cu to explain")
    pe.add_argument("--against", help="reference kernel .cu to diff against "
                                      "(omit for single-trace anomaly/deadlock mode)")
    pe.add_argument("--kernel", help="kernel name in <source> (default: the sole __global__ kernel)")
    pe.add_argument("--against-kernel", dest="against_kernel",
                    help="kernel name in --against (default: the sole __global__ kernel)")
    _add_grid_block(pe)
    pe.add_argument("--plan-file", dest="plan_file", default=None, metavar="K.TOML",
                    help="a TOML launch plan (`plan-new` writes a default): both traced "
                         "launches take its args, fills, dims, grid, block, shared bytes, gpu and "
                         "trace.warp, as a serve's trace does. A --grid or --block given here outranks it")
    _add_shape(pe)
    pe.add_argument("--timeout", type=float, default=5.0,
                    help="per-trace deadlock timeout in seconds (default 5)")
    pe.add_argument("-o", "--output", help="write the markdown bundle here (default: stdout)")
    pe.add_argument("--json", help="also write the structured bundle JSON here")
    _add_arch(pe, live=True)
    pe.set_defaults(func=cli.cmd_explain, _infiles=["source", "against", "plan_file"])


def _add_plan_verbs(sub) -> None:
    ppn = sub.add_parser("plan-new",
                         help="write a kernel's default TOML launch plan with no serve (the serve's "
                              "plan_generate: args by name, their fills, grid and block) to edit and pass as "
                              "--plan-file")
    ppn.add_argument("source", help="the kernel's .cu (compiled here for its signature)")
    ppn.add_argument("--kernel", required=True, help="the kernel: its source name, or its cubin symbol")
    ppn.add_argument("-o", "--output", default=None,
                     help="write the plan here (default: stdout); an existing file is refused unless --force")
    ppn.add_argument("--force", action="store_true", help="overwrite an existing -o file")
    ppn.add_argument("--comments", action="store_true",
                     help="a comment per parameter and the vocabulary reminders")
    _add_include(ppn, "include dir for the compile, repeatable")
    _add_arch(ppn)
    ppn.set_defaults(func=cli.cmd_plan_new, _infiles=["source"])
    ppa = sub.add_parser("plan-args",
                         help="a TOML launch plan as run_cubin@1 launches, one per shape: the versioned JSON "
                              "(lineinfo-split/plan-args@1) kbox run, sass ab --remote, compileiq, climb and "
                              "profile read for --plan-file")
    ppa.add_argument("plan", nargs="?", default=None,
                     help="the TOML plan (absent: the kernel's #plan comment in --source, which is "
                          "also the layer under a plan given here)")
    ppa.add_argument("--source", required=True,
                     help="the kernel's .cu: it names the parameters the plan "
                          "binds (a cubin carries no names)")
    ppa.add_argument("--cubin", default=None,
                     help="the built cubin: resolves a C++ kernel's symbol "
                          "(an extern \"C\" kernel needs only the source)")
    ppa.add_argument("--kernel", default=None,
                     help="the kernel (default: [task] entry, else the source's only kernel)")
    grp = ppa.add_mutually_exclusive_group()
    grp.add_argument("--shape", dest="shapes", action="append", default=None, metavar="NAME",
                     help="a named shape (repeatable; default: the plan's default shape)")
    grp.add_argument("--all-shapes", dest="all_shapes", action="store_true",
                     help="every shape, in file order")
    ppa.add_argument("--variants", action="store_true",
                     help="also each [task.check] variant's rebound inputs")
    ppa.add_argument("--grid", default=None, metavar="X[,Y,Z]",
                     help="outranks every shape's grid (a symbolic one then needs no SM count)")
    ppa.add_argument("--block", default=None, metavar="X[,Y,Z]", help="outranks every shape's block")
    ppa.add_argument("--num-sms", dest="num_sms", type=int, default=None,
                     help="the SM count a symbolic grid (num_sms) resolves to")
    ppa.add_argument("--gpu-type", dest="gpu_type", default=None,
                     help="the GPU whose catalog SM count resolves num_sms")
    ppa.add_argument("--arch", default=None, help="the arch the plan is resolved for (default: [task] arch)")
    ppa.add_argument("--no-digests", dest="digests", action="store_false",
                     help="skip each fill's sha256 (the worker then does not "
                          "check the recipes' bytes; seconds per GiB saved)")
    ppa.add_argument("--worker-caps", dest="worker_caps", action="store_true",
                     help="the worker's buffer caps, not the serve's 2 GiB run total")
    ppa.add_argument("--expected-dir", dest="expected_dir", default=None,
                     help="write each [expected] output here as raw bytes, and each input that ships bytes "
                          "(an h5 dataset or an array), named by its row's bytes_file")
    _add_include(ppa, "include dir for the source parse, repeatable")
    ppa.add_argument("-o", "--output", default=None, help="write the JSON here (default: stdout)")
    ppa.set_defaults(func=cli.cmd_plan_args, _infiles=["plan", "source"])


def _add_match_verbs(sub) -> None:
    pm = sub.add_parser("match",
                        help="cross-version SASS diff: align two builds of the same kernel and write a "
                             "matchview@1 JSON diff")
    pm.add_argument("a", help="version A source .cu")
    pm.add_argument("b", help="version B source .cu")
    pm.add_argument("--out", default="webui/data", help=_OUT_HELP)
    pm.add_argument("--trace", action="store_true",
                    help="also run value traces on the GPU so matched pairs carry confirmed/diverged "
                         "verdicts (needs a GPU; skipped with a note if unavailable)")
    pm.add_argument("--grid", default="1", help="trace grid dim (e.g. 1 or 2,1,1)")
    pm.add_argument("--block", default="32", help="trace block dim (e.g. 32)")
    pm.add_argument("--timeout", type=float, default=5.0,
                    help="per-trace deadlock timeout in seconds (default 5)")
    _add_arch(pm, live=lambda a: bool(a.trace))
    pm.set_defaults(func=cli.cmd_match, _infiles=["a", "b"])
    pva = sub.add_parser("variants",
                         help="alternative compilations: build named variants of a kernel (nounroll / o2 / "
                              "fastmath / maxrreg64), verify each variant's split identity WITHIN the "
                              "variant, and diff each against the base build via the matching layer "
                              "(matchview artifacts). Exit 0 = all variants built and split-verified; 1 = a "
                              "variant's split identity could not be verified; 2 = error.")
    pva.add_argument("source", help="the kernel .cu to build variants of")
    pva.add_argument("--variant", action="append", required=True, metavar="NAME",
                     help="variant to build (repeatable): nounroll (#pragma unroll 1 before every device "
                          "loop), o2 (ptxas -O2), fastmath (--use_fast_math), maxrreg64 (-maxrregcount=64)")
    pva.add_argument("--out", default="webui/data", help=_OUT_HELP)
    _add_arch(pva)
    _add_no_fast_math(pva)
    pva.set_defaults(func=cli.cmd_variants, _infiles=["source"])


def _add_serve_verbs(sub) -> None:
    psv = sub.add_parser("serve",
                         help="live-loop HTTP server: static webui + POST /api/recompile (nvcc on posted "
                              "source) + POST /api/trace (RUNS posted code on the GPU) + GET /api/status — "
                              "see docs/local.md")
    psv.add_argument("--host", default="127.0.0.1",
                     help="bind address (default 127.0.0.1 — the API compiles and RUNS posted code, so "
                          "exposing it needs an explicit --host 0.0.0.0, e.g. on a trusted/Tailscale-only "
                          "box)")
    psv.add_argument("--port", type=int, default=8321, help="port (default 8321; 0 = ephemeral)")
    psv.add_argument("--webui", default=os.path.join(_KSCOPE_ROOT, "webui"),
                     help="static UI dir to serve (default: the package's own webui/; an explicit "
                          "relative path is relative to the current directory)")
    psv.add_argument("--data", default=None, help="artifact dir (default <webui>/data)")
    psv.add_argument("--workdir", default=os.path.join(_KSCOPE_ROOT, "work", "serve"),
                     help="where posted sources + build trees are written (default: the package's "
                          "own work/serve; the server never writes outside this + the data dir; an "
                          "explicit relative path is relative to the current directory)")
    psv.add_argument("--allow-run", dest="allow_run", default=True, action=argparse.BooleanOptionalAction,
                     help="enable /api/recompile + /api/trace (DEFAULT ON for this trusted box; "
                          "--no-allow-run serves the UI only)")
    psv.add_argument("--op-timeout", dest="op_timeout", type=float, default=None,
                     help="caps every op's hard timeout tier (hermetic 60 s, bulk 300 s, exec: KernelBox's "
                          "dispatch deadline plus margins); default: no extra cap")
    psv.add_argument("--gpu-type", dest="gpu_type", default=None,
                     help="the selected boundary's GPU type (a gpu_catalog label, e.g. "
                          "B200/B300/RTX-PRO-6000); default: persisted settings, else the boundary's default")
    psv.add_argument("--nvcc-flags-policy", choices=("safe", "arbitrary"), default=None,
                     help="user-supplied nvcc argv policy (default: safe, or KSCOPE_NVCC_FLAGS_POLICY); "
                          "'arbitrary' is an explicit operator opt-in intended for sandboxed/remote "
                          "compilation, which a public or personal serve refuses")
    psv.add_argument("--retention", type=_retention_policy, choices=("shared", "personal"), default="shared",
                     help="the serve's retention policy: shared (the "
                          "default; 'none' is its deprecated spelling) is one shared workspace kept "
                          "forever; personal gives each person a "
                          "workspace of their own under --people, kept a set time after their last "
                          "action and up to a set size")
    psv.add_argument("--people", default=None, metavar="DIR",
                     help="with --retention personal: the directory that holds each person's workspace "
                          "(default: people beside the --data dir)")
    psv.add_argument("--preload-sass-reference", action="store_true",
                     help="for the preview recorder's private shared workspace, prepare the SASS reference "
                          "in memory before serving if this checkout has no installed reference")
    psv.add_argument("--preview-builds", dest="preview_builds", action="store_true",
                     help="with --retention personal: the people front starts a guest serve, where a visitor of "
                          "the door's preview may compile one file")
    psv.add_argument("--share-links", dest="share_links", action="store_true",
                     help="with --preview-builds: a person may share one kernel by a link, which the people front "
                          "keeps and a visitor opens as a compile-only guest")
    psv.add_argument("--cpu-only", dest="cpu_only", action="store_true",
                     help="cpu-only mode (KG_CPU_ONLY=1): the serve offers no GPU run")
    psv.add_argument("--watch-root", dest="watch_roots", action="append", default=None, metavar="DIR",
                     help="enable the serve-side file watch for files under DIR "
                          "(repeatable; or KSCOPE_WATCH_ROOTS, os.pathsep-separated).  OFF by default: a "
                          "watch reads files the serve user can read, so it needs this explicit opt-in")
    psv.add_argument("--arch", default=None,
                     help="the compile arch for a request that selects no GPU while its boundary's catalog "
                          "cannot answer (a request otherwise compiles for the GPU it runs on: the one it "
                          "selects, else its boundary's default). Default: resolved at startup, after the "
                          "persisted boundary and GPU settings load, from the CACHED catalog (no network "
                          "call), else sm_89; one stderr line says which")
    _keep_warm.add_argument(psv, "the serve's keep-warm setting from its start, until a save in the "
                                 "page changes it (default: the saved setting)")
    psv.set_defaults(func=cli.cmd_serve)
    pstore = sub.add_parser("store", help="operator verbs on a data dir, no serve needed")
    pstore_sub = pstore.add_subparsers(dest="store_cmd", required=True)
    prt = pstore_sub.add_parser(
        "retention",
        help="version retention on a data dir, no serve needed (retention.py): with no flag, the dry run (what would "
             "be deleted and why); --set changes the stored policy; --apply deletes what the "
             "dry run names when the policy's mode is on")
    prt.add_argument("--data", required=True, help="the serve's data dir (holds settings.json)")
    prt.add_argument("--workdir", required=True, help="the serve's --workdir")
    prt.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="change one policy key (JSON value; dotted keys for caps, e.g. "
                          "target.max_versions=200, thin='\"48h:10m, 7d:1h\"', "
                          "keep_all_hours=null for the default); repeatable")
    prt.add_argument("--apply", action="store_true",
                     help="delete what the dry run names (only in mode on)")
    prt.add_argument("--ids", action="store_true", help="list every version the dry run names")
    prt.add_argument("--target", default=None, help="only this target's part of the plan")
    prt.add_argument("--project", default=None, help="only this project's part of the plan")
    prt.add_argument("--json", action="store_true", help="print the report as JSON")
    prt.set_defaults(func=cli.cmd_store_retention)
    pco = pstore_sub.add_parser(
        "carry-over",
        help="fill an empty data and work pair from an old store's pair (the cut-over to the item "
             "store): kernels, versions, history, runs, "
             "captures, projects and settings; the old pair is only read. Stop the old serve "
             "first. Prints the report: counts per kind, old and new, and what was not carried")
    pco.add_argument("--from-data", required=True, help="the old serve's --data dir")
    pco.add_argument("--from-workdir", required=True, help="the old serve's --workdir")
    pco.add_argument('--in-place', action='store_true', help='stage a stopped pair for activation at its original paths')
    pco.add_argument("--data", required=True, help="the new, empty data dir")
    pco.add_argument("--workdir", required=True, help="the new, empty work dir")

    pco.add_argument("--report", default=None, help="also write the whole report (JSON) here")
    pco.add_argument("--json", action="store_true", help="print the whole report as JSON")
    pco.set_defaults(func=cli.cmd_store_carry_over)
    pshr = sub.add_parser("share", help="the share-link store's operator verbs (share_store.py)")
    pshr_sub = pshr.add_subparsers(dest="share_cmd", required=True)
    for verb, func, what in (("rm", cli.cmd_share_rm, "remove a share link and its creator record"),
                             ("who", cli.cmd_share_who, "print the record of who made a share link, "
                                                        "one JSON object per line")):
        p = pshr_sub.add_parser(verb, help=what)
        p.add_argument("id", help="the link's id (43 base64url characters)")
        p.add_argument("--dir", default=None,
                       help="the share dir (default: KSCOPE_SHARE_DIR, else "
                            "${XDG_STATE_HOME:-~/.local/state}/kernelscope/shares)")
        p.set_defaults(func=func)
    ppre = sub.add_parser("presets", help="the course projects a studio's store is seeded with")
    ppre_sub = ppre.add_subparsers(dest="presets_cmd", required=True)
    ppi = ppre_sub.add_parser(
        "install", help="install the lessons and case studies into an existing store through an offline "
                        "serve (a studio seed, after the tutorials; no GPU, no network); a project the "
                        "store already holds is kept")
    ppi.add_argument("--data", required=True, help="the store's data dir")
    ppi.add_argument("--workdir", required=True, help="the store's work dir")
    ppi.add_argument("--arch", required=True, help="the serve's default arch (each lesson builds for its own GPU)")
    ppi.add_argument("--parts", default="lessons,case_studies",
                     help="comma-separated: lessons, case_studies (default both)")
    ppi.set_defaults(func=cli.cmd_presets_install)
    prst = sub.add_parser(
        "reset",
        help="put a kernel back to a bookmarked state on a running serve (POST /api/reset): "
             "the state it leaves is bookmarked \"before reset\", and undo goes back")
    prst.add_argument("name", help="the kernel (artifact name)")
    prst.add_argument("--to", required=True,
                      help="\"original\" (a tutorial's shipped text), a bookmark's name, or a "
                           "v_ state id (v_ and its first 4 or more hex digits are enough)")
    prst.add_argument("--file", default=None,
                      help="a project target: put back just this file (its path in the project)")
    prst.add_argument("--url", default="http://127.0.0.1:8321",
                      help="the serve (default http://127.0.0.1:8321; loopback is the local person)")
    prst.add_argument("--json", action="store_true", help="print the whole reply as JSON")
    prst.set_defaults(func=cli.cmd_reset)
    psl = sub.add_parser("stage-ledger",
                         help="read the serve stage-timing ledger (<workdir>/.stages/stage_ledger.json) "
                              "without a server: per (op, stage) how many samples, the MEDIAN and the LAST — "
                              "i.e. did nvcc, or our own processing, get slower.  The file equivalent of "
                              "POST /api/stage_ledger")
    psl.add_argument("--workdir", default=os.path.join(_KSCOPE_ROOT, "work", "serve"),
                     help="the serve --workdir whose ledger to read (default: the package's own "
                          "work/serve, matching the serve)")
    psl.add_argument("--op", default=None, help="only rows from this op (recompile, trace, ...)")
    psl.add_argument("--name", default=None,
                     help="only rows for this artifact name — a build of a DIFFERENT source is not a "
                          "regression, so filter before reading a median as a trend")
    # not dest "arch": main() would derive __CUDA_ARCH__ from it, and this flag only selects rows
    psl.add_argument("--arch", dest="arch_filter", default=None, help="only rows for this arch")
    psl.add_argument("--limit", type=int, default=20,
                     help="how many of the newest matching rows to print "
                          "under the summary (0 = summary only; default 20)")
    psl.add_argument("--json", default=None, help="also write the full filtered ledger + summary here")
    psl.set_defaults(func=cli.cmd_stage_ledger)


def _add_tool_verbs(sub) -> None:
    px = sub.add_parser("crossval",
                        help="cross-validate the source-level value trace against an INDEPENDENT SASS-level "
                             "capture (sass_isa sass_vtrace): both mechanisms run the same kernel on "
                             "identical inputs and every exactly-mapped sub-expression value must agree "
                             "bit-for-bit")
    px.add_argument("source", help="the .cu to validate")
    px.add_argument("--kernel", required=True, help="kernel name (extern \"C\")")
    px.add_argument("--grid", default="1", help="grid dim, e.g. 1 or 2,1,1")
    px.add_argument("--block", default="32", help="block dim, e.g. 32 or 64,1,1")
    px.add_argument("--max-slots", type=int, default=512, dest="max_slots",
                    help="per-warp vtrace slot cap (default 512)")
    px.add_argument("--json", default=None, help="also write the full verdict JSON here")
    _add_no_fast_math(px)
    px.add_argument("--arch", default=None,
                    help="GPU arch (default: the selected GPU's arch; an explicit one must match it)")
    px.add_argument("--gpu-type", default=None, dest="gpu_type",
                    help="boundary GPU to run on (default: the catalog's default GPU)")
    px.set_defaults(func=cli.cmd_crossval, _infiles=["source"])
    pxa = sub.add_parser("crossval-asm",
                         help="cross-validate sass-isa's SASS assembler against ptxas's OWN bytes: "
                              "re-assemble every instruction of an already-compiled cubin from its own "
                              "disassembled text and require the encoder's non-control bits to reproduce "
                              "ptxas's original word bit-for-bit (a mismatch means the reverse-engineered "
                              "encoder disagrees with the real toolchain; branch/label/special-register "
                              "instructions the assembler declines are skipped with reasons)")
    pxa.add_argument("cubin", help="path to a compiled cubin (nvcc -cubin "
                                   "-lineinfo; its target must have an installed "
                                   "sass_isa schemas/sm_*/schema.json)")
    pxa.add_argument("--max-report", type=int, default=40, dest="max_report",
                     help="cap on mismatches[] entries in the verdict "
                          "(the mismatch COUNT is always exact; default 40)")
    pxa.add_argument("--json", default=None, help="also write the full verdict JSON here")
    pxa.set_defaults(func=cli.cmd_crossval_asm, _infiles=["cubin"])
    from rsi_core.sched_presets import ENV as _SCHED_ENV
    from .inline_sass.syntax import DEFAULT_SCHED_MODE, SCHED_MODES
    pis = sub.add_parser("inline-sass",
                         help="compile a .cu source that contains __sass__ blocks, then match, bind and "
                              "patch the blocks' SASS into the cubin. Prints "
                              "the result summary and the per-stage timing ledger. Exit 0 = pass, 1 = "
                              "refusal, 2 = unavailable.")
    pis.add_argument("source", help="path to the .cu source with __sass__ blocks")
    pis.add_argument("--serial-on-single-cpu", action="store_true",
                     help="run speculative edits serially when this process has one task, its affinity "
                          "contains one CPU and KBOX_SCHED_SPECULATE is unset")
    pis.add_argument("--arch", required=True,
                     help="GPU arch (sm_120a, sm_90a, ...) — required; it selects the schema, the scheduler "
                          "bundle and the regcount growth law")
    pis.add_argument("--mode", default=None, metavar="PRESET", type=_request_preset,
                     help=f"scheduling preset for the blocks' free rows: {', '.join(SCHED_MODES)} (old names "
                          f"such as exact_safe still work). Default: ${_SCHED_ENV}, else {DEFAULT_SCHED_MODE} "
                          "(NVIDIA's predicted spacing plus the evidence floors); exact has no floor layer. A "
                          "block's own sched(...) overrides it, and only a block may ask for a lowering "
                          "(hardware, nvidia_mimicry+rows)")
    pis.add_argument("--mode-via", default=None, dest="mode_via", metavar="SETTING",
                     help="the global setting that chose --mode (KernelBox passes KBOX_INLINE_SASS_MODE or "
                          "KG_SCHED_DEFAULT), so the report names the global level and that setting rather "
                          "than a request; with it --mode never takes a lowering")
    pis.add_argument("-o", "--output", default=None, help="write the patched (oracle-gated) cubin here")
    pis.add_argument("--json", default=None, help="write the full structured report JSON here")
    pis.add_argument("--keep-work", default=None, dest="keep_work",
                     help="keep the work files (dump/redump bundles, marked source) in this directory "
                          "instead of a deleted temp dir")
    pis.add_argument("--force", action="store_true",
                     help="build past the refusals that still leave a runnable "
                          "cubin, each as a named warning")
    pis.add_argument("--safe-twin", "--s", dest="safe_twin", action="store_true",
                     help="build the source's safe twin instead: every block in sched(nvidia_mimicry), its "
                          "control spans and force option dropped (the reference a stress validation "
                          "compares a below-contract, exact or forced build with)")
    pis.add_argument("-D", "--define", dest="define", action="append", default=None, metavar="NAME[=VALUE]",
                     help="a preprocessor define for nvcc (repeatable), as nvcc -D")
    pis.add_argument("--nvcc-flag", dest="nvcc_flag", action="append", default=None, metavar="FLAG",
                     help="one more nvcc argument (repeatable; write it as --nvcc-flag=-lineinfo when it "
                          "starts with a dash). -G is refused")
    _add_no_fast_math(pis)
    pis.add_argument("--function", "--kernel", dest="function", action="append", default=None,
                     help="only match this kernel (repeatable; default: all)")
    pis.set_defaults(func=cli.cmd_inline_sass, _infiles=["source"])


def _request_preset(value: str) -> str:
    """``--mode``: a scheduling preset without a lowering (old names too, kept as typed so the report names
    them), since a lowering is each block's own sched(...)."""
    from rsi_core.sched_presets import SchedSpellingError
    from .inline_sass.syntax import SCHED_MODES, sched_spelling
    try:
        sched_spelling(value, allowed=SCHED_MODES, where="--mode")
    except SchedSpellingError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return value


_VERB_PARSERS = (_add_build_verbs, _add_trace, _add_ktime, _add_sass_trace_verbs, _add_ktime_store_verbs,
                 _add_trace_store_verbs, _add_plan_verbs, _add_match_verbs, _add_serve_verbs, _add_tool_verbs)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="lineinfo-split", description=cli.__doc__, epilog=_EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"lineinfo-split {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for add in _VERB_PARSERS:
        add(sub)
    return ap
