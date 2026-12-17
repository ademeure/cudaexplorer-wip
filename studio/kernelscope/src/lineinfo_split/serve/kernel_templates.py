"""The starting points of ``kernel_new`` (docs/CATALOG.md), in one place.

Each template is a CUDA kernel, in one file or in a main file with companions
(``files``, ``main``; ``files_for``), that builds on its supported targets and
either ships its own TOML plan or gets the generated default plan, and either is
saved right after the build, so the first run launches what ``plan`` shows. ``needs: inline_sass`` templates are also
patched at creation; a plan that does not resolve or a refusing patch leaves no
kernel behind. The UI reads them through ``GET /api/status``
(``ui.kernel_templates``); each source opens with the one-line comment the
picker shows. ``extern "C"`` keeps symbols as spelled. Texts substitute only
``{name}`` and ``{fn}`` (the name as a C identifier). A tutorial template also
brings its other plans (``more_plans``) and its build settings (``build_settings``).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = ["TEMPLATES", "DEFAULT_TEMPLATE", "catalog", "render", "c_ident", "entry", "plan_for",
           "more_plans", "build_settings", "files_for", "needs", "glimpse", "advanced"]

DEFAULT_TEMPLATE = "empty"


_EMPTY = """\
// {name}: a new kernel. Edit it, then build (Ctrl/Cmd+Enter).
extern "C" __global__ void {fn}(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 0.0f;
}
"""

# The playground's values come from the plan, never literals: ptxas would
# rematerialize a constant inside the marker loop, which the matcher refuses;
# a load stays outside, and values stay editable without a rebuild.
_SASS_PLAYGROUND = """\
// {name}: try an instruction, build (Ctrl/Cmd+Enter), then Run.
// One warp. In Execution > Overview, the first ten f and u values belong
// to lane 0, the next ten to lane 1. Change fv or iv in the plan to try a
// new input without rebuilding. MCP help {topic: "inline_sass"}.
extern "C" __global__ void sass_playground(const float* fv, const unsigned* iv,
                                           float* f, unsigned* u, unsigned* mem,
                                           unsigned* ticks) {
    __shared__ unsigned sm[32];
    const unsigned lane = threadIdx.x;
    sm[lane] = 0x5000u + lane;
    __syncthreads();
    const unsigned s = (unsigned)__cvta_generic_to_shared(sm);
    // Each inout binds ten consecutive slots. Unwritten slots keep their
    // plan values (zero). Try MUFU.RCP $f[9], $b and look for f[9].
    __sass__(in(a = fv[0]), in(b = fv[1]), in(zero = fv[2]), in(nzero = fv[3]),
             in(inf = fv[4]), in(qnan = fv[5]), in(den = fv[6]),
             in(big = iv[0]), in(imax = iv[1]), in(imin = iv[2]),
             in(beef = iv[3]), in(m1 = iv[4]), in(three = iv[5]),
             in(lane), in_64(g = mem), in(s), cycles(t = ticks[lane]),
             inout(f[10] = f + 10 * lane), inout(u[10] = u + 10 * lane)) {
        // Compare addition with a fused multiply-add on 1.5 and -2.25.
        FADD $f[0], $a, $b                       // f[0] = -0.75
        FFMA $f[1], $a, $a, $b                   // f[1] = 0
        I2FP.F32.S32 $f[2], $big                 // f[2] = 16777216 (2^24 + 1 rounds down)
        // The same bits can be read as a float or as an unsigned word.
        MUFU.EX2 $f[3], $a                       // 2^1.5, about 2.828
        MUFU.RSQ $f[4], $nzero                   // 1/sqrt(-0) gives -infinity
        MUFU.RSQ $u[4], $nzero                   // the bits of -infinity, 0xff800000
        FMNMX $f[5], $a, $qnan, PT               // min keeps 1.5
        // Blackwell's IADD3 also names its two carry-out predicates.
#if __CUDA_ARCH__ >= 1000
        IADD3 $u[0], PT, PT, $imax, $three, RZ   // u[0] = 2147483650 (0x80000002)
#else
        IADD3 $u[0], $imax, $three, RZ           // u[0] = 2147483650 (0x80000002)
#endif
        // Addresses use byte offsets. Find the descriptor pair on LDG.
        LDG.E $u[1], desc[AUTO][$g.64+0x8]       // u[1] = mem[2] = 2
        LDS $u[2], [$s+0x4]                      // u[2] = sm[1] = 20481 = 0x5001
        {S2} MOV $u[5], $lane                    // 0..31 across the warp
    }
    // Find both CS2R reads. ticks counts cycles from first to last issue.
}
"""

_LATENCY = """\
// {name}: dependent-chain latency. One thread runs iters x 64 dependent ops
// between two clock64() reads; cyc_per_op[0] is the cycles per op, with the
// loop's own few cycles per iteration spread over its 64 ops. Change OP to
// time another instruction; keep each op dependent on the last.
#define OP(x) __fmaf_rn(x, a, b)   // FFMA; or __fadd_rn(x, b), __fmul_rn(x, a), __fdividef(x, a)

extern "C" __global__ void chain_latency(float* cyc_per_op, unsigned long long* cycles,
                                         float* sink, float x0, float a, float b,
                                         int iters) {
    float x = x0;
    const long long t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 64; ++k) x = OP(x);
    }
    const long long t1 = clock64();
    cycles[0] = (unsigned long long)(t1 - t0);
    cyc_per_op[0] = (float)(t1 - t0) / (64.0f * (float)iters);
    sink[0] = x;                               // keeps the chain live
}
"""

_SASS_MICROBENCH = """\
// {name}: MUFU latency and throughput, in SM cycles per warp instruction.
// Run shows four cycles_per_op values per thread, in the order below.
// Compare warps in H5. For less contention try grid 1 and block 32.
// Build-only experiment: pin a dependent row to {S1}. Compare its diagnostic
// with __sass__(force, in(seed), cycles(ex)). Restore the verified version before Run.
extern "C" __global__ void sass_microbench(float* cycles_per_op, float seed) {
    unsigned ex, rs, ex4, rs4;
    // Latency. Find the register for V0 in SASS. Each MUFU feeds the next.
    // cycles inserts two CS2R reads and removes the stalls at the edges.
    // Five issues span four dependencies. EX2 computes 2^x, RSQ is rsqrt.
    __sass__(in(seed), cycles(ex)) {
        MUFU.EX2 V0, $seed
        MUFU.EX2 V0, V0
        MUFU.EX2 V0, V0
        MUFU.EX2 V0, V0
        {S2} MUFU.EX2 V0, V0
    }
    __sass__(in(seed), cycles(rs)) {
        MUFU.RSQ V0, $seed
        MUFU.RSQ V0, V0
        MUFU.RSQ V0, V0
        MUFU.RSQ V0, V0
        {S2} MUFU.RSQ V0, V0
    }
    // Throughput. Rotate four independent chains so waits can overlap.
    // Read the clock directly. Drain prior work, then time eight issue
    // gaps through the next V0. Subtract both S2 stalls (four cycles).
    // S15 lets the end clock arrive. Unsigned subtraction handles wrap.
    __sass__(in(seed), out(ex4)) {
        {S1} NOP
        {S2 B0,1,2,3,4,5} CS2R.32 V4, SR_CLOCKLO
        MUFU.EX2 V0, $seed
        MUFU.EX2 V1, $seed
        MUFU.EX2 V2, $seed
        MUFU.EX2 V3, $seed
        MUFU.EX2 V0, V0
        MUFU.EX2 V1, V1
        MUFU.EX2 V2, V2
        MUFU.EX2 V3, V3
        {S2} MUFU.EX2 V0, V0
        {S15 Y} CS2R.32 $ex4, SR_CLOCKLO
        IADD3 $ex4, -V4, $ex4, RZ
    }
    __sass__(in(seed), out(rs4)) {
        {S1} NOP
        {S2 B0,1,2,3,4,5} CS2R.32 V4, SR_CLOCKLO
        MUFU.RSQ V0, $seed
        MUFU.RSQ V1, $seed
        MUFU.RSQ V2, $seed
        MUFU.RSQ V3, $seed
        MUFU.RSQ V0, V0
        MUFU.RSQ V1, V1
        MUFU.RSQ V2, V2
        MUFU.RSQ V3, V3
        {S2} MUFU.RSQ V0, V0
        {S15 Y} CS2R.32 $rs4, SR_CLOCKLO
        IADD3 $rs4, -V4, $rs4, RZ
    }
    float* c = cycles_per_op + 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    c[0] = ex / 4.f;           // EX2 latency
    c[1] = rs / 4.f;           // RSQ latency
    c[2] = (ex4 - 4u) / 8.f;  // EX2 reciprocal throughput (lower is faster)
    c[3] = (rs4 - 4u) / 8.f;  // RSQ reciprocal throughput
}
"""


_SASS_PLAYGROUND_PLAN = """\
# CUDA Explorer plan for {name} · sass_playground   (keys: plan_generate {name, function, comments: true})
# One warp. fv and iv are the values the block reads: edit them here and run
# again, no rebuild. f and u hold ten result slots per lane (lane 0 first);
# mem is what $g points at.

grid = [1, 1, 1]
block = [32, 1, 1]

[args]
# $a   $b     $zero $nzero $inf $qnan $den
fv = [1.5, -2.25, 0.0, -0.0, inf, nan, 1.401298464324817e-45]
# $big      $imax       $imin       $beef       $m1         $three
iv = [16777217, 2147483647, 2147483648, 3735928559, 4294967295, 3]
f = { fill = "zero", n = 320 }       # $f[0]..$f[9] of lanes 0..31
u = { fill = "zero", n = 320 }       # $u[0]..$u[9] of lanes 0..31
mem = { fill = "seq", n = 64 }       # mem[i] = i
ticks = { fill = "zero", n = 32 }    # issue span in cycles per lane
"""

_LATENCY_PLAN = """\
# CUDA Explorer plan for {name} · chain_latency   (keys: plan_generate {name, function, comments: true})
# One thread, so nothing else competes for its issue slots.

grid = [1, 1, 1]
block = [1, 1, 1]

[args]
cyc_per_op = { fill = "zero", n = 1 }   # the answer: cycles per op
cycles = { fill = "zero", n = 1 }       # clock64 cycles around the whole loop
sink = { fill = "zero", n = 1 }         # the chain's last value
x0 = 1.0
a = 0.999
b = 0.001
iters = 1024                            # x 64 ops per iteration
"""


_SASS_MICROBENCH_PLAN = """\
# CUDA Explorer plan for {name} · sass_microbench
# Each thread writes EX2 and RSQ latency, then EX2 and RSQ cycles/op
# with four independent chains. Threads in a warp share issue times.
grid = [256, 1, 1]
block = [256, 1, 1]

[args]
cycles_per_op = { fill = "zero", n = 262144 }  # 256 blocks x 256 threads x 4
seed = 0.125
"""


# The multi-file project: a.cu is main and includes b.cu, because a build
# compiles one translation unit. Its lesson is in the SASS and its
# line info, so a guest who can only compile still gets all of it; the plan
# launches one of the four kernels.
_MULTI_A = """\
// {name}: a multi-file project. a.cu and b.cu hold two kernels each, and all
// four call the device functions in helpers.cuh.
//
// This page compiles one translation unit, its main file a.cu, so a.cu
// includes b.cu below rather than nvcc building each .cu on its own and
// linking them. helpers.cuh then reaches the unit twice, through a.cu
// and through b.cu, and its include guard keeps one copy.
//
// Build (Ctrl/Cmd+Enter), click a SASS row, then the stack icon in the SASS
// footer. A row inlined from a helper lists its frames, outermost first: this
// kernel's line that made the call, then the helper's line in helpers.cuh.
// The arrows step through every row that shares a frame, so you see all the
// SASS that one helper call became. poly3 is __noinline__: no frame leads
// into it, and each kernel that uses it has a CALL row instead.
#include "helpers.cuh"
#include "b.cu"

// y = a * x + b. scale_shift is inlined: its FFMA is a row of this kernel,
// and that row's line info names helpers.cuh, called from the line below.
extern "C" __global__ void axpb(const float* x, float* y, float a, float b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = scale_shift(x[i], a, b);
}

// y = clamp(poly3(x), lo, hi), the kernel the plan runs. poly3 is a CALL
// row; clamp_to's FMNMX rows are inlined and name helpers.cuh. The CALL's
// target is a copy of poly3's body in this kernel, under a label naming it.
extern "C" __global__ void poly_clamp(const float* x, float* y, float lo, float hi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = clamp_to(poly3(x[i]), lo, hi);
}
"""

_MULTI_B = """\
// b.cu: two more kernels. a.cu includes this file, since the page compiles
// one translation unit. It still includes helpers.cuh, as it would if built
// on its own, and the header's include guard makes that include a no-op.
#include "helpers.cuh"

// out = clamp(x + y, -1, 1). The FADD is this file's own line; clamp_to's
// rows are inlined, so their stack names helpers.cuh with a frame here.
extern "C" __global__ void add_clamp(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = clamp_to(x[i] + y[i], -1.0f, 1.0f);
}

// y = a * poly3(x) + b. A second CALL to poly3, from another file, to this
// kernel's own copy of its body; scale_shift's FFMA is inlined after it.
extern "C" __global__ void poly_scale(const float* x, float* y, float a, float b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = scale_shift(poly3(x[i]), a, b);
}
"""

_MULTI_HELPERS = """\
// helpers.cuh: the three device functions both .cu files call. a.cu includes
// it, and so does b.cu, which a.cu includes too, so the guard below keeps
// one copy of each function in the unit.
#ifndef HELPERS_CUH
#define HELPERS_CUH

// Inlined into every caller: its FFMA lands in the caller's SASS, and that
// row's stack shows this line called from the caller's line.
__device__ __forceinline__ float scale_shift(float x, float a, float b) {
    return x * a + b;
}

// Inlined too: a max and a min (FMNMX rows) in each caller.
__device__ __forceinline__ float clamp_to(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

// Never inlined: each caller has a CALL row, and the body (Horner's three
// FFMAs for 0.25 x^3 + 0.5 x^2 - x + 2, then a RET) is copied once into each
// kernel that calls it. Its rows name this file with no caller frame.
__device__ __noinline__ float poly3(float x) {
    return ((0.25f * x + 0.5f) * x - 1.0f) * x + 2.0f;
}

#endif  // HELPERS_CUH
"""

_MULTI_PLAN = """\
# CUDA Explorer plan for {name} · poly_clamp   (keys: plan_generate {name, function, comments: true})
# One float per thread: 256 blocks of 256 threads cover n = 65536.

grid = [256, 1, 1]
block = [256, 1, 1]

[args]
x = { fill = "randn", n = 65536 }    # around 0, where the cubic bends
y = { fill = "zero", n = 65536 }     # y[i] = clamp(poly3(x[i]), lo, hi)
lo = 0.0
hi = 4.0
n = 65536
"""


# id -> {label, doc, text, entry, plan?, needs?, min_sm?, glimpse}, in gallery
# order. ``entry`` is the kernel the plan is for; ``min_sm`` the oldest arch
# (kernel_new refuses below it); ``glimpse`` the preview's (marker, line count),
# cut from the rendered text so it cannot drift.
TEMPLATES: Dict[str, dict] = {
    "empty": {
        "label": "Empty kernel",
        "doc": "one __global__ function that writes its thread's slot",
        "text": _EMPTY, "entry": "{fn}", "glimpse": ("extern", 4)},
    "latency": {
        "label": "Latency Microbenchmark",
        "doc": "clock64 around a dependent chain: cycles per op",
        "text": _LATENCY, "entry": "chain_latency", "plan": _LATENCY_PLAN,
        "glimpse": ("const long long t0", 8)},
    "sass_playground": {
        "label": "Inline SASS Playground",
        "doc": "try a SASS instruction on edge cases and inspect its bits",
        "text": _SASS_PLAYGROUND, "entry": "sass_playground",
        "plan": _SASS_PLAYGROUND_PLAN, "needs": ("inline_sass",),
        # sm_80 and sm_89 builds load an input inside the block.
        "min_sm": 90, "glimpse": ("FADD $f[0]", 7)},
    "sass_microbench": {
        "label": "SASS Microbenchmark",
        "doc": "measure MUFU.EX2 and MUFU.RSQ latency and throughput",
        "text": _SASS_MICROBENCH, "entry": "sass_microbench",
        "plan": _SASS_MICROBENCH_PLAN, "needs": ("inline_sass",),
        "min_sm": 80, "glimpse": ("__sass__(in(seed), cycles(ex))", 7)},
    "multi_file": {
        "label": "Multi-File Project",
        "doc": "two .cu files and a shared header: inlined helpers in the "
               "SASS line info, and a CALL to a __noinline__ one",
        # text is main's; files holds its companions (files_for)
        "text": _MULTI_A, "main": "a.cu",
        "files": {"b.cu": _MULTI_B, "helpers.cuh": _MULTI_HELPERS},
        "entry": "poly_clamp", "plan": _MULTI_PLAN,
        "glimpse": ("void poly_clamp", 4)},
}

# Read the shipped source and plan together. A minimal server package without
# the demo directory can still offer the built-in templates above.
_SHORT = (
    ("demo1_alias", "Bind an expression to a name"),
    ("demo2_desc_auto", "Store through a pointer"),
    ("demo3_vregs", "Allocate singles, pairs and quads"),
    ("demo4_unroll", "Unroll a block four times"),
    ("demo5_multiblock", "Pass a value between blocks"),
    ("demo6_kitchen_sink", "Mix fixed and virtual registers"),
    ("demo7_else", "Compare against a CUDA reference"),
    ("demo8_branch", "Follow a branch and two loops"),
    ("demo9_release", "Release registers at their last read"),
    ("demo10_pred", "Guard an instruction with a predicate"),
    ("demo11_width", "Bind two 128-bit values"),
    ("demo12_desc_zero", "Share a descriptor between a load and a store"),
    ("demo13_sched", "Set and wait on a scoreboard"),
    ("demo14_fast_div", "Trade division accuracy for speed"),
    ("demo15_conservative", "Compare scheduling presets"),
    ("demo16_trace", "Find a deliberate arithmetic error"),
    ("demo17_trace_diff", "Trace two CUDA implementations"),
    ("demo18_clk", "Time plain CUDA with __clk__"),
)


def _examples():
    root = Path(__file__).resolve().parents[3] / "demos" / "inline_sass"
    if not root.is_dir():
        return
    for stem, label in _SHORT:
        title = stem.split("_", 1)[1]
        text = (root / (stem + ".cu")).read_text(encoding="utf-8")
        plan = (root / (stem + ".toml")).read_text(encoding="utf-8")
        # __clk__ builds through the inline SASS patcher too, from sm_90a.
        mark = next(m for m in ("__sass__(", "__clk__(", "__trace_diff__(") if m in text)
        inline = mark != "__trace_diff__("
        yield "example_" + title, {
            "label": label, "short": True, "text": text, "plan": plan,
            "entry": "demo_" + title, "doc": text.splitlines()[0].removeprefix("// "),
            "needs": ("inline_sass",) if inline else (),
            "min_sm": 90 if mark == "__clk__(" else 80 if inline else 0, "glimpse": (mark, 7),
        }


def _starters():
    # Fresh builds of the guided examples stay available after an upgrade,
    # without overwriting the user's edits or reusing old schedule proofs.
    root = Path(__file__).resolve().parents[3] / "demos" / "starting"
    for stem, entry, label, doc in (
        ("saxpy_fma", "saxpy", "Multiply-add rounding",
         "Compare two rounded instructions with one fused multiply-add."),
        ("scoreboards", "weighted_sum", "Manual scoreboards",
         "Track two pending loads and a store that still needs its register."),
        ("registers", "mix_pairs", "Register banks",
         "Put two products in opposite banks, then combine them in a register quad."),
        ("loopy", "loopy", "Loop trace",
         "Trace one warp and compare how many loop iterations each lane executes."),
        ("gemm", "sgemm_tiled", "Tiled matrix product",
         "Multiply two small matrices and check every result against the launch plan."),
        ("complex_math", "complex_math", "Division precision",
         "Replace __fdividef with __fdiv_rn and count the extra instructions."),
    ):
        source = root / stem / (stem + ".cu")
        plan = root / stem / (entry + ".toml")
        if not source.is_file() or not plan.is_file():
            continue
        text = source.read_text(encoding="utf-8")
        inline = "__sass__(" in text
        yield "starter_" + stem, {
            "label": label, "starter": True, "text": text, "doc": doc,
            "entry": entry, "plan": plan.read_text(encoding="utf-8"),
            "needs": ("inline_sass",) if inline else (),
            "min_sm": 80 if inline else 0, "glimpse": ("__sass__(" if inline else "__global__", 7),
        }


def _defined_at(text: str, fn: str) -> int:
    """Where kernel ``fn`` is defined in ``text``, or the end when it is not."""
    m = re.search(r"__global__[^;{]*?\b" + re.escape(fn) + r"\s*\(", text)
    return m.start() if m else len(text)


def _tutorials():
    # The longer lessons. A new workspace installs only some of them, so New
    # kernel offers every one. Each directory holds the source, one plan per
    # function and an optional build.json, whose build settings and min_sm
    # apply here as they do in an install (tutorial_bundle.BUILD_FIELDS).
    root = Path(__file__).resolve().parents[3] / "demos"
    # Kernels written for particular GPUs build for these targets only.
    b200 = ("sm_100a", "sm_103a")
    arches = {"llama1b_b200_ref": b200, "llama1b_b200_sass": b200}
    for where, label, doc in (
        ("tutorial/inline_sass_tour", "Inline SASS basics",
         "Learn the inline SASS syntax on a small matrix multiply and check it against its CUDA twin."),
        ("tutorial/sass_editing", "Edit compiled SASS",
         "Reorder the adds of a compiled row sum in the SASS editor, then undo it with History."),
        ("tutorial/raw_sass", "Raw instruction words",
         "Build a block with an exact 128-bit word, sched(exact), clobber and force, then read its warnings."),
        ("tutorial/scheduling", "Scheduling",
         "Find the NOPs between dependent HMMAs in an RNN step and win the cycles back."),
        ("tutorial/ref_twins_diffs", "References and diffs",
         "Compare a tanh GELU with an exact reference, then diff two versions."),
        ("tutorial/softmax_rows", "Row softmax",
         "Refine one reciprocal per row with two fused operations and compare it with CUDA division."),
        ("tutorial/transpose_banks", "Shared-memory banks",
         "Pad a shared tile by one column and time the transpose again."),
        ("tutorial/plans_timing", "Launch plans and timing",
         "Time a memory-bound RMSNorm with a scalar and a vector launch plan."),
        ("tutorial/pipes", "Pipes inside the SM",
         "Move exponentials between MUFU and the FMA pipes and time each split."),
        ("tutorial/mma_tile", "Tensor cores",
         "Compare a tensor core tile with scalar multiply-adds and profile both."),
        ("tutorial/tma_ring", "TMA ring",
         "Overlap tile transfers with matrix multiplication in a warp timeline."),
        ("tutorial/warp_timeline", "Warp timeline",
         "Capture decode attention and find the wait between a load and its use."),
        ("tutorial/cuda_sass_trace", "CUDA and SASS traces",
         "Find why a cross-entropy loss returns inf with a CUDA trace and a SASS trace."),
        ("tutorial/bug_hunt", "Find a bug",
         "Find the warp behind an illegal address and the wait a hung warp never left."),
        ("tutorial/crash_hang_debug", "Crashes and hangs",
         "Capture a histogram that faults and a grid-wide reduction that hangs."),
        ("starting/llama1b_b200_ref", "Llama 3.2 1B decode in CUDA",
         "The CUDA reference for the SASS megakernel, for B200 and B300."),
        ("starting/llama1b_b200_sass", "Llama 3.2 1B decode in SASS",
         "A whole decode step as one __sass__ block, for B200 and B300. "
         "Pin the CUDA version as its reference to compare them."),
    ):
        d = root / where
        source = d / (d.name + ".cu")
        plans = {p.stem: p.read_text(encoding="utf-8") for p in sorted(d.glob("*.toml"))}
        if not source.is_file() or not plans:
            continue
        build = d / "build.json"
        build = json.loads(build.read_text(encoding="utf-8")) if build.is_file() else {}
        text = source.read_text(encoding="utf-8")
        inline = "__sass__(" in text
        entry = min(plans, key=lambda fn: _defined_at(text, fn))     # where the tutorial starts
        only = arches.get(d.name)
        yield "tutorial_" + d.name, {
            "label": label, "tutorial": True, "text": text, "doc": doc,
            "entry": entry, "plan": plans.pop(entry), "more_plans": plans,
            "build": {k: v for k, v in build.items() if k in ("nvcc_policy", "extra_flags")},
            "needs": ("inline_sass",) if inline else (),
            "min_sm": 100 if only else build.get("min_sm") or (80 if inline else 0),
            "glimpse": (text.splitlines()[0], 7),
            **({"arches": only} if only else {}),
        }


TEMPLATES.update(_starters())
TEMPLATES.update(_examples())
TEMPLATES.update(_tutorials())
_TOKEN_RE = re.compile(r"\{(name|fn)\}")


def c_ident(name: str) -> str:
    """A kernel name as a C identifier (``2d-stencil`` -> ``k_2d_stencil``)."""
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name or "")) or "kernel"
    return ("k_" + s) if s[0].isdigit() else s


def _subst(text: str, name: str) -> str:
    vals = {"name": str(name), "fn": c_ident(name)}
    return _TOKEN_RE.sub(lambda m: vals[m.group(1)], text)


def render(template: str, name: str) -> str:
    """The template's source for kernel ``name``; KeyError for an unknown id."""
    return _subst(TEMPLATES[template]["text"], name)


def entry(template: str, name: str) -> str:
    """The kernel function ``template`` gives kernel ``name`` (its plan's target)."""
    return _subst(TEMPLATES[template]["entry"], name)


def plan_for(template: str, name: str) -> Optional[Tuple[str, str]]:
    """``(function, toml)`` of the template's own plan, or None for the generated default."""
    t = TEMPLATES[template]
    if not t.get("plan"):
        return None
    return entry(template, name), _subst(t["plan"], name)


def more_plans(template: str, name: str) -> List[Tuple[str, str]]:
    """``[(function, toml)]`` of a tutorial's other plans, saved after ``plan_for``'s."""
    return [(fn, _subst(text, name)) for fn, text in TEMPLATES[template].get("more_plans", {}).items()]


def build_settings(template: str) -> Optional[dict]:
    """The build record a tutorial's build.json sets (``nvcc_policy``, ``extra_flags``), or None."""
    return dict(TEMPLATES[template].get("build") or {}) or None


def files_for(template: str, name: str) -> Optional[Tuple[str, Dict[str, str]]]:
    """``(main, {relpath: text})`` of a multi-file template, main's own text
    (``render``'s) included, or None for a single-file one. kernel_new posts
    them as ``main`` + ``files``; every file substitutes the same tokens."""
    t = TEMPLATES[template]
    if not t.get("files"):
        return None
    texts = {t["main"]: render(template, name)}
    texts.update((rel, _subst(text, name)) for rel, text in t["files"].items())
    return t["main"], texts


def advanced(template: object) -> bool:
    """The inline SASS templates and the CUDA block-tracing example need a validated target."""
    row = TEMPLATES.get(template) if isinstance(template, str) else None
    return bool(row and (row.get("short") or "inline_sass" in row.get("needs", ())))


def needs(template: str) -> Tuple[str, ...]:
    """What the serve must offer to create ``template`` (``inline_sass``)."""
    return tuple(TEMPLATES[template].get("needs") or ())


def glimpse(template: str, name: str = "new_kernel") -> str:
    """The gallery card's preview, cut from the rendered text at the marker and dedented."""
    mark, n = TEMPLATES[template]["glimpse"]
    lines = render(template, name).splitlines()
    at = next((i for i, ln in enumerate(lines) if mark in ln), 0)
    cut = lines[at:at + n]
    # dedent by code lines only: a `#pragma` sits at column 0
    ind = min((len(ln) - len(ln.lstrip()) for ln in cut
               if ln.strip() and not ln.lstrip().startswith("#")), default=0)
    return "\n".join(ln[ind:] if ln[:ind].strip() == "" else ln.lstrip()
                     for ln in cut).rstrip()


def catalog() -> List[dict]:
    """The UI's list: id, label, doc, plan, needs, ``min_sm``, glimpse and a
    multi-file template's file names (main first), never the whole text."""
    out = []
    for k, v in TEMPLATES.items():
        row = {"id": k, "label": v["label"], "doc": v["doc"],
               "plan": bool(v.get("plan")), "needs": list(needs(k)),
               "glimpse": glimpse(k)}
        if v.get("starter"):
            row["starter"] = True
        if v.get("short"):
            row["short"] = True
        if v.get("tutorial"):
            row["tutorial"] = True
        if v.get("min_sm"):
            row["min_sm"] = int(v["min_sm"])
        if v.get("arches"):
            row["arches"] = list(v["arches"])
        if v.get("files"):
            row["files"] = [v["main"], *v["files"]]
        out.append(row)
    return out
