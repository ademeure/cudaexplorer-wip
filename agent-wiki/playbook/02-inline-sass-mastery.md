# 02 — Minimal-Instruction Pure Inline SASS (`__sass__`)

Write **one coherent whole-scope `__sass__` block** per independent kernel scope paired with a CUDA `else` twin — owning addressing, scoreboards, loop, compute, and stores prevents `ptxas` burst regrouping, spills, and L1I bloat. Syntax & refusals: `help {topic: "inline_sass" | "inline_sass_reference" | "inline_sass_refusals"}`.

## 1. Whole-Scope `__sass__` & Exact Verification
```cuda
extern "C" __global__ void my_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
  __sass__(in_64(x), in_64(y), in(n)) {
    // Own addressing, scoreboards, loop, compute, stores, and back-edge.
  } else {
    // Simple CUDA C twin (verification oracle).
  }
}
```
- **Verify against `else`:** Always pass **`ref: "stated"`**: `run {name, function, compare: true, ref: "stated", repeat: 5}` (or `ref_compare`). Plain `compare: true` without `ref` refuses `409 marker_twin_not_runnable`. Bare `__sass__` without `else` (e.g. `llama1b_b200_sass.cu`) needs a pinned CUDA reference via `ref_set`.
- **`trace {scope: "block"}` diffs binders only:** Pointer-only blocks still need full output readback (`run {compare: true, ref: "stated"}`).
- **Binders & `.FTZ`:** Use **`out(r)`** (not `inout`) for pure results to omit dead init ops (`mcp_help.py:124`). Under default fast-math, match CUDA's `.FTZ` on SASS FP32 ops (`FADD.FTZ`, `FFMA.FTZ`, etc.) or compile `--no-fast-math` (`mcp_help.py:157`).

## 2. Named VRs (`UR0..UR79`) & Linear-Scan Hygiene
- **Pools (`scratch_syntax 2`):** Vector `V_*`, `EV_*`/`OV_*` (even/odd bank), `D_*` (`.x/.y`), `Q_*` (`.x/.y/.z/.w`), `X_*` (`.0..7`/`.q0/.q1`); Uniform `UV_*`, `UD_*`, `UQ_*`; Predicates `VP_*`, `UVP_*`. Mark last-use binders `!x`.
- **Uniform budget (`UR0..UR79` on Blackwell `[E0339]`):** `UR`s never count toward the 128-GPR cap and never spill, but exhaustion fails with **`uniform_pressure`** (vector/pred exhaustion reports `scratch_pool_dry`; `desc[AUTO]` reserves 2 URs) — alias disjoint `UV_*`/`UD_*` across sequential roles.
- **Keep regs `<= 128` (`0` spills):**
  1. **Pool short-lived temps (`V_tmp0..V_tmp4`):** Distinct single-use names don't coalesce aggressively across blocks (pooling cut one real kernel by dozens of regs `[U: observed B300]`).
  2. **Sequential layout, bottom teardown:** Hot loops → sequential role bodies → cold helpers → **one `teardown_entry` at the bottom** with `0` live-in VRs (backward jumps across teardown merge role live intervals into register OOR!).
  3. **Init whole tuples before loops:** Sub-register/predicated writes (`X_w0.q0`, `D_p.x`) don't kill parent live ranges across back-edges, and path-insensitive definite-write checks reject uninitialized predicated reads after shared subroutines — zero whole tuples in the role prologue.

## 3. High-Leverage Blackwell ISA Ops (`sm_100a` / `sm_103a`)
- **`CREDUX` (`sm_100a` / `sm_103a`, absent on `sm_120a`):** Runs on per-SMSP ALU instead of shared-ADU `REDUX` — see [uarch/pipes-and-rates.md](../uarch/pipes-and-rates.md#warp-primitives) for exact measured rates (`CREDUX.MIN`: `17.8 cy`, `>= 1.74/SM/cy` `[E0428, E0433]`). Use `CREDUX.{MIN,MAX,MINABS,MAXABS}[.{S32,F32}][.NAN] URd, Rs` (implicit u32 when untyped, direct `UR*` dest) for warp softmax max (`MAX.F32.NAN`), FP8/FP4 block absmax (`MAXABS.F32`), single-hit uniform broadcast into `UR*` (1 non-zero lane, 31 zeros), and top-k/max values (pair with compare/ballot or packed key to recover argmax lane index). Float sums still use `SHFL.BFLY`; integer sums use `REDUX.SUM`.
- **Bare `ELECT PT, URd, PT`:** 1 slot vs `+33–34 cy` for runtime-mask PTX `elect.sync` `[E0428, E0435]`.
- **`SEL Rd, Rd, imm, !VP`:** Reads `VP` as data (`4 cy` `[R0005]`), avoiding `@VP MOV`'s `13 cy` guard stall.
- **`SYNCS.EXCH.64` for mbarrier init/re-init:** Avoids Blackwell's 16-line SYNCS writeback-cache deadlock from bare `STS.64` `[E0582, E0584, U: observed B300]`; wait its read SB at stall `>= 2` `[E0596]`, and never overlay non-mbarrier data on mbarrier SMEM.
- **`WARPSYNC.ALL` & `BAR.SYNC` `S >= 6`:** Emit `WARPSYNC.ALL` at reconvergence after divergent `@VP BRA` before `BAR.SYNC`/`SHFL`/`VOTE`. Hand-written `BAR.SYNC*` before `LDS`/`STS` needs stall `>= 6` (bit clear) or `>= 5` (bit set) `[R0055, E0634, E0638, E0639, E0653]`.
- **Proxy fences inside `__sass__`:** **`FENCE.VIEW.ASYNC.T`** (`tcgen05.wait::st`, required after queued `STTM` before `a_full` arrive — see `llama1b_b200_sass.cu:794–796` and `[E0591]`) **passes the binder**. Only `FENCE.VIEW.ASYNC.S` / `.G` refuse with `proxy_fence_half` (because `MEMBAR.ALL.CTA` cannot be written inside a block): emit `fence.proxy.async` in CUDA after the block with its `fence` option, or explicitly justify `force`.

## 4. Scoreboards, `.reuse`, Banks & Manual-Stall Discipline
Scoreboards are **per-warp**; cross-warp sync uses SMEM mbarriers (`SYNCS.ARRIVE` + `SYNCS.PHASECHK.TRANS64.TRYWAIT`) or `BAR.SYNC`.
1. **Multi-`LDG` bursts without reaching-WAW serialization (0 extra NOPs):** Put the required drain mask on **load #1** (`llama1b_b200_sass.cu:766,1452`, preserving live waits like `B1`), keeping loads `#2+` `B-`.
2. **Isolate auxiliary barriers in streaming warps:** Pin helper `REDG`/`STS`/`LDG` in `W0..7` to `W0`/`R0` + `B0` so auto-allocated `R4`/`W2..5` never leak into streaming `LDG.E.256` loops.
3. **Late-read stores & queued `tcgen05` URs:** Arm `STG` on `R*` at **arming stall `S2`** (`S4+` under store-queue saturation wrote another register's value on `STG` `[E0081]`; apply `S2` conservatively to `STS`/`STTM` too), wait `B*` before overwriting sources. Protect queued `tcgen05` URs behind explicit rotating read SBs (e.g. 4-way `{S1 R1..R4}` with rotating UR sets, keeping global loads/stores off those `R` SBs, T17 `[E0591, U: observed B200/B300]`). For `UTCQMMA` loops, never reuse one `UD` across consecutive MMAs (auto-sched emits `{S1 W- R0 B-} UTCQMMA → {S2 B0} UIADD3 → {S15 Y} UIADD3`, serializing at `66–77 cy/MMA`); issue **`2×4` disjoint-UR bursts** keeping `(tmem[UD_idK], idesc[UD_idK.y])` as the same even-odd `UD` pair (`12 cy/MMA`, `0` code-size increase `[U: observed B300]`).
4. **`.reuse` & 2-bank parity:** `.reuse` with bit 109 clear is unresolved (`uarch/pipes-and-rates.md`); keep `!Y` (stalls `1..11`) on `.reuse` producers and clear `.reuse` before overwriting (`writes never invalidate .reuse` `[E0521, E0532]`). Bank conflicts cost cycles only when bank reads bind (`cy/op = max(pipe floor, stall, busiest bank reads)` `[E0529, E0531]`).
5. **Keep auto-scheduling on!** Manual `{S<n>}` overrides safety checks — see [04-pitfalls-and-dead-ends.md](04-pitfalls-and-dead-ends.md) and [uarch/known-wrong.md](../uarch/known-wrong.md) for all silicon spacing floors (`4/5` ALU/FMA, `5` `IMAD.WIDE→LSU`, `7` `R2UR→UTC*MMA` B-desc hi, `8/12` `UIADD3/R2UR→vec mem UR`, `13` `ISETP→@P`, `15` `HMMA`, `W`-wait `XU`/B300 `FP64`, never `S0`).

## 5. Control Flow, Compression & Assembler Quirks
- **Uniform CFG & `NANOSLEEP` (`reconverge`):** Hoist `UISETP` 4–6 ops before `BRA.U !UP0, target` (operand 0 pred — never `@!UP0 BRA.U`). Even an unconditional `NANOSLEEP` reachable after divergent branching triggers **`reconverge`** (even with `WARPSYNC.ALL`!) — keep sleeping paths reachable strictly via warp-uniform `BRA.U` branches.
- **Code compression:** Pre-flipped lap-0 mbarriers (`1ull << 63`), `UR2UP UPR, UV_ret, mask` shared trampolines (`mask` must cover **all** return `UP` bits: `0x6` for `UP1..2`, `0x1e` for `UP1..4`), `c[0x3]` `LDCU.128` tables, and ALU conversions (`F2FP.BF16.F32.PACK_AB`, `PRMT 0x1044/0x3254`, `FADD2.FTZ.RM ..., -0.0`).
- **Assembler quirks (`sm_103a`):** Omit `+0x0` on `LDG`/`STG`; no double-immediate `IMAD`; `PLOP3.LUT(..., PT, imm)` uses `0xfc` (`A|B`) and `0xc0` (`A&B`), NOT `0xfe`; compare bit-packed EOF unsigned `== -0x1` (not signed `< 0`).
- **CPU audit (applied patch!):** `propose_version` reports the pre-apply marker census — always inspect the applied patch via **`sass_range {name, function, patch_id, opcodes: true}`**, `sass_diagnose`, `sass_textedit {dump_only: true, columns: ["live", "bif"]}`, and `sass_banks` (plus `all_exact` & `all_safe` in `sass_check`).
