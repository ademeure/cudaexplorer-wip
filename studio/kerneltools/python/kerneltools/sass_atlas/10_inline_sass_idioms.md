# Chapter 10 — Inline SASS Idioms, Recipes & Myth Busters (`10_inline_sass_idioms`)

This chapter covers KernelScope `__sass__` mechanics, the 20 silicon-proven Ninja Recipes (`isa_skim {recipe: "<id>"}`), and the 16 Known-Wrong SASS Myths.

---

## 1. KernelScope `__sass__` Mechanics

```cuda
// sm_120a: Inline __sass__ register binding, EV/OV 2-bank parity, .reuse without Y!
__sass__(in(a), in(b), out(acc)) {
    {S1 W- R- B-} FFMA $acc, $a.reuse, $b, RZ
    {S4 W- R- B-} FFMA $acc, $a, $b, $acc
}
```

- **Bindings & Virtual Pools:** Use `in(name)`, `out(name)`, `inout(name)` (`_64`, `_128` widths) and virtual pools: `V0..` (any GPR), **`EV0..` (even bank)**, **`OV0..` (odd bank)**, `D0..` (even pairs), `Q0..` (`%4` quads), `UV0..` (uniform), `VP0..` (predicates). Indirect global pointers require `desc[AUTO][$ptr.64+0x10]` (`desc[AUTO]` lowers to KernelScope's 2-UR constant descriptor).
- **`.reuse` & Yield (`Y`) Rule:** **NEVER set `Y` on or right after a `.reuse` producer** (`Y` clears `.reuse` and caps 1 warp to `2 cy/insn`!). And remember writes do NOT invalidate `.reuse` -> never overwrite a `.reuse` register before its last consumer.
- **Scheduler Modes (`sched`):** `nvidia_mimicry` (default contract, aliases `exact_safe` / `nvidia_safe`; used by `kbox_reschedule` & `__sass__`), and `nvidia_mimicry+rows` (`unsafe_measured`) / `exact` (`__sass__` & `sass_textedit` ONLY; marks `below_contract`, required for single-acc `sm_120a` `HMMA` interlocks — NEVER legal on B200/B300 or F16 `HMMA`!).

---

## 2. 20 Ninja SASS Recipes (`isa_skim {recipe: "<id>"}`)

Query SASS patterns and their limits on demand via `isa_skim {recipe: "<id>"}` (or `sass_atlas {recipe: "<id>"}`):

| Recipe ID | Arches | Contract | When to Apply (`sass_diagnose` Symptom) |
|---|---|---|---|
| `mxfp4_f2fp_scale_fold` | `120a/100a/103a` | default | Fold E8M0 scale into 3-op `F2FP.BF16.E2M1.UNPACK_B` + `EV`/`OV` |
| `ffma_serpentine_banks_reuse` | `120a/100a/103a` | default | Serpentine 2-bank `FFMA` parity + slot-A/B `.reuse` + drop `Y` |
| `hmma_single_acc_interlock` | `120a` | `below_contract` | Single-acc F32/S32 `HMMA` 16-cy interlock (`mma_chain` pattern) |
| `hmma_epilogue_half_split` | `120a/100a/103a` | both | Consume `D0/D1` at `+20 cy`, `D2/D3` at `+28 cy`, drop blocking `volatile` |
| `packed_fma_alu_rescue` | `120a/100a/103a` | default | Interleave `HFMA2`/`HADD2` (`fma_both`) with Class-A ALU (`2.0` -> `1.0 cy`) |
| `bf16_f16_alu_unpack` | `120a/100a/103a` | default | Replace XU `F2F`/`F2I` (`1/8`) with `F2FP`/`I2FP` (`1/2`) or `PRMT 0x1044/0x3254` |
| `multi_scoreboard_ldg_split` | `120a/100a/103a` | default | Split `LDG.128`/`256` streams across `W0`/`W1` and vectorize narrow `LDG.E` |
| `bra_u_uniform_skip` | `120a/100a/103a` | default | Replace `@P BRA` with `UISETP` + `BRA.U !UP0, target` (operand 0 pred!) |
| `bar_defer_blocking_overlap` | `120a/100a/103a` | default | Emit `BAR.SYNC.DEFER_BLOCKING 0x0` early, overlap ALU before sync |
| `lds_ldsm_swizzle_pitch` | `120a/100a/103a` | default | XOR-swizzle SMEM tiles, pack `.128`, drop `Y` on tight `LDS`/`LDSM` loops |
| `xu_smsp_slot_spread` | `120a/100a/103a` | default | Spread `MUFU`/`XU` work across SMSPs (`SR_VIRTID%4`), batch 4+ before `B0` |
| `slow_fp64_regc_dfma_batch` | `120a/103a` | default | Replace `DADD`/`DMUL` (`19 cy`) with `3-reg DFMA` (`16 cy`) + `W` SB! |
| `ur_address_and_uniform_fp` | `120a/100a/103a` | default | Hoist invariants to `UR`/`UFFMA` (noting `1+U` / `max(1+U, 2U)` slot cost) |
| `bitcraft_lop3_prmt_shf` | `120a/100a/103a` | default | Fold logic into `LOP3.LUT`, rotates into `SHF.R.W.U32`, GF2 into `CLMAD.LO` |
| `inline_sass_shfl_and_desc` | `120a/100a/103a` | default | Safe `SHFL` uniformity, `REDUX` replacement, `desc[AUTO]`, `LDG.256` quad order |
| `cs2r_free_stall_stamp` | `120a/100a/103a` | default | Read `CS2R.32 Rd, SR_CLOCKLO` (`>= 4 cy`), never `S2UR` inside timing brackets |
| `tcgen05_ts_sttm_b300_k96` | `100a/103a` | default | `B300` `K=96` `UTCOMMA` (`TMEM` `A`, 96B swizzle), `UTMA*` + `LDTM`/`STTM` overlap |
| `tma_4ur_and_gb202_cta` | `120a/100a/103a` | default | 4-UR TMA limit, GB202 `.shared::cta`, SM-pair write sharing (`32 B/cy`) |
| `atomic_sector_packing` | `120a/100a/103a` | default | Use `REDG` (fire-and-forget), `ATOMS.POPC.INC.32 RZ, [R4+UR4]`, 32-B writes |
| `known_wrong_myths` | `120a/100a/103a` | reference | Printable audit list of the 16 high-cost Blackwell SASS myths |

---

## 3. Known-Wrong Myths (Measured Silicon Counter-Proofs)

| Myth (Do NOT Do This) | Silicon Reality (`sm_120a` / `sm_100a` / `sm_103a`) |
|---|---|
| `.reuse` goes on consumer or clears after write | Sits on **producer** row (`slot`, `bank`); writes NEVER invalidate `.reuse` -> stale reads! |
| Write `W` SB protects fixed ALU/FMA/HMMA or B200 FP64 | No-op on ALU/FMA/HMMA/B200-FP64; MANDATORY on XU and B300/GB202 FP64! |
| `S0` is a 0-cycle or 1-cycle fast stall | Costs **33–34 cy** per instruction in a simple stream with no load outstanding (`60` for the first on `sm_120a`, up to `75` for FP64 on B300) and forces `Y`! Use `S1..S11` without `Y`. |
| Uniform `U*` ops execute free in parallel (dual issue) | NO dual issue: shares SMSP issue slot (`1+U` GB202, `max(1+U, 2U)` B200). |
| `PRMT 0x5410` unpacks BF16x2 to FP32 | `0x5410` zero-extends u16! Use **`0x1044`** (low BF16 -> FP32) and **`0x3254`** (high BF16 -> FP32). |
| `HADD2.F32` / `MOV` / `IADD.64` rules don't vary | `HADD2.F32 Rd, -RZ, Rx` is legal exception; `sm_120a` `MOV` steers FMA-side (`5 cy`); `IADD.64` takes 2 slots. |
| `F2FP.F16.E2M1` takes `.H0`, `.RS` works on `sm_120a` | Only `.BF16.E2M1.UNPACK_B` takes 3rd `.H0` scale; `.RS` is illegal on `sm_120a`! |
| `@!UP0 BRA.U` or 1-indexed `W1..W6` | `BRA.U !UP0, target` (operand 0); KernelScope spans use 0-indexed `W0..W5`/`B0..B5`. |
