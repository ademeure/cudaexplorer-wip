# NVIDIA SASS Instruction Atlas (SM 7.5 to SM 12.0)

*Copyright (c) Aroun Demeure. Grounded directly in live `sass-isa/schemas/<arch>/schema.json`, `pipes.json`, `timing/law.json`, `silicon_legality.json`. A line card's variant peak is the `pipes.json` catalog's figure, not a measurement.*

This atlas indexes all **251 unique base mnemonics** across **7 NVIDIA architectures** (`sm_75`, `sm_80`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`) into 9 disjoint functional chapters plus 20 executable Ninja SASS recipes.

---

## 1. Chapter Map

| Chapter | Slug | Ops | Scope |
|---|---|---:|---|
| 00 | `00_index` | — | Architecture map, scheduling control words, register/reuse mechanics, lookup tools. |
| 01 | `01_fp_alu` | 31 | Scalar FP32, packed FP16/BF16, packed 2xFP32, packed 4xFP8, FP64, `MUFU`. |
| 02 | `02_int_bit_logic` | 24 | 32/64-bit integer ALU, SIMD `V*`, `LOP3`, `SHF`, `PRMT`, bit ops, `CLMAD`. |
| 03 | `03_conversion_pack` | 12 | Float/int conversions, packed `F2FP`/`I2FP`/`F2IP`/`I2IP`, `MOV`, `MOVM`, `SEL`, `NOP`. |
| 04 | `04_memory_lsu` | 25 | Global/shared/local load-store, prefetch, atomics, reductions, `LDGSTS`, `CCTL`. |
| 05 | `05_tensor_tma_tcgen05` | 33 | `HMMA`/`IMMA`/`BMMA`/`DMMA`/`QMMA`/`OMMA`, `WGMMA`/`GMMA`, `UTMA*`, `UTC*`, `LDTM`/`STTM`. |
| 06 | `06_control_pred_sync` | 34 | Branches, `BSSY`/`BSYNC`, `BRA`/`BRX`, `WARPSYNC`, barriers, `SYNCS`, `BAR`, predicates, `NANOSLEEP`. |
| 07 | `07_uniform_datapath` | 54 | Uniform `U*` datapath, `R2UR`, `S2UR`, `LDCU`, uniform FP (`UFFMA`/`UFADD`/`UFMUL`), TMA/barrier ops. |
| 08 | `08_shuffle_warp_special` | 17 | `SHFL`, `VOTE`, `VOTEU`, `REDUX`, `CREDUX`, `MATCH`, `ELECT`, `S2R`, `CS2R`, `SR_*` timers. |
| 09 | `09_system_texture_misc` | 21 | Texture/surface (`TEX`, `TLD`, `SULD`, `SUST`), attributes (`ALD`/`AST`/`IPA`), profiling, `AL2P`, `PIXLD`. |
| 10 | `10_inline_sass_idioms` | — | KernelScope `__sass__` playbook, 20 silicon-proven Ninja Recipes (`recipes.json`), and `known_wrong` myth busters. |

---

## 2. Architecture Matrix

<!-- GEN:ARCH_MATRIX -->
| Arch | Generation | Mnemonics | Variants | Notable ISA Milestones |
|---|---|---:|---:|---|
| `sm_75` | Turing | 150 | 614 | Independent thread scheduling (`BSSY`/`BSYNC`), tensor `HMMA.884`/`IMMA`, uniform datapath (`U*`). |
| `sm_80` | Ampere | 155 | 632 | `BF16`, `TF32`, `DMMA`, async copy `LDGSTS`, `ARRIVES`, `REDUX`, `S2UR`. |
| `sm_89` | Ada Lovelace | 160 | 649 | FP8 conversions (`Q*`/`F2FP`), `QMMA`, optical-flow/dual-FP32 throughput shifts. |
| `sm_90a` | Hopper | 195 | 728 | Cluster DSMEM (`ISBERD`/`ISBEWR`), `WGMMA`/`GMMA`, `UTMA*`/`TMA*`, `SYNCS` mbarrier, `CGAERRBAR`. |
| `sm_100a` | Blackwell B200 | 216 | 582 | 5th-gen `tcgen05` (`UTC*`/`LDTM`/`STTM`/`ACQBULK`), `FFMA2`/`FADD2`/`FMUL2`, `QFMA4`/`QMUL4`, `LDG.256`. |
| `sm_103a` | Blackwell B300 | 215 | 588 | B200 plus 96-B swizzle, `K=96` (`UTCOMMA.BLOCK16`), slow `IMMA`/FP64-div shifts. |
| `sm_120a` | Blackwell GeForce / GB202 | 215 | 573 | `OMMA.SF` block-scaled warp MMA, no `tcgen05`, `MOV` on FMA pipe, 16B shared. |
<!-- /GEN -->

---

## 3. Control Word Mechanics (`{S Y W R B}`)

Every SMSP on `sm_100a`/`sm_103a`/`sm_120a` has **NO dual issue**: at most 1 instruction per warp per cycle issues in program order, and uniform (`U*`) ops consume an SMSP issue slot (`1+U` on GB202, `max(1+U, 2U)` on B200). Control spans use 0-based barrier indices inside `{...}`:

- **`S1`–`S15` vs `S0` (Stall cycles):** Dependent fixed-latency chains need `S4` same-side (`4 cy`), `S5` cross-side (`ALU <-> FMA` — gap 4 reads garbage!), and `S13` from `ISETP`/`FSETP` to `@P` guard (`4 cy` to `SEL`/`FSEL`, `5 cy` on `sm_120a`). **`S0` is NOT a 1-cy fast stall:** `S0` forces `Y` in encoding and costs **33–34 cycles** per instruction in a simple stream with no load outstanding (`60` for the first on `sm_120a`, up to `75` for FP64 on B300)! Reserve `S0` strictly for `NOP` padding (`S12..S15` also force `Y`).
- **`Y` (Yield hint — active-low bit 109):** In spans, `Y` sets hardware yield bit `0` (warp may yield, capping a solo warp to `2 cy/insn` at `S1` and **clearing the `.reuse` cache**). Drop `Y` (`!Y` or omit `Y`) on dense inner-loop ALU/FMA math, yielding only periodically (`~30-50 cy`).
- **`W0`–`W5` (Write barrier set):** 0-indexed write scoreboards `0..5`. Variable-latency units (`LDG`, `LDS`, `LDSM`, `MUFU`/XU, `SHFL`, `S2R`, `REDUX`, `UTMA*`, `B300`/`GB202` FP64) arm `W` and release asynchronously. Setting `W` on fixed-latency `FFMA`/`IADD3`/`HMMA` is a hardware no-op.
- **`R0`–`R5` (Read barrier set):** Protects source registers on async consumers (`STG`, `STS`, `ATOMG`, `LDGSTS`).
- **`B0`–`B5` / `WAIT` (Wait mask):** Stalls issue until armed barrier(s) release. **Visibility rule (`D12`):** a `W`/`R` set at `S1` (`!Y`) is invisible to an immediately following `WAIT` on row `i+1` — wait at `>= S2` or interleave 1+ rows. Alternate barriers (`W0`/`W1`) across double-buffered streams.

---

## 4. Register Bank Conflicts & `.reuse`

Register files on `sm_100a`/`sm_103a`/`sm_120a` have **2 banks** (`reg_index & 1`: even vs odd). Reading multiple distinct source GPRs from the same bank in one cycle stalls `+1 cy` per extra read at the collector:

- Place `.reuse` on the **producer** (first reader) whose register stays invariant in the same **operand slot (A/B/C)** across adjacent straight-line instructions (no `Y`, no intervening `BRA`).
- **Stale-write hazard:** Writes to `Rn` do **NOT** invalidate the `.reuse` latch! Never overwrite `Rn` while another consumer still expects `Rn.reuse` in that `(slot, bank)` unless separated by `Y` or a branch.
- Interleave even/odd parity across source operands (`FFMA R_odd, R_even.reuse, R_even2, R_odd` or `EV`/`OV` in `__sass__`).

---

## 5. Fast Lookup & Agent Endpoints

- **KernelScope MCP / HTTP:**
  - `isa_skim` (`op`, `family`, `line`, `producer` + `consumer`, `recipe`, `search` + `intent`, `diff`): sub-15 ms digest of all 251 mnemonics, legality/co-issue cards, and silicon pair hazards.
  - `sass_atlas` (`chapter`: `00_index`..`10_inline_sass_idioms` / `startup` / `cheat_sheet`, or `recipe`).
  - `sass_diagnose` (exact `EIATTR_REGCOUNT`, loop resource floors, and recipe-tagged bottlenecks), `sass_banks` (`suggest: true`), `sass_check` (synchronous Rust assembly + alignment/`reg_cap`/control-span checks), and `sass_textedit` (`edits` hunks).
