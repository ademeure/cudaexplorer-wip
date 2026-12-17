# Chapter 08 — Shuffle, Warp Collective & Special Registers (`08_shuffle_warp_special`, 17 Ops)

This chapter covers all 17 intra-warp data exchange, warp vote/match/reduce, uniform/lane election, conditional select, and special system-register (`SR_*`) read instructions across `sm_75`..`sm_120a`.

---

## 1. Execution Mechanics & Measured Chip Deltas

| Opcode | Group | Throughput & Scoreboard | Measured Hardware Rules (`B200`/`B300`/`GB202`) |
|---|---|---|---|
| `SHFL` | `SHFL` (`lsu` on `sm_103a`) | B200/B300: `SHFL.BFLY` `24.0 cy` (`3.79 cy/op`, `1.0/SM/cy`), `SHFL.IDX` `26.0 cy`; GB202: `29.0` / `31.0 cy` (`0.5/SM/cy`, 1 unit/SM) | Always arm write barrier `W` on `SHFL`. Inside `__sass__`, `SHFL` requires warp uniformity (emit `WARPSYNC.ALL` after divergent `@P BRA`). Use `CREDUX`/`REDUX` instead of 5-round `SHFL.BFLY` trees wherever supported; FP32 sums still need `SHFL.BFLY`. |
| `CREDUX` | Collective (`alu`, `sm_100a`/`sm_103a` only) | `CREDUX.MIN`: **`17.8 cy` lat, `2.46 cy/op` (`2.000` dense), `>= 1.74/SM/cy`** (per-SMSP ALU; absent on `sm_120a`) | **Much faster than `REDUX` and `SHFL`:** `CREDUX.MIN` achieves `2.5×` lower latency & `4.6×` faster 1-warp rate vs `REDUX.SUM`/`.OR`+`MOV UR→R` (`44.0 / 11.4 cy`), `>= 3.5×` SM throughput vs `REDUX.OR` (`0.50/SM/cy`), and `7.9× / 12×` vs a computed 5-round `SHFL.BFLY` tree (`140 / 29.5 cy`) `[E0428, E0433, E0435]`. Collapses 32 lanes directly to `UR*` (zero `R2UR`), `.reuse` on `Rs`, grammar `CREDUX.{MIN,MAX,MINABS,MAXABS}[.{S32,F32}][.NAN]` (implicit unsigned u32 when untyped). |
| `REDUX`, `VOTE`, `MATCH` | Collective (`adu` / `alu`) | `REDUX[.{SUM,MIN,MAX,OR,XOR}][.S32]` (bare `REDUX` = AND, untyped = unsigned): `REDUX.SUM`/`.OR`+`MOV UR→R` **`44–45 cy` lat, `11.4–11.5 cy/op`**; `REDUX.OR` **`0.50/SM/cy`** (shared ADU; 1 warp = `0.089/cy`, `W` SB) | Use `REDUX` for integer `SUM`/bitwise ops (and on `sm_120a`, which lacks `CREDUX`). Wait on `W` before consuming `UR*`. `MATCH.ANY` spans `17×` on one instruction `[E0435]` and `10.34×` (`36.5 cy` at `<= 2` groups → `377.5 cy` with full values and `<= 32` groups; distinct count not read back) in a 4-instruction chain `[E0433]`. |
| `ELECT`, `SETCTAID` | Warp / Uniform | Bare `ELECT PT, UR4, PT`: **1 issue slot** (`2.000 cy/op` yield-clear) | Hand-write bare `ELECT` on hot paths: PTX `elect.sync` with a runtime member mask emits 6 ops + `BSSY`/`WARPSYNC.COLLECTIVE` (`+33–34 cy` `[E0428, E0435]`). |
| `S2R`, `CS2R` | Special Regs | **`CS2R.32 Rd, SR_CLOCKLO`: `2 cy` issue, readable at `>= 4 cy` (free inside `S >= 4` windows).** `S2R`: fresh at `22 cy` on B200/B300 and `26 cy` on GB202 (`W` SB!) [E0434] | Use `CS2R.32` (plain `CS2R` writes a pair). Avoid `S2R SR_TID` inside hot loops! On `B300`, `SR_SMID` fails — read `SR_VIRTUALSMID`. Cross-GPC timing uses `SR_GLOBALTIMERLO`. |
| `BMOV`, `B2R`, `LEPC` | Sync/PC | Control/PC capture ops | `LEPC` captures current PC (used by `ks_code_cold`). |

### Why `CREDUX` Wins on B200/B300 (`sm_100a` / `sm_103a`) — Best Uses & Limits

- **Why it is faster:** `REDUX.OR` saturates at `0.50/SM/cy` on one shared ADU across all 4 SMSPs (`REDUX.SUM`/`.OR`+`MOV UR→R`: `44.0 cy` latency; one warp stalls at `0.089/cy`). `CREDUX.MIN` runs on the per-SMSP ALU (`>= 1.74/SM/cy` at W=8 and still rising, `17.8 cy` latency, `2.46 cy/op` `[E0428, E0433]`).
- **Best uses:** Replace 5-round `SHFL.BFLY` + `FMNMX`/`IMNMX` trees with one instruction writing directly into `UR*`:
  - **Warp-wide softmax max:** `CREDUX.MAX.F32.NAN UR4, R6` (omit `.NAN` to ignore NaNs).
  - **FP8 / NVFP4 / MXFP4 block absmax scaling:** `CREDUX.MAXABS.F32 UR4, R6` (warp `max(|x|)` directly into a uniform scale register).
  - **Single-hit uniform broadcast into `UR*`:** When 1 lane holds a non-zero value and 31 lanes hold `0`, `CREDUX.MAX UR4, R6` broadcasts it straight into `UR4` with zero `R2UR` or `SHFL`.
  - **Top-k / integer bounds & max value:** `CREDUX.MAX UR4, R6` (unsigned u32) / `CREDUX.MIN.S32 UR4, R6`. Note `CREDUX.MAX` returns the winning **value** only — pair with an equality compare + ballot (or pack `(value, ~lane)` in one u32) to recover the winning lane index!
- **Constraints:** `sm_100a` / `sm_103a` only (no `CREDUX` on `sm_120a` GB202); only `CREDUX.MIN` was directly timed in `[E0428, E0433]` (other `{MAX,MINABS,MAXABS}` / `.F32` forms share opcode `CREDUX_02CC`); no FP32 `SUM` (use `SHFL.BFLY` + `FADD` for float sums, `REDUX.SUM` for integer sums). Let KernelScope's scheduler place the `UR*` consumer wait/spacing cleanly.

### Key `SR_*` Registers for Instrumentation

- `SR_CLOCKLO` / `SR_CLOCKHI`: 32-bit/64-bit SM cycle counter (one per SM; per-GPC epoch; read low 32 bits with `CS2R.32`).
- `SR_GLOBALTIMERLO` / `SR_GLOBALTIMERHI`: GPU-wide `32 ns` wall-clock timer; pair consecutive `CS2R.32 SR_CLOCKLO` + `CS2R.32 SR_GLOBALTIMERLO` over `>= 1 ms` windows to measure exact SM MHz under load.
- `SR_TID_X`, `SR_CTAID_X`, `SR_LANEID`, `SR_VIRTUALSMID`: Thread, CTA, lane, and virtual SM IDs (`S2R` takes `W` barrier).

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:08_shuffle_warp_special -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `SHFL` | all 7 | `lsu` | 2cy / - | BFLY, DOWN, IDX, UP | `P, R, R, R, R`; `P, R, R, R, I` | D = A from another lane |
| `VOTE` | all 7 | `alu` | 1cy / 4/5 | ALL, ANY, EQ | `R, P, P` | D = ballot(Ps) |
| `VOTEU` | all 7 | `uniform` | 1cy / - | ALL, ANY, EQ | `UR, UP, P` | UPd, UD = warp_vote(Ps) |
| `MATCH` | all 7 | `adu` | 4cy / - | ALL, ANY, U64 | `P, R, R` | D = lane_mask(A == other_lanes) |
| `REDUX` | sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_120a | `adu` | 4cy / - | MAX, MIN, OR, S32, SUM, XOR | `UR, R` | UD = warp_reduce(A) |
| `CREDUX` | sm_100a/103a | `alu (on sm_100a)` | - / - | F32, MAX, MAXABS, MIN, MINABS, NAN, S32 | `UR, R` | UD = coupled_reduce(A) |
| `ELECT` | sm_90a+ | `alu` | 2cy / 4/5 | IGNOREKILL | `P, UR, P`; `P, UR, UR` | Pd = one_active_lane() |
| `S2R` | all 7 | `lsu` | 2cy / - | - | `R, CONST` | D = special register |
| `CS2R` | all 7 | `alu` | 1cy / 6 | 32 | `R, CONST` | D = special register (64-bit) |
| `B2R` | all 7 | `adu` | - / - | RESULT, WARP | `R, P, I` | D = barrier_state(B) |
| `BMOV` | all 7 | `cbu` | - / - | 32, 64, CLEAR, PQUAD | `R, CONST`; `CONST, R` | B_dst = B_src |
| `LEPC` | all 7 | `alu` | 2cy / 4/5 | - | `R`; `R, I` | D = current_PC |
| `RPCMOV` | all 7 | `alu` | - / - | 32, 64 | `CONST, R`; `R, CONST` | D = return_PC |
| `GETLMEMBASE` | all 7 | `adu` | - / - | - | `R` | D = local_mem_base |
| `SETLMEMBASE` | all 7 | `misc` | - / - | - | `R` | set local_mem_base = A |
| `SETCTAID` | all 7 | `adu` | - / - | X, Y, Z | `R` | set CTA id register |
| `PMTRIG` | all 7 | `control` | - / - | - | `P, I` | emit perfmon trigger |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
CREDUX.MIN UR4, R6 ;              // sm_100a/103a: u32 warp min (17.8 cy vs 44 cy REDUX, 140 cy SHFL tree)
CREDUX.MAX.F32.NAN UR4, R6 ;      // sm_100a/103a: f32 warp max (softmax / argmax) -> UR4
CREDUX.MAXABS.F32 UR4, R6 ;       // sm_100a/103a: f32 warp absmax (FP8/FP4 block scale) -> UR4
REDUX.SUM.S32 UR4, R6 ;           // integer sum (ADU; +MOV UR->R ~44-45 cy, wait W SB)
ELECT PT, UR4, PT ;               // 1-slot lane election (avoids +34 cy PTX runtime-mask sequence)
SHFL.BFLY PT, R6, R4, 0x10, 0x1f ;
CS2R.32 R40, SR_CLOCKLO ;
```
