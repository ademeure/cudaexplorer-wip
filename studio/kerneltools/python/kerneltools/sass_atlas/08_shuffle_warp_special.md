# Chapter 08 — Shuffle, Warp Collective & Special Registers (`08_shuffle_warp_special`, 17 Ops)

This chapter covers all 17 intra-warp data exchange, warp vote/match/reduce, uniform/lane election, conditional select, and special system-register (`SR_*`) read instructions across `sm_75`..`sm_120a`.

---

## 1. Execution Mechanics & Measured Chip Deltas

| Opcode | Group | Throughput & Scoreboard | Measured Hardware Rules (`B200`/`B300`/`GB202`) |
|---|---|---|---|
| `SHFL` | `SHFL` (per-SM unit) | **1 SHFL unit per SM (`2 cy` SM-wide!)**; `29–31 cy` write SB release | Always arm write barrier `W` on `SHFL`. Inside `__sass__`, `SHFL` is refused unless the surrounding C++ control flow preserves warp uniformity! Prefer `REDUX` or `LDS` over butterfly `SHFL` trees on `sm_120a`. |
| `VOTE`, `REDUX`, `CREDUX`, `MATCH` | Collective | `REDUX.{SUM,MIN,MAX,AND,OR,XOR}.{S32,U32}` collapses 32 lanes into `UR*` (`W` SB `39 cy`); **`CREDUX`** is `sm_100a`/`sm_103a` only! | Replace 5-step butterfly `SHFL.BFLY` reductions with one `REDUX` (`sm_80`+). Wait on `W` before consuming `UR*`! |
| `ELECT`, `SETCTAID` | Warp / Uniform | `ELECT PT, UR4, PT` picks lowest active lane (`~2 cy` per SMSP) | Essential gate before issuing `UTMA*`/`UTC*` single-thread uniform ops. |
| `S2R`, `CS2R` | Special Regs | **`CS2R.32 Rd, SR_CLOCKLO`: `1 cy` issue, readable at `>= 4 cy` (free inside `S >= 4` windows).** `S2R`: per-SM queue (`28 cy` release, `W` SB!) | Use `CS2R.32` (plain `CS2R` writes a pair). Avoid `S2R SR_TID` inside hot loops! On `B300`, `SR_SMID` fails — read `SR_VIRTUALSMID`. Cross-GPC timing uses `SR_GLOBALTIMERLO`. |
| `BMOV`, `B2R`, `LEPC` | Sync/PC | Control/PC capture ops | `LEPC` captures current PC (used by `ks_code_cold`). |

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
REDUX.MIN.S32 UR4, R6 ;
CREDUX.MIN UR4, R6 ;              // sm_100a
ELECT PT, UR4, PT ;
SHFL.BFLY PT, R6, R4, 0x10, 0x1f ;
CS2R.32 R40, SR_CLOCKLO ;
```
