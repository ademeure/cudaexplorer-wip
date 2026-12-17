# Chapter 06 — Control Flow, Predicates & Synchronization (`06_control_pred_sync`, 34 Ops)

This chapter covers all 34 branching, convergence (`BSSY`/`BSYNC`), subroutine, return, trap/exit, hardware barrier (`BAR`/`SYNCS`), predicate manipulation, and `NANOSLEEP` instructions across `sm_75`..`sm_120a`.

---

## 1. Execution Pipes & Hazard Rules

| Subgroup | Mnemonics | Notes & Measured Behavior |
|---|---|---|
| Branches & Convergence | `BRA`, `BRX`, `BRXU`, `JMP`, `JMX`, `JMXU`, `BSSY`, `BSYNC`, `BREAK`, `WARPSYNC`, `CALL`, `RET`, `EXIT`, `KILL` | **`BRA.U` takes the uniform predicate as operand 0** (`BRA.U !UP0, target`), never `@!UP0 BRA.U`! Place `BSSY` outside tight loops or use branchless `FSEL`/`SEL`/`LOP3`. Avoid divergent `@P BRA` on loop tails when `UISETP` + `BRA.U` applies. |
| Barriers & `mbarrier` | `BAR`, `DEPBAR`, `SYNCS`, `ARRIVES`, `LDGDEPBAR`, `MEMBAR`, `FENCE`, `ERRBAR` | **`BAR.SYNC.DEFER_BLOCKING 0x0`** arrives early and overlaps trailing ALU before stalling at convergence (`bar_defer_blocking_overlap`). **`DEPBAR.LE`** requires stall >= `3` on `sm_120a` before consuming released regs. `SYNCS` (`sm_90a`+) implements hardware `mbarrier` (`SYNCS.PHASECHK.TRANS64 P0, [R2+URZ], R4`). |
| Predicate Operations | `P2R`, `R2P`, `PLOP3`, `CSMTEST` | `P2R`/`R2P` pack/unpack `P0..P6` into a GPR; `PLOP3.LUT` folds 3 predicate logic ops in 1 cycle (`imm8` truth table). |
| Sleep & Yield | `NANOSLEEP`, `YIELD`, `BPT` | `NANOSLEEP` sleeps at least the **next power of two** above an immediate in `[32, 32768]` ns; pass `2^k - 1` (`63`, `127`, ..., `32767`) for backoff, `1` for shortest pause. |

### Branch, Barrier & Predicate Guard Timing

- Writing `P0` with `ISETP`/`FSETP`/`HSETP2` and guarding `@P0` costs **`13 cy` (`S13`, 64-bit `14 cy`)** on Blackwell; reading `P0` as data (`SEL`/`FSEL`/`IADD3.X`) costs only **`4 cy`** on `sm_100a`/`sm_103a` and **`5 cy`** on `sm_120a` (`6` for `SEL`/`FSEL` after a 64-bit compare).
- `UISETP`/`UPLOP3` -> `BRA.U` needs **`8 cy`** (`guard`: `10`, `data`/`chain`: `4`).
- Arm `STG` with a read scoreboard `R*` at **arming stall `S2`** (`S4+` under store-queue saturation wrote another register's value on `STG` `[E0081]`; apply `S2` conservatively to `STS`/`STTM` too), and wait on `B*` before overwriting source GPRs. `EXIT` removes exited threads cleanly from subsequent `SYNCS`/`WARPSYNC` masks.

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:06_control_pred_sync -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `BRA` | all 7 | `cbu` | - / - | ANY, CONV, DEC, DIV, INC, NOT_TID0, U | `P, I`; `P, UP, I` | PC ← target |
| `BRX` | all 7 | `cbu` | - / - | DEC, INC | `P, R, I` | PC += reg_offset |
| `BRXU` | all 7 | `control` | - / - | CONV, DEC, DIV, INC, U | `P, UR, I` | PC += ur_offset |
| `JMP` | all 7 | `control` | - / - | ANY, CONV, DEC, DIV, INC, U | `P, I`; `P, UP, I` | PC = target |
| `JMX` | all 7 | `cbu` | - / - | DEC, INC | `P, R, I` | PC = reg_target |
| `JMXU` | all 7 | `control` | - / - | CONV, DEC, DIV, INC, U | `P, UR, I` | PC = ur_target |
| `CALL` | all 7 | `cbu` | - / - | ABS, NOINC, REL | `P, R, I`; `P, I` | call subroutine target |
| `RET` | all 7 | `cbu` | - / - | ABS, NODEC, REL | `P, R, I`; `P, UR, I` | return from subroutine |
| `EXIT` | all 7 | `cbu` | - / - | KEEPREFCOUNT, NO_ATEXIT, PREEMPTED | `P` | end the thread |
| `PREEXIT` | sm_90a+ | `adu` | - / - | - | `` | signal dependent grid pre-exit |
| `KILL` | all 7 | `cbu` | - / - | - | `P` | kill thread |
| `BPT` | all 7 | `cbu` | - / - | INT, TRAP | `I` | trigger breakpoint / trap |
| `YIELD` | all 7 | `cbu` | - / - | - | `P` | hint warp scheduler to yield |
| `NANOSLEEP` | all 7 | `cbu` | - / - | CLEAR, RAND, SYNCS, WARP | `P, R`; `P, I` | sleep for ~A ns |
| `BSSY` | all 7 | `cbu` | - / - | RECONVERGENT, RELIABLE | `P, CONST, I` | set convergence barrier B to target |
| `BSYNC` | all 7 | `cbu` | - / - | RECONVERGENT, RELIABLE | `P, CONST` | wait on convergence barrier B |
| `BREAK` | all 7 | `cbu` | - / - | RELIABLE | `P, CONST` | break convergence barrier B |
| `WARPSYNC` | all 7 | `cbu` | - / - | ALL, COLLECTIVE, EXCLUSIVE | `P, R, I`; `P, I` | converge threads in mask |
| `ENDCOLLECTIVE` | sm_90a+ | `adu` | - / - | - | `P` | end collective mask region |
| `BAR` | all 7 | `adu` | - / - | AND, ARV, DEFER_BLOCKING, OR, POPC, RED, SCAN, SYNC | `R, R, P`; `R, I, P` | block-wide barrier |
| `DEPBAR` | all 7 | `control` | - / - | LE | `CONST, I, CONST`; `CONST, UR, CONST` | wait until scoreboard <= N |
| `LDGDEPBAR` | sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_120a | `lsu` | - / - | - | `` | order prior LDGSTS onto depbar |
| `MEMBAR` | all 7 | `lsu` | - / - | ALL, ASYNC, CTA, GPU, MMIO, PARTIAL, SC, SM, ... | `` | memory barrier at scope |
| `FENCE` | sm_90a+ | `lsu` | - / - | ASYNC, G, S, VIEW | `` | memory ordering fence at scope |
| `ERRBAR` | all 7 | `control` | - / - | - | `` | wait for prior memory/error completion |
| `CGAERRBAR` | sm_90a+ | `adu` | - / - | - | `` | cluster error barrier |
| `ARRIVES` | sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_120a | `lsu` | - / - | 64, ARVCNT, LDGSTSBAR, TRANSCNT | `RURI` | arrive on async mbarrier for LDGSTS |
| `SYNCS` | sm_90a+ | `adu` | - / - | 64, A0T1, A0TR, A0TX, A1T0, ARRIVE, ART0, CAS, ... | ``; `UR, URI, UR, UR` | mbarrier op on shared[addr] |
| `UCGABAR_ARV` | sm_90a+ | `adu` | - / - | - | `` | arrive on CGA cluster barrier |
| `UCGABAR_WAIT` | sm_90a+ | `adu` | - / - | - | `` | wait on CGA cluster barrier |
| `PLOP3` | all 7 | `alu` | 2cy / - | LUT | `P, P, P, R, CONST, P, I, I`; `P, P, P, R, CONST, R, CONST, I, I` | Pd = LUT(Pa, Pb, Pc) |
| `P2R` | all 7 | `alu` | 2cy / 4/5 | B1, B2, B3 | `R, CONST, R, R`; `R, CONST, R, I` | D = pack(predicates) |
| `R2P` | all 7 | `alu` | 2cy / - | - | `CONST, R, R`; `CONST, R, I` | P_mask = unpack(A) |
| `CSMTEST` | all 7 | `adu` | - / - | A, AND, CSM_MX, CSM_TA, CSM_TR, F, FCSM_MX, FCSM_TA, ... | `P, P, I, P` | Pd = mask_test(Pa, imm, Ps) |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
PLOP3.LUT P0, PT, P1, P2, P3, 0xEA, 0x0 ;
BSSY B0, 0x40 ;
@!P0 BRA 0x30 ;
BRA.U !UP0, 0x20 ;
BSYNC B0 ;
BAR.SYNC.DEFER_BLOCKING 0x0 ;
DEPBAR.LE SB0, 0x1 ;
SYNCS.PHASECHK.TRANS64 P0, [R2+URZ], R4 ;
```
