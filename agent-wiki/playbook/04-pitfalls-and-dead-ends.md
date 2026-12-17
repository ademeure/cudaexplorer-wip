# 04 — Blackwell Traps, Real-Session Bugs & Dead Ends

Pair with [uarch/known-wrong.md](../uarch/known-wrong.md) (retired hardware folklore & core latency floors) before testing mechanisms or pinning manual `{S<n>}`.

## 1. Confirmed Dead Ends
| # | Dead End | Why It Fails | Use Instead |
|---|---|---|---|
| **D1** | **`UBLKPF.L2` / bulk prefetch (`sm_100a`/`103a`)** | No mbarrier credit or near-die replication `[E0585]` (plain `prefetch.global.L2` also left reads at `669–698 cy`, unresolved `[E0362]`); regressed multi-layer B300 megakernels `[U: observed B300]`. | Real `UTMALDG.2D` (`16 B × 128`, `256 B` promo → `2 KiB` sink) with mbarrier credit & `pf_win` pacing. |
| **D2** | **L1I `BRA.U` walker when hot loop fits L1I** | Added slight overhead with 0 steady speedup on a multi-step B300 megakernel whose hot loop already fit L1I `[U: observed B300]`. | Fit hot loops to target L1I (`24–32 KiB` B200 `[E0634]`, `32–48 KiB` B300 `[R0051]`, `4,160–5,184 B` GB202 `[E0074]`) via shared loops + `c[0x3]` tables. |
| **D3** | **Split-K on main GEMMs** | Wastes SMs, blocks full-K TMEM preload, adds reduction code & barrier hops `[U: observed B300]`. | `tcgen05` TS `F=2/4/8` zero-Split-K within each die; reserve Split-KV for attention/indexers. |
| **D4** | **Multi-`KiB` lock-free polling during heavy TMA** | 140+ SMs polling `>= 8 KiB` slots beside `W13` TMA collides on L2 crossbar (multi-µs/layer regression `[U: observed B300]`). | 4 B flag or 2-word (`64 B`) pre-probe + backoff; reserve `VIMNMX3` for quiet/small buffers or `[2,1,1]` multicast. |
| **D5** | **Unshared loops on sibling TPC SMs (`B200`)** | Sibling SMs share one L1I; unshared 96 KiB sibling slowed 32 KiB loop `2.07–2.28×` `[E0634]` (B300 sharing unmeasured `[U]`). | Share one compact loop across layers/phases across all CTAs. |

## 2. Crash & Silent-Corruption Hazards (Often Masked by `compute-sanitizer`!)
| # | Hazard | Failure Mode | Fix |
|---|---|---|---|
| **H1** | **`IMAD.WIDE.U32` hi → LSU `<= 4 cy` (`sm_103a`)** | Faults `700` at 4 cy, passes at 5 cy `[R0033]`; masked by `compute-sanitizer` `[U: observed B300]`. | Keep auto-sched on or enforce `>= 5 cy` to `LDG`/`STG`/`ATOMG`. |
| **H2** | **Manual `{S2}` on `LOP3.LUT → PRMT` (`sm_103a`)** | Overrides auto-sched (needs 4 cy); silently reads stale unmasked selector bits `[U: observed B300]`. | Leave unpinned, use `{S4}`, or interleave an independent `PRMT`. |
| **H3** | **`R2UR → UTCQMMA`/`UTCOMMA.4X` B-desc hi `<= 6 cy`** | Stale at 4–6 cy on B200/B300 (`~50%` wrong `[E0640]`). | Space `R2UR >= 7 cy` (`UIADD3 >= 2 cy` was tested only on `UTCHMMA`/`UTCIMMA`/`UTCQMMA`, not `UTCOMMA.4X` `[E0590, E0640]`); guard queued MMA URs with read SB (T17 `[E0591]`). |
| **H4** | **B300 `K=96` FP4 with `LBO=128, SBO=256`** | 48-B rows alias group `g+1` (`7,669–7,677 / 8,192` wrong `[E0638]`). | Use `SBO = 384` or `512 B` + 12 contiguous TMEM cols for `A` `[E0638]`. |
| **H5** | **`STS.64` mbarrier re-init / overlaid mbarrier SMEM** | 16-line SYNCS writeback cache ignores `STS.64` (phase-2 deadlock) & clobbers overlaid data `[E0582, E0584, U: observed B300]`. | Init/re-init with `SYNCS.EXCH.64` (wait read SB at `S>=2` `[E0596]`); keep mbarrier SMEM dedicated; L1D flush = `CCTL.IVALL` (not `SYNCS.CCTL.IVALL` `[E0646]`). |
| **H6** | **PTX `tcgen05.commit` vs SASS `UTCBAR`** | 1 executed `UTCBAR` = 1 arrival `[E0591]`; unguarded PTX `tcgen05.commit` emits 32 `UTCBAR`s `[E0598]` (count mismatch hangs!). | Match count to exact `UTCBAR` executions (1 for single-warp `UTCBAR`; elect 1 lane in PTX). |
| **H7** | **Divergent `@VP BRA` → `BAR.SYNC`/`SHFL`/`VOTE` or `NANOSLEEP`** | Blackwell ITS runs split sub-warps → deadlock/corruption `[U: observed B300]`; `NANOSLEEP` reachable after divergent branching refuses **`reconverge`** even with `WARPSYNC.ALL`. | Emit `WARPSYNC.ALL` before `BAR.SYNC`/`SHFL`/`VOTE`; keep `NANOSLEEP` reachable strictly via uniform `BRA.U`. |
| **H8** | **Hand-written `BAR.SYNC*` `< 6 cy` before `LDS`/`STS`** | `LDS`/`STS` (and `LDG` on B200/GB202) issues early `[R0055, E0634, E0638, E0639, E0653]`. | Use `S >= 6` (bit clear) or `S >= 5` (bit set) before `LDS`/`STS`. |
| **H9** | **`STG` armed on `R*` with arming stall `>= 4`** | Under store-queue saturation wrote another register's value on `STG` `[E0081]`. | Keep arming stall at `S2` on `STG` (and conservatively on `STS`/`STTM`); wait `B*` before overwriting sources. |
| **H10** | **Signed EOF, `PLOP3 0xfe`, unguarded `MUFU.RCP` NR** | `tile_id >= 128` sets bit 31 (`< 0`); `PLOP3(..., PT, 0xfe)` is always 1; `(-Inf)*0+1 = NaN` `[U: observed B300]`. | Compare EOF unsigned `== -0x1`; `PLOP3` `0xfc`/`0xc0` with `PT`; guard NR when `rcp == 0`. |
| **H11** | **Unreset zero-filled workspaces across launches** | Seeded buffers re-seed, zero-filled workspaces persist — launch #1 passes, launch #2/#5 fails! | Reset in-kernel after all readers finish; verify `run {repeat: 5}` (`repeat.stable == true`) + `bench.verify_last_launch`. |

## 3. Silent Performance Killers
| # | Killer | Cost | Fix |
|---|---|---|---|
| **P1** | **Reaching-WAW `B0` serialization in multi-`LDG` bursts** | Stale `W*` serializes 1-RTT burst into sequential RTTs `[U: observed B300]`. | Put reaching drain wait on **load #1** (`llama1b_b200_sass.cu:766,1452`); audit `B-` on loads `#2+`. |
| **P2** | **Un-annotated `REDG`/`STS` in streaming `W0..7`** | Auto-allocated `R4`/`R5` leaks `B4`/`B5` into hot `LDG.E.256` loops `[U: observed B300]`. | Pin helper ops to `W0`/`R0` + `B0`; reserve `W2..W5` strictly for streaming loads. |
| **P3** | **Backward jumps across `teardown` & unpooled temps** | Linear-scan merge explodes live regs into OOR; unpooled temps bloat reg count `[U: observed B300]`. | Single bottom `teardown_entry` (`0` live-in VRs), reuse `V_tmp0..V_tmp4`, alias sequential `UV_*` (avoids `uniform_pressure` past `UR0..79` `[E0339]`). |
| **P4** | **Missing `evict_first` on demand `LDG` past `48–56 MiB/die` cliff** | Pushing past the `48–56 MiB/die` insertion cliff (distinct from physical `58.75–59 MiB/die` L2 `[E0533, E0616, E0630]`) causes thrashing (`evict_normal` TMA + `evict_first` `LDG` retained `92.1%` at `32 MiB/die`, `63.1–67.7%` at `48 MiB/die` `[E0635]`). | Pair `evict_normal` TMA with `LDG.256 desc[evict_first]`; keep `desc[AUTO]` for shared metadata. |
| **P5** | **Unpaced high-depth TMA or aggressive `la_body >= 2`** | In one unpaced bulk-slice run without LDG, depth 16 vs 8 raised flag-poll p99 `1.81×` (`245 → 443 ns` `[E0630]`); `la_body >= 2` hoards TMEM slots `[U: observed B300]`. | Keep `W13` at `2–4` slots/SM (heuristic `[U]`); test `la_body = 1` vs `2` with `ktime`. |
| **P6** | **Partial/far cross-die writes & `512 B` spacing** | `+350–390 cy`/hop `[R0053, R0054, E0616]`; `512 B` read-shared spacing hits `0.66×` cliff `[E0500]`. | Consumer-homed aligned `128 B` writes; space hot flags `>= 1 KiB` (or `256 B`). |
| **P7** | **Static `%ctaid` die ranks on `70/78` boards** | Leaves rank holes at `grid=140`; uncapped `grid=148` puts 8 extra prefetchers on Die 1 `[U: observed B300]`. | Enforce 1 CTA/SM (`>= 65` regs at 512t `[E0413]` or SMEM `>= 132 KiB` `[E0633]`), assign dense `die_rank` via prologue `ATOMG.E.ADD` + live `sm_side`. |
| **P8** | **Sequential `for`-loop `run()`, cross-board timing & `loops: "last"`** | Looping `run()` across shapes re-enters the dispatch queue per point and scatters points across boards (`~10%` board variance `[U: observed B300]`); `loops: "last"` hides loop life. | Use native single-dispatch `sweep` (`help {topic: "speed"}`) and same-board `bench_pair` ABBA; check `loop_uncaptured` → `direct` + `loops: "immediate"`. |
