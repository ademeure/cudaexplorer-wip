# 05 — Verified Repo Specimens & Copy-Ready Pure-SASS Idioms

Every SASS idiom below passed KernelScope's `inline_sass` pre-pass parser.

## 1. Flagship Specimen: `llama1b_b200_sass.cu` (`25.45 KiB`, `98` Regs, `0` Spills)
[llama1b_b200_sass.cu](../../studio/kernelscope/demos/starting/llama1b_b200_sass/llama1b_b200_sass.cu) (`1,629` insns, `0` body NOPs) is a bare `__sass__` block with no `else` twin (`L6–L7`) — verify against its companion CUDA reference `llama1b_b200_ref` pinned via `ref_set`.

| Pattern | Exact Lines | Copy This |
|---|---|---|
| `F=8` M+N `tcgen05` TS folding | `L54–L62`, `L1789–L1796` | Folds 8 K-stripes into both `M` and `N` (`M128 N8`), drains `LDTM.x8`, muxes diagonal via `7× FSEL` in 3 stages, sums across lanes. |
| Pre-flipped lap-0 mbarriers | `L317–L338` | Bit 63 pre-flipped (`1ull << 63`) on empty/throttle mbarriers → zero lap-0 branches. |
| 4+4 `LDG.256` (`W4`) + `STTM.x32` + `FENCE` | `L766–L796` | Drain wait on **load #1** (`L766`); Batch 0 (32 KiB/8 warps) → `STTM.x32` (`L781`) → Batch 1 → `FENCE.VIEW.ASYNC.T` (`L795`) → `a_full` arrive (`L796`). |
| `W12` `UTCHMMA` + `UTCBAR` | `L847–L976` | All descriptors in `UR` (0 `R2UR`/stage), two 4-MMA bursts, 1 `UTCBAR` (`L967`), early `tq_take`. |
| `W13` 2D TMA + skip + KV cutoff | `L1043–L1216` | KV prefetch only for `256 <= pos < 16384` (`L1043–L1044`); `UTMALDG.2D` (`16 B × 128` → `2 KiB` sink); `ATOMG.E.MAX` stale skip; unconditional `NANOSLEEP 0x7f`. |
| `c[0x3]` `W14` table decoder | `L1299–L1384` | `LDCU.128` schedule table lookup (compact fast-path branches, 0 divisions). |
| `W15` `[2,1,1]` `STAS.128` + `VIMNMX3` | `L1449–L1507` | Peer `SYNCS.ARRIVE.TRANS64.RED` (`L1449`); drain wait on load #1 (`L1452`); 3 insns/vec4 (8 BF16/lane) sentinel test; peer `STAS.128`. |
| Early `d_empty` & `defer_scale` | `L1510–L1546`, `L1789–L1790` | Releases `d_empty` right after first `FSEL` (`L1789–L1790`); parallel `W15` `inv_rms` applied once downstream. |
| Ordered 64b argmax + die exchange | `L1980–L2025` | 4-insn key `(val_key, ~tok)` (`L1980–L1983`), consumes `ATOMG` return `(R26^R26)|1` (`L2000–L2001`) before barrier & `argmax_arr`, then exchanges across dies (`L2012–L2025`). |
| Reader-synced ping-pong reset | `L2084–L2115` | Polls `step_zero_arr[prev_step] == 2 * die_sms` before zeroing `ActSet[(step-1)&1]`. |
| 12-warp Attention & `UR2UP` | `L2371–L2732` | `FADD2.FTZ.RM ..., -0.0`, 0-conflict `merge_smem`, `UR2UP` trampolines (`0x2` `L2530`, `0x1e` `L2722`). |

## 2. Minimal Syntax Ladder (`demos/inline_sass/`)
See [docs/examples.md](../../docs/examples.md): `demo1..demo6` (binders, `desc[AUTO]`, VRs), `demo15` (`sched(...)`), `demo16..demo17` (`trace {scope: "block"}`), `demo18` (`__clk__`).

## 3. Six Parser-Verified Pure-SASS Idioms (`sm_100a` / `sm_103a`)

### Idiom A — Reaching-WAW-Safe Multi-`LDG` Burst (Drain on Load #1, 0 Extra NOPs)
```sass
{S4 W0 R- B0,1,2,3} LDG.E.128.STRONG.GPU Q_r0, [V_off.U32+UD_base]
{S4 W1 R- B-}       LDG.E.128.STRONG.GPU Q_r1, [V_off.U32+UD_base+0x200]
{S4 W2 R- B-}       LDG.E.128.STRONG.GPU Q_r2, [V_off.U32+UD_base+0x400]
{S1 W3 R- B-}       LDG.E.128.STRONG.GPU Q_r3, [V_off.U32+UD_base+0x600]
```

### Idiom B — Zero-Sentinel Encode & 3-Insn/Vec4 `VIMNMX3` Poll
```sass
// Producer: +0.0 -> -0.0 (BF16x2 = 2 insns; F32x2 = 1 insn)
HSET2.BF16_V2.EQ.AND V_z, V_bf16x2, RZ.H0_H0, PT
LOP3.LUT             V_bf16x2, V_bf16x2, 0x80008000, V_z, 0xf8, !PT
FADD2.FTZ.RM         D_f32, D_f32.F32x2.HI_LO, -0.0
// Consumer: test 8 BF16s/lane in Q_r0 (4x u32) for +0.0 in 3 insns
VIMNMX3.U16x2        V_m, Q_r0.x, Q_r0.y, Q_r0.z, PT
VIMNMX3.U16x2        V_m, V_m, 0x10001, Q_r0.w, PT
ISETP.NE.U32.AND     VP_retry, PT, V_m, 0x10001, PT
```

### Idiom C — `CREDUX` Single-Op Warp Max / Absmax / Min (`sm_100a` / `sm_103a`)
```sass
// Direct UR* result (see uarch/pipes-and-rates.md for rates; absent on sm_120a!):
CREDUX.MAX.F32.NAN UV_max, V_score      // Softmax max (value only; compare+ballot for lane id)
CREDUX.MAXABS.F32  UV_abs, V_act        // FP8/FP4 block absmax
CREDUX.MIN         UV_min, V_u32        // Unsigned u32 min
```

### Idiom D — Pipelined `LDG.E.256` (`evict_first`) → `STTM.x8` + `FENCE.VIEW.ASYNC.T` (`L794–L796`)
```sass
{S2 W2 R- B1} LDG.E.NA.ENL2.LTC256B.256.CONSTANT X_w0.q1, X_w0.q0, desc[UD_evict][D_p0.64]
{S2 W3 R- B-} LDG.E.NA.ENL2.LTC256B.256.CONSTANT X_w1.q1, X_w1.q0, desc[UD_evict][D_p1.64]
{S2 W- R1 B2} STTM.x8 tmem[UV_tmem], X_w0
{S2 W- R1 B3} STTM.x8 tmem[UV_tmem+0x08], X_w1
FENCE.VIEW.ASYNC.T                              // tcgen05.wait::st (passes binder; required before a_full [E0591]!)
@VP_lane0     SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UV_a_full], RZ
```

### Idiom E — `UR2UP` Shared Barrier Trampoline (Mask `0x6` Writes Both `UP1` & `UP2`)
```sass
UMOV      UV_ret, 0x2
BRA.U     bar_trampoline

bar_trampoline:
@VP_lane0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UV_bar], RZ
UR2UP     UPR, UV_ret, 0x6                      // Writes UP1 (bit 1) & UP2 (bit 2)
bar_wait:
SYNCS.PHASECHK.TRANS64.TRYWAIT VP_ok, [UV_bar], V_phase
@!VP_ok   BRA.U.ANY bar_wait
LOP3.LUT  V_phase, V_phase, 0x80000000, RZ, 0x3c, !PT
BRA.U     UP1, site_1_after_bar
BRA.U     UP2, site_2_after_bar
BRA.U     site_default_after_bar

site_1_after_bar:
NOP
site_2_after_bar:
NOP
site_default_after_bar:
NOP
```

### Idiom F — Sortable 64-Bit Argmax Key + Ordered L2 Publish (`L1980–L2025`)
```sass
// 4-insn key construction: (f32 val, u32 tok) -> sortable u64 {hi = val_key, lo = ~tok}
FADD.FTZ     V_key, V_val, RZ
SHF.R.S32.HI V_sgn, RZ, 0x1f, V_key
LOP3.LUT     D_kv.y, V_key, 0x80000000, V_sgn, 0x1e, !PT
LOP3.LUT     D_kv.x, V_tok, RZ, RZ, 0x0f, !PT
// Ordered L2 publish (64-bit D_old return; preserve @VP_lane0 on V_one consumers!)
@VP_lane0 ATOMG.E.MAX.64.STRONG.GPU PT, D_old, [V_off.U32+UD_act], D_kv
@VP_lane0 LOP3.LUT V_one, D_old.x, 0x1, D_old.x, 0xde, !PT // (D_old.x ^ D_old.x) | 1 == 1 forces completion
// Follow with the 4-warp barrier (`w811_barrier_trampoline`), then elect ONE warp (W8 lane 0 only!) to run
// `@VP_lane0 ATOMG.E.ADD` with V_one (all 4 warps incrementing would fire die-exchange early!), then exchange (L2004–L2025).
```
