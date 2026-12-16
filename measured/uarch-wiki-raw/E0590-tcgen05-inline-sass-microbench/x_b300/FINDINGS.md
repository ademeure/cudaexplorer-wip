# x_b300 — tcgen05 on B300 (sm_103a): K=96 MMAs + B300-vs-B200 validation sample

Run 2026-10-12 13:56–14:50 UTC on KernelBox B300 ("NVIDIA B300 SXM6 AC", cc 10.3, sm_103a, 148 SMs, NVML SM clock 2032 MHz) and
B200 controls ("NVIDIA B200", sm_100a, 1965 MHz). Directory: `$SP/tc5/x_b300/` (SP = <scratch>).
KernelScope artifacts created: tc5x_b300_1 (ptxas donor, MMA variants), _2 (timing harness), _3 (R2UR forwarding), _4 (TMEM), _5 (ptxas
donor, tcgen05.cp), _6 (UTCCP timing), _7 / _10 (semantics), _8 (collector / multi-issuer ladders), _9 (TS-scaled UTCQMMA), _11 (cta_group::2),
_12 (LDTM-poll latency). All cycle counts are SM cycles. Status: complete for the requested scope; open items in §10.

## Summary (each line points to its section / files)

1. **No dedicated K=96 SASS form**: ptxas for sm_103a emits the ordinary `UTCOMMA` (mxf4, mxf4nvf4.block32) / `UTCOMMA.BLOCK16`
   (mxf4nvf4.block16, = sm_100a `.4X`) for K=96; K=96 is only idesc bit 31 (k_size). MMA field map identical to sm_100a except: kind I
   (UTCIMMA) decodes ILLEGAL, form 6 decodes as scaled UTCQMMA regardless of kind (§0).
2. **K=96 works on B300 and is ignored on B200**: B300 D = 96 per MMA (exact, all lanes/SMs); B200 runs the same idesc as K=64 (§1, §3).
   Only the FP4 block-scaled kinds have K=96 (bit 31 is a no-op for mxf8f6f4, f8f6f4, f16 on B300); block-scaled M=64 traps (715) (§3d);
   K=96 + sparse (idesc bit 2) traps (715) on B300, while sparse FP4 K=64 is identical to B200 (§3f).
3. **K=96 throughput (M=128)**: `cy = max(F, smem_bytes/128, N/2)` (117/117 cells): SS K=96 = max(59|55, 48+3N/8), TS K=96 = max(18|14, N/2).
   TS (N ≥ 48) and SS with A held in the collector reach **24576 MAC/cy/SM = 1.5× K=64**; plain 1-CTA SS gets 1.0× (N ≤ 128) to 1.33× (N=256)
   because the A+B smem read (128 B/cy/SM) binds — confirmed by the A_REUSE.A_KEEP prediction (32/32) (§3, §3e). cta_group::2 M=256 SS
   reaches 1.5× from N=192 and TS at all N ≥ 64; **K=96 cta_group::2 M=128 traps (715)** (§7). More issuing warps don't add throughput,
   and A_KEEP is lost with ≥ 2 issuers (§8).
4. **K=96 latency**: single MMA SS 120 + N/2 (K=64: 102 + N/2, +18 cy), TS +2 (mxf4) / +6 (nvf4) cy (§3).
5. **K=96 semantics**: the MMA consumes the first 48 B of each K-major row (TS: 12 TMEM columns); mxf4 uses scale bytes 0–2 of the same
   word; nvf4 uses bytes 0–3 of column g plus bytes 0–1 of column O+g with O = 4·⌈G/4⌉ (G = M/32 for SFA, N/32 for SFB) (§3b, §3c).
6. **B300 = B200 cycle-for-cycle** on the whole validation sample: MMA SS/TS/WS bf16/e4m3/nvf4/mxf4 throughput and single latency (99/99
   fields), FP4 K=64 ladder (180/180), FP4 K=64 latency is NOT lower on B300 (134 / 230 cy both), UTCCP (12/12), R2UR→UTCHMMA = 6 / UIADD3 2 /
   UMOV 1 (66/66), TMEM 32x32b x32 LD 34 cy and 1024 B/cy/SM (19/24 fields; 5 misses all in 16-warp contended cells), cta_group::2 K=64
   (15/15), LDTM-poll latency (12/12) (§2, §4, §5, §7, §9).
7. **Toolchain hazards**: the KernelScope sm_103a assembler drops the kind bits of TS block-scaled `UTCQMMA` (mxf8f6f4 TS) → the
   kernel traps with 715; patching bits 72–73 to 11 fixes it (§0, §6). The binder refuses `tmem[UV2]` for the TS-scaled A operand
   (needs a UDV pair). SF TMEM address at an odd column → CUDA_ERROR_MISALIGNED_ADDRESS (716) (§3b). The prior note "sm_103a UTCCP.T.S
   mis-assembly" is not reproduced (976/976 bit-exact) (§4b).

## 0. What ptxas emits on sm_103a (donor `donor/d103.cu`, artifact tc5x_b300_1, built 2026-10-12 for gpu_type B300 → arch sm_103a)

Files: `donor/gen_donor.py` (source generator), `donor/tc5x_b300_1_build.json` (build reply: `arch: sm_103a`),
`donor/tc5x_b300_1.cubin`, `donor/d103_dis.txt` + `donor/tc5x_b300_1_dis.json` (nvdisasm via KernelBox sass_analyze),
`donor/mma_words.json` (128-bit words, `donor/words.py`), `donor/crossval_asm.json` (KernelScope `crossval_asm`).
The previous donor103 attempt failed on KernelScope capacity only; this retry built first time (19 kernels).

| PTX (cta_group::1) | sm_103a SASS (d103_dis.txt) | 128-bit word (mma_words.json) |
|---|---|---|
| kind::f16 / tf32 SS | `UTCHMMA gdesc, gdesc, tmem, tmem[idesc pair], idesc, UP0` | `0041e2000800000600ff040e0c0075ea` |
| kind::f16 TS | `UTCHMMA tmem[UR9], gdesc[UR12], …` | `…00ff040c090079ea` (form bits 9–11 = 4) |
| kind::f8f6f4 SS / TS | `UTCQMMA …` | kind bits [72:74) = 11 |
| kind::mxf8f6f4.block_scale SS / TS | `UTCQMMA …, tmem[UR16], UP0` (form 6 / 7) | `…0010040e0c007dea` |
| kind::mxf4.block_scale SS / TS | `UTCOMMA …` (b63=1, b62=1) | `0041e20008000006c010040e0c0075ea` |
| kind::mxf4nvf4.block_scale.block32 SS / TS | `UTCOMMA …` — identical to mxf4 | same word as mxf4 |
| kind::mxf4nvf4.block_scale.block16 SS / TS | **`UTCOMMA.BLOCK16`** (b63=1, b62=0) | `0041e200080000068010040e0c0075ea` |
| `.scale_vec::4X` (mxf4nvf4) / `.scale_vec::2X` (mxf4) | `UTCOMMA.BLOCK16` / `UTCOMMA` | same words as block16 / block32 |
| mma.ws kind::f16 | `UTCHMMA.WS` (bit 83) | `0041e2000808000600ff040e0c0075ea` |
| **K=96**: block16 SS, mxf4 SS, block16 TS with idesc = constant 0x88100480 (k_size bit 31 set) | `UMOV UR11, 0x88100480` then the **same** `UTCOMMA.BLOCK16` / `UTCOMMA` | `0041e2000800000480100a0e0c0075ea` — differs from the K=64 word only in UR numbers |

- **There is no dedicated K=96 SASS form on sm_103a.** K=96 is selected only by the runtime idesc bit 31 (k_size); the
  instruction word is the ordinary UTCOMMA / UTCOMMA.BLOCK16 (`donor/mma_words.json`: rows `d_*_k96c` vs `d_nvf4b16_ss`, `d_mxf4_ss`,
  `d_nvf4b16_ts`: every non-UR bit equal). CONFIRMED (toolchain, ptxas of the KernelScope B300 build).
- The block-scaled TS A operand prints as ONE UR on sm_103a (`UTCOMMA.BLOCK16 tmem[UR9], gdesc[UR12], …`), form bits = 4
  (plain TS, not 7) for the O family, as on sm_100a SS (form 2). The O family never uses the "scaled" form codes 6/7 —
  those are UTCQMMA-only, on both arches (sm_100a donor1 row 103/106: form 2).
- MMA-family field map spot check, sm_103a vs the sm_100a map (README table): opcode 0x1ea, form bits 9–11 (2 SS / 4 TS /
  6 SS-scaled-Q / 7 TS-scaled-Q), guard 12–15 (7 = PT), A 24–31, B 32–39, idesc pair 40–47, scale UR 48–55 (0xff none),
  b62 (BLOCK16 = 0 / 2X = 1), b63 (O family), D 64–71, kind 72–73 (Q = 11), .WS bit 83 — **all agree** across the 19 sm_103a
  words in `donor/mma_words.json` and the sm_100a words of `$SP/tc5/donor1.cubin` / `donor2.cubin` (compared with the same script).
- **Assembler check** (`donor/crossval_asm.json`, KernelScope `crossval_asm` on tc5x_b300_1, schema
  `sass-isa/schemas/sm_103a/schema.json`): 2117 of 2118 checkable instructions re-assemble bit-exactly,
  including every UTCHMMA / UTCQMMA / UTCOMMA / UTCOMMA.BLOCK16 (SS and TS) and UTCHMMA.WS. The **one mismatch is the TS
  block-scaled UTCQMMA** (`d_mxf8_ts` @0x3b0, `UTCQMMA tmem[UR9], gdesc[UR12], …, tmem[UR14], UP0`): original
  `0x0041e20008000306000e040c09007fea`, assembled `0x000fc20008000006000e040c09007fea`, diff bits 0x300<<64 = the kind field
  [72:74). **The sm_103a assembler drops the Q kind on TS-scaled UTCQMMA**; on silicon the mis-assembled instruction traps with
  CUDA_ERROR_ILLEGAL_INSTRUCTION (715) and runs correctly once bits 72–73 are patched to 11 (§6). (266 skipped rows are BRA/CALL
  label operands the assembler declines.)
- **Bit-flip spot check on the sm_103a cubin** (`donor/flip103.py` = `$SP/mcp/bitflip.py` with the sass_analyze call routed
  through a temp file, because the 174 KB 19-kernel cubin overflows argv with `OSError [Errno 7] Argument list too long` —
  a harness finding; outputs `donor/flips/omma_blk16.{txt,json}` (base `UTCOMMA.BLOCK16`, d_nvf4b16_ss row 57) and
  `donor/flips/hmma.{txt,json}` (base `UTCHMMA`, d_f16_ss row 51)), compared with the sm_100a maps
  (`E0580/encoding/utcomma4x.txt`, `utcomma.txt`, `$SP/tc5/flip_utchmma.json`):
  - identical on sm_103a and sm_100a: bits 9, 10 → ILLEGAL; 48 → scale UR+1; 62 → BLOCK16 (resp. .4X) ↔ plain UTCOMMA;
    63 → O ↔ H family (UTCHMMA with a plain `UR16` disable-lane operand); 73 → ILLEGAL; 74, 75, 79–83 → no printed change on
    UTCOMMA; 84 → `.A_KEEP`; 85 → `.2CTA`; 86 → `.A_REUSE`; 87 → accumulate predicate UP1; UTCHMMA 74 → no change, 83 → `.WS`,
    85 → `.2CTA`.
  - **different on sm_103a**: bit 72 on UTCHMMA (kind H→I) is ILLEGAL (sm_100a: `UTCIMMA`) — the I kind is gone from the
    decoder, consistent with ptxas rejecting kind::i8 for sm_103a (prior/digest E0038/E0576). Bit 11 (form 2→6) on both
    UTCHMMA and UTCOMMA.BLOCK16 decodes as `UTCQMMA …, tmem[UR16|URZ]` (sm_100a: ILLEGAL) — form 6 means "scaled Q" on sm_103a
    regardless of the kind/b63 bits.
  - Every other MMA field the harness uses (A/B/D/idesc/scale UR positions, guard, form 2/4, kind, b62/b63, .WS) has the same
    position on both arches: 19/19 sm_103a words decode consistently with what nvdisasm prints (`donor/fieldcheck.py` →
    `donor/fieldcheck.json`); 25/27 sm_100a words likewise (the 2 others are UTCIMMA, not parsed by the checker's regex).
  - The B300 timing build (`tc5x_b300_2`, see §2) was disassembled the same way (`chk_build.py` → `tc5x_b300_2_mmawords.json`):
    every UTCOMMA / UTCOMMA.BLOCK16 / UTCHMMA(.WS) word the inline-SASS assembler emitted decodes consistently (no field errors).
- KernelScope's binder models the TS-scaled A operand as 64-bit: `tmem[UV2]` is refused (first tc5x_b300_2 attempt: `REFUSED_BIND`,
  detail code `group_too_narrow`, "64-bit operand on UV2: the operand touches 2 registers and UV holds one, so it must start at a UDV
  group"; that attempt's `build2.log` / `tc5x_b300_2.inline_sass.json` were overwritten by the successful rebuild — text quoted from the
  session), so the harness keeps `tmem[UDV4]` + `UMOV UDV4.y, URZ`.


## 1. B200 controls run today (same harness, artifact tc5_mma_all, patch 3)

`res_val_B200.json` (+ `raw_val_B200_0.json`, log `val_B200.log`), `res_k96probe_B200.json` (+ raw, `k96probe_B200.log`).
All on "NVIDIA B200", 148 CTAs, value gate passed (bad 0) except where noted.

| cell | cy/MMA | single (cy) | icpt |
|---|---|---|---|
| SS bf16 M128 N16 / N64 / N256 | 39 / 48 / 128 | 112 / 136 / 232 | 73 / 88 / 104 |
| SS e4m3 M128 N64 / N256 | 48 / 128 | 133 / 229 | 85 / 101 |
| SS nvf4 (K=64) M128 N64 / N256 | 48 / 128 | 134 / 230 | 86 / 102 |
| SS mxf4 (K=64) M128 N64 / N256 | 48 / 128 | 134 / 230 | 86 / 102 |
| TS bf16 M128 N64 | 32 | 102 | 70 |
| WS bf16 M64 N128 | 48 | 122 | 74 |

These reproduce the README laws exactly (SS M128 max(39, 32+N/4, N/2); TS N/2; WS M64 16+N/4; single 104+N/2 on this build).

**K=96 bit on B200 (sm_100a):** nvf4 and mxf4 SS M128 N64 with idesc bit 31 set (`0x88100480`, `0x88900480`) run without a
trap at the K=64 cost (48 cy/MMA, single 134) and accumulate **64** per MMA, not 96: with expect 96 every checked value
mismatches (bad 37888 = 148 CTAs × 256), with expect 64 bad 0, v0 = 92480 = 1445 MMAs × 64 (`res_k96probe_B200.json`).
→ **sm_100a silently ignores k_size**; K=96 is not available on B200. CONFIRMED.

## 2. B300 vs B200 validation sample: MMA throughput + single-MMA latency

B300 harness = `gen_mma103.py` → `tcmma103.cu` → artifact **tc5x_b300_2** (sm_103a, patch 2, sha 3432af58…; `tc5x_b300_2.patches.json`,
`build2.log`). Runner `sw_val.py <gpu> val` (lib `swlib.py`). B300 = "NVIDIA B300 SXM6 AC", cc 10.3, sm_103a, 148 SMs, NVML SM clock
2032 MHz (B200: 1965 MHz) (`raw_val_B300_0.json` / `raw_val_B200_0.json`, field `gpu`). Files: `res_val_B300.json`, `res_val_B200.json`,
`raw_val_*_0.json`, logs `val_*.log`, table `val_table.md`. All cycle counts are SM cycles (CS2R SR_CLOCKLO).

| cell | B200 cy/MMA | B300 cy/MMA | B200 single | B300 single | B200 icpt | B300 icpt | bad (B200/B300) | rung_done_med B300 (32/64/128/256 MMAs) |
|---|---|---|---|---|---|---|---|---|
| h_ss bf16 M128 N16 | 39 | 39 | 112 | 112 | 73 | 73 | 0/0 | [1321.0, 2569.0, 5065.0, 10057.0] |
| h_ss bf16 M128 N64 | 48 | 48 | 136 | 136 | 88 | 88 | 0/0 | [1624.0, 3160.0, 6232.0, 12376.0] |
| h_ss bf16 M128 N256 | 128 | 128 | 232 | 232 | 104 | 104 | 0/0 | [4200.0, 8296.0, 16488.0, 32872.0] |
| q_ss e4m3 M128 N64 | 48 | 48 | 133 | 133 | 85 | 85 | 0/0 | [1621.0, 3157.0, 6229.0, 12373.0] |
| q_ss e4m3 M128 N256 | 128 | 128 | 229 | 229 | 101 | 101 | 0/0 | [4197.0, 8293.0, 16485.0, 32869.0] |
| o4_ss nvf4 M128 N64 | 48 | 48 | 134 | 134 | 86 | 86 | 0/0 | [1622.0, 3158.0, 6230.0, 12374.0] |
| o4_ss nvf4 M128 N256 | 128 | 128 | 230 | 230 | 102 | 102 | 0/0 | [4198.0, 8294.0, 16486.0, 32870.0] |
| o2_ss mxf4 M128 N64 | 48 | 48 | 134 | 134 | 86 | 86 | 0/0 | [1622.0, 3158.0, 6230.0, 12374.0] |
| o2_ss mxf4 M128 N256 | 128 | 128 | 230 | 230 | 102 | 102 | 0/0 | [4198.0, 8294.0, 16486.0, 32870.0] |
| h_ts bf16 M128 N64 | 32 | 32 | 102 | 102 | 70 | 70 | 0/0 | [1094.0, 2118.0, 4166.0, 8262.0] |
| hws_ss bf16 M64 N128 | 48 | 48 | 122 | 122 | 74 | 74 | 0/0 | [1610.0, 3146.0, 6218.0, 12362.0] |

**All 11 cells are cycle-identical on B300 and B200** (slope, cy_min = cy_max over 148 SMs, single-MMA latency, intercept; value gate
bad 0 on both). In particular **FP4 K=64 latency is NOT lower on B300**: nvf4 / mxf4 SS M128 single-MMA (issue → commit → mbarrier
observed) = 134 cy at N=64 and 230 cy at N=256 on both GPUs. CONFIRMED (res_val_B300.json vs res_val_B200.json, cells o4_ss/o2_ss).
In wall-clock time B300 is 2032/1965 = 3.4 % faster per op only through its higher SM clock on these two nodes.

## 3. K=96 FP4 MMAs on B300 (priority 1): throughput, latency, value gate

Runner `sw_val.py B300 k96` / `k64` (cells: kinds nvf4 = `UTCOMMA.BLOCK16` (idesc_bs sf_fmt UE4M3) and mxf4 = `UTCOMMA` (UE8M0),
M=128, N ∈ {8,16,24,32,48,64,96,128,192,256}, SS and TS; N=8/24 isolated one cell per item, 4 s timeout). K=96 = the same idesc
with bit 31 set (`swlib.mkcell(k96=True)`), expected D increment 96 per MMA (all-ones e2m1 operands 0x22222222, scales = 1.0:
0x38 UE4M3 / 0x7f UE8M0, fill of TMEM cols 256..383). Files: `res_k96_B300.json` (+ `raw_k96_B300_0.json`, `k96_B300.log`),
`res_k64_B300.json` (+ raw, `k64_B300.log`), B200 K=64 reference `$SP/tc5/gen/res_fmt_ss.json` / `res_fmt_ts.json` (E0580 run),
analysis `anal_k96.py` → `k96_analysis.json`, `k96_table.md`. 148 SMs per cell, cy_min = cy_max in every cell.

**Legality / value:** all 40 K=96 cells ran (SS and TS, N=8..256 incl. N=8 and 24) with **bad 0 against expect 96/MMA**: every
checked TMEM word (128 lanes × cols 0 and N-1 × 148 SMs) equals 1445 × 96 = 138720.0 (`res_k96_B300.json`, `v0`, `bad`). With
expect 64 the same K=96 cells give bad 37888 = all words wrong (`res_k96probe_B300.json`). So on sm_103a idesc bit 31 really
switches the MMA to K=96 (1.5× the products per instruction); on sm_100a the same bit is ignored (§1).

### Throughput (cy/MMA, slope over 32/64/128/256 back-to-back MMAs × 3 reps; per-rung data in the last column)

| form | N | K=96 B300 cy | K=64 B300 cy | K=64 B200 cy | K=96 single | K=64 single B300 | K=64 single B200 | MAC/cy K=96 | MAC/cy K=64 | K96/K64 MAC rate | K=96 rung_done_med (32/64/128/256 MMAs) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| o4_ss (nvf4) | 8 | 59 | 39 | 39.0 | 124 | 106 | 106.0 | 1666 | 1680 | 0.992 | [1953.0, 3841.0, 7617.0, 15169.0] |
| o4_ss (nvf4) | 16 | 59 | 39 | 39.0 | 128 | 110 | 110.0 | 3332 | 3361 | 0.992 | [1957.0, 3845.0, 7621.0, 15173.0] |
| o4_ss (nvf4) | 24 | 59 | 39 | 39.0 | 132 | 114 | 114.0 | 4999 | 5041 | 0.992 | [1961.0, 3849.0, 7625.0, 15177.0] |
| o4_ss (nvf4) | 32 | 60 | 40 | 40.0 | 136 | 118 | 118.0 | 6554 | 6554 | 1.000 | [1996.0, 3916.0, 7756.0, 15436.0] |
| o4_ss (nvf4) | 48 | 66 | 44 | 44.0 | 144 | 126 | 126.0 | 8937 | 8937 | 1.000 | [2190.0, 4302.0, 8526.0, 16974.0] |
| o4_ss (nvf4) | 64 | 72 | 48 | 48.0 | 152 | 134 | 134.0 | 10923 | 10923 | 1.000 | [2384.0, 4688.0, 9296.0, 18512.0] |
| o4_ss (nvf4) | 96 | 84 | 56 | 56.0 | 168 | 150 | 150.0 | 14043 | 14043 | 1.000 | [2772.0, 5460.0, 10836.0, 21588.0] |
| o4_ss (nvf4) | 128 | 96 | 64 | 64.0 | 184 | 166 | 166.0 | 16384 | 16384 | 1.000 | [3160.0, 6232.0, 12376.0, 24664.0] |
| o4_ss (nvf4) | 192 | 120 | 96 | 96.0 | 220 | 198 | 198.0 | 19661 | 16384 | 1.200 | [3940.0, 7780.0, 15460.0, 30820.0] |
| o4_ss (nvf4) | 256 | 144 | 128 | 128.0 | 252 | 230 | 230.0 | 21845 | 16384 | 1.333 | [4716.0, 9324.0, 18540.0, 36972.0] |
| o2_ss (mxf4) | 8 | 55 | 39 | — | 124 | 106 | — | 1787 | 1680 | 1.064 | [1829.0, 3589.0, 7109.0, 14149.0] |
| o2_ss (mxf4) | 16 | 55 | 39 | 39.0 | 128 | 110 | 110.0 | 3575 | 3361 | 1.064 | [1833.0, 3593.0, 7113.0, 14153.0] |
| o2_ss (mxf4) | 24 | 57 | 39 | — | 132 | 114 | — | 5174 | 5041 | 1.026 | [1899.0, 3723.0, 7371.0, 14667.0] |
| o2_ss (mxf4) | 32 | 60 | 40 | 40.0 | 136 | 118 | 118.0 | 6554 | 6554 | 1.000 | [1996.0, 3916.0, 7756.0, 15436.0] |
| o2_ss (mxf4) | 48 | 66 | 44 | 44.0 | 144 | 126 | 126.0 | 8937 | 8937 | 1.000 | [2190.0, 4302.0, 8526.0, 16974.0] |
| o2_ss (mxf4) | 64 | 72 | 48 | 48.0 | 152 | 134 | 134.0 | 10923 | 10923 | 1.000 | [2384.0, 4688.0, 9296.0, 18512.0] |
| o2_ss (mxf4) | 96 | 84 | 56 | 56.0 | 168 | 150 | 150.0 | 14043 | 14043 | 1.000 | [2772.0, 5460.0, 10836.0, 21588.0] |
| o2_ss (mxf4) | 128 | 96 | 64 | 64.0 | 184 | 166 | 166.0 | 16384 | 16384 | 1.000 | [3160.0, 6232.0, 12376.0, 24664.0] |
| o2_ss (mxf4) | 192 | 120 | 96 | 96.0 | 216 | 198 | 198.0 | 19661 | 16384 | 1.200 | [3936.0, 7776.0, 15456.0, 30816.0] |
| o2_ss (mxf4) | 256 | 144 | 128 | 128.0 | 248 | 230 | 230.0 | 21845 | 16384 | 1.333 | [4712.0, 9320.0, 18536.0, 36968.0] |
| o4_ts (nvf4) | 8 | 18 | 12 | 12.0 | 78 | 77 | 77.0 | 5461 | 5461 | 1.000 | [640.0, 1216.0, 2368.0, 4672.0] |
| o4_ts (nvf4) | 16 | 18 | 12 | 12.0 | 86 | 77 | 77.0 | 10923 | 10923 | 1.000 | [644.0, 1220.0, 2372.0, 4676.0] |
| o4_ts (nvf4) | 24 | 18 | 12 | 12.0 | 90 | 84 | 84.0 | 16384 | 16384 | 1.000 | [648.0, 1224.0, 2376.0, 4680.0] |
| o4_ts (nvf4) | 32 | 18 | 16 | 16.0 | 94 | 88 | 88.0 | 21845 | 16384 | 1.333 | [650.0, 1226.0, 2378.0, 4682.0] |
| o4_ts (nvf4) | 48 | 24 | 24 | 24.0 | 102 | 96 | 96.0 | 24576 | 16384 | 1.500 | [846.0, 1614.0, 3150.0, 6222.0] |
| o4_ts (nvf4) | 64 | 32 | 32 | 32.0 | 110 | 104 | 104.0 | 24576 | 16384 | 1.500 | [1102.0, 2126.0, 4174.0, 8270.0] |
| o4_ts (nvf4) | 96 | 48 | 48 | 48.0 | 126 | 120 | 120.0 | 24576 | 16384 | 1.500 | [1614.0, 3150.0, 6222.0, 12366.0] |
| o4_ts (nvf4) | 128 | 64 | 64 | 64.0 | 142 | 136 | 136.0 | 24576 | 16384 | 1.500 | [2126.0, 4174.0, 8270.0, 16462.0] |
| o4_ts (nvf4) | 192 | 96 | 96 | 96.0 | 178 | 170 | 170.0 | 24576 | 16384 | 1.500 | [3154.0, 6226.0, 12370.0, 24658.0] |
| o4_ts (nvf4) | 256 | 128 | 128 | 128.0 | 210 | 202 | 202.0 | 24576 | 16384 | 1.500 | [4178.0, 8274.0, 16466.0, 32850.0] |
| o2_ts (mxf4) | 8 | 14 | 12 | — | 77 | 77 | — | 7022 | 5461 | 1.286 | [512.0, 960.0, 1856.0, 3648.0] |
| o2_ts (mxf4) | 16 | 14 | 12 | 12.0 | 78 | 77 | 77.0 | 14043 | 10923 | 1.286 | [516.0, 964.0, 1860.0, 3652.0] |
| o2_ts (mxf4) | 24 | 14 | 12 | — | 86 | 84 | — | 21065 | 16384 | 1.286 | [518.0, 966.0, 1862.0, 3654.0] |
| o2_ts (mxf4) | 32 | 16 | 16 | 16.0 | 90 | 88 | 88.0 | 24576 | 16384 | 1.500 | [586.0, 1098.0, 2122.0, 4170.0] |
| o2_ts (mxf4) | 48 | 24 | 24 | 24.0 | 98 | 96 | 96.0 | 24576 | 16384 | 1.500 | [842.0, 1610.0, 3146.0, 6218.0] |
| o2_ts (mxf4) | 64 | 32 | 32 | 32.0 | 106 | 104 | 104.0 | 24576 | 16384 | 1.500 | [1098.0, 2122.0, 4170.0, 8266.0] |
| o2_ts (mxf4) | 96 | 48 | 48 | 48.0 | 122 | 120 | 120.0 | 24576 | 16384 | 1.500 | [1610.0, 3146.0, 6218.0, 12362.0] |
| o2_ts (mxf4) | 128 | 64 | 64 | 64.0 | 138 | 136 | 136.0 | 24576 | 16384 | 1.500 | [2122.0, 4170.0, 8266.0, 16458.0] |
| o2_ts (mxf4) | 192 | 96 | 96 | 96.0 | 172 | 170 | 170.0 | 24576 | 16384 | 1.500 | [3148.0, 6220.0, 12364.0, 24652.0] |
| o2_ts (mxf4) | 256 | 128 | 128 | 128.0 | 204 | 202 | 202.0 | 24576 | 16384 | 1.500 | [4172.0, 8268.0, 16460.0, 32844.0] |

**Law (CONFIRMED, 117/117 cells, `k96_analysis.json` `hits`/`misses`=[]):** for FP4 block-scaled M=128 on both arches
`cy/MMA = max(F, smem_bytes / 128, N/2)` with smem_bytes = (SS ? M·K/2 : 0) + N·K/2 (fp4 = K/2 bytes per row),
i.e. SS K=64: max(39, 32+N/4, N/2) (the E0580 B200 law), **SS K=96: max(F, 48 + 3N/8)** (N/2 never binds below N=384),
TS K=64: max(12, N/2), **TS K=96: max(F, N/2)**. Floors F (fitted, N ≤ 24): K=96 SS nvf4 59 / mxf4 55, TS nvf4 18 / mxf4 14;
K=64 SS 39, TS 12 (both kinds, both GPUs). Scored over 40 K=96 B300 + 40 K=64 B300 + 37 K=64 B200 cells. The two K=96 floor
pairs are fitted, so the commit-rate statement is: with no free parameter the smem term predicts every K=96 SS cell with N ≥ 32
(14/14, plus mxf4 N=24 where 57 > F) and N/2 predicts every K=96 TS cell with N ≥ 48 (12/12, plus mxf4 N=32).
- Interpretation (inference, not separately measured): SS is bound by a 128 B/cy/SM shared-memory operand read
  (A 6 KiB + B N·48 B at K=96), the same constant that gives the B200 `32+N/4` term; TS reads only B from smem and stays on the
  N/2 accumulator-column rate, which does not depend on K.
- **What K=96 buys** (MAC/cy/SM = 128·N·K / cy, `k96_table.md`): TS N ≥ 48: **1.5×** (24576 vs 16384 MAC/cy/SM); TS N=32:
  1.33× (nvf4) / 1.5× (mxf4); TS N ≤ 24: 1.0× (nvf4, floor 18 vs 12) / 1.29× (mxf4, floor 14). SS: 1.0× for 32 ≤ N ≤ 128
  (K=96 costs exactly 1.5× the K=64 cycles there), 1.2× at N=192, 1.33× at N=256; SS N ≤ 24: 0.99× (nvf4) / 1.03–1.06× (mxf4).
  At the 2032 MHz NVML clock, 24576 MAC/cy/SM × 148 SMs × 2 FLOP = 14.8 PFLOP/s dense FP4 (TS K=96) vs 9.9 PFLOP/s at K=64
  (arithmetic on the table, not a separate measurement).
- K=64 FP4 on B300 is cycle-identical to B200 in all 37 shared cells (throughput and single latency, same table).

### Single-MMA latency (issue → UTCBAR commit → mbarrier observed; `single_done`, median over 148 SMs; `k96_analysis.json` `single_minus_halfN`)

| form | K=96 (B300) | K=64 (B300 = B200) | Δ |
|---|---|---|---|
| SS mxf4 | 120 + N/2 (all N=8..256) | 102 + N/2 | +18 |
| SS nvf4 | 120 + N/2 (N ≤ 128), 124 + N/2 (N=192, 256) | 102 + N/2 | +18 / +22 |
| TS mxf4 | 74 + N/2 (N=24..128), 76 + N/2 (N ≥ 192); N=8: 77, N=16: 78 | 72 + N/2, 74 + N/2 (N ≥ 192); N ≤ 16: 77 | +2 |
| TS nvf4 | 78 + N/2 (N=16..128), 82 + N/2 (N ≥ 192); N=8: 78 | as above | +6 / +8 |

The SS K=96 latency penalty is N-independent (+18 cy at every N for mxf4). A pure 128 B/cy smem-read model would predict
+16 + N/8 (extra 2 KiB of A plus 16·N B of B), so the single-MMA latency is NOT explained by that model; the throughput law is. Follow-ups: M=64 (traps, §3d), sparse (traps, §3f), A_REUSE.A_KEEP (§3e), cta_group::2 (§7), several issuers (§8). Still
NOT-EVALUATED: `.ws` (no block-scaled .ws form tried) and `scale_input_d` / disable-output-lane with K=96.

### 3b. K=96 value probes with non-unit fills (timing harness, `sw_k96v.py B300` → `res_k96v_B300.json`, raw `raw_k96v_B300_0.json`, log `k96v_B300.log`)

M=128 N=64, K=64 vs K=96, SS and TS, nvf4 and mxf4. Per-MMA value = v0 / 1445 (CTA 0, lane 0, col 0); every cell's 128 lanes × cols 0 and 63
hold a single distinct value (`cta0_distinct_col0/colN`). "SFbyte j" = every 32-bit TMEM scale word = (scale 1.0 in byte j, 0 elsewhere),
so the result counts the K-blocks (16 elements nvf4, 32 mxf4) whose A- and B-scale both sit in byte lane j.

| probe | nvf4 K=64 | nvf4 K=96 | mxf4 K=64 | mxf4 K=96 |
|---|---|---|---|---|
| A=1, B=2.0 (0x44444444) | 128 | **192** | 128 | **192** |
| scales = 2.0 (A and B) | 256 | **384** | 256 | **384** |
| SF byte 0 only | 16 | 32 | 32 | 32 |
| SF byte 1 only | 16 | 32 | 32 | 32 |
| SF byte 2 only | 16 | 16 | 0 | 32 |
| SF byte 3 only | 16 | 16 | 0 | 0 |
| sum over byte lanes (= K) | 64 | 96 | 64 | 96 |

Identical for SS and TS (every row above holds for o4_ss/o4_ts and o2_ss/o2_ts). Reading:
- K=96 multiplies A·B and applies both scale factors exactly like K=64, over 96 K elements (value gate passed, bad 0, for the B=2 and
  SF=2 cells).
- **mxf4 (block32) K=96 consumes 3 scale bytes per row: bytes 0, 1, 2 of the 32-bit scale word** (K=64 uses bytes 0, 1).
- **nvf4 (block16) K=96 consumes 6 scale bytes per row: byte lanes 0 and 1 twice, lanes 2 and 3 once** — i.e. one full 4-byte word plus
  bytes 0–1 of a second word (K=64: one word, bytes 0–3). Which column the second word comes from is settled by the semantic run (§3c).
- **sfa_rel = 383 or sfb_rel = 383 (odd TMEM column) traps with CUDA_ERROR_MISALIGNED_ADDRESS (716)** for nvf4 and mxf4, K=64 and K=96
  alike (8 isolated cells, `res_k96v_B300.json` `error`). The intent (put the 2nd scale column in another fill region) therefore failed;
  the scale-factor TMEM address must be at least 2-column aligned (only odd vs 0 mod 64 tested).

### 3c. K=96 semantics with non-uniform data (B300 sem instrument)

Instrument: `gen_sem103.py` (= E0580 `gen_sem.py` with the sm_103a spellings) → `sem103.cu` → artifact **tc5x_b300_7** (patch 2,
`build7.log`; MMA words checked with `chk_build.py` → `tc5x_b300_7_mmawords.json`). Experiment `sem103/exp_k96sem.py`, adapted from the
blockscale agent's B200 `x_blockscale/exp4_ksize.py` (libs `sem103/bslib.py`, `sem103/semrun.py` re-pointed to tc5x_b300_7 / gpu_type B300).
Output `sem103/exp_k96sem_result.json`, `sem103/exp_k96sem.pkl` (D dumps), raw `sem103/raw/exp_k96sem_0.json`, log `sem103/exp_k96sem.log`.
Design: M=128 N=64 single MMA; A = e2m1 1.0 only in K-segment s (one scale block: 8 B of a 64-B row for nvf4, 16 B for mxf4), B = 1.0
everywhere, SFA TMEM words carry a code per (column mod 16|32, byte) (pattern 'cb', sfa_rel = 384), SFB = 1.0 (cols 480..487). D/block
size decodes to the (SFA column offset, byte) that segment s used; 0 = segment outside the MMA's K.

| kind | k_size | segments used (of 64-B rows) | SFA (column offset from sfa, byte) used by segment s, for A rows in lane quadrant q = row/32 |
|---|---|---|---|
| mxf4 (block32) | 0 (K=64) | 0, 1 (seg 2, 3 → 0) | s → (q, s) |
| mxf4 (block32) | 1 (K=96) | 0, 1, 2 (seg 3 → 0) | s → (q, s) — byte 2 of the same word |
| nvf4 (block16) | 0 (K=64) | 0..3 (seg 4..7 → 0) | s → (q, s) |
| nvf4 (block16) | 1 (K=96) | 0..5 (seg 6, 7 → 0) | s ≤ 3 → (q, s); **s = 4, 5 → (4 + q, s − 4)** |

(rows 0, 31, 32, 64, 127 printed in the log; `ndistinct` = 4 = one value per lane quadrant in every used segment; D columns 64..255 keep the
sentinel in every cell: 24576/24576.) Uniform control (all ones, scales 1.0): D = 64.0 at k_size 0 and **96.0 at k_size 1** in every lane
and column, for both kinds.

So **K=96 consumes exactly the first 96 K elements (48 B of each K-major row: three 16-B LBO chunks)** of A, and:
- mxf4 K=96: 3 UE8M0 scales per row in bytes 0..2 of the same scale word as K=64 (scale tile still 4 columns for M=128);
- nvf4 K=96: 6 UE4M3 scales per row: blocks 0–3 in bytes 0–3 of column sfa+q (as K=64), **blocks 4–5 in bytes 0–1 of column sfa+4+q**,
  i.e. the A-scale tile grows from 4 to 8 TMEM columns (bytes 2–3 of the second group unused). This agrees with the SF byte-lane
  histogram (2,2,1,1) of §3b. CONFIRMED for SFA.

**Follow-ups (same instrument):** `sem103/exp_k96sem2.py` (artifact tc5x_b300_7) → `sem103/exp_k96sem2_result.json`, log
`sem103/exp_k96sem2.log`, raw `sem103/raw/exp_k96sem2_0.json`; `sem103/exp_k96sem3.py` (artifact **tc5x_b300_10** = the same generator
with `sem_o2_ts` added, `build10.log`, run with `SEM_ART=tc5x_b300_10`) → `sem103/exp_k96sem3_result.json`, log `sem103/exp_k96sem3.log`,
raw `sem103/raw/exp_k96sem3_0.json`.

- **SFB map** (B one-hot in segment s, SFB 'cb' pattern, SFA = 1.0): D column n (group g = n/32) uses SFB (column g, byte s) for
  blocks 0..3 — mxf4 K=96 block 2 at (g, byte 2), like SFA — and for **nvf4 K=96 blocks 4, 5 at (O + g, byte 0 | 1)** with

  | N | g range | O (column offset of the blocks-4/5 words) |
  |---|---|---|
  | 64 | 0..1 | 4 |
  | 128 | 0..3 | 4 |
  | 192 | 0..5 | 8 |
  | 256 | 0..7 | 8 |

  and SFA at N=256 again O = 4 (M=128 → g = 0..3). Every decoded value in these 16 cells is a clean code (no raw/mixed values).
  So **the K=96 nvf4 scale tile = the K=64 tile padded to a multiple of 4 columns (O = 4·⌈G/4⌉, G = M/32 or N/32), followed by a
  second tile of the same width holding blocks 4–5 in bytes 0–1.** (O is mod-16 decoded; 8 vs 24 is not distinguished, 8 is assumed.)
- **TS A operand in TMEM** (A = e2m1 1.0 only in TMEM column a + j, scales 1.0): D = 8.0 (8 fp4 elements) for j = 0..7 at K=64 and for
  **j = 0..11 at K=96**, 0.0 beyond, for both nvf4 (`sem_o4_ts`) and mxf4 (`sem_o2_ts`): the K=96 TS A tile is 12 contiguous TMEM columns
  (48 B per row), uniform over all 128 lanes. (The first mxf4 TS attempt in exp_k96sem2 failed with a generic `Kernel execution failed in
  worker (status=1)` because `sem_o2_ts` was not in tc5x_b300_7 — a harness omission, rerun in exp_k96sem3.)

### 3e. Falsification test of the smem-read model: A held in the collector (`.A_REUSE.A_KEEP`)

Prediction written before the run (from the §3 law with the A term removed): SS K=96 with A reused costs max(F', 3N/8, N/2) = **N/2**,
i.e. 16 / 32 / 64 / 128 at N = 32 / 64 / 128 / 256 instead of 60 / 72 / 96 / 144. Instrument: E0580 `gen_mma2.py` collector ladders with
the sm_103a spellings (`gen_mma2_103.py` → `mm2_103.cu` → artifact **tc5x_b300_8**, patch 2, `build8.log`; words checked
`tc5x_b300_8_mmawords.json`: `UTCOMMA[.BLOCK16] gdesc[UR16].A_REUSE.A_KEEP`, bits 84 + 86). Runner `sw_mm2_103.py coll103` →
`res_mm2_coll103.json` (per-cell `ladder_mma` + `rung_ymax_med`), raw `raw_mm2_coll103_0.json`, log `coll103.log`; table `coll103_table.md`,
model score `coll103_model.json`. M=128, 148 SMs, cy/MMA (cy_min = cy_max everywhere), D per MMA = v0 / 1441.

| kind | mod | K | N=32 | N=64 | N=128 | N=256 | per-MMA D (all N) |
|---|---|---|---|---|---|---|---|
| nvf4 | plain | 64 | 40 | 48 | 64 | 128 | [64.0] |
| nvf4 | plain | 96 | 60 | 72 | 96 | 144 | [96.0] |
| nvf4 | akeep | 64 | 16 | 32 | 64 | 128 | [64.0] |
| nvf4 | akeep | 96 | 16 | 32 | 64 | 128 | [96.0] |
| mxf4 | plain | 64 | 40 | 48 | 64 | 128 | [64.0] |
| mxf4 | plain | 96 | 60 | 72 | 96 | 144 | [96.0] |
| mxf4 | akeep | 64 | 16 | 32 | 64 | 128 | [64.0] |
| mxf4 | akeep | 96 | 16 | 32 | 64 | 128 | [96.0] |
| bf16 | akeep | 16 | N=16: 9.0 | 32.0 | 64.0 | — | [16.0] |

**CONFIRMED: 32/32 FP4 cells match `max(F, smem_bytes/128, N/2)` with smem_bytes = (A reused ? 0 : M·K/2) + N·K/2** (`coll103_model.json`),
including all 8 K=96 A_KEEP cells, whose prediction differs from the plain cost at every N. With A reused, SS K=96 reaches the TS rate:
N/2 cy for 1.5× the products (24576 MAC/cy/SM at every N ≥ 32), and every value is exact (96 per MMA). The plain cells reproduce
the `sw_val.py` harness numbers of §3 exactly (independent kernel family), and the bf16 A_KEEP control (9 / 32 / 64) equals the
E0580 B200 `gen/res_mm2_coll.json` values. So the SS K=96 penalty is the A-operand shared-memory read at 128 B/cy/SM; a GEMM that
reuses A across N-tiles (or uses TS) gets the full 1.5× K=96 gain.

### 3f. K=96 × sparsity (`sw_sp103.py <gpu>` → `res_sp103_{B300,B200}.json`, raw `raw_sp103_*_0.json`, logs `sp103_*.log`)

Sparse = idesc bit 2 with the metadata TMEM address at column 256 (as E0580 `sw_sp.py`); uniform fills, so D per MMA = number of
products (K/2 of the sparse K). M=128 N=64, one cell per item (4 s).

| cell | B300 | B200 |
|---|---|---|
| nvf4 / mxf4 sparse K=64 (K_sp=128) SS | 64 cy, single 136, 64 per MMA | identical |
| nvf4 / mxf4 sparse K=64 TS | 32 cy, single 104, 64 per MMA | identical |
| nvf4 / mxf4 sparse **+ bit 31** SS and TS (idesc 0x88100484 / 0x88900484) | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** (all 4) | runs as sparse K=64 (bit ignored) |

**K=96 and sparsity are mutually exclusive on sm_103a** (the combination traps); sparse FP4 at K_sp=128 is cycle-identical on B300 and B200.

### 3d. Legality side probes on B300 (`sw_val.py B300 extra` → `res_extra_B300.json`, raw `raw_extra_B300_0.json`, log `extra_B300.log`; one cell per item, 4 s timeout)

| cell | idesc | result |
|---|---|---|
| nvf4 SS **M=64** N=64, K=64 / K=96 | 0x04100480 / 0x84100480 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** both |
| mxf4 SS **M=64** N=64, K=64 / K=96 | 0x04900480 / 0x84900480 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** both |
| mxf8f6f4 (UTCQMMA scaled) M128 N64 with bit 31 | 0x88900000 | runs, 48 cy/MMA, single 134, **32 per MMA (= K=32, bit ignored)** (v0 46240 = 1445 × 32) |
| f8f6f4 dense e2m1 M128 N64 with bit 31 (= max_shift bit 1 of the dense idesc) | 0x88101690 | runs, 48 cy, 16 per MMA (unchanged, = K32 e2m1 in the chunk16 container) |
| f16 dense bf16 M128 N64 with bit 31 | 0x88100490 | runs, 48 cy, 16 per MMA (unchanged) |

- Block-scaled M=64 is illegal on B300 for both K sizes, as on B200 (E0580 README "Block-scaled kinds at M=64 trap").
- **K=96 exists only for the FP4 block-scaled kinds (UTCOMMA mxf4 / nvf4)**; bit 31 is a silent no-op for mxf8f6f4, dense f8f6f4 and
  f16 on sm_103a (no trap, no extra products, same cost). This CONFIRMS the wiki103 claim "idesc bit 31 on f8f6f4 changes no MACs".

## 4. B300 vs B200: TMEM 32x32b loads/stores, UTCCP, R2UR → UTCHMMA forwarding

### 4a. TMEM LD/ST 32x32b x1 and x32 (`gen_tm.py` kernels `tm_32x32b_x1`, `tm_32x32b_x32`)
B300 artifact tc5x_b300_4 (`tm103.cu`, `build4.log`); B200 = tc5_tm3 (= `gen/tm_c.cu`, same generator output). Runner `run_tm103.py <gpu>`;
files `res_tm_B300.json`, `res_tm_B200.json`, raw `raw_tm_{B300,B200}.json`, logs `tm_{B300,B200}.log`. 148 CTAs, every warp of a
4/8/16-warp CTA runs the blocks; medians over 148 × nw × 7 reps. `ld4`/`ld8` = elapsed for 4 / 8 back-to-back ops (+ consume),
cy/op = (ld8 − ld4)/4.

| op | nw | B300 LD lat | B200 LD lat | B300 LD cy/op (B/cy/SM) | B200 LD cy/op (B/cy/SM) | B300 ST lat | B200 ST lat | B300 ST cy/op | B200 ST cy/op |
|---|---|---|---|---|---|---|---|---|---|
| x1 | 4 | 19 | 19 | 5.5 (93) | 5.5 (93) | 31 | 31 | 1.0 | 1.0 |
| x1 | 8 | 20.5 | 20.5 | 5.5 (186) | 5.5 (186) | 31.5 | 31.5 | 1.5 | 1.5 |
| x1 | 16 | 29 | 31 | 5.75 (356) | 5.5 (372) | 36 | 34 | 4.0 | 4.0 |
| x32 | 4 | 34 | 34 | 16 (1024) | 16 (1024) | 46 | 46 | 16 | 16 |
| x32 | 8 | 42 | 42 | 32 (1024) | 32 (1024) | 56.5 | 56.5 | 32 | 32 |
| x32 | 16 | 62.5 | 62.5 | 64 (1024) | 64 (1024) | 89.5 | 88.5 | 64.5 | 66.5 |

**32x32b.x32: LD latency 34 cy (1 warp/quadrant, p10 = p90 = 34) and the 1024 B/cy/SM LD/ST ceiling are identical on B300 and
B200** (CONFIRMED, every 4- and 8-warp cell equal; also equal to the E0580 B200 values in
`gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json`). The only differences are in the 16-warp cells (≤ 2 cy latency medians,
ST 64.5 vs 66.5 cy/op), where the median sits on a wide contention distribution (x32 nw16 LD p10/p90 = 36/89 on both) — not
treated as an arch difference (NOT-EVALUATED whether it is one; a single run each).

### 4b. UTCCP 128x256b and 128x128b (`gen_cp.py` kernels, LBO 128 / SBO 256)
Toolchain first: ptxas sm_103a spells every tcgen05.cp shape exactly as on sm_100a (`donor/d103cp.cu` → `donor/d103cp_dis.txt`:
`UTCCP.T.S`, `.128dp128bit`, `.4dp256bit`, `.4x32dp128bit`, `.2x64dp128bit_lw02_lw13|_lw01_lw23`, `.U4x16P64`, `.U6x16P32`), and the
KernelScope sm_103a assembler re-encodes all of them bit-exactly (`donor/crossval_asm_cp.json`: 976/976 checked instructions match,
0 mismatches). The prior-digest note "sm_103a `UTCCP.T.S` mis-assembly (B17) is open" is NOT reproduced with this assembler.
B300 artifact tc5x_b300_6 (`cp103.cu`, `build6.log`); B200 = tc5_cp. Runner `run_cp103.py <gpu>`; `res_cp_B300.json`, `res_cp_B200.json`,
raw `raw_cp_*.json`, logs `cp_*.log`.

| shape | B300 cy/copy | B300 single | B300 rung_done CTA0 (8/16/32/64 copies) | B200 (E0580 README) |
|---|---|---|---|---|
| 128x256b | 64 (all 148 SMs) | 112 | 560 / 1072 / 2096 / 4144 | 64 / 112 |
| 128x128b | 32 | 77 | 304 / 560 / 1072 / 2096 | 32 / 77 |

Placement semantics (source word → (lane, col)) are the same as E0580's: 128 lanes, 8 (resp. 4) columns, every source word once
(`sample` field). **Same-day B200 control (`res_cp_B200.json`, `cp_B200.log`, tc5_cp) is identical in every field**: cy/copy 64 / 32,
single 112 / 77, the same rung_done_cta0 lists, the same lane/col placement samples. CONFIRMED identical.

### 4c. R2UR / UMOV / UIADD3 → UTCHMMA forwarding distance (`gen_rl.py` `rl_hmma`; B200 source `gen/rl_hmma.cu` rebuilt for B300)
B300 artifact tc5x_b300_3 (`build3.log`). A first build without `force` was REFUSED by the KernelScope scheduler (`REFUSED_SCHED`:
"`{S2} R2UR UV0` lets `UTCHMMA …` read UV0 2 cycles after it is written; R2UR's result needs 13" — that log was overwritten by the forced
rebuild; text quoted from the session) — the pinned short stalls are exactly what the experiment needs, so it was rebuilt with
`inline_sass force:true` (`ksb103.py … force`) as the B200 tc5_rl build was (`gen/tc5_rl.patches.json` args `force: true`). Note the
scheduler's model (13 cy) vs silicon (6 cy) for R2UR → UTCHMMA. **Pinned distances verified in the B300 cubin**: all 66 (producer, distance)
leaves present with the intended stall sums (`rl_B300_distances.json`, checked by `chk_rl_dist.py B300`: `leaves 66 match True`; the
same check on the B200 tc5_rl cubin: `rl_B200_distances.json`, `match True`).
Runner `run_rl103.py B300` → `rl_hmma_B300.json`, raw `raw_rl_B300_{0,33}.json`, log `rl_B300.log`.

| producer | B300: first distance that reads NEW | B200 (E0580 README / `gen/rl_hmma.json`) |
|---|---|---|
| R2UR | **6** (1–5 OLD) | 6 (same-day rerun `rl_B200.log`, `rl_hmma_B200.json`: 6) |
| UIADD3 | **2** (1 OLD) | 2 (same-day: 2) |
| UMOV | **1** | 1 (same-day: 1) |

CONFIRMED identical on B300 and B200 (`rl_B300.log`, `rl_B200.log`; raw `raw_rl_{B300,B200}_{0,33}.json`): 66/66 leaves agree.

## 5. Retrodiction of "B300 = B200 in SM cycles" over every paired cell (`compare_b300_b200.py` → `compare_b300_b200.json`)

| category | fields compared | hits | misses (named) |
|---|---|---|---|
| MMA validation sample, same day (11 cells × cy, cy_min, cy_max, single_done, single_min, icpt, rung_done_med, bad, v0) | 99 | 99 | — |
| FP4 K=64 M128 ladder, B300 today vs E0580 B200 `gen/res_fmt_{ss,ts}.json` (36 cells × cy, single, icpt, rung_done_med, bad) | 180 | 180 | — |
| TMEM 32x32b x1/x32 × 4/8/16 warps, same day (ld_lat, ld cy/op, st_lat, st cy/op) | 24 | 19 | x1 nw16 ld_lat 29 vs 31, ld cy/op 5.75 vs 5.5, st_lat 36 vs 34; x32 nw16 st_lat 89.5 vs 88.5, st cy/op 64.5 vs 66.5 |
| UTCCP 128x256b / 128x128b, same day (cy/copy, single, rung data, placement) | 12 | 12 | — |
| R2UR / UMOV / UIADD3 → UTCHMMA, 66 distance leaves, same day | 66 | 66 | — |

All 5 misses are 16-warp TMEM cells (median of a contended distribution, one run each); every 1-op-per-warp-quadrant and 8-warp cell
matches. Verdict: **CONFIRMED for every MMA / UTCCP / forwarding cell measured; TMEM 16-warp cells differ by ≤ 2 cy (unresolved
whether noise or arch; NOT-EVALUATED)**. Scope: only the cells above — B300 was not re-swept for the other E0580 shapes/kinds.

## 6. Inline-SASS hazard on sm_103a: TS block-scaled UTCQMMA (mxf8f6f4 TS) is mis-assembled and traps

`qsts103.cu` (gen_mma103 + form qs_ts = `UTCQMMA tmem[UDV4], gdesc[UDV1], …, tmem[UDV3]`) → artifact tc5x_b300_9 (`build9.log`). The
assembled words (`tc5x_b300_9_mmawords.json`) carry kind bits [72:74) = 00 (`…0b800019001a121014007fea`) where ptxas emits 11
(`d_mxf8_ts` in `donor/mma_words.json`), exactly the `crossval_asm` mismatch of §0; nvdisasm still prints `UTCQMMA` (form 7).
`sw_qsts.py` → `res_qsts_asis.json`, `res_qsts_fixed.json`, `qsts_edits.json` (18 words), raw `raw_qsts_*_0.json`, log `qsts.log`:

| cubin | mxf8 TS M128 N64 | mxf8 TS M128 N256 | mxf8 SS control N64 / N256 |
|---|---|---|---|
| as assembled (kind 00) | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** | **715** | 48 / 128 cy, 32 per MMA, bad 0 |
| bits 72–73 patched to 11 | 32 cy/MMA, single 104, 32 per MMA, bad 0 | 128 cy, single 202, bad 0 | same |

The patched values equal the E0580 B200 mxf8 TS cells (`gen/res_fmt_ts.json`: 32 / 104 and 128 / 202). So the KernelScope sm_103a
assembler silently produces an illegal TS-scaled UTCQMMA; **binary-patch bits 72–73 (or avoid the form)**. The SS form and all
UTCOMMA forms are assembled correctly (§0, §2).

## 7. K=96 with cta_group::2 (2-CTA cluster, `UTCOMMA.2CTA[.BLOCK16]`) on B300

Instrument: E0580 `gen_cg2.py` (rank 0 issues, `UTCBAR.2CTA.MULTICAST` commit, both CTAs wait) with the sm_103a spellings and **D zeroed per cfg**
(`gen_cg2_103.py`; E0580's cg2 kernel never clears D, so its dumped values accumulate across cfgs and its in-kernel nmma counter is 1 high)
→ `cg2_103.cu` → artifact **tc5x_b300_11** (patch 1, `build11.log`; words in `tc5x_b300_11_mmawords.json`: `UTCOMMA.2CTA.BLOCK16`, bit 85).
Runner `sw_cg2_103.py` (grouped, 6 cfgs per item) and `sw_cg2_103.py iso` (one cfg per item, 4 s timeout) → `res_cg2_103.json`,
`res_cg2_103_iso.json`, raw `raw_cg2_103_0.json`, `raw_cg2_103_iso.json`, logs `cg2_103.log`, `cg2_103_iso.log`; table `cg2_table.md`.
74 clusters on 148 SMs; cy/MMA per cluster (cy_min = cy_max in every cell); MAC/cy/SM = M·N·K / cy / 2. D per MMA = D / 1456 at TMEM lane 0
(cols 0 and N−1) of both CTAs of cluster 0.

| form | kind | K | M | N | B300 cy/MMA | B200 cy/MMA (E0580 `gen/res_cg2.json`) | MAC/cy/SM | D per MMA [[rank0 col0, col N-1], [rank1 …]] | rung_done_med (32/64/128/256 MMAs) |
|---|---|---|---|---|---|---|---|---|---|
| cg2_h_ss | bf16 | 16 | 256 | 64 | 43 | 43 | 3048 | [[16.0, 16.0], [16.0, 16.0]] | [1500.0, 2876.0, 5628.0, 11132.0] |
| cg2_h_ss | bf16 | 16 | 256 | 256 | 128 | 128 | 4096 | [[16.0, 16.0], [16.0, 16.0]] | [4232.0, 8328.0, 16520.0, 32904.0] |
| cg2_o2_ss | mxf4 | 64 | 128 | 64 | 25 | 25 | 10486 | [[64.0, 0.0], [64.0, 0.0]] | [915.0, 1715.0, 3315.0, 6515.0] |
| cg2_o2_ss | mxf4 | 64 | 128 | 256 | 64 | 64 | 16384 | [[64.0, 0.0], [64.0, 0.0]] | [2179.0, 4227.0, 8323.0, 16515.0] |
| cg2_o2_ss | mxf4 | 64 | 256 | 64 | 43.337 | 43.337 | 12098 | [[64.0, 64.0], [64.0, 64.0]] | [1510.0, 2898.0, 5670.0, 11218.0] |
| cg2_o2_ss | mxf4 | 64 | 256 | 128 | 64 | 64 | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [2184.0, 4232.0, 8328.0, 16520.0] |
| cg2_o2_ss | mxf4 | 64 | 256 | 256 | 128 | 128 | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [4232.0, 8328.0, 16520.0, 32904.0] |
| cg2_o2_ss | mxf4 | 96 | 128 | 64 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** | | | | |
| cg2_o2_ss | mxf4 | 96 | 128 | 128 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** | | | | |
| cg2_o2_ss | mxf4 | 96 | 128 | 256 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** | | | | |
| cg2_o2_ss | mxf4 | 96 | 256 | 32 | 57 | — | 6899 | [[96.0, 96.0], [96.0, 96.0]] | [1939.0, 3763.0, 7411.0, 14707.0] |
| cg2_o2_ss | mxf4 | 96 | 256 | 96 | 69 | — | 17096 | [[96.0, 96.0], [96.0, 96.0]] | [2343.0, 4551.0, 8967.0, 17799.0] |
| cg2_o2_ss | mxf4 | 96 | 256 | 128 | 76 | — | 20696 | [[96.0, 96.0], [96.0, 96.0]] | [2574.0, 5006.0, 9870.0, 19598.0] |
| cg2_o2_ss | mxf4 | 96 | 256 | 192 | 96 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [3228.0, 6300.0, 12444.0, 24732.0] |
| cg2_o2_ss | mxf4 | 96 | 256 | 256 | 128 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [4252.0, 8348.0, 16540.0, 32924.0] |
| cg2_o4_ss | nvf4 | 64 | 128 | 64 | 25 | 25 | 10486 | [[64.0, 0.0], [64.0, 0.0]] | [915.0, 1715.0, 3315.0, 6515.0] |
| cg2_o4_ss | nvf4 | 64 | 128 | 256 | 64 | 64 | 16384 | [[64.0, 0.0], [64.0, 0.0]] | [2179.0, 4227.0, 8323.0, 16515.0] |
| cg2_o4_ss | nvf4 | 64 | 256 | 64 | 43.337 | 43.337 | 12098 | [[64.0, 64.0], [64.0, 64.0]] | [1510.0, 2898.0, 5670.0, 11218.0] |
| cg2_o4_ss | nvf4 | 64 | 256 | 128 | 64 | 64 | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [2184.0, 4232.0, 8328.0, 16520.0] |
| cg2_o4_ss | nvf4 | 64 | 256 | 256 | 128 | 128 | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [4232.0, 8328.0, 16520.0, 32904.0] |
| cg2_o4_ss | nvf4 | 96 | 128 | 64 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** | | | | |
| cg2_o4_ss | nvf4 | 96 | 128 | 128 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** | | | | |
| cg2_o4_ss | nvf4 | 96 | 128 | 256 | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** | | | | |
| cg2_o4_ss | nvf4 | 96 | 256 | 32 | 59 | — | 6665 | [[96.0, 96.0], [96.0, 96.0]] | [2001.0, 3889.0, 7665.0, 15217.0] |
| cg2_o4_ss | nvf4 | 96 | 256 | 96 | 71 | — | 16615 | [[96.0, 96.0], [96.0, 96.0]] | [2405.0, 4677.0, 9221.0, 18309.0] |
| cg2_o4_ss | nvf4 | 96 | 256 | 128 | 78 | — | 20165 | [[96.0, 96.0], [96.0, 96.0]] | [2636.0, 5132.0, 10124.0, 20108.0] |
| cg2_o4_ss | nvf4 | 96 | 256 | 192 | 96 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [3228.0, 6300.0, 12444.0, 24732.0] |
| cg2_o4_ss | nvf4 | 96 | 256 | 256 | 128 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [4252.0, 8348.0, 16540.0, 32924.0] |
| cg2_o2_ts | mxf4 | 64 | 256 | 64 | 32 | — | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [1128.0, 2152.0, 4200.0, 8296.0] |
| cg2_o2_ts | mxf4 | 64 | 256 | 128 | 64 | — | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [2152.0, 4200.0, 8296.0, 16488.0] |
| cg2_o2_ts | mxf4 | 64 | 256 | 256 | 128 | — | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [4202.0, 8298.0, 16490.0, 32874.0] |
| cg2_o2_ts | mxf4 | 96 | 256 | 64 | 32 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [1132.0, 2156.0, 4204.0, 8300.0] |
| cg2_o2_ts | mxf4 | 96 | 256 | 128 | 64 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [2156.0, 4204.0, 8300.0, 16492.0] |
| cg2_o2_ts | mxf4 | 96 | 256 | 256 | 128 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [4204.0, 8300.0, 16492.0, 32876.0] |
| cg2_o4_ts | nvf4 | 64 | 256 | 64 | 32 | 32 | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [1128.0, 2152.0, 4200.0, 8296.0] |
| cg2_o4_ts | nvf4 | 64 | 256 | 128 | 64 | 64 | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [2152.0, 4200.0, 8296.0, 16488.0] |
| cg2_o4_ts | nvf4 | 64 | 256 | 256 | 128 | 128 | 16384 | [[64.0, 64.0], [64.0, 64.0]] | [4202.0, 8298.0, 16490.0, 32874.0] |
| cg2_o4_ts | nvf4 | 96 | 256 | 64 | 32 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [1134.0, 2158.0, 4206.0, 8302.0] |
| cg2_o4_ts | nvf4 | 96 | 256 | 128 | 64 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [2158.0, 4206.0, 8302.0, 16494.0] |
| cg2_o4_ts | nvf4 | 96 | 256 | 256 | 128 | — | 24576 | [[96.0, 96.0], [96.0, 96.0]] | [4210.0, 8306.0, 16498.0, 32882.0] |

- In the grouped run, the item holding {K=96 SS M256 N128, N256, M128 N64, N256} died with CUDA_ERROR_ILLEGAL_INSTRUCTION (715) for all four
  (`res_cg2_103.json`); isolated, **M=256 runs (value exact, 96 per MMA on both CTAs) and M=128 traps (715) at every N for both kinds** —
  K=96 with cta_group::2 needs M=256, while K=64 cta_group::2 M=128 runs (25 / 64 cy at N=64 / 256, as on B200).
- **K=64 cta_group::2 on B300 = B200** in all 15 shared cells (`cg2_vs_b200.json`: 15 hits, 0 misses; e.g. M256 N64 SS 43.337 both).
- **K=96, M=256, TS: N/2 cy (32/64/128 at N=64/128/256) = 24576 MAC/cy/SM, the full 1.5× over K=64.**
- **K=96, M=256, SS: 59/65/71/78/96/128 (nvf4) and 57/63/69/76/96/128 (mxf4) at N=32/64/96/128/192/256.** N/2 binds from N=192, so the
  2-SM SS MMA reaches 24576 MAC/cy/SM (1.5× K=64) at N ≥ 192, whereas 1-CTA SS needed A reuse for that (§3e). Below N=192 the slope is
  6–7 cy per 32 N (≈ 3N/16, i.e. each CTA reads half of B at 128 B/cy), but the intercept is 53 (nvf4) / 51 (mxf4) instead of the 48
  that `max(F, (M/2·K/2 + N/2·K/2)/128, N/2)` predicts — the 1-CTA law does **not** carry over exactly to cta_group::2 (K=64 cg2 shows
  the same: 43.34 at N=64 vs 40 predicted). Verdict for that extension: REFUTED as an exact law; the N/2 ceiling part holds.

## 8. Several issuing warps per SM (K=64 / K=96 FP4 SS, M=128), and A_KEEP under contention

Same tc5x_b300_8 build (E0580 `gen_mma2.py` multi-issuer ladder: `nissue` warps start together, each issues its own 16×ladder MMAs into its
own D (dstride = N columns) with its own mbarrier). `sw_mm2_103.py multi103` → `res_mm2_multi103.json` (per-cell `ladder_mma`,
`rung_ymax_med` = per rung, the CTA-median of the slowest issuer's done time), raw `raw_mm2_multi103_0.json`, log `multi103.log`; every issuer's
D re-checked from the raw dump (`res_mm2_multi103_vals.json`: 44 cells × all issuers = exactly K per MMA, 0 mismatches).
SM throughput = slope(max over issuers) / nissue, cy per MMA per SM:

| kind | mod | K | N | nissue=1 | nissue=2 | nissue=4 |
|---|---|---|---|---|---|---|
| nvf4 | plain | 64 | 32 | 40 | 40 | 40 |
| nvf4 | plain | 64 | 64 | 48 | 48 | 48 |
| nvf4 | plain | 64 | 128 | 64 | 64 | — |
| nvf4 | plain | 96 | 32 | 60 | 60 | 60 |
| nvf4 | plain | 96 | 64 | 72 | 72 | 72 |
| nvf4 | plain | 96 | 128 | 96 | 96 | — |
| nvf4 | akeep | 64 | 64 | 32 | 48 | 48 |
| nvf4 | akeep | 96 | 64 | 32 | 72 | 72 |
| mxf4 | plain | 64 | 32 | 40 | 40 | 40 |
| mxf4 | plain | 64 | 64 | 48 | 48 | 48 |
| mxf4 | plain | 64 | 128 | 64 | 64 | — |
| mxf4 | plain | 96 | 32 | 60 | 60 | 60 |
| mxf4 | plain | 96 | 64 | 72 | 72 | 72 |
| mxf4 | plain | 96 | 128 | 96 | 96 | — |
| mxf4 | akeep | 64 | 64 | 32 | 48 | 48 |
| mxf4 | akeep | 96 | 64 | 32 | 72 | 72 |

- **The per-SM MMA cost does not change with 1, 2 or 4 issuing warps** for plain SS K=64 and K=96 (the per-warp time scales by nissue):
  the 128 B/cy smem-read limit of SS K=96 (and every other term of the law) is per SM, not per issuing warp.
- **A_REUSE.A_KEEP stops helping as soon as a second warp issues**: K=96 N=64 goes from 32 (1 issuer) back to the plain 72 cy/MMA with
  2 or 4 issuers (K=64: 32 → 48), with exact values — interleaved MMAs from different warps evidently do not keep a warp's A in the
  collector (inference from timing; the collector state itself is not observable here).

## 9. LDTM-poll "first visible D column" latency (E0580 `lat_<form>` kernel) on B300, K=64 vs K=96

`gen_mma2_103.py` latency kernels → `lat103.cu` → artifact **tc5x_b300_12** (patch 2, `build12.log`). `sw_mm2_103.py lat103` →
`res_mm2_lat103.json`, raw `raw_mm2_lat103_0.json`, log `lat103.log`. One MMA (!UPT) into a sentinel-filled D; warp 0 polls TMEM lane 0,
column `probe` until it changes (first_visible), then commit + mbarrier wait (commit_wait). Medians over 148 SMs × 6 repetitions (p5 = p95
in every cell). **The poll loop quantises first_visible to ~50 cy (`polls` = 2…5 iterations)**, so only differences ≥ one poll are resolvable.

| form | kind | K | N | probe col | B300 first_visible | B300 commit_wait | polls | B200 first_visible / commit_wait (`gen/res_mm2_lat.json`) |
|---|---|---|---|---|---|---|---|---|
| o4_ss | nvf4 | 64 | 16 | 0 | 157 | 203 | 3 | 157 / 203 |
| o4_ss | nvf4 | 64 | 16 | 15 | 158 | 204 | 3 | 158 / 204 |
| o4_ss | nvf4 | 64 | 64 | 0 | 157 | 203 | 3 | 157 / 203 |
| o4_ss | nvf4 | 64 | 64 | 63 | 158 | 204 | 3 | 158 / 204 |
| o4_ss | nvf4 | 64 | 256 | 0 | 158 | 228 | 3 | 158 / 228 |
| o4_ss | nvf4 | 64 | 256 | 255 | 262 | 308 | 5 | 262 / 308 |
| o4_ss | nvf4 | 96 | 16 | 0 | 157 | 203 | 3 | — |
| o4_ss | nvf4 | 96 | 16 | 15 | 157 | 203 | 3 | — |
| o4_ss | nvf4 | 96 | 64 | 0 | 157 | 203 | 3 | — |
| o4_ss | nvf4 | 96 | 64 | 63 | 208 | 254 | 4 | — |
| o4_ss | nvf4 | 96 | 256 | 0 | 158 | 250 | 3 | — |
| o4_ss | nvf4 | 96 | 256 | 255 | 260 | 306 | 5 | — |
| o2_ss | mxf4 | 64 | 16 | 0 | 157 | 203 | 3 | — |
| o2_ss | mxf4 | 64 | 16 | 15 | 158 | 204 | 3 | — |
| o2_ss | mxf4 | 64 | 64 | 0 | 157 | 203 | 3 | — |
| o2_ss | mxf4 | 64 | 64 | 63 | 158 | 204 | 3 | — |
| o2_ss | mxf4 | 64 | 256 | 0 | 158 | 228 | 3 | — |
| o2_ss | mxf4 | 64 | 256 | 255 | 262 | 308 | 5 | — |
| o2_ss | mxf4 | 96 | 16 | 0 | 157 | 203 | 3 | — |
| o2_ss | mxf4 | 96 | 16 | 15 | 157 | 203 | 3 | — |
| o2_ss | mxf4 | 96 | 64 | 0 | 157 | 203 | 3 | — |
| o2_ss | mxf4 | 96 | 64 | 63 | 208 | 254 | 4 | — |
| o2_ss | mxf4 | 96 | 256 | 0 | 158 | 246 | 3 | — |
| o2_ss | mxf4 | 96 | 256 | 255 | 260 | 306 | 5 | — |
| o4_ts | nvf4 | 64 | 16 | 0 | 106 | 152 | 2 | — |
| o4_ts | nvf4 | 64 | 16 | 15 | 106 | 152 | 2 | — |
| o4_ts | nvf4 | 64 | 64 | 0 | 106 | 152 | 2 | — |
| o4_ts | nvf4 | 64 | 64 | 63 | 158 | 204 | 3 | — |
| o4_ts | nvf4 | 64 | 256 | 0 | 106 | 200 | 2 | — |
| o4_ts | nvf4 | 64 | 256 | 255 | 210 | 256 | 4 | — |
| o4_ts | nvf4 | 96 | 16 | 0 | 106 | 152 | 2 | — |
| o4_ts | nvf4 | 96 | 16 | 15 | 106 | 152 | 2 | — |
| o4_ts | nvf4 | 96 | 64 | 0 | 106 | 152 | 2 | — |
| o4_ts | nvf4 | 96 | 64 | 63 | 158 | 204 | 3 | — |
| o4_ts | nvf4 | 96 | 256 | 0 | 106 | 208 | 2 | — |
| o4_ts | nvf4 | 96 | 256 | 255 | 262 | 308 | 5 | — |
| h_ss | bf16 | 16 | 16 | 0 | 159 | 205 | 3 | 159 / 205 |
| h_ss | bf16 | 16 | 16 | 15 | 160 | 206 | 3 | 160 / 206 |
| h_ss | bf16 | 16 | 64 | 0 | 159 | 205 | 3 | 159 / 205 |
| h_ss | bf16 | 16 | 64 | 63 | 160 | 206 | 3 | 160 / 206 |
| h_ss | bf16 | 16 | 256 | 0 | 160 | 230 | 3 | 160 / 230 |
| h_ss | bf16 | 16 | 256 | 255 | 264 | 310 | 5 | 264 / 310 |

- **K=64 FP4 and bf16 on B300 equal B200 in every shared cell (12/12: first_visible and commit_wait, `gen/res_mm2_lat.json`)** — a second,
  independent confirmation that FP4 K=64 latency is not lower on B300.
- K=96 vs K=64 on B300: col 0 becomes visible at the same poll (157 SS / 106 TS); the last column of N=64 SS needs one more poll (208 vs
  158) and the commit of N=256 SS arrives later (250 / 246 vs 228); TS K=96 N=256 last column 262 vs 210 (one poll). Sub-poll resolution
  NOT-EVALUATED (instrument granularity). The commit+mbarrier `single_done` numbers of §3 are the precise K=96 latency figures.

## 10. Open / NOT-EVALUATED

- K=96 with `.ws`, `scale_input_d`, disable-output-lane, and the `.A_KEEP`-only / B_KEEP collector variants.
- K=96 single-MMA latency at cta_group::2 (the cg2 kernel has no single-MMA probe), and K=96 cg2 TS at N < 64.
- Why the cta_group::2 SS cost has a +3…+5 cy intercept over the 1-CTA smem-read law (K=64: 43.34 at N=64; K=96: 53 / 51 + 3N/16).
- Whether the TMEM 16-warp differences (≤ 2 cy) are arch or noise: one run each; needs repeated runs.
- The mod-16 decode of the nvf4 K=96 scale-tile offset O does not distinguish 8 from 24 at N ≥ 192 (8 assumed).
- Scale-factor TMEM address alignment rule beyond "odd column traps" (only col 383 tried).
- Everything in E0580 not in the requested sample (other shapes/kinds/forms, UTCCP shapes other than 128x256b / 128x128b, TMEM shapes
  other than 32x32b, UTCSHIFT, UTCBAR modes, collector B_KEEP, etc.) was deliberately not re-run on B300.
- Clock note: per-op wall time on B300 is lower only by its higher SM clock on these nodes (2032 vs 1965 MHz NVML); clocks were not
  controlled or measured during the kernels.
