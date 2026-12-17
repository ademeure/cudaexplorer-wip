---
updated: 2026-12-17
sources: uarch-wiki/tensor-cores.md, uarch-wiki/ninja-tricks.md
---

# Tensor cores (B200, B300, GB202)

Warp-path MMA and tcgen05 cost and hazards. Fields, legality: [tcgen05-isa](tcgen05-isa.md).

Conventions: cy/op = issue interval of one warp alone on its SMSP unless "per SM". MAC/SM/cy = multiply-accumulates per SM per cycle. SS = A and B from smem, TS = A from TMEM, .ws = tcgen05.mma.ws, cg1 / cg2 = cta_group::1 / ::2, idesc = instruction descriptor, 715 = illegal-shape trap. tcgen05 is B200 and B300 only; its numbers are B200 unless tagged B300.

## Hazards

- !! B200, B300: an HMMA reading the previous HMMA's D as C needs >=15 cy; at 1-14 cy it silently reads the value one generation old. GB202 read fresh at stalls 1, 4, 8, so SASS correct there is silently wrong on B200 and B300 -> >=15 cy or >=2 accumulator chains [E0534][E0392].
- !! No scoreboard protects an HMMA result on any chip [E0033]. Non-tensor read of D is fresh: B200 (12, 15] cy (MOV), B300 at encoded stall 14, stale <=13 (FADD, ±1), GB202 (19, 23] cy (MOV) [E0033][R0023]; Workstation Edition: an FADD saw the first result register from 20 cy, a LOP3 (timed by stall counts) the second from 19 and the fourth only from 28 [E0653] -> count elapsed cycles (T16).
- !! B200: HMMA.1684.F32.BF16, HMMA.16816.F16.BF16 and a 4-register A or C not on a multiple of 4 raise 715 [E0534].
- !! tcgen05.ld does not wait for MMAs in flight (SS M128 N256: column 0 visible within 44 cy, commit at 222 cy) -> wait for the commit, then read [E0038][E0590].
- !! A TS MMA right after >=3 queued STTM.x8 reads the old A in 15 of 16 cells; a fence the MMA waits on, commit + wait, or an 8-cy gap (tested at 4 queued only) ordered them. 0-2 queued read the new A only with warp 0 alone and TMEM otherwise idle, a timing margin -> always tcgen05.wait::st and a fence (or commit + wait) before the MMA [E0591].
- !! mbarrier arrivals = UTCBARs executed: init count 1 per committing thread (elected 1, whole warp 32); an elected commit on a count-32 barrier never completes. Two commits to a count-1 barrier before its wait: the first phase's parity wait hangs [E0598][E0591].
- !! Concurrent cg1 and cg2 MMA streams on the same SMs hang in every shape tried (WorkerTimeout, no CUDA error) [E0590][E0591].
- !! alloc, dealloc, relinquish_alloc_permit are warp-collective -> whole converged warp [E0598]. A second alloc in the same CTA that cannot fit spins forever [E0590]. Keep co-resident CTAs within 512 columns.
- !! ptxas cannot check runtime idesc shapes; measured 715 traps: cg2 M64 or N%16 = 8; .ws outside N in {64, 128, 256}; B modifiers without .ws; scale_d on .ws; .ASHIFT outside TS cg1 M128 and cg2; block-scaled outside M128 at cg1; i8 with N%16 = 8 and N >=40 (not yet a rule) [E0590][E0591].
- !! TS fp4 A in TMEM decodes per byte as E2M3 from the low 6 bits -> e2m1 code in bits [2:6), bits [0:2) zero; packed nibbles silently compute garbage [E0590][E0591].
- !! A +32 or +64 lane offset in the LDTM or STTM UR is silently ignored; a warp reaches only its own 32-lane quadrant [E0590].
- !! idesc bit 31 (B300 K=96) in a B200 build silently computes K=64 [E0590]. A K=96 row is 48 B, so SBO 256 silently reads wrong rows; use SBO 384 or 512 (0 of 8192 wrong with random A [E0638]).
- !! B300: KernelScope emits kind bits 00 on a TS block-scaled UTCQMMA -> 715; patch to 11 [E0590 B300].

## Warp path (mma.sync)

| | B200 | B300 | GB202 |
|---|---|---|---|
| HMMA.16816 f16/bf16 to f32 [E0604] | 8.000 cy | 8.000 cy | 16.000 cy |
| f16/bf16 MAC/SM/cy [E0534][E0604] | 1024 | 1024 | 512 |
| int8 IMMA [E0034][E0388][R0023][E0638][E0639] | 2× fp16 MAC rate | 65.0 cy; IMMA.16832 251.8 MAC/SM/cy at 8 warps/SMSP; tcgen05 → T22 | IMMA.16832 0.2490 MMA/SM/cy = 1020 MAC/SM/cy from 2 warps/SMSP (edition not recorded) |
| fp6 (e3m2, e2m3) QMMA.16832 [E0639] | — | — | native at the fp8 rate, 0.2500 MMA/SM/cy = 1024 MAC/SM/cy from 2 warps/SMSP, 128 of 128 exact (edition not recorded) |
| int4 (s4) and b1 [E0388][E0389][E0639] | int4 k64: software subroutine, 499 cy/op | int4 k64: 651 cy/op; tcgen05 int4 → T23 | emulated, MAC/SM/cy at 8 warps/SMSP (edition not recorded): int4 k32 101.1, k64 108.0-108.1; b1 k256 and.popc 679.0-679.3, xor.popc 339.0 |
| 2:4 sparse [E0389][E0634] | HMMA.SP.16832, 0.4386-0.4389 per SM per cy at 2-3 warps/SMSP | HMMA.SP.16832, rate not measured | HMMA.SP.16832, rate not measured |

- GB202 (edition not recorded): one warp's dependent chain, ptxas spacers patched to stall 1 with the no-yield bit, stays exact at 16.188 cy/MMA (bf16, e4m3, e3m2, e2m3) and 16.125 (s8) vs ptxas's 29.00 and 27.00 (1.79× for the float kinds) [E0639]. Workstation Edition: bf16 HMMA.16816 and HMMA.1688 stall-1 chains exact at 16.000 cy/MMA = the independent issue interval, so the dependency adds no time; an FADD sees D only from 20 cy (Hazards), so how the next MMA gets its accumulator in time is unmeasured → no interlock shown [E0653].
- B200 M128 N128: beside SS tcgen05 MMAs (themselves 0.03-0.11 cy/op slower), concurrent bank-disjoint LDS takes 47.0 % (BF16) and 50.9 % (FP8) longer, averaged over a loop overlapping the MMAs 57 % of its time [E0637]; inside the overlap ~2.3× solo [U: inference from E0637's end times]. B300: TS MMAs unaffected; plain SS MMAs 4.0-4.6 % slower, LDS 18.7-49.4 % slower; SS + A_KEEP MMAs 0.0-1.1 % slower, LDS still 7.1-32.8 % slower [E0638].
- B200, B300: fp8 is 2× HMMA.16816 emulation [E0035][E0388]; fp4, fp6 rejected by ptxas 13.4 [E0389], and per-warp fp4 pays >=4 F2FP.BF16.E2M1.UNPACK_B per m16n8k16 A fragment [E0522] -> T21.
- B200: cy/op = max(S, 8) for encoded stall S; 2, 4 or 8 chains 8.000 [E0534]; HMMA.1688 costs the same 8.000 cy for half the work [E0534]. B200, B300: one accumulator chain >=15 cy [E0534][E0392]. Never stall 0: 33.000 cy per HMMA on B300 [R0008].
- Limit is per SMSP: ptxas's 4-chain loop at 1 warp/SMSP gives 0.4570-0.4572 HMMA per SM per cy, 2 warps 0.500 (T16) [E0605]. ptxas pads same-accumulator pairs to 20 cy [E0388].

More: GB202 QMMA/OMMA → [uarch-wiki](../../uarch-wiki/tensor-cores.md#which-tensor-path-exists-on-which-chip); compiled-stream rates, 2:4 sparse, co-issue tables, decode GEMV laws → [uarch-wiki](../../uarch-wiki/tensor-cores.md#the-warp-path-issue-interval-and-accumulator-hazard)

## tcgen05 cost model

- Cost is per SM: 1-4 issuing warps or two CTAs give the same per-SM cycles [E0590].
- Dense peak 256·K MAC/SM/cy: bf16 4096, tf32 2048, f8f6f4/i8/mxf8 8192, mxf4/nvf4 16384 [E0590].
- Cycles do not depend on kind (spread 0.000 cy over 13 kinds), so a narrow format buys exactly its K ratio [E0590]. Exception: block-scaled TS floor 12 cy at N <=24. Scale factors are free in SS [E0544][E0590].

cg1 laws, cy/MMA, exact on every cell measured [E0590][E0591]:

| family | law |
|---|---|
| dense SS | max(F_M, (M+N)/4, N/2), F64 = 23, F128 = 39; M128 N%16 = 8: max(39, 32+N/4, N/2) |
| dense TS | N8 8, N16 9, else N/2; M64 = M128; block-scaled max(12, N/2) |
| dense .ws | SS: M32 12+N/4, M64 16+N/4, M128 max(48, 10+N/2). TS: M <=64 12+N/4, M128 max(42, 10+N/2) |
| sparse (A compressed) | SS max(F_M, M/4+N/2); TS N8 9, N16 10, else N/2 |

cg2, cy per SM pair; M256 = 128 rows per SM, same 4096 bf16 peak [E0590][E0591]:

| N | 16 | 32 | 48 | 64 | 80 | 96 | 112 | 128 | >=144 |
|---|---|---|---|---|---|---|---|---|---|
| SS M128 | 19 | 21 | 23 | 25 | 27 | 29 | 30 | 32 | N/4 |
| SS M256 | 39 | 39 | 41 | 43 | 45.337 | 49.332 | 56 | 64 | N/2 |
| TS M128 | 13 | 14 | 16 | 18 | 20 | 24 | 28 | 32 | N/4 |
| TS M256 | 12 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | N/2 |

- Collectors (bf16) work with one issuer per SM only (2 or 4 give the plain law) [E0590][E0591]. A_REUSE.A_KEEP turns SS into exactly the TS law. .ws B_REUSE.B_KEEP, SS N64 / 128 / 256: M32 15 / 18 / 32, M64 23 / 32 / 64, M128 39 / 64 / 128. A foreign plain or guard-false MMA evicts the A collector; reuse window M128 N64 keeps at 64 cy, drops at >=96; after commit + wait A_REUSE silently re-reads smem.
- Small batch on N, 128 rows per SM: with A re-read, cg2 SS M256 is best at N32, N48; with A not re-fetched, cg1 TS M128 reaches 88.9 % of peak at N16 and 100 at N24, and cg1 SS M128 with A_KEEP 88.9 at N16, but only with one issuing warp and consecutive MMAs sharing A (T19) [E0591]. vs HMMA's 1024: bf16 SS M128 840 at N16, 1260 at N24; TS N16 3641 [E0590]. Instruction rates only [E0553].
- 64 rows per SM: cg1 M64 is capped at 50 % by N/2 -> .ws M64 or cg2 M128 (T14, T20) [E0590].
- A tile = 8 TMEM columns for every kind [E0548][E0590]. UTCCP 128x256b 64.000 cy per copy; refill every k = 1 / 2 / 4 / 8 / stationary MMAs (bf16 M128 N32) gives 83.92 / 45.88 / 31.82 / 23.83 / 15.82 cy/MMA [E0548]. STTM x8 (4096 B, four warps) 4.34-4.66 cy, whole burst in one asm block [E0549].
- One elect.sync per burst in one asm block, MMAs predicated on it, commit in the block: per-MMA election 18.17 cy/MMA, per burst 9.56; a threadIdx.x == 0 guard wraps each MMA in an ELECT envelope (PTX-level) [E0539][E0552].
- Commit issue 2 cy (stalls 10 to 106 cy only when the tcgen05 queue is backed up), arrival ~46 cy after the last queued MMA completes, wait 61.75 cy in a loop with work in flight [E0590][E0591][E0551]. Single completion bf16 SS 104 + N/2 at M128 [E0590]. Refill sync per tile: 385 / 62 / 34 cy at T = 1 / 8 / 32 tiles per group [E0551].
- LDTM issue to dependent issue max(11, 10 + U/2) cy (U = 32x32b column units); 1024 B/cy per SM needs a warp in each sub-partition [E0590][E0591].
- cg1 alloc 216 cy, dealloc 180-181 [E0590].
- Ragged tails: cg2 with N%16 = 8 padded to N + 8 by zero B rows and output lanes from the tail's M up disabled: 2,496-2,528 ns, 0 disabled lanes overwritten; beats a drained cg2 → cg1 switch in SASS (4,224-4,256 ns) and a separate cg1 launch (3,232-3,296 ns for its two kernels plus an unmeasured launch gap) [E0637].
- B200 W4A8 (e2m1 × e4m3): exact at M128 N16, TS M128 N256 8,192.0 MAC/SM/cy; block-scaled int4 (UTCOMMA.4X) exact at N16, 16,384.0 at N256 [E0625]. Live refill of A for W4A8 and sign-magnitude int4 (format 0), N8-N128 (TS resident, TS refilled by STTM or UTCCP, SS): 40 of 40 configurations exact [E0637].
- That refill loop reloads descriptors from local memory before every MMA, so its rates are issue-bound: TS resident 170-188 cy/MMA at every N (2,929 W4A8, 5,824.4-5,828.5 int4 MAC/SM/cy at N128); STTM refill 316.53-409.53 vs UTCCP 451.47-486.84 cy/MMA, STTM faster in all 20 pairs [E0637]. TS pipe rate below N256 not measured. The same harness's R2UR result → T17 on [tcgen05-isa](tcgen05-isa.md).
- Folding a 16-row K1024 or 32-row K512 bf16 matrix into one M128 N8 SS MMA (8 or 4 ways, same bytes, 8 MMAs per rep): 312.0 cy/rep = 39.0 cy/MMA in all 4 B layouts, packed or zero-padded [E0637].
- Beside SS N128 MMAs: LDTM 33.53 → 34.81 cy (MMA 114.0 → 115.91), STTM 90.0 → 97.47 cy (MMA 114.0 → 125.66); two CTAs on one SM each pass 128 of 128 at 6,263 and 6,340 cy, 92.2 % overlap [E0625].

More: sparse, .ws, block-scaled per-N tables, sparse cg2, peer lag, collector windows, modifier costs, small-batch tables, latencies, LDTM shapes, cg2 alloc, loaded clocks → [uarch-wiki](../../uarch-wiki/tensor-cores.md#the-tcgen05-path-cost-model)

## B300 and K=96

- B300 = B200 cycle for cycle on every cell tested (303 cg1, 25 of 25 cg2 K=64) except K=96 FP4; other cells unverified [E0590 B300][E0591 B300].
- K=96 (idesc bit 31, nvf4, mxf4) at M128: SS max(F, 48+3N/8), TS max(F, N/2); F = 59 SS nvf4, 55 SS mxf4, 18 TS nvf4, 14 TS mxf4 [E0590 B300]. Peak 24576 MAC/SM/cy reached by TS at N >=48, SS + A_KEEP at N >=24, cg2 M256 SS at N >=192; plain cg1 SS tops at 21845 [E0591 B300]. At K=96 N192, TS reaches 23,567 and SS + A_KEEP 23,439 MAC/SM/cy, 1.50× K=64; mxf4 and nvf4 exact at N8-N192, but all values fit FP32, so that check cannot test LAW-O [E0638]; cancelling data show B300 follows LAW-O at F=35, K=64 and K=96 (→ [tcgen05-isa](tcgen05-isa.md)) [E0650].
- STTM and LDTM lane base 32(w%4); any 4 warps with distinct w%4 cover the 128 lanes [U: PTX ISA]. E0638's passing refill (STTM on warps 0-3, MMA on warp 4): one STTM refill per 4 MMAs gives 11,353 MAC/SM/cy at K=96 N192, a refill alone 242-244 cy [E0638].
- int8: ptxas rejects kind::i8 [E0038], int8 tcgen05 hardware unknown → widened kind::f16 (T22). Sign-magnitude int4 → T23.

More: K=96 per-N table, A_KEEP floors, cg2 K=96, latencies → [uarch-wiki](../../uarch-wiki/tensor-cores.md#b300-differences-and-k96)

## Tricks

### T12. At decode N, issue TS with A in TMEM, refilled by STTM from producer warps
(B200)
- How: producer warps 0-3 wait on a refill mbarrier (all threads probe), LDG T tiles, one 32x32b.x8 tcgen05.st burst per group, tcgen05.wait::st, bar.sync to a named barrier. A separate MMA warp (a commit retires all its tcgen05 work) issues T TS MMAs under one elect.sync and one commit that flips the refill mbarrier. Two buffers, largest T (~28 bf16, ~20 NVFP4) [E0549][E0553][E0554]. Keep the read-scoreboard wait before an LDG overwrites STTM sources.
- Payoff: bf16 N16 1884 vs 840 SS, NVFP4 N32 11287 vs 6554 MAC/SM/cy [E0553][E0554].
- Limits: one CTA, a 16 KiB weight set resident in L1, and most in-loop LDGs probably removed by ptxas, so these are TMEM-staging and MMA ceilings with A already on chip; one real 4 KiB load per tile at ≤ ~126 B/cy per SM caps bf16 N16 at ~1024 MAC/SM/cy [U: re-analysis of E0553]. Feeding TS from L1, L2 or DRAM at these rates not measured; DRAM decode is memory-bound. Cross-warp STTM to TS ordering not value-checked [E0553].

### T13. On B300 FP4, set idesc bit 31 for K=96 and hold A in TMEM
(B300 only)
- How: OR 1 << 31 into idesc in the sm_103a build only. K-major 48-B rows as three 16-B chunks, LBO 128, SBO 384 or 512 (0 of 8192 wrong with random mxf4 and nvf4 data [E0638]). TS: A in 12 contiguous columns; STTM and LDTM lane base 32(w%4), e.g. warps 0-3 [U: PTX ISA] (E0638's passing layout had the MMA on warp 4; one STTM refill per 4 MMAs 11,353 MAC/SM/cy at N192); at N >=128 SS + A_KEEP (23,439 at N192) or cg2 M256 SS are the alternatives [E0638].
- Payoff (nvf4 cy, TS vs plain SS): N64 32 vs 72, N256 128 vs 144 [E0590 B300]; TS 23,567 MAC/SM/cy (N192, 1.50×) [E0638]. No end-to-end GEMM.
- Limits: at N <=24, TS sits at its floor, 18 cy nvf4 and 14 cy mxf4; SS + A_KEEP costs 10-12 (nvf4) or 9-12 (mxf4), only with one issuer and shared A. Collector and cg2 timings at aliased SBO 256, not re-timed. Sparse + bit 31, cg2 M128 K=96, block-scaled M64 trap 715 [E0590 B300][E0591 B300].

### T14. Pick tcgen05 N at any multiple of 8
(B200; B300 reproduces the cells tested)
- How: write N >> 3 into idesc bits [17:23) at run time [E0590]. TS: the exact multiple of 8; SS M128: fill N up to 24 free. Dense N%16 = 8 runs for all 11 non-i8 kinds at M128 and the 8 non-block-scaled at M64; the dense M128 cells were value-exact with no writes beyond N in 496 of 496 [E0591]. 64 rows per SM: .ws M64 (idesc M >> 4 = 4, SASS bit 83) at N128/256, or cg2 M128. i8: N%16 = 0 above N32 [E0590][E0591].
- Payoff: TS N24 12 vs 16 at N32; .ws SS M64 N256 80 vs 128 cg1 M64 [E0590][E0591].
- Limits: block-scaled TS N24 = N8 (12-cy floor). PTX or CUTLASS acceptance is [U: PTX ISA] -> test the toolchain.

### T15. Keep ≤4 2-cycle math ops beside each 10-read HMMA
(B200, needs SASS)
- How: an HMMA reading 10 registers (16816, C quad) takes a 2-cy math-issue slot; <=7 reads (C = RZ) take none [E0536]. [HMMA + k] of LOP3, IMAD, FFMA2, HFMA2, MOV or F2FP costs 10.00 cy at k = 1, 2, 4 and 18.00 at k = 8 [E0534] -> budget 10 cy per HMMA, k <=4 beside each. FFMA2, not FFMA pairs. C = RZ on the first K step (8.000 vs 10.000) [E0536]. fp4 UNPACK_B: emit as `.word` from an nvcc cubin [E0595]; >=5 cy convert to HMMA [U: inference].
- Limits: uniform groups only; 7-10 read threshold not located; B300, GB202 not measured.

### T16. Space the HMMA epilogue by elapsed cycles per chip; pay the one-warp shortfall in the loop tail
(B200, B300, GB202, needs SASS)
- How: first read of an accumulator >=15 elapsed cy after its HMMA on B200 and B300, >=28 on GB202 [U: inference from E0653]; no write scoreboard, keep its operand-load waits [E0033]. Amortise ptxas's 20-cy back-edge (padding UIADD3, BRA.U) over more HMMAs per iteration, or run 2 warps per SMSP [E0605].
- Payoff: the tail is 12 of 140 cy per 16 HMMAs, the whole 0.4570-0.4572 vs 0.500 gap [E0605].
- Limits: HMMA.16816 f16/bf16 to f32; B300 edge measured with FADD, others MOV; Workstation Edition FADD and LOP3, LOP3 timed by stall counts, third result register unchecked [E0653].

### T19. Keep tcgen05 issue clean: one MMA warp, no guard-false MMAs, relinquish the alloc permit at once
(B200; issuer-count cells also B300)
- How: one MMA warp; TS with A in TMEM keeps no per-SM state a second issuer can evict [U: inference]. Skip a tail burst with a uniform branch, never guard-false UTCxMMA rows (active + guard-false = 43 + N/2 at M128) [E0590]. In any kernel containing alloc, dealloc or relinquish (EIATTR 0x4f), relinquish right after the alloc, even on a dead path [E0590]. M64 D is at lane 32·(m//16) + m%16. cg2 M128: columns >=N/2 sit in lanes 64-127 [E0591].
- Payoff: without relinquish 0 of 148 SMs overlap CTAs, with it 148 [E0590].
- Limits: pays only if another CTA fits and the grid exceeds one wave; admission gate B200 only.

### T20. Use cta_group::2 per SM at N32-N112 and at 64 rows per SM, with replicated operands and no concurrent cg1 work (it hangs)
(B200 rules; B300 matches 25 of 25 cg2 K=64 cells)
- Why: per SM, cg2 M256 beats cg1 M128 by 1.026×-1.147× at N32-112, cg2 M128 beats cg1 M64 by up to 2.000× (N128) [E0590]. With A in TMEM at N16, cg1 TS stays better [E0590][E0591].
- How: commit `UTCBAR.2CTA.MULTICAST [URbar], URZ, URmask`, URmask = 3 when both epilogues wait [E0591]. Tails inside cg2: disable-output-lane mask (8 URs, words 0-3 rank 0, 4-7 rank 1) [E0590] or a narrower multiple-of-16 N. By hand: TS M128 writes every A row twice, block-scaled M256 copies SFB for all N into each CTA [E0591].
- Limits: some SM pairs in (16,17) to (30,31) run narrow TS at +1 cy/MMA [E0590][E0591]; commit, replication B200 only.

### T21. Pair fp8 activations with fp4 weights in kind::f8f6f4, the TS e2m1 code in bits [2:6) of each byte
(B200)
- How: UTCQMMA kind bits [72:74) = 11, weight format 5 (e2m1), activation 0 (e4m3) [E0590]. Verified exact at M128 N16 (0 of 2,048 mismatches [E0625]; mxf8f6f4 exact-sum data only [E0590]). SS: chunk16-padded smem, 16 elements in the first 8 B of each 16-B chunk. TS: e2m1 in bits [2:6) via UTCCP d1 (`tcgen05.cp.cta_group::1.128x256b.b8x16.b4x16_p64`) [E0590].
- Payoff: TS M128 N256 reaches 8,192 MAC/SM/cy [E0625].
- Limits: chunk16 doubles smem bytes; UTCCP d1 64 cy per copy -> resident A only [E0590].

### T22. On B300, run int8 GEMMs as kind::f16 on widened operands, chunked at K = 1024
(B300 only)
- Why: ptxas rejects kind::i8 [E0038]; whether B300 has int8 tcgen05 hardware is unknown (a hand-edited SS word with bit 72 and an s8 idesc traps 715 [E0591 B300]; E0638's patched SS and TS probes fail with no error code recorded [E0638]). bf16 holds every int8 exactly; exact int32 sums on B300 [E0638], and in general up to |D| <= 2^24 [U: inference].
- How: widen once (TMA cannot widen), issue kind::f16 into fp32 TMEM; with worst-case ±128 inputs chunk K <= 1024 per tcgen05.ld + F2I int32 sum (K=2048: 1024 of 2048 wrong unchunked, 0 chunked) [E0638].
- Payoff: 3,902.6 MAC/SM/cy at M128 N256, 15.50× the 251.8 of saturated 32-warp IMMA.16832; 0 of 2048 mismatched [E0638].
- Limits: doubles smem and L2 bytes; K=2048 chunking adds 235 epilogue cy (471 vs 236) beside 8,500-8,508 MMA cy (M128 N16) [E0638].

### T23. Format code 0 in a UTCOMMA.4X idesc reads sign-magnitude int4
(B200; B300 at K = 64 and K = 96)
- Fact: a_fmt or b_fmt = 0 in an mxf4nvf4 block16 idesc reads nibbles as sign-magnitude int4 (bit 3 sign) [E0590]; 0 of 2048 wrong (ue4m3 or ue8m0; int4 × int4 and int4 × e2m1) on B200 (16,384 MAC/SM/cy, TS N=256 [E0625]) and B300 (TS N=256: 15,846 at K=64, 23,746.9 MAC/SM/cy at K=96, 1.50×) [E0638].
- How: clear idesc bits [7:10) for A, [10:13) for B; bit 23 = 1 ue8m0, 0 ue4m3; set idesc bit 31 for B300 K=96 [E0590][E0638]. Clip or rescale -8.
- Limits: only 15 distinct values exist, and -0 equals +0.

More: full trick text, payoff tables, limits; T17, T18 on tcgen05-isa → [uarch-wiki](../../uarch-wiki/ninja-tricks.md#tensor-cores)

## Unknown

- Per-warp block-scaled fp4 rate on B200 and B300 [E0590].
- Whether a DRAM-fed decode matches the per-SM ceilings [E0553].
- HMMA.SP rate on B300 and GB202; only B200 timed [E0634].
- Whether B300 has int8 tcgen05 hardware; the bit-72 probes are under T22 [E0591 B300][E0638].

More: co-issue threshold, GB202 rates, DMMA → [uarch-wiki](../../uarch-wiki/tensor-cores.md#not-known)
