---
updated: 2026-12-17
sources: uarch-wiki/pipes-and-rates.md, uarch-wiki/ninja-tricks.md
---
# Pipes and rates (B200, B300, GB202)

Issue rates, FMA sub-pipes, 4/5 parity, XU, banks, reuse, URs, warp primitives, fp64. Stalls: [issue-and-stalls](issue-and-stalls.md).

SMSP = one of 4 scheduler partitions per SM, ≤1 warp inst/cy each. Rates: warp inst/SM/cy or cy/op, solo warp unless stated. Uncited table cells: one external NCU count [U].

## Hazards

- !! Parity: a fixed-latency result needs 4 cy on the same side (ALU or FMA), 5 across; at 4 across the consumer usually reads neither old nor new (B300 hard zero [R0033], or the producer's first source or zero [E0592]). Unknown route → 5.
- !! XU: wait the write scoreboard on every consumer. No interlock: a minimum-stall dependent chain applies ~half its generations, sm_89, sm_90a, sm_100a, sm_103a, sm_120a [E0441, E0338, E0421]. Fixed spacing holds only for a solo warp, empty queue [E0592, R0048]. Conversion rates do not predict edges.
- !! B300, GB202 fp64: always wait the producer's write scoreboard; no stall 1-15 suffices (raw edge ≥36 cy) [E0004, E0440], and padding fails under load [R0048, E0091]. Stall 0 is value-exact but costs 75.0 cy/op on B300 with no load outstanding → never emit [R0004].
- !! B200 fp64: the write scoreboard protects nothing for a close waiter [E0594]; space by elapsed cycles (fp64); one cy short → F2F, F2I, STG.E.64 see fresh high + stale low word [E0595]. fp64 control words ported between B200 and B300/GB202 are wrong both ways.
- !! fp64 WAW: an op without write scoreboard can overwrite a younger write to its register, after 12 unprotected ops on GB202, ~36 on B300; drain cures; a ~60 cy gap before the younger write did not (GB202), longer gaps untried [E0440].
- !! B300 fp64 cover: a wait on an earlier op's scoreboard covers nothing; an op issued just after another fp64 op has a deferred edge [R0048].
- !! DSETP, slow parts: predicate at 51 cy, stale at 50, one run [R0015]; scoreboard the DSETP, guard waits on it, scoreboard the guarded op's output [E0063]. B200 → @P0 IADD3 14 cy, stale at 13 [E0595].
- !! Reuse (B200): writes never invalidate an entry, so never flag a slot whose register the same inst writes (`FFMA R28, R28.reuse, R40, R42`) [E0521, E0532]. T11.
- !! UR index: Blackwell allows UR0-UR79; UR80-UR254 fault with error 715 at decode [E0339 B200, B300, RTX PRO 6000]. Never mask an index into range.
- !! UR address on a vector memory row: LDG.E.128, STG.E.128 and ATOMG.E.ADD read it 8 cy after UIADD3, 12 after R2UR, not the scheduler's 6; B200 with the bit set or clear, B300 STG only [E0573, E0634]. Bit set: stall 12 does not encode [R0032] → stall 8, then a NOP of stall 4-6, 12-14 cy in all, gave the new address [E0634]. T6.
- !! B300: dependent UIADD3 at stall 1 reads stale; UISETP → BRA.U 8 cy, stale at 7 [R0013].
- !! R2UR → tcgen05, B200: a plain R2UR writing the D TMEM address → UTCHMMA, UTCIMMA, UTCQMMA 6 cy [E0590 B200] [E0640], → LDTM, STTM, UTCCP 12 [E0590 B200]; B300 reproduced 6 for UTCHMMA [E0590 B300]. The B descriptor's high word needs 7 cy after a plain R2UR or R2UR.BROADCAST before UTCQMMA or UTCOMMA.4X, B200 and B300, idle or right after 6 back-to-back MMAs; at 4-6 cy the MMA reads the old value [E0640]. See [tcgen05-isa](tcgen05-isa.md).
- !! USTGR reads its URs late: arm a read barrier on it, wait before rewriting its address or data UR [E0461-ustgr-feeds B200]. USTGR, UREDGR, UMEMSETS reject any write scoreboard [E0582 B200, B300].
- !! UREDGR is ADD only: ptxas 13.4 silently compiles every red.async.release min, max, and, or, xor etc. to .ADD [E0582 B200].
- !! B200: never interleave a packed FP op 1:1 with a scalar FP op [E0524].
- !! The old ISA census throughput store authors bit 109 clear, so a row without .reuse reads max(pipe floor, 2) [E0468].

More: fp64 padding-failure and chain counts → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#fp64)

## Issue rates and the no-yield bit

| warp inst/SM/cy | B200 | B300 | GB202 |
|---|---|---|---|
| FFMA, FADD, FMUL, FHFMA | 4.0 | 4.0 | 4.0 |
| HFMA2, HADD2, HMUL2, HFMA2.BF16, FFMA2 | 2.0 | 2.0 | 2.0 |
| IMAD, IMAD.SHL; alu heavy | 2.0 | 2.0 | 2.0 |
| IMAD.WIDE, IMAD.HI | 1.0 | 1.0 | 1.0 |
| alu light: FSEL, FSET, ISETP, FMNMX | 1.97 | 1.97 | 3.87 |
| MUFU, POPC, FLO, BREV | 0.5, measured for MUFU.RCP [E0634] | 0.5 MUFU.RCP [R0045] [E0652]; MUFU.EX2 0.847 at 1 warp/SMSP, 0.992 at 2 [E0638] | 0.5 [U] |
| fp64 | ~1.97 [U] | ~0.06 register DFMA [R0047]; ~0.05 DADD, DMUL, immediate DFMA, one warp [R0004] | 2-32 warps, board not recorded: 0.0625 register DFMA; 0.0526 DADD, DMUL, immediate DFMA [E0639] |
| LDS, STS | 128 B/SM/cy conflict-free = 1.0 for 32-bit, 0.25 for 128-bit; LDS from 2 warps, STS from ~8 [E0365] | same [E0365] | 0.2 to 0.5 at one shared address [U] |
| UIADD3, ULOP3 | 2.0 [E0384] | 2.0 [E0384] | 4.0 [E0384] |
| warp HMMA.16816 | 0.5 dense [E0604]; HMMA.SP.16832 0.4389 at 3 warps/SMSP [E0634] | 0.5 dense [E0604]; 2-8 warps/SMSP: 0.4999-0.5001 in E0605's loop [E0605], 0.4923-0.5006 by slope re-run on 148 SMs [E0652]; E0638's one-CTA loop 0.466-0.475 by slowest warp [E0638], not a pipe bound [E0652] | 0.25 [E0604] |

- Per SMSP, B200, B300: fma 1.0/cy, alu, fmaheavy, uniform 0.5 [E0381, E0384]. A uniform op beside FFMA costs only its issue slot while uniform ops ≤ half the stream [E0384].
- B300 IMAD.HI 5 cy/op solo all-register [E0566] → table's 1.0 unconfirmed.
- No-yield bit 109 clear: a warp issues ≤ once per 2 cy, any op [E0006, E0036, E0380]. Set: the pipe sets the rate; B200, B300 FFMA, FADD, FMUL 1.000 cy/op if bank-clean, IADD3, LOP3, MOV, IMAD 2.000, POPC 8.000 [R0001, R0007]; B300 `UMOV URd,imm` 1.000 [R0031].
- GB202, bit set, 1.000 cy/op: FFMA, FMNMX, VIADD, MOV [E0464]; LOP3, IADD3, LEA 2.000 [E0464].

More: uniform mix law → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#pipe-classes-and-issue-rates); GB202 op lists → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#gb202-differences-in-pipes-and-math-ceilings); sm_103a pipe labels → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#sm_103a-pipe-labels)

## FMA sub-pipes (B200) and parity

An in-order occupancy rule, re-fit to E0524's cycle counts, fits its single-warp mixed cells to 1 percent (one warp per SMSP, no-yield set, stall 1, 480 independent inst, 1:1 or 1:1:1) [U: re-analysis of E0524]; multi-warp not evaluated.

- fmaheavy (A), fmalite (B), ALU each busy 2 cy after accepting; ≤1 issue/cy in program order; an inst waits until its units are free. Both A and B free: HFMA2, HFMA2.BF16, HADD2, HMUL2, FFMA2. A only: IMAD, IMAD.SHL, HADD2.F32. Whichever sub-pipe is free: FFMA, FADD, FMUL, FHFMA. ALU: LOP3, IADD3, F2FP.
- Not max(A, B, ALU demand, issue slots) with free steering: it predicts 720 for HFMA2:FFMA and 480 for HFMA2:LOP3:FFMA against 961 and 641 measured [U: re-analysis of E0524].
- 480-inst 1:1 mixes: packed:LOP3 483 cy; packed:FFMA or packed:IMAD 961 (each waits 2 cy for the other); IMAD:FFMA 482 [E0524]. Packed ops save issue slots, not time: HFMA2, FFMA2, FFMA all 128 MAC/SM/cy.
- Decode in the gap: F2FP.BF16.E2M1.UNPACK_B is 482 beside an FMA-side op, 962 beside LOP3 [E0524].
- Packed → f32: bf16x2 by ALU `LOP3.LUT Rd,Rs,0xffff0000,RZ,0xc0`, `SHF.L.U32 Rd,Rs,0x10,RZ` or `PRMT Rd,Rs,0x5410,RZ`; f16 by HADD2.F32 (fmaheavy); not F2F (XU 8.000) [E0524].
- Parity: FFMA, FMUL, FADD among themselves 4 cy [E0558]; B200, B300 MOV and IADD3 both ALU side, 4; GB202 MOV is FMA side, 5 to IADD3 [E0558, R0033]. IMAD.WIDE.U32 as a consumer read fresh at 4 across sides from LOP3 and IMAD producers only, solo warp, bit clear, B300 [R0033]; other producers not tried → 5. As a producer: low word → MOV at 3, high word 4 for STG data, 5 for IADD3 and MOV [R0033, E0592, E0595].

More: full mix table, ALU-ratio rule → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#the-fma-port-has-two-sub-pipes-on-b200); GB202 IADD3 routes → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#pipe-parity-and-the-45-rule)

## XU and conversions

- One XU per SMSP; its 8 cy solo interval is the SMSP's whole acceptance. B300: 4 RCP warps on 4 SMSPs → 0.500 MUFU/SM/cy in per-warp medians; 2 or 4 warps per SMSP add nothing [R0045, R0047]. B300 one-SM loop of 8 chains per warp, an FMUL after each MUFU.RCP, by slope: 0.4295 at 1 warp/SMSP, 0.4964 at 2, 0.4996-0.4999 at 4-8 [E0652]. B300 4-cy MUFU.EX2: 0.847 at 1 warp/SMSP, 4.00x one SMSP; 0.992 at 2 [E0638]. B200: non-ftz PTX rcp.approx.f32 gets FSEL range checks and peaked at 0.4704; .ftz has no FSEL, but ptxas folds .ftz chains [E0634] [E0647].
- Solo: B200 8.000 all MUFU [E0421]; B300 8.00, but 4.00 for EX2 [E0337, E0338]; a solo-warp RCP, EX2, POPC rotation ran at 6.67 with no switch cost, other MUFU pairs unmeasured [E0338, R0003]; MUFU.EX2.F16x2 8.000 = 4 per element, sm_103a only [E0422].
- B300 RCP, POPC edge, one warp, empty queue: 16 cy, stale at 15, one run, 17 not excluded; scoreboard resolves at 18.0 [R0003].
- F2FP.*, I2FP.* (ALU) 2.0 cy/op, edge 4 to ALU, 5 to FMA side; F2F, F2I, I2F ≤32 bits (XU) 8.0, edge 16; 64-bit forms 8 to 10 B200, 16 B300, edge 20 / 40 [E0422, E0592, E0595].
- No integer divide instruction: u32 62.000 cy/op (~57 without its XOR hop [U: re-analysis of E0427]), s32 66.000 on B200, B300; u64 310.4 B200, 359.4 B300 [E0427]. IEEE f32 divide 58.4 B200, 59.4 B300, about the same as u32 [E0427]; a 32-divide chain taking the dividend from 4 down to 2^-62 averaged ~146 cy per divide [E0424, E0427], perhaps an FCHK slow path on those values, untested [U: inference].

More: B200 MUFU.RCP rates → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#pipe-classes-and-issue-rates); per-function list, B200 edges → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#xu-mufu-popc-and-bit-operations); .RS rounding, operand values → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#conversions-and-integer-divide)

## Register banks and reuse (B200 structure)

- 2 banks, Rn in bank n mod 2 [E0383, R0007]. Each distinct same-bank source beyond the first costs +1 issue cy: FFMA with 3 distinct even sources 3.000 cy/op [E0383].
- Solo cy/op = max(pipe floor, stall, reads in busiest bank), exact at stall 1-5 and 8 [E0529, E0531]. An SMSP's warps share read ports [E0526]. No operand bypass: an accumulator in its co-sources' bank costs 3.000 cy/op [E0526, E0383].
- .reuse: bits 122, 123, 124 flag slots A, B, C; 6 entries, one per (slot, bank), per SMSP shared by its warps; the producer carries the flag [E0521, E0526, E0109]. A hit saves one read; with matched stall counts (stall = warp count) warps reading the same keys destroy each other's entries from 2 warps/SMSP up, while at the default stall bursts keep the gain (4.035 vs 6.027 cy/op at 2 warps) [E0526, E0529]. T11.

More: slot-to-port map, depth probes, flag statistics → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#the-reuse-cache)

## Uniform registers

- ptxas pins UR4:UR5 as the global-memory descriptor → 78 free URs [E0339 B300]. For UR64-UR79 move it (ULDC.64 or LDCU.64, rewrite each desc[UR4]) or drop it (`STG.E [R2.64+URZ]`) [E0339 H100, B200, B300, RTX PRO 6000].
- USTGR, one warp: address 8 after UIADD3, 12 after R2UR [E0461-ustgr-feeds B200]. Immediates need bit 5 set → 8 words per base. Past ~64 uniform stores per SM each costs ~20 cy → gather into registers, store wide [E0557 B200].

More: field widths → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#the-uniform-register-file); immediate scheme → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#uniform-stores-and-uredgr)

## Warp primitives

Latency under ptxas's control words / 1-warp rate (8 chains) [E0428], and per-SM saturation ceiling (W=1..8 warps/SM, 4 chains each) [E0433]; B200 = B300:

| op / SASS | B200, B300 lat / rate (cy) | B200, B300 SM ceiling (op/cy) | GB202 lat / rate (cy) | GB202 SM ceiling |
|---|---|---|---|---|
| `SHFL.BFLY` | 24.0 / 3.79 | 1.0 (W=8) | 29.0 / 4.46 | 0.5 (1 unit/SM [E0087]) |
| `SHFL.IDX` | 26.0 / 4.12 | — | 31.0 / 4.66 | — |
| `REDUX.SUM`, `REDUX.OR` (`+ MOV UR→R`) | 44.0 / 11.4 | 0.50 (`REDUX.OR` shared ADU; 1 warp = 0.089) | 45.0 / 11.5 | 0.50 (`REDUX.OR`) |
| `CREDUX.MIN` (GB202: `REDUX.MIN`) | **17.8 / 2.46** (2.000 dense [E0435]) | **≥1.74** at W=8, still rising (per-SMSP ALU) | 45.0 / 11.5 | none (no `CREDUX`) |

- **`CREDUX` vs `REDUX` vs `SHFL` (B200, B300 only):** `redux.sync.min` lowers to `CREDUX.MIN URd, Rs` (per-SMSP ALU, not the 0.50/cy shared ADU): **2.5× lower latency, 4.6× faster 1-warp rate** vs `REDUX.SUM`/`.OR`+`MOV UR→R`, **≥3.5× SM throughput** vs `REDUX.OR`, and **7.9× lower latency / 12× less issue** vs a computed 5-round `SHFL.BFLY`+ALU tree (140 / 29.5 cy) [E0428, E0433]. Only `CREDUX.MIN` was timed; `sm_100a`/`sm_103a` schema & PTX `redux.sync` also support `CREDUX.{MIN,MAX,MINABS,MAXABS}[.{S32,F32}][.NAN] URd, Rs` (implicit u32 when untyped, writes `UR*` directly, `.reuse` on `Rs`) for warp-wide softmax max, FP8/FP4 block absmax (`MAXABS.F32`), single-hit uniform broadcast into `UR*` (1 lane non-zero, 31 lanes 0), and top-k/max value (pair with compare/ballot or packed key to recover an argmax lane index) [U: PTX ISA]. Float sums still need a `SHFL.BFLY` tree. GB202 has no `CREDUX` (all `redux.sync` ops use `REDUX`).
- `match.any.sync` spans 17× on one instruction with distinct values [E0435], and 10.34× in a 4-instruction chain (36.5 cy at ≤2 groups → 377.5 cy with full values and ≤32 groups; distinct count was not read back) [E0428, E0433].
- Hand-write hot `elect.sync`: runtime member mask lowers to 6 ops + `BSSY`/`WARPSYNC.COLLECTIVE` (+33–34 cy); bare `ELECT PT, URd, PT` is 1 issue slot [E0428, E0435]. Full-mask `__syncwarp()` is 1 slot (deleted in converged blocks by ptxas) [E0428, E0435].

More: MATCH, VOTE, POPC, full SM ceilings → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#warp-primitives)

## fp64

| interval, cy/op | B200 | B300 | GB202 |
|---|---|---|---|
| DADD, DMUL | 2 | 19 | 19 [E0281, E0420, E0126] |
| DFMA, immediate operand | 2 | 19 | 19 [E0281, E0126, R0004] |
| DFMA, three register sources | 2 | 16 | 16 [E0281, E0420] |

- B300 fp64 is SM-shared: 4, 8, 16 register-c DFMA warps give 0.0625 to 0.0631 warp-DFMA/SM/cy [R0044, R0047]. GB202, board not recorded, also shares one fp64 pipe/SM: 2-32 warps complete a register-c DFMA every 16.00 cy, a DADD, DMUL or immediate-c DFMA every 19.00 [E0639]. One warp, a DADD 2 cy before the producer: an unwaited DADD or register-c DFMA result first fresh at 56 cy, stale at 52 for DADD and 50 for DFMA; alone, fresh at 38 for DADD and ≤ 44 for DFMA, the shortest gap tested [E0639]. Cover: T9.
- B300 edge / round trip, one warp, empty queue: register DADD 40 / 48, register-c DFMA 46 / 54 [E0594, R0037].
- B200 no-wait spacing after register DADD, one warp/SM, empty queue: DADD, IADD3, MOV 8 cy; F2F, F2I 5; STG.E.64 data 6 [E0595].
- B300 rolling scoreboard: a wait on any fp64-pipe op's scoreboard delivers every result issued at or before it [R0020, R0048]. T9.
- fp64 a / b: 125.25 cy/op B200, 474.25 B300, one warp [E0424].

More: GB202 edges, under-load chains, sqrt, DMMA → [uarch-wiki](../../uarch-wiki/pipes-and-rates.md#fp64)

## Tricks

### T1. Move ptxas's IMAD and VIADD rows back to the ALU port in a packed-FMA loop
(measured B200, inference B300; needs SASS)
- Why: a packed op holds both FMA sub-pipes, so ptxas's fmaheavy IMAD.MOV.U32 and VIADD rows serialise beside it [E0524, E0576].
- How: IMAD.MOV.U32 → MOV, IMAD.SHL.U32 → SHF.L.U32 or LEA, VIADD → IADD3, while ALU rows ≤ packed ops. Decode or address math in the gap, not both. Re-space consumers that changed side [E0524, E0558].
- Payoff: up to ~2x on the mixed segment, 961 cy → 483 [E0524].
- Limits: one warp/SMSP, stall 1, 1:1 [E0524]. IMAD.MOV.U32 fmaheavy-only and VIADD's port (B300 NCU label) are inferred [U: inference]. Needs ALU headroom.

### T2. Spread XU work across the four SMSPs by hardware slot, not by adding warps
(XU rates B300 and B200; slot rule B200, B300, GB202)
- Why: XU throughput scales with SMSPs, not warps [R0045, R0047]; a warp's SMSP is SR_VIRTID mod 4, not its CTA warp index [E0592].
- How: read `%warpid` [E0429]; give XU roles to warps covering residues 0 to 3, each with ≥3 independent MUFU streams (a waited result resolves in ~18 cy on B300 [R0003], so two streams issue every 9 cy [U: inference]).
- Payoff: B300 0.500 MUFU/SM/cy over 4 SMSPs vs 0.125 from one [R0045].
- Limits: B200 SASS at 4 and 8 warps/SMSP only [E0634]; at 1 warp/SMSP, loops with an FADD or FMUL per MUFU.RCP fell short: B200 0.4867, capped at 0.4990 by its stall fields, so undecided [E0647]; B300 0.4295 with 8 chains per warp, R0045's loop not re-run [E0652]; GB202 peak unverified [U]. Start order is not warp-id order [R0040], and on GB202 a second CTA took slots 1, 2, 3 and 0 [U: unsealed GB202 runs] → read the slot in every warp.

### T6. Space a UR address on a vector memory row 8 cy after UIADD3 and 12 after R2UR, not 6
(LDG, STG, ATOMG B200; STG B300, USTGR B200; needs SASS)
- Why: Hazards (UR address). With the bit set, stall 12 does not encode [R0032], so bridge R2UR → [R.U32+UR] with a NOP or independent op; stall 8, then a NOP of stall 4-6, gave the new address [E0634].
- How: advance the 64-bit UR pair (`UD0`, not `UV0`), then ≥8 cy of independent work before the LDG, STG or ATOMG, 12 after R2UR; or add the base into registers with IADD3 and IADD3.X; IADD3 reads the UR at 6 [E0573], and IADD3.X presumably does too [U: inference]. sass_analyze still treats the address as a datapath read [U: our tools].
- Payoff: correctness for ≤2 cy, 6 after R2UR, 0 when work fills the gap [E0573, E0634].
- Limits: one warp; B200 with the bit set or clear, 32 cubins x 6 kernels [E0634]; B300 bit clear, STG only, 45 trials/arm [E0573]. MIO pressure unmeasured. B300 loads and atomics, and other UR rows: same spacing, a safe inference [U: inference].

### T9. Arm one scoreboard on the last op of an fp64 batch
(B300 and GB202; needs SASS)
- Why: the rolling scoreboard (fp64) [R0020, R0048] comes from pipe-entry arithmetic, not an in-order law.

```sass
DFMA $a, $x, $y, $c0 {S1}
DFMA $d, $w, $z, $c2 {S2 W5}     // issues last, covers $a, $d
DADD $s, $a, $d {S1 B5}          // after independent work
```

- How: arm only the last-issued op; also wait before the first row that rewrites a batch destination (WAW) [E0440]. In a loop the armer must issue after every producer of the iteration [U: inference], since on a backedge textually later ≠ issued later [R0048].
- Payoff: frees scoreboards. Early results wait 65-69 cy vs 46-52 standalone [R0048].
- Limits: one warp, empty queue; B300 armers tested: DADD, DFMA, I2F.F64.U32 [R0036, R0048]. GB202, board not recorded, one warp: cover held in 32 of 32 lanes for all four DFMA, DADD pairs, armed op first 29-30 of 32 stale [E0639]. A MUFU armer guarantees nothing [R0048]. Not B200.

### T10. Keep DFMA's c operand in a register, and issue DADD and DMUL as register-c DFMA
(B300 only; needs SASS)
- Why: register-c DFMA issues every 16 cy, immediate c, DADD, DMUL every 19, on an SM-shared pipe [R0004, E0281, E0420, E0126].
- How: hoist constants into aligned register pairs. As an inference [U: inference], DADD → `DFMA d, a, 1.0, b`, DMUL → `DFMA d, a, b, -0.0` (never .RM); NaN payloads may differ; never timed or value-checked. Use a `__sass__` block (ptxas likely folds it back) and a bit-exact gold arm with signed zeros.
- Payoff: immediate-c DFMA 19.000 → 16.000 cy/op solo, 1.19x [R0004].
- Limits: slows dependent chains (register-c DFMA edge 46 vs 40 for register DADD) [R0037, E0594]. Not B200 (every form 2 cy) [E0281].

### T11. Budget register-bank reads per SMSP, give co-SMSP roles disjoint reuse keys, and re-check flags after every edit
(B200 only; needs SASS)
- Why: roles on one SMSP keep hits only if neither reads the other's (slot, bank) key [E0531]; a write inserted between a flagged row and its next same-key reader silently serves the old value [E0521, E0532].
- How: (1) ≤1 read per bank per FFMA after .reuse, counting the accumulator [E0526], unless one warp/SMSP at stall ≥3. (2) Co-SMSP roles (slots w and w + 4 [E0592]) keep off each other's reused keys. (3) After any insert or rename, strip each flag whose next same-key read follows a write to that register (LDG write-back too), or a branch, which is unmeasured [E0532].
- Payoff: 2 warps/SMSP at stall 2, 2.008 vs 3.004 cy/op [E0531]; a stripped flag costs ≤2 cy/inst for one warp [E0383, E0531].
- Limits: B200, 2 warps/SMSP; reading each other's keys loses every hit, 6.000 cy/op [E0531].

More: full tricks → [uarch-wiki](../../uarch-wiki/ninja-tricks.md#issue-registers-and-the-slow-fp64-chips)

## Unknown

- B300: FMA sub-pipe timing, reuse structure, read-port sharing; queued fp64 edge with more warps.
- Whether .reuse is honoured with bit 109 clear.
