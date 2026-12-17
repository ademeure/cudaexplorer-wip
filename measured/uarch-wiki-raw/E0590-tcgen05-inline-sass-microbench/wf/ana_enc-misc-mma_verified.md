## Encoding: tcgen05 allocator, fence and MMA-family bit fields (enc-misc-mma)

**Conventions.**
- The instruction is one 128-bit word. Bit 0 is the LSB of the hex string, and ranges are written `[lo:hi)`.
- Enum bit-strings are written LSB-first. For example, `[9:12)=010` means bit 10 is set.
- "flip N" means the line `bit N` in the named `encoding/<f>.txt`, which is the same record as in `<f>.json`.
- ILLEGAL means nvdisasm refused the word. Caveat: `tools/bitflip.py:57–59` also labels as ILLEGAL a single word whose failure it could not attribute. `<missing>` (bitflip.py:48) means the batch returned rows with no attributable error but none at that index (see anomalies).
- Every flip base matches, all 128 bits, a word in `donors/donor1.cubin`. I extracted the words CPU-side with a copy of `tools/cubin.py`. The PTX for each base is assigned by program order in `donors/donor1.cu`; the MMA counts match exactly (18 in donor1, 13 in donor2b, 8 in donor2a).

| flip file | base word | donor row | PTX (by order) |
|---|---|---|---|
| atomsws_fas | 000e24000800080000000006000475e3 | donor1[16] | tcgen05.alloc.cta_group::1 |
| atomsws_and | 0001e200080000000000000400ff79e3 | donor1[194] | tcgen05.dealloc.cta_group::1 |
| uvirtcount | 000fe20000000000000000800000784c | donor1[35] | tcgen05.relinquish_alloc_permit |
| fence_t | 000e24000000020000000000000073c6 | donor1[137] | tcgen05.wait::st (the only FENCE between the 8 STTM [129–136] and the LDTMs [138–]) |
| flip_utchmma, combo_mma_kind | 0011e2000800000e00ff040a080075ea | donor1[96] | kind::f16 SS |
| utchmma_ts / _ws / _ws_b | … | donor1[100] / [116] / [118] | f16 A=[tmem] / .ws / .ws collector::b1::use |
| utcimma / utcqmma / utcqmma_bs | … | donor1[99] / [98] / [101] | i8 / f8f6f4 / mxf8f6f4.block_scale |
| utcomma / utcomma4x | … | donor1[103] / [106] | mxf4.block_scale / mxf4nvf4.block_scale.block16 |

### 1. UTCATOMSWS (TMEM allocator atomics). Files: `atomsws_fas.txt` (base `FIND_AND_SET.ALIGN UP0, UR4, UR6`) and `atomsws_and.txt` (base `AND URZ, UR4`)

| bits | field | FAS base | AND base |
|---|---|---|---|
| [0:9) | opcode 0x1e3 | flips 0–8 ILLEGAL | flips 0,1,3–5,7,8 ILLEGAL; flip 2 → `UTCCP.T.S` (0x1e7); flip 6 → `ATOMG.ADD.EF.F16x2.RN` |
| [9:12) | op class, LSB-first: `010` = FIND_AND_SET (low12 0x5e3), `001` = AND/OR (0x9e3). Prior data names a CAS variant `UTCATOMSWS_13E3` (prior/digest.md:929, sm_100a block), which implies `100` [inference from the variant name] | flips 9–11 ILLEGAL | flips 9–11 ILLEGAL |
| [12:15), 15 | guard UP index, negate | 12→`@UP6`, 13→`@UP5`, 14→`@UP3`, 15→`@!UPT` | same |
| [16:24) | UR operand 1 (8-bit, 0xff = URZ) | UR4: 16→UR5 … 23→UR132 | URZ: 16→UR254 … 23→UR127 |
| [24:32) | ignored | no change | no change |
| [32:40) | UR operand 2 | UR6: 32→UR7 … 39→UR134 | UR4: 32→UR5 … 39→UR132 |
| [40:75) | ignored | — | — |
| 75 | `.ALIGN` (FAS only) | flip → `FIND_AND_SET` with no `.ALIGN` | no change |
| [76:81) | ignored | — | — |
| [81:84) | UP result (FAS only) | 81→UP1, 82→UP2, 83→UP4 | no change |
| 84, 86, [88:91) | ignored | — | — |
| 85 | `.2CTA` | → `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN` | → `UTCATOMSWS.2CTA.AND` |
| 87 | AND=0 / OR=1 (AND/OR class only) | no change | → `UTCATOMSWS.OR` |
| 91 | must be 1 | ILLEGAL | ILLEGAL |
| [92:105) | ignored | — | — |
| control | stall 0 is ILLEGAL; the write and read barriers are both legal | flip 106 (S2→S0) ILLEGAL; W0 → W1/W2/W4; R- → R6/R5/R3 | flip 105 (S1→S0) ILLEGAL; W- → W6/W5/W3; R0 → R1/R2/R4 |

Donor mapping (by order):
- alloc → FAS.ALIGN: donor1[16] and [22], a two-word retry pair. They differ only at bit 33 (UR6 vs UR4). Between them sit `NANOSLEEP 0x64` (donor1[20], low12 0x95d) and DEPBAR (0x91a at [15] and [21]).
- `alloc.cta_group::2` → FAS.ALIGN with bit 85 set: donor2a[21] and [28].
- dealloc → AND. Both `dealloc.cta_group::1` (donor1[194]) and `dealloc.cta_group::2` (donor2a[309]) have **bit 85 = 0**.
- No donor emits OR (b87 = 0 in every 0x1e3 word of donor1/2a/2b). It is reached only by flip 87.

### 2. UVIRTCOUNT.DEALLOC.SMPOOL 0x80 (`uvirtcount.txt`; = relinquish_alloc_permit)

| bits | field | evidence |
|---|---|---|
| [0:12) | opcode, low12 0x84c ([0:9)=0x04c, [9:12)=`001`) | flips 0,1,4,5,7–11 ILLEGAL; 2→`VIMNMX.U32`, 3→`STSM.16.M88`, 6→`ISETP.F.U32.AND` |
| [12:16) | guard UP: [12:15) index, 15 negate | 12→`@UP6` … 15→`@!UPT` |
| [16:32) | ignored | no change |
| [32:64) | imm32 (0x80) | 32→0x81 … 38→0xc0, 39→0x0, 40→0x180 … 63→0x80000080 |
| [64:91) | ignored; there is no .2CTA at 85 | no change. donor2a[79] (relinquish cta_group::2) has the same bits <105 as donor1[35] (XOR = {105,106,108}) |
| 91 | must be **0** | flip → ILLEGAL |
| [92:105) | ignored | — |
| control | S0 ILLEGAL (flip 105); W → W6/W5/W3 and R → R6/R5/R3 both legal | — |

`.DEALLOC` and `.SMPOOL` are not changed by any single flip in [12:128). Whether other UVIRTCOUNT ops exist is NOT-DETERMINED.

### 3. FENCE.VIEW.ASYNC.{T,S} (`fence_t.txt`)

| bits | field | evidence |
|---|---|---|
| [0:12) | opcode, low12 0x3c6 ([0:9)=0x1c6, [9:12)=`100`) | flip 1 → `REDUX.S32 UR0, R0`; flips 0 and 2–11 ILLEGAL |
| [12:16) | guard: a **regular P predicate**, not UP | 12→`@P6`, 13→`@P5`, 14→`@P3`, 15→`@!PT` |
| [16:72) | ignored | — |
| [72:74) | scope: b73=1 → `.T` (base); 00 → `.S` | flip 73 → `FENCE.VIEW.ASYNC.S`; flip 72 (b72=b73=1) ILLEGAL. b72=1,b73=0 was not tested |
| [74:91) | ignored | — |
| 91 | must be 0 | flip → ILLEGAL |
| [92:105) | ignored | — |
| control | S0 ILLEGAL (flip 106); write barrier legal (W0 → W1/W2/W4); **any read barrier ILLEGAL** (flips 113–115) | — |

Donor scan:
- `.T` appears once, at donor1[137], after the 8 STTM and before the LDTMs.
- `.S` appears before the MMA block: donor1[46], donor2b[45], donor2a[88]. Its PTX source is NOT-DETERMINED. prior/digest.md:830 places it next to the mbarrier-init `SYNCS.EXCH.64`.
- `tcgen05.wait::ld` emits no FENCE.VIEW.ASYNC: there is no other 0x1c6 word in donor1.

### 4. Control field across all 25 flip files (`encoding/*.json`)

| item | result |
|---|---|
| stall [105:109) | Every base has exactly one stall bit set. Clearing it (→ S0) is ILLEGAL in **25/25** files |
| yield 109 | Active-low. Base bit = 1; the flip shows `Y` (25/25) |
| W [110:113) | Must stay 7 (no write barrier) on the 14 files where every W flip is ILLEGAL: all 9 MMA files, the 4 STTM files and utcbar. Legal on the other 11: atomsws ×2, uvirtcount, fence, ldtm ×4, utccp ×2, utcshift. Some of these have a non-7 base: FAS and fence W0, ldtm_16dp32 W1, ldtm_pack W2 |
| R [113:116) | Flips are ILLEGAL on fence_t and the 4 LDTM files; legal elsewhere |
| wait mask [116:122) | flips add B0..B5 |
| [122:128) | No visible change in **any** file. The README's "reuse 122–125" is not observable here |
| bit 91 | Base 1 and clearing ILLEGAL in 23 files (UTC*/LDTM/STTM). Base 0 and setting ILLEGAL in fence_t and uvirtcount |

### 5. MMA-family table: verdict for each README row

| README row | verdict | evidence |
|---|---|---|
| [0:9) opcode 0x1ea | CONFIRMED | 9/9 bases decode 0x1ea; flips 0–8 ILLEGAL except utchmma_ts flip 6 → `QSPC.G` |
| 9–11 form SS `010`, TS `001`, SS+scale (Q/O) `011`, TS+scale `111` | Codes CONFIRMED (LSB-first). **CORRECTION:** `011`/`111` are legal **only for kind Q with bit63=0**. UTCOMMA uses `010`/`001` and always carries the scale operand | combo_mma_kind.json: the O rows (b63=1) with 011/111 are all ILLEGAL (`0110100`,`1110100`,`0111100`,`1111100`); `0100100`→`UTCOMMA.4X … tmem[URZ]`, `0010100`→TS UTCOMMA.4X. Codes 000/100/110/101 are ILLEGAL for every kind. utcomma(4x) flips 9/10/11 ILLEGAL. utcqmma_bs: flip 9 → TS+scale, 10 → TS unscaled, 11 → SS unscaled. utcqmma flip 11 → `tmem[URZ]` (scaled). Every O donor (donor1[103],[106],[107], donor2a[133]) has form 010 |
| [12:16) guard | CONFIRMED. Detail: [12:15) index, 15 negate | flips 12/13/14/15 → `@UP6/@UP5/@UP3/@!UPT` (9/9) |
| [24:32) A UR | CONFIRMED | flip_utchmma 24 → gdesc[UR9] … 31 → UR136; utchmma_ts 24 → tmem[UR17] |
| [32:40) B UR | CONFIRMED | flip 32 → gdesc[UR11] (UR13 on ts) |
| [40:48) idesc/metadata pair | CONFIRMED. One 8-bit index n, printed `tmem[URn], idesc[URn+1]`. **URn is the sparse-metadata TMEM address** | flip 40 → `tmem[UR5], idesc[UR6]` (nvdisasm accepts odd n). The harness writes `UDV2.x=$meta`, `.y=$idesc` (gen/gen_mma.py:50). Each dense vs `.sp` donor pair differs at bit 41 (UR4→UR6) plus only other fields that the two forms set differently; see 6c |
| [48:56) scale UR pair / disable-output-lane / zero-col-mask, 0xff = none | CONFIRMED by donor compile mapping. The "pair" part is not visible in the disassembly | Scaled forms print `tmem[URn]` (utcqmma_bs/utcomma/utcomma4x flip 48 → tmem[UR17]/[UR21]/[UR23]). Unscaled forms print a trailing `URn` (H/I/Q flip 48 → `UR254`), omitted at 0xff. Donors: disable_output_lane cg1 → UR20/UR24/UR28 (donor2b[73],[74],[80]); cg2 → UR8 (donor2a[134]); .ws zero_col_mask → UR34 (donor2b[93]); scale → UR16…UR28. The harness writes `UDV3.x=$sfa`, `.y=$sfb` (gen_mma.py:52). Which half is A and which is B: NOT-DETERMINED (see 6d) |
| 62 OMMA 2X | CONFIRMED. bit62=1 prints a **bare `UTCOMMA`** with no `.2X` suffix; 0 prints `.4X` | utcomma flip 62 → `.4X`; utcomma4x flip 62 → `UTCOMMA`. mxf4 and mxf4nvf4.block32 → 1 (donor1[103],[107]); block16 → 0 ([106]). Ignored when b63=0: all 7 non-O files (4 H, utcimma, utcqmma, utcqmma_bs) show no change, so mxf8f6f4 has no scale_vec bit |
| 63 O family | CONFIRMED. Also **requires kind=0 and form 010/001** | utcimma/utcqmma/utcqmma_bs flip 63 ILLEGAL. H→O gives `UTCOMMA.4X … tmem[URZ]`. O→H prints [48:56) as a plain `UR20`/`UR22` |
| [64:72) D tmem UR | CONFIRMED | flip 64 → tmem[UR15] (9/9) |
| [72:74) kind H `00`, I `01`, Q `11` | CONFIRMED as **values** (kind = b72 + 2·b73: H 0, I 1, Q 3). **Notation is inconsistent** with the form row: written LSB-first, I = `10`. kind 2 (b73 alone) is ILLEGAL in 32/32 combos | flip 72: H→UTCIMMA (flip_utchmma, ts, ws, ws_b), I→UTCHMMA (utcimma). flip 73: H ILLEGAL, I→UTCQMMA, Q→UTCIMMA |
| 74 .ASHIFT | **CORRECTION: TS form only** (the only TS base flipped is kind H; behaviour on TS I/Q/scaled is NOT-DETERMINED) | utchmma_ts flip 74 → `.ASHIFT`; no change on any of the 8 SS bases. Donors use .ashift only with A=[tmem] (donor2b[79],[80]) |
| [75:79) scale_d imm | CONFIRMED. **Rendered for kind H only** | 0x1/0x2/0x4/0x8 on flip_utchmma/ts/ws/ws_b; no change on utcimma, utcqmma, utcqmma_bs, utcomma, utcomma4x. PTX `q, 3` → 3 (donor1[108]); `q, 5` → 5 (donor2b[84]) |
| [79:81) B buffer | CONFIRMED, values 0–3. **Not rendered** on scaled Q/O, with bit 63 set, and (one WS datapoint) with .2CTA | ws_b flip 80 → `.BUFFER3`. utcqmma_bs/utcomma/utcomma4x flips 79–80 show no change. ws_b flip 85 → `UTCHMMA.2CTA.WS gdesc[UR8], gdesc[UR10], …` (the B qualifiers `.B_REUSE.B_KEEP.BUFFER1` are dropped). ws_b flip 63 drops `.WS` and the B qualifiers. Rendered on non-WS bases (flip_utchmma flip 79 → `.BUFFER1`) |
| 81/82 B_KEEP/B_REUSE | CONFIRMED, same scope as [79:81) | flip 81/82 → `.B_KEEP`/`.B_REUSE` on H/I/Q unscaled; no change on scaled Q/O |
| 83 .WS | CONFIRMED. Scope: H/I/Q unscaled, both SS and TS | utchmma_ts flip 83 → `UTCHMMA.WS tmem[UR16]…`; utcimma and utcqmma → `.WS`; no change on scaled Q/O. donor2b[89] (.ws i8, A=[tmem]) has b83=1 |
| 84 A_KEEP | CONFIRMED | 9/9 |
| 85 .2CTA | CONFIRMED | 9/9 (`UTCOMMA.2CTA.4X`; `UTCHMMA.2CTA.WS` is accepted by nvdisasm, utchmma_ws flip 85) |
| 86 A_REUSE | CONFIRMED | 9/9 |
| [87:91) accumulate UP | CONFIRMED. Detail: [87:90) index, **90 negate** | 87/88/89 → UP1/UP2/UP4; 90 → `!UP0` (9/9) |
| control | CONFIRMED, with additions | stall 0 ILLEGAL (flip 105, 9/9); yield is active-low; W flips ILLEGAL 9/9; wait mask 116–121 → B0..B5 (9/9); reuse not observable (§4) |
| *missing* bit 91 | ADD: must be 1 | flip 91 ILLEGAL 9/9 |
| *missing* ignored ranges | ADD: [16:24), [56:62), [92:105), [122:128) | No change in 9/9 bases |

### 6. Items the README omits

**(a) Legality of form × O-bit × kind** (`combo_mma_kind.json`, bits [9,10,11,62,63,72,73]): 128 combos, of which **20 legal, 104 ILLEGAL, 4 `<missing>`**.

| kind (b72,b73) | b63,b62 | `010` SS | `001` TS | `011` SS+sc | `111` TS+sc | 000/100/110/101 |
|---|---|---|---|---|---|---|
| H (0,0) | 0,x | UTCHMMA | UTCHMMA | ILL | ILL | ILL |
| H (0,0) | 1,0 | UTCOMMA.4X +tmem[URZ] | UTCOMMA.4X (TS) +tmem[URZ] | ILL | ILL | ILL |
| H (0,0) | 1,1 | UTCOMMA +tmem[URZ] | UTCOMMA (TS) +tmem[URZ] | ILL | ILL | ILL |
| I (1,0) | 0,x | UTCIMMA | UTCIMMA | ILL | ILL | ILL |
| I (1,0) | 1,x | ILL | ILL | `<missing>` | `<missing>` | ILL |
| — (0,1) | any | ILL | ILL | ILL | ILL | ILL |
| Q (1,1) | 0,x | UTCQMMA | UTCQMMA | UTCQMMA +tmem[URZ] | UTCQMMA TS +tmem[URZ] | ILL |
| Q (1,1) | 1,x | ILL | ILL | ILL | ILL | ILL |

**(b) Kind sub-encodings live in the runtime idesc, not in the instruction word.**
- f16 vs tf32 (donor1[96] vs [97]): no differing bits below 105.
- mxf4 vs mxf4nvf4.block32 ([103] vs [107]): they differ only in bits {50,51}, i.e. the [48:56) UR.
- block16 ([106]) additionally clears bit 62 ([103]^[106] = {49,62}).
- The harness uses one SASS form per family and sets the sub-type through idesc (gen/kinds.py: bf16/f16/tf32 → `h`; e4m3…e2m1 → `q`; s8/u8 → `i`; mxf8 → `qs`; mxf4 → `o2`; nvf4 → `o4`).
- sf_id is in the runtime idesc (`idesc_bs`: b_sf_id [4:6), a_sf_id [29:31), gen/cfglib.py). No instruction-word bit for it was observed. PTX carries sf_id only in idesc, so no donor varies it.

**(c) There is no `.SP` bit.** Sparse is selected in the idesc (bit 2, `idesc_dense`/`idesc_bs` in cfglib.py), and the metadata TMEM address goes in URn of the [40:48) pair.

| dense vs `.sp` donor pair | differing bits <105 |
|---|---|
| f16 SS: donor1[96] vs [115] | {41} |
| .ws f16: donor1[116] vs donor2b[92] | {41} |
| cg2 f8f6f4: donor2a[122] vs [135] | {41} |
| mxf8f6f4.block_scale: donor1[101] vs donor2b[85] | {41, 49} (49 = scale UR16→UR18) |
| f16 TS: donor2b[84] (scale_d 5) vs [87] | {41, 75, 77} (75, 77 = scale_d 5) |

**(d) Scale operand.**
- The PTX `[sfa],[sfb]` operands map to the single [48:56) index. The harness passes it as a 64-bit UDV3 {x = sfa, y = sfb}.
- The value gates in `res_fmt_*.json` use identical A and B scales (kinds.py:26 returns one `fill_sf`), so they cannot tell the x and y halves apart.
- `gen/sem5.py` tests sf_id with distinct SFA and SFB, but `sem5_result.json` and `sem6_result.json` are not committed; only the `sem5/6_outs.pkl` hashes are (gen/LARGE_ARTIFACTS.sha256). The role of each half is therefore NOT-DETERMINED.
- 2X vs 4X is controlled only by bit 62, and only for O. Q block-scaled has no scale-vector bit.

**(e) Collector qualifiers** (donors, decoded by order):

| PTX | bits |
|---|---|
| collector::a::fill / use / lastuse / discard | 84 / 84+86 / 86 / none (donor1[109],[113],[110],[114]) |
| collector::b0::fill / b1::use / b2::lastuse / b3::discard | buf0+81 / buf1+81+82 / buf2+82 / buf3 (donor1[117],[118], donor2b[90],[91]) |

**(f) Cross-arch note** (prior data, not flip-verified): on sm_103a the words with b63=1, b62=0 print `UTCOMMA.BLOCK16` (prior/digest.md:945–946, sm_103a block from line 937; low words `800a0806040009ea`, `80061e12140075ea`). That is the same bit that prints `.4X` on sm_100a.

### Anomalies
- `encoding/combo_mma_kind.txt`, named in the task, does not exist; only `combo_mma_kind.json` is committed.
- 4 of the 128 combos are `<missing>`. All four are I + b63 + 011/111, words `0011e2000800010e80ff040a08007dea`, `…80ff040a08007fea`, `…c0ff040a08007dea`, `…c0ff040a08007fea`.
  - `<missing>` (tools/bitflip.py:48) is written only when sass_analyze returned rows for the batch without an attributable error. A refused word would instead have been isolated and labelled ILLEGAL, so these words were not visibly refused.
  - Their legality is NOT-DETERMINED. Settle it by disassembling each word alone and reading the raw nvdisasm output.
  - `<missing>` also occurs at one opcode bit in 7 single-flip files: utccp, utccp128 and utcshift at bit 1; sttm, sttm_x8, sttm_16dp32 and sttm_expand at bit 3. None of these affect the control-field results in §4.
- ILLEGAL also covers any single word whose nvdisasm/KernelBox failure could not be attributed (bitflip.py bisect → `illegal.add`). A transport error would therefore be recorded as ILLEGAL.
- Some sub-kinds are chosen through idesc yet fail every value gate:
  - `res_fmt_ss.json`: e2m3, e3m2 and e2m1 `q_ss` fail **12 of 12** cells (bad = 18944 = 148×128 at M64, 37888 = 148×256 at M128).
  - `res_fmt_ws.json`: of 42 WS cells, 14 pass, **19 have bad = 18944** and 9 end in CUDA_ERROR_ILLEGAL_INSTRUCTION (715) (hws_ss N=16/32/96 at M=32/64/128). The 19 bad cells are every M=32 cell that ran (11), M=64 SS at N≥128 (6), and hws_ts at M=64 for N=64 and N=128 (2).
  - The README's WS throughput law cites this file without flagging the failures. Its M=32 row (12+N/4) rests entirely on value-gate-failing cells.
  - `res_fmt_ss.json` also has 6 errors: the block-scaled kinds (mxf8/mxf4/nvf4) at M=64, N=16 and 64, all CUDA_ERROR_ILLEGAL_INSTRUCTION. This matches the README's trap note.