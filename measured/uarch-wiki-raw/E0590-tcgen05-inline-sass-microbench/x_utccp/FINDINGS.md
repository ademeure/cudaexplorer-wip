# x_utccp — UTCCP / UTCSHIFT on B200 (sm_100a): findings

Dir: `$SP/tc5/x_utccp/` (SP = <scratch>).
Silicon: NVIDIA B200 (KernelBox, sm_100a). Artifacts: `tc5_cp` (gen/ build, read-only), `tc5x_utccp_1` (gen_x.py: decompression on all
shapes, ord_* ordering kernels, sh_* shift kernels). Session 1 (10:13-10:41) produced cp1/cp1b/cp1c/cp_t2/dec2/ord1/sh1 data; session 2
(this file, from 12:51) re-analysed it and added the runs listed per section.

Verdicts: CONFIRMED / REFUTED / NOT-EVALUATED. Every number names its result file (and item/cell where the file has several).
Artifacts built in session 2: tc5x_utccp_2 (ord2, 39 kernels), _3 (LDTM poll, plain PTX), _4 (ord3), _5 (shift ordering, plain PTX),
_6 (back-to-back shift ordering, binary-patched), _7 (TS kinds), _8 (multi-issuer, plain PTX), _9 (decompress -> MMA), _10 (NOP
spacing timeline), _11 (WAW window); patch ids/shas in `tc5x_utccp_<n>.patches.json` / `<name>.build.json`.

## Summary (verdicts; details and file/cell citations in the sections below)

| # | question | verdict | key evidence |
|---|---|---|---|
| 1 | U4x16P64 / U6x16P32 value map | CONFIRMED: per 16-B source chunk, output byte e = nibble e (LSB-first, low 64 bits) << 2, resp. 6-bit field e (LSB-first, low 96 bits) at bits [0:6); padding (high 64 / 32 bits) ignored; footprint = plain shape; all 6 shapes; UTCQMMA TS kind::f8f6f4 consumes the result as e2m1/e2m3 in byte = K order | `res_cp1.json` 40 cells, `res_dec2.json` 80 cells, `res_cp2.json` items 0-11 (position-coded), `res_ord7.json` (MMA readout): 0 mismatches |
| 2 | lane/column map of every shape | CONFIRMED one law (core-matrix source addressing; row r -> lane r / 32r+lane%32 (4x256b) / multicast pairs 02_13, 01_23 / x4); swizzle phase = ((addr>>7) - base_offset); LBO ignored when swizzled; taddr col%4 and lane%32 rules; layout type 1 traps 715 | `res_cp1b.json` 78 legal cells match (base_offset cells via the minus law), `res_baseoff.json`, `res_cp1c.json`, `res_lane.json`, `res_cp2.json` |
| 3 | UTCSHIFT.DOWN | CONFIRMED: lane l <- lane l+1 inside each 32-lane sub-partition, lane 31/63/95/127 keep their value, 8 columns from taddr.col (16-B aligned), lane field ignored; 12.000 cy/shift/SM, single 77 cy t0->observed (46 after issue, likely the commit floor [inference]); ordered vs cp and vs a following MMA, NOT ordered after a short MMA's D write | `res_sh1.json`, `res_sh2.json`, `res_shord1.json`, `res_ord4.json` |
| 4 | UTCCP rate vs LBO/SBO/swizzle | flat: 64/32/16/8/6.625 cy per copy (128x256b/128x128b/64x128b/32x128b_x4/4x256b), single 112/77 cy, identical over 12 legal geometries incl. alias and same-bank strides; no bank-conflict effect (REFUTED); 64 B/cy/SM copy engine shared by all issuing warps | `res_cp_t2.json`, `res_mi1.json` |
| 5 | MMA right after UTCCP sees the data? | into a TMEM operand (TS-A, SFA): YES (CONFIRMED, all 45 cells). Into the accumulator of a **TS-form** MMA (UTCHMMA/UTCQMMA/UTCIMMA, M=128/64): **NO** — deterministic lane-ordered race (REFUTED in 32/36 cells; needs spacing >= copy duration + ~8 cy, or commit+wait). SS-form MMAs: saw it in every cell (they wait). MMA then copy/shift onto its D: not ordered for short N | `res_ord1_cls.json`, `sum_ord2.txt`, `sum_ord3.txt`, `res_ord5.json`, `res_ord6.json` |

## Q1. Decompression UTCCP.*.U4x16P64 / .U6x16P32 (PTX .b8x16.b4x16_p64 / .b8x16.b6x16_p32): exact value map — CONFIRMED

Method: one copy per cfg, TMEM pre-filled with sentinel 0x7fc0dead, dump of lanes 0..127 x cols 0..255. Images: U (unique words
0xA0000000|i), R1/R2 (random, seed 580), PAD (data bytes 0, padding bytes 0xFF), ONES (all 0xFF) (`cp1.py`, `imgs_cp1.npz`);
full-map model check = every written word compared with the model, plus 'written outside the predicted footprint' count.
Analysis `an_cp1.py` -> `res_cp1.json` (re-run in session 2 from `raw_cp1.json`/`maps_cp1.npz`: byte-identical output),
`dec2.py` -> `res_dec2.json` (other shapes, artifact tc5x_utccp_1).

**Law (source 16-B chunk -> 16 TMEM bytes).** Each 16-byte source chunk is fetched exactly where the plain (non-decompressing) copy of
the same shape fetches it (same descriptor/LBO/SBO/swizzle law, Q2) and produces 16 output bytes = 4 TMEM columns of one lane;
output byte e (e = 0..15; byte e%4 of column c0 + e//4, little-endian) is:

| form | source field for output byte e | placement in the output byte | ignored source bits ("padding") | all-ones source gives |
|---|---|---|---|---|
| U4x16P64 (b4x16_p64) | nibble e = bits [4e, 4e+4) of the chunk's low 64 bits (byte e//2; low nibble for even e) | bits [2:6) (value << 2); bits 0,1,6,7 = 0 | chunk bytes 8..15 (high 64 bits) | 0x3C per byte |
| U6x16P32 (b6x16_p32) | 6-bit field e = bits [6e, 6e+6) of the chunk's low 96 bits | bits [0:6); bits 6,7 = 0 | chunk bytes 12..15 (high 32 bits) | 0x3F per byte |

Evidence: `res_cp1.json` items 6-15 (128x256b_u4/u6 x images U,R1,R2,PAD,ONES x 4 geometries {lbo128/sbo256, lbo2048/sbo128,
SW128 sbo1024, dst col 8}): 'dec.mismatch' = 0 of 1024 words in all 40 cells, 'written_outside_cols' = 0. The alternative placement
(u4 at bits [0:4), u6 at bits [2:8)) is not needed (no mismatches to explain). PAD (data 0, padding 0xFF) -> all output bytes 0
(`maps_cp1.npz` items 9/14: 0x0 words), i.e. the padding bits never reach TMEM; ONES -> 0x3c3c3c3c / 0x3f3f3f3f (items 10/15).
The 4-bit placement at bits [2:6) is the fp4-in-8-bit-container position, the 6-bit placement at [0:6) the fp6 one.
All other shapes: `res_dec2.json` — 4x256b, 128x128b, 64x128b_0213, 64x128b_0123, 32x128b_x4 each with u4 and u6, images U/R1/PAD/ONES,
2 geometries: 'mismatch' = 0 in all 80 (shape,fmt,image,geo) cells and 'written' == 'cells' (footprint = the plain shape's footprint;
a 16-B source chunk always becomes 16 B of TMEM, so the decompressing copy reads the same smem bytes as the plain copy and writes the
same TMEM cells — it does NOT write a footprint twice as wide).
Timing is that of the plain shape (`res_dec2.json` 'time' rows; `res_cp_t2.json` 128x256b_u4 = 64.000 cy/copy, single 112), see Q4.
**Q1b position-coded confirmation (session 2)** — `cp2.py` -> `raw_cp2.json`, `maps_cp2.npz`, `imgs_cp2.npz`; `an_cp2.py` ->
`res_cp2.json` items 0-11. Images: P4 = nibble q of every even 16-B chunk is q, of every odd chunk 15-q, padding bytes 0xA5;
P6 = 6-bit field q = q | (chunk%4)<<4, padding bytes 0x5A. All 6 shapes x {u4,u6} (128x256b also with SW128): mismatch 0,
written == cells (e.g. 1024/1024, 512/512, 32/32). Readable map (lane 0 = chunk @1024, lane 1 = chunk @1040):

| form | source chunk (hex, byte 0 first) | TMEM bytes 0..15 of the lane (cols c0..c0+3, little-endian) |
|---|---|---|
| u4, lane 0 | `1032547698badcfe a5a5a5a5a5a5a5a5` | 0,4,8,12,...,60 (= nibble e << 2, e = 0..15) |
| u4, lane 1 | `efcdab8967452301 a5a5a5a5a5a5a5a5` | 60,56,...,4,0 (= (15-e) << 2) |
| u6, lane 0 | `40200c44611c48a22c4ce33c 5a5a5a5a` | 0,1,2,...,15 (= field e) |
| u6, lane 1 | `50244d54655d58a66d5ce77d 5a5a5a5a` | 16,17,...,31 (= field e = e|16) |

So: nibble e (LSB-first: byte e//2, low nibble first) -> TMEM byte e at bits [2:6); 6-bit field e (LSB-first bit stream) -> TMEM
byte e at bits [0:6); the padding bytes (0xA5 / 0x5A, non-zero) never appear. Q1 verdict: CONFIRMED.

**Q1c. The MMA consumes the decompressed bytes as intended (session 2)** — `gen_x7.py` (artifact tc5x_utccp_9, kernels o7_u4 /
o7_u6 / o7_plain: copy into the TS-A slot, commit + mbarrier wait, UTCQMMA TS kind::f8f6f4 !UPT), run `ord7.py` -> `raw_ord7.json`,
`res_ord7.json`. A (128 x 32) element k of lane l has code (k+l) mod 16 (e2m1, packed P64 source, U4x16P64 copy) or (k+l) mod 64
(e2m3, packed P32 source, U6x16P32 copy); B = 32x32 identity in the smem chunk16 packed format; idesc M=128 N=32 afmt=bfmt=e2m1 (5)
/ e2m3 (3); so D[l][n] must equal decode(code of element n). Result: mismatch 0 / 4096 cells in all 4 cells x 2 reps (u4, u6, and the
plain-copy controls that load the Q1-law container bytes directly) — e.g. lane 0 D = 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, ..., -6
(e2m1 codes 0..15), lane 5 starts at code 5 (3.0); TMEM A lane 0 words 0x0c080400 0x1c181410 ... (= code << 2) for u4,
0x03020100 0x07060504 ... for u6. So the decompressed layout is exactly the 8-bit-container TS-A format of kind::f8f6f4 (fp4 at
bits [2:6), fp6 at bits [0:6)) and TMEM byte e of a lane's 32-byte A row is K element e. (This also confirms, for TS, the smem
chunk16 packing of fp4/fp6 B operands recorded in the README.)

## Q2. Lane/column map of every shape with a unique-valued source — CONFIRMED (one law, 6 shapes x 13 geometries)

Method: image U (word i = 0xA0000000|i, so every TMEM word names its source byte offset), one geometry per item (`cp1b.py`;
cp1 lost all 6 multi-geometry items to one trapping geometry, see traps), full-map check against the model in `an_cp1.py`
(`model()`, `lanes_of()`), analysis `an_cp1b.py` -> `res_cp1b.json`; base_offset `cp1c.py` -> `res_cp1c.json`, `an_baseoff.py` ->
`res_baseoff.json`; dst-address fields `an_lane.py` -> `res_lane.json`.

**Source address of row r (0..R-1), 16-B chunk j, word w** (start = descriptor address):
- no swizzle (layout 0): `start + (r%8)*16 + (r//8)*SBO + j*LBO + 4w` — the canonical 8-row x 16-B core matrix; 256-bit shapes take
  chunk j=1 at +LBO, 128-bit shapes only chunk 0. Holds for (LBO,SBO) = (128,256), (2048,128), (272,528)@start+16, (0,0), (16,16),
  (128,0): in `res_cp1b.json` items 0-3,12,13 (128x256b), 14-17,26,27 (4x256b), 28-31,40,41 (128x128b), 42-45,54,55 / 56-59,68,69
  (64x128b both), 70-73,82,83 (32x128b_x4): match == cells_model, mismatch 0, extra_written 0. LBO = 0 / SBO = 0 legally alias
  (no trap; the same smem bytes are copied to several rows).
- swizzle 128B/64B/32B (layout 2/4/6, T = 128/64/32 B): `a = start + (r%8)*T + (r//8)*SBO + 4c` (c = output column 0..W-1),
  physical = `a XOR (((a>>7) - base_offset) & m) << 4` with m = 7/3/1; LBO is ignored (lbo 16 and 4096 give the same map: items 4/10).
  Swizzle matches in all shapes (`res_baseoff.json`: mismatch_minus = 0 in all 36 swizzled cells); base_offset b: phase =
  ((addr>>7) - b) — 'minus' fits 0 mismatches, 'plus'/'none' get every cell wrong for b=2 (items 9,23,37,51,65,79), and `res_cp1c.json`
  rows (b = 1,3,7 for SW128, b=1 for SW64/SW32): mismatch_addr_minus_b = 0 in all 10 rows. (Addresses are arena offsets; the arena is
  declared __align__(1024).)
- layout 1 (128B with 32-B atom, 'SWIZZLE_128B_BASE32B'): **traps** CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on every shape
  (`res_cp1b.json` items 7,21,35,49,63,77; also `res_cp_t2.json` swz=1 rows, and cp1 items 0-5 died of it).

**Destination (TMEM) map** (dst = taddr lane<<16 | col; row r of the source, W = 8 cols for 256-bit, 4 for 128-bit shapes):

| shape (PTX) | SASS | source rows | TMEM lanes written by row r | cols | cells | PTX qualifier meaning — consistent? |
|---|---|---|---|---|---|---|
| .128x256b | UTCCP.T.S | 128 | r | col0..col0+7 | 1024 | 128 rows x 256 bit — yes |
| .4x256b | .4dp256bit | 4 | 32r + (taddr.lane mod 32) | col0..+7 | 32 | 4 rows x 256 bit; one row per 32-lane sub-partition (not lanes 0..3) |
| .128x128b | .128dp128bit | 128 | r | col0..+3 | 512 | yes |
| .64x128b.warpx2::02_13 | .2x64dp128bit_lw02_lw13 | 64 | r and r+64 (rows 0-31 -> warps 0,2; rows 32-63 -> warps 1,3) | col0..+3 | 512 | yes ("02_13") |
| .64x128b.warpx2::01_23 | .2x64dp128bit_lw01_lw23 | 64 | r<32: r, r+32 (warps 0,1); r>=32: r+32, r+64 (warps 2,3) | col0..+3 | 512 | yes ("01_23") |
| .32x128b.warpx4 | .4x32dp128bit | 32 | r, r+32, r+64, r+96 | col0..+3 | 512 | yes (x4 multicast) |

Word w of chunk j lands in column col0 + 4j + w (little-endian word order preserved; no transposition).
Evidence: the table is `an_cp1.py lanes_of()` + `model()`, and every no-swizzle and swizzle cell above matches it with
extra_written = 0 (`res_cp1b.json`), i.e. no cell outside this footprint is touched.

**taddr fields** (`res_lane.json`, from `raw_cp1b.json` items 84-93 and `raw_cp1.json` items 16-21):
- lane field a multiple of 32 (32 or 64) is **ignored** for every shape tried (128x256b lane 32, 128x128b lanes 32/64,
  64x128b_0213 lane 32, 32x128b_x4 lane 32, 4x256b lane 32): eq_as_lane0 = true (written map identical to taddr lane 0).
- lane field not a multiple of 32: traps **CUDA_ERROR_MISALIGNED_ADDRESS (716)** for 128x256b (lane 1), 128x128b (1),
  32x128b_x4 (1, 33), 64x128b_0123 (1); accepted only by 4x256b, which writes lanes (lane mod 32) + {0,32,64,96}
  (lane 1 and lane 33 give the same map: eq_lane_plus_dl_mod32 = true).
- column field: col 3 traps 716 (128x256b, cp1 item 16); col 4 and col 8 accepted (cp1 item 17, cp1b dst=8 items 11,25,39,53,67,81).
- **Q2b (session 2, `res_cp2.json` items 12-46, one cell per item)**: column field must be a multiple of 4 (16 B) on every shape:
  col 1 and col 2 trap **716** on all six shapes (items 12,13,16,17,20,21,24,25,28,29,32,33); col 4 and col 12 are accepted on all
  six and the map is the col-0 map shifted by the column (eq_ref_shift = true, items 14,15,18,19,22,23,26,27,30,31,34,35).
  4x256b lane field 2 / 16 / 31 -> lanes {2,34,66,98} / {16,48,80,112} / {31,63,95,127} (items 36-38); lane 96 -> lanes {0,32,64,96}
  (item 39). Lane field 96 is ignored by 128x256b, 128x128b, 64x128b_0213 (items 40-42: written map == lane-0 map).
  Column overflow: 256-bit shapes at col 508 (cols 508..515 past the 512 allocated) trap **CUDA_ERROR_ILLEGAL_ADDRESS (700)**
  (128x256b item 44, 4x256b item 46); 128x256b at col 504 and 128x128b at col 508 (ending exactly at col 511) run (items 43, 45).
  Summary of the taddr law: col % 4 != 0 -> 716; lane % 32 != 0 -> 716 except 4x256b (uses lane % 32); lane bits >= 32 ignored
  (the copy always covers all four sub-partitions); col + width > 512 -> 700.

## Q3. UTCSHIFT.DOWN (tcgen05.shift.cta_group::1.down) — semantics CONFIRMED, timing measured

Build note: KernelScope inline_sass refuses UTCSHIFT ("sass_rw does not know 'UTCSHIFT.DOWN'", REFUSED_BIND, `build1d.log`), so
sh_sem/sh_semc were built with a placeholder `UTCCP.T.S tmem[URa], gdesc[URb]` and binary-patched (`shpatch.py`: opcode bit 0 -> 0,
bit 80 -> 1, desc-UR field [32:40) -> 0; every edited row + its re-disassembly `UTCSHIFT.DOWN tmem[UR10]` with unchanged control
is in `shpatch.json`; the run used `sh_patched.cubin`). Method (`sh1.py`): TMEM lanes 0..127 x cols 0..511 pre-filled with
0xC0000000 | lane<<16 | col, n shifts (one per loop iteration) issued by one thread of warp 0, commit + mbarrier wait, dump all
128 x 512 words, decode (source lane, source col) per cell. sh1.py's own decode crashed (numpy uint32 vs -1); session 2 re-analysed
the saved raw data: `an_sh1.py` -> `res_sh1.json`, `maps_sh1.npz`.

**Semantics** (`res_sh1.json` items 0-12 sh_sem, 15-27 sh_semc):
- One shift moves data by exactly one lane toward lower lane index **within each 32-lane sub-partition**: for every quadrant
  q = 0..3 and l = 0..30, TMEM[32q+l][c] <- old TMEM[32q+l+1][c]; lane 32q+31 (lanes 31, 63, 95, 127) keeps its value
  (it is duplicated into lane 32q+30). Data never crosses a sub-partition boundary (lane 31 does not receive lane 32).
  Item 0: n_changed = 992 = 124 lanes x 8 cols, lane_disp(src-dst) = {+1: 992}, col_disp = {0: 992}, changed lanes 0..126 (124 of
  them), 'c0_src_lanes30_34' = [[31,0],[31,0],[33,0],[34,0],[35,0]] (lane 30<-31, lane 31 unchanged, lane 32<-33),
  lane 127 unchanged. No non-pattern values (nothing from outside TMEM is shifted in).
- n shifts compose: n=2 -> disp {1: 32, 2: 960}; n=3 -> {1:32, 2:32, 3:928} (item 2 lane map 3,4,...,31,31,31,31,35,...);
  n=127 and n=128 -> every lane of a quadrant holds that quadrant's lane 31 (items 11/12: c0_src_lane_all = 31 x32, 63 x32, ...).
- Columns affected: exactly 8 consecutive columns (32 bytes per lane) starting at taddr.col: col 0 -> 0..7, col 4 -> 4..11, col 8 ->
  8..15, col 256 -> 256..263, col 504 -> 504..511 (items 0,6,3,4,5: changed_cols); all other 504 columns untouched.
- taddr lane field: 32 and 64 are ignored (items 8,9 give the item-0 map: all four sub-partitions shift); lane 1 traps
  CUDA_ERROR_MISALIGNED_ADDRESS (716) (items 10, 25). Column 1 traps 716 (items 7, 22); column 4 is accepted.
- Shift -> 4x256b copy ordering (sh_semc: shift(s) then `UTCCP.T.S.4dp256bit` to cols 504..511, no wait): item 20 (shift at col 504
  then copy to col 504): lanes 0/32/64/96 hold the copied words (0xa000000x), lane 1 <- lane 2 — the copy result wins, i.e. the
  copy was applied after the shift (PTX lists shift -> cp.4x256b as an implicitly pipelined pair [D: from memory]; consistent).
- PTX text describes the op as shifting 32-byte elements "down" one row across all rows except the last [D: PTX ISA wording,
  quoted from memory]; on silicon "down" = toward lower lane index and the "last row" is the last lane of **each** 32-lane
  sub-partition, not only lane 127.

**Timing** (148 CTAs, 1 issuing thread; ladder 8/16/32/64 shifts as 1/2/4/8 iterations of 8 back-to-back shifts, 3 reps;
`res_sh1.json` items 13/14 (sh_sem, col 0 / col 256) and 28/29 (sh_semc)):

| cell | rung_done_med (8,16,32,64 shifts) | rung_issue_med | slope cy/shift | icpt | resid | per-CTA slope range | single shift t0->done |
|---|---|---|---|---|---|---|---|
| sh_sem col 0 | 152, 248, 440, 824 | 45, 141, 333, 717 | 12.000 | 56 | 0 | 12-12 | 77 |
| sh_sem col 256 | 152, 248, 440, 824 | 45, 141, 333, 717 | 12.000 | 56 | 0 | 12-12 | 77 |
| sh_semc col 0 (+1 cp.4x256b) | 154, 250, 442, 826 | 46, 142, 334, 718 | 12.000 | 58 | 0 | 12-12 | 78 |

Throughput 12 cy/shift/SM (124 lanes x 32 B = 3968 B moved per shift ~ 330 B/cy). The issue slope equals the completion slope
(12.000): the issuing thread is back-pressured, issue does not run ahead; done - issue = 107 cy at every rung.
Single-shift latency: t0 -> mbarrier observed = 77 cy (single_issue 31 includes the loop overhead; done - issue = 46 cy).
With one shift per loop iteration the loop runs at 28 cy/iteration (n = 1/2/3: issue 31/59/87; n=127: 3559), i.e. a 1-shift loop is
loop-bound, not shift-bound.

### Q3b. UTCSHIFT ordering against MMA and UTCCP (session 2)

**(i) compiled-PTX case** (`gen_shord.py` -> `shord.cu`, plain CUDA/PTX build tc5x_utccp_5 via `ksplain.py`, cubin sha 7dad499f...;
run `shord1.py` -> `raw_shord1.json`, `res_shord1.json`; SASS around the ops in `dis_shord.json`). One thread issues two tcgen05 ops
from one asm statement; ptxas wraps each in an ELECT loop, so ~50 cy of ELECT/PLOP3/R2UR code separates them (e.g. so_sa_m rows
266 `UTCSHIFT.DOWN tmem[UR6+0x100]` {S12} ... row 276 `UTCHMMA`), no wait instruction in between. Lane-coded TMEM: D = 1000+lane,
TS-A = bf16 (lane+1), B = 1.0 (MMA term 16*(lane+1)), copy source = unique words. N = 8 and 256, 2 reps.
All 8 kernels x 4 cells: 128/128 lanes match the in-order outcome (`lanes_ordered` = 128; the 4 lanes 31/63/95/127 are the only
ones where in-order and out-of-order coincide): shift(A) -> MMA reads the shifted A; MMA -> shift(A) (WAR) MMA used the unshifted A;
MMA -> shift(D) shifts the MMA result; shift(D) -> MMA(accumulate) accumulates onto the shifted D; cp(128x256b) -> shift moves the
copied rows; shift -> cp leaves the copy unshifted; controls m (MMA only) and s (shift only: lane0 = 1001.0, lane30 = lane31 =
1031.0, lane32 = 1033.0) correct. Verdict: with ptxas' natural ~50-cy spacing every shift pair is ordered (CONFIRMED for this
spacing). The back-to-back SASS version (shift as binary-patched placeholder directly followed by the MMA/copy) is (ii) below.

**(ii) back-to-back SASS** (`gen_x4.py` -> `x4.cu`, artifact tc5x_utccp_6 patch 2 sha 35bedc8b...; placeholders
`UTCCP.T.S.4dp256bit` binary-patched to `UTCSHIFT.DOWN` by `shpatch2.py` -> `o4_patched.cubin`, `shpatch2.json` lists every edited
row with its neighbours, e.g. o4_m_sd row 307 `UTCSHIFT.DOWN tmem[UR56]` {S1} directly after `UTCHMMA ... tmem[UR56] ... !UPT`;
run `ord4.py` -> `raw_ord4.json`, `res_ord4.json`; same lane-coded TMEM, UTCHMMA TS bf16 M=128, N = 8/64/256, 2 reps, identical):

| ops (issue order, adjacent SASS rows) | N=8 | N=64 | N=256 | verdict |
|---|---|---|---|---|
| shift(A), MMA (MMA reads shifted A) | 128/128 lanes in order | 128 | 128 | ordered |
| MMA, shift(A) (WAR on A) | 128 | 128 | 128 | ordered (A slot ends shifted: lane 0 = bf16 2.0) |
| shift(D), MMA accumulate | 128 | 128 | 128 | ordered |
| shift(D), MMA overwrite (!UPT) | 128 | 128 | 128 | ordered |
| UTCCP 128x256b -> D, shift(D) | 128 | 128 | 128 | ordered (lane 0 holds copy row 1: 0xa0002004) |
| shift(D), UTCCP -> D | 128 | 128 | 128 | ordered (lane 0 = copy row 0: 0xa0002000) |
| **MMA (!UPT) writes D, shift(D)** | **0 lanes in order: all 124 non-31 lanes hold the unshifted MMA result (shift ran on the old D, MMA wrote afterwards)** | **mixed per column pair: cols 0,1,4,5 = shifted MMA result, cols 2,3,6,7 = shifted OLD D (1001.0 in lane 0) — the MMA's write to those columns is lost** | 128 in order | **NOT ordered** for N <= 64 |
| MMA only (control) | 128 | 128 | 128 | — |

(N=64 per-column counts from an inline check of `raw_ord4.json`: shifted-MMA cells per col = [128,128,4,4,128,128,4,4].)
So UTCSHIFT is ordered after a preceding UTCCP and before a following MMA/UTCCP, and an MMA reading or writing after a shift
sees it; but a shift issued right behind a short MMA on the MMA's own accumulator columns is NOT ordered after the MMA's D write
(same D-side hazard as UTCCP after a short MMA, Q5b 'W' rows). With ~50 cy of compiled-PTX spacing (Q3b(i)) the N=8 case was
ordered. [PTX lists mma -> shift as a pipelined pair, D: from memory, not re-read.]

### Q3d. UTCSHIFT taddr probes (session 2, `sh2.py` on `sh_patched.cubin` -> `raw_sh2.json`, `res_sh2.json`, one cell per item)
col 2 -> CUDA_ERROR_MISALIGNED_ADDRESS (716); col 12 and col 500 accepted (cols 12..19 / 500..507 shifted, lane_disp {+1: 992}) — so
16-B column alignment suffices (PTX's "32-byte aligned" is not required on silicon [D: PTX wording from memory]); col 508 (8 columns
past 511) -> CUDA_ERROR_ILLEGAL_ADDRESS (700); lane 96 ignored (same map as lane 0); lane 16 -> 716.

## Q4. UTCCP latency / throughput vs LBO, SBO, swizzle, start alignment — no bank-conflict-like effect (CONFIRMED flat)

Method (`cp_t.py`, run 2 = `raw_cp_t2.json` -> `res_cp_t2.json`; run 1 `raw_cp_t_run1_alltrapped.json`/`res_cp_t.json` lost every
item because each item held all 13 geometries: 715 from the swz=1 cfg, 700 from a (4096, 8192) cfg that read past the 96 KiB smem, see Traps): artifact tc5_cp, 148 CTAs (1/SM), one issuing thread, ladder
8/16/32/64 back-to-back copies (1/2/4/8 iterations of 8), 3 reps; slope = lsq over the CTA-median of the rep-median 'done' time
(t0 -> commit observed), 'issue' = t0 -> last copy issued. 13 geometries x 6 shapes (72/78 items ok; the 6 losses are the swz=1 trap).

Geometries: (LBO,SBO) = (128,256), (2048,128), (0,0) [all rows alias one 128-B core matrix], (16,16) [overlapping core matrices],
(4096,4096) [all 16-B chunks of a row/column in the same bank group], (272,528)@start+16, (144,16)@start+16 [odd 16-B multiples],
SW128 sbo 1024 / 0 / 128, SW64 sbo 512, SW32 sbo 256, layout 1 (traps).

| shape | cy/copy (all 12 legal geometries) | per-CTA slope range | icpt | resid | rung_done_med (8/16/32/64 copies) | rung_issue_med | single copy t0->done | B/cy/SM |
|---|---|---|---|---|---|---|---|---|
| 128x256b | 64.000 | 64-64 | 48 | 0 | 560, 1072, 2096, 4144 | 173, 685, 1709, 3757 | 112 | 64 |
| 128x256b_u4 (decompress) | 64.000 | 64-64 | 48 | 0 | 560, 1072, 2096, 4144 | 173, 685, 1709, 3757 | 112 | 64 (smem side) |
| 128x128b | 32.000 | 32-32 | 48 | 0 | 304, 560, 1072, 2096 | 109, 365, 877, 1901 | 77 | 64 |
| 64x128b_0213 | 16.000 | 16-16 | 48 | 0 | 176, 304, 560, 1072 | 77, 205, 461, 973 | 77 | 64 (smem) / 128 (TMEM, x2 multicast) |
| 32x128b_x4 | 8.000 | 8-8 | 44 | 0 | 108, 172, 300, 556 | 61, 125, 253, 509 | 77 | 64 (smem) / 256 (TMEM) |
| 4x256b | 6.625 | 6.625-6.625 | 47 | 0 | 100, 153, 259, 471 | 54, 107, 213, 425 | 77 | 19.3 |

Every one of the 12 legal geometries gives bit-identical rung data for a given shape (`res_cp_t2.json`: same rung_done_med, same
single_done_med 112/77, min = max over 148 CTAs, resid 0). The per-copy cost is set by the number of source bytes (64 B/cy for every
shape except 4x256b, which has a 6.625-cy floor), never by how those bytes are spread over smem banks: the cases that would conflict
if the copy engine read several 16-B chunks of one row / one column per cycle (LBO or SBO multiple of 128 B, e.g. 4096/4096, vs
odd multiples 272/528, 144/16) and the full-alias cases (LBO=SBO=0) are equal to the cycle. Verdict on "bank-conflict-like slowdown":
REFUTED for all tested descriptor geometries (single-issuer, no competing smem traffic; contention with other smem/TMA traffic was
NOT-EVALUATED).
Issue vs completion: the issue slope equals the completion slope for every shape (issue_cy = cy/copy), and done - issue is a
per-shape constant at every rung (387 / 195 / 99 / 47 / 46 cy for 128x256b / 128x128b / 64x128b / 32x128b_x4 / 4x256b, i.e.
~6 copies' worth): the issuing thread is back-pressured once roughly six copies are outstanding [inference from the constant gap].
Decompression costs nothing extra (128x256b_u4 == 128x256b; `res_dec2.json` u4/u6 on the other shapes == plain).
Single-copy latency (t0 -> commit observed) is 112 cy for 128x256b and 77 cy for every other shape, also independent of geometry.

### Q4/Q3 addendum: single-op latency split (session 2, from `raw_cp_t2.json` res words 56/57 and `res_sh1.json`)
Single copy, 148 CTAs, all identical (min = max): issue (t0 -> op issued, includes ~28 cy loop overhead) = 31 cy for every shape;
done - issue = **81 cy for 128x256b / 128x256b_u4, 46 cy for 128x128b, 4x256b, 32x128b_x4, 64x128b_0213**; UTCSHIFT single:
issue 31, done - issue = 46 cy (`res_sh1.json` item 0). The common 46 cy is most likely the commit -> mbarrier-observe floor (the
record's empty-commit arrival is 57 cy from t0), so only the 128x256b copy has a visible own latency (+35 cy) [inference]; the
small-shape copy and the shift latencies are NOT separately resolved by this method (would need an LDTM-poll of the destination).
(computed by an inline script over `raw_cp_t2.json`; numbers: 128x256b issue 31 done 112, others issue 31 done 77.)

### Q4b. Multi-issuer UTCCP rate (session 2, plain-PTX build tc5x_utccp_8 `gen_mi.py`, run `mi1.py` -> `raw_mi1.json`, `res_mi1.json`)
1/2/4 warps each issue 16/32/64 copies (8 per asm block) to their own TMEM columns, own mbarrier; 148 CTAs, 3 reps;
slope over total copies of the max-warp time (per-rung medians in `res_mi1.json` rung_time_med):

| shape | 1 warp cy/copy | 2 warps | 4 warps | cap |
|---|---|---|---|---|
| 128x256b | 63.99 | 63.90 | 64.01 | 64 B/cy/SM shared by all issuers |
| 128x128b | 49.60 (issue-bound) | 32.06 | 32.01 | 64 B/cy/SM |
| 32x128b_x4 | 49.58 | 24.85 | 12.39 | issue-bound (scales with warps; SASS single-issuer floor is 8.0) |
| 4x256b | 49.67 | 24.85 | 12.41 | issue-bound (SASS floor 6.625) |

The smem->TMEM copy engine is a per-SM 64 B/cy (source bytes) resource: two or four issuing warps do not raise it.
Compiled PTX costs ~49.6 cy per `tcgen05.cp` per warp: ptxas wraps every copy in an ELECT/PLOP3/BRA.U.ANY sequence with ~46 cy
of stall counts (`dis_mi.json`: R2UR {S2}, PLOP3 {S13}, ELECT {S1}, UTCCP {S12}, PLOP3 {S2}, PLOP3 {S11}, BRA {S5} per copy),
so a single PTX issuer cannot reach the hardware rate of any shape smaller than 128x256b.

## Q5. UTCCP -> MMA ordering, same thread, no wait

### Q5a. Session-1 run `ord1.py` (artifact tc5x_utccp_1, kernels ord_h_v*/ord_q_v*), re-classified in session 2

Setup (gen_x.py ord_kernel): one thread of warp 0 issues the op sequence back to back inside one SASS region, then UTCBAR +
mbarrier wait; TMEM pre-filled D cols 0..255 = 100.0f, cols 256..511 = old operand (h: bf16 2.0 pairs; q: ue8m0 0x7F = 1.0);
smem: copy source C = 5.0f, new TS-A = bf16 1.0, new SFA = 0x80 (2.0), B = 1.0. ord_h = UTCHMMA **TS** (A at col 256) M=128 bf16
K=16 with `UTCCP.T.S` (128x256b) copies; ord_q = UTCQMMA SS mxf8 M=128 K=32 with SF in TMEM and `UTCCP.T.S.4x32dp128bit` copies.
4 reps per N. Raw `raw_ord1.json`; session-1 summary `res_ord1.json`; per-cell classes `an_ord1_cls.py` -> `res_ord1_cls.json`.

| variant (ops in issue order) | form / copy | N | result (all 4 reps identical) | verdict |
|---|---|---|---|---|
| v0 C1A, M0 (copy new operand, MMA reads it) | h TS / 128x256b into A | 8, 256 | D = 16 (new A) in 1024/1024 resp. 32768/32768 cells | RAW on TS-A **ordered** |
| v1 7x C2A, C1A, M0 | h TS / 128x256b | 8, 256 | D = 16 everywhere (`res_ord1.json` bad_D 0) | ordered behind a copy queue |
| v0 C1A, M0 | q / 32x128b_x4 into SFA | 128, 256 | D = 64 (new SF) everywhere | RAW on SFA **ordered** |
| v3 M0, C1A / v5 M0,7xM1,C1A (WAR on operand) | h, q | all | MMA used the old operand everywhere (32 / 256 = 8 MMAs x 32), slot ends new | WAR **ordered** |
| v9 C2A, M0, C1A, M1 | h, q | all | 64 / 192 = exact interleaved sums | ordered |
| **v2 C1D, M1 (copy initialises D, MMA accumulates)** | **h TS / 128x256b into D cols 0..7** | **8** | **lanes 0-7: 37 (ok); lanes 8-23: 132 (MMA read stale D=100, wrote after the copy); lanes 24-127: 5.0 (MMA result lost: copy landed after the MMA write)** | **RAW on D NOT ordered** |
| v2 C1D, M1 | h TS / 128x256b | 256 | lanes 0-7: 37; lanes 8-127 of cols 0..7: 5.0 (lost); cols 8..255: 132 | **NOT ordered** |
| **v4 M0, C1D (WAW on D)** | **h TS / 128x256b** | **8** | **lanes 0-15: 32 (MMA write landed after the copy); lanes 16-127: 5 (ok)** | **WAW on D NOT ordered** |
| v4 M0, C1D | h TS / 128x256b | 256 | 5 in all 1024 covered cells | ordered in this instance |
| v2 C1D, M1 / v4 M0, C1D | q / 32x128b_x4 into D cols 0..3 | 128, 256 | 37 / 5 in all 512 covered cells | ordered in this instance |
| v7 C1A, commit+wait, M0 (control) | h, q | all | correct | — |

(`res_ord1_cls.json` classes: h v2 N=8 {ok: 64 cells lanes 0-7, stale_read: 128 lanes 8-23, lost: 832 lanes 24-127};
h v2 N=256 {ok: 64 lanes 0-7, lost: 960 lanes 8-127}; h v4 N=8 {mma_after_copy: 128 lanes 0-15, ok: 896 lanes 16-127}.)
The lane bands are identical in all 4 reps: the race is deterministic. The pattern says the 128x256b copy writes its lanes in
ascending order over time (lanes 0-7 first) while the MMA's D read and D write happen concurrently with it.
Session-2 systematic follow-up (copy shape x MMA form x N, delay sweep, FENCE.VIEW.ASYNC.T): `ord2.py`, Q5b below.

### Q5b. Session-2 systematic run `ord2.py` (artifact tc5x_utccp_2, `gen_x2.py`, 39 kernels, 39/39 items ok)

Kernels o2_<form>_<copy shape>_<var>; forms: **hts** = UTCHMMA TS (A in TMEM col 256, bf16 M=128 K=16), **hss** = UTCHMMA SS
(A from smem = 1.0), **q** = UTCQMMA SS mxf8 M=128 K=32 with SFA/SFB in TMEM (cols 256/320). Same TMEM/smem values as Q5a
(old D 100, copy value 5, MMA term with old operand m = 32 (hts, q) / 16 (hss); new TS-A 1.0 -> 16, new SFA 2.0 -> 64).
Back-to-back issue verified in the patched cubin (`dis2.py` -> `dis2.json`: e.g. o2_hts_128x256b_D rows 403/404 =
`UTCCP.T.S tmem[UR56]` {S1} immediately followed by `UTCHMMA ... tmem[UR56] ... UPT` {S1}). 3 reps per (kernel, N): every
rep identical (`sum_ord2.txt` same=True everywhere). Per-cell classes: `an_ord2.py` -> `res_ord2.json`; table: `sum_ord2.py` ->
`sum_ord2.txt`. Raw `raw_ord2.json`.

| var | form | copy shapes | N | result | verdict |
|---|---|---|---|---|---|
| A: C1A, M0 (copy -> TS-A / SFA, then MMA) | hts | all 6 | 8, 64, 256 | all D cells = value from the new operand (e.g. 1024/1024, 8192/8192, 32768/32768) | **ordered** (18/18 cells) |
| A | q | 128x256b, 128x128b, 32x128b_x4 | 128, 256 | all D = 64 (new SFA) | **ordered** (6/6) |
| D: C1D, M1 (copy -> D, then accumulate) | hts | 128x256b | 8 / 64 / 256 | ok lanes 0-7; N=8: stale_read lanes 8-23, lost 24-127; N>=64: lost lanes 8-127 | **NOT ordered** |
| D | hts | 128x128b | 8 / 64,256 | ok lanes 0-15; N=8 stale_read 16-39, lost 40-127; N>=64 lost 16-127 | **NOT ordered** |
| D | hts | 32x128b_x4 | 8 / 64,256 | ok lanes 0-15 of each sub-partition; stale_read (N=8) or lost (N>=64) lanes 16-31, 48-63, 80-95, 112-127 | **NOT ordered** |
| D | hts | 64x128b_0213 / _0123 | 8 / 64,256 | ok 128 cells; violations in 384 cells (0213: lanes 16-63, 80-127; 0123: 16-31, 48-127) | **NOT ordered** |
| D | hts | 4x256b (lanes 0,32,64,96 only) | 8, 64, 256 | 32/32 ok | ordered in these cells |
| D | hss | 128x256b, 128x128b, 32x128b_x4 | 8, 64, 256 | all covered cells = 21.0 (= 5 + 16) | ordered in these cells (interlock or timing: see Q5c) |
| D | q | 128x256b, 128x128b, 32x128b_x4, 4x256b | 128, 256 | all covered cells = 37.0 (= 5 + 32) | ordered in these cells (see Q5c) |
| W: M0, C1D (MMA writes D, copy overwrites) | hts, hss | 128x256b | 8 | lanes 0-15: MMA value (MMA write landed after the copy) | **NOT ordered** at N=8 |
| W | hts, hss | 128x128b / 32x128b_x4 | 8 | lanes 0-23 (of each sub-partition for x4): MMA value | **NOT ordered** at N=8 |
| W | hts | 64x128b both, 4x256b | 8 | 192 cells (lanes 0-23 of the written quadrants) / 32 of 32 cells: MMA value | **NOT ordered** at N=8 |
| W | hts, hss | all | 64, 256 | copy value everywhere | ordered in these cells |
| W | q | 4 shapes | 128, 256 | copy value everywhere | ordered in these cells |
| Df: C1D, FENCE.VIEW.ASYNC.T, M1 | hts | 128x256b | 8/64/256 | ok lanes 0-23 only; stale/lost 24-127 (issue 19 instead of 8 cy) | tcgen05.wait::st does **not** order UTCCP |
| Wf: M0, FENCE.VIEW.ASYNC.T, C1D | hts | 128x256b | 8/64/256 | ordered (copy issued 7 cy later than in W) | consistent with a pure delay (Wd dly=1 is also ordered) |

**Delay sweep** (hts, 128x256b, runtime spin loop of `dly` iterations between the two ops; t_issue = t0 -> second op issued,
`sum_ord2.txt` Dd/Wd rows):

| dly | MMA issued at (cy after t0) | D-var N=8: lanes that saw the copy | D-var N=256 | W-var N=8 / 256 |
|---|---|---|---|---|
| none (D) | 8 | 0-7 | 0-7 | (W none: lanes 0-15 wrong at N=8) |
| 1 | 31 | 0-47 (stale 48-63, lost 64-127) | 0-47 | ordered / ordered (copy issued at 26) |
| 2 | 58 | 0-103 (stale 104-119, lost 120-127) | 0-103 | ordered |
| 4 | 112 | all 128 | all | ordered |
| 8 ... 128 | 220 ... 3460 | all | all | ordered |

From dly 1 -> 2 the MMA issue moves 27 cy later and 56 more lanes are visible: **~2.07 lanes/cy = 128 lanes per ~62 cy**, the same
rate as the 64 cy/copy throughput of 128x256b (Q4). So a 128x256b copy writes TMEM in ascending lane order at ~2 lanes/cy, and a
TS-form MMA issued behind it reads (and later writes) its accumulator without waiting for those writes. The 1-cy NOP sweep of
Q5f refines this to rows_seen = 2*t - 8 exactly for MMA issue times t = 8..56 cy (the loop variant sees ~6 lanes fewer than
that fit at t = 31/58 because its t_issue also counts the loop-exit branch).
The coarse LDTM poll (`gen_poll.py`/`poll1.py` -> `res_poll1.json`, plain-PTX build tc5x_utccp_3, poll period ~51 cy) agrees: in
the same poll instant lanes 32-55 already hold 128x128b / 64x128b data and lanes 56-63 do not (10 of 12 cells each for 128x128b and 64x128b_0213: 2 geometries x 2 probe cols x 3 reps; one more 128x128b cell splits warp 3 at lane 112);
for 128x256b, warp 1 (lanes 32-63) sees col 0 at <=127 cy while warps 2/3 see it only at the next poll (176/182 cy).
Its absolute latency resolution (+-51 cy, issue path 102 cy through ELECT) is too coarse for anything else.

### Q5c. Interlock or timing? Queued copies (`gen_x3.py`, artifact tc5x_utccp_4, `ord3.py` -> `raw_ord3.json`, `an_ord3.py` ->
`res_ord3.json`, `sum_ord3.txt`; 11 kernels, 11/11 ok, 3 reps identical)

| var | form | copy | N | result | done (cy) |
|---|---|---|---|---|---|
| DQ = 4x C1D, M1 | hts | 128x256b | 8 / 64 / 256 | ok lanes 0-15 (N=8) / 32 cells ok, 992 lost (N>=64) | 304 / 318 / 387 |
| DQ | hts | 32x128b_x4 | 8 / 64,256 | ordered / ok lanes 0-7 of each sub-partition, lost 8-31 | 95 / 123, 219 |
| DQ | **hss** | 128x256b, 32x128b_x4 | 8, 64, 256 | **ordered (all 1024 / 512 cells)** | 357/385/481 (128x256b) |
| DQ | **q** | 128x256b, 32x128b_x4 | 128, 256 | **ordered** | 417/481 (128x256b) |
| AQ = 4x C1A, M0 | hts, q | 128x256b | all | ordered (operand) | hts 341/369/465 |
| Dw = C1D, commit+mbarrier wait, M1 | hts, hss, q | 128x256b | all | ordered (control) | hts 175/203/299 |

With four 128x256b copies (>= 256 cy of copy work) queued in front, the SS-form MMAs still accumulate onto the fully copied D in
every lane, and their completion moves out by the copy time (hss DQ N=8 done 357 vs hss D 165; hts DQ N=8 done 304 = copy-bound
while its MMA already ran): the SS forms wait for the preceding copies, the TS form does not wait for copies into its accumulator.
Mechanism NOT-EVALUATED (candidates: SS operand fetch shares the in-order smem-read path with UTCCP; or a hazard check that covers
D only for SS) — the data establish the behaviour, not the reason.

### Q5d. Generality of the TS accumulator race (session 2, `gen_x5.py`, artifact tc5x_utccp_7, `ord5.py` -> `raw_ord5.json`,
`res_ord5.json`; back-to-back SASS checked in `dis5.json`; 9 kernels x N 8/64/256 x 3 reps, all reps identical)

| form | copy | A (operand RAW) | D (copy -> D, accumulate) | W (MMA then copy) |
|---|---|---|---|---|
| UTCQMMA TS e4m3 (kind::f8f6f4) | 128x256b | ordered, all N | ok lanes 0-7; N=8: stale_read 8-23, lost 24-127; N>=64: lost 8-127 | N=8: lanes 0-15 MMA-after-copy; N>=64 ordered |
| UTCQMMA TS e4m3 | 32x128b_x4 | ordered | ok lanes 0-15 of each sub-partition, 16-31 stale (N=8) / lost (N>=64) | N=8: lanes 0-23 per sub-partition wrong; N>=64 ordered |
| UTCIMMA TS s8 (kind::i8) | 128x256b | ordered | ok lanes 0-15 (the scheduler put S7 on the UTCCP row), N=8: stale 16-31, lost 32-127; N>=64 lost 16-127 | N=8: lanes 0-15 wrong; N>=64 ordered |

So the accumulator race is a property of the TS (A-from-TMEM) MMA forms across kinds f16/f8f6f4/i8, with identical lane bands
(UTCQMMA-TS 128x256b reproduces UTCHMMA-TS exactly; UTCIMMA-TS with a 7-cy later MMA issue sees ~14 more lanes = 2 lanes/cy).

### Q5e. M=64 and small-N block-scaled (session 2, `ord6.py` on the tc5x_utccp_2 kernels with new idesc values, no rebuild ->
`raw_ord6.json`, `res_ord6.json`; 2 reps identical; M=64 D occupies lanes 0-15 of each 32-lane sub-partition)

| form | M | N | A | D (copy -> D, accumulate) | W (MMA then copy) |
|---|---|---|---|---|---|
| UTCHMMA TS | 64 | 8 / 64 / 256 | ordered | ok lanes 0-7; N=8: stale 8-15, lost 32-47/64-79/96-111; N>=64: lost 8-15 + the other three quadrants' MMA lanes | N=8: lanes 0-15 MMA-after-copy; N>=64 ordered |
| UTCHMMA SS | 64 | 8 / 64 / 256 | — | ordered (512/512 MMA cells; copy-only lanes 16-31 etc. = 5.0) | N=8: lanes 0-15 wrong; N>=64 ordered |
| UTCQMMA SS mxf8 | 128 | 16 / 32 / 64 | — | ordered (1024/1024) | N=16: lanes 0-7 MMA-after-copy; N>=32 ordered |

Block-scaled UTCQMMA at M=128 with N = 16/32/64 runs without a trap (`res_ord6.json` q rows). The W hazard (copy issued right after a
short MMA lands before the MMA's D write) therefore applies to SS forms too (hss N=8, q N=16); the D-RAW hazard stays TS-only.

### Q5f. The copy's TMEM write order and rate, read through the race (session 2, `gen_x8.py`, artifact tc5x_utccp_10, 32 kernels
`C1D; k x NOP; UTCHMMA TS accumulate`, k = 0..96; each NOP is one cycle: t_issue = 8 + k in every warm cell; SASS in `dis8.json`;
run `ord8.py` -> `raw_ord8.json`, `res_ord8.json`). D rows that already hold the copy when the MMA reads its accumulator (N=8,
warm rep 1; rows = source rows of the copy, lanes in parentheses for multicast shapes):

| MMA issued at t (cy after t0) | 8 | 16 | 24 | 32 | 40 | 56 | 72 |
|---|---|---|---|---|---|---|---|
| 128x256b: rows seen (stale-read band) | 0-7 (8-23) | 0-23 (24-31) | 0-39 (40-47) | 0-55 (56-63) | 0-71 (72-79) | 0-103 (104-111) | all |
| 128x128b | 0-15 (16-39) | 0-39 (40-63) | 0-71 (72-95) | 0-103 (104-127) | all | all | all |
| 64x128b_0213 (rows r -> lanes r, r+64) | 0-15 | 0-39 | all | all | all | all | all |
| 32x128b_x4 (rows r -> lanes r+32q) | 0-15 | all | all | all | all | all | all |

So UTCCP writes its source rows to TMEM strictly in ascending row order (multicast copies write all destination lanes of a row
together) at **2 rows/cy for 32-B rows (128x256b) and ~3-4 rows/cy for 16-B rows** (128x128b: 16->40->72->104 rows per 8 cy;
i.e. the 64 B/cy of Q4), and a TS MMA reads its accumulator rows at a fixed offset after its own issue without waiting for them.
The MMA's read-to-write window is visible as the 'stale_read' band (8 rows = 4 cy of 128x256b progress; 24 rows = 6 cy of
128x128b). Minimum copy -> TS-MMA spacing that was race-free: t_issue 72 (128x256b), 40 (128x128b), 24 (64x128b), 16 (32x128b_x4)
= copy duration (64/32/16/8 cy) + 8 cy. (The first cfg of an item ran with a cold instruction cache: rep 0 with k >= 32 has t_issue
79/95/151/223 instead of 40/56/72/104 and saw all rows — a timing artifact, not a different behaviour.)

### Q5g. WAW window: MMA (N=8), k NOPs, UTCCP into the same D (session 2, `gen_x11.py`, artifact tc5x_utccp_11, 28 kernels,
`ord11.py` -> `raw_ord11.json`, `res_ord11.json`; 3 reps; rows whose final value is the MMA's (= the MMA's D write landed after the
copy's), warm reps 1-2 identical; t = t0 -> copy issued)

| form / copy | k=0 (t=7) | k=4 (t=7) | k=8 (t=11) | k=16 (t=19) | k=24 (t=27) | k=32 (t=35) | k=48 (t=51) |
|---|---|---|---|---|---|---|---|
| UTCHMMA TS / 128x256b | rows 0-15 | 0-15 | 0-7 | none | none | none | none |
| UTCHMMA TS / 32x128b_x4 | rows 0-23 (x4 lanes) | 0-23 | 0-15 | none | none | none | none |
| UTCHMMA SS / 128x256b | rows 0-15 | 0-15 | 0-15 | 0-15 | 0-15 | 0-15 | none |
| UTCHMMA SS / 32x128b_x4 | rows 0-23 | 0-23 | 0-23 | 0-23 | 0-23 | 0-23 | none |

(k = 4 NOPs do not move the copy's issue (t stays 7): the UTCCP behind an MMA is held >= 4 cy anyway.) A copy issued right behind
a short TS MMA must trail it by ~19 cy, behind a short SS MMA by > 35 cy (safe at 51), to land after the MMA's D write. For the
SS form the overwritten band does not shrink as k grows from 0 to 32: the copy's first rows always land just before the MMA's D
write, i.e. the copy appears to start only when the SS MMA has finished its smem operand fetch — consistent with UTCCP and SS-MMA
operand reads sharing one in-order smem read path (which would also explain why SS MMAs always saw a preceding copy into D,
Q5c) [inference, mechanism NOT-EVALUATED]. Cold first reps (rep 0) issued later (t = 20/18 at k=4, 49 at k=24) and were clean from k >= 4 (TS) / k >= 24 (SS).

**Q5 final verdict** ("does an MMA issued right after UTCCP, same thread, no wait, see the copied data?").
- Copy into a TMEM **operand** (TS-A of UTCHMMA/UTCQMMA/UTCIMMA, SFA of block-scaled UTCQMMA): YES — CONFIRMED in every cell
  (ord1 4, ord2 24, ord3 AQ 5, ord5 A 9, ord6 M=64 A 3 (form, shape, N) cells; also behind 4- and 8-deep copy queues). The MMA visibly
  waits: its completion moves out by roughly the copy time (hts 128x256b N=8: A-variant done 149 vs D-variant 112 cy; 128x128b 117
  vs 80, `sum_ord2.txt`).
- Copy into the **accumulator D of a TS-form MMA** (UTCHMMA / UTCQMMA f8f6f4 / UTCIMMA s8, M=128 and M=64): NO — REFUTED in
  15/18 ord2 + 5/6 ord3 + 9/9 ord5 D + 3/3 ord6 M=64 cells (the only escapes are copies that finish within the MMA's D-read delay:
  the 4-lane 4x256b copy, and four 8-cy 32x128b_x4 copies at N=8). The race is deterministic (every rep identical) and lane-ordered:
  the copy writes TMEM in ascending row order (2 rows/cy for 128x256b, ~4 for 16-B rows; Q5b delay sweep, Q5f NOP sweep) while
  the TS MMA reads, then writes, its accumulator without waiting. Race-free only when the MMA issues >= copy duration + ~8 cy after
  the copy (Q5f: 72/40/24/16 cy for 128x256b/128x128b/64x128b/32x128b_x4); FENCE.VIEW.ASYNC.T (tcgen05.wait::st) does not help;
  commit + mbarrier wait does (Dw, ord1 v7).
- Copy into D of an **SS-form MMA** (UTCHMMA SS M=128/64, UTCQMMA SS block-scaled): saw the copy in 100% of tested cells (ord2, ord3
  incl. 4 queued copies = 256 cy of copy work, ord6) — CONFIRMED for these forms; the SS MMA's completion moves out by the queued copy
  time, i.e. it waits. UTCOMMA, .WS, block-scaled TS and 2CTA: NOT-EVALUATED.
- The reverse direction (MMA then UTCCP or UTCSHIFT onto the MMA's own D) is not ordered for short MMAs on TS and SS forms
  (copy: N=8 hts/hss/qts/its, N=16 block-scaled q; shift: N=8 and N=64), and was ordered in every longer cell (copy N >= 32/64,
  shift N=256): length-dependent, not an interlock. Safe copy spacing after an N=8 MMA: ~19 cy (TS), 36-51 cy (SS) (Q5g).
- PTX ISA lists tcgen05.cp -> tcgen05.mma (and mma -> cp/shift) among the implicitly pipelined pairs [D: PTX memory-consistency
  section, quoted from memory, not re-read here]. On B200 that guarantee holds for operand reads only; for accumulator
  pre-load via UTCCP (TS forms) and for copy/shift after a short MMA it does not hold in this experiment.

## Traps and hangs (exact error codes; every one reproducible, one cell per item unless noted)

| condition | instruction / shape | error | evidence |
|---|---|---|---|
| descriptor layout type 1 (SWIZZLE_128B_BASE32B, desc bits [61:64) = 1) | UTCCP, all 6 shapes (+ u4) | CUDA_ERROR_ILLEGAL_INSTRUCTION (715) | `res_cp1b.json` items 7,21,35,49,63,77; `res_cp_t2.json` swz=1 rows |
| taddr column not a multiple of 4 (col 1, 2, 3) | UTCCP, all 6 shapes | CUDA_ERROR_MISALIGNED_ADDRESS (716) | `res_cp2.json` items 12,13,16,17,20,21,24,25,28,29,32,33; `res_cp1.json` item 16 (col 3) |
| taddr lane not a multiple of 32 (1, 33) | UTCCP 128x256b, 128x128b, 64x128b_0123, 32x128b_x4 | 716 | `res_lane.json` (cp1b items 84,86,87,92,93) |
| (same) | UTCCP 4x256b | no trap: lane%32 selects the lane within each sub-partition | `res_cp2.json` items 36-38, `res_lane.json` |
| copy footprint past column 511 (col 508 + 8 cols) | UTCCP 128x256b, 4x256b | CUDA_ERROR_ILLEGAL_ADDRESS (700) | `res_cp2.json` items 44, 46 (128x128b @508 ends at 511: ok, item 45) |
| source rows beyond the CTA's 96 KiB dynamic smem (LBO 4096 / SBO 8192 with 16 row groups) | UTCCP 128x256b, 128x128b, 128x256b_u4 | 700 | `raw_cp_t_run1_alltrapped.json` (13 geometries in one item; the 3 shapes whose footprint at (4096,8192) ends at ~128 KB died with 700, the 3 shapes that stay inside 96 KiB died with 715 from the later swz=1 cfg) [attribution is an inference: multi-cfg item] |
| taddr column 1 / lane 1 | UTCSHIFT.DOWN | 716 | `res_sh1.json` items 7,10,22,25 |
| taddr column 2 / lane 16 | UTCSHIFT.DOWN | 716 | `res_sh2.json` (cells dst 0x2, 0x100000) |
| shift footprint past column 511 (col 508) | UTCSHIFT.DOWN | 700 | `res_sh2.json` (cell dst 0x1fc); col 500 runs |
| UTCSHIFT in an inline_sass block | KernelScope inline_sass | build refusal REFUSED_BIND "sass_rw does not know 'UTCSHIFT.DOWN'" | `build1d.log` (worked around by binary patch, `shpatch.py`) |
| inline_sass marker-loop rules | KernelScope | REFUSED_MATCH multi_entry_region / foreign_row_in_region | `build1.log`, `build1b.log`, `build1c.log` (session-1 scaffold iterations) |
| sh1.py analysis | harness (numpy uint32 vs -1) | OverflowError — raw data was saved first; re-analysed by `an_sh1.py` | `sh1.log` |

No hang was observed in any UTCCP/UTCSHIFT cell (all commits after copies-only / shifts-only completed; the dedup rule only bites
when *nothing* is outstanding).

## Open / NOT-EVALUATED (with reason)

- `.2CTA` forms (UTCCP.T.S.2CTA, UTCSHIFT.2CTA.DOWN): need a cluster launch; not run (no cta_group::2 kernels in this dir).
- UTCCP throughput with competing smem traffic (TMA, LDS, SS-MMA operand fetch): only single-issuer, idle-SM rates measured (Q4).
- Small-shape UTCCP / UTCSHIFT own latency below the ~46-cy commit->mbarrier floor: not resolvable with commit timing; the LDTM poll
  (`res_poll1.json`) has ~51-cy resolution (ptxas puts R2UR + S13 stall in the poll loop) — an inline-SASS poll loop would be needed.
- Q5 D-race on other MMA families/forms: UTCOMMA, .WS, block-scaled TS, 2CTA not run (UTCQMMA-TS, UTCIMMA-TS: Q5d; M=64: Q5e).
- Mechanism of the SS-vs-TS difference on D (Q5c) NOT-EVALUATED.
- UTCCP column-overflow vs allocation: the 700 trap at col 508 was taken with a full 512-col allocation; whether a smaller allocation
  traps at its own boundary is untested.
- PTX ISA wording quoted from memory ([D] tags): pipelined-pair list, shift description. Not re-read in this session.

## File index (all in this directory)

| purpose | scripts | raw outputs | results |
|---|---|---|---|
| session-1 semantics (plain shapes, decompression, base_offset) | cp1.py, cp1b.py, cp1c.py, an_cp1.py, an_cp1b.py, dec2.py, xrun.py | raw_cp1.json, raw_cp1b.json, raw_cp1c.json, raw_dec2.json, maps_cp1*.npz, maps_dec2.npz, imgs_cp1.npz | res_cp1.json, res_cp1b.json, res_cp1c.json, res_dec2.json |
| session-2 re-analysis | an_baseoff.py, an_lane.py, an_sh1.py, an_ord1_cls.py | (session-1 raws) | res_baseoff.json, res_lane.json, res_sh1.json, maps_sh1.npz, res_ord1_cls.json |
| Q1b/Q2b position-coded + taddr probes | cp2.py, an_cp2.py | raw_cp2.json, maps_cp2.npz, imgs_cp2.npz | res_cp2.json |
| Q1c decompress -> MMA | gen_x7.py (x7.cu), ord7.py | raw_ord7.json | res_ord7.json |
| Q3 shift semantics/timing | gen_x.py (x1.cu), shpatch.py, sh1.py, sh2.py | raw_sh1.json, raw_sh2.json, sh_patched.cubin, shpatch.json | res_sh1.json, res_sh2.json |
| Q3b/c shift ordering | gen_shord.py (shord.cu), ksplain.py, shord1.py; gen_x4.py (x4.cu), shpatch2.py, ord4.py | raw_shord1.json, raw_ord4.json, o4_patched.cubin, shpatch2.json, dis_shord.json | res_shord1.json, res_ord4.json |
| Q4 timing vs geometry, multi-issuer, poll | cp_t.py; gen_mi.py (mi.cu), mi1.py; gen_poll.py (poll.cu), kspoll.py, poll1.py | raw_cp_t2.json, raw_cp_t_run1_alltrapped.json, raw_mi1.json, raw_poll1.json, dis_mi.json, dis_poll.json | res_cp_t2.json, res_mi1.json, res_poll1.json |
| Q5 ordering | gen_x.py/ord1.py; gen_x2.py (x2.cu)/ord2.py/an_ord2.py/sum_ord2.py; gen_x3.py (x3.cu)/ord3.py/an_ord3.py; gen_x5.py (x5.cu)/ord5.py; ord6.py; gen_x8.py (x8.cu)/ord8.py; gen_x11.py (x11.cu)/ord11.py | raw_ord1.json ... raw_ord8.json, raw_ord11.json, dis2.json, dis5.json, dis8.json | res_ord1.json, res_ord1_cls.json, res_ord2.json, sum_ord2.txt, res_ord3.json, sum_ord3.txt, res_ord5.json, res_ord6.json, res_ord8.json, res_ord11.json |
| builds | ksb.py, ksplain.py, kspoll.py, ksfinish.py | build1*.log, build2..11.log, tc5x_utccp_*.patches.json, tc5x_utccp_{3,5,8}.cubin/.build.json | — |

