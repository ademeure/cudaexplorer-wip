### Non-MMA encoding: UTCCP, UTCSHIFT, UTCBAR (128-bit word; bit 0 = LSB; ranges are [lo:hi))

**Sources.** Single-bit flips come from `encoding/utccp.txt` (base `0023e200080000000000001a0e0079e7`, `UTCCP.T.S tmem[UR14], gdesc[UR26]`), `encoding/utccp128.txt` (base `0003e200081800000000001a0e0079e7`, `.128dp128bit`), `encoding/utcshift.txt` (base `000fe20008010000000000000e0079e6`, `UTCSHIFT.DOWN tmem[UR14]`) and `encoding/utcbar.txt` (base `0003e200080000ff000000ff120073e9`, `UTCBAR [UR18], URZ`). Combinations come from `encoding/combo_utccp.txt` (bits 80,81,83,84,88,82; 64 rows) and `encoding/combo_utcbar.txt` (bits 75,76,77,85; 16 rows).

**Checks.**
- I checked every `.txt` line against its `.json`: 4×128 flips and 64+16 combo words all match.
- Each of the four bases is the word ptxas emitted in `donors/donor1.cubin` (`.text.donor1` rows 119, 120, 125 and 126). I parsed the cubins on the CPU with `tools/cubin.py`.
- UR fields, the immediate and the guard were checked flip by flip in a script: the flipped value equals base XOR 2^k for all 8 UR bits and all 32 immediate bits.

#### Layout shared by all three (same result in all four flip files)
| bits | field | evidence (flip lines) |
|---|---|---|
| [0:9) | major opcode: UTCSHIFT 0x1e6, UTCCP 0x1e7, UTCBAR 0x1e9 | see the opcode-neighbour table |
| [9:12) | opcode sub-field: UTCCP and UTCSHIFT `100`, UTCBAR `001` | bits 9, 10, 11 → ILLEGAL in all four files |
| [12:15) | guard UP index (7 = UPT) | bit 12 → `@UP6`, bit 13 → `@UP5`, bit 14 → `@UP3` |
| 15 | guard negate | bit 15 → `@!UPT` |
| [16:24) | no visible effect | all 8 bits give the same text |
| [24:32) | first UR operand (TMEM address for CP/SHIFT, mbarrier for BAR) | 8-bit, XOR-exact; nvdisasm prints values >63 (UR142, UR146) without complaint |
| 91 | fixed 1 (opcode qualifier) | bit 91 → ILLEGAL |
| [105:109) | stall; **S0 is rejected** | bit 105 → ILLEGAL (S1→S0); bit 106 → S3, bit 107 → S5, bit 108 → S9 |
| 109 | yield (`Y` is printed when the bit is 0) | bit 109 → `{S1 Y …}` |
| [110:113) | write scoreboard (7 = `-`) | CP/SHIFT: bit 110 → W6, bit 111 → W5, bit 112 → W3 (accepted). **BAR: ILLEGAL** |
| [113:116) | read scoreboard | base R1: bit 113 → R0, bit 114 → R3, bit 115 → R5. SHIFT base R-: R6 / R5 / R3 |
| [116:122) | wait mask, bit i = scoreboard i | utccp128: bit 116 → B0 … bit 121 → B5. utccp (base B1): bit 117 → B- |
| [122:128) | no visible effect (no text or control change) | all 3 ops |

Bit 105 is a stall-value rule, not a fixed bit. In `atomsws_fas.txt` and `fence_t.txt` the base is S2, and flipping 105 gives a legal S3.

#### UTCCP (tcgen05.cp): `UTCCP.T.S[.2CTA][.shape][.decomp] tmem[URa+imm], gdesc[URb]`
| bits | field | values / evidence |
|---|---|---|
| [0:9) / [9:12) | 0x1e7 / `100` | see the opcode-neighbour table |
| [24:32) | TMEM destination address UR | base UR14. Bits 24..31 → UR15, 12, 10, 6, 30, 46, 78, 142 |
| [32:40) | smem descriptor UR (64-bit pair, `gdesc[]`) | base UR26. Bits 32..39 → UR27, 24, 30, 18, 10, 58, 90, 154. Odd values (UR27) are not rejected |
| [40:64) | TMEM immediate offset, bits 0..23 | bit 40 → `+0x1` … bit 63 → `+0x800000` |
| [64:72) | no visible effect (the MMA family puts the D-tmem UR here) | all same |
| [72:80) | TMEM immediate offset, bits 24..31; bit 79 is the sign | bit 72 → `+0x1000000` … bit 78 → `+0x40000000`, bit 79 → `+-0x80000000` |
| [80:82) | source decompression enum (bit 80 = LSB) | see the decompression table |
| 82 | no visible effect | utccp.txt bit 82 is unchanged. In combo_utccp, 0/32 pairs with bit 82 = 1 differ from bit 82 = 0 |
| {83, 84, 88} | shape enum (83 = b0, 84 = b1, 88 = b2) | see the shape table |
| 85 | `.2CTA` | bit 85 → `UTCCP.T.S.2CTA` (utccp128: `.2CTA.128dp128bit`) |
| 86 | destination-space token: 0 = `.T`, 1 = `.???1` | bit 86 → `UTCCP.???1.S` |
| 87 | source-space token: 0 = `.S`, 1 = `.???1` | bit 87 → `UTCCP.T.???1` |
| [89:91), [92:105) | no visible effect | |

So the immediate is a signed 32-bit value split across [40:64) and [72:80); it skips [64:72). ptxas does fold constant offsets into it: `prior/digest.md` l.479/486 records `tcgen05.cp … [taddr+320]` → `UTCCP.T.S tmem[UR9+0x140]`.

**Shape enum** ({88,84,83}). Execution columns are from `gen/res_cp.json` (1 CTA per SM, 148 SMs, two LBO/SBO settings with identical results). ptxas words are from `donors/donor1.cubin` and `donors/donor2.cubin`.
| v | b88 b84 b83 | nvdisasm | PTX | ptxas word | cy/copy | single done (cy) | lanes (min, max, n) | cols (n) | src words | replication |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 000 | (none; default) | .128x256b | donor1[119], donor2a[136] (2CTA) | 64 | 112 | 0, 127, 128 | 8 | 1024 | 1 |
| 1 | 001 | `.INVALID1` | — | — | — | — | — | — | — | — |
| 2 | 010 | `.4dp256bit` | .4x256b | donor1[121] | 6.625 | 77 | 0, 96, 4 | 8 | 32 | 1 |
| 3 | 011 | `.128dp128bit` | .128x128b | donor1[120] | 32 | 77 | 0, 127, 128 | 4 | 512 | 1 |
| 4 | 100 | `.2x64dp128bit_lw02_lw13` | .64x128b.warpx2::02_13 | donor1[123] | 16 | 77 | 0, 127, 128 | 4 | 256 | 2 |
| 5 | 101 | `.2x64dp128bit_lw01_lw23` | .64x128b.warpx2::01_23 | donor1[124] | 16 | 77 | 0, 127, 128 | 4 | 256 | 2 |
| 6 | 110 | `.4x32dp128bit` | .32x128b.warpx4 | donor1[122], donor2a[137] (2CTA) | 8 | 77 | 0, 127, 128 | 4 | 128 | 4 |
| 7 | 111 | `.INVALID7` | — | — | — | — | — | — | — | — |

Single-flip cross-check:
- utccp.txt (base v0): bit 83 → INVALID1, bit 84 → 4dp256bit, bit 88 → lw02_lw13.
- utccp128.txt (base v3): bit 83 → 4dp256bit (v2), bit 84 → INVALID1 (v1), bit 88 → INVALID7 (v7).

**Decompression enum** ({81,80}). nvdisasm accepts all 4 × 8 shape combinations (`combo_utccp.txt`: 64/64 disassemble, none ILLEGAL).
| v | nvdisasm | PTX | ptxas word | silicon (`res_cp.json`) |
|---|---|---|---|---|
| 0 | (none) | no src_fmt | — | — |
| 1 | `.U4x16P64` | .128x256b.b8x16.b4x16_p64 | donor2b[95] (dec=1, shape 0) | `128x256b_u4`: 64 cy/copy, single 112. The tag map fails (lanes=None); data values 0x40000, 0x40004, 0x40010, 0x40014 |
| 2 | `.U6x16P32` | .128x256b.b8x16.b6x16_p32 | donor2b[94] (dec=2, shape 0) | `128x256b_u6`: 64 cy/copy, single 112. Data values 0x400, 0x404, 0x408, 0x40c |
| 3 | `.INVALID3` | — | — | — |

#### UTCSHIFT (tcgen05.shift): `UTCSHIFT[.2CTA].DOWN tmem[URa+imm]`
| bits | field | evidence |
|---|---|---|
| [0:9) / [9:12) | 0x1e6 / `100` | see the opcode-neighbour table |
| [24:32) | TMEM address UR | base UR14. Bits 24..31 → UR15 … UR142 |
| [32:40) | no visible effect (there is no gdesc operand) | all same |
| [40:64) + [72:80) | signed 32-bit TMEM immediate, same split as UTCCP | bit 40 → `+0x1` … bit 79 → `+-0x80000000` |
| [64:72) | no visible effect | |
| 80 | direction: 1 = `.DOWN`, 0 = `.???0` | bit 80 → `UTCSHIFT.???0` |
| [81:85) | no visible effect (no shape field) | |
| 85 | `.2CTA` | bit 85 → `UTCSHIFT.2CTA.DOWN`. ptxas sets it for cta_group::2 (donor2a[138]) |
| [86:91), [92:105) | no visible effect | |

UTCSHIFT shares bit 80 with UTCCP's decompression bit 0. UTCCP bit 0 flipped gives `UTCSHIFT.???0` (because its bit 80 = 0), and UTCSHIFT bit 0 flipped gives `UTCCP.T.S.U4x16P64 … gdesc[UR0]`.

#### UTCBAR (tcgen05.commit): `UTCBAR[.2CTA][.A0TX][.WAKEUP][.MULTICAST] [URbar], URx[, URmask]`
| bits | field | evidence |
|---|---|---|
| [0:9) / [9:12) | 0x1e9 / `001` | bits 0–4, 6–11 → ILLEGAL; bit 5 → `USETSHMSZ URZ` |
| [24:32) | mbarrier address UR (`[URx]`) | base UR18. Bits 24..31 → UR19, 16, 22, 26, 2, 50, 82, 146 |
| [32:40) | 2nd operand UR. ptxas always emits URZ; **meaning NOT-DETERMINED** | base 0xff. Bits 32..39 → UR254, 253, 251, 247, 239, 223, 191, 127 |
| [40:64) | no visible effect | |
| [64:72) | 3rd operand = multicast CTA-mask UR, printed only when ≠ URZ | bit 64 → `UTCBAR [UR18], URZ, UR254` … bit 71 → `UR127`. ptxas puts the multicast mask here: donor2b[96] = UR15 and donor2a[139] = UR23; non-multicast commits use 0xff |
| [72:75) | no visible effect | |
| 75 | `.MULTICAST` | bit 75 → `UTCBAR.MULTICAST` |
| 76 | `.WAKEUP` (not printed when bit 85 = 1) | bit 76 → `UTCBAR.WAKEUP` |
| 77 | `.A0TX` | bit 77 → `UTCBAR.A0TX` |
| [78:85) | no visible effect | |
| 85 | `.2CTA` | bit 85 → `UTCBAR.2CTA`. ptxas sets it for cta_group::2 (donor2a[139], [140]) |
| [86:91), [92:105) | no visible effect | |
| [110:113) | must be 7 (no write scoreboard) | bits 110, 111, 112 → ILLEGAL |

**combo_utcbar.txt** (bits 75 MC, 76 WK, 77 A0, 85 2CTA). All 16 combinations are legal. The print order is 2CTA.A0TX.WAKEUP.MULTICAST.
| 2CTA = 0 | 2CTA = 1 |
|---|---|
| 0000 `UTCBAR` | 0001 `UTCBAR.2CTA` |
| 1000 `.MULTICAST` | 1001 `.2CTA.MULTICAST` |
| 0100 `.WAKEUP` | **0101 `.2CTA` (WAKEUP not printed)** |
| 1100 `.WAKEUP.MULTICAST` | **1101 `.2CTA.MULTICAST`** |
| 0010 `.A0TX` | 0011 `.2CTA.A0TX` |
| 1010 `.A0TX.MULTICAST` | 1011 `.2CTA.A0TX.MULTICAST` |
| 0110 `.A0TX.WAKEUP` | **0111 `.2CTA.A0TX`** |
| 1110 `.A0TX.WAKEUP.MULTICAST` | **1111 `.2CTA.A0TX.MULTICAST`** |

Disassembly does not tie MULTICAST to the mask: `.MULTICAST` with mask = URZ disassembles, and a mask ≠ URZ without MULTICAST (bit 64 flip) also disassembles.

#### Opcode neighbourhood (single flips of bits 0–11)
| from | flipped bit → [0:9) value: result |
|---|---|
| UTCCP 0x1e7/4 | bit 0 → 0x1e6 UTCSHIFT; bit 1 → 0x1e5 `<missing>`; bit 2 → 0x1e3 `UTCATOMSWS.AND`; bit 5 → 0x1c7 `UCGABAR_ARV`; bit 6 → 0x1a7 `SYNCS.ARRIVE.TRANS64` (utccp128: `.A1T0`); bits 3, 4, 7, 8 (0x1ef, 0x1f7, 0x167, 0x0e7) → ILLEGAL |
| UTCSHIFT 0x1e6/4 | bit 0 → 0x1e7 UTCCP; bit 1 → 0x1e4 `<missing>`; bit 3 → 0x1ee `LDTM.16dp128bit.PACK16BIT`; bit 6 → 0x1a6 `REDG.ADD.EF.F16x2.RN.MMIO.GPU`; bits 2, 4, 5, 7, 8 → ILLEGAL |
| UTCBAR 0x1e9/1 | bit 5 → 0x1c9 `USETSHMSZ`; every other bit in 0–11 → ILLEGAL |

#### What has run on silicon
| encoding | executed? | file |
|---|---|---|
| UTCCP shapes v0, 2, 3, 4, 5, 6 (1CTA) and decompression 1, 2 (with shape 0) | yes, 16/16 rows | `gen/res_cp.json`, `gen/gen_cp.py` SHAPES |
| UTCCP `.2CTA` | no (no `gen/` source contains it) | grep of `gen/*.py`, `*.cu` |
| UTCSHIFT (any) | no; only `gen_cp.py`'s docstring mentions it | same grep |
| UTCBAR plain `[bar], URZ` | yes (every timing kernel) | `gen/cp.cu`, `gen_mma*.py` |
| `UTCBAR.2CTA.MULTICAST [UV1], URZ, UV7` (mask = 3) | yes: 128/138 rows have timings; the 10 ERROR rows are MMA-shape dependent (same cubin) | `gen/gen_cg2.py`, `gen/res_cg2.json`, `gen/cg2.log` |
| WAKEUP, A0TX, INVALIDn, `???` tokens, ignored bits set to 1 | no | — |