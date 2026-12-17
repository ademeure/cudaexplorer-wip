### LDTM / STTM encoding (sm_100a, 128-bit word, bit 0 = LSB, ranges [lo:hi))

**Sources.** Single-bit flips, 128 per file:
- `encoding/ldtm.txt`, `ldtm_x4.txt`, `ldtm_pack.txt`, `ldtm_16dp32.txt`;
- `encoding/sttm.txt`, `sttm_x8.txt`, `sttm_expand.txt`, `sttm_16dp32.txt`;
- the matching `.json` files, which agree with the .txt files line for line.

Combos: `encoding/combo_ldtm.txt|json` and `combo_sttm.txt|json`, 32 lines each over bits [80,81,82,87,83].

All 8 base words are rows of `donors/donor1.cubin`, built from `donors/donor1.cu:57-74`:
- LDTM: rows 138, 139, 146, 145;
- STTM: rows 129, 130, 136, 134.

**Validation.** The field decoder below lives in scratch and is not committed.
- It reproduces, mnemonic plus `{S W R B}`:
  - the 8 bases;
  - all 920 non-opcode flips (8 × bits 12–127 except 91), including the 32 predicted ILLEGAL;
  - all 64 combo lines.
- `encode(decode(w)) == w` holds for 100 distinct words: 8 bases, 64 combo words and 38 distinct compiler-emitted words. The bases are among the 38, and combo 00100 equals the ldtm/sttm bases. The 38 come from `donors/donor1.cubin`, `donors/donor2.cubin` and `gen/rl_ldtm_{base,edit,edit2}.cubin`.
- It also holds for the 7 LDTM/STTM words in `x_main/ld16.cubin`, whose nvdisasm text is in `x_main/ld16.sass.txt`.
- None of these words sets a bit outside the fields below.
- The witness words in `prior/digest.md` decode to their recorded mnemonics: lines 893, 894, 930, 931 (sm_100a) and 952, 954 (sm_103a).

#### Base words

| file | word (hex, bit127…0) | disasm | reg | UR | imm32 | shape v | [83:86) | b80 | ctl |
|---|---|---|---|---|---|---|---|---|---|
| ldtm | 001fe200080400000000000e001279ee | LDTM R18, tmem[UR14] | 18 | 14 | 0 | 2 | 0 | 0 | S1 W- R- B0 |
| ldtm_x4 | 000fe200081400000000040e000c79ee | LDTM.x4 R12, tmem[UR14+0x4] | 12 | 14 | 4 | 2 | 2 | 0 | S1 W- R- B- |
| ldtm_pack | 000ea200080d00000000300e000479ee | LDTM.x2.PACK16BIT R4, tmem[UR14+0x30] | 4 | 14 | 0x30 | 2 | 1 | 1 | S1 W2 R- B- |
| ldtm_16dp32 | 000e62000882000000002a0e000679ee | LDTM.16dp32bit_t16_t31 R6, tmem[UR14+0x2a] | 6 | 14 | 0x2a | 5 | 0 | 0 | S1 W1 R- B- |
| sttm | 020fe2000804000e00000004000079ed | STTM tmem[UR14], R4 | 4 | 14 | 0 | 2 | 0 | 0 | S1 W- R- B5 |
| sttm_x8 | 000fe200081c000e00000804000079ed | STTM.x8 tmem[UR14+0x8], R4 | 4 | 14 | 8 | 2 | 3 | 0 | S1 W- R- B- |
| sttm_expand | 000fe200080d000e00003004000079ed | STTM.x2.EXPAND16BIT tmem[UR14+0x30], R4 | 4 | 14 | 0x30 | 2 | 1 | 1 | S1 W- R- B- |
| sttm_16dp32 | 000fe2000888000e00002804000079ed | STTM.16dp32bit_t0_t15.x2 tmem[UR14+0x28], R4 | 4 | 14 | 0x28 | 4 | 1 | 0 | S1 W- R- B- |

#### Field map

"8/8" means all 8 flip files; "4/4" means all four files of that instruction. "bN→X" is the flip line for bit N.

| bits | LDTM | STTM | evidence (flip lines) |
|---|---|---|---|
| [0:9) | opcode **0x1ee** | opcode **0x1ed** | see the next three rows |
| | b0, b1, b4, b6, b7, b8 → ILLEGAL | b0, b1, b2, b4–b8 → ILLEGAL | 4/4 each |
| | b2 → UTCHMMA in ldtm and ldtm_x4; → ILLEGAL in ldtm_pack and ldtm_16dp32 | | |
| | b3 → UTCSHIFT (.???0; .DOWN in ldtm_pack), 4/4; b5 → ULEPC, 4/4 | b3 → `<missing>` (0x1e5), 4/4 | |
| [9:12) | `100` in all bases | same | b9, b10, b11 → ILLEGAL, 8/8 |
| [12:15) | guard **UP** index (7 = UPT) | same | b12 → @UP6, b13 → @UP5, b14 → @UP3, 8/8 |
| 15 | guard negate | same | b15 → @!UPT, 8/8 |
| [16:24) | **Rd**, 8-bit | ignored | ldtm b16–23 → R19, R16, R22, R26, R2, R50, R82, R146; sttm* unchanged, 4/4 |
| [24:32) | ignored | ignored | unchanged, 8/8 |
| [32:40) | **TMEM-address UR** | **Rs** | ldtm* → UR15 … UR142, 4/4; sttm* → R5 … R132, 4/4 |
| [40:64) | imm32 bits [0:24) | same | b(40+k) → +2^k |
| [64:72) | ignored | **TMEM-address UR** | ldtm* unchanged, 4/4; sttm* → UR15 … UR142, 4/4 |
| [72:80) | imm32 bits [24:32); b79 = sign | same | ldtm b72–78 → +0x1000000 … +0x40000000; b79 → +-0x80000000; ldtm_x4 b79 → +-0x7ffffffc |
| 80 | **.PACK16BIT** | **.EXPAND16BIT** | ldtm and sttm b80 add it; ldtm_pack and sttm_expand b80 remove it |
| 81 | shape v bit 0 | same | ldtm b81 → .16dp64bit; ldtm_16dp32 b81 → _t0_t15; sttm_16dp32 b81 → _t16_t31 |
| 82 | shape v bit 1 | same | ldtm b82 → .16dp128bit; ldtm_16dp32 b82 → .INVALID7; sttm_16dp32 b82 → .INVALID6 |
| [83:86) | **.xN**, value = log2 N | same | ldtm → .x2/.x4/.x16; ldtm_x4 → .x8/(x1)/.x64; ldtm_pack → (x1)/.x8/.x32; sttm_x8 → .x4/.x2/.x128 |
| 86 | ignored | ignored | 8/8 |
| 87 | shape v bit 2 | same | ldtm b87 → .INVALID6; ldtm_16dp32 b87 → .16dp256bit; sttm_16dp32 b87 → .16dp128bit |
| [88:91) | ignored | ignored | 8/8 |
| 91 | 1 in all bases | same | ILLEGAL, 8/8. It is also ILLEGAL in all 25 flip bases in `encoding/*.json`, where the base value is 1 except 0 for fence_t and uvirtcount. |
| [92:105) | ignored | ignored | 8/8 |
| [105:128) | control word | control word | see the control-word table |

Notes on the field map:
- **[9:12).** Only single-bit departures from `100` were tested (101, 110, 000). The sm_103a-only LDTM.STAT witness (`prior/digest.md:953`) uses `010`.
- **LDTM b2.** The flip gives 0x1ea, the UTC*MMA opcode. It is ILLEGAL exactly in the two bases with a write scoreboard set (ldtm_pack W2, ldtm_16dp32 W1). Write-SB flips (b110–112) are ILLEGAL in every MMA flip file (`flip_utchmma`, `utchmma_ts`, `utcimma`, `utcqmma`, `utcomma`). This is the probable cause [inference]; bits 80 and 87 also differ.

**Shape enum, v = 4·b87 + 2·b82 + b81.** It is a 3-bit field. The README's "{80,81,82,87,83}" is the combo bit set, not the enum: bit 80 is PACK/EXPAND and bit 83 is .xN bit 0. The combos never vary bits 84 and 85.

| v | b87 b82 b81 | suffix | PTX shape | combo string (b80 b81 b82 b87 b83) | flip evidence |
|---|---|---|---|---|---|
| 0 | 000 | .16dp128bit | 16x128b (donor1 rows 132, 141) | 00000 | ldtm b82, sttm b82, sttm_16dp32 b87 |
| 1 | 001 | .16dp256bit | 16x256b (rows 133, 143) | 01000 | ldtm_16dp32 b87 |
| 2 | 010 | (none) | 32x32b | 00100 | 6 of the 8 bases |
| 3 | 011 | .16dp64bit | 16x64b (rows 131, 140) | 01100 | b81 in the 6 v=2 bases |
| 4 | 100 | .16dp32bit_t0_t15 | 16x32bx2, half at addr | 00010 | ldtm_16dp32 b81; sttm_16dp32 base |
| 5 | 101 | .16dp32bit_t16_t31 | 16x32bx2, half at addr+immHalfSplitoff (from the donor1 decode, not gen_tm.py) | 01010 | ldtm_16dp32 base; sttm_16dp32 b81 |
| 6 | 110 | **.INVALID6** | — | 00110 | b87 in ldtm, ldtm_x4, ldtm_pack, sttm, sttm_x8, sttm_expand; sttm_16dp32 b82 |
| 7 | 111 | **.INVALID7** | — | 01110 | ldtm_16dp32 b82; combo only for STTM |

How ptxas splits 16x32bx2:
- PTX `16x32bx2.x2 [t+40], 4` (`donor1.cu:62`) becomes `STTM.16dp32bit_t0_t15.x2 +0x28, R4` (row 134) plus `STTM.16dp32bit_t16_t31.x2 +0x2c, R4` (row 135).
- PTX `.x1 [t+40], 2` (`:73`) becomes `LDTM…t0_t15 R6, +0x28` (row 144) plus `LDTM…t16_t31 R6, +0x2a` (row 145).
- `x_main/ld16.sass.txt` independently shows t16_t31 at +0x7, +0x10 and +0x5 for immHalfSplitoff 7, 16 and 5.
- Both halves use the same register base, so the split is probably by thread (t0–15 / t16–31) [inference; `x_main/NOTES.md` states the same].

nvdisasm accepts all 8 values of v in both opcodes, with and without bit 80: in `combo_*.txt` all 64 lines decode and none is ILLEGAL.

**.xN field [83:86), N = 2^value.** The "executed" column uses `gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json` (the fixed harness), at nw 4/8.

| value | suffix | LDTM seen by nvdisasm | STTM seen by nvdisasm | executed on B200 (v2, nw 4/8) |
|---|---|---|---|---|
| 0 | (x1) | ldtm, ldtm_16dp32 bases; ldtm_x4 b84; ldtm_pack b83 | sttm base; sttm_expand b83; sttm_16dp32 b83 | all 5 shapes, plus PACK on all 5. In the pre-fix files 16dp64 and 32x32b PACK gave MISALIGNED (see below). |
| 1 | .x2 | ldtm b83; ldtm_16dp32 b83; ldtm_pack base | sttm b83; sttm_x8 b84; sttm_expand and sttm_16dp32 bases | all 5 |
| 2 | .x4 | ldtm b84; ldtm_16dp32 b84; ldtm_x4 base | sttm b84; sttm_x8 b83 | all 5, plus PACK on all 5 |
| 3 | .x8 | ldtm_x4 b83; ldtm_pack b84 | sttm_x8 base; sttm_expand b84; sttm_16dp32 b84 | all 5 |
| 4 | .x16 | ldtm b85; ldtm_16dp32 b85 | sttm b85 | all 5, plus PACK on all 5 |
| 5 | .x32 | ldtm_pack b85 | sttm_expand b85; sttm_16dp32 b85 | all 5 |
| 6 | .x64 | ldtm_x4 b85 | **not observed** | 32x32b, 16dp64, 16dp128, t0_t15, 32x32b PACK |
| 7 | .x128 | **not observed by nvdisasm**; `donors/donor2.cubin` (donor2b row 99, donor2a row 143; PTX `32x32b.x128` at `donor2.cu:42,93`) decodes to value 7 | sttm_x8 b85 | 32x32b, 16dp64, t0_t15 |

Never decoded and never run: 16dp128bit.x128, 16dp256bit.x64 and 16dp256bit.x128. The filter `n·regs_per_x1 ≤ 128` in `gen/gen_tm.py` excludes them, since they need 256, 256 and 512 registers.

**Control word.**

| bits | field | LDTM | STTM | evidence |
|---|---|---|---|---|
| [105:109) | stall | base S1. b106/107/108 → S3/S5/S9. b105 (→ S0) → ILLEGAL | same | 8/8. S1 → S0 is ILLEGAL in all 23 S1 flip bases in `encoding/*.json`; the 2 S2 bases (fence_t, atomsws_fas) take b105 → S3 legally. |
| 109 | yield; "Y" is printed when the bit is **0** | base 1; b109 → "S1 Y" | same | 8/8 |
| [110:113) | write SB, 7 = none | ldtm W- → W6/W5/W3; ldtm_pack W2 → W3/W0/W6; ldtm_16dp32 W1 → W0/W3/W5 | b110–112 (values 6/5/3) → ILLEGAL; values 0/1/2/4 untested; every compiler STTM word has 7 | 4/4 |
| [113:116) | read SB, 7 = none | b113–115 (values 6/5/3) → ILLEGAL; values 0/1/2/4 untested; every compiler LDTM word has 7 | R- → R6/R5/R3 | 4/4 |
| [116:122) | wait mask, bit 116+n = Bn | ldtm (B0): b116 → B-, b117 → B0,1; ldtm_x4: b116–121 → B0…B5 | sttm (B5): b121 → B-, b116 → B0,5 | 8/8 |
| [122:126) | reuse | no effect | no effect | 8/8 |
| [126:128) | — | no effect | no effect | 8/8 |

**Flip summary per instruction.**

| | LDTM | STTM |
|---|---|---|
| ILLEGAL | 0, 1, 4, 6–11, 91, 105, 113–115 (also 2 in ldtm_pack and ldtm_16dp32) | 0, 1, 2, 4–11, 91, 105, 110–112 |
| becomes another opcode | 2 → UTCHMMA (2 of 4 files), 3 → UTCSHIFT, 5 → ULEPC | 3 → `<missing>` (opcode 0x1e5) |
| ignored by nvdisasm (39 bits) | [24:32), [64:72), 86, [88:91), [92:105), [122:128) | [16:32), 86, [88:91), [92:105), [122:128) |

**Encoder.** It round-trips all 100 distinct words listed under Validation, the 7 `x_main/ld16.cubin` words and all 576 legal field-bit flips.
```
w = (0x9ee if LD else 0x9ed) | (up&7)<<12 | neg<<15
w |= (Rd<<16 | UR<<32) if LD else (Rs<<32 | UR<<64)
w |= (imm & 0xffffff)<<40 | ((imm>>24)&0xff)<<72
w |= pk<<80 | (v&1)<<81 | (v>>1&1)<<82 | log2N<<83 | (v>>2)<<87 | 1<<91
w |= stall<<105 | (0 if yield else 1)<<109 | wsb<<110 | rsb<<113 | waitmask<<116   # wsb=7 for STTM, rsb=7 for LDTM
```

**Hardware runs.** Each kernel issues both LDTM and STTM (`gen/gen_tm.py`). No runner (`gen/run_tm.py`, old or current) has a value gate, so "ran" only means no CUDA error.

Pre-fix files (`gen/res_tm_32x32b.json`, 36 cells; `gen/res_tm_16x64b_16x128b_16x256b_16x32bx2.json`, 87 cells): 106 ran and 17 failed.
- 6 × `MISALIGNED_ADDRESS`: 32x32b.x1.PACK16BIT and 16x64b.x1, at nw 4, 8 and 16.
- 11 × `LAUNCH_OUT_OF_RESOURCES`, all at nw=16: 32x32b x64/x128, PACK x64, 16x64b x64/x128, 16x128b x32/x64, 16x256b x16/x32, 16x32bx2 x64/x128.

Fixed harness (`gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json`, 155 cells): 147 ran and 8 failed, all `LAUNCH_OUT_OF_RESOURCES` at nw=16.
- The failures: 32x32b x64/x128, 32x32b PACK x64, 16x64b x64, 16x128b x32, 16x256b x16, 16x32bx2 x64/x128.
- 4 nw=16 cells were skipped by the runner's column-budget filter.
- No MISALIGNED: 16x64b.x1 and 32x32b.x1.PACK run at nw 4/8/16.
- INVALID6, INVALID7 and `_t16_t31` were never executed. gen_tm.py maps 16x32bx2 to `.16dp32bit_t0_t15` only.