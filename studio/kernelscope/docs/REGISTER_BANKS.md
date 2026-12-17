# Register banks and the reuse cache

This page is the measured law behind the register-bank model of the SASS pane
([BANK_MODEL.md](BANK_MODEL.md)): how many banks there are, what the reuse cache keys on and how
long an entry lives, which idle cycles hide a bank conflict, and how `IMAD.WIDE` reads. The
machine-readable form is the `sm_103a` entry of `studio/kernelscope/src/lineinfo_split/bank_law.json`,
which is also the file's `shared` law.

The law was measured on a B300 (sm_103a): 387 timing cells and 99 value probes, run as
straight-line hand-written SASS through the KernelBox MCP. CUDA Explorer applies it to every SM
architecture as a design choice rather than from a measurement on each, and each
architecture keeps only its own issue gaps. sm_100a's entry in `bank_law.json` keeps its silicon and
evidence and states no rules of its own (`"rules": "shared"`). Checks on other GPUs support the
ruling:

- **B200 (sm_100a).** 64 of this page's one-warp cells were rebuilt for sm_100a, with predictions
  registered before dispatch. The either-port probes stored fresh values and their same-port
  controls stale, so the B200 has no either-port service either. Of 34 cells that separate the
  `prefetch1` overlap rule from a two-collector queue, 32 read `prefetch1`'s number within 0.05
  cycles a row and none read the queue's. A row with bit 109 = 0 clears the entries. The shared law
  agreed on 62 of the 64 cells. Replayed over 251 older B200 one-warp timing cells, it gets 203
  right, and every cell it misses is bound by an execution pipe, which the bank model does not
  cover.
- **L4 (sm_89).** 57 cells, rebuilt for sm_89, with predictions registered before dispatch. All 8
  value probes stored what the law predicts, and all 30 timing cells the law puts above 2 cycles a
  row read its number within 0.05 cycles a row, most of them the B300's number to the fourth
  digit. The 19 cells the law puts at exactly 2 cycles a row all read 2.78, as does a NOP stream
  that reads no register, so that is a floor of the harness on the L4, outside the bank law.
- **RTX PRO 6000 (sm_120a).** On its one-warp cells `prefetch1` misses only the two known limits
  that the B300 and B200 read the same way (see [BANK_MODEL.md](BANK_MODEL.md)).

## The law in one table


| # | question | answer | confidence |
|---|---|---|---|
| Q1 | banks | **2 banks, bank = register number mod 2.** mod 4, 8, 16, 32 and "bit 1" are refuted. One read per cycle per bank port. | high (22 one-warp cells, 4 opcodes, bases R8..R42; 11 two-warp pairs) |
| Q2 | reuse key | One entry per **(port, bank)**, depth 1. A flagged read sets it (producer side); an unflagged read at that port and bank clears it. Hits cross opcodes and pipes. | high (19 timing cells, 83 value probes) |
| Q2 | stale | A write never invalidates an entry. A later hit returns the **pre-write value**, also when the flagging row writes the register itself. | high |
| Q2 | lifetime | Idle time never clears an entry (60+ cycles). **A row with control bit 109 = 0 clears every entry, after its own lookups.** Its own hits are served from the entries, as the bank-yield probe below shows. | high (values and timing) |
| Q2 | either port | **No either-port service.** A consumer reads only its own port's entry. FMUL/MOV/SEL at B never see a C entry, and FADD at C never sees a B entry. | high (value probes with same-port controls) |
| Q2 | 64-bit | A flagged 64-bit operand sets one entry per half. | high (FFMA2 A, IMAD.WIDE C) |
| Q3 | ports | The schema's `reuse_bit - 122` is right for **every tested form position (53)**, and a flag sets only that key. The schema is silent on three slots, which read through a positional port (hit and clear, cannot flag): PRMT's and IDP's third register use **C**, IMAD.X's middle register uses **B**. MUFU, POPC and I2F sources never hit and never clear. | high |
| Q4 | overlap | **`prefetch1`**: a row reads in [issue - 1, issue + 1]. It gets the early cycle in bank b only if it has no reuse hit in b and names no b register twice. MUFU/POPC/I2F sources are read at issue + 1. IMAD.WIDE is two passes. | high without IMAD.WIDE flags (62/63 held-out cells); medium for IMAD.WIDE rows carrying `.reuse` |
| Q5 | what is a read | Distinct GPRs only: UR, immediates, RZ and predicates are not reads, and destinations never matter. A 64-bit operand is one read per half. **A register named by three sources is one read, taken a cycle late** (two reads fit this page's cells too, but not a B200 stream of such rows at 1.004 cycles a row). STG reads the banks. | high |
| Q6 | two warps | The ports are **shared by the SMSP's warps**. Entries are warp-tagged, so two warps running the same code lose every hit. | medium (first-order; medians, not a law) |
| — | issue floor | One warp issues at most every 2 cycles: stall 1 costs 2 at yield 0 and averages 2.65 at yield 1; stall S >= 2 costs S. | high |


## Method

- **Timing cells.** A body of N = 480 rows (whole pattern laps) runs twice between three
  `CS2R.32 SR_CLOCKLO` reads, and the second lap is measured: cycles a row = (t2 - t1 - 2) / N.
  Destinations rotate over R4..R7 and are never read, and sources are set once, so rows interact
  only through the register-file ports and the reuse cache. One warp per SMSP unless noted, with 48
  per-warp samples per cell. Every one-warp cell is exact: minimum, median and maximum agree within
  0.03 cycles a row. Rows containing `NOP` read about 0.02 cycles a row above the integer, and the
  tables round that away.
- **Value probes.** Every source holds 1.0f. A row flags R28, R28 is then overwritten with 2.0f,
  and consumers at ports A, B and C write R12..R15, which are stored. A consumer that returns the
  1.0-based value read a reuse entry. Each probe has a positive control (the same-port consumer
  goes stale) and a negative one (no flag, all fresh).
- **Assembly.** Every distinct row text is assembled by the resident assembler and checked against
  nvdisasm before it is patched into a proven shell cubin.
- **Predictions** were written down before each dispatch.

## Issue floor of one warp

| cell | rows | cycles a row |
|---|---|---:|
| `cal_f1_s1y0` | `FFMA R, R28, R28, R28` stall 1 yield 0 | **2.000** |
| `cal_f1_s1y1` | same, yield 1 | **2.654** |
| `cal_f1_s2` / `_s3` | stall 2 / 3 | **2.000 / 3.000** |
| `cal_n13` | `NOP` stall 1 + `NOP` stall 3 | **2.5** (the stall-1 row costs 2) |

So the gap after a row is `max(S, 2)` for one warp per SMSP. Yield 1 at stall 1 is its own
regime, and its 2.65 average was a property of that one board, not a cycle rule. Nearly all bank
cells use stall 2 or more, so the yield bit that `.reuse` forces is common to both sides of every
comparison.

## Q1: two banks by parity

All at stall 2. The floor is 2, so a bank with three reads shows as 3.0.

| cell | sources | mod 2 | mod 4 | bit 1 | measured |
|---|---|---:|---:|---:|---:|
| `q1_e3` | R28 R30 R32 | 3 | 2 | 2 | **3.0** |
| `q1_o3` | R29 R31 R33 | 3 | 2 | 2 | **3.0** |
| `q1_m4` | R28 R32 R36 | 3 | 3 | 3 | **3.0** |
| `q1_m8` | R24 R32 R40 | 3 | 3 | 3 | **3.0** |
| `q1_m16` | R8 R24 R40 | 3 | 3 | 3 | **3.0** |
| `q1_b1` | R28 R29 R32 | 2 | 2 | 3 | **2.0** |
| `q1_b1o` | R29 R28 R33 | 2 | 1 | 3 | **2.0** |
| `q1_e2o1` | R28 R30 R29 | 2 | 2 | 2 | **2.0** |
| `q1_lo` `q1_hi` `q1_mix` | R12 R14 R16 / R36 R38 R40 / R8 R22 R42 | 3 | | | **3.0** |
| `q1_sp_o` `q1_lo_o` | R13 R25 R41 / R9 R11 R13 | 3 | | | **3.0** |
| `q1_iadd3_e3` `q1_lop3_e3` `q1_imad_e3` | R28 R30 R32 | 3 | | | **3.0** |
| `q1_iadd3_eo` `q1_imad_eo` | R28 R29 R30 | 2 | | | **2.0** |

A register-pair test (offsets +1..+16) ran at two warps
per SMSP (block 256, stall 1, yield 0, where the SMSP issues one row per
cycle) with `FADD R, Ra, Rb` pairs. It agrees: parity.

- **Different banks:** R28/R29, R28/R31, R8/R9 and R8/R11 run at **2.0-2.1**
  per warp.
- **Same bank:** R28/R30, R28/R32, R28/R36, R12/R28, R8/R10 and R8/R12 run at
  **3.6**.
- **Same register:** R28/R28 runs at 2.0-2.1, like different banks (one
  read).

## Q2: the reuse cache

Timing cells. Every row reads three even registers, so in a port-bound stream
each hit is worth one cycle:

| cell | rows | measured | reading |
|---|---|---:|---|
| `q2_n` | `FFMA R, R28, R30, R32` | **3.0** | control |
| `q2_A` `q2_B` `q2_C` | one operand `.reuse` on every row | **2.0** each | all three ports hold an entry |
| `q2_d2same_A` / `_B` | the flagged port alternates R28 / R34 (same bank) | **3.0** | depth 1 per (port, bank) |
| `q2_keepB` | port A alternates, B holds R30`.reuse` | **2.0** | an A read never clears (B, even) |
| `q2_gapodd` | R28`.reuse`; then A reads R31 (odd), B/C even; then R28 at A | **2.333** | per-(port, bank) key (per-port would give 2.667) |
| `q2_gapeven` | same, but the middle row reads R34 at A | **3.0** | a same-key read clears |
| `q2_po_even` / `q2_po_odd` | flag on the producer / on the consumer of each match | **2.5 / 3.0** | the flag is producer-side |
| `q2_x_lf` / `q2_x_mf` / `q2_x_fi` | LOP3→FFMA, IMAD→FFMA, FFMA→IADD3 | **2.5** each (twin 3.0) | hits cross opcodes and pipes |
| `q6_d1_s2` / `q6_d1n_s2` | two warps, same body, flagged / not | **5.975 / 5.981** | a foreign warp's entry never matches |

Value probes (R12 = 1.0 means stale, 2.0 means fresh):

| probe | shape | result |
|---|---|---|
| `vp_w_ctl` | FFMA reads R28; `MOV R28, 2.0`; NOP; FFMA reads R28 at A | fresh |
| `vp_w_reuse` | the same with `R28.reuse` on the first read | **stale**: writes never invalidate |
| `vp_self_reuse` / `vp_self_ctl` | `FFMA R28, R28.reuse, …`, then a port-A read | **stale** / fresh |
| `vp_w_readkey` | the writer reads R28 at A itself, unflagged | fresh: the read cleared the key |
| `vp_w_otherport` | the reader takes R28 at port B | fresh: a different key |
| `vl_n8x1..6`, `vl_n11x4`, `vl_n2x12` | 1-6 NOP@8, 4 NOP@11, 12 NOP@2 between flag and read | **stale**: time never clears |
| `vl_n8y0`, `vl_n15y0`, `vy_ffma_y0` | one row with bit 109 = 0 in between (a NOP or an FFMA) | **fresh**: it clears |
| `vy_ffma_y1` | the same FFMA with bit 109 = 1 | stale (control) |
| `vy_reader_y0` | the reading row itself has bit 109 = 0 | **stale**: lookups happen before the clear |
| `ve_fmul_b_after_c`, `ve_mov_b_after_c`, `ve_sel_b_after_c` | C flag; FMUL / MOV / SEL read R28 at B | **fresh**, and the C entry survives |
| `ve_fadd_c_after_b` | B flag; FADD reads R28 at C | **fresh**, and the B entry survives |
| `ve_fmul_b_after_b` / `ve_fadd_c_after_c` | same-port controls | stale, then cleared |
| `vw_ffma2_a` / `vw_wide_c` | 64-bit flag at A / C; both halves overwritten | **stale at both halves**: one entry per half |

So on sm_103a a consumer that lacks one of the B/C ports is **not** served
from the other entry. An earlier sm_100a reading of either-port
service (`bc_either`) does not hold here, and a check on a B200 found none there either.

## Q3: which key each operand position sets

Value probes, set V, `vk_*`: X flags R28 at one position, then consumers at A,
B and C read R28 back after the overwrite. **Every tested position set
exactly the key of its schema port, and no other key:**

- FFMA A/B/C, `R, R, imm` → B, `R, imm, R` → C
- FADD A/C, FMUL A/B
- IMAD A/B/C, IMAD.X A/C, IMAD.WIDE A/B and the 64-bit C
- IADD3 A/B/C, LOP3 A/B/C, SHF A/B/C, SHF `R, imm, R` → C
- LEA A/B, LEA.HI C
- ISETP A/B, FSETP A/B, SEL A/B, FSEL A/B
- PRMT A/B, `R, imm, R` → C
- HFMA2 A/B/C, HADD2 C, HMUL2 B, F2FP.PACK_AB A/B
- MOV B, IABS B, FMNMX B, BMSK B, FFMA2 A

The no-flag control stays fresh at all three ports. **No port override is
needed** for any form the schema gives a reuse bit.

Slots the schema leaves without a reuse bit (`vu_*`: flag at A, B or C, then
the port-less reader, then a same-port consumer):

| reader | served from | clears | so |
|---|---|---|---|
| `PRMT R, R, R, R` third register | **C** entry | the C entry only | reads through port C (override) |
| `IDP.4A R, R, R, R` third register | **C** entry | the C entry only | reads through port C (override) |
| `IMAD.X R, R, R, R, P` middle register | **B** entry | the B entry only | reads through port B (override) |
| `MUFU.RCP`, `POPC`, `I2F` source | nothing (fresh at A, B, C) | nothing | outside the cache |

The three positional reads cannot set a flag, because there is no bit to
encode one. The law in `bank_law.json` can carry such slots as `port_overrides`.

A timing-based port check cannot tell the ports apart.
Every form ran at 7 cycles per lap flagged and unflagged, because of the
overlap law (Q4): a hit row loses its early read, so its hit saves nothing
when a three-read row follows. `IMNMX R, R, R, P` traps with
`CUDA_ERROR_ILLEGAL_INSTRUCTION` (715) on the B300, and the assembler's legality
table knows it.

## Q4: which idle cycles hide a conflict

C = `FFMA R, R28, R30, R32` (3 even reads), N = `NOP` stall a:

| cell | rows | own | queue(K=2) | measured |
|---|---|---:|---:|---:|
| `q4_c_s1y0` … `_s4` | C at stall 1, 3, 4 | 3, 3, 4 | 3, 3, 4 | **3, 3, 4** |
| `q4_eo_s2` | C, then 3 odd reads (stall 2) | 3.0 | 2.0 | **2.0** |
| `q4_nc_a_2` a=2,3,4,6,8 | N@a, C@2 (per 2 rows) | a+3 | a+2 | **a+2** |
| `q4_ncc_a` a=2,3,4,6 | N@a, C, C | a+6 | a+4 | **a+5** |
| `q4_nccc_a` a=4,6 | N@a, C, C, C | a+9 | a+6 | **a+8** |
| `q4_nc6_8` / `_12` | N@8/12, then six C | 26 / 30 | 23 / 27 | **25 / 29** |
| `p_fe4_c` / `p_fe8_c` | `FFMA R34, R34, R34`@4/8, C | | | **6 / 10** (hidden) |
| `p_c4_c` / `p_c6_c` | C@4, C@2 | | | **7 / 9** |
| `q4_cfe` | C, `FFMA R34, R34, R34` | 2.5 | 2.0 | **2.5** |
| `pv_ab` `pv_ac` `pv_bc` `pv_abc` | `FFMA` with a repeated even register, C, N@4 | | | **9** |
| `pv_xbc` `p_f2e_c_n` `pv_a/b/c_only` | two distinct / one even read, C, N@4 | | | **8** |
| `clr_mufu_n` vs `clr_none_n` | C, MUFU / NOP, C, C | | | **11 vs 10** |

### The overlap law (`prefetch1`)

One warp per SMSP. Rows are placed in program order.

1. **Reads.** After the reuse cache (Q2), each distinct GPR a row still reads
   costs one read in bank `reg % 2`. A register named by two source slots
   costs one read; named by all three it costs two. The source of `MUFU`,
   `POPC` and `I2F` is a *late* read.
2. **The early cycle is per bank.** Row i may read bank b in the cycle
   before it issues only if it has no reuse hit in bank b and names no
   bank-b register twice. A row that only sets `.reuse` flags may read
   early.
3. **Issue.** Row i issues at the smallest t >= t(i-1) + max(stall(i-1), 2)
   (+ carry) at which, per bank, its reads fit in the free port cycles of
   [t - 1, t + 1] (or [t, t + 1] without the early cycle). One read per
   bank per cycle, and cycles taken by earlier rows are gone. Reads take
   the earliest free cycles. A late read takes exactly t + 1.
4. **Overfull.** Only 64-bit operands can give a bank more reads than its
   window holds. The window then stretches, and the next row is held back
   by the overflow.
5. **IMAD.WIDE** issues as two passes 2 cycles apart. See "IMAD.WIDE" below.
6. **A row with bit 109 = 0** takes its own hits from the reuse cache like
   any row, and its yield clears the entries after its reads (Q2, and the
   bank-yield probe below).

So prefetch from previous cycles is real, but it is **one
cycle deep**. A conflict read hides in the cycle before issue only when that
bank's port is free in that cycle and the row has no hit and no repeated
register in that bank. Idle rows do not store reads for later rows.

The law explains two things that look odd in isolation:

- **A reuse hit often saves nothing.** A hit row reads its bank from issue
  on, so the cycle the hit freed is at the wrong end, and the next
  three-read row still stalls. Every set-C port cell, `q2_idle8`,
  `q2_nopgap`, `clr_none` and `y1_keep` measure flagged = unflagged. A hit
  pays only where the stream is port-bound: back-to-back three-read rows
  (`q2_A` 3.0 -> 2.0, `q2_x_*` 3.0 -> 2.5).
- **A repeated register blocks the next row's early read.** `FFMA R34, R34,
  R36` before a three-read row costs a cycle; `FFMA R31, R34, R36` does not
  (`pv_ab` 9 vs `pv_xbc` 8).

**Fit.** The simulator reproduces all 249 cells of the sets it was fitted on
(A, A2, B, C, C2). Dropping any one rule breaks cells:

| variant | cells wrong (of 249) |
|---|---:|
| the law | **0** |
| hit rows may read early | 57 |
| repeated-register rows may read early (merged) | 6 |
| every row may read early | 63 |
| no row reads early | 115 |
| early reads two cycles deep | 23 |
| a register named three times read once | 5 |
| late reads at t / at t + 2 | 3 / 6 |
| the pre-registered `own` / `queue(2)` (A, A2, B only: 121 cells) | 51 / 30 |

**Validation.** Three held-out rounds were each registered before their
dispatch, with cells chosen where the law and an alternative disagree, plus
random patterns. The per-bank early-read test was right on all 22 cells that
separate it from a per-row test, and the per-row test on none. Without
IMAD.WIDE the law was exact on 62 of 63 held-out cells. In all, the law
reproduces 376 of the 378 one-warp timing cells, and the 99 value probes
replay against its port map and reuse rules, with positive controls that move
one port or drop one rule and must then fail named probes.

## IMAD.WIDE

An `IMAD.WIDE` reads in two passes. The low pass reads A, B and both halves of the 64-bit addend C.
Duplicate 32-bit sources share a read, as on any row, while C.hi is a transaction of its own even
when it names the same register as a multiplicand (`q5_wide_o2` measures 5 cycles a row, where
merging C.hi with B would give 4). At t + 2 the high pass re-reads A and B from the file, without
an early cycle and around the reuse cache, and reads no C; with A = B it reads that register twice.
A following row cannot prefetch through the high pass. The rule applies on every SM and to the
`.U32` and `.X` forms; `IMAD.HI` is not split.

The SASS pane's bank cell counts the low pass alone. For `IMAD.WIDE R2, R11, 0x4, R2` that is
`1+2`, with no conflict colour, and its hover lists R2, R11 and R3, then the later R11 re-read.
When those re-reads hold up a following row, that row carries the colour, and its hover names the
earlier row and register. In the JSON reply, `bfe` and `bfo` report the low-pass counts, while `be`,
`bo` and the bank model's `reads` keep every transaction for timing consumers. The later reads also
stay explicit in the bank model's operand list and in the wide row's `rereads` hover facts
(`studio/kernelscope/src/lineinfo_split/pipebank.py`).

This rule was chosen among five candidates (C.hi absent or in the low pass, slots merged or
separate) by scoring each against stored IMAD.WIDE measurements from an RTX PRO 6000 study and the
B300 laps of this page. The chosen rule, C.hi in the low pass as its own slot with 32-bit slots
merged, matched 869 of 961 cells, the best of the five. Two limits stay visible rather than being
patched with a lookup table:

- With A = R0 and B = R1, a following FFMA with one even and two odd reads at t + 3 waits one
  more cycle on both chips, and with A = R1, B = R0 it does not. Serializing B one cycle after A
  cannot explain it, so a slot-order rule would need more constraints.
- Rows that carry `.reuse` are estimates (the law's `split_flagged`). Of the B300 cells `f_00` and
  `f_03`, `f_00` matches once a yield row's own hits are served, and `f_03` is still off by one
  cycle.

Both multi-warp models reserve issue cycles t + 1 and t + 2 for the wide warp; its later stall and
unit waits stay available to other warps. For eight repeats of
`[IMAD.WIDE @1, IADD3 @1, IADD3 @1, IADD3 @1]` between clock reads, the measured windows are 132 and
262 cycles at two and four warps per SMSP; model v1 predicts 130 and 260, and v2 130 and 258.

## Q5: what counts as a GPR bank read

| cell | row | measured | reading |
|---|---|---:|---|
| `q5_ur` | `FFMA R, R28, UR8, R30` | **2.0** | a UR is not a bank read |
| `q5_imm` | `FFMA R, R28, 2, R30` | **2.0** | immediates are not |
| `q5_rz` | `FFMA R, R29, RZ, R31` | **2.0** | RZ is not R255 |
| `q5_iaddx` | `IADD3.X R, PT, PT, R28, R30, R29, P2, !PT` | **2.0** | a predicate is not |
| `q5_dst_e` / `_o` | C with even / odd destinations | **3.0 / 3.0** | destinations never matter |
| `q5_eo_dst_e` / `_o` | even and odd rows alternating | **2.0 / 2.0** | |
| `q1_same2`, `p_c_dup2*` | a register in two slots | 2.0, 2.5 | **one read** |
| `q4_cfe`, `p_c_same3` | `FFMA R34, R34, R34` after C | **2.5** | **one read, a cycle late** (one read at its usual cycle gives 2.0; two reads give 2.5 too, but not a B200's 1.004 cycles a row on a stream of them) |
| `q5_ffma2_3` | `FFMA2` with three 64-bit pairs | **3.0** | a 64-bit operand = one read in each bank |
| `q5_wide_f` | `IMAD.WIDE.U32 R, R28, R29, R30` | **4.0** | two half-rows: floor 4 |
| `q5_wide_e` / `_o` | 3 even + 1 odd / 1 even + 3 odd | **5.0 / 5.0** | the second half re-reads A and B |
| `q5_wide_o2` | `IMAD.WIDE.U32 R, R29, R31, R30` | **5.0** | C.hi (R31) is NOT merged with the B source R31 |
| `q5_dfma_*` / `q5_dadd_2` | FP64 | **64 / 76** | the FP64 floor hides every conflict: not measurable |
| `p_stg_c`, `clr_stg*`, `pv_stg64` | `STG` before C | +1 / +1 / +4 | memory ops read the banks (data late); their issue cost is outside the law |

## Q6: two warps per SMSP

- **The ports are shared.** `q6_f3e` (C at stall 1, both warps) runs at
  **5.7** per warp, about 2 × 3; per-warp ports would give 3.0.
- **Pair cells.** The FADD cells in Q1 give 3.6 for two same-bank reads (not
  4.0: the warps' reads overlap somewhat) and 2.0-2.1 for split banks.
- **Entries.** Two warps running the same flagged body lose every hit
  (`q6_d1_s2` = `q6_d1n_s2`). Entries belong to one warp, so interleaved
  warps destroy each other's.
- **Spread.** Samples at two warps spread (`q6_f3e` min 5.3, max 6.3), so
  these are medians, not a law. The `prefetch1` rule is one-warp only.

## The bank-yield probe

Does a row with bit 109 = 0 still read its reuse hits from the file? One early
cell (`d_42`) suggested so by one cycle. This probe makes the two readings
differ by 60 cycles a lap.

One lap is 32 pairs of `FFMA E, a.y.reuse, a.w.reuse, E` at S1 (the setter,
which keeps issuing) and `FFMA O, a.y, a.w, O` at S2, S3 or S4 (the reader).
All three of the reader's sources are in the odd bank, so served it reads one
register from that bank, and read from the file three. The variants are the
setter with or without its flags, the reader with or without the yield, and a
control whose second source is even, which costs nothing either way. Each ran at
1, 4 and 12 (RTX PRO 6000) or 16 (B300) warps per scheduler, in two rounds.

Cycles a lap at one warp per scheduler, the two rounds' means, RTX PRO 6000 /
B300:

| Reader | Flags | S2 | S3 | S4 |
|---|---|---|---|---|
| yields | yes | 125.4 / 124.0 | 155.0 / 153.8 | 187.2 / 185.8 |
| yields | no | 185.8 / 184.4 | 186.8 / 185.7 | 218.8 / 217.7 |
| keeps issuing | yes | 122.9 / 121.4 | 154.7 / 153.5 | 187.2 / 185.4 |
| keeps issuing | no | 185.9 / 184.3 | 186.9 / 185.7 | 221.9 / 219.5 |
| yields, second source even | yes | 123.1 / 121.3 | 154.8 / 153.5 | 187.2 / 185.7 |

The flags save 60 cycles a lap at S2 on a yielding reader, against 63 on one
that keeps issuing, and 32 against 32 to 35 at S3 and S4. Read from the file,
the yielding reader would take as long as with no flags. The yield itself
costs nothing here from S2 up.

The saving does not vanish at S4, as one might expect from the reader's
longer stall. The setter issues one cycle before its reader and reads two odd
registers, so it takes the first cycles of the reader's read window. A reader
that reads three odd registers then loses one cycle whatever its own stall,
and the model gives the same 32 cycles a lap at S3 and S4. At S2 the next
setter's reads collide too, which makes 2 cycles a pair.

At 4 and 12 or 16 warps the per-warp numbers spread widely, but the flagged lap
is the same share of the unflagged one with and without the yield, 0.60 to 0.64
at S2, so the rule holds at every warp count measured. Q6 saw two warps
running one flagged body lose every hit (`q6_d1_s2`). Nothing here measures
why the two differ, but here the setter keeps issuing at S1, so its own warp
most likely issues the reader next, and no other warp's read comes between the
flag and its hit.

The shipped law times all 15 cells on both GPUs to the measured lap less the
timed loop's own rows (27 cycles on the RTX PRO 6000, 26 on the B300). With a
yielding row's hits read from the file, it misses the three flagged yielding
cells by about 32 to 61 cycles.

## What stays open

- **IMAD.WIDE rows that carry `.reuse`.** How the two passes share the cache is not settled
  (`f_03` is still off by one cycle), so the model marks those rows as estimates.
- **`d_42`'s extra cycle.** Both halves of the bit-109 rule are settled by the bank-yield probe, so
  this cell's 15th cycle has another cause, perhaps a yield row costing the next row its early
  read.
- **Two or more warps.** Shared ports and warp-tagged entries are seen, but there is no cycle law.
- **Memory-op issue cost** (`STG.E` +1, `STG.E.64` +4 at stall 2) and FP64 are outside this law.
- **Block entry**, what a branch target inherits, was not measured, and the law file lists it as
  `assumed`.
