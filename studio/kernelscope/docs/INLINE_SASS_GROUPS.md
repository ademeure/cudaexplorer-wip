# Register groups in inline SASS

This page explains how a `__sass__` block names registers wider than one unit: aligned groups of
two, four or eight registers in both the R file and the UR file. Groups are implemented, and
section 11 says where each part lives and where the build differs from the design. Groups of 16 to
256 R registers are not built (section 10).

## 1. The gap groups close

A `__sass__` block names scratch registers with virtual tokens (section 3 of
[INLINE_SASS.md](INLINE_SASS.md)). Before groups, the R file had `V`, `D` (aligned pair), `Q`
(aligned quad), `E` and `O`, but the UR file had only `UV` (one 32-bit register). So no block could
hold a uniform value wider than 32 bits. `LDCU.64`, `UMOV.64`, `UIMAD.WIDE`, the 64-bit uniform
source of `IADD.64`, `DFMA` and `DMUL`, and every TMA operand (`UTMALDG`, `UTMASTG`, `UTMAPF`,
`UTMAREDG`, `UBLKCP`) were refused, and the Atlas's inline copy refused them by name.

The allocator was also wrong where it did not refuse, because `vsass` read an operand's width only
from a text suffix (`.64`, `.128`):

- `LDCU.64 D0, c[0x0][0x358]` allocated `R4`, because `D` is an R-file class and nothing checked
  the operand's register file.
- `UTMALDG.2D [UV0], [UV4]` allocated `[UR0], [UR1]`, but the coordinate operand reads four
  registers (UR0 to UR3) and overlapped the second operand. bind's `read_illegal` check refused
  most such blocks, but a scratch register that happened to sit in the overlap was read silently.

## 2. Census of nvcc's own operands

The design rests on a census of native corpora. Every row was classified with the atlas's own
`sass_rw` instance, and each operand was re-spaced into its own register block so that a run is the
operand's own width. Alignment is the largest power of two that divides every base register nvcc
used for that operand.

On sm_120a (40,039,015 rows), the uniform operands wider than one register (`desc[..]` excluded,
since it is `desc[AUTO]`) are:

| Width | nvcc alignment | Rows | Main users |
|---|---|---|---|
| 2 | 2 | 705,924 | `IADD.64 R, R, UR` (204,396), `DFMA` (98,053), `LDCU.64` (61,752), `UIMAD.WIDE`, `UIADD3.64`, `ISETP .64`, `DMUL`, `MOV.64 R, UR`, `UMOV.64`, `SYNCS.EXCH.64`, `LDG [R.64+UR]`, TMA descriptors and smem addresses |
| 3 | 4 | 403 | `UTMASTG.2D`, `UTMALDG.1D`, `UTMAPF.L2.3D`, `UTMAREDG.2D` |
| 4 | 4 | 9,113 | `LDCU.128` (8,000), `UTMALDG.2D`, `UTMASTG.3D` |
| 5-7 | 8 | 1,947 | `UTMALDG.3D/4D/5D`, `UTMASTG.4D/5D`, `UTMAPF.L2.5D`, `UTMAREDG.4D/5D` |

Every base nvcc used is aligned to the next power of two at or above the width, with no exception
in 40 million rows. That is nvcc's practice, not a rule the disassembler enforces: when the census
was made, nvdisasm read `LDCU.64 UR11`, `LDCU.128 UR17` and `UTMALDG.4D [UR9], ...` as legal. What
silicon does with a misaligned base is not measured. Inline SASS always places groups aligned, so
the answer would change no placement, only what a raw-register block may be told.

On sm_120a no R-file operand is wider than four registers. Section 2.1 lists the other arches
(tcgen05 `LDTM` and `STTM`, and 256-bit memory operations).

### 2.1 Other arches

Uniform operands, rows by width and nvcc's alignment (`desc[..]` excluded):

| Arch | Rows | w2 (align 2) | w3 (align 4) | w4 (align 4) | w5-7 (align 8) |
|---|---|---|---|---|---|
| sm_90a | 50,035,270 | 293,036 | 183 | 23,808: HGMMA/QGMMA/IGMMA descriptors 21,750, UTMALDG, UTMAPF | 12,650 |
| sm_100a | 44,510,322 | 765,952: UTCHMMA/UTCQMMA descriptors 238,000+, SYNCS, DFMA | 814 | 11,334: LDCU.128 9,013 | 17,333 |
| sm_103a | 15,647,538 | 224,495 | 408 | 5,776 | 6,986 |
| sm_120a | 40,039,015 | 705,924 | 403 | 9,113 | 1,947 |

The only pair operands at odd bases are the index inside `c[bank][URn+imm]` (sm_90a `ULDC`: 1,931
of 4,495 rows; sm_120a `LDCU`: 43 of 118). The index is a 32-bit byte offset. `sass_rw`'s learned
tier reads two registers there, an over-read that is harmless for scheduling but wrong for sizing
a group (section 4).

R-file operands wider than a quad, the vector side:

| Arch | Instructions | Widths (registers) | nvcc alignment |
|---|---|---|---|
| sm_90a | HGMMA, QGMMA, IGMMA accumulators | 8 to about 176 (47,560 rows; 32 and 64 most common) | 4 or 8 where measurable |
| sm_100a | LDTM, STTM (tcgen05) | 8, 16, 32, 64, 128 (31,151 rows) | 4 |
| sm_103a | LDTM, STTM | 8-128 (9,898 rows) | 4 |
| sm_120a | none | | |

The census spaced R tokens 32 registers apart, so an accumulator wider than 32 can merge with the
next operand's block. The exact widths above 32 (and the few odd alignments there) are therefore
approximate. The widths up to 32 and the tcgen05 rows are exact.

So the vector side had a gap too: scratch stopped at a quad (`Q`) and a binder at 256 bits (8
registers), so no block could hold a wgmma accumulator or an `LDTM.x16` result. `LDG.E.128` and
the other 96-bit and 128-bit memory operations are covered by `Q`. Section 3 adds an R octet
(`X`). Groups of 16 to 256 registers are section 10.

## 3. Syntax

Uniform groups mirror the R-file groups exactly: the same member names, the same alignment, and the
same meaning of a group token in an operand. Under scratch syntax v2 (the section "Scratch syntax
v2" of [INLINE_SASS.md](INLINE_SASS.md)), each number names its own group, placed wherever it fits,
and a member is a suffix.

| Token | File | Size | Members |
|---|---|---|---|
| `UV<n>` | UR | 1 | none: one register |
| `UD<n>` | UR | aligned pair | `UD<n>` (= `.x`), `UD<n>.y` (or `.0 .1`) |
| `UQ<n>` | UR | aligned quad | `UQ<n>`, `.y`, `.z`, `.w` (or `.0` to `.3`) |
| `UX<n>` | UR | aligned octet | `UX<n>`, `.1` to `.7` (`.x .y .z .w` for 0 to 3) |
| `X<n>` | R | aligned octet | `X<n>`, `.1` to `.7` (`.x .y .z .w` for 0 to 3) |

As with `D` and `Q`, a group token in an operand names the group's first register. A bare name is
the whole group, its base register for a wide operand, and members are single 32-bit elements. The
operand's width decides how many members it touches, and it must start on a member aligned to that
width. A member token read or written alone is one register (`UMOV UD0.y, 0x0`). In the SASS
editor's vsass text, `.vreg` declarations accept the new classes (`.vreg lo, hi = UD2` names `UD2`
and `UD2.y`). `__sass__` blocks have no `.vreg` and use the tokens directly. Before scratch syntax
v2 the number was a flat member index, so `UD1` was the high half of `UD0`. The allocator still
uses that flat numbering internally, and the member arithmetic below (`UD(2k+1)`) is written in it.

One class table (name, register file, group size), `vsass.VREG_CLASSES` in
`studio/kerneltools/python/kerneltools/vsass.py`, replaces the lists that were hard-coded in the
Python modules and the JavaScript (`sasslang.js`, `sasseditor.js`, `atlas.js`, `inline_copy.js`).

Examples:

```
LDCU.64 UD0, c[0x0][0x380]          // a 64-bit parameter into a uniform pair
UTMALDG.4D [UX0], [UD4], desc[AUTO] // 4D coordinates: 6 registers of one octet
LDCU.128 UQ1, c[0x3][URZ]            // a second quad
R2UR UD1.x, $p.0                     // copy-in: one R2UR per unit (no R2UR.64)
R2UR UD1.y, $p.1
MOV.64 D0, UD1                      // copy-out: MOV/MOV.64 R, UR
```

## 4. Widths come from sass_rw

An operand's width is the larger of its text suffix's width and what `sass_rw.classify` says the
operand reads or writes, with the row re-spaced (every register token on its own aligned block,
placed so that the widest operand cannot reach the next one). Taking the larger keeps every row
that worked under the suffix rule working, and it fixes the rows where the suffix under-claims,
which used to clobber silently: `CS2R V0, SR_CLOCKLO` writes R0:R1 (R1 is the stack pointer),
`SYNCS.ARRIVE.TRANS64`, `DMMA`, the `.F32x2` FP32 pairs, `MOVM`, and the x4 atomics. The
classifier is the target arch's own (learned and synth tiers). Its caller passes it into
`vsass.allocate` as a width function bound to that arch and holds it under the caller's model lock
(regflow_edge's tier contract). With no width function, allocation keeps the suffix rule. For each
virtual token in an operand:

1. The token's file must match the operand's file. `sass_rw` does not know register files
   (`LDCU.64 R32, c[..]` classifies as an R write), so the file comes from the schema's operand
   kinds for the opcode's variants. Where every variant agrees (a UR operand, an R operand), a
   token of the other file refuses `register_file_mismatch`. Where variants differ, the
   assembler's own refusal after placement is the check.
2. The width `w` must fit the token's group: 1 for `V`, `UV`, `E` and `O`, up to 2 for a `D` or
   `UD` member, up to 4 for `Q` and `UQ`, and up to 8 for `X` and `UX`. A wider operand refuses
   `group_too_narrow`, naming the width and the class that fits.
3. The token must be a member aligned to the next power of two at or above `w` (2, 4 or 8) inside
   its group, or it refuses `group_misaligned`.
4. A row that `sass_rw` cannot classify (unknown or guessed) refuses `unknown_operand_width`. There
   is no fallback to the suffix.
5. The index register inside `c[bank][URn+imm]` is one register. nvcc puts it at odd bases
   (section 2.1), and it is a 32-bit byte offset. The learned tier reads two there (sm_100a, 7,679
   census rows), and so do bind's ownership and definite-assignment checks, which read the same
   sets. Section 11 says how the build handles it.

This also closes the two defects in section 1.

## 5. Allocation

- A group is one allocation unit, placed at a base aligned to its size (2, 4, 8), like `D` and `Q`.
  In the UR file, larger groups are placed first (octets, quads, pairs, then singles), small units
  avoid free aligned octets, and the `desc[AUTO]` pair is chosen in the same pass rather than
  before it. First-fit from UR0 in first-use order would fragment the file: with UR8 to UR15, UR20
  and UR21 free, a single on UR8 leaves no octet. The whole group is reserved even when an operand
  touches fewer members (a 4D coordinate operand reads 6 of its octet's 8), because nvcc never
  places such an operand elsewhere. Reserving the spare members is the conservative choice.
- UR placement uses the region's free UR set (regflow, section 5 of
  [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md)), within the arch's ceiling
  (`vsass.ur_limit`, from `rsi_core.arches.ur_max_index`). The range is UR0 to UR79 on sm_100a,
  sm_103a and sm_120a, and UR0 to UR62 elsewhere.
- Liveness is the existing rule: a group lives from its first member's first reference to its last
  member's last reference, and a group touching a loop is reserved across it. TMA and the other
  token operations read their UR sources late, after issue. The scheduler places a read barrier on
  the TMA and makes the next overwrite of any member wait on it (`barriers.py` in sass-isa's
  scheduler). bind's asynchronous hold is only a placement preference and falls back without it
  under pressure, so the wait is the correctness mechanism, and the proof checks it in the final
  cubin, including an overwrite in the CUDA code after the block.
- The UR file does not grow and never spills. When the placement finds no aligned free block of
  the group's size, the block refuses `uniform_pressure` (its own code, not bind's generic
  `scratch_pool_dry`), naming the group, its size and alignment, and the free UR units at that row
  (for example "UX0 needs 8 aligned uniform registers; free under this placement: UR2, UR3,
  UR9-UR14"). The allocator does not search every placement, so the refusal says what the chosen
  placement left, not that no placement exists.
- bind's probe windows for UR (8-unit windows at bases 56 down to 0) are spaced so that an octet's
  read cannot spill into the next window, and they avoid every unit the row touches
  (`_touched_idx`), not only the named ones.

## 6. Copy-in and copy-out

- In: `R2UR UDVk, $x.0` and `R2UR UDVk.y, $x.1`, one per unit (only 32-bit `R2UR` exists), or a
  uniform load (`LDCU`, `ULDC`, `UMOV`). Binders reach a block through the marker's store and load,
  in R registers in practice. Uniform binder units are supported too (section 11).
- Out: `MOV R, UR` per unit, or `MOV.64 DVk, UDVk` on sm_120a only (only its schema has the 64-bit
  form, as with `UMOV.64`), then write the binder.
- Definite assignment (contract D21) covers group members the same way as `D` and `Q` members: a
  read on a path that skips the write refuses.

## 7. The Atlas

The Atlas's inline copy (`inline_copy.js`) accepts uniform operands wider than one register. An
operand of width `w` maps to a scratch group of the smallest class that fits (`UD` for 2, `UQ` for
3 or 4, `UX` for 5 to 8, and `X` for an R operand of 5 to 8). The mapping works on physical member
ranges, not printed spellings. In `UIMAD.WIDE.U32.X UR6, UR7, UR25, UR8, UP0` the destination pair
UR6:UR7 contains the separately printed UR7, so both must map into one group. Widths come from
classifying the copied row's own head and operand text, because the viewer's form-sample `rwops`
ignore operand modifiers and immediate-dependent widths such as masked `.256` loads. An unknown or
guessed classification refuses the copy. `desc[URn]` still becomes `desc[AUTO]`. Counting adjacent
registers instead would merge two operands (`UBLKRED [UR6], [UR4], UR5` counts a 3-register read
at UR4) and would refuse `ULDC.64 UR32, c[0x0][UR25+0x210]` because of the index over-read
(section 4, rule 5).

## 8. Proof

1. Unit tests per rule in sections 4 and 5. They include the two defects of section 1, `CS2R V0`,
   an octet under UR pressure after a fragmenting single, and a group in a loop.
2. A GPU proof on sm_120a (section 11 gives the result):
   - `LDCU.64 UD0, c[0x0][<param>]` copied from a corpus kernel, with the slot checked against the
     target kernel's own parameter layout. Its pair is consumed (both halves written out), with
     varied inputs.
   - `UTMALDG` copied from a corpus kernel without a cache-policy hint (`desc[AUTO]` drops one).
     The tensor map is bound through a launch plan (`__grid_constant__`, x 16-byte aligned), and
     CUDA does the mbarrier init, fence, expect_tx and a bounded try_wait with a timeout flag. One
     warp issues. The shared and mbarrier addresses are binders copied in with R2UR. The data is
     asymmetric, and the box is non-square and partly out of bounds. The cases are 2D, 4D (members
     past a quad) and a loop.
   - The result is compared bitwise with the nvcc `cp.async.bulk.tensor` kernel and a
     host-computed tile. As a positive control, a copy with two members swapped must fail.
   - The final patched cubin is checked independently for aligned bases and for the read wait
     before the next overwrite of any member.
3. Not yet run: assembler round trips of the copied rows on sm_90a, sm_100a and sm_103a (text to
   word to nvdisasm to text) through the allocated registers, and a silicon probe of what a
   misaligned `LDCU.64` or `LDCU.128` base does (faults, aligns down, or works).

## 9. Files

- `studio/kerneltools/python/kerneltools/vsass.py`: the class table, group placement and the
  pressure refusal.
- `studio/kerneltools/python/kerneltools/vsass_widths.py`, re-exported as `inline_sass/widths.py`:
  the width function.
- sass-isa's `tools/stall/sass_rw.py`: the operand read and write classifier.
- `inline_sass/syntax.py`: the token grammar.
- `inline_sass/bind.py`, `bind_core.py` and `bind_checks.py`: probe windows, the refusal routes,
  definite assignment and the file checks for the new classes.
- `serve/textedit.py`: the SASS editor's use of the same model.
- sass-isa's `tools/isa_atlas.py` (per-row classification for the copy) and the viewer's
  `inline_copy.js` and `atlas.js`.
- KernelScope's `webui/sasslang.js` and `webui/sasseditor.js`: tokens and the vsass hint.

## 10. Not built: groups of 16 to 256 R registers

wgmma accumulators (sm_90a, up to 176 registers) and tcgen05 `LDTM` and `STTM` (sm_100a and
sm_103a, up to 128) need groups far wider than an octet. Token classes do not scale to that, so the
proposal is a declaration: `.vgroup acc R 64` would reserve a 64-register group aligned to 8 (the
widest alignment nvcc uses for them), with `acc` naming its base in an operand and `acc.k` one
member, under the same width, liveness and pressure rules as sections 4 and 5. A binder wider than
256 bits (a C array bound as an accumulator) is the other half. Both need their own census of
alignment per instruction and a pressure story (a 128-register group in a live kernel rarely
fits), so they are proposed, not built.

## 11. Implementation notes

Where the build follows the sections above, this says where it lives, and where it differs, why.

- **Class table** (section 3): `vsass.VREG_CLASSES`. Python derives every list from it. The
  JavaScript copies (`sasslang.js`, `sasseditor.js`, `inline_copy.js`, `atlas.js`) and
  `isa_atlas.py` carry copies of it.
- **Widths** (section 4): `width_fn(arch)` re-spaces the row (R tokens 32 apart; UR tokens 16 apart
  up to four, 8 apart up to eight) and measures each token's block in `sass_rw.classify`. Rule 1
  aligns the printed operands to every schema variant's printable kinds (the atlas's own fit,
  ported). A register slot, or a template's register taken one to one, gives the file. It refuses
  only when every aligning variant takes the other file; otherwise the assembler decides after
  placement. Rule 5 is `classify_fixed`, a marked workaround. It proves the over-read with a probe
  (the index moved to a far unit) before dropping `URn+1`, so a unit that another operand really
  reads stays. It applies to `c[..][..]` and `cx[..][..]` indices and never to the `cx[URn]` handle,
  which nvdisasm `-plr` reads as a pair.
- **The SASS editor** gets the same model (`serve/textedit.py`), not only bind. The editor never
  escalates a width refusal to precise or grow.
- **Placement** (section 5): octets, quads, pairs, then singles in the UR file, even under reuse
  ordering. A unit narrower than an octet avoids a fully free aligned octet when it can. Because
  every octet of a call is placed first, this changes nothing inside one call. What it does change
  is that in a mostly free file (the SASS editor's whole kernel), pairs and singles go to a partial
  octet at the top of the file when there is one: UR56 to UR62 on an arch whose ceiling is UR62. On
  sm_100a, sm_103a and sm_120a the file is UR0 to UR79, ten whole octets, so nothing is left at the
  top and they take the lowest free registers (UQ0 at UR0 to UR3, then pairs and singles above it).
  Either placement is harmless. The `desc[AUTO]` pair is a virtual `UD` pair in the same pass, held
  to the block's end. It is refused `scratch_pool_dry` only when the region has no even pair at
  all.
- **Uniform binders stay supported**, which differs from section 6's first plan of a named
  refusal. The matcher accepts UR binder units, and the tests bind them (UR release timeline, UMOV
  entry copies, the UR write probes, a sunk `LDCU.64 UR` input load). No case was found where they
  are unsafe with groups: their units leave the pool, and the ownership checks judge wide operands
  through them. One gap is open: a wide uniform operand through a binder at a misaligned base is
  not alignment-checked, because binders are nvcc's registers and what silicon does there is not
  measured.
- **TMA's late read**: a test patches a copied `UTMALDG` for sm_120a and checks the final cubin.
  The row carries a read scoreboard, and an overwrite in the block of a register it reads waits on
  it. Under `if (threadIdx.x == 0)`, nvcc's code after the block writes none of those registers,
  because the binder keeps a block under a branch that may split the warp off every uniform
  register that code uses. In a one-thread kernel after an early return no such hold applies. With
  scratch groups no overwrite comes out there (the groups sit at UR0 to UR3 and UR56 to UR57, and
  nvcc's code writes from UR4 up), so the raw-pair test names UR8 and UR9 for the tensor map.
  Those registers are free at the block, so the binder admits them without force. nvcc's own
  `LDCU.64 UR8` after the block then overwrites them, and the test proves that row waits on the
  TMA's read scoreboard. That is the wait after the block, proved on real rows. The three
  after-the-block tests prove the checker with a positive control: a writer aimed at a TMA
  register, with its waits cleared.
- **The Atlas** (section 7): `isa_atlas.classify_row` and `GET /api/atlas_rw` (`atlas-rw@1`) read
  the copied row's own text. `InlineCopy.format` takes that reading as `pick.rowRw` and maps
  physical member ranges into groups. Its refusals are `group_misaligned` (nvcc's own row has a
  wide uniform operand at a base its width does not divide) and `unknown_operand_width` (no
  reading, or a guess). While the reading is on the way, the copy bar copies nothing.
- **GPU proof** (section 8, item 2): it ran on an RTX PRO 6000 (sm_120a) through the KernelBox MCP
  batch path. The fixture copies nvcc's own rows of its reference kernels: `UTMALDG.4D [UR8],
  [UR6]`, the two `LDCU.64` loads of its coordinates, the `LDCU.64` of the tensor map's address,
  and `LDCU.64` of a 64-bit parameter. They are written as `UX0` (smem, mbarrier, c0 to c3) and
  `UD0`.
  - The patched rows land on UR8 (octet) and UR0 (pair), where nvcc used UR8 and UR6. Outside the
    control bits, each word differs from nvcc's only in its register field.
  - The 4D box is 4 x 2 x 2 x 2 over a 16 x 4 x 3 x 2 tensor, bound by the launch plan's tensor-map
    row, with y and w partly out of bounds. The copy equals nvcc's kernel bit for bit and the host
    tile. The `LDCU.64` copy equals nvcc's for two asymmetric values.
  - Swapping two members (the positive controls) changes both outputs.
  - Two setup findings: TMA's inner coordinate must be a multiple of 16 bytes (x = 14 faulted in
    nvcc's own kernel too), and `.shared::cluster` makes nvcc emit a CALL (a CTA-rank slow path)
    that inline SASS refused when the proof ran, so the fixture uses `.shared::cta`.
