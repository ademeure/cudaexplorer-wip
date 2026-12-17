# Inline SASS: user guide

A `__sass__` block lets you write SASS by hand inside a CUDA kernel, and the tool binds your registers.
This guide is for kernel authors. The short reference, with every word a block takes and every refusal
code, is the web UI's inline SASS reference page (`webui/sassref.html`, built from
`inline_sass/reference.py`). Agents read the same text from `GET /api/inline_sass_reference.txt`, or over
MCP in two help topics: the words in `help {topic: "inline_sass_reference"}` and the refusal codes in
`help {topic: "inline_sass_refusals"}`. The implementation contract, with every decision (D1 to D25) and
section number the code cites, is [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md).

To see what one instruction does on Blackwell, start from the **Inline SASS playground** template (the
header's **+ New**, Alt+N). It holds a `__sass__` block with edge-case floats, integer bit patterns, a
global and a shared address already bound, and one labelled result slot per line. Add a line, build, run,
and read the slot in Execution > Overview. Its values come from its launch plan, so trying another input
needs no rebuild. See [CATALOG.md](CATALOG.md#the-inline-sass-playground).

## 1. What `__sass__` does

A `__sass__` block holds real SASS lines. You name the CUDA variables it reads and writes, and the tool
finds the physical register holding each one, assembles your lines with those registers and patches them
into the cubin.

```cuda
float x;
__sass__(out(x), in(y), in(z)) {
    FADD $x, $z, $y
    FMUL $x, $x, $x
}
```

The build has five steps. It replaces the block with **marker** loads and stores, **compiles**, **matches**
each marker back to a register, **patches** your lines over the marker code, and **verifies** the bytes
against the nvdisasm oracle. A step that cannot prove its result refuses, so nothing is guessed. The
compile of the marker code is called the **marker twin**: it is not runnable on its own, and the build that
counts is the patch on top of it.

## 2. Binders

```
__sass__( binder , binder , ... ) { sass-lines }
binder := role width? "(" name ( "=" expr )? ")"
        | role ( width | _x128 )? "(" name "[" length? "]" ( "=" expr )? ")"    // an array, §26
        | role width? "_array" "(" count "," name ")"                          // the array name[count]
role   := in | out | inout
width  := _32 | _64 | _128 | _2x32 | _4x32 | _2x128
count  := the array's length, a constant expression: a number, a macro or a constexpr
```

| Form | Meaning |
|---|---|
| `in(x)` / `out(x)` / `inout(x)` | reads `x` (and must not write it) / must write every unit / reads and may write |
| `inout(x = lvalue)` | declares `x`, reads the lvalue into it, and writes it back after the block |
| `out(x = lvalue)` | declares `x` and writes it back after the block; nothing is read in |
| `in(x = expr)` | declares `x` from any expression (an rvalue is fine), with no write-back |
| `in_128_array(4, rows)` | the C++ array `rows[4]`, with its count first: the same binder as `in_128(rows[4])` (§26), in any role and width |

The `inout` and `out` expression is evaluated once, through a reference. Width suffixes are compile-time
`static_assert`s (`_32` is 4 bytes, `_64` and `_2x32` are 8, `_128` and `_4x32` are 16, `_2x128` is 32).
Without one, the width comes from `sizeof`. A 256-bit binder is two 128-bit halves, `$w.lo` and `$w.hi`
(also `$w.q0` and `$w.q1`).

**`_array` binders.** `role width? _array(N, name)` binds the C++ array `name[N]`, with its count written
first. It is another spelling of the array binder `role width? (name[N])`, so everything in §26 holds for
it: `out_128_array(4, c)` binds `float4 c[4]` exactly as `out_128(c[4])` does, a row names an element with a
literal index (`$c[0]` to `$c[3]`), and `$c[2].x` is one unit of an element. The compile refuses with "c
does not have the number of elements the count says" unless `c` has exactly N elements. An `_array` binder
takes no `= expr` and no brackets, and there is no `_x128_array`; write `in(v[N] = p)` or `in_x128(v[N])`
for those. It never binds separate variables: a row that writes `$c0` refuses and says to declare `c` as an
array and write `$c[0]`. A kernel that really has separate variables gives each its own binder,
`out_128(c0), out_128(c1)`.

```cuda
float4 c[4];
__sass__( in_64(p), out_128_array(4, c) ) {     // the same as out_128(c[4])
    LDG.E.128 $c[0], desc[AUTO][$p.64]
    LDG.E.128 $c[1], desc[AUTO][$p.64+0x10]
    LDG.E.128 $c[2], desc[AUTO][$p.64+0x20]
    LDG.E.128 $c[3], desc[AUTO][$p.64+0x30]
}
```

Pass kernel pointers with `in_64(pointer)`. A literal `LDC` or `LDCU` that ptxas sinks into the marker loop
is kept before the body when it alone defines input registers.

## 3. Block operands

| Operand | Meaning |
|---|---|
| `$x` | the bound register, only where the operand is exactly the binder's width |
| `$x.0`..`$x.7`, `$x.x/.y/.z/.w` | one 32-bit part, never a wider one; the letters are aliases of parts 0 to 3 |
| `$x.d0`..`$x.d3`, `$x.dx/.dy/.dz/.dw` | a 64-bit part of a 128-bit or 256-bit binder |
| `$w.q0`, `$w.q1` | a 128-bit part of a 256-bit binder |
| `$x.lo`, `$x.hi` | the bottom and top halves of the binder's width (32, 64 or 128 bits each) |
| `!x`, `!x.0` (also `!$x`) | the same register, plus a last-use claim |
| `$x.reuse`, `R4.reuse`, `$x.r`, `R4.r` | the same register, with its operand reuse flag set; `.r` is the short spelling |
| `V0`, `E0`, `O0` | R scratch: one 32-bit register (any, even, odd) |
| `D0`, `Q0`, `X0` | an R scratch group: an aligned pair, quad or octet; bare only where the operand is the group's width |
| `Q0.y`, `Q0.3`, `D0.y`, `X0.5` | one 32-bit member of a group: `.x .y .z .w` or `.0`..`.7` |
| `Q0.d1`, `X0.dz`, `X0.q1`, `Q0.hi` | a 64-bit part, a 128-bit part, or a half of the group's width, as on a binder |
| `UV0`, `UD0`, `UQ0`, `UX0`, `UQ0.y` | uniform (UR) scratch: 32-bit, aligned pair, quad, octet, and their members |
| `VP0`, `UVP0` | scratch predicates |
| `D_address`, `V-tmp`, `Qe4m3.y`, `VPdone` | named scratch: the class, then a name in place of the number (below) |
| `R42`, `UR9`, `P3`, `UP2` | a raw physical register or predicate |
| `desc[AUTO]` | the function's global-memory descriptor |
| `[$addr.64+0x8]` | normal SASS address spelling; `$addr` resolves first |

**Widths.** A reference, binder or scratch, must be exactly as wide as its operand, or the block refuses
with `width_mismatch`, naming both widths and what to type, for example: `$a is 64 bits but FMUL reads 32:
write $a.x or $a.0 (low half), or $a.y or $a.1 (high half), or use DMUL.` `V0`, `D0`, `Q0` and `X0` are
separate registers, never parts of each other, so a message that offers another scratch register says so.
A 128-bit binder goes bare only into a whole 128-bit operand, as in `STG.E.128`. An operand of 3, 5, 6 or 7
registers has no group of its own, so the smallest group that holds it stands bare there. Force lets a
mismatch through (§20). The ISA Atlas's operand editor gives the same sentences, from
`sass-isa/viewer/width_words.js`, a browser copy of the Python wording.

**Last use.** Bound R and UR inputs that are dead after the block join the scratch pool after their last
use (aliases, implicit wide operands and loop back edges included). `!x` asserts it explicitly. The tool
verifies that no other binder shares the unit (two equal `in` values may share one register), that it is
not live after the block, and that it is not `RZ` or `URZ`. A failed check is a named refusal. A `!` on a
unit that still owes a write-back refuses, and so does reading `x` after `!x`.

**Reuse flag.** `.reuse` after a register, a binder reference or one of its parts sets the operand's reuse
flag, as nvdisasm prints it: the next read of the same register in the same slot may take the value from the
operand cache. `.r` is a shorter spelling of the same flag (`$a.r`, `R4.r`, `$q.w.r`, `|R4|.r`), and it
stands right after its operand with no space before the dot, only in a `__sass__` row. Your source keeps the
spelling you wrote. What the build prints says `.reuse`: the SASS listing, a refusal that quotes the row,
and the flags the build cleared because a later read could have taken a stale value
(`sched.reuse_cleared`).

**Scratch.** One name is one physical register in the whole block. A scratch name holds its register only
on the rows where it is live on the block's control-flow graph, so two names that are never live on the same
row may share one register, and so may the names of two branch arms that do not rejoin. A group touching a
loop stays reserved across it, and so does one that is live across a step placed out of line. D and Q
groups keep all their members while any member is live. Only a block with a loop that has no fit that way
reuses a register inside the loop, by its liveness there, and its report then carries `scratch_loop_reuse`.
Pending asynchronous operands stay reserved until their wait along the control flow, as a preference that is
dropped where the pool is too small; a row may then reuse the register of a value that is still being
stored, and the scheduler adds the wait that row needs. Liveness-based binding never raises the block's
register count: where it would need one more register, the block is bound the older way, with each group
held from its first reference to its last.

**Groups.** `D`, `Q`, `X` and their uniform twins `UD`, `UQ`, `UX` name an aligned run of 2, 4 or 8
registers. Each number is its own group (`Q0` and `Q1` are two quads), placed on a base divisible by its
size wherever it fits. A member is the group name plus `.x .y .z .w` or `.0`..`.7` (`Q0.y`, `X0.5`); the
bare name is the base. In an operand, a group token names the operand's first register. The operand's width
decides how many members it touches, and it must start on a member aligned to that width (`LDG.E.128 Q0`,
`LDG.E.64 Q0.d1`, but not `LDG.E.64 Q0.y`). A member read or written alone is one register
(`UMOV UD0.y, 0x0`). The width comes from the arch's own read/write model, not from the text suffix
([INLINE_SASS_GROUPS.md](INLINE_SASS_GROUPS.md) §4):

```
LDCU.64 UD0, c[0x0][0x380]           // a 64-bit parameter into a uniform pair
R2UR UQ0.x, $smem                    // copy-in: one R2UR per unit
R2UR UQ0.y, $mbar
R2UR UQ0.z, $x0
R2UR UQ0.w, $y0
R2UR UD1.x, $tmap.0                  // a second pair
R2UR UD1.y, $tmap.1
UTMALDG.2D [UQ0], [UD1]              // coordinates: 4 registers of one quad
UTMALDG.4D [UX0], [UD2]              // 4D: 6 registers of one octet
MOV.64 D0, UD0                       // copy-out: MOV per unit, or MOV.64 R, UR (sm_120a only)
```

`CS2R V0, SR_CLOCKLO` refuses (`width_mismatch`: it writes a pair, so use a 64-bit scratch register such as
`D0`), `LDCU.64 D0, ...` refuses (`register_file_mismatch`: LDCU writes the UR file, so use `UD0`), and
`LDCU.64 UD0.y, ...` refuses (`width_mismatch`). A row the read/write model cannot read refuses
`unknown_operand_width`, which force lets a binder through with its registers as written. There is no
`R2UR.64`: copy a 64-bit binder in with one `R2UR` per unit, or load it with `LDCU`, `ULDC` or `UMOV`.

### Scratch syntax v2

The spelling above is scratch syntax 2. The server reports `scratch_syntax: 2` in the `inline_sass` status
capability and in every `inline_sass` reply. The rules:

- `Dn`, `Qn`, `Xn`, `UDn`, `UQn` and `UXn` are independent groups: `n` numbers groups of that class, not
  registers, so `Q1` is a second quad.
- Members are `.x .y .z .w` or `.0 .1 .2 .3` on a quad, `.x .y` or `.0 .1` on a pair, and `.0`..`.7` (and
  `.x .y .z .w` for 0 to 3) on an octet.
- A bare group name is the whole group, so a 64-bit or 128-bit operand starts at its base
  (`LDG.E.128 Q0`). Use members for single registers (`IADD3 $o, Q0.y, Q0.w, RZ`).
- `V0`, `E0`, `O0` and `UV0` are independent single registers. They never alias a group member.
- A member suffix on a one-register class (`V0.x`), or one out of range for the group (`D0.z`, `Q0.4`),
  refuses `scratch_unit_access`.

**Migrating a v1 block.** In v1 the number was a 32-bit member of one flat pool (`Q1` was the second
register of the quad `Q0`). An old token `CLSk` of a class with `s` members becomes `CLS(k/s)` when
`k % s == 0`, else `CLS(k/s).m`: old `D4` is `D2`, `D5` is `D2.y`, `Q1` is `Q0.y`, `Q8` is `Q2`, `UD4` is
`UD2`, and `UX3` is `UX0.3`. `V`, `E`, `O` and `UV` do not change. Names like `Q4` or `D2` parse in both
versions but mean a different group, so a v1 block can bind without a syntax error and still refuse later:
a group read before it is written (`scratch_read_before_write`) names the old meaning in its message, and a
request whose blocks use any group token carries a warning that names them.

**Uniform pressure.** The UR file has 80 allocatable registers (UR0 to UR79) on sm_100a, sm_103a and
sm_120a, and 63 (UR0 to UR62) on every other arch (`rsi_core.arches.ur_max_index`). It never grows or
spills. Wider groups are placed first, and a block whose uniform groups find no aligned free block refuses
`uniform_pressure`, naming the group, its size and what that placement left free. TMA and the other token
operations read their uniform sources late, after issue, so the scheduler puts a read scoreboard on the row
and makes the next write of any member wait on it, in the block and after it.

**A dry pool's reply.** A `scratch_pool_dry` refusal (R, P or UP) or `uniform_pressure` refusal (UR)
carries a structured `detail.detail`: the `class`, the `name` it stopped at, what it `needs`, what is `free`
to the block at the refusal's `line`, what is `live_across`, and `anywhere`, which says whether bind
succeeded when nothing outside the block was held. R and UR refusals add `held` (by the author's other names
while `name` is live), `binders`, `alone` and `split` (whether splitting names into narrower classes would
place it), and R refusals add `regcount` and `grow`. The serve (`serve/inline_sass_errors.py:_dry_reason`)
picks the suggested route from what is live at `name`: a split, fewer names live at once, growth only where
bind saw a grown allocation place `name`, or a move of the block only where `anywhere` is true. It never
suggests `!x`, because a bound input dead after the block already joins the pool at its last use.

**Raw registers** are allowed only where liveness proves them free, or above the declared count, which then
grows (reported, and never past the limit).

**Rows that read every register.** regflow counts some rows as reading every register: a CALL it cannot
summarise, a row it cannot parse, and a row that uses a register while regflow does not know exactly which
registers it reads and writes. `RZ`, `URZ`, `PT` and `UPT` do not count. At a block that can reach such a
row, every register that some path to it does not write looks live, those at or above the declared count
too, so growth can find no room. A dry pool's refusal names that row (`bind_raw._fence_note`).

**`desc[AUTO]`** reuses the descriptor the function already uses only when its 64-bit load dominates the
block, nothing redefines it in between, and it loads the arch's default slot. Otherwise the tool loads its
own copy from that slot into a free even uniform pair, placed with the block's uniform scratch groups and
held to the block's end. On sm_80 and sm_89 the text never prints the descriptor; see §22.

### Named scratch registers

A scratch register may take a name where it takes a number: `D_address`, `V-tmp`, `Qe4m3` and `VPdone` are
a pair, a single register, a quad and a predicate, and `Qe4m3.y` is the quad's second register. The name
starts right after the class with a lowercase letter, `_` or `-`, and goes on with letters, digits, `_` and
`-`, so `VP0` stays predicate 0 and `QNAN` stays an immediate. A name is one register wherever it is
written, and one name under two classes is two registers, as `D1` and `Q1` are. A `-` followed by a digit
ends a name, so `[D_addr-0x10]` is `D_addr` minus `0x10`, while `V-tmp` is one name. `!Dsize` stays the
last use of the binder `Dsize`, and `#Dsize` stays a `[sass_defines]` value
([PLAN_DEFINES.md](PLAN_DEFINES.md)). `!VPx` negates the predicate `VPx`, except in an operand when a binder
of the block is named `VPx`; a guard's `@!VPx` always negates the predicate. Renaming a register can change
which physical register it gets, as renumbering does, but never what the block computes. The SASS editor's
vsass text has the same rule ([VSASS.md](VSASS.md), "Names").

## 4. Options

Options sit in the binder list:

- `sched(nvidia_mimicry)` (the default), `sched(conservative)`, `sched(exact)`, or the opt-ins
  `sched(nvidia_mimicry+rows)` and `sched(hardware)` (§7). The old names `exact_safe` and `unsafe_measured`
  still work.
- `fence` puts `membar.cta` at both ends of the marker code. Fences are off by default, because the ordering
  contract is dataflow through the binders. Use one only when the block's memory work must be ordered
  against nearby memory work it has no data link to. A block with an `EXIT` is fenced for you (§9). The
  fence is deleted with the marker code and costs nothing at run time.
- `force` (§20), `no_ldgsts_guard` (§21), `arch(...)` and `clobber(...)` (§19), `cycles(t)` and
  `print_cycles("text")` (§23).

## 5. Control spans

Scheduling is automatic. You can pin any line with a span, at its start or before the `;` (normalized to
the start):

```
{S<0-15> [Y] W<0-5|-> R<0-5|-> B<list|->}      FADD $x, $x, $y {S1 W- R- B-}
```

`S` is the stall count, or `S-` to leave it to the scheduler (below), and it is mandatory. `Y` lets the warp
yield. `W` and `R` are the write and read scoreboards, and `B` lists the scoreboards to wait on. Once the
span writes any of the three, an omitted one is `-`. Stalls 0 and 12 to 15 need `Y`, and stall 0 is legal
only on `NOP`. A stall count a span writes is never changed by the scheduler, in any tier, although its wait
mask can gain a wait the hardware needs (§7). Unpinned lines and the stall of an `S-` line are filled. Range
errors (`S99`, `B6`) refuse and never wrap.

**Stalls only.** A span with only a stall and an optional yield, such as `{S4}` or `{S13 Y}`, keeps the
stall and yield exact while the scheduler assigns barriers and waits. The fill puts no NOP pad after such a
row, and a floor its stall cannot meet gets the same refusal, warnings and `force` as a full span. There is
one exception: where the next row waits on a scoreboard the row sets, its S1 ships as S2, because a
scoreboard shows only about 2 cycles after issue (`sassedit/sched.py` `_stall_only_set_to_wait`). A span
that writes W, R or B gets no such exception, and there the pair refuses. To test a one-cycle wait on that
pair, build the setter with S2 and change only the stall in the built cubin with
`kbox sass control built.cubin <row> --kernel <k> --stall 1 --force-words -o trial.cubin` (add
`--wait-mask 0` to also drop the setter's waits). Such a [word trial](../../kernelbox/docs/SASS_EDITING.md) is
unverified and can hang or give wrong results.

Writing any W, R or B field after a stall count selects a full span, so `{S4 W- R- B-}` explicitly clears
those fields. In a block that holds a raw word, every row you write ships as written
([INLINE_SASS_RAW.md](INLINE_SASS_RAW.md)), so there `{S4}` pins the whole word with W, R and B as `-`.

**Scoreboards only.** Write `S-` for the stall, such as `{S- W2 R- B1}` or `{S- B0}`, and the row keeps its
write scoreboard, read scoreboard and wait mask while the scheduler chooses its stall and yield. The span
must spell at least one of W, R and B, and `S-` takes no `Y`. As on any pinned row, the build may add a wait
the program needs and reports it as a changed pin. A block that holds a raw word refuses `S-`, and
`cycles(...)` pins an `S-` last row's stall at 2, because the count subtracts that stall.

**Pin and strip.** In Source, Ctrl+. inside a block offers *Pin stalls only* (`{S<n> [Y]}`), *Pin
scoreboards only* (`{S- W R B}`), *Pin control words* (full `{S W R B}` spans) and *Strip words*, each for
that block or for all blocks. A pin writes on each row the span of the word the active build shipped for it,
so you can read and change it. A strip removes every span, so the scheduler decides again. Pinning can still
change a block's register allocation and thus its bytes. Each lands as one edit that one undo reverts. A NOP
the scheduler put between two rows becomes a pinned `NOP` row marked `// scheduler pad`, and a strip removes
those rows with the spans. A pin leaves a row as it is, marked with the reason, when no span builds back to
its word: a row on the block's `{` or `}` line, a word with scoreboard 6, copies of the block that ship
different words, a row that ships as several rows, and a `.reuse` the scheduler cleared. A pin reads the
last build, so it refuses a source with unbuilt edits.

Agents call the same rewrite as `inline_sass_words {name, action: "pin" | "strip", line?}`. It writes
nothing and returns the new `source` and its `diff` (`serve/inline_words_ops.py`, `inline_sass/words.py`).
`mode="stalls_only"` or `mode="scoreboards_only"` compares copies by the pinned fields alone, and
`single_instance_only=true` skips blocks without exactly one shipped copy. For the pinned source right after
an apply, set `inline_sass.pin_words` to `true`, `"stalls_only"`, `"scoreboards_only"` or
`"single_instance"`; the reply carries `pinned_words`, and the stored source is unchanged.

**Optimize a block.** In Source, Ctrl+. inside a block also offers *Optimize this block*. It runs the SASS
pane's order and register optimizer (the engine behind `kbox_reschedule`) on the kernel's whole shipped SASS,
so the rows around the block count in its model, but it moves and renames only the block's own rows. It
writes its plan back as the block's source: the instruction lines in the new order, each renamed register
spelled in the source, and a last-use mark moved to the new last read. A raw register takes the new
register, and a scratch name gets a fresh name (`V_r1`). The optimizer's switches (`reorder`, `rename`) are
the checkboxes under **SASS › ⋯ › Active cubin › optimize order/regs…**, and the command line and the ops
read the same table, `rsi_core.optimize_features`. On a public serve the command is disabled, because it
takes too much CPU. It refuses a block that ships in several functions or copies, and a block with a written
span on any row (`block_words`): strip the words, build, then optimize. It reads the last build, so it
refuses a source with unbuilt edits. Agents call `inline_sass_optimize {name, line, features?}`, which
writes nothing and returns the new `source` and its `diff` (`serve/kbox_resched.py`,
`inline_sass/optimize.py`). Nothing compares the optimized block's outputs, because the model's makespan is
a static plan. To compare outputs, pin the version you start from before you optimize (the header's ref
chip, *Pin this version*), then build and press *Compare vs ref*.

## 6. Worked examples

**A. `inout` bound to an array slot.**

```cuda
__sass__( inout(x = array[i]), in(y) ) {
    FADD $x, $x, $y
    FMUL $x, $x, $x
}
```

`array[i]` is read once. `$x` is one register that carries the input and the result, and it is written back
after the block.

**B. Widths, last use, scratch and raw registers.**

```cuda
__sass__(
    inout_32(x = array[i]), // refused unless x is 4 bytes
    in_2x32(y),             // refused unless y is 8 bytes
    in(z)                   // width from sizeof(z): float4 -> 128
) {
    FFMA V0, $x, $x, $z.0    // $x stays live, so V0 takes a fresh register
    FFMA V1, !y.0, $y.1, $x  // last use of y.0: that unit joins the pool
    FFMA V2, !z.1, !y.1, $x  // z.1 and y.1 join the pool too
    FFMA V0, V0, V1, V2      // the same register as the V0 above
    FFMA R42, V0, V0, V0     // raw: only if R42 is free, or the count grows
    FFMA $x, R42, V1, V2     // writes back through the inout register
}
```

A 32-bit slot needs a 32-bit operand, so `$y` alone is a width error here.

**C. A store through the discovered descriptor.**

```cuda
__sass__( in_32(x), in_32(y), in_64(address) ) {
    FADD V0, $x, $y
    STG.E desc[AUTO][$address.64+0x8], V0
}
```

`$address.64` renders as the matched even pair (`R6.64`). The store sets and waits its own scoreboard
inside the block, so later code needs no new wait bits.

More examples are in `demos/inline_sass/`.

## 7. Scheduling

**Stall and scoreboard scheduling** chooses each unpinned row's stall count and scoreboard (barrier) waits
in its control word. The presets come from one table, `rsi_core.sched_presets`:

- **`nvidia_mimicry` (the default)** is NVIDIA's predicted spacing plus the scheduler's raise-only evidence
  floors: measured silicon floors and laws, which only ever raise a stall. It was called `exact_safe`
  before.
- **`exact`** copies what ptxas would emit (about 98% of mined families). It has no floor layer and no
  guarantee: a new hand-written pair can under-stall, which on silicon reads as a stale register. Every
  `exact` build is audited (below).
- **`conservative`** never spaces a register dependency tighter than the tightest spacing NVIDIA's
  compiler ever emitted for that pair, across a corpus of about 170 million instructions. Pairs it has not
  seen wait for the full result latency.
- **`conservative_edits`** schedules as `conservative`. Verification can set aside findings on the
  compiler's own timing on a byte-for-byte unchanged kernel, and a refused fill tells your findings from
  the compiler's.

**Where the preset comes from.** The most specific level that is set wins:

1. a block's own `sched(...)`, which every block of one build must agree on;
2. the request's `mode` (the `inline_sass` op, the CLI's `--mode`);
3. the serve's setting `sched_default` (Settings › Edit loop › Stall & Scoreboard Scheduling, or
   `settings {sched_default}` over MCP);
4. `KG_SCHED_DEFAULT` in the serve's or the CLI's environment;
5. the built-in default, `nvidia_mimicry`.

A request, the serve setting and `KG_SCHED_DEFAULT` take `nvidia_mimicry`, `conservative`,
`conservative_edits` or `exact`. Only a block names a lowering (`hardware`, `nvidia_mimicry+rows`), so a
build goes below NVIDIA's spacing only where its author asked. A value a level cannot take refuses with the
reason and never falls back to another level. Old names (`exact_safe`, `nvidia_safe`, `unsafe_measured`)
work on every input. `sched(nvidia_mimicry+throughput)` refuses, because no fill path runs the throughput
lowering, and `sched(ultra)` and `sched(risky)` refuse because they are process-wide postures, not block
settings. Every reply says what ran and where it came from: `sched.preset`, `sched.source` (`block`,
`request`, `global` with `via` naming the setting, `default`, or `force` for the forced rebuild of §20),
and `sched.spelled` when an old name was typed.

**The mode diff.** Every report carries a `mode_diff`: the block's free rows filled again in the other mode
(`exact` for an `nvidia_mimicry` build, and the reverse), with per-line stall deltas and the total. In
`nvidia_mimicry` it is what the floors cost, and in `exact` it names the rows where `exact` runs tighter than
the evidence allows. The diff is report-only, so it never holds up the reply: the reply carries
`{"status": "computing"}`, and a background tail stores the diff on the patch record once the serve's lane
is idle. With `KSCOPE_BG_IDLE_GRACE_S=0` the serve has no background tail, so every apply waits for its
diff; `KSCOPE_MODE_DIFF_INLINE=1` also puts the diff back before the reply. A diff that cannot run leaves
`{"status": "skipped", "why", "detail"}`, and a diff that raises never fails the build. The details view
re-reads the field (`GET /api/patches?name=N&patch=P&sha=S`) until it lands.

**Floors and pinned rows.** For a pinned stall below the floor, `nvidia_mimicry` and `conservative` refuse
the span and name the pair, the register and the shortfall, while `exact` ships it as written. A span's wait
mask can change too: when a row reads (or overwrites) a variable-latency result still outstanding, the
scheduler adds the wait the hardware needs, and the build's warnings say so (`pin_notes`). Global loads
(LDG) complete out of order, so a `DEPBAR.LE SBn, k` with `k` above 0 says how many loads on that
scoreboard may still be outstanding, never which ones, and a reader of one of them gets the full scoreboard
wait. For a deep load pipeline give each in-flight load its own scoreboard, or use LDGSTS (`cp.async`)
groups.

**NOP pads.** A stall holds at most 15 cycles. When a floor is longer than the rows between its producer and
consumer can hold (two dependent `HMMA.16816.F32` on sm_120a need 29 cycles), the fill adds NOP rows right
before the consumer, as ptxas does, in every mode. It pads only where the producer and every row between it
and the consumer are free rows of a block (a row with any span is not free); the consumer itself may be
pinned. No branch, EXIT or barrier may sit between them, and no branch may land inside. A kernel with a CALL,
RET, LEPC or indirect branch gets no pads. The report lists them in `sched.nop_pads`. A floor that pads
cannot meet still refuses (`nvidia_mimicry`, `conservative`) or marks the build (`exact`).

**`nvidia_mimicry+rows` (opt-in, below NVIDIA's contract, not guaranteed).** The defaults and every check
keep NVIDIA's contract, the spacing ptxas uses. A block that asks `sched(nvidia_mimicry+rows)` is filled
like `nvidia_mimicry`, except for the rows in `sass-isa/tools/stall/unsafe_rows.json`, which run at the
value silicon was observed to run. It holds seven rows. One is on sm_120a: the same-form F32 or S32 MMA
accumulate (`HMMA.16816.F32 R8, .., R8` after a write of R8, observed at 1 cycle against a contract of 29).
The other six are on sm_103a, each for one producer and consumer pair, and the file names their forms. On
any other arch the preset fills exactly like `nvidia_mimicry`. The build carries `unverified_schedule` kind
`below_contract`, `guaranteed: false`, with each lowered form, its observed value and contract, and the site
count. The bytes are never verified, so the report's `verdict`, the serve's `X-KernelScope-Verdict` header
and MCP `get_version`'s `verdict` say `below_contract`. Validate the build you keep under stress
(`kbox climb validate --unsafe`, [CLIMB.md](../../kernelbox/docs/CLIMB.md)); a clean validation never
clears the label. `lineinfo-split inline-sass --safe-twin` builds the reference: every block in
`nvidia_mimicry`, with its spans and `force` dropped.

**`hardware` (opt-in, below NVIDIA's contract, not guaranteed).** A block that asks `sched(hardware)` is
filled like `nvidia_mimicry`, and then each filled row gets the stall the scheduler's hardware mode gives it,
where that stall is lower: a fixed-latency read spaced as close as the timing law's silicon measurements
allow, which goes below NVIDIA's own spacing only where NVIDIA's code reads that pair too. Only stalls of
the rows the fill owns change. The lowered words must pass the hardware engine's floor check and scoreboard
walk with nothing new, or the row goes back to its `nvidia_mimicry` stall. The report's `sched.hardware`
lists, per kernel, the rows lowered and the cycles saved. The block option runs only where the timing law
covers the mode and NVIDIA's position census exists (sm_120a); on another arch the build refuses before
anything compiles (`REFUSED_SYNTAX`, error code `sched_mode`). The build carries `unverified_schedule` kind
`below_contract`, with `shipped_mode` and `variant` `hardware`. A block where no row could go lower ships
the `nvidia_mimicry` fill unlabelled.

The UI marks a build that actually went below NVIDIA's spacing with an `aggressive` chip
(`webui/outputpane_insass.js:insassAggressive`). Asking for one of these presets is not enough, so a block
with nothing to lower gets no chip. The pairs the scheduler spaced tighter than NVIDIA would arrive as
`sched.aggressive`, a list per kernel whose pairs name `producer` and `consumer` rows (counted from 0),
`reg`, and `spacing` and `nvidia` in issue cycles, and the UI lists them as a table per kernel.

**`exact` is audited.** Every `exact` build runs the `nvidia_mimicry` floor check read-only over the words
it ships, your spans and exact's own fill. Any finding marks the build `unverified_schedule` (kind
`exact_pinned_audit`) with the dependencies it found. The audit judges the whole kernel, so it also finds
pairs of NVIDIA's own below the floor. A straight-line pair whose two rows and every row between them ship
in no block, unchanged from the base kernel's own words, is marked `compiled_own`, because neither the edit
nor our scheduler made it; the page lists those as one group, closed by default. The audit is for floors
only: a scoreboard dependency the shipped words leave uncovered (a pinned `{B-}` reader of a load still in
flight, a wait one cycle after its set) refuses `REFUSED_SCHED` in every mode, `exact` included, naming both
rows. A counted `DEPBAR.LE SBn, k` covers a reader only when the count proves its load done: LDS writes and
LDGDEPBAR groups retire in order, and an LDG does not.

**The compiler's own rows.** When the block's first row needs more spacing after the row just before the
block, `nvidia_mimicry` raises that row's stall (never lowers it) and lists it in `sched.raised` as
`{kernel, rows: [[row, old, new], ...]}`. Under `sb_scope` `block` (apart from that raise) and `program` the
compiler's rows otherwise keep their stalls; `program+stalls` re-stalls them all and lists every move in
`sched.raised` or `sched.lowered`. A `REFUSED_SCHED` on ptxas's own rows can be a timing floor, a scoreboard
cover no allowed row can carry, or a structural record. The reply leads with the first pair and its cause in
`error` and gives the fix in `hint`; `explain.deps` lists every pair, and `detail.error` keeps the
scheduler's own words. A pair of two compiler rows opens with "Both rows are the compiler's, not your
block's", and each row carries `compiled_from`, the line of the kernel's own body it was compiled from,
where the line table places it. The scheduler waives a compiler pair that the build without your block had
too, covered no worse, and the default route also accepts a compiler pair that no short path of the patch
touched (`sched.accepted`). A build with a waived or accepted pair is never recorded as verified, so run it
and compare its outputs.

One stall holds at most 15 cycles, and the fill adds NOP rows only inside blocks, so a floor above 15 on
adjacent compiler rows has no stall-only fix; a wider scope re-solves scoreboards and may still cover it. A
refusal is one failed attempt, not a proof that no schedule exists. A refusal holding only spacing records
(floors, NVIDIA's contract, the guard law) can be forced (§20). A refusal force cannot pass says why in
`explain.unforceable`. Inline SASS schedules at the **minimal-pin** tier, and a failure there refuses and
names the flag for the wider tiers (`sb_scope`, contract D24). The tool never re-allocates barriers
kernel-wide on its own. Source-level timing that needs no SASS verifier is
`ktime {capture_mode: "probe"}` on the source without its `__sass__` blocks.

## 8. Source lines and the panes

Inline SASS failures use the CUDA compiler's source markers and Problems list. Each problem names its
source line, shows the same message on hover, and jumps to that line when clicked. The source status and
output details show the failure with **Show errors** and **Build again** actions. Runs, timings and traces
that depend on a failed patch say why they were skipped. An unpatched build cannot run, because its marker
instructions are not executable. **Build anyway (unsafe)** retries the refused build with force (§20) and
its original Run or Timing request.

The API replies carry the same messages in `diagnostics`, with `file`, `line`, `severity`, `message` and
`actions` for each problem. `error` carries the first message, and `detail.raw_error` keeps the original
engine evidence. A location that cannot be determined is `null`.

Outside a block nothing moves: every surviving row keeps nvcc's `(file, line)`. Inside, each body line owns
the rows patched in for it, once per instance (the report names every instance). Binder glue lands on the
binder's own line, and nvcc records no columns, so write one binder per line. The patched cubin carries its
own rewritten DWARF line table, so ncu and cuda-gdb read the lines the panes show. Untouched kernels stay
byte-identical, and a table that cannot be rewritten is named in the report's `line_map` while the patch
still lands.

While the SASS pane hides the marker loops, it shows one dim line (`webui/app.js` `prePatchVeilNote`):
"the `__sass__` blocks are being patched into the cubin" while a patch runs, "loading SASS…" while an
already-patched kernel's SASS loads, and "NOT in this cubin" only when that is true.

## 9. Rules and limits

- Write each row as nvdisasm prints it, every source operand included (`FFMA $r, $x, $y, RZ`,
  `ISETP.GE.AND P0, PT, $a, $b, PT`). A short form that leaves a source out refuses (`ElidedSourceError`),
  because the assembler would fill it with RZ, URZ or PT and change the result. Only a discarded destination
  (IADD3's PT carry-outs) may be left out
  ([SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md#reading-a-refusal)).
- Bindings under 32 bits refuse (pack them into 32 bits). A binder is trivially copyable and 4, 8, 16 or 32
  bytes.
- Control flow is block-local (contract D21). A label row is `name:` alone, and a label on the last row names
  the block's end, the first row after the block. `BRA`, `BRA.U`, `BRA.U.ANY` and `BRA.DIV` go to a label of
  the same block, and `EXIT` ends the thread. Each may carry a guard and, as nvcc writes them, one predicate
  operand (`@!P0 EXIT P1`, `BRA.U !UP0, loop`) or BRA.DIV's uniform mask (`BRA.DIV UR4, loop`); a constant
  `PT` belongs in the guard. `RET`, calls, indirect jumps, `BRA.INC`, `BRA.DEC`, `BRA.CONV`, EXIT modifiers
  and `BSSY`/`BSYNC` refuse, each with its reason. A row after an unconditional `EXIT` or `BRA` needs a label
  that a branch reaches, and every path must end, at the block's end or at an EXIT.
- `EXIT` ends the thread; it is not `return`. Inside an inlined `__device__` function it also skips the rest
  of the caller. On an exiting path nothing after the block runs: the write-back of `out(x = lvalue)` and
  `inout(x = lvalue)` and every later store are skipped, so store what the kernel must publish before the
  EXIT. A block whose every path exits is legal, and out binders need a write only on the paths that reach
  the block's end. An `else` reference (§14) for such a block ends the thread with `asm volatile("exit;");`,
  not `return`. nvcc compiles the marker code as if the block always falls through, so a block with an EXIT
  is fenced for you (§4): otherwise ptxas could hoist a later load above it, or sink an earlier store below
  it.
- Before an EXIT nothing pending needs to drain (nvcc leaves stores and loads in flight there too); only its
  guard is waited for. The exception is done for you: an EXIT waits for every uniform-register write still
  pending, as ptxas's always do. On sm_100a, sm_103a and sm_120a the scheduler waits them at every EXIT and
  adds those waits to a span you write on an EXIT (its stall stays). On sm_90a only an EXIT a block wrote is
  drained: the report's `sched.exit_drain` names those EXITs, and a full span you write on one must list
  those scoreboards in its `B` field, or it refuses.
- An EXIT that can fire before a `BAR.SYNC` of the same block warns: as with an early return before
  `__syncthreads()`, its condition must be the same for the whole CTA. `BRA.DIV` is taken while the warp is
  diverged, so both of its paths must compute the right answer.
- `BAR.SYNC` and `BAR.SYNC.DEFER_BLOCKING` with one constant ID from 0 to 15 and no predicate are supported,
  at their written position with explicit spans; recompile after adding one. Other `BAR*` forms and
  `MEMBAR` refuse.
- In loops, scratch reads need initialization on every path (the first iteration too), and a `!` takes
  effect at the loop exit.
- A block may be the first statement of a loop body. ptxas then usually starts the loop at the block's first
  row, so the loop's back edge branches straight to it. The patch keeps a row in front of the block for that
  branch to land on: ptxas's own unguarded `YIELD` when the loop's head has one, which costs nothing, and
  otherwise a `NOP`, which costs one row per pass of the loop. The report warns once for each such branch.
  To avoid the `NOP`, put the block after the loop body's first statement. A branch that lands past the
  block's first row, or one that is not a `BRA` or `BRA.U`, still refuses.
- Loops in a block may nest, cross or sit apart, and a rarely taken step may sit out of line, after the hot
  path, and branch back. A loop is entered at its first row only: a block in which a jump lands in the
  middle of a loop refuses `control_flow`.
- An LDGSTS gets ptxas's three `@!PT LDS RZ, [RZ]` rows before it unless it continues a run (§21). Write
  them yourself or let the build add them; never replace them with NOPs.
- One build has one scheduling preset, so different `sched(...)` in one file refuse. There are no writes to
  `R1`, no `$`-bound predicates (use `VP*`), and no empty body.
- An ALU row takes no `c[0x0][...]` operand: load scalars into URs with LDCU first. A block may not use an
  `SR_CgaCtaId`-derived value.
- The bind refuses a register read whose only write is predicated, because a guarded write is not a
  definite assignment: write it once before the loop. Only P0 to P6 exist. Two VP names share a predicate
  when they are never live on the same row, so a block may name more than seven but not keep more than
  seven live at once. A predicate that guards a row which reads late (`UTMALDG` and the other token
  operations) stays live to the block's end.
- Refused kernel shapes (reported at match time): a jump table (`BRX`) whose compiler record is missing, a
  `JMX`, a jump table or case head inside a block's marker loop
  ([INLINE_SASS_JUMPTABLES.md](INLINE_SASS_JUMPTABLES.md)), a `CALL` or `RET` the edit cannot follow
  ([INLINE_SASS_CALLS.md](INLINE_SASS_CALLS.md)), and computed transfers. `-G` builds, Triton kernels and
  non-`extern "C"` entries refuse.
- Arches: sm_120a, sm_90a, sm_103a and sm_100a, and sm_89 and sm_80, where a block's `LDG`, `STG`, `ATOMG`
  and `LDGSTS` read the function's hidden descriptor and the limits of §22 apply. sm_86 and sm_87 (no
  sass-isa schema) and anything before sm_80 refuse by name, and so does sm_107a, which CUDA Explorer
  supports for CUDA compilation and disassembly only. `on_pressure=auto` (the default) tries reuse before
  growth, `strict` refuses growth, and `grow` permits it.
- The register checks refuse a row that reads or writes a register the block does not own, including the
  implicit half of a wide operand (`DADD R4, R0, R0` reads `R0:R1`). They are not a full silicon model: for
  `P2R.B1/.B2/.B3`, `UP2UR` and `UR2UP` the classifier leaves out the mask-selected predicates, so a bank
  move can read or overwrite a live predicate without warning. That is on purpose (contract D23), so check
  bank moves yourself.

Things met on real sm_100a kernels:

- The `CALL` refusal also hits calls the source never wrote: 64-bit division and `tcgen05.dealloc`'s guard
  traps bring them in, and `--no-fast-math` brings some back. One unfollowed `CALL` anywhere in the kernel
  can make block scope raise many ptxas rows and exact mode refuse, so remove the calls and put
  `sched(exact)` in every block.
- Keep mbarrier inits in C++ and straight-line (`#pragma unroll`). ptxas declares EIATTR_NUM_MBARRIERS from
  the inits it sees (0 for none, 0xffff for a rolled loop), and a wrong declaration faults at speed with no
  refusal. ptxas also follows each `mbarrier.init` with `FENCE.VIEW.ASYNC.S` and `SYNCS.CCTL.IVALL`. A raw
  init needs the IVALL too, and `fence.proxy.async.shared::cta` in place of the `fence.mbarrier_init` that
  ptxas drops when it sees no real init.
- The binder gives a block only the uniform registers ptxas uses nowhere in the function, so a C++ change
  in another warp role can starve a block (`uniform_pressure`). Free URs by dropping a block's memory
  descriptor (`[R.64+off]` in place of `desc[UR][R.64+off]`, which also drops its `LDCU.64 c[0x0][0x358]`),
  or, in a warp's last code, name a raw UR under `force`. A block inside a C++ loop gets no uniform scratch
  and refuses `desc[AUTO]`.
- `UTMALDG` issues one copy per warp instruction whatever lanes are active, so a warp can stream with a
  count-32 mbarrier, each lane arriving with 1/32 of the bytes.
- A struct read with LDS.128 must be `alignas(16)`, or its odd entries fault with MISALIGNED_ADDRESS.
- Read the patched SASS from the serve's `<name>.p<N>.cubin`, because `artifact_slice` shows the base build.

## 10. When the tool says no

Every refusal names the cause and the fix. The code gives the stage: `REFUSED_SYNTAX`, `REFUSED_COMPILE`,
`REFUSED_MATCH`, `REFUSED_BIND`, `REFUSED_SCHED`, `REFUSED_PATCH`, `REFUSED_ORACLE`, `REFUSED_UNAVAILABLE`
(and `REFUSED_REF` for §14). `PASS` is success. The complete list of codes is
`help {topic: "inline_sass_refusals"}`; the common ones are below.

| Code | Means | Fix |
|---|---|---|
| `control_flow`, `label` | a control-flow form a block does not allow, a row no path reaches, a path that never ends, a loop that a jump enters past its first row, or a bad label (duplicate, register-like, numeric, target outside the block) | keep calls and returns in CUDA; use EXIT or a branch to a lowercase-initial label of this block; label a row that follows an unconditional EXIT or BRA |
| `barrier`, `membar` | an unsupported barrier form, or a `MEMBAR` | unpredicated `BAR.SYNC` with one constant ID; the `fence` option for marker ordering |
| `assemble` | a row no form of its opcode on the arch encodes; the message and `detail.operand_rule` say the first rule each group of forms broke (`inline_sass/asm_rule.py`) | spell the row's operands as the rule asks, or keep it in CUDA |
| `proxy_fence_half` | a `FENCE.VIEW.ASYNC` row: it is only the second half of `fence.proxy.async`, whose `MEMBAR.ALL.CTA` a block cannot write | write the fence in CUDA after the block, with the block's `fence` option on |
| `cs2r_laneid` | `CS2R` of `SR_LANEID`: it assembles, but reads 0 in every lane (measured on sm_100a and sm_120a) | `S2R Rx, SR_LANEID` |
| `span`, `span_control`, `sched_mode` | a bad span or `sched(...)` | fix the field; use `nvidia_mimicry`, `exact` or `conservative` |
| `empty_body` | the block has no instruction row | write at least one instruction |
| width or size | a suffix that does not match `sizeof`, or a size that is not 4, 8, 16 or 32 bytes | correct the suffix or the type |
| `marker_outside_region`, `unresolvable_base` | a marker moved or its address is unknown | move the block after the branch under a predicate, or under a lone `if`; otherwise report the kernel |
| `marker_base_not_uniform` | a placeholder offset on an ordinary register that the tool cannot prove holds 0 there, which a loop ptxas keeps can cause | move the block out of the loop, or put the whole loop inside the block |
| `partial_instance`, `instance_count_mismatch`, `guarded_marker`, `lane_guard` | the compiler merged or rerolled copies, predicated a marker, or dropped the lane guard each output's load carries | simplify the code around the block; for `lane_guard`, rebuild |
| `foreign_row_in_region`, `live_out_def_in_region` | compiler work inside the marker code | simplify the scope; bind the value as `out` or `inout` (predicates warn by default, and refuse under `pred_live_out=refuse`) |
| `multi_entry_region` | the marker loop is not one single-entry region: a branch from outside lands in it past its first row, two marker loops overlap, or ptxas peeled the loop's first pass | restructure the control flow around the block |
| `two_blocks_one_loop`, `refused_function_shape` | two blocks in one loop; a `BRX` the tool cannot prove, a `JMX`, or a CALL the edit cannot follow; a case head in the block | separate the blocks; keep the block out of a case label's first statement ([INLINE_SASS_CALLS.md](INLINE_SASS_CALLS.md), [INLINE_SASS_JUMPTABLES.md](INLINE_SASS_JUMPTABLES.md)) |
| `liveness_opaque` | an opcode after the loop has no read/write rule | add a rule to `sass-isa/tools/stall/sass_rw_rules.py` |
| `live_hoisted_scaffold`, `cfg_unresolved`, `liveness_structural` | the function cannot be proved safe | report it |
| `lineinfo_mismatch`, `line_untranslatable`, `function_not_found` | line data disagrees, a line has no image, or there is no such function | rebuild with line info; check the name |
| `use_after_release`, `!` on an aliased or live-out unit | a read after `!`, or a `!` on a value still needed | drop the `!` or move the read |
| `raw_register_not_free`, `read_illegal`, a write to `in`, `R1` or `RZ` | a register the block does not own | use a binder or `V*` scratch |
| `scratch_read_before_write`, `out` not written on every path | a read the dataflow cannot prove initialized | write before the branch splits, unpredicated |
| `register_file_mismatch`, `group_too_narrow`, `group_misaligned`, `unknown_operand_width` | a scratch token of the wrong register file, a class narrower than its operand, an operand off an aligned member, or a row the read/write model cannot read | use the class the message names on an aligned member |
| `scratch_unit_access` | a member suffix on a one-register class, or one out of range for the group | drop the suffix, or name an in-range member of a group class |
| `reconverge` | a block that may split the warp needs bind's own BSSY/BSYNC but no barrier is free, or a NANOSLEEP or YIELD may run after the split | branch on a warp-wide predicate (UP, UVP), or keep the sleep off the paths after the split |
| `uniform_pressure` | no aligned free block of uniform registers for a group | free uniform registers, use fewer or narrower groups, or move the block |
| `no_descriptor`, `scratch_pool_dry` | no global traffic to reuse, or nothing free | pass an address; allow growth |
| `driver_locality_table` | sm_100-class: the block loads from `c[0x0][0x40..0xbf]`, the driver-owned locality table a `%locality_domain` read indexes, with an address that needs no register | read `%locality_domain` from CUDA; forceable |
| `hidden_desc_*`, `descriptor_policy`, `descriptor_not_dominating` | sm_80 and sm_89: the block touches the hidden descriptor or the tool cannot prove it (§22) | the fix each refusal names |
| minimal-pin refusal, sha drift, oracle mismatch, `arch_unsupported`, `unavailable` | schedule or verify failures, or a missing bundle, oracle or GPU | for a floor shortfall, raise your span's S; otherwise the named flag; rebuild; report an oracle mismatch |

## 11. How to run it

```
lineinfo-split inline-sass <src.cu> --arch sm_120a [--mode nvidia_mimicry|conservative|exact] \
    [-o out.cubin] [--json report.json] [--keep-work DIR] [--function NAME] \
    [-D NAME[=VALUE]] [--nvcc-flag=FLAG] [--force] [--safe-twin]
```

`--arch` picks the schema, scheduler bundle and register-growth law. A block's `sched(...)` wins over
`--mode`, and without `--mode` the build takes `KG_SCHED_DEFAULT`, else `nvidia_mimicry` (§7). `--function`
repeats. `-D` (`--define`) and `--nvcc-flag` both repeat and add nvcc arguments; `-G` is refused. Exit codes
are 0 for a pass, 1 for a refusal and 2 for unavailable. A refusal's first line names its cause, and the CLI
then prints each dependency with its fix and every line of the engine's reason. A pass whose schedule nobody
verified (raw words, a forced build) prints `UNVERIFIED SCHEDULE` and its findings.

With `--function` (the serve's `function` too), the build-wide checks (one scheduling mode per build, raw
words need `exact`) judge only the blocks the selected functions hold. Blocks in other functions each get a
warning ("has zero instances in the selected function(s)"), and only the selected blocks' `force` options
join the build. A scoped build patches only the selected functions, so every other kernel that holds blocks
keeps them as marker loops. The result's `unpatched_functions` (`{function: [block id, ...]}`) and its first
warning name those kernels. A run, profile, ktime or SASS trace of such a kernel on that apply refuses with
`inline_sass_function_unpatched` and names the newest apply that patched it.

The report's `verification` says what its gates checked. `bytes: verified` means the redump byte check and
the nvdisasm oracle accepted the patched cubin (`pending` until a deferred check runs). While it runs, the
reply's `schedule_verdict` keeps `state: "unverified"`, adds `pending: true`, and names the tool to re-read
(`patches {name}`). No gate re-verifies the schedule: `schedule: floor-checked` means the fill held its rows
to the floor tables (`nvidia_mimicry`, `conservative`), and `schedule: unchecked` means `exact`.

**Serve:** `POST /api/inline_sass {name, expect, function?, mode?, force?, dry_run?, run?}`. `expect` is the
working state the patch is for, `{version, patch_version}`: the `working` that every write's reply carries,
and that `state {name}` returns, sent as it is. A patch whose state moved before it lands, such as one an
Undo overtook, refuses 409 `expect_mismatch` and changes nothing. `dry_run: true` needs no `expect`, stops
after bind and writes nothing. Each of its `instances` carries `registers`: per register file (`R`, `UR`,
`P`, `UP`), `free` is how many units the block's scratch names may take, `bound` how many its binders hold,
and `live_across` how many other units are live into or after the block, plus the function's `regcount`. A
dry run also carries `atlas` (§18). `run` (sassrun launch keys) needs `function`. The build only writes the
marker twin and its manifests: the web editor posts `/api/inline_sass` after every clean build, and any
other client posts it itself. A refusal leaves the artifact on the unpatched build, labelled, and stops the
run.

**Editing the SASS of a build with blocks.** The SASS editor, the bulk dialog's Replace SASS and the
order and register optimizer edit the inline SASS apply, whose rows carry your blocks, and every edit is its
child. No edit path takes the marker twin: on the twin they refuse and name the apply to activate (see
[SASS_EDIT.md](SASS_EDIT.md), "The edit base"). CompileIQ refuses a build with blocks, because it tunes
ptxas, which only ever sees the twin.

**Unfinished builds.** Every build records in its artifact the sha of the cubin it wrote (`cubin_sha256`).
When the cubin on disk is not that one, a build swapped it in and was cut off before its artifact landed, so
runs and traces refuse (`build_unfinished`, "the last build did not finish") until a build finishes. A
patch, a frozen reference or a captured version ships only as the bytes its record names, so a cubin
replaced by other bytes after its verification is refused ("Re-apply the edit of p3", "Re-pin the
reference").

**A press on a build whose patch never landed builds first.** The Build button sends two requests, the
compile and then the inline SASS apply, so a build can stand as its marker twin (the SASS pane then says
"not patched"). A GPU press in the web page (Run, Warp timeline, NCU profile, Power, SASS Trace, Compare vs
ref, Run sweep, a bench pair's timing) builds first there, says "building first, then …", and carries on
(`webui/launchpane.js` `buildFirstWhy`, `LaunchPanel.ensureBuilt`). A press the serve refuses for a cause
one build cures (`stale_build`, `build_unfinished`, `no_cubin`, `marker_twin_not_runnable`) builds once and
goes again. It never builds over a SASS edit of the person's. MCP's measuring tools do the same on the serve
(`serve/mcp_build_first.py`).

**A run that names no patch runs the patch, never the twin.** A run, profile, timing run or SASS trace with
no `patch_id` on a build with blocks runs the active inline SASS apply when it is on top of the stack, or the
edit on top of it when that edit and every patch below it down to the apply passed or wait on their
verification. The reply's `patch_id` names it, and the run's line says "ran the inline-SASS patch (p12; p0
is the marker twin)". An explicit `patch_id: 0` names the marker twin, so it is refused
`marker_twin_not_runnable` at once, naming a patch whose run is accepted. A compare against the original is
refused the same way, because side 0 would be the twin. A run pressed while the patch is still landing waits
for it, then runs it (`serve/patch_wait.py`), holding no lane while it waits. Two settings bound the wait:

- `KSCOPE_PATCH_WAIT_S=120`: how long a run naming no patch on an inline SASS build waits for its patch to
  land (0 means do not wait). Past it the run ends `patch_wait_timeout` with nothing run.
- `KSCOPE_PATCH_WAIT_GRACE_S=5`: how long after a build lands a run naming no patch still waits for the
  editor's inline SASS patch request.

**`kbox iterate`** builds a source containing `__sass__(` through this CLI and loads the cubin it wrote;
other sources go to NVRTC as before. `KBOX_INLINE_SASS=0` (or `watch_file(..., inline_sass=False)`) opts
out. The CLI is found by `KSCOPE_INLINE_SASS_CLI`, then `KSCOPE_SRC`, then `lineinfo-split` on `PATH`. Any
refusal ends the build with the CLI's words and the report path; it never falls back to NVRTC. The settings
are `KBOX_INLINE_SASS_MODE`, `KBOX_INLINE_SASS_TIMEOUT_S` and `KBOX_INLINE_SASS_WORKDIR`, and iterate refuses
`defines` beside a block and `-G` builds ([ITERATE.md](../../kernelbox/docs/ITERATE.md)).

## 12. Why is my block wrong?

Give the block an `else` clause stating in plain CUDA what your SASS means (§14), then press **trace** (or
`POST /api/trace {"scope": "block"}`). Both programs run on one GPU with the same inputs, and only the
block's own values are diffed (§15), for example `first difference at block 0 out(r) out (line 12): SASS 3.5
vs else 1.5`.

## 13. How fast is an edit

A body-only edit does not recompile. nvcc compiles the marker twin, which holds none of the body's rows,
only a conditional's directives (§27), so the build memo returns the same cubin and only the patch runs
(about 0.5 s warm on the `basic` fixture, or 1.4 s for a spelling the assembler has not met). An edit to a
directive can therefore recompile. In a serve or `kbox iterate` session the match (`"match": "cached"`) and
the base dump (`"dump_source": "cache"`) are reused, while a one-shot CLI run starts cold. Judge speed by the
report's `timings_ms` ledger. The floor is the apply lane (about 450 ms), which schedules, writes and gates
the bytes in one nvdisasm pass.

## 14. The `else` reference

```cuda
__sass__(in(y), in(s), in(p), out(x)) {
    FMUL $x, $y, $s
    STG.E desc[AUTO][$p.64], $x
} else {
    x = y * s;
    *p = x;
}
```

The `else` body is plain CUDA that you assert is equivalent to the SASS body. Nothing checks the claim at
compile time; the compare against the reference and the block trace make it testable on silicon (contract
D18).

- The clause is optional per block. It must open a braced body: `else <statement>;` and `else if` refuse.
  An `else` right after a block always belongs to the block, so brace an if-body to keep a C++ else. A
  `__sass__` block inside a reference body refuses.
- The SASS build blanks the else lines, so no line moves. The reference build (`rewrite_reference`) puts
  each else body at its original lines, braces kept, so nvcc attributes it to your real lines.
- **All or nothing.** A reference build refuses (`REFUSED_REF`, naming each block) unless every block in the
  translation unit has an else. `driver.reference_twin(source)` reports per-kernel eligibility.
- **The reference twin.** A source whose blocks all carry an else states a reference: the twin built as the
  artifact `<name>__ref`, as §25's `__ref__` blocks do (`serve/ref_blocks_build.py`,
  [COMPARISONS.md](COMPARISONS.md)). It is built when something asks for this source's reference: a run,
  sweep or `ref_compare` with `ref: "stated"`, `ref_compare` with nothing pinned, `inline_sass_ref`, or the
  page's `ref_set {name, _stated: true}`. No build pins it; only a `ref_set` of a person or an agent does.
  **Pin source's ref** (`ref_set {name, version: "stated"}`) builds it when needed and pins it, and
  **Unpin** (`ref_set {name, clear: true}`) leaves nothing pinned. The reply names the twin as `ref_twin`:
  `{ok: true, ref_name, version_id, blocks}`, or `{ok: false, stage, error}` when it did not build. An
  unchanged twin replays the same version (`memo: "hit"`). A source in which some block lacks an else
  states no twin, so an ask for it refuses (`stage: "coverage"`). `POST /api/inline_sass_ref {name}` builds
  the twin for the current build without pinning it, and `{name, inspect: true}` only reports eligibility.
- A Run or Perf set to the pinned reference (`ref: "ref"`) or to `source ref (else)` (`ref: "stated"`)
  rides the patch: its frozen cubin is side 0 in place of the marker twin. If the patch stops waiting for
  its run after 150 seconds, `run.code` is `pending_run_timeout`.
- The twin builds as its kernel did: the kernel's nvcc flags, its defines, and for a project target its tree
  with the include dirs the build recorded.
- **Denormals.** A block's else body compiles with the kernel's flags, so under fast math (every build's
  default, which sets `--ftz=true`) its FP32 arithmetic uses the `.FTZ` forms. A row of a block with an else
  that writes `FADD`, `FMUL`, `FFMA`, `FMNMX`, `FSETP`, `FSET`, their packed two-lane forms, `FMNMX3` or
  their uniform forms without `.FTZ` keeps denormals, so the patch can differ from that CUDA on denormal
  inputs. The patch's warnings name such rows (up to four per block), say which switch decided the flush,
  and offer adding `.FTZ` to the rows (and, for a plain default build, adding `"--no-fast-math"` to your
  nvcc_flags). It is a note, never a refusal (`inline_sass/ftz_notes.py`).
- The twin is part of its kernel, never a kernel of its own: no picker or `list_kernels` row shows it,
  deleting the kernel deletes it, and any write by the twin's name refuses `part_of_kernel`. The UI names it
  "this source's reference". Compare against it with `run {name, function, compare: true, ref: "stated"}`,
  `ref_compare` (with nothing pinned), the SASS pane's **vs plain CUDA** diff, Time against…, and a pair's B
  side. An inline SASS kernel has no `vs original`, because its original is the marker build.

## 15. Tracing a block

A block trace runs the SASS twin and the reference twin on one GPU with the same seeded inputs, records
each block's inputs and outputs and every CUDA operation of the kernel outside its blocks, and diffs the
two records. One capture shows the kernel's values, whether each block agrees with its else, and the first
operation after a block where the two programs part. Both captures are ordinary `trace@1` files and the
diff an ordinary `tdiff@1` file. They show in the Execution pane's CUDA trace tab, whose
`diff · your SASS · else` switch (`waveform.js` `SIDE_VIEWS`) shows the diff or either side alone with the
differing lanes outlined.

- **Run it** with the Execution pane's **CUDA trace** (`__sass__ blocks vs else (N)`),
  `POST /api/trace {"name": ..., "scope": "block"}`, or from a terminal:
  `lineinfo-split trace k.cu --scope block --arch sm_103a [--kernel K] [--blocks 0,2] [--no-marks]
  [--no-ops] [--lines FIRST-LAST] [--iters N] [--no-reference] [--sb-scope block|program|program+stalls]
  [--warp N] [--text] [--plan-file k.toml] [--grid G --block B]`. It writes `<K>.block-sass.trace.json`,
  `<K>.block-ref.trace.json` and `<K>.block.tdiff.json` and exits as `trace-diff` does (0 identical, 1
  differ, 2 refused, 4 partial, 5 different inputs). Both sides launch with the same remembered launch
  spec, and a plan gives both twins its args, fills, grid and block.
- **CUDA operations** (`ops`, on by default) come from one split of the source
  (`inline_sass/blocktrace.py:split_ops`), so both twins get the same probes, outside every block, with the
  same ids. Only the traced kernel's own body is probed. `lines: [first, last]` records only the operations
  on those source lines, and `plan_only: true` returns each kernel's size `estimate` with nothing built or
  run. A function with more rows than `LONG_FUNCTION_ROWS` (32,768) is traced only through a section: the
  block scope with `lines`, or with `ops: false`.
- **`__trace__(a, b);`** anywhere outside a block records extra values. A normal build replaces it with
  `((void)0)` padded to its own width, so trace points cost nothing and can stay in the file.
- **Project targets** trace too (`POST /api/trace {name: <the target's artifact>, scope: "block"}`). A
  target is one translation unit, and a block, `__trace__` or `__mark__` in a file the main includes refuses
  `block_outside_main`, because only the main is rewritten.
- **Reading it.** Rows read `x into block 0`, `r out of block 0`, `__trace__ acc`. `identical` holds only
  over complete captures of one input. The reply's `point_values` tables each point on both sides, even when
  they agree, and `trace_get {id}` reads either side's values in full.
- **Loops.** `iters: 1` (the default) keeps the last firing per thread and counts every firing. `iters: N`
  keeps the first N but adds a memory load per probe, which the patched schedule must cover, so it is
  opt-in. A table larger than a trace can return refuses as `too_big` before any launch
  ([RUN_CAPS.md](RUN_CAPS.md)).
- **A block that EXITs.** A lane that EXITs inside a SASS body never runs the block's out-probes, while its
  reference lane runs on. The SASS side's `exited` lists those lanes, the diff sets aside the other side's
  later records (`after_exit`), and the verdict is partial ("identical over the captured records only", exit
  code 4).
- **Refusals.** The reference side needs every block to have an else (otherwise the SASS side still traces
  and `reference.why` says why). A reference body may not `return`, `goto`, or `break` or `continue` out of
  itself. An alias binder's expression is read on both sides, so effects, calls and two aliases of one
  location refuse. Array binders refuse (`trace_expr`); bind the elements to trace as scalars. The scheduler
  may refuse the probes: trace one block at a time (`blocks: [i]`). Both twins compile with only the
  server's safe flag set plus plain header-search paths (`trace_flags_not_safe` otherwise), and a twin that
  still holds an unexpected marker loop, such as a header left by a failed build, refuses
  `marker_twin_not_runnable`.
- **How it works.** One `TracePlan` gives each value one id on both sides, so alignment is identity. Each
  probe inlines as one store into a static table, with no atomic, and probes sit just outside the marker
  loop, never in the patched region.
- **Limits.** The traced build is scheduled around its probes, so it says which value is wrong, never how
  fast, and it checks agreement with your else clause on the traced inputs, not correctness.

## 16. `__trace_diff__`: two CUDA paths

```cuda
__trace_diff__(in(x), out(y)) {
    y = rsqrtf(x);            // path A: what a build ships
} else {
    y = 1.0f / sqrtf(x);      // path B: the reference it is checked against
}
```

Path B is the reference, as a `__sass__` block's else is (§14), so put the version you trust in the else and
the one you are trying in path A. It uses the same binders, probes, diff and verdict as §15, but nothing is
patched: there are two compiles and two launches. So it works on any arch CUDA Explorer builds for, the
assembler and scheduler never refuse, and patch 0 is a real program shipping path A. A normal build compiles
the first body and drops the else. The else is required, binders take plain variables only, and no body may
`return`, `goto` or `break` out. `__sass__` and `__trace_diff__` blocks share one id space in source order.
Example: `demos/inline_sass/demo17_trace_diff.cu`. Code: `inline_sass/{tracepoints,blocktrace}.py`,
`serve/blocktrace_ops.py`.

## 17. Timeline marks: `__mark__`, `.mark`, `.begin`/`.end`

A **mark** names an instant for the Timeline (ktime), and a **bracket** names a span of rows. A capture
times the marks it is given (the Timeline settings' marks toggle, or
`points.marks: true | [names] | {"except": [names]}` in `POST /api/ktime`) and answers every one in
`summary.marks[]`: timed, or why not.

```cuda
float acc = 0.f;
__mark__("loop start");                  // before the next line's first row
for (int k = 0; k < K; ++k) {
    __sass__(inout(acc), in(a), in(b)) {
        .begin fma                       // a bracket over the rows it holds
        FFMA $acc, $a, $b, $acc
        .end fma
        .mark "after fma"                // before the next SASS row
        FADD $acc, $acc, 1
    }
}
```

- **In CUDA:** `__mark__("name");` is a statement of its own. A build turns it into `((void)0)` padded to its
  own width, so nvcc emits the same bytes as without it. The mark sits before the first SASS row of the next
  source line that has rows. A line compiled several times (unrolled, inlined) gives one mark per copy,
  named `name · k/N`. A build drops only the mark: code written around it to serve it, such as
  `if (warp == W) { __mark__("x"); __syncwarp(); }`, stays and can change ptxas's register allocation.
- **In a `__sass__` body:** `.mark name` sits before the next SASS row, and `.begin name` … `.end name`
  brackets the rows between them. The tool placed those rows, so these are exact. A name is an identifier or
  a quoted string, and directive rows assemble to nothing. A block on a build with no inline SASS apply
  beneath it lists its marks as not placed, because its rows there are the marker loop.
- **In the SASS pane:** the ⚑ column, left of `#`. Click a row's cell for Mark here, Begin bracket here
  (then click the end row's cell; Esc cancels), Rename, Remove and Show in the timeline. Alt+click is a
  quick mark. The source editor's **Timeline mark before this line** (context menu, F1) writes
  `__mark__("mark N");`, or `.mark "mark N"` inside a body, and after a build each mark's line shows the row
  it resolved to with the median of the capture on screen.

Names are 1 to 80 printable characters with no `"` or `\`, unique per kernel (a clash gets a numbered suffix
and a note); a capture takes at most 256. A file with marks still builds anywhere with one line,
`#define __mark__(name) ((void)0)`, and KernelBox's own build defines exactly that (and the same for
`__trace__`) when a file's only CUDA Explorer syntax is these calls.

CUDA and block marks live in the source. Pane marks live on the serve in `<workdir>/<name>/ktime_marks.json`
(`ktime_marks_store@1`), each with a fingerprint: pc, text, two neighbours on each side, source line, rank
among identical rows, and the cubin's hash. After a rebuild each one re-anchors and never moves in silence:
a mark found at the same pc and text, or at one row with the same text and neighbours, is placed; a mark
found by a weaker match is timed but shows ⚑? until you Confirm it; a mark with several candidates is
ambiguous (◇) and untimed; and a mark with no candidate is an orphan.
`GET /api/ktime_marks?name=&function=&patch_id=` lists every mark on that listing, resolved, and `POST`
with `op` = `add`, `rename`, `remove`, `move` or `confirm` edits the pane's marks. The MCP tool
`ktime_marks` is the same op. A caller names the rows it read by `sass_sha256` or `cubin_sha256`, and once
that listing is another build the op refuses `stale_listing` and writes nothing. Code:
`inline_sass/{rewrite,syntax}.py`, `serve/ktime_marks.py`, `webui/sassmarks.js`.

## 18. The ISA atlas

The source editor asks the SASS ISA Viewer's atlas how it reads every row of a block body
(`webui/inlineatlas.js`; it needs a SASS ISA Viewer, see [SASS_VIEWER.md](SASS_VIEWER.md)):

- **Hover** an opcode to see how the atlas reads the row (exact, reordered, close, guess), what differs, how
  many corpus rows print it, its form, the form's operands with their widths (`writes D (R 64-bit)` asks for
  an `out_64` binder), and two links: `Use <head>` and `Open in ISA Atlas`.
- **Hints** (the setting `src.atlasHints`, on by default) put a quiet dotted mark on the opcode of a row the
  atlas does not read exactly. It is advice, never an error, and the build stays the judge.
- **Ctrl+.** offers `Use <head>` when only the head changes (modifiers out of nvdisasm's order, a width
  synonym), and `Open in ISA Atlas` on every row it does not read exactly.
- **A click** on an instruction in the block, or **Alt+I**, opens its row in the ISA Atlas pane. Pick
  modifiers, operands or a form there, and **Apply to line** writes the new instruction back in place (span,
  `;` and comment kept, one undo). The next build checks the whole block.
- In the SASS pane, a row the build emitted from a block opens in the atlas like any row, and **Open line N**
  opens the block line it came from with your picks.

Only rows between a block's brace lines count, one instruction per line; labels, lone spans, `.`
directives, comments and the `else` body are skipped. An agent gets the atlas's verdicts from a dry run:
`inline_sass {name, dry_run: true}` carries `atlas`, the rows the atlas does not read exactly (`block`,
source `line`, `text`, `verdict`, `head`, `use`, `differs`; at most 32 rows), how many rows it read and found
exact, and `schema_sha256`. No atlas (no sass-isa, an arch it has no schema for, a cold arch still loading
after 10 s) is `{available: false, why}`.

## 19. Raw instruction words

A `.word` row ships the exact 128 bits you write. The design and every rule behind it are in
[INLINE_SASS_RAW.md](INLINE_SASS_RAW.md).

```cuda
__sass__(arch(sm_120a), sched(exact), in(y), out(x)) {
    {S5 W- R- B-} MOV R40, $y
    .word 0x000fca00000000000000002828297221   // FADD R41, R40, R40 {S5 Y}
    {S5 W- R- B-} MOV $x, R41
}
```

- **Spellings.** One 32-digit hex value, high 64 bits first; two 16-digit values `lo, hi`, in the order
  `cuobjdump -sass` and `nvdisasm -hex` print them; 128 binary digits, MSB first; or a dump row pasted as-is,
  with `.word` in front of the instruction line and its `/* 0x<hi> */` line left below it. `_` and `'` may
  separate digits.
- **What the block needs.** `arch(...)` names the arch the words are written for. The build asks for `exact`
  itself (`sched(exact)` or `--mode exact`), because a raw word ships pinned as written. Every text row of
  the block carries an explicit span. A raw row takes no span and no guard, because its control bits and
  predicate are in the word.
- **Registers.** A raw word names physical registers. The tool decodes it with nvdisasm, reads its
  footprint with sass_rw, and keeps scratch off those registers for the whole block. A raw word may not
  touch a binder's register, so move data through text rows (`MOV R40, $y`). `clobber(R10-R13, P0-P6)` adds
  registers the word touches that the decode does not show, and it is required, for the whole predicate
  bank, on `P2R`, `R2P`, `UP2UR` and `UR2UP`.
- **The byte lock.** No scheduler, seam or sweep pass changes a raw word. When one would need to, the build
  refuses and names the row. After apply, every raw row's final 16 bytes are compared with its word
  (`sched.raw_words.checked`).
- **The marker.** Every build with raw words carries `unverified_schedule` with `kind: "raw_words"` and the
  reason "raw words: schedule pinned as written", and shows the unverified-schedule banner. The report's rows
  carry `word`, `decoded` and `footprint`.

| Code | Means | Fix |
|---|---|---|
| `raw_arch_missing`, `raw_arch_mismatch` | no `arch(...)` on a raw block, or a build for another arch | name the arch; build for it |
| `raw_needs_exact` | the build schedules in a floor-carrying mode | `sched(exact)` on every block, or `--mode exact` |
| `raw_sb_scope` | `sb_scope` other than `block` | use `block` |
| `raw_block_row_unpinned` | a text row with no span in a raw block | add a span |
| `raw_word_control` | the word's control field breaks an encoding rule: stall 0 or 12 to 15 without yield, or scoreboard 6 | fix the control bits |
| `raw_word_undecodable` | nvdisasm rejects the word; nothing ships | write a word nvdisasm reads |
| `raw_control_flow`, `raw_pc_relative` | a branch, call, barrier or fence root (EXIT and BMOV excepted), or a word whose meaning depends on its address | write it as a text row |
| `raw_footprint_unknown`, `raw_footprint_unbounded` | sass_rw has no rule for the word, or a bank mover lacks its whole bank in `clobber` | ship classifiable words; declare the bank |
| `raw_word_touches_binder` | the word touches a binder's register | move the value through a text row |
| `raw_seam_waits`, `raw_word_needs_wait` | the word would have to gain wait bits | add the named `B` bits to the word, or put a text row before it |
| `raw_word_changed`, `raw_decode_disagrees`, `raw_word_neighbour` | a pass changed the word, the two decoders disagree, or a sweep would fold into it | report it |

**Raw EXIT and stall 0 are yours.** A raw EXIT word ships as an opaque word. The tool models nothing about
it: it is no terminator, has no `EIATTR_EXIT_INSTR_OFFSETS` entry, no drain and no warning. What it does on
silicon is the author's problem, and so is stall 0 on any opcode. A later SASS edit of a build with a raw
EXIT refuses ("EXIT metadata mismatch"). A raw BMOV also ships opaque, with the same warp-state warning as a
text BMOV, because a B-register is shared by the whole warp. The lock does not survive later edits of the
shipped cubin: a SASS text edit, a trace or a reschedule treats raw words as ordinary rows.

## 20. Force: build past a refusal that still leaves a runnable cubin

Every check still runs. With force on, a refusal whose code is on the allowlist below becomes a named
warning, `forced: <code>: <message>`, and the build goes on with the fallback the table names. This is for
synthetic microbenchmarks: a physical register forced against liveness, or a stall below the scheduler's
floor or below NVIDIA's own spacing.

- **Where to turn it on.** On one block, `__sass__(force, in(y), out(x)) { ... }` forces that block's own
  checks and the build-wide ones (the schedule floors, `raw_needs_exact`). On the whole build, use the CLI's
  `--force`, the serve's `POST /api/inline_sass {expect, force: true}`, or the setting **Build inline
  __sass__ past bypassable refusals** (`edit.inlineSassForce`). The refusal card's **Build anyway (unsafe)**
  button sends the same flag for one build.
- **Pinned stalls under force.** Under force, every spacing check is a warning, never a refusal: a timing
  floor, NVIDIA's contract for a pair (such as 29 cycles from `HMMA.16816.F16` to an `R2UR` reading its
  result on sm_120a), and the guard law. A scheduling refusal holding only such records re-runs once in
  `exact`, which has no floor layer. If `exact` refuses on its own, that refusal stands and `force.note` says
  so. The re-run keeps your stall, apart from the S1-to-S2 case of §5, and may add a wait your row needs to
  read a load result; the warning says so. Any other change to your span refuses with
  `forced_span_changed`, naming each row and field. A block's own `force` covers the pairs whose rows sit in
  that block; a pair elsewhere ships only when its block, or the whole build, is forced too, and otherwise
  the build refuses `forced_block_scope`. Each refused dependency becomes its own warning, such as
  `forced: sched_floor: Line 24: ... needs 29. Shipped as written, in exact (nvidia_mimicry refused it).`
- **The marker.** A build that bypassed anything carries `unverified_schedule` with `kind: "forced"`. It lists
  every bypassed check in `forced` (code, message, line, block), and when a scheduling refusal was forced it
  also carries `refused_mode`, `shipped_mode: "exact"` and the refused dependencies in `deps`. A build that
  needed nothing is not marked.
- **A dry run previews it.** `force` with `dry_run` builds nothing and reports what the build would bypass,
  plus the marker with `preview: true`. A dry run stops after bind, so the schedule floors are not judged
  there.
- **Registers force never hands out.** A raw word's registers, including a binder register it was forced
  over, are reserved for the whole block, so force never adds a clobber the author did not write.
- **What stays an error:** everything off the list, because nothing runnable follows it. That covers parse
  errors, an undecodable raw word, an unknown opcode, an assembler failure, the byte gate, a missing arch
  and the oracle. A scheduling refusal also stays one when it holds an `encoding` record (a span whose
  control word cannot be encoded), a `scoreboard` or `pin-plan` record, or a scheduler tier that raised.
  `hidden_desc_spacing` on sm_80 and sm_89 (§22) is never forceable, because the cost is a wrong address.

The allowlist is `inline_sass/force.py` `FORCEABLE`, the one list in the code, which this table mirrors.

| Code | Fallback when forced |
|---|---|
| `raw_register_not_free` | the register is used as written; one above the declared count grows the count to cover it |
| `write_illegal` | the row ships as written and overwrites that register |
| `read_illegal` | the row ships as written and reads whatever the register holds |
| `write_to_in` | the row ships as written and overwrites the in binder's register |
| `proxy_fence_half` | the row ships as written, without the `MEMBAR.ALL.CTA` that `fence.proxy.async` puts before it |
| `raw_word_touches_binder` | the raw word ships as written over the binder's register |
| `raw_footprint_unbounded` | the footprint is what sass_rw reports plus `clobber(...)`; the mask-selected predicates are not reserved |
| `raw_needs_exact` | the build keeps its own mode; its floors then judge the raw words, and a floor refusal is forced too |
| `ldgsts_guard_removed` | `no_ldgsts_guard`: the block's LDGSTS rows ship without ptxas's three `@!PT LDS RZ, [RZ]` rows (§21) |
| `exact_without_laws` | the build runs in `exact` on sm_80 or sm_89, where `exact` has no measured laws: your spans ship as written, and the rows left to the scheduler take NVIDIA's predicted spacing with no law checking it |
| `width_mismatch` | a binder or scratch reference keeps its register, so the operand takes the bits starting there; an operand that would reach past the value stays refused |
| `unknown_operand_width` | a binder in an operand whose width the read/write model cannot give keeps its registers, with a note; a scratch register there stays refused |
| `driver_locality_table` | the block's load of `c[0x0][0x40..0xbf]` ships as written and reads whatever the driver left in its locality table for this kernel |
| `sched_floor` | a scheduling refusal whose every record is a spacing record re-runs once in `exact`; your spans ship as written, and each refused dependency is its own warning and marker entry |

## 21. The LDGSTS guard

ptxas puts three never-executed rows before the first LDGSTS of a run on sm_90a, sm_100a and sm_120a (and on
sm_80 and sm_89 too, except at kernel entry):

```
STS [R13], R10 ;
@!PT LDS RZ, [RZ] ;      // 0x000fe20000000800_00000000fffff984: S1, yield bit 1, no scoreboards
@!PT LDS RZ, [RZ] ;
@!PT LDS RZ, [RZ] ;
LDGSTS.E [R13], desc[UR8][R2.64] ;
```

**Why.** Without them, an STS followed by an LDGSTS to the same shared address sometimes leaves the STS's
value on sm_120a: 162 wrong in 19,250 launches under noise, against 0 in 8,250 with the rows. They act as
MIO entries, not as time: one row protects, rows between them and the LDGSTS still protect, and three NOPs
in the same slots do not.

**What the build does.** Before each LDGSTS, including a raw `.word`, `inline_sass/ldgsts_guard.py` looks
for the nearest earlier instruction in the block that may touch shared memory, counting shared barriers
too. If that instruction is another LDGSTS, the run continues. Otherwise bind inserts three rows directly
before the LDGSTS, pinned to ptxas's control word. This also applies at block entry and at labels, because
the scan cannot see all predecessors. Three `@!PT LDS RZ, [RZ]` rows you wrote yourself count, and the build
then adds none. The build says where it inserted rows, with the warning "inserted the LDGSTS guard before
line N" and the report's `ldgsts_guard` list.

Not covered: an LDGSTS the compiler placed after the block, whose guard ptxas chose before the block's own
shared-memory rows existed. A block that ends with a store the compiled code then copies over needs the rows
before that LDGSTS, so write the copy in the block instead.

**Removing it.** The block option `no_ldgsts_guard` (`__sass__(force, no_ldgsts_guard, ...)`) ships the
block's LDGSTS rows without the guard, for a microbenchmark that measures the hazard. Without force it
refuses (`ldgsts_guard_removed`); with force it becomes a warning, and the build's `unverified_schedule`
marker lists it (§20). Rows you wrote yourself stay.

**The MEMBAR guard.** ptxas also writes runs of the same rows directly in front of a MEMBAR, and in a large
sm_120a corpus every such run has exactly four rows. What they protect has not been measured. A block cannot
write a MEMBAR, so a block's own rows never need them, but the build meets them in the marker loop of a
fence block (§4). The patch deletes the four rows with the fence they guard (`region._membar_guard`) only
when the run has exactly four rows, sits directly in front of the fence's MEMBAR inside the marker loop and
past its first row, has no label, and the function holds no LDGSTS and no MEMBAR outside that loop. Any other
run of the rows in a marker loop refuses `foreign_row_in_region`, with a message that names the guard. For a
MEMBAR outside the loop, the fix it names is to give the block no fence if it needs none: drop the fence
option if you wrote it, and keep the kernel's exit and any raw `.word` row out of the block.

The SASS edit verbs (`kbox sass delete`, `insert`, `text` and `text-edit`, the MCP's `sass_resize`, and CUDA
Explorer's SASS editor) check a narrower rule, on sm_120 only: a shared-memory store must not reach an LDGSTS
with no filler row between them ([SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md#the-ldgsts-guard)).

## 22. sm_80 and sm_89: the hidden descriptor

From sm_90 a global load or store names its memory descriptor (`LDG.E R4, desc[UR4][R2.64]`). On sm_80 and
sm_89 it reads a uniform register pair too, but the text never prints it (`LDG.E R4, [R2.64]`); only the
instruction word carries it. Inline SASS builds there as follows.

- **The free set keeps clear of the descriptor.** The register model reads every row's 128-bit word, so the
  units any global-memory op of the function reads leave every free set for the whole function.
- **Global-memory ops in a block.** A block may hold `LDG`, `STG`, `ATOMG` and `LDGSTS`, beside `LDGDEPBAR`,
  `DEPBAR` and every non-global row. Write a global-memory row as nvdisasm prints it on these arches
  (`LDG.E.128 Q0, [$p.64]`) or with `desc[AUTO]` (`LDG.E.128 Q0, desc[AUTO][$p.64]`, so one block source
  builds on sm_89 and sm_90a and later alike). Both mean the function's descriptor.
- **Finding it.** The matcher decodes the pair every global-memory op of the function outside the block
  reads. One pair loaded by one unguarded `ULDC.64 URk, c[0x0][0x118]` that is the only write of either half
  and dominates the block is the descriptor the block reads. With no global-memory op outside the block, the
  block loads the default slot `c[0x0][0x118]` itself into a free even pair. Anything else refuses.
- **Encoding it.** At the patch each such row is spelled `desc[URk]`, and its word is the assembler's word
  with the descriptor field set to `k` and the address-mode bit (bit 101) cleared, which equals ptxas's own
  word outside the control field for `LDG`, `STG`, `ATOMG` and `LDGSTS` on both arches. After apply the
  patched kernel must hold every encoded word bit for bit outside the control field
  (`sched.hidden_desc_words` counts them).
- **Spacing it.** The text never names the descriptor, so KernelBox names the pair in the scheduler's texts
  from the words, and the scheduler holds each reader to its own floor. The block's fresh load is pinned to
  stall 3 on sm_89 and 4 on sm_80. After apply the build walks every patched function's control flow
  (`hidden_desc.check_spacing`, reported as `sched.hidden_desc_min_gap`): every op whose word reads a pair
  must issue at least 3 cycles (a block row) or 2 (the kernel's own) after the last write of the pair on
  every path. These are NVIDIA's own minimums from ptxas code on these arches.
- **Scheduling.** `nvidia_mimicry` (the default) and `conservative` fill the rows as on other arches.
  `LDGDEPBAR` and `DEPBAR.LE SB0, k` work as ptxas emits them. The LDGSTS guard (§21) goes in on both arches.
- **What the field does.** Measurements on A100 and L4 showed that the SM ignores the field for execution
  and that it carries cache policy. Every root is still held to ptxas's exact encoding, so a GPU output match
  proves the block's ops execute and the checks above prove the field.

Limits, each a refusal by name. None can be forced, because the cost is a wrong address or cache policy, not
a slow kernel.

1. **No block touches the descriptor** (`hidden_desc_ur`): a row that names a register as its descriptor
   (`desc[UR4]`; write it plain or with `desc[AUTO]`), a `$` binder bound to the function's pair, or a row
   that writes it.
2. **The descriptor must be proven.** Several pairs (`descriptor_ambiguous`); a pair loaded from another
   slot, a custom or cache-policy descriptor (`descriptor_policy`); a load that does not dominate the block,
   or a second writer of the pair (`descriptor_not_dominating`); a pair no `ULDC.64` loads
   (`computed_descriptor`); or a global-memory op outside the block whose word names no pair
   (`hidden_desc_unread`). The last two are raised only for a block that needs the descriptor, so a
   compute-only block still builds.
3. **Unproven forms** (`hidden_desc_global_op`): `CCTL`, and a raw `.word` global-memory op.
4. **No ptxas encoding** (`hidden_desc_encoding`): `LD`, `ST`, `ATOM`, `RED` and `REDG` (for a reduction
   write `ATOMG ... PT, RZ, [$p.64], $v`), compare-and-swap (`ATOMG.E.CAS`), a row without one 64-bit address
   (`[$p.64]`), and a row whose plain spelling assembles while its `desc[UR]` spelling does not. The encoding
   takes only the four proven roots, `hidden_desc.ENCODABLE_ROOTS`.
5. **Too close to a write of its pair** (`hidden_desc_spacing`): under the floors above on some path, or
   control flow the walk cannot resolve. Put the op later in the block.
6. **Schedule mode `exact` refuses** (`sched_mode`), because the scheduler's exact-mode laws cover neither
   arch. Their floor tables do, so `nvidia_mimicry` and `conservative` work, and the report's `mode_diff`
   says `unsupported`. Under `force` a build ships in exact anyway, marked `exact_without_laws` (§20).

sm_86 and sm_87 refuse at the arch gate, because they have no sass-isa schema, read/write tier or scheduler
floors. Code: `inline_sass/errors.py` `arch_supported`, `inline_sass/hidden_desc.py`,
`bind_raw._resolve_hidden_desc`, and KernelBox's `sassedit/edits_region.py`.

## 23. Timing a block: `cycles` and `print_cycles`

`cycles(t)` makes the block count its own cycles into `t`, a 32-bit variable (`cycles(t = lvalue)` declares
it, as `out` does). The body never names `t`. `print_cycles("text")` prints `text <count>` with `printf`
right after the block; alone, it counts into a variable of the block's own scope. The tool wraps the body in
ordinary block rows:

```
NOP                         {S1 W- R- B-}
CS2R.32 Vs, SR_CLOCKLO      {S2 B0,1,2,3,4,5}   start, once every scoreboard drained
<the body>                                      the last row's stall becomes F = max(2, S)
CS2R.32 $t, SR_CLOCKLO      {S15 Y W- R- B-}    end, in t's own register
IADD3 Vs, Vs, 2+F, RZ                           start + 2 + F (scheduled like any row)
IADD3 $t, -Vs, $t, RZ                           t = end - start
```

So `t` is the number of cycles from the issue of the body's first row to the issue of its last: one ALU row
counts 0, and a chain of N dependent FFMAs counts N-1 FFMA latencies. The count is what the GPU did, so it
includes issue and fetch effects past the shipped stalls. On an RTX PRO 6000, chains of 2, 4 and 8 FFMAs
counted exactly the sum of their stalls (4, 12, 28), and a chain of 16 counted 70 against 60, the same in
every lane and run. Both samples are the same `CS2R.32`, so their read delays cancel. `t` is unsigned:
`SR_CLOCKLO` wraps, and the subtraction is modulo 2^32. The pinned stalls and waits hold in every preset and
`sb_scope`. A last row with no span is pinned at `{S2 W- R- B-}`, and the build warns; give it a span to
choose its stall or to set a scoreboard. The start takes one R scratch.

A block with `cycles` refuses raw `.word` rows and a branch to its end label, because a taken branch would
skip the last row whose stall the count subtracts; put the label before a last row (`done:` then
`{S2} NOP`). It may have an `else` reference (§14), but the count exists only in the SASS, so the reference
twin leaves `t` as the code before the block left it: initialize `t`, or write it in the else body, if the
code after reads it there. A block trace (§15) of such a block records no count. Rows the tool adds to the
body, such as the LDGSTS guard (§21), are timed with it.

```cuda
__sass__(inout(x), in(b), print_cycles("FFMA x3")) {
    FFMA $x, $x, $b, $b
    FFMA $x, $x, $b, $b
    FFMA $x, $x, $b, $b
}
// every thread that runs the block prints "FFMA x3 8": two FFMA latencies
```

Every thread that runs the block prints. One warp gives the cleanest count, because more warps contend for
issue. The text is printable ASCII without quotes or backslashes, at most 120 characters. `printf` compiles
to a call to the driver's `vprintf`, which the patch follows from sm_90a on. On sm_80 and sm_89 ptxas forms
the call's return address in a way the patch cannot re-aim, so any `printf` in the kernel refuses there: use
`cycles(t)` and store `t` instead. In a kernel that calls `printf`, ptxas may keep the global-memory
descriptor in R registers across the call, leaving no load the tool can copy, so every block in that kernel
with a `desc[AUTO]` row refuses `computed_descriptor`. Keep that global-memory access in CUDA, or time the
block in a kernel without a `printf`. Code: `inline_sass/cycles.py` (`wrap_rows`).

## 24. Timing CUDA code: `__clk__`

```cuda
float x = a;
__clk__("FFMA x4", x, b) {
    x = x * b + b;
    x = x * b + b;
    x = x * b + b;
    x = x * b + b;
}
o[threadIdx.x] = x;
```

This prints `FFMA x4 <count>` with `printf` right after the closing brace. The body is plain CUDA and
compiles as written, so a `__sass__` block, `__trace__` or `__mark__` inside it works as it does anywhere
else. `__print_cycles__` is the same block by its first name, and still builds.

| Header | What happens after the closing brace |
|---|---|
| `__clk__ {` | prints the count alone. When the file has two or more such blocks, each prints `line N <count>`, N being the line its header is on. |
| `__clk__("text", x, y) {` | prints `text <count>`. The text is `printf`'s format, so each conversion in it prints the next name after it, cast to the conversion's type: `__clk__("i=%d", i, v)` prints `i` as an int. Write `%%` for a percent sign. |
| `__clk__(clocks[i], x, y) {` | writes the count to the lvalue, in every thread, and prints nothing. A first argument that is not a string is where the count goes, so `__clk__(x)` overwrites `x`; name the values the body computes after it. |

One lane of each warp prints: the lowest lane that runs the block. The print form builds from sm_90a on, as
every `printf` does (§23); the store form needs no `printf`. A block inside a loop needs the store form, as
in `__clk__(clocks[i * 32 + threadIdx.x]) {`, with the printing done after the loop; the print form refuses
there before nvcc runs. The store form builds when ptxas unrolls the loop (`#pragma unroll` over a constant
trip count), and it can also build in a loop that ptxas keeps, although some such blocks still refuse at the
match.

**How it counts.** The build turns the header line into a generated `__sass__` block that reads the clock,
and the closing brace into another one that reads it again. Both captures wait on every scoreboard, so the
body's variable-latency work has finished before the close capture, and each capture issues behind a NOP.
The count has the same basis as `cycles(t)`: from the issue of the body's first row to the issue of its
last, so a single ALU row counts 0 and a chain of N dependent rows counts N-1 latencies. The scheduler sets
the stalls the count subtracts, so a build with a `__clk__` patches twice, and the reported total time
includes the first pass (`bracket_probe` in the timings). Copies of one body (an unrolled loop) share the
close block and subtract the smallest delay among them, so the other copies read high, and a warning names
them and by how much. A body that branches counts to the close block's issue, and the build's warnings say
so.

**A `__clk__` times only what its named values depend on.** Each name after the text or the lvalue passes
through both blocks, so ptxas has to do the body's work on it between the two clock reads. Without a name,
ptxas may compute a value after the close capture instead: on sm_120a it moved a chain of four FFMAs past
it. Name the inputs whose loads you do not want timed as well, such as a kernel parameter.

**The body stays between the captures.** After the patch the tool reads the patched cubin's line table and
refuses with `bracket_crossed` (`REFUSED_PATCH`) when a row from the body's lines lies outside the two
captures, unless that row runs between them in time, such as ptxas's out-of-line path for a warp that is not
converged at a shuffle. A row between the captures that is not the body's never stops the build: the build
moves such a row ahead of the start capture when its registers allow it and it touches no memory but the
constant bank, no control flow and no clock. Dead marker glue is deleted under the rules in
[INLINE_SASS_COMPACTION.md](INLINE_SASS_COMPACTION.md), and a note names any delay kept inside the body.

On an RTX PRO 6000 (sm_120a, one warp, three runs each), four dependent FFMAs read 12, the same as a
`__sass__` block's `cycles(t)` around them. An empty body read 0, eight dependent FFMAs in a loop 28, four
independent FFMAs 3, two independent IADDs 1, and a nested `__sass__` block of two dependent FFMAs 4, each
the sum of the stalls from the body's first row to its last. Four dependent loads read 3562 to 3999, through
the last load's arrival, as the build's warning says.

These refuse before nvcc runs:

- a header that is not `__clk__ {`, `__clk__("text", names...) {` or `__clk__(lvalue, names...) {` on a line
  of its own, or a `}` that shares its line with other code, since the proof finds the captures by their
  lines;
- text that is not printable ASCII of at most 120 characters without quotes or backslashes, a conversion it
  may not print (`%s`, `%p`, `%n` or a `*` width) or one with no name left to fill it, an lvalue with a `;`,
  `{` or `}` in it, and names that are not distinct identifiers;
- a print form inside a `for`, `while` or `do`;
- `return`, `goto`, or a `break` or `continue` that leaves the body, since the close capture and the print
  or store would not run on that path.

Each name must be a variable in scope that already holds a value, that the code may write (not `const`),
and that is 4, 8 or 16 bytes wide. Copy a `const` kernel parameter into a local and name the local. A
`__clk__` nested in another one's body counts inside the outer window. A `__clk__` may not sit in a
`__trace_diff__` body or an `else` reference body. Code: `inline_sass/bracket.py` and `rewrite._lower_clk`.

## 25. One source, two kernels: `__ref__ { A } else { B }`

```cuda
const float4 v = x[at], b = bias[c];
__ref__ {
    y[at] = gelu_exact(v, b);         // the reference
} else {
    y[at] = gelu_tanh_form(v, b);     // the new kernel
}
```

A `__ref__` block keeps the reference and the new kernel in one file. The kernel you build is the new one,
where each block is its `else` branch. The reference, where each block is its first branch, is this
source's reference: CUDA Explorer builds it as the kernel's twin `<name>__ref` (part of its kernel, as §14
says), with the same flags, defines and build settings, when something asks for it, and never pins it. So
every comparison against this source's reference works on the pair with nothing set by hand:
`ref_compare {name, function}` while nothing is pinned, `run {name, function, compare: true, ref:
"stated"}`, `sass_diff`, the header's **Compare vs ref**, and `ktime_diff` or `h5_diff` between a run of
each.

- A block becomes the text of one branch, as `#if`/`#else` would make it, and the braces go too. So a name
  declared in a branch is visible after the block, and a block can stand at file scope, around two versions
  of a helper function for example.
- No line moves: `__ref__`, `else`, both pairs of braces and the other branch turn into spaces with the
  newlines kept. Each side's SASS maps to the lines you wrote, the kernel's to B's lines and the twin's to
  A's.
- Several blocks in one kernel or file are fine, and each side takes the same branch of every block.
- The `else` is required. Code that only the reference runs takes an empty one, `__ref__ { A } else { }`.
- Nesting refuses: write the inner choice out in full in both branches of the outer block.
- A block cannot be the unbraced body of an `if`, `for`, `while`, `else`, `do` or a function, so brace it:
  `if (c) { __ref__ { ... } else { ... } }`.
- `__sass__`, `__trace_diff__`, `__trace__`, `__mark__` and `__print_cycles__` work inside either branch, and
  each side has only its own branch's. The twin's `__sass__` blocks patch right after its build.
- `__ref__` inside a `__sass__` block or its `else` refuses. In a comment or a string it is only text. Like a
  `__sass__` block, it goes in a `.cu` file, and a header that holds one refuses.
- A request that builds the twin reports `ref_blocks`: `{ok: true, ref_name, version_id, blocks}`, or
  `{ok: false, stage, error}` when the reference side did not build or patch. A compare against it then
  refuses, and the pin stays as it was.
- The twin has no launch plans of its own: it launches with its kernel's (`serve/plan_names.py:plan_owner`),
  so a run of `<name>__ref` by name and a compare's reference side launch the same. A plan save naming the
  twin refuses `part_of_kernel`.
- `inline_sass_ref` refuses a source with `__ref__` blocks (code `ref_blocks`), since the blocks already
  state its reference.

Code: `inline_sass/ref_blocks.py` and `serve/ref_blocks_build.py`.

## 26. Arrays

A binder may name a whole array whose length is fixed when the kernel compiles:

```cuda
#define N 8
__sass__( inout(v[N] = y + N * i), in(k) ) {   // y is a float*, so the length is written
    FMUL $v[0], $v[0], $k
    FMUL $v[7], $v[7], $k
}

float acc[8];                                   // the length comes from the type
__sass__( out_x128(acc[]), in_64(src) ) {
    LDG.E.128 $acc.q0, desc[AUTO][$src.64]
    LDG.E.128 $acc.q1, desc[AUTO][$src.64+0x10]
}
```

| Form | Meaning |
|---|---|
| `role(v[])` | the array `v`, its length taken from its type as the compiler sees it |
| `role(v[N])` | the same, and the build refuses unless `v` has exactly `N` elements; `N` is any constant expression |
| `role(v[N] = p)`, `role(v[] = a)` | declares `v` as `role(x = lvalue)` declares `x`: `in` and `inout` read `p[0]` to `p[N-1]` into it, and `out` and `inout` write it back after, to where `p` pointed when the block began; a pointer needs `N` written |
| `role_x128(...)` | any of the above, held as aligned 128-bit groups (below) |
| `role_32(v[])` and the other width suffixes | assert the element's width |

`$v[i]` is element `i`, exactly as wide as the element. `i` is a decimal or hex literal (`$v[3]`,
`$v[0x3]`), never a macro, because a row is SASS that never passes through the C preprocessor; a leading zero
(`$v[08]`) refuses too. The length in the binder, `v[N]`, is C++ and may be a macro or a `constexpr`. A wider
element takes the member suffixes of a binder of its width (`$v[2].y`, `$v[2].d1`, `$v[2].hi`), and
`!v[i]` claims its last use. An `_x128` array also has `$v.q<k>`, its k-th 128-bit group (elements 4k to
4k+3 of a 32-bit array), and `$v.d<k>`, its k-th 64-bit pair.

**Registers.** ptxas places the array, and the tool binds what it placed. Each element is its own value, in
an even pair or an aligned quad when it is 64 or 128 bits wide, and elements need not be neighbours. With
`_x128` the marker code moves the array in 16-byte pieces through 128-bit shared-memory markers, so ptxas
holds each piece in an aligned quad where the block starts and ends, and one `LDG.E.128` or `STG.E.128`
moves four 32-bit elements. The cost is that when ptxas held the values in other registers, it adds one `MOV`
per 32-bit element not already in its quad, just above the block (and below it for an `out` group). Use
`_x128` only where the block moves whole groups. Where ptxas instead keeps the array in local memory, the
build refuses and names the rows.

**Refusals**, each saying what to write instead: a name that is not an array (for a pointer, write the
length, `v[N] = p`), a length that is not a constant expression, an incomplete type, an `N` that differs
from the type's length, an element that is not 4, 8 or 16 bytes, a declared array's source that is neither
a pointer nor an array, `_x128` on an array whose size is not a multiple of 16 bytes, a second dimension
(bind one row, `in(v[] = m[k])`), an array binder written across lines, a bare `$v` or `$v.q<k>` without
`_x128`, and an index past the end (`array_index`).

**Limits.** An array holds at most 256 elements and 1,024 bytes, and in practice the 255-register file binds
first. A declared array (`v[N] = p`) is a local of `p`'s element type, so that type needs a default
constructor, and the block keeps the names `cp` and `at_<name>` for its own glue. Every instance of a block
in one compiled function binds an array at one length, so a template's `v[N]` instantiated at 4 and at 8 in
one kernel refuses with `instance_count_mismatch`. A source that is an array of unknown length, such as
`extern __shared__ float smem[]`, stops the compile with nvcc's own `sizeof` error when the length is
written; bind a pointer instead, `v[8] = smem + 0`. `in(v)` without brackets keeps its old meaning, the
array's address as a 64-bit pointer.

## 27. Preprocessor conditionals

A line of a block that holds only `#if`, `#ifdef`, `#ifndef`, `#elif`, `#else` or `#endif` chooses which rows
the block assembles:

```cuda
__sass__( inout(x), in(b) ) {
#if __CUDA_ARCH__ >= 1200
    FFMA $x, $x, $b, $b
#else
    FMUL $x, $x, $b                            // sm_90a assembles this row and the FADD
#endif
    FADD $x, $x, 1
}
```

**The compiler decides.** A condition is true exactly when the compiler's own preprocessor calls it true at
that line of that kernel's build: its `-D` flags, the plan's `[defines]`, every `#define` above the block and
in the headers, and the compiler's own macros such as `__CUDA_ARCH__`. CUDA Explorer evaluates no condition.
The marked source keeps each directive on its line, the compile keeps or drops one store per run of rows, and
the matcher reads which of them the kernel holds (contract §17). So one source built for two arches, or
built twice with different defines, gives each kernel its own rows.

A `[sass_defines]` name never reaches the preprocessor, so a condition that reads one refuses
(`sass_define_used_in_cpp`, with the line). `#NAME` after other text on a row keeps its meaning, the value of
a plan define as an immediate ([PLAN_DEFINES.md](PLAN_DEFINES.md)).

**Writing one.** A directive is alone on its line; spaces before it and a `//` comment after it are fine. It
refuses before the compile, naming its line, when it shares its line with one of the block's braces or with
`/*` or `*/`, when an `#ifdef` or `#ifndef` is not followed by exactly one name, when anything follows an
`#else` or `#endif`, when the line ends in a backslash, when an `#elif`, `#else` or `#endif` has no `#if`
above it in the block, when a branch follows `#else`, and when an `#endif` is missing. A conditional opens
and closes inside one block's braces, and it may nest. `#define`, `#include`, `#pragma`, `#error` and any
other directive refuse inside a block, in a dropped branch too.

**A dropped row is never assembled**, so a branch may hold rows that the build's arch does not have, which is
what `#if __CUDA_ARCH__` is for. The rows that stay are judged together after the compile, exactly as if the
dropped rows and the directives were blank lines. A row's own syntax error is therefore reported after the
compile, and only when that row stays. No line moves.

| In a dropped branch | What happens |
|---|---|
| the only use of a binder | the binder still holds its register at the block; an `out` that no kept row writes refuses |
| a label | a kept branch to it refuses (`label`); the same label may stand in two branches |
| a control span | goes with its row |
| `.mark`, `.begin`, `.end` | go too, and the Timeline lists the mark as not placed unless a kept mark has its name |
| an array element (§26) | the array keeps its length and its registers |
| every row of the block | refuses (`empty_body`): keep an instruction row outside the conditional, or put the `#if` around the whole block |

`cycles` and `print_cycles` (§23) count the kept rows. An `else` reference (§14) and both sides of `__ref__`
(§25) are CUDA, so a directive there is the compiler's own. The SASS pane lists the kept rows, the editor's
"dim inactive" switch dims the lines a dropped branch holds, and the patch report lists the dropped lines of
each copy of a block as `dropped_lines`.

## 28. Where things live

The engine is `src/lineinfo_split/inline_sass/`, and the serve's ops are `serve/inline_sass_*.py`. The
contract is [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md), with the deeper pages on groups
([INLINE_SASS_GROUPS.md](INLINE_SASS_GROUPS.md)), raw words ([INLINE_SASS_RAW.md](INLINE_SASS_RAW.md)),
calls ([INLINE_SASS_CALLS.md](INLINE_SASS_CALLS.md)), jump tables
([INLINE_SASS_JUMPTABLES.md](INLINE_SASS_JUMPTABLES.md)) and row deletion
([INLINE_SASS_COMPACTION.md](INLINE_SASS_COMPACTION.md)). The `kbox iterate` pre-step is described in
[ITERATE.md](../../kernelbox/docs/ITERATE.md), and the demos are in `demos/inline_sass/`.

The block option `auto_reuse`, which asked the build to set a block's `.reuse` flags itself, is withdrawn
from the editor's help, the reference and this guide, because its operand-cache model set back only about
half of ptxas's own flags. A block that names it still builds as before. The same reuse check judges the
flags you write by hand (`sched.reuse_cleared`), and today it clears some flags that ptxas sets.
