# Deleting proven dead inline SASS rows

When the patch replaces a block's marker code, it deletes only rows selected by a proof: dead marker
producers (contract D20), dead lane-guard glue, the original copies of hoisted rows, and the marker regions
replaced by bound blocks. It never selects a NOP by its instruction bits. The author's rows and the
compiler's NOPs survive, and the scheduler's NOP pads keep their role. This page describes how a deleted run
of rows hands its timing to the rows around it, which is called the junction.

## Folding a run

`kerneltools/sassedit/junction.py:fold_run` judges a whole run from its rows alone, before changing any row,
and calls no scheduler model. After carrying the run's live waits, it gives the predecessor the run's summed
stall, at most 15, and marks it with a `JUNCTION=` attribute. The mark records the lowest stall the row may
take (a person's explicit stall, else 1), its own yield, the old sum and the reuse flags it may keep.
Raising the predecessor never shortens an edge out of it, so the fill sees a program no tighter than the
compiler's except where the run summed to more than 15 cycles.

## Settling the junction

`apply-project` then runs the fill, even when the edit only deletes rows, and settles each marked row on the
filled words (`sassedit/plan.py:_settle_junctions`). In row order, it lowers the row to the smallest stall
the active mode's engine accepts with every other stall held (the fill's floor walk with NVIDIA's contract
and the law tables), never below the mark's floor and never above the stall the fill shipped. Every earlier
producer still in flight and every surviving consumer takes part, including alternate paths and a branch's
taken edge. On sm_80 and sm_89 the scheduler's texts name the uniform descriptor pair each global-memory word
reads (`sassedit/hidden_desc.py:name_pairs`), so the walk counts that read too.

When the model cannot see every path, the row keeps the fill's stall. That happens when the function holds an
absolute JMP, a JMXU, a jump table (BRX, BRXU or JMX) whose landings the cubin does not record, or a row whose
register reads are a guess. Settling runs inside the cubin's recorded jump-table landings, so a recorded jump
table is solved like any other branch. A hazard record's spacing belongs to its pair's shortest path, so the
solve also walks the shortest path through the row for every record whose own path bypasses it.

After settling, the scheduler of record checks the whole function again, with no reference to vouch for any
window. The lowerings alone may add no hazard record and shorten none that the filled words hold, or every
row goes back to the fill's stall. That check is why a settled stall below the compiler's own still reads
verified. In `exact`, whose fill never raises a compiler row, settling may also raise the row up to 15.

A need above 15 cycles is the fill's to meet. Minimal-pin may raise a compiler stall along the path, and
where no row can take the rest, the fill's NOP pads go right after the marked row, where the deleted rows
were (`sassedit/noppad.py:pad_plan`'s `junctions`). A function that bakes an address (a CALL's return, LEPC,
an absolute JMP or a jump table) takes no pads, so there the fold itself puts NOP carriers after the
predecessor for the run's stall past 15, each marked so that settling lowers it with the predecessor
(`junction.py:bakes_addresses`).

In a forced build (`__sass__(force, ...)` or a forced request), a dead run whose predecessor is a row the
author pinned is kept rather than folded (`inline_sass/removal.py:plan_folds`). The fold would give that row
the run's stall, and settling would leave it at what the next row needs, so a span that force ships as
written would change. The kept run holds the compiler's own spacing at the seam, so the rows on both sides
ship as written. Unforced builds fold as above.

## Yield, reuse flags and waits

A settled stall below 12 gets the row's own yield back and the reuse flags the mark kept. From 12 up, the row
ships with yield 0 and no reuse flags. The mark keeps the predecessor's flags only when every deleted row was
a yield-1 NOP, because any other deleted row may have been the operand cache's only invalidation. The delete
report records the old stall sum, and `apply-project`'s `junctions` facts record, per junction, the row, its
origin, the old sum, the fill's stall, the model's need and the shipped stall.

A shorter compiler stall can keep the build's verified verdict. `apply-project`'s verified record requires
every kept compiler row to keep a stall no shorter than the compiler's, and it judges a settled row on its
shipped stall. The exemption (`sassedit/plan.py:_gap_rows`) needs two things: the edit deleted the row's next
pre-edit row, and the row cannot branch (`sassedit/sched.py:may_branch`). The fill's reference holds such a
row at its pre-edit address with nothing at the next one, and the reference miner ends every window at that
gap, so the shorter stall vouches for no window and the fill's floors judge every path through it. A row that
may branch has a taken edge along which a window never meets the gap, so a shorter stall there reads
unverified. An apply whose only edits are deletions runs the fill, so it can read verified.

Waits move to the first following non-NOP row, and a raw word stops that search. An entry kernel drops wait
bits whose indices no surviving row sets, while a device function keeps them, because callers may have
pending events. A branch target cannot receive a carried live wait. If the receiver has an `AUTOSEAM` token,
the inherited mask and the bound word change together, so seam optimization still examines the final entry.

Deleting a row can remove a reuse-cache invalidation. The fold therefore clears reuse flags backwards through
surviving compiler rows, up to the nearest original yield-0 row or BRA. It never clears the successor's flags
or an author's reuse flag. A fold that would change an author's flag keeps the run instead, except for the
predecessor's own flags, which its mark holds until settling gives them back.

Raw-word neighbours, function edges, counted DEPBAR indices and unsafe junctions keep the whole run
unchanged. These keep decisions feed both deadness proofs until they are stable, so a kept reader keeps its
producer too. Removed scoreboard sets are cleared by control-only replacements before any run is deleted.
The patch does not retry without its deletions.

## Clock windows

Inside a `__clk__` or `cycles` window ([INLINE_SASS.md](INLINE_SASS.md) §23 and §24), a deleted run must have
no live wait: no surviving row after the start capture may set a waited index, and no branch target may
introduce another path. Otherwise the original rows remain and the clock note counts them. Hoisting uses the
same check. Clock guards and captures are ordinary pinned block rows.

A timed window can report fewer cycles because deleted rows were the tool's own glue. Its count follows the
surviving code, which is closer to the person's code than the old glue's issue slots. Settling can also keep
delay when a surviving dependency requires it, and live waits still protect pending work. Landing and pin
notes read each junction's shipped stall: a hoisted row's slot stays on a body row only when that row's
settled stall is longer than its own was (`inline_sass/patch.py:_settle_hoisted`), and a start capture's
settled stall, never below its pin, is no pin override.

Empty `__sass__` bodies refuse with `empty_body`. An all-NOP body is preserved, and its inherited waits go to
the first following non-NOP instruction. Older workspace `ELIDE`, `REQUIRED`, `CLOCK_START` and `CLOCK_END`
attributes are accepted and discarded when read.

## Checking a change

The provenance proof reads the final cubin and matches every surviving compiler and block row in order,
NOPs included, and any additional NOP must be a carrier or a scheduler pad. Branch relocation is checked by
target identity. The fill's hazard verifier independently checks every emitted function and rejects any
reported hazard path that crosses a changed junction.

`studio/kernelscope/scripts/junction_census.py` builds a corpus of inline SASS inputs and keeps one receipt
per input. Each receipt records the old stall sums of every fold, each junction's settled stall, the
emitted-function verification, the build's verdict, the nvcc, bundle pins and schema the input was built
with, and, for every junction model call, its thread CPU time, rounds, phases and outcome. Its commands are:

- `run DIR` builds every corpus input into DIR, through the pytest plugin
  `studio/kernelscope/scripts/junction_census_plugin.py`. The corpus test it drives is not part of this
  release.
- `build DIR OUT.json` summarises the receipts into a census file.
- `golden DIR --write | --check` keeps a golden of every shipped function's `.text` hash, which a change that
  must not alter output proves itself against.
- `compare BASE_DIR DIR` lists every input, function and junction that changed between two runs, and exits 1
  when one got worse, which a change that alters output on purpose proves itself with.

`run` names the receipt directory to its plugin through one environment variable:

- `KSCOPE_JUNCTION_CENSUS`: the directory the plugin writes one receipt per corpus input into.
  `junction_census.py run DIR` sets it, and the plugin refuses to start without it.
