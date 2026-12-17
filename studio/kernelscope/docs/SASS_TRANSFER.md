# SASS bulk transfer (copy, paste, download, replace) and outstanding loads

The SASS pane header has two buttons: **bulk** and **copy**.

**bulk** opens one dialog with one text box. The box starts as the complete
function on screen (including padding hidden in the listing), rendered with
the options at the top. The same box is what **Replace SASS** sends back.
The box follows the selected binary view, including an active SASS patch.

The options are explicit switches, each explained in its hover title:

| switch | what it changes |
|---|---|
| style | a preset that sets the four listing switches: `inline __sass__ body` (default), `nvdisasm listing`, `cuobjdump listing`, or `custom` once you change one |
| branch targets | how a branch names its target: `` `(.L_x_1) `` (nvdisasm), `.L_x_1` (inline body), or the absolute address `0x1a0` (cuobjdump) |
| label lines | emit `.L_x_1:` lines before the rows they name |
| addresses | a `/*0010*/` comment before every instruction |
| encodings | the 128-bit instruction words as `/* 0x… */` comments, low half then high half |
| control spans | an explicit `{S… Y W… R… B…}` span before every row |
| advanced | file encoding (UTF-8, UTF-8 BOM, UTF-16 LE BOM) and line endings (LF, CRLF) for `download` |

The whole difference between the nvdisasm style and the cuobjdump style is
the branch-target spelling plus the label lines. Everything else is the same
rows. The default is the inline body: bare labels, control spans on, no
addresses, no encodings. Changing a switch regenerates the box when it is
unedited; an edited box keeps its text and the status line says to press
**revert**.

The buttons above the box: **copy** (to the clipboard), **paste** (replace the
box from the clipboard), **revert** (regenerate the box from the listing on
screen), **download** (save the box as a file), **file…** (load a file).
Dropping a text file on the SASS pane opens the dialog with it loaded.
UTF-8 and BOM-marked UTF-16 LE/BE files are accepted.

The one-click **copy** in the header copies the listing with the last options
used in the dialog. They persist as the `sass.bulkOpts` setting. The button
always shows.

**Replace SASS** assembles the box as the complete replacement function.
The dialog names the function; a function change or stale compile stamp
prevents applying to the wrong base. The original binary's history remains
available for Undo and Redo. Run, time, timeline and profile use the activated
cubin through the existing active-patch selection.

The **input** select says what the box holds. `auto` (default) sniffs it:
the editor's own text (the `# qrc-human-sass` banner, or an `[0x10]` / `[NEW]`
origin token on every row) is `editor rows`; anything else is a `listing`.
The face of the auto option shows which one it picked. Pick `listing` or
`editor rows` by hand when the sniff is wrong: a hand-written listing that
carries `[0x10]` origins on every row and uses labels or absolute targets is
a listing.

A listing without addresses uses positional identity and must contain the
original instruction count. For insertions/deletions, retain original
addresses (`/*0010*/` or `[0x10]`) and mark inserted rows `[NEW]`. Labels
refer to positions in the pasted listing; numeric targets refer to the
retained addresses. The importer translates these to the assembler's branch
conventions, retains the base dump's canonical text for unchanged
instructions (preserving their exact words), and hands the result to the
`sass_textedit` transaction ([SASS_EDIT.md](SASS_EDIT.md)). Unresolved or unsupported targets fail
before any binary is published. Branches involving new rows require the
editor-rows path and its relative offsets. Editor rows are passed to the
assembler verbatim. NVIDIA metadata and hex comments are ignored on import:
instruction text and explicit control spans are authoritative. Full
cuobjdump/nvdisasm outputs select the named function; the other function
sections are ignored.

The **controls** select says what an explicit control span means: by
default spans pin their words and other edits are scheduled normally. The
dialog also offers fully automatic and manual control modes. Assembler,
scheduling and oracle refusals stay visible in the dialog; a successful
replacement refreshes the main SASS/dataflow panes and creates a normal
immutable history entry. Scheduler advisories from manually pinned words are
also shown. The server advertises `sass_import_available` and accepts
`import_format: "listing" | "hsass"` on `/api/sass_textedit`, alongside the
usual `text`, `base_sha256`, and `ctrl.mode` fields.

**B in flight** toggles a column in both list and block views (also under SASS
settings). Each number is the outstanding **LDG payload bytes per 32-thread
warp after that instruction**, at the gap before the next row. A number that
ends in `?` (`512?`) is an estimate. An empty cell means no bytes, or probably
none when it is an estimate (the tooltip says which). A bare `?` means this
instruction or one above has no control bits, so there is nothing to go on. The
tooltip says the same in words and gives the bytes per thread and each
scoreboard's outstanding payload.

Two passes run in one walk down the listing, and a row shows the exact count
when that is known and the estimate otherwise.

The exact pass never carries a count across a join: at the first row of a block
that does not continue the block before it through its one fall-through,
not-taken-branch or sync edge (a branch target, a loop header, the row after a
call, a local subroutine's entry; the bank model's rule, `bankmodel.join_rows`),
the count of every scoreboard an LDG of the listing completes on is unknown (of
all six after a call, whose callee's loads the listing does not show), and a
guarded LDG makes its scoreboard's count unknown. A wait on a scoreboard, or a
`DEPBAR` draining it, makes its count known (zero) again, and a row is exact
only when every scoreboard's count is known. A partial `DEPBAR` threshold over a
pending scoreboard, an LDG with no completion scoreboard, or an unresolved
indirect branch (`flags.indirect_branch_unresolved`, whose targets may loop back
to a load) leaves the exact count unknown from there on.

The estimate assumes the whole warp took the branches above the same way and
every lane loaded, and four more things: a join holds the fullest of each
scoreboard's ways in, a nonzero `DEPBAR` leaves the newest loads because loads
on one scoreboard complete in issue order, a callee's own loads and waits are
not counted at its return site, and a local subroutine's entry holds what was in
flight at its calls. For each of the six scoreboards it keeps a queue of the
per-thread sizes of the loads on it, in issue order (the newest 63 one by one
and the bytes of the older ones, since a `DEPBAR` threshold is at most 63, so a
long run of loads with no wait stays linear). A wait clears the queue,
`DEPBAR.LE SBn, 0` clears it too, and `DEPBAR.LE SBn, k` keeps the newest k
loads, on the assumption that loads on one scoreboard complete in issue order.
A threshold above 63 cannot be encoded, so in hand-edited text it changes
nothing.
Every LDG, guarded or not, joins its write scoreboard's queue, and an LDG with
no completion scoreboard (7, or anything that is not an integer 0-5) is not
counted, since nothing shows when it completes.
At a join each scoreboard takes the fullest queue among the end states of the
predecessor blocks above the row (forward edges of any kind, call edges
included, so a callee's own loads are not counted at its return site). A local
subroutine is reached only by its call, whose edge goes to the return site, so
the entry block (the one row 0 starts) reaches none of its blocks by any edge.
The flow's `calls` field lists every row its CFG reads as a call (`CALL`,
`CALLU`, and never one that cannot be taken, such as `@!PT CALL`) with the
block its label or in-function hex offset (`CALL.REL 0x50`) names, or null for
any other target: an absolute or register one (`CALL.ABS 0x...`, `CALLU R8`,
`CALL.REL R8 0x60`) or one outside the function (a non-inlined device function,
`vprintf`). The call edges cannot say this, because the CFG
relabels a call's continuation edge `back` when the call ends a rotated loop's
body. A callee's first row is a join: it takes the fullest merge of its
predecessors above (such as a subroutine that falls into it), the states at the
calls above that name it, and the states at every call above with no label
target, since an absolute or register call may reach any subroutine. It is never
exact while it has a caller. The
blocks the entry cannot reach form regions, and a region's entry is the first
such block, in listing order, that no earlier unreached block reaches. A region
entry that no call names, and that has no predecessor above, takes the fullest
merge of the states at every call above it, even when it opens with a loop
header that a back edge enters. Inside a region a join with no predecessor
above, such as a rotated loop's body, keeps the state of the row above, as does
any other such join, for example a loop header the entry reaches only from
below. A flow from an older serve has no `calls`, so the `call` edges give the
call rows and every region entry takes the merge of all calls above it.

These rules under-estimate in a few shapes, because a callee's state comes only
from calls above it in the listing:

- a recursive subroutine's call to itself, which sits below its entry;
- a callee placed above its caller;
- a block above a subroutine's entry that only the subroutine's own back branch
  reaches, which takes the calls' state without the subroutine's loads;
- a subroutine placed before the kernel body, which has no call above it.

Two more limits remain. A region entry that no call names, reached only by
absolute or register calls, merges the states at every call above it, not only
its own. A call outside the function also has a null callee, so it merges into
every local callee, although it can never enter one: next to a local subroutine,
a `printf` or a device-function call over-estimates that subroutine's rows (an
estimate, never a wrong exact count).
Uncalled code after `EXIT`, such as a dead loop, takes that merge too, although
it normally sits in the hidden dead tail. A function with an
unresolved indirect branch has no join rows, so its listing order simply
continues. Wherever the exact count is known the estimate equals it. Only a missing control word stops both
passes, because its waits and loads cannot be followed: from that row on the
column shows a bare `?`. A control entry that is not a non-empty list (`[]`,
`{}`, or an object with numeric keys) counts as a missing one, so the row's
encoding decides, and only a string encoding of exactly 32 hex digits decodes.
Flags that are not an object and a `ctrl` that is not a list read as absent,
and `flags.indirect_branch_unresolved` counts only as the serve sends it, a
non-empty list of addresses (or `true`). In `sass_textedit`'s `bif` column the hidden dead tail
(the trap branch and NOP pad that `sass_tail.find` cuts) reads `-`.

Each row first retires the loads on waited scoreboards, then applies a `DEPBAR`,
then adds the current LDG's width to its write scoreboard, so a wait and a new
load on the same row retire the old loads before adding the new one. Read
scoreboards protect address operands and do not signal data completion.

Widths include 8/16/32/64/128/256-bit LDGs; default LDG is 32 bits per thread.
Stores, atomics, LDGSTS and cache transaction/sector sizes are excluded.
The column is hidden in reference
diff mode, where the two sides have independent outstanding loads.
