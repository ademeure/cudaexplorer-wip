# The register-bank model (`/api/sass_banks`)

The register-bank model gives, per SASS row, the register-file reads per bank, the reuse cache's
hits and hazards, and the stall cycles the row's bank conflicts are expected to cost the warp, with
the `.reuse` flags as encoded and without any operand reuse. It is a model: a law from
`bank_law.json` applied to a listing. The law was measured on sm_103a (B300) and checked on sm_100a
(B200), and every SM arch follows that one law (see "Every SM arch: the shared law" below), so every
SM arch has a column. A name that is not an SM arch gets no answer and no guess, and so does every
arch but sm_103a when the law file has no valid shared block.

Register file banks, not shared memory: this is the operand collector's bank conflicts between a
row's register reads. A shared-memory bank conflict (an unpadded transpose tile, LDS/STS lanes on
one bank) is a different unit: measure it with `profile` (NCU), whose record carries
`smem_bank_conflicts` (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`).

The SASS pane's `bank` column does not draw this reply. It draws the pipeline model's bank column,
`<n>+<m>` (even+odd) per fixed-latency row, coloured by what the model can prove, which reads this
model's reads, hits and hazards ([PIPELINE_VIEW.md](PIPELINE_VIEW.md), "The bank column").
`/api/sass_banks` still answers with the with and without stall numbers, the prefetch costs and
the `~` estimate marks.

All paths below are under `studio/kernelscope/src/lineinfo_split/`.

- Serve: `POST /api/sass_banks` (`serve/bank_ops.py`), `/api/status` `sass_banks`, and the MCP
  tool `sass_banks`.
- Model: `bankmodel.py`, its region timing `bank_timing.py`, and the operand placement
  `operand_collector.py` and `operand_timing.py`. Law: `bank_law.json`.
- Silicon evidence: sm_103a from the B300 bank campaign described in
  [REGISTER_BANKS.md](REGISTER_BANKS.md), and sm_100a from B200 timing cells replayed against the
  shared law. Every other SM arch follows the shared law by decision, not by a measurement of
  that arch.

## The model

Inputs, all exact: each row's 128-bit encoding (stall bits 105-108, yield
bit 109, reuse nibble 122-125, guard 12-15); the arch schema's port map
(sass-isa `tools/reuse_ports.py`: an operand's port is `reuse_bit - 122`;
`others` names the register operands without one); the flow's own GPR read
and write marks (`rw`, nvdisasm `-plr`: one per 32-bit register) and its
blocks and edges.

Per row, in program order within a straight-line **region** (a region
starts at a join, a branch target, a loop header, after a call, and at a
row the model cannot name):

1. **Reads.** Each distinct GPR the row reads is one read in bank
   `reg % count`. A register named by three source slots is one read too,
   taken at exactly issue + `late_offset` as a late source's read is
   (`reads.distinct = "triple_late"`, below). The model gives a bank one
   late read cycle, so a second late read in it (HMMA.SP.F32 naming R28..R31
   in three slots) is read in the row's window; no measured cell has two
   such registers in one bank. RZ, uniform registers,
   predicates, constants and immediates read nothing. A port operand's high
   halves (the contiguous aligned registers after its base that no other
   source names) belong to its port. A read on a port the schema does not
   name (a source a form with ports leaves bare, such as HMMA's
   accumulator, or any read of a form with no reuse-bit field, timed under
   `reads.forms = "all"`) may go through any port, so it **fails closed**:
   where an entry that may be live holds its register, the row is unknown
   (`?`: whether the read hits depends on that port); elsewhere it counts in
   its bank as a file read, the same through any port. After it no entry of
   its bank is certain (an unflagged read clears its port's key). Such reads
   are source slots, and the merge rules count slots. Each operand without
   a reuse bit is one slot on its own register, also when another operand
   names it (HMMA.SP with A, C and E on R28 is three slots: one late read
   under `triple_late`). The high halves such an operand may cover are one slot
   each, since the schema gives no widths. A read no operand accounts for
   is one slot. The destination (the first register operand, when the row
   writes its register) is not a source. A
   reuse flag the schema or the law cannot place makes the row unknown: a
   flag on a form without reuse bits, on a port the form does not map, or
   on an operand that is RZ or a uniform register (none of these occurs in
   ptxas output on the B300 or B200 kernels; hand-edited SASS can). A
   **positional** read (a `port_overrides` entry; no shipped law has one, because
   the sm_103a schema names PRMT's and IDP's third source and IMAD.X's middle one
   as ports) has no reuse bit yet reads
   through a measured port: it hits and clears that key; a flag there is
   only possible (MAY). A **late** read (the sources of a
   `reads.late_roots` form: MUFU, POPC, I2F on sm_103a, measured at A, B
   and C) is read after issue, has no port and never hits or clears. A form
   with no port at all (memory, XU, control) is "outside" unless the law
   says `reads.forms = "all"`: its reads are shown, not timed, and still
   leave their banks' entries uncertain.
2. **Reuse.** One entry per (port, bank), one register deep. A flagged read
   sets its own port's key; an unflagged read through a key clears it; a
   read in the other bank leaves it; a write never touches it (the stale
   hazard). A flagged read that hits keeps the value it hit, stale or not
   (nothing re-reads the file for it). A consumer whose form lacks one of
   the B/C ports is served from either entry (`bc_either`; only the retired B200 entry had it). A
   register is read from the file unless every port reading it hits. Two
   states run side by side: MUST (certainly live: the hits counted) and MAY
   (possibly live: the hazards reported), so every uncertainty (a guarded
   row, a read on an unnamed port, an unmeasured wide rule) lands on the
   safe side of each. With `clear_on_yield`, a row with control bit 109 = 0
   clears every entry of the warp after its own lookups, the ones its own
   flags set included. With `yield_row_hits = "served"` (sm_103a, so every
   arch) that row's own hits are served as any row's are, which a silicon probe
   confirmed on an RTX PRO 6000 and a B300 (REGISTER_BANKS.md, "The bank-yield
   probe"). `"value_only"`, under which they still read the file, rested on one
   B300 cell (`d_42`), which that probe overrules.
3. **Time**, by `overlap.rule`. `queue` (the retired B200 entry): `collectors` operand
   slots and one read per cycle per bank port: row i issues at
   `max(issue[i-1] + gap[i-1], end[i-K])`, and its reads start at
   `max(issue, port free)`. `prefetch1` (sm_103a): the next section. Both
   take `gap = stall` from 2 up and an issue floor at stall 0 and 1, by the
   raw bit 109: 2 cycles at 0, 1 at 1. The shipped law reads that floor
   from sass-isa's timing law (`sass-isa/timing/law.json`, `issue`
   `gap_stall1_y0` / `gap_stall1_y1`), the one per-arch timing source the
   atlas and the SM Latency Model read; `overlap.issue_floor` is the fallback
   when sass-isa is absent, and a law file passed by path keeps its own.
   `summary()` says which (`issue_floor_source`). Time runs in 1/100 cycle
   ticks, so a fractional floor is exact.
4. **Stall** is the row's marginal cost: the same region re-run from the
   state before the row with its reads capped at one per bank, until it
   rejoins the real run (the same state relative to its own issue: the
   queue, or the busy (bank, cycle) set and the carry); how much later the
   real run issues is the row's stall. **Free** = the row's conflict cycles
   (busiest bank's reads - 1) minus its stall. The walk stops after 256 rows
   (`totals.unsettled` counts rows that hit it: none on real listings, where
   walks end within ~30 rows). A walk that cannot move any later row is
   skipped (exactly: the row's reads end before the next row could issue
   and nothing waits); a test pins that skipping never changes a cost.
   **Prefetch** (`prefetch1` only, `pf`): each row with a conflict
   (with reuse) is run once more from the state before it with its early
   cycles taken (`noe`: the window starts at issue, as if another warp's
   instruction held the bank the cycle before), walked until it rejoins the
   real run; how much later the run issues is the row's `pf`. A row none of
   whose reads started before its issue loses nothing (exact: the window
   without the early cycle places the same reads), so it is not walked.
   Asking never changes any other number.
5. **Hazards.** A read that hits an entry written after it was set is
   `stale` (MUST) or `maybe` (MAY only: a guarded flag or write). A stale
   entry still live where a region ends is not reported: the read that would
   take it starts from nothing in the next block (ptxas leaves such entries).

The header total (`totals.stall`) is the listing run once, region by
region, against the same run with every row conflict-free; `row_sum` adds
the rows' own stalls (they can differ: two rows' costs can overlap).

**Evidence on the B200.** The shipped sm_100a law is the shared one. Of the 251 one-warp B200
timing cells it can replay, it gets 203 right within 0.04 cycles per row, and 15 of the 16 value
probes. The 48 cells it misses are bound by an execution pipe the bank model does not have, and
each reads slower than the model: the ALU's, IMAD's and the FMA2-class forms' (HFMA2, FFMA2,
HADD2) 2 cycles a row, F2F's 8, and the FMA sub-pipes' 4 cycles in 3 rows when an FMA2-class form,
LOP3 and FFMA take turns. sm_100a's timing law gives each of them its measured rate with the banks
left out. One LDG value probe is a cautious maybe where the B200 kept the entry. A retired B200
entry (a two-collector queue rule with either-port service, `bc_either`) once reproduced every
B200 cell it was fitted to, but a B200 run settled both rules on hardware: the either-port value
probes read fresh, and the cells that separate `prefetch1` from the queue read `prefetch1`'s
numbers.

**The three-slot read.** A register named in all three source slots is one read. On the B200,
`FFMA R12..R15, R36, R36, R36` at stall 1 ran 480 rows in 482 cycles, and bank 0 serves one read a
cycle, so two reads a row cannot fit (33 such cells, at 1.000 to 1.006 cycles per row). The read is
taken at issue + 1, as a late source's is: on the B300, a row of three even reads followed by
`FFMA R34, R34, R34` at stall 2 reads 2.5 cycles a row, where one read at its usual cycle gives
2.0. sm_120a agrees that it is one read: a stream of `FFMA R28, R28, R28` at stall 1 read 33
cycles for 32 rows, which the pipeline view gives, where two reads gave 62. A stream of such rows
cannot tell a late read from an on-time one.

**Evidence on the B300.** The sm_103a law reproduces the bank campaign's reference simulator on
the one-warp timing cells it covers, except one cell (`d_42`) that the bank-yield probe overrules.
Its 71 IMAD.WIDE cells are scored against the B300's measured laps instead, and it gets all of them
but one flagged cell (`f_03`). It reads all 99 value probes as the B300 stored them.

Not modelled: co-resident warps (they share the bank ports and have their own reuse entries),
reads that span a branch, and per-form issue floors (sm_103a memory ops: STG.E +1, STG.E.64 +4
cycles at stall 2).

## Every SM arch: the shared law

The register bank and register cache model is the same on all SM architectures, so the bank
column and the pipeline view's collector work on every SM arch, sm_89 and any arch added later
included, without a new entry. `bank_law.json` says so in its top-level `shared` block, which names
the entry every SM arch without its own one follows (`law`: sm_103a, the most complete
measurement: 376 of 378 one-warp timing cells, held-out predictions, every reuse-port position),
with `status: "ruling"`.

- `law_for(arch)` gives such an arch that entry's rules with `arch` its own, `status` `ruling` and
  `law_from` sm_103a. Its port map is its own schema's (sass-isa `reuse_ports`), except sm_86's,
  which is sm_80's (`PORT_MAP_FALLBACK`, below).
- There is one bank and reuse model for every SM arch, and only the issue gaps stay per arch.
  sm_100a's entry keeps its silicon, status and evidence and takes every rule from the shared law
  (`"rules": "shared"`): `bc_either` false and `prefetch1`. A B200 cell the shared law misses is
  reported, never fitted by a rule of its own.
- An arch's issue gaps come from its own timing law when that law measured them (sm_89 on the
  L4, sm_90a, sm_100a, sm_120a). Otherwise the model uses `shared.issue_floor`, 2 cycles at bit
  109 = 0 and 1 at bit 109 = 1, which every arch whose timing law measured its gaps shows.
  `summary()`'s `issue_floor_source` says which. The pipeline walk takes the same floor for its
  stall-1 gap on an arch with no timing law (sm_75, sm_80, sm_86).
- The 2-cycle gap of a stall-1 row at raw yield 0 is one warp's timing, not a spacing anyone may
  count on, so the scheduler must never count those 2 cycles toward a dependency. Measured on an
  RTX PRO 6000 (sm_120a): when a producer IADD3 or LOP3 writes an LDG address that the LDG reads at
  stall 1 and raw yield 0, the LDG reads the right address in all 100 of 100 launches with one
  warp, but with 10 warps per SMSP it reads a wrong one in every launch (about 93,000 to 102,000 of
  150,400 warps wrong). Stall 2 reads right at both shapes, and stall 1 at raw yield 1 reads wrong
  in every warp at both shapes. The records measure only the wrong reads. That the loaded SMSP
  sometimes issues the LDG 1 cycle after its producer rather than 2 is the inferred cause, not a
  measured issue time.
- The collector's timing is part of the one model too, so the bank model times the reads on every
  SM arch (`marginal` mode), and the pipeline view charges each bank row the bank model's conflict
  cycles (an IMAD.WIDE row pays those beyond its first 2 where the timing law's 2-cycle hold
  applies, because those 2 are the hold's, and every one of them where it does not: a row whose
  guard is off, a row at stall 0 and any row on an arch with no timing law, see
  [PIPELINE_VIEW.md](PIPELINE_VIEW.md)).
- sm_120a is no exception. Its timing law once measured a two-collector queue of its own, which
  was removed in favour of the one shared law, so sm_120a runs in `marginal` mode with cycles,
  like every other arch. On sm_120a's own 13 one-warp silicon cells the shared law (the pipeline
  view's one-warp walk) reads every window silicon reads, once each window's closing clock read is
  placed where it samples.

- What a clock read reports. The walk's `t` is each row's issue cycle, and a clock read (`CS2R` of
  `SR_CLOCKLO`) can report less in two measured cases. The next clock read and every later row
  pay the full time in both.
  - A clock read issued one cycle after a row at stall 1 that waited on its operand reads
    reports that row's wait less than its issue cycle. With a NOP between them, or with the row at
    stall 2, the clock pays the wait. On an RTX PRO 6000, 16 FFMAs that each read two even
    registers end at 31 cycles with the clock right after the last FFMA and the next clock at 34,
    and at 33 and 35 with one and three NOPs before the clock. The walk gives 32, 33 and 35, with
    a wait of 1 on the last FFMA. The B300 and B200 read such cells the same, so these are clock
    reads, not limits of the bank law.
  - A clock read right after an IMAD.HI or IMAD.WIDE at stall 1 reports that row's issue cycle
    plus one, not the hold it waits on, so probes read 2 less than the walk on the L4 and the RTX
    PRO 6000. A row that waits on that hold and is then followed by a clock read is paid in full.
  Where in the pipeline the clock is sampled is not established.
- A known limit of the shared law, measured the same on sm_120a, the B300 and the B200: on a
  dense stall-1 FFMA stream `prefetch1` falls behind as the stream grows (1 cycle low at 24 and 36
  rows, 3 at 54 and 64). Each chip reads the same difference, so it is the law's and not an
  arch's, and it is left unmodelled.
- The pipeline view's default mode (several warps per SMSP) places the reads by `prefetch1` on the
  warp's own issue slots (`pipewalk.py:_Walk._slot_hold`, [PIPELINE_VIEW.md](PIPELINE_VIEW.md)): a
  stall, a raw-yield-0 cycle or a wait is other warps' time, so it drains nothing, while rows
  issued back to back keep their early read. An RTX PRO 6000 measured both halves of that rule
  under load, at 1, 4, 8 and 10 warps per SMSP. At stall 1 a loaded SMSP pays about what one warp
  pays, never more: alternating FADD pairs cost 1 cycle a row at every load, FFMA with A and B even
  1.99 cycles a row with one warp and 1.93 and 1.90 at 4 and 8 warps per SMSP, and three even reads
  2.98 with one warp and 2.86 and 2.79 loaded. The walk reads 1, 2 and 3. Under load a conflict
  that a stall hides for one warp is paid on top of the stall: FFMA with three even reads at stall
  2 pays 1.94 and 1.93 cycles a row at 4 and 8 warps per SMSP, and FFMA A+B even at stall 3 pays
  0.94 and 0.95. The default walk reads 2 and 1.
- IMAD.WIDE.U32.X holds the next row 2 cycles, exactly like IMAD.WIDE.U32, so the timing law's
  hold applies to it too (`pipewalk.py`). This was timed on sm_120a only, with an immediate B
  (`IMAD.WIDE.U32.X R24, R29, 0x3, R32, P5`). The walk gives the same hold to every IMAD.WIDE .X
  form on every arch with a timing law, so the signed form, a register B and the other arches
  follow by inference until a cell times them.
- The bank model splits every IMAD.WIDE row into two half-rows 2 cycles apart, so it gives the next
  row stall + 2 after a row whose guard is off and on an arch with no timing law too, where the
  timing law gives no hold. After a row at stall 0 it gives 2 plus the row's gap (4 cycles on
  sm_100a). Both pipeline modes place such a row's reads by `prefetch1` and give it no hold, and
  an sm_120a cell of a guarded-off IMAD.WIDE at stall 1 read the number without the hold, so for
  that row the pipeline modes are right and the bank model's own time is not. No cell has timed a
  stall-0 IMAD.WIDE or an IMAD.WIDE on an arch with no timing law, so these stay as they are until
  one does.
- An IMAD.WIDE study on an RTX PRO 6000 and a B300
  measured a second pass at t + 2 that re-reads A and B once per slot, including twice when
  A = B. It has no early cycle, is never served by reuse, and reads no part of C. The following
  row pays a bank wait when its reads collide with those reservations. The low pass reads both
  addend registers, with C.hi a separate transaction even when it aliases a multiplicand.
  Duplicate 32-bit source slots still merge.
  Both multi-warp models reserve t + 1 and t + 2 for the wide warp. Its own stall and unit waits
  after that remain available to other warps.
- sm_86 (A10, A10G) has no sass-isa schema, so `bankmodel.py:PORT_MAP_FALLBACK` reads its SASS
  through sm_80's port map. Of 2,594 distinct words of the test kernels built for sm_86, every one
  but I2FP's (27 words, an sm_86 form) disassembles as sm_80 to the same text, and an I2FP row is
  unknown, never guessed. `sass_banks` answers sm_86, but its pipeline bank column stays empty,
  because sm_86 has no pipe catalog and so no row is fixed-latency. The walk still
  charges sm_86's rows the bank model's stall cycles, as it does a variable-latency row on any
  arch.
- The bank model does not need the timing law to choose its collector model, because no arch has
  one of its own: an arch on the shared law is answered in `marginal` mode even when the timing law
  cannot be read, and only its issue gaps then fall back to `shared.issue_floor`.
- Where a rule was measured is said only here, in REGISTER_BANKS.md and in `bank_law.json`. The UI, its tooltips and the replies' text show the model's numbers on every arch and
  name no ruling, silicon or experiment. The JSON keeps the law's own
  fields (`law.status`, `law.law_from`). `bank_law_arch` names the arch itself, because the bank model
  times the reads on every SM arch, sm_120a included.
- A quick check on an L4 (sm_89) is in REGISTER_BANKS.md, "Every SM arch".

## The law file (`kernelscope/bank_law@1`)

One entry per arch measured on its own silicon (sm_103a states the rules; sm_100a, with
`"rules": "shared"`, keeps only its record), and the `shared` block. Every field is required
and validated; a field or a value the model does not implement refuses the entry (`LawError`, in
words), so a new rule can never be silently ignored. A missing or malformed `shared` block refuses
every arch on its rules, sm_100a included, and leaves sm_103a's entry standing. `/api/status` lists the archs whose entry validates (`laws`), the refused ones
with the reason (`refused`), and the shared law (`shared`: `{law, applies_to}`, or `{refused}`),
which the SASS pane reads to offer the bank column on every SM arch.

| field | values | meaning |
|---|---|---|
| `silicon`, `status`, `evidence{}` | text | the record behind the entry; evidence ids per rule |
| `rules` | `"shared"` | the entry takes every rule from the shared law and states none (sm_100a); then only `silicon`, `status` (`measured`), `evidence` and `doc` |
| `assumed[]` | field names | rules not measured on this arch (documentation) |
| `banks.count`, `banks.of` | 1-16, `"mod"` | bank = reg % count |
| `reads.distinct` | `true` \| `"triple_twice"` \| `"triple_late"` | a register named twice is one read; named three times: `triple_late` one read at issue + `late_offset`, `triple_twice` two |
| `reads.wide` | `"each_register"` | a 64-bit operand is one read per register |
| `reads.forms` | `"ported"` \| `"all"` | whether port-less forms' reads are timed |
| `reads.late_roots` | opcode roots | forms whose sources are read at issue + `late_offset`, no port |
| `reads.measured` | `"all"` \| opcode roots | the forms the law measured; another form's row with a stall or a wait is marked `~` |
| `reuse.key`, `reuse.depth` | `"port_bank"`, `1` | one entry per (port, bank) |
| `reuse.clear_on_unflagged_read` | bool | an unflagged read clears its key |
| `reuse.write_invalidates` | bool | `false`: writes leave stale entries |
| `reuse.bc_either` | bool | a consumer without both B and C reads either entry |
| `reuse.wide` | `null` \| `"each_half"` | whether a wide operand's halves can hit |
| `reuse.clear_on_yield` | bool | a row with bit 109 = 0 clears the warp's entries |
| `reuse.yield_row_hits` | `"served"` \| `"value_only"` | whether that row's hits save their reads |
| `overlap.rule` | `"queue"` \| `"prefetch1"` | the time rule (model step 3) |
| `overlap.collectors` | 1-16 | `queue` only: K |
| `overlap.operand_lookahead` | instructions | positioned-demand visibility depth; 2 in the shared law, distinct from the four-instruction diagnostic |
| `overlap.early`, `overlap.late_offset` | cycles | `prefetch1` only: the window reaches `early` before issue; late reads at issue + `late_offset` |
| `overlap.prefetch` | `"clean_per_bank"` | `prefetch1` only: the early cycle per bank, only without a hit or a repeated register there |
| `overlap.split` | `{"IMAD.WIDE": "half_rows_bypass"}` | `prefetch1` only: forms that issue as two half-rows |
| `overlap.split_flagged` | `"estimate"` | `prefetch1` only: a split row with its own `.reuse` is marked `~` |
| `overlap.issue_floor` | cycles, or `{"y0", "y1"}` | the gap at stall 0 and 1; y0 / y1 = the raw value of bit 109 |
| `block_entry` | `"reset"` | a region starts with no entries |
| `port_overrides[]` | `{variant, operand, port 0-3, evidence}` | a positional port: a source the silicon reads through a port although the schema gives it no reuse bit |

The `shared` block:

| field | values | meaning |
|---|---|---|
| `law` | an entry of `archs` | the entry every SM arch without its own one follows |
| `status` | `"ruling"` | why: a ruling, never a measurement of that arch |
| `ruling` | text | whose ruling and when, in words |
| `evidence{}`, `doc` | text | the ruling's record and the fallback floor's evidence |
| `issue_floor` | cycles, or `{"y0", "y1"}` | the gap at stall 0 and 1 for an arch whose timing law did not measure it |

A new arch needs nothing: it follows the shared law. An arch measured on its own silicon gets an
entry with `"rules": "shared"` for its record, and a replay of its cells against the shared law
(as the B200's was). A cell the shared law misses is reported, not fitted
with a rule of the arch's own.
A rule the model lacks needs code in `bankmodel.py` and a validator value before the entry can
validate; until then the entry is `refused` and that arch has no column.

## sm_103a: the prefetch window (`overlap.rule = "prefetch1"`)

The shared rule now uses `overlap.operand_lookahead` for clean distinct ported
reads. `operand_collector.py` retains operand positions, bank reservations and
entry releases; `operand_timing.py` supplies the same placements to the standalone
bank analysis and integrated pipeline. A demand becomes visible when the row two
positions earlier first attempts collection, bounded by the previous visibility
plus its encoded gap. Its consumer can move later without losing that earlier
visibility. The RF drawing is one stage after this normalized coordinate.

This replaces the bank-count-only window for these reads on every supported SM.
It reproduces the L4 and B300 A/B and all-even tests. Reuse, duplicates, wide, late, predicated and
unported reads keep the compatibility rules below, with no unsupported claim
that a delay is unavoidable.

The following describes that compatibility rule and its original evidence.

The B300 bank campaign measured the B300 law ([REGISTER_BANKS.md](REGISTER_BANKS.md)),
and its entry in `bank_law.json` is the campaign's law plus `split_flagged`. The rules the retired B200 entry did not have:

1. **Issue and window.** Row i issues at the smallest `t >= t[i-1] + gap[i-1]
   + carry[i-1]` at which its reads fit around the reads already placed.
   One read per bank per cycle. A bank's reads take its earliest free cycles
   in `[t - early, t + 1]`; the early cycle only if that bank has no reuse
   hit in the row and no repeated register. A bank with more reads than
   its window stretches the window, and the overflow past `t + 1` holds
   the next row back (`carry`). A late read inside the window takes one of
   its cycles, so it counts in the stretch. This is "prefetch from previous
   cycles": one cycle deep, per bank.
2. **Late reads**: the sources of MUFU, POPC and I2F, and a register named
   by three source slots, at exactly `t + 1`. The model gives a bank one
   late cycle, so a second late read in a bank is read in the window (not
   measured).
3. **IMAD.WIDE** issues as two half-rows. The low pass reads A, B and both C registers.
   The high pass starts at t + 2 without an early cycle and re-reads each A/B slot, even for
   A = B. Those reads bypass reuse without clearing its entries, and read no C. The low pass
   uses the ordinary duplicate-source and port-bank reuse rules; C.hi remains a separate
   wide-operand transaction. The following row uses the bounded read window. Its delay and
   bank colour identify the high-pass read that held it. The bank cell shows the low pass
   alone, while the hover lists the later re-reads separately.
   The next row issues the row's stall after the high pass, with the existing issue floor.
   At stall 0 it comes the row's own gap after the high pass. A row carrying `.reuse` remains
   an estimate because the general port-bank law still misses some measured streams. No
   operand-subset or cell-specific correction is applied. IMAD.WIDE.U32 and .X use this split;
   IMAD.HI stays unsplit until a corresponding measurement establishes its reads.
4. **Merge**: two or more source slots naming one register are one read
   (three or more: late, rule 2). A reuse hit that serves one of the three slots
   leaves two that reach the file, which the model reads at the usual
   cycle; no cell measured a hit on a three-slot register. The bank column
   draws a three-slot register's read on its port lane at the usual place.
5. **Yield row**: bit 109 = 0 is served by a hit as any row is, then clears
   every entry after its own reads, its own flags' included (the bank-yield
   probe, which overrules cell `d_42`).
6. **PRMT's and IDP's third source at C, IMAD.X's middle source at B**: schema
   ports (an older law carried them as `port_overrides`).

No either-port service (`bc_either: false`), one entry per half of a 64-bit
operand (`wide: "each_half"`). `reads.measured` lists the forms the cells
used; any other form is timed by the same
per-bank rule and marked `~` where that rule gives it a stall or a
wait (conflict cycles the window hides change no number the cell shows). HMMA is the case that matters: its ten reads are five per bank,
so the rule stretches the window by 2 cycles, while on silicon the tensor
pipe's own issue interval may hide them. No cell measured it.

**The gates.** Every timing cell the campaign's simulator covers (378) was replayed as the B300
ran it: one lap of the cell's body from the very cubin the campaign timed, disassembled by CUDA
Explorer, repeated as a straight line through the real sm_103a port map and the shipped law. The
model's cycles per lap equal the simulator's on every cell but `d_42` (14.0 against the
simulator's 15.0). The 71 IMAD.WIDE cells are scored against the B300's measured laps within 0.2
cycles instead, because the later split-read study supersedes the simulator's high-half rule, and
of those only `f_03` misses. Each timing rule changed (no prefetch, late reads at issue, distinct
merge, no late roots, no split, a yield row's hits read from the file) misses a cell the shipped
law gets right. The 99 value probes (233 register verdicts) go through the same pipeline, and the
register a probe stored must be `stale` exactly where the model reports a stale read. Each entry
rule changed (no yield clear, writes invalidate, either-port service, no half entries), and the
three ports of rule 6 removed, miss the probes that measured them. The test fixtures for these
gates are not part of this release.

**Open.** The law file's sm_103a `issue_floor` y1 of 2.65 cycles (stall 0
or 1, bit 109 = 1) is one B300 machine's measured average (2.654 on
silicon). Other B300s issue such rows every cycle (1.000), so the timing
law calls 2.65 an anomaly of that machine and the shipped model uses 1;
2.65 stays only as the fallback. No
covered bank cell tests the floor: every retired-B200 and sm_103a cell replays
the same under a 2 / 1 floor. Replays of that machine's cells with such rows
carry its anomaly in their totals, not the model's. Co-resident warps are not
modelled. Whether an unflagged C.hi read also hits and clears
is invisible to timing (376/378 either way); the model follows the
simulator's `wide_chi: "port"`. A flagged hit keeping a stale value is the
cache's evident behavior, not a probe. A yield row's own flags are cleared
as the law text and the simulator say; no value probe flags a yield row
itself, and ptxas never does (0 of 6,374 yield rows on the 26 kernels).

**Unnamed ports.** `clr_stg` shows that a store's read of R28 leaves the
(B, even) entry; no probe measured A or C, so where an entry may hold a
store's register the row is `?`. A `vu_stg_{A,B,C}` probe, as for MUFU, POPC
and I2F, would let the law name STG's reads port-free. On the 26 B300
kernels (30,584 rows) the rule marks 2 rows `?`: an STS reading the register
the IMAD before it flagged at C. ptxas set that flag for the store, so it
likely hits there, which the old port-free reading missed. Taking "could
clear" as well as "could hit" would mark 169 rows, among them 45 of the 94
rows with a stall (all HMMA), whose own numbers no port choice changes; the
entries they could clear are already uncertain after them. The check
trusts `block_entry: reset` (assumed on sm_103a): a block starts with no
entry. 386 of the 3,598 unnamed-port rows it times on those kernels come
before any named read of the block settles their bank's keys, so an entry
a predecessor left would change them. A law value for "unknown at a join"
would turn them `?`. The schema gives no operand widths, so an unnamed
source's high halves are the aligned run of read registers after it that
no operand names. A wide unnamed source overlapping a mapped operand's
base (only hand-edited SASS does that) therefore loses that half, and a
high half that three or more operands really cover counts fewer slots
(one unnamed slot for any number of unnamed operands). Counting
every read register in the run instead would take the next operand's
registers as an HMMA accumulator's halves on 6 B300 rows (100 on the
B200).

## `POST /api/sass_banks`

Request (the listing the pane shows; `function` is echoed):

```json
{"arch": "sm_100a", "function": "k",
 "ic": ["<32 hex digits>" | null, ...],      // one per flow index
 "rw": [[[column, 0 W | 1 R | 2 RW], ...], ...],
 "regs": ["R0", ...], "blocks": [{"first", "last", "loop_header"}, ...],
 "edges": [[u, v, kind], ...]}
```

Reply, `kernelscope/sass_banks@1`, **columnar** (one flat array per field,
so a 20k-row listing is a few int lists, not 20k objects):

| field | length | per row |
|---|---|---|
| `kind` | n | 0 nothing to say, 1 modelled, 2 outside, 3 unknown |
| `why` | n | index into `reasons` for kinds 2 and 3, else -1 |
| `flags` | n | bit 0: guarded; bit 1: the law's estimate (`~`, IMAD.WIDE with its own `.reuse`); bit 2: a form the law did not measure, with a stall or a wait (`~`) |
| `reads` | 2·banks·n | All transactions per bank with reuse, then without, including IMAD.WIDE's A/B re-reads. Its bank cell and agent text show only the first pass. |
| `at`, `ops` | n+1, 3·at[n] | the row's reads `[reg, port (-1: none), flags]` (flags: 1 `.reuse`, 2 hit, 4 high half, 8 wide hit unmeasured, 16 via the other B/C entry, 32 read anyway (yield row, only under a `value_only` law), 64 positional port, 128 late read, 256 IMAD.WIDE's second half-row) |
| `conf`, `stall`, `free`, `wait` | 2·n | [with, without] per row: conflict cycles, marginal stall, hidden cycles, wait (collector or bank ports). IMAD.WIDE's first two reads per bank fit its first-pass window; its high pass has no conflict of its own. |
| `gap` | n | issue gap |
| `pf` | n | prefetch1: the stall (with reuse) the row would add if its early cycle were taken (model step 4); 0 elsewhere. Newer than the schema's first replies: the pane draws no mark without it |

plus `n`, `banks`, `arch`, `law` (the summary the key shows), `reasons`,
`hazards` (`{kind, row, reg, port, set_at, written_at}`), `totals`
(`stall`, `row_sum`, `time`, `rows`, `hazards`, `unsettled`, `prefetch`:
`{rows, cy}` of the rows with a `pf`),
`listing_sha256`, `elapsed_ms`. `bankmodel.row_view(reply, i)` reads one
row back as a dict (tests, the console). `analyze(..., hit_rows=True)` (the
SM Latency Model's call, not this op's) adds `hset`, one entry per `ops` read:
the row whose flagged read last set the entry a hit read (-1: not a hit),
for the view's guaranteed-reuse rule ([PIPELINE_VIEW.md](PIPELINE_VIEW.md), "The bank column").
It also adds the MUST entries in force before each row's reads, which the
pipeline view's reuse cache draws: `held_at` (n+1) and `held` give each row's
entries as ids into `entries`, four ints per entry (port, register, the row
whose flag set it, the row that rewrote the register after the flag or -1).
An entry kept across rows keeps its id.

Refusals, `{ok: false, stage, code, error, hint?}`: `request/bad_request`
(400, malformed listing), `request/unknown_key` (400), `law/no_law` and
`law/bad_law` (200), `ports/ports_unavailable` (200), `model/...` (an
exception, never a traceback). The UI shows `?` with the words.

Hermetic and in the serve process (no artifact read, no lane queue).
Answers are memoized by (arch, law digest, listing digest), 8 deep; the
pane asks once per listing object (the original, an active patch and a
shard peek are three objects; a re-render asks nothing). Cost: a 25.5k-row
MoE expert kernel (sm_100a) analyses in ~0.3-0.6 s CPU; on sm_103a, 26 real
kernels (30.5k rows) run at ~23 µs a row warm, and a 25.5k-row listing
dense with conflicts at ~1.3 s. The first listing of a schema also pays
the port-map load and each new encoding's route.
