SASS editing tool family (sass_lookup / sass_analyze /
sass_reschedule / sass_resize / sass_textedit) — silicon-measured SASS analysis +
editing over kerneltools.sassedit. All
standard tier; payload-in/payload-out (no server state). Each takes
priority= and ignores it (no GPU work; an unknown class is refused).

Control words are spelled as a control span, the same text
`sass_textedit` with ctrl=true, inline SASS and KernelScope
print: {S<stall> [Y] W<sb|-> R<sb|-> B<sb,..|->}. S = stall cycles;
Y = the warp may yield (the RAW yield bit 109 is 0; no Y = raw 1,
keep issuing); W/R = the write/read scoreboard the row sets (- =
none); B = the scoreboards it waits on. Reuse bits are the
operands' .reuse in the instruction text.

sass_lookup(opcode, arch=) — pipe_class, peak, throughput stall,
dependent latency, latency-SAFE stall, notes: NVIDIA's contract
first. No cubin needed. Always available. An opcode the arch's
schema does not have (FFMA2 on sm_120a) is refused with the nearest
real forms. arch defaults to the served GPU's (sm_120a on RTX 5070 / RTX
PRO 6000, sm_103a on a B300), else sm_100a. Pass include_skim=True
to attach an `isa_skim` field with valid modifier tokens,
operand forms, family description and sample syntax when
packaged guides are present (`kbox_help('sm120')` for sm_120a,
`kbox_help('sass_atlas')` for instruction chapters).

`timing` (kbox-timing@1) is the timing law's record. Per dependency
row: `spacing` = NVIDIA's contract, the answer (`contract` names the
law path and NVIDIA's read count); `observed` = the silicon value, a
lower bound for an opt-in unsafe mode only when below the contract;
`floor` = their max, the least spacing a check accepts. `exceptions`
are readers that need more than safe_stall (IADD3 -> ATOMG data 14).
sm_100a and sm_103a have no contract in the law: "contract unknown".

safe_stall is a number only where a dependent latency stands behind
it; safe_stall_source says whose (contract, law, law+tables,
tables) and `fallback` labels a July-table answer. safe_stall_basis
says why it is null: 'scoreboard' (a variable-latency producer: a
dependent read waits on its write scoreboard, no stall count is
safe; min_elapsed_cycles is the measured unscoreboarded freshness
edge where a record has one), 'no-data' (no dependent latency on
this arch: the throughput stall is not latency-safe),
'contract-unknown' (the law observed a spacing, NVIDIA's contract
for it is unknown: no safety claim), 'control', or 'fixed-over-15'
(a warp MMA on sm_120a: fixed latency, no scoreboard, longer than
the stall field; the stalls before a reader must sum to
mma_result_cycles). HMMA.16816.F32: D0/D1 and D2/D3 after 28 / 28,
the next MMA reading D as C (chain) or as A/B after 29; `observed`
20 / 28 / 1 are silicon lower bounds, unsafe mode only. A row with
no contract answers null (its silicon value stays in observed).
no_data lists the missing facts; evidence cites the records that
set a value. throughput_stall is the law's cadence
(throughput_source 'law') where it has one; the stall field tops
out at 15: throughput_stall_capped says when an op is slower, and
issue_interval_cy is its issue interval (e.g. 65 for B300 IMMA).

sass_analyze(cubin_b64, kernel=, arch=, max_rows=512) — per-
instruction disasm + its control span (`control`, which nvdisasm
hides) + safe_stall/safe_stall_basis + hazards + predicate-channel
advisories. `hazards` are the scheduler of record's verify findings,
the check the edit gate runs: {kind, producer, consumer, reg, floor,
achieved, line} with the fix in `line`; the compiler's own words can
appear (the gate refuses only what an edit adds). For a cubin this
server compiled and nothing has edited, the raw, war and waw pairs
the scheduler accepts as the compiled kernel's own schedule are left
out and counted in `hazards_own_accepted` (`hazards_own_routed` of
them timed over a branch, as compiled by NVIDIA). null plus
hazards_error when that check cannot run here; table_hazards are
per-opcode table hints, not a verdict. Needs nvdisasm (branch on
server_status.capabilities.sass_analyze). table_hazards use
contract-first floors, never a silicon value below NVIDIA's
contract. arch defaults to the
cubin's own (ELF header); an arch that disagrees is refused.

sass_reschedule(cubin_b64, arch=, kernel=, rename=True,
regcount=, max_threads=, region=, force=False, sched=) — region is
[lo, hi] instruction indices, hi inclusive; arch as sass_analyze.
rename short-lived defs into a regcount-opened register pool and
list-reschedule every straight-line run of the kernel in one plan
(or the one region given) with the measured tables.
Proven on B200: 1.21x over ptxas BIT-EXACT on an allocation-bound
fp64 body; honest no-op (applied=false + reason) where ptxas is
already optimal — it never returns a knowingly-worse schedule.
Safety: control flow / stores / MMA / live-predicate rows split
the region; loop-carried registers are pinned; max_threads caps
the regcount bump at 65536//blockDim; regcount unset, a rename
keeps the kernel's warps per SM; a decode-back gate verifies
every patched slot re-disassembles to the plan before the cubin
is returned. The reply's schedule covers the selected kernel and
verdict covers the whole patched cubin_b64. When renaming raises the
register count, baseline_cubin_b64 holds the original with that count
and baseline_verdict gives its own schedule verdict.

Scheduling presets: sass_reschedule, sass_resize and sass_textedit take sched=,
the preset that fills the edit's rows: nvidia_mimicry (the
default), conservative, conservative_edits (the mixed mode) or
exact. An insert or text edit can also name hardware or
nvidia_mimicry+rows. The old names
exact_safe and unsafe_measured still work. Unset, the server's
sched_default setting decides (KG_SCHED_DEFAULT, --sched-default),
else nvidia_mimicry; that setting never holds a lowering. The
reply's sched says what ran: preset, source (edit, global with
via, pinned, default) and label (unverified for exact,
below_contract for a lowering, which is never verified). An
insert whose rows a span pins runs exact (source pinned) unless
sched names a preset. For a whole kernel, sass_reschedule also
accepts sched="hardware" on sm_120a, sm_100a and sm_103a.
Omit region. Hardware rescheduling needs a verdict store.
Hosted MCP refuses the request without one. Silicon measurements
can allow closer spacing than NVIDIA uses. The reply and verdict
store label the new schedule below_contract.

The verdict keeps below_contract when the labelled words remain.
An apply from a below_contract input is never verified, even after
a full refill: start again from the compiled build for that.
For a person token the verdict store lasts one call. The server
checks the returned bytes for contract violations and reports when
prior below_contract history is unavailable.

sass_resize(cubin_b64, kernel=, insert_at=, sass=, delete_at=,
expect=, span=, allow_hazard=, sched=) — LENGTH-CHANGING edit: insert SASS line(s)
before instruction insert_at, or delete instruction delete_at.
Write each line as nvdisasm prints it, every source operand
included: `FFMA R1, R2, R3, RZ`, not `FFMA R1, R2, R3`; ISETP keeps
its trailing PT. A line that leaves a source out refuses
(ElidedSourceError: the null RZ/URZ/PT it would get changes the
result, e.g. sm_80 `DFMA R4, R2, R6` = R2 * URZ + R6); the refusal
names the operand and the full spelling. Only a discarded
destination may be left out (IADD3's PT carry-outs).
Drives the proven qrc resize machinery in an ephemeral
workspace: exact-encoding decompile, automatic branch
retargeting across the resize, whole-kernel reassembly, and
(default) control-word regeneration for inserted rows via the
sass_sched scheduler-of-record — a control span pins them
instead: span='{S4 W1}' (S required; omitted W/R/B mean none;
S0 and S12-15 need Y). The raw fields stall=, wr_barrier=,
rd_barrier=, wait_mask= and yield_flag= are the older spelling
of the same pin, exclusive with span; yield_flag is DEPRECATED
and RAW: 1 = keep issuing (a span without Y), 0 = the warp may
yield (a span's Y), and alone it pins nothing. Pinned rows skip
the scheduler, so it checks them as written: a dependency they
leave short or uncovered (e.g. a variable-latency result read
with no scoreboard wait) refuses, naming the rows, register,
spacing and fix; allow_hazard=true returns the cubin anyway with
the findings in `hazards`. On sm_120, any edit (insert or delete)
that lets a shared-memory store reach an LDGSTS with no
`@!PT LDS RZ, [RZ]` row between them refuses the same way (the
LDGSTS fill rule; allow_hazard=true writes it).
A pinned producer nothing reads
passes, unless a later row rewrites a source it reads with no
read scoreboard (S4, refused even at the WAR floor). When the
check cannot run (no sass_sched bundle) a pinned insert refuses;
allow_hazard=true returns it with a NOT checked warning in
`hazards`. When it cannot compare against the input (the input
does not check), it is returned with a findings NOT verified
warning and its UNVERIFIED findings. A check whose scoreboard walk stopped at
its visit cap (X3 cfg-truncated: the verdict is unknown) refuses,
"the scheduler of record's hazard check is incomplete";
allow_hazard=true returns the cubin anyway, with an UNCHECKED line
in `hazards` and the reason in `hazards_unchecked`. Fail-closed:
a flagless insert without the bundle refuses loudly
(capabilities.sass_resize_sched), the redump is byte-verified,
and the result is nvdisasm-oracle-gated. Response: patched
cubin_b64 + n_instructions_before/after + retargeted_branches +
scheduling ('sass_sched'|'pinned'|'preserved') + inserted_rows
(insert only: per row `index`, `submitted`, `assembled` = nvdisasm's
reading of the returned bytes, `differs` = the opcode, predicate or an
operand changed, and a `note` when it did. Spacing, case, a trailing
`;`, a decimal immediate read back in hex (`1` -> `0x1`) and a branch
target read back as a label are not a change. A row that reads back
with another operand or opcode is flagged, because the bytes then
compute something other than the text you sent. (A left-out SOURCE
operand is refused before this, see above; only what the assembler
may still supply, such as a discarded destination, can differ.) When a row could not
be read back, `assembled` and `differs` are null and the `note` says
so: nothing was verified, so do not read null as no change. `index`
is the row the line really holds: the scheduler can add NOP rows
between inserted lines (sm_120a HMMA -> HMMA), listed in `nop_pads`;
when the rows cannot be matched to the lines, `inserted_rows` is left
out and `inserted_rows_omitted` says why) + hazards (when
there is something to report) + verdict: the verdict store's word
on the returned bytes (state, line, header). The resize runs
apply-project with its oracle gate, so the store's writer records
it `verified` when nvidia_mimicry's fill judged the edit from verified
words (a flagless insert into a compiled cubin this server's store
knows) and NVIDIA's contract audit reads clean. Anything else
(a pinned insert, a delete, allow_hazard, an input the store does
not know, no verifier identity) records nothing and reads
`unverified` with `why` (plain words) and `next` (run it on a GPU
against the original; how to get a verified verdict). A cubin you
upload was not compiled by this server, so an edit of it reads
unverified here. All this holds unless the same bytes already hold a
verified record (the store is keyed by the bytes: a pinned insert
that reproduces a verified output byte for byte reads verified).
An allow_hazard call that returns `hazards` marks its bytes, so
they never read verified; one that found nothing marks nothing.

sass_textedit(cubin_b64, kernel=, dump_only=, ctrl=, text=, vsass=,
ctrl_mode=, check_only=, allow_hazard=, sched=, force_words=) — WHOLE-FUNCTION text
edit. dump_only=true returns
`text`: the kernel as editable rows, `[0x<pc>] SASS ;` each, after a
`# base_sha256:` line naming the cubin (ctrl=true adds each row's
span). Send the whole text back changed: edit, reorder or delete
[0x..] rows and add `[NEW] SASS ;` rows; a text dumped from another
cubin refuses. Branches are retargeted, new and changed rows get
control words from the scheduler of record (ctrl_mode pins or manual
keeps written spans, checked by the hazard gate as for sass_resize),
and the result is oracle-gated. check_only=true returns the
scheduler's per-row verdicts (`check`), ok and verdict (ok, refuse,
or unavailable: the check could not run or finish), and no cubin.
The old spellings still work.

To try a disputed encoding, use dump_only=true and ctrl=true. Keep
the base hash, labels and original row positions. Edit the span on a
row, for example to {S12 W6}, or supply all 128 bits with a row like
`[0x10] RAW=0x000ff800000000000000000000007918;` (most significant
digit first). Send the modified text and force_words=true on the apply.
Omit sched, pins and check_only. This trial skips fill and keeps the
written bits. It still requires a fixed register count and valid cubin
metadata. Inspect forced_rows, findings and warning. The verdict also
shows inherited labels. A returned cubin_b64 is unverified even if
findings is empty. It can hang or compute wrong
results. Keep the original cubin for comparison.

Virtual registers: rows may name V0 (any R), E0/O0 (even/odd),
D0 (an aligned pair: D0, D0.y), Q0 (a quad: .y .z .w), X0 (an
octet: .0-.7), UV0/UD0/UQ0/UX0 (the UR file), VP0/UVP0
(predicates); `.vreg acc V` names one, `.set i = 0` with V{i} or
R{i*2} and `.repeat 4 as i ... .endrepeat` generate rows. Each name
gets one physical register for the whole kernel: one the kernel never
names, else one whose live ranges never meet it, else the call
refuses. vsass={on_pressure: "grow"} raises the register count
instead, "rename" moves an existing register and lists every row it
changed (vsass.renamed_rows), "fail" names the shortfall; precise=false
skips the live-range step; dry_run=true returns the allocated text
and the report only. The reply's `vsass` holds mapping (V0 -> R21),
aliases, mode and regcount {before, after}. A refusal answers {ok:
false, stage, error}: stage "vsass" adds the line (of the text you
sent), and "check", "apply" or "oracle" adds `vsass`, so a register
the error names reads back to its virtual name. A bad request (no
'# base_sha256:' line, a stale one, a bad option) is a tool error.
KernelScope's sass_textedit takes
the same text and gives the same allocation for the same cubin.
Response: cubin_b64 + n_before/n_after/added/changed/deleted +
scheduled_rows and sched_tier + sched + regcount_patch (a raised
count) + verdict, as sass_resize's. Leaving out rows that carry
control deletes them. A neighbour whose span you wrote ships that span
as written, in every ctrl mode, and the hazard gate judges the stalls
and waits across the gap. A span-less neighbour takes the deleted
row's stall (the row before, up to 15 cycles, which the apply then
settles to the shortest stall the scheduler accepts) and waits (the row
after), as the indexed delete verb does: the reply, and a check's
`check`, add control_absorb
(where each run's stall and waits went) and defuse_warnings (a deleted
write a row still reads).

Registers: a kernel that declares N registers may use only R0..R(N-3)
(the top two are reserved). An edit whose rows name a register past
that raises the kernel's declared count to cover it (highest + 3),
returns `regcount` ({kernel, before, after, register, row,
occupancy}) and says the raise and its occupancy cost first in
`warning`; keep the count by using registers at or below R(N-3). A
count past 255, a uniform register past UR79 (UR80 and up fault on
silicon) or a register past a device function's count refuses,
naming the row, the register and the fix. The same holds for every
KernelBox edit path.

Reading a refusal: line 1 is the first finding and its fix, enough
to act on. `[n] OPCODE` is a row of the edited kernel (sass_analyze's
numbering), the words say why, the parenthesis keeps the
verifier's code (S1 = a variable-latency result with no scoreboard
wait, S4 = a source overwritten before its read scoreboard, RAW /
WAR / WAW / CONTRACT / BAR spacing = a fixed-latency pair too close;
nosb = the producer sets no scoreboard), and the fix names the span
field (S<n>, Y, W<n>, R<n>, B<n>). sass_lookup's timing.status_note
says what a status (contract-unknown, variable, ...) asks of you.
Order, for each pair of rows: an uncovered result or source read
(S1, S4) leads, since a scoreboard wait covers the pair at any
spacing; else the spacing finding short by the most cycles leads,
since its fix clears the pair's others. Pairs keep the check's order,
so line 1 can be one pair's spacing finding while a later pair has
an S1.

MANDATORY workflow for `sass_reschedule`: A/B the returned cubin_b64 against
baseline_cubin_b64 (or the original when not renaming) via run_cubin and
require BIT-EXACT outputs — register renaming/reordering must never change
numeric results. (Separate note: KernelScope `bench_pair {outputs: "same"}`
checks side b's plan `atol`/`rtol` tolerances rather than bitwise identity,
and `sched(nvidia_mimicry+rows)` applies only to `sass_resize`/`sass_textedit`/`__sass__`,
never `kbox_reschedule`, and must always be labeled `below_contract`.)
Data provenance: sm_100a B200 sweep (2026-07-07) and the sm_120a guide
(`kbox_help('sm120')`). Check which measurements apply to your card.
