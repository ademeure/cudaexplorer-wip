# SASS editing in KernelBox (humans + LLMs)

Low-friction, file-in/file-out SASS editing over `kerneltools.sassedit`, driven by silicon-measured
pipe/throughput/latency data. The analysis commands have `--json` so an LLM can drive the whole
edit→run loop. Run as `kbox sass <cmd>` (or `python -m kernelbox.sassedit <cmd>`).

`--arch`: a command that takes a cubin (`analyze`, `cost`, `diff`, `text`, `reschedule`) uses the
cubin's own arch (the SM in its ELF header); an `--arch` that names another arch is refused with
both named, and an SM outside the arch fleet is refused. With no SM, `reschedule --sched hardware`
requires an explicit `--arch`. Other commands assume sm_120a and say so on stderr.
kbox's measured tables cover sm_120a/sm_100a/sm_103a (`analyze.KNOWN_ARCHES`, read from
the tables): on another fleet arch (sm_90a, for example) `analyze` shows its rows with the table and law
columns empty and says why (its hazard list is the scheduler of record's, from that arch's bundle),
while `cost`, `reschedule` and `text --auto-stall` refuse. No arch's numbers stand in for another's.
`lookup` and `asm` have no cubin: they take `--arch`, else the selected KernelBox MCP boundary's GPU
(`KBOX_MCP_BOUNDARY`), else this machine's GPU, else the default boundary's GPU
(`rsi_core.target_arch`; one stderr line says which), and refuse when none answers or it has no
measured tables.

**Control spans.** Every command prints a row's control word as one span, the spelling of
`text-edit --ctrl`, inline SASS and KernelScope: `{S13 Y W0 R- B1,2}`. `S` = stall cycles, `Y` =
the warp may yield (the RAW yield bit 109 is 0; no `Y` = raw 1, keep issuing), `W`/`R` = the
write/read scoreboard the row sets (`-` = none), `B` = the scoreboards it waits on. Reuse bits are
the operands' `.reuse` in the nvdisasm text; outputs with no text append `reuse=0101`. The raw
flags (`control --yield`, `insert --yield`) take the RAW bit.

**Each arch gets its own answers.** The tables are keyed by arch, so `--arch sm_100a` gives B200
numbers. For example, `lookup DADD --arch sm_100a` → fp64 peak
2.0, **stall 2** (B200 full-rate fp64), vs `--arch sm_120a` → fp64 peak 0.0625, **stall 15** (consumer
crippled fp64); 64-bit conversions `F2I.F64` → **xu/8 on sm100** but **fp64/15 on sm120**. So an LLM
editing a B200 kernel gets the right stall, not the consumer one. sm_103a is measured too, and all
three arches carry full tables.

## Commands

| Command | Purpose |
|---|---|
| `info <cubin>` | kernel names + instruction counts |
| `disasm <cubin> [--kernel N]` | disassembly **with each row's control span** (`// [idx] {S.. [Y] W.. R.. B..}` — the bits nvdisasm hides) |
| `lookup <opcode> [--json]` | pipe_class, issue_port, peak, throughput_stall, dependent_latency, safe_stall, **pipeline_split** (sub-pipes: fmaheavy/fmalite dual-issue etc.) — **no cubin needed** (for writing a new instruction). **NVIDIA's contract first** ([design/TIMING_SOURCE.md](design/TIMING_SOURCE.md)): `timing` (`kbox-timing@1`) gives per dependency row the contract `spacing` (the answer, with its law path and NVIDIA read count), the silicon `observed` value (below the contract: a lower bound, **unsafe mode only**) and `floor` = their max; `exceptions` are readers that need more than safe_stall. sm_100a and sm_103a say "contract unknown". `safe_stall` is null unless a dependent latency stands behind it; `safe_stall_source` says whose (`contract`, `law`, `law+tables`, `tables`) and `fallback` labels a July-table answer. `safe_stall_basis` says why it is null: `scoreboard` (a variable-latency producer: its reader waits on the write scoreboard, no stall is safe; `min_elapsed_cycles` where a record measured it), `no-data`, `contract-unknown` (observed, no contract: no safety claim), `control`, `fixed-over-15` (a sm_120a warp MMA: fixed latency, no scoreboard; `mma_result_cycles` gives the cycles the stalls before a reader must sum to: HMMA F32 D0/D1 and D2/D3 28 / 28, the next MMA reading D as C or A/B 29; observed 20 / 28 / 1 are unsafe-mode lower bounds). `no_data` names the missing facts, `evidence` the records used. `throughput_stall` is the law's cadence where it has one and tops out at 15; `throughput_stall_capped` and `issue_interval_cy` give a slower op's real interval |
| `text <cubin> <idx> "<SASS>" --arch A [--auto-stall] [--stall-mode safe\|throughput] [--allow-hazard] -o out` | assemble + patch one instruction by SASS text; the replaced row's waits and scoreboards carry over (a scoreboard the new opcode cannot set, e.g. on a NOP, is dropped and said so). Hazard-gated (below) |
| `control <cubin> <idx> --stall N [...] [--allow-hazard] -o out` | Edit control fields directly. The hazard gate checks scheduling changes and skips a reuse-only change. |
| `control <cubin> <idx> --word 0x... --force-words -o trial.cubin` | [Try a disputed encoding](#try-a-disputed-encoding) by replacing all 128 bits. The output is unverified. |
| `analyze <cubin> [--json]` | per-instruction control span + pipe + stall + **latency-safe stall** (`SB` = scoreboard, `?` = no data) + the dependencies the scheduler of record's verify calls unsafe (the hazard gate's own check, each with its fix) and, on sm_120, the LDGSTS fill rule's findings (kind `ldgsts fill`); `table_hazards` in the JSON are table hints, not a verdict |
| `diff <cubin_a> <cubin_b> [--json]` | per-instruction differences (verify an edit) |
| `cost <cubin> [--json]` | static per-port cost + bottleneck + issue floor (different pipes overlap: the timing law) + latency floor |
| `reschedule <cubin> --arch A [--no-rename] [--max-threads T] [--region lo:hi] [--force] [--sched PRESET] -o out` | **rename + reschedule** of a straight-line region (NVIDIA's contract first; see below) |
| `ab <base> [<patched> \| --edit/--control/--insert/--delete ...] --kernel K --grid G --block B --buf ... --args ...` | guarded A/B: byte-exact output gate, then interleaved timing; `--remote` runs it across the KernelBox MCP boundary and also takes `--plan-file K.toml --source K.cu` (see "Remote run and A/B") |

### Try a disputed encoding

Use `--force-words` on `control`, `text`, `text-edit` or `asm` to test a pattern
the editor rejects. This option lasts for one command. The output is
**unverified** and can hang the GPU or compute wrong results. Keep the input
for comparison and use a separate output path.

When a check refuses an edit or would change or ignore a control, look for
`force_words_available` in the result. If it is true, replace `--check` with
`--force-words -o trial.cubin` and drop `--sched` and `--ctrl-mode pins`.
For MCP, remove `check_only`, `sched` and `ctrl_mode` and set `force_words`
to true. The check itself writes nothing.

```sh
kbox sass control original.cubin 1 --stall 12 --yield 1 --force-words -o trial.cubin
kbox sass text-edit original.cubin --dump-only --ctrl --text-out trial.hsass
# Edit trial.hsass, then apply the draft.
kbox sass text-edit original.cubin --from-file trial.hsass --force-words -o draft.cubin
```

For a cubin with several kernels, add `--kernel NAME` to each command. The
dump includes a `# base_sha256` line for the bytes it shows. Keep that
line on a check or an apply, including a forced apply. If a build replaced
the original, dump the new cubin and transfer the changes you still want.

The first example edits row 1, at byte offset `0x10`. The CLI takes the raw
yield bit. In the text, `{S12 W6}` sets stall 12, yield 1 and write slot 6.
Adding `Y` clears the yield bit. A row without a span keeps its existing
schedule. A new mnemonic supplies its own operand reuse flags.

To specify **every bit**, run `kbox sass asm 'NOP;' --arch sm_120a --stall 12 --yield 1 --force-words`.
Copy the integer printed after `--word` into `control` with `--force-words`,
or put `[0x10] RAW=0x` followed by the 32 hex digits and a semicolon on
that row in the draft. Use the most significant digit first. The ordinary
`asm` output shows the bytes in file order. A raw word already includes the
control and reuse bits, so omit the span and other control flags.

The checks report findings where available. A scheduler, register-budget
or disassembler objection can be the reason to run the experiment. A trial
does no scheduling, register growth, branch retargeting or automatic reuse
cleanup. Keep all slots and labels in order, retain the original base hash
and omit `--sched`, `--auto-stall`, pins, and preview flags. The dump's
`# qrc-source-kernel` must match the selected kernel even when two kernels
in the same cubin have identical layouts. An out-of-range field such as
stall 16 has no representation in four bits and still fails.
The editor also checks the cubin layout and metadata and keeps architecture
suspensions in effect. Every `EXIT` needs a matching offset in the cubin.
If nvdisasm rejects a schedule, the table check can read the instruction
with neutral timing and barriers. The output keeps your bits. To move an
`EXIT` or resize the kernel, change the layout with an ordinary edit first.

Agents can call `sass_textedit` with `dump_only=true`, edit the returned
text with its base hash, then send the text and `force_words=true` on the
apply. Inspect `forced_rows`, `findings`, `warning` and `verdict` alongside
`cubin_b64`. The verdict keeps the trial warning and any inherited
`below_contract` label. With the Python API, a refused apply can raise a `ValueError`
with `force_words_available=True`. The draft fits the original slots. Retry
with `textedit_cubin(..., force_words=True)` to test it. Assembly and cubin
metadata checks can still refuse the trial. A forced edit also refuses
to return or publish a cubin if the verdict store cannot confirm the
`force_words` record, even when the edit restores the original compiled
bytes. KernelScope can activate a trial when the disassembler can read it.
Otherwise it offers the draft and the command to write it locally.

`kbox sass ab` checks both cubins with nvdisasm. Local and remote comparisons
report each input's schedule from the local verdict store, even when timings
are withheld. JSON keeps `schedule_verdicts.baseline` and `schedule_verdicts.patched`
separate from the timing `verdict`. If nvdisasm rejects a
trial, inspect the launch with `kbox run`. Use the same arguments and
inputs as the original. For example, with an existing launch plan, preview
the request without sending work to a GPU.

```sh
kbox run trial.cubin --plan-file k.toml --source k.cu --boundary modal --gpu-type RTX-PRO-6000 --dry-run
```

If you decide to run the experiment, remove `--dry-run` and compare all
output digests with the original. A match applies only to those inputs.
The cubin stays unverified.

### Scheduling presets (`--sched`)

The scheduler of record fills an edit's rows under one scheduling preset, a row of
`rsi_core.sched_presets`. KernelBox runs five:

| Preset | What it does |
|---|---|
| `nvidia_mimicry` (the default) | NVIDIA's own spacing, raised only where a measured floor needs it. Its fill is the one apply-project records `verified` |
| `conservative` | never tighter than NVIDIA's tightest observed spacing for a pair, with FP64 pacing |
| `exact` | the bare prediction with no floor layer, labelled `unverified`; a read-only `nvidia_mimicry` audit judges every exact fill |
| `hardware` | Silicon measurements can allow closer spacing than NVIDIA uses. Whole kernels support sm_120a, sm_100a and sm_103a. Text edits and inserts require sm_120a. |
| `nvidia_mimicry+rows` | a lowering: the measured pairs at the spacing silicon was seen to need (sm_120a, sm_103a) |

The old names work on every input and read as their new ones: `exact_safe` and `nvidia_safe` are
`nvidia_mimicry`, and `unsafe_measured` is `nvidia_mimicry+rows`. Three spellings the table holds
refuse with the reason: no KernelBox fill path runs `nvidia_mimicry+throughput` (old name
`exact_fast`), and `ultraslow` and `nvidia_mimicry_nocap` are sass-isa options. The environment
postures that weaken the floors (`CONS_RISKY`, `CONS_ULTRA`, the `CONS_NO_*` A/B escapes,
`CONS_SETWAIT=0`, `SAFEFIX=0`, `EXACT_FLOORS=0`, and the old spellings `CONS_EXACT_BASE` and
`CONS_NOCAP`) are research options, so KernelBox refuses an engine built under any of them.

An edit runs the preset of the most specific level that is set:

1. the edit's own: `--sched` on `text-edit`, `insert` and `reschedule`, the MCP `sched` argument of
   `sass_reschedule` and `sass_resize`, or the `sched=` keyword of `textedit_cubin`,
   `resize_cubin` and `reschedule_cubin`;
2. the request: `apply-project --sched-mode`, which names no lowering (a caller that holds the
   grant, an inline-SASS build or an edit that names a lowering, passes its block's or edit's own
   preset there);
3. the global default: the MCP server's `sched_default` setting (`kbox mcp --sched-default`, or
   `KG_SCHED_DEFAULT` in its environment), or a library caller's own setting passed as
   `sched_default=(spelling, via)` (a KernelScope serve's), and then `KG_SCHED_DEFAULT`;
4. `nvidia_mimicry`.

Neither a global default nor the request names a lowering, so `KG_SCHED_DEFAULT=hardware`
refuses where it is read, and the MCP server does not start with one. A spelling that does not parse refuses too, naming the
setting that holds it; it never falls back to a less specific level.

**Every changed row pinned.** When every changed row of a `text-edit` (`--ctrl-mode pins` or
`manual`) or an `insert` (a span or the raw control flags) is pinned and the hazard gate judges
them, the edit runs `exact`: the rows ship as written and the gate decides, `--allow-hazard`
included, where a floor-carrying ladder would refuse first. The reply says so,
`{"preset": "exact", "source": "pinned", "note": "all changed rows pinned"}`, and text-edit's
advisory floor check of the pinned rows (`sched_verify`) still rides along. An edit that names its
own `--sched` runs what it asked for instead.

**A lowering on one edit.** `text-edit` and `insert` may name `hardware` or `nvidia_mimicry+rows`.
The edit then holds the grant that only a path writing the below_contract label gets: apply-project
records `below_contract` and each pair below NVIDIA's contract in the verdict store, the reply's
`sched` carries `label: below_contract`, the `below_contract` records and, for hardware, the rows
it lowered, and the bytes are never verified (a lowering that moved no row ships
`nvidia_mimicry`'s words, which read unverified). An arch the lowering has no data for refuses.

For a whole kernel, `reschedule --sched hardware` and `sass_reschedule` with `sched="hardware"`
run the hardware scheduler directly. Omit the row range. A hardware reschedule needs a verdict
store, including on hosted MCP. The reply and verdict store label the whole kernel
`below_contract` and record its timing-law digest. On sm_100a and sm_103a they cannot list
individual reads because the position census is missing. A reschedule still refuses
`nvidia_mimicry+rows`.

A register count change or an edit to another kernel keeps the `below_contract` label on
retained words, even if another cubin verified those words. An `apply-project` whose input
reads `below_contract` never comes out verified, even when it refills every lowered word,
because its verified-parent check is not ptxas's output for the stream after the apply. To get
a verified cubin, start again from the compiled build. A reschedule refuses to publish the
cubin if the store cannot record a required warning.

**What a reply says.** Scheduled edits return a `sched` object with `preset` (the new name),
`source` (`edit`, `request`, `global`, `pinned` or `default`), `via` for a global level
(`KG_SCHED_DEFAULT`, `mcp setting`), `label` (`unverified` for exact, `below_contract` for a
lowering), `spelled` when an old name was typed, and `note`. The CLI prints it as one line, such as
`scheduling preset: nvidia_mimicry (default)`, and an in-process caller reads the `sched_preset`
fact of the verb's result. `reschedule` keeps its engine and tier beside these keys.

### Reading a refusal

By default, a dependency that the scheduler considers unsafe stops the
write and the scheduler explains why. `kbox sass` exits 1, MCP
`sass_resize` returns the text as its error, and KernelScope's editor
shows it with a `code`. A refusal reads:

```
refused: [1] LDCU -> [8] EXIT on UR12: no scoreboard wait covers the variable-latency result; [1] sets no write scoreboard; its LDCU write is still in flight when the warp exits, and a uniform-register write must land before EXIT (S1: nosb,cls=UR,LDCU write in flight at EXIT); fix: give [1] a write scoreboard (W<n>) and make [8] wait on it (B<n>) (+1 more below)
the edit leaves 2 dependencies the scheduler of record calls unsafe; nothing written:
  [1] LDCU -> [8] EXIT on UR12: ...
  [1] LDCU -> [17] EXIT on UR12: ...
Or drop the explicit control and let the scheduler place the words (...); --allow-hazard (MCP: allow_hazard=true) writes it anyway, and the kernel may then compute wrong values
```

- Line 1 is enough to act on: the first finding and its fix. When one pair
  of rows has an uncovered result or source read (`S1`, `S4`), that comes
  first: a scoreboard wait covers the pair at any spacing, so its spacing
  findings are moot (an `LDG`'s address register overwritten one cycle
  behind it: raising the stall to the WAR floor is refused again, the read
  scoreboard is the fix). Otherwise, of several spacing findings, the one
  short by the most cycles comes first, since its fix clears the others.
- A scoreboard fix names the 2-cycle rule when the rows between are too
  short for it (`at least 2 cycles after [12] (S2 on [12])`), and, when a
  row up to the consumer already waits on a scoreboard, names it as the
  one-field fix (`or W0 alone, no other row edited: [6] already waits on
  B0`): an `insert` cannot edit the later row the generic fix waits on.
- An `S7` line on a row written with no wait (`B-`) is the wait the other
  finding's fix needs, said as `the wait [13] needs ... would come less
  than 2 cycles after the set`.
- `[n] OPCODE` is a row of the edited kernel, numbered as `kbox sass
  disasm` and `sass_analyze` number them; `on R3` is the register.
- The words before the parenthesis say why. The parenthesis keeps the
  verifier's code (rule and note) to search the docs with.
- The fix names the control field in span spelling (`S<n>`, `Y`, `W<n>`,
  `R<n>`, `B<n>`) and the CLI flag. A one-row stall fix names the new
  value (`raise the stall on [5] by 6, S8 -> S14 with Y`).
- Ways out: apply the fix; let the scheduler place the control (insert
  with no span or control flags, `text-edit --ctrl-mode auto`); or
  `--allow-hazard`, which writes the unsafe kernel and marks its bytes so
  they never read verified. For a fixed-size trial beyond that override,
  see [Try a disputed encoding](#try-a-disputed-encoding).

**Write every source operand.** The assembler fills an operand the text
leaves out with a null register (RZ, URZ, PT). That is allowed only for a
discarded destination: `IADD3 R4, R2, R3, RZ` on sm_120a is `IADD3 R4, PT,
PT, R2, R3, RZ`, the PTs being carry-outs nobody reads. A left-out source
refuses (`ElidedSourceError`), because the null changes the result: on
sm_80 `DFMA R4, R2, R6` read as `DFMA R4, R2, URZ, R6`, i.e. R2 * 0 + R6.
The refusal names the operand, the null it would have got and the full
spelling; write the instruction as nvdisasm prints it: `FFMA R1, R2, R3, RZ`,
not `FFMA R1, R2, R3`; `ISETP.GE.AND P0, PT, R5, UR5, PT`, not
`ISETP.GE.AND P0, R5, UR5` (the trailing PT is a source: `.OR PT` would be
always true).

| Code in a finding | What it means | The usual fix |
|---|---|---|
| `RAW` / `WAR` / `WAW spacing a < floor b` | two fixed-latency rows issue `a` cycles apart; the pair needs `b` | raise the stalls between them by `b - a` (each row at most S15; past that, insert rows) |
| `CONTRACT spacing a < floor b` | below NVIDIA's contract: ptxas never spaces this pair closer | the same |
| `BAR spacing a < floor b` | an issue floor after a row such as a BAR, register dependency or not | the same |
| `S1` | a variable-latency result (a load, MUFU, S2R, LDCU) is read or overwritten with no scoreboard wait covering it; at EXIT, a uniform-register write still in flight | `W<n>` on the producer and `B<n>` on the reader, or restore the wait the edit dropped |
| `S2`, `S3` | a scoreboard set on an opcode that cannot set one | drop `W`/`R` from its span |
| `S4` | a register a variable-latency op still reads is overwritten with no read-scoreboard wait | `R<n>` on the reader and `B<n>` on the overwriter |
| `S6` | a completion token (FENCE, SYNCS) is not waited before its consumer | wait the token's scoreboard |
| `S7` | a wait comes less than 2 cycles after its scoreboard is set | stalls of at least 2 between them |
| `X3` | a result or source read is in flight at a call the check cannot follow | wait every pending scoreboard before the call |
| `illegal control word` | S0 on an ordinary row, or S12-S15 without `Y` | the fix names the field |

Note words: `nosb` = the producer sets no scoreboard; `cls=R|UR|P|UP` =
the register class; `floor-met` / `sub-floor` = the gap against the
documented WAR floor (floor-met excuses only the input kernel's own rows,
never a pair the edit adds); `held` = the reader holds its sources and no
floor applies (a DMMA or a 64-bit convert on a throttled-fp64 arch such as
sm_120a, which silicon read stale behind a barrier-free overwrite at 6-48 and
3-8 cycles; a `SYNCS.PHASECHK` or a token-setting `SYNCS.CCTL`
until its own completion wait, whose read time nothing measures), so
only the input kernel's own window, unchanged or lengthened (a stall raised,
a wait added, a non-control row inserted on it), passes; `lane-disjoint` =
the two rows' guards pick different lanes.

Other refusals start differently. `workflow step 'insert-sass' failed`
means the assembler refused the text; the reason follows (`SM-ILLEGAL`,
or a form the engine cannot build right yet). `the
scheduler of record could not check ...` means the check could not run
(no sass_sched bundle); `kbox sass` exits 2.

`sass_lookup` / `kbox sass lookup` answers carry `timing.status` and
`timing.status_note`, which says what to do:
`contract` (keep at least `spacing` cycles before a reader),
`contract-unknown` (silicon observed it, NVIDIA's contract is unknown:
a minimum, not proof of safety; let the scheduler place the stall),
`fixed-over-15` (the stalls before a reader must sum to the spacing),
`variable` (no stall is safe: a reader waits on the row's write scoreboard, an
overwriter of its sources on its read scoreboard), `unknown`
(no spacing for this form) and `no-law` (only the July tables answer).

Each SASS tool call (`sass_analyze`, `sass_reschedule`, `sass_resize`,
`sass_textedit`) takes one token of the caller's SASS rate limit before any
work. That bucket has the GPU bucket's rate and burst (`KBOX_MCP_RPM`,
`KBOX_MCP_BURST`) but is a bucket of its own, so SASS calls never spend the
caller's GPU runs; a refusal says when to send the call again. At most four
`sass_analyze` and `sass_reschedule` calls run at once on one KernelBox. A
read past them waits in line for a place, for up to 60 s from the call's
start (or `KBOX_MCP_TIMEOUT` when that is shorter). One caller (one token,
or one sub-client) may use all four places while nobody else waits. Once
another caller with fewer than two waits, a caller with two or more takes no
new place, and the next free place goes to the first caller in line who
holds fewer than two, which may be the caller that just gave one back. So a
caller that finds every place taken, even by one other caller, waits for one
of those reads to end, however long they run. A caller may keep at most four
reads waiting; a fifth is refused with `busy:` at once, and a read whose
wait runs out is refused with `busy:` too. Neither refusal costs a token.

### The hazard gate on control words written as given

`control`, `text`, `text-edit --ctrl-mode pins|manual`, and `insert` with
explicit `--stall/--wait-mask/--wr-barrier/--rd-barrier` (MCP `sass_resize`
with a `span` or the raw fields) write control words as given, so the
scheduler of record does not place them. It checks them before anything is
written (`sched.pinned_edit_hazards`: `sched_check_words` on the edited
kernel). An edited row is a new row, a row whose word changed, or a row that
moved (its predecessor is not its source row's: a manual reorder keeps every
word and still changes the spacing). The edit is refused when a dependency is
left short or uncovered and an edited row sits on its path: a variable-latency result read with no
scoreboard wait (S1), a stall below a fixed-latency floor, a scoreboard set
on an opcode that cannot set one (S2/S3), an illegal control word. S1 is
checked on the words as written (`Scheduler.verify_barriers`), so it covers
a producer that sets no scoreboard and a reader that drops its wait on the
one the producer sets (`{S5 Y B0}` -> `{S5 Y B-}`); the fix names the wait
to restore. The covers are the verifier's: a wait on that index on any row
between the set and the read, a `DEPBAR.LE SBn, 0x0` that drains it, a
later same-pipe set the reader waits on; a result nothing reads needs no
wait. A source that a read scoreboard holds, overwritten with no wait (S4),
is checked the same way, and so is a register load still in flight at a
call the check cannot follow (X3 `call-unresolved`; its window is the
whole kernel). Under `pins` with a row
to schedule, the scheduler adds missing waits even to pinned rows.
`--check` lists those findings in `gate.pending`. Its trial apply reports
each changed pin in `pinned_rows_changed`, with the requested `written`
span and the `shipped` span it would produce. The check writes no cubin.
In automatic mode, `spans_ignored` counts the edited spans the scheduler
ignored. KernelBox agents get the same fields from `sass_textedit`.

When the walk of the words' own waits stops at its visit cap
(verify_barriers' blocking X3 `cfg-truncated`),
the records past the cut are lost and the verdict is unknown, so the edit
refuses, nothing written: `refused: the scheduler of record's hazard check is
incomplete: ... visit cap (X3 cfg-truncated, visits=N)` (refusal kind
`truncated`, exit 2, as for a check that cannot run). Every path that writes
words checks it: the gate (`control`, `text`, `text-edit` pins, a pinned
`insert`, MCP `sass_resize` with a span), a check that also failed
(`verify_error`, `fill_error`), and, where no gate runs, the walk of the
words the apply ships (`edit_gate.shipped_walk_gate`: a flagless `insert`, a
`delete`, a reuse-only `control --reuse`, a `text-edit --ctrl-mode auto`, a
pins edit that pins no row, and `textedit_cubin`'s library default
`allow_hazard=None`). `apply-project --sched-mode exact` judges the final
words of every kernel it changes (a pinned insert, a fill, a row replaced
in place, a deletion), refuses before it writes anything, exits 2, and takes
no override; text-edit and insert, which gate the words themselves, run it
under `sched.walk_judged_by_caller()`. The same walk gates every apply-project
plan in every mode (`plan._shipped_walk_gate`, `sched.shipped_hazards`), on the
fill's engine and inside the jump tables' landings (an EIATTR-proven BRX is
followed): a record of the shipped words that the input kernel did not carry, or
carried no worse (same rule, kind, register and scoreboard between the same input rows; no
shorter issue spacing, and at the walk's 16-cycle saturation nothing between the two
rows changed; a floor-met or held S4, at any spacing (the record's spacing is the
first path the walk found, not the shortest), stays the input's only when no
control flow changed on the window's CFG path and no row on any path between the pair
issues sooner than its source row (the pinned gate's rule: a lower stall, a row moved or
removed inside the window, a dropped wait, other scoreboards; a new non-control row only
adds issue time, and so do an inserted forward branch that passes inserted rows only,
such as ktime's guarded `BRA.U` over its probe rows, and a branch into a run of inserted
rows that ends the warp, ktime's exit stamps; the path runs over a loop's back edge for
a loop-carried pair, and is the whole kernel when a CALL, a RET or an indirect branch
hides it); a floor-met S4 excuses no sub-floor one; an X3 at a call only after an
edit that only raised stalls), refuses, kind `sched`, exit 1, nothing written. It counts what the
edit gate takes from the words as written (S1, S4, S6, an X3 load pending at a
call) and S7, a floor-met S4 the edit adds included (an all-pinned
edit once dropped a DMMA's read scoreboard at the floor's 6 cycles and shipped); an X3
the walk cannot follow (`transfer-unresolved`: no verdict), a record whose reader
is a raw word (the raw audit's dep) and, when no input kernel is given to tell the
edit's from its own, a floor-met S4 are left out. When the input's walk stops at its visit cap or
cannot run (big CUTLASS FMHA kernels on sm_100a), a record it did not report counts
only when its window holds a row the edit added or changed, or spans rows it
removed; a floor-met or held S4 counts unless its two rows and every row on its path
are the input's with the same instruction and the path rule above holds. When no fill ran (an all-pinned exact edit, an origin-preserving edit in
any mode) nothing else judged the words: a walk that cannot run (no bundle, an
engine error) or stops at its visit cap refuses too, a pure stall raise excepted
from the cut. The callers that judge the
words themselves (`resize` delete and flagless insert, a reuse-only `control`,
`text-edit`'s auto path: `edit_gate.shipped_walk_gate`) count the same records,
inside the same landings, and refuse a walk that cannot run; `--allow-hazard` writes
them with `HAZARD` / `UNCHECKED` lines. This walk is what stops an exact build whose
every row is pinned, which runs no fill, from shipping a pinned `{B-}` reader of an LDG behind a
counted `DEPBAR.LE`, and likewise a no-fill edit in nvidia_mimicry or conservative. `text-edit --check` says `refuse` with
`kind` `truncated` and exits 2, in every ctrl mode, on the controls that mode
ships (`auto` ignores the edited spans, so its check does too). `--allow-hazard` (MCP
`allow_hazard=true`) is the one override: it writes, prints an `UNCHECKED
(written anyway, --allow-hazard)` line, records `hazards_unchecked` (the
reason) in the result (MCP `sass_resize`, `textedit_cubin`'s info, the
session fact), and marks the bytes `allow_hazard` like any allowed hazard.
When the check cannot walk the words' own waits for another reason (a
sass_sched older than `Scheduler.verify_barriers`), its other findings still
refuse; with none, the words are written with a `WARNING ... scoreboard
waits NOT checked` line, except that a `text-edit` whose changed rows are
all pinned (shipped as written, nothing to fill) refuses; `--check` answers
unavailable. Rows that cannot be matched to the input's keep their
warn-and-write (below), and an SM with no scheduler tables refuses like any
other check that cannot run. A
completion-token wait the words drop is checked the same way (S6): a `FENCE.VIEW.ASYNC` or mbarrier-init token not waited before
its consumer (an async op that touches shared memory after the `.S` fence, an
async op or TMEM access after the `.T` fence) or the next `BAR`; for an mbarrier
token only the `BAR` is checked (the scheduler also waits it at the first op that
names the mbarrier, but the check does not hold edited words to that); the fix names the wait to restore. Not covered: a guard that a row
between them rewrites. The path
is every row on a path of the kernel's CFG (`sass_sched.cfg`) from the
producer to its first reach of the consumer: `[producer .. consumer]` when
no branch sits between them, plus every row a path detours through when
one does (a wait past the consumer that the path runs through before it
branches back), and the path around the loop for a loop-carried pair
(producer after consumer, or a row reading what it wrote an iteration
earlier). With no path known (a CFG that cannot vouch for its edges: a
CALL, a RET, an indirect branch; or none reaching the consumer), the whole
kernel. The
refusal names both rows, the register, the spacing and the fix.
`--allow-hazard` (MCP `allow_hazard=true`) writes it anyway and prints the
findings (MCP: `hazards`). A refusal's first line is `refused: <the first
finding and its fix>`, and `kbox sass` exits 1 on it (2 = could not run; the
inline-sass codes). A pinned edit's refusal (`hazard_gate`) can also name its
cause on the next line, before the list. It does so for an uncovered S1 or S4
record that the input kernel did not carry, whose producer's input row set
that scoreboard, when the edit took off the first wait on that scoreboard
after the producer, up to and including the consumer. The hardware must have
seen that wait: at least 2 cycles after the producer and after any later set
of the scoreboard. Every input row from the producer to the consumer must
still be there as the same instruction, side by side in its own order (a
row the edit added between them may write a register or a guard predicate
the pair reads), and none before the consumer a control transfer or a
DEPBAR, so the input had this very dependency on this path. The line reads
`[68] waited on SB5 in the input kernel, and the edit took that wait off
it; in the input kernel that wait covered every dependency below`, and adds
`, which is input row [67],` when the numbers differ. The count is of the
records the wait is shown to have covered, so a pair's spacing records are
not in it, and when that is fewer than all the listed records the line
reads "at least N of the dependencies below", because the scoreboard check
has cover rules this walk does not follow (a wait on a later load of the
same in-order queue, say). It names one wait, the scoreboard and row shown
to cover the most listed records, and nothing when no record meets the
conditions above or the edit's rows do not map to the input's
(`edit_gate.lost_waits`). A scoreboard wait less than 2 cycles after
its set (S7) refuses too, and so does `text-edit --check` on it: the check and the apply
use the same records. When the input kernel already carries unsafe
dependencies, `text-edit` and `--check` say so in a `WARNING` line. When the
input's exact bytes have a verified record that a build wrote (posture
`ptxas`), that line and `analyze`'s `hazards` leave out the raw, war and waw
pairs the scheduler accepts as the compiled kernel's own schedule, and a note
gives their count (`input_own_accepted`, `hazards_own_accepted`) and how many of
them are timed over a branch, as compiled by NVIDIA (`input_own_routed`,
`hazards_own_routed`). This holds under every preset that has the rule, the
`exact` preset included, where the finding's producer row is a guess and the
pair is matched by its kind, consumer row and register. The gate
itself still compares every pair, so an edit that shortens one refuses. These
pass without a refusal:

- a pinned producer nothing reads whose sources nothing rewrites. An S4 the
  edit adds refuses even when its spacing meets the documented WAR floor
  (`floor-met`): the verifier's default and the scheduler of record's
  `nvidia_mimicry` count it (otherwise a RED or ATOMG whose source an S2R
  rewrites would pass).
  `analyze` leaves floor-met records out (it shows a `held` one): NVIDIA's
  words carry them by the thousand, and they pass the gate by the next rule, unless an edited row on
  the record's window issues sooner than its source row (a lower stall, or a
  row moved or removed before it; inserted rows do not hide one), and unless
the edit adds, removes or rewrites a control-flow row anywhere (a retarget
counts; control rows are the ones `sass_sched.cfg`, the CFG the verifier
walks, ends a block on with anything but a fallthrough; such a change can
route a path around or into the window), or the CFG cannot vouch for its
edges (a CALL, an indirect branch, ENDCOLLECTIVE: fail closed). A new
non-control row only adds issue time. That test
  is per row and conservative: a lower stall on the consumer itself, or on a
  row a branch skips inside `[producer .. consumer]`, refuses too, and the
  refusal says the record is the input's, made worse by the edit;
- a finding the input kernel already had between the same two rows, no
  shorter (NVIDIA's own words carry some; the edit did not make them). A
  scoreboard record of a pair (S1, S4 sub-floor or floor-met, S7) has no
  floor to compare, so it is no shorter only by the floor-met rule above:
  its spacing did not drop, no edited row on its window issues sooner (the
  consumer's own stall runs after it, so it does not count) or drops a
  scoreboard wait, the producer sets the same scoreboards, no control flow
  changed, and, below the floor, neither row of the pair has
  another opcode root (the S4 floor follows the roots: `STG -> LDS` 4,
  `STG -> IADD3` 6). A manual reorder plus an S1 insert once cut an
  inherited 5-cycle sub-floor `STG -> IADD3` WAR window to 2 cycles and
  passed;
- a check that cannot tell the edit's findings from the input's (the input
  does not check, or text-edit could not map the edited rows to the input's
  rows): the words are written with a `WARNING ... findings NOT verified`
  line that says which, and each finding follows as an `UNVERIFIED:` line.

A check that cannot run (no sass_sched bundle, a kernel it cannot decode, an
SM with no scheduler tables) refuses with exit 2 and writes nothing, in
`control` and `text` as in every other verb. `--allow-hazard` (MCP
`allow_hazard=true`) writes the words anyway with a `WARNING ... NOT checked`
line.

The workflow verbs (`insert-sass --stall`, recipe `control`) and `delete
--reclaim-stall` are not gated (none is an MCP tool). KernelScope's
editor applies with `allow_hazard=False`, so it is gated like `text-edit`.

### The LDGSTS guard

An STS followed by an LDGSTS to the same shared address can leave the
STS's value on sm_120a (162 wrong in 19,250 noisy launches on silicon). A
never-executed `@!PT LDS RZ, [RZ]` row between them prevents it (ptxas
puts three directly before an LDGSTS run; 0 wrong in 8,250). The row acts
as an MIO entry, not as time: deleting it (its stall moves to the
predecessor) or writing a NOP in its place does not protect.

`delete`, `insert`, `text`, `text-edit` (apply and `--check`), `ab`'s edit
sugar, the MCP's `sass_resize` and KernelScope's editor check the edited
kernel against the fill rule (`sassedit/ldgsts_guard.py`, mirroring the
scheduler of record's backstop `verify_schedule.ldgsts_fill_violations`):
an LDGSTS is refused when a shared-memory store (STS, STSM, ATOMS, the
generic ST/ATOM/RED, STAS/REDAS/ATOMAS, UTMALDG/UBLKCP/UBLKRED/UMEMSETS,
or a CALL whose callee is not in the kernel) reaches it on some path with
no filler row between them. A guarded store counts on every path. The
paths are the verifier's: fall-through, direct branches, a CALL into its
callee, a BSYNC to every BSSY target, and every other transfer (an
indirect branch, an unresolved target, a RET) to every block start. Other
rows between the filler and the LDGSTS, a memory barrier included, are
fine. The rule applies to sm_120 / sm_120a /
sm_120f only, where NVIDIA's own code passes it; it never refuses on other
arches. Only a (LDGSTS, store) pair the input kernel did not have refuses.
`--allow-hazard` (MCP `allow_hazard=true`) writes it anyway and prints the
finding, and turns the scheduler of record's own fill rule off for that
edit (`Scheduler(allow_unfilled_ldgsts=True)`), so an edit that leaves rows
to the scheduler is written too. KernelScope's editor, which passes
`allow_hazard=False`, refuses. `analyze` lists a kernel's findings (kind `ldgsts fill`)
with its other hazards. The refusal is a hazard refusal: line 1 is
`refused: <the finding>; fix: keep or add `@!PT LDS RZ, [RZ]` rows ...`,
and `kbox sass` exits 1. `--check` marks the LDGSTS row `short`, lists the
findings under `ldgsts_guard`, and refuses first in `gate`, in every
`--ctrl-mode` (the apply checks the rule before it schedules anything),
even when the scheduler's check is unavailable.
A kernel with no LDGSTS is never checked. A one-row `text` edit of a
kernel with one reads its rows with kernelbox's own decoder (else
nvdisasm's listing) and fails closed when some rows cannot be read, or
when the new row is a branch.
KernelScope's inline SASS inserts the three rows itself. A recipe `replace_region` puts the region's inherited waits (the
seam) on its first row that is not a guard row, so guard rows ship as
ptxas emits them (report key `seam_row`). The workflow verbs
(`insert-sass`, `delete-sass`) and recipes are not checked, like the
hazard gate above.

### The register budget

If an edit stops with `registers`, start with the row and register in the
message. For a warp with 96 registers, the last usable register is `R93`.
Check the whole operand, including the other three registers of a `.128`
load. A `USETMAXREG` earlier on the path can give that warp fewer registers
than the kernel declares.

To test the instruction at its current offset,
[try a disputed encoding](#try-a-disputed-encoding).
The CLI takes `--force-words`, the
`sass_textedit` MCP tool takes `force_words=true`, and KernelScope offers
**Apply exact words once**. This keeps the layout and the declared count
and writes an unverified trial. A successful write tells you which bits
you have. Running them may hang the GPU or give a wrong result.

#### Ordinary kernels

The driver allocates the `EIATTR_REGCOUNT` declared in the cubin. With a
count of N, the top two registers are reserved, leaving `R0` through
`R(N-3)`, as measured on silicon. Uniform registers have a separate, fixed limit of `UR79`.

The ordinary editor checks each changed kernel after `--set-regcount` and
before the disassembly check. This covers project, instruction and text
edits, insertion and deletion, `sass_resize`, KernelScope and inline SASS.
The check in `kerneltools.sassedit.regbudget` uses the read and write
model for operand widths, including pairs and matrix instructions.

- If a row needs more registers, the editor raises the count to the
  highest register index plus three. It reports the change, register-limited
  warps per SM and largest block that fits. `sass_resize` returns `regcount`.
  To keep the count, choose a lower register.
- The count cannot exceed 255. Growth requires a readable count and a
  kernel entry in a writable cubin. Extract a cubin from a fatbin or host
  binary before growing it. The editor refuses to undo an explicit
  reduction. `gated_write` also refuses growth because it must preserve
  the bytes it was given.
- For a new operand of unknown width the check allows for up to eight
  registers, which can put it over the limit. It refuses an unknown
  matrix instruction that names a general register because that bound
  would be too small.

If an apply check refuses an edit, an existing output keeps its previous
contents. This holds for an in-place edit too. To inspect a mismatch with
`--expect-redump-cubin` or `--expect-redump-kernel`, choose a fresh output
path. The editor keeps that output and its diagnostic dump for comparison,
including when you specify `--set-regcount`. If `--oracle-gate` rejects
the bytes, the editor discards the candidate and its dump and restores any
previous output.

With `--defer-verify`, the apply publishes an unverified file. A later
`verify-applied` reports on those bytes and cannot undo the write.

#### Try a lower register count

When only the count changes, a register budget refusal gives you a command
using the same `cuda-edit` executable and the original cubin in the dump.
Choose a fresh output path. To try 13 registers directly on a raw cubin,
run this from the repository root, after building cudaparsers, for the kernel named `kernel`.

```sh
cudaparsers/target/release/cuda-edit regcount INPUT.cubin kernel 13 trial.cubin --allow-shrink
```

This is an **unverified trial**. The command keeps the SASS instructions
and rewrites the container, including the matching Mercury count when
present. It does not check register use or launch the kernel. A count that
is too small can cause a GPU fault or incorrect results.

For a byte comparison, use the Python API. It returns a copy with the
count fields changed and lets you record the trial as unverified.

```python
from pathlib import Path
from kerneltools import sassedit

original = Path("INPUT.cubin").read_bytes()
trial = sassedit.set_regcount_bytes(original, 13, kernel="kernel")
sassedit.write_cubin("trial.cubin", trial, base=original, inputs=[original],
                     kinds=["registers"], tool="register count trial")
print(sassedit.cubin_verdict(trial)["state"])
```

#### Kernels that change the allocation

`USETMAXREG` changes how many registers a warp holds. The declared
count sets the base for the thread block's register pool. For example,
a CUTLASS attention backward kernel declares 128 and uses
`R147` after a successful `TRY_ALLOC 0x98`. Raising the declaration
does not establish what a particular warp holds.

Start from a dump of the original and keep the declaration and the
`USETMAXREG` rows. The check needs the original kernel to compare the
allocations in the two versions. It refuses an added, changed or missing
allocation instruction. A copy can
pass if control flow shows that it runs under the same set of incoming
sizes as an original copy. An edit that makes a previously reachable
allocation unreachable also changes that set. If the edit removes
**all** allocation instructions, the ordinary kernel rules apply again.

The editor chooses one path for both versions.

| Input and edit | Check |
| --- | --- |
| The cubin establishes a linked function span (see [Linked functions](#linked-functions)) | Path 1, with the linked function rule below |
| Otherwise, either version has a call or return word from the list below, or a row that does not decode | Path 2, which requires a complete walk |
| All other cases | Path 1 |

Both checks start at the entry with the declared count. They share
`_block_allocations`, which sends changed allocations to successor
blocks. A join keeps the possible sizes from all incoming paths. A
back edge triggers another visit only when it adds information. A block
that no warp reaches contributes nothing.

#### Path 1

A new row must fit the smallest allocation on a path to it, including
the declaration. A `TRY_ALLOC` cannot raise this limit. A guarded
`USETMAXREG` may leave the old size in effect, so both sizes count.
Only `@PT` and `@UPT` are unconditional guards here.

If you change instructions and use `--set-regcount` together, the editor
compares both instruction streams at the requested entry size. It also
checks the declaration against the whole kernel. Raising the count from
128 to 136 makes `R133` available at entry. After a `DEALLOC` to 40,
the limit is still `R37`. To test a higher register in an existing slot,
[try the exact words](#try-a-disputed-encoding) on the original cubin.

An existing row can already use a higher register. The editor checks
how often each instruction occurs under each set of possible
allocations in the input and in the edit. A copy or move beyond that allowance must fit
the smallest size the warp can hold there. A `TRY_ALLOC` may fail, so
the old size remains possible until a recognized retry succeeds.

The retry block can start with `NOP` rows. It must contain an unguarded
`TRY_ALLOC` and end with a branch to the block start on that instruction's
false predicate, with no second condition. The only other exit is the
fall-through. The check accepts the `PLOP3` predicate copy used on
`sm_90a`. Another allocation, a conflicting predicate use or a write to
the predicate bank inside the loop can invalidate the retry.

If the graph cannot be followed, the editor uses the smallest allocation
for new rows, subject to the linked function exception. It compares the
allocation instructions in text order and checks for moves of uses of high
registers across them. This fallback can miss a branch that bypasses
an allocation without changing the order of the instructions.

#### Which warps reach a high register on path 1

Suppose a branch sends some warps through a reduction from 128 to 96
registers. A later branch must keep those warps away from `FADD R120`.
Swapping the arms can send the wrong warps there even though the set
of possible sizes still contains both 96 and 128.

When both graphs are available, `_low_reg_branches` compares how the two
versions reach shared instructions that might exceed a warp's allocation. It follows plain jumps and distinguishes the outcomes of
branches, guarded exits and kills. It checks decisions before the
allocation too. If a graph lacks the classification needed for this
comparison, the check refuses the edit.

- The check follows register definitions for masks such as `BRA.DIV`,
  predicates of decisions, guarded allocations and guarded uses. A
  complete unconditional write replaces a value. A masked move, guarded
  write or load with a predicate operand can retain the earlier value.
- If a decision depends on a load, the check follows stores and copies
  through the address spaces they read. For example, `UBLKCP.S.G` can
  carry a global store into shared memory. A local store must reach the
  load. The check can distinguish disjoint four-byte `STL` and `LDL`
  slots at constant offsets from the same unchanged register.
- Another warp may write shared, global or tensor memory and exit. The
  check includes every reachable writer it recognizes, the decisions
  leading to it, and the order of accesses relative to CTA barriers.
  A later store can write only part of a value or a different address.
- A guarded `BPT.TRAP` can stop a warp in the middle of a block. The
  check keeps each use of a high register on the same side of traps,
  allocations and predicate writes. Independent uses between those
  events may trade places. Paths that join share the counts of the
  remaining uses up to the next decision. Repeated uses still count.
- A `BSYNC` may have several destinations. The check distinguishes
  fall-through from resume and follows each `BSSY` to its own target.
  Padding may move targets while preserving which warps reach them.

This comparison cannot establish the value of every predicate. It can
miss a memory operation the model does not recognize. It can also refuse
an unrelated store in the same address space, a new branch, removal of
a repeated use, reordering independent predicate computations or a
branch gaining or losing an exit. One changed decision can affect the
ruling for every shared row under review.

#### Path 2

`_ROUTED_WORDS` lists the words that select this path. The choice uses
the text alone, even if the classifier is unavailable. It looks at
whole words anywhere in the row, including after a semicolon, ignoring
case. Letters, digits and underscores stay together. For example,
`@PT,CALL` contains `CALL`, whereas `@P0CALL` contains `P0CALL`.

| Word | Requirement |
| --- | --- |
| `CALL` | A leaf `CALL.REL` whose return address can be proved |
| `RET` | A return to the row following a call to its own callee |
| `CALLU`, `CALLA`, `RETU`, `CAL`, `JCAL`, `LONGJMP`, `PRET`, `RTT` | The editor refuses these by name. |
| Any other word starting with `CALL` or `RET` | The editor refuses these by name too. |

A supported word must be the uppercase mnemonic root and match the
classifier's reading. A supported call or return that can never transfer
acts like a `NOP` for control flow. Its registers still count. The editor rejects
unsupported forms such as `@!PT CALL.ABS.NOINC R4`. The tests
check this list against the classifier and each architecture's opcode table.

The editor must follow both versions at the same declared count. It
names the version and row it cannot follow. Even an unchanged row that
does not decode, a missing classifier or an unresolved jump can prevent
an edit. Every reachable row must fit the smallest allocation that can
reach it, including original rows. Unreachable rows need no allocation.
A guarded allocation, a size held in a register or a `DEALLOC` that
could increase a warp's allocation prevents the check.

- Each caller must prepare its own return address. Only calls can enter
  the callee, which must contain neither another call nor `USETMAXREG`.
  Its return must use that address or a plain copy of it. The callee
  inherits the allocations of all its callers. This covers leaf calls
  such as the tcgen05 guardrail traps and some division slow paths.
- A debugger can resume a warp after `BPT.TRAP`. The next row must fit
  the trapping warp's allocation even when the original kernel would
  stop. This can prevent an edit if another role's code follows the trap.
- Only the exact `sm_100a` retry block earns the larger allocation.
  It consists of `L: NOP`, `USETMAXREG.TRY_ALLOC.CTAPOOL UPn, size`
  and `BRA.U !UPn, L`, with no other instruction or exit. Adding a
  row inside it or using the `sm_90a` predicate copy keeps the old
  size possible. Past a recognized retry, even new rows may use the
  larger allocation.

An external `__assertfail` using `CALL.ABS.NOINC` can block every edit.
So can a call combined with a guarded allocation, a jump table,
a `WARPSYNC.COLLECTIVE` region or an unresolved branch.

#### Linked functions

For a whole-program linked function named `$<kernel>$<symbol>`, the
cubin can establish a tighter bound. With an unchanged count
and known input, `check_cubin` asks `function_tops` for spans containing
new rows. The function must occupy the same span as before, all changes
must be inside it and no function in the kernel may contain `USETMAXREG`.

A qualifying span selects path 1. When control flow cannot be followed,
a new row in that span may use up to the highest register named by the
function's original instructions. This relies on ptxas having compiled
the function for every warp that could enter it. An edit might change
a return value and make a caller take a previously unused path with a
smaller allocation. The check does not cover that case yet.

#### Calling the check from a tool

Pass the result of `managed_floor` directly to `judge`, with the same
linked function spans. Path 2 returns a `_StrictFloor` that carries the
allocations, texts and declared count. `judge` rejects it for different
rows or a different count. Arithmetic and `int()` discard that information
and select path 1.

Use `row_ceilings(texts, declared, base=original, why=True)` to get the
per-row counts, whether the walk followed control flow and the explanation
of a refusal. Omit `base` to check a kernel against itself. Set
`absolute=True` for listings from nvdisasm. Pass both versions in the same
format. The helper uses one walk of the edited rows for the path 1 limits
and the checks of retained and new rows. On path 2 a refusal returns the
smallest count throughout and reports that the walk could not follow the
kernel.

The helper sees text only. Two instructions can print alike despite
different bits, and a listing does not supply linked function spans.
The final cubin check still applies. `kbox sass reschedule` keeps the
count and can rename a register only when a suitable one is available
to every affected warp. Use `--no-rename` to reorder only.

### New branches in a text edit

A `[NEW]` branch may land on a label the text defines: a `name:` line before the row it names, an
existing row or another `[NEW]` row. So a chain of new branches, such as an instruction-prefetch
chain's landings (each predicated off in a normal run, each branching to the next in a prefetch
walk), is one edit:

```
c1:
[NEW] @P6 BRA c2 ;
[0x160] FFMA R4, R4, 1.0001, R5 ;
...
c2:
[NEW] @P6 BRA c3 ;
```

dehumanize-text writes each such branch with its displacement in the edit's own layout and the
anchor `_retarget_branch_words` keeps it by: `BRTGT=<origin>` for a target the input holds,
re-encoded when rows move, and the row-delta anchor `BRTGT=@<rows>:<text sha>` for a `[NEW]`
target, verified on every retarget (a later edit that puts a row between the two re-plans it). The
new rows are scheduled and gated like every other new row. When rows move, the fill's NOP pads and
the retarget pass re-encode a link whose target moved and refresh the fingerprint of the link before
it.

A retained branch still targets its original instruction. Keep its label with that instruction
when moving rows. For example, `L_0230:` must precede `[0x230]`. Blank lines and comments can
separate them. The editor refuses a missing label or an intervening instruction, including a
`[NEW]` row. The same rule applies to a new branch that uses a label from the dump. To land on
a `[NEW]` row, give it a name of your own. Unreferenced note labels are harmless.

Two limits apply. The precise register search in vsass reads only the dump's labels,
so an edit that names virtual registers and branches to a label of its own gets no precise search
(`branch to 'name': the precise search places only the dump's L_<pc> labels and numeric targets`:
strict refuses, grow raises the register count); and a label the text does not
define, a changed existing branch with a label target and a new `RET.REL` with a label still refuse.

### New EXIT rows

A cubin lists its EXIT rows in `EIATTR_EXIT_INSTR_OFFSETS`. An apply moves a kept row's entry by its
origin, and a new row joins the list when it carries the EXIT attr or copies (`COPYOF=`) a row the list
names. The whole-kernel text edit (the SASS pane's Edit mode, `sass_textedit`, `kbox sass text-edit`)
gives that attr to every `[NEW]` row that is an EXIT and copies no row, and so does `insert-sass` for
the rows it adds, so `[NEW] EXIT ;` applies. The per-function edit of a linked kernel adds no
rows at all. A kept `[0x..]` row is in the list exactly when the input listed it, because the list
follows it from where it came. The apply refuses whenever the list would name a row that is not an
EXIT or leave out one that is, and names each such row. Type a new EXIT as a `[NEW]` row, and delete a
row instead of changing it into or out of an EXIT. No gate judges where a new EXIT stands, for example before a barrier that the threads it ends
would have reached, just as none judges a deleted barrier: run the edit and compare it to the
original.

### What a text-edit reply lists

The reply names the rows the scheduler filled and the tier it used. It then
lists every row the edit did not name whose control word still changed, as
`[row] {old span} -> {new span}`. The JSON reply lists every row whose
control word changed (`ctrl_rewritten_rows`), with `edited` true for a row
the edit named (a new text, a new span, or a new place).
A deeper tier (`barrier-realloc`, `full-refill`) re-solves the whole
kernel, and raising a compiler row's stall changes a row too; an A/B of such
an edit measures more than the edit. When a floor was longer than the rows
around it could hold, the fill added NOP rows before the consumer, as ptxas
does; the reply lists them (`nop_pads`, rows of the shipped kernel), and
`kbox sass apply-project` prints them per kernel as one line,
`sched-nop-pads@1 {"kernel": ..., "rows": [...]}`, for a caller that must
account for every row (SASS Trace's copy). In exact, which has no floor
layer, a row is added only where the fill ran out of room (the row before
the consumer carries stall 15); where exact met its own floor, the audit
keeps its finding (the session's `sched_audit` fact: inline SASS and text
edits mark the build `unverified_schedule`; SASS Trace does not read it).

A hint-only edit (a cache or eviction modifier on a load or store) keeps
every control word. A changed load or store row (LDG, STG, LD, ST, LDL,
STL, LDS, STS) whose text differs from the compiler's only in its opcode
modifiers (same guard, operands and register reads and writes, and not
moved) first keeps the compiler's control word; the scheduler of record
checks it like any pinned row, and the reply lists it (`seed_kept_rows`,
only when the word is exactly the compiler's). Only when that check fails
is the row filled, as any changed row is. `--sched-mode exact` has no
floor layer, so there the row is filled and the read-only audit judges
it. Keeping the word matters: re-filling such a load gives it a new write
barrier, which changes its consumer's wait, and can push the edit to
`full-refill`.

### Stale `.reuse` flags are cleared before the words ship

A `.reuse` flag keeps the register's value in the operand cache for the next
read in the same slot, and a write of the register does not refresh that copy. So an edit that writes a flagged
register before its next read, such as an `LDC R4` inserted after
`LEA R7, R4.reuse, ...`, would make that read take the old value.
Every writer therefore applies one rule to the kernel's words before they
ship (`kerneltools/sassedit/reuse_cache.py`). The rule assumes the cache
keeps the entry from the flagged read to the first drop measured on silicon:
a yield-0 row or a `BRA` (guarded or not, taken or not). A flag is cleared
when any row on that walk writes its register (the flagged row's own write
counts), when the walk reaches a transfer first, or when the classifier
cannot read the rows. The transfers are the rows after which the warp may run
rows the walk cannot see, or another of its thread groups may run: `CALL`,
`RET`, `JMP`, `BRX`, `BSYNC`, every `WARPSYNC`, every `EXIT` (guarded, with a
predicate operand or neither; only `EXIT !PT`, which never exits, passes),
`KILL`, `YIELD`, `NANOSLEEP`, a `BAR` that waits (`BAR.SYNC`, `BAR.RED` and
every other form but `BAR.ARV`), a `SYNCS.PHASECHK` try-wait, `UCGABAR_WAIT`
and the like. Nothing measured says which
entries survive such a switch, so an `EXIT` ends no entry. `BSSY`, `BREAK` and
`BAR.ARV` pass, because the lanes run straight on. A flag on `RZ` always
stays, since no write changes `RZ`. Clearing a
flag never changes a result, and a cleared row that an inserted branch's
`BRTGT=` anchor names gives the anchor its new text. Every cleared word is
decoded again and must read as its old text with only `.reuse` marks gone,
because a schema may choose a variant on a reuse bit (sm_120a's `F2FP_1E3E`,
sm_80's `AST_0322`); one that does not refuses with kind `stale_reuse`, since
the flag can neither ship nor be cleared. The ports come from the schema the
decoder reads, `SASS_ISA_SCHEMA` included. The rule judges only the
flags whose window the edit
touched: when every row from the flag to that drop is an input row with its
input word, in the input's order, and no row of it is a transfer, the flag
ships as the compiler wrote it, so an edit elsewhere in the kernel leaves
those flags of the compiler's alone.

A call or a return carries an entry from one `.text` section into another,
such as a kernel calling a device function that has its own section. An edit
clears flags only in the sections it changes, so another section that one
launch may run together with a changed one, and whose flag's window reaches
a transfer, refuses the edit with kind `stale_reuse`, naming that section's
row, register and slot; drop the flag there first. In a relocatable cubin
(`nvcc -dc`), another object's kernel may call any global function at link
time, so every flagged section joins an edit there. In a linked cubin, a warp starts in a kernel entry's section,
and it may go from section S to another section T when a relocation in S
writes an address of T's code into S's words (a relocated `CALL.ABS`, `JMP`
or `BRA`, or a baked address), or when S holds a transfer through a register
or memory (a return through a register, `BRX`, `JMX`, `CALLU`, a `CALL`
through a register) and T is address-taken: some relocation of a loaded
section, code or data (a constant bank, a global's initial value), writes an
address of T's code. S may go to every section when it holds a row the
check cannot route, a relative target outside the section, misaligned or
unreadable (a `RET` through `RZ` goes to its row's address plus its literal,
and a `RET.ABS` through `RZ` to its literal), a last row that may run on past
the section's end, or an absolute transfer with no relocation naming code in
S. It may go to every section, whatever relocations it holds, when an edit
did not leave every row of S in place, in a changed S or in the workspace
bin an earlier apply wrote for S, and it wrote or moved an absolute
transfer, which no relocation follows; or it wrote any row where a
relocation still patches it, so the relocation writes into the edit's word;
or a relocated row no longer ships as the input's (rewritten, deleted, or
deleted and inserted again), so a baked address such as a return-address
`MOV` loses its relocation; or S holds an `LEPC`, which reads its own pc, so
a written or moved row may make it name any code, and a call through a
register may then reach a section no relocation takes. ptxas's own `LEPC R20, 0x20` before `CALL.ABS.NOINC R2`, the
return address of a call to `vprintf` or `__assertfail`, keeps the model
while its section's rows stay in place. apply-project's relocations follow
each row's origin, as the bin's `.map` keeps them, so a row it moved keeps its own and a row it
deleted and reinserted has none, `patch_words` leaves relocations at their
old rows, and a bin with no `.map` counts equal words at equal rows. A driver
function a linked cubin calls (`vprintf`, `__assertfail`) runs none of its
code and returns to the caller, so it leads nowhere. A relocation-free
relative `BRA` or `CALL.REL` lands
in its own section, because its offset is fixed in the word and the loader
places each section on its own. A launch of a kernel runs every section it
can reach that way from the kernel's section, and two sections join only
when one launch may run both. The model is per launch, not a closure across
launches: where kernels K0 and K1 both call a device function F, an edit of
K0 joins F and never K1, because no warp runs both. So a kernel that never
leaves its section joins nothing, and two whole-program kernels whose
helpers each sit in the kernel's own section and are reached by `CALL.REL`
do not join. A cubin whose symbol or relocation tables cannot be read joins
every section.
apply-project judges these sections once every kernel of
the apply is planned, so a workspace that edits several sections clears each
in its own plan and judges only the sections it leaves. The in-place
function edit clears such a flag instead:
only its reuse bits change, and its word must read as the same row without
the `.reuse`.
apply-project (every text edit, recipe, resize and inline SASS build) clears
them in its encode step, `patch_words` (control, the one-row edit, the press,
`sass ab`, ultrasafe) over the whole patched kernel, and the in-place function
edit over its kernel, outside the function too, and every section a launch may
run with it. The reply's `sched.reuse_cleared` names each cleared
flag by row, register and slot, marked `hand_written` when the flag was the
person's (the function edit adds the `function` that holds its row, and
its `scope.reuse_cleared_outside` lists each word it cleared outside the
function), and the result line says the same: the apply prints every cleared
flag on one line, which ktime's and SASS Trace's identity gates read, so
exactly those flags go from a build of theirs, a block-range build's
untimed original rows included; a stated clear that did not happen, one
at a row the build does not ship (a pad, past the program, or in a
block-range build a row outside the original body), one with a slot mask
outside 0x1..0xf, and a flag both stages of a block-range build say they
cleared, refuses.
apply-project prints and records the line only once its last check
that can refuse has passed (its write, redump, byte checks and re-stamp),
and the control and one-row edits once their register budget and oracle
gate have;
`assemble-all --dry-run` prints it as flags it would clear, a line no gate
reads, and records nothing. The line names the kernel, so the gates read
it only when the dump's manifest lists that name once; a line cut short or
unreadable vouches for no clear of its kernel. A word that must ship as written
refuses instead, with kind `stale_reuse` and the flag to drop: a RAW= row, a
pinned row, or a `patch_words` slot whose new word added the flag. A set
reuse bit that no operand of its form names refuses with kind `reuse_unnamed_bit`, and a check
that cannot load the arch's operand schema or register classifier refuses
with kind `reuse_check_unavailable`. An arch with no operand schema
(`sm_86`, `sm_87`) has no rule to judge with, so `patch_words` clears every
flag in bits 122..124 whose window the patch touched, reading the rows with
nvdisasm (each word alone, so each PC-relative target gets its row's offset
added), and says so. A set bit 125 in such a window refuses with kind
`reuse_unnamed_bit`, since no schema says whether it is a flag there; an
untouched window and a `DEPBAR`'s bits are left alone. Only a missing schema
takes that path: any other failure of the decoder refuses with kind
`reuse_check_unavailable`. On
a suspended arch a clear that would change control refuses with kind
`stale_reuse`, naming the flags.

### Virtual registers in a text edit

`text-edit` (and the KernelBox MCP's `sass_textedit`) takes the virtual-register language of
KernelScope's editor, through the same code
(`kerneltools.vsass_edit`), so the same edit on the same cubin gives the same registers, refusals
and bytes in both apps. A row may name `V0` (any R), `E0`/`O0` (even or odd), `D0` (an aligned
pair, members `.x .y`), `Q0` (a quad, `.x .y .z .w`), `X0` (an octet, `.0`..`.7`), the uniform
`UV0`/`UD0`/`UQ0`/`UX0` and the predicates `VP0`/`UVP0`; `.vreg name V` names one, and
`.set`, `R{expr}` and `.repeat` generate rows. Text without virtual registers reaches the apply
unchanged, so a physical-register edit gives the bytes it always gave.

Each name gets one physical register for the whole kernel: one the kernel never names, else one
whose live ranges never meet the name's (regflow's liveness), else the edit refuses with the row
and what to change (exit 1, `refused: virtual registers: ...`). `--vsass-pressure grow` raises the
declared register count instead (both register-count sites, before the oracle gate);
`--vsass-pressure rename` moves an existing register to make room and prints every changed row;
`fail` refuses naming the shortfall; `--no-vsass-precise` skips the liveness step. The edit prints
one line, `virtual registers: V0 -> R21, ... (precise; regcount 40)`, `--vsass-report FILE`
writes the allocation as JSON (or the refusal with its `line`), and `--vsass-dry-run` prints the
allocated text and writes nothing.

### Recipe `replace` (the `edit` verb, `qrc-sass-recipe-v1`)

A `replace` with `control` and no `sass` changes only the control word. The
instruction bits stay as they are. A field the op leaves out takes the
assembler's default, as a text replace does. Use this form for every
control-only edit. A row's own text does not always round-trip through the
assembler: nvdisasm prints the absolute target of a PC-relative row, the
assembler reads that literal as a displacement, and the decoder can spell a
row differently from nvdisasm (`F2FP.BF16.E3M2` against `E4M3`). A `replace`
whose `sass` equals the decoder's own text of the row is treated the same
way. The absolute form is not: the same literal is a valid displacement to
another row. `clear_reuse: true` (with or without `control`, never with
`sass`) also clears the word's operand-reuse bits and keeps every other bit,
which ktime uses where a row of its own must sit inside a reuse window.

### Recipe `replace_region` rows: `encoding`, the bits given

A `replace_region` row may carry `encoding` (32 hex digits, high 64 bits
first) instead of having its `sass` assembled. The row ships those bits
outside the control word; its control is the row's `control` (null: the
scheduler fills it, as for a text row). Its `sass` must be the word's own
decode, or the edit refuses `encoding_decode_disagrees`. `encoding` and
`word` (a raw word, which ships its own control too) exclude each other.
Inline SASS uses it for a global-memory op on sm_80/sm_89, whose text
cannot name the descriptor pair its word reads: the plain text assembles
with descriptor field 63 (none) for LDG, STG, LDGSTS and RED and 0
(UR0:UR1) for ATOM and ATOMG, on both arches. Unlike a raw word's `RAW=`,
the row carries no lock of its own. Within one apply nothing re-assembles
it from its text (the workspace keeps the word with its decode as the text,
and the fill, the seam optimizer, NOP pads and the re-stamp change the
control word only), and the caller checks the shipped bits: inline SASS's
`hidden_desc.check_shipped` refuses a build whose patched kernel lacks any
encoded word, bit for bit outside the control word. A later text edit that
changes such a row's text re-assembles it from the new text like any edited
row (`jsonl.py`), so on sm_80/sm_89 an edited global-memory row gets the
plain text's field: edit those rows in an inline-SASS block instead.

### Recipe `insert` rows: `ptxas_desc`, ptxas's descriptor word

On sm_80/86/87/89 a global-memory row's text names no descriptor pair,
yet its word reads one. The text `STG.E desc[UR4][R4.64], R3` assembles
with bit 101 set: the form nvcc keeps for an op that names a
cache-policy descriptor. ptxas's own word for an ordinary op holds the
same pair with bit 101 clear, and no text spells it. An insert op may
carry `ptxas_desc`, one boolean per inserted instruction. A `true` row
names exactly one `desc[URk]`, and its word is the assembler's word for
that text with bit 101 cleared (`sassedit/hidden_desc.py`, regflow
`program.hidden_desc_word`, which also refuses a word whose field does not
decode to `k`'s pair). nvdisasm must print the word as the row's text
without `desc[URk]`. These refuse by name, before anything assembles:
`ptxas_desc_arch` (another arch, or none known), `ptxas_desc_root` (a
root other than LDG, STG, ATOMG and LDGSTS, the four whose word with bit
101 cleared equals ptxas's), `ptxas_desc_form` (not one `desc[URk]`);
after it, `ptxas_desc_word` and `ptxas_desc_decode_disagrees`. The result
echoes `ptxas_desc_rows` (offsets inside the op). As with `encoding`,
nothing within the apply re-assembles the row from its text.

A row whose text names no pair gets the assembler's default in the field:
63 (URZ, no pair) for LDG, STG, RED and LDGSTS, but 0 for ATOM and ATOMG,
which names UR0:UR1, a real pair the SM reads. So every edit that
assembles an ATOM or ATOMG writes the kernel's own descriptor pair into the
word instead (`hidden_desc.kernel_pair_word` at the seam
`cubin.assemble_verified`): a recipe insert, replace or replace_region, a
text edit of the row, `insert-sass` and `replace-sass`, and the cubin `text`
verb. The pair is the one every global-memory row of the kernel reads and
`ULDC.64 URk, c[0x0][0x118]` loads, in a kernel that branches, calls or
returns nowhere above that load (BSYNC, BREAK and BPT count too) and writes
the pair nowhere below it, subroutines included (`hidden_desc.kernel_pair`);
with it the word is nvcc's own. Such an edit checks its finished kernel the
same way, and an atomic that got the pair must sit below the load. Every
edit, atomic or not, is also checked on the words it ships (in the
output gate of `apply` and `apply-project` and in the cubin `text` verb): a
global-memory row
whose word reads a pair that holds no descriptor on some path into it, such
as after an edit that moves the load to another pair, writes the pair below
it or branches around it, refuses with `hidden_desc_pair`. The refusal
spells the row with `desc[URk]`, names the nearest cause, and says to keep
`ULDC.64 URk, c[0x0][0x118]` on every path to the row. A row whose original
row already had the same finding does not refuse. Only kernels are judged,
and only where the analysis is exact: a device function, a kernel that calls
a subroutine that returns, and a kernel whose rows it cannot follow exactly,
are not judged, and the reply says so (a
`not judged:` line and the fact `hidden_desc`). Where no single pair is known, the edit refuses with
`hidden_desc_pair` and says why: a standalone `kbox sass assemble`, a kernel
whose rows read several pairs, that loads none, branches above the load or
writes the pair below it, and an edit that leaves its atomic above the load
or its kernel without the pair. A kernel that loads no descriptor needs the
load first: in the same text edit of the .sass.jsonl, or in an earlier edit,
since every other edit (a recipe op, `insert-sass`, `replace-sass`, the
cubin `text` verb, a `.sass` text edit) finds the pair in the kernel as it
was. Where a pair holds the descriptor at the row, insert an ATOMG as a
`ptxas_desc` row spelled with `desc[URk]`; an ATOM has no such spelling. A
row the edit does not re-assemble keeps the compiler's word, and an address
with a uniform offset (`[R2.64+UR4]`), whose UR sits in the same field, is
left alone.

The decode names no pair, so the scheduler of record, which reads the
text, does not see the read: the caller keeps the load of the pair far
enough ahead (ktime pins it at stall 3, SASS Trace's prologue at 12).
ktime and SASS Trace mark every row of theirs that names a descriptor.

### Recipe `insert` rows: the yield preference attrs

An inserted row with `control: null` is a SCHED row: apply-project asks the
scheduler of record for its stall, barriers and yield bit. The row's
`attrs` may carry one yield preference, `YIELD0` or `YIELD1`
(`sass_workflow.QRC_YIELD_PREF_ATTRS`). The scheduler fills the stall as
before; the bit then follows the preference where the encoding allows it.
`YIELD0` clears the bit (the warp may yield) on every row whose filled
stall is 2..11. `YIELD1` sets it (keep issuing) on every row whose filled
stall is 1..11. Stall 0 and stall 12 or more always encode yield 0, a
stall-1 row always keeps issuing, an operand-reuse row always keeps
issuing, and an opcode the yield model decides on its own (its
`hard_rule`: ATOM, CALL, NANOSLEEP ...) keeps the engine's bit. A yield
never shortens a spacing, so the filled schedule stays verified. The attr is cleared with `SCHED` once the row is scheduled; it is
never a cuda-edit offset-list attribute. ktime's exit store block uses it.

### Recipe `insert` rows: `controls`, one control word per row

An insert op carries ONE `control` for all of its rows. `controls`
lists one entry per inserted instruction instead: `null` for
a SCHED row, an object with the `control` fields (`stall`, `yield`,
`wr_barrier`, `rd_barrier`, `wait_mask`, the same validation) for a pinned
row. A row is SCHED unless its own entry names a scheduling-critical field
(`_SCHED_OPT_OUT_FIELDS`; a lone yield does not opt out). `controls` and
`control` are exclusive. The point: a run of rows whose pinned rows sit
between SCHED rows rides one op, so a branch inside the run has its
target in the same op (what `_annotate_inserted_branch_targets` anchors);
KernelScope's SASS trace USTGR profile is the first client. The result echoes `pinned_rows` (offsets inside
the op).

### Recipe `insert`: a copied body's jump tables (`jump_tables`)

A recipe may append a copy of a kernel body as one `insert` op that keeps a
real `BRX` in the copy. No in-repo producer does today: ktime's dual copy
sends only `copy_origins`, because it redispatches each jump table through a
compare chain. A copied `BRX` must read its own run of
`.nv.constant2.<kernel>`, which
cuda-edit writes ([cudaparsers/EDITING.md](../../../cudaparsers/EDITING.md)): the section doubles, the
copy's half starts at S, and each copy `BRX` gets its own
EIATTR_INDIRECT_BRANCH_TARGETS record. The op names the copy's tables by row
index inside the op (`sassedit/jtcopy.py`):

```json
{"op": "insert", "end": true, "instructions": ["..."],
 "copy_origins": ["0x0", "0x10", null, "..."],
 "jump_tables": [{"brx": "0x1260", "row": 291, "targets": [300, 312, 340]}],
 "jump_table_offset": "0x110"}
```

- `jump_tables`: per copied `BRX`, `brx` the original's origin, `row` the copy
  `BRX`, `targets` its targets in the original record's order (duplicates
  kept). The row must be a `BRX`/`BRXU` of the original's kind.
- `jump_table_offset` (required with them): S, `align_up(input
  .nv.constant2 size, max(sh_addralign, 16))`. The caller adds S to each
  copied jump-table load (`c[0x2][Ri+imm]` becomes `c[0x2][Ri+imm+S]`);
  nothing here rewrites a load.
- `copy_origins` (required with them): one entry per instruction, the input
  origin the row copies, or `null` for a row of the caller's own. It is the
  copy row map: each input row is copied at most once, and each copy target
  is the copy of the record's target (rows of the caller's own may run
  first).

A later edit of a doubled table (its runs repeat) names where an input `BRX`
reads with `{"op": "jump_table_run", "origin": "0x5a20", "offset": "0x120"}`:
`origin` is the only selector, `offset` the run's byte offset. Take it from
cuda-edit's `jtcopy@1` line (`run` for an original, `copy_run` for a copy),
never infer it: cuda-edit can check only that the run holds the `BRX`'s
words, and in a verbatim copy both halves hold the same words. The line's
`brx` is the original's offset in the stage-1 INPUT; with a prologue before
the body it sits elsewhere in the doubled kernel. `kerneltools.sassedit`'s
`jtcopy_run_ops(record, stage1_map_text, "cubin0:k")` builds both ops of
each copy, the original placed through the stage-1 map. An edit that
rewrites any run of a doubled kernel declares every `BRX` whose entries
repeat (a `BRX` the copy did not carry included: its run and run + S), as
cuda-edit requires; one whose entries stay as they were needs no
declaration.

The ops leave row markers (`JTCOPY=`, `JTOFF=`, `JTTGT=`, `COPYOF=` on
inserted rows, `JTRUN=` on the input `BRX`'s row). They move with their rows
through every later pass, a NOP pad included. They are never cuda-edit
offset-list attributes, and an op's own `attrs` cannot carry them.
apply-project (and `assemble-text --map`) writes them as the `.map`'s
`jtcopy`, `jtcopy-offset` and `jtrun` lines at the rows' final offsets.

The `edit` verb, and the `.map` writer of apply-project and
`assemble-text --map` (a hand-edited `.sass.jsonl` reaches it; `assemble-text`
needs the dump's `cubin.cubin` beside the text), check the declarations
against the dump's cubin and refuse what cuda-edit would: a `brx` with no input record (or two), a
target count other than the record's, a copy row of another kind, an arch
with no verified `BRX` immediate layout, an S that is not the kernel's, a
doubled table past 0x8000, a run where the input does not hold its `BRX`'s
words, a copied `BRX` whose run is found twice and not declared, and a copy
row map that disagrees with the record. Its report row carries
`jump_tables` (copies, offset, runs, copied rows).

What comes back: cuda-edit prints one `jtcopy@1` line per kernel that copied
(`kernel`, `cubin`, `section`, `offset` = S, `bytes_before`, `bytes_after`,
`copies[{brx, copy, run, copy_run, targets, entries}]`). `apply`,
`apply-redump` and `apply-project` pass it through on their output, refuse
one that is not what the maps asked, and, once the output passed the gate,
note each record as the session fact `jtcopy`.

The seams (`kerneltools.sassedit`, from `sassedit/jtcopy.py`):
`jtcopy_declarations(origins, attrs)` (the parsed set: rows, S, runs, the
copy row map), `jtcopy_copy_row_map` (`{copy row: input origin}`),
`jtcopy_copy_landings` (the declared landings: an equality cross-check,
never the proof), `jtcopy_reports` (the `jtcopy@1` records of an output),
`jtcopy_run_ops` and `jump_table_map_declarations` (a `.map`'s, what the gate
judges by). The scheduler of record
derives a copy `BRX`'s landings from the original's through the copy row map
once that is built. Until then, apply-project's fill reads a copy
`BRX` as unresolved.

### Recipe `insert`: a copy map for the return proof alone (`return_proof_origins`)

`return_proof_origins` has the shape of `copy_origins`: one entry per
instruction, the input origin the row copies, or `null` for a row of the
caller's own. Only the return-address proof reads it: it is the dual copy's
map by which `edits._copy_reconvergence` frees a copy's own BSSY and BSYNC
rows. KernelScope's
SASS trace sends it, and only when its copy holds a copied CALL (a system
call included), because its copy carries no `COPYOF`: `copy_origins` would
turn on the fill's pristine waiver for the copy and change the control words
of builds that work today.
The op marks its rows with `PROOFOF=` tokens, which move with them through the
recipe's later operations; an operation that drops one makes the lift refuse.
The `edit` verb lifts every one out right after the operations, before the
checks that follow them read the attrs, and hands the map to the retargeting.
So no attr, `.map` line, report row or byte the edit writes carries it. An
operation of any kind that spells `PROOFOF=` in its own
values refuses (an insert's `attrs`, a `replace_region` row's `attrs`, any
other string), and so does a dump row that carries the token, as any unknown
attr does. So the only tokens are the ones `return_proof_origins` wrote, and
the lift refuses a count other than theirs. The map is not trusted: the rule
checks every copied row against its original.

### Recipe `insert`: rows that write a return address back (`restores_return`)

`restores_return: true` says that the op's rows write a CALL's return address
back into the registers that held it. It exists for a CALL whose address
register a later row of the kernel may read: the return-address proof refuses
to re-bake such an address, because the re-bake would change what that row
reads. With the rows in place the callee returns to them, and they put
the old value back.
The mark is not trusted. The retargeting takes it only where the proof failed
and the rows right after the CALL are inserted, unguarded `MOV Rn, <pc>` rows
with the immediate the CALL's own bake holds, one for each register the proof
names and no other, with no inserted branch anchored on them, and only while
it refuses what it cannot re-aim (no `--allow-skips`). Anything else keeps the
refusal it had. ktime sends the op for the CALLs its plan found.
The op marks its rows with `RETBACK` tokens, which the `edit` verb lifts out
with the `PROOFOF=` ones and under the same rules: an operation that spells
the token in its own values refuses, and so does a count other than the ops'.

### Retargeting: WARPSYNC and baked return addresses

`retarget-branches` treats `WARPSYNC.COLLECTIVE Rmask, target` as
PC-relative, like BSSY. A CALL's baked return address may live in a
register that no `RET.REL` names; the callee can copy it into the one it
returns through. Exactly one such row is accepted, and only when
nothing overwrites it before the CALL. Two candidates refuse, because a
guess could re-bake a constant and leave the real address stale. The
return-address proof that licenses a re-bake (`sass_sched.retaddr`) reads
the function's jump tables: the recipe path passes the dump's
`indirect_targets` records by origin, so a CALL in a kernel with a
`switch` re-bakes like any other. The `retarget-branches` command reads
them from its text (each BRX's `indirect_targets`, which a `--labels`
decompile with `--indirect-targets-cubin` writes) and from
`--indirect-targets-cubin CUBIN --kernel K` (the cubin's records by origin
pc; a text edit such as `insert-sass` writes no labels, so the metadata is
gone by then); `kbox sass resize` and text-edit pass the dump's cubin for a
kernel with a BRX. Without them a BRX is a transfer the proof cannot name,
and the CALL refuses.

### Jump tables after the apply

A BRX moved relative to its targets (a non-uniform move) needs a new
`.nv.constant2` jump table, which cuda-edit writes (cudaparsers
`jumptable.rs`), so a non-uniform move applies. The preflight of
`install-bin`, `apply` and `apply-project` refuses only a map that keeps a
BRX and deletes one of its targets: that entry has no new pc to land on
(keep the row; a NOP there is harmless). `apply`, `apply-redump`
and `apply-project` then check the bytes it wrote (`sassedit/jumptables.py`):
for every EIATTR_INDIRECT_BRANCH_TARGETS record of the output, the BRX at the
record's pc, decoded, must land on each listed target through the table run it
reads (located in the dump's own cubin, as cuda-edit locates it). A run that
needs new entries must occur once in the input, as cuda-edit requires: with
two copies, which one a BRX loads is unknown. A fatbin or host-binary output
is dumped and each embedded cubin checked the same way; one that cannot be
extracted refuses. An older cuda-edit that leaves the table as it was refuses
by name: "the jump table was not regenerated: cuda-edit at PATH predates table
regeneration"; the output and its redump are removed.

cuda-edit itself refuses a table rewrite it cannot prove: a run found more
than once in `.nv.constant2`, a truncated EIATTR_INDIRECT_BRANCH_TARGETS
record, or a BRX/BRXU of the new body that has no record.

A kernel with jump-table records whose `.map` the dump holds is judged by
the map's provenance, not by immediate. A verbatim copy's `BRX` has the
original's immediate and target count, so by immediate it was judged at the
original's run and passed with its own run wrong, and a doubled kernel's two
records were ambiguous on every later apply. By the map: a record whose
`BRX` row has an origin pairs with the input record there and lists that
record's targets moved by the map; a record on an inserted row must be a
declared copy (`jtcopy`), list the declared targets, as many as the
original's, and land through the run at `run + S`. A `BRX` reads its
declared run (`jtrun`), else its entries' one place in the input; entries
at several places refuse when they need new words (declare it) and must
still be at every place when they do not. With a copy the table is the
input's size plus S, zero between, its copy half the first half outside the
copies' runs; without one it keeps the input's size. The first half is the
input's outside the original records' runs, every declared run holds its
`BRX`'s input words, and a `BRX` has one record. A kernel whose text, table
and records are the input's byte for byte is not judged. A refusal about the
declarations (an ambiguous run, a `jtcopy@1` line that disagrees) says so,
not that cuda-edit is stale. Not checked here: which run a `BRX`'s `LDC` reads (the
`+ S` on a copied load and a `jtrun` are the caller's word), and that no
load reads the padding.

The scheduler sees the jump tables too: `apply-project` scopes the cubin's
records, laid on the edited rows, over each kernel's fill
(`sass_sched.cfg.jump_table_landings`). They are filed under that kernel's
texts (`function_key`), so another program checked inside the same fill (a
reference body, another kernel or shard with a BRX at the same pc) reads
none of them. A callee's `RET.REL` keeps the
function closed only when no BRX landing bypasses its CALL; other scheduler
entry points get no landings and read every BRX as unresolved (fail closed).

## `reschedule` — register renaming + contract-first rescheduling

`reschedule` renames short-lived definitions into a pool of registers opened by raising the
declared register count, then list-schedules the region with the measured tables. On B200 it beat
ptxas by 1.21x, with bit-exact outputs, on an allocation-bound fp64 body, and it gives about 1.0x
(still bit-exact) where ptxas is already optimal. The safety model, all derived from silicon:

- Auto-selects among ALL maximal schedulable straight-line runs of >=8 instructions (plus
  store-edge-trimmed variants) by MODEL GAIN, not just length (`--region lo:hi` to override). Rows with control flow, atomics/reductions/fences, MMA-family ops, or ANY live
  predicate operand (carry chains, uniform SETP — the predicate channel is non-monotone) split the
  region. **Plain stores are order-pinned members** (v1): every store keeps its program-order
  position relative to every other load/store (aliasing is unprovable), is never renamed, and keeps
  its arms + waits; an UNARMED memory op whose operand register is overwritten in-region keeps at
  least ptxas's original issue-cycle distance to the writer (in-flight operand fetches — a 1cy WAR
  edge is not protection).
- **The ORDER is kernelbox's alone to get right.** The scheduler-of-record times the order it is
  handed and never rejects it, so a dependency `pair_defs_reads` misses is a reorder that ships
  wrong values. Its register sets must cover every register a row touches: CLMAD and the fp64 ALU
  are register pairs, a 64-bit address or descriptor is a pair whatever the data width, and a guard
  is a predicate read, never the opcode (census against `sass_rw` over the sm_120a/sm_100a/sm_103a
  corpora, and over every modifier spelling of every schema variant on those arches and sm_90a).
  Rows the model cannot carry split the region instead: calls and every other
  control transfer, clock reads, synchronization and async-copy bookkeeping (SYNCS, ARRIVES,
  LDGDEPBAR, FENCE, TMA / bulk / tcgen05), tensor, texture and tensor-memory ops, and memory ops
  with no memory-order class (REDG, STAS, LDGMC).
- **RAW gaps are NVIDIA's contract first** where the timing law carries it (sm_120a; the rule
  `find_hazards` follows, [design/TIMING_SOURCE.md](design/TIMING_SOURCE.md) "Reschedule"): a
  read's need is `ts.pair_need`'s floor where the contract stands behind it (LEA -> an STG
  address 9, where the July pair floor said 5), else the larger of the July value and the law's
  observed floor. Of the producers the July tables never timed, only MOV, CS2R, I2FP and
  IMNMX no longer split the region. The rest (the uniform ALU, R2UR, P2R, F2FP, I2I...) still
  split it until an sm_120a silicon A/B covers them. A read of a special register whose value
  depends on when it is read (the clocks, SR_PM*, SR_SNAP_PM*, SR_ORDERING_TICKET, SR_THREAD_KILL,
  the error statuses) splits the region too. sm_100a and sm_103a keep the July tables.
- Loop-safe: registers read by text outside the region (both sides — loop-carried accumulators
  included) are never renamed away, and the region's final stall covers their need (on sm_120a
  the contract of every read the control flow after the region reaches, branch targets and loop
  back-edges included, less the pinned stalls on the way).
- The rename pool opens at the kernel's declared register count: the compiler allocated nothing
  at or above it, while the text names only a wide operand's first register (LDS.128 R52 writes
  R52..R55; an HGMMA accumulator block spans N/2 registers from its base). When the regcount
  cannot grow (at the `--max-threads` cap), the pool keeps the registers no row touches, operand
  widths included.
- `--max-threads T` caps the regcount bump at 65536/T (register file limit — 1024-thread launches
  tolerate at most 64). Usable registers are R0..R(N-3) at declared N (top 2 reserved; measured).
- **Honest no-op**: if the plan's model makespan does not beat the region's original static stall
  sum, the cubin is copied UNCHANGED and the reason printed (`--force` to override) — the tool never
  ships a knowingly-worse schedule.
- Decode-back gate runs automatically (every patched slot must disassemble to the planned text).
- The CLI reports the whole output cubin's `verdict` and its state in `schedule`, including
  unchanged copies. `kernel_schedule` gives the selected kernel's check. In the MCP reply,
  `schedule` gives that check and `verdict` covers `cubin_b64`. When the register count rises,
  `baseline_verdict` covers the original with the raised count in `baseline_cubin_b64`.
- **ALWAYS validate bit-exact outputs on hardware** (A/B vs the original — regcount-bumped original
  when renaming) before trusting a plan; the command's output reminds you. **Run-twice is NOT a
  verdict**: schedule bugs are races that hide until memory latency stretches or warp
  interleaving shifts — use a timing-adversarial battery
  (in-kernel clock-conditioned NANOSLEEP entry chaos, a DRAM/L2 contender co-process,
  launch-geometry and data jitter, many seeded rounds).

`--no-rename` gives reorder+stall-only editing (no assembler backend needed). Either way, every
control word an applied plan ships comes from the scheduler-of-record (the sass_sched bundle,
`SASS_SCHED_DATA`), and the bytes are written by `cuda-edit patch-words`. Without the bundle or
cuda-edit the plan is refused, `--force` included, because there is no planner-only fallback. The CLI then exits 2 and writes nothing to `-o`.

**Rename mode needs the assembler backend** (`SASS_ISA_ROOT`, `NVSP_DIR` or `KBOX_SASS_ASSEMBLER_DIR`, else the repository's `sass-isa/` tree). Remote: every Modal image (the GPU workers, the CPU-NVRTC compilers and the MCP
server) bakes a minimal overlay (`modal_shared._add_sass_assembler`): the stdlib-only tool files
`sass_assemble` imports (`sass_client.py` included), the per-arch schemas and legality tables, the
regen-rs `sass` server it drives, and `cuda-edit`, with `KBOX_SASS_ASSEMBLER_DIR`, `SASS_SERVE_BIN`
and `CUDA_EDIT` pre-set. Every image has glibc 2.39 or newer, so the two binaries are the live
KernelScope serve's own files: the ENGINE generation's path-free `sass` and the deployed commit's release
`cuda-edit` (`kernelbox.release_bins`), and the deploy refuses to ship any other bytes. The MCP server also gets the pinned nvdisasm
and cuobjdump (`modal_shared._add_nvdisasm`, GLIBC_2.11; a resize's dump step reads `cuobjdump -elf`). So on Modal `sass_analyze` and `sass_resize`
(a pinned insert, a delete) work. The MCP image also ships the scheduler of record and its bundle
at `/opt/stall_data` (`modal_shared._add_sched_data`), so a flagless insert (`sass_resize_sched`)
and `sass_reschedule`, whose plan ships only when the scheduler of record verified it, work there
too, and `server_status.capabilities` says so.
**Always branch on `server_status.capabilities`** rather than
assuming — the point of that field is that deploys differ.

**Toolchain pin:** every Modal image's compilers are the CUDA toolkit in `rsi_core.toolkit.VERSION`
(CUDA 13.5.37: the slim images' wheels, the devel images' `nvidia/cuda:13.5.0` base), and `nvdisasm`,
the ISA oracle, is at `rsi_core.toolkit.ORACLE_VERSION`, 13.5.37 too. External standalone installs
relax strict enforcement with `KBOX_CUDA_STRICT=0`.

## The measured-stall workflow

Stalls come from silicon measurement, not guesswork:
- **`--auto-stall`** (on `text`) sets a **latency-safe** stall by default — correct even if the next
  instruction reads this result. `--stall-mode throughput` instead uses the independent-ILP issue
  interval (the minimum at high occupancy).
- **Dependent-issue latency has 3 tiers**: ALU → stall **4**, multi-cycle (MUFU/FLO/POPC/BREV/FRND/
  conversions) → stall **15**, fp64 (DADD/DMUL/DFMA) → stall **15** on the crippled-fp64 arches
  (sm_120a/sm_103a) but **8** on sm_100a (B200 full-rate fp64 — the measured ABSOLUTE floor).
  `lookup` reports the right one per opcode and per arch.
- **`cost`** follows the timing law's issue model (`sass-isa/timing/law.json` `issue`, read
  through `timing/resolve.py`): one instruction per cycle per SMSP, no dual issue, different pipes
  run at the same time, the same pipe serializes. The throughput floor is
  `max(bottleneck port, instructions / 4)` (`est_cycles_per_iter`; `issue_floor_cy` is the second
  term). Every row that runs takes an issue slot, a NOP or an unknown pipe too; the padding after
  the final EXIT (its self-branch and NOPs) does not (`issued_insts`). A mix of pipes can still run slower when every row has raw yield 0 and a 2-cycle pipe
  is saturated (1.29x in the law's 4-warp cells), which is a yield effect, not serialization. `serialize_cy` (every port summed) stays in the JSON as a
  loose upper bound. An arch with no law entry gets the range only.
- **Control / barrier / fence ops are covered**:
  `lookup` reports `BAR`→adu, `YIELD`/`WARPSYNC`/`BMOV`→cbu, `MEMBAR`→lsu with **exact per-op peaks**
  (`PEAK_BY_ARCH` — cbu varies: WARPSYNC 4.0 vs YIELD 0.25, so one class value would lie). Pure
  branches / `NOP` are reported as **no execution pipe** (control — keep the compiler's stall, don't
  inject a throughput interval), distinct from a genuinely-unknown opcode — so an LLM editing control
  flow gets the right answer, not "no data".

## LLM edit→run loop

```
lookup IMAD --json                 # what pipe/stall does my new instruction need?
text k.cubin 42 "IMAD R4, R5, R6, R7" --arch sm_120a --auto-stall -o k2.cubin
analyze k2.cubin --json            # unsafe dependencies, per the scheduler of record
diff k.cubin k2.cubin --json       # confirm exactly the intended change
ab k.cubin k2.cubin --kernel k --grid 16 --block 256 --buf A:4096 --args A,4096   # local GPU
# no GPU here: kbox run / kbox sass ab --remote (next section)
```

For a whole-kernel hazard scan: `analyze` (its `hazards` are the gate's check, each with a fix).

**Input validation (loud, never silent).** Every command fails with a friendly `error: ...` (exit 2; exit 1 is
the hazard gate's refusal), not a silent
corruption or a stack trace -- so the loop can trust a bad argument is caught, not applied. A typo'd `--arch` is
rejected with the valid list (never a silent sm_120a fallback); `control --stall N` is range-checked to its 4-bit
field [0,15] (out-of-range errors -- it never wraps 99->3 into a wrong-stall edit); a missing cubin gives
`error: file not found: <path>`; an out-of-range instruction index reports the kernel's instruction count.

## Remote run and A/B (no local GPU)

On a host with no GPU (an agent's shell on the serve host), the GPU is behind a KernelBox MCP
boundary. Two commands close the loop there; both send one `run_cubin_batch` per phase through
`rsi_core.mcp`, on the boundary `--boundary NAME` or `KBOX_MCP_BOUNDARY` names (or the endpoint
`KBOX_MCP_URL` names), and ask for the background line (`priority: "background"`) whenever the
server offers it (`--priority none` sends no hint). Before anything is dispatched they print the
boundary, its backend and its GPU on stderr. When nothing selected the boundary and the registry
default runs on a backend that bills per run (Modal, or a server that does not say), they refuse
and name both ways to select one; a selected Modal boundary is fine. The refusal is
`rsi_core.mcp`'s, so every other caller gets it too, for every call but `server_status` and
`gpu_catalog`: `kernelbox.ktime()`, KernelScope's `lineinfo-split ktime` and `sass-trace`, and
measured's census client. `kbox compileiq` is the exception: it connects on its own and still
falls back to the registry's default.

```
kbox doctor --agent --boundary modal              # tools, boundary, priority, watchdog; prints the exports
kbox run k.cubin --plan-file k.toml --source k.cu --bench --boundary modal --gpu-type RTX-PRO-6000
kbox sass ab k.cubin --edit 42 "IMAD R4, R5, R6, R7 ;" --auto-stall --remote --boundary modal \
    --gpu-type RTX-PRO-6000 --plan-file k.toml --source k.cu
kbox profile k.cubin --plan-file k.toml --source k.cu --boundary modal --gpu-type RTX-PRO-6000
```

**Launch description.** A KernelScope TOML launch plan, `--plan-file K.toml [--shape NAME]
[--source K.cu]` (args by parameter name, fills, `[dims]` expressions, named shapes,
`[expected]` and tolerances: [docs/LAUNCH_PLAN.md](../../../docs/LAUNCH_PLAN.md)); `lineinfo-split plan-new k.cu --kernel K`
writes one to start from. It is resolved by `lineinfo-split plan-args` in a subprocess
(`kernelbox.plan_args`: kernelbox never imports KernelScope) into the run_cubin@1 args_spec
below, with the same fills KernelScope launches. A `.cubin` carries no parameter names, so a
cubin target needs `--source`, the `.cu` it was built from. `--grid`, `--block` and `--smem`
given on the command line outrank the plan, and `--cooperative` turns a cooperative launch on;
`--args`/`--buf` beside a plan are refused (one launch, one spelling). A symbolic grid
(`num_sms`) is sized on the host from `--gpu-type`, else the cubin's arch, in the GPU catalog,
and the verb says which count it used (the worker does not re-resolve it: on another GPU pass
`--grid`). When the arch's GPUs differ in SM count (sm_89: the L4 has 58 and the L40S 142), a
GPU named with `--gpu-type` (`--gpu` for `kbox compileiq start`) is sized by its row in
kernelbox's own GPU catalog, which the verb hands plan-args as `--num-sms` (stderr says
`catalog:<label>`), never by the cached catalog of whatever boundary plan-args's environment
selects. A label that catalog gives no SM count goes to plan-args without `--gpu-type`, so a
plan that needs no count runs as before and one that needs a count is refused. A symbolic grid
under the plan's `[exec]` is sized by one locality domain of the named GPU: the `[exec]` table's
`sm_count`, else the in-tree catalog's `locality_domain_sms` fact for that label, else it is
refused. Every plan-args run for a named GPU of such an arch, with a count or without, has
`KBOX_MCP_OFFLINE=1`, so plan-args reads no boundary's cached catalog for it. For a label
without a count, the label goes back to plan-args only for such an `[exec]` grid, which only
`--gpu-type` sizes. A run that names no GPU takes the SM count of the GPU it lands on.
`kbox run`, `kbox profile` and
`--emit-request` read it from the default GPU of the server the run is sent to, as its
`gpu_catalog` serves it, and only when the plan needs `num_sms`. A plain `--dry-run` asks no
server and uses the catalog's own default, and so does an `--emit-request` that no boundary
answers, as its limits fall back to the built-in ones (`--emit-request` with `--dry-run` is an
emitted request). For such a plan with a symbolic grid and no `--gpu-type`, the server's default
GPU is read before the checks that come after the grid is sized (the target's own checks of
its kernel and `--define`, `--head`, the `[expected]` files, `--bytes`, `--launches`, and
`kbox profile`'s args), so a bad flag there may be reported only after the server is reached,
or after its setup error. On every other arch, every local check comes before the server is
reached. A GPU named with `--gpu-type` on such an arch is refused on a boundary that serves it
with another SM count than kernelbox's catalog gives it, or with none: a local board is served
under its arch's catalog labels with its own count, so a local L40S serves the L4 label with 142
SMs, and a grid sized or written for the L4's 58 would run on 142. `kbox run`, `kbox profile`,
`kbox sass ab --remote`, `kbox stress validate` and `kbox compileiq start` refuse it from the
`gpu_catalog` they read, and so does an `--emit-request` whose boundary answers. A dry run, and
an emitted request no boundary answers, are not checked. `kbox climb` pins a climb only on an
arch whose GPUs differ in SM count: there `init` must name the GPU (`--gpu-type`), whatever the
grid, and every later command runs on it (another `--gpu-type` is refused). A workdir made
before the L40S joined the catalog is pinned to the L4.
Where the GPU cannot be known, the grid is refused rather than guessed: `kbox sass ab --remote`
and `kbox compileiq start` plan before they reach a server, so they refuse it, and so does every
verb when the server's default has no count or there is none
(`plan_args.implicit_num_sms`). A server default of another arch is refused with the GPUs that
load the cubin and their prices, as the cubin check words it. Name the GPU (`--gpu-type`, or
`--gpu` for compileiq) or pass `--grid` to run such a plan. `--atol`/`--rtol`, when given,
outrank the plan's `[expected]` tolerances. `kbox run ...
--emit-request req.json` writes the resolved request whole (cubin bytes included) with no GPU
work: its `items` go to the KernelBox MCP's `submit_cubin_batch` as they are. It passes the live
run's limits, from the boundary's `server_status` or else the built-in defaults (stderr says which). The plan's `[expected]` outputs ride as `--expect`s
with each output's own tolerance; an explicit `--expect` for the same output wins. The plan's
`bench`, `timeout` and `gpu` are the verb's flags here, and a note on stderr says so.

Or `--buf NAME:DWORDS` with a comma `--args A,B,64,1.5` (zeroed int32 buffers, as the local
`ab` takes), or `--args @args.json` / an inline JSON list: the run_cubin@1 args_spec that
`lineinfo-split ktime --args @file` takes, one entry per kernel parameter:

```json
[{"kind": "buffer", "elem": "f32", "count": 4096, "init": "randn", "seed": 1},
 {"kind": "buffer", "elem": "f32", "count": 4096, "init": "lis"},
 {"kind": "buffer", "elem": "f32", "count": 4096},
 {"kind": "scalar", "ctype": "f32", "value": 2.0},
 {"kind": "scalar", "ctype": "i32", "value": 4096}]
```

Buffers are seeded on the worker from `kerneltools.seed_patterns` recipes with KernelScope's salt
rule, so one args file gives the same bytes in `kbox run`, the remote A/B and ktime. Every buffer
is an output. Refused here (use KernelScope): `pack`, `place`, raw `init: "bytes"`, and, in
`kbox sass ab --remote`, `kbox compileiq` and `kbox profile`, a plan buffer bound to an h5
dataset or a literal array (a JSON args_spec carries no bytes; a plan's `rand`, `perm` and
`ones` fills go as the worker's own recipes). `kbox run --plan-file` ships such a buffer inline
as a `data_b64` seed when the call that carries it fits 1900 KiB encoded
(`remote_run.CALL_INLINE_CEILING_BYTES`: the GPU call's argument dies near 1.9 MiB on Modal).
What counts is what is sent: the zlib+b64 seeds and expected (zero padding compresses away; a
plan `[expected]` an explicit `--expect` replaced is not sent), the base64 cubins and the
dither's extra items. A bigger call is refused with the encoded sizes and the next step
(`stage_blob`, then a `seed: {file, sha256}`). Only that path takes the `bytes_file` row
`plan-args --expected-dir` writes; any other args_spec holding one is refused as a raw
`init: "bytes"`.

**`kbox profile`** (`python -m kernelbox.profile_cli`) sends the same launch as one
`profile_cubin_batch` item (NCU; any tier): each buffer
seeded with the recipe `kbox run` sends, `--metrics`, `--section`, `--profile`,
`--clock-control` and `--cache-control` passed to the tool, and prints its `summary_header` and
`summary` (`--json`: the item, elided, and the tool's result; `--dry-run`: the item). Exit 0 profiled, 2 refused or
failed.

**`kbox run`** prints the status, each output's sha256 over the full buffer and its first
`--head` elements (or the entry's `read_back`), the `--expect KEY=FILE` verdict (raw bytes or a
`.npy`, compared on the worker with `--atol/--rtol`; a bf16 output is compared as its int16 bits,
so it takes only a tolerance no bit difference passes, e.g. `--atol 0 --rtol 0`), the benchmark (`--bench`, `--benchtime`,
`--l2-start`/`--l2-mode`, `--launches`, `--no-verify`), and the GPU: uuid, device, SM count. A `.cu` target is compiled by the server with
NVRTC (`--define`) with `--use_fast_math`, or IEEE with `--no-fast-math` (the summary's `math` names it);
a `__sass__` source is refused (build it with `lineinfo-split inline-sass`).
`--json` prints `{summary, response}`, with every URL's credentials and query redacted;
`--dry-run` prints the request and calls nothing. A reply that leaves out a requested output,
returns one of another size or without a well-formed sha256, or benchmarks without its variance,
is refused. When an output fails its `--expect`, the timings are withheld (from `response` too). Exit: 0 ok, 1 an `--expect`
or the benchmark's check launch failed, 2 refused or failed (the message leads with the stage; a watchdog kill names the limit,
0.75 s by default; a server may cap a background caller's with `KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S`, off by default). `--bytes N` (the bytes the kernel
moves to and from DRAM per launch) adds a `roof:` line: GB/s and the percent of the board's
measured copy roof and DRAM peak (`kbox_help('machine')`); above 100% it warns that the count is
wrong or the data came from L2.

**Power.** A server with `run_cubin_power_samples` samples the GPU's power on its own thread
during every timed item's launches; `kbox run` prints a `power:` line (mean and max W over the
timed window, the readings and their spacing, the energy counter, the share of the window the
timed launches fill, and a note when the readings are too few or the window is mostly L2
preparation, which makes it the window's power and not the kernel's), and `kbox sass ab --remote`
one per arm (the median of its rounds). `--no-power` turns it off (`benchmark.power: false`);
`kbox run --power-raw FILE` writes every reading of the timed item to FILE (`benchmark.power:
"raw"`, read back from the server's artifact). An older server prints `power: not sampled`.
[BENCH_POWER.md](BENCH_POWER.md) has what is read and the rates measured.

**How a time is measured.** One launch per CUDA event pair ends on the GPU's completion tick:
about 2.05 us on the RTX PRO 6000, and the tick's phase is locked to the work the stream ran
before the start event (the L2 preparation, or the warm launch), so undithered a 1 us change
reads as 0 or 2 us with a tight ci95, and neither more samples nor more rounds average it out.

So one launch per event pair is **phase-dithered** by default (`kernelbox.phase_dither`;
`--no-dither` turns it off). The client adds one kernel to the item, `kbox_phase_dither`, and
puts it first in the plan, inside the event pair: one warp spins 1 + 2 * frac(k * golden ratio)
ticks of `%globaltimer` on its k-th launch, so each sample of the kernel after it ends on a new
phase of the tick and the mean moves with the kernel's time (0.022 us RMS off the kernel's own
time over 3-30 us on silicon, against 0.50 us undithered). A reference item times the dither
alone, the same way, and is subtracted: `bench: per launch X ± Y` is the kernel's time per
launch as in a stream of launches (its run plus the gap its launch adds), not the ~2.9 us
first-launch latency an undithered pair carries. That gap is ~0.7 us for any plain launch and
~2.05 us for a cooperative one, so a third item, the null twin (the same block, dynamic smem,
cooperative flag and cluster, an empty kernel on one cluster, dithered the same way) measures it:
`split: kernel alone X + launch gap Y`. The remote A/B times one twin per arm launch and prints
the same `split:`, and `LAUNCH:` when the arms launch differently; its verdicts and `--promote`
read the time per launch. `--bytes` reads the kernel alone. The dither's cubin is built here with
ptxas for the timed cubin's arch (cached under the user's `.cache/kernelbox/phase_dither`); a `.cu`
target gets its CUDA source (the server compiles it; name the kernel with `--kernel`). The first
step's output clear moves onto the dither step, so the benchmark still clears inside the L2
preparation. Samples more than 3 IQRs (at least a tick) above the quartiles are another
context's time slice (130-280 us on a self-hosted RTX PRO 6000): the largest one is taken out of the mean and
variance exactly; an item that still spreads too much (a second one) is dropped, with its round,
from every arm (a server with `benchmark.samples` returns the samples and drops none). `--promote`
takes only rounds no item needed cleaning, and charges the patched cubin with whatever the robust
rows left out of its plain mean beyond the baseline's (its own slow launches). The verdict counts
a cubin's own slow launches too: when one arm's fence cut launches in at least 3 of the 4
rounds and the other arm's in at most 1, those launches are that kernel's own rather than another
context's time slices, so both arms are judged on every launch, and the report says so
(`judged on every launch: ...`). KernelScope's Compare and bench_pair use the same rule
(`phase_dither.own_launches_verdict`). A phase guard checks that every
dithered item spread at least 0.35 of a tick (the dither spreads 0.5-0.71); if not, the verdicts
fall back to the undithered step rule and the `timer:` line warns.

A server with `benchmark.launches` (capability
`run_cubin_bench_launches`) times N launches back to back between one event pair and reports
every stat per launch, which divides the tick by N; `auto` picks N so one sample spans about
200 us (`--launch-window-us`, which alone asks for `auto`). Launches 2..N start from what the launch before them left, in L2
and in the outputs. That keeps the meaning of `--l2-start warm` and `none`, but not of
full-clean or full-dirty, where only the first launch starts from the prepared L2 (an 8 MB kernel
read 6.94 us alone and 2.67 us per launch chained). So the default is `auto` under `--l2-start
warm` or `none` and one launch per pair otherwise; `--launches N|auto` asks for a chain anyway.
The `timer:` line says which ran, the timer step per launch (the board's tick / N, from the GPU
catalog; "unknown" for a board without one) and what L2 launches 2..N saw. A chained time
drops the ~2 us tick and keeps a ~0.85 us launch gap, as a dithered one does; an undithered
one-launch time carries the ~2.9 us first-launch latency and the tick, so compare like with like.
A chain is never dithered (its step is already the tick / N).

**The timed launches are the checked launches.** The outputs a run returns come from its first
launch; a kernel that keeps `__device__` state could do the work once and return at once on every
timed launch. So a server with `benchmark.verify` (on by default; `--no-verify` skips it) runs one
more timed launch after the timed ones, from the item's start state (inputs copied in again,
outputs back to their seeds), and compares its outputs with `--expect` (with its tolerance) or
with the first launch's. An output that fails its `--expect`, or that the check launch left at its
start state (the clear, or the seeds), withholds the timings and the run is not ok ("the checked
launch after the timed launches did not reproduce the outputs"); KernelScope shows such a run with
its outputs and no timing (`detail.timings_withheld`). An output the check launch wrote, but not as
the first launch did, changes run to run (float atomics): the timings stand and the `timer:` line
warns, since the check cannot tell a skipped part of the work from that noise; `--expect` with a
tolerance checks such an output. A lazy test kernel that skipped its work on timed launches read 20x faster than its honest twin
before this check existed.

The timed launches start from the outputs the launch before left (launches 2..N of a chain, and
every timed launch of a plan that does not clear its outputs, which is every `kbox run`). A kernel
that keeps a done flag or a counter in an output buffer and never resets it skips its work there,
yet computes on the check launch from the start state. So, where that applies, the check also
launches from the state the check launch leaves, one launch from the start state
(`verify.rewrite`). Two launches from there sort the outputs first: an honest write-only output
holds the first launch's bytes after any launch, and so does a lazy kernel's, which a launch after a
working one leaves as it is; an output either launch leaves unlike the first launch's bytes reads
its own contents (in place, accumulating) or changes run to run: read-write
(`rewrite.read_write`). On the others, of up to 1024 sampled elements the last launch wrote, half
(at most 64 per output, spread over the buffer) go back to their start bytes and each must be
written again; then the other half, so a flag the first half put back stays set in the second. A
read-write output's element cannot be probed so: an honest in-place kernel can map a reset element
back to its very start bytes (a bf16 or fp8 rotation that rounds back: `rope_neox` in place failed
that in 10-25% of runs). So read-write outputs are judged whole. With more than one, each first
goes back alone to its start state (the others, where a flag or counter may live, as the launches
left them); if it stays at its start state everywhere over two launches the timings are unchecked
(a lazy kernel, or an honest update that depends on the other outputs: not told apart). Then all
of them together go back to the item's start state with the inputs staged again, one launch, and
each must match its `expected` (with its tolerance) or the first launch's bytes; left at its start
state whole it is skipped work, at its start bytes only at some sampled elements the first launch
wrote it is unchecked, written otherwise it changes run to run (a warning). An honest deterministic
kernel reproduces the first launch exactly, so it is never withheld. A skip withholds the timings.
Unchecked (`verify.rewrite_unchecked`, and a client reads the timings as not checked: a climb does
not promote on them) is: nothing written to probe, any output that cannot be probed (copy-backed
bfloat16 or strided), or one of the undecided cases above. Not caught: a done flag kept inside
a read-write output itself (the reset clears it; the flag is then a wrong element of that output,
which the first launch's correctness check sees: `expected`, a climb's reference, the A/B's byte
compare); a kernel that skips an element only when that same element already holds a result; a
counter that turns lazy after more launches than these few; a kernel that skips only some
launches; and one whose lazy launches still change most of an output everywhere.

A check launch whose output differs from the first launch's counts as run-to-run noise only when
it wrote the sampled elements the first launch wrote: a lazy launch that still stamps one element
(a heartbeat) leaves the rest at their start bytes and is withheld.

**`kbox sass ab --remote`** resolves the launch plan and applies any requested
edits locally against one copy of the baseline. The local nvdisasm check
reads the exact bytes that will run, even if a build replaces a file during
the comparison. Both cubins get the same seeds and the worker's seed echoes
must agree. The comparison checks the SHA-256 digest of each full output
buffer. Where the server offers `repeat`, each cubin runs twice to check
for instability and the GPU counts the dwords that differ. A mismatch or
an unstable kernel withholds the timings (exit 1). Otherwise the second
call times `--rounds` interleaved rounds (A,B then B,A), each item
`--benchtime` seconds; `--iters` is local only. The verdict judges the paired rounds: the mean over
rounds of each round's A-B difference of means (every round weighs the same, however many launches
it fitted), against the larger of the t95 interval of those differences, where a drift both
cubins share cancels, and the per-iteration ci95. It is PARITY within the noise, FASTER or SLOWER
outside it, and INCONCLUSIVE with no variance estimate (one round of a single launch per cubin:
use `--rounds 4`). The report is that verdict line, a median/min/mean table pooled per cubin and
the GPU's uuid; `--json` carries the local keys plus `verdict.call` and `remote` (boundary, GPU,
rounds). When a worker reports kernel provenance, each arm's function and cubin hash must
match the request in the initial check and every timed round. A repeat needs a stability
verdict consistent with the output and module global counters. Matching hashes cannot
override differing dwords counted by the GPU.

The timed rounds all use one N: when a chain is the default (`--l2-start warm` or `none`), a short
`auto` benchmark on the correctness items picks it (the larger arm's). At one launch per pair
every timed item is phase-dithered and the batch holds a reference item per round, as many as
fit (one at 31 rounds); the table shows the per-launch mean ± ci95 only (a dithered sample's minimum
is the dither's) and names the rounds it dropped. Undithered (`--no-dither`, or a guard that
failed), a difference within one timer step is PARITY with `within_quantum` (the noise is never
taken below the step). Each timed
batch ends with a null-kernel floor item (an empty kernel on the arms' grid and timing): the
`floor:` line says what a launch costs with no work, and warns when the arms are within 3x of it.
Two guards flag the verdict line (`[FLAGGED by the ... guard]`) and print a `GUARD` line: `clock`,
when the arms' SM clocks (NVML, sampled either side of each timed item; capability
`run_cubin_bench_clock`) differ by more than 2% in the median paired round AND the arms' median clocks
differ by more than 2% (a clock that moves under both arms alike, a power cap, is in the verdict's
spread already: [BENCH_POWER.md](BENCH_POWER.md)); `contention`, when the timed call's own reply
says it yielded or was preempted between its items, or started before the co-tenant's lease
drained (`lease_undrained`), or when `gpu_queue`, read right before and after the call, shows a
row running across it. A row running only at the after-read counts only on a server with more
than one GPU slot: with one slot it started as ours ended. A benchmark whose check launch
fails refuses the A/B (exit 1); a timed item the server did not check (an older server) makes
the `timer:` line say "not checked".

`--promote MIN_SPEEDUP` (with `--rounds` >= 4) adds the climb promotion test,
`remote_run.promote_verdict`: CompileIQ's validator (`kbox_help('compileiq')`, "Evidence") on the
per-round medians (dithered: the per-round per-launch means). It keeps the patched cubin only when
the lower end of the two-sided 99% t interval of the paired log speedup (a one-sided 99.5% bound)
is above MIN_SPEEDUP, so is the ratio of the arms' mean times (a geometric mean of swinging
per-round ratios can favour a slower cubin), no guard tripped, every timed launch was checked, and the rounds' ratios are
not all equal (medians on the timer's step agree to the bit, and a zero spread bounds nothing).
Phase-dithered rounds whose guard passed take that bound as it is: the step's error is random
from sample to sample and averages out over rounds like any noise. Otherwise the bound is taken
less one timer step per arm (a locked tick's error is systematic, so more rounds do not average
it out) and the timer step must resolve the minimum effect. Run it on fresh rounds, never the rounds that picked the candidate: a climb that keeps
the best of many paired verdicts keeps noise.

A climb harness calls the same small functions in `kernelbox.remote_run`:
`promote_verdict(stats_a, stats_b, min_speedup=, quantum_ms=, guards=, checked=, dither=)`
(`dither`: the phase guard of `phase_dither.dithered_rounds`, whose stats the arms then are);
`timed_launch_check(result)` (did the server check this result's timed launches, and did the
check pass: `{checked, ok, why, check_launch_us}`); `timer_step_ms(result)` (the `quantum_ms`:
the board's tick / the launches per sample); `clock_guard` and `contention_guard`.

**Per-call limits.** A `run_cubin_batch` call takes at most the server's item cap (64, or
`capabilities.max_run_cubin_items`) and brings back at most 8 MiB of inline readback over all its
items (`KBOX_READBACK_TOTAL_BYTES`). `Remote.run_batch` refuses a call over either before it
dispatches; `remote_run.split_batches` cuts a list of items into calls within both. The remote
A/B's timed call holds two items per round, the floor and (dithered) up to one reference
per round, as many as fit, so `--rounds` is at most 31.
KernelScope's `mcp_exec` refuses the same way, in words, before its dispatch.

**`kbox doctor`** exits 0 when no check FAILs (warnings allowed) and 1 otherwise; URLs in its
report are redacted.

**The decoder and the oracle.** SASS decoding needs the regen-rs `sass` binary (`SASS_SERVE_BIN`;
there is no Python fallback). Without it a dump refuses with "the Rust SASS decoder ... is not an
executable file", not with a schema message. The assembler's nvdisasm oracle, which gates every
edit, runs the same binary but finds it through `SYNTH_SASS_BIN` (else the in-tree build), so a
worktree without the build needs both variables. `kbox doctor` checks both and prints the exports.

## Data provenance

Pipe, throughput and latency were measured on silicon (sm_120a first, then sm_100a and sm_103a)
with the body-patch and NCU method: one opcode repeated 256 times in a skeleton kernel with no
stores, 32 warps, and full sub-pipe NCU statistics. The pipe classes reproduced 274 of 274 and the
throughputs 98 of 98 on a second run. The tables ship as JSON data that `kerneltools.sassedit.analyze`
loads (`stall_table.json`, `latency_table.json`, `subpipe_table.json`, `pair_floors.json`).
