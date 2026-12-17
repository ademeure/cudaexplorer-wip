# CUDA Explorer from a script or an agent

Every CUDA Explorer capture has a browser-free form with the same refusal
codes and documents as the UI. The loop an agent runs with these verbs and
the KernelBox MCP is in [clients.md](../../../docs/clients.md), and the
optimization loop itself in [optimization.md](../../../docs/optimization.md).

## Capture verbs

| capture | CLI (`lineinfo-split`, from `studio/kernelscope`) | Python verb (`kernelbox`) | HTTP (a serve) |
|---|---|---|---|
| run / bench a cubin | no local GPU needed: `kbox run k.cubin --grid G --block B --args @args.json --bench --boundary NAME`, A/B with `kbox sass ab A.cubin --edit ... --remote` (kernelbox [SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md) "Remote run and A/B") | `rsi_core.mcp.call("run_cubin_batch", {"items": [...]})`; `kernelbox.iterate` needs a local GPU | `POST /api/sassrun` (`bench`, `compare`, `ref`, `sanitize`; `hang_snapshot: true` runs it as a ktime hang capture and says where each warp stopped, [HANG_DEBUGGING.md](HANG_DEBUGGING.md#from-a-run-hang_snapshot)) |
| measured timing (ktime) | `ktime <k.cu\|.cubin> --kernel K [--arch A] --grid G --block B --args @args.json`, or `--plan-file k.toml` for the args and launch; `--sections 0x120-0x180,0x400-0x460` times only those SASS ranges; `--gpu-state idle\|load --gpu-state-ms N` puts the GPU in a named state before each measured launch; `--pristine-cubin` says a `.cubin` target is unedited compiler output, so a verifier flag on ptxas's own schedule is waived when the instrumentation covers it no worse (a `.cu` is always so); `--capture-mode direct --spill` spills live registers to the thread's stack frame (STL/LDL) where a point has too few dead ones, instead of leaving it not timed (off by default, `KTIME_SPILL=1`); `--dual-copy off` builds a warp-filtered direct capture as the single copy and `--dual-copy on` makes the dual copy's refusal the build's (default `auto`); `--schedule proven\|repair\|reschedule\|force` says what of your kernel ktime may change when the scheduler cannot prove its build (default `repair`, [below](#what-ktime-may-change-in-your-kernel-schedule)); then `ktime-report <K>.ktime.json\|rn_…` or `ktime-get` (below) | `kernelbox.ktime(target, kernel, ..., plan=, sections=, store_width=, store_cache=, ur_capture=, gpu_state=, gpu_state_ms=, pristine_cubin=, spill=, dual_copy=, schedule=)` → `kernelscope/ktime@1`; `return_doc=False` → the lens, the per-point table and the document's `path` | `POST /api/ktime` (`summary_only`; `spill: true` with `capture_mode: "direct"`; the serve builds the single copy, and `dual_copy: "on"` refuses; `schedule`), `/api/ktime_get` (`summary_only`), `/api/ktime_report` |
| SASS trace (every destination write) | `sass-trace ... [--plan-file k.toml] --warps F[,N]` or `--cta X[,Y,Z] --warp N\|all`; `--capture-mode crash` for a kernel that faults or hangs, `--fence gpu`; then `sass-trace-get <K>.sasstrace.json --format rows` (an agent: `--format jsonl --dest R12 --op LDG --as f32 --collapse-uniform`) | `kernelbox.sass_trace(..., cta=, warp_in_cta=, capture_mode=, fence=)` → `kernelscope/sasstrace@1`, `kernelbox.sass_trace_records(doc_path, warp=, lanes=)` | `POST /api/sass_trace` (`warps: {cta, warp}`, `capture_mode: "crash"`, `fence`), `/api/sass_trace_get {"format": "rows"}` (the CLI's filters: `dest`, `rows`, `opcode`, `as`, `collapse_uniform`) |
| CUDA (source) trace | `trace <k.cu> --kernel K [--plan-file k.toml]` (also `explain`); `--scope block` traces a source's `__sass__` blocks against their `else` reference ([INLINE_SASS.md](INLINE_SASS.md) §15); `trace-get <k.trace.json> --lanes 0-7 --iter 0-3` reads one back (the verdict, then the waveform as text) | — | `POST /api/trace` (`scope: "block"`); the stored traces: `/api/trace_list`, `/api/trace_get {id, warp, lanes, lines, iter}`, `/api/trace_diff {a, b}`, `/api/trace_explain {id, against?}` ([below](#reading-a-cuda-trace)) |
| a default launch plan | `plan-new <k.cu> --kernel K -o k.toml` | — | `POST /api/plan_generate` |
| profile | — | KernelBox MCP `profile_cubin_batch` | `POST /api/profile` |
| inline SASS (`__sass__` blocks) | `inline-sass <k.cu> --arch A -o out.cubin --json rep.json` | — (`kbox iterate` runs it first, local GPU) | `POST /api/inline_sass {name, expect, function?, mode?, run?}` after a recompile, `expect` being its reply's `working` as it is ([INLINE_SASS.md](INLINE_SASS.md)) |
| the blocks' `else` reference | — | — | a source whose blocks all carry an `else` states it, and a compare that names it builds it: `/api/sassrun {compare: true, ref: "stated"}`, or `/api/ref_compare {name}` with nothing pinned; no build pins it |
| the inline SASS reference (every word and refusal code) | — | — | `GET /api/inline_sass_reference` (JSON), `.js` (the page's script), `.txt` (the agent text, also over MCP in two parts, `help {topic: "inline_sass_reference"}` and `help {topic: "inline_sass_refusals"}`) |
| SASS text edit | `kbox sass text-edit k.cubin --dump-only --ctrl`, then `--from-file k.sass --ctrl --ctrl-mode pins --check` (a raw cubin: no history, no run) | `kerneltools.sassedit.run(argv)` | `POST /api/sass_textedit {name, function, dump_only, base: true}`, then `{text, base_sha256, check_only?, run?}` ([SASS_EDIT.md](SASS_EDIT.md)) |
| latency model | `pipeline` writes it into `artifact@1` | — | `POST /api/latency_recompute {name, function}` ([LATENCY_MODEL.md](LATENCY_MODEL.md)) |

Every HTTP op is also a tool of the serve's own MCP server (`/mcp`,
[below](#connect-an-mcp-client)).

**Inline SASS reference.** Every keyed serve reads the release's
`inline_sass/reference.json` for the script (`.js`), JSON (no suffix),
agent text (`.txt`) and MCP `inline_sass_reference` help topic. When a release lacks the
file, the people front builds the reference in memory on the first script
request and returns HTTP 200. Shared serves (keyed or public) and local owners' serves do the same on
first use whenever the file is missing or unusable. Each keeps its own copy
and never writes the file. A person's jailed serve builds nothing and returns
HTTP 503 (`inline_sass_reference_unavailable`) if it cannot use the file.

`args.json` is the `run_cubin@1` args_spec list, one entry per kernel
parameter: `{"kind": "buffer", "elem": "f32", "count": N, "init":
"randn"|"zero"|..., "read_back": N}` or `{"kind": "scalar", "ctype": "i32",
"value": V}`. A refusal names the valid `init` and `ctype` values. `ktime`
and `sass-trace` take `--error-file PATH` and write
`{schema, code, stage, message}` there on a refusal (exit 3), which the
Python verbs read back as a typed error. `trace` and `sass-trace-get` have
no `--error-file`: they print the reason and exit non-zero.
Contracts: [SASS_TRACE.md](SASS_TRACE.md), [LAUNCH_PLAN.md](LAUNCH_PLAN.md),
and for ktime the serve's `help {topic: "ktime"}`.

**A launch plan instead of `args.json`.** `ktime`, `sass-trace`, `trace` and
`explain` take `--plan-file k.toml`, the serve's TOML plan (args by name,
fills, dims, packs, tolerances, grid, block, `gpu`, `trace.warp`), resolved by
the serve's own resolvers with no serve ([LAUNCH_PLAN.md §2.1](LAUNCH_PLAN.md)).
`plan-new k.cu --kernel K -o k.toml` writes the serve's default to start
from, and says the launch it assumed. A `--grid`, `--block`, `--shmem`,
`--gpu-type` or `--timeout` given on the command line outranks the plan. The
CLI has no launch record, so a plan launch must name grid and block (in the
plan or as flags), and an omitted smem is 0; a serve may inherit those from
a stored launch instead. `ktime` and `sass-trace` check that launch (flags
over the plan, in the plan contract's words) before they resolve the arch or
compile. A bare `.cubin` needs `--source k.cu` (the parameter
names come from the source); a C++ kernel's source name runs as its cubin
symbol, as on the serve.

**The arch.** Without `--arch`, a verb takes the arch of the GPU that will run
the code: a `.cubin`'s own ELF arch, else the GPU of an explicitly selected
boundary (`--boundary NAME` or `KBOX_MCP_BOUNDARY`, or an exported
`KBOX_MCP_URL`), else the default boundary's GPU; never this machine's GPU,
since every run goes to a boundary. A verb about to dispatch reads the
boundary's catalog live, and a capture whose run reports another GPU is
refused. The arch resolves when the verb first needs it, after its own
argument checks, and one stderr line says where it came from. Nothing
resolved exits 2 naming `--arch` and `KBOX_MCP_BOUNDARY`. `ktime` and `sass-trace` build for every fleet arch
(sm_80 to sm_120a) and refuse any other resolved
GPU, listing the boundaries this box defines. Modal's catalog, for the
arches these tools target: L4 and L40S (sm_89), A100-40GB (sm_80), H100
and H200 (sm_90a), B200 (sm_100a), B300 (sm_103a) and RTX-PRO-6000
(sm_120a), each `--boundary modal --gpu-type <type>` (billed per run); no
sm_75 part. The serve resolves its fallback arch after it loads its
persisted boundary and GPU (from the cached catalog; cold: sm_89, said on
stderr, until the catalog is read: the start's dump-lane warm-up, when it
runs, asks KernelBox before it starts the warm parent, any warm parent start
reads the cached catalog again, and a parent started after the catalog
answered warms that GPU's arch in place of sm_89; a warm parent already up on
sm_89 retires once none it forked is alive, and a worker started cold reads the
cached catalog again), and a
request that selects no GPU compiles for its boundary's current default GPU.
A catalog that cannot name that GPU (the box could not see its device)
refuses the request (`gpu_unresolved`) rather than
compile for the fallback, and so does a named or saved `gpu_type` it lists
without an arch, or does not list.

## What ktime may change in your kernel (`schedule`)

ktime puts its clock rows between your kernel's rows, and the scheduler of
record must then prove that every pair of rows still keeps its order. The
request key `schedule` (the CLI's `--schedule`, the Python verb's
`schedule=`, and the page's Schedule choice under the capture settings'
Advanced fold) says what may change when it cannot:

- `proven` changes only ktime's own rows. A pair the scheduler cannot prove
  refuses the build.
- `repair` (the default) builds as `proven` does while every pair proves, so
  such a kernel builds to the same bytes, unless the scheduler raised the
  stall of one of your rows to cover a floor at ktime's edit and said so.
  `repair` takes exactly that stall when ktime can vouch for the
  raise (among its checks, the row must be one of your kernel's whose
  control word ktime did not set, and the old stall your kernel's own), and
  labels the run as measured on a changed kernel, with the row. `proven`
  never ships a raised stall, and a raise ktime cannot vouch for never
  ships under any value. When a pair does not prove, ktime shows the
  refusal, frees that pair's own rows of your kernel (their stall, barriers
  and waits) and builds again. The scheduler must prove the result, and the
  run is labelled as measured on a changed kernel, with every row it
  changed. When the scheduler still cannot prove it, the refusal is the
  first build's, from before repair freed any of your rows: its records and
  its `not_timed` advice (such as narrowing a span) are that build's, and
  what repair freed and its last round's whole text and detail are kept in
  `detail.repair`.
- `reschedule` lets the scheduler re-solve your kernel's control words (its
  `barrier-realloc` tier, then `full-refill`). The result is proven and
  labelled as `repair`'s is, with the tier that built it.
- `force` builds as `proven` does first, and only when that build refuses
  builds again with every unproven pair of the compiler's own rows shipped
  as it is. The run is labelled unverified, and its outputs are compared
  with the unpatched kernel's, as every run's are. A pair that touches a row
  ktime inserted still refuses.

A hang capture always builds as `proven`, whatever `schedule` says, because
its job is the kernel's own hang: the page greys the Schedule choice out for
it and sends none, the serve, the CLI and the Python verb plan none for it
(so it shares the plain build's memo entry), and its document records
`used: "proven"`. So does a dual
copy's stage 2, so a warp-filtered direct capture reaches `repair`,
`force` and `reschedule` only through its single copy (`dual_copy: "off"`,
or the fallback when the dual copy refuses). A dual copy asked to
`reschedule`, which only the CLI and the SDK build (the serve always builds
the single copy), records `"asked": "reschedule"` beside `"used":
"proven"`, has no label, and carries the build warning coded
`schedule_not_rescheduled`, which says so and names `dual_copy: "off"`.
`repair` named explicitly plans
exactly as no `schedule` does, on every surface, so both share one build
memo entry.

So the default never refuses where a repair proves, and never hides that
it repaired. A run's document holds the outcome as `schedule` (`asked`,
`used`, `verified`, `kernel_changed`, `tier`, `label`, `changed_rows`,
`forced_pairs` and the proven build's `refusal`). Each shard lists the rows
it changed and the pairs it forced, and a pair may have one record per
register, so the counts below count a row once by its pc and a pair once by
its producer and consumer, as the label does. When `label` is null (your
kernel, unchanged) no surface adds anything: the replies, the catalog row
and every text read exactly as they did before `schedule`. The one
exception is a dual copy asked to `reschedule` (above): its warning is in
every list of the run's warnings, and the warp table and the stderr notice
of `ktime-db` and `ktime-sql` lead with it where a label would stand. When
`label` is not null, these surfaces show it:

- the page: a banner above the Warp timeline's results (red for an
  unverified build, amber for a changed kernel) with a table of at most 12
  changed rows or forced pairs and a count of the rest; it sits above the
  "not drawn" note of a capture whose warps were not sent, and full window
  opens at it. The result line and the Overview card carry a short chip
  ("CHANGED KERNEL" or "UNVERIFIED BUILD") whose title is the whole label
  and which opens the Warp timeline tab. The chip sits beside the SASS
  pane's title while its wait column shows the run's waits, and its words
  follow each time on the source pane's mark lines, whose hover leads with
  the label. A Stored runs option starts with its words and has the label
  as its title, the run history marks the run's result, and the A/B
  compare leads with each side's label.
- the CLI: the capture's summary, `--build-only`, `ktime-get` and
  `ktime-report` (text and warp table) print it as their first line, the
  summary and `ktime-get` with at most 12 changed rows or forced pairs; the
  JSON forms (`--json`, `--summary-file`) carry `schedule_label` as their
  first key. `ktime-sql` and `ktime-db` print it as their first line on
  stderr, so stdout stays plain TSV. They take it from the database's own
  `meta` row `schedule_label` alone, which every labelled run's database
  has, and read no capture for it; a labelled run's database built before
  that row prints no label on the command line. A dual copy
  asked to `reschedule` has no label, so its warning leads instead: the
  warp table takes it from the document as its first legend line (text and
  JSON), and `ktime-sql` and `ktime-db` take it from the database's
  `warnings` table for their stderr.
- the serve and the MCP: the `ktime` and `ktime_get` replies lead with
  `schedule_label`, then a short `schedule` summary, and keep the label at
  every detail and cut, but a `get_page` page of a held reply does not
  carry the label, so read a page beside its reply's label; a
  stored run's brief leads with its own label only (and
  only a ktime reply's brief keeps a `schedule` key). `ktime_get`'s run
  listing puts each labelled row's `schedule_label` first, and its brief
  keeps them as `schedule_labels`, each beside its run id. `ktime_report`
  leads with `schedule_label`, its report and warp table carry it as their
  first key and its text as its first line; `ktime_query` leads with it
  (from the run's catalog row for a database built before the `meta`
  row); `ktime_diff` leads with each side's label.
- the Python verb: the document it returns (`return_doc=True`, the
  default) and the summary of `return_doc=False` have `schedule_label` as
  their first key; the document carries the block.

The kernel a run timed is one of the facts two captures must share for
`ktime_diff` to compare them: your kernel, or the `schedule` value it was
built under with the `schedule_digest` of the rows it changed and the
pairs it forced. So a changed or unverified run compares only with a run
built under the same value with exactly the same changed rows (and the
control words written into them) and forced pairs, shard by shard, and a
pair that differs says why in `schedule_refusal`, which the page shows in
place of the deltas. The page's state A/B takes the newest B capture that
`ktime_diff` does not refuse, passing over one of which it can't tell
which kernel it timed; when none qualifies, it falls back to the newest
capture it tried, and draws its deltas unless `ktime_diff` refused it.

`ktime_diff {run_a | run_id | name, function?, run_b | ref_run_id?, vs?,
normalize?}` names side A by `run_a` (or `run_id`) and side B by `run_b`
(or `ref_run_id`); both spellings of one side must agree. Each side carries
its measured `clock_ghz`, and two clocks more than 2% apart are listed in
`differs` (as `clock_ghz`), so such a pair is not comparable. `normalize:
"clock"` adds each point's `us` on each side at that side's own clock, with
`delta_us` and `kernel_us`, and `"total"` adds each point's `of_kernel`, its
cycles over its own run's kernel cycles, with `delta_of_kernel`; either
orders the points by the normalized delta, and a side without the clock or
the kernel cycles refuses by name. The default `"none"` is the reply as it
was. The warp-lifetime note (`key_metrics.previous_ktime`, and the
brief's `median_is`) compares the same fact, so it never calls a pair
comparable that `ktime_diff` refuses.

The warning codes `schedule_changed_kernel` and `schedule_unverified` group
the label as "blocks precision". A labelled run's catalog row carries
`schedule` (the value it was built under), `schedule_label` and
`schedule_digest` (16 hex digits of the sha256 of its changed rows, each
shard and pc with the control word ktime wrote into it, and its forced
pairs, each shard with its producer and consumer, each once and sorted); a
run on your kernel's row carries none of them, and its
database is the one a build without the `schedule` key wrote, so every
cache built before it stays fresh.

## Reading a ktime capture

A `ktime@1` document is megabytes (every warp's clocks); read it through
these instead, all without a GPU:

Every line a serve capture names is a line of your file. A serve capture
runs the split twin, so the serve maps each producer's line-table line
(`points[].producers[].line`, `summary.top_waits[].producer_line`) to
yours, and stamps the document `producer_lines_from: "author"`. A line it
cannot map moves to `split_line` / `producer_split_line`, and an older
capture without the stamp is read back that way, since its lines were never
mapped. Engine words that cite a row's line-table line say
"line-table line N".

A mapped line names its file beside it (`file`, `producer_file`): the
file's name, or for an imported kernel its display path (`src/k.cu`). An
instruction inlined from a CUDA header, such as the SHFL.DOWN of
`__shfl_down_sync`, takes the line of yours that calls it, and
`inlined_from` (`producer_inlined_from`) holds the header's `{file, line}`.
When no line of yours calls it (a kernel whose body is a library header's),
the header's own line stays and its file is the header's. Only the serve
places lines, so a capture the `lineinfo-split ktime` CLI took has neither
field, and nor does a line the serve could not place. An older capture
stored before these fields has neither, and its `producer_line` for such a
row is still the header's line (439 for `__shfl_down_sync`), since
re-mapping it needs the cubin it ran.

A counters capture (`capture_mode: "counters"`, `--capture-mode counters`,
sm_100a, sm_103a and sm_120a) stores the lifetime
record and, per warp, a sum and a count at each bracket (`points.marks`),
SASS block and mbar_wait. Its `counters` section holds SUMS AND COUNTS PER
POINT, never waits or a timeline: each pass of a point adds its
(post − pre) SM clock cycles to the sum and 1 to the count. `counters.points`
gives each point's `count`, `sum_cycles`, `mean_cycles` (sum / count),
`sum_us` and `mean_us` at each warp's SM clock rate, and `own_cycles`, the
static straight-line cycles of ktime's own rows on one pass. It leaves out an
inner counted point's shared-memory wait and every loop repeat, so a span
around a loop of counted points reads high. `counters.per_sm` and
`counters.warps` give the same per SM and per warp. Each warp's sum is a u32,
so it is exact below 2^32 cycles. With no `points.kinds`, a request that
names a bracket or SASS block counts only those, and one that names neither
counts each mbar_wait. A point the request reaches but that is not counted
(a lone mark, another kind, a bracket D2.3 cannot time) is in
`counters.not_counted` with a `code` and the reason. A planned point it
cannot count refuses by name (`detail.counters[].reason`:
`counters_no_dead_register`, `counters_no_scoreboard`, `counters_smem` and a
few more), and `ktime {check: "full"}` lists each as a blocker before any build
(`check: true` names only a wrong arch, because it runs no planner).
It promises no overhead bound. On one B200 kernel (KTIME_PLAN D22) it cost
about 69 cycles per counted firing, pre and post together, so that kernel's
220-cycle steps ran +18 % longer. Longer counted spans pay a smaller share,
and `counters.cost` repeats this in every run's document.

- `lineinfo-split ktime-report <K>.ktime.json` (or a stored run id,
  `rn_…`, with `--data <the serve's data dir>`) prints the lens, the
  per-point table (waiting row, producer, median / p95 / max, share of the
  median warp time), the median warp timeline, the warps alive, the CTAs
  alive and the warps in each kind of wait over equal time buckets (per-SM
  averages: the Timeline's activity graph, `--by point` for one series per
  wait; `--sm K` prints SM K's own curves; `alive_min` / `alive_max` are
  the window readout's min and max: the grid's fewest and most warps alive
  in the bucket, divided by the SM count like `alive`; under `--sm K`,
  SM K's own), the load returns
  over the same buckets,
  and the occupancy accounting. A wait point that never fired and has no
  number leaves the table, and one line counts them (`points_unmeasured`
  in the JSON lists their ids; `ktime_query`'s points table keeps each).
  `--json` gives the same as `kernelscope/ktime_report@1`. The accounting needs every warp of the
  grid, which a lifetime capture (`--capture-mode lifetime`) records; it
  splits the slot time (capacity: the plan's register limit, or
  `--cap-warps`) into achieved occupancy, ramp, tail, turnover and the
  measured exit block (its lead-in, exit stamp to block start stamp, and
  its slice, start to end stamp: only recorded stamp differences), and
  prints CTA fragmentation and the per-SM finish spread. The exit block is
  instrumentation and is labelled wherever it counts: what a warp runs
  after its last recorded stamp (a lifetime capture's end clock is the
  block's first row) is counted as idle, in turnover up to its SM's last
  stamp and in tail after it; `--exit-block` keeps each warp alive
  through its measured block in the population. Code: `ktime_digest.py` (the report), `ktime_activity.py`
  (the Timeline's activity rules in Python, which match `webui/ktlayout.js`).

  Loops. A `--loops last` point (what `ktime --quick` runs) keeps only its
  last firing (a capture stored under the removed `stats` / `totals` modes
  also kept the first full iteration). The
  other iterations' waits are not recorded, so the warps-over-time table
  adds a `loop_nc` column (warps inside those iterations) and prints `n/c`
  (not captured) in the wait columns of a bucket where at least half the
  live warps are there. Planned wait points that the capture left out (register budget,
  quick, `max_shards`) add an `unmeas_nc` column. It counts the warps
  between two recorded stamps whose path may pass such a point, and it
  prints `n/c` under the same rule. A planned wait point that kept only one of its two
  stamps (a branch lands on its row, its row is control flow, and other causes) counts there too: its disposition says `wait_measured: false`
  with `wait_lost`, and when its `wait_stamp` says which stamp it kept, the span next to that
  stamp holds its wait. The JSON row keeps its numbers, with
  `waits_captured: false` and `nc_why`. The summary names the largest
  unmeasured regions by rows. With loops `last`, the headline warns when
  50% or more of warp life is in unrecorded loop iterations
  Under `last`, each loop that holds a
  point also records its start clock and iteration count per warp (the
  `loops[]` records' `start` and `count` columns, and their `summary`,
  D8 THE LOOP CLOCK). The summary ends on the record's `every`, the points
  that run in every iteration, and a record without it (an older
  capture) prints no loop sentence. A direct capture's record can have a third column, `last`, the
  clock its last pass began at, and the summary then ends there; `cost` says how many cycles of
  every pass are the capture's own, at least (D17 THE PASS STORE). A capture stored under the removed `stats` / `totals`
  modes (D8) also gets a "loop points (per iteration)" section: trips, the first iteration's wait and the last
  firing's (median / p95 / max), and under `totals` the mean and max of
  every firing.

  Load returns. `## load returns` is the Timeline's load bandwidth as
  text: per bucket, the bytes the captured warps' LDGs returned, summed
  over the grid (or `--sm K`; not a per-SM average), their GB/s (bytes x
  GHz / cycles, 1e9 B/s, over the part of the bucket the scope lived; `-`
  outside it), and `roll max`, the rolling bandwidth over the last
  `--load-window` cycles (default: the bucket width; the graph's "rolling
  cycles") at its highest in the bucket. A load counts 32 lanes x its
  width (1:1 coalescing: `LDG.E.128` is 512 B a warp, no width 32 bits),
  once per warp outside loops and once per kept firing inside one, at the
  end of the wait that consumes it (not when the memory answered), and
  only when the capture proves it complete there (a capture older than
  the completion proofs counts a wait's lone LDG producer unproven: the
  rule line says how many, `legacy_samples`). `LDGSTS` / `UTMALDG`
  (cp.async, TMA) have no width rule and never count. So it is the shape of
  the captured warps' returns over time, not a DRAM rate: bunched wait
  ends and L1/L2 hits can read above the roof. The reading holds to the
  steady rate, the median bucket with returns: the ramp to the first
  bucket at 80 % of it, the body (its mean over the whole span) and the
  tail after the last. It is withheld, with the reasons, when more waits
  are ambiguous than counted (under reference timing, of its own launch:
  `ambiguous_dropped` are the others'), an ambiguous wait ends in the ramp or the
  tail (one from another launch does not, under reference timing), a load site returned nothing (an LDGSTS / UTMALDG site is named
  as such), a loop kept only some firings (`--loops last`, or a capture
  stored under the removed `stats`, whose loop run once proves all of them only by its recorded trip count
  of 1, in a loop whose `loops[]` record says `reset: false`: a nested
  loop's count is its last entry's), a global-load wait
  has no LDG to size, or fewer than 3 buckets hold returns. The JSON's
  `samples`, `bytes` and the other counts are the whole capture's
  (`totals_scope`; the warp's under `--load-warp`); `scope_samples` /
  `scope_bytes` are the scope's, and under `--sm` `sm_evidence` holds
  the SM's own counts, which its reasons use. `--load-warp N` keeps one warp (an untimed one refuses)
  and `--load-timing reference` drops waits measured in other launches
  (shards). Without a time base or a global-load wait the section says
  why it is empty. The rules are `ktime_activity.load_returns` and
  `rolling_bandwidth`, pinned to `loadReturns` / `rollingBandwidth`.

  Speed. `--bytes N` (the DRAM bytes one launch moves; ktime does not
  count them) gives the achieved GB/s over the capture's grid span (first
  entry to last exit stamp of the instrumented launch, never counting the
  exit store block, which is ktime's own record write, whatever
  `--exit-block` asks of the population; it needs every warp timed). `--roof-gbs G` sets the roof; without it the roof comes from the
  GPU catalog's device facts for the board the capture names
  (`copy_roof_gbps`, else `dram_read_gbps`, else `dram_peak_gbps`), when
  the catalog has them. The report says `bandwidth-bound` at 80 % of the
  roof or more, `partly` from 50 %. It also lists, for the largest waits on
  a global load, the timing law's release of that load at L2 and at DRAM
  (one warp, nothing queued: `sass-isa/timing/law.json` `load_level`; on
  sm_120a about 350 cy and 930-1010 cy). A median wait at or above the
  DRAM release means the loads queued. A wait fed by several loads is
  judged against all their forms: "queued" only past the slowest form's
  DRAM release, and `ref_by_form` lists each form's numbers. A wait whose
  first producer is not a load (an `LDC` beside an `LDG`) still gets a row
  from its load producers.

  Marks, rings, hangs, shards and warnings. A capture that
  named marks or brackets (`__mark__`, `.mark` / `.begin` / `.end`, the
  SASS pane's marks) gets a `## marks` section: each mark's median arrival
  (cycles from the warp's entry) with p5 / p95 / min / max, each bracket's
  and SASS block's cycles, the intervals between consecutive marks, the
  first -> last span over the warps, and each mark that was not timed with
  its reason; the lens lists them too (`key_metrics.marks`). A ring capture
  (`--loops immediate` or `ring`) gets `## loop rings`: per firing (the
  point's k-th firing in the warp, the loop trip when it fires every trip;
  kept positions, newest last, when the capture cannot number them) the
  median and p95 over the warps, and the first firing against the rest
  (`ktime-get --loops` prints the same). An `immediate` ring keeps each warp's last 16
  firings: a ring that wrapped, where every wrapped warp kept every entry's words,
  carries `kept` in its stats and one warning (`ring_kept_last`) that says where in the warps'
  run the kept firings lie, so read those warps' numbers as part of the run only.
  A hang capture gets `## hang`:
  the verdict and, per group, where the warps stopped, how many and how
  many lanes left. Every capture lists its shards (anchor drift against
  its tolerance, the alignment residual, the measured overhead) and the
  engine's coded warnings grouped by code; the lens carries
  `key_metrics.anchor_drift` and `warning_codes`. Dependency edges: a mark named `qkv done >qkv` produces edge `qkv` and
  `attn enter <qkv` needs it (several tags may follow one label); a
  capture with a tagged mark gets `## dependency edges` (JSON key
  `edges`): per edge its iterations (iteration k = each warp's k-th kept
  firing), consumer entry after the last producer, the last producer's
  lateness against the median one and its block; per consumer its slack
  (entered - inputs ready, < 0 = it entered earlier on the reconstructed timeline), what its warp was busy in and
  its firing of largest slack; the critical chain of the median and the worst
  iteration. A consumer whose median slack is 5% or more of the median
  chain puts `key_metrics.dependency_hint` under the headline, unless it
  appears before a producer on another SM (`edges.clock_alignment`). Grammar,
  rules and limits: `help {topic: "ktime"}`. The per-point table gives
  each row's n and the engine's mean beside the median, and a wait's min when
  the document stores every warp the engine measured (a wait figure that
  carries no mean, one stored before these fields, takes the mean from those
  stored warps too, and has none otherwise), and a bracket's or SASS block's
  row its own cycles (`span`, the engine's min and mean among them), never a
  wait. A mean or sd from these fields is to one decimal, or from 10^14
  cycles on the nearest whole number; a figure stored before them keeps the
  precision it was stored with. A mean taken from the stored warps is
  rounded to one decimal at every size.
- `ktime-report <doc|rn_…> --warp-table [SEL]` prints individual warps
  instead (`ktime_warps.py`, `kernelscope/ktime_warps@1`; `--json` gives
  `columns` + `rows`, plus the file's `path` as the report's `--json`): a
  short legend (units, how the SMs align, one line per point column: row,
  pc, kind, SASS text), then TSV, one row per warp: `sel` (the selector
  that chose it), `warp`, `cta`, `sm`, `t0` / `end` (entry and exit stamp
  in cycles from the grid's first entry, the Timeline's axis: a lifetime
  capture aligns each SM's clock by one fitted offset against the
  globaltimer, a detailed one backs the globaltimer out of the exit block,
  to its 32 ns tick), `cy` (exit - entry stamp), one cell per point,
  `p<id>n` / `p<id>w` (a loop point's firings, and its wait over every
  firing when the capture kept them all) and `w_<class>` (the warp's waits
  summed per class). The first row, `p50`, is each column's median. A cell
  is a `gap` by default: the cycles from the previous point column's last
  stamp to this point's, its own wait inside, so a slow warp's extra
  cycles land in the one segment that took them (the gap columns run by
  median last stamp with the exits last, so a row sums to its exit stamp;
  a point measured in another launch, shard N, gaps from the previous
  shard-N column; a warp whose entry or exit did not fire has those cells
  empty). `w_<class>` sums the recorded waits of the warp's own launch, as
  the population does: a loop point whose firings were not all kept
  (`--quick` is `loops=last`) adds only its last, and the legend names
  those points. `--warp-cols at` gives entry to the point's first stamp,
  the median timeline's frame (its `p50` row is the report's timeline).
  `--warp-cols wait` makes each cell the point's own wait, post - pre -
  its clock constant, never below 0 (the wait the Timeline draws; a loop
  point's last firing), blank for a single stamp or a wrapped span.
  SEL joins `slowest:N`, `fastest:N`, `median:N`, `sample:N` (evenly in
  entry time), `latest:N` (the last exits), `sm:K[-L]`, `cta:A[-B]`, `all`
  and warp ids (at most 256 rows; default `slowest:6,median:6,fastest:6`).
  `all@OFFSET`, alone, is one page of `all` (entry-time order) from
  OFFSET: `all@0`, `all@256`, ... list every warp once, and the note
  names the next page and the warp count (past the end: no rows, a note).
  Each page reads the whole capture (a 131k-warp one: ~5 s, ~320 MB), so
  for every warp of a big capture ask `ktime-sql` instead.
  The columns are every fired point up to 10, else the exits and the
  largest median gaps, or under `wait` the largest median waits
  (`--warp-points all|ids`). `--warp-long` adds, after the table, one
  row per kept firing of each loop point column of each listed warp:
  `warp`, `point`, `fire` (kept ordinal, oldest first), `iter` (the
  point's firing number, 0 first, the loop iteration for a point that
  fires every trip, where the capture knows it: a register ring's entry k
  is count - held + k; a shared-memory ring sample's batch `seq` when the
  capture's smem ring points share one tag, since `seq` counts every
  tag's batches, kept or dropped, else its kept ordinal when no batch was
  dropped; a stats point's last firing is its own `fires` word - 1, blank
  without one; its first-iteration mark has none, and a one-trip loop's
  one firing shows once), `mark`
  (`ring`, `first`, `last`), `c0` / `c1` (the firing's stamps from the
  warp's entry) and `wait`; a ring that kept every firing sums to its
  `p<id>w`. At most 2048 firing rows; the legend counts the rest. The
  JSON twin carries them as `long` (`columns` + `rows`). The legend's
  last line names the SQL route for more than 256 rows or any other
  question (`lineinfo-split ktime-sql DOC "SELECT ..."`, `/mcp
  ktime_query {run_id, sql}`). `--by-sm` adds (alone:
  prints only) one row per SM, the latest end first: warps, CTAs, first
  entry, last exit, `busy` (% of the grid span with a warp alive), `live`
  (mean warps alive) and its slowest warp, over the captured warps (a
  partial capture says so; ~45 B an SM). The report's own knobs
  (`--buckets`, `--exit-block`, ...) are refused beside `--warp-table` /
  `--by-sm`. The exit store block is in no column; the legend states the
  report's medians for it. 20 warps x 10 points is ~2 KB of table (~90 B,
  ~50 tokens a row) under a ~1.4 KB legend.
- `lineinfo-split ktime-get <doc|rn_…>` re-prints the lens `ktime` printed
  after the run; `--points` adds the per-point table, `--loops` the loop
  points' per-iteration numbers, `--warps early|late` one warp group of a
  run that chose them, `--json` compact JSON.
- Serve: `POST /api/ktime_report {run_id | name, function?, buckets?, top?,
  by?, exit_block?, cap_warps?, bytes?, roof_gbs?, sm?, load_window?,
  load_warp?, load_timing?, warp_table?, warp_cols?, warp_points?, warp_long?,
  by_sm?, group_by?, format: text|json|both}` (`warp_table: true` or a
  selector string: the warp table as `text` and `report`; `format: text`
  skips the JSON twin, which is about twice the text)
  (the `/mcp` tool
  of the same name), and `summary_only: true` on `/api/ktime` and
  `/api/ktime_get`: the lens (`summary`) and the per-point table (`points`:
  each wait's n, median, p95 and max, and its mean, sd and p99 when its
  figures carry them), no document.
- `group_by` on `/api/ktime_report` splits waits by a warp fact, from the
  run's database (the one `ktime_query` reads). For the `top` points by
  total wait, it groups each kept firing's wait (`stamps.wait` with
  `home = 1`) by `warp_in_cta`, `sm`, `die` (the side bit of the chip's
  measured sm_side map, which a run without one refuses with its
  `sides_why`) or `cluster_rank` (the CTA's rank in its cluster, from its
  linear id, the grid and the cluster dims of `launch.cluster` or
  `cluster_injected`, which a run without them refuses). `mark` instead
  groups each mark firing's step to the same warp's next mark firing by
  that next mark, for the `top` marks by total step, within one launch
  only. Each group gives n, mean, p50, p90 and p99 in cycles and, at the
  run's measured SM clock, in µs; with no clock, `groups_why` says why the
  figures are cycles only. The JSON is `groups` (`by`, `columns`,
  `clock_ghz`, then `points` or `marks`, each with `rows`), and the text
  ends with one section listing them.
- A wait figure of `summary.per_point` (D11) carries `p50` (the median) and
  `p90` beside `p5`, `p95` and `p99`, each the nearest rank that `pctl`
  gives.
- `run_id` of `ktime_get`, `ktime_report`, `ktime_query` and `ktime_diff`
  takes a run id (`rn_…`), `"latest"` beside `name` for its newest run, or
  the run's stored document file (a path or name ending in `ktime.json` that
  is a stored run's `ktime_file`); `ktime_get` and `ktime_report` also take
  a failed run's record id (`rf_…`). The four refuse in one set of words: a
  timed base launch's run id (`time: true`) is named as a run of another
  kind, with the ktime run id to pass, and `run`, `id`, `capture_id` or
  `runid` is refused with a hint naming `run_id`. For `ktime_diff`'s
  `run_b`, `"latest"` needs no `name`: it is the newest other capture of
  side A's artifact and function, which may be newer than side A, so the
  deltas can read old minus new.
- `kernelbox.ktime(..., return_doc=False)` returns the lens, the table and
  the stored document's `path` (the CLI's `--summary-file`).

JSON these verbs write uses compact separators.

### The pred column (a model beside the measurement)

`ktime-report` and `/api/ktime_report` add one modelled number, `pred`,
to each point whose measurement is a straight-line block's own cycles (a
SASS block or a bracket, `span`): what the pipeline model (`sass_pipe`,
PIPELINE_VIEW.md "Several warps") answers for the block's rows run
by `p` warps per SMSP. At `p` > 1 a loop body (its last row the loop
latch) takes the block's span (`mw.span`: the `p` warps through it, the
quantity the model's held-out checks score): in steady state the warps
interleave and a warp's pass takes about that long. Any other block takes
the median warp's one-shot window (`mw.window.median`): a block a warp
passes once is met by warps spread out, and the span, which starts them
together, over-states their contention. A span inside a loop body that
stops before its latch also takes the window (only the latch row marks a
loop body here), which likely under-predicts it. `pred_kind` says
which, and `pred_span` / `pred_window` carry both. At `p` = 1 it is the
one-warp walk's first row's issue to its last row's. Each adds the last
row's own control stall, because the measured span holds that stall (the
emitter's constant gives back only the stamps' own cycles). The first
row's own wait is in none of them, which is why a block whose rows wait
on a producer outside it refuses (below). The report's
`pred.definition` says the same.

Checked against 5 captures on an RTX PRO 6000 class GPU (sm_120a), the error (pred - med) / med is 0 to -8%
with one warp per SMSP, and with several warps 4 of 9 points are within
25% while others miss by -76% to +1095%. The large misses are what the model does not see: other CTAs on the SM
running other code (softmax's LDS / SHFL spans wait behind their
LDG.128 traffic), stores the silicon queues while the model waits on
their drain, and warps that reach a short block spread out rather than
together. The report states this as `pred.column_validation`: read the
column as rough.

`p` is the warps the capture measured alive on the warp's SM over the
block's stamps, median over the warps that timed it, divided by 4 and
rounded (at least 1). It counts every alive warp on the SM, whatever it
is running, so it is an upper bound on the contention the block saw:
the model starts all `p` warps on the block together. The count is one
pass over the warps for all points; past `ktime_pred.ALIVE_BUDGET`
(2,000,000 point x warp reads) the remaining points say `occupancy
budget`.

A loop body is one firing (the capture keeps the last), and so is the
prediction, when its latch (a guarded BRA, the block's last row) lands
on an earlier row of its own flow block, or on an earlier block that
falls straight into the body (each block on the way has the next as its
one successor, as a WARPSYNC's block does): every iteration then passes
the entry stamp. The rows are the artifact's listing of the measured
patch (`serve/listing_src.load`, as `sass_pipe` reads by name; read only
when the capture has a block or bracket point), proved to be the
measured build by the document's `sass_identity`; the walk is the
`sass_pipe` op on those rows alone. Each point row gains `pred`,
`pred_err` (% of the measured median), `pred_kind`, `pred_span` and `pred_window` (p > 1), `pred_p` and `pred_alive`, and
the report's `pred` names the model, its definition and its validation
label (`mw.validation` when the model states one; v1 states none).

Instead of a number, a point says why (`pred_why`): the arch is outside
`pipemodel.MW_ARCHES` (sm_120a only); no listing (a capture without an
artifact, a patch read from the CLI, which has no workdir), or a listing
that is not the measured build (or no `sass_identity`); a branch inside
the block (only the latch above may end it), a span that is a whole loop
(its latch lands on its first row, skipping the entry stamp, so it times
every iteration), or a barrier or convergence row; a row that waits on a
producer outside the block (its wait mask or a DEPBAR names a scoreboard
no earlier row of the block sets: the math after an LDG); another ktime
point (wait, mark, bracket, block) on a row of the span, whose inserted
rows the span holds and the walk lacks; rows the listing cannot place
(or not in address order); unknown occupancy (a capture that does not
hold every warp of the grid with its entry and exit stamps, or a block
timed in another shard than the warps' lives) or the occupancy budget;
the model refusing (its work bound, its own error); or `internal: <type>`
when computing that one point failed (the report still renders). Wait
points say `not modelled (wait)`. Code: `ktime_pred.py`.

## Querying a capture (SQL)

`ktime-report` states medians and `--warp-table` lists chosen warps. Any
other question goes to SQL over every warp, point and kept firing of the
capture (`ktime_db.py`, `kernelscope/ktime_db@1`), with no GPU:

```bash
lineinfo-split ktime-sql K.ktime.json .schema          # tables and views, a line per column
lineinfo-split ktime-sql K.ktime.json "SELECT sm, t_exit, slow_warp, slow_cy FROM sms ORDER BY t_exit DESC LIMIT 5"
lineinfo-split ktime-db K.ktime.json -o k.sqlite       # the database itself (rn_... --data DIR too)
```

- The database is built on first use beside the document (`K.ktime.sqlite`;
  a serve run's at `<data>/ktime/<run_id>.sqlite`), in the user's cache
  when that directory is read-only, and rebuilt when the document changes.
  On RTX PRO 6000 RMSNorm captures, a lifetime capture of 131072 warps
  (48 MB of JSON) built in 4 s to 14 MB, a detailed one of 37448 warps x
  24 points in 5 s to 38 MB, and a query on either answered in 0.2 s.
- Tables: `meta`; `points` (the report's per-point numbers and median
  timeline), `producers`, `point_classes`, `loops`; `warps` (entry, exit and
  cycles on the Timeline's axis, SM, CTA, wave, exit block lead-in and
  slice); `stamps` (one row per kept firing: a ring's every entry, a stats
  loop's first and last, a direct log's every kept firing (mark `log`,
  `iter` blank after a log overflow), each with its wait and, for the home firing, its
  warp-table gap); `warp_waits` (per class); `loop_totals`; `ctas`; `sms`
  (the `--by-sm` rows); `marks`, `mark_intervals`; `mark_edges`,
  `edges`, `critical_chain` (dependency edges); `hang_groups`;
  `warnings` (`warnings_coded`); `shards`. Views: `gaps`, `class_waits`,
  `sm_waits`, `mark_ticks`, `mark_steps` (every firing's step between mark ticks), `edge_iters`,
  `consumer_slack`, `waves`. The numbers are the warp table's and
  the report's.
- A CTA's `wave` is measured: 0 when no earlier CTA of its SM had ended
  (last exit stamp) by its first entry stamp, else one more than the latest
  wave that had. A capture of some warps counts only the CTAs it saw.
- Read-only: one SELECT or WITH per query; writes, ATTACH, PRAGMA, DDL,
  transactions and extension loading are refused, and a `.sqlite` whose
  schema is not exactly this builder's, or an earlier builder's since 8, is
  refused before anything in it runs. An earlier one reads without the
  columns added since (builder 9 gave `producers` its `file`,
  `inlined_file` and `inlined_line`), and a capture's own database is
  rebuilt with them on next use. The query runs in a child process (`ktime_sqlguard.py`) with
  1.5 GB of address space, temp tables in memory and no file writes, and
  is killed 3 s past its time limit. A value holds at most 256 KB, a row
  64 columns, a LIKE / GLOB pattern 200 characters, and `median()` /
  `pctl()` 5M values at once. 50 rows by default, and
  a last `#` line counts the rest and says how to page (`LIMIT n OFFSET m`);
  `--limit` up to 2000, and an answer stops at 200 KB. A query stops after
  10 s (`--timeout`, at most 120). SQLite lacks medians, so `median(x)`,
  `pctl(x, q)` (q 0-100, the report's nearest rank) and `us(cycles)` are
  added; they exist only through these verbs. `.schema warps` prints one
  table.
- Serve and `/mcp`: `ktime_query {run_id | name, function?, patch_id?, sql,
  limit?, timeout_s?}` (at most 30 s) answers the same TSV as `text`;
  `run_id` takes the forms `ktime_get` takes, a failed run's `rf_…` aside.
- A typical answer is 100-600 bytes (30-150 tokens); `.schema` is about
  10 KB once (`.schema TABLE` about 1 KB). The report's and the warp
  table's per-warp numbers are the `stamps` rows with `home = 1`; the others
  are a loop's other kept firings.

Five questions:

1. Which SMs finish last, and where do their slowest warps wait?

   ```sql
   WITH last AS (SELECT sm, t_exit, slow_warp FROM sms ORDER BY t_exit DESC LIMIT 3),
   w AS (SELECT l.sm, l.t_exit, s.warp, s.point, s.wait,
                row_number() OVER (PARTITION BY s.warp ORDER BY s.wait DESC) AS k
         FROM last l JOIN stamps s ON s.warp = l.slow_warp AND s.home = 1)
   SELECT w.sm, w.t_exit, w.warp, w.point, p.row, p.classes, w.wait
   FROM w JOIN points p ON p.id = w.point WHERE k <= 2 ORDER BY w.t_exit DESC, w.wait DESC
   ```
2. Wait cycles at point 2 by CTA wave:

   ```sql
   SELECT w.wave, count(*) AS warps, median(s.wait) AS med, pctl(s.wait, 95) AS p95
   FROM stamps s JOIN warps w USING (warp) WHERE s.point = 2 AND s.home = 1
   GROUP BY w.wave ORDER BY w.wave
   ```
3. Warps whose loop body exceeds 2x the median (the loop's gap columns: from
   the last stamp before the loop to its last point's last firing, every
   iteration inside):

   ```sql
   WITH body AS (SELECT s.warp, sum(s.gap) AS cy FROM stamps s
                 JOIN loops l ON l.point = s.point AND l.loop = 0
                 WHERE s.home = 1 GROUP BY s.warp)
   SELECT warp, cy, round(cy * 1.0 / (SELECT median(cy) FROM body), 2) AS x_med
   FROM body WHERE cy > 2 * (SELECT median(cy) FROM body) ORDER BY cy DESC
   ```
4. In the slowest 1% of warps, which segments took the extra cycles?

   ```sql
   WITH slow AS (SELECT warp FROM warps ORDER BY cy DESC
                 LIMIT (SELECT count(*) / 100 FROM warps))
   SELECT g.point, g.row, median(g.gap) AS all_med,
          median(CASE WHEN g.warp IN (SELECT warp FROM slow) THEN g.gap END) AS slow_med
   FROM gaps g GROUP BY g.point ORDER BY slow_med - all_med DESC LIMIT 3
   ```
5. How long does each CTA wave take (lifetime capture, microseconds)?

   ```sql
   SELECT wave, ctas, sms, us(t_entry) AS start_us, us(t_exit) AS end_us,
          us(med_cy) AS med_us, us(max_cy) AS max_us FROM waves ORDER BY wave
   ```

## Choosing the warps a CUDA trace records

For a C++ template or overload, pass the exact symbol from the SASS listing to
`--kernel`. For example, `--kernel _Z2tkILi64EEvPfi` selects `tk<64>(float*, int)`.
The CLI instruments the source definition and checks that the instrumented cubin
contains the selected symbol. A launch block size does not select an instantiation.
The capture records the symbol and uses the source name for the file, so choose
different `--out` folders to retain traces of two instantiations.

Use `--gpu-type RTX-PRO-6000` to select the board for the trace and size grids
such as `2*num_sms` from that board. This flag overrides the plan's `gpu`.
An explicit `--arch` selects the compiler target and leaves the board unspecified.

The CLI chooses a tracer from the source when you omit `--scope`. Plain CUDA keeps the
parts tracer. If the kernel or a helper contains KernelScope syntax such as `__sass__` or
`__trace__`, the CLI uses the block tracer for the inline values and surrounding CUDA
operations. It saves a single `<kernel>.trace.json` with the block capture settings and
prints which tracer ran. This capture keeps the last firing per thread and counts every
firing. Choose one warp or use `--warp -1` for all threads.

Use `--scope parts` to request the plain splitter explicitly. Use `--scope block` to
compare the kernel with its `else` reference, select blocks or change the firing limit
([inline trace options](INLINE_SASS.md#15-tracing-a-block)). A single capture makes no
claim about agreement with a reference.

`/api/trace` records one warp by default: `warp: 0`, the first warp of
block 0, as a global index (`block * warps_per_block + warp_in_block`), and
`warp: -1` records every warp. A kernel whose blocks behave differently
needs a set of warps instead, and `warps` names one: some blocks crossed
with some warps of each.

- `warps: {"blocks": [0, 17, 40], "in_block": [0, 3]}` records warps 0 and
  3 of blocks 0, 17 and 40, six warps. A block is its linear index
  (`x + y * grid.x + z * grid.x * grid.y`), a warp is its index inside the
  block, and `"lo-hi"` is an inclusive range of either (`"blocks":
  ["40-47"]`). `in_block` defaults to `"all"`.
- The same set as text is `warps: "blocks=0,17,40 in_block=0,3"`, and a
  request takes either form. The page's "trace warps" box on the CUDA trace
  tab takes the text beside an index and `all`, and the trace's scope chip
  then reads "6 warps of 24".
- The reply and the stored trace carry `warps {blocks, in_block, count}`,
  resolved against the launch.

`project_trace` takes `warps` the same way. `warp` and `warps` together
refuse. A set that names a block or a warp the launch does not have refuses with `warps_outside_launch` and the valid
range. A set of one warp traces exactly as `warp` does. A block trace
(`scope: "block"`) records one warp, so it takes a set of one warp and
refuses a larger one.

What a set costs: the probe buffer and `device_iter_cap` are shared by the
traced warps, so more warps means fewer records each, and the first-K table
holds one row a traced warp (`cap_table_too_big` names how many fit). The
set's table is one more worker buffer, 4 bytes a block of the grid, so a
kernel that already fills the worker's buffer cap refuses with
`warps_no_buffer_left`, and on a grid past 1,048,576 blocks a set of two or
more warps refuses with `warps_grid_too_big` (one warp still traces).
Warps outside the set skip the probe after at most four loads, with no
atomic. Two traces compare as one capture domain only when their sets are
equal. A plan's `trace` table takes the set as `trace = { warps = ... }`, in
either form, in place of `warp`; a request's `warp` or `warps` outranks it.
The CLI's `trace` verb takes `--warps 'blocks=0,17,40 in_block=0,3'`, which
outranks the plan's as `--warp` does.

**A set by SM.** A persistent kernel's behaviour follows the SM a block
landed on, and the driver chooses that at launch, so a set can name SMs in
place of blocks, and the run resolves it.

- `warps: {"smids": [0, 1], "in_block": [0], "one_block_per_sm": true}`
  records warp 0 of the block on SM 0 and of the block on SM 1.
  `one_block_per_sm` states an assumption, that each SM runs one block, so
  the count of warps is known before the run: SMs times warps in a block.
  The trace checks it. A launch that put a second block on a chosen SM
  refuses with `one_block_per_sm_broken`, naming the SM and both blocks,
  and returns no records, since they would be one block's of several.
- `warps: {"smids": [0, 1], "in_block": [0], "blocks_per_sm": 3}` keeps up
  to three blocks on each SM, the first to reach a probe. A block that
  found no place is named in `blocks_dropped`, and its warps record nothing.
  `blocks_per_sm` defaults to 1.
- As text: `"smids=0,1 in_block=0 one_block_per_sm=true"`. `"0-147"` is a
  range of SMs. An SM id is the device's own (`%smid`), which stays
  physical inside an `exec_side` green context, so an `sm_side` map's ids
  are the ones to give.
- The reply and the stored trace carry, in `warps`, `sms: [{smid, blocks,
  more}]`: the blocks that took each SM's places, in the order they
  arrived, and a block that found none. `sms_without_a_block` lists chosen
  SMs that ran no block, which a grid smaller than the SM count leaves.

How it works: the probe reads `%smid`, and a traced block claims one of its
SM's places by a compare-and-swap of its id into the set's table, the first
time one of its traced warps reaches a probe (`__lis_row_sm` in
`runtime/lis_probe.cuh`). A place is written once, so every lane and warp
of a block agrees, and the rows of two blocks never mix. A block whose
traced warps reach no probe is not seen. The SM id is read at each probe,
and PTX lets `%smid` change after a preemption, so on a GPU that
time-slices contexts a block could move and stop recording; the trace does
not detect that. The first block that finds no place stores its id, and no
later firing stores again. The run writes the table and the
host reads it back; a launch that did not finish reads none, and the trace
says `sms: null` with `sms_note`. A block trace (`scope: "block"`) names
its block before the run, so it refuses a set by SM. The SASS trace takes
a set by SM with one block an SM ([SASS_TRACE.md](SASS_TRACE.md) §9 "A set by SM"). Two traces by SM
compare as one capture domain only when the same blocks ran on the SMs.

The code is `warp_select.py` (the words and the table), `mcp_trace.py`
(`_warp_selection`, `_select_step`) and the gate `__lis_row` in
`runtime/lis_probe.cuh`.

## Reading a CUDA trace

`/api/trace` stores each capture as `<data>/<file>.trace.json`
(`lineinfo-split/trace@1`, often tens of MB) and one row of
`tindex.json`. Its reply names the capture (`id`), what it kept and what
the probe counted (`records`, `total`), the first NaN/Inf (`nan_inf`),
calls that have no record (`calls_not_recorded`, below)
and, for a kernel that did not finish, the waveform's badge as data:
`hang {verdict: deadlock|livelock, stuck: [the three biggest frontier
groups: warp, line, text, threads], groups}`. The stored traces are read
back by four hermetic ops (`serve/trace_ops.py`):

- `trace_list {name?, function?, kind: trace|diff|all}`: one TSV line a
  trace (id, created_at, artifact, kernel, records, subexprs, flags) or a
  diff, newest first, paged by `limit`/`offset`. A tutorial recording's
  flags say `recorded`; `format: "json"` rows carry its `seeded` block and a
  block trace's `side` (sass or ref), so a step can name one by id.
- `trace_get {id | name, function?}`: `summary` (the capture, its
  warps, `partial`, `hang`, `nan_inf`, `calls_not_recorded`), then one page of the waveform:
  one line an instance (a sub-expression's firing at one iteration, the
  waveform tab's row, `trace_view.instances`, the port of
  `webui/waveform.js`), with its lanes' values; a row whose lanes agree
  prints `= v (n lanes)`, `.` is a lane inactive there, `!` marks a
  NaN/Inf. `warp`, `lanes` (`"0-7,16"`), `lines`, `parts` (sub-expression
  ids), `iter` filter; `offset`/`limit` (64) page the instances; `format:
  "json"` gives objects, `"threads"` each lane's records in order. A block
  trace stores both paths under the kernel's name at one time; by name,
  `side: "sass"` (this path) or `"ref"` (the twin's) picks one (without it
  the tie goes to the row stored last, the ref side).
- `trace_diff {a, b}`: `trace.diff_traces` of two stored traces, written
  as a `tdiff@1` file in the catalog (`trace_list {kind: "diff"}`), and
  answered by its text projection (the first divergence, its dataflow
  context, the first `threads` per-thread lines, the diverging ones first).
- `trace_explain {id, against?}`: `explain`'s bundle ([EXPLAIN.md](EXPLAIN.md))
  over the stored traces, without a new capture or a compile (so without
  its SASS layers): the verdict, where each warp stopped, the NaN/Inf
  section and the dependency chain. `sources: false` (the `/mcp` default)
  leaves out the source listings.

A trace is answered only while its file hashes to the catalog's
`trace_sha256`; else `code: trace_stale`.

A probe is a use of the value it records, and nvcc fuses a floating-point
product into the add that consumes it (one FFMA, one rounding) only while
the product has no other use. So the trace never records a floating-point
product itself. Where it records one, it records a copy correctly rounded
on its own, a value neither build holds, while the traced kernel keeps the
fused arithmetic. A recorded sum therefore need not equal the float sum of
its recorded parts. The copy reads the product's operands again, so it is
taken only when neither operand may hold a product itself and both are
float, double or integer values: literals, built-in variables, loads
through a kernel's pointer parameter, sums. Most float products have no
record (in case study 01-01's step_soa only `(GZ - k * vz) * DT` has one).
An integer product is exact, and is recorded as it is.

Some values have no record at all. Each keeps its sub-expression id, but no
thread records it, because a probe of it could change how the kernel
computes:

- A floating-point product with an operand that may hold a product (a
  variable, as in step_soa's `vx * DT`; `w[0] * 1.0f`, which nvcc folds to
  the product w[0] holds), a product of long double or `_Float16`, and any
  other value that may still be an unfused product: a negation of a
  product, a cast of one to its own type or between float and double
  (LLVM computes `(float)(x * 0.5)` of a float `x` as the float product
  `x * 0.5f`), a double sum or difference of a possible product (LLVM
  computes `(float)(x * y + 1.0)` of floats as a float sum), any division
  (nvcc turns one by a power of two into a multiply, inlining can make
  a divisor held in a register such a constant, as in
  `const double h = 0.5`, and fast math, which a kernel builds with
  unless it asks otherwise, turns every float `x / y`
  into `x * rcp(y)`), a sum of a possible product and a zero the compiler
  drops (`a * b - 0.0f`, a const or constexpr zero, a template parameter,
  a zero enumerator, a macro's literal), a call of the project's own
  device functions (nvcc inlines them) or of `operator*`, `operator[]`,
  `__hmul`, `__hmul2` and `__fdividef`, a call of a math function whose
  fast form ends in a multiply (`logf`, `log10f`, `tanf`, their `log`,
  `log10` and `tan` spellings, double ones included, and `__logf`,
  `__log10f`, `__tanf`), and a ternary with such an arm beside a literal
  one. Any other math function's result is recorded, although one whose
  libdevice body ends in a multiply could still fuse into an add in the
  plain build, so the two builds may round such a sum apart. The same
  holds for a sum with a zero that only constant propagation shows (a
  local that is not const, a device function's parameter): it is
  recorded, because counting every such sum would leave every
  accumulation unrecorded.
- A read of something that may live in registers, because after inlining
  it may be the register that holds a product: a local variable or
  parameter, a reference, an element or member of a local, and a read
  through a pointer that may point at a local (a local pointer, a device
  function's pointer parameter, and a kernel's pointer parameter that the
  kernel assigns anywhere, `p = w;`). A load through a kernel's pointer
  parameter that the kernel never assigns, or of a `__shared__`,
  `__constant__`, `__device__`, static or global variable, is recorded.
- A value computed from the address of something that may live in
  registers: `&w[1]` of a local array, `reinterpret_cast<uintptr_t>(&w[0])`,
  a device function's pointer parameter. Recording it would make that local
  live in memory in the traced build only.
- A struct, class or vector value with a floating-point or pointer field
  anywhere in it (`float4 r = regs[k]`, `make_float2(a * b, c)`), since its
  copy may carry a product or such an address.
- In a loop's condition, a read that is added to something, also through
  a multiply, a division or an assignment (`r * 1.0f + c`, which nvcc
  folds to `r + c`). A for
  increment whose value may be a product. A store whose value may be a
  product into anything that may live in registers (a local, an element or
  member of one, what a device function's pointer parameter reaches), so
  neither `x *= y`, `x /= y`, `x = a * b` nor `x -= z` of a zero z on a
  local is recorded as a store. A
  store to memory is recorded.

The trace names calls it left without a record and says why. `trace_get`'s
`summary` and the capture's reply carry `calls_not_recorded {count, first,
why}`. The CLI's print has `## calls not recorded (N)` with one line a call for
the first twenty (``line 5: `sq(a)` is not recorded: the trace cannot rule out
that it returns a product that nvcc fuses into a later add``), `explain` names
the first twenty in its caveats, and the waveform tab lists them all in a fold
beside its legend. Any other value with no record, a call in a loop's condition
or in a statement kept whole included, is not named.

The rule looks at the function a call names and never at its body, so a float
from a helper whose body makes no product has no record either. Nor does it read
`--fmad`: under `--fmad=false` nvcc fuses no floating-point product into an add,
and the calls left out are the same.

Some statements are traced as written rather than split, because the split
would change what the traced kernel does. The trace's `subexprs` have no
row for their sub-expressions, which the verified split still names, so
those have no record. Only the statement's own store, if it has one, is
recorded, under the store rule above:

- A statement that creates a class temporary that is not plain old data
  (`out[0] = D(&y).v * y + y`): a split ends the temporary's life at the end
  of its temp's statement, so its destructor would run before the rest of
  the statement reads what it writes.
- A statement in which any expression has a type that depends on a template
  parameter, which is most of a template's code: a temp `auto t = a * b;`
  copies what an `operator*` that returns a reference binds, so the traced
  kernel may not compile, and a dependent `x / 2.0f` may become a product
  once it is instantiated.

These rules aim to make the traced kernel compute every stored value with
the plain build's floating-point operations. The tests check that for a
case-study kernel and for one small kernel of each shape the rules name, by
comparing the operations that compute each store in the two builds, and the
condition of each early EXIT. A load or store there is named by its address,
its width and every earlier store that may write a byte of it. Other kernels
are not checked. That comparison refuses a kernel it cannot read exactly rather than
certify it: one that branches before its EXIT, calls anything but the probe,
uses shared memory, atomics, reductions or bulk copies anywhere, computes an
address with an operation outside its short list (a funnel shift, a logic
op, IMAD.HI, a carry, a 64-bit add or move), computes one whose canonical
form would pass 256 terms or 16 factors in a term, reads a 64-bit address's
high word as a 32-bit value, leaves early on a predicate that no integer
or floating-point comparison wrote, restores a predicate from a register
(R2P), or holds a value whose tree passes 2**18 items once the values it
reads more than once are expanded, and the other cases its module
docstring lists. A predicated write is compared as the select it is: its
guard, what it writes and what its register held before.

A block trace captured with `iters: 1` keeps each point's last firing; `iters: N` keeps its first N firings. `trace_diff`, reference explanations and `trace-diff` refuse captures whose recorded iteration models differ. The page also checks an already stored diff when it reads it, so an older wrong pairing cannot paint an overlay. It retains the original captures and stored diff, shows why the overlay is unavailable, and leaves the trace's own values visible. Capture both sides with the same `iters` before comparing them again.

### A CUDA trace of a verbatim build

A build with verify `"off"` is verbatim ([VERIFY_MODES.md](VERIFY_MODES.md)): it keeps every
statement whole, one part each, so it has no split for a trace to replay. Its CUDA trace
instruments the plain split instead (`serve/run/trace.py:trace_split_replay`). The trace, its reply
entry and its `tindex` row say `verbatim: true`. A trace of a line-split build says
`verbatim: false` in the
trace file, so a trace that says neither is known to be from before traces said their mode. The
trace, `trace_get`, `crossval` and every trace join (`match.verbatim_build`) read a build's mode
through `versions.is_verbatim`, so a verbatim build made before artifacts said `verbatim`
counts as one too.

When the plain split of the source does not compile (a statement whose split nvcc rejects), the
trace runs once more with every statement whole, as the build keeps them
(`serve/run/trace.py:verbatim_whole_retry`, for `/api/trace` and `/api/project_trace` alike).
Its `split_replay.note` says so and names nvcc's first error: the values inside a statement are
not recorded, and a declaration or a call records none. A line-split build needs no such retry,
because its `split_reverted` record already keeps whole each statement whose split did not
compile.

- Each value joins the statement whose source range holds it, the innermost when ranges nest
  (`match.statement_join`, and its twin `traceJoinStatements` in `webui/waveform.js`). A trace's
  sub-expressions carry `end_line` and `end_col` for this. The CUDA trace tab shows
  each recorded value as a row linked to its statement.
- A trace of one mode never joins a build of the other. One rule decides it, `match.mode_switch`
  and its twin `traceModeSwitch` in `webui/waveform.js`, and every join asks it first:
  `match.join_trace_parts`, `pipeline_rows._trace_part_map` (the latency path, at build time and
  in the pane's replay), explain's SASS layers and the page. A trace that says no mode joins a
  line-split build as before, and a verbatim build only when its sub-expressions are that build's
  statements exactly, because a verbatim build's trace taken before this change kept every
  statement whole. On the page a verbatim trace takes only the statement join, and a line-split
  trace takes the loose joins only on a line-split build, so a row with no version, which no build
  gate holds, still cannot mix them, and neither can a block trace that records only probes. The
  refused trace's note names the mode switch.
- `trace_diff` says each side's `a_verbatim` and `b_verbatim`, and `trace_explain` says
  `verbatim` (and `against_verbatim` with `against`). When the two traces ran on builds of
  different modes, both add `mixed_modes {a, b, note}`, as the server compare does, and lead
  their text with the note. A stored diff's row names a side that is verbatim. The CUDA trace tab
  shows such a stored diff with a chip that names B's mode and holds the same note
  (`webui/app_traces.js:tdiffMixedModes`).
- A trace that names no source file (a block trace's) joins the statements of the artifact's main
  file, `files[0].path`, never a header's, on the page and in the latency path alike.
- `trace_get` says `build_mode` (`verbatim` or `split`). For a trace of another build than the
  kernel's current one it adds `other_build {version_id, build_mode, current_version_id,
  current_build_mode, note}`. It reads each build's mode by the one rule of
  `serve/look_measure.py:built_verbatim`: the build record where it says, and the artifact only for
  a record from before records said `verbatim`, whose verbatim build said it nowhere else.
- `trace_explain` aligns a trace with the clean split its sub-expressions match field by field:
  the plain split, the one with builtin reads (`threadIdx.x`) split out as a serve's build and its
  trace split them, or, for an older verbatim build's trace, the one that keeps every statement
  whole. So the dependency chain stays where it used to be dropped.
  It builds its SASS layers in the trace's mode, so a verbatim build's trace grounds on a
  verbatim build's statements.
- `crossval` compiles and checks its own line-split rewrite of the source. On a verbatim build
  that rewrite is nothing the build made, and on a quick build no proof ties it to the cubin the
  build serves, so the verdict says so in `verbatim_note`.
- A block trace (`scope: "block"`) splits its own twins and reads no part of the artifact. On a
  verbatim build its operation probes join statements as a parts trace's values do.

## Reading provenance

`lineinfo-split provenance ARTIFACT.json` and `POST /api/sass_provenance
{name}` (the MCP tool of the same name) say where each SASS instruction
comes from: its inline source stack, outermost first, and for each frame
its rank `k/N` among the rows that share that sub-expression. Both read the
artifact only, so they need no GPU and no build. `key` lists one group's
instructions, `by: "line"` groups by source line, and `plain` reads the
plain -lineinfo listing. Like the SASS pane, they leave out the dead branch
trap and NOP pad that end every function (`tail_hidden` counts them);
`tail` keeps them. `rows: false` (`--groups-only`) answers the groups
alone, each with the idx spans of its rows: the cheap first read on a big
kernel; `rows: [lo, hi]` (`--rows LO:HI`) keeps the rows with `lo <= idx < hi`.
`opcodes: true` (`--opcodes`) counts the kept rows instead: each group gets
`opcodes`, the rows attributed to it by mnemonic (sass_range's counter), so
`{by: "line", opcodes: true}` says which source line each SASS family comes
from in a few KB.
The document, the text form and the refusal codes are in
[SASS_PROVENANCE.md](SASS_PROVENANCE.md) "For agents".

## Reading the SASS pane's lenses by name

The SASS pane computes its SM Latency Model, bank column, range readout,
dependency highlight and scoreboard focus from the listing it shows. An
agent names that listing instead of posting it: `{name, function}` reads
the node the pane shows (the top of the applied patch stack, else the
original compile), `patch_id` another retained node (0 = the original).
Every row is named by its `idx`, 0-based; the UI's `#` is idx + 1. Nothing
runs; each is a model or a count over the listing, and says so.

| Pane | Call | Answer |
|---|---|---|
| SM Latency Model, timeline and bank column | `sass_pipe {name, function}` | text, one line a row: `[idx] t unit/pipe why(setter) stall bank flags sass`. `t` is the one-warp walk's issue cycle; `why` names what set it and the row behind it (`sb2(23)`: the wait on scoreboard 2 that row 23 set); `bank` the conflict cycles, `h` a reuse hit, `?` unknown. `rows: [lo, hi]` cuts it; `format: "rows"` gives objects; `"tsv"` gives [scriptable tables](LATENCY_MODEL.md) and `"json"` the pane's columns ([PIPELINE_VIEW.md](PIPELINE_VIEW.md)) |
| register-file bank model alone (not shared memory: that is `profile`'s `smem_bank_conflicts`) | `sass_banks {name, function, format: "text"}` | reads per bank, hits, conflict and stall cycles per row, on every SM arch, sm_120a included |
| footer range readout | `sass_range {name, function, rows: [lo, hi]}` (`hi` exclusive: the footer's `#11 → #27` is `[10, 27]`; `bank_stall_hides` as the pane's box; `opcodes: true` adds the rows by mnemonic; `rows` left out is every listed row, the hidden trap/NOP tail excluded) | instructions, the stall field summed (a floor, not a time), scoreboard waits by the class of the rows that armed them, DEPBARs, the bank cycles the walk charges the rows; `opcodes {mnemonic: rows}` (most first: a 1,700-row listing's opcode counts in about 2 KB; the `sass_textedit` dump's `opcodes` is the same count over its whole text, the hidden tail included) |
| dependency highlight, scoreboard focus | `sass_deps {name, function, idx}` | the rows each register read comes from, the rows that read each write, the setters each scoreboard wait retires on some path (and the rows it covers through an in-order queue), the waits that retire each barrier the row sets; `reg` keeps one register |
| live and B in flight columns | `sass_textedit {name, function, dump_only: true, columns: ["live", "bif"]}` | beside the editable text, a TSV keyed by the text's `[0xPC]`: NVIDIA's `-plr` occupied-register count and the pane's global-load bytes in flight per warp (`512` exact, `512?` an estimate (it assumes the warp took the branches above the same way and every lane loaded, that a join holds the fullest of each scoreboard's ways in, that a nonzero `DEPBAR` leaves the newest loads (loads on one scoreboard complete in issue order), that a callee's own loads and waits are not counted at its return site, and that a subroutine's entry holds what was in flight at its calls), `0` none, `0?` none by the estimate, a bare `?` when this row or one above has no control bits, and `-` on the hidden dead tail, the trap branch and NOP pad the pane does not show; SASS_TRANSFER.md) |

The pane's range, focus, B-in-flight and bank-cell answers come from the same
Python as these ops (POST /api/sass_pane and the sass_pipe reply's `bcy`), so the
page and an agent never disagree ([WEBUI_MAP.md](WEBUI_MAP.md), "The serve's SASS
analyses").

## A headless session in three calls

1. `POST /api/recompile {name, source, arch}`: the artifact.
2. `POST /api/plan {name, function, source: <toml with grid/block/[args] by
   parameter name>}`: the launch, kept with the artifact. A body with
   `source` writes, one without reads, and `function` is required even for
   a one-kernel artifact.
3. Any verb with just `{name, function}`. The resolver layers request keys
   over the plan over the stored launch spec over the defaults
   ([LAUNCH_PLAN.md](LAUNCH_PLAN.md)), so a capture request needs no
   geometry of its own.

Another client can build the same name between your build and your run. Run and profile
replies, and ktime and sass_trace documents, name `measured_version_id`, the saved state whose
cubin they measured. Pass it back as `expect_version` on the next `sassrun`, `ktime`, `profile`
or `sass_trace`, and the serve refuses `subject_moved` (naming `held_version` and
`held_cubin_sha256`) instead of measuring someone else's code. The serve compares the exact bytes
it would dispatch, or for the instrumenting verbs the subject's own cubin before instrumentation,
with that state's frozen `cubin_sha256` (`serve/expect_version.py`). A state with no frozen cubin
refuses `version_has_no_cubin`. The key is opt-in, so a request without it runs what the serve
holds.

The compare is byte for byte, and a `-lineinfo` cubin records its source line numbers and the
directory it was compiled in. So the same code can refuse too, and two causes say so.
`cause: "line_tables_only"` means only the line tables differ: the source lines moved, or the build
ran in another directory. A kernel that also keeps its file path elsewhere, as `assert()` does,
differs in more than its line tables, so it gets the plain refusal. `cause: "frozen_cubin_absent"`
means the state's frozen cubin is not on this serve, so the serve cannot compare the code. That is
the case for a state whose files retention thinned. Then build the code on this serve and expect the state that
build makes, which a run's reply names as `measured_version_id`. A request for an inline-SASS build
runs its active apply rather than the build's marker cubin, and builds that differ only in their
`__sass__` blocks share one marker cubin. So expecting the build refuses `inline_sass_apply`, naming
the apply's own state, which you can expect instead. An apply made from another build's marker
refuses `subject_moved`.

`project_run` and `project_trace` take no `expect_version`, because each builds a stale target
itself first. Each checks that what it runs is still the build it made. The run checks the base
cubin it dispatches, or under a `patch_id` the base that patch's history belongs to, and that the
project index still names its revision. Two builds that differ only in `__sass__` blocks share a
marker cubin, so an inline-SASS apply must also have been made from this build's inline-SASS store,
which the index stamps and the apply's record names. The trace makes the cubin and index checks
under the build lock, then compiles its own copy of the build's tree. When another client built the
target in between, the request refuses `subject_moved` with `cause: "built_in_between"`,
naming `built_cubin_sha256` and `held_cubin_sha256` (null when the cubin is gone or the store
differs), rather than measure that build under its own `revision`. Running again rebuilds the
target, because a cubin or store that differs from the index's stamp makes it stale.

A build rewrites the target's source tree before it compiles, so a build that fails leaves a tree
its cubin was not built from. A build that commits therefore records each file of its tree with its
cubin's sha256 (`serve/tree_record.py`, beside the tree as `tree_record.json`). `project_trace`
rebuilds a target whose tree is not that record, and refuses `subject_moved` with
`cause: "tree_not_built"` when its copy still is not, as when a build fails after the trace was
admitted. `/api/trace` builds nothing, so it refuses the same way and asks for a
build. A record of another cubin refuses too, because nothing then says which tree the held
cubin was built from, as after a build cut off between its commit and its record. A build from
before the record existed has none, and is not checked until it builds again.

### Drive CUDA Explorer from Python (`lineinfo_split.client`)

A test suite that runs many cases goes through the same calls, with the run and sweep keys
doing the judging: `lineinfo_split.client.KernelScope` posts one op per method to
`/api/<op>` and returns the serve's reply as it is (standard library only, so a suite's own venv
needs nothing else).

```python
from lineinfo_split.client import KernelScope, KernelScopeError
ks = KernelScope("http://127.0.0.1:8321")         # a serve of your own, on loopback
# a studio behind its front door: see below
# ks = KernelScope.through_door(door_url, token_file=PATH_TO_AGENT_TOKEN)
ks.build("topk", source=open("topk.cu").read(), gpu_type="B200")
ks.plan("topk", "topk_rows", source=open("topk.toml").read())   # shapes = cases, h5 per case
s = ks.sweep("topk", "topk_rows", repeat=2, gpu_type="B200")  # every case, twice, one call
assert s["aggregate"]["state"] == "pass", s["aggregate"]  # the aggregate counts every row
r = ks.run("topk", "topk_rows", shape="case7", repeat=2, gpu_type="B200")
assert r["outcome"]["state"] == "pass", r["outcome"]
```

* `run` follows a run that outlives its `wait_s` (`{pending: true, id}`) through `run_result`
  until it is done (at most `timeout_s`, an hour by default), polling no faster than once a second
  or the serve's `retry_after_s`, and riding out a serve that is unreachable or answers
  502/503/504 for up to three minutes, as across a release's restart. A run that failed on the GPU is a reply, not an exception: its
  `outcome` is the verdict.
* A reply with an HTTP error status raises `KernelScopeError`, whose `status`, `code` and `reply`
  are the serve's: a refusal, a cancelled run (409) or a serve failure (500). So does a serve
  that does not answer, or an answer that is not its JSON (a gateway's sign-in page).
* `sweep` waits for the whole sweep, up to half an hour (`timeout_s` changes it; the sweep's own
  `timeout` is per launch). Its `aggregate` counts every row; the reply holds the first `limit`
  rows (16 by default, at most 64), and the rest page with `call("sweep_get", ...)`.
* `repeat` (the determinism check) and `set_row` (rows judged as sets) are the run and plan keys
  of [LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.8 and §1.0.
* `call(op, **body)` reaches any other op (`ktime`, `profile`, `sass_range`, ...); `GET /api/ops`
  lists them with their keys. The HTTP API answers each op's whole reply. A name it does not have
  (an MCP tool's own, such as `propose_version` or `get_page`) and a call that names `detail`,
  `max_bytes` or `timings` (the stage timings whole) go through `tool(name, **args)` instead, which
  calls the MCP tool as an MCP client does (`POST /mcp`, tools/call): every tool the MCP catalog
  lists, with `detail` ("brief", "standard", "full") and `max_bytes` (default 0 here: the largest
  reply the serve sends whole, 4 MiB, at which `detail` defaults to "full"). So `build(...,
  detail="brief")` is `propose_version` at that level, and `run(..., detail=...)` is the `run` tool,
  collected at the same level. Such a reply is the one an MCP client reads, not the HTTP one: the
  binding fills keys left out with its own defaults (a run's `capture` "outputs", text formats,
  `wait_s` 45 on the GPU verbs), and even "full" cuts timings to their total unless the call names
  `timings: true`. A GPU verb's call through MCP (`sassrun`, `profile`, `ktime`, `bench_pair`,
  `climb`) with no `wait_s` still waits for the whole job, as over HTTP, and every poll of a pending
  call goes through the MCP `run_result` at the same level. At "full" (the default here) a slow
  job's reply so has the shape of a fast one's; at "brief" or "standard" a collected reply is cut as
  `run_result` cuts it, as for an MCP client. A tools/call result's `_meta` names the HTTP status
  `/api/<op>` gives the reply (`kernelscope/status`), so `tool` raises a refusal, a cancelled run or
  a serve failure with that status, as `call` does, and a run that failed on the GPU is a reply
  either way. A JSON-RPC error (arguments of the wrong shape) and a reply the serve flags as an
  error though it says ok (cut past the cap, its page not kept) raise too. A name neither the HTTP
  API nor MCP has raises status 404: code `unknown_endpoint` with MCP's words appended, or
  `unknown_tool` when only MCP was asked (a call naming one of those keys). A serve older than the
  `_meta` status sends refusals as replies with `ok: false`.
* **A studio behind its front door.** A studio installed behind a front door runs its serve behind a front door, and the serve answers only what the door signed: its own port
  answers 401 "this server answers only requests signed by its front door". Go through the door
  with the agent's token: `KernelScope.through_door(door_url, token_file=...)`. `door_url` is the
  door's own URL, which is the KernelScope MCP server's URL without its `/mcp`; the driver adds the
  door's `/lineinfo` prefix, under which the door serves `/api/<op>`. The token is the agent
  token the door issued, sent as `Authorization: Bearer`: pass `token=` or `token_file=`, or rely
  on the default token file and environment variable that `through_door`'s docstring in
  `client.py` names. A 401 from the serve's own port says to use the door.
* On a serve with no `KSCOPE_ACTOR_KEY`, a call with no token from a program of the serve's own Unix
  account at `127.0.0.1`, `::1` or `::ffff:127.0.0.1` runs as `human:local`, or as the name
  `KSCOPE_LOCAL_ACTOR` gives (from another 127.x address it is `unknown`). A plain HTTP call as
  `human:local` takes the interactive line unless `KSCOPE_LOCAL_ACTOR_PRIORITY=background`, and every
  `/mcp` call, `KernelScope.tool()`'s included, takes the background line. On Linux such a
  serve answers another account's call 401 `not_this_account`; start the serve as the client's
  account, or send a listed token (the ways in are under "Connect an MCP client" below). A suite that
  should queue behind people sends a token, as an agent does (see the line priorities under
  "Remote GPU execution" below).
* **The owner's agent token for the box's own serve.** A serve that keeps personal workspaces
  refuses every call it cannot name, a bare loopback one
  included, so its owner's agents get a token it lists, kept in `~/.config/kscope-agents/agent.token`.
  `KernelScope(url)` given neither `token=` nor `token_file=` sends that file's token only when the
  URL is the box's own serve, `http://127.0.0.1:8321` or `http://localhost:8321` (any path), and
  the file is there. Any other serve (a worktree's, a `--port 0` smoke, a tunnel) lists no such
  token and would take the call for `unknown` rather than for its local person, so it is sent none.
  The file must be a regular file of yours that nobody else may read, with the token (16 to 512 of
  `A-Za-z0-9._~+/=-`) on its first line; any other file there raises `KernelScopeError` naming the
  path and the fix (`chmod 600`), never what it holds. `token=""` sends no token at all. A request
  that carries a token never goes through a proxy to this computer and follows no redirect, which
  would carry the token elsewhere; a request with no token goes as urllib sends it, as before. A
  token given with a line break (`token=`, `token_file=` or the environment variable) raises
  `KernelScopeError` naming where it came from, never the token. `through_door` keeps its own
  token rules.

Code: `src/lineinfo_split/client.py`.

### Registers, local memory and the instruction census

Every build reply (`recompile`, `propose_version`) lists its kernels, one
row each (`serve/recompile_persist.py` `_kernel_rows`, `localmem.py`):

```
{function, symbol, registers, reg_cap, shared_bytes, local_bytes, stack_bytes,
 local_mem: "none" | {ldl, stl, ldl_bytes, stl_bytes, kind, dyn, arrays: {bytes, n},
                      note, top: [{file, line, ldl, stl, dyn, text}], lines},
 live_peak, live_regs, live_top: [{file, line, live, text}], insns, opcodes}
```

- `registers`, `shared_bytes`, `local_bytes`, `stack_bytes`: cuobjdump's
  numbers for the persisted cubin. Spill slots live in the per-thread
  stack frame, so a spilling kernel's `stack_bytes` grows (ptxas -v's
  "bytes stack frame"); `local_bytes` stays 0.
- `reg_cap`: the register cap ptxas compiled under (the cubin's
  EIATTR_MAXREG_COUNT: `-maxrregcount`, `__launch_bounds__`, `__maxnreg__`),
  shown only below 255. `registers` equal to `reg_cap` means the kernel is
  at the cap.
- `local_mem` counts the LDL and STL rows of the kernel's SASS and their
  bytes (.U8/.S8 1, .U16/.S16 2, .64 8, .128 16, else 4). These are static
  row counts, not executed traffic. `kind: "spills"` means the kernel's PTX
  has no `.local` state and no call, so every row is a ptxas register
  spill. `spills_or_arrays` means the source may have local arrays (or a
  call's frame) too, or no PTX was kept. `top` lists the source lines with the
  most LDL+STL rows (at most 5; `text` cut to 48 characters and `file` to
  its last 40, each marked "..."; no `text` when two files share the
  basename a row names), and `lines`
  is the number of lines with any when that is more than 5. `"none"`
  means no LDL/STL rows at all.
- Frame, spills and arrays are three things. `stack_bytes` (ptxas -v's
  "bytes stack frame") is the per-thread frame: the source's local arrays
  plus ptxas's spill slots. ptxas -v's "spill stores" counts only the
  slots. `arrays: {bytes, n}` is what the kernel's PTX declares as local
  arrays (its `__local_depot` size, before ptxas; `n` the distinct array
  bases it takes from it); it is shown when the kernel has LDL/STL rows.
  The depot is declared before ptxas and the frame is after it, so sizes
  alone cannot separate arrays from spill slots: `kind: "arrays"` only
  when every LDL/STL is dynamically indexed or the frame is no bigger
  than the depot rounded up to 16 B, else the neutral `"local_memory"`. `dyn`
  counts LDL/STL rows whose address is computed (a base register other
  than the stack pointer R1): a run-time index such as `v[src] = x`,
  which is what keeps an array in local memory instead of registers. A
  spill slot or a constant index is `[R1+imm]`. Each `top` line carries
  its own `dyn`, and `note` says it in one line for the kernels with top
  lines: `local array(s): depot declared 128 B; frame 128 B; dynamic index
  at k.cu:392 (`v[src] = ...`)`. The array's NAME is not recoverable without `-G`;
  the line's text names it.
- `live_peak`: the most general registers live at once in the kernel's
  SASS (what `registers` and `reg_cap` count), from the build's own
  liveness (sassflow's per-register intervals of nvdisasm -plr, the
  sass_textedit `live` column's source). `live_top`: the 3 source lines
  where it is highest, for the 8 kernels with the highest peak. When the
  flow dropped its intervals for size, `live_regs: "all"` says the count
  is the `live` column's (general + predicate + uniform registers); such
  a peak is never compared with a general-register one.
- `insns`: the kernel's instruction count, and `opcodes`: its most frequent
  mnemonics (with modifiers) and their rows on one line, such as
  `FFMA 32 · LDG.E.128 4 · EXIT 1 (+9 more: sass_range {name, function,
  opcodes: true})`. Both count what `sass_range {name, function, opcodes:
  true}` counts with `rows` absent, through the same counter
  (`sassrange.census`): every listed row of the build's split listing,
  without the trailing trap and NOP pad the SASS pane hides. That is the
  build's own listing (`patch_id: 0`): when the build also applied an
  inline-SASS patch, a `sass_range` without `patch_id` reads the patch.
  The line holds at most 12 mnemonics and 200 characters of them, and says
  how many it left out. Every row gets `insns`, but only the 8 kernels with the most
  instructions get `opcodes`, and `census_note` says so when more were
  built. The brief reply (`detail: "brief"`) carries both as `insns` and
  `opcodes`, keyed by function. A static census answers "did my change make
  the LDG.E.128, or drop the F2F.F64?" with no nvdisasm, grep or wc.
- `vs_previous: {version, kernels: [{function, registers, stack_bytes,
  local_bytes, ldl, stl, live_peak, live_lines, lines}]}` appears only when this build replaced
  an earlier version of the artifact and one of those numbers moved for a
  kernel. Each number is now minus then, and an unchanged number is
  left out. `lines` holds the 5 lines whose LDL+STL moved most. Lines are
  matched by their source text, the nth line of a text with the nth, so
  an edit above a line does not count as a change on it. Every line takes
  part in the comparison, not only the listed ones. `live_lines` (only
  when `live_peak` moved): up to 3 of the lines that hold either side's
  peak whose live count changed, `{file, line, live, delta, text}`, matched
  the same way. An unchanged rebuild has no `vs_previous`. When the
  previous version cannot be read back (its artifact is over 8 MB, or it
  is gone), `vs_previous_note` names the `sass_diff` call that compares
  them. When either side's cuobjdump read failed, LDL/STL still compare
  and `vs_previous_note` says registers and frame were not compared and
  why; such a summary is never kept for the next build.
- `sass_diff {a, b}` reads `summary.state` as `identical` only when every
  row's text and 128-bit instruction word match, `encoding_only` when the
  texts match (`.reuse` aside) but some words differ, as after a
  control-word-only patch (the SASS pane's ctrl level), `regs_only` when
  register or label numbers moved too, and `differs` otherwise.
  It returns the same per-kernel list for any two versions
  as `resources` (`[]` when nothing moved). There the LDL/STL counts come
  from the diff's own disassembly of each cubin. A side whose artifact rows
  count differently, such as a SASS patch, keeps its counts but loses its
  lines. Line attribution of a patched version is approximate even when
  its totals match. The live-register peak is compared only for
  a side whose artifact rows are its cubin's, instruction text for instruction text, labels
  where they sit (a SASS patch's artifact keeps the base's liveness);
  otherwise `live_note` names the side and kernel. A failed cuobjdump read is
  `resources_note`.

Bounds: about 1 KiB for a spilling kernel's row, a few bytes for a kernel
without local memory. Top lines are listed for the 8 kernels with the most
traffic, and the counts for all of them, so a 64-kernel unit stays under
16 KiB. Everything here is advisory. A failure is `local_mem_note` or
`vs_previous_note` and never fails the build. The cost is one pass over the
artifact's rows (no new disassembly) plus a read of the cubin's `.nv.info`:
21 ms for 100,000 rows, and 80 ms with the live-register peak's pass over
200 registers' intervals. The instruction census is one more pass over the
same rows, in the build's worker: 7 ms for 10,000 rows and 74 ms for
100,000, measured on a box at load 150 on 24 cores, and at most 8 opcodes
lines of under 300 bytes each. So the report runs on every build; it is
never lazy.

### A static audit before a run

`run {name, function, static_audit: true}` reads the cubin the run is
about to send, on the CPU, before anything reaches a GPU
(`src/lineinfo_split/static_audit.py`, in the run's `preflight` span), and
adds what it found to the reply as `static_audit`. With `dry_run: true`
it runs with no GPU at all, so an author can check a megakernel before
paying for a run:

```
static_audit: {arch, sha256, registers, reg_cap?, functions, function_count,
               instructions,
               local_memory: {ldl, stl, ldl_bytes, stl_bytes, dyn, lines,
                              rows: [{at, ldl, stl}]},
               jump_tables, calls, membar_all_gpu, cctl_ivall:
                   {count, rows: [{at, addr, sass}]},
               (calls also has unfollowed)
               max_ur, max_ur_note, ur_limit, elapsed_ms}
```

- `registers` and `reg_cap` come from the cubin's own `.nv.info`
  (EIATTR_REGCOUNT and EIATTR_MAXREG_COUNT, the cap shown only below 255),
  `arch` from its header, and `sha256` is that of the bytes audited.
- The rows come from one `nvdisasm -g` listing of the bytes sent, which
  the build's own listing usually answers with no new run. Each function
  audited is parsed from it alone, so a library cubin's other functions
  cost no rows, and a row the parser cannot read in a function the kernel
  never reaches fails nothing. It is the sent
  cubin's listing, not the split artifact's, because an inline SASS build
  sends its active patch, whose rows the base artifact does not hold. `at`
  is `file:line` from the cubin's line table, or null where it has none.
- `functions` names every function audited: the kernel, then each
  function a CALL names that has a `.text` section of its own, and so on
  through their calls, at most 20 of them, and `function_count` says how
  many there are. A callee inside the kernel's own section (an
  `$__internal_` trap handler, say) is in the kernel's rows already.
  `calls.unfollowed` counts the calls whose target is neither, such as a
  call through a function pointer (`` CALL.ABS.NOINC R2 `(__UFT_OFFSET) ``):
  what those callees do is not in any count here.
- `local_memory` counts the LDL and STL rows and their bytes, as
  `local_mem` above, with `rows` the source lines that have the most.
  These are spills or local arrays: `dyn` counts rows whose address is
  computed (a run-time indexed array), and a constant-index array uses
  `[R1+imm]` as a spill does, which the cubin alone cannot tell apart
  (a build's `local_mem.kind` reads the PTX for that).
- `jump_tables` counts BRX, BRXU, JMX and JMXU rows, `calls` CALL and
  CALLU rows, `membar_all_gpu` MEMBAR rows that carry both `.ALL` and
  `.GPU` (not `MEMBAR.SC.GPU` or `MEMBAR.ALL.CTA`), and `cctl_ivall` CCTL
  rows that carry `.IVALL` (not `CCTL.IV` or `SYNCS.CCTL.IV`). A call that
  is never taken (`@!PT CALL`) is no call. Each lists at most 20 rows, and
  `count` says how many there are.
- `max_ur` is the highest uniform register the rows' operand text
  reaches (`URZ` aside, null when none does), and `ur_limit` the highest
  the arch allows. It is a lower bound, and `max_ur_note` says so in the
  reply. A 64-bit operand covers two registers and a 128-bit one four:
  `LDCU.64 UR26` reaches UR27, `LDCU.128 UR8` UR11, `desc[UR4]`,
  `gdesc[UR4]` and `cx[UR4]` UR5. UBLKPF's address and UBLKCP's
  destination are pairs, and so is a bulk copy's global source (`[UR12]`
  in `UBLKCP.S.G [UR6], [UR12], UR8` reaches UR13). A `.WIDE` row widens
  only its destination and its C operand, so
  `IMAD.WIDE.U32 R2, R0, UR62, R2` reaches UR62. Any other address, such
  as `[R73+UR20]` in an `STS.128`, and `idesc[UR21]` name one register.
  The repo's sass_rw rules (`sass_sched.row_rw`) read some forms wider than their
  text shows, and `max_ur` counts those short: a UTMA coordinate block
  (`UTMALDG.5D [UR4], [UR20]` reads UR4 to UR10, and
  `UTMAPF.5D.GATHER4 [UR8], [UR20]` UR8 to UR15), `LDCU.256`'s
  destinations, `SYNCS.CAS.64`'s compare operand, a `.S64` row's
  uniform operand, a uniform offset on a `.64` base (`[R2.64+UR76]` reads
  UR76 and UR77), UTCHMMA's mask operand and `UBLKCP.COUNTED`'s count.
  The audit does not ask those rules, because they load the scheduler's
  bundle and tables, which nothing else in the audit needs, and they
  answer nothing for a row of a family they do not trust, so they would
  not make the count whole either.

It is advice: the run goes on whatever it finds. It never reports a clean
audit it did not do, so each of these is `static_audit: {error}` with no
counts: a cubin it cannot read, a listing nvdisasm printed error lines for
(exit 0 or not, a partly decoded kernel), a kernel with no register count
or no rows in the listing (a name the cubin does not hold), a cubin that
changed while it was audited, and a run whose checked read of the cubin
it sends found other bytes than the audit's `sha256`. A preflight refusal
carries the block too, and so does a dry run's refusal for the silicon. A
pending apply's bytes have no file yet, so their block is an `error` that
says so. A cancel or the run's own spent budget stops the run as it would
without the audit. `dry_run: "submit"` sends nothing here, so it refuses
`static_audit: true` (ask `dry_run: true` for the audit).

Cost: the audit is one nvdisasm pass over the cubin, however many
functions it reaches, and one parse of each reached function's section
of that listing. It runs under a bound of its own, including the wait for
an nvdisasm slot (`static_audit.bound_s`): 5 s plus 10 s per MiB of
cubin, at most 30 s, so a big cubin's cold pass has room and the bound
stays far under a run's budget. An audit past it is an `error`, so a
slow or busy nvdisasm never holds the run or spends its budget. On a large
sm_100a kernel (3,960 instructions in 63,360 B of text), the audit took
707 ms in a fresh process, nearly all of it the nvdisasm run, and 11 ms
once that listing was held, measured on a busy Linux server before the
callee walk was added. A serve has usually listed the cubin
already while building it, so a run pays the held cost.

`GET /api/ops` is the op catalog: every op with exactly the request keys
it accepts, each typed and documented (`serve/op_schemas.py`); the MCP
`tools/list` ships the same keys as each tool's `inputSchema`. Every
refusal is `{ok: false, stage, code, error, hint?}` (`validate.refuse`),
and the serve refuses any other key before the op runs (`code:
unknown_key`, with `detail.allowed`), on both bindings, rather than guess.
An op a `--no-allow-run` serve will not run answers its 403 first.
`boundary`, `lock_wait`, `req_id` and `cancel_id` are the dispatcher's own
keys, taken by every op and listed in every `GET /api/ops` schema. MCP's
tools/list lists only `boundary` in each op tool, because the other three are
documented once in `help {topic: "keys"}` (`mcp_binding.py:MCP_UNLISTED_KEYS`),
and a call still takes them. `preempt` is taken by `recompile` and
`project_build` only. `KSCOPE_OPEN_KEYS=1` in the serve's environment
makes an op without a check of its own ignore a key it does not read, for
debugging only.

## Connect an MCP client

The serve's `/mcp` endpoint is an MCP server (streamable HTTP, stateless
JSON-RPC; `serve/mcp_binding.py`). Its tools are every op of the table
plus named adapters: `propose_version` (the recompile op), `run` (the sassrun op),
`list_kernels`, `get_version`, `status`, `settings` (read
only), `page_settings` (the page's settings table, read only), `cancel`,
`artifact_slice`, `patches`, `get_page` and `help`. The tools in
`mcp_binding.py:RETIRED` are left out, and a call of one is refused as an unknown tool whose
error names the tool to call instead (`recompile` is `propose_version`, `sassrun` is `run`,
`ktime_check` is `ktime {check: true}`, `list_projects` is `list_kernels`). Their ops that the
web page posts stay reachable at `POST /api/<op>`.
`initialize` answers a short recipe for the loop, and `help {topic}` has
the rest (`serve/mcp_help.py`): `keys` (every key's doc; `tool: "<name>"`
for one tool), `results`, `lenses`, `inline_sass`, `loop`, `plans`,
`fills`, `tools`, `deployment` and `tutorials`. Connect Claude Code to a
serve on this host:

```
claude mcp add --transport http kernelscope http://127.0.0.1:<port>/mcp
```

`/mcp` lists the default menu (`mcp_binding.DEFAULT_MENU`), which is smaller than the whole
list because every session pays for the list it loads. It holds the optimization loop, a read for each pane of the web page and every tool
that is the only path to its answer, and `help {topic: "tools"}` names the tools it leaves out. The serve still answers any listed tool by
name, but Claude Code calls only the tools listed, so an agent that needs one of the others (plan
conversion, the cross-validation checks, retention, workspaces, ...) connects to
`/mcp?profile=all`, which lists every tool. `initialize` names the menu and how many of all the
tools it lists. The older `?profile=core` gets the default menu.

Who a client with no token is depends on the serve:

- On a serve that requires a principal (`KSCOPE_REQUIRE_PRINCIPAL=1`), with the
  key or without, it gets 401 `unauthenticated`, whichever account runs it. Such
  a serve answers only a listed token whose owner is not a guest, a user's
  request that the gateway or door signed, and the KernelBox bundle and
  install-script GETs, whose path's secret is the capability.
- A public serve (`KSCOPE_PUBLIC=1`) has no MCP endpoint, so it answers
  `POST /mcp` with 403 `mcp_off`, whoever calls, once the earlier checks
  pass: a request no door or token vouches for, made for a Host the serve
  does not list, gets 421 `host_not_allowed` first.
- On any other serve with no `KSCOPE_ACTOR_KEY` (the default), it is the local
  human (`human:local`, or the name `KSCOPE_LOCAL_ACTOR` gives) when it runs as
  the serve's own Unix account and calls from `127.0.0.1`, `::1` or
  `::ffff:127.0.0.1`; from another 127.x address it passes the account check and
  is `unknown`. On Linux the serve finds the client's socket and answers a client
  of another account (one
  started with `sudo -u`, a serve that root or a service account runs, or a
  client that reaches the serve through a proxy or port forwarder that another
  account runs, such as WSL2's localhost relay) with 401 `not_this_account`.
- On any other serve with the key, it is `unknown`, whichever account runs it,
  unless the serve names a local person in `KSCOPE_LOCAL_ACTOR`, and then only a
  client of the serve's own account at one of those three addresses is that
  person.

Off Linux (macOS) the serve reads no socket's owner, so every loopback client
counts as the serve's own account, and the serve warns at its start. A client of
another account has two ways in: start the serve as the client's own account,
which alone keeps the local human's standing, with Python launch plans, plan
trust grants and `trust.local_python`; or send a token the serve lists, as
below, which works from any account and gives an agent's standing
(`agent:<id>`), never the local human's. A listed token whose entry names a
guest as its `owner` (one that starts `guest-`) passes the account check too,
but its client is then `unknown`, not `agent:<id>`, so a serve that requires a
principal answers it 401 `unauthenticated`. (A browser cannot send a token; its way
through the gateway is in AGENT_REFERENCE.md, "An owner whose browser or agent
reaches the serve through another account's program".)

To act as
an agent, give the serve a token in its environment,
`KSCOPE_ACTOR_TOKENS_JSON='{"agents": {"<id>": {"token": "<secret>"}}}'`
(kept outside Git), and send it as a bearer:

```
claude mcp add --transport http kernelscope http://127.0.0.1:<port>/mcp \
    --header "Authorization: Bearer <secret>"
```

The principal is then `agent:<id>`: its runs and edits are attributed to
it, it cannot change the trust or unsafe settings, and it cancels only its
own work, over `/mcp` and `/api/cancel` alike: a human's running op is
named (`code: cancel_principal`) and left running (the cancel policy,
[CONCURRENCY.md](CONCURRENCY.md) "/api/cancel"). Every `/mcp` request
rides the GPU's background line, behind the human, whatever the
principal.

- A result is `structuredContent` and, serialized, the text content (the
  model reads the text), with `_meta: {"kernelscope/status": <the HTTP status
  /api/<op> gives the reply>}`. Every tool takes `max_bytes`, a key of the binding
  that no op sees, and a reply past it comes back as an outline with a
  `page.handle` for `get_page`. `help {topic: "results"}` gives the sizes,
  the clamping and the stubs, and an over-cap reply's `page.cap` says which
  cap applied. Beyond that text, an op's own top-level `page` (sass_trace's
  records page and its `next_offset`) reads as `op_page`, while its stubs'
  paths still say `/page/...`. `page.whole` names the `max_bytes` that would
  answer whole and what it costs in tokens (dense hex or digits run under 3
  bytes a token, so ask for less there). A `get_page {handle, path:
  "/ktime/warps", offset, limit}` part still over its cap is an outline
  again, and `next_offset` says where the next part starts. An object too
  wide (over 200 keys) or too deep to open is a stub that names its first
  40 keys and gives `n_keys`, and its `more_keys` says how to list the rest
  (`get_page {handle, path, keys: true, offset: 40}`). A key longer than
  4096 characters is shown cut, with its length and its position `~k<i>`,
  which a path takes in its place (`/~k2/x`). A handle lives 15 minutes and
  only its own principal can read it. The serve holds up to 256 results
  (64 MB compressed), at most 64 of them one principal's, so a busy agent
  drops its own oldest first.
- The GPU verbs (run, sassrun, run_result, ktime, ktime_get, profile,
  sass_trace, sass_trace_get, bench_pair, sweep, sweep_get) and
  propose_version also take `detail`, a key of the binding
  (`serve/mcp_brief.py` "detail levels"): `"standard"` (the default),
  `"brief"` or `"full"`. `help {topic: "results"}` describes each level and
  the brief a GPU verb leads with. Beyond that text, `work_key`, which the
  web UI and the timing ledger read, is left out of a cut reply and its
  held page, and `detail: "full"` carries it. An ABBA compare's per-round
  rows (`bench_rounds.items`, `withheld_rounds_raw.items`) are left out
  after their caveats surface into `nested_notes`, a list of note strings
  is never cut, a table of more than 64 keys in a bulk zone is left out
  like a run of raw values, and propose_version's `brief: false` is the old
  spelling of `detail: "full"`. Every other tool takes `detail` too, as the
  server's instructions say, and sends its one reply whole at every level;
  only a level outside the three refuses (`bad_detail`).
- Every tool also takes `timings`, the binding's other key: a reply's
  stage-timing block (spans, bar, rollup: several KB of each build and
  run) comes as its total, `{total_ms, full}`, unless `timings: true`
  (`mcp_binding.slim_reply`; listed in the schemas of
  `mcp_binding.TIMINGS_TOOLS` only). A block a reply repeats appears once:
  sassrun's `run.execution` and `execution.benchmark` read
  `{"$same_as": "/execution"}` and `{"$same_as": "/benchmark"}`, and a
  pair's `b.params` reads `{"$same_as": "/a/params"}` when both sides take
  the same params.
- **Big integers are strings.** In every MCP reply an integer whose
  magnitude is above 2**53 - 1 (a u64 `%globaltimer`, an i64 near -2**63)
  is its exact decimal string, never a JSON number, because a JavaScript
  client (and the MCP clients built on `JSON.parse`) reads a JSON number as
  a double and rounds it. Smaller integers stay numbers, and floats are
  untouched. A reply with any such string carries a top-level `big_ints`
  block, `{encoding: "decimal-string", above: 9007199254740991, count, at:
  [JSON pointers of the first 16]}`, and a buffer's `elem`/`dtype` sits
  beside its values. The rule covers every tool (`rsi_core.exact_ints`,
  applied in `mcp_binding` before the cap measures the reply, so a
  `get_page` part reads the same strings). Over the HTTP API (`/api/...`)
  integers stay exact JSON numbers, which a Python or curl reader keeps,
  and the web UI reads them as doubles and prints such a value with a
  leading `≈` (`webui/fmt.js` `vFmt`). Over integer data `h5_diff` gives a
  pair's `max_abs` and each `worst[].abs` exactly, and `h5_stats` is as
  `help {topic: "results"}` says.
- `propose_version` rebuilds as the artifact was built: without `arch` and
  `gpu_type` for the arch its catalog row names (`arch_from`), with the
  flags of its build record (kernel_new stores its `nvcc_flags` there), and
  patches its `__sass__` blocks again (`inline_sass_patch`), as kernel_new
  does. A build for another arch says so (`arch_changed`). The patch step's
  own time rides in `inline_sass_patch`: the op's `elapsed_ms`, `timings_ms`
  and `verification.verify_ms`, and `busy_wait_ms`, the time it queued behind
  the serve's op limit. The reply's `server_ms` covers the build and its patch
  step.
- `propose_version {name, edits: [{old, new}, ...]}` sends a change, not
  the whole source: the edits apply in order to the text of the name's
  current version (or `base_version`, a version of the same name), each
  `old` matching exactly once in the text the edits before it left (no
  regex, no fuzzy match). Then it builds as if that text were sent as
  `source`, and the reply leads with `edited_from` (`version_id`, `edits`,
  `bytes_sent`, `bytes_built`; `not_current` when `base_version` is not the
  current one). Refusals: `edit_not_found` (the edit index, an excerpt,
  where its first line occurs), `edit_ambiguous` (the match count and
  lines: add context), `unknown_version`, `not_this_artifact`, `no_version`,
  `edits_with_source`, `edits_too_large` (256 edits, 1 MiB),
  `edits_multi_file` (the edits' shape does not fit the base: see below).
  A version built from several files (`files`) takes `{file, old, new}`
  edits instead, each applied with the same rules to that file's text in the
  tree the base version was posted with, unread headers included
  (`lineinfo_split/posted_tree.py`). The files no edit names are built as
  posted, with the base's main and `include_dirs` unless the request sends
  its own, so the build is the one a full resend of the edited tree makes,
  and `edited_from.files` lists the edited files. Edits that mix the two
  shapes, `{old, new}` edits on a base of several files and `{file, ...}`
  edits on a one-source base refuse `edits_multi_file`, as does a base built
  from several files before posted trees were kept, and a file the base was
  not posted with refuses `edit_file_unknown` (detail.files lists them).
- Each tool's `inputSchema` lists every key it takes with its type and a
  short clause, except `lock_wait`, `req_id` and `cancel_id`, which every
  tool whose schema lists `boundary` takes too (`help {topic: "keys"}`). Keys that mean the same in every tool (`name`,
  `function`, `patch_id`, the launch keys, the transport keys) carry their
  type only; their
  meaning is written once, in `help {topic: "keys"}` and in `GET
  /api/ops` `shared_keys` (`serve/op_schemas.py` `SHARED_KEY_DOCS`). That
  keeps `tools/list` near 104 kB for every tool and 82 kB for the default menu, a cost every
  agent session pays before any work, so a new tool must fit within fixed budgets for both. `run` and `propose_version` carry
  their op's key docs, and the ops they dispatch, `sassrun` and `recompile`, are not listed.
- Ask for the compact forms first: `ktime {summary_only: true}` and
  `ktime_report {run_id}` (text over `/mcp`, `format: "json"` on request),
  `sass_trace_get {lanes, limit}`, `artifact_slice {name, function,
  fields, rows}` rather than `get_version {include: ["artifact"]}`,
  `list_kernels {query}` (with `docs: true` only when you need the doc texts). `fields` names the
  values a pane shows (`flow.blocks`, `register_map.by_register`, `arch`)
  and `rows: [lo, hi]` cuts the row-indexed ones to SASS rows `lo <= idx <
  hi`: by the row's `idx` in `split_insns`/`orig_insns` (a branch-target
  label stays with its row), by position in the arrays parallel to it
  (`flow.ctrl`, `flow.rw`, `flow.live_counts`), by either end of a
  dependence, by overlap for blocks; `slice.rows` names what was cut and what came whole;
  `serve/artifact_slice.py` PROJECTIONS). `rows` alone answers only those
  row-indexed values (`slice.rows_only`, `slice.fields` lists them), never the
  sources and globals around them; `fields` or `sections` ask for more.
- Where the web UI needs the heavy form, `/mcp` defaults to the light one
  (`mcp_binding.MCP_DEFAULTS`): `compile_advisor` leaves its device-time
  trace on disk (`trace_path`; `trace: true` inlines it), `ktime_report`
  answers text, and `status` answers what is happening: the newest
  failures first with their `code` and `error` (one entry per distinct
  failure, `n` when it repeated), the recent ops one line each, the lanes,
  the GPU queue and the boundary's essentials, under 3 KB; `slim` names
  what `full: true` adds (the peak table, the capability probes, the paths,
  the whole op log). `sass_trace` and `sass_trace_get` answer 64 records as
  `rows` without the document's per-row tables, `compare` adds its changed
  rows as text, and `trace_explain` leaves out the source listings. Which tool
  reads which pane of the UI: `help {topic: "lenses"}`.
- Every refusal over `/mcp` carries `code` and `error` words: an op that
  gave none (a bare `stage`, a compile failure's `stderr`) gets them from
  what it did say, and an over-cap refusal's outline leads with `ok`,
  `stage`, `code`, `error` and `hint` whole.
- A run that failed before anything was stored (the GPU boundary timed
  out or refused, the worker was killed) is kept as a `failed` item in the
  item store (`serve/failed_runs.py`): `runs` lists it
  beside the stored runs (`ok: false`, verdict `FAILED at <stage> (<code>):
  <error>`; `format: "json"` rows add `stage`, `code`, `error`), and
  `sass_trace_get` names a trace's failed attempts (`failed`).
- A batch-built kernel (a `cli pipeline` listing, not a live build) has no
  cubin: `list_kernels` says `status: no_cubin` with `build_as` (its
  `_live` twin), the capture verbs refuse `no_cubin` naming that twin, and
  `propose_version` refuses the batch name itself (`batch_artifact`). Build
  the twin from the listing's source (`artifact_slice {name, fields:
  ["orig_source"]}`) and use its name, as the web UI does.
- `run {name, function, patch_id?, dry_run: "submit"}` hands a built kernel's
  launch to KernelBox without a shell: `submit` is `submit_cubin_batch`'s
  arguments, verbatim, and the item is the one a `run` of the same request
  would dispatch (plan evaluated first, timeout, bench, expected outputs;
  [LAUNCH_PLAN.md](LAUNCH_PLAN.md) §2.1).
- The status `health` block names any
  status block with an error or an unavailable capability, and under
  `checking` a capability whose probe has not answered yet: the assembler
  check's (`crossval.asm_checking`) runs on a thread from serve start, so
  the status never waits for it. Checking is neither available nor
  unavailable; read the status again.
- Prefer a serve of your own (its own `--data` and `--workdir`) to the
  owner's: a build writes into the serve's catalog and history.

### On Modal (no host of your own)

A CUDA Explorer deployed on Modal ([modal.md](../../../docs/modal.md)) serves the same `/mcp`
behind its front door, at `https://<workspace>-<environment>--<app>.modal.run/mcp` (no
`-<environment>` in the workspace's default environment; the installer prints it). Give the agent
an **agent** token, never the owner token, and add the server with a header helper that reads the
token from a mode-600 file, never with the token in a command.
[clients.md](../../../docs/clients.md) shows the commands.

The deployment tells every agent what it cannot know from the recipe
(`KSCOPE_MCP_NOTES`, appended to `initialize` as "This deployment: ...",
after the recipe and cut to keep the whole under 2 000 characters;
`help {topic: "deployment"}` answers it whole):
GPUs that start cold, what to do when the client gives up first, and the
small traps a fresh agent hit. Any serve can set it. A fact about one GPU
boundary (its places are real, or it is shared with people) goes in that
boundary's `public_note` in `boundaries.json` instead ([GPU_BACKENDS.md](GPU_BACKENDS.md)),
which `help {topic: "deployment"}` shows under the boundary's name.

A deployment that restores its state from a saved copy also writes a file the
serve reads on every reply (`serve/deployment_notes.py`):

- `KSCOPE_DEPLOYMENT_NOTES_FILE` — path of that JSON file (warnings, restart time,
  age of the restored copy); unset or unreadable adds nothing.

While the saved copy is over its cap or cannot be
saved, every reply carries `storage_warning`: what you build now may be gone at
the next restart. After a restart, a refusal that says a version, artifact or
plan is missing adds to its `hint` when the server started, how old the
restored copy is, and the calls that recreate it (`propose_version` of the
same source, flags and arch returns the same version id; a version made by a
SASS edit or patch needs that edit again).

The front door forwards the bearer, so the serve resolves `agent:<id>`
exactly as above. The differences from a serve on your host:

- **Latency.** Each call pays Modal's web hop: about 0.12 s per request
  from Europe to a container in us-east (keep-alive), so batch where a tool
  allows it and prefer the compact forms below.
- **The client's own timeout.** Claude Code cuts a tool call at 60 s unless
  `MCP_TOOL_TIMEOUT` (milliseconds) says otherwise; set it to 900000 for
  these servers, since a run waiting for a GPU, a SASS trace or a ktime can
  take longer.
- **Long calls.** Past 150 s Modal answers a 303 that MCP clients follow to
  the same result, so a long ktime or trace needs no polling of its own.
- **Cold starts.** The first call after the deployment went idle starts the
  container (about 11-14 s, longer the first time a deployment boots); state kept by its persistence mode comes back with it.
  A 500 on that first call (Modal taking a memory snapshot) is safe to retry once.

## Remote GPU execution

All CUDA execution crosses the KernelBox MCP boundary
([KBOX_BOUNDARY.md](KBOX_BOUNDARY.md)); there are no local executors
(`kbox_client.py` is the transport, `mcp_exec.py` sassrun, `mcp_trace.py`
the value trace). Configure `KBOX_MCP_URL` and the token settings outside
Git. Missing credentials, unsupported payloads and unavailable profiling
fail closed.

- A serve may know several MCP servers by name (the Modal deployment, a
  dedicated GPU box behind an SSH tunnel) in `boundaries.json` next to
  `tokens.json`. The user or the request picks one; a chosen name never
  falls back to another server ([GPU_BACKENDS.md](GPU_BACKENDS.md)).
- Status, settings and `/api/boundary` show a boundary URL with its
  userinfo, query and fragment redacted (`rsi_core.mcp.redact_urls`): a
  signed URL or one carrying a token stays on the serve host.
- Never copy a boundary URL from a doc, because deployments move. The working values live on the
  serve host, outside Git, in the environment the serve, a demo or a CLI verb starts with
  ([local.md](../../../docs/local.md) and [modal.md](../../../docs/modal.md) say where an install
  keeps them). Check `CUDA_EDIT` too: unset, each checkout finds its own `cuda-edit` build, while a
  pinned one may predate what `ktime` and `sass-trace` need (`dump --no-disasm`).
- GPU and arch selection is data: a persistent setting per boundary plus a
  per-request `gpu_type`. The selected GPU's arch drives the compile, the
  `schemas/<arch>/` choice and the analysis. A dedicated box offers exactly
  its own GPU, and it counts as selected when no other is. The persistent
  setting is shared by every client, so it never overrides an `arch` a
  request names or the arch an existing artifact was built for
  (KBOX_BOUNDARY.md §4), and a request's `gpu_type` never changes it.
- GPU work an agent submits is background work, so a human's run
  dispatches first on the shared GPU. A shell or script that calls KernelBox
  directly exports `KBOX_MCP_PRIORITY=background`, as the root guide says,
  and a serve marks its own requests per actor
  ([SETTINGS.md](SETTINGS.md)): `/mcp` and bearer-token agents ride the
  background line, but a loopback script with no token is `human:local`
  and rides the interactive one unless the serve sets
  `KSCOPE_LOCAL_ACTOR_PRIORITY=background`, so an agent drives a serve
  through `/mcp` or with a token.
- A `run` can outlive its caller's wait. With `wait_s` (0..900; the
  `/mcp` `run` tool sends 45 when the caller names none, inside an MCP
  client's usual 60 s tool timeout) a run not done by then answers `{pending: true, id, state, queue, hint}` and goes on
  in the serve; `run_status {id}` says where it is (state, elapsed, the
  GPU queue, the batch's recent states) and `run_result {id}` returns the
  run's own reply once it is done, the same on every call. Its `state` is
  `preparing` or KernelBox's batch status (`queued`, `running`, ...) while
  the GPU part goes on, then `persisting` while the serve reads back and
  stores the reply, and `finished`, `failed` or `cancelled` only once
  `done` is true, so branching on `state` never calls `run_result` early. While Modal has
  given the run no GPU, the reply and `run_status` carry KernelBox's
  `gpu_wait {gpu_type, since, waited_s}` (so does the request's
  `/api/status` pending row); past 10 s it is `slow` and the note says
  Modal may have none of that GPU free: `cancel {name}`, or run it again
  on another `gpu_type`. The id is the
  first one handed out, and it answers `run_status` and `run_result` for
  the whole job; a resubmission's or a second dispatch's own id
  (`submission_id`) resolves too. The serve holds runs
  in memory (24 h, 256 runs, of which one person may have 64 waiting at
  once, their agents' runs included, or `too_many_runs` with
  `per_person: true`; an admin only the 256) and keeps each one's record in its store
  (`serve/run_jobs.py`: state, times, last error; final ones pruned past
  1000 or 7 days). A release's restart hands a pending run that waits at
  KernelBox over to the next serve, which collects its result under the same
  id, so a poll of `run_status` simply goes on. After any other serve
  restart, or for a run the release cut while it was building or reading
  back, a run that was in flight answers
  `state: failed`, `code: killed_by_restart`, with the restart's time and,
  on a hosted studio, its cause (`restart {at, clean, cause, ...}`, from
  `kg_restart.json` in the parent of the serve's data dir); a run that had
  finished keeps its state, but its reply is gone (`run_result` answers
  `run_reply_gone`; `runs` lists the stored run). Only an id with no
  record is `unknown_run_id`. `POST /api/sassrun` without `wait_s` (the web
  UI) waits for the whole run (`serve/run_pending.py`), so its
  reply's `run_id` is no pending id. `runs {run_id}` answers any stored run
  by the `run_id` its reply carried: `run`, its row as stored, for a
  sassrun `bench`, its bench-ledger rows (the timing), and `table`, the
  buffer table the Overview draws (each buffer's head values and check, in
  the reply's shape, with `h5_path` while the run's .h5 is there); no such run is
  `unknown_run`, which names the run's .h5 export and its time when one was
  written under the id. A run of the pending phase-A build (`phase_a: true`,
  the early run) has its `run_id` at once but is stored only when the
  build's verify passes, under the version id it gets then: its reply says
  `persisted: false, persist_pending: true`, `runs {run_id}` answers 409
  `phase_a_run_verifying` until then, and 404 `phase_a_run_not_stored` with
  a `reason` (`voided`, `proof_failed`, `superseded`, `verify_failed`) when
  the verify stored nothing. The upgrade reply lists the runs it stored as
  `stored_runs`, and its `phase_a_outcome` is the verdict over every phase-A
  run and profile of that build: `verified` files them under its version
  (even when storing one failed and `stored_runs` leaves it out),
  `proof_failed` files none.
- A ktime capture and a sass-trace are one KernelBox dispatch each, and
  declare it the caller's whole step (`whole_step`): on a server with a
  short lane, a capture of a few items goes ahead of queued campaign
  batches ([MCP_QUEUE.md](../../kernelbox/docs/MCP_QUEUE.md#queue-policy)).
- `ktime {time: true}` adds one launch of the uninstrumented kernel to that
  dispatch, timed, after the shards: the GPU is warm and the time costs no
  second dispatch. `true` takes the plan's `bench` table, else benchtime
  0.25 s and warmup 10, as `run {bench: true}` does; an object gives the
  bench keys; capture modes `hang` and `probe` refuse it. The reply's
  `base_run` holds `run_id`, the worker's `benchmark` (`median_us`, `cv`,
  ...), `timing` (the call against the previous like-for-like run), and
  what that call matched on: `launch_key` (geometry, the plan's `[exec]`,
  the GPU count, the multi-GPU mode where the launch view gives it (a compare's or a sweep row's), a
  cooperative launch, the launch
  attributes, buffer counts, scalars and the inputs' work key, with `key_version` 2: a ledger row keyed by an older version matches no new run), `subject` (function, mode, L2 policy, unverified flag) and
  `gpu` (uuid, model name, GPU label). The
  launch is stored as a timed run of that build (a `sassrun`/`single` row
  whose `ktime_run_id` names the capture, and its bench-ledger row):
  `runs {run_id}` answers it, the Timing tab's stored timing reads it, and
  `ktime_get` of the capture shows it as `ktime.base_run.timed`. Nothing
  is read back and the plan's `expected` values are not checked (`run
  {bench: true}` checks them); a failed benchmark verify withholds the time
  (`timing_withheld`). A launch that failed, or did not fit the dispatch
  (the item cap, the readback budget), leaves the capture as it was and
  says why in `base_run.error`.
- `KBOX_MCP_WHOLE_STEP=0` — stop ktime and sass-trace from declaring
  their dispatch the caller's whole step.
