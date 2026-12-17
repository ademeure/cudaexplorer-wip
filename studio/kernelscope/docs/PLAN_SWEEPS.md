# Plan sizes, points and sweeps

A launch plan describes its sizes as `[dims]` and names sets of sizes as shapes. This page is the contract for
how a run picks one point of a plan, how a plan names several plans for one kernel, how a `[sweep]` runs many
points in one batch, and how every value follows the chosen point. Read it with
[LAUNCH_PLAN.md](LAUNCH_PLAN.md) and [PLAN_TASKS.md](PLAN_TASKS.md). Code comments name the parts of this work
by stage: S0 is the two refusals of §0, S1 named plans, S2 the `shape` key, S3 `[sweep]` and the `sweep` op,
and S4 "everything follows the point" (§2).

## 0. The ground rules

Facts, with the code that owns them.

Facts, with the code that owns them.

- **Sizes are plan dims.** `[dims]` names integer symbols: an int or an
  expression over other dims (`abi.resolve_dims`, `abi.eval_dim`:
  `+ - * / // %`, `ceil_div`/`cdiv`, `min`, `max`; no floats). Plan
  evaluation (`plan_eval.resolve_state`) resolves dims first. It then
  bakes these to ints in `resolved.json`: buffer counts (`n`), integer
  scalars, fill parameters (`_fill_exprs`), pack bytes, tensor-map
  geometry and `read_back`. `grid`/`block`/`smem` may stay expressions.
  `plan_wire.wire_from_resolved` turns them into ints from the plan's own
  dims. `readback` and tolerances are literals. A python plan's `expected`
  arrays come from its `run()` at the size it was evaluated at.
- **Named shapes exist.** `[shapes.<name>]` overlays `[dims]` and may
  replace `grid`, `block`, `smem`, `cooperative` and per-name `args`.
  `default_shape` picks one (`plan_eval.select_shape`). Each evaluation
  checks every other shape and variant without drawing data
  (`_check_other_shapes`).
  - The serve runs the default shape unless a request names one with
    `shape` (§1 "Picking a point").
  - The CLI `--shape`, `kernelbox.ktime(shape=)` and `plan-args --all-shapes`
    pick shapes too. So does `kbox climb`, which runs every shape with
    hidden variants.
- **`run {dims}` on a plan-layer run** refuses with code
  `dims_needs_plan`, because the plan sizes the run. The run ops, profile, ktime,
  sass_trace, trace, the preview, project_run and project_trace all share
  this one rule. Runs without a plan layer (`plan: false`, or no plan file)
  still read `dims`.
- **`run {plan: {project, target}}`** works on a plain artifact when
  that target has a plan file. The project's resolved plan is layered as
  if it were the artifact's own.
  - When that plan does not exist, the run refuses with code
    `plan_not_found` rather than going on with no plan layer.
  - The plan binds by position (`args`, fills, counts and expected values
    are index-keyed), so every launching verb checks it against the
    kernel it launches (`run.plan_signature_check`, in the one binding
    step every verb shares, `bind_plan_tensor_maps`). The evaluation's
    rows carry each parameter's name, kind and element type, and the wire
    carries them as `signature`. A different parameter count, or a
    different kind (pointer, scalar, tensor map) or element type at any
    position, refuses with code `plan_signature_mismatch`: that launch
    would hand one parameter's binding to another. A kernel without
    parameters has a signature too (no rows): it refuses a kernel with
    some. Names alone differing
    is a rename. The run goes on, and the reply's `plan_args_renamed`
    lists `{param, plan, kernel}` for each (the CUDA trace: on each
    kernel's entry, and at the top for one kernel; the brief:
    `plan.args_renamed`). A name the plan gave another position is a
    parameter that moved, not a rename: `(x, y)` rebuilt as `(y, x)`
    refuses (`parameters moved`). Placeholder names (`p0`, `p1`, ...: a
    signature without names, such as a template kernel's trace) are never
    reported as renames. Once the check passed, a tensor map binds by
    position too: a renamed `CUtensorMap` parameter, or a renamed buffer
    parameter it reads, keeps its map (a wire without `signature` still
    binds by name). A probe names its buffer, so a rename of a probed
    buffer still refuses where it binds. The same check covers the artifact's own
    plan when its kernel was rebuilt with another signature: the plan
    file did not change, so the evaluation looked fresh.
  - A stale project plan is evaluated in place against its own target's
    signature, never the artifact's: the evaluation is the target's file,
    and every other run of that target reads it. The check above then
    compares that evaluation with the artifact's signature. This is
    deliberate, because evaluating it against the artifact would rewrite the target's
    `resolved.json` for another kernel.
  - Naming a project creates nothing. A resolve (`plan: {project,
    target}` on any verb, the preview, a program step) refuses a project
    that does not exist with code `unknown_project`, and a project with no
    plans yet answers `plan_not_found`. A deleted project's kept plans
    (`project_delete` keeps `<pid>.plans`, and `<pid>.programs`) still
    resolve, read only. The plan read of a project makes no
    `projects/<pid>.plans` either (`_checked_dir(create=False)`), nor
    `projects/` itself. Only a request that writes (a save or copy, a
    generate or convert with `write`, a header save or clone) creates it,
    through the same symlink and confinement check (`plan_names._writes`).
  - One known gap: the program ops' own reads (`program {project,
    program}`, the list, `program_run`) still create
    `projects/<pid>.programs` for a project that exists.
- **Plan identity.** `resolved["hash"]` is the sha256 of the plan source
  text alone. The run row stores `plan: {hash, dir, name, hash8, shape}`. The hash says nothing about the
  signature or the fill rules.
- **Fills.**
  - Recipe fills (randn, rand, perm, ...) are drawn by the worker from
    `{pattern, seed, salt}`. The host only hashes them (`fill_digest`) and
    keeps a memo of the hashes.
  - A tile repeats, and a kernel or a cache could exploit that period. A
    plan gets a tile from an integer `fast` (the tile size in bytes) on any
    fill that takes one, which is `randn`, `randbytes` and every quantized
    fill but the AWQ triple. It also gets one from `fast = true` on a
    quantized fill, and from `fast = true` on `randn` or `randbytes` in a
    task plan (`rand` refuses a tile).
  - The mix fill (`kerneltools.seed_mix`) has no period, because it
    combines three prime-length pools of real draws at splitmix64 offsets.
    Under fill rules 3 it is what `randn`, `rand` and `randbytes` draw when
    `fast` is absent or `true`, except in a task plan, which must say
    `fast = "mix"` ([LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.0).
- **Hidden-input judging lives in climb.** KernelBox's
  `climb/core.py` runs these gates in order: build, schedule, signature,
  correctness, poison, determinism, timing, reverify and confirm. It draws
  hidden variants from `sha256(secret|shape|variant|arg)`
  (`climb/variants.py`). Every output goes through one judge,
  `climb.refcheck.judge`. The L2 policy is a timing key: `l2_start` and
  `l2_mode` (`rsi_core/l2_policy.py`).

## 1. Declaring sizes and sweeps

**Size symbols** are `[dims]`. A shape is a named overlay of dims.

**A sweep is a list of shapes.** It is written in the plan, never in a
request:

```toml
[dims]
H = 64

[shapes]
small = { B = 2, S = 16 }
big = { B = 8, S = 1024, target = true }

[sweep]                      # optional; absent = every [shapes] table
points  = ["small", "big"]   # a subset, in order
product = { B = [1, 2, 8], S = [17, 264, 4099] }   # generated points
draw    = { S = { range = [17, 8191], count = 4, odd = true }, seed = "eval" }
max_points = 64
```

- `points` names existing shapes.
- `product` generates one shape per combination, named from its values
  (`B2-S264`). Each value is an int of 0 or more, so `{ flag = [0, 1] }`
  sweeps an on/off dim (`flag0`, `flag1`). It reuses `select_shape`, so a generated point is an
  ordinary shape.
- `draw` generates points from a seed written in the plan.
- A sweep over `max_points` refuses before anything runs.

**How a sweep runs** (S3, `plan_eval.expand_sweep`, `serve/sweep_ops.py`).
The rules, each with its reason:

- A swept dim may not have the name of a shape or plan key (`block`,
  `grid`, `smem`, `args`, `target`, ...): a generated point would set that
  launch key instead of the dim, so the evaluation refuses and says to
  rename it. A draw over the ceiling refuses `sweep_too_large`.
- Every generated point is added to the plan's `[shapes]` at evaluation
  (and in the CLI's `plan_file` reader), so `select_shape`, the
  other-shapes check, `shape: "B2-S264"` on any verb and the point caches
  treat it like a declared shape. A name colliding with a declared shape
  refuses.
- `points` absent = every declared shape, then the generated ones in
  order (`points = []` keeps only the generated ones). `resolved.sweep`
  is `{points, max_points, generated: {name: dims}, draw?}`.
- `draw = {seed, count?, <dim> = {range = [lo, hi], count?, odd?,
  prime?}}`: value i of a dim is `lo + h mod (hi-lo+1)`, h the first 8 bytes of `sha256(seed|dim|i)` as a big-endian integer,
  then made odd (the default: a size a power-of-two kernel does not
  special-case) or prime (`prime = true`). Deterministic: the same seed
  draws the same sizes at every evaluation. Named `d<i>-<dims>`. The seed
  defaults to `"eval"`.
- A plan with generated points and no `[shapes]` of its own keeps
  `[dims]` as its default point, the shape `base` (a sweep point only if
  `points` names it): adding a sweep never resizes the plain run.
- `max_points` defaults to 64 (one dispatch's item cap) and may be at
  most 256; over it the evaluation refuses `sweep_too_large`.
- `sweep {name, function, patch_id?, plan?, points?, compare?, ref?,
  bench?, repeat?, gpu_type?, timeout?, limit?}` asks the
  run verb's own export (`run {dry_run: "submit", shape}`) for each
  point's item, so evaluation, fills, expected outputs and readback are a
  run's; a point that cannot be built is a `refused` row with its own
  code, and the rest still run.
- `repeat` (run's determinism check, [LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.8)
  rides every swept point's exported item, never the reference build's side
  and never a reference-only row (`reference` outside the points): each
  point runs N times from its own start state, and a point whose bytes moved
  is a `fail` row whose `why` starts `not_deterministic`. A bad value refuses
  the sweep before any point is exported. So a plan whose shapes are cases
  (each with its own h5 inputs and `[shapes.<name>.expected]`, §2) is a test
  suite in one call: `sweep {name, function, repeat: 2}` checks every case's
  outputs and that each gives the same bits twice.
- One build: every point's item must ship the same cubin sha, else
  `sweep_mixed_builds` before anything runs (a plan whose cluster dims
  inject other bytes per point). One GPU type: else `sweep_mixed_gpus`.
- One dispatch when it fits KernelBox's limits (64 items, the inline
  readback budget, `mcp_exec.dispatch_limit_refusal`, and the request
  bytes under `KBOX_MCP_MAX_REQUEST_MIB`, a fifth kept for the envelope);
  a bigger sweep goes out in as few dispatches as fit (`dispatches` says
  how many; `gpus` lists the boards that answered). Each dispatch goes
  through `mcp_exec._dispatch_with_restage` (run's own: the evicted-blob
  restage retry, which exports the group's points again; the posture; the
  client's wait), and an exception fails its own group only. The restage
  retry never exports again: it sends the SAME item bodies, judged with
  the SAME contexts, after uploading each staged blob they name
  (`{file, sha256}`: cubin, seed, expected) from the bytes the sweep's own
  exports staged (`kbox_client._recording_staged_blobs`), every one of
  them, memo or not (the worker names only the first it missed); a server
  that no longer takes staged cubins (run's caps heal) gets each cubin
  inline from the same bytes. The recorder keeps at most 512 MiB of bytes
  (`_RECORD_MAX_BYTES`); past it a blob is kept as its sha, and a restage
  that needs it errors the group in words. A blob whose
  bytes the sweep did not stage errors the group. An item over
  256 KiB inline (or refused `item_too_large`) is exported again with its
  cubin staged by reference on the boundary, as run's dispatch stages it.
- A compare sweep's exports read back what a compare run reads back (the
  `_judge_ctx` seam `run.SWEEP_COMPARE_SEAM`): no single-run 10-value head
  shrink, which made a pair within tolerance read tail-unverified.
- The export (run {dry_run: "submit"}, and so every sweep point) refuses
  what a run refuses before it dispatches: an imported kernel with no
  captured launch (`imported_needs_launch`) or an unbound tensor map. Only a
  preview dry run goes on past them. A client's export also refuses an
  `sm_side` fill (`export_needs_sm_side`), because the map is measured on the
  GPU and checked against the chip that ran, which a handed-off item cannot
  do. A sweep does both: its first export that needs the map measures it
  (run's `apply_sm_side`, one probe or the chip's cached map), and every point
  and both compare sides ship that same map with its chip (`measured_on`). A
  point whose dispatch landed on another chip measures that chip's map in its
  own container before the first launch, and the map is cached under that chip
  (docs/LAUNCH_PLAN.md §1.6). A row that ran on another chip without doing so
  (a KernelBox older than `measured_on`) is an `error` row whose why starts
  `sm_side_wrong_chip` (run runs again on such a result), after which the GPU
  type's hint points at the chip the row landed on when that chip's map is
  cached, and is dropped otherwise, so the next sweep measures the chip it
  lands on. A compare point's two sides must have read one map on one chip: a
  reference that read another map than its candidate makes the point an `error`
  row. A map measured in place becomes the point's buffer bytes, so its judges
  hash the map the kernel read. bench_pair does the same for its two sides: one
  map for both, and a pair whose sides read different maps, or that ran on
  another chip without measuring in place, is refused with
  `sm_side_wrong_chip`.
- The export seams the sweep uses (`_judge_ctx`, `_reference_side`) open
  only on `run.SWEEP_SEAM`, an object no JSON body carries: a client's
  run {dry_run: "submit"} never reaches them. The patch reported is the
  one the export resolved (an inline-SASS build promotes p0).
- `compare: true` adds each point's launch on the reference build: the
  original build (patch 0) by default, which needs a swept `patch_id`,
  exported through run's compare gate (never promoted to an active
  inline-SASS apply); `ref: "ref"` (the pinned reference) or `ref:
  "v_..."` (a saved state, through the run's `version_id` export, which
  refuses another signature). A reference whose cubin is the swept
  build's own refuses `sweep_reference_is_candidate`: a comparison with
  itself is none. The two sides alternate A B / B A over the points. Both
  sides' GPU types count for `sweep_mixed_gpus`. A point whose items do
  not fit one dispatch even alone (a compare pair over the readback
  budget) is `refused` with `dispatch_too_large` and is never sent.
- A request's `points` is bound by the plan's `max_points` too.
- The legacy `gpu_held_ms` sums `duration_s - queue_wait_s` across dispatches.
  That wall time includes placement by Modal and server work after KernelBox
  admission. `queue_ms` sums KernelBox admission waits. `elapsed_ms` covers
  the whole call, including exports. None of these measures the bill.
- Read `batch_timing` for the total across all items, including timing
  references. `container_ms` sums the GPU containers' call durations once per
  invocation. `boot_ms` covers startup separately. `gpu_active_ms` measures
  launches and kernel work inside the call. Worker phases such as `seed_ms`,
  `run_ms` and `readback_ms` include work on the host, and
  `bench_overhead_ms` is the timing loop's own cost. These clocks overlap. A missing clock
  stays unknown. See [KernelBox's usage log](../../kernelbox/docs/USAGE_LOG.md)
  to account for idle time.
- `sol` takes run's `{bytes, flops, peak, gbps}` (`sol_ops.check_request`),
  except that `bytes` and `flops` may also be a dims expression
  (`"12*n"`), worked out at each point's resolved dims, so a point whose
  expression cannot be worked out refuses the sweep before it runs. Each
  timed row gets `bytes`, `gbps` (and `tflops`) and the roof's `roof_pct`,
  from run's own `sol_ops.sol_block`, and the reply echoes `sol`.
- With compare, each point is also judged by run's own PAIR verdict
  (`run.judge_run_pair`: `compare_outputs` over the two sides and
  `acceptance.evaluate` with the pinned reference's predicate): two sides
  each within the expectation but not of each other fail, as a compare
  run fails them. A predicate that needs tier-2 evidence (`max_ulp`)
  gets numscope's, computed as a compare run computes it. Run's
  `compare_capture_off` gate holds too: a compare sweep refuses a point
  whose output is read back 0 (it would drop out of the pair verdict).
  So does `probe_under_pin`: under a pinned predicate a compare sweep
  refuses each point of a plan with probes (the pin judges every buffer
  the kernel writes, and a probe is never verified).
  A pair's two results must name one GPU uuid, a non-empty string (two
  that differ error the point; a missing or non-string one leaves it
  unverified, with no speedup), a median
  must be a positive finite time (else the point errors), and dispatches
  that answered from several boards feed no score.
- **Every result is read by run's own code**: each dispatch goes through
  `mcp_exec.decode_results` (the same function `run_cubin_batch_mcp`
  uses: `result_to_runresult`'s identity, seed and launch echo checks,
  readback, the batch's seed agreement), and each point's verdict is
  `run.judge_run_result`: run's side payload, `expected_verdict`
  (host-judged bf16/packed outputs included), `run_outcome.outcome` and
  `timing_verdict.timing_block`. The export hands that context back
  (`_judge_ctx`). An expected output the worker left uncompared is in
  run's verdict as not compared, and the verdict is unknown (`run` gets
  the same fix).
- A point's state, from run's outcome: `pass` (pass or identical),
  `fail` (fail or differ), `unverified` (anything else: no expected
  output, unknown, incomplete; also a pass whose timing the worker
  withheld), `refused`, `error` (it did not run, or run's reader refused
  the result). A reference that errs or fails errors the point; an
  unverified reference leaves it unverified; neither gives a speedup.
  With compare, a side that ran cleanly with no expected values (run's
  outcome `ran`) is judged by the pair verdict, as a compare run judges
  it: when both sides' outputs agree the point is `pass` with
  `judged_by: "pair"` and a speedup, and when they disagree it takes the
  pair's state (`fail`, or `unverified` for an unknown or windowed
  verdict) with a `why` that names the comparison. When only one side
  was checked against `[expected]`, the point passes only if the pair
  passes as well. A reference that ran cleanly never replaces the
  candidate's own reason: when the candidate errs or is unverified on
  its own, its `why` stands.
  A `refused` or `error` row (and an unverified one) carries `why`: one
  line, the code and its words (at most 200 characters), in the reply and
  in `sweep_get`. The aggregate's `state` is `pass` only when every point
  passed; any `fail`/`refused`/`error` makes it `fail`; otherwise
  unverified points make it `unverified`. It counts each state and names
  the `worst` point (the first failed one, else the slowest). With
  compare, `score` is `{geomean_speedup, timed_points, worst}` ONLY when
  every point passed, verified, with both sides timed (unrounded times);
  otherwise `score` is null and `score_why` lists why.
- The reply keeps `limit` rows (default 16, at most 64); the whole
  record is `<workdir>/<name>/sweeps/<sweep_id>.json`, paged by
  `sweep_get {name, sweep_id, offset, limit}` (`sweep_not_found`), which
  opens the record one component at a time through directory file
  descriptors with `O_NOFOLLOW`: nothing can be swapped for a link. Every page
  carries `gpus`, the boards of all the sweep's rows (each row's own `gpu`).
- Other refusal codes: `sweep_empty` (no plan, a plan with no points,
  `plan: false`), `shape_not_found` (a `points` entry the plan does not
  have), `plan_not_found` (a named plan that is not there), `no_boundary`
  (no KernelBox boundary configured), `no_reference` (`ref: "ref"` with
  none pinned).

**Kernels and a reference row** ([PLAN_DEFINES.md](PLAN_DEFINES.md) §6 has the
reply field by field):

- `sweep {name, functions: [k1, k2, ...]}` runs several kernels of the
  artifact's one build in one sweep, each at its own plan's points, so the
  one-cubin rule (`sweep_mixed_builds`) still holds. Give `function` or
  `functions`, not both. `points` keeps, for each kernel, the names its own
  sweep names (its `[sweep]` points, else its `[shapes]`, else `base`), so a
  kernel never gains a row its sweep does not name, such as the `base` shape a
  plan with generated points keeps. A name no kernel's sweep names refuses
  `shape_not_found`, even when it is a shape of some plan. With one kernel,
  `points` names any shape of its plan.
- `reference: {function?, point?}` names the row every other row is compared
  with (default: the first kernel's default point). Its items go out first, so
  it shares the first dispatch with every row that fits. Each other row carries
  `vs_ref {speedup, outputs, same_board, why}`: the reference time over the
  row's, given only for one board, the same inputs and the same bench method
  (another size is a scaling study, not a speedup), and `outputs` by run's own
  `same_as` rule over the worker's whole-buffer digests (`same`, `differ`, or
  `not_compared` with the rule's why). It is independent of `compare` and `ref`, which still compare
  each point with another build.
- Every reply carries `axes`, `gpus` (8-hex board uuids) and each row's
  `function`, `at` and `gpu`; a reply with a reference also has `reference`.
  `sweep_get {reference}` judges a stored sweep against another of its rows
  from the record alone, with no GPU run.
- A point timed with `bench.span` ([LAUNCH_PLAN.md](LAUNCH_PLAN.md) "Span timing") keeps its
  span beside its event time: the row's `span` (`median_us`, `min_us`, `cv`, `iters`,
  `ctas`, `entry_spread_us`, `tick_ns`, or `withheld` with why, also when the row's time
  was withheld), and a compare's `ref_span` for the reference side. A point with a pre-phase (`bench.pre`) is timed after it, so its span is the
  kernel's own time from that start state.
- A sweep whose points set a `[sass_defines]` value (PLAN_DEFINES.md §5.2) has a
  `sass.<NAME>` axis. Its values are the define's own text, the immediate the
  plan's check wrote (`"16"` for a TOML `0x10`), ordered by the number each
  stands for, so `"4"` comes before `"16"`, with null last for a row whose plan
  has no `[sass_defines]` table. Each row's `at` holds the same text. The rows
  stay in the plan's order. The compare with the reference never reads that
  text: dims and times stay numbers, and a SASS value is no input, so rows that
  differ only by one have the same inputs and get a speedup.

**On the page**: the Execution pane's Sweep tab (`webui/sweeppane.js` and `webui/sweepgrid.js`) lists the artifact's kernels and their plans' points, sends `sweep` with `bench: true`,
the kernels ticked, the points switched on (named only when a chip is off, so with every chip on each kernel runs
its own plan's sweep; beside others each chip that is on names the kernels that will run it, and a kernel none of
the points on runs is shown as running nothing), a reference row and a compare, and
shows the aggregate and the rows as
the reply gives them: a column per axis, each row's `vs_ref` against the reference row, and a grid when two or more
axes vary. Any row can become the reference through `sweep_get {reference}`, and "Show more" pages the rest with
the same reference.

The tab also lists the artifact's earlier sweeps through `sweep_list` and opens any of them
through `sweep_get` as a fresh sweep shows, reopens after a reload the last sweep it showed of each kernel, takes a
reference row from another stored sweep through `sweep_get {reference: {sweep_id, function, point}}`, says beside
Run sweep when the list is at or over the cap and under a sweep what its write removed, holds a press past the 256
rows the serve runs, and draws a chart of time against one axis with the reference marked.

**Past sweeps, and a reference from another sweep** (the serve side of the Sweep tab's history):

- Every sweep's record is kept under the artifact name it ran as, so a sweep the page runs on the working build
  is stored, listed and opened under that build's `_live` twin (`saxpy_live`), the name the page swept with. A
  rebuild, a checkout or a save of the same name leaves `sweeps/` alone, so sweeps from before a C++ edit stay
  beside the ones after it. A record has schema `sweep@2`, which adds `version_id` to `sweep@1`: the saved version whose
  frozen cubin is the record's `cubin_sha256`, as a capture names the version it measured
  (`run/records.py:version_of_build`), or null when no saved version holds those bytes. Every reader takes
  `sweep@1` too, whose `version_id` reads as null.
- `sweep_list {name, function?, limit?, before?}` lists an artifact's stored sweeps newest first by the record file's
  mtime, `limit` at a time (default 20, at most 50), and costs no GPU run. It looks only at regular files named
  exactly `sw_<16 hex>.json`, never a symlink, a directory or any other name, and reads only the records of the page
  it returns, each at most 8 MiB, through the same `O_NOFOLLOW` directory descriptors as `sweep_get`. `function` keeps
  the sweeps that ran that kernel. `before` is the `next` of the page before, a sweep id; a `before` that is no longer
  stored refuses `sweep_not_found`. The reply is `{ok, name, sweeps, next, cap, count, at_cap, over_cap, capped,
  prunes}`, where each entry is `{sweep_id, t, functions, points, rows_total, plan {name, hash8}, patch_id,
  cubin_sha256, version_id, gpu_type, dispatches, aggregate, compare?, reference {function, point, time_us} | null,
  axes, judgeable, why?}`. A folder that cannot be read refuses 503 `sweeps_unreadable`. `points` counts the points,
  `axes` holds the axes' keys only, and `judgeable` is false, with a `why`, when the rows that ran keep no basis (a
  record from before rows kept one) or none ran cleanly. A field an older record lacks reads as null. A record that
  cannot be read is listed as `{sweep_id, t: null, unreadable: true}`, never refused, and is left out under a
  `function` filter, since its kernels are unknown. An artifact with no sweeps lists none. With `function`, a list
  parses at most max(50, limit × 3) records. When that bound stops the scan, `next` is the last record it parsed, even
  under an empty page, so a page never claims the history has no more matches. `next` is null only when no record past
  the page matches. An entry's `t` is null when no date can name it (1e300). A record nested too deeply to parse is
  listed as unreadable.
- `sweep_get {name, sweep_id, reference: {sweep_id, function?, point?}}` judges every row of one stored sweep against
  a row of another stored sweep of the same artifact, read from that artifact's `sweeps/` only, with no GPU run and no
  compile. The reference's `sweep_id` is checked against the same pattern before any path is built, its row is picked
  as within a sweep (the first kernel's default point unless named), and a reference record that is missing or
  unreadable refuses 404 `sweep_not_found`, naming it. The rules are the ones within one sweep, with two additions.
  Every row has `vs_ref.same_dispatch: false`, because the two rows ran in different dispatches. `same_dispatch`
  appears only on rows judged against another sweep, where it is always false; a row without it was judged against a
  row of its own sweep (when those two ran in different dispatches of that sweep, its `why` says so). The reply's
  `reference` carries `note`: 'The reference row is from another sweep (another dispatch), so times on the shared box
  may have drifted between the two.' On the same board a row keeps its speedup. A row's `why` names only what differs
  for that row: a different build, such as 'a different build (patch 2) from the reference (no SASS patch)' or, after
  a rebuild, 'a different build (cubin 1a2b3c4d, no SASS patch) from the reference (cubin 5e6f7a8b, no SASS patch)'.
  It never names a sweep id, a time or a fill. When either row has an input filled on the GPU at run time, a row
  judged against another sweep gets `speedup: null`, and its `why` says 'table is an input filled on the GPU at run
  time, so its bytes cannot be shown to match the reference's across two sweeps'. Within one sweep nothing changes.
  The reply's `reference` also carries `sweep_id, t, patch_id, cubin_sha256, version_id, plan, gpu_type`, and its `next`
  keeps the reference sweep. A `sweep_get` without `reference.sweep_id`, or with the sweep's own id there, answers
  byte for byte as a sweep without a reference answers.
- Each artifact keeps its newest 200 sweeps, all its kernels together (`sweep_ops.SWEEPS_KEPT`). A sweep opens its
  `sweeps/` folder, takes its `flock` with `LOCK_NB` within 5 s (`STORE_LOCK_WAIT_S`), checks that the path still
  names that open folder (and opens it again once if not), and under the lock counts, writes its record through the
  folder's fd (a temp file made O_EXCL, fsynced and renamed within it), counts again and prunes. A lock it cannot get,
  or a folder moved twice, leaves the sweep ok with its rows, `stored: false`, `sweep_id: null` and a `store_note` in
  plain words. The first write that finds 200 or fewer creates `.cap200` (O_EXCL) holding exactly `cap200 v1
  marked_at_count=<n>`; only that regular file marks the folder, and anything else at that name (or a line left short
  by a crash) leaves it unmarked and untouched. In a marked folder a write removes the oldest regular files down to
  200, so a folder a failed prune left over 200 heals on the next write; that write's reply carries `pruned: N` and
  `pruned_note`. An unmarked folder over 200 is from before the cap and keeps every record; a folder from before v3
  that drops to 200 or fewer gets marked from then on, and records moved back into it by hand can then be pruned,
  which is accepted. `sweep_list` says `capped` (a valid mark) and `prunes` (the next sweep removes a record: capped
  at 200 or more, or unmarked at exactly 200). A count that fails, or a failed removal other than a record already
  gone, is `prune_error`; the sweep is still stored. A reference to a removed sweep gets the 404. On a personal studio
  the sweeps are the person's, in their own workdir.

**Named plans** (S1):
`plans/<fn>@<name>.toml` (or `.py`), for example `@timing` with
`fast: "mix"` fills and `@check` with exact fills. The plain
`plans/<fn>.toml` is the plan named `main`. A project target's are
`<pid>.plans/<tid>/<fn>@<name>.toml`.

- A name is 1-64 of `[A-Za-z0-9_-]`, matched whole (a trailing newline
  refuses; `copy_from` reads the name as sent). `@` never appears in a function's
  file stem (`plan_names.plan_stem` sanitizes it away), so a file name
  splits back into function and plan without guessing.
- The plan ops (`plan` read/save/`copy_from`, `plan_eval`,
  `plan_generate`, `plan_convert`, `plan_trust`) take `plan_name`; absent
  or `"main"` is `<fn>.toml`. The header ops do not: a header module
  belongs to the plan directory, and each plan file names its own.
- `copy_from: "<fn>@<name>"` copies a named plan (`"<fn>"` stays the main
  one), so `plan {name, function, plan_name: "timing", copy_from: "<fn>",
  source: "[args]\nx = { fill = \"rand\", n = \"n\", fast = \"mix\" }\n"}`
  makes `@timing` from `main` (`fast` is a key of each fill; a source's
  `[args]` merges over the copy entry by entry). The other way round,
  `fast = false` draws the full stream a correctness reference may need.
- The plan read reports `plan_name` and `plans`: every plan of the
  function, `main` first, `{name, format, path, evaluated, hash8}`.
- `run {plan: "timing"}` picks one; `plan: {project, target, name}` picks
  a project target's. Every verb that layers a plan takes it (run,
  profile, ktime, sass_trace, the CUDA trace, ref_compare, the preview,
  project_run, project_trace). A project-built artifact with no plan of
  its own inherits its target's plan of that name, as it inherits `main`.
- A named plan that is not there refuses `plan_not_found` (§0's code),
  with the file it looked for and how to make it.
- Each named plan keeps its own `resolved.json`, `inputs.h5`, evaluation
  lock, staleness, header check, trust grant and fill-rule stamp: they
  all key on the file stem, which carries the name. Switching plans needs
  no new evaluation.
- The reply says `launch_plan: {name, hash8, shape}` on every verb that
  layered a plan (`run.launch_plan_reply`; project_run, project_trace and
  ref_compare too), plus `project` and `target` when the plan is a project
  subject's (named, or inherited by a project build). The key is not
  `plan`, because the plan_only replies of ktime and sass_trace already
  use `plan` for the instrumentation plan. A phased build's early-run
  result is handed to a collect only when its `launch_plan` equals what
  the collect would layer now (name, text hash, shape, subject), resolved
  by the symbol the early run ran (a phase-A build may rename it); no plan
  on either side also matches. The subject comes from the same lookup
  that found the plan. The run row's `plan` and the manifest's `plan`
  carry `name`, `hash8` and `shape`; the run and ktime briefs say `plan:
  {name, hash8, shape}`.

**Picking a point** (S2):

- `shape: "big"` on run, profile, ktime, sass_trace, the CUDA trace,
  ref_compare, the preview, project_run and project_trace runs one point
  of the selected plan. It is the evaluation job's `shape` key, so
  `plan_eval.select_shape` and the one resolver size everything from it:
  counts, `read_back`, geometry, scalars, fill parameters and digests,
  and a python plan's `run()` expected values.
- The plan's default point is the plan's own evaluation. Every other
  point is evaluated into its own cache beside the plan,
  `<stem>+<shape>.resolved.json` and `.inputs.h5` (`+`, like `@`, never
  appears in a stem). The cache is keyed by the plan name (the stem), the
  plan text's hash, the header module's hash, the shape and the fill
  rules. Unlike the plan's own evaluation, a point whose fill
  rules are not today's is re-evaluated, because a cache is derived and
  re-evaluating it moves its bytes and expected values together. The
  cache is not store-versioned: it is derived from versioned files.
- A run evaluates a missing or stale point in place, as it does the plan
  (`plan_evaluated` names the shape), under the plan's evaluation lock;
  a request that waited for the lock reads the plan text again before it
  trusts a point another holder wrote. A hermetic caller (the preview, a
  dry run) never does: it answers `plan_pending` with the shape.
  `plan_eval {..., shape}` evaluates a point on purpose.
- An unknown shape refuses `shape_not_found` with the plan's `shapes`.
  The same code covers a `shape` with no plan under it (no plan
  file, a plan without `[shapes]`, `plan: false`), with `shapes: []`: in
  each case the request named a point that does not exist.
- A request `dims` still refuses on a plan-layer run (`dims_needs_plan`).
- `sweep {name, function, plan?, points?}` (S3) runs them all, as one
  batch dispatch. It returns one verdict row per point and an aggregate.

### Editing a sweep from the page (`sweep_plan_edit`)

The Sweep tab's "Edit sweep" form (webui/sweepedit.js) changes a kernel's `points`, `product` axes and
`max_points` through one op, `sweep_plan_edit` (serve/sweep_plan_edit.py). The plan text stays the one truth:
the op stores nothing else. `draw` is shown and kept as it is written.

- **Where the edit goes.** In the plan file `<workdir>/<name>/plans/<stem>.toml` when that file sets a `[sweep]`
  key, when it is a named plan (whose edit must not reach the main plan and the other named plans through the
  block they share), or when neither it nor the kernel's `#plan` block sets one. In the kernel's own
  `#plan` block in its one `<name>.cu` when the block sets a `[sweep]` key and the plan file sets none, or when
  the block is the kernel's whole plan (no plan file). When the file and the block both set sweep keys, the
  file is edited, because it wins key by key, and the reply says so (`where_words`, `block_sweep`).
- **The request's sweep.** `sweep` is `{points?, product?, max_points?}`: a key left out stays as its text is,
  and null removes it. `product` is a patch of the generated axes, `{axis: [values] | null}`: an axis left out
  keeps its text byte for byte (an `inf`, a `-0.0`, a `9007199254740993` or a `1e16` included), null removes an
  axis, a new axis goes after the last, an empty patch changes nothing, and a product left with no axis goes. A
  value sent exactly as it is written changes nothing either. When the plan file is edited and sets no product
  of its own while the block does, the patch is made on the block's product, because the file's product
  replaces the block's whole.
- **The text editor** is a line editor for the `[sweep]` table alone (`edit_sweep`). It finds TOML statements
  with a small lexer that knows strings, comments and brackets, replaces only the lines of the keys it changes
  (a value over several lines is replaced whole, and an inline comment after it is kept), changes only the
  touched axes inside a `product = { ... }` table, adds a missing key
  after the table's last key and a missing table at the end of the text (a block's TOML ends before its `*/`),
  removes a key sent as null, drops the header of a table left with no key (a comment after it stays, on its
  own line), and keeps CRLF lines CRLF. It never
  renders the plan again. A sweep written as a top-level value, a `[sweep.product]` table or dotted
  `product.n` keys refuse `sweep_edit_layout` rather than being rewritten. A value the edit would replace or
  remove that has comments inside it (a multi-line array with a comment on one of its lines) refuses
  `sweep_edit_comments_inside`, because the edit would drop them: the person changes it in the plan text, or
  removes those comments first.
- **Checks before anything is written.** The edited text is parsed back (`tomllib`, and for a block
  `plan_eval.block_state`, the path a build parses a block with) and must equal the plan with exactly the asked
  `[sweep]` values and every other key as it was, else `sweep_edit_mismatch`. For a block, the edited `.cu` must
  also scan to the same blocks and kernels, only the lines past the block moved, and a block the edit would
  leave with no key refuses `sweep_edit_emptied`, because an empty block is no plan and ends the stack of the
  blocks below it (the person deletes such a block in the source editor). The edited plan's sweep is
  then worked out as an evaluation does it (the file over the blocks, then `expand_sweep`): an unknown point
  refuses `shape_not_found`, a sweep that would not run `sweep_edit_invalid`, and a text over `MAX_SOURCE_BYTES`
  `sweep_edit_too_big`. A block value holding `*/` (which would end the comment) or a CUDA Explorer token such as
  `__sass__` or `__mark__` (which makes every build rewrite the source, even from inside a comment) refuses
  `sweep_edit_bad_value`.
- **The preview** (no `save`) writes nothing. It answers `where`, `where_words`, `base_sha256` (the sha256 of
  the whole text it read: the plan file, or the whole `.cu`), `sweep_before`, `sweep_after`, `changed` and the
  `diff` rows (`same`, `del`, `add`, with two lines of context and the file's own line numbers). For a block it
  also answers `version_id`, `lines_moved` (`{after_line, by}` when the block grows or shrinks and lines follow
  it), `also_applies_to` (the other kernels the same block governs) and `overridden_by_file`.
- **A save** (`save: true` with the preview's `base_sha256`) first compares that sha256 with every text on
  disk the preview can have read (the kernel's `<name>.cu` and its plan file), before any refusal of the
  kernel's state, so a text that changed since the preview always refuses `plan_changed` and never, say,
  `unbuilt_source`. It then works the edit out again from the text on disk and refuses `plan_changed` when its
  own target's text moved. A plan file is saved under its evaluation lock through
  `plan_files.install_and_evaluate`, and a plan that does not evaluate is refused unsaved (`plan_broken`). A
  block is saved by one rebuild through `recompile`, recorded as a build (`exptree.recorded_build`), with
  `expect_version` (the preview's `version_id` when the request sends it, so a build of another version
  meanwhile refuses `subject_moved`) and the seam `_expect_saved_sha256`, which
  `recompile_prepare.prepare_build` checks after its write gate (`_saved_work_moved`): a `.cu` edited while the
  save waited, a tree or an inline-SASS twin saved beside it meanwhile, and a forced unroll set meanwhile that
  would rewrite the edited text all stop the build before it writes. Only recompile's own retry after a stop for
  room (`_stopped_for_room`) may find the edited text already on disk, and only as the very file its first
  attempt wrote (`file_identity` against the note in `_saved_write`): a save made since, even of the original
  text back, refuses the retry.
  The check and the write are two steps, so an editor that writes the file without the build lock in the
  moment between them is still overwritten, as with `recompile`'s own `_settings_only` check. An agent with its
  own copy of a person's kernel is sent to the copy (`use_your_copy`), and a checkout that never finished stops a
  save (`checkout_ops.GATED_OPS`). A build that fails after it wrote puts the saved `.cu` back, because a build
  leaves its text on disk and the page's editor still holds the old one. Only the very file that build wrote is
  put back: `prepare_build` notes it as it writes it, under the build lock (the seam `_saved_write`: device,
  inode, mtime and size, all four checked against the written file's own fstat), and the put-back, under the lock
  again, needs that same file still holding the written text. So an edit since and another build's write, even
  of the same text, stay (`source_put_back: false`), and a failure on any path after the write (a stop, a memo
  replay that failed, a retry refused because a tree or a forced unroll was saved between recompile's two
  attempts) puts the source back. A request refused before the build wrote (`subject_moved`) leaves the disk
  alone. A rewrite in place of the very same bytes within one mtime tick would pass for the build's own file,
  which costs nothing but that identical text. One rare failure leaves the build record and the saved `.cu`
  disagreeing, so the form refuses `unbuilt_source` until the next build: a build whose version
  could not be saved (`version_not_saved`) is put back while its record already names the edited text.
- **What the disk holds after a failed save.** The disk is reported only for what the save itself did. A
  refusal before the op hands the edited text to the build (`plan_changed` from the first check, a `.cu` gone
  or turned into a link, `unbuilt_source`, any lookup refusal, every plan-file save) carries no disk fields,
  because the save cannot have written anything, and its words say nothing was written. Once the text has gone
  to the build, every reply that is not a success says what the kernel's `.cu` holds now, so the page never
  guesses: `disk_holds` is `before` (the text the preview read), `edit` (the edited text) or `other`, and with
  `edit` or `other` the reply carries that exact text as `source_on_disk`. The file is read as the op reads it
  for an edit (`nofollow.read_regular`), so a link is never followed: when the file is a link, gone, not a
  regular file, unreadable, over the 8 MiB a request body may carry (`validate._MAX_BODY`) or not UTF-8, the
  reply says `other` with `source_on_disk_why` in words and no text. `source_put_back` stays. The page reloads the save's own kernel and puts `source_on_disk` in its editor
  as an unbuilt change (webui/sweepedit.js).
- **A good save's words** name the block's lines in the saved text (`where_words`), which a growing or
  shrinking block moves.
- **The block is the last build's.** The serve reads a block from the last build's sidecar, so the op first
  checks that the saved `.cu` is the text that build recorded (its tree record's sha256 and `posted_sha256`) and
  that the block is at the sidecar's lines with its text, and runs `recompile_prepare._saved_source_changed`
  (a tree saved since, an inline-SASS twin), else `unbuilt_source`. A kernel whose build settings force loop
  unrolling refuses `sweep_edit_rewritten`, because that rewrite would change lines outside the block. A Python plan
  (`sweep_edit_python`), a project's plan (`sweep_edit_project`), a twin (`sweep_edit_twin`), a tree source
  (`sweep_edit_tree`), a block in an included file (`sweep_edit_included`), an inline-SASS or unrolled rewrite
  of the source (`sweep_edit_rewritten`) and a build with no source record (`sweep_edit_unverified`) are
  refused by name. There is no force key.
- **Registration.** A worker op in the exec tier, not hermetic. `admission.BUILD_OPS` and `TEACHING_OPS` list
  it and `admission.builds` counts every save as a build, because the front cannot tell which save rebuilds: a
  save reserves and waits as the kernel's builds do, and only a save that rewrote the compile record teaches its
  size. A preview is a light action. The fork gate (`fair_forks.op_demand`) charges every save as a recompile
  (`pipeline.COMPILE_WAVE_JOBS`) and a preview one CPU, from the request alone: the dispatcher asks while it
  holds the request's lanes, so it never works out where the save goes (a function lookup can run `c++filt`).
  `usage.grows` counts a save, so a full workspace refuses it
  (`space_full`), and `op_runner.RECOMPILED_OPS` lists the op, so an in-file save's build refreshes the serve's
  source and cubin caches as a recompile does. `history_merge.BUILD_OPS` does not list it, because its rebuild is recorded as a
  `recompile` event, which merges as any build does. A preview reads (`kernel_marks.READS`, `agent_copy._writes`).
  The page door takes `name`, `function`, `sweep`, `base_sha256`, `version_id` and `save` only, so a public
  serve edits the main plan. It is an MCP tool off the default menu: an agent edits a plan with `plan {source}`.

## 2. Everything follows the point

A point is evaluated from scratch: `select_shape`, then `resolve_state`.
The rule is that no value is left over from another size. Each of these
is computed for the chosen point:

| what | follows the point by |
|---|---|
| buffer counts, `read_back`, scalars | dims expressions |
| grid, block, smem, cluster | dims expressions and shape overrides |
| fill parameters (`cols`, `pool`, `group`, `shape`, ...) | `_fill_exprs` |
| `expected` / reference | python `run()` per point; toml: `[shapes.<name>.expected]` over `[expected]` by name, and `{<dim>}` / `{shape}` in an h5 reference's `h5` and `dataset` |
| readback windows | `readback` (and each `[readback]` entry) is an int or a dims expression |
| SOL bytes/flops | `[task.sol]` expressions |
| fill digests, h5 bindings | recomputed per point; an input h5 binding's `h5` and `dataset` take `{<dim>}` / `{shape}` |

These refuse, naming the point and the value, rather than run something
else:

- An h5-bound input or h5 `expected` reference whose dataset does not
  hold exactly the point's count: the evaluation refuses
  `h5_count_mismatch`, naming the point, file, dataset and both sizes,
  for every shape at save (the other-shapes check). A file the evaluation
  cannot see yet is left to the run: a plan's h5 bindings reach the run
  with `exact: true`, and `run._load_h5_seed` refuses a dataset of any
  other size with the same code instead of zero-padding it (a file
  rewritten after the evaluation). A python plan's `run(inputs)` refuses a
  short dataset too. A request's h5 binding over a plan layer is exact
  as well (the point sized the buffer), whether or not the plan has an
  input layer of its own, and `exact: false` there refuses in words
  (`run.plan_exact_input`); one with no plan keeps the old zero-padding
  unless it says `exact: true`. A plan-local h5 name (a basename beside
  the plan) is chosen by the name, never by its target's existence, so a
  link out of the read roots refuses the same way whether its target
  exists or not. An expected reference is
  always exact. Every size refusal at run time says
  `h5_count_mismatch`.
- In a plan with `[shapes]`, an h5 binding (or an h5 expected reference
  for an output) must state its count (`n = "n"`): without one it is not
  sized by the point, and the evaluation refuses `h5_count_unstated`.
- The h5 dataset walk (`h5x.find_h5_dataset`) follows a soft link
  through its own gated walk, so a soft link whose path runs through an
  external link refuses instead of reaching another file. A `.` in a
  soft link's target is dropped; a `..` refuses.
- The `[task.check] reference` (a python function) does
  not run in the serve for a TOML plan: that would run user code outside
  the python plan's trust gate. A TOML point's reference is its own
  `expected` (per-shape table or a `{shape}` / `{<dim>}` h5 reference);
  climb keeps running the task reference.
- A python plan whose `run()` ignores `dims` and returns arrays of
  another size. This refuses: "expected for 'out' has 64 elements
  but the buffer holds 128".
- A request `args` count or scalar for a swept buffer or scalar. The size
  must come from the point.
- A buffer sized by `num_sms`, which a plan with shapes refuses.
- A point over the run caps ([RUN_CAPS.md](RUN_CAPS.md)). It refuses; it is never
  dropped. A sweep's denominator is the declared point list. A refused
  point is a failed point, never a skipped one.

