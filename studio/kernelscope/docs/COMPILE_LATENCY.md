# Compile latency: where the edit loop's time goes, and what hides it

An edit in CUDA Explorer goes through a build, an identity proof and often a GPU run before the person
sees a result. This page describes the mechanisms that take time off that path: the early run, the early
view that paints like the verified one, the slice reads for one function, the tail after the build, and
the optional GPU boot beside a Run's build. The build's two phases and the dependency scan are described
in [LIVE_LOOP.md](LIVE_LOOP.md), and how ops share the serve in [CONCURRENCY.md](CONCURRENCY.md).

Every reply carries its own timings, so a claim about latency can be checked on the build in front of
you: a phase-A reply has `phase_a_stages`, an upgrade reply has `eager` and `upgrade_wait_ms`, and every
host `nvcc` reports `nvcc:preproc`, `nvcc:cicc` and `nvcc:ptxas` rows in the stage ledger.

## The early run

With `run` or `time` armed, the page sends the `/api/sassrun` body it would post after the reply along
with `/api/recompile`, as `early_run`. The run then starts when the original cubin compiles, about 0.2 s
into a small build, instead of after the phase-A reply and a second round trip (`serve/early_run.py`).

The original cubin's compile thread hands its bytes over, and the serve snapshots them and marks the
action against the build's proof token (`phased.mark_action`), which is minted before phase B starts. The
snapshot reaches the run op as an `EarlyCubin` object, which no HTTP body can spell, and the result is
filed as `.early_run.<token>.json`. The phase-A reply carries the result when it is already there, and
otherwise the page collects it with `sassrun {phase_a, early_run_token}`.

Those bytes are unproven, so the run must be voidable:

- A failed proof does not void the run by itself, because the run executed the original program, and
  every outcome of salvage ends on that program. The mark records the code image that ran (`code_sha`,
  the hash of the non-debug sections), and the upgrade voids only a result whose image differs from the
  persisted cubin's. An unknown image fails closed.
- The run's id is minted when it runs, and its record and bench row wait beside the artifact until the
  upgrade lands. A passing proof stores them under the new version id, and a failed or superseded one
  stores nothing (`serve/phase_a_runs.py`, `recompile_persist._settle_phase_a_runs`).
- A press that collects the early run after the upgrade landed gets its result only when the run ran
  the bytes or the code image of the artifact of record (`run/gates.py:_early_result_deliverable`).
  Otherwise it is refused `phase_a_gone`, and the page sends the run again.

No early run goes for a source with `__sass__` or `__clk__` blocks, a manual verify mode, a project build,
or a serve with no execution boundary.

## The early view paints like the verified one

The early parts view computes every SASS-pane layer (control words, bytes in flight, blocks, liveness,
def-use, the register map, the latency model) the way the verified build does, because those layers
depend only on the split cubin on screen, not on the proof (`pipeline._parts_view_artifact`). The
verified build adopts them from the code-image memo instead of computing them again. The view reads the
same rows as the verified build and runs the same project-first inline re-attribution, so inlined code
does not paint as a library row early and as the kernel's line once verified. When the view asks for a
disassembly pass the verify wave is still running, `nvtools.nvdisasm_raw` makes the second caller wait for
the running pass instead of starting a copy.

That makes two savings possible, each decided per build:

- **The upgrade adopts the verdict in place** when nothing the panes draw changed. The serve compares the
  verified artifact with the early view over the pane keys and stamps the upgrade reply
  `panes_unchanged: true`. The page then swaps the artifact object and repaints only the badge, the
  partial-state class, the active-SASS provenance and the reference strip (`app.js:adoptVerdict`), with a
  full reload on any doubt. The page's upgrade asks for `panes_if_changed`, so a reply with
  `panes_unchanged: true` leaves those panes out of `artifact_json`, names them in
  `artifact_json_omits`, and lists the artifact's keys in order in `artifact_keys`. The page fills them
  from the view it holds (`app.js:withHeldPanes`), or reads the artifact when that view is not on screen.
  A megakernel's panes can be tens of MB of JSON, which the page would otherwise parse twice.
- **A page that shows one function reads only that function's slice.** The phase-A request's
  `fast_sections` (with `fast_function`) cuts the view to those sections and names the rest in
  `partial.sections_omitted`, where phase A's first view holds that function alone. The page's
  `build_watch` hold sends `views=0`, so it hears only the verdict and the end, or `views=announce` on a
  cold build, which says a view landed without sending its bytes, so the page reads its function's slice
  through `GET /api/artifact_slice` (`serve/build_watch.py`). A phase-A reply's `build_watch: 2` says the
  serve understands both. With `inline_artifact`, `inline_slice: {function, sections}` makes a build or
  upgrade answer with `artifact_slice` instead of `artifact_json`, and phase A with `fast_slice` instead
  of `fast_view`. When the cut cannot be made, `artifact_slice_error` (or `fast_slice_error`) says why and
  the page reads the slice itself. With `panes_if_changed` too, an unchanged upgrade leaves out of
  `artifact_slice` what the first view already holds and names it in `artifact_slice_omits`, and the page
  fills it from the slice on screen only when that slice is this build's (`app.js:withHeldSlice`).

## The tail after the build

The work after the verdict is kept off the paint path:

- the build reply carries its own version row (`version_row`: the descriptor it appended and the aliases
  it moved), and the page patches its catalog in place instead of reading the whole catalog;
- the selector fills from the reply's inline index at once, and the subjects and catalog refreshes run
  after the paint;
- no `patches` probe goes while the early view is on screen, because the serve refuses it until the
  upgrade;
- `/api/subjects` is warmed at serve start and from the idle loop, so the first builds after a restart do
  not pay the cold fill.

## The GPU boot beside a Run's build (off by default)

A Run on a Modal GPU with no warm container waits, after its build, for Modal to place a container,
restore it and start it. On B300 that cold start measured about 5.9 s (placement about 1.0 s, restore
about 1.0 s, and about 2.3 s of start-up), and on L4 placement and restore alone took several seconds,
with longer waits when Modal is short of L4s. ktime and the traces already ask for their GPU while they
build (`ktime/preboot.py`, KernelBox's `gpu_warm` action `boot`). With `KSCOPE_RUN_PREBOOT=1`, a Run's
build does the same through `serve/run_preboot.py`, which reuses that boot and its rules. It is off by
default, because the boot spends the owner's money even when the build fails, and turning it on is the
owner's call.

### When the boot goes

The serve can boot early only when it knows a Run will follow, so the request arms one:

- `early_run` on a phased recompile (above). It boots only when the build will really start that early
  run (`run_preboot._early_run_starts`) and the kernel's last build had a compile longer than the cold
  start (`run_preboot.COLD_START_S`, read from `serve/compile_cost.py:last_s`), because the early run
  starts as soon as the original cubin compiles and its boot would hide only that compile. A kernel with
  no compile record boots nothing, and only a serve that a front tells a box level writes that record.
- `run_follows: {function, gpu_type}` on a recompile or a project build, where the page sends the Run
  itself after the reply (`webui/livebuild.js:runFollows`). The page sends it where no Run can ride the
  build: a project build, and a source with `__sass__` blocks. An agent may send it too.

The page arms a Run when its "then" step is run or time, or when a Run press started the build. A bare
edit arms nothing, and neither does a profile, which runs on a single-use container, or a page on the
person's own GPU.

The boot goes when the compile begins, after the build memo found no proven build to replay and after a
heavy build got room to start (`serve/recompile.py`). The Run cannot come before the compile ends, so a
later boot hides less, and an earlier one would boot for a memo replay, which compiles nothing.

The boot goes to the GPU the Run will go to, resolved through the run op's own layers
(`run_preboot.run_gpu_type`, `serve/project2.py:follows_run_layers`): the GPU `run_follows` names, else
the GPU the target's plan pins, else the project's GPU, and for a non-project Run the kernel's launch
record and finally the GPU whose arch loads the build's arch. It boots nothing when the GPU cannot be
resolved as the Run will resolve it: a Run with no function, a plan that still needs evaluating, a
refusal, no GPU for the arch, a Run on several GPUs, or a launch the Run's own geometry check
(`launch_geometry`) will refuse. That check is the only part of the Run's validation the boot repeats, so
a Run that passes it and then fails its own validation has paid for one boot.

ktime's rules all hold: a Modal boundary only, the trusted posture only (an untrusted Run gets a
single-use container), a named GPU type, every failure silent, and `KTIME_GPU_PREBOOT=0` turns every boot
off, this one included. The boot reads the boundary's `gpu_warm_boot` capability from the cached probe
only (`_caps_peek`), so a build never waits for a cold probe, and a cold cache boots nothing.

### What it costs

The idle window is KernelBox's `KBOX_TRUSTED_GPU_IDLE_S`, 5 s by default, which the owner can change
(`gpu_keep_warm_s`). After the window the container asks Modal to stop, which takes effect 2 to 15 s
later; the GPU catalog's cost line counts 8.5 s (`IDLE_STOP_DELAY_S`), and KernelBox's spend cap reserves
the window plus 35 s per dispatch (`studio/kernelbox/python/kernelbox/_gpu_warm.py:STOP_LAG_S`). Modal does not bill the wait for
placement, but it bills the restore and the start-up.

So a boot whose build lasts d seconds bills about max(d, 4.3) + 12.5 s on B300, at least about 17 s, and
about max(d, 11.3) + 8.5 s on L4, give or take about 6.5 s for the spread of the stop. That is the cost of
a boot whose build fails or whose Run never comes. A long build renews the boot with empty inputs, which
move the end of the same container's window rather than adding windows, up to the hold of about 60 s.

The cost that matters most is not measured. The pool runs one input per container, so when the Run's
own input reaches the pool while the boot's input still waits for its container, Modal may start a second
container for it, which bills about as much as a boot whose build failed. That happens whenever the build
is shorter than the cold start, which is why an `early_run` boots only for a kernel whose last compile
outlasted it.

With the switch on, a Run's own send also keeps to its deadline more strictly, because the boot's stamp
goes as `rsi_core.mcp.call`'s `before_send`, and a call with a `before_send` checks its deadline before
the stamp and before the request. A Run that waited out its deadline in a queue then fails as a timeout
where it would otherwise have gone late.

### What it gains

A cold Run saves the smaller of two times: the time from the boot to the Run's dispatch, and the cold
start. A Run that finds a warm container gains nothing, and the boot then only renews its window. The
largest gains are on a page CUDA edit of a project kernel, where the build itself (a median of about 2 s
in one sample of page builds) runs beside the boot, and on a CUDA edit of a kernel with `__sass__` blocks,
where the boot lasts through phase B and the patch. A scratch kernel's early run starts after only the
original compile, and a `__sass__` edit inside the block is a memo replay, so neither boots.

### Limits

- A person's own process on a personal serve never sees the switch, because it is among the environment
  names that stay out of that process.
- An agent build that the MCP tool lands in two steps stops the boot at phase A's reply unless its source
  has `__sass__` or `__clk__` blocks, so its container is likely gone before the agent's `run`.
- A kernel whose Run names no function boots nothing, and an `early_run` on a serve that no front tells a
  box level never boots.
- When a kernel already has a plans folder and the build removes or edits a `#plan` block, the boot reads
  the build's blocks while the early run reads the last committed ones, so the two can go to different
  pools. This must be fixed before the switch is turned on for early runs.
