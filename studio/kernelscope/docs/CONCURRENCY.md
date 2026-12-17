# Serve concurrency: lanes, the RW gate, and /api/cancel

The serve once held one lock across every compile, trace and run, so a
four-minute split and verify blocked a two-second compile of a different
kernel. This page describes what replaced that lock, and which invariants
each piece protects. The edit loop's API is in [LIVE_LOOP.md](LIVE_LOOP.md).

## The model in one paragraph

Ops serialize **per artifact** ("lane"), not server-wide. Each lane owns
one warm worker subprocess. `op_lock` is now a reader/writer gate: every
op holds it **shared** for its whole run; only the idle loop's picker
warm-up takes it **exclusive**. A bounded
semaphore (`KSCOPE_MAX_PARALLEL_OPS`, default 3) caps how many lanes run
at once, because each warm worker costs 2-3 GB, and `KSCOPE_PERSON_OPS` (default 2) more slots
are kept for signed people: a caller whose gateway or door signature verified, whatever program sends it, so a
script that signs in with a gateway's one login counts too. `POST /api/cancel
{"name": ...}` interrupts a lane. A worker op's reads (`_Operation.serve_read`:
the undo list, run lists, the History forest, a reference read, a scoped
H5 listing, and an `h5_meta`, `h5_slice`, `h5_stats`, `h5_diff` or `h5_accuracy` whose
every file is a local .h5 file, never a .pt file or a suite folder, and for the last three only
while their files hold at most 16 MiB together, because a whole-dataset read holds several copies
of its arrays at once, and a plan read of a kernel's saved main TOML plan, its files at most
1 MiB together, `plan_ops.serve_read_subject`) take no lane: they run in the
serve process under the shared gate, so a page never waits for a build or a worker spawn to read.
No H5 read pages a run's buffers home itself: a run file whose full buffers are still on KernelBox
waits for the serve's background fetch (`serve/h5_fetch.py`). `ktime_marks`
and `sass_pipes` by name are serve reads too, except that a cold parse of a big
artifact runs on the kernel's worker when that worker is up and idle and a
capacity slot is free, because the parse holds the interpreter lock and would stop
every other request (`dispatch.py:DispatchMixin._parse_on_warm_lane`).
The SASS pane's own `sass_pipe` ask of the base listing it shows (patch 0 with the generation of the build the
kernel holds now, the JSON form with only the pane's keys, `op_reads.pipe_page_read`) is a serve read as well. So
the bank column does not queue behind a plan read or a build on the kernel's lane, which on a 9,636-row kernel
refused it after 60 s, except in the cases below that go back to the lane. A cold parse of a big artifact
is placed as every page read's is (`parses_artifact`): on the kernel's worker when it can take it at once, else
here, where the pane's own `sass_pane` read shares it. An artifact whose parse the serve would not keep (over
64 MiB, `artifact_parse._KEEP_MAX_BYTES`) keeps the lane, since nothing could share it. A listing longer than the
serve's prime takes (16,384 rows, `pipe_ops._PRIME_ROWS`) goes back to the lane once it is read. The ask joins a
computation of the same answer when one is running, most often the prime's, and runs at most one model of its own
at a time (`_SERVE_MODEL`). A second one queues for that slot, and its wait for the slot and any join it then
makes share one `_JOIN_S` (120 s), after which it goes to the lane. Every other form keeps the lane: a stale
generation, a patch's rows, a window, a section, a scope, several warps, and the text, rows and TSV forms.
A plan read that needs more than the saved files keeps the worker: a missing plan's default
comes from the kernel's signature, a python plan's read looks at its header module and trust, a
named plan's reply reads every plan of its function, and a project's plan, a twin, an imported
kernel and a lesson's kernel read more documents. The dispatcher decides by stats alone and parses
nothing. The read then holds the plan's evaluation lock (`<stem>.eval.lock`) shared without
waiting, so the files it reads are one save's, and checks every fact again under it. It reads no
other plan and no import record, because their writers hold other locks or none: it lists the
plan directory and looks for an import marker before and after it reads, and its reply lists the
main plan alone. It requires the function to be exactly a launchable entry's symbol, read from a
cubin of at most 16 MiB and a symbol table of at most 4,096 entries, as the worker's first rule
takes it. When a save or evaluation holds the lock, or anything else moved, it hands the request
back to its lane (`op_reads.hand_back`), where the worker answers it as before. A cancel by name
that comes while the read is in the serve finds it running and unstoppable, so a request handed
back afterwards still runs on its lane. A preview queued for a capacity slot holds its kernel's
lane, so before this the page's plan read waited for every slot to free.

## Why a lane is safe

Two ops on different artifacts share only files that already have
interprocess locks:

- index merges (`recompile_persist.merge_json_index` → `cli._locked_json_index`, fcntl),
- the per-name build flock (`buildlock.build_lock`),
- per-artifact ledgers (`bench_ledger.json.lock`, `launch_spec.json.lock`),
- the per-plan evaluation flock (`<stem>.eval.lock` beside the plan,
  `plan_files.eval_lock`).  A plan is shared across lanes: a save or
  `/api/plan_eval` of a project plan runs in the misc lane, a GPU verb
  that finds the plan's evaluation stale evaluates it in its own artifact
  or project lane, and a ktime check evaluates a stale toml plan on the
  artifact's `#check` lane, beside its main lane ([LAUNCH_PLAN.md](LAUNCH_PLAN.md),
  "Stale evaluations"). A save, `plan_eval` or another write of the plan
  holds `<stem>.eval.want.lock` shared while it waits for that flock, and
  a check that holds it gives way at its next checkpoint. A run,
  a GPU verb and a check never announce a wait that way.

The design already promised "two servers on one data dir" — the lane
model just uses that promise inside one server.

A save and a build of one kernel are ordered by a lock of their own.
A watched save (`/api/watch/sync`) must never wait for a compile, so it takes
no build lock. It holds the kernel's family shared and, for its check, rename
and re-check alone, the kernel's source lock (`items.heads.source_lock`, the
file `.<kernel>.sourcelock` beside the build lock). The lock is re-entrant
within a thread and takes several kernels in sorted order.

A build holds the source lock only at these moments, never across a compile:

- its write of the working source: one source, or a tree's materialize,
  together with a settings-only rebuild's check after the write gate;
- the inline-SASS pre-pass's put-back, once for every file of the unit, after
  every rewrite is computed, refusing with every file of the build that moved;
- the park of a phased build, while it checks its stamps and reads the
  pending marker's record;
- the check at the head of `persist_artifact` (and, for a phase B upgrade,
  just before its verdict is announced), which also reads the build record's
  digests and the working source's sha;
- the digest of the tree that the posted tree keeps as `written`.

The build stamps each file it writes with its device, inode, mtime and size
(`serve/source_stamps.py`) and checks the stamps at the moments above. A
stamp that moved refuses the build with `saved_during_build`: the save stays,
and the build keeps nothing of its own. A save renames a new inode into place,
so even a save of the same bytes refuses; that is intended, because it also
catches an undo back to the build's text. A refusal that comes after the
build's write gate stopped a parked phased build retires that build's upgrade
(`recompile_phased.retire_upgrade`), since nothing can land it any more. The
refusal names every file that moved in `files`, and the first in `file`.

The page rebuilds on its own after a lost phase B, posting the text phase A
built, and it cannot see a file it does not watch. So the park keeps the
phase-A build's stamps in its pending marker (`source_stamps` in
`.upgrade_pending.json`: the project root or the single source's directory,
and four integers for each relpath under it, because the gates read the
marker on every op). The rebuild carries `_fallback_of`, the phase-A upgrade
token, to `recompile` or `project_build`. Under the source lock, before the
write gate and again with the write, the serve checks that every file still
holds its phase-A stamp (`source_stamps.fallback_refusal`). A file that moved
refuses with `saved_during_build`. A marker that is gone, names another token
or keeps no stamps refuses with `fallback_unverified`, because nothing then
proves a file was not saved. Either way nothing is written. When the marker
still names that token and no build of this process holds it, the refusal
also retires the upgrade, or its gate would stand until another build lands.
A fallback whose compile the front stopped for room after it wrote its files
is built again without `_fallback_of`, under the stamps of its own write
(`source_stamps.unless_saved`), so that build does not take its own write for
a save, and a save since still refuses.
A lost upgrade's own reply (`upgrade_lost`, `tree_superseded`) keeps the
marker, so that the fallback can still name the saved files. Rarely, a
fallback answers `fallback_unverified` although nothing was saved, for example
when its marker went for another reason first; that costs one press of Build,
and it is accepted.

The other writers of a kernel's working source take the source lock for their
check-and-write too: the tutorial reset's put-back
(`reset_ops._rebuild_shipped`), which writes only over the text its own
recompile wrote, and which, when a later step fails after a save landed, stops
with `saved_during_build` rather than check out the previous state over it.
The stamps it reads are every build's of the op, each path by the last build
that wrote it, so the `<name>__ref` twin a recompile builds after its commit
does not hide the main source's. Its checkout runs inside
`source_stamps.unless_saved`, so the checkout's own
build checks the reset's stamps with its write and refuses a save that landed
after the reset let the lock go; and a trace's materialize of a missing project tree
(`project2.py`). A checkout writes through the build itself.

A read that runs in the serve (`serve_read`) holds no lane, so it may land
between two writes of one save, for example a new vindex beside the previous
xindex. It never sees half a file: the views and project documents are
replaced whole (temp file, then `os.replace`), and an item appears whole by one
rename. The page reads again after the save's reply (the
`UNDO_OPS` hook, History's refresh), so the pair it shows is the save's.

A lane is also worker **affinity**: a parked phased build
(`serve/phased.py`) is process-local, so `recompile_upgrade` must land in
the process whose thread runs that build. Routing by artifact name
guarantees it. Project ops route by the derived per-target artifact name
when the target is known, else by project id.

The dispatcher resolves a request's kernel families and takes their OS leases once.
A lane worker adopts duplicates of those same open file descriptions and uses the
admitted names without resolving them again. The descriptor handoff also lets a
phase B helper retain that admission after the request replies, until its final
write ends. A set of names alone cannot protect that continuation from deletion.

One lane is shared by every artifact: `@sassdump`, the SASS editor's plain
dumps ([SASS_EDIT.md](SASS_EDIT.md), "Opening the editor"). A dump writes nothing and
stamps the bytes it read, and the apply re-checks that stamp on the
artifact's lane, so it needs no serialization with that artifact's other
ops, and a warm shared worker spares every kernel a cold one. A dump takes
whichever of `@sassdump` and its artifact's lane it can lock first
(`_acquire_first_lane`), so one slow dump never delays another kernel's.
The count cap (`KSCOPE_MAX_WORKERS`) sizes per-kernel workers and neither
counts nor evicts it; the byte budget and the idle reap do, and the budget
counts every worker's descendants (its `sass serve`, nvdisasm, cuda-edit).
`/api/cancel {"name"}` reaches that kernel's dump there
(`LiveServer.cancel_shared_dump`). After a dump it served, the dispatcher
sends one internal `sass_edit_warm` op to the artifact's lane: in the
background, once per worker, only when it finds the lane free, holding
nothing while it looks.

Two more lanes are shared: `@guest0` and `@guest1`, a visitor's compile-only
builds (`serve/guest_build.py`). A
build takes whichever it can lock first (`_acquire_first_lane`), waits at most
`dispatch.GUEST_WAIT_S` (5 s) for one, and then answers 503 `guest_busy`;
dispatch answers a build of the very same content from its memo before it
takes either. Their workers serve visitors' builds one at a time, each forked
from the zygote ahead of its first build, and live at most an hour: the
maintenance loop renews an idle one at 55 minutes, one a turn, and no build
starts on one at 58 (`worker_pool.tend_guest_lanes`, `_usable`). The serve
removes a retired worker's scratch root (`guest_build.remove_scratch`), and
what such a worker sends the serve is JSON, never a pickle (`serve/guests.py`
`WorkerEnd` and `ServeEnd`). The count cap
neither counts nor evicts these lanes' workers.

### The two files a target build shares with the whole project

A build of one target writes two files that belong to the project, not to
the target. Both must MERGE, or two builds on two lanes lose each other's
work. Target lanes are on by default, and
`KSCOPE_PROJECT_TARGET_LANES=0` turns them off.

| file | writer | how it stays safe |
|---|---|---|
| the project document | `project2._write_back_files` → `_op_project_save` | the save pins the `updated_ns` the build read (`expect_updated_ns`). If the document moved, the write-back re-reads it and judges every posted file again, then saves again. |
| the project index | `project2_store._save_pindex` | the caller names the target ids it owns; only those keys are overlaid onto a fresh read under the index's fcntl lock. `_save_pindex_scan` does the same one level down, for the `scan` field alone. |

Re-judging is the point, not a formality. Two targets that edit two
different files both land. Two targets that edit the SAME file still
refuse the loser and name the file — never clobber, exactly as under one
lock.

A new project-wide writer in a target op needs the same treatment. Ask
what the op writes, not what it is named.

## What each lock protects

| lock | who holds it | protects |
|---|---|---|
| lane lock | one op on that artifact | the artifact's workdir, patch stack, parked build |
| `_lanes_lock` | every run transition and every reader of `busy`, a run's state or a lane's `worker`; held for a few field updates, never across I/O | the lane runs (below) and the lane-to-worker map |
| `op_lock` shared | every op, whole run | lets the idle loop know when NOTHING runs |
| `op_lock` exclusive | the idle loop's picker warm-up | whole-tree state writes + view re-renders |
| `_active_ops` semaphore | dispatch | memory: bounded live workers |
| `settings_lock` | the settings saves (`update_settings`, `save_keep_warm`), across the settings file's cross-process lock and its write; the keep-warm pool's reads and push records, some under `gpu_warm_lock`; `arch_from_catalog` as it takes a cold serve's GPU arch, also from a worker spawn under its lane lock (an op's spawn also holds `op_lock` shared and the op's other lane locks); no holder takes a lane lock, `_lanes_lock` or `op_lock` under it | the live settings, the saves' and pushes' records (`_saves`, `_pool_pushed_by`), and the serve's arch with its fallback mark |
| `<stem>.eval.lock` (fcntl) | every evaluation of one plan: save, `plan_eval`, generate/convert writes, a GPU verb's or a ktime check's in-place evaluation (a check waits for it at most 20 s and does not evaluate without it); a failed checkout's restore of `plans/` does not take it yet | the plan's `resolved.json` + `inputs.h5` pair: two evaluations never interleave their writes, and a verb that waited uses the other's result instead of evaluating again |

Writer priority note: a waiting writer stops new readers, so the
periodic idle loop first bails out when `op_lock.readers > 0`.

## History consistency without the global lock

Every record is an immutable item published by one rename, and each
kernel's heads change under the heads lock, so
no reader sees another lane's half-written record and no global lock is
needed. The old store's idle source capture, which took the gate exclusively,
went with that store.

## Lane runs: one state record per op

Every op that takes lanes has ONE run record (`_LaneRun` in
`serve/lanes.py`). It is the `busy` record of every lane the op holds,
so `GET /api/status`, the busy 409 and `/api/cancel` all read the same
object. Its state changes in one function, `LiveServer._run_move`, under
`_lanes_lock`. Every reader of a lane's `busy`, of a run's state and of a
lane's `worker` reads under that same lock. Nothing slow happens under
it: spawning, sending, receiving, killing and sweeping all run outside
the lock, before or after the transition that decides them.

A dispatch registers its run before its first wait (the server gate,
taken in slices so a cancel is seen; then a `preempt` of the previous
build's verify, which a cancelled request skips; then its lanes):
`queued`,
on no lane, in the server's run register (`LiveServer._runs`). The first
lane it takes makes it `admitted`, and each later one joins it (`hold`),
so a lane a request holds is always busy with its run. A cancel during
the wait for its lanes or for a capacity slot stops it there, and it
lets its lanes go (the run ends first). Every answer the dispatcher
gives before the op's job (a busy refusal, a gate refusal, a client
gone, an internal error) is itself a move (`decide`): a cancel that won
first is what the op answers instead. The run ends after `_run_op` returns, before the
history tail. The SASS editor's warm-up
(`sass_edit_warm`) registers its run the same way; the idle-lane phase-B
stop registers one straight into `cancelling` ("/api/cancel" below). A
direct `_run_op` call with no run (tests, probes) gets a private run that
no lane shows and no cancel can reach.

### States

| state | what is true | the lane's worker |
|---|---|---|
| `queued` | the request waits for its lanes and holds none; only the run register (and scope `blocking`) finds it | — |
| `admitted` | the op holds its lanes; no job is at a worker. The capacity wait, the phase gate, the history read, and the gap between the deferred-proof collect and the op's own job | untouched |
| `starting` | a job is being prepared: the ktime budget checked, a worker reused or spawned. Nothing is sent | the op may spawn one; it is the lane's warm worker |
| `running` | the job is committed to `run.worker` (sent, or being sent). A canceller that claims the worker kills it once the send has returned (`run.send_done`), so the worker it kills is one the job reached; or once the send has been blocked for the cancel's `grace` (at least 1 s): a worker that does not read its pipe is not a warm worker to keep, and only the kill unblocks the send | owned by the run |
| `finishing` | the op decided its own outcome: a result arrived, the worker died, the hard timeout or the ktime deadline fired, the job pipe broke, or `_run_op` raised. The op cleans up (kill, sweep, retire) before it answers | owned by the op |
| `stopping` | a human's cancel of a running `recompile_upgrade` job, or of a running phased `recompile` job, asked its build to stop at a checkpoint. Nothing is decided yet: the job's own answer decides (the op's `decide`), or the canceller escalates to a kill | still the job's |
| `cancelling` | a cancel decided first. It claimed the worker and is killing it and sweeping its compiles | claimed by the canceller |
| `cancelled` | the cancel's cleanup is over, or there was nothing to clean | never reached by the job, or gone |
| `done` | the run ended; `busy` is cleared on every lane it held | — |

### Transitions

```
             hold             job              send
  queued ────────► admitted ────────► starting ───────► running
     ▲                  │                 │  result, worker died, hard timeout,
     │                  │ ktime deadline, │  ktime deadline, broken pipe,
     │                  │ exception       │  exception
     │  prelude job     ▼                 ▼
     └─── ends ───── finishing ◄──────────┘
                        │
                        │ run ends (the op answers)
                        ▼
                      done ◄──── run ends ──── cancelled

  cancel in queued ───────────────────────► cancelled   it stops before any lane
  cancel in admitted ─────────────────────► cancelled   nothing ran
  cancel in starting ─────────────────────► cancelled   the job is never sent;
                                                        a worker it spawned stays warm
  cancel in running ───► cancelling ──────► cancelled   the canceller kills the worker,
                          (worker claimed)    cleaned   sweeps its PTX groups, then
                                                        sets `cleaned`
  a human's cancel of a running recompile_upgrade
  or phased recompile job ─────────────────────────────► stopping
                                                        its build is asked to stop
     stopping ── the job answers: a stopped build ─────► cancelled   (cooperative)
              ── the job answers: a prelude finished ──► cancelled   (the op stops
                                                                      before its job)
              ── the job answers otherwise, or dies,
                 or times out ─────────────────────────► finishing   (its answer stands)
              ── refused, no build, no answer in time ─► cancelling  (escalate: kill)
  cancel in finishing, prelude job ───────► cancelled   the op stops before its own job
  cancel in finishing, the op's own job      (no move)  the op already has its answer
  cancel in cancelling or cancelled          (no move)  an earlier cancel decided
```

The same as a table. A pair not listed leaves the state as it is; the
caller reads the state it gets back and acts on that, never on an earlier
look.

| state | event | next | who, and what it does with the move |
|---|---|---|---|
| queued | `hold` | admitted | the dispatcher took its first lane; the lane's `busy` becomes the run. Anything else back (cancelled) and it lets the lane go |
| admitted | `hold` | admitted | a later lane joins the run |
| queued, admitted | `decide` | finishing | the dispatcher answers before any job (busy, gate refusal, client gone); anything else back and it answers as the cancel decided |
| admitted | `job` | starting | `_run_op` begins a job (a collect names its build's token); anything else back means "cancelled" |
| starting | `send` | running | `_run_op` just before the pipe send; else it answers cancelled, sends nothing, keeps the worker |
| starting | `decide` | finishing | `_run_op`: ktime deadline before the send, or an exception |
| running | `decide` | finishing | `_run_op`: result, EOF, hard timeout, broken pipe, exception. With `claim`, it takes the worker off the lane to discard it itself |
| finishing | `job_end` | admitted | a prelude job (the deferred-proof collect) ends; the op's own job stays in finishing |
| queued, admitted, starting | `cancel` | cancelled | the canceller; `cleaned` is set at once |
| running | `cancel` | cancelling | the canceller claims the worker in the same move |
| running | `stop` | stopping | a human's cancel of a `recompile_upgrade` job or a phased `recompile` job: nothing claimed, the build asked to stop |
| stopping | `decide` | cancelled or finishing | the op, on the job's own answer (above) |
| stopping | `escalate` | cancelling | the canceller, when the build refused or did not answer: it claims the worker and kills it |
| finishing (prelude job) | `cancel` | cancelled | the canceller |
| cancelling | `cleaned` | cancelled | the canceller, in a `finally`, after the kill and the sweep |
| any but cancelling | `end` | done | the dispatcher; `busy` cleared on every lane of the run. A job still `running` here (an exception that skipped `_run_op`'s own exit) has its worker claimed and killed first |

### One decision, two replies

A cancel and a completion race to ONE transition. Whichever takes
`_lanes_lock` first decides, and the other reads the decided state. Both
replies derive from it, so they always agree:

| decided first | the op answers | the cancel answers |
|---|---|---|
| a cancel in `admitted` or `starting` | 409 `{stage: "cancelled", killed: false}` | `cancelled` |
| a cancel in `running` | 409 `{stage: "cancelled", killed: true}`, only after the canceller's cleanup | `killed` (with the sweep's `killed_ptx_groups` / `kill_incomplete`) |
| a human's cancel of a running `recompile_upgrade` or phased `recompile` job whose build stops at a checkpoint | 409 `{stage: "cancelled", killed: false}`, the worker kept | `cooperative` |
| ...whose job answered on its own first (its build had finished) | its own result (the op's own job), or 409 `cancelled` before its own job (a prelude collect) | `idle` / `cancelled` |
| ...whose build refused, or no answer came in time | 409 `{stage: "cancelled", killed: true}` | `killed` |
| the op's result | its result | `idle` |
| the op's early return: ktime deadline, broken pipe, crash, hard timeout | its 504 or 500 | `idle` |

A second cancel of a run that is already cancelling or cancelled answers
the first cancel's mode with `already: true`. It stops nothing more. It
waits until the run has SETTLED, as the first cancel does
(`LiveServer._await_settled`): the first cancel's pending decision (a
cooperative stop, the idle-lane phase-B stop), its kill and sweep
(`cleaned`), and the job's own exit (`job_exited`: a worker the op claimed
and discarded, a retire). A `killed` reply comes after the kill, or says
`cleanup: "pending"`.

A cancel's HTTP reply waits for that at most 10 s
(`_CANCEL_REPLY_BOUND_S`). Past it the reply gives its decided mode with
`cleanup: "pending"` (the decision is made; only the cleanup is still
running), and the lane stays busy, showing "cleaning up after a cancel",
until the cleanup is over. A decision still pending past the bound (a
cooperative stop the build has not answered) is `stopping`.

A cooperative stop is a request, not a decision: the cancel's move puts
the run in `stopping`, so no one else decides while the stop is on its
way, and the job's own answer settles it. A build that stopped makes the
job answer `cancelled`; one that had finished makes it answer its result,
which then stands (a collect that committed says so, instead of a
"cancelled" over a commit). The stop names the build its job collects
(the upgrade token), so it never reaches a later build of the same
artifact on the warm worker; a build counts as stopped only when it
raised `BuildCancelled`. Refused, no background build, a control channel
that cannot answer, or no answer within `grace` + 2 s: the canceller
escalates to the kill. A build the channel says had finished gets until
the op's own deadline instead (below), because killing it then would cut
off the result it is publishing.

A phased `recompile` job is stopped the same way, but the stop names the
op itself rather than a phase B: the control channel's
`{"stop_op": <op nonce>}` reaches the op's own stop (`serve/op_stop.py`),
which the worker registers for every op it runs and which the dispatcher
marks as looked at (`cfg.op_stops`) only for a phased recompile
(`serve/op_stop.py:op_stops`). The stop cancels the build's `PhasedBuild`,
so the compilers of phase A and of the phase B beside it die by process
group within 50 ms, and the build's checkpoints (under the build lock,
after prepare, after phase A) answer `stage: "cancelled"` instead of
falling through to the plain build. The stop also kills the dependency
scans its prepare started: `nvcc -M` and the device-pass scan take it as
their cancel, and run in their own process group inside the worker's
session, so a worker kill, which freezes the whole session before it
sweeps, finds them. Before it answers, the build joins its phase B, those scans and any compile its phase A left running
when it answered a compile error at once, and its PTX temp goes as soon as
that compile ends, so no compiler and no file of it outlives the answer.
One that will not end makes the stop answer `running`
(`serve/op_stop.py:OpStop.cannot_stop`), and the canceller kills the
worker, whose session sweep takes what is left.

The build's last checkpoint is a commit, taken before the first byte it
publishes (the fast view and the park, a memo replay, or a compile error's
reply). Until then the parts views and the verdict that phase B publishes
are only kept on the build's entry (`hold_views`), even under the token an
early run sets before the park, and the park writes the newest view, so a
stopped build leaves the last build's fast view as it was. A stop after the
commit answers `finished` on the channel, and the build's own result
stands: the canceller waits for that answer until the op's own deadline
(`run.job_deadline`, plus 30 s) and kills the worker only past it, saying
so in both replies. A memo replay that declines with nothing written takes
its commit back (`serve/op_stop.py:OpStop.reopen`), so a stop that came in
between applies to the build it runs instead. While the build's early GPU
run is in flight, the stop is refused: the channel answers `running` at
once, so the canceller kills the worker without waiting out the grace, as
it did before cooperative stops, which also cuts the dispatch's client
side. An early run never starts once a stop was asked. A job that has not
begun in the worker when the stop arrives begins stopped.

### The lane is released only after cleanup

The dispatcher ends the run only once it has left `cancelling`: the op
thread waits on the run's `cleaned` event, which the canceller sets in a
`finally` once the worker is killed and the orphan sweep is done. The wait
has no bound of its own; the kill (two 3 s joins) and the sweep carry
theirs, and nothing proceeds with cleanup still running. While it waits,
the lane's `lanes.active` row says `state: "cancelling"` with the stage
"cleaning up after a cancel", the request's `lanes.pending` row says the
same, and a request for the lane queues. The op's own cleanups (the
timeout kill and sweep, a dead worker's sweep, the ktime retire,
`KERNELSCOPE_OP_FRESH`) run inside `_run_op` in `finishing`, so they end
before the release by construction.

### Workers

A lane's `worker` changes only under `_lanes_lock`.

**Stack dumps** (`op_worker.py:_arm_stack_dump`): `SIGUSR1` makes the serve or an op worker print every
thread's stack to stderr and carry on, once its main thread next runs Python. For a process stuck in native
code, `SIGUSR2` is faulthandler's native dump, which can crash a process whose threads come and go. The zygote arms neither, so either signal ends it.

**Every spawn is tracked.** `_ensure_worker` sets `lane["spawning"]` under
the lock before the process starts, and clears it (setting its `done`) on
every way out. The marker is refused once the serve is closing, and when
the op's run is no longer `starting` (a cancel decided first: nothing
starts). The shared dump lane's prewarm and its respawn spawn with no run
(a lane-lock holder's marker). A worker that started and was not installed
(the serve began closing, or an exception after the start) is killed by its
spawner before the marker clears. An artifact's or project's worker is
forked from the warm zygote when it is ready (`serve/zygote.py`), under the
same marker; the zygote itself starts outside `_lanes_lock`, and its loop
never takes a worker down when it ends. A zygote warm on an arch the serve
has left (a cold serve's sm_89 fallback, or a settings save that changed the
GPU) forks no more shared workers and retires once no worker or workflow
helper it forked is alive. The idle sweep (`_reap_pass`, before `take_idle`)
and `zygote_for`, before it starts the next one, decide under the zygote's
`_lock` and then `_lanes_lock`, and pass by a zygote that is forking, so no
fork is under way while they decide. The owner's zygote joins every thread
of its warm-up before it forks, so its scheduler prewarm reads no rows while
a bake of the fleet's row evidence (`rowrw-ev-*.sqlite`, 58 to 143 s after a
release) is pending, that is while the evidence is missing and no `.unbaked`
record refuses its bake. `zygote_for` bakes that evidence in a child of
the front for each zygote it starts, unless a bake is still running
(`start_row_evidence_bake`, because the fast-load sweep may remove the
evidence before a later zygote starts), and the child dies with the front.
It answers whether this front bakes, and `zygote_for` passes that answer to
the zygote (`skip_cold_rows`), so a zygote skips only rows its own front
bakes. The zygote reads the rows on its one thread before its first fork
once no bake is pending (`_read_skipped_rows`, about 0.5 s on that fork, with
row_rw's bake off, so the read never bakes), so every later worker inherits
the reader again, and a worker forked before then reads them in its own
prewarm. Every other zygote reads them at
warm-up: a person's serve's, whose front bakes nothing, every person's warm
template, and any zygote started outside `zygote_for`.

**A claim takes a worker off the lane**, and its claimant alone kills it:
- the canceller's move in `running` (or `escalate`);
- the op's own claim in `finishing`, and its retires;
- `_run_job_exit` and `_run_end` for a job left undecided;
- the idle reap (never a busy lane, nor a worker that still runs work for
  its person after its op's reply, such as a deferred inline-SASS verdict,
  a split refine or an early run: `serve/background_work.py` says how
  that work is counted and when the count stops protecting the worker);
- the shutdown;
- ghost release and the idle-lane phase-B stop.

So no worker is discarded twice. A worker with a job at it is moved only
through the run holding its lane, and a worker the job never reached is
never killed by a cancel. A worker already dead when it is retired is
swept like a killed one, on the orderly path too.

**The shutdown** (`_discard_worker`, called by `server_close`) is moves:
1. In ONE hold of `_lanes_lock` it sets `closing` and decides every live
   run by "shutdown": `cancel` (a running job's worker is claimed) or
   `escalate` out of `stopping`, and a prelude's `finishing` run (its op
   would go on to its own job) is cancelled too. From then on, every new
   run registers cancelled, no spawn goes through, and no worker is handed
   to an op.
2. It cleans up those claims (kill, sweep, `cleaned`) in parallel.
3. It waits for every run that may still touch a worker (`finishing`,
   `cancelling`; a cancelled run that had a job, to that job's exit) and
   for every spawn marker. A marker whose thread died is taken over and its
   process killed.
4. It retires every worker that no working run holds, under `_lanes_lock`
   alone. No lane lock is needed: after step 1 no op can take a worker, and
   a history tail that still holds a lane lock never touches the worker.
5. It repeats 3 and 4 until no lane has a worker or a marker.

6. A worker another path took off its lane (the idle reaper, a ghost
   release, a phase-B stop) is on no lane and in no run. Every installed
   worker stays registered (`_workers_live`) until its retire is over (a
   dead worker's orphan sweep included), and the shutdown waits for that,
   at most 15 s (`_SHUTDOWN_DETACHED_S`), then retires what nobody is
   retiring itself. The reaper does nothing once `closing` is
   set.

The op answers that the serve is shutting down.

### Jobs inside one run: the deferred-proof collect

A proof-dependent op on a build whose proof is pending in verify mode
"manual" collects that proof first (`_auto_verify_manual`). The collect
is a prelude job of the op's own run, on the lane the build parked in:

- When the op already holds that lane, the lane's `busy` is already its
  run and is left as it is: the collect never overwrites the op's record.
- Otherwise the collect takes that lane's lock and the run is attached to
  it (its `busy` too) for the collect only, then detached.

`run["lane"]` names the lane whose worker runs the current job, and a
status row names the job (`job: "recompile_upgrade"`) when it is not the
op. A cancel by either name finds the run: while the collect is
`starting` or `running` it is stopped like any job, and the op answers
409 `cancelled` instead of going on. A cancel just after the collect
ended (`finishing` of a prelude) still stops the op before its own job;
it answers once the collect's own exit is over (a worker it claimed
after an error is killed there first). 

On a person's serve the collect compiles that proof only when the personal
front let the op through as a build of the kernel
(`recompile_phased.proof_refusal`). Otherwise the collect answers 409
`build_unadmitted` before it takes the build's token, and the op answers
that 409 itself, having run nothing that needs the proof
(`phased.unadmitted_refusal`). An op that would answer pending, or stream to
the person's own GPU, before its collect runs answers that 409 instead of
its pending answer, or before its stream begins, when every build it waits
for is a manual build, the serve's own record holds the first of them
parked in a live worker, the front has not already let the op through as
that build, and the op is no run a restart handed over after its submit
(`dispatch.proof_unadmitted`). The front sends
an op whose first answer is that 409 once more as that build
(`people.py:_admit_as_build`), as it does a Verify's own collect, unless the
op's body was larger than it keeps (`people.PARSE_MAX_BYTES`). It sends an
op once more at most once, so an op that needs two kernels' proofs gets the
second kernel's 409, after the first kernel's proof was compiled. A
worker says on each collect's answer, a Verify's or one an op runs first,
whether it still holds the build (`op_worker.HOLDS_BUILD`), and the serve's
own record of parked builds takes the word of the worker that ran the
collect, when that is the worker that parked the build, as the answer
comes, before a cancel may answer for the collect (`op_runner._run_op`,
`worker_pool.note_phase_b`). So the record stops counting the build once a
collect has taken it, whatever that collect then answered, a cancelled one
included, and it keeps the build through a refusal before the take and
through a cancel that came before the collect was sent. The front ends the
room of a person's builds that outlast their replies once that record
counts no build left, except for an op its serve answered pending, whose
room holds while the serve's count of the runs it still works on keeps it
(`people.py:_end_lingering`).

### A pending run's follow job

A run sent with `wait_s` (an agent's `run`, the page's presses), which
may answer pending, is two jobs of one run. Every run takes its kernel's `artifact:<name>#run` slot
before the write lane (`lanes.lane_order`), and that slot is the one
pending run a kernel may have; every `#run` slot sorts before every other
lane, so a run of a twin takes its slot before its family root's write
lane. A `project_run` or `project_trace` takes the `#run` slot of each
target kernel it runs too, whatever `KSCOPE_PROJECT_TARGET_LANES` says, so
it never runs a kernel beside that kernel's own pending run. The submit runs in the lane worker on the
write lane: it prepares the launch, sends the batch, and when KernelBox's
first poll says the batch still waits, stores a snapshot of what it was
sent with (`serve/run_snapshots.py`, under `<work>/.run-snapshots/<name>/`)
and answers `submitted`. The snapshot keeps every h5 file under a kernel's
`plans/` or `runs/` that the run's inputs and expected arrays were read from
by a hard link, with the sha256 of each expected array the link holds. The
submit records it in the kernel's worker, and the finish checks it there as
it reads the array from the link (`run_follow._expected_from_snapshot`), so
nothing of the result is read live from the kernel, and an array written in
place under the link refuses the run, whatever its file's stat says. The
hashing has a cost, about 690 ms
for a 256 MiB linked array in one measurement, spent at the submit
in the kernel's worker before the pending reply, so the `submitted` answer
comes that much later and the kernel's write lane is held meanwhile, while
the serve process itself does none of it. Any other
file (another file system, or one elsewhere in a kernel's directory, where a
second name would move the kernel's names fingerprint) is kept by the arrays
the run read of it, never copied whole. The store sits beside the kernels' directories,
never in one: a kernel's directory is an include search directory, held by
its stat and its names, so a snapshot made there made the kernel's next
launch preview, `plan_eval` and source read preprocess and parse it again.
The size rule and the space report count only the volume returns a
snapshot keeps (`run_snapshots.returns_dirs`, as workspace work): the rest
of the store is two small pickles and links to files they count already. The dispatch then lets the write lane and the
capacity slot go and runs the follow job (`serve/run_follow.py`) in its own
thread, with no worker. The follow job polls the batch as the client that
sent it, holding only the snapshot's small follow record (`follow.pkl`: the
batch's id, deadline and digest and the items whose outputs nobody reads,
plain values). It waits for the GPU holding no capacity slot and no lane
but its kernel's `#run` slot. The run keeps that slot, its kernel families'
leases and its place in a release's drain until its dispatch ends.

Once the batch is back, the follow job learns the volume returns its finish
will read, each output's own and each head output's full buffer
(`outputs[].full.file`, which the run's .h5 is filled up with), and drops
those nobody reads. It never pages a return itself: paging decodes and
hashes every byte, about 1.65 ms of CPU a MiB holding the GIL, which the
serve's reads would wait behind. It tries the kernel's write lane and a
capacity slot at once, with the request's fair key and demand. When both are
free it decides the run and queues a short finish op on the lane
(`run_follow.op_sassrun_finish`), whose worker pages the returns as a run
that never split does. Otherwise the wait may outlast KernelBox's 300 s TTL
for the returns (`KBOX_RETURNS_TTL_S`), so a helper process of its own
(`serve/returns_pager.py`, run by `run_follow._page_aside`) pages each into
the snapshot (`returns/`, a 4 MiB chunk at a time to disk) and deletes it at
KernelBox. The serve's thread writes the helper its spec once and blocks
until it ends, polling nothing. A cancel kills the helper by its PID from
the cancel's own thread, the helper ends itself after 300 s of paging (the
returns' TTL), and it dies with the serve (`PR_SET_PDEATHSIG`), so no orphan
writes into a snapshot. A cancel kills the helper under the helper's own
lock, and the follow job reaps it under that lock once it has exited
(`run_follow._Helper`), so a cancel never signals a PID that was reaped and
may already belong to another process. A serve runs at most two helpers at
once (`run_follow.HELPERS`; one peaked at 58 MiB), and further runs wait
for a turn, first come, first served (`run_follow._take_helper_turn`). A
cancel ends the wait. Every half second (`run_follow.TURN_TRY_S`) a waiting
run tries its kernel's write lane and a slot without waiting, and once both
are free it stops waiting and starts its finish at once. So a run whose
kernel is idle never waits out two slow helpers while its returns' TTL runs
down (in one case, five runs behind two 200 s helpers lost their
returns). Then the follow job takes the write lane, in
arrival order as any op does, and then a slot, in the order the dispatch
takes them for every op, so no op ever waits for a slot the follow job
holds while the follow job waits for that op's lane. The finish takes one
arrival ticket (`run_pending.ARRIVAL`) when its result comes back and keeps
it for every try. It waits for the slot holding the lane for as long as an
op may wait for one (the serve's `lock_wait`, 60 s by default); past that it
lets the lane go, so the ops that came before it take their turns, and it
queues for the lane again with the same ticket, in the same place. So ops
that came after it never overtake it, however often its slot wait runs out.
The cost is that a later op of the kernel, its reads included, since they
take the write lane too, waits behind the finish for as long as the finish
waits for a slot, which is not how it waits behind other ops: another op
leaves the lane once its own `lock_wait` runs out, but the finish takes the
lane back after every slot wait. So while agents' builds hold the shared
slots, each later op of the kernel is refused once its own `lock_wait` runs
out, a person's read among them, though a slot is kept for people: the read
waits at the lane, which the finish holds, and never reaches that slot.
The finish runs in the lane's warm worker: it reads the snapshot's state,
decodes the results with the kept returns, writes the kept head buffers
into the run's .h5 before it publishes the file, so the serve's fetch
thread never looks for them at KernelBox, and judges and files them from
the snapshot alone (`run/execute.py:finish_dispatched`). So
the follow job's own thread does no per-run work beyond its polls, and
`KSCOPE_MAX_PARALLEL_OPS` bounds the finish as it bounds every op. The serve
process still does one per-run job after a run, as it does for every run on
`main`: its fetch thread (`serve/h5_fetch.py`) pages each head output's full
buffer that a published .h5 names into the file, decoding and hashing it
there. A return
the helper could not keep (a full disk, say) stays at KernelBox for the
finish to page. The finish op reports the returns it deleted at KernelBox,
which are those it paged, and the head buffers a .h5 it published names,
which the fetch thread pages, and every end of the run but a hand-over
drops the rest at KernelBox, each once: a cancel at any stage, the last
poll's included, a refusal, the finish's own included, or an exception. A
finish that gives no report (its op raised, or its worker died after it
published the run's .h5) leaves the follow job to look for the .h5 itself,
in the kernel's runs directory and, once the run is stored, in the run's
payload item, into which the finish moves it: if it was published, the
head buffers it still names stay at KernelBox for the fetch thread, and
only the other returns are dropped (`run_h5.pending_files`). A fetch
that publishes an upgrade of the stored .h5 meanwhile removes the
publication the lookup found, so a file gone when it is opened is read
again from the item's new publication. The follow
job then asks the fetch thread to look (`h5_fetch.look`), because the
op's reply names no .h5, and the thread looks after a reply only when it
names one. It asks the same whenever the finish op reported head buffers
it left for the fetch: a finish that raised after it published the .h5
still reports them, and its error reply names no .h5 either. A
resumed follow job deletes each kept return at KernelBox again, in case the
stopped serve's helper had not.

The batch always has an owner. The worker's journal file keeps naming it
until the dispatch has taken it over (`rsi_core.mcp.hand_off_run`, then
`taken_over`, under the same `_lanes_lock` as `run_follow.begin` records
it), so a worker killed in between has the batch cancelled or handed over
from its journal as before, and a shutdown, which sets `_closing` under that
lock, finds the batch either still the worker's or taken over and in the
serve's follow list, never half taken. A shutdown that began while the
submit was finishing stops the run at that same turn, and leaves the batch
to its one pass; a cancel its user made first stays theirs, and cancels the
batch. A follow job never sends a second batch: it sends a compare's side 0
along rather than standing in a kept one, a staged blob that expired during
the wait refuses the run rather than staging it again, and a timing whose
dither reference no remembered row matches has its times withheld, saying
so (`bench_dither.REASONS["follow"]`), rather than measure the dither
alone.

So while the run waits for a GPU:

- `plan_eval`, a rebuild, a launch change and every read of the kernel
  run at once. None of them reaches the run's result: it is filed under
  the version and cubin it was sent with, the remembered launch is
  written only if the store still holds what the run was sent with
  (`launch_spec.remember`'s `before`), and a bench ledger never files a
  run's rows twice. A plan change stands, and the reply's `plan_moved`
  names the plan the run used and the kernel's plan now.
- A second run of the kernel queues on `#run` and, after its lane wait,
  is refused busy with words naming the pending run and how to cancel it,
  and with `busy_run_id`, to the run's own principal only. A plain name's
  cancel reaches the waiting run only while the kernel's write lane is idle;
  while another op holds it (a build, the editor's automatic build) the
  name stops that op, as before follow jobs. So the busy refusals name both
  by their lane key (`artifact:<name>`, `artifact:<name>#run`) meanwhile.
- A cancel finds the run on `#run`, cancels its batch from the serve at
  once and files nothing. Any cancel but the shutdown's that decides a run
  in its follow job, at any stage of it, marks the run's pending row
  (`run_follow.NO_HAND_OVER`) as it decides, so a shutdown's pass that
  reads the row while the follow job still ends never hands the run over. The follow job waits KernelBox's long poll out
  (up to 15 s a poll, as a caller with no live progress), so the cancel
  does not wait for the poll's end (`run_follow.begin`'s `on_cancel`).
  A cancel that comes while the submit's answer is on its way back still
  stops the run: the move records it (`late_cancel`) and the follow job
  begins stopped, cancels its batch at once and is never handed over
  (`run_follow.NO_HAND_OVER`), though a shutdown came meanwhile. Once the
  follow job has its result and decided to file it, a cancel is too late:
  it answers that the run is being filed, and stops nothing. A page build with `preempt` leaves a run in its follow
  job alone: its result is the version it was sent with, and the build
  waits only for its short finish (see "Same-kernel preemption").
- The run stays in its dispatch, so a release's drain, the restart's
  hand-over and the personal front's stop see it as before. The
  hand-over stores the snapshot's path, and the next serve resumes
  straight into the follow job. A shutdown waits for a decided run's
  finish op; one that began after the decision but before the op had its
  worker stops the run as the shutdown's own, so a release's restart hands
  it over with its snapshot and kept returns, and the next serve files it.
  A worker that could not start for any other reason (a person's warm
  worker not to be had, say) refuses the run in that refusal's words, and
  its snapshot and returns go, as at any other refusal. KernelBox keeps a
  finished batch's result 600 s and none across its own restart, so a run
  resumed later than that is answered `killed_by_restart` in words that say
  so ( would keep the result in the snapshot).
  A finish removes the snapshot as its last step, so a follow job that finds the snapshot finishes again, though an
  earlier serve filed the run's row and stopped before its .h5, launch or
  ledger rows: every step is idempotent and the run keeps one row. One that
  finds the row filed and no snapshot answers done, without filing again.
  The follow record carries a schema number (`run_snapshots.SCHEMA`, bumped
  when the classes the state pickles or the follow record's keys change): a release that reads another
  refuses the snapshot before the wait and cancels the batch. Any other
  failure to read a handed-over snapshot, and any exception while its
  follow job collects or files it, answers the run `killed_by_restart`
  rather than raise, with its batch cancelled and its snapshot gone. A serve's start removes every snapshot no hand-over
  gave it.

A phase-A run or profile of the kernel waits for `#run` too, for as long as
a normal run holds it, up to its own lane wait (below). That is the page's
early run or profile of a build whose proof is still pending
(`phase_a: true`), or a plain run or profile in that window that the
verified gate lets go ahead (`KSCOPE_VERIFIED_GATE`), which the dispatch
makes a phase-A run (`dispatch._fast_run_convert`). A phase-A run takes the
slot instead of the kernel's write lane. The conversion usually comes before
the run picks its lanes, but a run that queued on its lanes before the build
published its marker is converted under the lanes it already holds, and
keeps them. A normal sassrun holds the slot from
taking its lanes to the end of its dispatch, so a phase-A run behind one
waits through the normal run's deferred-proof collect (its prelude in verify
mode "manual"), its follow job's GPU wait, and its finish's wait for the
write lane once the batch is back, which has no time limit. In verify mode
"full" the page's upgrade collect (`recompile_upgrade`) holds the write lane
through phase B, so a phase-A run behind an agent's pending run can wait
through phase B.

A page's Run or Profile press carries `wait_s`, so it waits for the slot up
to its op budget (see "Waiting for a lane"). A press on the person's own GPU waits up
to the serve's `lock_wait`, because the dispatch drops its `wait_s`. Either
way it is then refused busy. A press that gets the slot after the upgrade
landed and collects the build's early run by its token (`early_run_token`,
never on the person's own GPU) is still handed that run's result when the
run ran the bytes or the code image of the artifact of record
(`run/gates.py:_early_result_deliverable`). Otherwise it is refused
`phase_a_gone`, and the page sends it again cold (`webui/livebuild.js`).

While a run's finish op runs, the kernel's reads wait for it, because the
finish runs on the kernel's write lane, which the reads take too.
Some runs still wait in their worker, as every run did before: a run
whose batch finished by its first poll, a run sent with no `wait_s`
(which can never answer pending), a pending apply, a phase-A or early run, an export, a run that
reads an `sm_side` map, a run on a person's own GPU through their page,
a run in a private workspace (`run/execute.py:_follows`), and a run
whose snapshot could not be stored.

### Records nobody holds

A `busy` record that is not a live run (its owning thread is gone, or it
was set by hand) blocks every request on the lane and nothing would ever
clear it. A cancel releases it: mode `released`. It takes the locks of
the record's lanes it can (half a second each): a lane whose lock it
cannot take is someone else's (another cancel releasing it, a new op, or
the dead thread) and is not touched. On the lanes it holds that still
show the record, it replaces the record with a cleanup run of its own,
straight in `cancelling`, in the same hold of `_lanes_lock` that retires
the record, so a second cancel always sees one or the other, waits for
the first, and answers `released` too. It kills the worker the record leaves (the one its job
ran on, if it holds that lane, else the named lane's), since nothing can
say what it is doing, sweeps its compiles, and only then ends the
cleanup run, which clears the lanes, before it lets their locks go.

### Test hooks

`LiveServer._hooks` maps a point name to a callable that runs in line at
that point. Tests drive every interleaving through them rather than
through sleeps:

| point | where |
|---|---|
| `cancel.decide` | `cancel_lane`, before the locked decision |
| `cancel.cleanup` | the canceller, after its claim, before it waits for the send and kills |
| `run.spawn` | `_run_op`, in `starting`, before `_ensure_worker` |
| `slot.spawn` | `_ensure_worker`, its spawn marker set, before the process starts |
| `slot.install` | `_ensure_worker`, the process started, before it is installed on the lane |
| `run.send` | `_run_op`, after the `send` move, before the pipe send |
| `run.recv` | `_run_op`, a result read off the pipe, before `decide` |
| `run.eof` | `_run_op`, the worker's pipe at EOF, before `decide` |
| `run.deadline` | `_run_op`, a deadline passed (hard or ktime), before `decide` |
| `run.decided` | `_run_op` or the dispatcher, after its own `decide` won (`outcome` says which) |
| `run.early` | the dispatcher, before the `decide` of an answer it gives before the op's job |
| `run.end` | `_run_end`, before the `end` move |
| `cancel.wait` | a second cancel, before it waits for the run to settle |
| `cancel.blocking` | scope `blocking`, after the listing's one hold, before the replies |
| `dump.grace` | `cancel_shared_dump`, each look during the grace |
| `dispatch.preempt` | the dispatcher, before it reads what its `preempt` would cancel |

The run's state moves are listed in `_RUN_MOVES`; the rules that also
read the run (a prelude's `finishing`, `end` waiting out `cancelling`,
the cooperative cancel's pending mode) are in `_run_move`.

## /api/cancel

`POST /api/cancel {"name": <artifact>, "grace": 4.0, "scope": "mine"}` →
200 with the mode taken:

- `killed` — the job was at a worker (`running`). A synchronous compile, a
  trace or a run has no cancel checkpoints, so the worker's process group
  is killed on the same fail-closed path as the op timeout, PTX-orphan
  sweep included. The op answers `409 {stage: "cancelled", killed: true}`
  once the kill and the sweep are over. The next op on the lane warms a
  fresh worker. Every worker records each GPU run KernelBox takes for it
  (a submitted batch, a blocking verb that answered pending) in an
  in-flight journal file the serve hands it (`rsi_core.mcp`'s journal,
  `KBOX_MCP_JOURNAL`), before anything waits for the run. Once a worker
  is retired, killed or not, and is dead, the serve reads that journal and
  sends `batch_cancel` for every run it never saw end, over its own
  connection and as the client the run went as
  (`worker_pool._retire_worker`), so a run queued at Modal is not left
  waiting for nobody, whatever the worker managed before it died; both
  replies list them as `batches_cancelled`, and a run that could not be
  cancelled is in `kill_incomplete`. KernelBox's `batch_cancel` answers
  `freed`, which says whether the run's GPU work had ended (a Modal call
  whose cancel was not accepted yet runs on), and the replies list the
  freed runs as `batches_freed`. Their words say the GPU work has stopped
  only when every cancelled run was freed, and otherwise that KernelBox
  has not yet said so. A run whose `batch_cancel` KernelBox
  did not answer stays in its kept journal, shows in `/api/status` under
  `lanes.kbox_cancels_left`, and is sent again by every later retire; the
  shutdown cancels every kept journal in one pass, side by side, within
  what the hosted studio's 10 s stop budget leaves, and logs each run still
  left (`worker_pool._cancel_left_at_shutdown`). A release's restart is the
  one stop that does not cancel every run: while the release's
  drain file stands (`serve/drain.py`), the shutdown puts a `.handover`
  file beside each worker's journal, so a worker that unwinds cancels
  nothing, and stores the journal record of each run that belongs to a
  pending run (one whose id a caller holds) in that run's record, under
  `handover` (`run_pending.hand_over`). It cancels only the runs no record
  took. With the journal records it stores what runs the op again
  (`resume`: the request, the facts it was dispatched with and the digest
  of the work that was sent, `kbox_client.work_digest`). The next serve
  finds the records in its start-up sweep (`run_jobs.sweep`), becomes their
  owner and dispatches each request again under the same run id and actor
  (`run_pending.resume`). In its worker the first send of the same work
  collects the handed-over run by its id, as the client it went as, and
  sends nothing (`kbox_client.resuming`); a send of any other work is
  refused while a handed-over run is uncollected, because sending it would
  run the press twice. An op on a later batch of several (a ktime's) is not
  handed over, because running it again would send the earlier batches a
  second time: its batch is cancelled and the drain waits for it, as
  before. A run that is not collected is cancelled from its
  record as the client it went as (`run_jobs.cancel_handed`),
  and a record keeps its `handover` until KernelBox answered, so a failed
  cancel is sent again at the next start.
  The web page's Run, ktime and Profile presses send `wait_s` 2 and read a
  pending reply by its id (`webui/sassedit.js` `postPress`), so they ride
  through the restart too: a refused connection, a gateway's 502 or a 503
  `serve_draining` only makes the press wait, for at most 5 minutes of
  silence, and it is never sent again.
  A Profile is one blocking call, which KernelBox gives an id only once it
  detaches, so `kbox_client.profile_cubin` asks it to detach after
  `PROFILE_DETACH_S` and follows it inside the same call. A release's drain
  does not wait for a pending run that would be handed over
  (`run_pending.handable`, `status._in_flight`), so a press that waits ten
  minutes for a GPU holds no release. A cancel of a `#run`
  collect also cancels the early run it collects, on the artifact's own
  worker, which lives on: that worker is asked on its control channel to
  abort the early run and cancel its batches from its journal
  (`cancel_early_runs`). A dispatch that went out but had not answered when
  the worker died (a submit, a blocking `run_cubin_batch` that never
  answered pending) has no id to cancel, because KernelBox makes the id and
  takes no key the client chose. Closing its HTTP request cancels the tool
  even when its streaming response has already started. A local profile's
  supervisor terminates its NCU tree, kills survivors after 0.1 seconds,
  and releases the profiler lock once the tree has exited. Modal dispatches
  cancel their FunctionCall through the same tool cancellation. The journal
  still names an unanswered call in `kill_incomplete`, because a failed
  connection cannot confirm its remote cleanup.
- `cancelled` — the op held its lanes but had not sent its job
  (`admitted` or `starting`: a capacity wait, the phase gate, a worker
  still starting, seconds on a loaded box). It stops at its next step and
  answers `409 {stage: "cancelled", killed: false}`. Nothing is killed: a
  warm worker stays warm on the lane, and a worker the op had not started
  yet is never started (its spawn is refused).
- `cooperative` — a split+verify stopped at a checkpoint via the worker's
  CONTROL channel: a background phase B on an idle lane, or a
  `recompile_upgrade` job (the collector, or the deferred-proof collect
  inside a gated op), or a phased `recompile` job's own build (its
  compilers killed by process group; "Lane runs" above). The warm worker
  survives, and the next build on the lane reuses it. The collector answers
  `stage: "cancelled"` with NO `fallback`, and the client does not
  auto-retry the slow synchronous build. Only a human's cancel asks a
  cooperative stop of a running job: an agent's cancel of its own running
  build kills its worker.
- `released` — the lane's `busy` record was not a live run (above). It is
  cleared.
- `idle` — nothing was running, or the op already has its answer (its
  result arrived, or it returned early on a deadline, a broken pipe or a
  crash) and nothing was stopped. Not an error.
- `stopping` — a stop was asked (a cooperative stop, or an idle lane's
  phase-B stop) and the build had not answered within the reply bound
  (`cleanup: "pending"`); the op's own answer gives the outcome. A
  scope `blocking` or by-id reply whose rows stopped nothing yet but asked
  a stop says `stopping` at the top, never `cancelled`.
- `raced` — the op the cancel was aimed at (the shared dump lane's grace,
  or a ghost row) has ended and another op holds the lane; that one was not
  stopped. Cancel again to stop it.

Scope `blocking` answers one row per listed run and a top-level `mode`
for the whole: `cancelled` when any row stopped or released something,
`raced` when every row had been replaced by another op, else `idle`. It
lists, AND decides, in ONE hold of `_lanes_lock`
(`LiveHandler._cancel_blocking`): every live run on a lane about the
artifact, and every request of the artifact still taking its lanes (the
run register: `queued` on none, or `admitted` on another subject's lane
while it waits for this artifact's). After that hold no listed run can
take a lane or start a job (its `hold` and `job` moves answer
cancelled), so a waiter cannot run between the holder's cancel and its
own. The cleanups and replies come after, in parallel. Two rows keep their
own path after the hold: the artifact's dump on the shared dump lane (its
grace, `expect`, `raced`) and a ghost record (released under its lane
locks). An idle lane's background phase B is not a run and is not listed.

Old clients (a tab loaded before cancel ids) send scope `blocking` and ask
again every 500 ms on `idle` while their op is out (their own request not
read yet). That still works. One gap is left for them: a queued project
request whose lanes change under the idle loop's write gate (it is keyed again once
it holds the server gate) is matched by its old lanes until then.
- `no_such_lane` — a lane key that matches no lane.

Every reply names `cancelled_op` (the run's op) when it found a run, and
`state` (the run's state after the decision). A second cancel of a run an
earlier cancel decided answers that cancel's mode with `already: true`;
while that decision is still pending past the reply bound (a cooperative
stop the build has not answered), it says `stopping`, never a decision
nobody made.

Scope `blocking` also marks, under `_pending_lock` and before its hold,
every lane-op request of the artifact the server has read but not yet
registered as a run (the phase gate, its lane keys); `_run_register`
registers such a request cancelled, and the reply has a `queued` row for
it. A non-human caller marks only its own requests.

Cancelling never queues behind the op it interrupts: the endpoint is
handled in the main process. The kill and sweep run on a cleanup thread;
the reply waits for them, and for the run to settle, at most 10 s
(`_CANCEL_REPLY_BOUND_S`), whatever the grace. A `killed` reply therefore
comes after the kill and the sweep, or says `cleanup: "pending"` with
`state: "cancelling"`: the decision is made, the lane stays busy until the
cleanup is over. A cooperative stop runs on its own thread too: when the
build has not answered within the bound, the reply says mode `stopping`
(asked, not yet decided) with `cleanup: "pending"`, and the op's own answer
gives the outcome.

### Cancel by request id

`POST /api/cancel {"cancel_id": X, "grace": 4.0}` stops the caller's own
requests that carry `cancel_id: X`, and refuses the ones that arrive
later.

- A request carries `cancel_id` (a string of 1..64 characters, a transport
  key like `req_id`). Every request one press sends carries the same id:
  a launch chain, refcompare's legs, a project save plus run, a trace
  plus its fetch. The launch pane mints one per press
  (`webui/launchrules.js` `newCancelId`), and each engine forwards it.
- It is registered at admission (`LiveServer.admit`), for every request,
  before any side effect. The key is `(actor, cancel_id)`; the actor is
  always the caller's own principal, so no one cancels or tombstones
  another principal's id.
- The cancel writes a tombstone for `(actor, X)`, marks every admitted
  request of it, and decides every live run of it in one hold of
  `_lanes_lock`. A request that arrives later, or is read later, finds the
  tombstone at admission and answers `409 {stage: "cancelled", code:
  "cancel_id"}` before anything happens, `mark_supersede` included.
- A serve-process op already running cannot be stopped; its row says
  `running_unstoppable`. Those ops are short.
- The reply: `mode` `killed` / `cancelled` when a request was stopped
  (a request refused where it waits has its own `queued` row),
  `running_unstoppable`, or `idle`; `blocks_future: true` when the
  tombstone holds (it refuses later legs and a request not yet read). A
  human's cancel by id of a running `recompile_upgrade` or phased
  `recompile` job stops its build cooperatively, as a cancel by name does.
- Tombstones live 15 min, at most 256 per actor. None is evicted before
  it expires (its cancel promised `blocks_future`): with the cap full, the
  cancel still decides live requests, writes none, and says
  `blocks_future: false`.
- A serve-process op checks its mark and starts in one hold
  of `_pending_lock` (`LiveServer.admit_start`): a cancel either refuses it
  or reports it `running_unstoppable`. A recompile's supersede stamp is
  written in `_pending_lock` too, unless a cancel marked it first: a
  cancelled press never supersedes the build before it.
- The pane sends `{cancel_id}` once. On `blocks_future: false`, a reply
  that is not ok, or a failure, it falls back to scope `blocking` and its
  re-ask. The MCP `cancel` tool takes `cancel_id` too.

A cancel of an idle lane (no run) stops its background phase B under the
lane lock, so no op can take the lane between the look and the stop: the
control-channel stop first, then, if the build refused it, a kill of the
worker the cancel asked (never a worker that replaced it). A control
channel that cannot answer (none, a timeout, a broken reply) cannot say
that nothing runs: with a pending build of the artifact on disk, the stop
falls back to the kill; with none, no phase B can be running and the warm
worker is kept. While it works
the lane holds a run registered straight into `cancelling`
(`op: "phase_b"`), so a request that arrives queues behind a named wait
and a second cancel answers `already`. When the lane lock is not free
within a second, the answer is `raced`.

Who may cancel what: an admin
(`KSCOPE_ADMINS`) and the one person of a serve that has only one may stop
any lane. A serve has one person when it has no gateway key
(`KSCOPE_ACTOR_KEY`) and is not public, so its only human is the loopback
user, or when it is a person's own serve. On every other serve (a public
serve, a self-host several signed people share) a person stops only their
own work and the work of agents whose tokens name them as owner
(`principal.person_of`), and an agent (a bearer token) stops only its own
work (`cancel.py:CancelRoutesMixin._cancel_as` and `_may_stop`). This holds
on `/api/cancel` and the MCP `cancel` tool alike
(`LiveHandler.cancel_payload`): a lane running work the caller may not stop
answers `403 {code: "cancel_principal"}` and keeps running, and
`scope: "blocking"` lists such lanes under `not_cancelled`. So an agent never
kills the op a person is waiting on, and one person never stops another's.
A person's cancel of a running build still asks it to stop at a checkpoint
first. On an idle lane, a background phase B (split + verify) belongs to the
principal its pending marker names (the `actor` the phased recompile
recorded): a caller who may not stop everything stops only work it owns, a
marker with no actor refuses, and with no marker it answers `idle` and stops
nothing. The owner check is part of the same locked decision.

Scope `mine` by a plain artifact name reaches, in order: its busy `#run`
lane (a run in its follow job only while the artifact lane is idle), its
artifact lane, a busy project target lane of that artifact
(`project:<id>::<name>`, the Source pane cancels a project build by its
artifact name), and its dump on the shared dump lane. An idle lane's
phase-B stop names the build by its artifact name, which a project
target lane carries after `::`.

One decision, never a second read. `scope: "blocking"` decides each
listed run in the listing's own hold. Its dump and ghost rows, decided
after it, hand the record they listed to the cancel as `expect`, as the
shared dump lane's cancel does after its grace. A cancel whose `expect`
no longer holds the lane answers `raced` (another op took it) or `idle`
(the lane is free), and stops nothing. A run listed on two lanes (a
multi-subject op) is cancelled once.

A multi-subject op (compare, sass_diff, a project-wide op) holds every
lane it names, and its run is the `busy` record of each. A cancel by any
of its names acts on the lane that runs its current job (`run["lane"]`).

An op reports its phase as it goes, and a killed op's payload carries the
last one as `progress`. The hard timeout's 504 also names it:
`trace exceeded the 300s hard timeout while dispatching (1 launch on
B300: one call to the GPU server, which queues, runs and returns it), 284 s
into that phase`. A boundary phase (dispatching, queued, running) means
the wait was the GPU line, not the kernel. The CUDA trace reports
instrumenting, compiling, dispatching and decoding; the SASS trace and
ktime report their own. ktime's 504 keeps "a previously dispatched remote
job may still finish on the boundary" unless its last phase ran in its
own process (`serve._KTIME_LOCAL_PHASES`).

## Same-kernel preemption

A recompile request may carry `preempt: true` (transport-level, popped).
If the lane is busy with `recompile_upgrade` — the previous build's
verify — the serve cancels it first (that run as `expect`, so an op that
took the lane since is not stopped). A collect whose phase B has already
ended (always so for a verbatim `"off"` build, whose collect only saves)
reads as past its commit point (`phased.jobs_of`, the worker's
`cancel_name`), so the cancel waits for its save to answer rather than
kill the worker in the middle of it. The worker names the collect's build
until the parent has taken the op's reply (`op_worker._collect_named`, held
by the worker loop): while it waits for the build lock, while it saves,
through its tails, and after its handler returned, while the worker
attaches the reply's stages, pickles and writes it. After the write it
leaves an answered mark (`phased._Answered`), which the worker clears when
the parent sends its next job (`phased.forget_answered`), because the
parent sends one only after its `_decide("result")` took the reply. A
cancel between the write and that receipt once found nothing named, killed
the worker and answered a saved version as `cancelled`. A repeat of a spent
token has no parked build and nothing to stop, so it is named as answered
from its start: a cancel waits for its answer rather than kill a worker
that may hold newer parked builds. Manual mode's collect, which runs phase
B itself, is named once that phase B ends (`phased.past_commit`); before
that a cancel stops it as any op, except while it waits for its side
build's split compile through the proof link (`phased.claiming`). A
person's cancel then stops that side build, and when it and the kernel's
other running builds stop within the cancel's grace (plus 2 s for the
collect's answer), the collect answers cancelled and keeps its worker. An
agent's cancel stops the worker, as it does for any op. Both collect ops,
`recompile_upgrade` and a project target's `project_build_upgrade`
(`lanes.UPGRADE_OPS`), carry their token to the cancel and stop
cooperatively for a person's cancel (`cancel._stops_cooperatively`). A
project build carries no preempt of its own collect. A kernel's own recompile also
cancels the same caller's `sassrun` of the working copy, on the kernel's
lane or its `#run` side lane, and the caller's early runs its warm worker
started before the build (`dispatch.py:_preempt_replaced`). A run waiting
in its follow job is left alone: its result is filed under the version it
was sent with, and it holds the kernel's write lane, which the build
waits for, only for its short finish once its batch is back. A profile, a
run of a saved version (`version_id`) and another caller's run queue as
before, because the build does not replace what they measure. The run answers that a newer
build replaced the code it ran, and its KernelBox batch is cancelled as
for any kill. The editor sends this on every compile: fast iteration on
ONE kernel never waits for a verify or a run of code the user just
replaced (with auto build and Run, the next edit's build once queued
behind a run waiting at Modal until the lane wait refused it). Agents get
the same semantics through the same key.

## Waiting for a lane

A request that finds its lane taken joins the lane's queue and takes the
lane in arrival order (`lane["queue"]`, under `_lanes_lock`; only the
first entry tries the lock). A plain `threading.Lock` wakes waiters in no
order: four queued runs on one kernel once ran 1, 3, 2, 4. A request that
finds the lane free with nobody queued takes it at once. Lane takers
outside the dispatcher's loop (the SASS editor's dump,
`_acquire_first_lane`, the warm-up and the serve's housekeeping) do not
queue: they can take a freed lane before the first waiter, which only
delays it.

Pending runs publish their queue tickets on the submitting thread before
starting background dispatch or replying. Sequential MCP submissions on
the same lanes therefore keep their order even when an earlier background
thread is scheduled late. Dispatch reuses those tickets and releases any
that routing no longer needs, including an artifact ticket when a phase-A
run moves to its side lane. A refusal or a thread that cannot start also
releases its tickets. Lane takers outside this queue can still delay its head.

How long a request waits is its `lock_wait`, by default the serve's (60 s).
A run with `wait_s` (every /mcp `run`, serve/run_pending.py) blocks no
caller, so it waits up to its own op budget (`_op_timeout_for`) instead:
with Modal running four GPUs at once, a 4th run on one kernel waited out
60 s behind three and came back busy. Past that
budget it gets a busy 409 in plain words with a retry hint.
A sassrun posted without
`wait_s` keeps the serve's `lock_wait`. The page's Run, ktime and Profile
presses carry `wait_s` (`webui/sassedit.js:postPress`), so they wait their
op budget, except on the person's own GPU, where the dispatch drops their
`wait_s` and they keep the serve's `lock_wait`. Every other request without
`wait_s` keeps its `lock_wait`, by default the serve's. The page's trace
presses, its bench pair and its sanitizer re-run are such requests.

Once a request holds its lanes, a `sass_trace` of a kernel the serve does
not know is refused there, with the worker's own 404 `unknown_artifact`
(`dispatch.py:_unknown_subject_refusal`), before it waits for a capacity
slot or a worker spawn. A cold spawn took minutes on a loaded box to give
the same answer. It is decided under the lanes, not on arrival, so
a build of the kernel queued ahead of the trace has landed first.

## Busy answers

A lane-busy 409 carries `busy_op`, `busy_name`, `busy_elapsed_ms`,
`busy_state` (the holder's run state, when it has one), `cancellable:
true`, and text that names `/api/cancel`. `GET /api/status` carries a
`lanes` block: the caps, one row per active lane, and one row per
admitted request. An active row carries the run's `state`, its `stage`
when it has one ("cleaning up after a cancel"), and `job` when the job
at the worker is not the op itself (the deferred-proof collect).

## What the server is holding: `lanes.pending`

`lanes.active` answers "which lane is running what". It cannot answer
"do you have my request", and that is a different question with a
different answer.

A lane goes `busy` at the END of the admission path. Before that a
request has already been read, and it waits on the shared server gate,
every subject lane lock, the parallel-op cap, a lazy verify and the
history read. It used to appear in nothing a client could poll — so the
web UI reasoned from its absence and told the user the request had not
reached the server, about a request the server was holding and could
prove it was holding (`timings.host.queue_ms`). Measured on an idle box:
7.16 s of `queue_ms` on a build whose real work was 1.67 s, with the
strip claiming a network fault for 7.19 s of it.

So every request is registered the moment it is read, before any lock,
and it names its own wait as it moves. `lanes.pending` is that register:

| field | meaning |
|---|---|
| `op`, `name`, `actor` | what was asked, about what, by whom |
| `lane` | the PRIMARY lane — what the request is about, never the lane it is stuck on |
| `stage` | the wait, in words a user can read |
| `elapsed_ms` / `stage_ms` | since the request was read / since this stage began |
| `blocked_by` | the lane holder, when one was actually observed |
| `accept_ms` | first request byte → handler started (the header read). Non-zero means a starved parent |
| `req_id` | the caller's own id, echoed back |
| `gpu_wait` | KernelBox's: Modal has given the request's run no GPU yet (`gpu_type`, `since`, `waited_s` counted on to now; `slow` past 10 s) |

Two rules make it usable:

1. A row is present for the WHOLE dispatch, including the tail — the
   window where the lane has cleared `busy` and still holds its lock, so
   `active` shows nothing for a request that is very much still running.
   A client may therefore treat absence from `pending` as conclusive.
2. Every stage is something the server was doing, not something it
   inferred. There is no stage that means "we do not have this".

`req_id` is a transport key like `lock_wait` and `preempt`: popped
before dispatch, so no op, no build-memo key and no history event ever
sees it. Two builds of one kernel can be in flight at once — an
auto-recompile racing a manual one, or a build queued behind the
previous build's tail — and without an id the subject alone matches both
rows. The web UI stamps one (`ui_<time>_<n>`) on every op POST and on
`/api/cancel` (`webui/buildprofile.js` profiledFetch). The drafts, settings
and watch endpoints are not ops and get none (`NOT_OPS`).

`GET /api/lanes` answers `{ok, schema: "lineinfo-split/lanes@1", lanes,
upgrades_pending}`: the same `lanes` block (`active`, `pending`, the caps),
from memory, with no KernelBox or boundary call and no server gate, and
`upgrades_pending`, the sorted names whose verify upgrade is outstanding
(their `.upgrade_pending.json` marker, `serve/phased.py`), or null when the
work dir cannot be listed. That list is the one part read from disk: one
listing of the work dir and one stat a kernel. The web UI reads that list before a read the
upgrade gate would refuse (`bench_ledger`, `webui/panes_base.js`
`benchLedger`), because a page reloaded mid-upgrade shows the previous
verified artifact and cannot otherwise tell. A
poller that only asks "is a job in flight" (the hosted studio holds its
container while one is, polling every ~10 s) reads it instead of
`/api/status`, whose `gpu_queue` asks KernelBox and kept its router awake
for the whole job. A run past its `wait_s` (`serve/run_pending.py`) is in
`pending` for its whole dispatch.

`GET /api/gpu_queue` answers `{ok, schema: "lineinfo-split/gpu-queue@1",
default_boundary, gpu_queue}`: the two answers of `/api/status` that the
page's GPU popover polls every 3 s while it is open (`webui/boundary.js`
`liveTick`), its `execution.default_boundary` and its `gpu_queue` narrowed
to this viewer exactly as the status narrows it (`serve/gpu_queue_ops.py`
`viewer_queue`, `for_viewer`). It builds nothing else of the status, whose
other blocks held the interpreter for 100 to 150 ms a read on a store of
435 kernels (most of it `presence`, which reads one head file a kernel), so
the tick costs well under a millisecond. Like the status, its `gpu_queue`
comes from the cache that a daemon thread refreshes from KernelBox once it
is 2 s old, so a read never waits on KernelBox.

Housekeeping is not charged to a request. The idle-worker sweep runs on
the housekeeping thread, which waits for a quiet server, rather than in
the admission path where it billed whoever asked first after a quiet
minute.

## Where the wall went

The server can only ever time itself. A request that spent 40 seconds
reaching it and 100 ms inside it produced the same fast stage bar as a
healthy one, so a slow editor had nothing to blame. Three layers now
report their own share.

`timings.host` — the HTTP parent's blocks, kept OUT of the worker's
tiling bar because they did not happen on the worker's thread. The
request wall starts at the FIRST REQUEST BYTE (`LiveHandler.
handle_one_request` peeks the socket), never at the connection accept: a
browser preconnects and then idles on the socket for seconds, and that
idle was once reported as `accept_ms` (up to 8.5 s on the live ledger).

- `accept_ms` — first request byte to handler start: the request line
  and header read. Seconds mean a starved parent, or a client that
  stalls between its headers.
- `admit_ms` — handler start to the lane queue (body, actor, gate).
- `queue_ms` — **the wait**. The request was here and we held it: a
  busy lane, or the parallel-op cap. The op had not started.
- `history_ms` — the experiment-tree read before a TREE op.
- `dispatch_ms` — pipe round trip to the worker, minus what the worker
  reported.
- `exptree_ms` — the history tail after the op: the history record, the
  undo record and the after-write hooks.
- `ledger_ms` — the stage-ledger append (one line of a JSONL tail).
- `other_ms` — the remainder no block names.
- `total_ms` — the handler wall minus the worker's own `total_ms`. The
  flat blocks above tile it exactly.
- `bar` — the same blocks as tiles `{name, at, ms}` on the handler's
  clock. The `worker` tile spans the pipe round trip and carries
  `worker_ms`; a client nests the worker's own `bar` inside it.

`payload.server_ms` is worker `total_ms` plus host `total_ms`: the whole
handler wall, so the client's HTTP wall minus `server_ms` is network
plus serialization. `payload.elapsed_ms` stays what the op itself
claims (the run chip reads it).

A lane worker's op also puts three counters in its own `timings.counters`:
`worker_age_ms`, how long ago the worker started, `worker_ops_before`,
how many ops it ran before this one, and `worker_warm_ups`, how many of
its background warm-ups still ran when the op began. An op's setup that
takes 20 ms or more is a tile of its own, `op_setup`. Together they tell
a new worker's first ops, whose warm-up shares the GIL with them, from a
warm worker's (`op_worker.py:_note_worker`, `_span_setup`).

The stage ledger keeps the host block per row plus `handler_ms`, the
handler wall up to the row, so "was that build slow, or was it queued?"
is answerable a day later. The ledger is an append-only JSONL tail
(`<workdir>/.stages/stage_ledger.jsonl`) folded into
`stage_ledger.json` every few hundred rows; an op pays one line, never a
read of the file.

A worker op's record in the op log (`/api/status` `ops`) and its ledger row
also carry `usage`, what the op cost its lane worker, and every op-log
record has a `seq`, unique in the serve's process. The usage fields:

- `slot_wait_ms` and `slot_hold_ms`: its wait for a capacity slot, and how
  long it held one, to the end of its recording tail.
- `cpu_s`: the CPU seconds the worker process used while the op ran, every
  thread, plus its children that ended meanwhile.
- `gpu_wait_s`: from each KernelBox batch's first signal to its last, timed
  when the worker sent them; batches that overlap count once.
- `peak_mb`: the larger of the worker's own high-water mark since the op
  began (VmHWM, which the worker resets per op; left out where the reset is
  refused) and the peak of the largest child the op reaped through
  `os.waitpid`, as `subprocess.run` does. A child's peak starts from the
  worker's size when it was spawned.
- `spawns`: 1 when the op started a fresh worker.

What they leave out: the ktime and SASS trace helpers the zygote forks
(`workflow_workers.py`) are the worker's siblings, so neither their CPU nor
their memory counts for `ktime` or `sass_trace`; a phased build's phase B
runs after the reply, so its CPU and memory count for the next op on that
worker; a fresh worker's background warm-up counts for its first ops; and a
child reaped by `Popen.poll` gives no peak. The worker measures CPU and
memory around the op (`op_worker._note_usage`), the runner adds the GPU
wait and the spawn (`op_runner._add_usage`), and the dispatch adds the
slot. `studio/kernelscope/scripts/serve_watch.py report` summarises them per op from status
samples, and [SERVE_PROOF_LOAD.md](SERVE_PROOF_LOAD.md) replays a recorded
mix against them.

A gateway in front of the serve may return `X-Gw-Connect-Ms` and
`X-Gw-Upstream-Ms` (its TCP connect to the backend, and the whole
backend exchange), and the editor reads them when they are there.

The editor adds the half nobody could see. Two of its rows are measured
directly — `server` (what the server reported, every phase of the
dispatch) and `panes` (timed around the render itself, because phase B
overlaps the phase-A paint and a subtracted number would blame the wire
for main-thread work). `connect` and `gateway` come from the proxy's
headers. `wire` is deliberately the REMAINDER, and its label says so:
anything no layer timed lands there rather than being dropped. A
material `queued` or `wire` gets its own chip on the result pill.

### The listen backlog

`LiveServer.request_queue_size` is 128. socketserver's default of 5 was
far too small here: every POST closes its connection, and the gateway
opens a fresh upstream connection per request, so one page load is
already a burst. On overflow the kernel DROPS the SYN and the client
waits out its own backoff — 1 s, 3 s, 7 s, 15 s, 31 s — for a request
the server never saw and cannot time. In one measurement, 40
concurrent connects to a backlog-5 listener produced 45
`TcpExtListenOverflows` and 1.03 s connect times.

## Knobs

- `KSCOPE_MAX_PARALLEL_OPS` (default 3) — concurrent ops/workers.
  A freed slot goes to the waiter
  `rsi_core.fairq.pick` names: a person who has waited 10 s since their last turn first, then people by
  weighted turns, then a person's interactive ops before their own background ones.
- `KSCOPE_PERSON_OPS` (default 2) — on a serve a gateway or door fronts (`KSCOPE_ACTOR_KEY`), slots
  beyond `KSCOPE_MAX_PARALLEL_OPS` that only a person whose signature verified may take, whatever
  program sends it (`principal.takes_person_slots`: never an agent, an MCP request, a caller who is nobody, or a
  name the serve gives an unsigned caller such as `human:local` or `human:public`). A person's waiter
  also goes before every other waiter, however long that one waited, so a person never queues for a
  slot behind agents' work, and agents never take more than `KSCOPE_MAX_PARALLEL_OPS`. The count never
  goes past the workers `KSCOPE_MAX_WORKERS` leaves beyond the parallel cap, and 0 turns it off. A
  person's own serve under personal retention keeps one of its own `KSCOPE_MAX_PARALLEL_OPS` slots
  instead, for the person its front named under the boot key, never their agents: its op count, and
  the memory its cgroup must hold, stay as they were. `/api/status` shows it as `lanes.person_ops`.
- `KSCOPE_PERSON_BUILDS_PER_HOUR` (default 60) and `KSCOPE_PERSON_GPU_RUNS_PER_HOUR` (default 120) — under
  personal retention, each signed-in person's budget of builds and of GPU dispatches on the shared GPU over a rolling hour,
  which the front counts as it lets each request through to the person's serve (`serve/person_budget.py`). Past
  it the front refuses the request with 429 `person_hour_budget`, a Retry-After and a sentence that says when the
  next one frees, before it can wait in admission. Fair turns bound a person's share of the box at any moment,
  and this bounds how long a loop may hold it. 0 switches a budget off, and a value that is not a whole number
  refuses the serve at its start. The charges are for a public (page-only) personal install; on a personal install that is not page-only, a sweep and a climb try can start more
  dispatches than they are charged.
- `KSCOPE_PERSON_REQUEST_RATE` (default `20,150`) sets each signed-in person's requests a second at the front under
  personal retention, as `RATE,BURST` (such as `20,150`): a bucket of BURST requests for each person, refilled
  at RATE a second (`serve/person_rate.py`). Every request of theirs that reaches the front counts, from all of
  their tabs and agents into the one bucket, their page's polls and their agents' calls included, and the page's
  shell too, whose admission rewrites the activity clock; the page's scripts, styles and vendor files, which the
  root answers itself, do not, and the owner is never counted. A request takes one token, and one more for each
  MiB of the body it declares, but a part of an own-GPU run's answer (`POST /api/gpu_relay/answer`, up to 4 MiB)
  takes one whatever its size: the page sends the largest answer in 24 parts of 4 MiB, which at a token a MiB took
  the whole bucket and ended a GPU call whose run was already paid for, and that route bounds its own bodies
  (`serve/person_rate.py` says how). Past it the front refuses the request with 429 `too_fast` and a Retry-After,
  before it reads the body, starts the person's serve or waits in admission, and an MCP `tools/call` gets the tool
  error the hourly budget's refusal gives when the front can read the call's id (the whole call parsed up to
  8 KiB, else its first 1 KiB with `person_budget.call_id`), and the plain 429 when it cannot. After the 429 the
  front reads and drops the whole of a refused body within a second, so the door in front, which sends a body
  whole before it reads the answer, reads the 429 rather than a reset. The page
  waits out an answer part's 429 and sends the part again, at most five times (`TOO_FAST_TRIES` in
  `webui/kboxlink.js`). Neither this refusal nor the hourly budget's writes a call-log row: the front's tally
  (`.front-tally.json`) counts them under `requests_refused` by code, `too_fast` and `person_hour_budget`, apart
  from its box_full refusals, and its log says each person's at most once a minute for each code, a burst's rest
  within two. A refused request with no body, such as a page's poll, is answered in one send that never waits. The
  check is one dictionary lookup and a few float operations under one lock. `0` switches it off, and a value that
  is not `RATE,BURST` keeps the default and is said once in the log.
- `KSCOPE_DRAIN_FILE` (default `<workdir>/.serve-drain`) — a release's drain (`serve/drain.py`). While the
  file exists, a new HTTP op or MCP tool call that is not a read gets 503 `serve_draining` (HTTP adds
  `Retry-After: 30`) and starts nothing, and the import inbox pauses. Reads, a phased build's collect
  (`recompile_upgrade`, `project_build_upgrade`) and cancels still answer, and what the serve holds
  finishes. One judgement, `drain.passes`, tells them apart for the HTTP door, the MCP door and dispatch.
  The page's own POST routes that are no op (`/api/watch`, `/api/draft_save`, `/api/draft_drop`,
  `/api/settings`, `/api/first_open`, `/api/page_settings`) are counted in `in_flight` while they run, for
  everyone, and pass a drain: each write takes milliseconds and is atomic, so the restart waits for it
 . Refusing a person's would break the page, since a draft beacon from a closing tab is never sent
  again and a watch sync sent again after the restart names the old serve's watch id. As for an op, an
  agent's request past the grace gets 503. A read is any read form
  `kernel_marks.reads` knows (`run_status` and `run_result` among them, and a dry run), retention's
  policy, log and dry run, and over MCP the tools that only read, `settings {}` among them. An MCP tool is
  judged as the op it runs, so `run {"dry_run": true}` is `sassrun`'s dry run. Each dispatch checks the
  drain again once it counts in `in_flight`, so a release that read 0 never restarts under a request that
  then starts, and the page (`webui/kssession.js`) waits through a drain by itself, with a one-line status.
  `/api/status` shows `draining` and `in_flight`: every dispatch and MCP call running, plus each pending
  run until its record is written and, for up to 120 s after it finished, until its reply is collected,
  and each phased build whose background proof may still be running: one whose worker lives, booked in
  the last 30 minutes (or put back by a collect that found its side build busy, which books it again),
  that the worker which parked it has not said it holds no more. That worker says so on each collect's
  answer, whatever else the answer says, so a collect that took the build ends its booking, a cancelled
  one included, while a refusal before the take, a cancel before the collect was sent and another
  worker's answer end nothing (`op_worker.HOLDS_BUILD`, `worker_pool.note_phase_b`).
  `in_flight_by` splits the count into `requests`, `pending_replies` and `proofs`, and `in_flight` is
  always their sum. A release waits for the first two and names the proofs a restart ends.
  A drain waits for a person's requests (actor `human:*`), but for an agent's only 20 s from when it began
  (`drain.AGENT_GRACE_S`, timed from the file's `<epoch>`). An agent's request counts only until then, not
  until the restart: past it `requests` counts a person's alone and `pending_replies` a person's runs alone,
  so the restart ends the agents' work (an agent retries a dropped call once). Past the grace an agent may
  send only `run_status`, `run_result` and a cancel (`drain._AGENT_PAST_GRACE`), uncounted, and any other
  request of its, a read too, gets 503 `serve_draining` and should be sent again after the restart, because
  a read may write (`h5_meta`'s fetch, `project_load`'s migration of an old project). A person's requests,
  and an agent's inside the grace, which are counted, keep every read. No run is cancelled: a cancel kills a
  lane worker that may also hold a person's early GPU run, and a request waiting outside a lane has no run to cancel.
  On a serve no gateway fronts, every loopback request is the one local person, so its drain waits for all.
  A read form of an op that also writes (such as `plan` with no source) passes, but what `drain._NOT_READS`
  lists never does: a delete, and the Inline SASS block optimizer (`inline_sass_optimize`), which runs the
  reschedule engine on the whole kernel and is not proven to write and start nothing.
  The page sends a refused op again only once `/api/status` answers and the serve no longer drains, so an
  op whose reply was lost in the restart is never sent twice, and the press's cancel ends that wait at
  once. A cancel while a resend is out takes the restarting line down at once, and the resend's own reply
  answers, because the cancel reaches the restarted serve by its `cancel_id`. A release that reads `in_flight_by` no longer waits for `busy`, which an
  agent's op holds, so a retention pass that has begun counts in `requests` until it ends, and none starts
  while the serve drains.
  A serve deletes the file when it starts, and
  ignores and deletes one older than 300 s or whose writer (`<epoch seconds> <pid>` on its first line)
  is gone, which a release killed mid-drain leaves. A people front (`--retention personal`) drains
  for its persons' serves, which never see its drain file (`people.py:PersonalFront._drained`): a
  proxied POST that sets a person's serve to work is counted in the front's `requests` until its answer has
  gone, and one the drain would refuse gets the 503 at the front and never reaches the person's serve, while a
  GET (a page file or a read) passes uncounted. `in_flight_by.person_runs` counts each run a person's serve
  answered pending and still runs (an agent's only for `drain.AGENT_GRACE_S`), and `proofs` adds each phase B a
  person's serve has not had collected (`admission.lingering`), so a release waits for the runs and names the
  builds. The front also passes the drain on to each running person's serve in its "draining" note, with the
  time the drain began (`drain.front_note`), so the person's serve drains as one whose file stands: its status
  says `draining`, so the page holds a refused op until the restart; it refuses new ops and starts no import;
  and its agent grace runs from the same start. While the drain lasts, and only then, the front asks each running
  person's serve once a second what its restart would cut there (its "held" control answer: `requests` and
  `pending_replies`, not its proofs) and counts the sum in `in_flight_by.person_serves`, a serve not yet heard
  from as 1. An action still waiting in the front's queue when the drain begins is answered 503 `serve_draining`
  at once (`admission.Admission.set_draining`), because the restart would drop it, except a browser's page load,
  which shows its own waiting page. A person's serve hands no pending run over, because the front's restart ends
  the local KernelBox it runs on, so a run still going when the drain's bound runs out reads `killed_by_restart`,
  whose words end "it did not finish, so run it again". At the restart, the front's close answers each request
  whose person's serve has it whole and has not begun its answer with a 503 `killed_by_restart`, before it shuts
  the clients' connections (`PersonalFront.answer_cut`): CUDA Explorer restarted for an update before it answered,
  so it may not have finished, and to send it again if its result is not there after the update. An agent's MCP
  `tools/call` whose id the front read gets it as the tool error under that id (`people.send_refusal`), as
  the front's refusals but the busy ones do, so the agent reads it as the tool's answer rather than as a broken
  connection. A call too large to parse whose id comes after its first 8 KiB still gets the plain 503.
  A press the front answered pending and the drain refused keeps its refusal in the front's presses file, so its
  page reads the refusal after the restart.
- `KSCOPE_FAIR_FORKS` (default 1) — ops fork speculations only while the box has 2 CPUs for each CPU its running ops keep busy and low CPU pressure; 0 turns it off.
  So one person's speculative forks (`rsi_core.speculate`) seldom take the cores another person's op
  needs. It is a rule read at each fork, not a reservation (see "Fair forks" below). With `0` every op
  forks as before.
- `KSCOPE_FORK_CPUS` (unset) — the CPUs a serve's ops fork speculations within, a whole number of 1 or more; unset means the CPUs the serve may run on.
  Any other value refuses every fork and says so. The hosted studio sets its container's CPU
  reservation, 2 (`studio/cloud/app.py`), because the cgroup the serve reads shows the 8-CPU burst
  limit.
- `KSCOPE_ADMINS` (unset) — people who weigh 3 to everyone else's 1 in those turns: user names, read
  the way the serve reads a signed name (`human:<name>`), or principals such as `agent:<id>`,
  comma-separated. An agent can be made an admin in its own `KSCOPE_ACTOR_TOKENS_JSON` entry
  (`"role": "admin"`), and an agent listed with `"owner": "<user>"` counts as that person. The
  self-host supervisor sets `owner`.
- `KSCOPE_KBOX_TOKEN_NAME` (unset) — the name of the serve's KernelBox token when that token allows
  sub-clients and the serve's own calls go as the token itself (`KBOX_MCP_CLIENT_ID` set to the same
  name). Then each user's GPU calls go as a sub-client of their own (`serve/op_worker.py:_op_client`),
  with their own KernelBox rate bucket and turn. The self-host supervisor sets both.
- `KSCOPE_QUEUE_VISIBILITY` (default `all`; `all` | `session` | `off`) —
  how much of the SHARED GPU's queue this serve publishes in
  `/api/status` -> `gpu_queue`. Read once at launch.

## Fair forks

The SASS editor's scheduler forks speculative children to overlap its own work (`rsi_core.speculate`,
`kerneltools/sassedit/sched.py:_spec_enabled`), and so do inline SASS's mode diff and ktime's register
planner. A speculating exact apply uses about 1.8 cores where a serial one uses 1, so on a box without
the cores one person's forks slow everyone else's ops. Measured on a Linux host limited to 2 cores (`taskset -c 0,1`),
two 8,731-row exact applies at once took 31 s each with forks and 24 s each without, and a person who
did not fork took 30 s beside one who did. On 4 cores, forks still made both 4 s faster.

So the serve keeps a gate record (`serve/fair_forks.py:ForkGate`) in a directory of its own under
`$TMPDIR/kscope-fork-gate-<uid>/`, never under the workdir, which the hosted studio saves. A dead serve's
directory goes when the next serve starts (`rsi_core.pidreclaim`). The record holds the CPU demand of the
ops that hold a capacity slot (`FairGate.demand`), which is the most CPUs each op kind keeps busy at once
(`serve/fair_forks.py:op_demand`):

| Op | CPUs | Why |
|---|---|---|
| `ktime` | 4 to 8 by default, and never more than the CPUs of a smaller quota | its shard builds or its parallel planning trials (`ktime/driver/workflow.py:cpu_demand`, `KTIME_BUILD_JOBS`, `KTIME_PLAN_JOBS`) |
| `ktime` with `check: true` | 2 to 8 by default, and 1 under a one-CPU quota | its parallel planning trials; a check builds no shards |
| `recompile` | 3 | its wave of compilers: the cubin, the PTX and the dependency scan (`pipeline.py:COMPILE_WAVE_JOBS`) |
| any other op | 1 | a SASS trace, for one, builds one workflow batch |

The record also holds the CPUs the ops may use (`KSCOPE_FORK_CPUS`, else `effective_cpu_count()`, which
counts affinity and the cgroup quota) and the PSI file of the serve's CPU pressure (its own cgroup's
`cpu.pressure`, else `/proc/pressure/cpu`). The serve rewrites the record on every take and give-back
of a slot and every 2 s from one thread, and removes it at shutdown. An op handed a slot by a release
rewrites it before it runs, so the first fork it asks about already counts it. Waiters don't count,
because they use no CPU.

Each op carries the record's path (`cfg.fork_gate`), its worker holds it for the op
(`op_worker.run_op_here`), and the workflow batches the op sends carry it as a plan field
(`rsi_core.speculate.carrier`, read by `kerneltools/sassedit/cli.py:run_batch_plan`). Every speculation
fork asks right at the fork (`rsi_core/speculate.py:speculative_fork`). The fork starts only while the
record is under 10 s old, `2 * demand <= cpus`, and the pressure's `some avg10`, where the file reads,
is under 10%. A record that is missing, malformed, stale or stamped in the future means no fork, so a
serve that died or cannot write its record stops its ops' forks within 10 s. A refused fork runs the
call serially, which gives the same bytes. The words only tighten: a nested batch, or a plan's own
fields, can add a no but never lift one.

This is a rule read at each fork, not a reservation. Work that starts after a fork isn't counted until
the next fork asks, an op counts the most its kind keeps busy even when its kernel needs fewer, an op
that waits on a remote GPU still counts its CPUs, and load from outside the serve shows only through the
pressure, where the kernel reports it.

## The shared GPU is not this serve's queue

`lanes` answers "what is this serve doing". It cannot answer the commonest
cause of a slow run: the KernelBox server behind it drives ONE GPU for every
client at once — this UI, agent campaigns on other machines, profiling
tools — so a run that waits there looks, from here, exactly like a slow
kernel. In one measurement on a B300, interactive runs of 157 s and
375 s that were entirely queue wait behind one agent batch, while this serve
sat idle and the UI said only "running...".

`LiveServer.gpu_queue_status()` asks the KernelBox server's own `gpu_queue`
tool and publishes one row per piece of work across every client
(`state`, `actor` human/llm, `tool`, `items`, `waiting_ms`, `running_ms`,
`mine`). It is a TTL cache refreshed on a daemon thread, one per boundary
(a switch of `default_boundary` reads `pending` until the new server
answers, and every reply names its `boundary`), and is NEVER on a
request's critical path — a blocking call here would add its own latency to
the thing being diagnosed. A serve that cannot reach the server, or an older
KernelBox without the tool, degrades to `{error}` and the UI simply says
nothing.

Two independent settings gate it and the narrower one wins:
`KSCOPE_QUEUE_VISIBILITY` here (`session` keeps only this serve's own rows)
and `KBOX_MCP_QUEUE_VISIBILITY` on the KernelBox server (`all` | `anon` |
`self` | `off`). Neither can be widened from the browser. Withheld rows
still appear in `totals`, so the counts never lie even when the rows are
hidden.
- `KSCOPE_MAX_WORKERS` (default cap+1) — live worker processes, idle
  included (the default is the parallel cap plus the person slots plus
  1, at least 8); LRU-reaped past this, and any worker idle > 15 min is
  retired. A
  worker retired for the count alone, to make room for a spawn, leaves
  its lane at once and ends its orderly exit on a thread beside the
  spawn (`worker_pool._retire_beside`), holding its lane's lock until it
  is gone, so the spawn does not wait for it. Only one does so at a
  time, serve-wide (`_take_for_beside`): off its lane, it is seen by
  neither the count nor the byte budget, so while it exits the next
  count victim retires in line, the count overshoots by at most that
  one worker (the soft cap `_max_workers` allows), and the budget
  misses only its bytes. One retired for memory or for its idle time is
  gone before the spawn. A kernel's lane, other than a side lane, whose
  phase-B upgrade
  is outstanding is not reaped while its pending marker is under the
  parked build's lifetime old (`phased._MAX_LIVE_AGE_S`, 15 min), measured
  on the wall clock from the marker's `started`, which may be at most a
  minute ahead (`phased._FUTURE_START_S`). A collect that finds a manual
  build's side build busy reparks the build with a fresh lifetime and
  gives its marker a fresh `started` too (`phased.restamp_pending`) when
  that write succeeds. When it fails, as on a full disk, the marker keeps
  its old `started`, so the retry may find the worker retired and answer
  `upgrade_lost`. Past the parked build's lifetime the worker closes the
  parked build as its next op starts
  (`phased.reap_expired`), and the reap judges the worker as any idle one.
  The marker stays either way, so the kernel's gated ops still refuse, and
  a collect of a closed build answers `upgrade_lost` with
  `fallback: "recompile"`. The zygote's quiet check and a big read's choice
  of where to run still read any marker, however old
  (`_has_pending_marker`).
- `KERNELSCOPE_OP_FRESH=1` still cycles the (lane's) worker per op.

