# Lane cancel: every edge has one owner

This page describes how the serve cancels work on its lanes and shuts down without leaving a worker alive. Each
edge of a run's life (its spawn, its claims, the shutdown, a cancel by scope or by id) has exactly one owner, and
every reply that reports a decision waits until the run has settled. `serve/cancel.py`, `serve/lanes.py`,
`serve/dispatch.py`, `serve/op_runner.py` and `serve/worker_lifecycle.py` hold the code, and
[CONCURRENCY.md](../CONCURRENCY.md) describes the lanes themselves.

An earlier design fixed races one point at a time, around a per-run state machine (`_RUN_MOVES`, `_run_move`). That
machine still decides each run, but three races sat at edges it did not own: a shutdown could return while an op
was between `proc.start()` and installing its worker, a scope `blocking` cancel could answer `cancelled` while a
listed waiter took the lane after the holder's cancel and ran, and a second cancel of a finishing prelude could
answer `already` while the op was still discarding its worker. The rules below close all three.

## Rules

- **R1 — one decision per run.** A cancel and the op's completion race
  to one `_run_move`, and both replies derive from it.
- **R2 — a job's obligation ends at `job_exited`.** The existing
  `run.job_exited` is set when `_run_op` has left: after the spawn, the
  send, the result, every retire (`KERNELSCOPE_OP_FRESH`, ktime), and every
  worker it claimed and discarded. It is the job's one completion event.
- **R3 — a reply waits for the run to settle.** `_await_settled(run)` waits
  on `stop_settled` (a cooperative stop's pending decision), then `cleaned`
  (a canceller's kill and sweep), then the current job's `job_exited`. Every
  cancel reply that reports a decision goes through it: `killed`,
  `cancelled`, `cooperative`, `released`, and `already`. The op's own 409 does
  too. A first `killed` reply waits for its own kill and sweep
  (`cleaned`) only: the canceller claimed the job's worker, so the op's exit
  after `cleaned` holds nothing of a worker's.
- **R4 — the lane frees only after that.** `_run_end` clears `busy` only
  once the run is settled.
- **R5 — every spawn is tracked.** A spawn is a marker on the lane, set under
  `_lanes_lock` before `proc.start()` and cleared in a `finally`.
- **R6 — shutdown is moves.** It closes and decides every run in one hold,
  waits for live runs and spawn markers, then retires every worker.
- **R7 — a cancel decides only about what it names,** in one hold.

## Spawn marker (R5)

`lane["spawning"] = {"by": run or "prewarm", "done": Event, "proc": None,
"thread": current}`, set by `_ensure_worker` under `_lanes_lock`.

- **Guard** (under the same hold):
  - refused when `closing`;
  - refused when `by` is a run that is no longer `starting`;
  - refused when another marker is present (the lane lock already
    serializes spawners).
- **Owners:**
  - an op's `_run_op`, for its run in `starting`;
  - `_spawn_sassdump_worker`, for the dump-lane prewarm and its respawn after
    a cancel (`by = "prewarm"`, lane lock held, no run).
  - The edit warm-up goes through `_run_op` and needs nothing extra.
- **After `proc.start()`,** `proc` is recorded on the marker.
- **Install** (under `_lanes_lock`, in the `finally`):
  - normally, the worker goes on the lane and the marker is cleared;
  - if `closing` is set, or an exception fired after `proc.start()`, the
    spawner kills the child itself (kill path, sweep) and installs nothing.
  - The marker is cleared, and `done` set, on every path.
- **Takeover:** a marker whose `thread` is dead is taken over by shutdown,
  which kills the recorded `proc`.

So shutdown waits for every marker's `done`, and a
spawn that meets `closing` retires its own child.

## Claims

Claims stay where they are: they already take the worker off the lane under
`_lanes_lock`, and only the taker discards it. The claimants are:

- the canceller's `cancel` / `escalate` move;
- the op's `decide(claim)` and its retires;
- `_run_job_exit`;
- the reaper;
- shutdown;
- ghost release;
- the idle phase-B stop.

A worker with a job at it (its lane's `busy` is a live
run in `running` or `stopping`) is claimed only through that run's
moves. The reaper skips busy lanes, and shutdown claims only on lanes no
live run holds (below).

A worker found **dead** is swept like a killed one, whoever takes it, the
orderly path included: `_discard_lane_worker` treats any return that is not orderly as a kill.

## Shutdown (R6)

`server_close`, the one decider path, runs in this order. Ctrl-C and SIGTERM
(a stop by PID) both reach it, from the moment `make_server` returns, so a
stop during the boot is covered too. `serve()` turns a SIGTERM into the same
way out as Ctrl-C until the shutdown starts, and after that a SIGTERM does
nothing, so it never cuts the shutdown short. The serve exits 0, and no lane
worker outlives it.

1. **One hold of `_lanes_lock`:** set `closing`, then decide every live
   run by `by = "shutdown"`:
   - `queued`, `admitted`, `starting`: `cancel`;
   - `running`: `cancel`, which claims the worker;
   - `stopping`: `escalate`.
   - a prelude's `finishing` run (`final` false): `cancel`, or
     its op would go on to its own job.
   - A run already `cancelling`, `finishing` with its own answer, or
     `cancelled` is left to its owner. From here on, `_run_register` registers `cancelled`, the `hold`,
     `job` and `send` moves answer `cancelled`, and the spawn guard refuses.
2. **Outside the lock:** clean up every claim step 1 made (kill, sweep,
   `cleaned`), in parallel threads.
3. **Wait** for every live run's `ended` and for every spawn marker's
   `done`. A marker whose thread is dead is taken over.
4. **Retire every lane's worker** that no live run holds, claiming it under
   `_lanes_lock`. The retires run side by side, because an orderly retire
   waits up to 3 s for a busy worker: one after another, eight warm lanes
   took 15.7 s to stop, past the 10 s the hosted studio gives its serves
   (4.0 s side by side). The other steps still run in turn, so the whole
   shutdown has no fixed bound. A retire that raises kills its worker's
   process tree before the error goes on. No lane lock is needed: after step 1 no op can take a
   lane's worker. A history tail that still holds a lane lock does not touch
   the worker. This retire is orderly, except that a dead worker gets the
   sweep.
5. **Repeat 3 and 4** until no lane has a worker or a marker. The loop ends:
   step 1 stops every new run, job and spawn.
6. **Wait for detached workers.** A worker another path took off
   its lane (the idle reaper, a ghost release, a phase-B stop) is on no lane
   and in no run. Every installed worker is registered until its retire is
   over; the shutdown waits for the registry to empty, at most 15 s, then
   retires what is left itself. The reaper does nothing once `closing` is
   set.

A history tail that holds a lane lock cannot hang the shutdown, because step 4 takes no lane lock.

## Scope `blocking` (R7)

`cancel_payload(scope="blocking")` works in two phases.

**One hold of `_lanes_lock`.** List every live run on a lane about the
artifact, plus every run still taking its lanes (`queued`, or `admitted`
on another subject's lane). Then make each run's move in that same hold:

- `cancel`, which claims a running job's worker;
- or `stop` for a human's cancel of a running `recompile_upgrade` or phased `recompile` (the
  latter stops the op's own build by its nonce, [CONCURRENCY.md](../CONCURRENCY.md) "One decision, two replies").

**After the hold.** Do the cleanups and cooperative stops in parallel, then
`_await_settled` each run and build one row per run.

A listed run can no longer take a lane or start a job after the hold,
because `hold` and `job` answer `cancelled`. So the listed run never runs.

Before the hold, under `_pending_lock`, blocking also marks every
lane-op request of the artifact that the server has read but not yet
registered as a run (the caller's own, unless a human). `_run_register`
registers a marked request cancelled, and the reply has a `queued` row for
it.

The top-level `mode` is `cancelled` when any row stopped something, else
`idle`.

These keep their own path, outside the one hold:

- **The shared dump lane's row.** It keeps its grace and `expect`, and its
  `raced`. The dump lane is not one of the artifact's lanes, so a second hold
  there cannot bring back the waiter race.
- **Ghost rows** (released under lane locks).
- **An idle lane's background phase B** is not a run, and `blocking` does not
  list it.

## Request cancel by id (R7)

A **`cancel_id`** is the client's id for one press. The request key is new
and popped at the transport; it is not `req_id`, which liveedit already uses
per build to find its row in `lanes.pending`. **Every request a press
sends carries the same `cancel_id`**: a launch chain (recompile, then
run / ktime / trace), refcompare's three legs, a project save plus run, a
`sass_trace` plus `sass_trace_get`.

- **Registered at admission** (`LiveServer.admit`, before any side effect,
  `mark_supersede` included), for every request: lane ops,
  and `_SERVE_PROCESS_OPS` alike. The index maps
  `(actor, cancel_id)` to the set of admitted requests (several at once are
  allowed).
- **The tombstone is checked at admission,** first: a request whose
  `(actor, cancel_id)` is tombstoned answers 409 `stage: "cancelled"`,
  `code: "cancel_id"`, with no side effect.
- **`POST /api/cancel {"cancel_id": X}`** (with the caller's actor):
  - writes the tombstone `(actor, X)`, always;
  - decides, in one hold, every live request of `(actor, X)`: a lane run by
    its move; a request not yet registered as a run is refused where it
    waits, the way the closing rule refuses it;
  - `_await_settled` those runs.
  - A serve-process op that is already running cannot be
    stopped: its row says so (`mode: "running_unstoppable"`). Those ops are
    short.
  - The reply's `mode`:
    - `cancelled` / `killed` when a live request was stopped;
    - `idle` when none was live, and the reply adds `blocks_future: true`
      (the tombstone refuses later legs and a request not yet read).
- **Actor.** The key is always the canceller's actor. There is no wildcard:
  a human stops other people's work by name or scope. An agent therefore
  cannot tombstone or cancel another actor's id, and two actors that pick
  the same id never touch each other.
- **Tombstone lifetime: 15 min** (a press never outlives its op's timeout,
  and the pane never reuses an id).
  - Per-actor cap 256. A tombstone is never evicted before it
    expires, since its cancel promised `blocks_future`.
  - With the cap full, the cancel still decides live requests, writes no
    tombstone, and its reply says `blocks_future: false`.
  - A reply never promises more than it holds.
- **Serve-process ops** check their mark and start
  in one hold of `_pending_lock` (`admit_start`), so a cancel either
  refuses one or reports it `running_unstoppable`, never neither.
- **Supersede.** `mark_supersede` runs after the tombstone check, so a
  refused recompile stamps nothing.
- **The launch pane.**
  - It mints `cancel_id` per press and passes it in its launch params;
    each engine forwards it on every leg.
  - `cancelInflight` sends `{"cancel_id"}` once. With `blocks_future` true it
    stops asking; with false it falls back to a scope `blocking` call.
  - There is no re-ask on `idle`, because the tombstone covers later legs.
  - Engines stop at a leg answered 409 `cancelled`.
- **The MCP `cancel` tool** takes an optional `cancel_id`.
- A human's cancel by id of a running `recompile_upgrade` job
  stops its build cooperatively, as a cancel by name does. A request
  refused where it waits has its own `queued` row in the reply.
- **Old clients**, such as a tab loaded before the release, still send scope
  `blocking` with the re-ask. It keeps working under the one-hold semantics.

## Reply bound

A cancel's HTTP reply waits for `_await_settled` at most 10 s. After that it
answers its decided mode (the decision is already made) with `cleanup:
"pending"`. The lane stays busy, showing "cleaning up after a cancel",
until the cleanup is over (R4). The op's own 409 waits in full;
the kill and the sweep carry their own bounds.

The bound holds whatever the grace: the kill path joins its
cleanup for the bound alone. A cooperative stop runs on its own thread
too; when the build has not answered within the bound, the reply says
mode `stopping` (asked, not yet decided) with `cleanup: "pending"`, and the
op's own answer gives the outcome. A decided cooperative stop waits for the
job's exit like every other reply (a prelude that finished retires its
worker first).

## Who owns what

| thing | only writer |
|---|---|
| run state | `_run_move`: dispatcher, `_run_op`, canceller, shutdown step 1, ghost release |
| spawn marker | `_ensure_worker`: set, install, clear; shutdown: takeover of a dead owner |
| lane worker | the claimant, under `_lanes_lock`: the list above |
| tombstones, the admission index | `admit` / `admit_done`, `cancel_by_id`, under `_pending_lock` (taken before `_lanes_lock` when both are needed) |

## Known limits

- The GPU boundary: a dispatch already sent to a remote GPU may still finish, and the replies say so.
- The idle loop's write gate can re-key a queued project request.
- An idle lane's phase B is not listed by `blocking`.
- The launch pane has no "cancel the op ahead" link, though LiveEdit has one.
- The launch pane's source-ahead chain (a run, time, profile or trace
  pressed with edited source builds first). The pane is free while that
  build runs, so it shows no [cancel] link. Liveedit's cancel stops the
  build by name, and a stopped build fires nothing. The armed fire that
  follows a good build dispatches with a bag of its own and holds the pane
  busy with no link. The press's id and link are not carried across that
  chain.
