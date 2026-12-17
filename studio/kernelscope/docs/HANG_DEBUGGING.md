# Debugging a kernel that deadlocks, livelocks or crashes

A kernel that never finishes used to come back as a bare watchdog timeout:
"Kernel execution timed out after N s", and one that faults as a bare
CUDA 700. Now three capture verbs show where every warp is when the
watchdog fires or the fault stops it, and whether it still moves.

| Verb | What you get | Use it for |
|---|---|---|
| ktime, `capture_mode: "hang"` (the launch pane's "hang" mode) | Per warp: every timeline stamp up to the hang, the wait it never left (a pre stamp with no post), `stuck` / `spinning` / `exited` / `never started`, and which of its lanes already left, through which EXIT. Verdict: deadlock, livelock, both, or completed. | "Which warps are stuck where?" across the whole grid, in SASS terms. |
| run, `hang_snapshot: true` | The same capture, run from a run's own keys, with a compact `hang_snapshot` block on the run's reply: warps grouped by where they stopped, with source lines ([From a run](#from-a-run-hang_snapshot)). | An agent whose run timed out, asking the same question in one call. |
| CUDA trace (`/api/trace`) | The source-level value trace up to the hang; its frontier is the line each thread last reached. The badge says deadlock or livelock. | "What was this warp computing when it stopped?" |
| SASS trace, `capture_mode: "crash"` (the "Capture mode" setting) | Every register write of the chosen warps (a block and a warp in it, or a global range), up to a fault or a hang; per warp the last row that wrote, the row after it and the rows ahead. | "Which instruction faulted, with which address?" and "what did this warp do just before it hung?" ([SASS_TRACE.md](SASS_TRACE.md) §9) |

All need a KernelBox server that advertises `run_cubin_salvage`, and the SASS
trace's crash mode also needs `run_cubin_salvage_on_error`. KernelBox's side of
the contract is `kbox_help('salvage')`
(`studio/kernelbox/python/kernelbox/mcp/help/salvage.md`), and
[LIVE_LOOP.md](LIVE_LOOP.md) describes the live loop around it.

## How it works

1. **The kernel writes as it goes.** A capture that keeps its data in
   registers until the exit writes nothing for a warp that never exits.
   So hang mode stores every stamp the moment it is taken. The CUDA
   trace always wrote its records as it ran.
2. **The memory outlives the kernel.** The MCP server process allocates
   every output arena with `cuMemCreate` in its own CUDA context; the
   worker daemon that launches the kernel only imports an fd. Killing
   the worker unmaps its view and nothing else.
3. **KernelBox reads the buffer at the watchdog** (`salvage`): N times
   while the kernel still runs (0.25 s apart), then once after it kills
   the worker. Bytes that change between the live reads belong to warps
   that still move (a livelock, or a kernel that needs more time);
   bytes that stay put belong to warps that wait (a deadlock).
4. **Each warp counts its lanes.** The lanes it launched follow from the
   block shape (a partial last warp of a block has fewer); at entry it
   also records them with a vote over every lane, before any branch, as
   a check. Every EXIT ORs the lanes leaving there into its own word. A
   warp has left only when every lane it launched is in those words:
   lanes that diverged away before an EXIT and hang where no stamp sees
   them keep it from reading as exited.

Measured on the B300 before anything was built on it: while
a kernel in another process spins on a buffer, a copy of that buffer
from the owning process takes 0.01-0.07 ms and sees the kernel's
progress; after SIGKILL of the kernel's process, and after a CUDA 700
fault, the bytes are still there.

## The design choices, and what was rejected

- **Where the data lives.** Chosen: the device arenas the MCP server
  already owns (L2-speed stores, no new buffer kind). Considered:
  host-mapped pinned memory, which the CPU can read with no CUDA call
  even if the GPU wedges, but every stamp would cross PCIe and perturb
  the timing far more; the arenas already survive the worker, so it
  buys nothing for a hang.
- **When to read.** At the watchdog, before and after the kill. The
  worker has its own deadline, which destroys its CUDA context and so
  ends the kernel. With the two deadlines equal, the worker won the
  race on the B300 and every "live" read saw a dead kernel. While
  salvage is armed, the worker's deadline sits past the server's.
- **How the kernel writes.** Plain `STG`, never `USTGR`: a release store
  waits for the warp's earlier memory operations, so it would order the
  kernel's own traffic and could hide the race being debugged. Stamps
  are 64-bit (`CS2R` of the 64-bit clock, `STG.E.64`): a hang capture
  runs for seconds, and `SR_CLOCKLO` alone wraps every 2.1 s on the
  B300. The registers are fresh ones above the kernel's ceiling, so no
  user row reads or writes them; every store is read-armed on one
  scoreboard, and every capture waits on it before reusing its register.
- **How a warp says it left.** Chosen: the lanes it launched (a vote at
  entry) against the lanes that left (each EXIT ORs its ballot into its
  own word with `REDG.E.OR`). Rejected: the exit id alone, written when
  every ACTIVE lane leaves, which cannot see lanes that diverged away
  before the EXIT; one shared lanes word (the same one reduction per
  EXIT, but it loses where the lanes left); each lane's own bit
  (`S2R SR_EQMASK`, a scoreboard round trip per EXIT; the ballot is a
  fixed-latency VOTE). The rows in front of an EXIT read its guard, so
  they take none of the stall that covers the guard's writer: on the
  B300 the old rows read a stale predicate and stamped an EXIT no lane
  took.
- **Why not a GPU core dump.** `CUDA_ENABLE_USER_TRIGGERED_COREDUMP`
  gives every warp's PC and registers at one instant, with no
  instrumentation. It shows where warps are, but not their history or
  whether they still move, and it needs the debugger backend and
  cuda-gdb to read. It remains a possible complement.
- **Why not "release the warps" instead.** A host flag the kernel polls
  could send hung warps to the exit block, but a warp blocked in
  `BAR.SYNC` or an mbarrier wait polls nothing.

## Reading a result

- `DEADLOCK: 1 warp stuck in bar at 0xd0; 1 warp stuck in bar at 0xe0`
  (two warps that call `__syncthreads` on different paths): the two warps wait on different named
  barriers. Each warp's row names the wait it is in; click a card row to
  pin that point in the SASS pane.
- `LIVELOCK: 4 warps spinning at sb_wait at 0x160`
  (warps that spin on a flag nobody sets): the loop's stamps keep moving between
  the reads. A kernel that is merely slow reads the same way: give it a
  longer `timeout` to tell them apart.
- `never started` warps belong to CTAs that never got an SM slot,
  usually because hung CTAs hold them all.
- `LIVELOCK: 2 warps spinning at sb_wait at 0xd0, 2 of their 64 lanes
  left through EXIT at 0x30`: lane 0 of
  each warp returned early, the others spin. A warp's row label says
  "1/32 left", and its `lanes` field has the masks per EXIT.
- `DEADLOCK: 2 warps last at exit at 0x4e0, 16 of their 64 lanes left
  through EXIT at 0x4e0` (capture narrowed to barrier points): the other 24 lanes of each warp hang where no stamp
  sees them, so nothing they store moves. "Stuck" here means "no stamp
  moved": stamp more points (`points`) to tell a wait from a spin.
- `HANG: the launch ran past its watchdog, yet every warp that started
  has left, lane by lane`: with warps that never started, the kernel
  needs more time than the watchdog; without, it ended as the watchdog
  fired.

## From a run: hang_snapshot

`run {name, function, ..., hang_snapshot: true}` (`POST /api/sassrun`)
runs the kernel once as the hang capture above. It takes the run's own
kernel and launch keys (`plan`, `shape`, `grid`, `block`, `shmem`,
`dims`, `args`, `input`, `gpu_type`, `cooperative`, `patch_id`,
`version_id`, `expect_version`, `stored_launch`), and the run's
`timeout` is the watchdog (default 5 s; a plan's `timeout` is not read,
as for any ktime). The serve hands them to the ktime op with
`capture_mode: "hang"`, so the build, its memo, the one dispatch with
KernelBox's salvage and the stored capture are ktime's. The reply keeps
a run's shape and adds `hang_snapshot`:

- `what` and `instrumented`: the two sentences below, on every block. A
  fault's `what` says where each warp was when the kernel faulted.
- `verdict` and `headline`: the capture's (deadlock, livelock,
  deadlock+livelock, hang, or fault), and `states`, the count of warps in
  each state.
- `watchdog_s` (the watchdog that fired, which a shared machine's person
  limit may have cut) and `live_reads`.
- `warps`: one row per place where warps stopped, stopped warps first.
  `warps` is their global warp indexes as ranges (`"0-3,8"`; warp `w` is
  in CTA `w // warps_per_cta`) and `count` how many. `state` is `stuck`
  (no stamp moved between the live reads), `spinning` (stamps moved),
  `exited`, `never started`, or `in flight` after a fault. `last` is the
  warp's last stamp: its `pc`, SASS `row`, the row's `sass` text and the
  author's source `line` (`k.cu:14`). `waiting_in` is the wait it entered
  and never left, with `at_or_after` where the record cannot tell the
  wait from a row past it. `lanes` holds the `launched` and `left` masks,
  and `left_through` lists the EXITs the left lanes took. At most 32 rows
  are listed, and `rows_left_out` counts the rest.
- `run_id`: the stored capture. `ktime_get {run_id}` reads it whole, and
  the Warp timeline opens it.

A hang is `ok: false` with code `kernel_hang`, and a fault is
`kernel_fault`. A launch that finished inside its watchdog is `ok: true`
with `hang_snapshot {verdict: "completed", note, what, instrumented,
run_id}`, whose `what` says it lists no warp positions, and its outputs
are not judged: run again without the key for a judged run.

What the block holds, and what it does not. It holds each warp's
position and lane masks. It has no barrier state and no register values,
and it is not a core dump. For a fault, KernelBox's `coredump` item key
(`kbox_help('coredump')`) names the faulting instruction. The kernel
runs instrumented: hang mode adds registers, which may lower occupancy,
and a store at every stamp, which changes timing, so a hang that depends
on timing may not reproduce, or may look different.

What it refuses, before anything is built:

- `bench` and `sol`, because an instrumented launch's time is not the
  kernel's. `compare`, `ref`, `ref_launch`, `numscope`, `repeat`,
  `input_checks`, `sanitize`, `same_as`, `same_as_outputs`,
  `static_audit`, `phase_a`, `early_run_token` and `cubins` are refused
  too, each with its reason (code `hang_snapshot_refused`). Keys that
  only shape a judged run's reply (`readback`, `capture`, `remember`,
  `session`, `download_files`) are ignored, and so is the MCP `run`
  tool's own `capture: "outputs"` default.
- A KernelBox server that does not advertise `run_cubin_salvage`, with
  code `salvage_unsupported` naming the capability. With no KernelBox
  configured, the run's own `mcp-config` refusal.
- `dry_run: "submit"`. A `dry_run: true` answers the plain dry run (what
  would launch) plus `hang_snapshot.would_run`, which says what the
  capture would run and whether this client's cached capabilities list
  `run_cubin_salvage`. It builds nothing and asks KernelBox nothing.

Without the key, or with `hang_snapshot: false`, a run never imports
`serve/hang_snapshot.py` and sends KernelBox the same request it sent
before the key existed. Why not a judged run with a snapshot beside it:
the run's record, digests and stale-stack checks would describe the
instrumented cubin, which is no version of the kernel, while the ktime
op already resolves the same launch, builds and checks the hang cubin
and stores the capture where the Warp timeline reads it.

The run op's time limit holds the whole call, the build included, so a
cold build behind a long GPU queue can pass it. `ktime {capture_mode:
"hang", total_timeout}` asks for a longer one.

## Costs and limits

- Hang mode builds for sm_90a and the Blackwell arches. On sm_80, sm_86,
  sm_87 and sm_89 (A100, A10G, L4, L40S) a global memory op reads a
  descriptor pair its text does not print, and no OR reduction can name
  one, so the ktime op refuses with `ktime_arch` before the
  build and before any GPU is asked to boot. A run's `hang_snapshot`
  passes that refusal on, and its dry run gives the same refusal.
- Hang mode adds 4 registers (5 when the first free one is odd), and so
  allows lower occupancy by default; the build warning says what it
  cost. A lower occupancy can change which CTAs are resident, so a
  residency-dependent deadlock may look different under it.
- Every stamp is a CS2R and an STG.E.64 at the capture, plus the
  scoreboard wait: fine for finding a hang, not for measuring cycles.
- A stamp whose store would sit inside an operand-reuse window is not
  stored; the build names it.
- Lanes that leave through an EXIT that is a branch target, by branching
  straight to it, skip the rows in front of it and are not counted; so
  are the lanes of an EXIT whose rows could not be placed. A warp whose
  lanes left that way reads `exited` when the launch returned, and
  `stuck` in a hang: the headline then ends "lanes that leave through
  EXIT at ... are not counted". The count never counts a lane that
  stayed, so a hung warp never reads as exited.
- `@!P0 EXIT P1` (sm_100a and later) counts the lanes that hold the guard
  AND the operand, and writes no exit id.
- Every warp gets a record when the grid's records fit the read-back
  budget (`readback_bytes`). When they do not, the build captures the
  first CTAs that fit and warns (`hang_buffer_budget`). The
  headline and `hang.not_captured` name the CTAs that were not
  captured, and none of their warps counts as `never started`. The
  verdict is over the captured warps only. When every captured warp has
  left but the launch still hung, the headline says the hang may be
  among the warps that were not captured. Its Fix names the
  `readback_bytes` that captures every warp, or fewer points or a
  smaller grid when that is past the most `readback_bytes` takes. A
  grid too big for even one CTA is still refused.
- The watchdog is the run's `timeout` (default 5 s; the server caps it at
  60 s, and a background caller's at 2 s).
