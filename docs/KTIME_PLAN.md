# ktime: the design contract

ktime times a kernel at the level of its SASS. It rebuilds the kernel with clock stamps at chosen points,
runs the base build and every instrumented build in one KernelBox dispatch, and reports, per warp, where
the warp waited, for how long, on which producer instruction, and when each part of the kernel ran.

This page is the contract the code follows. Comments in the code cite its decisions by number (D1 to
D23), so each decision keeps its number here. The engine is `studio/kernelscope/src/lineinfo_split/ktime/`,
the readers of a stored capture are `studio/kernelscope/src/lineinfo_split/ktime_*.py`, the studio's ops
are `studio/kernelscope/src/lineinfo_split/serve/ktime_*.py`, and KernelBox's entry point is
`studio/kernelbox/python/kernelbox/ktime.py`. The agent guide beside the engine,
[ktime/AGENTS.md](../studio/kernelscope/src/lineinfo_split/ktime/AGENTS.md), lists the rules for changing
it. The `ktime` help topic of the KernelScope MCP server is the user-facing reference.

## What a capture promises

- **The user's rows keep their schedule.** Every row of the original kernel keeps its opcode and operands
  byte for byte. Its control word changes only in the few documented ways of D7, which keep the sum of
  stalls. Inserted rows use only fixed-latency instructions, so a capture never consumes a scoreboard
  before the exit epilogue.
- **The default capture touches no memory before the exit.** The `detailed` mode with `loops: "last"`
  keeps every stamp in a register and stores them all in the exit block (D3, D5). The exception is a
  kernel with mbarrier waits when the request leaves the choice open (D23).
- **The output must not change.** A capture whose instrumented output differs from the base run's beyond
  the plan's tolerance is refused, unless the base kernel's own two launches already differ (a clock or a
  latency sample), and then that output is named as unchecked.
- **Every refusal has a name** (D13), and a point that cannot be timed is reported as not timed, with the
  reason, rather than dropped silently.

## Capture modes

The request field is `capture_mode` (`--capture-mode` in the `kernelscope ktime` command). The modes are
`detailed` (the default), `lifetime`, `hang`, `probe`, `direct` and `counters`.

| Mode | What it records | When to use it |
| --- | --- | --- |
| `detailed` | A pre and a post stamp around each chosen wait, kept in registers until the exit | The normal choice wherever the kernel has free registers |
| `lifetime` | One 16-byte record per warp: entry and exit clocks and global timers | Warp lifetimes at the lowest cost |
| `hang` | Every stamp stored the moment it is taken, read back while the kernel still hangs | A kernel that deadlocks or livelocks |
| `probe` | Stamps inserted at source level, one store per firing | Kernels the SASS-level capture cannot time per iteration |
| `direct` | `hang`'s immediate store, with registers taken from each point's dead window | A kernel at its register cap, ideally in one build |
| `counters` | A sum and a count of cycles per point, per warp, beside the lifetime record | Mean time per pass, with no timeline |

## The decisions

### D1: the capture primitive

A stamp is `CS2R.32 Rd, SR_CLOCKLO`, a fixed-latency read that is never scoreboarded and lands as it
issues. It is always the 32-bit form, because the 64-bit form writes a register pair. On an arch whose
schema has `CS2UR`, the stamp goes straight into a uniform register. Otherwise an `R2UR` can move it to a
uniform register, placed at least six cycles after the read. `SR_CLOCKLO` is a free-running 32-bit
per-SM counter, so the reader unwraps it per warp and never compares raw clocks across SMs. On sm_75, sm_80 and sm_89, `R2UR` is scoreboarded, and the planner accounts for that.

### D2: points and their ranking

Each static site has a stable `point_id` and a kind: `sb_wait` (a row with a nonzero wait mask),
`mbar_wait` (an mbarrier try-wait loop, bracketed outside the loop), `bar` (block and cluster barriers),
`entry`, `exit` and `region`. The planner ranks points and takes as many as the register budget allows,
waits on variable-latency producers first. A request can force or skip points and kinds (D2.1), and add
point classes (D2.2), `__sass__` block boundaries (D2.3), marks and brackets (D2.4) and profiled sections
(D2.5).

### D3: storage in registers

One liveness analysis per function decides where each stamp lives. A stamp needs a home that is dead
from its capture row to every reachable exit: a free uniform register first, then a free R register.
Functions whose control flow cannot be resolved refuse by name.

### D4: measuring a wait

The wait shape (`--wait-shape`) is `auto` by default. A bracket puts a stamp before the waiting row and
one after it, with the waiting row's stall split between them so the total is unchanged (D4.1). The
`waitmove` shape moves the wait onto the second clock read, right before the waiting row (D4.2). `auto`
brackets, and moves the wait where the waiting row has no slot after it. A stamp can often take a free issue slot at no extra cycle (D4.3). The
latency mode `exposed` reports the cycles the warp stood still, while `total` also stamps the producer and
reports issue-to-consume latency (D4.6, D4.7).

### D5: the exit epilogue

The exit block computes the warp's slot, stores every home with as few wide stores as it can, and issues
its variable-latency reads first so the stores do not wait on them. Lifetime and counters records use a
single `STG.E.128` per warp.

### D6: sharding

When the points outnumber the homes, the planner splits them into shards, each a separate build that
keeps the anchor points, and runs all of them in the same dispatch as the base build.

### D7: schedule preservation and verification

An identity gate compares every instrumented build with the original and refuses any change to a user
row other than the documented stall splits, the wait a `waitmove` shape moves, a bracket waiter's yield raised to
one, and a read barrier set on one of the kernel's last stores. The declared register count may rise
only while the grid still takes the same number of waves on the GPU's SMs, unless the caller forbids
growth or allows lower occupancy.

### D8: loops

The `loops` field chooses what a point inside a loop keeps: `last` (the default, the last firing),
`immediate` (every firing to a ring in global memory), `ring` (early and recent firings in a per-warp
ring in shared memory, D14) or `early`. A loop's body includes the callees that a call inside it
reaches.

### D9: mbarriers and barriers

An mbarrier try-wait loop is bracketed outside the loop, so its polling cost stays honest, and the
arrive and expect sites on the same barrier are attributed to it. `BAR.SYNC` and the cluster barrier
get the same bracket. A deferred barrier holds the warp at its first row outside the register-only
class, and the bracket is placed there.

### D10: attribution

For each `sb_wait` point, the producer rows that set the awaited scoreboard and reach the wait are found
statically, with their source lines. The summary ranks waits by their share of kernel time and names
their producers.

### D11: the artifact

A capture is a `kernelscope/ktime@1` JSON document: the arch, the clock domain, every point with its
kind, site, producers, storage and statistics, and per-warp records. The studio's readers, the CLI's
reports and the UI all read this one document.

### D12: where it runs

The patch goes through the inline-SASS build path with an exact schedule. Each `/api/ktime` operation
builds in a fresh work directory under the artifact and removes it when it ends.

### D13: refusals

Every refusal has a stable code and a message that names the fix, for example `ktime_no_budget` when no
register can hold a stamp and `ktime_call_rel` for a call the edit cannot follow. A refusal of one
capture path names the other path in its hint.

### D14: the shared-memory ring

With `loops: "ring"`, every eligible point stores each firing into a per-warp ring in shared memory with
one `STS`, and the exit block copies the ring to the global buffer. A ring that wraps keeps its early and
its most recent batches.

### D15: hang capture

`capture_mode: "hang"` stores every stamp as it is taken. KernelBox reads the buffer several times while
the kernel still runs under a short watchdog, then kills the worker and reads it once more
(`studio/kernelbox/python/kernelbox/_hang_salvage.py`, help topic `salvage`). The capture raises the
declared register count by four.

### D16: probe capture

`capture_mode: "probe"` inserts the stamps in the source rather than the SASS and pays one store per
firing. It works on kernels the SASS capture cannot time per iteration. Neither path falls back to the
other.

### D17: direct capture

`capture_mode: "direct"` stores each stamp immediately, like hang, but takes its registers from the
point's own dead window, so a kernel at its register cap can be timed without raising its count. A point
with no free pair at its site is reported as not timed.

### D18: dual-copy builds

With a warp filter, the function gets two bodies: the original, byte-identical, for warps outside the
filter, and the instrumented copy for the warps being timed. A prologue branches each warp to its body
(`ktime/dual.py`, `ktime/dualcopy.py`). `dual_copy` is `auto`, `on` or `off`.

### D19: the spill fallback

When direct or hang capture cannot find registers, a point can fall back to keeping only its last firing
rather than going untimed.

### D20: block ranges

`blocks: [first, last]` times only those blocks. Every other block runs the exact original SASS behind
one branch on the block index, and only the timed blocks' records are read back (`ktime/blocks.py`).

### D21: the ring drain

With `loops: "ring"`, `ring_drain` copies the ring to global memory while the kernel runs, a quarter of
the ring at a time with a bulk copy, so a ring that wraps keeps every batch. `KTIME_RING_DRAIN=1` makes
it the process default. The serve, MCP and CLI do not expose the field yet.

### D22: counters capture

`capture_mode: "counters"` adds, per warp, each counted point's cycles to a sum and one to a count. The
report divides them and converts cycles to microseconds at the warp's own SM clock rate, which the
lifetime record measures. These are sums and counts, not waits or a timeline, and every surface says so
(`ktime/counters.py`).

### D23: when the request leaves the choice open

A serve request that sets no mode and chooses no points is examined first
(`ktime/driver/modepick.py`). If the function has mbarrier waits, the capture stamps those alone, beside
each warp's entry and exit, as `detailed` with `loops: "ring"`. Otherwise it runs the default capture.
Where the waits all spin, the ring takes none of them (each wait's two stamps sit in different
blocks, D9), so the plan's loops run as "last" and each wait keeps its last firing on each warp.
There the plan preview and the stored capture say "Mbarrier waits only, last firing." with a hover
that names the last firing instead of the ring (`modepick.planned_note`).

A request that names every kind of point and no mode is counted the same way, and runs as Direct
(`loops: "last"`) on a GPU that Direct builds for, where Detailed would time fewer than half of its
points and Direct more (`modepick.direct_instead`).

A full check (`check: "full"`) makes the same count as the capture, for either pick, and checks the
request it picked on the same resolution of the launch, plan and arguments, held cubin included
(`serve/ktime_ops.py:_picked_capture`), so it evaluates a stale plan once and checks the build the
count read. Its 60 s target leaves the count out, so the census and the planner keep their share.
That check is the reply, blocked or not, and its `capture_fallback` says what was
picked, as a check of a mode the request named would be: a ring with no scoreboard free is listed
as blocked there, though a capture then runs it as Direct's log. The fast check (`check: true`)
answers from one decode in seconds, plans nothing and names no points, so it makes no count.
