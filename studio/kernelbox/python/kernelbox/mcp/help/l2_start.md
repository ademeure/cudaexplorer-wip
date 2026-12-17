`l2_start`: the L2 state a launch starts from, one vocabulary for
the benchmark, ktime, the CUDA and SASS traces and NCU (2026-09-26).

- full-clean (the default): memset the scratch kernels are handed,
  then read a buffer no kernel is handed. L2 holds clean lines no
  kernel can hit.
- full-dirty: the read sweep, then the memset. L2 holds dirty scratch
  lines.
Both evict lines a kernel loaded with an L2 evict_last policy: the
sweep's own loads are evict_last (plain loads and the memset's writes
do not displace such lines), and a second pass demotes the sweep's
lines to evict_normal so they hold no L2 against the timed launch.
Worker protocol 10; before it, an evict_last working set
under ~32 MiB stayed in L2 through both preps.
- warm: the kernel's own previous run. After the full-clean prep,
  the same plan runs once, untimed and uncaptured, right before the
  timed or captured launch, with no prep between them. An item's
  `warm_steps` (plan steps, kernels by index into its cubins) run
  instead of its plan: ktime and the traces warm with the
  uninstrumented kernel that way, not the instrumented one they
  capture.
- none: no preparation. Whatever came before.
- invalidated: NCU only (profile_cubin), cache_control all.

The older l2_mode spellings are accepted too and keep their
operation: memset_read (full-clean), read (full-clean by the sweep
alone), memset (full-dirty), none. Send one of l2_start or l2_mode.

WHERE. `benchmark.l2_start` sets every timed launch; it needs the
per-iteration prep (a benchmark whose per-iteration prep is off
takes no l2_start and reports none). The item-level `l2_start` on
run_cubin / run_cubin_batch sets the first launch, whose outputs
come back (absent: no prep, as before). profile_cubin takes
`l2_start` invalidated or none, the same frame as cache_control all
or none.

WHAT WARM RUNS. The prep, the plan once, then the resets that give
the measured (timed or returned) launch what one launch sees, then
that launch. A first step that clears its outputs has the clear
done inside the prep, before the sweep, and the warm launch skips
its own.
- benchmark: the timed launch clears its outputs again in its own
  RUN, before its start event (a step with clear_outputs false
  keeps accumulating, as its iterations always did), and a plan
  with inputs has them copied in again.
- run_cubin item (ktime, the traces): every input copied in again,
  every output back to zeros or its seed. Each step's globals ops
  ride every launch, so they apply again.
Not restored: module state the plan does not name (a __device__
counter set at load) and worker scratch. Warm refuses a plan that
hands a kernel scratch ({'ptr': 'scratch'} or a tma_desc of kind
'scratch'), and the item's warm refuses repeat. It also refuses a
bfloat16 output when the plan's first step does not clear it (it
says false, or an output has a seed): that output cannot be put back
to zeros (widen it to int16). A kernel that keeps
state across launches should not use warm, as for benchmarks and
repeat.

WHAT THE RESETS DO TO L2. Each reset writes every byte of its
buffers before the start event. Those lines end up resident and
dirty whether or not the warm launch touched them. An input copy
also reads its source (another allocation), whose lines come in
clean. The measured launch starts from the warm launch's lines with
the reset buffers written over them, the last written the most
recent. When the reset buffers are lines the kernel itself touches
and everything fits in L2 with room to spare, that is what the
kernel's own previous run left, except that some lines it only read
are dirty. When they approach L2's size, or the kernel touches only
part of a large buffer, the resets evict part of the warm working
set, and the measured launch sees more misses and more dirty
evictions than a true back-to-back run. Use full-clean for a
repeatable cold start, none to see what came before untouched (no
prep, no reset; a step that clears still clears), and warm when the
kernel's buffers fit L2 with room to spare.

CHAINED LAUNCHES (`benchmark.launches` N > 1). The preparation runs
once per timed sample, before its first launch; launches 2..N start
from what the launch before them left, in L2 and in the outputs (a
seeded output the plan writes then drifts from its seed: kbox_help('plan')).
Under warm and none that keeps the state's meaning. Under full-clean
and full-dirty it does not: on the RTX PRO 6000 an 8 MB kernel read
6.94 us as one launch and 2.67 us per launch in a 32-launch chain
(its data stayed in L2), and a 537 MB kernel read 6% slower chained
(it wrote back the lines the launch before it left). Use chains with warm or none
if you want to preserve this state. The result says `l2_between_launches`
when a chain ran. These measurements used an RTX PRO 6000.

THE ECHO. A benchmark reports its own `l2_start` and `l2_mode`, and
one that ran a prep its version, `l2_prep`: 2 since worker protocol
10 (above); a result without it came from prep 1. Never compare times
from two preps: an evict_last kernel reads slower from prep 2. A
harness timed on the torch GPU-wall fallback says `l2_prep`
"fallback": its plain torch sweep is never a cold start. An
item that asked reports `l2_start` at the top level, and under warm
`l2_warm`: "steps" (its warm_steps ran) or "plan". A profile
reports `report.l2_start`, and one without it is refused. A client
that asked must refuse a result without the echo. A capture whose
launch hung or faulted returns no result to echo, so KernelScope
records `l2_start: unconfirmed` and the asked state as
`l2_start_requested`. server_status.capabilities:
run_cubin_l2_start, run_cubin_l2_warm_steps, profile_cubin_l2_starts.
