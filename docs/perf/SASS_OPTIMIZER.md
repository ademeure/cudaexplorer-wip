# Local SASS optimization on Blackwell

Use **Optimize → Search effort → Obvious improvements only** to keep the compiler schedule
outside a small edit. Start with one category when comparing patches. A model win can still
lose on a GPU. Check the output and time the same workload with the same launch parameters.

The hardware preset uses its own whole-kernel planner. Leave `effort`, `categories` and
`region` out of hardware requests so the recorded `below_contract` verdict describes
the final bytes. Force still lets you measure a hardware plan with no predicted gain.
Public serves offer control-word refills only. Use a private serve for search and renaming.

## What can change

The request to `kbox_reschedule` takes `effort="obvious"` and an optional `categories` array.
The default selects `latency` and `banks`. With reordering disabled the default is just `banks`.
The mode rejects force. An explicit register count is a ceiling. With no count the planner
keeps the existing register limit on resident warps. Shared memory and launch geometry can
limit residency further.

| Category | Scope of one invocation |
| --- | --- |
| `latency` | Move a waiting instruction behind independent work or interleave two scalar floating-point chains within 12 rows. A load that would overwrite a live operand can use a different temporary if its lifetime and the budget allow it. The wait moves with its instruction. Interleaving may change stalls and yield. |
| `banks` | Add hints on at most 16 instructions. The same operand port on the next instruction must read the register and another distinct read must compete for its bank. The editor checks encoding legality and reuse lifetime. |
| `scoreboards` | Move one wait bit to the first dependent read, overwrite or existing wait. Rust traces all pending results on that scoreboard back to a known drain. A read barrier on the same index, an intervening setter, a counted dependency, an unknown result or a control-flow boundary can prevent the change. The order, stalls and scoreboard assignments stay fixed. |
| `coalesce` | Replace one group of 4, 8, 12 or 16 plain adjacent 32-bit global loads with guarded vector loads. This experimental choice requires a whole kernel and can change its instruction count, register mapping and control words. |

The [Rust planner](../../sass-isa/sched_rs/crates/sass-sched/src/optimize/local.rs) scans bounded
windows. It retains six candidates each for motion and delayed waits. The editor requires a
saving of at least eight predicted cycles under both the hit and 400-cycle load models for
either change, with no increase in the static stall sum. Bank hints have a separate test.
The editor checks the final schedule with `sass_sched` and reads the emitted instructions back.
The compiler-backed tests (`studio/kerneltools/tests/test_sass_optimizer.py`) include the
two load pairs, a wait-only change, a bank-only change, a partial warp and a loop.

## Guarded loads

Rust returns at most 32 groups, widest first and then earliest in the kernel.
It compares byte offsets, even when ptxas issued the loads out of address order.
Every word must be present exactly once. The instructions must use the same descriptor and
64-bit address and have distinct destinations. Predicated, strong, volatile and non-scalar
forms are outside this pass. Treat the inputs as ordinary race-free memory. Widening changes
the transactions and is inappropriate for a protocol that observes separate loads.

The editor looks for an aligned destination block among free registers and destinations
overwritten by the group. It follows scalar uses through overwrites, rejecting a remapping
when it cannot account for an operand. On sm_120a, eight words at a multiple of 32 bytes
can use `LDG.E.ENL2.256`. The other supported form is `LDG.E.128`. Two or more vectors in
one group share the check. An effective address with a nonzero displacement uses the
corresponding low-bit comparison on the base.

The check runs as early as its inputs and any bounds exits allow. A warp vote sends the
whole active warp to the original scalar loads after the terminal EXIT if any active lane is
misaligned. The scalar path uses the same register map and branches back to the first
continuation instruction. The fast path falls through. The listing can have an early
predicated exit and one uniform loop returning to the first load. For that loop the check
and vote run once before entry. Each trip still branches on the saved predicate. Every
update to the low address word must preserve alignment, such as a 256-byte increment.
Unsupported control flow, an unavailable predicate or an incomplete proof leaves the
group unchanged. The report omits a linear makespan because the two paths are exclusive.

## GB202 measurements

These are experiments on an RTX PRO 6000 Blackwell workstation GPU with 188 SMs.
The compiler was CUDA 13.5.37 targeting sm_120a. Numbers are median paired changes in
elapsed time relative to the named input. Negative values mean a shorter runtime. The two
columns are separate runs at different residency limits.

| Input and change | 4 warps per SM | 48 warps per SM |
| --- | ---: | ---: |
| Two load pairs with an artificial early dependency, rename alone | −0.02% | −0.07% |
| Same input, rename and move the waiting FADD past the second pair | −25.06% | −4.49% |
| Same four loads already in issue order, undo an artificial early wait by changing two mask bits | −24.83% | −4.38% |
| Two artificially serialized six-FFMA chains, interleave while keeping four-cycle stalls | 0.00% | +0.02% |
| Same chains, interleave and reschedule stalls | −1.61% | +1.00% |
| Same chains, also restore 16 reuse hints | −3.04% | −0.62% |
| Compiler order with reuse removed, restore 16 hints alone | −1.43% | −1.37% |
| Compiled mixed MUFU and FFMA kernel, replace only the scoreboards | +16.70% | +1.74% |
| Same kernel, also replace stalls and yield | +16.72% | +1.57% |
| Same kernel, keep compiler scheduling and add four read barriers with one shared wait | 0.00% | +0.23% |

The first three comparisons isolate two ways to recover the same bytes. The input has
two pairs of loads separated by 256 KiB. In the first case the later pair overwrites R6,
so the earlier value moves to the unused R10. Three instructions change positions, the
control words travel with them, and the kernel still uses 14 registers per thread. At the
lower residency the median fell from 21.397 to 16.034 µs. In the wait-only experiment
SB2 moves from the third load to the FADD two instructions later. The two cases deliberately
introduce a missed opportunity. They measure recovery, not a gain over unmodified ptxas.

The mixed kernel has four independent exponential chains and two floating-point accumulators.
The compiler input triggered four S4 findings for overwriting load addresses without a
read scoreboard. It served as the hardware reference. All edited variants in the table passed
the schedule checks. Adding just the read dependencies kept runtime close to the reference.
Rebuilding the scoreboards introduced waits during the initial six loads. At low residency,
Nsight Compute reported long-scoreboard stalls rising from 23.56% to 35.32% of active warp
cycles. Almost the entire regression survived with compiler stall and yield bits intact.

For eight independent exponential chains with 128 MUFU instructions, the experiment imposed
minimum stalls of 2 through 8 cycles after MUFU while keeping the rest of the words fixed.
There was no consistent improvement. At eight cycles, time rose 6.65% at low residency and
0.25% at high residency. The low-residency MIO throttle metric fell from 29.28% to zero
while the fixed-wait metric rose from 4.98% to 56.06%. At high residency those changes were
76.46% to 66.15% and 0.74% to 8.98%. These counters cannot identify which individual FIFO
was full. The optimizer does not impose a global MUFU stall minimum.

### When the smaller schedule wins

For whole kernels, Balanced and Thorough try the local latency and wait edits when the miss
estimate still exceeds the hit estimate by more than one 400-cycle load. The smaller edit wins
if it reduces the miss estimate and does at least as well for hits. This comparison applies
when renaming is enabled, the kernel has a fixed register budget and Force is off.

In a separate 31-round comparison on the two-pair input, the broad schedule alone reduced
runtime by 23.32% at four warps per SM but increased it by 6.58% at 48 warps. The selected
local edit reduced runtime by 25.05% and 4.51% respectively. All three versions used
14 registers per thread. The local version issued all four loads before waiting. The broad
one still waited before the fourth load.

### Compiler-generated scalar loads

These inputs are ordinary compiled weighted sums. Each thread reads adjacent floats.
The loop reads eight words per iteration and advances the address by 256 bytes.

| Kernel and base alignment | Emitted fast path | 4 warps per SM | 48 warps per SM |
| --- | --- | ---: | ---: |
| 8 words, aligned | One 256-bit load | −11.92% | −10.46% |
| 8 words, shifted by 4 bytes | Scalar fallback | +4.50% | +0.39% |
| 16 words, aligned | Two 256-bit loads | −35.16% | −48.19% |
| 16 words, shifted by 4 bytes | Scalar fallback | +3.53% | +0.37% |
| 64 loop iterations, aligned | Two 128-bit loads per trip | −2.12% | −71.16% |
| 64 loop iterations, shifted by 4 bytes | Scalar fallback | +5.57% | +0.64% |

The 16-word case kept 34 registers per thread. At high residency median runtime fell from
10.204 to 5.279 µs. In a separate 188-block profiler run, global-load requests fell from
12,032 to 1,504 and sectors from 385,024 to 48,128. With the four-byte shift both versions
issued 12,032 requests. The loop kept 24 registers and went from 49.872 to 14.382 µs at high
residency. Its effective starting displacement was −16 bytes. Its overlapping input windows
make it a favorable cache workload. The 8-word kernel used 34 registers after the edit,
up from 24, with unchanged register-limited residency.

### Measurement method

- Launch 128 threads per block. Use 9,024 blocks for the short kernels, 4,512 for the
  16-word kernel and 1,504 for the loop. Reserve 65,536 bytes of dynamic shared memory per
  block for low residency and zero for high residency. The CUDA driver occupancy query gave
  the limits in the tables. This also changes the available cache partition.
- Initialize inputs with deterministic random floats and compare every output bit before
  timing. For the alignment checks, compare eight word offsets on seven kernels, including
  mixed alignment within a warp, a displaced base, and an early exit after 4,097 active
  threads. All 56 comparisons matched. A mixed-alignment warp kept all its scalar loads.
- Warm each implementation for 250 launches. Shuffle implementation order within each
  round, discard a warm round and use CUDA events over 64 launches per sample, or 32 for
  the loop. Use 37 rounds, or 31 for the loop and the isolated hint restoration. Take
  the median of the per-round percentage changes. Clocks and caches ran normally.
- Profile counters separately from timing. The request counts above use
  `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`. The opcode-specific instruction
  counter did not count the 256-bit form on this GPU.
- The small service tests applied the same five measured cubins byte for byte through
  KernelScope patch history. In one process the first request took 10.8 seconds including
  scheduler initialization. Subsequent requests took 0.17 to 2.42 seconds. These are
  observations on a shared CPU host, not a latency guarantee for larger inputs.
