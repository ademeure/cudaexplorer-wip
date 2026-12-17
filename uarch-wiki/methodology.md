---
updated: 2026-12-17
---
# Methodology

The rules below are the discipline for measuring the B200, B300 and RTX PRO 6000 at the SASS
level, and for trusting a number after it is measured. They cover how to read a tagged number, how
to decide that a result is correct, how to build and fit a ladder, how to convert cycles into time,
how to build and run a benchmark through the GPU service, and how to read a rate without
overclaiming it. The measured facts it uses are sealed and tagged, and the subsystem pages own the numbers themselves.
A chip is B200 unless the sentence or tag names another, and an R tag is a B300 measurement.

## Read a number before you trust it

Every quantitative claim carries a tag, and the tag tells you what kind of evidence stands behind
it. `[E0594]` names a sealed record, `[R0039]` a sealed record from the B300 work,
and `[U]` marks anything that is not a measurement on this silicon: NVIDIA documentation, an owner statement, an inference, or external reverse engineering.
A tag may name the chip or board when the page's default is not the one measured, as in
`[E0594 B300]`. A number with no tag is a bug, so do not quote one.

A sealed record is the strongest evidence this wiki has, but sealed does not mean repeated. The
record holds the committed inputs, the raw output and the silicon, so it can be re-run as written.
Many records time one warm launch, and some keep only the last of several warm-up launches. The
repeat rule for new work is two runs in separate batch submissions, and a number that has one run
or one rung says so. Tier U is not a slur and not a promise: `[U]` means the statement is a
hypothesis or an outside claim until a record measures it on the named silicon.

A cell's verdict is CONFIRMED when the evidence supports the claim, REFUTED when it contradicts
it, NOT-EVALUATED when the cell cannot distinguish the hypotheses, and INAPPLICABLE when the claim
has no purchase on that part. A missing or degenerate cell never confirms anything. A tag names a
record, not a conclusion. The same record can support one fact and say nothing about the next.

A later, stronger measurement is the one to cite. A sealed record that disagrees keeps its old
value and does not become current, and the stronger method wins: a ladder over one rung, a value
check over a timing, an all-SM measurement over a sum.

Do not upgrade evidence when you cite it. A rate fitted from one rung stays a one-rung rate, a
fixed-length mean stays a mean, a single run stays one run, and a ptxas bound stays compiler
policy. The values that must not be reused are collected on [known-wrong](known-wrong.md).

A usable number also carries its conditions. The tag is the floor, not the ceiling. Ask what chip,
board and clock the measurement used, whether the warp was alone or what the occupancy was, whether
the queues were empty, which operand form and modifiers were used, and whether the caches were warm.
A rate without its conditions is a wrong rate. The same applies to a rule. The pipe-parity edge of
4 cycles on the same pipe side and 5 across held for every tested ALU and FMA producer-consumer
pair, for one warp running alone, on every part tested [E0558]. It is a measured edge under those
conditions, not a proof of scheduling safety, and on GB202 an IADD3 or SHF result read by an IADD3
can fail at 4 depending on neighbouring IMAD work, so reserve 5 there when the routes are not
guaranteed [U: GB202, routes not observed] (see [issue-and-stalls](issue-and-stalls.md)). A sustained clock or a
DRAM ceiling is a single-board number to verify on the board in front of you.

Solo and empty queue are part of the condition, and a page that omits them has written a false law.
Most dependency edges in this wiki were measured with one warp running a warm loop and the relevant
queue empty. In that configuration the XU (the pipe for transcendentals and bit operations, see
[pipes-and-rates](pipes-and-rates.md)) consumer edge is 16 cycles on B300 [R0003], and with XU work queued a
consumer with no scoreboard wait can still read stale through 24 cycles on B300 [E0577]. The fp64
no-scoreboard edges hold only with an empty fp64 queue, and one fp64 op issued two cycles earlier
keeps the result stale past 50 on B300 [R0048]. When you build on one of these rules, reproduce the
occupancy and the queue, or put the consumer behind the scoreboard.

## Values decide correctness, not timing

Timing never proves that a dependency rule is safe. A chain spaced below its floor runs at full
speed and returns stale values, so the fast arm and the broken arm have the same time [R0002]. The
measurement that matters is the value, not the interval.

A value check has to differ at every generation, and its failures are quiet:

| blind spot | why the check passes | defense |
|---|---|---|
| an involution seed | `MUFU.RCP` (the reciprocal from the multi-function unit, see [pipes-and-rates](pipes-and-rates.md)) on 2.0 and 0.5 maps one stale generation onto the fresh value, and an even number of stale links hides the staleness exactly | a `MUFU.SQRT` chain from 2.0 stays distinct for about 20 links in fp32, because with exact rounding it reaches 1 + 1 ulp at link 22 and the fixed point 1.0 at link 23, and the hardware's approximate square root can stall a link or two earlier, so keep the chain to 20 links or fewer, compared bitwise against a scoreboard-linked gold arm on the same silicon so the rounding cancels [E0338]; an accumulator that adds one per link works too |
| a fixed point, short cycle, identity copy or one-value predicate | every spacing looks safe | route the copy through a second register that another operation changes in between, and state what the chain prints if every link reads one, two or three generations back |
| a seed read early | the head loses exactly one operation whatever the chain length | pad the seed past the producer floor: a MOV-immediate result read at elapsed 2 is stale on B300 in a solo warp [R0033] |
| a first or last instance spliced into a stall probe | its scoreboard wait covers the load feed or the store drain | keep both chain ends out of the probe |
| a compiler-folded chain | value-range propagation folds the bodies, so an integer divide reached zero after about 21 iterations and the ladder read [467, 16, 16] cycles instead of a line [E0424] | count the instructions, at 0.3 SASS per source divide against about 10 for a real one, and XOR one into the dividend [E0427] |
| a control that cannot fail | a sidecar passed a level-1 check without being loaded, because a symlink did not isolate the real path the tool resolved to the real tree [E0310] | the control must run in the same configuration and path as the test, and it must be able to fail |
| a detector that fails | the result looks like evidence | mark it NOT-EVALUATED rather than CONFIRMED |

A SASS count that disagrees with the source is a finding, not a build bug. A value check that differs at every generation killed the
myth of a same-pipe XU interlock on every architecture tested, because a minimum-stall dependent chain of n links
applies only about half of its generations, and an involution such as RCP renders that staleness invisible [E0338, E0441]. When a control
can fail, its pass is what lets a null result speak about the world.

Pre-register the expected outcome before the silicon runs, and score the prediction afterwards.
Include at least one probe designed to break the target claim rather than to repeat its number,
because a run that can only confirm teaches nothing. Score a law where it commits, not on the cells
where it predicts silence: a law that predicts zero almost everywhere can look perfect on an
aggregate and be wrong at every cell that charges.

## Ladders and the estimate

A rate is a slope, and a slope needs more than one point. A ladder is a set of repeat counts, and
each repeat count is a rung. Measure the same body at several rungs, publish the value of every rung
and the successive differences, and check the linearity by hand. A ladder that is flat and then
linear, or that curves, fits a confident and wrong line. Report the intercept as well as the slope,
because the intercept absorbs launch and timing overhead and it is the number that tells you whether
your model of the instrument is right.

Fit by differencing the top rungs rather than by an ordinary least-squares line through all of them;
a least-squares fit over the rungs 16, 32 and 64 folds the first segment's content-dependent offset
into the slope, and the top-rung difference removes it [E0281]. The estimator's failures are known:

| estimator error | what it does | defense |
|---|---|---|
| one rung, or a fixed-length mean | is a single-rung estimate in disguise and carries the same bias | several rungs, and a mean is labelled a mean |
| a mixed quantity | averages a single-warp issue interval, a dependent latency and an aggregate throughput, which are not one quantity | label the quantity and never average across labels |
| a short ladder | reads the launch floor as throughput: a top rung of 1.8 to 3.4 thousand cycles sits at the launch floor, so its slope is untrustworthy, while a top rung of at least 18 thousand reads 514 chip-wide ops per cycle at 512 groups on both B200 and B300 [E0497] | a long top rung, a second ladder, or an independently measured overhead |
| instrument overhead left in | adds a fixed cost to the slope: one dependent-chase arm read 79.00 cycles per hop, of which 38 cycles are the instrument's own fixed instructions at their stated latencies, which leaves about 41 for the load [R0034]. That sits above the 34-cycle back-to-back L1 chase on [memory-hierarchy](memory-hierarchy.md) [E0340, E0457], so the subtraction is only as good as the latencies assumed | subtract it explicitly and publish it as a number, else publish only deltas or slopes that cancel it |
| a long top rung | the bias goes negative when the clock or the cache state moves | a second ladder with a different top rung |
| a precise model that is wrong | hides behind a large R squared | publish the residual against the cell noise, not the variance explained |

The bias is usually positive for a short ladder because the launch and bracket terms are amortised
over too few cycles. The sign is not worth guessing: take a second ladder with a different top rung,
or measure the same quantity through two independent instruments and require them to agree before
publishing.

### Sample size and state

Sample size is part of the claim. State the runs times the timed samples, warm the instruction cache
and, inside the timed launch, L1 (every launch starts with L1 empty [E0656]) before the timed steps, and report the spread as the minimum, median and maximum over
the timed samples. A seal needs two runs in separate batch submissions, and a disagreement between
them blocks the seal and becomes its own finding. A signal smaller than about 2000 cycles is not
worth building on a tiny kernel, because launch overhead and first-load variance swamp it [U].

### Vary the structure you are probing, and nothing else

A sweep that adds pages by adding cache lines measures the caches. Before reading a capacity off a
curve, name what else grew with the x axis and run the control that holds it fixed. For a TLB that
means: bypass L1 (an L1 hit does not wait for a translation), keep the number of cache lines fixed and
small enough to hit in L2, vary only the pages and the distance between them, and go far past the
reach you expect, which on Blackwell means buffers of more than 64 GiB [E0656]. A rerun of the same
instrument on another chip is not a confirmation of the instrument. [memory-hierarchy](memory-hierarchy.md#tlb)
has what such a probe finds.

## Fits, labels and planes

A fit is an estimator too. Publish its residual against the noise of the cell, not the variance it
explains. On a 148 by 120 warm plane with a per-cell standard error of 0.004 cycles, an additive
fit by SM and by unit left 19.0 cycles of residual, and adding the route term, which names which SM
group reaches which slice port, left 0.047 cycles [E0543]. If the residual is far above the cell
noise, the model is wrong and the variance explained does not save it. An additive model also names
its own residual, so do not name a structured residual after a hardware object until the interaction
that object would produce has been fitted and tested.

Two points cannot separate two features that agree on them. If bank and parity give the same values
on the two cells you chose, the evidence supports a disjunction, and the honest report is the
disjunction or a splitting cell. The row that settled a bank-versus-parity question charged bank 3
like bank 1 and bank 2 not at all over all four banks, which is parity [E0298, E0299]. A local rule
can also have a non-local truth condition: a charge that appeared when its pattern occurred five
times per period did not appear when the same pattern occurred once, because the charge needs every
period of the stream identical [E0303]. Build the case where the pattern occurs once.

Test per unit before pooling. A pooled root-mean-square over 148 SMs hides one unit's deviation by
the square root of the count, and a pooled reading of 21 of 36 pairs as inseparable became a clean
per-SM constant when each SM was tested against its own two halves [E0525]. Report split-half
reliability on the axis you call noise, and report the pair distance against the noise floor rather
than a pass or fail. Two instruments must label the same object before one contradicts the other. A
fingerprint that times one half of a unit cannot overturn an oracle that labels the busier half
[E0519].

Every label is a hypothesis with its own evidence, and an inferred label must be tagged apart from a
guaranteed one. An address filter is a label, and a wrong mask looks like a smaller cache: publish a
mask scan with every candidate bit as its own arm, because an inherited mask is an inherited error
[E0533]. A home-side or GPC (graphics processing cluster) label is the same kind of claim. Union-find over small co-residencies
proves sameness only, and only a cluster of sixteen CTAs (thread blocks) guarantees a GPC [E0518]. A per-smid result is a
per-chip result: binning moves which GPC sits on which die, and a map measured on one chip is an
example, not a law [E0540]. Publish the board identity and treat the map as measured on that board.

Bimodality is a finding, not noise. A clock step, partition camping or scheduler interference has a
mechanism, and a distribution with two modes will answer a question that a mean hides. Report the
modes and the counts.

## Clocks and converting cycles into time

A cycle is not a time until it is divided by a clock measured in the same kernel under the same
load. Calibrate as the change in `clock64` divided by the change in `%globaltimer` over a window
of at least 1 ms, because at 5 microseconds one kernel reports a 38 percent clock excursion that
does not exist while at 2 ms it reports 0.1 percent [E0415]. Never use NVML as the calibration: on
B200 and B300 an idle or FFMA load stays within 0.3 percent of NVML and the clocks agree
across idle, half and full occupancy to 0.28 percent [E0415], but a sustained tensor load with uniform 1.0 operand fills runs at 1.843 to
1.844 GHz on B200, after a ramp that settles by about 100 ms, and at 1.9047 GHz on B300, which is 6.2 to 6.3 percent below the NVML reading, and
NVML does not follow it [E0599]. A 2 ms window of the bf16 load on B200 averages 1.8192 GHz [E0591], so calibrate a short tensor kernel over its own window. An idle calibration therefore holds for FFMA-bound kernels and, from about 150 ms on, for an STG
write storm. The clock under a DRAM read stream is not measured [E0599].

The primary instrument is `CS2R.32 SR_CLOCKLO`, which stamps the SM cycle counter at issue, issues
every 2 cycles and is readable at elapsed 4 [E0434]. `S2R SR_CLOCKLO` is the safe but slow form:
its value is stale through elapsed 19 and fresh at 22 on B200 and B300, and stale through 22 and
fresh at 26 on GB202 [E0434]. [clocks](clocks.md) gives the issue and readable table for every
form. A stamp does not wait for loads, so a load timed by a bare `LDG` then `S2UR` times only the
issue. Consume the loaded register before the closing stamp [E0509].

Two clocks must not be compared in cycles. The L2 slices run on their own phase-locked loop, and on
B300 the L2 side reads 0.971 times the SM clock [E0546], so an L2 cycle is not an SM cycle outside
B200 boost. Quote nanoseconds, or both clocks, when a count crosses a domain. Raw `clock64` values
are even less portable than that: each GPC has its own epoch, so there are 8 epochs on B200 and B300
and 12 on GB202, SMs inside one GPC agree to within 43 cycles (71 on GB202) with no drift, and
epochs differ across GPCs by up to seconds [E0412]. Never compare raw `clock64` values across GPCs.
Compare within one GPC or one cluster, and use `%globaltimer`, whose tick is 32 ns, for anything
wider on one die [E0430]. Across the two dies of a B200 and across two GPUs the timers differ by an offset that no measurement can find, so only round trips and sums over both ends are physical [E0608]; [clocks](clocks.md) has the detail.

Cross-container drift is real and it is not architecture. Memory-tier latency varies by about 8
percent between containers at an identical SM clock, in fixed-length means [E0340]. One-shot
straight-line ladders of 1 to 3 cycle operations (64 and 128 instructions) moved by up to about 1
cycle per operation from one batch call to the next, while the 8-cycle XU class and fp64 did not
move [E0423]. The 32-instruction rung was identical in every call, so the likely cause is cold
instruction fetch rather than the operations, though that was not tested on its own [E0423]. Loop
or warm such code (see below). Put the comparison arms in the same batch call, interleave them
within the call, and never subtract results across two sittings.

## Build the benchmark so it measures the edit

Keep one cubin and edit its SASS when you compare two spacings, because ptxas re-schedules per unroll
size and register pressure, and a comparison across two nvcc builds measures the scheduler rather
than the edit. Read the disassembly of the body you run, not the source: ptxas folds, eliminates
dead code, unrolls and hoists, and `asm volatile` is not a fence. The source-level independent
loads are not a controllable variable in CUDA C either, because ptxas emits four `LDG.E.128` even
at a memory-level parallelism of one [E0416]. Count the instructions of each arm.

The compiled address code is part of the body you compare. On B200 an L2-resident stream of 16-byte
`.cg` loads over a 1 MiB footprint read 81.4 bytes per cycle per SM over 256 contiguous 4 KiB pages
with about one address instruction per load, and 45.6 over one 4 KiB page from each pair across a
2 MiB region with about nine, while H100 read 33.7 and 36.4 [E0513, E0514]. Only these two code
paths ran, because every parity arm, the `lm = 0` control included, executes the same instructions
with a different runtime mask, and the instruction counts were read from the CUDA source rather
than the SASS [E0513, E0514]. The instructions and the page set changed together, so the binding
resource is unknown. An earlier build of the same kernel, whose source was not kept, read the
contiguous set at 53.1 to 53.7 and two alternate-page sets at 62.4 to 63.3, so with the address set
fixed the compiled code moved the rate by up to 1.5 times, and the alternate pages were the faster
ones there [E0513]. The confound forged a home-partition bandwidth law in E0513's first round,
which its instruction-identical `lm` arms removed [E0513]. Keep the address path
instruction-identical across arms, put the variable under test in a runtime constant, count each
arm's SASS, and treat a B200 L2 bandwidth figure measured across a different code path as
unconfirmed [memory-hierarchy](memory-hierarchy.md).

Warm the code before the timed region, and keep the timed body small. On one B300 board, a cold first pass of a stream that issues faster than about 4 cycles per operation
pays a startup transient of about 85 to 90 cycles [R0001] and then 2.00 to 2.54 cycles per operation, depending on the fetch demand [R0051]. A warm loop of a 1-cycle stream holds its exact rate through 24 KB of body for a warp running alone and creeps from 32 KB. Two warps on one SMSP (one of an SM's four scheduler partitions) at different program counters double the fetch demand and should creep earlier, perhaps from about 16 KB, but no warm two-warp run exists [R0047, R0051] [U: inference]. A 24 KB loop body fits the L1 instruction cache and a 32 KB one misses, as on B200 [R0051, E0634]. Keep timed bodies at 24 KB or less for a warp alone, and well below 16 KB for two warps on one SMSP (see [issue-and-stalls](issue-and-stalls.md)). Never time one-shot
straight-line code that issues faster than about 4 cycles per operation on B200 or B300, because the first-execution tax is present at every length, so loop or warm it [E0385]. On B300 code at stall 4 or more times exactly even cold, because fetch never binds there [R0001]. Chains whose links take 4 cycles or more should be safe on both chips for the same reason, because their waits give the prefetcher slack, though that was not measured on its own [U]. A B200 fp64 chain that waits on its write scoreboard is not such a chain, because that wait does nothing and the chain runs at 2 cycles per op [E0594]. On GB202 keep a one-shot region to 16 instructions or fewer [E0025].

Include stall 0 in every stall sweep and measure elapsed cycles rather than stall units. Stall 0 is
slow rather than fast. With no load outstanding it costs 33 cycles per operation for NOP, MOV and IADD3 on B200 and B300 [R0010, E0597], 33 for HMMA on B300 only [R0008], and 75 for fp64 on B300 [R0004]. B200's HMMA stall-0 cost was not laddered, and its fp64 reading of 66.5 cycles per operation is a single-point reading at N = 8 that runs about 10 cycles per operation above a slope and was not re-measured with no load outstanding [E0063]. The inclusion of stall 0 is what shows that the floor is
monotone in elapsed cycles while it looks non-monotone in stall units.

Pad the seed and the final read, and never splice the first or last chain instance. For a
multi-warp aggregate, save each warp's start and end stamps and check that the windows overlap.
Per-warp medians are meaningless when the warps ran at different times, and a dense stream with the
no-yield bit set (the control-word bit that keeps a warp issuing, see [issue-and-stalls](issue-and-stalls.md)) schedules exclusively, so one warp can stall for hundreds of cycles while its
partition partner
runs [R0046].

Every run verifies its own values, and a timing from a run whose outputs were not checked is not a
timing. Make the kernel fault-proof by construction, for example by masking a chased pointer,
because under MPS (the Multi-Process Service) one 700 error wedges the shared server for every user of that server [R0030].
A kernel that faults kills the context, and a kernel that hangs costs the whole call.

## Run the measurement

Build locally and run on silicon through the GPU service. A hand-authored variant costs about 2
seconds of local build time [U], so iterate on the build locally and spend the GPU calls on the
silicon. The service exposes a batch call that takes a plan, a cubin and output specs, and its
batch cap is 64 items per call [U]. One call takes about 8 to 10 seconds of wall time, while a
6-item batch costs 10.7 to 17 seconds in total, so a packed batch amortises to about 2 seconds per
item [U]. Pack every arm of a study into one batch, and put comparison arms next to each other in
the cell list. Never filter build output through grep, because a warning from the stall-floor check
prints beside the compiler output and the filter hides it [R0042].

The bigger lever is to pack many measurements into one kernel, with a test slot per warp or per
thread and a results array, so one item yields hundreds of data points. Keep the whole timed region
under the worker's 0.8 second kernel timeout, which a batch-level timeout does not lift, and size poll caps and outer iterations against it [E0493, R0054], and log to shared
memory in the timed round rather than to global memory, because in-round global stores perturb the
rounds they log.

Run every sealed number twice in separate submissions and put both runs in the record. A single-use
container is the default posture, and each item in it is a fresh worker session with a redrawn page
map [E0517]. A physical-page claim across two measurements therefore needs proof that the pages are
the same, which one call's layout profile can provide and a matching container identity cannot. Use
the trusted posture only for that class of claim, and know that the shared warm GPU raises the per-SM
standard error, so a precision plane wants the default single-use posture.

Record what the run actually used: `gpu_type`, `device_name` and `gpu.uuid` belong in the
record, because a cloud GPU type can be a mixed pool and a board swap changes clocks, capacity and
the per-die split. A container identity proves the board, not the physical pages. Do not put host
paths, user names, IP addresses or container IDs into a page. The record ids are the only provenance
a reader needs.

NCU (Nsight Compute) is the authority for mechanism and per-kernel counters, and it is not a latency instrument. It
perturbs clocks, its base lock holds the B200 SM at 1140.5 MHz [E0546], and it costs replay passes,
so use it to corroborate a mechanism and take cycle latencies from stamps inside the kernel. The
counters that name a unit, such as the per-unit cycle counters, measure that unit's own clock domain
when the kernel's length is known.

Label ptxas, driver and toolchain facts as such, and pin the version. A ptxas emission bound, a
driver acceptance rule and a disassembler verdict are not silicon law. Never let a tool verdict
overrule a measured value, and never inherit a verdict across an architecture.

## Read a rate

A rate is a slope with conditions, and the first condition is the unit of the denominator. State
whether a rate is per SMSP, per SM, per GPC or per chip, and never multiply a per-SM rate by the SM
count and call the product a chip ceiling. A chip bandwidth is measured as one number, with a
grid-synchronised start, a fixed window and every SM active. For L2-resident reads of one 18.5 MiB footprint at 148 CTAs on B200, E0589's synchronised TMA rate sits 1.9 to 4.3 percent below E0585's summed ceiling, which used another footprint, while E0589's own span and per-SM sum agree to 0.04 percent [E0589]. If a page needs the sum, it must label it as a
sum and say that the windows need not overlap.

A ceiling that never moves has to be shown able to move. A single-SM store rate stood at 31.97 to
32.01 bytes per cycle across a 1750 times change in footprint, four times the requests and eight
times the in-flight capacity, while the same harness pointed at reads returned 122.7 bytes per cycle
at 256 KB and 43.0 at 448 MB [E0480]. The flat curve is a store ceiling only because the read curve
moved on exactly the axes where writes are flat.

Measure a cost by removing it, not by adding more of it. The second and later copies of an
idempotent fence, barrier or cache operation can be nearly free, so an N-copy ladder reports the
marginal copy as the cost of one. A fire-and-forget instruction cannot be timed by the block's own
closing stamp at all, because the stamp fires when the last request issues, so use a value-anchored
atomic or a step-level timer instead.

The clock a rate is quoted in must be measured in that kernel, and a rate in cycles per operation is
not a time. Convert with the load's own clock, state the clock next to the time, and keep cycles as
the primary unit inside a comparison because a ratio within one run is boost-invariant. A rate
measured at one occupancy is not the rate at another: contention only stretches elapsed time, and a
floor measured on a lone warp does not survive occupancy jitter around a boundary [R0035, R0046].

## Not known

- Whether the SM clock can be locked in the sandbox. `nvidia-smi -lgc` is refused there, and the
  power cap is the working lever [U].
- How to reproduce another run's physical pages across two submissions, except inside one trusted
  session [E0517].
