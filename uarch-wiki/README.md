---
updated: 2026-12-17
---
# uarch-wiki: a condensed Blackwell SASS wiki

This is a condensed knowledge base about what the Blackwell SMs do at the SASS level, written for
people and agents who write CUDA kernels and want to reach the machine's limits. It covers three
chips: B200 (sm_100a), B300 (sm_103a) and the RTX PRO 6000 Blackwell Server Edition (sm_120a, GB202).
Rubin (sm_107a) appears only where compiler or disassembler output is the evidence; there is no
Rubin silicon. Everything that can be written in CUDA is in scope, including GEMM, attention, decode
GEMV, synchronisation and bare-metal operation.

## Read this first

Start with [start-here](start-here.md), which gives the ten rules that decide how fast a kernel can
go and links the page for each subsystem. The [index](index.md) lists every page in one line. Then
read the page for the subsystem you are using. If you hand-write SASS or splice inline SASS, read
[issue-and-stalls](issue-and-stalls.md) and [legality](legality.md) before you rely on any spacing.
[known-wrong](known-wrong.md) lists retired values, so look up any number you remember from
elsewhere. [ninja-tricks](ninja-tricks.md) builds 49 advanced techniques on the facts of the other
pages.

[agent-wiki/uarch](../agent-wiki/uarch/README.md) holds the same facts in far fewer words, for agents
short of context. [measured/uarch-wiki-raw](../measured/uarch-wiki-raw/README.md) shows two of the
experiments behind this wiki, E0590 and E0591, as examples of how the measurements were made. You
don't need them to use the wiki.

## Evidence and trust

Every quantitative claim carries a tag. The `[E####]` and `[R####]` tags name sealed experiment
records in a private archive that is not published here. Only E0590 and E0591 are included, in
trimmed form, in [measured/uarch-wiki-raw](../measured/uarch-wiki-raw/README.md), so a reader cannot open the other
records; the tags still separate measured facts from `[U]` ones.

- `[E0594]` names a sealed experiment record. Its README holds the exact inputs, raw outputs and
  the silicon, so the number is re-runnable as written; where a record falls short of that, the
  page using it says so.
- `[R0015]` names a sealed record from the B300 re-measurement.
- A record's erratum overrides the rest of the record. It is either an `ERRATUM.md` beside the
  README or an ERRATUM section inside it.
- Where two old records share a number, the tag adds the rest of the directory name, as in
  `[E0460-ktime-primitives]` and `[E0460-nevertouched-zero-path]`.
- `[U]` marks a statement that is not a measurement here: NVIDIA documentation, an owner
  statement, an inference, or external reverse engineering. Treat it as untrusted until measured.
  A form such as `[U: PTX ISA]` names what the statement rests on.
- A tag may name the chip a measurement applies to when the page's default chip is not that one,
  as in `[E0594 B300]`. A number with no tag is a bug.

A number measured on one chip, board or clock is not a fact on another. Clock, DRAM ceiling and the
per-die SM split move between boards; a page says which board and which clock its numbers are for,
and prefers a range when the spread matters. Where the evidence is one run or one rung, the page
says so. Where a thing is not known, the page says so instead of guessing.

The distinction that matters most in practice: a **rule** with a measured edge (a raw dependency
needs 4 cycles on the same pipe side and 5 across, for one warp alone [E0558]) carries across
boards, within the conditions it was measured under and with the exceptions its page lists, while a
**single-board number** (a sustained clock, a DRAM ceiling) is a target to verify on your own board.

## Conventions

**Scope.** A rate is per SM unless the sentence says per SMSP, per SM pair, per GPC or per chip. A cost or latency is for one warp, one CTA and an empty queue unless the number names its occupancy and queue state. A chip is B200 unless the sentence or tag names another, and an R tag is a B300 measurement. A number that moves with board, clock or load names that condition next to it.

- **Cycles** are SM clock cycles unless a page says otherwise. A rate in cycles is not a time until
  it is divided by the clock measured in the same kernel; [clocks](clocks.md) explains the domains.
- **SMSP** is one of the SM's four scheduler partitions. Each SMSP issues at most one instruction
  per cycle, so the SM issues at most four. **CTA** is a thread block, **TPC** a texture processing
  cluster (two SMs), **GPC** a graphics processing cluster (many TPCs).
- **Interval** is the issue-to-issue time of a repeated instruction. **Elapsed** is the issue-to-
  issue time from a producer to its consumer. An **edge** is the smallest elapsed time at which a
  consumer with no scoreboard wait reads the new value; an edge written (a, b] means stale at a
  cycles and fresh at b.
- **SB** is a scoreboard, of which there are six; an instruction arms one on its write or read, and
  a later instruction waits on it. **TMEM** is the per-SM tensor memory that holds tcgen05
  accumulators. **DSMEM** is distributed shared memory inside a cluster.
- Compact units are fine in tables: `cy` is cycles, `cy/op` cycles per operation, `B/cy` bytes
  per cycle, `MAC/SM/cy` multiply-accumulates per SM per cycle.

## Pages

- [start-here](start-here.md): the ten rules that matter most, the traps that hang or corrupt, and
  where to go next.
- [chips](chips.md): the three chips' identity, counts, clocks and the differences that change a
  design, with a cross-chip dependency summary.
- [issue-and-stalls](issue-and-stalls.md): the control word, stall and no-yield fields, scoreboards,
  fixed-latency edges, stall 0, fetch, branches and warp scheduling.
- [pipes-and-rates](pipes-and-rates.md): pipe classes, issue rates per family, register banks and
  reuse, the uniform datapath, warp primitives, fp64 and conversions, math throughput.
- [memory-hierarchy](memory-hierarchy.md): shared memory, L1, L2 partitions and their home law, DRAM
  latency and bandwidth, widths, TLB and the streaming rules.
- [ordering-and-atomics](ordering-and-atomics.md): what the memory pipeline reorders, fences and
  their costs, mbarrier rules, atomics and their ceilings.
- [tensor-cores](tensor-cores.md): the warp mma.sync path and the tcgen05 cost model, pipelines,
  TMEM readout and how to pick a path.
- [tcgen05-isa](tcgen05-isa.md): tcgen05 at the SASS level: descriptors, encodings, TMEM layouts,
  legality and the trap table.
- [tma](tma.md): the copy engine: tensor maps, byte maps, fault rules, rates, store forms,
  multicast and the traps.
- [clusters](clusters.md): clusters and DSMEM, cluster barriers, multicast, and grid-wide
  synchronisation for persistent kernels.
- [placement](placement.md): CTA dispatch and placement, occupancy, waves, the SM map to TPC, GPC
  and L2 side, and the physical layout.
- [clocks](clocks.md): clock domains, CS2R and globaltimer, DVFS and power caps, converting cycles
  to time.
- [multi-gpu](multi-gpu.md): signalling between two B200s over NVLink, the fence-free handoff
  protocols, polling, and the costs of every cross-GPU operation.
- [methodology](methodology.md): how to measure on this hardware without fooling yourself, and how
  to run a measurement.
- [legality](legality.md): encodings that pass a disassembler and still fault or corrupt on silicon,
  and the per-chip legality differences.
- [known-wrong](known-wrong.md): retired values that still circulate, with the current value or rule.
- [ninja-tricks](ninja-tricks.md): advanced tricks that combine the measured facts of the other
  pages, many of them only possible in hand-written SASS.

## What is not here

- No experiment directories or logs. Records and their raw outputs are cited by tag, and apart
  from the trimmed E0590 and E0591 in [measured/uarch-wiki-raw](../measured/uarch-wiki-raw/README.md) they stay in the
  private archive.
- No guidance from older architectures. sm_89 and sm_90a are different machines, and only a
  one-line "different before" note appears where it stops a wrong generalization.
