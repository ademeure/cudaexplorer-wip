---
updated: 2026-11-26
---
# Index

One line per page. Start at [start-here](start-here.md).

## Overview
- [README](README.md): what this wiki is, how to read a tag, and the conventions.
- [start-here](start-here.md): the ten rules that decide kernel speed, the traps, and where to go.
- [chips](chips.md): B200, B300 and RTX PRO 6000 identity and differences.

## Issue, dependencies and scheduling
- [issue-and-stalls](issue-and-stalls.md): control words, stalls, yield, scoreboards, edges,
  predicates, stall 0, fetch, branches, warp scheduling, reconvergence.
- [pipes-and-rates](pipes-and-rates.md): pipe classes, issue rates, register banks and reuse,
  uniform datapath, warp primitives, fp64, conversions, math throughput.

## Memory
- [memory-hierarchy](memory-hierarchy.md): shared memory, L1, L2 partitions and home law, DRAM,
  bandwidth, TLB, streaming.
- [ordering-and-atomics](ordering-and-atomics.md): reordering, fences, L1 coherence, mbarrier
  rules, atomics, handoff between CTAs and persistent-kernel ordering.

## Tensor cores and copies
- [tensor-cores](tensor-cores.md): warp MMA and tcgen05 cost models, pipelines, TMEM readout.
- [tcgen05-isa](tcgen05-isa.md): tcgen05 SASS encodings, descriptors, TMEM layouts, legality, traps.
- [tma](tma.md): tensor maps, byte maps, fault rules, rates, store forms, multicast, traps.

## Placement, synchronisation, multi-GPU
- [clusters](clusters.md): clusters, DSMEM, cluster barriers, grid-wide sync.
- [placement](placement.md): dispatch, occupancy, waves, SM map to TPC/GPC/L2 side, binning and
  physical layout.
- [clocks](clocks.md): clock domains, timers, DVFS, cycles to time.
- [multi-gpu](multi-gpu.md): NVLink signalling between two B200s.

## Method and reference
- [methodology](methodology.md): measuring without fooling yourself, and running a measurement.
- [legality](legality.md): encodings that fault or corrupt, per-chip legality.
- [known-wrong](known-wrong.md): retired values that still circulate.

## Advanced
- [ninja-tricks](ninja-tricks.md): 49 tricks that combine the measured facts, many only possible
  in hand-written SASS.
