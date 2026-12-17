# Profiling matmuls with KernelBox: MFU and the NCU readings that mislead

These notes cover measuring real matmul performance through KernelBox (`run_cubin`,
`profile_cubin` and `ncu_profile@1`) on Blackwell (B200, sm_100a, tcgen05). Read them before you
trust an "MFU" or "SOL%" figure. The agent-facing contract of the profiler, including its clock
and cache frames, is `kbox_help('profile_cubin')`.

## Measure the matmul, not the plan

A low-precision GEMM plan is often two kernels: a prologue that quantizes and swizzles FP32 input
into the low-precision format, and then the tcgen05 matmul. The prologue is memory-bound
preprocessing and has nothing to do with matmul throughput, so MFU must be computed on the matmul
launch alone. A benchmark that times the whole plan reports mostly the quantizer for low
precision, and an "MFU" of 10-15% from it says nothing about the tensor cores.

MFU is `2*M*N*K / time / peak`. Always state the peak and the clock basis. Approximate B200
dense peaks (no 2:4 sparsity) are 2250 TFLOP/s for bf16/fp16, 4500 for fp8/mxfp8 and 9000 for
fp4/nvfp4/mxfp4; pin them per datasheet. Peak scales with clock, so an MFU at NCU's base clock
and one from a boost-clock benchmark are both valid but not interchangeable.

## NCU readings that mislead

1. **A null tensor SOL usually means the wrong counter.** Hopper's per-op counters
   (`sm__pipe_tensor_op_hmma/imma/qmma/dmma/bmma_cycles_active`) read about 0 on Blackwell
   because tcgen05 is a different datapath. The general
   `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` is populated and is the
   tensor utilization. The full-set harvest surfaces it as `tensor_utilization_pct.tensor`
   (`_ncu_full_extras_via_csv` in `studio/kernelbox/python/kernelbox/_ncu_profile.py`), with the
   per-precision rows beside it, which are absent on Blackwell and informative on Hopper.
2. **"Compute (SM) Throughput" is not tensor utilization.** It is the maximum over all SM
   sub-pipes (FMA, ALU, LSU, tensor and others), so a high SM% could be the LSU draining TMEM
   or the ALU doing epilogue dequantization. Read the per-pipe `pipe_utilization_pct` and
   `tensor_utilization_pct` instead of the SOL headline.
3. **The latency-bound tell is the stall breakdown.** NCU's details page drops the per-reason
   warp-stall rows, so the harvest reads
   `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio` into `stall_breakdown`.
   For a low-occupancy GEMM, the dominant reason (barrier, long_scoreboard, mio_throttle or
   wait) tells you whether the kernel is blocked on a sync, on TMA or TMEM, on the math pipe, or
   on fixed latency.
4. **A full NCU set can be slow.** `--set full` with kernel replay takes about 40 passes, which on
   a big matmul can exceed the call's timeout. Profile at a smaller shape, because the stall and
   pipe mix transfers, or collect fewer metrics. A cold container's start-up time also appears in
   the call's wall time but is not profiling time, so warm the worker first (`gpu_warm`).
5. **Clock and cache frames.** NCU's base clock is about 1.1 GHz on B200, 1.6-1.8x below boost,
   and `cache_control: "all"` starts every replay pass with L1 and L2 invalidated. Both frames
   are selectable and echoed on every result (`report.clock`, `report.cache_control`,
   `summary_header`), and `kbox_help('profile_cubin')` explains them. A per-cycle number must
   state the clock it was taken at.

## Finding where latency goes: phase isolation

NCU's stall reasons are averaged over all warps, and a warp-specialized GEMM (producers, MMA,
epilogue and work distribution each run different code) gives a muddy aggregate. A lean way to
attribute latency to a phase, without per-warp NCU plumbing, is to compile-gate one phase out and
re-profile the tensor-pipe utilization:

- **Skip the epilogue store** (keep the MMAs and TMEM loads). This isolates the producer-to-MMA
  pipeline. If tensor utilization jumps, the epilogue and its barrier were stealing the SM, and
  if it barely moves, the matmul pipeline itself is the cap.
- **Skip the TMEM load in the epilogue** (store zeros instead). This isolates the `tcgen05.ld`
  long-scoreboard cost.
- **Skip the producer wait or shorten K.** This isolates how well TMA latency is hidden.

Read `tensor_utilization_pct.tensor` and `stall_breakdown` for each variant, and the delta
localizes the stall to a phase. Reach for per-line PC sampling only if phase isolation is
inconclusive.

## Measurement traps

- **Do not drop a setup launch to time the matmul alone if the matmul depends on it.** A GEMM
  whose setup launch zeroes a scratch work counter will, without it, see a maxed counter on
  benchmark iterations 2 and later and do almost no work, which gives a fake-fast median (over
  100% MFU). Keep the setup launch and gate the phase inside the matmul kernel instead, or time
  the setup launch on its own and subtract it.
- **Use `tensor_utilization_pct.tensor` as the MFU proxy when a duration is suspect.** It is a
  rate (% of peak), independent of clock and of partial work, so it stays valid even when a
  duration is bogus.
