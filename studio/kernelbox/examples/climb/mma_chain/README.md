# mma_chain: one warp's MMA accumulate chain, below NVIDIA's contract on purpose

Each warp runs a dependent `mma.sync.m16n8k16` F32 accumulate chain, 16 MMAs
a lap (analysis/sm120_sass_wins/mma_chain/chain16.cu). ptxas spaces each
dependent `HMMA.16816.F32` 29 cycles, NVIDIA's contract; on sm_120a the
D -> C read is interlocked, and the chain runs one MMA per 16 cycles at any
stall. At one warp per SMSP the chain's latency is the kernel, so the S1
chain is about 1.7x faster; with 12 warps per SMSP the tensor pipe is full
either way.

The candidate `candidates/unsafe_s1.cu` asks `sched(unsafe_measured)` (alias of `nvidia_mimicry+rows`): the
chain runs at stall 1, everything else keeps its floor (the loop rows are
left to the scheduler; the lap's last HMMA is S8, because the next IADD3
overwrites its A operand). It builds labelled `below_contract`, not
guaranteed:

```bash
kbox climb init $K/studio/kernelbox/examples/climb/mma_chain --workdir $W
kbox climb try $K/studio/kernelbox/examples/climb/mma_chain/candidates/unsafe_s1.cu \
    --allow-unverified --note "S1 chain" -w $W
kbox climb validate --unsafe -w $W          # once, on the kept incumbent
```

## The shapes

- `w1` (a target): 188 CTAs of 128 threads, one warp per SMSP.
- `full` (a target, `accept = "any"`): 12 warps per SMSP; `kbox climb
  validate` launches here, so its occupancy shapes (1, 2, 4 warps per
  SMSP, full, half beside noise) all have the CTAs they need.

`sms = 188` is the RTX PRO 6000's SM count: the reference sizes the output
from the shape's dims, so set it to your GPU's.

## The reference

`ref.py` models PTX's m16n8k16 fragment layout: 32 distinct warps (every
thread reads `A[t & 1023]`), each MMA a float64 product sum rounded once to
float32. The tensor core's own F32 accumulate rounding differs; the task's
tolerance (`rtol = 1e-2`, `atol = 4`) covers 4,096 roundings of values
near 1e4 (worst relative error 0.0062 measured on the baseline).
