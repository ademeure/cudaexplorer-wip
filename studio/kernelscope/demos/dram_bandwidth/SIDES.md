# Two-side readers: running them in CUDA Explorer

Refresh the existing CUDA Explorer page, select the **b300** boundary, then
select one of these artifact names in the kernel picker. Their source and
launch plans are already installed. **Run** executes once; **Time** uses the saved benchmark settings.
The `_rare` plans also check every checksum output against their reference. The UI deliberately disables
benchmarking for Run, even when the saved plan contains a bench table.

| Artifact | Scheduling | Which data each participating block reads |
|---|---|---|
| `dram_read_dual` | Non-persistent: 4096 blocks × 256 threads, in waves | Both complete side-placed buffers, partitioned across the grid |
| `dram_read_local70` | Persistent: one block/SM initially; exactly 70 active SMs per side | Its own side's buffer, partitioned among that side's 70 SMs |
| `dram_read_dual70` | Same persistent 70+70 selection | Both buffers, partitioned among the 140 active SMs |
| `dram_read_dual_all` | Persistent: all physical SMs, one block each | Both buffers, partitioned across all blocks |

Append **`_rare`** to any name for the conditional-store variant, e.g.
`dram_read_dual70_rare`. All eight benchmark artifacts have saved plans.
Separate `*_check` artifacts retain small correctness examples; use the
names above for bandwidth measurements.

## Defaults already configured

* Two 512 MiB float buffers, `a0` physically on side 0 and `a1` on side 1.
  `n = 134217728` counts floats **per buffer**, so each launch reads 1 GiB.
* Persistent versions: `grid = "num_sms"`, `block = [1024,1,1]`,
  `smem = 131072`, `cooperative = true`. On this full B300 the worker resolves
  `num_sms` to 148, not a product-catalog figure or a partition's 70 SMs.
* Benchmark duration 0.3 seconds, five warmups. Compilation, buffer seeding,
  expected comparisons and host readback are outside the reported kernel
  time. Timing includes the persistent kernel's startup/barrier and work.
* The SM map is automatic, chip-specific and cached. CUDA Explorer measures it
  through KernelBox and verifies that the executing chip UUID matches.
* `_rare`: magic `0x6a09e667f3bcc909` (decimal `7640891576956012809`),
  checksum outputs initialized to -99, and a full-buffer expected reference
  requiring every checksum output to remain -99. The reference is generated
  in the artifact's plan directory by `install_rare.py`. The persistent
  variants have `audit_enabled = 0` during these runs.

No manual allocation, map upload or launch editing is needed. Changing sizes or block
sizes requires adjusting checksum buffer/reference sizes as documented in
source; the supplied plans are the tested defaults.

## What “conditional store” means

Every loaded vector lane feeds four floating-point accumulators. Two final
pair sums are bit-cast and packed into a 64-bit signature, which is compared
with the runtime `magic` argument. Only equality stores a checksum. Dual
readers maintain separate signatures for the two streams, retaining every
load from both buffers. The runtime argument and observable store prevent
compile-time elimination. Disassembly confirms vector global loads and the
conditional store paths; positive tests deliberately make the condition true.

The default benchmark data does not match the magic: the worker compares
**every output element** against the -99 reference before timing. The rare
variants therefore make no checksum-output writes for those data. This is
not a probability claim for arbitrary input distributions.

The persistent variants still perform cooperative-barrier control traffic.
Disabling audit writes does not remove that synchronization. Their data
stream is read-only in the no-match case; the whole kernel is not strictly
free of global writes. The non-persistent reader has no cooperative barrier.

## Passing and using the map

CUDA Explorer's plan needs only:

```toml
[args]
sm_side = { fill = "sm_side" }
[places]
a0 = "side0"
a1 = "side1"
```

The CUDA parameter is `const unsigned char* sm_side`. Read `%smid`, then
index this 256-byte map. Bit 7 is the side; bits 0–6 are rank **within that
side**, ordered by raw SM ID. `0xff` is an invalid/unpopulated entry.

```cuda
unsigned int smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
unsigned int entry = sm_side[smid];
if (entry == 255) { asm volatile("trap;"); return; }
unsigned int side = entry >> 7;
unsigned int rank = entry & 127;
if (rank >= 70) return;
const float* src = side ? a1 : a0;
```

In the supplied persistent kernels this selection occurs **after** the
initial grid barrier. Returning surplus blocks before that barrier would
break synchronization. A plain rank filter in an ordinary grid does not
ensure equal work or full coverage: blocks may revisit an SM while another
SM's work is missed.

After `cooperative_groups::this_grid().sync()`, call `__syncwarp()` before a
long loop. The barrier's poll runs on thread 0 only, so when the barrier
spins, warp 0 can leave it diverged and then run the loop as two serialized
halves. For a latency-bound stream with one SM per side this measured 1.9x
slower on a B200. A ticket barrier on a grid of one
block per SM avoids it as well. At this demo's published 70+70 setting the
kernels are DRAM-bound, and `__syncwarp()` measured slightly slower on a B200:
`dram_read_local70` took 170.6 us per launch with it and 164.5 us without it,
so the advice is for latency-bound loops.

Here, dynamic shared memory exceeds half the B300's 233472-byte per-SM
capacity, allowing only one resident block per SM. A cooperative grid with
one block per physical SM reaches a whole-grid barrier before any block can
leave. This forces one block onto every SM. Ranks 0–69 then cover equal
work on each side with a per-side vector-index stride of `70*blockDim.x`.
No persistent work counters need clearing between repetitions. The audit
records `(smid << 8) | map_entry` by block and checks SM uniqueness, complete
SM coverage and exact per-side rank sets.

This chip has **70/78** SMs. The balanced variants exclude the eight excess
side-1 SMs. The all-SM variant uses all 148. Shared-memory residency settings
are specific to this GPU family; don't assume 131072 bytes enforces the same
occupancy on an arbitrary architecture.

KernelBox exposes the same map as `kernelbox.smside.sm_side_map()`, returning
`(raw_bytes, diagnostics)`. When using it directly on this host, set the
full-GPU `CUDA_MPS_PIPE_DIRECTORY=/tmp/no-mps-bypass` **before CUDA init**.
Pad the returned bytes to 256 with `0xff` for the CUDA Explorer-style ABI.
The CUDA Explorer fill handles this automatically.

## Installation and checks

Run these **on the CUDA Explorer server host**, from the repository root:

```bash
python3 studio/kernelscope/demos/dram_bandwidth/install_sides.py \
  --evidence /tmp/two-side-results
studio/.venv/bin/python studio/kernelscope/demos/dram_bandwidth/install_rare.py \
  --evidence /tmp/two-side-results
python3 studio/kernelscope/demos/dram_bandwidth/verify_sides.py \
  --evidence /tmp/two-side-checks
studio/.venv/bin/python studio/kernelscope/demos/dram_bandwidth/verify_rare.py \
  --evidence /tmp/two-side-rare-checks
```

The venv supplies numpy/h5py for the conditional-store reference installer.
Both installers rebuild named artifacts and replace their active plans;
version history remains. The verification scripts install distinct check
artifacts, preserving all benchmark defaults.

The regular readers have full-reference checks for zero length, vector
boundaries, odd tails, repeated grid-stride loops and output guards. Rare
readers test a matching nonzero signature, zero-length matching stores,
and independently perturbed lanes in both input buffers. Persistent checks
also validate every SM and rank, and reject a duplicated-SM audit.

The SM probe needed a 32 MiB L1-bypassing working set.
The old 16 MiB probe gave about 11% near/far separation here; 32 MiB gives
about 22%. Neither confidence threshold was relaxed. Three independent
measurements, including reversed probing order, produced the same map.


## Optimized non-persistent dual reader

`dram_read_dual256_rare` is the preferred both-sides bandwidth reader. It uses
256-bit loads from each of two 4 GiB buffers, physical side0/side1 placement,
and 16384 blocks x 512 threads. No SM map or persistent scheduling is involved.
Every input lane feeds a 64-bit runtime-magic condition; the default performs
no output stores. The saved plan compares the complete output against zero.
Read-sweep L2 preparation is now the KernelBox default.

Install with:

```bash
python3 studio/kernelscope/demos/dram_bandwidth/install_normal.py \
  --name dram_read_dual256_rare --evidence /tmp/dual256
```

The local service already has it installed. Select its name and click Time.
Its `nbytes` dimension is bytes **per input buffer**; traffic per launch is
`2*nbytes`. Input pointers must be 32-byte aligned and sizes multiples of 32.
The output contains one uint32 per launched thread. Use this in place of the
older 128-bit `dram_read_dual_rare` in the short bandwidth comparison list.


## Optimized persistent reader

`dram_read_persistent256_rare` keeps all three SM policies in one artifact.
Its saved `[args] mode` selects:

| mode | Active SMs | Reads |
| --- | --- | --- |
| 0 | All physical SMs | Both buffers per thread |
| 1 | Exactly 70 per side | Both buffers per thread |
| 2 (default) | Exactly 70 per side | Only the local buffer |

The B300 defaults are `grid="num_sms"`, 1024 threads/block, cooperative launch,
and 4 bytes of dynamic shared memory. The compiled kernel uses 58 registers
per thread; CUDA's occupancy query reports one resident block per SM even
without the previous 128 KiB shared reservation. Runtime audits verified one
block on each of 148 physical SMs and 70/70 selection. Re-check occupancy before
changing the block size, compiler settings or GPU. A grid-wide startup barrier
prevents surplus SMs from returning before every SM has participated.

The local path batches eight 256-bit loads in source; the dual path loads one
256-bit vector from each buffer per iteration. Ptxas can interleave reduction
with the load batch; source batching is not a promise of eight simultaneously
outstanding hardware loads. Every lane feeds the runtime magic comparison.
Default outputs remain zero; the cooperative barrier still writes control data.
Two 4 GiB input buffers are physically placed one on each side. `nbytes` is
bytes per buffer, so each launch reads `2*nbytes` in every mode.
A serve caps all of a run's buffers together with `KSCOPE_RUN_MAX_TOTAL_BYTES`:
2 GiB by default. An operator can raise it for every run, or per KernelBox boundary with
`KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY`. Two 4 GiB buffers and the kernel's other buffers
(about 1 MiB) need a cap of 10 GiB or more; under a smaller one the serve refuses the run
before it starts. Under a 5 GiB cap, save the plan with `nbytes = 2147483648` (2 GiB a side,
which read 7.44 TB/s on a B200 at that size). Under the 2 GiB default, keep each side under 1 GiB so the
other buffers fit too, for example `nbytes = 1006632960` (960 MiB).

Select the kernel and click Time; edit only `mode` to compare these policies
with the saved launch settings. Reinstall with:

```bash
python3 studio/kernelscope/demos/dram_bandwidth/install_normal.py \
  --name dram_read_persistent256_rare --evidence /tmp/persistent256
```

`tune_persistent256.py` and `verify_persistent256.py` measure the batch and block variants again
and check the result.
