# DRAM bandwidth gallery

For the fastest read baselines, use `dram_read_normal256` (ordinary allocation)
or `dram_read_dual256_rare` (two explicitly placed side buffers). Both use
256-bit loads, runtime-magic conditional stores and saved 8 GiB launch plans.

For explicit dual-buffer reads, persistent 70+70/all-SM comparisons, and
conditional-store readers, see [Two-side readers and UI instructions](SIDES.md).

Five small CUDA kernels with coalesced 128-bit loads/stores, four-way loop
unrolling, `__restrict__` pointers, and scalar tails. The read kernel keeps
four independent accumulators and writes one checksum per launched thread.
They accept every `n` including zero; pointers must be 16-byte aligned and
non-overlapping. Allocate `grid.x * block.x` floats for the read checksum.
The other destinations hold `n` floats. Launches are one-dimensional.

| Kernel | Operation | Logical traffic |
|---|---|---|
| `dram_read` | Sum each thread's vector stream | `4*n + 4*grid.x*block.x` bytes |
| `dram_write` | Fill with 1 | `4*n` bytes |
| `dram_copy` | `out = a` | `8*n` bytes |
| `dram_scale` | `out = 2*a` | `8*n` bytes |
| `dram_triad` | `out = fma(2, a, b)` | `12*n` bytes |

The TOML plans use 512 MiB per streaming buffer, 4096 blocks of 256 threads,
and a 0.25-second benchmark with five warmups. Launch sizes were selected by
an on-device sweep on B300 sm_103a. This is a measured starting point, not a
claim of optimality on every GPU. `readback = 0` avoids retaining large output
blobs during bandwidth runs; correctness is checked independently below.

## Install

From the repository root, with CUDA Explorer running on port 8321:

```bash
python3 studio/kernelscope/demos/dram_bandwidth/install.py --arch sm_103a \
  --bench --evidence /tmp/dram-results
```

`--base` selects another server. Installation rebuilds the named artifacts
and replaces their active launch plans; saved version history is retained.
The 23 gallery entries appear in CUDA Explorer's picker:

* `dram_<kind>`: ordinary CUDA allocation, without placement. The `any`
  policy lets KernelBox choose one side per allocation; it does not stripe a
  single allocation.
* `dram_<kind>_side0`, `_side1`: the streaming buffers on one physical side.
* `dram_<kind>_stripe`: streaming buffers striped in 16 MiB chunks across the two sides.
* `dram_copy_cross`, `dram_scale_cross`, `dram_triad_cross`: inputs on side 0,
  output on side 1. These describe **buffer placement**; they do not pin SMs
  or guarantee that every access is local to the executing SM.

Only the read kernel's large input is explicitly placed. Its 4 MiB checksum
would round up to two 16 MiB stripe chunks, so it stays unplaced. For a GPU
with one locality domain, or a driver without CUDA's locality API, install only
`--policies default`.

The installer retains each complete API result and a summary containing
logical bytes, median event time, TB/s, cubin hash, run ID, GPU UUID, and
placement provenance. TB/s means `logical_bytes / seconds / 1e12`; it is not
an NCU measurement of physical DRAM transactions. Large working sets exceed
B300 L2, but checksum writes, caches, and write completion still distinguish
logical throughput from physical bus traffic. Runs use the normal KernelBox
benchmark protocol; compilation, allocation, seed generation and readback
are outside the reported kernel time. Avoid concurrent GPU workloads when
comparing policies.

## Verify

```bash
python3 studio/kernelscope/demos/dram_bandwidth/verify.py --arch sm_103a \
  --evidence /tmp/dram-correctness
```

This installs five separate `*_check` entries, preserving benchmark plans.
It checks all output elements against a CPU reference at zero tolerance for
`n = 0, 1, 3, 4, 2053, 16385`, including eight poison guard elements after
the legal output range. These cover empty work, vector boundaries, partial
vectors, and repeated grid-stride iterations. The full worker comparison
must explicitly pass; a successful launch alone does not count. The final
check plan remains runnable in the editor. Bandwidth runs themselves do not
claim full-output correctness on their much larger random inputs.

## What placement needs

The placed policies need a B200 or B300 whose KernelBox driver has CUDA's
locality API (branch 615 or later, or Modal's image with the CUDA
compatibility driver). KernelBox makes each placed buffer on one locality
domain and echoes the driver's read-back side, and CUDA Explorer refuses a run
whose echo does not match the policy (docs/LAUNCH_PLAN.md §1.5). Nothing else
is set up: no daemon, no MPS and no serve setting. SM-to-side mapping is a
separate supported feature; see `examples/die_sides/side_aware.cu` and
LAUNCH_PLAN's `sm_side` fill.

## Tuned ordinary-allocation read-only kernels

Select **dram_read_normal256** or **dram_read_normal256_mlp8** on boundary
**b300**, then click **Time**. Both saved plans use 8 GiB random bytes,
32768 blocks × 1024 threads and a runtime 64-bit conditional store. They need
no placement or SM map. All output words are checked against zero.

The original reader uses sequential native 256-bit loads; loop unrolling
alone does not overlap them. The MLP comparison batches eight independent
loads in source; the compiled code issues four before the first dependent
use. Measured in CUDA Explorer: **7.48 TB/s** original, **7.49 TB/s** MLP.
Matching the cold-cache benchmark policy gives the same performance in
standalone CUDA and CUDA Explorer.

Source/defaults are the corresponding `.cu` / `.toml` files. Reinstall with
`install_normal.py --name <entry> --evidence <directory>` using the studio venv
on the server host. `tune_normal.py` generates the initial CUDA sweep;
`tune_normal_mlp.py` adds explicit load batches and matched timing modes.
`verify_normal.py` checks the original reader's coverage and conditional store.

If another workload occupies most GPU memory, reduce `dims.nbytes` in the
plan to 4294967296 (4 GiB); initialization requires temporary memory as well
as the input buffer. `n_vec` follows the dimension automatically.
