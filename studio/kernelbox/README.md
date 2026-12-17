# KernelBox

KernelBox runs CUDA kernels on GPUs. Most people reach it through an MCP server, which
[docs/kernelbox.md](../../docs/kernelbox.md) sets up on Modal. This page is about the other way in:
the `kbox` command and the tools in this folder, for developing kernels on a machine with its own
NVIDIA GPU and for working on KernelBox itself.

## Set up

On Linux with the CUDA toolkit installed, run this from `studio/kernelbox`:

```sh
make setup            # checks the toolkit, runs uv sync, builds kbox and its worker, writes the example data
make install          # optional: puts a kbox wrapper in /usr/local/bin (PREFIX=~/.local for no root)
```

`make setup` stops before downloading anything when the system toolkit is not the pinned CUDA
version, and says what to do. `make check-cuda`, `make cuda-verify` and `make cuda-version` check
the toolkit on their own. On macOS, `make setup` installs only the Python side, because the worker
needs Linux and CUDA. GPU work from a Mac goes through a KernelBox deployment instead.

## Iterate on a kernel

A test file holds the inputs, the expected outputs and a `run()` that launches your kernel.
`kbox iterate` loads the inputs once, then reruns `run()` and checks its outputs every time you save.

```sh
kbox iterate examples/dev/test_tutorial_01_basics.py
kbox iterate examples/dev/test_scale.py --once --bench     # check once, then time it
kbox examples/dev/test_scale.py                           # the same as kbox iterate
```

`--fuzz N` also reruns the kernel on N input sets full of NaN, infinities, subnormals and boundary
values, and `--probe` plants such values at chosen positions. Both compare against the test
file's `reference()`. [docs/ITERATE.md](docs/ITERATE.md) describes the test file format and every
option.

`kbox batch DIR` runs every test file in a folder in one process. `kbox batch -r
kernelbox.ref_kernels.registry` runs the reference kernels of the ATen registry over many seeds
and shapes, and `--manifest FILE` writes a record of what passed.
[python/kernelbox/ref_kernels/README.md](python/kernelbox/ref_kernels/README.md) explains the
registry and its precision variants, and
[FUZZ_EDGE_CASES.md](python/kernelbox/ref_kernels/FUZZ_EDGE_CASES.md) lists the ops whose
special-value tolerances are wider, with the reasons.

## Examples

`examples/dev/` holds a ten-step tutorial (`test_tutorial_01` to `test_tutorial_10`) and worked
examples for Triton, inline CUDA, several outputs, shared memory, TMA and kernel-mode launches.
`examples/data/` holds the HDF5 inputs they read, and `make example-data` writes the rest.
`examples/authoring/` shows how to write a dataset and its check for a new kernel
([docs/AUTHORING.md](docs/AUTHORING.md)), `examples/climb/` holds two small `kbox climb` tasks
with right, wrong, slower and skipping candidates, and `examples/compileiq/` prepares a CompileIQ
run.

## Benchmark tasks and speed of light

`bench/` holds tasks for agents that make kernels faster, in the `kbox climb` format, and the
measured speed-of-light curves of two boards (`bench/<board>/sol.json`). `kbox climb` reads those
curves to say how close a kernel is to the hardware's limit. `bench/bench.py` validates and runs
the tasks and measures new curves. Some tasks adapt problems from KernelBench-Hard and
KernelBench-Mega, under the MIT license in [bench/NOTICE](bench/NOTICE).
[bench/README.md](bench/README.md) and [docs/CLIMB.md](docs/CLIMB.md) explain both.

## Scripts

The scripts in `scripts/` run from this folder with the KernelBox environment's Python.

| Script | What it does |
| --- | --- |
| `sweep_precision.py`, `sweep_fusion.py`, `sweep_backward.py`, `sweep_error.py` | Measure the error of compound ops in f32, bf16, f16 and fp8 against f64, fused and unfused, forward and backward |
| `error_budget.py` | Fails when an op's error exceeds its budget, for CI |
| `generate_report.py` | Turns the sweeps' CSV files into one HTML report |
| `kbox_numscope.py`, `aten_fp32_numscope.py`, `numscope_gallery.py` | NumScope reports of an op, of the FP32 ATen registry, and of the demo gallery |
| `bench_quantize.py` | Times the input quantizer that runs while each case's inputs are generated |
| `kbox_status.py` | Shows a shared deployment's GPU pool: who runs, the queue of each class and its floor |
| `kbox_mcp_artifact.py` | Lists, reads and exports review artifacts, including reports Nsight Compute opens |
| `residue_check.py` | Checks that a fresh worker cannot read what the previous user's run left on the GPU |
| `l2_evict_last_check.py`, `repeat_restore_check.py` | Check the worker's cold L2 preparation and run_cubin's restore between repeats |
| `clock_floor.py` | Measures the clocks to lock a dedicated GPU at ([docs/FIXED_CLOCKS.md](docs/FIXED_CLOCKS.md)) |
| `stamp_registry_manifest.py` | Stamps a registry manifest from another machine with this checkout's commit and the time |
| `research/` | A modal.Queue latency benchmark, a probe of input copy races, and a simulation of the shared-GPU scheduler |

`tools/power_check.py` checks NVML power sampling on real GPUs, and `tools/page_side_check.py`
checks the L2 side and page hash. Both start a temporary Modal app from this checkout, in the
environment that `--env` or `MODAL_ENVIRONMENT` names, and never in Modal's default environment.

## Tests

`make check-c` checks the C sources against the real CUDA headers, and `make test-cli` runs the
`kbox` command end to end on this machine's GPU. The Python tests are under
[extra-tests/kernelbox](../../extra-tests/kernelbox) and run with `uv run tests/extra.py
extra-tests/kernelbox` from the checkout root.
