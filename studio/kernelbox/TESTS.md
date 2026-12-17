# KernelBox tests

KernelBox has three test gates. The first two need Linux, the CUDA toolkit and, for `test-cli`, an NVIDIA GPU.
The Python tests run on any machine.

```sh
make -C studio/kernelbox check-c          # every C source against the real CUDA headers, no link
make -C studio/kernelbox test-cli         # builds kbox and its worker, then runs the kbox command end to end
uv run tests/extra.py extra-tests/kernelbox   # the Python tests, from the checkout root
```

Run one Python file with `uv run tests/extra.py extra-tests/kernelbox/test_x.py`, or a single test with a
pytest selector after the path. The runner (`tests/unit.py`) sets `KBOX_MCP_OFFLINE=1`, points
`SASS_SCHED_DATA` at the checkout's scheduler bundle and builds `PYTHONPATH`, so do not call pytest by hand
with the repo's environment half set. `make extra-tests` at the checkout root runs every package's suite.

## What `make test-cli` covers

The script is `extra-tests/kernelbox/kbox_cli.sh`. It checks:

- `kbox --help`, `kbox version` and command dispatch, including the shorthand that runs a test file
  directly and the usage error for no command;
- every iterate example in `examples/dev/test_*.py`, except `test_mlp_debug.py`, which fails on purpose;
- an isolated `kernel_mode` CUDA benchmark;
- watch-mode reloads after a change to a `.pt` input, an `h5_suite` case file (changed or added), a helper
  module, or an inline `kernel_source`;
- the scratch buffer and custom parameter contracts;
- the wrapper that `make install` writes.

## Manual checks

- `kbox iterate examples/dev/test_mlp_debug.py --once --dump debug.h5` exercises `--dump`, `--dump_min` and
  `--dump_max` on an example that fails on purpose.
- Watch any `examples/dev/test_*.py` with `kbox iterate` and edit its kernel.

Kernel fixtures live in `examples/kernels/` and data fixtures in `examples/data/`. `make example-data`
regenerates the data.
