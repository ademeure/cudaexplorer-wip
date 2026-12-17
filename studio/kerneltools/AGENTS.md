# kerneltools: agent guide

## What it is

kerneltools (distribution `rsi-kerneltools`) is the plain Python library under KernelBox and KernelScope, so
neither app imports or starts the other, and it imports neither. It holds the SASS editor (`sassedit`, with
its own guide), the SASS composer (`compose/`), the SASS workflow and its worker pool, the NVRTC compile
helpers, seeds, quantize, GPU state, the A/B verdict, virtual registers (`vsass*.py`) and the data files. The
apps hold the command lines and servers.

## Commands

- **Test.** `make extra-tests ARGS="extra-tests/kerneltools"` at the root. `make test` runs the quick
  tests of the whole repository, `extra-tests/kerneltools/test_vsass_names_formatters.py` among them.
- **Build the seed mix's C loop.** `make -C studio/kerneltools seedmix`, which KernelBox's
  `make -C studio/kernelbox seedmix` and `tools` targets also run.

## Rules

- **Never import `kernelbox` or `lineinfo_split` here**, at module level or inside a function. An editable
  install hides such an import from the tests.
- **Generated data tables.** Never hand-edit `python/kerneltools/data/{stall,latency,subpipe}_table.json`,
  `pair_floors.json` or `measured_gpu_peaks.json`, because they are generated from measurements.
- **Keep `import kerneltools` free of side effects**: no library preload, no env read, no path resolve.
- **Start a Python child with `rsi_core.paths.child_pythonpath`**, which puts this unit's `python/` beside
  KernelBox's in the same order.
- **Keep `compose/` inside its [contract](../../docs/design/SASS_COMPOSE.md)**, and check a composed cubin
  with `compose/verify.py`.
- **Install this unit only from its path**, never by name, because the PyPI name `kerneltools` is not ours.

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): each part, a task router, invariants, pitfalls and the
  directory map, for this guide and sassedit's.
- [data/README.md](python/kerneltools/data/README.md): the data files, and which are generated.
- [docs/COMPOSE_FUZZ.md](docs/COMPOSE_FUZZ.md): the composer's fuzzer.
