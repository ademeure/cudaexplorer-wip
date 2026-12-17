# KernelBox: agent guide

## What it is

KernelBox compiles, runs, checks, times and profiles CUDA kernels. Its MCP server (`kbox mcp`) is how
CUDA Explorer reaches a GPU, local or remote. This package also holds the `kbox` command, climb, CompileIQ
and the ATen reference kernels. The SASS editor that `kbox sass` runs lives in `kerneltools.sassedit`.

## Commands

- **Make a kernel faster.** Follow [docs/AGENT_LOOP.md](docs/AGENT_LOOP.md).
- **Run a cubin on a GPU.** `kbox run K.cubin --plan-file K.toml --boundary <name> [--gpu-type <card>]`,
  with `KBOX_MCP_PRIORITY=background`. Name the boundary on every call, and never fall back to another
  one. `kbox doctor --agent` names each missing export. Without a built `kbox`, run
  `python -m kernelbox.<module>` (for example `python -m kernelbox.remote_run`).
- **Climb** is `kbox climb <verb>`, or `python -m kernelbox.climb <verb>` without the binary.
- **Test one file**, from the checkout root: `uv run tests/extra.py extra-tests/kernelbox/<file>`. The
  runner sets `KBOX_MCP_OFFLINE=1`, `SASS_SCHED_DATA` and `PYTHONPATH` for you. [TESTS.md](TESTS.md)
  lists the other gates.

## Rules

- **Keep a new MCP tool's first docstring paragraph short**, because every agent pays for it on each
  tools/list scan.
- **Never execute user code in the MCP server.** Posted Python runs only in `HarnessGpuEvaluator`.
- **Cache keys.** Put whatever changes a cubin into `nvrtc._request_parts` or the read set, and test the
  NVRTC cache warm too, because a missing part serves a stale cubin while every cold test passes.
- **Billed boundaries.** Call `refuse_unchosen_billed` before a new client path reaches one.
- **Reference kernels.** `ref_kernels/registry.py` and its precision variants are their one source. Each
  static CUDA source lives in `ref_kernels/kernels/<tier>/<name>.cu` and each static plan in
  `ref_kernels/plans/<tier>.json`, read through `ref_kernels/_assets.py`
  ([ref_kernels/README.md](python/kernelbox/ref_kernels/README.md)). Never loosen a tolerance or the FP64
  budget to make a kernel pass. Fix the arithmetic.
- **Knobs in tests.** Change a server setting with `Settings.replace(...)`, never through `os.environ`,
  because settings are read once when the server state is built.
- **Leave a real Modal deploy to the owner.**

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): the run path, entry points, task router, test tiers,
  invariants, pitfalls, environment and directory map.
- [MCP_ARCHITECTURE.md](MCP_ARCHITECTURE.md) and [docs/MCP_OPERATOR_REFERENCE.md](docs/MCP_OPERATOR_REFERENCE.md):
  the server.
- [docs/SASS_EDITING.md](docs/SASS_EDITING.md): SASS-edit verbs, gates and refusals (grep by heading).
- [docs/CLIMB.md](docs/CLIMB.md), [docs/INTERNALS.md](docs/INTERNALS.md), [TESTS.md](TESTS.md).
