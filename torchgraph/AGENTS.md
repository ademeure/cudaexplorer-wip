# torchgraph: PyTorch capture and op dumps

## What it is

`torch_graph` captures a PyTorch model's ATen forward and backward graphs, exports them as editable Python,
installs edited graphs back into the model, and hands op dumps (`torchgraph-opdump@2` H5) to KernelBox,
KernelScope and numscope. The directory is `torchgraph/`, the import package is and stays `torch_graph`, and
`tg_opdump/` is the one op-dump reader.

## Commands

- **Test one file**, from the repository root: `python -m pytest -q extra-tests/torchgraph/<file>`, in an
  environment with the `torch` extra. The whole suite is `python -m pytest -q extra-tests/torchgraph`.
- **After a capture change**, run the capture gates together. [TESTS.md](TESTS.md), "Focused capture gates",
  has the command.
- **GPU tests** run in the same suite on a host with a local CUDA device and skip elsewhere. A remote
  KernelBox boundary does not run them.
- **CLI.** `python -m torch_graph <script.py>`, `install`, `dump`, `kbox <h5>`, `kbox-submit <dir>`.

## Rules

- **Keep the base install free of torch.** The studio images and numscope use the light reader (`tg_opdump`,
  the viewer assets and the reference-kernel alias); everything that imports torch is behind the `torch` extra,
  and `torch_graph/__init__.py` imports nothing until a name is used.
- **Two proxies.** Land a capture fix in both `auto_install.py:_CompiledModelProxy` and
  `_ai_fn_proxy.py:_CompiledFnProxy`, because each has its own `_capture_variant`.
- **Check the ten capture invariants** in [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md) before you merge
  a capture change, because they break silently.
- **To recapture, move `.torch_graph_cache/` aside.** A helper edit does not invalidate a variant, because
  the staleness hash covers `forward` bodies only.
- **A test that touches `auto_install`** uses the `capture_state` fixture in
  `extra-tests/torchgraph/conftest.py`, which
  restores the patched state. Without it, other tests go red far away under xdist.
- **Never import `auto_install` from export**, because importing it patches `torch.compile`.
- **Use the `remote` extra for hosted-only checks.** The `kbox` extra brings kernelbox, which pins
  `torch>=2.12,<2.13` and replaces a newer torch in your environment.

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): the capture flow, entry points, tasks, test tiers, the
  capture invariants, pitfalls, the cache and env knobs, the directory map.
- [docs/EXTRACT_MODIFY_RUN.md](docs/EXTRACT_MODIFY_RUN.md): the install matrix, capture, edit and install.
- [docs/TORCH_GRAPH_TO_KERNELBOX.md](docs/TORCH_GRAPH_TO_KERNELBOX.md): the H5 handoff and the hosted-GPU
  install.
- [docs/OPDUMP_FORMAT.md](docs/OPDUMP_FORMAT.md): the `torchgraph-opdump@2` spec.
