# torch-graph

Extract, inspect, visualize, and edit PyTorch ATen forward/backward/optimizer graphs as clean Python, and reinstall your edits onto live models with full autograd support.

## Install

The base install is a light reader that needs no PyTorch: `tg_opdump` reads `.h5` op dumps, and the
package carries the H5Web viewer assets that CUDA Explorer's KernelScope page uses. Capture, export
and the dumps themselves need the `torch` extra.

```bash
python3 -m pip install -e .            # the reader only: h5py, hdf5plugin, numpy
python3 -m pip install -e '.[torch]'   # everything below (install your own torch first to keep it)
```

The `kbox` extra adds KernelBox from this repository, and the `remote` extra the client for the hosted
check; [docs/EXTRACT_MODIFY_RUN.md](docs/EXTRACT_MODIFY_RUN.md#install) explains which to choose.

### 1. Capture and export an editable ATen program

```python
import torch
import torch.nn as nn
from torch_graph import capture_aten_graphs, export_aten_program, explain
from torch_graph.install import install

model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
x = torch.randn(8, 64)

# Inspect graph summary, parameter mapping, and ops
print(explain(model, x))

# Capture forward + backward ATen graphs and export to runnable Python
_, capture = capture_aten_graphs(model, x, run_backward=True)
export_aten_program(capture, "model_aten.py")
```

### 2. Drop-in `torch.compile` replacement (`auto_install`)

```python
import torch
from torch_graph import auto_install

auto_install.patch()
model = torch.compile(model)
out = model(x)  # captures model_aten.py into .torch_graph_cache/ and reloads edits on rerun
```

### 3. CLI workflows

The package also installs this CLI as the `torch-graph` command.

```bash
# Auto-extract models from a script
python3 -m torch_graph train.py -o outputs/

# Run a script with torch.compile replaced by ATen capture/install
python3 -m torch_graph install train.py

# Dump per-op input/output tensors to HDF5 (readable via tg_opdump without torch)
python3 -m torch_graph dump train.py -o ops.h5
```

### 4. Standalone HDF5 op-dump reader (`tg_opdump`)

`tg_opdump` is a lightweight `numpy` + `h5py` reader included in the package for inspecting `.h5` op dumps and rendering standalone replay scripts without requiring PyTorch at read time.

### 5. Recipes and examples

`recipes/` holds the entry points for real training scripts: nanoGPT (`recipes/nanogpt.py`), llm.c's GPT-2
(`recipes/llmc_gpt2.py`), nanochat (`recipes/nanochat_wrapper.py`) and a template for your own. Each one
names the repository to clone and the step to capture; `extract_repo.py` runs a recipe. `examples/`
walks through MNIST, nanoGPT, the one-line API and the aten export.

## Documentation

- [docs/EXTRACT_MODIFY_RUN.md](docs/EXTRACT_MODIFY_RUN.md): install, capture, edit and reinstall.
- [docs/TORCH_GRAPH_TO_KERNELBOX.md](docs/TORCH_GRAPH_TO_KERNELBOX.md): hand op dumps to KernelBox, locally or
  on a hosted GPU.
- [docs/OPDUMP_FORMAT.md](docs/OPDUMP_FORMAT.md): the `torchgraph-opdump@2` H5 format.
- [docs/SPEC_TORCH_GRAPH.md](docs/SPEC_TORCH_GRAPH.md): what the package guarantees, and its known limits.
- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): the capture flow and the directory map, for developers.

## Testing

The suite lives in `extra-tests/torchgraph/` at the repository root and needs the `torch` extra;
[TESTS.md](TESTS.md) has the commands.

## License

MIT — see [LICENSE](LICENSE). Bundled viewer assets list third-party notices in [`torch_graph/h5web_bundle/THIRD_PARTY_LICENSES.md`](torch_graph/h5web_bundle/THIRD_PARTY_LICENSES.md).
