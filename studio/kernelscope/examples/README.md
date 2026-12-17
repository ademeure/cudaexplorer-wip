# KernelScope example projects

These are larger worked projects than the gallery a new workspace gets. Each one installs into a running serve, or
starts its own with one command from `studio/kernelscope`:

| Command | Folder | What it brings |
| --- | --- | --- |
| `make llmc-demo` | [llmc/](llmc/README.md) | llm.c as two multi-file projects: `train_gpt2.cu` with its 25 kernels, and the 22 `dev/cuda` microbenchmarks, with a launch plan for every kernel and captured GPT-2 activations |
| `make nanochat-demo` | `nanochat/` | nanochat's weightless RMSNorm, half-split rotary embedding and squared-ReLU kernels, bound to captured activations |
| `make deepseek-demo` | [deepseek/](deepseek/README.md) | four FP8 and FP4 GEMV and MoE reference kernels in the shape of a low-precision decode step, with plans and a NumPy reference |

Each demo starts a serve on its own port (8410, 8411 and 8412) and its own data folder unless one already answers
there, installs its projects and plans, copies its captures and prints the URL. Running it again updates the same
serve. The serve needs:

- a Python 3.12 environment with the studio's packages, at `.venv/` in the repository root or named by
  `KSCOPE_PYTHON` (`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r scripts/venv_requirements.txt`);
- the `sass` engine and `cuda-edit`, which `uv run local.py --cpu` builds into `studio/kernelbox/build/modal-bins/`,
  or `SASS_SERVE_BIN` and `CUDA_EDIT`;
- the CUDA 13.5 toolkit to build, and a KernelBox boundary (`KBOX_MCP_URL`, `KBOX_MCP_TOKEN_FILE`) to run, time or
  trace on a GPU.

Two smaller examples have no demo command:

- `die_sides/` shows a two-die Blackwell GPU's near and far memory sides: one streaming kernel and plans that place
  its buffers on one side, across the sides or striped. Open it in the IDE and compare the plans' times on a B200
  or B300.
- `gemv_grouped/` is a grouped GEMV with a fused RMSNorm whose plan feeds twelve pointer parameters by name.

The llm.c and nanochat code keeps its MIT licence in each folder; see
[THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md).
