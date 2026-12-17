# KernelBox quickstart

This page is the shortest runnable path through KernelBox: first on a Linux machine with its own GPU, then
as an MCP server for agents. [README.md](README.md) says what KernelBox is and which way in to use. To run
KernelBox on Modal from a machine without CUDA, such as a Mac, follow
[docs/kernelbox.md](../../docs/kernelbox.md) instead.

## Set up a local GPU machine

```bash
cd studio/kernelbox
make setup
```

This leaves the runnable command at `./build/tools/kbox`. `make install` is optional and puts a `kbox`
wrapper on your `PATH`. KernelBox needs Linux, an NVIDIA GPU, CUDA 13.5 (`nvcc`), GCC, Python 3.11 or later
and [uv](https://docs.astral.sh/uv/). Triton kernels also need the Python development headers
(`sudo apt install python3-dev`).

## Run an example

```bash
./build/tools/kbox iterate examples/dev/test_scale.py
```

Edit `examples/kernels/scale.cu` and save, and kbox recompiles and reruns it at once. Press Ctrl+C to stop.

## Write your own

The kernel, `my_kernel.cu`:

```c
extern "C" __global__ void scale(const float *in, float *out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 2.5f;
}
```

The test, `test.py`:

```python
import torch
def init_once():
    x = torch.randn(4096, device="cuda")
    return {"kernel": "my_kernel.cu", "inputs": [x], "expected": [x * 2.5]}
def run(inputs, kernel):
    return [kernel(inputs[0])]
```

```bash
./build/tools/kbox iterate test.py           # watch mode
./build/tools/kbox test.py --once            # one run
./build/tools/kbox test.py --once --bench    # one run, then a benchmark
```

## Benchmark

Add `"benchmark": True` to the state dict, or pass `--bench`:

```bash
./build/tools/kbox iterate test.py --bench
```

The output looks like this:

```
GPU:  min=0.076ms  median=0.079ms  mean=0.091ms  max=0.570ms  (100 iters)
Wall: min=0.092ms  median=0.096ms  mean=0.109ms  max=0.602ms
```

The options are `--warmup N`, `--iters N`, `--benchtime S`, `--l2-flush N` and `--l2-flush-per-iter N`.
[docs/ITERATE.md](docs/ITERATE.md#state-dictionary-keys) lists every state dict key with its type and
default.

## Debug a failure

```bash
./build/tools/kbox iterate test.py --dump debug.h5
```

## The MCP server, for agents

KernelBox includes an MCP server that runs and profiles your kernels and cubins on GPUs.

```bash
# stdio, for Claude Code, Codex, Cursor and other local clients
kbox mcp

# SSE, for web clients. A network server needs a token, kept in a 0600 JSON file that names
# each token's agent: {"agents": {"me": {"token": "<token>"}}}. `kbox mcp --generate-token`
# prints a token to put there, and MCP_AUTH.md explains the file.
kbox mcp --transport sse --port 8000 --tokens-file ~/.config/kernelbox-mcp/tokens.json
```

For an agent on the GPU machine itself, the client configuration is:

```json
{"mcpServers": {"kernelbox": {"command": "kbox", "args": ["mcp"]}}}
```

For an agent on another machine, SSH carries stdio, so no port needs to be open:

```json
{"mcpServers": {"kernelbox": {"command": "ssh", "args": ["your-gpu-machine", "kbox", "mcp"]}}}
```

`kbox mcp --selftest` probes a running server's tool surface. [MCP_AUTH.md](MCP_AUTH.md) covers tokens,
and [MCP_ARCHITECTURE.md](MCP_ARCHITECTURE.md) covers the server's design and its Modal deployment.

### Tools

The server has tools that run prebuilt cubins and posted harnesses (`run_cubin`, `run_cubin_batch`,
`submit_cubin_batch`, `run_harness`), Nsight Compute profiling, disassembly and SASS editing, artifacts,
and staged blobs. [MCP_TOOLS.md](MCP_TOOLS.md) lists every tool with its description, and
`kbox_help("<tool>")` on the server gives the long form, errors included.

### Example: an A/B run with a check and a benchmark

These are the arguments of one `run_cubin_batch` call, from any MCP client, or from Python in a CUDA
Explorer checkout with `rsi_core.mcp.call("run_cubin_batch", args)`. Item A doubles a buffer seeded with
1.5 and is checked against 3.0 on the GPU. Item B is a rewrite of the same kernel. It is checked the same
way and also byte for byte against A's output (`repeat.reference`). Both are timed.

```json
{"priority": "background", "items": [
  {"kernel_source": "extern \"C\" __global__ void twice(float *x, unsigned n) {\n  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) x[i] *= 2.0f;\n}\n",
   "func_names": ["twice"], "n": 4096,
   "plan": {"constants": {"BLOCK": 256}, "steps": [
     {"kernel": 0, "grid": "(n + BLOCK - 1) // BLOCK", "block": "BLOCK",
      "clear_outputs": false,
      "params": [{"ptr": "output", "idx": 0}, {"scalar": "uint32", "expr": "n"}]}]},
   "outputs": [{"spec": "float32;n=4096",
                "seed": {"pattern": "constant", "elem": "f32", "value": 1.5},
                "expected": {"pattern": "constant", "elem": "f32", "value": 3.0,
                             "atol": 0, "rtol": 0},
                "return": {"mode": "none"}}],
   "benchmark": {"benchtime": 0.5}},
  {"kernel_source": "extern \"C\" __global__ void twice(float *x, unsigned n) {\n  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) x[i] += x[i];\n}\n",
   "func_names": ["twice"], "n": 4096,
   "plan": {"constants": {"BLOCK": 256}, "steps": [
     {"kernel": 0, "grid": "(n + BLOCK - 1) // BLOCK", "block": "BLOCK",
      "clear_outputs": false,
      "params": [{"ptr": "output", "idx": 0}, {"scalar": "uint32", "expr": "n"}]}]},
   "outputs": [{"spec": "float32;n=4096",
                "seed": {"pattern": "constant", "elem": "f32", "value": 1.5},
                "expected": {"pattern": "constant", "elem": "f32", "value": 3.0,
                             "atol": 0, "rtol": 0},
                "return": {"mode": "none"}}],
   "repeat": {"runs": 1, "outputs": [0], "reference": {"item": 0}},
   "benchmark": {"benchtime": 0.5}}
]}
```

Read `results[i].ok` and `results[i].compare` (the check against
`expected`), `results[1].repeat.wrong` (false when B wrote A's bytes) and
`results[i].benchmark.median_us`. Set `n` on the item, because the plan's `n` defaults
to 1 and not to a buffer's size. `clear_outputs: false` keeps the seed that the
kernel reads. `kbox_help('run_cubin')` on the server has the item schema and
a worked A/B of two cubins, and `kbox_help('plan')` has the plan grammar.

## Full docs

[docs/ITERATE.md](docs/ITERATE.md) has the complete test file contract and every option.
