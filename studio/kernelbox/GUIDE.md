# KernelBox developer guide

This page walks through every feature of the local `kbox iterate` loop with a runnable example.
[README.md](README.md) says what KernelBox is, and [QUICKSTART.md](QUICKSTART.md) covers setup and the
first run.


## How It Works

KernelBox uses a two-process architecture:

```
Your test file (.py)
    |
    v
Python process (kernelbox)
    - Loads test file, calls init_once() or init()
    - Compiles .cu source to cubin via NVRTC
    - Allocates GPU memory via CUDA VMM
    - Sends cubin + memory file descriptors to worker
    |
    | Unix socket + SCM_RIGHTS fd passing
    v
C worker daemon (kbox_worker_daemon)
    - Imports VMM chunks (zero-copy, same GPU memory)
    - Caches cubins by hash (avoids reloading)
    - Launches kernels on GPU
    - Returns timing and status
```

The key idea is zero-copy sharing. Both processes map the same physical GPU memory, so the Python side
writes the inputs, the worker launches the kernel, and the Python side reads the outputs without a copy at
any point. That keeps the IPC overhead of a launch at about 7 µs.


## Writing Test Files

Every test file defines two things: **state** (what to run) and **execution**
(how to run it).

### Minimal Example

```python
# test_add_one.py
import torch

def init_once():
    x = torch.arange(8, device="cuda", dtype=torch.int32)
    return {
        "kernel": "kernels/add_one.cu",
        "inputs": [x],
        "expected": [x + 1],
    }

def run(inputs, kernel):
    return [kernel(inputs[0])]
```

Run it:
```bash
kbox iterate test_add_one.py --once
```

Output:
```
[kbox] Loading test_add_one.py...
[kbox] Inputs:   torch.int32[8]
[kbox] Expected: torch.int32[8]
[kbox] Ran in 312.5ms
[kbox]   output[0]: [1, 2, 3, 4, 5, 6, 7, 8] int32 (8 elements)
[kbox] PASS: output[0]: PASS (max_err=0.00e+00)
```

### State Dictionary Keys

The dict that `init_once()` or `init()` returns controls everything.
[docs/ITERATE.md](docs/ITERATE.md#state-dictionary-keys) lists every key with its type and default.

### init_once() vs init()

- **`init_once()`** is called once, and its inputs persist across hot reloads. Use it to keep the same
  test data while you edit the kernel.
- **`init()`** is called before every run, so the inputs are fresh each time. Use it when the inputs
  depend on code that changes.

### The run() Function

`run()` receives inputs and optionally a kernel handle:

```python
# Pure PyTorch (no kernel)
def run(inputs):
    return [torch.relu(inputs[0])]

# With kernel handle
def run(inputs, kernel):
    return [kernel(inputs[0])]

# With scratch pointer
def run(inputs, kernel, scratch_ptr):
    return [kernel(inputs[0])]

# Multi-kernel
def run(inputs, kernels):
    out1 = kernels[0](inputs[0])
    out2 = kernels[1](inputs[0])
    return [out1, out2]
```

The return value is always a **list of output tensors**.

### The post() Hook

Optional. Called after verification with the outputs and full state:

```python
def post(outputs, state):
    print(f"Max value: {outputs[0].max().item():.4f}")
```


## Inline Kernels

You can embed CUDA source directly in the test file:

```python
SCALE_KERNEL = r"""
extern "C" __global__ void scale(
    const float *in0, float *out0, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out0[i] = in0[i] * 2.5f;
}
"""

def init_once():
    x = torch.randn(4096, device="cuda")
    return {
        "kernel_source": SCALE_KERNEL,
        "inputs": [x],
        "expected": [x * 2.5],
    }

def run(inputs, kernel):
    return [kernel(inputs[0])]
```

Changes to the test file trigger hot-reload, so editing the inline kernel
source and saving will recompile and re-run.


## Custom Kernel Parameters

The default parameter layout is `(in0, in1, ..., out0, out1, ..., n)`. For
kernels with different signatures, use `params=[]`:

```python
# Kernel signature: scale_shift(const float *x, float *y, float a, float b, uint n)
KERNEL = r"""
extern "C" __global__ void scale_shift(
    const float *x, float *y, float a, float b, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b;
}
"""

def init_once():
    x = torch.randn(4096, device="cuda")
    a, b = 2.5, -1.0
    return {
        "kernel_source": KERNEL,
        "inputs": [x],
        "expected": [a * x + b],
        "outputs": 1,
    }

def run(inputs, kernel):
    import numpy as np
    return [kernel(inputs[0], params=[
        kernel.in_ptr(0),       # x pointer
        kernel.out_ptr(0),      # y pointer
        np.float32(2.5),        # a
        np.float32(-1.0),       # b
        np.uint32(inputs[0].numel()),  # n
    ])]
```

The pointer helpers are `kernel.in_ptr(i)`, a lazy reference to input buffer `i`, `kernel.out_ptr(i)`,
a lazy reference to output buffer `i`, and `kernel.scratch_ptr`, the scratch buffer's address. They resolve
to device virtual addresses at launch time.


## Multiple Outputs

```python
KERNEL = r"""
extern "C" __global__ void split(
    const float *in0, float *out0, float *out1, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out0[i] = in0[i] + 1.0f;
        out1[i] = in0[i] * 2.0f;
    }
}
"""

def init_once():
    x = torch.randn(4096, device="cuda")
    return {
        "kernel_source": KERNEL,
        "inputs": [x],
        "expected": [x + 1.0, x * 2.0],
        "outputs": 2,
    }

def run(inputs, kernel):
    return list(kernel(inputs[0]))
```


## Data-Driven Tests

### Single data file

```python
def init_once():
    return {"h5": "data/mlp.pt"}

def run(inputs):
    hidden = torch.relu(inputs.x @ inputs.w1 + inputs.b1)
    return [hidden @ inputs.w2 + inputs.b2]
```

The `.pt` or `.h5` file contains named tensors. Keys starting with `expected`
are separated as expected outputs; everything else becomes inputs accessible
via `inputs.key_name`.

### Test suites (directory of cases)

```python
def init_once():
    return {"h5_suite": "data/mlp_cases/"}

def run(inputs):
    hidden = torch.relu(inputs.x @ inputs.w1 + inputs.b1)
    return [hidden @ inputs.w2 + inputs.b2]
```

Each `.pt`/`.h5` file in the directory is a separate test case. All cases share
the same `run()` function. Adding a new file to the directory triggers a
hot-reload.


## Scratch Buffers

Request GPU scratch memory for intermediate computations:

```python
def init_once():
    x = torch.randn(4096, device="cuda")
    return {
        "kernel_source": KERNEL,
        "kernel_scratch_mib": 1,   # 1 MiB scratch
        "inputs": [x],
        "expected": [x * 2.0],
    }

def run(inputs, kernel, scratch_ptr):
    # scratch_ptr is a device VA (int) for 1 MiB of GPU memory
    return [kernel(inputs[0])]
```


## Triton Kernels

```python
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(input_ptr, output_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    row_start = row_idx * n_cols
    input_ptrs = input_ptr + row_start + col_offsets
    row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
    row_max = tl.max(row, axis=0)
    numerator = tl.exp(row - row_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator
    output_ptrs = output_ptr + row_start + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)

def init_once():
    rows, cols = 128, 256
    x = torch.randn(rows, cols, device="cuda")
    return {
        "triton_kernel": softmax_kernel,
        "triton_constexprs": {"BLOCK_SIZE": 256},
        "inputs": [x],
        "expected": [torch.softmax(x, dim=1)],
        "grid": rows,
        "atol": 1e-4,
    }

def run(inputs, kernel):
    return [kernel(inputs[0])]
```


## Multi-Kernel Sessions with kernel_mode()

For workloads that chain multiple kernels, define `kernel_mode()` instead of
`run()`. This gives you full control over the launch sequence:

```python
import numpy as np

ADD_ONE = r"""
extern "C" __global__ void add_one(
    const float *in0, float *out0, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out0[i] = in0[i] + 1.0f;
}
"""

DOUBLE = r"""
extern "C" __global__ void double_it(
    const float *in0, float *out1, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out1[i] = in0[i] * 2.0f;
}
"""

def init_once():
    x = torch.randn(4096, device="cuda")
    return {
        "kernel_source": [ADD_ONE, DOUBLE],
        "inputs": [x],
        "expected": [x + 1.0, x * 2.0],
        "outputs": 2,
        "atol": 1e-5,
    }

def kernel_mode(kernels, scratch_ptr, input_ptrs, output_ptrs, n):
    block = 256
    grid = (n + block - 1) // block
    return [
        {
            "kernel": kernels[0],
            "grid": grid,
            "block": block,
            "params": [input_ptrs[0], output_ptrs[0], np.uint32(n)],
        },
        {
            "kernel": kernels[1],
            "grid": grid,
            "block": block,
            "params": [input_ptrs[0], output_ptrs[1], np.uint32(n)],
            "clear_outputs": False,
        },
    ]
```

### kernel_mode() signature

The framework inspects your function signature and injects only the parameters
you ask for:

```python
def kernel_mode(kernels, input_ptrs, output_ptrs, n):
    ...
def kernel_mode(kernels, input_ptrs, output_ptrs, n, scratch_ptr):
    ...
def kernel_mode(kernels, input_ptrs, output_ptrs, n, inputs_meta, outputs_meta):
    ...
```

**Available parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `kernel` | handle | Single kernel (if only one) |
| `kernels` | list | All kernel handles |
| `input_ptrs` | list[int] | Input buffer device addresses |
| `output_ptrs` | list[int] | Output buffer device addresses |
| `n` | int | Element count |
| `scratch_ptr` | int | Scratch buffer address |
| `inputs_meta` | list[dict] | Input tensor metadata (dtype, shape, stride, numel) |
| `outputs_meta` | list[dict] | Output tensor metadata |

### Step dict format

Each step in the returned list describes one kernel launch:

```python
{
    "kernel": kernels[0],       # kernel handle (required)
    "grid": 16,                 # int or (gx, gy, gz) tuple
    "block": 256,               # int or (bx, by, bz) tuple
    "params": [...],            # parameter list
    "smem": 0,                  # shared memory bytes
    "clear_outputs": True,      # zero outputs before this launch
    "sync": False,              # synchronize after this launch
    "cooperative": False,       # launch cooperatively (grid barriers work)
}
```

`cooperative: True` launches through `cuLaunchKernelEx` with
`CU_LAUNCH_ATTRIBUTE_COOPERATIVE`, which is what makes
`cooperative_groups::this_grid().sync()` a real grid barrier. Such a grid must
fit on the device at once, so size it as `blocks_per_sm * num_sms`, where
`num_sms` is also a launch-plan expression variable. Too many blocks fails with
`CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE`. Triton kernels cannot launch
cooperatively: they use the param-buffer ABI, which the driver refuses for
cooperative launches.


## Isolated Kernel Mode (Sandboxed Evaluation)

Run `kernel_mode()` planning in a subprocess with **no GPU access**:

```bash
kbox iterate test_file.py --once --bench --isolated-kernel-benchmark
```

The subprocess receives tensor metadata and kernel handles but cannot touch GPU
memory. It returns a launch plan that the parent process executes. The MCP
`run_harness` tool relies on it: a posted harness's `kernel_mode()` plans in
such a subprocess, inside a hardened single-use Modal container.


## MCP Server (AI-Assisted Development)

KernelBox includes an MCP server for integration with AI tools:

```bash
kbox mcp
```

The server has run paths for prebuilt cubins and posted harnesses (`run_cubin`, `run_cubin_batch`, the
asynchronous `submit_cubin_batch` with `batch_status`, `batch_result` and `batch_cancel`, and
`run_harness`), Nsight Compute profiling (`profile_cubin`), compilation and disassembly
(`precompile_kernels`, `disassemble_kernel`), SASS tools, artifacts and staged blobs.
[MCP_TOOLS.md](MCP_TOOLS.md) is the per-tool reference. Each tool is a function marked `@tool(...)` in a
family module of `python/kernelbox/mcp/tools/`, and `ORDER` in `python/kernelbox/mcp/tools/registry.py`
sets the tools/list order. `kbox_orient` plans a session in one call.

Posted harness Python (`run_harness`) runs only in a hardened single-use Modal container, and its
`kernel_mode()` gets no direct GPU access, only the ability to describe a launch plan.


## Benchmarking

### CLI flags

```bash
kbox iterate test.py --once --bench                    # default: 10 warmup, 100 iters
kbox iterate test.py --once --bench --warmup 20 --iters 500
kbox iterate test.py --once --bench --benchtime 3.0    # run for 3 seconds
kbox iterate test.py --once --bench --l2-flush 1       # flush L2 before benchmark
kbox iterate test.py --once --bench --l2-flush-per-iter 1  # flush per iteration
```

### In-test benchmarking

Set `"benchmark": True` in the state dict to auto-benchmark after verification:

```python
def init_once():
    return {
        "kernel": "kernel.cu",
        "inputs": [...],
        "expected": [...],
        "benchmark": True,
        "warmup": 10,
        "iters": 200,
    }
```


## Debugging Failed Tests

### Diff dumps

When a test fails, dump diagnostics:

```bash
kbox iterate test.py --once --dump debug.h5
kbox iterate test.py --once --dump_min debug.h5   # failed outputs only
kbox iterate test.py --once --dump_max debug.h5   # all outputs, the inputs and statistics
```

The dump file contains per-output groups with `expected`, `actual`, `absdiff`,
`reldiff`, `max_abserr`, and `max_relerr`.

### Tolerance tuning

```bash
kbox iterate test.py --once --atol 1e-3 --rtol 1e-3
```

Or per-test:
```python
def init_once():
    return {
        ...,
        "atol": 1e-3,
        "rtol": 1e-3,
    }
```


## Watch Mode

The default mode. KernelBox watches for changes and re-runs:

```bash
kbox iterate test.py          # watches until Ctrl+C
kbox iterate test.py --interval 0.5   # custom poll interval
```

**Auto-watched files:**
- The test `.py` file itself
- Kernel files referenced by `kernel` key
- Data files referenced by `h5` key
- Suite directories referenced by `h5_suite`
- Python modules imported by the test file

Editing any of these triggers a reload. [docs/ITERATE.md](docs/ITERATE.md#auto-watched-inputs) has the
full list. The workflow is to open your kernel in an editor, run `kbox iterate test.py` in a terminal, and
save an edit, and the result shows after the compilation (about 5 to 15 ms) and the kernel's own run.


## CLI Reference

[docs/ITERATE.md](docs/ITERATE.md#cli) has the full option list.
