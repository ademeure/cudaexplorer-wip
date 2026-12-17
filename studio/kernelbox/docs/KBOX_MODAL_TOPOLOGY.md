# KernelBox on Modal: what runs where

This page maps the Modal deployment of KernelBox: which functions and classes exist, which run on
a CPU and which on a GPU, and how they connect. It is grounded in
`python/kernelbox/mcp/modal.py` (the router), `python/kernelbox/modal_sandbox.py` (the GPU and
compile classes) and `python/kernelbox/modal_shared.py` (the two apps and their shared settings).
How to deploy and pay for it is in [docs/modal.md](../../../docs/modal.md).

## Two apps

The deployment is two Modal apps. `kernelbox` holds the router and the CPU helpers, and
`kernelbox-gpu` holds the GPU classes. They deploy side by side, so the router and the compilers
are up while the GPU image is still importing.

| Component | App | Hardware | Containers | Role |
| --- | --- | --- | --- | --- |
| `mcp_server` (`@modal.asgi_app`) | `kernelbox` | CPU (0.125 CPU and 2 GiB, or 2 CPUs and 4 GiB with CompileIQ on) | `max_containers=1`, `min_containers` from settings | The MCP web endpoint: auth, the GPU admission queue, artifacts, staged blobs and the SASS tools. It is the only control plane. |
| `CpuNvrtcBatchCompiler` | `kernelbox` | CPU, NVRTC only | autoscales up to `KBOX_MODAL_CPU_MAX_CONTAINERS`, `@modal.batched(max_batch_size=8)` | Compiles kernels to cubins ahead of time on cheap CPU, warming the shared cubin cache so the GPU run is a cache hit. |
| `CpuNvrtcCompiler` | `kernelbox` | CPU | autoscales | A single NVRTC compile. It never imports user Python. |
| `cubin_cache_sweep` | `kernelbox` | CPU (0.5 CPU, 256 MiB) | one scheduled run | Evicts cubin-cache entries older than `KBOX_CUBIN_TTL_DAYS`. |
| `TrustedGpu` | `kernelbox-gpu` | GPU (`DEFAULT_GPU`, or another type per request) | warm, up to `GPU_MAX_CONTAINERS` | `run_cubin@1` and `ncu_profile@1` for the trusted posture (cubins the caller built itself). |
| `OneOffGpuEvaluator` | `kernelbox-gpu` | GPU | single-use, hardened | `run_cubin@1` and `ncu_profile@1` for the untrusted posture. JSON payloads and cubins only, never user Python. |
| `HarnessGpuEvaluator` | `kernelbox-gpu` | GPU | single-use, hardened | `run_harness@1`, the one class that runs posted Python. It is registered by every release package except `fast`. |

**Hardening.** The single-use classes run with no network (`block_network`), restricted Modal
access, and `single_use_containers`, so a container never serves a second request. `TrustedGpu`
also has no network, but it keeps Modal's API so that a reply past its call's inline budget can
spill to the task store (about 1.9 MiB for the router's SYNC calls, 7,600 bytes for a spawned
call, `kernelbox.result_spill`).

**`TrustedGpu` stays warm** between one client's back-to-back requests for
`KBOX_TRUSTED_GPU_IDLE_S` (default 5 s). `gpu_warm` widens that window and puts it back. Each
profile batch on a warm container runs with its own private temp dir. Afterwards the container
checks that no process of the batch is left, that the shared temp dirs are exactly as they were
and that the clock settings read as before (`_warm_profile_guard.py`). A container that cannot
show it is clean stops and refuses every later input. A profile call carries a `warm_guard`
version, so an older build fails it at binding, another version refuses it, and the router then
profiles on a single-use container instead.

**GPU images.** `TrustedGpu` and `OneOffGpuEvaluator` run `GPU_IMAGE`, and `HarnessGpuEvaluator`
runs `_GPU_IMAGE_FULL`. They are the same image unless the deploy sets `KBOX_GPU_TORCH_STUBS=1`.
Then `GPU_IMAGE` carries torch with generated stub CUDA math libraries
(`python/kernelbox/_torch_stubs.py`, about 2 GB less to pull), and `run_harness` keeps the full
image.

## The mental model

There is exactly one CPU control plane, `mcp_server`, which holds the scheduler and all
in-process state, and it is the only thing that talks to the GPU classes. Every GPU admission
goes through its queue, which is what lets people and agents share the GPUs with people first
([KBOX_SCHEDULER_INTERNALS.md](KBOX_SCHEDULER_INTERNALS.md)). The CPU compilers are cheap
helpers that keep compile time off the GPU.

```mermaid
flowchart TB
    subgraph cpu["app kernelbox (CPU)"]
        MCP["mcp_server<br/>max_containers=1<br/>auth, class, priority queue, artifacts"]
        BATCH["CpuNvrtcBatchCompiler<br/>compile ahead"]
        ONE["CpuNvrtcCompiler"]
    end
    subgraph gpu["app kernelbox-gpu (GPU)"]
        TRUSTED["TrustedGpu<br/>warm, trusted cubins"]
        ONEOFF["OneOffGpuEvaluator<br/>single-use"]
        HARNESS["HarnessGpuEvaluator<br/>single-use, run_harness"]
    end
    CACHE[("shared cubin cache")]
    MCP -- "precompile" --> BATCH
    BATCH -. "warms" .-> CACHE
    MCP == "GPU admission through the priority queue" ==> TRUSTED
    MCP ==> ONEOFF
    MCP ==> HARNESS
    TRUSTED -. "cache hit" .-> CACHE
```

## Local KernelBox uses no Modal at all

The local `kbox iterate` loop on a Linux box with a CUDA GPU is a two-process model on one
machine. Python compiles with NVRTC and orchestrates, and a per-session C worker daemon
(`tools/kbox_worker_daemon.c`, `src/worker/`) launches the cubins on the local GPU. The cubins
arrive over a Unix socket, and the GPU buffers are shared zero-copy through CUDA VMM and
`SCM_RIGHTS` fd-passing.

```mermaid
flowchart LR
    ED["edit test_*.py (save)"] --> PY["Python (kernelbox)<br/>NVRTC compile, orchestrate"]
    PY -- "cubin over a Unix socket" --> WD["C worker daemon<br/>(per session)"]
    PY -. "GPU buffers through VMM and SCM_RIGHTS" .-> WD
    WD --> LGPU[("local GPU")]
```

A machine with no local GPU, such as a Mac, reaches GPUs as an MCP client of a deployed or
self-hosted server instead ([docs/kernelbox.md](../../../docs/kernelbox.md)).
