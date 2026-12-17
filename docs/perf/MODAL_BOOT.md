# Where the seconds go when a GPU request boots on Modal

This note explains what happens between KernelScope sending a GPU request and the result coming back
when KernelBox runs on Modal, where a cold start spends its time, and which design choices in the
GPU classes and the router came from those measurements. Paths are relative to
`studio/kernelbox/python/kernelbox/` unless they start with another top-level directory.

The measurements below were taken on Modal with a one-item `run_cubin_batch` (an add-one kernel that
runs for about 1.5 ms and evaluates in 8 ms on a warm container), sent through the KernelBox MCP
router with `rsi_core.mcp`, which is the path KernelScope uses. The client sat in another US region,
95 ms of TCP round trip from the router's endpoint. Unless a row names another GPU, it was an H100.
Stage times come from fields the result already carries (`handler_duration_s`, `modal_spawn_s`,
`modal_sched_s`, `modal_return_s`, `timings.fn_start_epoch` and `timings.container` with its `boot`
block), plus a poll of `modal container list` for the moment a new container is first listed. That
poll takes about 0.75 s, so "placement" below is an upper bound and the stage after it a lower bound.

## The path of one request

A request reaches the KernelBox MCP router (`mcp/modal.py`), which spawns a call on one of three GPU
classes defined in `modal_sandbox.py`:

| Class | Runs | Container lifetime |
| --- | --- | --- |
| `TrustedGpu` | `run_cubin` and NCU profiles from a trusted posture, which is what KernelScope's runs use | warm, kept for the pool's idle window (`KBOX_TRUSTED_GPU_IDLE_S`, 5 s by default) |
| `OneOffGpuEvaluator` | untrusted `run_cubin` calls and NCU profiles | single use, one input per container |
| `HarnessGpuEvaluator` | `run_harness`, the one class that runs posted Python | single use, with a fresh volume per call; only in packages that ship the harness |

An installation made with `uv run deploy.py` sends the IDE's and its agents' runs to `TrustedGpu`
(the `TRUSTED_AGENTS` list in `studio/cloud/bootstrap.py`), so the trusted class is the one a person
meets most. Its router runs with `KBOX_MCP_MIN_CONTAINERS=0`, so it scales to zero about a minute
after the last request, and the first request after a pause pays the router's start as well as the
GPU container's.

## Cold start of the trusted class

Medians in seconds over 29 cold starts on hosts that already had the image:

| Stage | Restores a snapshot (16) | Takes a snapshot (13) |
| --- | --- | --- |
| Client to the router and back | 0.26 | 0.90 |
| The router's Modal spawn call | 0.29 | 0.34 |
| Placement, until the container is listed (upper bound) | 1.84 | 1.69 |
| Container start until the restore hands over or Python runs (lower bound) | 0.59 | 0.83 |
| Python start and module import | in the snapshot | 1.72 |
| Snapshot phase: torch, kernelbox and NVRTC imports | in the snapshot | 2.54 |
| Taking the snapshot | none | 0.23 |
| CUDA driver choice and libcuda load | 0.07 | 0.06 |
| CUDA context and worker pool start | 0.42 | 0.43 |
| First call: the function body | 0.64 | 0.63 |
| Result back to the router | 0.07 | 0.12 |
| **Client wall** | **4.38** (3.36 to 9.39) | **9.85** (5.80 to 12.60) |

Three more starts landed on a host without the image and took 23 to 38 s at the client. The
container start or restore took 7 to 18 s there, the driver load 2 to 4 s and the CUDA context up to
9 s, because Modal fetches an image file when a container first reads it. A restored container pays
this too. Placement itself is Modal's capacity for the GPU type and ranged from about 1 s to never
being placed within 300 s on a scarce type. Nothing in this repository shortens it, so a
`submit_cubin_batch` job waits for placement for `KBOX_MCP_ASYNC_PLACEMENT_S` (300 s by default,
`mcp/settings.py`), and a job may ask for up to 1800 s with its own `placement_wait_s`.

### Memory snapshots

A start that takes a snapshot spends about 4.7 s more inside the container than one that restores
(5.95 s against 1.22 s from the process start or the restore to the end of the first call). That is
why `TrustedGpu` and `OneOffGpuEvaluator` start from CPU memory snapshots when
`KBOX_GPU_MEMORY_SNAPSHOT=1`, which a new installation turns on (`deploy.py --worker-snapshots`,
default on for new installations, and `--gpu-snapshots` in `studio/cloud/bootstrap.py`). A bare
deploy leaves it off (`_gpu_snapshot.deploy_setting`). [docs/modal.md](../modal.md#keep-costs-predictable)
gives the user-facing result, about 3 s faster cold starts on an L4.

`_gpu_snapshot.py` keeps the snapshot free of anything GPU-side or caller-side. Modal gives the
snapshot phase no GPU, the CUDA driver is chosen after the restore by the container's entrypoint, and
every input arrives after the restore, so each restored container creates its CUDA context fresh on
the host it landed on and no posted cubin can be in the snapshot. The snapshot phase imports the
modules both classes load on their first call (`_SNAPSHOT_WARM` in `modal_sandbox.py`). Restores of
one snapshot share whatever the process held at random, and four restores drew the same
`ssl.RAND_bytes`, so `_gpu_snapshot.redraw_randomness` reseeds OpenSSL and Python's `random` from the
kernel after every restore and draws the byte fingerprint's key again.

`OneOffGpuEvaluator` uses the snapshot too, because every untrusted run and NCU profile starts a
container. Without one, each paid 4 to 6 s between the container's listing and its result, and with
it the time from restore to the end of the first call was 1.44 s against 4.6 s. Each restore is
still a new container that takes one input, so isolation is unchanged. `HarnessGpuEvaluator` takes
no snapshot, because its posted code runs in a fresh child process that a snapshot of the parent
would not hold.

The restore itself varied from under 0.5 s to 4.6 s on hosts with the image, and the first three or
four starts per GPU type after a deploy take a snapshot before restores take over, because a deploy
makes the snapshots again.

## What a start reads, and why image size matters less than it seems

Inside a CPU container of the GPU image, the first read of a 762 MiB file took 1.1 to 2.6 s and a
second read 0.1 to 0.2 s. So a start on a host without the image costs in proportion to the bytes it
reads, not to the image's size. A booted trusted container of the full package's image mapped
3,589 MiB in 70 files out of an image of 13,380 MiB. Most of what it mapped was torch and the CUDA
math libraries torch links (cuBLASLt 484 MiB, `libtorch_cuda` 450 MiB, `libtorch_cpu` 426 MiB,
cuFFT 277 MiB, NCCL 225 MiB and others).

Two image diets follow from that, and they do different jobs:

- **The full package's diet** (`_gpu_full_diet.py`, `KBOX_PACKAGE=full` only) removes about 3.35 GB
  that no feature reads: the static archives nvcc does not link by default and Nsight Compute's
  desktop GUI. A start reads none of those files, so it saves storage and image transfer, not boot
  time.
- **Torch with stub CUDA math libraries** (`_torch_stubs.py`, `KBOX_GPU_TORCH_STUBS`) replaces
  cuBLAS, cuFFT, cuSPARSE, cuSOLVER, cuRAND, cuDNN, NCCL and NVSHMEM with stubs that export exactly
  the symbols torch imports and abort readably if called. The JSON-only classes use torch for
  buffers, fills and compares and never call those libraries. With stubs a trusted start mapped
  1,848 MiB instead of 3,589 MiB, and the import stage in a fresh CPU container took a median of
  2.64 s instead of 3.48 s (60 containers a side). Only a start that neither restores a snapshot nor
  finds the files cached pays that stage, so the gain shows mostly on snapshot-taking starts. The
  fast package (`release_package.PACKAGES["fast"]`) uses stubs, and the full package keeps full
  torch because `HarnessGpuEvaluator` runs posted torch code. Under stubs, `torch.matmul`,
  `torch.fft.fft`, `torch.linalg.solve` and `conv2d` on the GPU fail loudly, while fills,
  elementwise arithmetic, sort, casts and `isclose` stay correct, and no operation was seen to give
  a wrong answer.

## The router's spawn call

A spawn with a fresh class handle sends four control-plane calls one after another: `ClassGet`,
`FunctionGet`, `FunctionBindParams` (which binds the GPU type and options) and `FunctionMap` (the
call itself). From a router in us-east they took about 0.03, 0.03, 0.13 and 0.05 s. So `_gpu_client.py`
memoizes the hydrated handle per posture and GPU type (`_cls_memo_get_or_build`), and every run and
profile route takes its handle there. Back-to-back untrusted calls went from a median
`modal_spawn_s` of 0.257 s to 0.070 s. The memo's lifetime, `KBOX_GPU_CLS_MEMO_TTL_S` (45 s by
default, 0 or less turns it off), stays inside the roughly 60 s a deploy takes to drain, because a
stale handle can pin the previous deploy. A call more than 45 s after the last one pays the lookup
again, about 0.19 s. A timer that refreshed handles before they aged out removed that too, but it
was left out because it needed a thread per handle with no bound on their number. The harness route
binds a volume of its own per call and always builds a fresh handle.

The router's region matters for the same reason. A router that Modal started far from its control
plane (ap-northeast in one test) took about 0.21 s per control-plane call where a us-east router
takes 0.03 to 0.05 s, so its spawns took 0.24 s with a hydrated handle and 1.0 s with a fresh one,
and its round trip to a US client was 0.50 s instead of 0.17 s. `KBOX_MCP_REGION`
(`modal_shared.MCP_REGION`) pins the router's region. Unset, Modal chooses, and a slow
`server_status` round trip is a cheap way to spot a badly placed router.

## The first call on a new container, and warm calls

The first call on a new trusted container took 0.64 s where a warm call takes about 0.06 s. Two
things filled it, and the container's entry (`_warm_gpu_enter` in `modal_sandbox.py`) now overlaps
both with CUDA's own start:

- **The wait for the pool's first worker** (`ensure_worker_s`, median 0.17 s, up to 0.72 s). Workers
  are single-use processes, each with its own CUDA context and arenas, and the pool keeps
  `KBOX_TRUSTED_WORKER_RESERVE` of them ready (1 by default, at most 4). In a one-GPU container the
  pool starts before `torch.cuda.init()`, so the reserve worker's start runs beside this process's
  CUDA start.
- **NVML's start in the clock sample** taken after the batch. `_run_gpu.warm_clock_sample` starts
  NVML on a thread during entry, which brought the first call's sample from a median of 0.217 s to
  0.143 s.

Warm calls took 0.51 to 0.64 s at the client on H100, of which the function body was 0.09 to
0.18 s and the router round trip 0.16 to 0.20 s. Back-to-back calls about 0.5 s apart often waited
for a worker, because starting the next one takes about 0.47 s. A second spare worker did not help:
calls arriving every 0.5 s keep the pool one start behind however many it holds (11 of 39 calls still
waited more than 0.05 s, against 9 of 40 with one spare), the second worker cost 902 MiB of GPU
memory, and two workers starting together made the first call on a new container wait longer. So the
reserve stays at one, and workers stay single-use.

Within one batch the pool can start several workers at once. `_worker_pool.KernelWorkerPool.expect`
starts as many as the batch will check out, so a batch of several sessions does not wait a worker
start per session (about 0.25 s each on an RTX PRO 6000). `one_off_run.py` also enters `expect` for a
batch of one timed session, so the refill starts when the batch ends rather than during the timed
part, where `hold_refills` would otherwise make the benchmark wait for it. On a B300 that wait had
been 0.42 to 0.58 s in every warm Run with a benchmark.

## The byte checks of a benchmark

A checked benchmark fingerprints its outputs to show that the check launch and the timed launches
saw the same bytes. These fingerprints and the probe-row gather now run KernelBox's own kernels from
`bytes_check.cu`, launched through `_bytes_check.py`, rather than torch operations. Each torch
operation loads one of torch's modules on its first use in a process, 0.1 to 2.3 s apiece on a B200
(`_torch_warm.py`), and on a B300 the driver also compiled the PTX of each operation torch shipped
no machine code for (909 ms for the first int64 `>>`). So a fresh container spent 6.9 s in a
benchmark's `bench_seed_fp` and 2.6 s in its `bench_first_fp` on work that takes 10 to 14 ms once
loaded. The fatbin carries machine code and no PTX, so loading it compiles nothing, and each kernel
gives exactly what the torch operations gave, so fingerprints taken either way compare equal. The
fingerprint uses a per-process random key, odd coefficients so that any single changed byte changes
the sum, and pseudo-random coefficients so that no structured change cancels. No fingerprint is
compared across processes.

## Billed seconds

Modal kept trusted containers up about 37 s past a 2 s or 5 s idle window and billed the whole time,
so `_gpu_idle_stop.py` makes each container count its own inputs and ask Modal to stop sending it
work once none has run for the window. That request is graceful, so a container still finishes
about 13 s after its last call. Measured, a trusted container stayed listed a median of 15.4 s after
its last reply. Adding that to the stages above, one cold call on a host with the image bills about
17 s of GPU when it restores a snapshot and about 22 s when it takes one, and up to about 45 s on a
host without the image. These are sums of measured stages, not figures read off Modal's bill.

To estimate a run's spend, count GPU seconds per GPU: one boot, each capture's own seconds (the last
recording's `execution` and `*_ms` fields), the gaps between calls and one idle tail. Price every GPU
operation whose gap from the previous one exceeds the idle window as a cold start, and count host-side
build time while a GPU container sits idle, because a build that outlasts the window makes the next
run cold too. Put every capture for one GPU on one warm trusted container, back to back, and check
that `server_status().your_posture` is trusted, because an untrusted posture pays a cold start per
dispatch. Modal's billing report posts about an hour late, so a stop rule should count machine
seconds from the run's own records rather than from the posted bill.

## Where the boot stages are recorded

- `TrustedGpu` and `OneOffGpuEvaluator` stamp a `boot` block on a call's first result
  (`_gpu_snapshot.py`): whether the start `restored` or `taken` a snapshot, `load_s`, `driver_s`,
  and for the trusted class the mapped `libcuda`. The single-use class leaves out the host's driver
  version, which its less trusted callers should not see.
- The router's `server_status` carries `boot` with `container_start`, `image_ready`,
  `imports_done`, `app_ready` and the finer `startup` timings, which `mcp/modal.py` also prints as
  `[mcp] startup timings`.
- The hosted studio container prints `[studio] up: {json}` (`studio/cloud/_app_control.py`).
- No result says whether its host already had the image. Only the stage times show it.
