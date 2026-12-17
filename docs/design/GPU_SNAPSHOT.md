# Memory snapshots of KernelBox's Modal GPU containers

Status: built, behind a deploy setting, `KBOX_GPU_MEMORY_SNAPSHOT`, that is off for a bare deploy and on for a new
installation through `studio/cloud/bootstrap.py`. The code is `studio/kernelbox/python/kernelbox/_gpu_snapshot.py`
(the snapshot phase and the step after a restore), the two GPU classes in
`studio/kernelbox/python/kernelbox/modal_sandbox.py`, and the image's entrypoint
`studio/kernelbox/tools/cuda_compat_entrypoint.py`, which defers the choice of CUDA driver.

KernelBox's Modal GPU containers can start from a CPU memory snapshot taken after everything slow on the CPU side is
loaded, but before any CUDA context exists or any GPU memory is allocated. So the snapshot holds no GPU memory, no
driver choice and no input, and each restored container creates its CUDA context fresh on the host it landed on.

## The boundary

A GPU container starts in three steps, and the snapshot sits between the first two.

| Step | Where it runs | What it does |
|---|---|---|
| 1. Snapshot phase, `@modal.enter(snap=True)`, `_gpu_snapshot.before_snapshot` | the snapshotting container, once per snapshot | imports the run and profile modules (`modal_sandbox._SNAPSHOT_WARM`) and loads NVRTC |
| 2. After the restore, `@modal.enter(snap=False)`, `_gpu_snapshot.after_restore` | every container | redraws randomness, chooses the CUDA driver for this host and loads that libcuda without initialising CUDA |
| 3. `modal_sandbox._warm_gpu_enter` (`TrustedGpu`) | every container | creates the CUDA context and starts the worker pool and its arenas |
| 3. `modal_sandbox._one_off_enter` (`OneOffGpuEvaluator`) | every container | initialises CUDA and nothing more, because the call's own session makes the context and the worker. A failure is recorded as `boot.cuda_init` and not raised, so the call fails per item. |

The `snap=False` step also calls `before_snapshot`, which is a no-op after a success. That covers an ordinary start,
which has only that one enter step, and the fact that Modal does not keep the order of a class's enter methods within
one phase.

Nothing in step 1 depends on the GPU, the host's driver, a session or user data, and that holds by construction:

- Modal gives the snapshot phase no GPU. A CUDA call there would fail, and torch would remember that it saw no device,
  so step 1 makes none.
- Every input arrives after the restore, so no user data can be in the snapshot. Modal runs the `snap=True` enter
  methods, takes the snapshot and runs the `snap=False` ones before the container asks for its first input. The
  classes mount the task store Volume, but step 1 reads nothing from it.
- Step 1 refuses by name, so the snapshot is never taken, when libcuda is mapped in the process, when a child process
  runs (a worker could hold a context or GPU memory this check cannot see), when `/proc` cannot be read to tell, when
  the image has no staged entrypoint, or when the CUDA driver was chosen before the snapshot.

**Why libcuda is kept out.** Modal's snapshot phase can reach the host's libcuda, and `import torch` would load it.
So in a container Modal will snapshot (Modal sets `MODAL_ENABLE_SNAP_RESTORE=1`), the entrypoint starts Python with a
directory, `/opt/kbox-cuda-driver` (`DEFERRED_DIR`), at the front of `LD_LIBRARY_PATH`, holding only empty
`libcuda.so` and `libcuda.so.1` placeholders. This rests on glibc's loader, which stops at a file too short to be a
library instead of searching the next directory, so every load of libcuda by name fails until the restore. If a
future loader searched past the placeholders, or a library loaded libcuda by full path, the libcuda check in step 1
is the backstop, and the snapshot is refused rather than taken with libcuda mapped.

**Why the driver is chosen after the restore.** The choice reads the host's driver version. Without snapshots the
entrypoint chooses before Python starts, and puts the CUDA 13.5 compatibility libraries
(`/usr/local/cuda-13.5/compat`) on the path when the host's only driver branch is 580, 590, 595 or 610. A restored
process keeps the library search path it started with, so after the restore `after_restore` calls the entrypoint's
`link_driver`, which replaces the placeholders with links to the compatibility libraries on a host that needs them.
On a host that does not, it links the host's libraries of the same names from wherever a fresh process finds the
host's libcuda (`_host_libcuda_dir`), because the restored process keeps the loader state and the `ld.so.cache` it
had before the snapshot and cannot see a driver directory that appeared later. An empty driver inventory refuses by
name. Then `after_restore` loads `libcuda.so.1` with ctypes (a load, not `cuInit`, so it makes no context) and refuses
by name unless the mapped libcuda is the chosen one. The deferred directory also goes first on the environment's
`LD_LIBRARY_PATH`, so child processes (the worker and NCU) load the same libcuda.

**Why randomness is drawn again.** Every restore is a copy of the process that took the snapshot, so whatever that
process drew at random is the same in all of them. Restores of one snapshot were seen to draw the same
`ssl.RAND_bytes` while `os.urandom`, which asks the kernel, differed. So `_gpu_snapshot.redraw_randomness` reseeds
OpenSSL's generator and Python's `random` from the kernel, and draws the key of the byte fingerprints again
(`_run_bench.draw_fingerprint_key`). What Modal's own runtime draws before this step is out of reach.

## Why not Modal's GPU snapshot

Modal's GPU snapshot option (`experimental_options={"enable_gpu_snapshot": True}`) is not used. It gives the snapshot
phase the GPU and saves the CUDA state and GPU memory of every process that has a CUDA context, and it was rejected
for three reasons.

- Modal could not snapshot a process with the CUDA compatibility libcuda loaded, even with only `cuInit` and a
  primary context made. The same steps with the host's libcuda worked. KernelBox needs the compatibility libcuda on
  driver branches 580 to 610, and a snapshot that held it would also freeze the driver choice into the snapshot.
- A failed GPU snapshot does not fall back to an ordinary start. Modal keeps starting new containers to try again,
  the waiting call hangs, and the attempts continue, billed, after the call is cancelled, until the app is stopped.
- The gain would be small. CUDA initialisation and the primary context take well under a second in a restored
  container, while Modal's own restore of a GPU snapshot took longer than that. Each run's kernels also run in the C
  worker, which makes its own context in its own process, so a snapshot of the parent process cannot hold that one.

Modal also says the option is generally incompatible with multi-GPU code, which KernelBox runs.

## Scope

- `TrustedGpu`, the warm trusted pool that the studio's runs use, takes snapshots when the setting is on.
- `OneOffGpuEvaluator`, which runs every untrusted `run_cubin` and every NCU profile, takes them too, with the same
  phase and the same refusals. Its hardening is unchanged (`restrict_modal_access`, `single_use_containers=True`,
  `block_network`, `retries=0`), so each restore is a new container that serves one input, and no posted cubin, data
  or token is in the process when the snapshot is taken.
- `HarnessGpuEvaluator`, which runs posted Python, takes no snapshot. Its posted code runs in a child that starts its
  own interpreter (`harness_eval.run_harness_batch_isolated`), so a snapshot of the parent would hold none of the
  child's start.
- With the setting off, neither class defines a `snap=True` step, and the one enter step runs all three steps in
  order.

## Turning it on

Deploy KernelBox with `KBOX_GPU_MEMORY_SNAPSHOT=1` in the deploy shell (`python -m kernelbox.deploy deploy --env ENV`).
`1` is on, and unset, empty or `0` is off. Any other value refuses (`_gpu_snapshot.deploy_setting`). The GPU image
carries the setting (`_modal_prebuilt.GPU_ENV_KNOBS`), because Modal refuses `snap=True` on a class deployed without
snapshots, and a container's re-import of the module must mark the same phases as the deploy did.

The studio installer passes it with `bootstrap.py --gpu-snapshots`. It is on by default for a new installation, and
an update keeps the last run's choice until `--no-gpu-snapshots`. The install's summary line says "GPU worker
snapshots on" or "off".

To confirm a restore, read `modal app logs kernelbox-gpu -e ENV` for `[kbox_gpu_snapshot]` lines. A container that
takes a snapshot prints `snapshot phase: no libcuda mapped and no child process` and then `taken: host driver ...`,
and a restored one prints `restored: host driver ...: libcuda ...`. Modal takes a few snapshots per GPU type before
restores begin, and a redeploy takes them again.

## What a result says

The container block (`_gpu_verification.mark_call`) rides on the first result of each call, and for `TrustedGpu` the
router copies it onto every other result of the call. A copy on every item would push an ordinary batch past the
7,600-byte inline budget (`result_spill.SPILL_BUDGET_BYTES`) onto the volume. Its `boot` record says whether the
container was `restored` from a snapshot, `taken` (it took one), or started `off` (without snapshots). It also gives
`load_s`, the snapshot phase's seconds (for a restored container, those of the container that took the snapshot),
`driver_s`, `host_driver` and the `libcuda` the process mapped. `enter_s` is step 3 alone.

`OneOffGpuEvaluator` puts the function epochs, the task-store reload's stamps and the same block on its first result
only (`modal_sandbox._single_use_call`). Its block leaves out `host_driver`, a host detail its less trusted callers do
not need, and keeps what the stage timeline needs.
