Cooperative (grid-synchronizing) launches — protocol v6.

Set "cooperative": true and the kernel launches through
cuLaunchKernelEx with CU_LAUNCH_ATTRIBUTE_COOPERATIVE. That is
what makes cooperative_groups::this_grid().sync() a REAL grid
barrier. Without the flag the same kernel still runs, the
barrier does nothing, and you get a plausible WRONG answer with
no error — so set it explicitly whenever the source calls
this_grid().sync().

Where the key goes:
  * run_cubin / run_cubin_batch item — cooperative: true, the
    single-launch form; it becomes the default for every plan
    step that does not set its own.
  * a launch-plan step — {"kernel": 0, ..., "cooperative":
    true}. Per-step, so a plan can mix a cooperative persistent
    kernel with plain setup launches.
  * profile_cubin / profile_cubin_batch item — cooperative: true
    launches the profiled kernel cooperatively under Nsight
    Compute's kernel replay; report.cooperative echoes it.
It is bool-only (true/false). An int or string is rejected — a
truthy coerce is how a typo becomes a silent non-cooperative
launch.
Each param row becomes one kernelParams argument, so a {"bytes"}
parameter image is refused under it (cooperative_param_bytes).

THE ECHO, and why you must check it. Every run_cubin_result@1
that really launched cooperatively carries top-level
"cooperative": true. A plain run carries NO such key — absent,
not false. The key is written from a counter kept where the
worker flag word is built, so an older server that ignores the
request cannot emit it. If you asked for cooperative and the
result has no echo, REFUSE the result: that server ran your
kernel with every grid barrier a no-op and returned numbers that
look fine. server_status.capabilities.run_cubin_cooperative is a
hint that saves a doomed round trip; the echo is the proof.

SIZING THE GRID. A cooperative grid must fit on the device all
at once: every block co-resident, or no barrier could ever
complete. Plan expressions therefore carry num_sms, the SM count
of the GPU the plan runs on. Use a persistent grid of
blocks_per_sm * num_sms; "grid": "num_sms" (1 block per SM)
is always safe. More blocks per SM need enough registers and
shared memory for that occupancy. Too large fails with
CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE, which reaches you
verbatim in the error text.

CLUSTERS. A grid of thread-block clusters whose clusters wait on
each other (a persistent cluster kernel) hangs when the grid has
more clusters than the GPU holds at once (9 clusters of 16 did on
a B200). Launch it cooperatively: before the first launch of each
function and shape the worker asks cuOccupancyMaxActiveClusters
with the launch's cluster, block and shared memory, and refuses a
grid with more clusters, error_code cluster_coresidency, naming
the count and the most the GPU (or the exec_side green context)
holds ("the GPU holds at most 46" for clusters of 8 at 256
threads on an RTX PRO 6000). The driver also refuses such a
cooperative grid, with CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE
and no count; a grid launched without cooperative is not checked,
and its clusters run in waves.

LIMITS. Cooperative forces the kernelParams launch ABI, because
the driver rejects the param-buffer ABI for cooperative
kernels. Consequence: Triton kernels cannot launch
cooperatively (they are pinned to the param-buffer ABI) and are
refused with that reason. CUDA C is unaffected — NVRTC compiles
<cooperative_groups.h> to a plain cubin with no relocatable
device code and no device-link step.

Benchmarks work unchanged: the timing events sit around the
cuLaunchKernelEx exactly as they sit around cuLaunchKernel.
