"""The worker's launch limits, stdlib only: the grid symbols plan expressions may use and the
buffers and params one launch can carry. ``kernelbox.launch_plan`` validates plans against them
and re-exports them; KernelScope reads them before it sends a plan."""

# Grid symbols this worker guarantees in plan expressions on a CUDA host, advertised verbatim as
# ``capabilities.run_cubin_grid_symbols``. Without one the expression fails with an unknown-name
# error, never a wrong grid, so the flag is a hint, not a gate.
GRID_SYMBOLS = ("num_sms",)

# Buffers one launch can carry (``MAX_BUFS``, tools/kbox_protocol.h; a lockstep test pins
# ``_worker_proto._MAX_BUFS``). run_cubin@1 sends every buffer as an output, so a kernel with this many
# leaves no room for a tool's own buffer (KernelScope ktime reads it, docs/PUBLIC_API.md).
WORKER_MAX_BUFFERS = 16

# Params per step (``_ser_step``'s cap, the param-buffer path). The MCP's ``MAX_PARAMS_PER_STEP``
# advertises it as ``capabilities.max_plan_step_params``; tests pin the three equal.
WORKER_MAX_STEP_PARAMS = 256

# Params per step on the kernelParams path (``tma_desc`` or ``cooperative``): the C
# worker's ``void *args[64]``.
WORKER_MAX_KERNEL_PARAMS = 64

MAX_GPUS = 8


def resolve_gpu_count(plan, *, available=None, modal=False, implied=False):
    """Resolve a plan's device request; without an inventory, keep dynamic requests as auto."""
    count = plan.get("gpu_count")
    enabled = plan.get("multi_gpu")
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("multi_gpu must be true or false")
    if count is not None and count != "auto" and (
            isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_GPUS):
        raise ValueError(f"gpu_count must be auto or an integer from 1 to {MAX_GPUS}")
    if count is None:
        steps = plan.get("steps")
        implied = implied or any(
            isinstance(p, dict) and ("gpu_id" in p or "num_gpu" in p)
            for step in (steps if isinstance(steps, list) else []) if isinstance(step, dict)
            for p in (step.get("params") if isinstance(step.get("params"), list) else []))
        count = "auto" if enabled is True or implied else 1
    if enabled is False:
        if count != "auto" and count > 1:
            raise ValueError("gpu_count requests multiple GPUs but Multi-GPU is disabled")
        return 1
    if modal:
        if enabled is not True:
            if count != "auto" and count > 1:
                raise ValueError("Modal requires multi_gpu=true before allocating multiple GPUs")
            return 1
        if count == "auto":
            count = 2
    if available is not None:
        if isinstance(available, bool) or not isinstance(available, int) or available < 1:
            raise ValueError("No CUDA devices are available")
        if count == "auto":
            return min(available, MAX_GPUS)
        if count > available:
            raise ValueError(f"gpu_count={count}, but only {available} CUDA devices are visible")
    return count
