"""CUDA Virtual Memory Management helpers (via cuda-python).

Used by ``dev.py`` to allocate/map the parent-side VMM arenas whose fds
are shipped to the C worker daemon (the worker-side import/map lives in
``src/vmm.c``), and by ``_output_buffers.py`` for device-to-device copies.
A copy is asynchronous: ``wait_null_stream`` is the fence the worker needs.
"""

from cuda.bindings import driver as cu


def _check(err, msg="CUDA error"):
    if isinstance(err, tuple):
        err = err[0]
    code = int(err)
    if code != 0:
        raise RuntimeError(f"{msg}: CUDA error {code}")


def _torch_current_device():
    """torch's current device ordinal, or 0 when torch is absent or has not
    initialised CUDA.  Runtime and driver ordinals agree (both honour
    CUDA_VISIBLE_DEVICES)."""
    try:
        import torch
        if torch.cuda.is_initialized():
            return int(torch.cuda.current_device())
    except Exception:
        pass
    return 0


def ensure_context(device_ordinal=None):
    """Make the device's primary context current on this thread and return its ``CUdevice``.

    The driver binds contexts per thread, and torch binds one only on a runtime call that needs
    it, so ``torch.empty(1, device="cuda")`` served from the caching allocator bound nothing:
    fresh ``to_thread`` workers died with ``cuCtxGetDevice: CUDA error 201`` on kernels taking
    no inputs. The retained primary context is never released: it is torch's for the process,
    and a release would destroy it in a torch-free parent."""
    err, device = cu.cuCtxGetDevice()
    if int(err) == 0:
        return device
    _check(cu.cuInit(0), "cuInit")
    if device_ordinal is None:
        device_ordinal = _torch_current_device()
    err, device = cu.cuDeviceGet(int(device_ordinal))
    _check(err, "cuDeviceGet")
    err, ctx = cu.cuDevicePrimaryCtxRetain(device)
    _check(err, "cuDevicePrimaryCtxRetain")
    _check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    err, device = cu.cuCtxGetDevice()
    _check(err, "cuCtxGetDevice")
    return device


def _alloc_prop(device):
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = int(device)
    prop.requestedHandleTypes = (
        cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    )
    return prop


def get_granularity(device):
    prop = _alloc_prop(device)
    err, gran = cu.cuMemGetAllocationGranularity(
        prop,
        cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    )
    _check(err, "cuMemGetAllocationGranularity")
    return gran


def round_up(size, gran):
    return ((size + gran - 1) // gran) * gran


def _map_handle(device, handle, size, granularity, va_hint=0, read_only=False):
    # Roll back partial VA and mapping so _map_handle is atomic;
    # hot-reload importers would leak VA.
    import sys as _sys
    err, ptr = cu.cuMemAddressReserve(size, granularity, va_hint, 0)
    _check(err, "cuMemAddressReserve")

    err, = cu.cuMemMap(ptr, size, 0, handle, 0)
    if int(err) != 0:
        free_err, = cu.cuMemAddressFree(ptr, size)
        if int(free_err) != 0:
            print(
                f"[vmm] cuMemAddressFree returned err="
                f"{int(free_err)} during cuMemMap rollback — "
                "VA may have leaked.",
                file=_sys.stderr, flush=True)
        _check(err, "cuMemMap")

    access = cu.CUmemAccessDesc()
    access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = int(device)
    access.flags = (
        cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ if read_only
        else cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    )
    err, = cu.cuMemSetAccess(ptr, size, [access], 1)
    if int(err) != 0:
        unmap_err, = cu.cuMemUnmap(ptr, size)
        if int(unmap_err) != 0:
            print(
                f"[vmm] cuMemUnmap returned err={int(unmap_err)} "
                "during cuMemSetAccess rollback — mapping may "
                "have leaked.",
                file=_sys.stderr, flush=True)
        free_err, = cu.cuMemAddressFree(ptr, size)
        if int(free_err) != 0:
            print(
                f"[vmm] cuMemAddressFree returned err="
                f"{int(free_err)} during cuMemSetAccess rollback "
                "— VA may have leaked.",
                file=_sys.stderr, flush=True)
        _check(err, "cuMemSetAccess")
    return int(ptr)


def memcpy_dtod(dst, src, nbytes):
    """Queue a device-to-device copy on this thread's context's NULL stream. It returns before
    the bytes land, and only that stream is ordered after it, never the C worker's kernels in
    their own context: call ``wait_null_stream()`` before anything else reads ``dst``."""
    ensure_context()  # needs a context current on this thread
    _check(cu.cuMemcpyDtoD(dst, src, nbytes), "cuMemcpyDtoD")


def wait_null_stream():
    """Block until the NULL stream of this thread's context has drained every queued
    ``memcpy_dtod`` and ``cuMemsetD8``; the parent calls it before the worker reads those bytes.
    Measured on a B300: an 8 GiB copy (~2.7 ms) outlasted a time slice and 24 of 24 worker
    launches read the previous bytes. Handle 0 names the stream ``cuMemcpyDtoD`` queues on;
    ``cuCtxSynchronize`` would also wait for other threads' streams in the MCP server."""
    ensure_context()  # the stream belongs to this thread's current context
    _check(cu.cuStreamSynchronize(0), "cuStreamSynchronize")
