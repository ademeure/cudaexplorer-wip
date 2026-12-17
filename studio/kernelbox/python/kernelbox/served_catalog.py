"""The GPU catalog this KernelBox server serves now: ``kerneltools.gpu_catalog``'s catalog narrowed to
the configured backend (``kernelbox.backends``). The MCP ``gpu_catalog`` and ``kbox_orient`` tools
and gpu_type validation read it, so it stays with the server while the catalog itself is shared."""
from __future__ import annotations


def served_catalog(*, admin: bool) -> dict:
    """The catalog this server serves now, for the tool and for gpu_type validation alike: an
    advertised label must be one the run path accepts."""
    from kerneltools import gpu_catalog as gc
    from .backends import get_config
    cfg = get_config()
    resp = gc.catalog_response(
        admin=admin,
        server_default=cfg.modal_gpu_type if cfg.gpu == "modal" else None,
        gpu_backend=cfg.gpu,
        device=gc.backend_device_info(cfg))
    resp["gpu_backend"] = cfg.gpu
    return resp


# The probe in flight's Future as the event loop sees it, made once per probe (and loop) and
# shared by every call that waits for it: (the probe's concurrent Future, its asyncio Future).
# A call that times out then leaves nothing behind, since asyncio.shield takes its callback back,
# where an asyncio.wrap_future per call would add a callback to the probe's Future for good, one
# more per call while a hung probe lives.
_probe_awaited = None


class DriverWaitLimited(RuntimeError):
    """The GPU's driver probe had not answered when the caller's own limit (probe_device_off_loop's
    ``most``) ran out, before the probe's bound: a caller with more time left may yet get its
    answer."""


def start_device_probe() -> None:
    """Start the local GPU's driver probe when one is due, without waiting for it: it runs on a
    thread of its own, and probe_device_off_loop waits for it later, counted from its start."""
    from kerneltools import gpu_arch
    from .backends import get_config
    if get_config().gpu == "local":
        gpu_arch.start_local_device_probe()


async def probe_device_off_loop(most: "float | None" = None, *,
                                limit_said: "str | None" = None) -> None:
    """The local GPU's driver probe, awaited off the event loop when one is due: app._bind awaits
    it before a call that names a gpu_type, places a buffer or seeds one page_side (validate reads
    the device then), and so does a disassemble_kernel that names no target_arch (build.py); it is
    the prepare step of gpu_catalog and part of kbox_orient's. No page action probes the driver
    (page_gpu.py). Those callers then read the probe cached on the event loop,
    where gpu_arch.local_device_info never probes. The probe imports the driver's bindings and calls
    cuInit, which takes the driver's start-up time and waits behind another thread's CUDA start,
    the prewarm's torch. One probe runs at a time, on a thread of its own, and every caller
    awaits that one without holding a thread of the loop's, at most until
    gpu_arch.LOCAL_PROBE_WAIT_S after its start: then the call answers that the GPU's driver is not
    answering, and a call that comes later than that answers so at once, attaching nothing to the
    probe. A caller with less time than that left, ``most`` (s), waits at most that long, and
    then raises DriverWaitLimited, which says so: in ``limit_said``'s words, for a caller whose
    limit is not a time it was given, as kbox_orient's is not. A probe that has run under 0.5 s
    by then has not answered yet, rather than not answering. server_status never probes, and
    nothing probes at boot."""
    import asyncio
    import time
    from kerneltools import gpu_arch
    from .backends import get_config
    global _probe_awaited
    if get_config().gpu != "local":
        return
    probing = gpu_arch.start_local_device_probe()
    if probing is None:
        return
    done, started = probing
    left = gpu_arch.local_probe_wait_left(started)
    limited = most is not None and most < left
    if limited:
        left = max(most, 0.0)

    def not_answering() -> RuntimeError:
        said = gpu_arch.driver_not_answering(started)
        if not limited:
            return RuntimeError(said)
        ran = time.monotonic() - started
        if ran < 0.5:                   # not "is not answering: its probe has run 0 s"
            said = ("the GPU's driver has not answered yet: its probe (cuInit) started "
                    f"{ran:.1f} s ago; ask again in a few seconds")
        # to 3 digits: what is left of a call's timeout_s of 1 s is 0.99999 s by the time it gets here
        return DriverWaitLimited(f"{said} ({limit_said or f'this call waited its limit, {left:.3g} s'})")
    if left <= 0:
        raise not_answering()
    loop = asyncio.get_running_loop()
    shared = _probe_awaited
    if shared is None or shared[0] is not done or shared[1].get_loop() is not loop:
        shared = _probe_awaited = (done, asyncio.wrap_future(done, loop=loop))
    try:
        # shielded: a caller that goes away never cancels the probe the others wait for
        await asyncio.wait_for(asyncio.shield(shared[1]), left)
    except asyncio.TimeoutError:    # the probe itself never raises: its failure is its answer
        raise not_answering() from None
