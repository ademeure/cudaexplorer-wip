"""GPU target architecture helpers.

Keep Modal GPU labels, runtime device names, and NVRTC cache keys aligned.
The CPU precompiler and GPU evaluator must agree on the exact SM string
or the cross-container cubin cache cannot hit.
"""
from __future__ import annotations

import concurrent.futures
import re
import sys
import threading
import time

from rsi_core.arches import device_sm_arch


_MODAL_GPU_SM_ARCHES = {
    "T4": ("sm_75",),
    "L4": ("sm_89",),
    "A10": ("sm_86",),
    "A10G": ("sm_86",),
    "L40S": ("sm_89",),
    "A100": ("sm_80",),
    "A100-40GB": ("sm_80",),
    "A100-80GB": ("sm_80",),
    "H100": ("sm_90a",),
    # The old spelling of "H100", still accepted (normalize_gpu_label reads it as "H100").
    "H100!": ("sm_90a",),
    "H200": ("sm_90a",),
    "B200": ("sm_100a",),
    "B300": ("sm_103a",),
    # Modal may place B200+ work on either device: precompile both.
    "B200+": ("sm_100a", "sm_103a"),
    "RTX-PRO-6000": ("sm_120a",),
}


# Modal's "H100" pool may hand out an H200, and "H100!" is its strict H100. KernelBox's "H100"
# always means the H100 board, so it asks Modal for "H100!", and an H200 is asked for as "H200"
# (ruling). An old "H100!" (a saved setting, a CLI argument) reads as "H100".
OLD_GPU_LABELS = {"H100!": "H100"}
_MODAL_REQUEST = {"H100": "H100!"}


def _map_labels(gpu_label, table: dict) -> str:
    """Apply ``table`` to each label of a Modal GPU string, keeping a ``:count`` suffix and the
    order of a comma fallback list. Labels match case-insensitively, as Modal reads them."""
    out = []
    for raw in str(gpu_label).split(","):
        name, sep, count = raw.strip().partition(":")
        out.append(f"{table.get(name.strip().upper(), name.strip())}{sep}{count.strip()}")
    return ",".join(out)


def normalize_gpu_label(gpu_label):
    """A GPU label as KernelBox's catalog names it: the old "H100!" is "H100"; anything else is unchanged."""
    if not gpu_label or not isinstance(gpu_label, str):
        return gpu_label
    return _map_labels(gpu_label, OLD_GPU_LABELS)


def modal_gpu_request(gpu_label):
    """The GPU string to hand Modal (``with_options(gpu=...)``, a ``gpu=`` decorator) for a
    KernelBox label: "H100" (or the old "H100!") asks for Modal's strict "H100!", so an H100 run
    never lands on an H200. Every other label passes through, and None or "" stays as it is."""
    if not gpu_label or not isinstance(gpu_label, str):
        return gpu_label
    return _map_labels(normalize_gpu_label(gpu_label), _MODAL_REQUEST)


def normalize_sm_arch(arch: str) -> str:
    text = str(arch).strip().lower()
    if text.startswith("compute_"):
        text = "sm_" + text[len("compute_"):]
    elif not text.startswith("sm_"):
        text = "sm_" + text
    if not re.fullmatch(r"sm_[0-9]{2,3}[af]?", text):
        raise ValueError(f"invalid SM architecture target: {arch!r}")
    return text


def sm_to_compute_arch(sm_arch: str) -> str:
    sm = normalize_sm_arch(sm_arch)
    return "compute_" + sm[len("sm_"):]


def sm_to_gencode_equivalent(sm_arch: str) -> str:
    sm = normalize_sm_arch(sm_arch)
    return f"-gencode arch={sm_to_compute_arch(sm)},code={sm}"


def modal_gpu_to_sm_arches(gpu_label: str) -> tuple[str, ...]:
    """A Modal GPU label -> its exact cubin targets; count suffixes (``H100:8``) ignored,
    fallback lists resolved in order and deduplicated."""
    if not gpu_label:
        raise ValueError("gpu_label must be non-empty")
    labels = re.split(r"\s*,\s*", str(gpu_label).strip())
    out: list[str] = []
    for raw in labels:
        if not raw:
            continue
        label = raw.split(":", 1)[0].strip().upper()
        arches = _MODAL_GPU_SM_ARCHES.get(label)
        if arches is None:
            raise ValueError(
                f"unknown Modal GPU label {raw!r}; known labels: "
                f"{sorted(_MODAL_GPU_SM_ARCHES)}")
        for arch in arches:
            if arch not in out:
                out.append(arch)
    if not out:
        raise ValueError(f"no SM architecture targets resolved for {gpu_label!r}")
    return tuple(out)


# The local device's probe. A success is final; a failure expires (the driver may come up later),
# re-probed at most once per TTL. One probe runs at a time, on a thread of its own, and every caller
# that needs it waits for that one (_LOCAL_PROBING: its Future and start time), so two callers never
# make two cuInits and an older answer never replaces a newer one. _LOCAL_LOCK guards the three.
_LOCAL_LOCK = threading.Lock()
_LOCAL_DEVICE: dict | None = None
_LOCAL_DEVICE_AT: float = 0.0
_LOCAL_PROBING: "tuple[concurrent.futures.Future, float] | None" = None
_PROBE_ERROR_TTL_S = 30.0
#: How long a caller waits for the probe in flight, counted from the probe's start (s). A wedged
#: cuInit then answers every caller with an error instead of holding it, and no second probe starts
#: while the first one's thread lives (KernelBox the reported case).
LOCAL_PROBE_WAIT_S = 20.0


def probe_local_device() -> dict:
    """GPU 0 of this machine, ``{"sm_arch", "device_name"}``, via the driver API only (no
    context, no torch). RuntimeError without a driver or device."""
    from cuda.bindings import driver as cu

    def _ck(err, what):
        if int(err) != 0:
            raise RuntimeError(f"{what}: {getattr(err, 'name', err)}")

    _ck(cu.cuInit(0)[0], "cuInit")
    err, count = cu.cuDeviceGetCount()
    _ck(err, "cuDeviceGetCount")
    if int(count) < 1:
        raise RuntimeError("no CUDA device present")
    err, dev = cu.cuDeviceGet(0)
    _ck(err, "cuDeviceGet")
    err, raw_name = cu.cuDeviceGetName(256, dev)
    _ck(err, "cuDeviceGetName")
    if isinstance(raw_name, bytes):
        raw_name = raw_name.decode(errors="replace")
    # cuDeviceGetName fills the whole buffer: cut at the NUL.
    name = str(raw_name).split("\x00", 1)[0].strip()
    err, major = cu.cuDeviceGetAttribute(
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
    _ck(err, "cuDeviceGetAttribute(major)")
    err, minor = cu.cuDeviceGetAttribute(
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
    _ck(err, "cuDeviceGetAttribute(minor)")
    err, num_sms = cu.cuDeviceGetAttribute(
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)
    _ck(err, "cuDeviceGetAttribute(multiprocessor_count)")
    return {
        "sm_arch": device_sm_arch(name, major, minor),
        "device_name": name,
        # The real SM count: the local catalog serves it over the product's, so grid sizing never
        # inherits another product's count.
        "num_sms": int(num_sms),
    }


def _local_probe_due() -> bool:
    """Whether the local device needs a probe: none made yet, or the last one failed longer than
    ``_PROBE_ERROR_TTL_S`` ago. The caller holds _LOCAL_LOCK."""
    return _LOCAL_DEVICE is None or (
        "error" in _LOCAL_DEVICE and time.monotonic() - _LOCAL_DEVICE_AT >= _PROBE_ERROR_TTL_S)


def start_local_device_probe() -> "tuple[concurrent.futures.Future, float] | None":
    """The local device's probe in flight, started on a thread of its own (gpu-arch-probe) when
    none runs and one is due -> (a Future that is done once its answer is cached, its start time),
    or None when no probe is due. A caller off the event loop waits for it at most
    ``local_probe_wait_left(start)``; a server's loop awaits it so, without a thread
    (kernelbox.served_catalog.probe_device_off_loop)."""
    global _LOCAL_PROBING
    with _LOCAL_LOCK:
        if _LOCAL_PROBING is None:
            if not _local_probe_due():
                return None
            _LOCAL_PROBING = (concurrent.futures.Future(), time.monotonic())
            threading.Thread(target=_probe_and_cache, args=(_LOCAL_PROBING[0],),
                             name="gpu-arch-probe", daemon=True).start()
        return _LOCAL_PROBING


def local_probe_wait_left(started: float) -> float:
    """How long a caller may still wait for the probe that started at ``started`` (s, 0 or more)."""
    return max(0.0, LOCAL_PROBE_WAIT_S - (time.monotonic() - started))


def driver_not_answering(started: float) -> str:
    """The error a caller gets once the probe in flight has run past LOCAL_PROBE_WAIT_S."""
    return (f"the GPU's driver is not answering: its probe (cuInit) has run "
            f"{time.monotonic() - started:.0f} s without an answer; ask again later")


def _probe_and_cache(done: concurrent.futures.Future) -> None:
    """``probe_local_device()``'s answer, or its failure as ``{"error"}``, into the cache; then
    ``done``."""
    global _LOCAL_DEVICE, _LOCAL_DEVICE_AT, _LOCAL_PROBING
    try:
        info = probe_local_device()
    except BaseException as exc:  # noqa: BLE001 - every failure is an answer, and done is always set
        info = {"error": f"{type(exc).__name__}: {exc}"}
    with _LOCAL_LOCK:
        _LOCAL_DEVICE, _LOCAL_DEVICE_AT, _LOCAL_PROBING = info, time.monotonic(), None
    done.set_result(None)


def _on_event_loop() -> bool:
    """Whether this thread runs an asyncio event loop (a server's, which serves every caller)."""
    asyncio = sys.modules.get("asyncio")
    if asyncio is None:
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def local_device_info() -> dict:
    """Cached ``probe_local_device()``, or ``{"error": ...}``; never raises. Successes are
    cached for the process, failures for ``_PROBE_ERROR_TTL_S``.

    It never probes on a thread that runs an asyncio event loop: there cuInit would hold every
    other caller of the server for the driver's start-up, and behind another thread's CUDA start
    (KernelBox the reported case). There it answers with the last probe however old, or an error before the
    first; a server probes off the loop first (kernelbox.served_catalog.probe_device_off_loop).
    Elsewhere a caller waits for the one probe in flight (start_local_device_probe), at most until
    LOCAL_PROBE_WAIT_S after its start; then it answers that the driver is not answering."""
    with _LOCAL_LOCK:
        cached, due = _LOCAL_DEVICE, _local_probe_due()
    if due and not _on_event_loop():
        probing = start_local_device_probe()
        if probing is not None:
            done, started = probing
            try:
                done.result(timeout=local_probe_wait_left(started))
            except concurrent.futures.TimeoutError:
                return {"error": driver_not_answering(started)}
        with _LOCAL_LOCK:
            cached = _LOCAL_DEVICE
    if cached is None:
        return {"error": "the GPU has not been probed yet (never on the event loop)"}
    return dict(cached)


def fleet_arch(arch):
    """``arch`` as a fleet member (``sm_100f`` -> ``sm_100a``, ``SM103a`` -> ``sm_103a``), or None."""
    from rsi_core.arches import ALL_ARCHS, canonical_arch
    a = canonical_arch(str(arch or ""), alias=True)
    if a and a.endswith("f") and a[:-1] + "a" in ALL_ARCHS:
        a = a[:-1] + "a"
    return a if a in ALL_ARCHS else None


def elf_arch(data: bytes):
    """The fleet arch a cubin's ELF header names (``e_flags`` SM byte), or None."""
    from rsi_core.edit_suspension import cubin_sm
    sm = cubin_sm(data)
    if sm is None:
        return None
    return fleet_arch(f"sm_{sm}a") or fleet_arch(f"sm_{sm}")
