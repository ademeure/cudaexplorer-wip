"""SM -> die-side map for two-die Blackwell GPUs (B200, B300), measured on this machine's unsplit
GPU; ``python -m kernelbox.smside`` prints the map.

:func:`measure_direct` is the way on a driver with the CUDA 13.4 API: it puts one 32 MiB probe
buffer in each die's memory with ``cuMemCreate`` on a locality domain
(``CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN``), reads the placement back from the driver
(``CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL``) and runs the probe kernels in this process, so it
needs no admin-only setting. The ``{"fill": "sm_side"}`` output seed of ``run_cubin@1`` runs it
(``_sm_side_run``), and :func:`sm_side_map` runs it on GPU 0; a driver without the 13.4 API refuses
with ``no_locality_api``. Where the locality registers read true values (``locality_sreg``: the
driver API 13050, CUDA 13.5, or later, two domains, sm_100 or later; :mod:`kernelbox.locality_facts`
decides it as server_status does), :func:`measure` reads the map from ``%locality_domain_id``
instead, together with ``%locality_domain_supplemental_sm``, and falls back to the race when the
read fails its checks. The probe kernels and the classification are CPU-only and live in
:mod:`kerneltools.smside_probe`; its public names are re-exported here."""
from __future__ import annotations

import base64
import ctypes
import json
import struct
import sys
import threading

# The probe payload and its classification are CPU-only and live in smside_probe, which
# KernelScope shares; this module measures the map on the local GPU.
from kerneltools.smside_probe import (  # noqa: F401  (re-exported)
    MAX_SMS, NO_LOCALITY_API, NO_LOCALITY_SREG, ONE_SIDE, SmSideRefused, classify_latencies,
)
from kerneltools import smside_probe as _probe

from . import locality as _locality
from .locality import LOCALITY_API  # noqa: F401  (re-exported)
from .locality import alloc_on_domain as _alloc_on_domain, pointer_domain as _pointer_domain


_lock = threading.Lock()
_modules: dict = {}


def _functions(cu, vmm):
    """The probe's two kernels in the current context, compiled once per context."""
    err, ctx = cu.cuCtxGetCurrent()
    vmm._check(err, "cuCtxGetCurrent")
    with _lock:
        funcs = _modules.get(int(ctx))
        if funcs is None:
            from .nvrtc import _compile_to_cubin
            # integer-only (loads, clocks, atomics): no math switch changes its cubin
            code, _is_cubin = _compile_to_cubin(_probe.KERNEL_SRC, "smside_probe", math_flags=[])
            err, mod = cu.cuModuleLoadData(code)
            vmm._check(err, "cuModuleLoadData(sm_side probe)")
            funcs = {}
            for name in ("chain_init", "smside_probe"):
                err, fn = cu.cuModuleGetFunction(mod, name.encode())
                vmm._check(err, f"cuModuleGetFunction({name})")
                funcs[name] = fn
            _modules[int(ctx)] = funcs
    return funcs


def _launch(cu, vmm, fn, grid: int, block: int, args: list) -> None:
    vals = tuple(int(v) for _kind, v in args)
    types = tuple(ctypes.c_uint64 if kind == "u64" else ctypes.c_uint32 for kind, _v in args)
    err, = cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, 0, (vals, types), 0)
    vmm._check(err, "cuLaunchKernel(sm_side probe)")


def _register_functions(cu, vmm, cc):
    """The register probe in the current context, JIT-compiled once per context by the driver."""
    err, ctx = cu.cuCtxGetCurrent()
    vmm._check(err, "cuCtxGetCurrent")
    key = (int(ctx), "registers")
    with _lock:
        fn = _modules.get(key)
        if fn is None:
            err, mod = cu.cuModuleLoadData(_probe.register_ptx(*cc))
            vmm._check(err, "cuModuleLoadData(the locality register probe's PTX 9.5)")
            err, fn = cu.cuModuleGetFunction(mod, _probe.REG_KERNEL.encode())
            vmm._check(err, f"cuModuleGetFunction({_probe.REG_KERNEL})")
            _modules[key] = fn
    return fn


def register_facts(device: int, domains: int, api) -> dict:
    """``{"locality_sreg", "why", "cc", "guaranteed", "kernel_driver"}`` for ``device``: the verdict
    server_status's locality block gives (:func:`kernelbox.locality_facts.sreg_verdict`, keyed on
    the driver API ``api``, whose user-mode driver fills the registers' table), read here through
    ctypes on libcuda. The kernel-mode driver is named too, because a cached map is bound to it."""
    from . import locality_facts as lf
    kernel, _kernel_why = lf._kernel_driver()
    lib = ctypes.CDLL("libcuda.so.1")
    major, _ = lf._attr(lib, lf._ATTR_CC_MAJOR, int(device))
    minor, _ = lf._attr(lib, lf._ATTR_CC_MINOR, int(device))
    guaranteed, _ = lf._attr(lib, lf._ATTR_SMS_PER_DOMAIN, int(device))
    cc = (major, minor) if major is not None and minor is not None else None
    sreg, why = lf.sreg_verdict(api, domains, cc)
    return {"locality_sreg": sreg, "why": why, "cc": cc, "guaranteed": guaranteed,
            "kernel_driver": kernel}


def _measure_registers(cu, vmm, cc, num_sms: int, guaranteed):
    """One launch of the register probe -> ``classify_registers``' answer, or an exception."""
    fn = _register_functions(cu, vmm, cc)
    words = MAX_SMS
    frees = []
    try:
        err, buf = cu.cuMemAlloc(2 * words * 4)
        vmm._check(err, "cuMemAlloc(locality register masks)")
        frees.append(lambda: cu.cuMemFree(buf))
        vmm._check(cu.cuMemsetD32(buf, 0, 2 * words)[0], "cuMemsetD32(locality register masks)")
        _launch(cu, vmm, fn, _probe.BLOCKS_PER_SM * num_sms, _probe.PROBE_BLOCK,
                [("u64", int(buf)), ("u64", int(buf) + words * 4), ("u32", words),
                 ("u32", _probe.REG_SPIN_CYCLES)])
        vmm._check(cu.cuCtxSynchronize()[0], "the locality register probe")
        host = bytearray(2 * words * 4)
        vmm._check(cu.cuMemcpyDtoH(host, buf, 2 * words * 4)[0],
                   "cuMemcpyDtoH(locality register masks)")
    finally:
        for free in reversed(frees):
            try:
                free()
            except Exception:                               # noqa: BLE001
                pass
    vals = struct.unpack(f"<{2 * words}I", bytes(host))
    return _probe.classify_registers(vals[:words], vals[words:], num_sms, guaranteed)


def measure_direct(*, sm_arch=None, min_margin: float = 0.15):
    """:func:`measure` without the supplemental map -> ``(side_bytes, block)``."""
    side_bytes, _supplemental, block = measure(sm_arch=sm_arch, min_margin=min_margin)
    return side_bytes, block


def measure(*, sm_arch=None, min_margin: float = 0.15, method=None):
    """Measure the map on this process's current GPU -> ``(side_bytes, supplemental_bytes,
    block)``, one byte per SM each, or :class:`SmSideRefused`. ``block`` is the ``sm_side@1``
    provenance a result carries; its ``method`` says which way made the map ("register" or
    "race") and ``method_why`` why. ``supplemental_bytes`` is None from the race. ``method``
    None reads the registers where ``locality_sreg`` is true and races elsewhere or when the
    register map fails its checks; "register" refuses (``no_locality_sreg``) instead of racing;
    "race" never reads the registers. ``sm_arch`` (the run's) lets a one-die GPU say so before
    any allocation, whatever its driver."""
    if method not in (None, *_probe.METHODS):
        raise ValueError(f"the sm_side method is one of {list(_probe.METHODS)}, not {method!r}")
    from rsi_core.arches import locality_capable
    if locality_capable(sm_arch) is False:
        raise SmSideRefused(
            f"this GPU ({sm_arch}) is one die with one memory side, so there is no SM-to-side map "
            "to measure; the sm_side fill needs a two-die GPU (B200 or B300)", ONE_SIDE)
    # its probes run in this process's own context, the serve's for a profile's map
    # (ncu_run._maps_measured_here), before any worker starts: none beside a killed worker
    from ._undead_workers import wait_out_undead_workers
    wait_out_undead_workers()
    from cuda.bindings import driver as cu
    from . import vmm
    device = vmm.ensure_context()
    try:
        api, enums, count = _locality.domains(cu, vmm, device)
    except _locality.LocalityUnavailable as exc:
        raise SmSideRefused(f"{exc}; the sm_side fill measures nothing here", exc.code) from exc
    if count != 2:
        raise SmSideRefused(f"this GPU has {count} locality domains; the map has two sides")
    err, num_sms = cu.cuDeviceGetAttribute(
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device)
    vmm._check(err, "cuDeviceGetAttribute(SM count)")
    num_sms = int(num_sms)
    if not 1 <= num_sms <= MAX_SMS:
        raise SmSideRefused(f"{num_sms} SMs do not fit the 1-byte map format")
    facts = register_facts(device, count, int(api))
    # the drivers the map was made under (the block's driver_api and this), which a cache binds to
    made = {"kernel_driver": facts.get("kernel_driver")}
    if method == "race":
        method_why = "the seed asked for the race"
    else:
        if facts["locality_sreg"] is not True:
            why = f"the locality registers do not read true values here: {facts['why']}"
        else:
            try:
                side_bytes, supplemental, diag = _measure_registers(
                    cu, vmm, facts["cc"], num_sms, facts["guaranteed"])
            except Exception as exc:                        # noqa: BLE001  (said in the block)
                why = f"the register map was not trusted ({type(exc).__name__}: {exc})"
            else:
                block = {"kind": "sm_side@1", "backend": "cuda-locality", "driver_api": int(api),
                         "locality_domains": 2, "method": "register",
                         "method_why": facts["why"], **made, **diag}
                return side_bytes, supplemental, block
        if method == "register":
            raise SmSideRefused(
                f"the map was asked for from the locality registers, which have no latency "
                f"fallback: {why}", NO_LOCALITY_SREG)
        method_why = f"{why}, so the latency race made the map"
    side_bytes, diag = _measure_race(cu, vmm, device, enums, num_sms, min_margin)
    block = {"kind": "sm_side@1", "backend": "cuda-locality", "driver_api": int(api),
             "locality_domains": 2, "method": "race", "method_why": method_why, **made,
             **{k: v for k, v in diag.items() if not k.startswith("lat_")}}
    return side_bytes, None, block


def _measure_race(cu, vmm, device, enums, num_sms: int, min_margin: float):
    """The latency race between a buffer on each domain -> ``classify_latencies``' answer."""
    funcs = _functions(cu, vmm)
    lat_n = 2 * num_sms
    frees = []
    try:
        bufs = []
        for domain in (0, 1):
            ptr, free = _alloc_on_domain(cu, vmm, device, domain, _probe.CHAIN_BYTES, enums)
            frees.append(free)
            # The driver's own record of where the memory went, not the request's.
            err, got = _pointer_domain(ptr, enums[2])
            if err or got != domain:
                raise SmSideRefused(
                    f"the probe buffer asked for locality domain {domain} reports "
                    f"{'CUDA error ' + str(err) if err else got}: the race would "
                    "not be near against far")
            bufs.append(ptr)
        err, lat = cu.cuMemAlloc(lat_n * 4)
        vmm._check(err, "cuMemAlloc(sm_side latencies)")
        frees.append(lambda: cu.cuMemFree(lat))
        # atomicMin starts from all ones, which an SM that hosts no block keeps
        vmm._check(cu.cuMemsetD32(lat, 0xFFFFFFFF, lat_n)[0], "cuMemsetD32(sm_side latencies)")
        for ptr in bufs:
            _launch(cu, vmm, funcs["chain_init"], _probe.INIT_GRID, _probe.INIT_BLOCK,
                    [("u64", ptr), ("u32", _probe.CHAIN_LOG2), ("u32", _probe.LCG_A),
                     ("u32", _probe.LCG_C)])
        _launch(cu, vmm, funcs["smside_probe"], _probe.BLOCKS_PER_SM * num_sms,
                _probe.PROBE_BLOCK,
                [("u64", bufs[0]), ("u64", bufs[1]), ("u64", int(lat)), ("u32", num_sms),
                 ("u32", _probe.CHASE_HOPS)])
        vmm._check(cu.cuCtxSynchronize()[0], "the sm_side probe kernels")
        host = bytearray(lat_n * 4)
        vmm._check(cu.cuMemcpyDtoH(host, lat, lat_n * 4)[0], "cuMemcpyDtoH(sm_side latencies)")
    finally:
        for free in reversed(frees):
            try:
                free()
            except Exception:                               # noqa: BLE001
                pass
    vals = struct.unpack(f"<{lat_n}I", bytes(host))
    return classify_latencies(vals[:num_sms], vals[num_sms:], num_sms, min_margin)


def sm_side_map(min_margin: float = 0.15):
    """Measure the map on this machine's GPU 0 -> ``(side_bytes, diag)``, ``side_bytes[smid] =
    (side << 7) | rank`` (:func:`measure_direct`), or :class:`SmSideRefused`."""
    return measure_direct(min_margin=min_margin)


def main(argv):
    out_path = None
    as_json = "--json" in argv
    if "--out" in argv:
        i = argv.index("--out")
        if i + 1 >= len(argv):
            print("--out needs a file path")
            return 2
        out_path = argv[i + 1]
    side_bytes, diag = sm_side_map()
    if out_path:
        with open(out_path, "wb") as fh:
            fh.write(side_bytes)
    if as_json:
        print(json.dumps({
            "map_b64": base64.b64encode(side_bytes).decode(),
            **{k: v for k, v in diag.items() if not k.startswith("lat_")},
        }, indent=2))
        return 0
    print(f"SMs: {diag['num_sms']}  side0: {diag['side0_count']}  "
          f"side1: {diag['side1_count']}  method: {diag.get('method')}")
    if diag.get("method") == "register":
        print(f"supplemental SMs: side0 {diag['supplemental_side0']}, "
              f"side1 {diag['supplemental_side1']} past {diag['guaranteed_per_side']} "
              "guaranteed per side")
    else:
        print(f"near {diag['mean_near_cycles']} cy/hop, "
              f"far {diag['mean_far_cycles']} cy/hop, "
              f"margin {diag['margin']:.1%}")
    if diag.get("method_why"):
        print(f"why: {diag['method_why']}")
    line0 = "".join("0" if not (b & 0x80) else "1" for b in side_bytes)
    print(f"side by smid: {line0}")
    if out_path:
        print(f"wrote {len(side_bytes)}-byte map to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
