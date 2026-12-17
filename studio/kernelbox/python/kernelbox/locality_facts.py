"""What the driver says about locality domains on this machine's GPUs, read through ctypes on
libcuda and NVML without creating a CUDA context: the ``locality@1`` block that KernelBox's
server_status reports (KernelScope's status passes it on)::

    {"format": "locality@1",
     "kernel_driver": "620.70.06" | null,  "kernel_driver_why"?: str,
     "kernel_driver_branch": 620 | null,
     "driver_api": 13050 | null,           "driver_api_why"?: str,
     "gpus": [{"index", "name", "cc": "10.0", "sm_count",
               "domains": 2,              # CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT (149)
               "sms_per_domain": 70,      # ..._LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT (157), guaranteed
               "granularity": {"minimum", "recommended"} | null,
               "domain_sms": [{"domain": 0, "guaranteed": 70, "with_supplemental": 76}, ...] | null,
               "any_sms": 140 | null,     # every domain's guaranteed SMs at once (R620)
               "locality_sreg": true | false | null, "locality_sreg_why": str,
               "pageable_memory_access": 0 | 1 | null,  # CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS (88)
               "<field>_why"?: str}],      # why a field is null
     "gpus_why"?: str}

``kernel_driver`` is the kernel-mode driver (``/proc/driver/nvidia/version``, else NVML's
``nvmlSystemGetDriverVersion``), and ``driver_api`` is ``cuDriverGetVersion``, the user-mode
library's version. They differ under a ``cuda-compat`` library, which reports its own (newer) API
over an older kernel driver. ``granularity`` is ``cuMemGetAllocationGranularity`` for a buffer on
locality domain 0 (``CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN``), which a ``[places]`` buffer
rounds up to, and is read only on a GPU with two or more domains.

``locality_sreg`` says whether the PTX 9.5 registers ``%locality_domain_id`` and
``%locality_domain_supplemental_sm`` read true values on that GPU. It is true only when the
driver API (``cuDriverGetVersion``) is 13050 (CUDA 13.5) or later AND the GPU has two or more
domains AND its compute capability is 10.0 or later. The user-mode driver fills the table the
registers read, so the key is the driver API, not the kernel-mode branch: on Modal's B200 (kernel
driver 610.57.04) ``cuda-compat-13-4`` (13040) left both registers reading 0 for every CTA, while
``cuda-compat-13-5`` (13050) over the same kernel driver filled the table (cuda135 test T10, part
2). Whatever cannot be read is null with a reason, never a guess.

``domain_sms`` gives each domain's SM count from the discovery split an ``exec_side`` worker makes
(:func:`split_sm_count`, ``smCount`` 0): ``guaranteed`` with the locality domain flag, and
``with_supplemental`` with the R620 supplemental flag too (76 and 72 on a B200 server, whose guaranteed
count is 70 per domain). ``any_sms`` is the split of every domain at once
(``CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY``, ``exec_side "any"``). Both R620 counts need
driver API 13050; below it, and wherever a split fails, the count is null with a ``<key>_why``.
The split needs no CUDA context, so this read still makes none, and kernelbox.locality asks the
same function before a worker spawns.

``pageable_memory_access`` is 1 where the driver lets a kernel read and write the pageable host
memory of the process that runs it (the driver's HMM, which ``nvidia-smi -q`` shows as
``Addressing Mode : HMM``), and 0 where a kernel reaches device memory alone. It is read here
without the worker's own switch, which turns HMM off for the worker's process where the driver
lets it (``src/worker/worker_uvm.c``): the worker refuses to run a kernel unless its driver then
says 0, and the server refuses a person's GPU work on a GPU that reads 1 unless its worker carries
that switch (:func:`host_memory_reach`, ``mcp/sched.py``).

Stdlib and ctypes only, with no package import, so ``python -I locality_facts.py --json`` runs it
as a child process: server_status reads it that way (:func:`read_bounded`), one read at a time, so
a wedged driver never holds up a status reply and the server never loads the driver itself. A read
that found the GPUs stands until ``/proc/driver/nvidia/version`` changes (a kernel driver swap) or
nvidia_uvm's ``uvm_disable_hmm`` does (the module loaded again with another setting);
a swap of the user-mode library alone (a cuda-compat package) is seen when the server process
restarts, which a compat package swap does on Modal by restarting the container. A failed
read stands for FAILED_KEEP_S, and the next status call after that reads again.
"""
from __future__ import annotations

import ctypes
import json
import re
import subprocess
import sys
import threading
import time

FORMAT = "locality@1"
# gpus_why on a machine whose driver library does not load: no kernel runs there at all
NO_DRIVER = "no CUDA driver library on this machine"
# The first driver API (cuDriverGetVersion, CUDA 13.5) whose user-mode driver fills the locality
# registers' table; below it the registers read 0 for every CTA, whatever the kernel-mode driver.
SREG_API = 13050
# The first compute capability with the registers (sm_100); ptxas folds them to 0 below it.
SREG_CC = (10, 0)

_PROC_VERSION = "/proc/driver/nvidia/version"
# nvidia_uvm's parameter that turns the driver's HMM off (Y), there once the module is loaded
_UVM_HMM_OFF = "/sys/module/nvidia_uvm/parameters/uvm_disable_hmm"
# The NVRM line's version, e.g. "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.70.06
# Release Build ..." or "... x86_64 Kernel Module  550.54.15  Tue Mar ..."
_VERSION_RE = re.compile(r"(?<![\w.])(\d{3,4}\.\d{1,3}(?:\.\d{1,3})?)(?![\w.])")

# cuda.h names, by value, for the reads below
_ATTR_SM_COUNT = 16             # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
_ATTR_CC_MAJOR = 75
_ATTR_CC_MINOR = 76
_ATTR_PAGEABLE = 88             # CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS
_ATTR_DOMAINS = 149             # CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT (CUDA 13.4)
_ATTR_SMS_PER_DOMAIN = 157      # CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT
_LOC_LOCALITY_DOMAIN = 6        # CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
_ALLOC_PINNED = 1               # CU_MEM_ALLOCATION_TYPE_PINNED
_HANDLE_POSIX_FD = 1            # CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, as [places] buffers ask
_GRAN_MINIMUM, _GRAN_RECOMMENDED = 0, 1
_RESOURCE_SM = 1                # CU_DEV_RESOURCE_TYPE_SM
# cuDevSmResourceSplit's group flags (CUdevSmResourceGroup_flags) and the domain id that takes
# every domain's guaranteed SMs at once (CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY, ~0u).
# The supplemental flag and the ANY id are CUDA 13.5 names that cuda.bindings 13.4 lacks.
GROUP_LOCALITY_DOMAIN_ID = 1 << 1
GROUP_SUPPLEMENTAL_SMS = 1 << 2
DOMAIN_ANY = 0xFFFFFFFF
# cuDriverGetVersion of the first driver with locality domains (CUDA 13.4), and of the first with
# the supplemental flag and the ANY id (R620, CUDA 13.5)
LOCALITY_API = 13040
SUPPLEMENTAL_API = 13050


class _Localized(ctypes.Structure):
    _fields_ = [("deviceId", ctypes.c_ubyte), ("localityDomainId", ctypes.c_ubyte)]


class _LocationId(ctypes.Union):
    _fields_ = [("id", ctypes.c_int), ("localized", _Localized)]


class _Location(ctypes.Structure):          # CUmemLocation (cuda.h 13.5)
    _fields_ = [("type", ctypes.c_int), ("u", _LocationId)]


class _AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _AllocProp(ctypes.Structure):         # CUmemAllocationProp, 32 bytes on a 64-bit host
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int),
                ("location", _Location), ("win32HandleMetaData", ctypes.c_void_p),
                ("allocFlags", _AllocFlags)]


class SmResource(ctypes.Structure):
    """CUdevResource (cuda.h 13.5, RESOURCE_ABI_VERSION 1) with the SM arm of its union."""
    _fields_ = [("type", ctypes.c_int), ("_pad", ctypes.c_ubyte * 92),
                ("smCount", ctypes.c_uint), ("minSmPartitionSize", ctypes.c_uint),
                ("smCoscheduledAlignment", ctypes.c_uint), ("flags", ctypes.c_uint),
                ("localityDomainId", ctypes.c_uint), ("_oversize", ctypes.c_ubyte * 20),
                ("nextResource", ctypes.c_void_p)]


class GroupParams(ctypes.Structure):
    """CU_DEV_SM_RESOURCE_GROUP_PARAMS (cuda.h 13.5)."""
    _fields_ = [("smCount", ctypes.c_uint), ("coscheduledSmCount", ctypes.c_uint),
                ("preferredCoscheduledSmCount", ctypes.c_uint), ("flags", ctypes.c_uint),
                ("localityDomainId", ctypes.c_uint), ("reserved", ctypes.c_uint * 11)]


def split_sm_count(cu, device: int, domain: int, flags: int, sm_count: int = 0,
                   coschedule: int = 0) -> tuple:
    """``(SM count, None)`` of the one group ``cuDevSmResourceSplit`` makes from ``device``'s SMs
    with these group params, as an ``exec_side`` worker splits them (src/cuda_check.c), else
    ``(None, why)``. ``sm_count`` 0 discovers every SM the flags allow; ``coschedule`` is
    ``coscheduledSmCount`` (0: the driver's default). ``cu`` is libcuda through ctypes, and the
    split needs cuInit but no CUDA context."""
    try:
        get_resource, split = cu.cuDeviceGetDevResource, cu.cuDevSmResourceSplit
    except AttributeError as exc:
        return None, f"this driver has no green-context API ({exc})"
    whole, group, rest = SmResource(), SmResource(), SmResource()
    rc = get_resource(ctypes.c_int(int(device)), ctypes.byref(whole), ctypes.c_int(_RESOURCE_SM))
    if rc != 0:
        return None, f"cuDeviceGetDevResource failed: {_cu_error(cu, rc)}"
    params = GroupParams(smCount=int(sm_count), coscheduledSmCount=int(coschedule),
                         flags=int(flags), localityDomainId=int(domain))
    rc = split(ctypes.byref(group), ctypes.c_uint(1), ctypes.byref(whole), ctypes.byref(rest),
               ctypes.c_uint(0), ctypes.byref(params))
    if rc != 0:
        return None, f"cuDevSmResourceSplit failed: {_cu_error(cu, rc)}"
    if not group.smCount:
        return None, "cuDevSmResourceSplit made a group of no SMs"
    return int(group.smCount), None


def parse_proc_version(text: str):
    """The kernel module's version from ``/proc/driver/nvidia/version``'s text, or None."""
    for line in (text or "").splitlines():
        if line.startswith("NVRM"):
            m = _VERSION_RE.search(line)
            return m.group(1) if m else None
    return None


def branch_of(version) -> "int | None":
    """620 for "620.70.06", None for anything that does not start with a number."""
    m = re.match(r"(\d+)", str(version or ""))
    return int(m.group(1)) if m else None


def _kernel_driver() -> tuple:
    """``(version, why)``: the kernel-mode driver's version, else None and what was tried."""
    tried = []
    try:
        with open(_PROC_VERSION, encoding="utf-8", errors="replace") as fh:
            got = parse_proc_version(fh.read(4096))
        if got:
            return got, None
        tried.append(f"{_PROC_VERSION} names no version")
    except OSError as exc:
        tried.append(f"{_PROC_VERSION}: {exc.strerror or exc}")
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        init = getattr(nvml, "nvmlInit_v2", None) or nvml.nvmlInit
        rc = init()
        if rc:
            tried.append(f"nvmlInit returned {rc}")
        else:
            try:
                buf = ctypes.create_string_buffer(96)
                rc = nvml.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(len(buf)))
                got = buf.value.decode("ascii", "replace").strip() if rc == 0 else ""
                if got and branch_of(got) is not None:
                    return got, None
                tried.append(f"nvmlSystemGetDriverVersion returned {rc} ({got!r})")
            finally:
                nvml.nvmlShutdown()
    except (OSError, AttributeError) as exc:
        tried.append(f"NVML: {exc}")
    return None, "the kernel-mode driver version could not be read (" + "; ".join(tried) + ")"


def _cu_error(cu, rc: int) -> str:
    name = ctypes.c_char_p()
    try:
        if cu.cuGetErrorName(rc, ctypes.byref(name)) == 0 and name.value:
            return f"{name.value.decode()} ({rc})"
    except (AttributeError, OSError):
        pass
    return f"CUDA error {rc}"


def _attr(cu, attr: int, dev) -> tuple:
    v = ctypes.c_int(-1)
    rc = cu.cuDeviceGetAttribute(ctypes.byref(v), attr, dev)
    return (int(v.value), None) if rc == 0 else (None, _cu_error(cu, rc))


def _granularity(cu, ordinal: int, domain: int = 0) -> tuple:
    """``({"minimum", "recommended"}, None)`` for a buffer on ``domain``, or ``(None, why)``."""
    prop = _AllocProp()
    prop.type = _ALLOC_PINNED
    prop.requestedHandleTypes = _HANDLE_POSIX_FD
    prop.location.type = _LOC_LOCALITY_DOMAIN
    prop.location.u.localized.deviceId = ordinal
    prop.location.u.localized.localityDomainId = domain
    out = {}
    for key, flag in (("minimum", _GRAN_MINIMUM), ("recommended", _GRAN_RECOMMENDED)):
        g = ctypes.c_size_t(0)
        rc = cu.cuMemGetAllocationGranularity(ctypes.byref(g), ctypes.byref(prop), flag)
        if rc != 0:
            return None, f"cuMemGetAllocationGranularity({key}) failed: {_cu_error(cu, rc)}"
        out[key] = int(g.value)
    return out, None


def sreg_verdict(api, domains, cc) -> tuple:
    """``(locality_sreg, why)`` from the driver API (``cuDriverGetVersion``), the domain count
    and the compute capability ``(major, minor)``; any of them may be None (unknown). A known
    reason against wins over an unknown, and an unknown is None, never a guess."""
    if cc is not None and tuple(cc) < SREG_CC:
        return False, (f"compute capability {cc[0]}.{cc[1]} has no locality registers (they need "
                       "sm_100 or later)")
    if domains is not None and domains < 2:
        return False, (f"this GPU reports {domains} locality domain: a one-die GPU, or a B200 or "
                       "B300 under MIG, vGPU, NUMA mode or MPS, so there is no side to read")
    if api is not None and api < SREG_API:
        return False, (f"the driver API is {api}, below CUDA 13.5 ({SREG_API}), where the driver "
                       "leaves the locality table unfilled and the registers read 0 for every CTA "
                       "(a cuda-compat-13-4 library, for one)")
    unknown = [what for what, v in (("the driver API", api),
                                    ("the locality domain count", domains),
                                    ("the compute capability", cc)) if v is None]
    if unknown:
        return None, f"not known, because {' and '.join(unknown)} could not be read"
    return True, (f"driver API {api}, CUDA 13.5 or later, {domains} locality "
                  f"domains and compute capability {cc[0]}.{cc[1]}: the driver fills the table "
                  "the registers read")


def _domain_sms(cu, dev, domains, api) -> dict:
    """``domain_sms`` and ``any_sms`` (each with its ``_why`` when null) from the splits an
    ``exec_side`` worker makes on ``dev``."""
    if domains is None or domains < 2:
        why = ("the locality domain count is not known" if domains is None else
               "the GPU has one locality domain, so there is no side to split")
        return {"domain_sms": None, "domain_sms_why": why, "any_sms": None, "any_sms_why": why}
    if api is None or api < LOCALITY_API:
        why = f"splitting by locality domain needs the CUDA 13.4 driver API ({LOCALITY_API})"
        return {"domain_sms": None, "domain_sms_why": why, "any_sms": None, "any_sms_why": why}
    r620 = api >= SUPPLEMENTAL_API
    old = (f"the driver API is {api}, and the supplemental SMs and the any split need R620's "
           f"{SUPPLEMENTAL_API}")
    rows = []
    for domain in range(domains):
        row: dict = {"domain": domain}
        for key, flags in (("guaranteed", GROUP_LOCALITY_DOMAIN_ID),
                           ("with_supplemental", GROUP_LOCALITY_DOMAIN_ID | GROUP_SUPPLEMENTAL_SMS)):
            n, why = (split_sm_count(cu, dev.value, domain, flags)
                      if key == "guaranteed" or r620 else (None, old))
            row[key] = n
            if why:
                row[key + "_why"] = why
        rows.append(row)
    out: dict = {"domain_sms": rows}
    out["any_sms"], why = (split_sm_count(cu, dev.value, DOMAIN_ANY, GROUP_LOCALITY_DOMAIN_ID)
                           if r620 else (None, old))
    if why:
        out["any_sms_why"] = why
    return out


def _gpu(cu, ordinal: int, api) -> dict:
    dev = ctypes.c_int(-1)
    rc = cu.cuDeviceGet(ctypes.byref(dev), ordinal)
    if rc != 0:
        why = _cu_error(cu, rc)
        v, w = sreg_verdict(api, None, None)
        return {"index": ordinal, "name": None, "name_why": why, "locality_sreg": v,
                "locality_sreg_why": w, "pageable_memory_access": None,
                "pageable_memory_access_why": why}
    g: dict = {"index": ordinal}
    buf = ctypes.create_string_buffer(256)
    rc = cu.cuDeviceGetName(buf, ctypes.c_int(len(buf)), dev)
    g["name"] = buf.value.decode("utf-8", "replace") if rc == 0 else None
    if rc:
        g["name_why"] = _cu_error(cu, rc)
    major, why_major = _attr(cu, _ATTR_CC_MAJOR, dev)
    minor, why_minor = _attr(cu, _ATTR_CC_MINOR, dev)
    cc = (major, minor) if major is not None and minor is not None else None
    g["cc"] = f"{major}.{minor}" if cc else None
    if cc is None:
        g["cc_why"] = why_major or why_minor
    for key, attr in (("sm_count", _ATTR_SM_COUNT), ("domains", _ATTR_DOMAINS),
                      ("sms_per_domain", _ATTR_SMS_PER_DOMAIN)):
        g[key], why = _attr(cu, attr, dev)
        if why:
            g[key + "_why"] = (why + ": a driver API below CUDA 13.4 has no locality attributes"
                               if attr != _ATTR_SM_COUNT else why)
    domains = g["domains"]
    if domains is not None and domains >= 2:
        g["granularity"], why = _granularity(cu, ordinal)
    else:
        g["granularity"] = None
        why = ("the GPU has one locality domain, so no buffer can be put on one"
               if domains is not None else "the locality domain count is not known")
    if g["granularity"] is None:
        g["granularity_why"] = why
    g.update(_domain_sms(cu, dev, domains, api))
    g["locality_sreg"], g["locality_sreg_why"] = sreg_verdict(api, domains, cc)
    g["pageable_memory_access"], why = _attr(cu, _ATTR_PAGEABLE, dev)
    if why:
        g["pageable_memory_access_why"] = why
    return g


def read_uncached() -> dict:
    """One read of the block in this process (cuInit, no context)."""
    kernel, kernel_why = _kernel_driver()
    branch = branch_of(kernel)
    out: dict = {"format": FORMAT, "kernel_driver": kernel, "kernel_driver_branch": branch}
    if kernel_why:
        out["kernel_driver_why"] = kernel_why
    out["driver_api"] = None
    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        out["driver_api_why"] = f"libcuda.so.1 does not load: {exc}"
        out["gpus"], out["gpus_why"] = [], NO_DRIVER
        return out
    ver = ctypes.c_int(0)
    rc = cu.cuDriverGetVersion(ctypes.byref(ver))
    if rc == 0:
        out["driver_api"] = int(ver.value)
    else:
        out["driver_api_why"] = _cu_error(cu, rc)
    rc = cu.cuInit(0)
    if rc != 0:
        out["gpus"], out["gpus_why"] = [], f"cuInit failed: {_cu_error(cu, rc)}"
        return out
    count = ctypes.c_int(0)
    rc = cu.cuDeviceGetCount(ctypes.byref(count))
    if rc != 0:
        out["gpus"], out["gpus_why"] = [], f"cuDeviceGetCount failed: {_cu_error(cu, rc)}"
        return out
    out["gpus"] = [_gpu(cu, i, out["driver_api"]) for i in range(int(count.value))]
    return out


# ---- the one read: in a child process, kept until the driver changes ------------------------------

#: how long the child may take before the read counts as failed (a cold cuInit takes seconds)
READ_TIMEOUT_S = 30.0
#: how long a killed child is waited for before it is abandoned
KILL_WAIT_S = 5.0
#: how long a status call waits for the read (0: never; it says "reading" meanwhile)
STATUS_WAIT_S = 0.0
#: a read that failed, or found no GPU, stands this long; the next status call after it reads again
FAILED_KEEP_S = 60.0
REMOTE_MESSAGE = (
    "this server runs its GPUs on Modal, so their driver is not read here. %locality_domain_id "
    "and %locality_domain_supplemental_sm read true values only with driver API 13.5 (13050) or "
    "later, so Modal's image decides it: under cuda-compat-13-4 they read 0 for every CTA, and "
    "KernelBox does not refuse a run that reads them, while cuda-compat-13-5 fills the table. A "
    "run with an sm_side fill names in its result's sm_side block the driver API it ran under and "
    "the method that made the map")


class StillReading(TimeoutError):
    """The caller's wait ended while the read goes on; a later call joins it."""


_LOCK = threading.Lock()
# "kept": the last read's answer, {"key", "block" or "why", "until"} ("until" None: until the
# driver changes); "flight": the read in flight, which later callers join; "stuck": a child that
# outlived its kill, which makes every call fail at once while it lives
_READ: dict = {"kept": None, "flight": None, "stuck": None}


def _driver_key():
    """What makes a kept read stale when it changes: the kernel module's version file (a driver
    swap), and nvidia_uvm's HMM parameter, because the module loaded again with another setting
    changes ``pageable_memory_access`` under the same driver."""
    key = []
    for path in (_PROC_VERSION, _UVM_HMM_OFF):
        try:
            with open(path, "rb") as fh:
                key.append(fh.read(4096))
        except OSError:
            key.append(None)
    return tuple(key)


def _read_in_child() -> dict:
    """The block read by a child Python running this file. Past READ_TIMEOUT_S the child is
    killed, and waited for at most KILL_WAIT_S more: one stuck in the driver is abandoned."""
    proc = subprocess.Popen([sys.executable, "-I", __file__, "--json"], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = proc.communicate(timeout=READ_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.communicate(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            with _LOCK:
                _READ["stuck"] = proc
        raise TimeoutError(f"the driver did not answer within {READ_TIMEOUT_S:g} s") from None
    if proc.returncode != 0:
        tail = (err or b"").decode("utf-8", "replace").strip().splitlines()[-1:]
        raise RuntimeError(f"the reader exited {proc.returncode}"
                           + (f": {tail[0][:300]}" if tail else ""))
    block = json.loads(out)
    if not isinstance(block, dict) or block.get("format") != FORMAT:
        raise RuntimeError(f"the reader printed no {FORMAT} block")
    return block


def _fly(flight: dict) -> None:
    kept: dict = {"key": flight["key"]}
    try:
        kept["block"] = flight["block"] = _read_in_child()
    except Exception as exc:                            # noqa: BLE001  (said by each caller)
        kept["why"] = flight["why"] = f"{type(exc).__name__}: {exc}"
    # a read that found the GPUs stands until the driver changes; any other for FAILED_KEEP_S
    found = "block" in kept and not kept["block"].get("gpus_why")
    kept["until"] = None if found else time.monotonic() + FAILED_KEEP_S
    with _LOCK:
        _READ["kept"] = kept
        if _READ["flight"] is flight:
            _READ["flight"] = None
    flight["done"].set()


def read_bounded(timeout_s: float = READ_TIMEOUT_S + KILL_WAIT_S) -> dict:
    """This machine's block, read in a child process (:func:`_read_in_child`), one read at a time:
    a caller that comes while it is out joins it. Raises :class:`StillReading` when ``timeout_s``
    ends first, RuntimeError with the read's why when it failed (kept for FAILED_KEEP_S, so the
    driver is not asked again on every call), and at once while an abandoned child is still stuck
    in the driver."""
    key = _driver_key()
    with _LOCK:
        kept = _READ["kept"]
        if kept is not None and kept["key"] == key and (
                kept["until"] is None or time.monotonic() < kept["until"]):
            if "why" in kept:
                raise RuntimeError(kept["why"])
            return json.loads(json.dumps(kept["block"]))
        stuck = _READ["stuck"]
        if stuck is not None:
            if stuck.poll() is None:
                raise RuntimeError("an earlier read of the driver's locality facts is stuck in "
                                   "the driver and was abandoned")
            _READ["stuck"] = None
        flight = _READ["flight"]
        if flight is None:
            flight = {"done": threading.Event(), "key": key}
            threading.Thread(target=_fly, args=(flight,), daemon=True,
                             name="kbox-locality-facts").start()
            _READ["flight"] = flight                    # published once it runs
    if not flight["done"].wait(timeout_s):
        raise StillReading(f"the driver's locality facts were still being read after "
                           f"{timeout_s:g} s")
    if "why" in flight:
        raise RuntimeError(flight["why"])
    return json.loads(json.dumps(flight["block"]))


def host_memory_reach(hmm_ok: bool = False) -> "tuple[str, str] | None":
    """Why a kernel on this machine is not known to reach device memory alone, as (code, words), or
    None when every GPU's ``pageable_memory_access`` reads 0. It is the server's own answer, read in
    a process without the worker's switch. A GPU that reads 1 is ``pageable_host_memory`` and one
    that does not answer ``pageable_access_unknown``, the codes a worker gives them (src/cuda_check.c,
    src/worker/worker_uvm.c). A read that failed or listed no GPU is ``pageable_access_unknown`` too,
    because nothing then shows a 0, though a worker there fails to start for a reason of its own.
    With ``hmm_ok`` a GPU that reads 1 is no reason: the caller's worker turns the driver's HMM off
    for its own process and runs a kernel only once the driver confirms it (src/worker/worker_uvm.c).
    The one exception is a machine with no driver library (NO_DRIVER), where no kernel runs at all.
    It waits for the read (:func:`read_bounded`), so an event loop calls it in a thread."""
    unknown = "pageable_access_unknown"
    try:
        block = read_bounded()
    except Exception as exc:                            # noqa: BLE001  (said, never raised)
        return unknown, f"the driver's facts could not be read ({exc})"
    gpus, listed = block.get("gpus") or [], block.get("gpus_why")
    if listed == NO_DRIVER:
        return None
    if not gpus:
        return unknown, f"the driver listed no GPU ({listed or 'it counts none'})"
    for gpu in gpus:
        reach = gpu.get("pageable_memory_access")
        if reach == 0 or (reach == 1 and hmm_ok):
            continue
        if reach is None:
            return unknown, (f"GPU {gpu.get('index')}'s driver does not say whether a kernel reaches "
                             f"host memory ({gpu.get('pageable_memory_access_why')})")
        return "pageable_host_memory", (f"GPU {gpu.get('index')}'s driver lets a kernel read and "
                                        "write host memory (pageable memory access, HMM)")
    return None


def status_block(backend: str, wait_s: "float | None" = None) -> dict:
    """server_status's ``locality`` block, never blocking past ``wait_s`` (default STATUS_WAIT_S).
    ``backend`` is the server's GPU backend: "modal" says its driver is not read here; a local
    server reads its own GPUs through :func:`read_bounded` and says ``state: "reading"`` while the
    read is out, then ``"ready"`` with the block, or ``"unknown"`` with why the read failed (read
    again FAILED_KEEP_S after it)."""
    if backend == "modal":
        return {"format": FORMAT, "state": "remote", "message": REMOTE_MESSAGE}
    if backend != "local":
        return {"format": FORMAT, "state": "unknown",
                "message": f"the {backend!r} GPU backend has no locality read"}
    try:
        block = read_bounded(STATUS_WAIT_S if wait_s is None else wait_s)
    except StillReading:
        return {"format": FORMAT, "state": "reading",
                "message": "reading the driver's locality facts in a child process; ask again "
                           "in a few seconds"}
    except Exception as exc:                            # noqa: BLE001  (said, never raised)
        return {"format": FORMAT, "state": "unknown",
                "message": f"the locality facts could not be read ({exc}); this server reads "
                           f"them again {FAILED_KEEP_S:g} s after the failed read"}
    return {"format": FORMAT, "state": "ready", **block}


def _reset() -> None:
    """Forget the kept read (tests); a read in flight still ends into its own callers."""
    with _LOCK:
        _READ.update(kept=None, flight=None, stuck=None)


def main(argv) -> int:
    block = read_uncached()
    if "--json" in argv:
        print(json.dumps(block))
    else:
        print(json.dumps(block, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
