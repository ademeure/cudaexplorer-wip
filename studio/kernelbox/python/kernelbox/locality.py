"""Buffers on one side of a two-die GPU (B200, B300), made in this process with the CUDA 13.4
locality API: ``cuMemCreate`` on ``CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN``. A plan's
``places`` (side0, side1, any, stripe) lands here, and so does the sm_side probe's memory
(:mod:`kernelbox.smside`). Each buffer is exported as POSIX fds that the worker imports and maps
(BIND_LAYOUT protocol v15), so no daemon and no MPS is involved. Measured on a B200 server (driver
620.70.06) by a green-context proof program: the fd import keeps the domain, and a cold
load from a green context's own domain takes about 550 cycles against 850 from the other.

A driver below the 13.4 API refuses with ``no_locality_api``, and a GPU with one locality domain
(H100, one die) refuses with ``one_side``.

An item's ``exec_side`` runs its worker on one domain's SMs through a green context
(``src/cuda_check.c``). :func:`domain_sm_count` answers that group's size before the spawn, so a
plan's ``num_sms`` and the result's ``exec_side`` block name it. The supplemental SMs
(``exec_supplemental``) and ``exec_side "any"`` (every domain's guaranteed SMs at once) need the
R620 driver API (13050) and refuse below it with ``needs_r620``. ``exec_sm_count`` asks the split
for fewer SMs and ``exec_coschedule`` sets its ``coscheduledSmCount``; the count the driver
grants is the one the worker runs on and the echo names."""
from __future__ import annotations

import ctypes
import threading

from kerneltools.smside_probe import NO_LOCALITY_API, ONE_SIDE

from . import locality_facts
from .locality_facts import (DOMAIN_ANY, GROUP_LOCALITY_DOMAIN_ID, GROUP_SUPPLEMENTAL_SMS,
                             LOCALITY_API, SUPPLEMENTAL_API)

NEEDS_R620 = "needs_r620"
# exec_side's value for every domain's guaranteed SMs at once (DOMAIN_ANY in the split)
EXEC_ANY = "any"
# the refusals of exec_side "any" with exec_supplemental, of an exec_sm_count above the domain's
# count, and of a split the driver refuses for the counts asked
EXEC_ANY_SUPPLEMENTAL = "exec_any_supplemental"
EXEC_SM_COUNT_OVER = "exec_sm_count_over"
EXEC_SPLIT_REFUSED = "exec_split_refused"
# a run item's keys that choose the SMs its worker runs on (kbox_help('exec_side'))
EXEC_ITEM_KEYS = ("exec_side", "exec_supplemental", "exec_sm_count", "exec_coschedule")
# Carries the domain from the parent to the worker it spawns (src/cuda_check.c reads it).
EXEC_SIDE_ENV = "KBOX_WORKER_EXEC_SIDE"
# A stripe alternates chunks of this size between the two domains.
STRIPE_CHUNK = 16 << 20
POLICIES = ("side0", "side1", "any", "stripe")
# the most chunk fds one bind carries (_worker_proto._WORKER_MAX_PLACED_FDS, which imports torch)
MAX_CHUNKS = 1024
# side() of a striped buffer
STRIPED = 2


class LocalityUnavailable(RuntimeError):
    """Placement on a locality domain cannot work here; ``code`` is no_locality_api or one_side."""

    def __init__(self, message, code=NO_LOCALITY_API):
        super().__init__(message)
        self.code = code


def enums(cu):
    """The three CUDA 13.4 names placement uses, or None when these bindings predate them."""
    try:
        return (cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN,
                cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT,
                cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL)
    except AttributeError:
        return None


def pointer_domain(ptr: int, attr) -> tuple:
    """``(CUresult, locality domain ordinal)`` of a device pointer, asked of libcuda itself:
    cuda.bindings 13.4.2 refuses CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL before it reaches
    the driver ("Unsupported attribute")."""
    lib = ctypes.CDLL("libcuda.so.1")
    fn = lib.cuPointerGetAttribute
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    fn.restype = ctypes.c_int
    out = ctypes.c_int(-2)
    err = fn(ctypes.byref(out), int(attr), int(ptr))
    return int(err), int(out.value)


def domains(cu, vmm, device) -> tuple:
    """``(driver API, enums, domain count)`` for ``device``, or :class:`LocalityUnavailable`."""
    err, api = cu.cuDriverGetVersion()
    vmm._check(err, "cuDriverGetVersion")
    names = enums(cu)
    if int(api) < LOCALITY_API or names is None:
        raise LocalityUnavailable(
            f"the CUDA driver API here is {int(api)} and the bindings "
            f"{'have' if names else 'lack'} the locality names; placing a buffer in one die's "
            f"memory needs the CUDA 13.4 API ({LOCALITY_API}) in both", NO_LOCALITY_API)
    err, count = cu.cuDeviceGetAttribute(names[1], device)
    if int(err):
        raise LocalityUnavailable(
            f"the driver did not answer the locality domain count (CUDA error {int(err)})",
            NO_LOCALITY_API)
    if int(count) < 2:
        raise LocalityUnavailable(
            "this GPU has one locality domain (one die side), so a buffer cannot be put on a "
            "side; placement needs a two-die GPU (B200 or B300)", ONE_SIDE)
    return int(api), names, int(count)


def _split_sm_count(device: int, domain: int, flags: int, sm_count: int = 0,
                    coschedule: int = 0) -> int:
    """The SM count of the group the worker's split makes (``sm_count`` 0 discovers every SM the
    flags allow), asked of libcuda through ctypes (locality_facts.split_sm_count, which the status
    block's per-domain counts read too)."""
    n, why = locality_facts.split_sm_count(ctypes.CDLL("libcuda.so.1"), device, domain, flags,
                                           sm_count, coschedule)
    if n is None:
        asked = "".join(f", {k} {v}" for k, v in (("smCount", sm_count),
                                                   ("coscheduledSmCount", coschedule)) if v)
        raise LocalityUnavailable(f"splitting {_domain_words(domain)}'s SMs{asked}: {why}",
                                  EXEC_SPLIT_REFUSED if asked else NO_LOCALITY_API)
    return n


def _domain_words(domain) -> str:
    return ("every locality domain" if domain in (EXEC_ANY, DOMAIN_ANY)
            else f"locality domain {domain}")


_SM_COUNTS: dict = {}   # (device, domain, supplemental, sm_count, coschedule) -> the group's count


def domain_sm_count(domain, supplemental: bool = False, device=None, *, sm_count=None,
                    coschedule=None) -> int:
    """How many SMs an ``exec_side`` worker on ``domain`` (0, 1 or :data:`EXEC_ANY`) runs on, or
    :class:`LocalityUnavailable` (no_locality_api, one_side, needs_r620, exec_any_supplemental,
    exec_sm_count_over, exec_split_refused). ``sm_count`` and ``coschedule`` are the split's
    ``smCount`` and ``coscheduledSmCount``; the answer is the count the driver grants. Cached per
    (device, domain, supplemental, counts), because the split answers the same for the life of the
    driver."""
    from cuda.bindings import driver as cu
    from . import vmm
    device = vmm.ensure_context() if device is None else device
    key = (int(device), domain, bool(supplemental), int(sm_count or 0), int(coschedule or 0))
    if key in _SM_COUNTS:
        return _SM_COUNTS[key]
    if key[3] or key[4]:
        whole = domain_sm_count(domain, supplemental, device)
        if key[3] > whole:
            raise LocalityUnavailable(
                f"exec_sm_count {key[3]} asks for more SMs than {_domain_words(domain)} has "
                f"({whole}{' with its supplemental SMs' if supplemental else ''})",
                EXEC_SM_COUNT_OVER)
        _SM_COUNTS[key] = _split_sm_count(key[0], _domain_id(domain), _group_flags(supplemental),
                                          key[3], key[4])
        return _SM_COUNTS[key]
    api, _names, count = domains(cu, vmm, device)
    if domain == EXEC_ANY:
        if supplemental:
            raise LocalityUnavailable(
                'exec_side "any" takes every domain\'s guaranteed SMs, and exec_supplemental adds '
                "one domain's extras: drop exec_supplemental, or name the domain (0 or 1)",
                EXEC_ANY_SUPPLEMENTAL)
        if api < SUPPLEMENTAL_API:
            raise LocalityUnavailable(
                f'exec_side "any" needs the R620 driver API ({SUPPLEMENTAL_API}) for its split, '
                f"and this driver's is {api}; name a domain (0 or 1) instead", NEEDS_R620)
    elif not 0 <= domain < count:
        raise LocalityUnavailable(
            f"exec_side {domain} names a locality domain this GPU lacks (it has {count})",
            ONE_SIDE)
    elif supplemental and api < SUPPLEMENTAL_API:
        raise LocalityUnavailable(
            f"exec_supplemental needs the R620 driver API ({SUPPLEMENTAL_API}) for the "
            f"supplemental SMs, and this driver's is {api}; drop exec_supplemental to run on "
            "the domain's own SMs", NEEDS_R620)
    _SM_COUNTS[key] = _split_sm_count(key[0], _domain_id(domain), _group_flags(supplemental))
    return _SM_COUNTS[key]


def _domain_id(domain) -> int:
    return DOMAIN_ANY if domain == EXEC_ANY else int(domain)


def _group_flags(supplemental: bool) -> int:
    return GROUP_LOCALITY_DOMAIN_ID | (GROUP_SUPPLEMENTAL_SMS if supplemental else 0)


def exec_side_env(domain, supplemental: bool, sm_count=None, coschedule=None) -> str:
    """The value of :data:`EXEC_SIDE_ENV` for a worker on ``domain`` (src/cuda_check.c parses
    it): ``<domain>|any[+supplemental][,sm_count=N][,coschedule=N]``."""
    out = (EXEC_ANY if domain == EXEC_ANY else str(int(domain))) + (
        "+supplemental" if supplemental else "")
    for name, value in (("sm_count", sm_count), ("coschedule", coschedule)):
        if value:
            out += f",{name}={int(value)}"
    return out


def exec_session_kwargs(payload: dict) -> dict:
    """The KernelSession keywords of a run payload's :data:`EXEC_ITEM_KEYS`, or {} without
    ``exec_side``."""
    if payload.get("exec_side") is None:
        return {}
    return {"exec_side": payload["exec_side"],
            "exec_supplemental": bool(payload.get("exec_supplemental")),
            "exec_sm_count": payload.get("exec_sm_count"),
            "exec_coschedule": payload.get("exec_coschedule")}


def _prop(cu, names, device, domain, shareable):
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = names[0]
    prop.location.localized.deviceId = int(device)
    prop.location.localized.localityDomainId = int(domain)
    if shareable:
        prop.requestedHandleTypes = (
            cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return prop


def _granularity(cu, vmm, prop):
    err, gran = cu.cuMemGetAllocationGranularity(
        prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)
    vmm._check(err, "cuMemGetAllocationGranularity(locality domain)")
    return int(gran)


def alloc_on_domain(cu, vmm, device, domain: int, size: int, names):
    """``size`` bytes in one locality domain's memory -> ``(ptr, free)``, mapped read-write in
    this process only (the sm_side probe's buffers)."""
    prop = _prop(cu, names, device, domain, shareable=False)
    gran = _granularity(cu, vmm, prop)
    size = vmm.round_up(size, gran)
    err, handle = cu.cuMemCreate(size, prop, 0)
    vmm._check(err, f"cuMemCreate(locality domain {domain})")
    try:
        ptr = vmm._map_handle(device, handle, size, gran)
    except BaseException:
        cu.cuMemRelease(handle)
        raise

    def free():
        cu.cuMemUnmap(ptr, size)
        cu.cuMemAddressFree(ptr, size)
        cu.cuMemRelease(handle)
    return ptr, free


class LocalBuffer:
    """One placed buffer: equal chunks, each on one domain, mapped back to back at ``ptr``.
    ``name`` identifies it in the BIND_LAYOUT name table; the worker maps it from the fds of
    :meth:`export_fds`. It sits in the ``arena`` slot of a session's placed records.

    A buffer for a session on several GPUs holds ``copies`` copies, one per GPU, GPU-major: GPU
    i's copy is on GPU i's own domain of the same side, ``copy_bytes`` long. This process maps
    them back to back from ``ptr`` (GPU 0's copy first) and ``size`` covers all of them, so a
    zeroing or a release covers every copy; the worker maps GPU i's copy at its stride."""
    __slots__ = ("name", "size", "ptr", "place", "chunk_bytes", "chunks", "read_back", "copies")

    def __init__(self, name, place, chunk_bytes, copies=1):
        self.name, self.place, self.chunk_bytes = name, place, int(chunk_bytes)
        self.size, self.ptr, self.copies = 0, 0, int(copies)
        self.chunks = []        # (handle, requested domain), GPU-major
        self.read_back = []     # the driver's domain of each chunk, read at allocation

    @property
    def copy_bytes(self):
        """The bytes of one GPU's copy (every copy has as many)."""
        return self.chunk_bytes * (len(self.chunks) // max(self.copies, 1))

    def side(self):
        """0 or 1 for a buffer on one domain, STRIPED for a stripe, from the driver's read-back."""
        got = set(self.read_back)
        return got.pop() if len(got) == 1 else STRIPED

    def export_fds(self):
        """One fresh POSIX fd per chunk, in order; the caller sends and closes them."""
        from cuda.bindings import driver as cu
        from . import vmm
        _raise_fd_limit()
        fds = []
        try:
            for handle, _domain in self.chunks:
                err, fd = cu.cuMemExportToShareableHandle(
                    handle, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)
                vmm._check(err, "cuMemExportToShareableHandle(placed buffer)")
                fds.append(int(fd))
        except BaseException:
            import os
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        return fds

    def release(self):
        """Unmap and release every chunk; repeats do nothing."""
        from cuda.bindings import driver as cu
        if self.ptr:
            cu.cuMemUnmap(self.ptr, self.size)
            cu.cuMemAddressFree(self.ptr, self.size)
            self.ptr = 0
        for handle, _domain in self.chunks:
            cu.cuMemRelease(handle)
        self.chunks = []
        with _lock:
            _live.pop(self.name, None)


def _raise_fd_limit():
    """A bind holds one fd per chunk at once (up to WORKER_MAX_PLACED_FDS), past systemd's soft
    limit of 1024 beside CUDA's own fds, so the soft limit goes up to the hard one, once."""
    if _fd_limit_raised[0]:
        return
    _fd_limit_raised[0] = True
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = soft + 2 * MAX_CHUNKS                # a bind's fds, with headroom, never unbounded
        if hard != resource.RLIM_INFINITY:
            want = min(want, hard)
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, ValueError, OSError):
        pass                                    # the export then fails naming the CUDA error


_fd_limit_raised = [False]
_lock = threading.Lock()
_seq = [0]
_live = {}      # name -> (domain bytes) of each buffer this process has not released


def _pick_any():
    """The domain this process has put fewer placed bytes on (``any`` keeps both sides even)."""
    used = [0, 0]
    for per_domain in _live.values():
        for domain, nbytes in per_domain.items():
            used[domain] += nbytes
    return 0 if used[0] <= used[1] else 1


def alloc(size: int, place: str, tag: str, copies: int = 1) -> LocalBuffer:
    """A placed buffer of at least ``size`` bytes on ``place`` in this thread's current context,
    unzeroed -> :class:`LocalBuffer`, or :class:`LocalityUnavailable`. Each chunk's domain is read
    back from the driver, and a chunk the driver put elsewhere refuses.

    ``copies`` above 1 is a session on that many GPUs (device 0 current): one copy per GPU, each
    on that GPU's own domain of the side asked (``any`` picks one side for all, a stripe starts
    every copy on the same side), all mapped here with access for this process's device. A copy
    that cannot be made releases the copies made before it."""
    import os
    from cuda.bindings import driver as cu
    from . import vmm
    if place not in POLICIES:
        raise ValueError(f"unknown placement {place!r}; pick from {sorted(POLICIES)}")
    device = vmm.ensure_context()
    devices = [device]
    if copies > 1:
        if int(device) != 0:
            raise ValueError(f"a placed buffer with {copies} copies is made from GPU 0, "
                             f"but device {int(device)} is current")
        for ordinal in range(1, int(copies)):
            err, other = cu.cuDeviceGet(ordinal)
            vmm._check(err, f"cuDeviceGet({ordinal})")
            devices.append(other)
    gran = 1
    for d in devices:
        _api, names, _count = domains(cu, vmm, d)
        gran = max(gran, _granularity(cu, vmm, _prop(cu, names, d, 0, shareable=True)))
    with _lock:
        _seq[0] += 1
        name = f"kbox-loc-{os.getpid()}-{_seq[0]}-{tag}"
        first = {"side0": 0, "side1": 1, "stripe": 0}.get(place)
        first = _pick_any() if first is None else first
    if place == "stripe":
        chunk = vmm.round_up(STRIPE_CHUNK, gran)
        nchunks = max(2, -(-int(size) // chunk))
        if nchunks * len(devices) > MAX_CHUNKS:
            raise ValueError(f"a {int(size)}-byte stripe needs {nchunks} chunks of {chunk} bytes "
                             f"on each of {len(devices)} GPU(s), more than the {MAX_CHUNKS} one "
                             f"bind carries; stripe at most "
                             f"{MAX_CHUNKS // len(devices) * chunk} bytes")
    else:
        chunk = vmm.round_up(max(int(size), 1), gran)
        nchunks = 1
    buf = LocalBuffer(name, place, chunk, len(devices))
    try:
        for d in devices:
            for i in range(nchunks):
                domain = (first + i) % 2 if place == "stripe" else first
                err, handle = cu.cuMemCreate(chunk, _prop(cu, names, d, domain, shareable=True), 0)
                vmm._check(err, f"cuMemCreate(GPU {int(d)} locality domain {domain}, {chunk} bytes)")
                buf.chunks.append((handle, domain))
        total = chunk * len(buf.chunks)
        err, ptr = cu.cuMemAddressReserve(total, gran, 0, 0)
        vmm._check(err, "cuMemAddressReserve(placed buffer)")
        buf.ptr, buf.size = int(ptr), total
        mapped = 0
        try:
            for i, (handle, _domain) in enumerate(buf.chunks):
                err, = cu.cuMemMap(buf.ptr + i * chunk, chunk, 0, handle, 0)
                vmm._check(err, "cuMemMap(placed buffer)")
                mapped += chunk
            access = cu.CUmemAccessDesc()
            access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            access.location.id = int(device)
            access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            err, = cu.cuMemSetAccess(buf.ptr, total, [access], 1)
            vmm._check(err, "cuMemSetAccess(placed buffer)")
        except BaseException:
            if mapped:
                cu.cuMemUnmap(buf.ptr, mapped)
            cu.cuMemAddressFree(buf.ptr, total)
            buf.ptr = 0
            raise
        for i, (_handle, domain) in enumerate(buf.chunks):
            err, got = pointer_domain(buf.ptr + i * chunk, names[2])
            if err or got != domain:
                raise LocalityUnavailable(
                    f"placed buffer {name!r}: chunk {i} (GPU {i // nchunks if copies > 1 else device}) "
                    f"asked for locality domain {domain} reports "
                    f"{'CUDA error ' + str(err) if err else got}, so the placement would not hold")
            buf.read_back.append(got)
    except BaseException:
        buf.release()
        raise
    per_domain = {}
    for _handle, domain in buf.chunks:
        per_domain[domain] = per_domain.get(domain, 0) + chunk
    with _lock:
        _live[name] = per_domain
    return buf


def available(device=None):
    """None when placement on a domain works on this process's GPU, else the
    :class:`LocalityUnavailable` that says why."""
    try:
        from cuda.bindings import driver as cu
        from . import vmm
        domains(cu, vmm, vmm.ensure_context() if device is None else device)
    except LocalityUnavailable as exc:
        return exc
    except Exception as exc:                    # noqa: BLE001  (no driver, no bindings)
        return LocalityUnavailable(f"no CUDA driver to ask ({type(exc).__name__}: {exc})")
    return None
