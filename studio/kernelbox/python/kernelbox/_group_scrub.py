"""What a grouped session (``one_off_run._evaluate_grouped``) clears between its items, so that an
item never reads what an earlier item left in the context.

* Shared memory: before each item, a poison kernel fills every SM's shared memory with 0xFF bytes
  (NaN as f32, f16 and bf16, -1 as an integer). It asks for the most dynamic shared memory a block
  may have, so one block fits on an SM, and the cooperative launch puts every block on the device
  at once, so each SM holds exactly one.
* Module globals: a cubin that an earlier item launched gets its ``__device__`` and
  ``__constant__`` objects back as the cubin holds them (``.nv.global`` zeroed, ``.nv.global.init``
  and ``.nv.constant3`` rewritten) before its first launch in the next item, through the worker's
  v8 globals ops (``dev.KernelSession._run_persistent``). A kernel cannot write constant memory,
  but a plan's globals ops can.
  A module whose globals cannot be restored that way never shares its loaded copy.
* The device heap and the device runtime keep context state that nothing here resets, so a cubin
  that calls malloc, or any device runtime function but printf and assert, runs isolated.

* Local memory: before each item, a second poison kernel writes 0xFF bytes over its whole frame
  in every warp slot of every SM: a cooperative launch of exactly as many threads as the
  device holds, so every block is resident at once and each warp slot holds one poison warp. On
  the RTX 5070 a later kernel whose frame was no larger than the poison's read only poison,
  whatever the frames, strides and shapes before it, and one with a larger frame read past it. So
  the poison's frame is the smallest of ``LOCAL_SCRUB_SIZES`` that covers every frame of the group
  and the context's default stack (:func:`local_scrub_bytes`), and a kernel that claims more than
  the largest runs alone (:func:`keeps_alone`). Each size is a module of its own, so a group never
  loads a frame larger than the one it launches.
* A compare: an item that names a reference, and the item it names, also run alone unless
  :func:`carries_nothing` proves that neither can read or leave anything, the rule of KernelScope's
  ``serve/run/input_checks.may_share_context``. KernelScope has already proved it when it sends
  ``own_session: false``, so a caller's explicit word skips the listing here.

Registers are not cleared: an edited SASS read of a register it never wrote can see what the last
kernel left there, which compiled code never does, and they did not carry over between launches on
the RTX 5070."""
from __future__ import annotations

import functools
import struct

from rsi_core import nvdisasm
from rsi_core.elf_sections import sections as elf_sections

from .launch_plan import WORKER_MAX_GLOBAL_BYTES, WORKER_MAX_GLOBAL_NAME, WORKER_MAX_GLOBALS

SCRUB_FUNC = "kbox_scrub_shared"
LOCAL_SCRUB_FUNC = "kbox_scrub_local"
#: the frames, per thread, the local poison comes in. The smallest covers the context's default
#: stack (1 KiB), which an alloca or a recursive call uses without a frame record. The largest
#: costs 1.3 to 3.8 ms a launch and reserves 288 MiB of the context's memory for local memory on
#: an RTX 5070, about 1.2 GiB on a B200.
LOCAL_SCRUB_SIZES = (1024, 2048, 4096)
LOCAL_SCRUB_BYTES = LOCAL_SCRUB_SIZES[-1]
#: warp slots fill only with blocks of at least two warps: on the RTX 5070 blocks of one warp
#: reached about 26 of an SM's 48 slots
LOCAL_SCRUB_BLOCK = 128
# The block's window starts with the driver's reserved bytes (.nv.shared.reserved.0) and a
# kernel's own window can begin there on the SM, so the poison runs from shared address 0 to the
# end of the dynamic array, not from the array's start.
_SCRUB_SRC = r"""
extern "C" __global__ void kbox_scrub_shared() {
    extern __shared__ unsigned kbox_scrub_words[];
    unsigned bytes, base;
    asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
    base = (unsigned)__cvta_generic_to_shared(kbox_scrub_words);
    for (unsigned a = threadIdx.x * 4; a < base + bytes; a += blockDim.x * 4)
        asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(a), "r"(0xFFFFFFFFu) : "memory");
}
// LOCAL_BYTES is one of LOCAL_SCRUB_SIZES. A cooperative launch puts every block on the device at
// once, so no warp slot runs two poison warps while another runs none.
extern "C" __global__ void kbox_scrub_local() {
    volatile unsigned frame[LOCAL_BYTES / 4];
    for (int i = 0; i < LOCAL_BYTES / 4; i++) frame[i] = 0xFFFFFFFFu;
}
"""
SCRUB_BLOCK = 1024

# printf's FIFO and an assert's trap hold nothing a later launch can read
_STATELESS_CALLS = frozenset({"vprintf", "__assertfail"})

_SHT_SYMTAB, _SHT_RELA, _SHT_NOBITS, _SHT_REL, _SHN_UNDEF = 2, 4, 8, 9, 0
_SHF_WRITE = 1
# .nv.info records of a function's local memory: (format SVAL, id, size, symbol, bytes)
_EIFMT_SVAL, _EIATTR_FRAME_SIZE, _EIATTR_MIN_STACK_SIZE = 4, 0x11, 0x12
# where a module keeps state a launch can change: .nv.global (NOBITS) and .nv.global.init hold
# __device__ objects, .nv.constant3 the __constant__ ones (CUDA 13.4, sm_90 and sm_120)
_RESET_SECTIONS = (".nv.global", ".nv.global.init", ".nv.constant3")
_STB_GLOBAL, _STB_WEAK = 1, 2
_STT_OBJECT, _STT_FUNC = 1, 2


def _sections(data: bytes) -> list:
    """The section records (rsi_core.elf_sections) in index order; ValueError when the section
    table does not parse."""
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError("not an ELF cubin")
    if not any(data[0x28:0x30]) and not any(data[0x3c:0x3e]):
        return []       # no section table (e_shoff and e_shnum 0): no symbols, so nothing to reset
    secs = elf_sections(data, named=True)
    if any(s.type != 8 and s.offset + s.size > len(data) for s in secs):  # NOBITS has no file bytes
        raise ValueError("a section runs past the end of the cubin")
    return secs


def _symbols(data: bytes, sections: list):
    """``(name, bind, type, shndx, value, size)`` for each symbol of ``.symtab`` (sm_120's
    ``.nv.merc`` mirror names the same objects)."""
    for s in sections:
        if s.type != _SHT_SYMTAB or s.name != ".symtab" or s.link >= len(sections):
            continue
        st = sections[s.link]
        strtab = data[st.offset:st.offset + st.size]
        for at in range(s.offset, s.offset + s.size - 23, 24):
            st_name, info, _other, shndx, value, sym_size = struct.unpack_from("<IBBHQQ", data, at)
            end = strtab.find(b"\x00", st_name)
            if end < 0:
                raise ValueError("unterminated symbol name")
            yield (strtab[st_name:end].decode("utf-8", "replace"), info >> 4, info & 0xF,
                   shndx, value, sym_size)


def runtime_calls(cubin: bytes) -> frozenset:
    """The device runtime functions ``cubin`` calls that keep context state (malloc's heap, a
    device-side launch), i.e. its undefined global functions but printf and assert. ValueError
    when the cubin does not parse."""
    sections = _sections(cubin)
    return frozenset(
        name for name, bind, typ, shndx, _v, _s in _symbols(cubin, sections)
        if shndx == _SHN_UNDEF and typ == _STT_FUNC and bind in (_STB_GLOBAL, _STB_WEAK)
        and name not in _STATELESS_CALLS)


def module_resets(cubin: bytes):
    """Worker globals ops (``launch_plan._resolve_globals``'s form) that put every ``__device__``
    object of ``cubin`` back as the cubin holds it, or None when they cannot: a cubin that does not
    parse, more objects than one launch may name, a name or an image over the worker's limits, or
    data the loader relocates (``__device__ int *p = &x``, whose image holds zeros where the
    loader writes an address)."""
    try:
        sections = _sections(cubin)
        symbols = list(_symbols(cubin, sections))
    except (ValueError, struct.error):
        return None
    for s in sections:
        if s.type in (_SHT_RELA, _SHT_REL) and s.info < len(sections) and sections[s.info].name \
                .removeprefix(".nv.merc") in _RESET_SECTIONS:
            return None
    kinds = {i: s.name for i, s in enumerate(sections) if s.name in _RESET_SECTIONS}
    ops = []
    for name, _bind, typ, shndx, value, size in symbols:
        if typ != _STT_OBJECT or size == 0:
            continue
        if shndx not in kinds:
            if shndx < len(sections) and sections[shndx].name.startswith(".nv.constant"):
                return None     # a __constant__ bank whose bytes nothing here vouches for
            continue
        if not name or len(name.encode()) > WORKER_MAX_GLOBAL_NAME or size > WORKER_MAX_GLOBAL_BYTES:
            return None
        if sections[shndx].type == _SHT_NOBITS:
            ops.append({"name": name, "op": "zero", "nbytes": 0})
            continue
        sec = sections[shndx]
        if value + size > sec.size:
            return None
        image = cubin[sec.offset + value:sec.offset + value + size]
        ops.append({"name": name, "op": "write", "nbytes": len(image), "data": image})
    if len(ops) > WORKER_MAX_GLOBALS:
        return None
    return ops


def shares_globals(cubin: bytes, payload: dict) -> bool:
    """Whether ``payload`` may reuse an earlier item's loaded copy of ``cubin``: its globals reset
    fits beside the most globals ops any launch of the item sends, a plan step or a warm step
    (the worker takes ``WORKER_MAX_GLOBALS`` per launch, and the reset rides whichever launch of
    the module comes first). An item with a background step never gets here, because it runs
    alone (_run_launch._group_key)."""
    ops = module_resets(cubin)
    if ops is None:
        return False
    plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
    steps = [*(plan.get("steps") or ()), *(payload.get("warm_steps") or ())]
    own = max((len(st.get("globals") or ()) for st in steps if isinstance(st, dict)), default=0)
    return len(ops) + own <= WORKER_MAX_GLOBALS


def local_window(cubin: bytes) -> int:
    """The most bytes of local memory one thread of any launch of ``cubin`` can claim from its
    records: the largest ``EIATTR_FRAME_SIZE`` or ``EIATTR_MIN_STACK_SIZE`` of any function. A
    kernel's records already hold its whole call chain (sm_120, CUDA 13.4: a kernel of 256 bytes
    calling one of 512 records 768 for both), so a sum over the functions would count a callee
    twice and add up kernels that never run together. An ``alloca`` or a recursive callee records
    less and lives in the context's default stack, which the smallest poison covers, and an access
    past that stack faults. ValueError when the records do not parse."""
    sections = _sections(cubin)
    info = [sec for sec in sections if sec.name == ".nv.info"]
    if len(info) != 1:
        raise ValueError(f"{len(info)} .nv.info sections")
    data, at, most = cubin[info[0].offset:info[0].offset + info[0].size], 0, 0
    while at < len(data):
        if at + 4 > len(data):
            raise ValueError("a truncated .nv.info record")
        fmt, attr = data[at], data[at + 1]
        if fmt in (1, 2, 3):        # NVAL, BVAL, HVAL: the value is inline
            at += 4
            continue
        if fmt != _EIFMT_SVAL:
            raise ValueError(f"an unknown .nv.info record format {fmt}")
        size, = struct.unpack_from("<H", data, at + 2)
        if at + 4 + size > len(data):
            raise ValueError("a truncated .nv.info record")
        if attr in (_EIATTR_FRAME_SIZE, _EIATTR_MIN_STACK_SIZE):
            if size < 8:
                raise ValueError("a short .nv.info frame record")
            _sym, value = struct.unpack_from("<II", data, at + 4)
            most = max(most, value)
        at += 4 + size
    return most


def _function_records(cubin: bytes) -> dict:
    """``{function name: {attr id: bytes}}`` of the frame and stack records in ``.nv.info``."""
    sections = _sections(cubin)
    names = [name for name, *_rest in _symbols(cubin, sections)]
    info = [sec for sec in sections if sec.name == ".nv.info"]
    if len(info) != 1:
        raise ValueError(f"{len(info)} .nv.info sections")
    data, at, out = cubin[info[0].offset:info[0].offset + info[0].size], 0, {}
    while at + 4 <= len(data):
        fmt, attr = data[at], data[at + 1]
        if fmt != _EIFMT_SVAL:
            at += 4
            continue
        size, = struct.unpack_from("<H", data, at + 2)
        if attr in (_EIATTR_FRAME_SIZE, _EIATTR_MIN_STACK_SIZE) and size >= 8:
            sym, value = struct.unpack_from("<II", data, at + 4)
            if sym >= len(names):
                raise ValueError("a frame record names no symbol")
            out.setdefault(names[sym], {})[attr] = value
        at += 4 + size
    return out


def carries_nothing(cubins, payload: dict) -> bool:
    """Whether every cubin of ``payload`` provably neither leaves nor reads anything in a context,
    the rule of KernelScope's ``input_checks.may_share_context`` without a scrub: no call the cubin
    does not define, no writable module data, no shared memory declared or asked for, no frame, and
    no instruction that reaches local memory (``nvdisasm.reaches_local``), and each launched kernel's
    frame and stack records present and 0. Whatever cannot be read proves nothing."""
    plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
    steps = [*(plan.get("steps") or ()), *(payload.get("warm_steps") or ())]
    if any(not isinstance(st, dict) or st.get("smem") or st.get("background") for st in steps):
        return False
    try:
        for cubin in cubins:
            sections = _sections(cubin)
            if any(bind in (_STB_GLOBAL, _STB_WEAK) and typ == _STT_FUNC and shndx == _SHN_UNDEF
                   for _n, bind, typ, shndx, _v, _s in _symbols(cubin, sections)):
                return False
            for s in sections:
                plain = s.name.removeprefix(".nv.merc")
                if plain.startswith(".nv.shared"):
                    # the driver's reserved block is not the kernel's to read
                    if s.size and not plain.startswith(".nv.shared.reserved."):
                        return False
                elif s.flags & _SHF_WRITE:
                    return False
            if local_window(cubin):
                return False
        # each launched kernel states a frame and a stack of 0, as KernelScope's gate demands:
        # one without a record proves nothing
        for cubin, name in zip(cubins, payload.get("func_names") or ()):
            records = _function_records(cubin).get(name) or {}
            if records.get(_EIATTR_FRAME_SIZE) != 0 or records.get(_EIATTR_MIN_STACK_SIZE) != 0:
                return False
        if len(payload.get("func_names") or ()) != len(cubins):
            return False
        for cubin in cubins:
            if nvdisasm.reaches_local(nvdisasm.disasm(cubin, "-gi", "-hex")):
                return False
    except (ValueError, IndexError, struct.error, nvdisasm.Error, nvdisasm.Unavailable, OSError):
        return False
    return True


def keeps_alone(cubins, payload: dict, *, compared: bool):
    """Why ``payload`` must not join a grouped session, or None. ``compared``: it names a reference
    or another item names it. ``own_session: false`` is the caller's word that it checked."""
    try:
        window = max((local_window(c) for c in cubins), default=0)
    except (ValueError, IndexError, struct.error):
        return "local_window_unread"
    if window > LOCAL_SCRUB_BYTES:
        return "local_window_over_scrub"
    if compared and payload.get("own_session") is None and not carries_nothing(cubins, payload):
        return "reference_pair"
    return None


def local_scrub_bytes(cubins) -> int:
    """The local poison's frame for a group of ``cubins``: the smallest of ``LOCAL_SCRUB_SIZES``
    that covers every one's :func:`local_window`. ValueError when a window does not read or is past
    the largest, which :func:`keeps_alone` keeps out of every group."""
    need = max((local_window(c) for c in cubins), default=0)
    for size in LOCAL_SCRUB_SIZES:
        if need <= size:
            return size
    raise ValueError(f"a local window of {need} bytes is past the poison's {LOCAL_SCRUB_BYTES}")


@functools.lru_cache(maxsize=12)
def scrub_cubin(arch: str, local_bytes: int) -> bytes:
    """The two poison kernels for ``arch`` (``sm_XY``), the local one of ``local_bytes`` (one of
    ``LOCAL_SCRUB_SIZES``), built once per process by NVRTC."""
    if local_bytes not in LOCAL_SCRUB_SIZES:
        raise ValueError(f"no local poison of {local_bytes} bytes")
    from kerneltools.cuda_toolchain import ensure_nvrtc
    from kerneltools.nvrtc_compile import compile_in_process
    ensure_nvrtc()
    from cuda.bindings import nvrtc
    rc, log, code, is_cubin, _ptx = compile_in_process(
        nvrtc, _SCRUB_SRC.encode(), "kbox_scrub.cu",
        [f"--gpu-architecture={arch}".encode(), f"-DLOCAL_BYTES={local_bytes}".encode()])
    if rc != 0 or not is_cubin or not code:
        raise RuntimeError(f"the scrub kernels did not build for {arch}: {log[-400:]}")
    return code


# what a block's window holds before its own shared memory on sm_80 to sm_120
_RESERVED_SHARED = 1024


def device_shape(torch) -> tuple:
    """``(sm_XY, SMs, most dynamic shared memory per block, threads an SM holds)`` of the current
    device. Refuses a device where one such block (and its reserved bytes) would not cover an SM's
    shared memory, or whose SMs no whole number of local poison blocks would fill, since the poison
    would then leave some unwritten."""
    dev = torch.cuda.current_device()
    maj, mnr = torch.cuda.get_device_capability(dev)
    props = torch.cuda.get_device_properties(dev)
    optin, per_sm = int(props.shared_memory_per_block_optin), int(props.shared_memory_per_multiprocessor)
    if optin + _RESERVED_SHARED < per_sm:
        raise RuntimeError(f"one block of {optin} bytes covers {optin + _RESERVED_SHARED} of the "
                           f"{per_sm} bytes of shared memory an SM has")
    threads = int(props.max_threads_per_multi_processor)
    if threads % LOCAL_SCRUB_BLOCK:
        raise RuntimeError(f"blocks of {LOCAL_SCRUB_BLOCK} threads do not fill the {threads} "
                           f"threads an SM holds")
    return f"sm_{maj}{mnr}", int(props.multi_processor_count), optin, threads


def scrub_shared(session, index: int, *, out_specs, n: int, num_sms: int, smem: int) -> None:
    """Poison every SM's shared memory with session kernel ``index`` (``scrub_cubin``), on the
    worker's stream before the item's own launches, without touching its outputs."""
    session._select_kernel(index)
    session._run_persistent(out_specs, n, grid=(num_sms, 1, 1), block=(SCRUB_BLOCK, 1, 1),
                            smem=smem, params=[], sync=True, clear_outputs=False,
                            cooperative=True, want_outputs=False)


def scrub_local(session, index: int, *, out_specs, n: int, num_sms: int, threads: int) -> None:
    """Poison the local memory of every warp slot with session kernel ``index`` (``scrub_cubin``'s
    ``LOCAL_SCRUB_FUNC``), without touching the item's outputs."""
    session._select_kernel(index)
    session._run_persistent(out_specs, n, grid=(num_sms * threads // LOCAL_SCRUB_BLOCK, 1, 1),
                            block=(LOCAL_SCRUB_BLOCK, 1, 1), params=[], sync=True,
                            clear_outputs=False, cooperative=True, want_outputs=False)
