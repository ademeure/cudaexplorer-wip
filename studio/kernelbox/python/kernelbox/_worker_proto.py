"""The KernelBox worker daemon's wire protocol: request codes and flags, the
packed config and layout records, the version handshake and the dtype codes."""
from __future__ import annotations

import struct
import weakref

import torch

from .launch_plan import (
    WORKER_MAX_BUFFERS as _MAX_BUFS_PLAN, WORKER_MAX_GLOBAL_BYTES as _WORKER_MAX_GLOBAL_BYTES_PLAN,
    WORKER_MAX_GLOBAL_NAME as _WORKER_MAX_GLOBAL_NAME_PLAN, WORKER_MAX_GLOBALS as _WORKER_MAX_GLOBALS_PLAN,
)
from ._worker_proto_gen import (  # noqa: F401
    _ARENA_COUNT, _ARENA_IN, _ARENA_OUT, _ARENA_S0_IN, _ARENA_S0_OUT, _ARENA_S1_IN, _ARENA_S1_OUT,
    _L2_FLUSH_CLEAN, _L2_FLUSH_CLEAN_ONLY, _L2_FLUSH_CLEAR_OUTPUTS, _L2_FLUSH_EVICT,
    _L2_FLUSH_POISON_OUTPUTS, _MAX_BUFS, _SIDE_ARENA_COUNT, _WORKER_BUF_OFFSET_MASK,
    _WORKER_BUF_PLACED_BIT, _WORKER_BUF_SIDE_0, _WORKER_BUF_SIDE_1, _WORKER_BUF_SIDE_MASK,
    _WORKER_BUF_SIDE_NONE, _WORKER_BUF_SIDE_SHIFT, _WORKER_CAP_ARENA_APPEND,
    _WORKER_CAP_ARENA_REPLACE, _WORKER_CAP_BATCH_SCM_RIGHTS, _WORKER_CAP_EMBEDDED_L2_FATBIN,
    _WORKER_CAP_LAUNCH_ATTRS, _WORKER_CAP_SMEM_CARVEOUT, _WORKER_CAP_SOCKETPAIR_FD,
    _WORKER_FLAG_ARENA_APPEND, _WORKER_FLAG_ARENA_REPLACE,
    _WORKER_FLAG_BACKGROUND, _WORKER_FLAG_COOPERATIVE, _WORKER_FLAG_GLOBALS,
    _WORKER_FLAG_KERNEL_PARAMS, _WORKER_FLAG_KERNEL_TIME, _WORKER_FLAG_NO_EVENTS,
    _WORKER_FLAG_NO_HEALTH, _WORKER_FLAG_NO_MEMSET, _WORKER_FLAG_NO_SYNC,
    _WORKER_FLAG_PASS_SCRATCH, _WORKER_FLAG_POISON_CLEAR, _WORKER_FLAG_REPLICATE,
    _WORKER_FLAG_SYNC, _WORKER_FLAG_TIME_LAUNCH, _WORKER_GLOBAL_READ, _WORKER_GLOBAL_WRITE,
    _WORKER_GLOBAL_ZERO, _WORKER_HELLO_MAGIC, _WORKER_MAX_EVENT_POOL, _WORKER_MAX_GLOBAL_BYTES,
    _WORKER_MAX_GLOBAL_NAME, _WORKER_MAX_GLOBALS, _WORKER_MAX_KERNEL_PARAMS, _WORKER_MAX_PLACED,
    _WORKER_MAX_PLACED_FDS, _WORKER_MAX_REPLICA_READ, _WORKER_PROTOCOL_VERSION,
    _WORKER_REQ_ARENA_SETUP, _WORKER_REQ_BIND_LAYOUT, _WORKER_REQ_DRAIN_EVENTS,
    _WORKER_REQ_END_TIMING, _WORKER_REQ_L2_FLUSH, _WORKER_REQ_LAUNCH_ATTRS, _WORKER_REQ_LOAD,
    _WORKER_REQ_NOOP, _WORKER_REQ_PHASED, _WORKER_REQ_PROFILE_START, _WORKER_REQ_PROFILE_STOP,
    _WORKER_REQ_READ_REPLICA, _WORKER_REQ_RELEASE, _WORKER_REQ_RUN, _WORKER_REQ_START_TIMING,
    _WORKER_REQ_STOP_BACKGROUND, _WORKER_REQ_SYNC, _WORKER_SERVER_HELLO_LEN,
    _WORKER_SERVER_HELLO_MAX_LEN, _WORKER_SHUTDOWN_N, _WORKER_ARENA_NAME_LEN,
    WORKER_STATUS_LAUNCH_ATTRS, WORKER_STATUS_PAGEABLE_ACCESS, WORKER_STATUS_TIMEOUT,
)
assert _MAX_BUFS == _MAX_BUFS_PLAN
assert _WORKER_MAX_GLOBALS == _WORKER_MAX_GLOBALS_PLAN
assert _WORKER_MAX_GLOBAL_NAME == _WORKER_MAX_GLOBAL_NAME_PLAN
assert _WORKER_MAX_GLOBAL_BYTES == _WORKER_MAX_GLOBAL_BYTES_PLAN


# The worker uses only memset width and element size, so int32 may alias uint32.
_DTYPE_CODE = {
    torch.int32: 0,     # DTYPE_UINT32
    torch.float32: 1,   # DTYPE_FLOAT32
    torch.float16: 2,   # DTYPE_FLOAT16
    torch.float64: 3,   # DTYPE_FLOAT64
    torch.bfloat16: 4,  # DTYPE_BFLOAT16
    torch.int8: 5,      # DTYPE_INT8
    torch.uint8: 6,     # DTYPE_UINT8
    torch.int16: 7,     # DTYPE_INT16
    torch.int64: 8,     # DTYPE_INT64
    torch.bool: 9,      # DTYPE_BOOL
}


_DTYPE_ELEM_SIZE = {0: 4, 1: 4, 2: 2, 3: 8, 4: 2, 5: 1, 6: 1, 7: 2, 8: 8, 9: 1}


def _dtype_elem_size(dt):
    """Refuse dtypes with no wire code: a float32 fallback could overlap larger arena slots."""
    code = _DTYPE_CODE.get(dt)
    if code is None:
        raise ValueError(
            f"dtype {dt} has no kernelbox wire code; it cannot be sized "
            f"or sent to the worker. Supported: "
            f"{sorted(str(d) for d in _DTYPE_CODE)}")
    return _DTYPE_ELEM_SIZE[code]


# worker_config_t, field for field (kbox_protocol.h); a layout change bumps
# WORKER_PROTOCOL_VERSION on both sides.
#   0: dtype           uint32  (DTYPE_UINT32=0, FLOAT32=1, FLOAT16=2, FLOAT64=3)
#   1: n               uint32  element count (0xDEAD = shutdown sentinel)
#   2: is_cubin        uint32  1=cubin, 0=PTX
#   3: func_name_len   uint32  bytes of function name following this struct
#   4: kernel_data_len uint32  bytes of kernel binary following func name
#   5: num_inputs      uint32
#   6: num_outputs     uint32
#   7: timeout_ms      uint32  0=default
#   8-10: grid[3]      uint32  (0,0,0 = let worker auto-compute)
#  11-13: block[3]     uint32  (0,0,0 = let worker use defaults)
#  14: smem_bytes      uint32
#  15-17: _reserved[3] uint32  (must be 0)
#  18: request_type    uint32  WORKER_REQ_ARENA_SETUP/RUN/RELEASE/...
#  19: flags           uint32  WORKER_FLAG_* bitmask
#  20: param_buffer_len uint32 if >0, param buffer follows func_name+cubin in RUN
#  21: scratch_mib     uint32  scratch buffer size in MiB (0 = L2 flush only)
#  22: scratch_zero_offset uint32 byte offset from scratch_ptr to start zeroing
#  23: scratch_zero_bytes  uint32 number of bytes to zero before launch (0 = skip)
#  24: chunk_size      size_t  (uint64) VMM chunk size in bytes
_WORKER_CONFIG_FMT = '<24IQ'


assert struct.calcsize(_WORKER_CONFIG_FMT) == 104, \
    "worker_config_t layout mismatch — update kbox_protocol.h"


def _pack_worker_cfg(request_type, *, dtype=0, n=0, is_cubin=0,
                     func_name_len=0, kernel_data_len=0, num_inputs=0,
                     num_outputs=0, timeout_ms=0, grid=(0, 0, 0),
                     block=(0, 0, 0), smem=0, reserved=(0, 0, 0), flags=0,
                     param_buffer_len=0, scratch_mib=0,
                     scratch_zero_offset=0, scratch_zero_bytes=0,
                     chunk_size=0):
    return struct.pack(_WORKER_CONFIG_FMT, dtype, n, is_cubin, func_name_len,
                       kernel_data_len, num_inputs, num_outputs, timeout_ms,
                       *grid, *block, smem, *reserved, request_type, flags,
                       param_buffer_len, scratch_mib, scratch_zero_offset,
                       scratch_zero_bytes, chunk_size)


def _replicate_cfg(config):
    """Mark a recorded RUN for refreshed replicas without changing its other fields."""
    fields = list(struct.unpack(_WORKER_CONFIG_FMT, config))
    fields[19] |= _WORKER_FLAG_REPLICATE
    return struct.pack(_WORKER_CONFIG_FMT, *fields)


# Peers refuse mismatched protocol versions before any request; constants live in _worker_proto_gen.
_WORKER_HELLO_FMT = '<II'            # client sends [magic, version]
_WORKER_SERVER_HELLO_FMT = '<IIIIQ'  # server returns [magic, version, status, hello_len, caps64]
_worker_caps = weakref.WeakKeyDictionary()


def worker_caps(sock) -> int:
    """The 64-bit capability bitmask the worker at ``sock`` sent in its hello, else 0."""
    if sock is None:
        return 0
    try:
        return _worker_caps.get(sock, 0)
    except TypeError:
        return 0


assert struct.calcsize(_WORKER_HELLO_FMT) == 8
assert struct.calcsize(_WORKER_SERVER_HELLO_FMT) == _WORKER_SERVER_HELLO_LEN == 24


def _recv_hello_exact(sock, need: int) -> bytes:
    raw = b""
    while len(raw) < need:
        chunk = sock.recv(need - len(raw))
        if not chunk:
            raise WorkerProtocolMismatchError(
                "kbox worker disconnected before completing the version "
                "handshake — likely a stale worker built without the "
                f"v{_WORKER_PROTOCOL_VERSION} handshake support. "
                "Rebuild the local worker (`make -C studio/kernelbox tools`) and retry.")
        raw += chunk
    return raw


# A release swap can pair this parent with a worker built before protocol 22, and such a
# pair runs the old way and never fails. Protocol 22 kept every request, struct,
# flag and limit of 21 and grew only the hello. _worker_spawn starts such a worker on a socket path and
# records the path here, and a connection to it gets the v21 hello and the v21 capability word.
_WORKER_PROTOCOL_V21 = 21
_V21_SOCK_PATHS: set = set()
# a protocol bump decides again whether this bridge holds (kbox_protocol.h, VERSION 22)
assert _WORKER_PROTOCOL_VERSION == 22, "protocol bump: decide whether the v21 bridge still holds"


def _peer_path(sock):
    """The socket path ``sock`` is connected to, or None (a socketpair, or no peer)."""
    try:
        peer = sock.getpeername()
    except (OSError, AttributeError):
        return None
    return peer if isinstance(peer, str) and peer else None


def _handshake_v21(sock) -> int:
    """The protocol-21 hello with a v21 worker -> its capability word (ARENA_APPEND, ARENA_REPLACE)."""
    sock.sendall(struct.pack(_WORKER_HELLO_FMT, _WORKER_HELLO_MAGIC, _WORKER_PROTOCOL_V21))
    magic, server_ver, status, caps = struct.unpack("<IIII", _recv_hello_exact(sock, 16))
    if magic != _WORKER_HELLO_MAGIC or status != 0 or server_ver != _WORKER_PROTOCOL_V21:
        raise WorkerProtocolMismatchError(
            f"kbox worker protocol version mismatch — python={_WORKER_PROTOCOL_VERSION} "
            f"(speaking {_WORKER_PROTOCOL_V21} to a worker built before {_WORKER_PROTOCOL_VERSION}), "
            f"worker={server_ver}, status={status}, magic=0x{magic:08x}. Rebuild the local worker "
            "(`make -C studio/kernelbox tools`) so both sides reach the same WORKER_PROTOCOL_VERSION constant.")
    caps &= _WORKER_CAP_ARENA_APPEND | _WORKER_CAP_ARENA_REPLACE
    _worker_caps[sock] = caps
    return caps


def _handshake(sock) -> int:
    """Refuse a magic or version mismatch before any request, naming both versions, and return 64-bit caps."""
    if _peer_path(sock) in _V21_SOCK_PATHS:
        return _handshake_v21(sock)
    sock.sendall(struct.pack(_WORKER_HELLO_FMT, _WORKER_HELLO_MAGIC, _WORKER_PROTOCOL_VERSION))
    magic, server_ver, status = struct.unpack("<III", _recv_hello_exact(sock, 12))
    if magic != _WORKER_HELLO_MAGIC:
        raise WorkerProtocolMismatchError(
            f"kbox worker handshake: bad magic 0x{magic:08x} "
            f"(expected 0x{_WORKER_HELLO_MAGIC:08x}). The peer is not "
            "a kbox worker — kill any stray process holding the socket "
            "path and retry.")
    if server_ver <= 21:
        _recv_hello_exact(sock, 4)
        raise WorkerProtocolMismatchError(
            f"kbox worker protocol version mismatch — "
            f"python={_WORKER_PROTOCOL_VERSION}, worker={server_ver}, "
            f"status={status}. Rebuild the local worker "
            "(`make -C studio/kernelbox tools`) so both sides reach the same "
            "WORKER_PROTOCOL_VERSION constant.")
    (hello_len,) = struct.unpack("<I", _recv_hello_exact(sock, 4))
    if hello_len < _WORKER_SERVER_HELLO_LEN or hello_len > _WORKER_SERVER_HELLO_MAX_LEN:
        raise WorkerProtocolMismatchError(
            f"kbox worker handshake: invalid server hello length {hello_len} "
            f"(expected {_WORKER_SERVER_HELLO_LEN}..{_WORKER_SERVER_HELLO_MAX_LEN}).")
    rest = _recv_hello_exact(sock, hello_len - 16)
    (caps,) = struct.unpack("<Q", rest[:8])
    if status != 0 or server_ver != _WORKER_PROTOCOL_VERSION:
        raise WorkerProtocolMismatchError(
            f"kbox worker protocol version mismatch — "
            f"python={_WORKER_PROTOCOL_VERSION}, worker={server_ver}, "
            f"status={status}. Rebuild the local worker "
            "(`make -C studio/kernelbox tools`) so both sides reach the same "
            "WORKER_PROTOCOL_VERSION constant.")
    _worker_caps[sock] = caps
    return caps


class NoCudaDeviceError(RuntimeError):
    """This host cannot run a kernel locally; the text says why."""


def require_cuda_device() -> None:
    """Raise NoCudaDeviceError naming the real cause: a CPU-only torch
    build, or no NVIDIA driver/GPU (the old text blamed torch either way)."""
    if torch.cuda.is_available():
        return
    if torch.version.cuda is None:
        raise NoCudaDeviceError(
            "this torch has no CUDA build (torch.version.cuda is None); "
            "install a CUDA build of PyTorch")
    raise NoCudaDeviceError(
        "no NVIDIA driver or GPU on this host, so kernels cannot run "
        "locally; run them remotely through the KernelBox MCP "
        "(see run_cubin in docs/clients.md)")


class WorkerProtocolMismatchError(RuntimeError):
    """The C worker's wire-protocol version differs: rebuild it (`make -C studio/kernelbox tools`)."""


_WORKER_REQUEST_NAMES = {value: name.removeprefix("_WORKER_REQ_")
                         for name, value in globals().copy().items()
                         if name.startswith("_WORKER_REQ_")}


def _worker_request_name(config):
    """Name the request in an emitted config; a batch has no single proven request."""
    if config is None:
        return "BATCH"
    try:
        request = struct.unpack(_WORKER_CONFIG_FMT, config)[18]
    except (struct.error, TypeError):
        return "UNKNOWN"
    return _WORKER_REQUEST_NAMES.get(request, "UNKNOWN")


def _pack_names(names, what):
    """The worker's name table entries: each name NUL-padded to _WORKER_ARENA_NAME_LEN bytes; ``what``
    names the kind in the refusal of a name that does not fit."""
    blob = b""
    for name in names:
        encoded = name.encode()
        if len(encoded) >= _WORKER_ARENA_NAME_LEN:
            raise ValueError(f"{what} name too long: {name!r}")
        blob += encoded.ljust(_WORKER_ARENA_NAME_LEN, b"\0")
    return blob


_ARENA_ALIGN = 256

_WORKER_SETUP_LAYOUT_FMT = '<' + 'Q' * (_ARENA_COUNT + 4 * _MAX_BUFS)


assert struct.calcsize(_WORKER_SETUP_LAYOUT_FMT) == 560, \
    "worker_setup_layout_t layout mismatch — update kbox_protocol.h"


def _arena_slot(kind: str, side: int | None) -> int:
    """Arena slot index (0..5) for ``kind`` ('in'/'input' or 'out'/'output') and ``side``."""
    is_output = 1 if kind in ("output", "out") else 0
    if side is None:
        return is_output
    if side not in (0, 1):
        raise ValueError(f"side must be None, 0 or 1, got {side!r}")
    return 2 + int(side) * 2 + is_output


def _arena_slot_domain(slot: int) -> int | None:
    """Locality domain (0 or 1) for a side arena slot, or None for unplaced arenas."""
    if slot in (_ARENA_S0_IN, _ARENA_S0_OUT):
        return 0
    if slot in (_ARENA_S1_IN, _ARENA_S1_OUT):
        return 1
    return None


def _encode_arena_offset(byte_offset: int, side: int | None = None) -> int:
    """Encode a buffer's side selector (None, 0, or 1) and byte offset for the wire layout."""
    off = int(byte_offset)
    if off < 0 or off > _WORKER_BUF_OFFSET_MASK:
        raise ValueError(f"arena offset out of range: {off}")
    if side is None:
        return off
    if side not in (0, 1):
        raise ValueError(f"side must be None, 0 or 1, got {side!r}")
    side_code = _WORKER_BUF_SIDE_0 if side == 0 else _WORKER_BUF_SIDE_1
    return (side_code << _WORKER_BUF_SIDE_SHIFT) | off


def _decode_arena_offset(off: int, is_output: bool) -> tuple[int, int]:
    """Decode a non-placed layout offset into ``(arena_slot, byte_offset)``."""
    off = int(off)
    if off & _WORKER_BUF_PLACED_BIT:
        raise ValueError("cannot decode a WORKER_BUF_PLACED_BIT offset as an arena slot")
    side_code = (off & _WORKER_BUF_SIDE_MASK) >> _WORKER_BUF_SIDE_SHIFT
    if side_code > _WORKER_BUF_SIDE_1:
        raise ValueError(f"invalid arena side code {side_code} in offset {off:#x}")
    slot = int(side_code) * 2 + (1 if is_output else 0)
    return slot, off & _WORKER_BUF_OFFSET_MASK


_WORKER_GLOBAL_OPS = {
    "zero": _WORKER_GLOBAL_ZERO,
    "write": _WORKER_GLOBAL_WRITE,
    "read": _WORKER_GLOBAL_READ,
}


def _pack_globals_block(ops):
    """The v8 globals block for one RUN -> ``(block_bytes, read_total,
    read_names)``; the reply carries ``read_total`` bytes in name order."""
    if not ops:
        return b"", 0, []
    if len(ops) > _WORKER_MAX_GLOBALS:
        raise ValueError(f"at most {_WORKER_MAX_GLOBALS} module globals per launch")
    out = bytearray(struct.pack("<I", len(ops)))
    read_total, read_names = 0, []
    for g in ops:
        name = str(g["name"]).encode("utf-8")
        if not name or len(name) > _WORKER_MAX_GLOBAL_NAME:
            raise ValueError(f"global name {g.get('name')!r}: 1..{_WORKER_MAX_GLOBAL_NAME} bytes")
        op = _WORKER_GLOBAL_OPS.get(g.get("op"))
        if op is None:
            raise ValueError(f"global {g['name']!r}: op must be zero, write or read")
        data = g.get("data") or b""
        nbytes = int(g.get("nbytes", len(data)))
        if op == 1 and nbytes != len(data):
            raise ValueError(f"global {g['name']!r}: write nbytes {nbytes} != {len(data)} data bytes")
        if nbytes < 0 or nbytes > _WORKER_MAX_GLOBAL_BYTES:
            raise ValueError(f"global {g['name']!r}: nbytes {nbytes} outside 0..{_WORKER_MAX_GLOBAL_BYTES}")
        out += struct.pack("<III", len(name), op, nbytes) + name
        if op == 1:
            out += data
        elif op == 2:
            read_total += nbytes
            read_names.append((g["name"], nbytes))
    return bytes(out), read_total, read_names


def _split_global_reads(read_bytes, read_names):
    """{name: bytes} from one reply's concatenated module-global reads, in request order."""
    off, reads = 0, {}
    for name, nb in read_names:
        reads[name] = bytes(read_bytes[off:off + nb])
        off += nb
    return reads


# ---- v11: LOAD (kbox_protocol.h, WORKER_REQ_LOAD) ------------------------------------------------

_WORKER_LOAD_MAX_FUNCS = 32


# the worker's cap on func_name_len (WORKER_MAX_FUNC_NAME_LEN): a LOAD name table past it is refused
# as an oversized request, which ends the worker
_WORKER_MAX_FUNC_NAME_LEN = 4096


# a function's state after LOAD, indexed by the uint32 the reply carries for it (WORKER_LOAD_*)
_WORKER_LOAD_STATES = ("unloaded", "loaded", "missing", "load_failed")


def _name_bytes(name, what):
    raw = name.encode("utf-8") if isinstance(name, str) else bytes(name)
    if not raw or b"\0" in raw or len(raw) > _PHASED_MAX_NAME:
        raise ValueError(f"{what} name {name!r}: 1 to {_PHASED_MAX_NAME} bytes, with no NUL")
    return raw


def _pack_load_request(cubin, names, *, timeout_ms=0):
    """``(config, extra_data)`` of one LOAD: the config, then the name table (each name and one NUL)
    and the cubin."""
    names = list(names)
    if not 1 <= len(names) <= _WORKER_LOAD_MAX_FUNCS:
        raise ValueError(f"LOAD takes 1 to {_WORKER_LOAD_MAX_FUNCS} function names, "
                         f"not {len(names)}")
    table = b"".join(_name_bytes(name, "LOAD function") + b"\0" for name in names)
    if len(table) > _WORKER_MAX_FUNC_NAME_LEN:
        raise ValueError(f"LOAD's name table is {len(table)} bytes; the worker takes at most "
                         f"{_WORKER_MAX_FUNC_NAME_LEN}")
    cubin = bytes(cubin)
    if not cubin:
        raise ValueError("LOAD needs the cubin's bytes")
    cfg = _pack_worker_cfg(_WORKER_REQ_LOAD, n=len(names), is_cubin=1, func_name_len=len(table),
                           kernel_data_len=len(cubin), timeout_ms=timeout_ms)
    return cfg, [table, cubin]


def _parse_load_states(raw, names):
    """``{name: state}`` from LOAD's per-function reply words (a state of
    :data:`_WORKER_LOAD_STATES`, or ``"unknown:<n>"``)."""
    names = list(names)
    words = struct.unpack(f"<{len(names)}I", raw)
    return {name if isinstance(name, str) else bytes(name).decode("utf-8", "replace"):
            (_WORKER_LOAD_STATES[w] if w < len(_WORKER_LOAD_STATES) else f"unknown:{w}")
            for name, w in zip(names, words)}


# ---- v11: PHASED (kbox_protocol.h, WORKER_REQ_PHASED) --------------------------------------------
# The request's structs, the reply's records and their parsers. Formats mirror the C structs field
# for field; the C side pins each size with a _Static_assert and these asserts pin the same sizes.

_PHASED_MAX_STEPS = 256
_PHASED_MAX_INTERVALS = 2000
_PHASED_MAX_MARKERS = 32
# the worker's caps on what a client may ask (WORKER_PHASED_MAX_PILOT_NS, _IDLE_NS, _LAUNCH_CALLS)
_PHASED_MAX_PILOT_NS = 10_000_000_000
_PHASED_MAX_IDLE_NS = 60_000_000_000
_PHASED_MAX_LAUNCH_CALLS = 1_000_000_000
# a function name's bytes, as RUN takes them (WORKER_MAX_FUNC_NAME_LEN): long CUTLASS names fit.
# LOAD's name table, NULs included, is held to the same 4096 bytes.
_PHASED_MAX_NAME = 4096
_PHASED_IDLE_WORDS = 32
_PHASED_SAMPLED_QUERIES = 1 << 0
# the dev stall (WORKER_PHASED_DEV_STALL): a dev server's test hook for §13.2's controls
_PHASED_DEV_STALL = 1 << 1
_PHASED_STALL_MODES = {"before": 1, "after_wait": 2}
_PHASED_MAX_STALL_NS = 10_000_000_000
# side markers (WORKER_PHASED_SIDE_MARKERS): a dev server's boundary timer, M5b's A/B arm. The
# measured phase's boundary events are timing-disabled, and a high-priority side stream's
# kbox_marker writes each boundary's %globaltimer; FINAL appends one _PHASED_SIDE_FMT per boundary
_PHASED_SIDE_MARKERS = 1 << 2
_PHASED_STEP_FLAGS = (_WORKER_FLAG_NO_MEMSET | _WORKER_FLAG_POISON_CLEAR | _WORKER_FLAG_COOPERATIVE
                      | _WORKER_FLAG_KERNEL_PARAMS | _WORKER_FLAG_PASS_SCRATCH)

_PHASED_REC_PROGRESS = 1
_PHASED_REC_FINAL = 2
_PHASED_REC_ERROR = 3
_PHASED_REC_RESET_DONE = 4

# the largest record a conformant worker writes is a FINAL of about 140 KB, about 190 KB with side
# markers; past this the stream is not framed the way this module reads it
_PHASED_MAX_RECORD_BYTES = 1 << 20

_PHASED_ERROR_REASONS = {1: "request", 2: "not_bound", 3: "cache", 4: "step", 5: "marker",
                         6: "resource", 7: "launch", 8: "stream", 9: "timeout"}

_PHASED_NONE = 0xFFFFFFFF

_PHASED_HEADER_FMT = '<6IQ'
_PHASED_IDLE_FMT = '<Q8IQQ2I'
_PHASED_STALL_FMT = '<4Q2I'
_PHASED_STEP_FMT = '<Q14I'
_PHASED_RECORD_FMT = '<II'
_PHASED_COUNTERS_FMT = '6Qq10Qq'
_PHASED_PROGRESS_FMT = '<Q' + _PHASED_COUNTERS_FMT + '2I'
# the start gap, then the dev stall's echo, then the handover as measured, follow the counters
_PHASED_FINAL_TAIL_FMT = 'Q2I5Qq5Q2I'
_PHASED_FINAL_FMT = '<12I8Q' + _PHASED_COUNTERS_FMT + _PHASED_FINAL_TAIL_FMT
_PHASED_BOUNDARY_FMT = '<ffQQ'
_PHASED_MARKER_FMT = '<5Q'
_PHASED_CALL_FMT = '<QQ'
_PHASED_TRAILING_FMT = '<QQ'
_PHASED_ERROR_FMT = '<i3IQ2I96s'
_PHASED_RESET_DONE_FMT = '<2I'
_PHASED_SIDE_FMT = '<QQ2I'

for _fmt, _size in ((_PHASED_HEADER_FMT, 32), (_PHASED_IDLE_FMT, 64), (_PHASED_STEP_FMT, 64),
                    (_PHASED_STALL_FMT, 40),
                    (_PHASED_RECORD_FMT, 8), ('<' + _PHASED_COUNTERS_FMT, 144),
                    (_PHASED_PROGRESS_FMT, 160), (_PHASED_FINAL_FMT, 368),
                    (_PHASED_BOUNDARY_FMT, 24), (_PHASED_MARKER_FMT, 40), (_PHASED_CALL_FMT, 16),
                    (_PHASED_TRAILING_FMT, 16), (_PHASED_ERROR_FMT, 128),
                    (_PHASED_RESET_DONE_FMT, 8), (_PHASED_SIDE_FMT, 24)):
    assert struct.calcsize(_fmt) == _size, f"{_fmt} layout mismatch — update kbox_protocol.h"
del _fmt, _size

_PHASED_COUNTER_NAMES = (
    "launches_issued", "launches_complete", "queries", "drains", "possible_drains",
    "lead_checks", "min_lead", "trailing_records", "trailing_skipped", "trailing_seen",
    "launch_calls", "longest_call_ns", "records", "longest_record_gap_ns", "prestart_calls",
    "longest_prestart_call_ns", "long_calls_busy", "max_lead")


class PhasedReplyError(RuntimeError):
    """A PHASED reply that is not framed as kbox_protocol.h describes: the stream cannot be read
    further, so the caller stops the worker."""


def _u32(what, value, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"PHASED {what} must be an int from {low} to {high}, not {value!r}")
    return value


def _dims(what, dims):
    dims = tuple(dims)
    if len(dims) != 3:
        raise ValueError(f"PHASED {what} needs 3 dimensions, not {dims!r}")
    return tuple(_u32(what, d, 0, 0xFFFFFFFF) for d in dims)


def _pack_phased_idle(*, func_hash=0, func_name=None, mode=0, grid=(0, 0, 0), block=(0, 0, 0),
                      dur_ns=0, win_ns=0, sink=0):
    """``(struct, name)`` of PHASED's idle kernel, kerneltools.gpu_state's ``kbox_gpu_state`` with
    its mode, length, clock window and sink key; no ``func_name`` means no idle kernel."""
    if func_name is None:
        return struct.pack(_PHASED_IDLE_FMT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), b""
    name = _name_bytes(func_name, "idle kernel")
    return struct.pack(_PHASED_IDLE_FMT, func_hash, len(name), _u32("idle mode", mode, 1, 0xFFFFFFFF),
                       *_dims("idle grid", grid), *_dims("idle block", block),
                       _u32("idle dur_ns", dur_ns, 1, _PHASED_MAX_IDLE_NS),
                       _u32("idle win_ns", win_ns, 0, (1 << 64) - 1),
                       _u32("idle sink", sink, 0, 0xFFFFFFFF), 0), name


def _pack_phased_step(*, func_hash, func_name, params=b"", grid=(0, 0, 0), block=(0, 0, 0),
                      smem=0, flags=0, n=0, scratch_zero_offset=0, scratch_zero_bytes=0):
    """``(struct, name and parameter buffer)`` of one PHASED step, the fields a RUN carries;
    ``flags`` takes only :data:`_PHASED_STEP_FLAGS`."""
    if flags & ~_PHASED_STEP_FLAGS:
        raise ValueError(f"PHASED step flags 0x{flags:x} carry bits a phased launch cannot honour "
                         f"(allowed: 0x{_PHASED_STEP_FLAGS:x})")
    name = _name_bytes(func_name, "step function")
    params = bytes(params)
    return struct.pack(_PHASED_STEP_FMT, _u32("step func_hash", func_hash, 1, (1 << 64) - 1),
                       len(name), len(params), *_dims("step grid", grid),
                       *_dims("step block", block), _u32("step smem", smem, 0, 0xFFFFFFFF), flags,
                       _u32("step n", n, 0, 0xFFFFFFFF),
                       _u32("scratch_zero_offset", scratch_zero_offset, 0, 0xFFFFFFFF),
                       _u32("scratch_zero_bytes", scratch_zero_bytes, 0, 0xFFFFFFFF), 0), name + params


def _pack_phased_stall(*, at_launch, stall_ns, mode="before", lead_x=0, max_ns=0, wait_ns=0):
    """The dev stall's struct (WORKER_PHASED_DEV_STALL): the launching thread sleeps
    ``stall_ns`` once, just before plan launch ``at_launch`` (mode "before") or right after the
    first launch call at or past it that lasted ``wait_ns`` or longer ("after_wait"); with
    ``lead_x`` it lasts at least ``lead_x`` x the lead x the pilot's time per launch, at most
    ``max_ns``."""
    if mode not in _PHASED_STALL_MODES:
        raise ValueError(f"PHASED stall mode must be one of {sorted(_PHASED_STALL_MODES)}, "
                         f"not {mode!r}")
    return struct.pack(_PHASED_STALL_FMT, _u32("stall at_launch", at_launch, 0, (1 << 64) - 1),
                       _u32("stall_ns", stall_ns, 0, _PHASED_MAX_STALL_NS),
                       _u32("stall max_ns", max_ns, 0, _PHASED_MAX_STALL_NS),
                       _u32("stall wait_ns", wait_ns, 0, _PHASED_MAX_PILOT_NS),
                       _PHASED_STALL_MODES[mode], _u32("stall lead_x", lead_x, 0, 1000))


def _pack_phased_request(steps, *, intervals, launches_per_interval, trailing_every, markers,
                         pilot_ns, sampled_queries=False, idle=None, stall=None,
                         side_markers=False):
    """The PHASED payload (param_buffer_len bytes after the config): the header, the idle struct,
    the dev stall's struct when there is one, every step struct, the idle name, then each step's
    name and parameters. ``steps`` are :func:`_pack_phased_step` results, ``idle`` a
    :func:`_pack_phased_idle` result or None and ``stall`` a :func:`_pack_phased_stall` result
    or None. ``side_markers`` sets WORKER_PHASED_SIDE_MARKERS, a dev server's boundary timer."""
    steps = list(steps)
    calls = intervals * launches_per_interval * len(steps) \
        if all(isinstance(v, int) for v in (intervals, launches_per_interval)) else 0
    if calls > _PHASED_MAX_LAUNCH_CALLS:
        raise ValueError(f"PHASED would make {calls} launch calls (M x N x steps); the worker "
                         f"takes at most {_PHASED_MAX_LAUNCH_CALLS}")
    header = struct.pack(
        _PHASED_HEADER_FMT, _u32("step count", len(steps), 1, _PHASED_MAX_STEPS),
        _u32("intervals", intervals, 1, _PHASED_MAX_INTERVALS),
        _u32("launches_per_interval", launches_per_interval, 1, 0xFFFFFFFF),
        _u32("trailing_every", trailing_every, 1, 0xFFFFFFFF),
        _u32("markers", markers, 0, _PHASED_MAX_MARKERS),
        (_PHASED_SAMPLED_QUERIES if sampled_queries else 0)
        | (_PHASED_DEV_STALL if stall is not None else 0)
        | (_PHASED_SIDE_MARKERS if side_markers else 0),
        _u32("pilot_ns", pilot_ns, 0, _PHASED_MAX_PILOT_NS))
    idle_struct, idle_name = idle if idle is not None else _pack_phased_idle()
    return b"".join([header, idle_struct, stall or b"", *(s for s, _ in steps), idle_name,
                     *(t for _, t in steps)])


def _phased_record_header(raw):
    """``(type, length)`` of one reply record; a type or length outside the protocol raises
    :class:`PhasedReplyError`."""
    rtype, length = struct.unpack(_PHASED_RECORD_FMT, raw)
    if rtype not in (_PHASED_REC_PROGRESS, _PHASED_REC_FINAL, _PHASED_REC_ERROR,
                     _PHASED_REC_RESET_DONE):
        raise PhasedReplyError(f"PHASED reply record of unknown type {rtype} ({length} bytes)")
    if length > _PHASED_MAX_RECORD_BYTES:
        raise PhasedReplyError(f"PHASED reply record of {length} bytes, past the "
                               f"{_PHASED_MAX_RECORD_BYTES}-byte limit")
    return rtype, length


def _phased_counters(values):
    out = dict(zip(_PHASED_COUNTER_NAMES, values))
    if out["min_lead"] < 0:
        out["min_lead"] = None          # no lead check yet
    if out["max_lead"] < 0:
        out["max_lead"] = None
    return out


def _finite(x):
    return None if x != x else float(x)   # NaN: the driver could not answer


def _phased_boundaries(body, offset, count, first):
    size = struct.calcsize(_PHASED_BOUNDARY_FMT)
    out = []
    for i in range(count):
        iv, an, issued, seen = struct.unpack_from(_PHASED_BOUNDARY_FMT, body, offset + i * size)
        out.append({"index": first + i, "interval_ms": _finite(iv), "anchor_ms": _finite(an),
                    "issued_ns": issued, "seen_ns": seen})
    return out


def _phased_expect(body, need, what):
    if len(body) != need:
        raise PhasedReplyError(f"PHASED {what} record is {len(body)} bytes, its counts say {need}")


def _parse_phased_progress(body):
    """A PROGRESS record -> ``{host_ns, counters, boundaries: [{index, interval_ms, anchor_ms,
    issued_ns, seen_ns}]}``."""
    base = struct.calcsize(_PHASED_PROGRESS_FMT)
    if len(body) < base:
        raise PhasedReplyError(f"PHASED PROGRESS record is {len(body)} bytes, under {base}")
    vals = struct.unpack_from(_PHASED_PROGRESS_FMT, body)
    first, count = vals[-2], vals[-1]
    _phased_expect(body, base + count * struct.calcsize(_PHASED_BOUNDARY_FMT), "PROGRESS")
    return {"host_ns": vals[0], "counters": _phased_counters(vals[1:-2]),
            "boundaries": _phased_boundaries(body, base, count, first)}


def _parse_phased_final(body):
    """A FINAL record -> the dict ``_phased_run`` returns: the request echoed, the host times, the
    counters, the idle record's words, the markers, every boundary, and the drain, long-call and
    trailing completion times (see kbox_protocol.h). ``boundary`` names the boundary timer the
    worker ran, "event" or "side_marker", and ``side`` is None or, with side markers, one
    ``{globaltimer_ns, issued_ns, late}`` per boundary: the %globaltimer its marker wrote, when the
    side stream's wait was issued, and whether the boundary's event had already completed by
    then (the marker then ran as it was issued, not as the boundary passed)."""
    base = struct.calcsize(_PHASED_FINAL_FMT)
    if len(body) < base:
        raise PhasedReplyError(f"PHASED FINAL record is {len(body)} bytes, under {base}")
    v = struct.unpack_from(_PHASED_FINAL_FMT, body)
    (intervals, per_interval, n_steps, k, markers, flags, has_idle, n_bound, n_drain, n_possible,
     n_trailing, stride) = v[:12]
    (pilot_ns, long_call_ns, request_ns, anchor_ns, start_seen_ns, loop_end_ns, drain_end_ns,
     longest_launch) = v[12:20]
    side_on = bool(flags & _PHASED_SIDE_MARKERS)
    sizes = [_PHASED_IDLE_WORDS * 4, 2 * markers * struct.calcsize(_PHASED_MARKER_FMT),
             n_bound * struct.calcsize(_PHASED_BOUNDARY_FMT), n_drain * 8,
             n_possible * struct.calcsize(_PHASED_CALL_FMT),
             n_trailing * struct.calcsize(_PHASED_TRAILING_FMT),
             n_bound * struct.calcsize(_PHASED_SIDE_FMT) if side_on else 0]
    _phased_expect(body, base + sum(sizes), "FINAL")
    if n_bound != intervals + 1:
        raise PhasedReplyError(f"PHASED FINAL has {n_bound} boundaries for {intervals} intervals")
    issued = v[20 + _PHASED_COUNTER_NAMES.index("launches_issued")]
    if issued != intervals * per_interval:
        # every FINAL follows the whole loop, so anything else is a misframed record
        raise PhasedReplyError(f"PHASED FINAL counts {issued} launches issued for {intervals} "
                               f"intervals of {per_interval}")
    off = base
    idle_words = list(struct.unpack_from(f"<{_PHASED_IDLE_WORDS}I", body, off))
    off += sizes[0]
    msize = struct.calcsize(_PHASED_MARKER_FMT)
    marks = []
    for i in range(2 * markers):
        lb, la, sb, sa, gt = struct.unpack_from(_PHASED_MARKER_FMT, body, off + i * msize)
        marks.append({"launch_before_ns": lb, "launch_after_ns": la, "sync_before_ns": sb,
                      "sync_after_ns": sa, "globaltimer_ns": gt})
    off += sizes[1]
    boundaries = _phased_boundaries(body, off, n_bound, 0)
    off += sizes[2]
    drains = list(struct.unpack_from(f"<{n_drain}Q", body, off))
    off += sizes[3]
    possible = [dict(zip(("host_ns", "call_ns"), struct.unpack_from(_PHASED_CALL_FMT, body, off + 16 * i)))
                for i in range(n_possible)]
    off += sizes[4]
    trailing = [list(struct.unpack_from(_PHASED_TRAILING_FMT, body, off + 16 * i))
                for i in range(n_trailing)]
    off += sizes[5]
    side = None
    if side_on:
        side = []
        for i in range(n_bound):
            gt, issued, done, _reserved = struct.unpack_from(_PHASED_SIDE_FMT, body, off + 24 * i)
            side.append({"globaltimer_ns": gt, "issued_ns": issued, "late": bool(done)})
    return {
        "intervals": intervals, "launches_per_interval": per_interval, "steps": n_steps,
        "trailing_every": k, "markers": markers,
        "query_mode": "sampled_queries" if flags & _PHASED_SAMPLED_QUERIES else "every_launch",
        "boundary": "side_marker" if side_on else "event", "side": side,
        "idle": bool(has_idle), "pilot_ns": pilot_ns, "long_call_ns": long_call_ns,
        "request_ns": request_ns, "anchor_issued_ns": anchor_ns, "start_seen_ns": start_seen_ns,
        "loop_end_ns": loop_end_ns, "drain_end_ns": drain_end_ns,
        "longest_call_launch": longest_launch,
        "counters": _phased_counters(v[20:20 + len(_PHASED_COUNTER_NAMES)]),
        **_phased_final_tail(v[20 + len(_PHASED_COUNTER_NAMES):], flags),
        "idle_record": idle_words, "markers_open": marks[:markers],
        "markers_close": marks[markers:], "boundaries": boundaries, "drain_ns": drains,
        "possible_drains": possible,
        "trailing": {"stride": stride, "columns": ["launches_complete", "seen_ns"],
                     "rows": trailing},
    }


def _phased_final_tail(v, flags):
    """FINAL's start gap, the dev stall's echo (None when the request asked no stall) and the
    handover as measured: the query that proved the start gap, a possible start gap, and the
    start event's record (the query before it, whether the idle kernel was still running then,
    and when the record call returned)."""
    (gap_bound, gap, fired, launch, t0, took, asked, prev_call, lead, gap_query, pgap_t0,
     pgap_call, rec_query, rec_end, pgap, idle_pending) = v
    stall = None
    if flags & _PHASED_DEV_STALL:
        stall = {"fired": bool(fired), "launch": launch if fired else None,
                 "t0_ns": t0 if fired else None, "ns": took if fired else None,
                 "asked_ns": asked if fired else None,
                 "prev_call_ns": prev_call if fired else None,
                 "lead": None if not fired or lead < 0 else lead}
    return {"start_gap": bool(gap), "start_gap_bound_ns": gap_bound if gap else None,
            "start_gap_query_ns": gap_query if gap else None,
            "possible_start_gap": ({"host_ns": pgap_t0, "call_ns": pgap_call} if pgap
                                   else None),
            "start_record": {"query_ns": rec_query, "end_ns": rec_end,
                             "idle_pending": bool(idle_pending)},
            "stall": stall}


def _parse_phased_error(body):
    """An ERROR record -> ``{reason, reason_code, cuda_status, step, interval, launch,
    context_reset, reset_ms, message}``; ``step`` and ``interval`` are None when the failure names
    none. The worker writes ERROR before its context reset, so ``reset_ms`` is None here: the
    RESET_DONE record that follows a reset (:func:`_parse_phased_reset_done`) gives it."""
    _phased_expect(body, struct.calcsize(_PHASED_ERROR_FMT), "ERROR")
    cuda, reason, step, interval, launch, reset, _reserved, msg = struct.unpack(
        _PHASED_ERROR_FMT, body)
    name = _PHASED_ERROR_REASONS.get(reason, f"unknown:{reason}")
    return {"reason": name, "reason_code": reason,
            "cuda_status": cuda, "step": None if step == _PHASED_NONE else step,
            "interval": None if interval == _PHASED_NONE else interval, "launch": launch,
            "context_reset": bool(reset), "reset_ms": None,
            "message": msg.split(b"\0", 1)[0].decode("utf-8", "replace")}


def _parse_phased_reset_done(body):
    """A RESET_DONE record, which follows an ERROR with a context reset once that reset has
    ended -> ``{ok, reset_ms}``; ``ok`` False means the reset failed and the worker exits."""
    _phased_expect(body, struct.calcsize(_PHASED_RESET_DONE_FMT), "RESET_DONE")
    ok, reset_us = struct.unpack(_PHASED_RESET_DONE_FMT, body)
    return {"ok": bool(ok), "reset_ms": reset_us / 1e3}
