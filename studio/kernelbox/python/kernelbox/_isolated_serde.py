"""Planner metadata and framing (little-endian uint64 length, UTF-8 JSON). Only geometry crosses
the planner boundary; frame sizes are capped before their bodies are read."""
from __future__ import annotations

import json
import struct

from ._worker_ipc import _receive_exact




class IsolatedKernelModeError(RuntimeError):
    """Raised when the isolated kernel_mode planner fails."""


def tensor_metadata(tensors, out_specs=None):
    """Input geometry (shape, stride, dtype) and planned outputs as flat (dtype,
    numel), without shipping tensors."""
    input_meta = []
    for t in tensors:
        input_meta.append({
            "dtype": str(t.dtype),
            "shape": list(t.shape),
            "stride": list(t.stride()),
            "numel": int(t.numel()),
            "element_size": int(t.element_size()),
        })

    output_meta = []
    if out_specs is not None:
        for dt, n in out_specs:
            elem_size = int(dt.itemsize)
            output_meta.append({
                "dtype": str(dt),
                "shape": [int(n)],
                "stride": [1],
                "numel": int(n),
                "element_size": elem_size,
            })
    return input_meta, output_meta


def _send_json(sock, payload):
    data = json.dumps(payload).encode("utf-8")
    sock.sendall(struct.pack("<Q", len(data)))
    sock.sendall(data)


def _recv_exact(sock, nbytes):
    # Empty or negative reads are no-ops; planner reads never inherit preemption.
    if nbytes <= 0:
        return b""
    return _receive_exact(sock, nbytes, disconnected=IsolatedKernelModeError,
                          message="isolated planner disconnected", preallocate=False)


# Defense in depth on a localhost socket: a corrupt child must not exhaust the parent's RAM.
_MAX_JSON_BYTES = 64 * 1024 * 1024


def _recv_json(sock):
    size = struct.unpack("<Q", _recv_exact(sock, 8))[0]
    if size > _MAX_JSON_BYTES:
        raise IsolatedKernelModeError(
            f"isolated planner IPC: received oversize size-header "
            f"{size} bytes (max {_MAX_JSON_BYTES}). Likely "
            "corrupted protocol or wrong endian.")
    return json.loads(_recv_exact(sock, size).decode("utf-8"))


def _serialize_ptr(ptr):
    """Back-compat alias of ``_ser_param`` for a pointer."""
    return {
        "ptr": ptr.kind,
        "idx": ptr.index,  # launch_plan rejects "index"
        "offset": ptr.offset,
        "value": int(ptr),
    }


def _deserialize_steps(serialized_steps, session):
    """Resolve the unified submit_plan/submit_cubin wire through launch_plan."""
    from .launch_plan import resolve_concrete_steps
    return resolve_concrete_steps(serialized_steps, session)


def _kernel_descriptors(session):
    descs = []
    for i, entry in enumerate(session._entries):
        descs.append({
            "index": i,
            "func_name": session._entry_func_name(i),
            "kind": "triton" if entry["triton_mode"] else "cuda",
            "default_grid": entry["default_grid"],
            "default_block": entry["default_block"],
            "default_smem": entry["default_smem"],
        })
    return descs
