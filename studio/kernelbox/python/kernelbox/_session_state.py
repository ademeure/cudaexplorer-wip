"""Explicit collaborator state objects owned by ``KernelSession``."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Optional

from ._kernel_time import note_queue_emptied
from ._worker_ipc import _SenderCache


class _StateSlot:
    """Lazy-initialized slot on a session or standalone mixin instance."""

    def __init__(self, attr: str, factory):
        self.attr = attr
        self.factory = factory

    def __get__(self, inst, owner=None):
        if inst is None:
            return self
        state = inst.__dict__.get(self.attr)
        if state is None:
            state = self.factory()
            inst.__dict__[self.attr] = state
        return state

    def __set__(self, inst, value):
        inst.__dict__[self.attr] = value


class _StateAttr:
    """Forward a legacy flat session attribute to a field on a state collaborator."""

    def __init__(self, slot: str, name: str):
        self.slot = slot
        self.name = name

    def __get__(self, inst, owner=None):
        if inst is None:
            return self
        return getattr(getattr(inst, self.slot), self.name)

    def __set__(self, inst, value):
        setattr(getattr(inst, self.slot), self.name, value)


def bind_state(cls, slot: str, attrs: dict[str, str]) -> None:
    """Attach forwarding descriptors for ``attrs`` (``{legacy_attr: field_name}``) to ``cls``."""
    for legacy, target in attrs.items():
        setattr(cls, legacy, _StateAttr(slot, target))


@dataclass
class _WorkerTransport:
    """Worker process handle, Unix socket, queued IPC batches, sender cache, and runtime hooks."""

    worker_proc: Any = None
    worker_sock_path: Optional[str] = None
    worker_fits_path: Optional[str] = None
    worker_caps: Optional[int] = None
    last_worker_spawn_s: Optional[float] = None
    worker_stdout_tail: Any = None
    sock: Any = None
    send_queue: bytearray = field(default_factory=bytearray)
    recv_queue: list = field(default_factory=list)
    sender_cache: Any = field(default_factory=_SenderCache)
    last_cubin_hash: Optional[int] = None
    last_func_name: Optional[bytes] = None
    timeout: float = 0.0
    hang_hook: Any = None
    worker_pool: Any = None
    worker_sanitizer: Any = None
    worker_coredump: Any = None
    profile_ncu: Any = None
    exec_side: Any = None
    exec_side_started: bool = False
    worker_stderr_seen: str = ""
    respawn_times: list = field(default_factory=list)
    undead_proc: Any = None
    poisoned: Optional[str] = None
    atexit_stop_worker: Any = None
    wire_seq: int = 0
    wire_tape: Any = None
    wire_tape_seq0: int = 0
    tape_step: Any = None
    launch_ms: float = 0.0
    cooperative_launch_count: int = 0
    launch_recorder: Any = None
    kernel_time: Any = None
    owns_lifecycle: bool = False

    def invalidate_cache(self) -> None:
        self.sender_cache.clear()
        self.last_cubin_hash = None
        self.last_func_name = None

    def reset(self) -> None:
        """Clear worker process metadata and cached IPC state."""
        self.worker_proc = None
        self.worker_sock_path = None
        self.worker_fits_path = None
        self.worker_caps = None
        self.last_worker_spawn_s = None
        self.invalidate_cache()

    def close_connection(self, session) -> None:
        self.send_queue.clear()
        self.recv_queue.clear()
        note_queue_emptied(session)
        if self.sock is not None:
            with contextlib.suppress(Exception):
                self.sock.close()
            self.sock = None


def reset_transport(session) -> None:
    """Reset worker transport state on either a full KernelSession or a legacy fake."""
    transport = getattr(session, "_transport", None)
    if transport is not None:
        transport.reset()
        return
    session._worker_proc = None
    session._worker_sock_path = None
    session._worker_fits_path = None
    session._worker_caps = None
    session._last_worker_spawn_s = None
    session._invalidate_worker_cache()


def reset_arenas(session, *, crossed_workers: bool = False) -> None:
    """Reset arena geometry and readiness on either a full KernelSession or a legacy fake."""
    arena_state = getattr(session, "_arena_state", None)
    if arena_state is not None:
        arena_state.reset_arenas(crossed_workers=crossed_workers)
        return
    session._worker_arenas_ready = False
    session._vmm_chunks = []
    if crossed_workers:
        session._arenas_crossed_workers = False
        session._vmm_chunk_size = 0
    session._input_arena_size = 0
    session._output_arena_size = 0
    session._side_arena_sizes = (0, 0, 0, 0)
    session._arena_domains = (None,) * 6
    session._pending_append_slots = ()
    session._pending_replace_slots = ()


@dataclass
class _ArenaState:
    """VMM parent arenas, placed locality allocations, persistent binding, and output cache."""

    worker_arenas_ready: bool = False
    vmm_device: Any = None
    vmm_granularity: int = 0
    vmm_chunks: list = field(default_factory=list)   # [(handle, size, ptr) | None, ...]
    arenas_crossed_workers: bool = False   # kept across a worker switch: never pooled
    vmm_chunk_size: int = 0
    input_arena_size: int = 0
    output_arena_size: int = 0
    # the side slab arenas (s0_in, s0_out, s1_in, s1_out) and each of the six arenas' domain and floor
    side_arena_sizes: tuple = (0, 0, 0, 0)
    arena_domains: tuple = (None,) * 6
    arena_min_sizes: tuple = (0,) * 6
    # side slots allocated in place for a worker that already maps in/out, sent as one ARENA_APPEND
    pending_append_slots: tuple = ()
    # side slots allocated in place for replacement/append via ARENA_REPLACE, plus old replaced
    # slabs held until the worker acknowledges ARENA_REPLACE, RELEASE, or full ARENA_SETUP
    pending_replace_slots: tuple = ()
    replaced_pending_free: list = field(default_factory=list)
    # placed buffers: stripe buffers keep per-buffer LocalBuffers freed after an acknowledged
    # rebind, while side0/side1/any pack into the side slab arenas
    buffer_places: Any = None
    placed_bufs: dict = field(default_factory=dict)
    placed_pending_free: list = field(default_factory=list)
    placed_name_order: tuple = ()
    slab_placed_meta: dict = field(default_factory=dict)
    persistent_setup: bool = False
    persistent_scratch_mib: int = 0
    persistent_num_inputs: int = 0
    persistent_num_outputs: int = 0
    persistent_input_ptrs: tuple = ()
    pending_copybacks: list = field(default_factory=list)
    worker_vas: tuple = ()
    input_offsets: tuple = ()
    input_sizes: tuple = ()
    output_offsets: tuple = ()
    output_sizes: tuple = ()
    scratch_va: int = 0
    bound_placed_names: bytes = b""
    cached_out_tensors: Any = None
    cached_out_specs: Any = None
    run_n: int = 0
    last_global_reads: dict = field(default_factory=dict)

    def clear_output_cache(self) -> None:
        self.cached_out_tensors = None
        self.cached_out_specs = None

    def reset_arenas(self, *, crossed_workers: bool = False) -> None:
        """Reset VMM arena chunk geometry and readiness flags."""
        self.worker_arenas_ready = False
        self.vmm_chunks = []
        if crossed_workers:
            self.arenas_crossed_workers = False
            self.vmm_chunk_size = 0
        self.input_arena_size = 0
        self.output_arena_size = 0
        self.side_arena_sizes = (0, 0, 0, 0)
        self.arena_domains = (None,) * 6
        self.pending_append_slots = ()
        self.pending_replace_slots = ()

    def invalidate_persistent(self) -> None:
        self.persistent_setup = False
        self.persistent_scratch_mib = 0
        self.persistent_num_inputs = 0
        self.persistent_num_outputs = 0
        self.persistent_input_ptrs = ()
        self.pending_copybacks = []
        self.worker_vas = ()
        self.input_offsets = ()
        self.input_sizes = ()
        self.output_offsets = ()
        self.output_sizes = ()
        self.scratch_va = 0
        self.bound_placed_names = b""
        self.slab_placed_meta = {}
        self.clear_output_cache()


@dataclass
class _KernelTable:
    """Per-kernel entries, active selection, and session compile/launch configuration."""

    entries: list = field(default_factory=list)
    active_kernel_index: int = 0
    kernel_handles: tuple = ()
    math_flags: Any = None
    user_scratch_mib: int = 0
    prebuilt_cubin_hook: Any = None
    raw_outputs: Any = 1
    gpu_count: int = 1
    replicate_pending: bool = False
    module_resets: Any = None


WORKER_STATE_ATTRS = {
    "_worker_proc": "worker_proc",
    "_worker_sock_path": "worker_sock_path",
    "_worker_fits_path": "worker_fits_path",
    "_worker_caps": "worker_caps",
    "_last_worker_spawn_s": "last_worker_spawn_s",
    "_worker_stdout_tail": "worker_stdout_tail",
    "_sock": "sock",
    "_send_queue": "send_queue",
    "_recv_queue": "recv_queue",
    "_sender_cache": "sender_cache",
    "_last_cubin_hash": "last_cubin_hash",
    "_last_func_name": "last_func_name",
    "_timeout": "timeout",
    "_hang_hook": "hang_hook",
    "_worker_pool": "worker_pool",
    "_worker_sanitizer": "worker_sanitizer",
    "_worker_coredump": "worker_coredump",
    "_profile_ncu": "profile_ncu",
    "_exec_side": "exec_side",
    "_exec_side_started": "exec_side_started",
    "_worker_stderr_seen": "worker_stderr_seen",
    "_respawn_times": "respawn_times",
    "_undead_proc": "undead_proc",
    "_poisoned": "poisoned",
    "_atexit_stop_worker": "atexit_stop_worker",
    "_wire_seq": "wire_seq",
    "_wire_tape": "wire_tape",
    "_wire_tape_seq0": "wire_tape_seq0",
    "_tape_step": "tape_step",
    "_launch_ms": "launch_ms",
    "_cooperative_launch_count": "cooperative_launch_count",
    "_launch_recorder": "launch_recorder",
    "_kernel_time": "kernel_time",
}

ARENA_STATE_ATTRS = {
    "_worker_arenas_ready": "worker_arenas_ready",
    "_vmm_device": "vmm_device",
    "_vmm_granularity": "vmm_granularity",
    "_vmm_chunks": "vmm_chunks",
    "_arenas_crossed_workers": "arenas_crossed_workers",
    "_vmm_chunk_size": "vmm_chunk_size",
    "_input_arena_size": "input_arena_size",
    "_output_arena_size": "output_arena_size",
    "_side_arena_sizes": "side_arena_sizes",
    "_arena_domains": "arena_domains",
    "_arena_min_sizes": "arena_min_sizes",
    "_pending_append_slots": "pending_append_slots",
    "_pending_replace_slots": "pending_replace_slots",
    "_replaced_pending_free": "replaced_pending_free",
    "_buffer_places": "buffer_places",
    "_placed_bufs": "placed_bufs",
    "_placed_pending_free": "placed_pending_free",
    "_placed_name_order": "placed_name_order",
    "_slab_placed_meta": "slab_placed_meta",
    "_persistent_setup": "persistent_setup",
    "_persistent_scratch_mib": "persistent_scratch_mib",
    "_persistent_num_inputs": "persistent_num_inputs",
    "_persistent_num_outputs": "persistent_num_outputs",
    "_persistent_input_ptrs": "persistent_input_ptrs",
    "_pending_copybacks": "pending_copybacks",
    "_worker_vas": "worker_vas",
    "_input_offsets": "input_offsets",
    "_input_sizes": "input_sizes",
    "_output_offsets": "output_offsets",
    "_output_sizes": "output_sizes",
    "_scratch_va": "scratch_va",
    "_bound_placed_names": "bound_placed_names",
    "_cached_out_tensors": "cached_out_tensors",
    "_cached_out_specs": "cached_out_specs",
    "_run_n": "run_n",
    "_last_global_reads": "last_global_reads",
}

KERNEL_TABLE_ATTRS = {
    "_entries": "entries",
    "_active_kernel_index": "active_kernel_index",
    "_kernel_handles": "kernel_handles",
    "_math_flags": "math_flags",
    "_user_scratch_mib": "user_scratch_mib",
    "_prebuilt_cubin_hook": "prebuilt_cubin_hook",
    "_raw_outputs": "raw_outputs",
    "_gpu_count": "gpu_count",
    "_replicate_pending": "replicate_pending",
    "_module_resets": "module_resets",
}
