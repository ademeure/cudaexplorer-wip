"""Process-wide EngineRegistry and per-session EditContext for kerneltools.sassedit."""
from __future__ import annotations

import collections
import os
import threading
from pathlib import Path
from typing import Optional

_SESSION_LOCKS = (
    "input_walks_lock",
    "call_graphs_lock",
    "reuse_ports_lock",
    "file_lock",
    "report_lock",
    "upstream_refs_lock",
    "prewarm_lock",
    "pool_key_lock",
    "content_sha_lock",
)


class EngineRegistry:
    """Immutable facade over process-global ISA, schema, and external tool resolution.

    Process-global schema parses and decode routers live behind ``forksafe.fresh`` locks in
    ``tools``, while tool path discovery delegates to ``rsi_core.paths``. Keeping this facade
    stateless lets every EditContext and Session share ISA machinery without leaking request
    bytes across contexts or forks.
    """

    __slots__ = ()

    def locate_nv_root(self, require_freeform: bool = False) -> Path:
        from kerneltools.sassedit import tools as _tools
        return _tools.locate_nv_root(require_freeform=require_freeform)

    def locate_cuda_edit(self) -> Path:
        from kerneltools.sassedit import tools as _tools
        return _tools.locate_cuda_edit()

    def locate_cuobjdump(self) -> Path:
        from kerneltools.sassedit import tools as _tools
        return _tools.locate_cuobjdump()

    def sm_from_cubin(self, path: Path) -> int | None:
        from kerneltools.sassedit import tools as _tools
        return _tools._sm_from_cubin(path)

    def load_nv(self, *, require_freeform: bool = False, schema_path: Path | None = None):
        from kerneltools.sassedit import tools as _tools
        return _tools._load_nv(require_freeform=require_freeform, schema_path=schema_path)

    def decode_order(self, sd, schema: dict) -> tuple[dict, str]:
        from kerneltools.sassedit import tools as _tools
        return _tools._decode_order(sd, schema)

    def router_for_schema(self, schema: dict, synthlib) -> object:
        from kerneltools.sassedit import tools as _tools
        return _tools._router_for_schema(schema, synthlib)

    def assembler_for_schema_path(self, path) -> object:
        from kerneltools.sassedit import cubin as _cubin
        return _cubin.assembler_for_schema_path(path)


DEFAULT_REGISTRY = EngineRegistry()


class EditContext:
    """Per-session caches and locks isolated from process-wide EngineRegistry singletons."""

    def __init__(self, registry: EngineRegistry = DEFAULT_REGISTRY) -> None:
        self.registry = registry
        self.nv_roots: dict = {}
        self.pipe_roots: dict = {}
        self.pipe_catalogs: dict = {}
        self.schema_roots: dict = {}
        self.timing_resolvers: dict = {}
        self.identity_memo: dict = {}
        self.law_rows: dict = {}
        self.timing_memo: dict = {}
        self.fence_tests: dict = {}
        self.input_walks: dict = {}
        self.input_walks_lock = threading.Lock()
        self.call_graphs: dict = {}
        self.call_graphs_lock = threading.Lock()
        self.timing_index: dict = {}
        self.nv_loads: dict = {}
        self.routers: dict = {}
        self.assemblers_by_schema_id: dict = {}
        self.schema_paths: dict = {}
        self.schema_stats: dict = {}
        self.assemblers: dict = {}
        self.schema_idents: dict = {}
        self.jsonl: dict = {}
        self.text_programs: dict = {}
        self.decoded_programs: dict = {}
        self.decoded_words: dict = {}
        self.decode_last: dict = {}
        self.rendered_rows: dict = {}
        self.assembled_words: dict = {}
        self.provenance_ok: dict = {}

        self.file_lock = threading.Lock()
        self.file_stat_keys: dict = {}
        self.file_bytes: "collections.OrderedDict[str, bytes]" = collections.OrderedDict()
        self.derived: "collections.OrderedDict[tuple, object]" = collections.OrderedDict()
        self.gated: "collections.OrderedDict[str, list]" = collections.OrderedDict()
        self.pc_relative_ops: set = set()
        self.words_stuck_until: float = 0.0

        self.reuse_ports: dict = {}
        self.reuse_ports_lock = threading.Lock()
        self.reuse_unchanged: set = set()
        self.reuse_sections: dict = {}

        self.cuobjdump_elf: dict = {}
        self.indirect_targets: dict = {}
        self.plain_offset_lists: dict = {}
        self.dump_input_cubins: dict = {}
        self.raw_cubin_inspect: dict = {}
        self.raw_cubin_kernels: dict = {}
        self.dump_replay_lock = threading.Lock()
        self.dump_replay_root = None
        self.dump_replay_slots: dict = {}
        self.dump_replay_lost: list = []

        self.report_lock = threading.Lock()
        self.workflow_script_report: Optional[dict] = None
        self.workflow_script_report_refs: Optional[tuple] = None
        self.dependency_reports: Optional[dict] = {}
        self.provenance_code_maps: dict = {}
        self.lock_check_current: Optional[dict] = None
        self.upstream_refs: dict = {}
        self.upstream_refs_lock = threading.Lock()

        self.prewarming: set = set()
        self.prewarm_lock = threading.Lock()
        self.sass_rw: object = None

        self.pool_env_names: Optional[tuple] = None
        self.pool_held: set = set()
        self.pool_key_memo: Optional[tuple] = None
        self.pool_listing: dict = {}
        self.pool_key_lock = threading.Lock()
        self.content_sha: dict = {}
        self.content_sha_loaded = False
        self.content_sha_dirty = False
        self.content_sha_used: dict = {}
        self.content_sha_left: dict = {}
        self.content_sha_lock = threading.Lock()

    def _reinit_locks_after_fork(self) -> None:
        """Reset all per-context locks in a forked child so no lock held by another parent thread deadlocks."""
        for attr in _SESSION_LOCKS:
            setattr(self, attr, threading.Lock())
        self._drop_inherited_dump_replays()

    def _drop_inherited_dump_replays(self) -> None:
        """In a fork child: forget the parent's replay root and slots so the child makes its own."""
        self.dump_replay_lock = threading.Lock()
        root = self.dump_replay_root
        if root is None or getattr(root, "owner_pid", None) == os.getpid():
            return
        self.dump_replay_root = None
        self.dump_replay_slots = {}
        self.dump_replay_lost = []
        if not hasattr(root, "owner_pid"):
            fin = getattr(root, "_finalizer", None)
            if fin is not None:
                fin.detach()
