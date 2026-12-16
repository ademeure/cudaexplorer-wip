"""What a carry-over will write, gathered whole before the first write.

A :class:`Plan` holds, per kernel, its own files, its heads and the items it gets, plus the
workspace's shared files. The readers of the old store (``history``, ``runs``, ``authored``) fill
it; ``publish`` writes it. Nothing is written while it is gathered, so a pair the carry-over
cannot read is refused before the destination holds anything.
"""
from __future__ import annotations

import calendar
import dataclasses
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

from .. import items
from ..names import is_reserved_name
from .report import Report

# The publication order: each owner before what it owns (a run before its payloads and its
# captures), and within a kind the old catalog's order, which the views list rows in.
KIND_ORDER = ("version", "thinned", "event", "run", "payload", "capture", "compare", "failed")

# items/heads.py:_KERNEL, the names a heads directory may have
_KERNEL = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}")


def kernel_name_ok(name) -> bool:
    """Whether ``name`` can be a kernel of the item store: a heads directory's name that the data
    dir does not keep for itself (names.RESERVED_NAMES)."""
    return isinstance(name, str) and bool(_KERNEL.fullmatch(name)) and not is_reserved_name(name)


def stamp_ns(stamp) -> Optional[int]:
    """Epoch ns of a ``...Z`` UTC stamp (store/__init__.py:_ts_ns's rule; a zone-less stamp is
    local time), or None."""
    if not isinstance(stamp, str):
        return None
    try:
        if stamp.endswith("Z"):
            t = calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))
        else:
            t = time.mktime(time.strptime(stamp, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None
    return int(t) * 1_000_000_000


def seconds_ns(t) -> Optional[int]:
    """Epoch ns of an epoch-seconds number, or None."""
    if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0:
        return int(t * 1_000_000_000)
    return None


@dataclasses.dataclass
class KernelState:
    """One kernel's part of the plan."""
    files: List[Tuple[str, str, str]] = dataclasses.field(default_factory=list)
    generated: List[Tuple[str, str, bytes | Path]] = dataclasses.field(default_factory=list)
    picker: Optional[dict] = None
    picker_order: int = 0
    meta: Optional[dict] = None
    # alias -> version reference as the old store held it (a content id)
    aliases: Dict[str, str] = dataclasses.field(default_factory=dict)
    ref_config: Dict[str, dict] = dataclasses.field(default_factory=dict)
    actors: Optional[dict] = None
    positions: Optional[dict] = None


class Plan:
    """Everything one carry-over writes; see the module docstring."""

    def __init__(self, report: Report, *, in_place: bool = False):
        self.report = report
        self.in_place = in_place
        self.published = report.pair["from" if in_place else "to"]
        self.kernels: Dict[str, KernelState] = {}
        self.items: Dict[str, List[dict]] = {k: [] for k in KIND_ORDER}
        self._ids: Dict[str, set] = {k: set() for k in KIND_ORDER}
        # (top, rel, source) of the workspace's shared files; top is "data" or "work"
        self.workspace: List[Tuple[str, str, str]] = []
        self.generated: List[Tuple[str, str, bytes | Path]] = []
        # Authored directories, including empty ones that a preserved link can name.
        self.directories: List[Tuple[str, str, str]] = []
        # Link text is captured during planning and checked again before publication.
        self.symlinks: Dict[str, str] = {}
        self.link_targets: Dict[str, str] = {}
        self.seq_next: Optional[int] = None
        # absolute old paths whose bytes went into an item, so no kernel copies them again
        self.taken: set = set()
        # kernels whose name the item store cannot hold, each reported once
        self._refused: set = set()

    def kernel(self, name: str) -> Optional[KernelState]:
        """The plan of kernel ``name``, made on first use; None (reported once) for a name the
        item store cannot hold."""
        if name in self.kernels:
            return self.kernels[name]
        if not kernel_name_ok(name):
            if name not in self._refused:
                self._refused.add(name)
                self.report.skip(f"kernel {name}", "the item store cannot hold a kernel of this name "
                                 "(not a file-safe name, or one the data dir keeps for itself)")
            return None
        self.kernels[name] = KernelState()
        return self.kernels[name]

    def file(self, path: str) -> Path:
        """A file-backed payload copied into the new store, independently of its archive."""
        self.taken.add(os.path.abspath(path))
        return Path(path)

    def item(self, kind: str, iid, meta: dict, *, kernel: Optional[str], where: str,
             owner: Optional[Tuple[str, str]] = None, created_ns: Optional[int] = None,
             role: str = "record", files: Optional[dict] = None) -> bool:
        """Plan one item -> True, or report why not (``where`` names the old record) -> False."""
        try:
            items.check_id(iid)
        except items.ItemError:
            self.report.skip(where, f"its id {iid!r} is not one the item store can hold")
            return False
        if kernel is None and owner is None:
            self.report.skip(where, "it names no kernel")
            return False
        if kernel is not None and self.kernel(kernel) is None:
            self.report.skip(where, f"its kernel {kernel!r} is not carried")
            return False
        if iid in self._ids[kind]:
            self.report.skip(where, f"a second {kind} with id {iid}; the first is carried")
            return False
        self._ids[kind].add(iid)
        rec = {"kind": kind, "id": iid, "meta": meta, "kernel": kernel, "owner": owner,
               "role": role, "files": dict(files or {})}
        if created_ns is not None:
            rec["created_ns"] = int(created_ns)
        self.items[kind].append(rec)
        return True

    def has(self, kind: str, iid: str) -> bool:
        return iid in self._ids[kind]
