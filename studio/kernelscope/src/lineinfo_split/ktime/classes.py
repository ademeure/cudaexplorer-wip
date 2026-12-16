"""ktime point classes: what a point waits on (docs/KTIME_PLAN.md D2.2).

A point's kind is its site's shape; its classes are what the warp waits for, from the producer
attribution (a join of two producer classes carries both), so a caller can time "every global
load and every barrier". The vocabulary is :data:`model.POINT_CLASSES`: global-load,
shared-load, constant-load, local-load, texture, mma (incl. wgmma sync bars), mbarrier,
barsync, branch (a region point where a branch lands), store and other.

The per-arch catalogue (``schemas/<arch>/pipes.json``) decides the texture, tensor and barrier
families. No table knows a load's memory space, so that is the ISA's own grammar
(``LD<space>`` / ``ST<space>``: G, S, L, C, TM), as is the barrier family. Without a catalogue
texture and tensor read as ``other``, and the plan says so.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from typing import Any, Dict, Optional, Sequence

from rsi_core import identity

from .model import NAMED_KINDS, POINT_CLASSES, Point

__all__ = ["POINT_CLASSES", "class_table", "root_class", "point_classes",
           "branch_rows"]

# ``LD<space>`` / ``ST<space>`` / ``ATOM`` / ``RED``, optionally uniform; REDUX is a warp
# reduction, not memory.
_MEM_RE = re.compile(r"^U?(LD|ST|ATOM|RED)(?!UX)([A-Z]*)$")
# Special-register reads: S2R / S2UR / CS2R / CS2UR.
_SREG_RE = re.compile(r"^C?S2U?R$")
_SPACE = {"G": "global-load", "S": "shared-load", "L": "local-load",
          "C": "constant-load"}

# arch -> ((the catalogue's path, its sha256 or None), its table): a rewrite is read again
_TABLES: Dict[str, tuple] = {}


def class_table(arch: Optional[str]) -> Dict[str, Any]:
    """The arch's opcode catalogue (root -> {pipe, category}); empty without one or without the
    stall checkout (the caller then falls back to latency classes and says so)."""
    key = arch or ""
    try:
        from .plan import stall_modules
        ad = stall_modules("analyze_deps")["analyze_deps"]
        path = ad._default_pipes(arch)
        # Only the arch's own catalogue counts (the fallback chain ends at sm_103a's), tested on
        # the canonical spelling _default_pipes resolved (a raw alias never matched).
        canon = ad.sass_rw.ARCH_ALIAS.get(str(arch), str(arch)) if arch else ""
        own = bool(arch) and os.sep + canon + os.sep in path
        sig = sha = None
        if own:
            # by content, through identity's digest memo: one stat while the file holds
            with contextlib.suppress(FileNotFoundError):
                sig, sha = identity.stat_digest(path)
        stamp = (path, sha)
        hit = _TABLES.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        table: Dict[str, Any] = {}
        if sha is not None:
            with open(path) as f:
                raw = json.load(f)
            table = {k: v for k, v in raw.items()
                     if not k.startswith("_") and isinstance(v, dict)}
            if identity.file_sig(path) != sig:
                return table             # rewritten during the read: not kept
    except Exception:  # noqa: BLE001
        return {}                        # not kept: the next call reads it again
    _TABLES[key] = (stamp, table)
    return table


def root_class(root: str, table: Dict[str, Any]) -> str:
    """One producer root's class: mbarrier and special registers first, then the catalogue's
    tensor, texture and TMA categories, the memory-space grammar, barriers, else ``other``."""
    if not root:
        return "other"
    if root in ("SYNCS", "USYNCS", "ARRIVES"):
        return "mbarrier"
    if root == "WARPGROUP":
        # The wgmma pipeline sync: no tensor category in the catalogue, and its spelling has BAR.
        return "mma"
    if _SREG_RE.match(root):
        return "other"
    ent = table.get(root) or {}
    cat = str(ent.get("category") or "")
    pipe = str(ent.get("pipe") or "")
    if cat.startswith("Tensor Memory Access") or root.startswith(("UTMA", "UBLK")):
        # A TMA row moves global memory (filed under the tensor pipe, so tested first).
        return "store" if "STG" in root else "global-load"
    if "MMA" in root or pipe == "pipe_tensor" or cat.startswith("Tensor core"):
        return "mma"
    if pipe == "pipe_tex" or cat.startswith("Texture"):
        return "texture"
    m = _MEM_RE.match(root)
    if m:
        op, rest = m.group(1), m.group(2)
        if op != "LD":
            return "store"
        if rest.startswith("TM"):
            return "mma"  # LDTM: tensor memory
        # LDGSTS, LDGMC and LDGDEPBAR start with G: global loads.
        return _SPACE.get(rest[:1], "global-load")
    if cat.startswith("Barriers"):
        return "barsync"
    # Barrier and fence spellings by grammar, so an arch without a catalogue reads the same;
    # SHFL, VOTE, ELECT and REDUX are warp ops: ``other``.
    if "BAR" in root or root.endswith("SYNC") or root == "BSSY":
        return "barsync"
    return "other"


def branch_rows(facts) -> frozenset:
    """Rows a branch lands on: the first row of every block entered by an edge other than a
    plain fall-through (both sides of a conditional, back edges, BSSY/BSYNC resumes, a
    collective region's jump, D111). A region point there is class ``branch``."""
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    rows = set()
    for b, edges in cfg.succ.items():
        for s, kind in edges:
            if kind != "ft" or s != b + 1:
                rows.add(cfg.blocks[s][0])
    return frozenset(rows)


def point_classes(facts, p: Point, table: Dict[str, Any],
                  branch: frozenset) -> tuple:
    """Every class of one point, first-seen order. Entry, exit and named points (spans, marks,
    brackets) have none; a wait with no attributed producer is ``other``."""
    if p.kind in ("entry", "exit") or p.kind in NAMED_KINDS:
        return ()
    out = []
    if p.kind == "mbar_wait":
        out.append("mbarrier")
    elif p.kind == "bar":
        # A wgmma sync row waits on the tensor pipe, not on a barrier of warps.
        out.append("mma" if root_class(facts.roots[p.row], table) == "mma"
                   else "barsync")
    elif p.kind == "region":
        out.append("branch" if p.row in branch else "other")
    for pr in p.producers:
        c = root_class(facts.roots[pr.row], table)
        if c not in out:
            out.append(c)
    if not out:
        out.append("other")
    return tuple(out)


def classes_present(points: Sequence[Point]) -> list:
    """The classes at least one point carries, in vocabulary order."""
    have = {c for p in points for c in p.classes}
    return [c for c in POINT_CLASSES if c in have]
