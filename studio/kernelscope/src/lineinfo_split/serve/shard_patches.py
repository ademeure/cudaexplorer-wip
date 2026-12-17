"""The instrumented cubins a capture keeps, their row ledgers, and the workdirs that build them.

ktime and sass_trace keep each cubin they sent in a capture of the run (docs/KTIME_PLAN.md D11/D12),
so a reader can open the rows the engine inserted. The kernel's patch history stays the person's
edits alone. Only the newest ``_SHARD_PATCH_RUNS`` runs keep their cubins. An older store's captures
named ``ktime-shard`` patches instead, and those records stay readable until newer captures push them
out here. Each shard's row ledger comes with its build, made by ktime's identity gate.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import time
from typing import Optional

from .. import captures, items
from .. import operation_budget as budget_clock
from .patches import SHARD_PATCH_KIND, _locked_patches_update
from .validate import _OpConfig

# Shard cubins are whole cubins (up to 32 per run), so an artifact keeps only this many runs of
# them. 0 keeps every run.
_SHARD_PATCH_RUNS = int(os.environ.get("KSCOPE_KTIME_SHARD_RUNS", "6") or "0")
# A cancel or hard timeout SIGKILLs the lane worker, so an op's `finally` never removes its
# workdir: one untouched this long is a leak. Far above any op's hard timeout.
_STALE_WORKDIR_S = 3600.0
# The only names the sweep may remove. Older serves named keep_work dirs ktime.* / sasstrace.*
# too, and one may be a dir a user asked to keep, so legacy names are never swept.
_TRANSIENT_SUFFIX = "-tmp."


# What a shard row says when its build made no row ledger (the identity gate makes every one).
_NO_LEDGER = {"led": None, "notes": ["this shard's build made no row ledger, so no row is marked"]}


def shard_rows(build, *, run_id: str) -> list:
    """One row per shard: ``cubin_file``, where :func:`keep_run_cubins` keeps the cubin it ran, and
    its row ledger, which the identity gate made from its own origins and read-back addresses
    (``ktime/driver/gates.row_ledger``) and the build memo keeps with the shard. ``pc_map`` is None
    when the ledger gave none (the UI then refuses to key waits onto that listing). Deadline expiry
    stops here.
    """
    out = []
    for sh in build.shards:
        budget_clock.left()
        entry = getattr(sh, "row_ledger", None) or _NO_LEDGER
        led = entry.get("led")
        out.append({"shard": sh.shard, "cubin_file": captures.cubin_ref(run_id, sh.cubin),
                    "pc_map": None if led is None else led["pc_map"],
                    "new_pcs": None if led is None else led["new_pcs"],
                    "notes": list(entry.get("notes") or [])})
    return out


def keep_run_cubins(cfg: _OpConfig, name: str, run_id: str, cubins: list) -> None:
    """Keep the cubins stored run ``run_id`` sent, then bound the pile. This is advisory, because
    the capture is already stored: a failure costs only the listing of what it sent."""
    try:
        captures.keep_cubins(cfg.data_dir, run_id, name, cubins)
        kept = _prune_kept_cubins(cfg, name)
        if _SHARD_PATCH_RUNS > 0:
            prune_shard_patches(cfg, name, keep=_SHARD_PATCH_RUNS - kept)
    except Exception as e:
        print(f"[capture] {name}: the instrumented cubins of {run_id} were not kept or "
              f"pruned: {type(e).__name__}: {e}")


def _prune_kept_cubins(cfg: _OpConfig, name: str) -> int:
    """Remove all but the newest ``_SHARD_PATCH_RUNS`` runs' kept cubins; -> how many runs keep theirs."""
    from ..items import typed
    rows = typed.located(cfg.data_dir, captures.CAPTURE, captures.MEASURED_CUBINS, kernel=name)
    if _SHARD_PATCH_RUNS <= 0 or len(rows) <= _SHARD_PATCH_RUNS:
        return len(rows)
    doomed = [(captures.CAPTURE, doc["id"]) for doc, _directory in rows[:-_SHARD_PATCH_RUNS]]
    items.remove(cfg.data_dir, doomed, retire_readers=False)
    print(f"[capture] {name}: removed the cubins of {len(doomed)} run(s) past the newest "
          f"{_SHARD_PATCH_RUNS} (KSCOPE_KTIME_SHARD_RUNS)")
    return _SHARD_PATCH_RUNS


def prune_shard_patches(cfg: _OpConfig, name: str, keep: Optional[int] = None) -> list:
    """Keep only the newest ``keep`` runs' shard patches from an older store (``_SHARD_PATCH_RUNS``
    by default), deleting record and cubin, so they age out as new captures land.

    Runs are ordered by the largest record id they own (ids only go up). A record another node
    stands on, or one that became active, is never dropped: it is somebody's edit now.
    """
    if _SHARD_PATCH_RUNS <= 0:
        return []
    keep = _SHARD_PATCH_RUNS if keep is None else max(keep, 0)
    dropped: list = []

    def _mutate(pj: dict):
        patches = pj.get("patches") or {}
        runs: dict = {}
        for key, rec in patches.items():
            if isinstance(rec, dict) and rec.get("kind") == SHARD_PATCH_KIND \
                    and str(key).isdigit():
                runs.setdefault(str(rec.get("ktime_run_id") or ""), []).append(int(key))
        if len(runs) <= keep:
            return False
        order = sorted(runs, key=lambda r: max(runs[r]), reverse=True)
        stale = {i for r in order[keep:] for i in runs[r]}
        keep_alive = set(pj.get("stack") or [])
        keep_alive |= {rec.get("based_on") for rec in patches.values() if isinstance(rec, dict)}
        stale -= keep_alive
        if not stale:
            return False
        for i in sorted(stale):
            dropped.append((i, (patches.pop(str(i)) or {}).get("cubin")))
        return True

    if _locked_patches_update(cfg.workdir, name, _mutate, cfg) is None:
        return []
    _unlink_inside(os.path.realpath(os.path.join(cfg.workdir, name)),
                   [rel for _pid, rel in dropped])
    if dropped:
        print(f"[ktime] {name}: dropped {len(dropped)} shard patch(es) past "
              f"the newest {_SHARD_PATCH_RUNS} runs "
              f"(KSCOPE_KTIME_SHARD_RUNS)")
    return [pid for pid, _rel in dropped]


def _unlink_inside(root: str, rels: list) -> None:
    """Delete each relative path that resolves inside ``root``; anything else stays."""
    for rel in rels:
        if not isinstance(rel, str) or not rel or os.path.isabs(rel):
            continue
        path = os.path.realpath(os.path.join(root, rel))
        with contextlib.suppress(OSError, ValueError):
            if os.path.commonpath((root, path)) == root:
                os.unlink(path)


def _sweep_stale_workdirs(art_dir: str) -> list:
    """Remove the transient workdirs a killed op left in ``art_dir``; -> the names removed."""
    cutoff = time.time() - _STALE_WORKDIR_S
    gone = []
    try:
        entries = list(os.scandir(art_dir))
    except OSError:
        return gone
    for e in entries:
        with contextlib.suppress(OSError):
            if (e.name.startswith(("ktime" + _TRANSIENT_SUFFIX, "sasstrace" + _TRANSIENT_SUFFIX))
                    and e.is_dir(follow_symlinks=False)
                    and e.stat(follow_symlinks=False).st_mtime < cutoff):
                shutil.rmtree(e.path, ignore_errors=True)
                gone.append(e.name)
    return gone


def op_workdir(art_dir: str, kind: str, keep: bool) -> str:
    """A fresh ``<kind>-tmp.*`` workdir after sweeping stale ones; ``keep_work`` makes it
    ``<kind>-kept.*``, which no sweep removes. It is made in the kernel's dir, so a kernel's delete
    takes it along."""
    _sweep_stale_workdirs(art_dir)
    return tempfile.mkdtemp(prefix=f"{kind}-kept." if keep else kind + _TRANSIENT_SUFFIX,
                            dir=art_dir)
