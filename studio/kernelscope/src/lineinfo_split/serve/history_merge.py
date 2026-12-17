"""Merge build-only history entries.

A plain build that nothing else touched within N minutes of the newest
build-only entry updates that entry instead of adding one, so edit-build bursts
leave one entry per window naming the newest build. Setting
``history_merge_builds_min`` in settings.json (default 2, 0 never), overridden
by ``KSCOPE_HISTORY_MERGE_MIN``.

The undo list (undo_list ``_push``) overwrites its newest entry when it is at
the cursor, a plain build and in its window; ``t0`` keeps the window fixed from
the first build and ``merged`` counts. The experiment tree's log is append-only,
so the new event carries ``merged_from`` and the old event's parent, and the
``exp_tree`` read drops merged events, reapplying ``event_kept`` so whatever is
kept now is shown again.

Never merged: runs, bookmarked states, explicit steps (anything but a plain
source build), focus builds, entries another principal's ref stands on, and
unknown principals' events. Versions are never touched: a superseded one stays
in the content-addressed catalog.
"""
from __future__ import annotations

import json
import os
from typing import Optional

# the settings.json key, the env override, the default and the bound
SETTING = "history_merge_builds_min"
ENV = "KSCOPE_HISTORY_MERGE_MIN"
DEFAULT_MIN = 2
MAX_MIN = 120

# ops whose step is a plain source build (a build resets the patch stack)
BUILD_OPS = frozenset(("recompile", "recompile_upgrade", "project_build",
                       "project_build_upgrade"))


def coerce(v) -> int:
    """A window in whole minutes (0..MAX_MIN), or ValueError (inf and NaN too)."""
    try:
        ok = not isinstance(v, bool) and isinstance(v, (int, float)) \
            and float(v) == int(v) and 0 <= int(v) <= MAX_MIN
    except (OverflowError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"'{SETTING}' must be an integer number of minutes "
                         f"in [0, {MAX_MIN}] (0 = never merge), or null for "
                         f"the default ({DEFAULT_MIN})")
    return int(v)


def window_min(data_dir: Optional[str]) -> int:
    """The window in force: env override, else settings.json, else the default
    (an invalid value reads as the default)."""
    raw = os.environ.get("KSCOPE_HISTORY_MERGE_MIN")     # == ENV
    if raw is not None and raw.strip() != "":
        try:
            return coerce(int(raw.strip()))
        except ValueError:
            pass
    if data_dir:
        try:
            with open(os.path.join(data_dir, "settings.json")) as f:
                d = json.load(f)
            if isinstance(d, dict) and d.get(SETTING) is not None:
                return coerce(d[SETTING])
        except (OSError, ValueError, TypeError):
            pass
    return DEFAULT_MIN


def window_s(data_dir: Optional[str]) -> int:
    return 60 * window_min(data_dir)


def in_window(t0, now, merge_s: int) -> bool:
    if not merge_s or not isinstance(t0, (int, float)) \
            or isinstance(t0, bool):
        return False
    return 0 <= now - t0 <= merge_s


def _measured(data_dir: str, vid: str, sha: Optional[str]) -> bool:
    """Whether a stored run measured version ``vid`` (its ``version_id`` or
    ``measured_version_id``) or ran cubin ``sha``, in its row as the rindex view shows it (its
    notes' fields merged over its own). The derived index names the candidate runs, and each is
    confirmed from its own row, so the work is the runs that name these keys, not every run."""
    from .. import items
    from ..items.history_keys import runs_naming
    from lineinfo_split.items.run_items import row
    for rid in sorted(runs_naming(data_dir, vids=(vid,), shas=(sha,) if sha else ())):
        try:
            r = row(data_dir, rid)
        except items.ItemError as exc:
            if exc.code != "item_unreadable":
                raise
            continue                    # a damaged run is not in the view either
        if not isinstance(r, dict):
            continue
        if vid in (r.get("version_id"), r.get("measured_version_id")):
            return True
        if sha and r.get("cubin_sha256") == sha:
            return True
    return False


def has_child(data_dir: str, event_id: Optional[str], but_version: Optional[str] = None) -> bool:
    """Whether a live event hangs off ``event_id`` (its ``parent_event_id``), leaving out events
    of version ``but_version``. The derived index names the candidates and each is read."""
    if not isinstance(event_id, str) or not event_id:
        return False
    from .. import items
    from ..items.history_keys import children_of_many
    for cid in sorted(children_of_many(data_dir, [event_id])):
        try:
            it = items.get(data_dir, "event", cid)
        except items.ItemError as exc:
            if exc.code != "item_unreadable":
                raise
            continue
        ev = it.get("meta") if isinstance(it, dict) else None
        if isinstance(ev, dict) and ev.get("parent_event_id") == event_id \
                and (but_version is None or ev.get("version_id") != but_version):
            return True
    return False


def _cubin_sha(data_dir: str, vid: str, kernel: str) -> Optional[str]:
    from ..versions import descriptor_of
    sha = ((descriptor_of(data_dir, vid, kernel=kernel) or {}).get("hashes") or {}).get(
        "cubin_sha256")
    return sha if isinstance(sha, str) and sha else None


def state_kept(data_dir: str, vid: Optional[str], kernel: Optional[str]) -> Optional[str]:
    """Why state ``vid`` of ``kernel`` keeps its own entry (``"run"`` or ``"bookmark"``), or
    None, from the runs (by version, measured version or cubin) and ``kernel``'s own bookmarks.
    Only that kernel's positions head is read, so a damaged head fails its own kernel alone."""
    if not isinstance(vid, str) or not vid or not isinstance(kernel, str) or not kernel:
        return "unknown"
    if _measured(data_dir, vid, _cubin_sha(data_dir, vid, kernel)):
        return "run"
    from ..marks import bookmarked_in
    if vid in bookmarked_in(data_dir, kernel):
        return "bookmark"
    return None


def kept_states(data_dir: str, vids, kernel: Optional[str]) -> set:
    """The subset of ``kernel``'s states ``vids`` :func:`state_kept` would keep."""
    vids = {v for v in vids if isinstance(v, str) and v}
    if not vids:
        return set()
    if not isinstance(kernel, str) or not kernel:
        return vids
    out = {v for v in vids if _measured(data_dir, v, _cubin_sha(data_dir, v, kernel))}
    from ..marks import bookmarked_in
    return out | (vids & bookmarked_in(data_dir, kernel))


def event_kept(data_dir: str, old: dict, events, refs, own=None,
               kept_vids=None, parents=None) -> Optional[str]:
    """Why build event ``old`` stays its own entry, or None: the one protection
    rule, used by the tree's write and read (the read is the truth) and the undo
    list. ``state_kept``, else ``"child"`` (an event hangs off it), else ``"ref"``
    (a position stands on it). ``own`` = ``(actor, name)``, whose head ref is
    about to move off it and protects nothing. ``kept_vids``/``parents`` are
    precomputed answers for readers asking about many events; with ``events``
    None and no ``parents``, the derived index answers the child question."""
    if kept_vids is not None:
        why = "kept" if old.get("version_id") in kept_vids else None
    else:
        why = state_kept(data_dir, old.get("version_id"), old.get("name"))
    if why:
        return why
    oid = old.get("id")
    if parents is not None:
        if oid in parents:
            return "child"
    elif events is None:
        if has_child(data_dir, oid):
            return "child"
    elif any(isinstance(e, dict) and e.get("parent_event_id") == oid
             for e in events):
        return "child"
    for r in refs:
        if r.get("event_id") != oid:
            continue
        if own and r.get("actor") == own[0] and r.get("name") == own[1] \
                and r.get("kind", "head") == "head":
            continue
        return "ref"
    return None
