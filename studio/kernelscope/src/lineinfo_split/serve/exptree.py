"""/api/exp_tree: the experiment tree (docs/EXPERIMENT_TREE.md).

A node is an experiment event that references a version id. The version
catalog is content-addressed, so two identical rebuilds are one version; the
tree must still show them as two experiments, so it stores events, not versions.

``pre_op_base`` snapshots the requesting actor's head ref (items/actor_refs.py)
and the alias map under ``op_lock`` before the op runs; ``record_from_op``
records one event from an ``ok`` payload with a ``version_id``. The parent is
that head, else the pre-op alias, else none: a root is never invented. Payloads
(bench, profile, verdict) are joined at read time from the stores that own them,
matched on the executed cubin bytes first. A node without an acceptance block
reads "not evaluated", never green.

Storage: one ``event`` item per event, whose ``meta``
is the event and carries the ``seq`` it was published with. The log keeps the newest
``MAX_EVENTS``: publishing one past the cap removes the oldest (:func:`_publish_event`).
``<data_dir>/xindex.json`` (``lineinfo-split/xindex@1``) is the view over them
(items/event_keys.py:render_xindex).
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import json
import os
import threading
import time
from typing import Optional, Tuple

from rsi_core import forksafe, serve_mode as _serve_mode

from .. import items
from ..items import views
from . import run_outcome
from ..stamps import stamp_epoch, utc_stamp
from ..statkey import stat_key
from ..versions import artifact_of  # noqa: F401  (the serve reads it here)
from .validate import _MAX_NAME, _NAME_RE, _OpConfig, _ms, refuse

XINDEX_FILE = "xindex.json"

# Ops whose success creates or advances a version; measurements are payloads of
# existing nodes. ``recompile_upgrade`` is the phased build's version-creating
# half (phase A records nothing and moves no head, so the base is unchanged).
TREE_OPS = frozenset((
    "recompile", "recompile_upgrade",
    "sass_textedit", "inline_sass", "kbox_reschedule", "project_build",
    "kernel_new",
    "import_binary",
    "checkout", "reset",
))
# every op that writes a working copy: these, a patch activation (patch_history, compileiq_apply) and a
# project build's phase B. Each reply names the state it left as `working` (checkout_ops.note_working)
WORKING_WRITES = TREE_OPS | {"compileiq_apply", "patch_history", "project_build_upgrade"}

# ~300 bytes an event: the log keeps the newest 2000, which load whole in one op. Publishing
# one past the cap removes the oldest (_publish_event), as the capped log always dropped them.
MAX_EVENTS = 2000
# Each event's ``seq`` is given when it is published and never changes: the next value of a
# counter in the head ``seq`` of the reserved name ``xindex`` (names.RESERVED_NAMES), which no
# kernel can take, so no kernel's removal drops it.
from ..items.event_keys import SEQ_KERNEL, SEQ_HEAD, XINDEX_SCHEMA
DEFAULT_LIMIT = 400
MAX_LIMIT = 2000
# rindex.json has no cap of its own, so the join scans only the newest rows.
MAX_RINDEX_SCAN = 4000
MAX_LEDGERS = 24
MAX_SYNTHETIC = 500
# Enforced on the open descriptor, not by a racy getsize() beforehand.
MAX_JSON_BYTES = 64 * 1024 * 1024
# Bench ledgers cap at ~200 KB, and one request opens up to MAX_LEDGERS of them.
MAX_LEDGER_BYTES = 8 * 1024 * 1024
MAX_LEDGER_TOTAL_BYTES = 48 * 1024 * 1024

# Allowlist of kernelbox ``ncu_run.METRIC_SUMMARY_MAP`` values, so a new
# worker-side field cannot change a node's shape.
PROFILE_SUMMARY_KEYS = (
    "duration_ns", "compute_sm_pct", "dram_pct", "memory_sol_pct",
    "achieved_occupancy_pct", "l1_hit_pct", "l2_hit_pct",
    "registers_per_thread", "waves_per_sm",
)
BENCH_KEYS = ("median_ms", "median_us", "min_ms", "max_ms", "cv")


def _xindex_path(data_dir: str) -> str:
    return os.path.join(data_dir, XINDEX_FILE)


def _catalog_path(data_dir: str, name: str) -> str:
    return os.path.join(data_dir, name)


def _publish_event(data_dir: str, name: str, ev: dict, *, actor=None, version_id=None) -> None:
    """Publish ``ev`` with the next ``seq`` and remove the oldest events past ``MAX_EVENTS``.
    The counter and publish move under the heads' and store's locks, so ``seq`` follows
    publication. The cap trims the oldest rows in the event's own transaction (``items.remove``
    ``trim``). The counter never goes below the newest live event's ``seq``, so a counter head
    lost or put back can never give a ``seq`` twice to live events."""
    from lineinfo_split.items import actor_refs
    refs = [(SEQ_KERNEL, SEQ_HEAD)]
    if actor is not None:
        refs.append((name, actor_refs.HEAD))
    # The namespace and counter change together; the durability worker covers their bytes.
    items.heads.claim(data_dir,SEQ_KERNEL)
    with items.heads.preparing(data_dir,{kernel for kernel,_head in refs}), items.writing(data_dir):
        with items.heads.updates(data_dir, refs) as changed:
            head = changed[SEQ_KERNEL, SEQ_HEAD]
            if actor is not None:
                actor_refs.move_in(changed[name, actor_refs.HEAD], actor, name, ev["id"],
                                   version_id=version_id)
            # The directory index holds the immutable event documents and is synchronized by
            # every publication/removal. This ordering query does not open 2,000 unrelated files.
            from ..items import event_keys
            floor, count = event_keys.bounds(data_dir)
            n = max(_int_or_none(head.get("next")) or 1, floor + 1)
            ev["seq"] = n
            items.publish(data_dir, "event", ev["id"], ev, kernel=name)
            head["next"] = n + 1
            over = count + 1 - MAX_EVENTS
        if over > 0:
            # inside the outer items.writing, so the trim costs no commit of its own
            items.remove(data_dir, [("event", iid) for iid in event_keys.oldest(data_dir, over)],
                         retire_readers=False, trim=True)


def _read_json(path: str, cap: int = MAX_JSON_BYTES):
    return views.read_json_stat(path, cap)[0]


# The catalogs an exp_tree reads, parsed once per change of their bytes: path -> (stat key,
# parsed). The History pane asks for up to 12 forests at once, in the serve process, and each
# parse of a busy store's rindex.json (10 MB) held its GIL for ~100 ms. Read only: nothing
# here changes what it is handed.
_SHARED: "collections.OrderedDict[str, tuple]" = forksafe.fresh(collections.OrderedDict())
_SHARED_LOCK = forksafe.fresh(threading.Lock())
_SHARED_MAX = 8
_SHARED_OWNERS = forksafe.fresh({})
_SHARED_EPOCH = 0


def _shared_clear(scope=None):
    global _SHARED_EPOCH
    with _SHARED_LOCK:
        _SHARED_EPOCH += 1
        if scope is None:
            _SHARED.clear()
            _SHARED_OWNERS.clear()
        else:
            key = os.path.realpath(scope)
            for path in [path for path in _SHARED if _SHARED_OWNERS.get(path) == key]:
                _SHARED.pop(path, None)
                _SHARED_OWNERS.pop(path, None)


items.on_forget_scope(_shared_clear)


def _read_json_shared(path: str, cap: int = MAX_JSON_BYTES):
    """:func:`_read_json`, kept while the file's stat identity holds; the caller never
    mutates the result. A request that keeps nothing reads the file and keeps nothing."""
    scope = os.path.realpath(os.path.dirname(os.path.abspath(path)))
    with _SHARED_LOCK:
        epoch = _SHARED_EPOCH
    if _serve_mode.keep_nothing():
        return _read_json(path, cap)
    key = stat_key(path)
    if key is not None:
        with _SHARED_LOCK:
            hit = _SHARED.get(path)
            if hit is not None and hit[0] == key:
                _SHARED.move_to_end(path)
                return hit[1]
    from ..statkey import from_stat
    data, st = views.read_json_stat(path, cap)
    if data is not None and st is not None and key == from_stat(st):
        with _SHARED_LOCK:
            if epoch == _SHARED_EPOCH:
                _SHARED[path] = (key, data)
                _SHARED_OWNERS[path] = scope
                _SHARED.move_to_end(path)
                while len(_SHARED) > _SHARED_MAX:
                    retired, _value = _SHARED.popitem(last=False)
                    _SHARED_OWNERS.pop(retired, None)
    return data


def load_xindex(data_dir: str, shared: bool = False) -> dict:
    """The event log, or the empty log. A store renders it from its event items; any other
    data dir reads its plain file. A malformed log reads as empty: the log is a navigation
    aid, and one corrupt row must not hide the tree. A store busy past the catalog's deadline
    (views.BUSY) raises, because an empty log would say the history is gone.
    ``shared``: its events are the parse cache's own (_read_json_shared), never to change."""
    try:
        d = views.document(data_dir, "xindex") \
            if os.path.isfile(os.path.join(data_dir, items.FORMAT_FILE)) else \
            (_read_json_shared if shared else _read_json)(_catalog_path(data_dir, "xindex.json"))
    except items.ItemError as e:
        if e.code in views.BUSY:
            raise
        d = None
    except (OSError, ValueError):
        d = None
    if not isinstance(d, dict) or d.get("schema") != XINDEX_SCHEMA:
        return {"schema": XINDEX_SCHEMA, "events": []}
    ev = d.get("events")
    return {
        "schema": XINDEX_SCHEMA,
        "events": [e for e in ev if isinstance(e, dict)]
        if isinstance(ev, list) else [],
    }


def _store_id(data_dir: str) -> str:
    """A stable id for this state dir, from its path. A browser cache built
    against another data dir must not offer server actions here."""
    return "xs_" + hashlib.sha256(
        os.path.realpath(data_dir).encode("utf-8", "replace")
    ).hexdigest()[:16]


def _sortkey(n: dict) -> tuple:
    """Wall-clock second, then insertion sequence, then id. Synthesized version
    nodes have no sequence and sort at 0 within their second."""
    return (_int_or_none(n.get("t")) or 0,
            _int_or_none(n.get("seq")) or 0,
            str(n.get("id") or ""))


def _new_event_id() -> str:
    """Time plus entropy, never a content hash: two identical rebuilds are two
    experiments."""
    return "xe_" + hashlib.sha256(
        f"{time.time_ns()}:{os.getpid()}:{os.urandom(8).hex()}".encode()
    ).hexdigest()[:24]


def _str_or_none(v) -> Optional[str]:
    return v if isinstance(v, str) and v else None


def _num(v) -> Optional[float]:
    """A finite JSON number, or None; a bool is corruption, not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _int_or_none(v) -> Optional[int]:
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v


def descriptor_parent(desc: dict) -> Optional[str]:
    """The parent version a descriptor itself asserts, or None (never a guess):
    ``origin.parent_version_id``, ``lineage.parent_id`` or
    ``lineage.base_version_id``."""
    o = desc.get("origin")
    if isinstance(o, dict):
        p = _str_or_none(o.get("parent_version_id"))
        if p:
            return p
    lin = desc.get("lineage")
    if isinstance(lin, dict):
        return (_str_or_none(lin.get("parent_id"))
                or _str_or_none(lin.get("base_version_id")))
    return None


def _op_names(op_name: str, body, actor) -> Optional[list]:
    """The kernels an op can record its event under (record_from_op takes the reply's ``name``,
    else the body's), as far as the request names them, or None when only the reply does: a
    project build without a ``target``. An agent's checkout or reset lands on its own copy
    (serve/agent_copy.py:landing), so that copy's name is one too."""
    if not isinstance(body, dict):
        return None
    if op_name in ("project_build", "project_build_upgrade"):
        pid, tid = body.get("id"), body.get("target")
        if isinstance(pid, str) and pid and isinstance(tid, str) and tid:
            from .project2_store import artifact_name
            return [artifact_name(pid, tid)]
        return None
    raw = _str_or_none(body.get("name"))
    if raw is None:
        return None
    from .validate import _req_name
    name, err = _req_name(body)
    names = [raw] + ([name] if err is None and name and name != raw else [])
    if op_name in ("checkout", "reset"):
        from . import agent_copy
        aid = agent_copy.agent_id(actor)
        if aid is not None:
            for n in list(names):
                m = agent_copy._COPY_RE.match(n)
                names += [agent_copy.copy_name(n, aid)] + (
                    [agent_copy.copy_name(m.group("base"), aid)] if m else [])
    return list(dict.fromkeys(names))


def _snapshot(data_dir: str, who: str, names, with_aliases: bool = True) -> Tuple[dict, dict]:
    """``(refs, aliases)`` of ``who`` on the kernels ``names``: its head on each (a head carries
    its event's version, so no event is read) and each one's ``<name>.json`` alias, from those
    kernels' heads alone."""
    from lineinfo_split.items import actor_refs
    from ..versions import alias_version_id
    refs, aliases = {}, {}
    for name in names:
        h = actor_refs.head_version(data_dir, who, name)
        if h is not None:
            refs[name] = (h["event_id"], bool(h.get("checkout")),
                          _str_or_none(h.get("version_id")))
        v = alias_version_id(data_dir, name + ".json") if with_aliases else None
        if v is not None:
            aliases[name + ".json"] = v
    return refs, aliases


def pre_op_base(data_dir: str, op_name: str, body: dict,
                actor: str = "unknown") -> Optional[dict]:
    """Snapshot where this actor stands before a version-creating op.

    Called under ``op_lock``, so it sees the state the op is about to act on.
    Returns None for ops that cannot create a version. Only the kernels the
    request names are read (``names``); a project build without a target names
    its kernel only in the reply, so it reads every kernel's heads."""
    if op_name not in TREE_OPS:
        return None
    try:
        who = actor if isinstance(actor, str) and actor else "unknown"
        names = _op_names(op_name, body, who)
        if names is None:
            from ..versions import alias_map
            aliases = alias_map(data_dir)
            refs, _al = _snapshot(data_dir, who, items.heads.kernels(data_dir),
                                  with_aliases=False)
            return {"actor": who, "refs": refs, "aliases": aliases, "t": time.time()}
        refs, aliases = _snapshot(data_dir, who, names)
        return {"actor": who, "refs": refs, "aliases": aliases, "names": names,
                "t": time.time()}
    except Exception:
        return None


def _base_for(data_dir: str, base: Optional[dict], name: str) -> Optional[dict]:
    """``base``, read for ``name`` now when its snapshot left that kernel out. The request named
    other kernels, so the op did not move this one's alias as far as its request says; the head
    is moved only after the parent is resolved (_publish_event)."""
    if not isinstance(base, dict) or "names" not in base or name in base["names"]:
        return base
    try:
        refs, aliases = _snapshot(data_dir, base.get("actor") or "unknown", [name])
    except Exception:
        return base
    return dict(base, refs={**(base.get("refs") or {}), **refs},
                aliases={**(base.get("aliases") or {}), **aliases},
                names=[*base["names"], name])


def _resolve_parent(base: Optional[dict], name: str,
                    version_id: str) -> Tuple[Optional[str], Optional[str],
                                              Optional[str]]:
    """(parent_event_id, parent_version_id, parent_source).

    The actor's own head ref wins: it is the only source that survives going
    back to an old node and rebuilding. Else the pre-op alias (labelled
    ``"alias"``: inferred, not told), else a root. ``select`` moves the head
    without restoring files, so a head set by a checkout is reported as
    ``"checkout"`` unless the pre-op alias really is that node's version."""
    if not isinstance(base, dict):
        return None, None, None
    ref = (base.get("refs") or {}).get(name)
    head_id = _str_or_none(ref[0]) if isinstance(ref, tuple) else None
    alias0 = _str_or_none((base.get("aliases") or {}).get(name + ".json"))
    if head_id:
        # the head's own event, even one the view no longer lists or one that was removed
        # since: the tree then reads its parent as missing, never as another event
        head_vid = ref[2]
        selected = bool(ref[1])
        source = "head"
        if selected and head_vid is not None and head_vid != alias0:
            source = "checkout"
        return head_id, head_vid, source
    if alias0 and alias0 != version_id:
        return None, alias0, "alias"
    return None, None, None


def record_from_op(data_dir: str, op_name: str, body: dict, payload: dict,
                   base: Optional[dict] = None,
                   actor: Optional[str] = None) -> Optional[str]:
    """Record one experiment event from a completed op, or None.

    Everything comes from the response payload, so the tree cannot disagree
    with the answer the client got."""
    if op_name not in TREE_OPS:
        return None
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return None
    version_id = _str_or_none(payload.get("version_id"))
    if version_id is None:
        return None
    if op_name == "import_binary" and payload.get("unchanged") is True:
        return None                    # the same cubin again
    name = _str_or_none(payload.get("name"))
    if name is None and isinstance(body, dict):
        name = _str_or_none(body.get("name"))
    if name is None:
        return None
    parent_event, parent_version, parent_source = _resolve_parent(
        _base_for(data_dir, base, name), name, version_id)
    now = time.time()
    ev = {
        "id": _new_event_id(),
        "t": int(now),
        "created_at": utc_stamp(now),
        "op": op_name,
        "name": name,
        "version_id": version_id,
        "parent_event_id": parent_event,
        "parent_version_id": parent_version,
        "parent_source": parent_source,
    }
    if isinstance(actor, str) and actor:
        ev["actor"] = actor
    for key in ("arch", "function", "version_alias"):
        v = _str_or_none(payload.get(key))
        if v is not None:
            ev[key] = v
    pid = _int_or_none(payload.get("patch_id"))
    if pid is not None:
        ev["patch_id"] = pid
    if isinstance(payload.get("pinned"), bool):
        ev["pinned"] = payload["pinned"]
    # A focus build can never become the pinned cubin (rsi-records:studio/kernelscope/docs/FOCUS_STUDY.md), so
    # the node says so durably.
    foc = payload.get("focus")
    if isinstance(foc, dict) and foc.get("applied") is True:
        req = foc.get("requested")
        if isinstance(req, list) and req and all(isinstance(x, str)
                                                 for x in req):
            ev["focus"] = sorted(req)
    # The reason, never the deps list.
    uv = payload.get("unverified_schedule")
    if isinstance(uv, dict) and _str_or_none(uv.get("reason")):
        ev["unverified"] = _str_or_none(uv.get("reason"))
    ms = _num(payload.get("elapsed_ms"))
    if ms is not None:
        ev["elapsed_ms"] = ms
    if payload.get("memo") in ("hit", "miss", "skip"):
        ev["memo"] = payload["memo"]
    # a checkout that rebuilt an older state's source (serve/checkout_ops.py)
    if op_name in ("checkout", "reset") and payload.get("rebuilt_from_source") is True:
        ev["rebuilt_from_source"] = True
        fs = _str_or_none(payload.get("from_state"))
        if fs is not None:
            ev["from_state"] = fs
        d = payload.get("differs")
        if isinstance(d, dict) and _int_or_none(d.get("n")) is not None:
            ev["differs_n"] = _int_or_none(d.get("n"))
            if _int_or_none(d.get("encodings")):
                ev["differs_enc"] = _int_or_none(d.get("encodings"))
    if op_name == "checkout" and payload.get("via") in ("undo", "redo"):
        ev["via"] = payload["via"]
    if op_name == "reset":
        ev["via"] = "reset"
        rs = payload.get("reset") if isinstance(payload.get("reset"), dict) else {}
        for key, out in (("label", "reset_to"), ("to", "reset_to")):
            if "reset_to" not in ev and _str_or_none(rs.get(key)):
                ev[out] = _str_or_none(rs.get(key))[:120]
        if payload.get("rebuilt_from_bundle") is True:
            ev["rebuilt_from_bundle"] = True
    # an agent's own copy (serve/agent_copy.py)
    for key in ("copy_of", "from_target"):
        if op_name in ("checkout", "reset") and _str_or_none(payload.get(key)):
            ev[key] = _str_or_none(payload.get(key))
    if parent_event is None and ev.get("copy_of"):
        # a copy's first event hangs off the newest event of the state it was made from
        src_t = ev.get("from_target") or ev["copy_of"]
        want = _str_or_none(payload.get("from_state"))
        hit = [e["meta"] for e in items.list_items(data_dir, "event", kernel=src_t)
               if want and isinstance(e.get("meta"), dict)
               and e["meta"].get("name") == src_t and e["meta"].get("version_id") == want]
        if hit:
            ev["parent_event_id"] = hit[-1].get("id")
            ev["parent_version_id"] = want
            ev["parent_source"] = "copy"
    _merge_into(data_dir, op_name, ev, actor, now)
    # One immutable item; its publication re-renders xindex.json. A failure raises, because
    # history writes fail closed.
    # The ref advances only when the op advanced the artifact. ``pinned: false``
    # is a focus build that wrote no alias or cubin, so moving the ref there
    # would give the next build a wrong parent. A move also consumes any
    # checkout. Not advisory: a failed history write fails the op.
    who = ((actor if isinstance(actor, str) and actor else "unknown")
           if payload.get("pinned") is not False else None)
    _publish_event(data_dir, name, ev, actor=who, version_id=version_id)
    return ev["id"]


def recorded_build(cfg: _OpConfig, name: str, build) -> Tuple[int, dict]:
    """``build()``, a build of kernel ``name`` that an op other than propose_version makes (rebuild,
    climb), recorded as the dispatcher records propose_version's: the agent's claim ends, the build
    is a tree event, and the new state notes the plans it was made under (dispatch._after_write)."""
    from .agent_copy import disown
    from .dispatch import _after_write
    who = {"name": name}
    disown(cfg.workdir, "recompile", who, cfg.actor)
    base = pre_op_base(cfg.data_dir, "recompile", who, cfg.actor)
    code, out = build()
    record_from_op(cfg.data_dir, "recompile", who, out, base=base, actor=cfg.actor)
    _after_write(cfg, "recompile", who, out, cfg.actor, disown=False)
    return code, out


def _merge_into(data_dir: str, op_name: str, ev: dict, actor, now: float) -> None:
    """Let ``ev`` replace the build event it hangs off when "Merge builds within
    N minutes" allows (serve/history_merge.py). ``ev`` takes that event's parent
    and carries ``merged_from``, ``merged_t0`` and ``merged_n``; the old event
    stays an item."""
    from . import history_merge as hm
    who = actor if isinstance(actor, str) and actor else None
    if op_name not in hm.BUILD_OPS or not who or who == "unknown" \
            or ev.get("parent_source") != "head" or ev.get("focus") \
            or ev.get("patch_id"):
        return
    old_id = ev.get("parent_event_id")
    item = items.get(data_dir, "event", old_id) if isinstance(old_id, str) else None
    old = item.get("meta") if item is not None else None
    if not isinstance(old, dict) or old.get("op") not in hm.BUILD_OPS \
            or old.get("actor") != who or old.get("name") != ev.get("name") \
            or old.get("focus") or old.get("patch_id") \
            or old.get("pinned") is False or old.get("via"):
        return
    t0 = _int_or_none(old.get("merged_t0"))
    if t0 is None:
        t0 = _int_or_none(old.get("t"))
    merge_s = hm.window_s(data_dir)
    if not hm.in_window(t0, int(now), merge_s):
        return
    # A run, star, child or position keeps the old entry. This check only saves
    # work: the read applies the same rule again and is the truth. Every live event is
    # a candidate child, found through the derived index (events None).
    from lineinfo_split.items import actor_refs
    if hm.event_kept(data_dir, old, None, actor_refs.rows(data_dir, ev.get("name")),
                     own=(who, ev.get("name"))):
        return
    ev["parent_event_id"] = old.get("parent_event_id")
    ev["parent_version_id"] = old.get("parent_version_id")
    ev["parent_source"] = old.get("parent_source")
    ev["merged_from"] = old_id
    ev["merged_t0"] = t0
    ev["merged_n"] = (_int_or_none(old.get("merged_n")) or 1) + 1


def _merged_away(data_dir: str, events: list, *, indexed=False):
    """Which merged entries the read hides, decided now (the reader is the truth).

    A ``merged_from`` target is hidden only while ``history_merge.event_kept``
    finds nothing keeping it. Returns ``(gone, refit, hid, merged_n)``: hidden
    id -> its replacement; replacement -> restored (parent, parent_version_id,
    parent_source) when its merge is undone; replacement -> hidden ids;
    replacement -> builds it stands for."""
    from . import history_merge as hm
    from lineinfo_split.items import actor_refs
    by_id = {e["id"]: e for e in events if isinstance(e.get("id"), str)}
    mergers = sorted((e for e in by_id.values()
                      if _str_or_none(e.get("merged_from"))), key=_sortkey)
    gone, refit, hid, merged_n = {}, {}, {}, {}
    if not mergers:
        return gone, refit, hid, merged_n
    olds = [by_id[m["merged_from"]] for m in mergers
            if m["merged_from"] in by_id]
    parents = {e.get("parent_event_id") for e in events}
    if indexed:
        from ..items import history_keys, lookups
        old_ids = {old['id'] for old in olds}
        try:
            children = lookups.listed_documents(data_dir, 'event',
                history_keys.children_of_many(data_dir, old_ids))
            parents.update(doc['meta']['parent_event_id'] for doc in children
                           if doc['meta'].get('parent_event_id') in old_ids)
        except Exception:
            parents.update(old_ids)  # Unknown protection keeps its entries visible.
    by_kernel: dict = {}
    for o in olds:
        by_kernel.setdefault(o.get("name"), []).append(o)
    kept = set()
    for kernel, mine in by_kernel.items():
        try:
            # a head names its own kernel's events, so only that kernel's heads can stand on them
            refs = actor_refs.rows(data_dir, kernel) if isinstance(kernel, str) and kernel \
                else actor_refs.rows(data_dir)
            kv = hm.kept_states(data_dir, [o.get("version_id") for o in mine], kernel)
            kept |= {o["id"] for o in mine if hm.event_kept(
                data_dir, o, events, refs, kept_vids=kv, parents=parents)}
        except Exception:
            # unreadable protection: show this kernel's every entry rather than hide one
            kept |= {o["id"] for o in mine}
    for m in mergers:
        mf = m["merged_from"]
        if mf in kept:
            refit[m["id"]] = (mf, _str_or_none(by_id[mf].get("version_id")),
                              "head")
            continue
        gone[mf] = m["id"]
        hid[m["id"]] = [mf] + hid.get(mf, [])
        merged_n[m["id"]] = 1 + merged_n.get(mf, 1)
        if mf in refit:
            refit[m["id"]] = refit[mf]
    return gone, refit, hid, merged_n


def _named_events(data_dir, scope, version_ids):
    """Events of this forest plus only related content and merge edges needed to judge it."""
    from ..items import history_keys, lookups
    visible_docs = lookups.listed_documents(data_dir, 'event', history_keys.events_for_names(data_dir, scope))
    visible = [doc['meta'] for doc in visible_docs]
    content = set(version_ids)
    content.update(event.get('version_id') for event in visible if isinstance(event.get('version_id'), str))
    selected = {doc['id'] for doc in visible_docs} | history_keys.events_of_versions(data_dir, content)
    selected.update(event['parent_event_id'] for event in visible if isinstance(event.get('parent_event_id'), str))
    related = lookups.listed_documents(data_dir, 'event', history_keys.merge_closure(data_dir, selected))
    return visible, [doc['meta'] for doc in related]


def _bench_row(row: dict) -> dict:
    out = {"t": _int_or_none(row.get("t")), "side": _str_or_none(
        row.get("side")), "gpu_type": _str_or_none(row.get("gpu_type")),
        "n": _int_or_none(row.get("n")),
        "function": _str_or_none(row.get("function")),
        "patch_id": _int_or_none(row.get("patch_id"))}
    for k in BENCH_KEYS:
        v = _num(row.get(k))
        if v is not None:
            out[k] = v
    return {k: v for k, v in out.items() if v is not None}


def _no_time_why(row: dict, row_counts) -> Optional[str]:
    """Why a ledger row's time is no measurement of its version, else None: its
    outputs failed their checks, or a bench_pair row the pair's own evidence
    discounts. A row that makes no claim about its outputs (``ran``, a compare
    with no check) keeps its time, as a single run does."""
    if row.get("outcome") == "fail":
        return "the run's outputs failed their checks, so its time is no measurement of this version"
    if row.get("mode") == "pair" and not row_counts(row):
        return (f"the pair's outcome is {row.get('outcome') or 'unknown'}, so its time is no "
                "measurement of this version")
    return None


def _profile_row(row: dict) -> dict:
    s = row.get("ncu_summary")
    s = s if isinstance(s, dict) else {}
    summary = {}
    for k in PROFILE_SUMMARY_KEYS:
        v = _num(s.get(k))
        if v is not None:
            summary[k] = v
    out = {"summary": summary, "run_id": _str_or_none(row.get("id")),
           "created_at": _str_or_none(row.get("created_at")),
           "function": _str_or_none(row.get("function")),
           "gpu_type": _str_or_none(row.get("gpu_type"))}
    return {k: v for k, v in out.items() if v is not None}


def legacy_expected_pass(row: dict) -> bool:
    """Whether a compare record's expected pass cannot be trusted: it was stored before
    records kept their outcome, when an expected check that skipped some outputs
    could still pass, or it compared none. Such a record keeps only how
    many outputs it compared, never how many were expected, so a full pass and a partial one
    look the same, and both read "not evaluated"."""
    exp, oc = row.get("expected"), row.get("outcome")
    return (isinstance(exp, dict) and exp.get("pass") is True
            and (not (isinstance(oc, dict) and isinstance(oc.get("state"), str))
                 or exp.get("n_outputs") == 0))


def _verdict_row(row: dict) -> Optional[dict]:
    """The stored acceptance verdict of one compare run, or None (not evaluated).
    Only the evaluator's own recorded block yields a verdict, never ``ok: true``."""
    acc = row.get("acceptance")
    if not isinstance(acc, dict) or not isinstance(acc.get("pass"), bool):
        return None
    reasons = acc.get("reasons")
    reasons = [str(r)[:200] for r in reasons[:4]] if isinstance(reasons, list) else []
    ok = acc["pass"]
    # The acceptance block is the pair verdict, which two equally wrong sides
    # pass. The run's outcome and expected verdict gate it: a fail is a fail,
    # and any state short of a pass is "not evaluated".
    oc = row.get("outcome")
    st = oc.get("state") if isinstance(oc, dict) else None
    if isinstance(st, str):
        if st == "fail":
            note = oc.get("note")
            ok = False
            reasons = ([str(note)[:200] if note else "the run's outcome is fail"]
                       + reasons)[:4]
        elif st not in ("pass", "identical") and ok:
            return None
    exp = row.get("expected")
    if ok and legacy_expected_pass(row):
        return None
    if isinstance(exp, dict) and "pass" in exp:
        if exp["pass"] is False:
            failed = [str(f)[:40] for f in (exp.get("failed") or [])
                      if isinstance(f, (str, int))][:4] \
                if isinstance(exp.get("failed"), list) else []
            ok = False
            reasons = (["expected outputs failed"
                        + (f": {', '.join(failed)}" if failed else "")] + reasons)[:4]
        elif exp["pass"] is not True and ok:
            return None
    out = {
        "pass": ok,
        "tier": _int_or_none(acc.get("tier")),
        "reasons": reasons,
        "run_id": _str_or_none(row.get("id")),
        "created_at": _str_or_none(row.get("created_at")),
        "function": _str_or_none(row.get("function")),
    }
    for k in ("predicate", "predicate_stale"):
        if isinstance(acc.get(k), bool):
            out[k] = acc[k]
    notes = acc.get("notes")
    if isinstance(notes, list) and notes:
        out["notes"] = [str(n)[:200] for n in notes[:4]]
    # what the page prints: the serve's word for this verdict, and the tolerance that judged it
    oc = oc if isinstance(oc, dict) else {}
    out["word"] = run_outcome.row_word(ok, oc.get("word"))
    if isinstance(oc.get("tolerance"), dict):
        out["tolerance"] = _str_or_none(oc["tolerance"].get("text"))
    return {k: v for k, v in out.items() if v is not None}


class _Join:
    """Payload lookup tables, built once per request.

    A row that names the bytes it ran is indexed by those bytes only: a patch
    measurement is catalogued under the base version id, and answering by
    version would hand the base node the patch's numbers. Newest row wins."""

    def __init__(self):
        self.by_sha = {}
        self.by_vid = {}

    def add(self, sha: Optional[str], vid: Optional[str], value: dict,
            t: float, counts: bool = True) -> None:
        """``counts`` False: a row with no time to show (``value["no_time"]`` says why),
        which stands for its scope only while no row that counts is there."""
        table, key = (self.by_sha, sha) if sha else (self.by_vid, vid)
        if not key:
            return
        # Keyed by (bytes|version, function): a cubin holds many kernels, and a
        # patch to kernel B must not show kernel A's verdict as its own.
        full = (key, value.get("function"))
        prev = table.get(full)
        if prev is not None and prev[2] != counts:
            # a row that counts always wins over one that does not, whatever their times
            if counts:
                table[full] = (t, value, counts)
            return
        if prev is None or t >= prev[0]:
            table[full] = (t, value, counts)

    def get(self, sha: Optional[str], vid: Optional[str],
            function: Optional[str]):
        """(payload, match) for one node.

        An exact scope match is unqualified. Otherwise the match carries a
        suffix the UI must not paint green: ``/other-kernel`` (the row measured
        another kernel), ``/one-kernel`` (the node covers the whole cubin, the
        row one kernel of it) or ``/unattributed`` (the row names no kernel).
        """
        for key, how in ((sha, "cubin"), (vid, "version")):
            if not key:
                continue
            table = self.by_sha if how == "cubin" else self.by_vid
            hit = table.get((key, function))
            if hit is not None:
                return hit[1], how
            # worth showing, but never this node's own result: labelled (a row
            # with no time to show is only ever its own scope's)
            cands = [(t, v, k[1]) for k, (t, v, counts) in table.items()
                     if k[0] == key and counts]
            if not cands:
                continue
            cands.sort(key=lambda c: c[0])
            _t, value, row_fn = cands[-1]
            if function is None:
                qual = "one-kernel"
            elif row_fn is None:
                qual = "unattributed"
            else:
                qual = "other-kernel"
            return value, how + "/" + qual
        return None, None


def _safe_artifact_dir(workdir: str, name: str) -> Optional[str]:
    """``<workdir>/<name>`` when ``name`` is one safe component resolving inside
    the workdir, else None. These names come from on-disk catalogs that never
    went through request sanitization, so a ``..`` or a planted symlink is refused."""
    if not name or len(name) > _MAX_NAME or _NAME_RE.search(name):
        return None
    d = os.path.join(workdir, name)
    try:
        base = os.path.realpath(workdir)
        rp = os.path.realpath(d)
    except OSError:
        return None
    if rp != base and not rp.startswith(base + os.sep):
        return None
    return d


def _row_time(row: dict) -> float:
    t = _num(row.get("t"))
    if t is not None:
        return t
    created = stamp_epoch(row.get("created_at"))
    return created if created is not None else 0.0


def _build_joins(cfg: _OpConfig, names, *, nodes=None) -> Tuple[_Join, _Join, _Join, dict]:
    """(bench, profile, verdict, notes) over the newest rindex rows + the
    per-artifact bench ledgers of at most ``MAX_LEDGERS`` artifacts."""
    bench, profile, verdict = _Join(), _Join(), _Join()
    notes = {}
    ordered = sorted(names)[:MAX_LEDGERS]
    if len(names) > MAX_LEDGERS:
        notes["bench_truncated"] = len(names) - MAX_LEDGERS
    budget = MAX_LEDGER_TOTAL_BYTES
    for name in ordered:
        d = _safe_artifact_dir(cfg.workdir, name)
        if d is None:
            notes.setdefault("unsafe_names", []).append(name[:80])
            continue
        if budget <= 0:
            notes["ledger_budget_exhausted"] = True
            break
        path = os.path.join(d, "bench_ledger.json")
        # per-file and per-request caps: 24 catalog-sized ledgers is no bound
        led = _read_json(path, min(MAX_LEDGER_BYTES, budget))
        try:
            budget -= os.path.getsize(path)
        except OSError:
            pass
        entries = (led or {}).get("entries") if isinstance(led, dict) else None
        if not isinstance(entries, list):
            continue
        from .timing_verdict import row_counts
        for row in entries:
            if not isinstance(row, dict):
                continue
            r = _bench_row(row)
            if "median_ms" not in r and "median_us" not in r:
                continue
            why = _no_time_why(row, row_counts)
            if why:
                # its own scope shows why it has no time, never another kernel's
                r = {k: v for k, v in r.items() if k not in BENCH_KEYS}
                r.update(no_time=why, outcome=_str_or_none(row.get("outcome")))
            bench.add(_str_or_none(row.get("cubin_sha256")),
                      _str_or_none(row.get("version_id")), r, _row_time(row),
                      counts=not why)
    if nodes is None:
        from .run.records import load_runs
        runs = [row for name in ordered for row in load_runs(cfg, name)]
    else:
        from ..items import history_keys, lookups, run_pages
        from lineinfo_split.items import run_items
        vids = [node.get('version_id') for node in nodes]
        shas = [node.get('cubin_sha256') for node in nodes]
        documents = lookups.listed_documents(cfg.data_dir, 'run',
            history_keys.runs_naming(cfg.data_dir, vids, shas))
        total = run_pages.count(cfg.data_dir, 'run')
        if total > MAX_RINDEX_SCAN:
            notes.update(rindex_scanned=MAX_RINDEX_SCAN, rindex_total=total)
            boundary = run_pages.window_start(cfg.data_dir, MAX_RINDEX_SCAN) if documents else None
            if boundary is not None:
                documents = [doc for doc in documents if (doc.get('published_ns') or 0, doc['id']) >= boundary]
        run_notes = run_items.notes_of(cfg.data_dir, (doc['id'] for doc in documents))
        runs = [run_items.merge_notes(doc, run_notes) for doc in documents]
    if isinstance(runs, list):
        if len(runs) > MAX_RINDEX_SCAN:
            notes["rindex_scanned"] = MAX_RINDEX_SCAN
            notes["rindex_total"] = len(runs)
            runs = runs[-MAX_RINDEX_SCAN:]
        for row in runs:
            if not isinstance(row, dict) or row.get("ok") is not True:
                continue
            sha = _str_or_none(row.get("cubin_sha256"))
            vid = _str_or_none(row.get("version_id"))
            t = _row_time(row)
            if row.get("kind") == "profile":
                profile.add(sha, vid, _profile_row(row), t)
            elif row.get("kind") == "sassrun" and row.get("mode") == "compare":
                v = _verdict_row(row)
                if v is not None:
                    verdict.add(sha, vid, v, t)
                elif isinstance(row.get("acceptance"), dict):
                    # an evaluated record whose outcome withholds its pass: it
                    # is newest, so it withholds an older pass too
                    verdict.add(sha, vid, {"_withheld": True, "function":
                                           _str_or_none(row.get("function"))}, t)
    return bench, profile, verdict, notes


def _node_from_event(ev: dict) -> dict:
    node = {
        "id": ev.get("id"), "kind": "event",
        "t": _int_or_none(ev.get("t")) or 0,
        "seq": _int_or_none(ev.get("seq")) or 0,
        "created_at": _str_or_none(ev.get("created_at")),
        "op": _str_or_none(ev.get("op")),
        "name": _str_or_none(ev.get("name")),
        "version_id": _str_or_none(ev.get("version_id")),
        "parent": _str_or_none(ev.get("parent_event_id")),
        "parent_version_id": _str_or_none(ev.get("parent_version_id")),
        "parent_source": _str_or_none(ev.get("parent_source")),
    }
    for k in ("arch", "function", "patch_id", "pinned", "memo", "elapsed_ms",
              "version_alias", "focus", "actor", "unverified",
              "rebuilt_from_source", "from_state", "differs_n",
              "differs_enc", "via", "copy_of", "from_target",
              "merged_n"):
        if ev.get(k) is not None:
            node[k] = ev[k]
    return node


def _synthetic_id(version_id: str) -> str:
    return "xv_" + version_id


def _node_from_version(desc: dict, name: Optional[str]) -> dict:
    """A node for a catalog version no event references (predates the hook).
    Its only parent is the one its descriptor asserts, so the UI draws a forest.
    ``focus`` comes from the durable descriptor block."""
    from ..versions import focus_of
    vid = desc.get("id")
    focus = focus_of(desc)
    uv = (desc.get("lineage") or {}).get("unverified_schedule")
    unverified = _str_or_none(uv.get("reason")) if isinstance(uv, dict) else None
    return {
        **({"focus": focus} if focus else {}),
        **({"unverified": unverified} if unverified else {}),
        "id": _synthetic_id(vid), "kind": "version",
        # the descriptor's time, so it sorts among the events
        "t": int(_row_time(desc)), "seq": 0,
        "created_at": _str_or_none(desc.get("created_at")),
        "op": None, "name": name, "version_id": vid,
        "label": _str_or_none(desc.get("label")),
        "parent": None,
        "parent_version_id": descriptor_parent(desc),
        "parent_source": "descriptor" if descriptor_parent(desc) else None,
        "arch": _str_or_none((desc.get("target") or {}).get("arch")),
        "lineage": _str_or_none((desc.get("lineage") or {}).get("kind")),
    }


def _link(nodes: list) -> None:
    """Fill each node's ``parent`` node id where the event edge is absent, then
    break cycles. ``parent_inferred`` says how: None (told), "version" (newest
    event at or before it with that version), "descriptor" (the synthesized
    node), "missing", or a root. Never a guess.
    """
    by_id = {n["id"]: n for n in nodes}
    events_by_vid = {}
    for n in nodes:
        if n["kind"] != "event" or not n.get("version_id"):
            continue
        events_by_vid.setdefault(n["version_id"], []).append(n)
    vid_keys = {}
    for vid, lst in events_by_vid.items():
        lst.sort(key=_sortkey)
        vid_keys[vid] = [_sortkey(c) for c in lst]
    for n in nodes:
        recorded = n.get("parent")
        if recorded and recorded in by_id:
            n["parent_inferred"] = None
            continue
        if recorded:
            # The recorded parent is outside this response. Falling back to the
            # newest event of that version would attach it to a different
            # experiment after identical rebuilds.
            n["parent"] = None
            n["parent_inferred"] = "missing"
            continue
        n["parent"] = None
        pv = n.get("parent_version_id")
        if not pv:
            n["parent_inferred"] = None
            continue
        key = _sortkey(n)
        # bisect over the presorted keys: a scan per node is quadratic
        siblings = events_by_vid.get(pv, [])
        i = bisect.bisect_right(vid_keys.get(pv, []), key)
        pick = None
        while i > 0:
            i -= 1
            if siblings[i]["id"] != n["id"]:
                pick = siblings[i]
                break
        if pick is not None:
            n["parent"] = pick["id"]
            n["parent_inferred"] = "version"
            continue
        synth = by_id.get(_synthetic_id(pv))
        if synth is not None and synth["id"] != n["id"]:
            n["parent"] = synth["id"]
            n["parent_inferred"] = "descriptor"
        else:
            # the parent version is real but outside this response
            n["parent_inferred"] = "missing"
    # Only a hand-edited log can cycle, but a parent walk must never spin. One
    # pass (1 = on the current path, 2 = settled): a walk-up per node is
    # quadratic on the normal 2000-event linear history.
    state = {}
    for start in nodes:
        if state.get(start["id"]):
            continue
        path = []
        cur = start
        while cur is not None and not state.get(cur["id"]):
            state[cur["id"]] = 1
            path.append(cur)
            nxt = by_id.get(cur["parent"]) if cur.get("parent") else None
            if nxt is not None and state.get(nxt["id"]) == 1:
                cur["parent"] = None
                cur["parent_inferred"] = "cycle-broken"
                nxt = None
            cur = nxt
        for n in path:
            state[n["id"]] = 2


# The keys a compact node may carry, in order. The rest is the UI's: one
# artifact's full forest was 307 KB. ``t`` only stands in for a missing
# ``created_at``; ``name`` only rides in a forest of every artifact.
COMPACT_NODE_KEYS = (
    "id", "kind", "created_at", "t", "op", "name", "version_id", "parent",
    "parent_inferred", "patch_id", "function", "focus", "unverified",
    "version_missing", "median_us", "bench_match", "ncu_us", "profile_match",
    "verdict", "verdict_match")
COMPACT_TEXT_CHARS = 100


def _cut(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "\u2026"


def compact_node(n: dict, with_name: bool = True) -> dict:
    """One forest node as ``COMPACT_NODE_KEYS``; each payload keeps its
    ``*_match`` qualifier so a borrowed measurement still reads as borrowed."""
    out = {"id": n.get("id"), "kind": n.get("kind")}
    if _str_or_none(n.get("created_at")):
        out["created_at"] = n["created_at"]
    elif _int_or_none(n.get("t")):
        out["t"] = n["t"]
    for k in ("op", "name", "version_id", "parent", "parent_inferred",
              "patch_id", "function", "focus", "version_missing"):
        if k == "name" and not with_name:
            continue
        if n.get(k) is not None:
            out[k] = n[k]
    if _str_or_none(n.get("unverified")):
        out["unverified"] = _cut(n["unverified"], COMPACT_TEXT_CHARS)
    bench = n.get("bench")
    if isinstance(bench, dict):
        us = _num(bench.get("median_us"))
        if us is None and _num(bench.get("median_ms")) is not None:
            us = _num(bench.get("median_ms")) * 1000.0
        if us is not None:
            out["median_us"] = round(us, 3)
        elif _str_or_none(bench.get("no_time")):
            # why the node has no time (its run's outputs failed)
            out["no_time"] = _cut(bench["no_time"], COMPACT_TEXT_CHARS)
        out["bench_match"] = n.get("bench_match")
    prof = n.get("profile")
    if isinstance(prof, dict):
        ns = _num((prof.get("summary") or {}).get("duration_ns"))
        if ns is not None:
            out["ncu_us"] = round(ns / 1000.0, 3)
        out["profile_match"] = n.get("profile_match")
    ver = n.get("verdict")
    if isinstance(ver, dict) and isinstance(ver.get("pass"), bool):
        text = "pass" if ver["pass"] else "fail"
        if _int_or_none(ver.get("tier")) is not None:
            text += f" tier {ver['tier']}"
        reasons = ver.get("reasons")
        if not ver["pass"] and isinstance(reasons, list) and reasons:
            text += f": {reasons[0]}"
        out["verdict"] = _cut(text, COMPACT_TEXT_CHARS)
        out["verdict_match"] = n.get("verdict_match")
    return out


def _agent_view(payload: dict, max_nodes: Optional[int], compact: bool,
                t0: float) -> dict:
    """The forest windowed to the newest ``max_nodes`` and/or compacted.

    Nothing is dropped silently: ``truncated`` counts what the window left out,
    the kept nodes whose parent is outside it, and the position rows dropped.
    ``counts`` stays the whole forest's. ``compact`` also drops ``refs`` (13 KB
    of the live reply); ``heads`` keeps yours."""
    nodes = payload["nodes"]
    if max_nodes is not None:
        newest = sorted(range(len(nodes)), key=lambda i: _sortkey(nodes[i]))
        keep = set(newest[-max_nodes:])
        kept = [n for i, n in enumerate(nodes) if i in keep]
        gone = [n for i, n in enumerate(nodes) if i not in keep]
        ids = {n["id"] for n in kept}
        names = {n.get("name") for n in kept}
        refs = payload["refs"]
        payload["nodes"] = kept
        payload["heads"] = {k: v for k, v in payload["heads"].items()
                            if k in names}
        payload["checkouts"] = {k: v for k, v in payload["checkouts"].items()
                                if k in names}
        payload["refs"] = [r for r in refs if r["name"] in names]
        payload["roots"] = [r for r in payload["roots"] if r in ids]
        payload["orphans"] = [r for r in payload["orphans"] if r in ids]
        payload["truncated"] = {
            "max_nodes": max_nodes, "total": len(nodes), "kept": len(kept),
            "dropped": len(gone),
            "dropped_events": sum(1 for n in gone if n["kind"] == "event"),
            "dropped_versions": sum(1 for n in gone if n["kind"] == "version"),
            "parents_outside": sum(1 for n in kept if n.get("parent")
                                   and n["parent"] not in ids),
            "refs_dropped": len(refs) - len(payload["refs"]),
            # left out before the window by the event limit and the version bound
            "beyond_limit": {"events": payload["counts"]["truncated_events"],
                             "versions": payload["counts"]["truncated_versions"]}}
    if compact:
        with_name = payload.get("name") is None
        payload["nodes"] = [compact_node(n, with_name)
                            for n in payload["nodes"]]
        payload.pop("refs", None)
        payload["compact"] = True
    payload.pop("elapsed_ms", None)
    payload["elapsed_ms"] = _ms(t0)
    return payload


# the dispatcher refuses any other key; docs live in serve/op_schemas.py
EXP_TREE_KEYS = frozenset({"name", "limit", "select", "compact", "max_nodes"})


def _op_exp_tree(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/exp_tree -> the experiment forest, everything a node needs.

      {}                          — every artifact's forest
      {name}                      — one artifact's forest
      {name, select: "<node id>"} — CHECK OUT that node: the next experiment
                                    on this artifact branches from it
      {limit}                     — newest-N EVENTS (default 400, max 2000).
                                    Synthesized version nodes are bounded
                                    SEPARATELY (``MAX_SYNTHETIC``), because
                                    they are the forest's oldest roots and a
                                    busy event log must not hide them; the
                                    two are reported as ``truncated_events``
                                    and ``truncated_versions``, and the total
                                    never exceeds ``MAX_LIMIT``.
      {compact: true}             — each node as COMPACT_NODE_KEYS, and no
                                    ``refs`` (an agent's view: ~250 B a node)
      {max_nodes: N}              — the newest N nodes of the forest (1..2000),
                                    with ``truncated`` counting the rest

    Without compact and max_nodes the reply is the web UI's, unchanged.

    One round trip renders the whole tree: each node carries its bench,
    profile summary and correctness verdict inline, and ``head`` names the
    node the next experiment will branch from.

    Hermetic: a named forest reads its indexed publications, related content/merge edges,
    actor heads and bench ledgers. A whole forest reads the full catalog views."""
    t0 = time.monotonic()
    name = body.get("name")
    if name is not None and (not isinstance(name, str) or not name
                             or len(name) > 200):
        return 400, {"ok": False, "stage": "request",
                     "error": "'name' must be a non-empty artifact name, or "
                              "absent for every artifact's forest"}
    mx = body.get("max_nodes")
    # with max_nodes and no limit, read at least that many events
    limit = body.get("limit", max(DEFAULT_LIMIT, mx) if isinstance(mx, int)
                      and not isinstance(mx, bool) and mx <= MAX_LIMIT else DEFAULT_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= MAX_LIMIT:
        return 400, {"ok": False, "stage": "request",
                     "error": f"'limit' must be an int 1..{MAX_LIMIT}"}
    select = body.get("select")
    if select is not None and (not isinstance(select, str) or not select
                               or len(select) > 200):
        return 400, {"ok": False, "stage": "request",
                     "error": "'select' must be an experiment node id (the "
                              "node to check out), or absent"}
    compact = body.get("compact", False)
    if not isinstance(compact, bool):
        return refuse(400, "request", "bad_request",
                      "'compact' must be true or false (true: each node as a "
                      "small fixed key set)")
    max_nodes = body.get("max_nodes")
    if max_nodes is not None and (isinstance(max_nodes, bool)
                                  or not isinstance(max_nodes, int)
                                  or not 1 <= max_nodes <= MAX_LIMIT):
        return refuse(400, "request", "bad_request",
                      f"'max_nodes' must be an int 1..{MAX_LIMIT} (the newest "
                      "nodes kept), or absent for the whole forest")

    from lineinfo_split.items import actor_refs
    who = cfg.actor if isinstance(cfg.actor, str) and cfg.actor else "unknown"
    selected = None
    if select is not None:
        try:
            item = items.get(cfg.data_dir, "event", select)
        except items.ItemError as e:
            if e.code != "bad_item_id":
                return refuse(409, "select", e.code, f"experiment node {select!r} cannot "
                              f"be read ({e}), so it cannot be checked out")
            item = None                   # not an event id at all
        ev = item.get("meta") if item is not None else None
        if not isinstance(ev, dict):
            # a stale id in a bookmarked UI must not read as "you moved"
            return 404, {"ok": False, "stage": "select", "code": "unknown_node",
                         "error": f"unknown experiment node {select!r} — "
                                  "only recorded events can be checked "
                                  "out (a synthesized version node has no "
                                  "event to branch from yet)"}
        ev_name = _str_or_none(ev.get("name"))
        if ev_name is None:
            # only a corrupt log has an unnamed event
            return 409, {"ok": False, "stage": "select",
                         "error": f"experiment node {select!r} names no "
                                  "artifact — it cannot be checked out"}
        # Moves this actor's ref only, marked as a checkout: files are not
        # restored, so _resolve_parent treats the next edge as declared.
        actor_refs.move_head(cfg.data_dir, who, ev_name, select,
                             version_id=_str_or_none(ev.get("version_id")),
                             checkout=True)
        selected = {
            "name": ev_name, "node": select, "actor": who,
            "version_id": _str_or_none(ev.get("version_id")),
            "restores_state": False,
            "note": "the branch point moved; the working artifact, source, "
                    "cubin and patch stack were NOT changed. Work from "
                    "here (POST /api/checkout {name, version_id}) makes "
                    "this node's state the working copy.",
        }

    from .agent_copy import all_copies, copies_of
    from ..items.run_pages import is_store
    narrow = name is not None and is_store(cfg.data_dir)
    safe_component = name not in ('.', '..') and '/' not in name and '\0' not in name if narrow else False
    copies = (copies_of(cfg.data_dir, cfg.workdir, name) if safe_component else {}) \
        if narrow else all_copies(cfg.workdir)
    scope = ({name} | {copy for copy, base in copies.items() if base == name}) if name is not None else None
    from ..versions import catalog_versions, load_catalog
    if narrow:
        catalog_rows = catalog_versions(cfg.data_dir, artifacts=scope)
        events, related = _named_events(cfg.data_dir, scope, (desc.get('id') for desc in catalog_rows))
        gone, refit, hid, merged_n = _merged_away(cfg.data_dir, related, indexed=True)
    else:
        try:
            related = events = load_xindex(cfg.data_dir, shared=True)['events']
            catalog_rows = load_catalog(cfg.data_dir).get('versions') or []
        except items.ItemError as e:        # a store busy for a moment: ask again, never an empty tree
            if e.code not in views.BUSY:
                raise
            return views.busy_refusal('the whole history', e)
        gone, refit, hid, merged_n = _merged_away(cfg.data_dir, events)
    gone_vids = {event.get('version_id') for event in related
                 if event.get('id') in gone and event.get('version_id')}
    events = [event for event in events if event.get('id') not in gone
              and (scope is None or event.get('name') in scope)]
    events = sorted(events, key=_sortkey)
    truncated = max(0, len(events) - limit)
    events = events[-limit:]
    nodes = [_node_from_event(e) for e in events]
    for n in nodes:
        # an edge onto a replaced event lands on its replacement
        p, hops = n.get("parent"), 0
        while p in gone and hops < 64:
            p, hops = gone[p], hops + 1
        if p != n.get("parent"):
            n["parent"] = p if p != n["id"] else None
        if n["id"] in refit:
            # merge undone at read time: hang off what it was built on
            n["parent"], n["parent_version_id"], n["parent_source"] = \
                refit[n["id"]]
        n.pop("merged_n", None)
        if n["id"] in hid:
            n["merged_from"] = hid[n["id"]]
            n["merged_n"] = merged_n[n["id"]]
    claimed = {n["version_id"] for n in nodes if n.get("version_id")}
    claimed |= gone_vids        # a merged-away build is no catalog root

    if narrow:
        known = {desc.get('id') for desc in catalog_rows}
        missing = {node.get('version_id') for node in nodes} - known
        catalog_rows += catalog_versions(cfg.data_dir, vids=missing)
    descs = {}
    synth_budget = max(0, min(MAX_SYNTHETIC, MAX_LIMIT - len(nodes)))
    synth_dropped = 0
    for desc in catalog_rows:
        if not isinstance(desc, dict):
            continue
        vid = _str_or_none(desc.get("id"))
        if vid is None:
            continue
        descs[vid] = desc
        art = artifact_of(desc)
        if scope is not None and art not in scope:
            continue
        if vid in claimed:
            continue
        if synth_budget <= 0:
            synth_dropped += 1
            continue
        synth_budget -= 1
        nodes.append(_node_from_version(desc, art))

    for n in nodes:
        if n.get("name") in copies and not n.get("copy_of"):
            n["copy_of"] = copies[n["name"]]
    for n in nodes:
        d = descs.get(n.get("version_id"))
        if d is not None:
            n["cubin_sha256"] = _str_or_none(
                (d.get("hashes") or {}).get("cubin_sha256"))
            if n.get("label") is None:
                n["label"] = _str_or_none(d.get("label"))
            if n.get("arch") is None:
                n["arch"] = _str_or_none((d.get("target") or {}).get("arch"))
            if n.get("name") is None:
                n["name"] = artifact_of(d)
            if n.get("created_at") is None:
                n["created_at"] = _str_or_none(d.get("created_at"))
            if n.get("focus") is None:
                # the descriptor is authoritative for older events
                from ..versions import focus_of
                f = focus_of(d)
                if f:
                    n["focus"] = f
            # A single-kernel cubin has one kernel to be correct about, so that
            # kernel's row is the build's result.
            ni = (d.get("stats") or {}).get("n_instructions")
            if isinstance(ni, int) and not isinstance(ni, bool) and ni >= 0:
                n["n_instructions"] = ni
            fns = (d.get("target") or {}).get("functions")
            if isinstance(fns, list):
                n["kernel_count"] = len(fns)
                if len(fns) == 1 and isinstance(fns[0], str):
                    n["only_kernel"] = fns[0]
        else:
            n["cubin_sha256"] = None
            # cannot be checked out into a working state
            n["version_missing"] = True

    _link(nodes)

    bench, profile, verdict, notes = _build_joins(
        cfg, {n["name"] for n in nodes if n.get("name")}, nodes=nodes if narrow else None)
    for n in nodes:
        sha, vid = n.get("cubin_sha256"), n.get("version_id")
        fn = n.get("function") or n.get("only_kernel")
        for key, join in (("bench", bench), ("profile", profile),
                          ("verdict", verdict)):
            value, match = join.get(sha, vid, fn)
            if isinstance(value, dict) and value.get("_withheld"):
                value, match = None, None
            n[key] = value
            n[key + "_match"] = match

    alive = {n["id"] for n in nodes}
    # heads/checkouts are the requesting actor's; refs carry every actor's rows
    actor_rows = (row for kernel in sorted(scope) for row in actor_refs.rows(cfg.data_dir, kernel)) \
        if narrow else actor_refs.rows(cfg.data_dir)
    ref_rows = [row for row in actor_rows if row['event_id'] in alive
                and (scope is None or row['name'] in scope)]
    payload = {
        "ok": True, "stage": "done", "schema": XINDEX_SCHEMA,
        "name": name, "nodes": nodes, "actor": who,
        "heads": {r["name"]: r["event_id"] for r in ref_rows
                  if r["actor"] == who},
        "checkouts": {r["name"]: r["event_id"] for r in ref_rows
                      if r["actor"] == who and r.get("checkout")},
        "refs": [{"actor": r["actor"], "name": r["name"],
                  "event_id": r["event_id"],
                  "checkout": bool(r.get("checkout")),
                  "t": _int_or_none(r.get("t"))} for r in ref_rows],
        "selected": selected,
        # an orphan's parent is real but outside the window: not a root
        "roots": [n["id"] for n in nodes
                  if not n.get("parent") and not n.get("parent_inferred")],
        "orphans": [n["id"] for n in nodes
                    if not n.get("parent") and n.get("parent_inferred")],
        "store_id": _store_id(cfg.data_dir),
        "counts": {"events": sum(1 for n in nodes if n["kind"] == "event"),
                   "versions": sum(1 for n in nodes if n["kind"] == "version"),
                   "truncated_events": truncated,
                   "truncated_versions": synth_dropped},
        "limit": limit, "max_events": MAX_EVENTS,
        **({"notes": notes} if notes else {}),
        "elapsed_ms": _ms(t0),
    }
    if compact or max_nodes is not None:
        payload = _agent_view(payload, max_nodes, compact, t0)
    return 200, payload
