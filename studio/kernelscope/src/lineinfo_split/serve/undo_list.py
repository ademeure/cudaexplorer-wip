"""The per-person undo list (docs/ux/HISTORY_STATE_CONTRACTS.md §2.3, §2.9).

One list per (person, target) in the target's ``positions`` head (kind ``undo``,
through marks.py): ``{entries: [{state, label, t, patch_id?}], cursor, tips}``. Entries
are states, never drafts; unbuilt text rides on its state (serve/drafts.py).

The dispatcher updates it around every ``TRACKED_OPS`` op for the request's
principal. A step that changed the state pushes it, cutting entries after the
cursor (they stay in History; the newest ``MAX_TIPS`` become ``tips``), and the
reply carries ``undo: {pushed, cut}``. A step onto the state next to the cursor
(an edit applied back to the state before it) moves the cursor there instead,
as an arrow does. The arrows (``checkout``/``patch_history
activate`` with ``via``) only move the cursor, rewriting the entry when they
landed on an equivalent version, or on a project target's build of the state's
files. A plain build within the merge window of a
plain-build newest entry overwrites it (serve/history_merge.py). An inline SASS
source's build is a marker build (``marker``), which never merges, and the patch of
the marker build it follows replaces that build's entry, so a Build is one step
, except on a project target. The first step
also records the prior state, and the list keeps ``MAX_ENTRIES``.

The ``undo_list`` op answers per entry ``how`` (``instant`` via ``patch_history
activate`` with its ``patch_id``, else ``rebuild`` via ``checkout``), the cursor,
``undo_to``/``redo_to`` and the working state.
"""
from __future__ import annotations

import collections
import difflib
import os
import threading
from rsi_core import forksafe
import time
from typing import Optional, Tuple

from .history_merge import BUILD_OPS, in_window
from .validate import _req_name

UNDO_LIST_KEYS = frozenset({"name"})

KIND = "undo"
MAX_ENTRIES = 100
MAX_TIPS = 10


def _tracked_ops() -> frozenset:
    from .exptree import TREE_OPS
    return frozenset(TREE_OPS) | frozenset(("patch_history",
                                            "compileiq_apply",
                                            "project_build_upgrade"))


PROJECT_FROM_REPLY = "\0from-reply"
# project ops name their target by (id, target)
_PROJECT_OPS = ("project_build", "project_build_upgrade")
# ops whose state the person names (a version, a bookmark, a patch from the list): their step is never taken for
# an undo or a redo made another way, whatever stands next to the cursor. patch_history counts only for its
# activate: its undo and redo name no state, the serve takes the parent or the child.
_PICK_OPS = ("checkout", "reset", "patch_history")


def _picks(op_name: str, body: dict, via) -> bool:
    """Whether this step is a state the person picked by name (_PICK_OPS), and so a step of its own; an arrow (``via``)
    never is, even one that missed its entry."""
    if via is not None or op_name not in _PICK_OPS:
        return False
    return op_name != "patch_history" or body.get("op") == "activate"


def _person(actor) -> Optional[str]:
    return actor if isinstance(actor, str) and actor and actor != "unknown" \
        else None


def tracked(op_name: str, body, actor, workdir: Optional[str] = None,
            data_dir: Optional[str] = None) -> Optional[str]:
    if op_name not in _tracked_ops() or not _person(actor) \
            or not isinstance(body, dict):
        return None
    if op_name == "sass_textedit" and (body.get("dump_only")
                                       or body.get("dry_run")):
        return None
    if op_name in _PROJECT_OPS:
        pid, tid = body.get("id"), body.get("target")
        if not (isinstance(pid, str) and pid):
            return None
        if not (isinstance(tid, str) and tid):
            # a single-target project build names its target in the reply; a
            # build-all names several and is not tracked
            return PROJECT_FROM_REPLY
        from .project2_store import artifact_name
        return artifact_name(pid, tid)
    raw = body.get("name")
    if not isinstance(raw, str) or not raw:
        return None
    name, err = _req_name(body)
    if err is not None or not name:
        return None
    if op_name in ("checkout", "reset") and workdir:
        # an agent's checkout moves its own copy (serve/agent_copy.py)
        from .agent_copy import landing
        return landing(workdir, name, actor, data_dir)[0]
    return name


def produced(op_name: str, payload: dict, pre: Optional[dict]
             ) -> Optional[dict]:
    """``{state, patch}`` the op produced, from its reply (decided under its
    locks), or None. Never a re-read afterwards: with two serves on one workdir
    another writer's publish could be recorded as yours."""
    if op_name == "patch_history":
        pid = payload.get("patch_id")
        if pid is None:
            act = payload.get("active_patch")
            pid = act if isinstance(act, int) else None
        if pid is None:
            return None
        if pid:
            vid = payload.get("version_id")
            return {"state": vid, "patch": int(pid)} if isinstance(
                vid, str) and vid else None
        # p0: the base, read before the op under the lane lock
        base = (pre or {}).get("version")
        return {"state": base, "patch": 0} if base else None
    if op_name == "kernel_new":
        # a template's inline SASS is applied at creation: the kernel stands on that patch
        isp = payload.get("inline_sass_patch")
        if isinstance(isp, dict) and isp.get("version_id") and isinstance(
                isp.get("patch_id"), int) and isp["patch_id"] > 0:
            return {"state": isp["version_id"], "patch": isp["patch_id"]}
    vid = payload.get("version_id")
    if not (isinstance(vid, str) and vid):
        return None
    pid = payload.get("patch_id")
    if op_name in ("recompile", "recompile_upgrade", "project_build",
                   "project_build_upgrade", "kernel_new", "import_binary"):
        pid = 0
    return {"state": vid, "patch": int(pid) if isinstance(pid, int) else 0}


def _working(cfg, name: str) -> Optional[dict]:
    from .checkout_ops import working_state
    try:
        return working_state(cfg, name)
    except Exception:
        return None


def pre_state(cfg, op_name: str, body, actor) -> Optional[dict]:
    """The working state before a tracked op, or None; never raises."""
    try:
        name = tracked(op_name, body, actor, getattr(cfg, "workdir", None),
                   getattr(cfg, "data_dir", None))
        if name == PROJECT_FROM_REPLY:
            return _project_pre(cfg, body.get("id"))
        return _working(cfg, name) if name else None
    except Exception:
        return None


def _project_pre(cfg, pid) -> Optional[dict]:
    """``{"targets": {artifact: working state}}`` before a project build-all, so
    a target's first build-all leaves something to undo to."""
    import json as _json
    from .project_ops import _ID_RE
    from .project2_store import artifact_name
    if not (isinstance(pid, str) and _ID_RE.match(pid)):
        return None
    try:
        with open(os.path.join(cfg.data_dir, "projects", pid + ".json")) as f:
            doc = _json.load(f)
    except (OSError, ValueError):
        return None
    out = {}
    for t in (doc.get("targets") or []) if isinstance(doc, dict) else []:
        tid = t.get("id") if isinstance(t, dict) else None
        if isinstance(tid, str) and tid:
            name = artifact_name(pid, tid)
            ws = _working(cfg, name)
            if ws and ws.get("state"):
                out[name] = ws
    return {"targets": out}


def _entry(state: str, label: str, patch: int) -> dict:
    e = {"state": state, "label": label, "t": int(time.time())}
    if patch:
        e["patch_id"] = int(patch)
    return e


def _unfresh(ents: list) -> list:
    """The entries with no ``fresh`` mark: a person can stand on each of them now."""
    return [{k: v for k, v in e.items() if k != "fresh"} for e in ents]


def _unfresh_list(cfg, actor, name: str) -> None:
    """Clear the ``fresh`` mark of ``name``'s list after a tracked op that left the state where it was (or a refused
    patch), which leaves the person on that marker; it writes only when an entry carries the mark."""
    from ..marks import position, update_position
    person = _person(actor)
    doc = position(cfg.data_dir, person, name, KIND)
    if not any(isinstance(e, dict) and e.get("fresh") for e in ((doc or {}).get("entries") or [])):
        return

    def _fn(cur_doc):
        d = _clean(cur_doc)
        return dict(d, entries=_unfresh(d["entries"]))
    update_position(cfg.data_dir, person, name, KIND, _fn)


def after_refusal(cfg, actor, op_name: str, body) -> None:
    """A refused inline SASS patch leaves the person on its marker build, with the refusal on screen, so that
    marker is a state they stood on and no later patch folds it (a "Build anyway"
    retry). A recompile followed by its own patch with only untracked steps between (the page's Build, or
    the same two calls over MCP) still folds, since nothing tells the serve the person looked at it."""
    if op_name != "inline_sass":
        return
    name = tracked(op_name, body, actor, getattr(cfg, "workdir", None), getattr(cfg, "data_dir", None))
    if name and name != PROJECT_FROM_REPLY:
        _unfresh_list(cfg, actor, name)


def _project_owner_of(cfg, name: str):
    from .artifact_ops import _project_owner
    return _project_owner(cfg, name)


def _marker_build(payload: dict) -> bool:
    """Whether a build's reply is an inline SASS source's marker build, the one its patch
    (``inline_sass``) lands on next, by the test mcp_versions uses to chain that patch."""
    from .catalog_ops import _inline_blocks
    return _inline_blocks(payload) > 0


def _label(op_name: str, body: dict, payload: dict, ws: dict) -> str:
    pid = ws.get("patch") or payload.get("patch_id")
    p = f" p{pid}" if pid else ""
    if op_name in BUILD_OPS:
        return "build"
    if op_name == "sass_textedit":
        return "SASS edit" + p
    if op_name == "inline_sass":
        return "inline SASS" + p
    if op_name == "kbox_reschedule":
        return "reschedule" + p
    if op_name == "compileiq_apply":
        return "CompileIQ" + p
    if op_name == "patch_history":
        return ("SASS" + p) if pid else "SASS original"
    if op_name == "checkout":
        if payload.get("rebuilt_from_source"):
            return "rebuilt from %s's source" % str(
                payload.get("from_state") or body.get("version_id"))[:10]
        return "work from " + str(body.get("version_id") or "")[:10]
    if op_name == "reset":
        rs = payload.get("reset") if isinstance(payload.get("reset"), dict) else {}
        return "reset to " + str(rs.get("label") or rs.get("to") or "")[:40]
    if op_name == "import_binary":
        return "import"
    if op_name == "kernel_new":
        return "new kernel"
    return op_name


def _empty() -> dict:
    return {"entries": [], "cursor": -1, "tips": []}


def _clean(doc) -> dict:
    """A stored doc made safe to index (a hand-edited or old row reads as the nearest valid list)."""
    if not isinstance(doc, dict):
        return _empty()
    ents = [e for e in (doc.get("entries") or [])
            if isinstance(e, dict) and isinstance(e.get("state"), str)]
    cur = doc.get("cursor")
    if not isinstance(cur, int) or isinstance(cur, bool):
        cur = len(ents) - 1
    cur = max(-1, min(cur, len(ents) - 1)) if ents else -1
    if ents and cur < 0:
        cur = 0
    tips = [t for t in (doc.get("tips") or []) if isinstance(t, str)]
    return {"entries": ents, "cursor": cur, "tips": tips[-MAX_TIPS:]}


def _plain_build(e: dict) -> bool:
    return e.get("label") == "build" and not e.get("patch_id") \
        and "was" not in e


def _push(doc: dict, entry: dict, pre: Optional[dict], merge_s: int = 0,
          kept=None, fold: bool = False, pick: bool = False) -> Tuple[dict, dict]:
    """``(new doc, what happened)`` for one step. With ``merge_s``, a plain build
    inside the window of a plain-build newest entry at the cursor, which
    ``_kept`` does not protect, overwrites it (``t0`` stays the window start,
    ``merged`` counts builds) and the reply says ``merged: {from}``. With ``fold``
    (an inline SASS patch), a patch of the fresh marker build the cursor stands on (the
    one the last build pushed, which no one stood on since) replaces that entry, so one
    Undo goes back to before the edit; the reply says
    ``folded: {from}``. A step onto the state of the entry just before or after
    the cursor moves the cursor there instead, as an arrow does, and the reply
    says ``moved``, unless it is a ``pick``: a state the person named (_PICK_OPS) is a
    step of its own, so its Undo comes back. Every other step leaves no entry fresh."""
    d = _clean(doc)
    ents, cur = d["entries"], d["cursor"]
    if not ents and pre and pre.get("state") and pre["state"] != entry["state"]:
        ents = [_entry(pre["state"], "where you started", pre.get("patch") or 0)]
        cur = 0
    if ents and ents[cur]["state"] == entry["state"]:
        # a step back onto the cursor's own state (the working state moved by an op this list does not track,
        # such as a bulk rebuild): the person stood elsewhere meanwhile, so nothing is fresh
        return dict(d, entries=_unfresh(ents)), {}
    # not judged by ``kept``: that rule keeps the list agreeing with a tree merge, which deletes events, while the
    # folded marker build stays in History. A Build that reuses its marker build (the same source built again) has
    # the earlier patch hanging off it, which ``kept`` would read as kept.
    folds = bool(fold and ents and cur == len(ents) - 1 and ents[cur].get("marker") and ents[cur].get("fresh")
                 and _plain_build(ents[cur])
                 and pre and pre.get("state") == ents[cur]["state"] and not pre.get("patch"))
    # a marker never merges: the fold then drops the state it merged away. An unpatched marker is a state a person
    # stood on (a refused Build, a kernel made by an API build, the page's build when it opened the kernel), so a
    # refused try stays an undo stop of its own (else a new kernel's first Build would leave nothing to undo)
    last = ents[cur] if ents else {}
    t0 = last.get("t0", last.get("t"))
    merges = bool(merge_s and ents and cur == len(ents) - 1 and _plain_build(entry) and _plain_build(last)
                  and not entry.get("marker") and not last.get("marker")
                  and in_window(t0, entry.get("t", 0), merge_s) and not (kept and kept(last["state"])))
    # A step onto the state just before or just after the cursor is an undo or a redo made another way, such as the
    # SASS editor applying its Ctrl+Z text, which reuses that state: the cursor moves there as an arrow
    # would, and nothing is cut. A cursor entry the fold or the merge window would drop goes, as they drop it, so the
    # list still agrees with History's merge. A state the person picked by name is a step of its own, as before
    # (after Work from here, Undo comes back).
    near = None if pick else next(
        (i for i in (cur - 1, cur + 1) if 0 <= i < len(ents) and ents[i]["state"] == entry["state"]), None)
    if near is not None:
        kept_ents = ents[:cur] if folds or merges else ents
        return ({"entries": _unfresh(kept_ents), "cursor": near, "tips": d["tips"]},
                {"moved": "undo" if near < cur else "redo", "cursor": near})
    if folds:
        built = ents[cur]["state"]
        return ({"entries": _unfresh(ents[:cur]) + [entry], "cursor": cur, "tips": d["tips"]},
                {"pushed": entry["state"], "cursor": cur, "folded": {"from": built}})
    if merges:
        ents = _unfresh(ents[:cur]) + [dict(entry, t0=t0, merged=int(last.get("merged") or 1) + 1)]
        return ({"entries": ents, "cursor": cur, "tips": d["tips"]},
                {"pushed": entry["state"], "cursor": cur, "merged": {"from": last["state"]}})
    cut = ents[cur + 1:] if ents else []
    ents = _unfresh(ents[:cur + 1] if ents else []) + [entry]
    cur = len(ents) - 1
    if len(ents) > MAX_ENTRIES:
        drop = len(ents) - MAX_ENTRIES
        ents, cur = ents[drop:], cur - drop
    tips = d["tips"]
    for c in cut:
        if c["state"] not in tips and c["state"] != entry["state"]:
            tips.append(c["state"])
    out = {"entries": ents, "cursor": cur, "tips": tips[-MAX_TIPS:]}
    did = {"pushed": entry["state"], "cursor": cur}
    if cut:
        # in list order: the first is where redo would have gone, the last the branch tip
        did["cut"] = [{"state": c["state"], "label": c.get("label")}
                      for c in cut]
    return out, did


def _move(doc: dict, via: str, requested: str, now: dict, label: str
          ) -> Tuple[Optional[dict], dict]:
    """``(new doc, what happened)`` for an arrow that reached ``now`` asking for
    ``requested``; ``(None, {})`` when no entry matches (the caller pushes)."""
    d = _clean(doc)
    ents, cur = d["entries"], d["cursor"]
    if not ents:
        return None, {}
    rng = range(cur, -1, -1) if via == "undo" else range(cur, len(ents))
    hit = next((i for i in rng if ents[i]["state"] == requested), None)
    if hit is None:
        return None, {}
    did = {"moved": via, "cursor": hit}
    if now["state"] != requested:
        # only an exact arrival moves (checkout refuses inexact arrows, but a project target's
        # arrow can only build its source again); else it is a step
        if not (now.get("same_cubin") or now.get("rebuilt")):
            return None, {}
        # the same cubin under a new id, or a source rebuild: the entry becomes it
        e = dict(ents[hit], state=now["state"], was=requested)
        if now.get("patch"):
            e["patch_id"] = int(now["patch"])
        else:
            e.pop("patch_id", None)
        ents[hit] = e
        did["rewritten"] = {"from": requested, "to": now["state"]}
        # an arrival on the state a neighbouring entry holds is that entry: two steps in a row
        # never name one state, or the arrow between them would move nothing
        if hit + 1 < len(ents) and ents[hit + 1]["state"] == e["state"]:
            del ents[hit + 1]
        if hit > 0 and ents[hit - 1]["state"] == e["state"]:
            del ents[hit]
            hit -= 1
        did["cursor"] = hit
    return {"entries": _unfresh(ents), "cursor": hit, "tips": d["tips"]}, did


def _kept(data_dir: str, actor, name: str, state: str,
          new_state: str) -> bool:
    """Whether ``state``'s entry must not be merged away, by the experiment
    tree's rule (``history_merge.event_kept``) so both lists agree. The tree
    records first, so ``new_state`` is already logged as the replacement."""
    from .history_merge import event_kept, state_kept
    if state_kept(data_dir, state, name):
        return True
    from .. import items
    from lineinfo_split.items import actor_refs
    who = actor if isinstance(actor, str) and actor else None
    # another actor standing on the state keeps it, after its event left the log too: a head
    # keeps its event's version, and the tree's writer never merges into an event it cannot find
    if actor_refs.stands_on(data_dir, name, state, but=who):
        return True
    # the event items, the truth the tree's writer judges by, never the view: this kernel's
    # events of the state (an event is published under its own kernel), each asked whether an
    # event other than the replacement hangs off it, through the derived index
    from .history_merge import has_child
    mine = [d["meta"] for d in items.list_items(data_dir, "event", kernel=name)
            if isinstance(d.get("meta"), dict) and d["meta"].get("version_id") == state
            and d["meta"].get("name") == name]
    if not mine:
        return False
    # a head lives in its own kernel's actors head and names that kernel's events (exp_tree
    # select and _publish_event move it there), so only this kernel's heads can stand on them
    refs = actor_refs.rows(data_dir, name)
    return any(event_kept(data_dir, e, (), refs, own=(who, name), kept_vids=set(),
                          parents={e.get("id")} if has_child(data_dir, e.get("id"),
                                                               but_version=new_state)
                          else set())
               for e in mine)


def after_op(cfg, actor, op_name: str, body, payload, pre: Optional[dict]
             ) -> Optional[dict]:
    """Push or move after a successful tracked op -> the reply's ``undo``, or
    None. Raises when the target's positions head cannot be written."""
    name = tracked(op_name, body, actor, getattr(cfg, "workdir", None),
                   getattr(cfg, "data_dir", None))
    if not name or not isinstance(payload, dict):
        return None
    if name == PROJECT_FROM_REPLY and isinstance(payload.get("builds"), list):
        # a build-all: every target that rebuilt is a step, even if another failed
        return _after_build_all(cfg, actor, payload["builds"],
                                (pre or {}).get("targets") or {})
    if payload.get("ok") is not True:
        return None
    if name == PROJECT_FROM_REPLY:
        name = payload.get("artifact_name")
        if not (isinstance(name, str) and name):
            return None
        pre = ((pre or {}).get("targets") or {}).get(name)
    via = body.get("via") if op_name in ("checkout", "patch_history") else None
    if via not in ("undo", "redo"):
        via = None
    now = produced(op_name, payload, pre)
    if via is None and (not now or not now.get("state")
                        or (pre is not None and pre.get("state") == now["state"])):
        # a tracked op that changed nothing (a same-state checkout replies `unchanged` with no version): the person
        # stands on that marker, so a patch after it is its own step
        _unfresh_list(cfg, actor, name)
        return None
    if not now or not now.get("state"):
        return None
    label = _label(op_name, body, payload, now)
    requested = (body.get("version_id") if op_name == "checkout"
                 else now["state"]) or now["state"]
    if op_name in ("checkout", "reset") and (payload.get("same_cubin_as")
                                  or payload.get("same_cubin_base")):
        now = dict(now, same_cubin=True)
    elif op_name == "checkout" and payload.get("project_write") and (
            payload.get("rebuilt_from_source") is True or payload.get("same_source_as")):
        # a project target has no frozen bytes to bring back: its arrow builds the state's
        # files (reset_ops._reset_project), and the entry becomes what that build made, or the
        # state stood on when the two differ only in how they were built
        now = dict(now, rebuilt=True)
    from .history_merge import window_s
    merge_s = window_s(cfg.data_dir) if op_name in BUILD_OPS else 0
    entry = _entry(now["state"], label, now.get("patch") or 0)
    if op_name in BUILD_OPS and _marker_build(payload):
        # fresh: this build just pushed it, so no one stood on it yet; every later step clears that (_unfresh)
        entry.update(marker=True, fresh=True)
    # Only a fresh marker folds: one a build that changed nothing left in place, or an arrow landed on, is a state
    # the person stood on. A project target folds nothing: its Undo from a
    # patch rebuilds source (reset_ops._reset_project), which refuses while the patch is on, so it keeps the
    # marker build's entry.
    fold = op_name == "inline_sass" and _project_owner_of(cfg, name) is None

    def _step(kept, box):
        def _fn(doc):
            if via is not None:
                new, did = _move(doc, via, requested, now, label)
                if new is not None:
                    box.update(did)
                    return new
            new, did = _push(doc, entry, pre, merge_s=merge_s, kept=kept, fold=fold,
                             pick=_picks(op_name, body, via))
            box.update(did)
            return new
        return _fn

    box = _update_judged(cfg.data_dir, _person(actor), name, _step,
                         lambda s: _kept(cfg.data_dir, actor, name, s, now["state"]))
    return dict(box) if box else None


class _Moved(Exception):
    """The positions head moved since its answers were judged, so the step asks about another
    state; the update leaves without writing and is judged again."""


# How many times a step is judged again when its positions head moves between the judging and the
# write. Each try costs one head read and the judging of one state, so a few are cheap.
_JUDGE_TRIES = 3


def _update_judged(data_dir: str, person: str, name: str, step, judge) -> dict:
    """Run ``step(kept, box)``'s position update with ``kept`` answered by ``judge(state)``, which
    renders views and lists the store, so it never runs under the heads lock: the states the step
    asks about are judged first, on a lock-free read of the head, and the update under the lock
    uses only those answers. When the head moved so the step asks about another state, the update
    writes nothing and is judged again; past ``_JUDGE_TRIES`` an unjudged state reads as kept,
    because keeping an entry is the safe side (it is never merged away). -> the step's ``box``."""
    import copy as _copy
    from ..marks import position, update_position
    from .. import items

    for attempt in range(_JUDGE_TRIES):
        observed = items.metadata_stamp(data_dir)
        answers: dict = {}

        def _ask(state):
            if state not in answers:
                answers[state] = bool(judge(state))
            return answers[state]
        step(_ask, {})(_copy.deepcopy(position(data_dir, person, name, KIND)))
        last = attempt == _JUDGE_TRIES - 1

        def _known(state):
            # The answer depends on other people's bookmarks, runs and history too. Recheck
            # the store's generation under the positions lock before merging away an old step.
            if items.metadata_stamp(data_dir) != observed:
                if last:
                    return True
                raise _Moved
            if state in answers:
                return answers[state]
            if last:
                return True
            raise _Moved
        box: dict = {}
        try:
            update_position(data_dir, person, name, KIND, step(_known, box))
        except _Moved:
            continue
        return box
    return {}


def _after_build_all(cfg, actor, rows: list, pres: dict) -> Optional[dict]:
    """Each target a build-all rebuilt (a row with ``name`` and ``version_id``)
    is a step; fresh or failed targets move nothing."""
    from .history_merge import window_s
    pushed = []
    merge_s = window_s(cfg.data_dir)
    for row in rows:
        if not (isinstance(row, dict) and row.get("ok") is True):
            continue
        name, vid = row.get("name"), row.get("version_id")
        if not (isinstance(name, str) and name and isinstance(vid, str)
                and vid):
            continue
        pre = pres.get(name) if isinstance(pres, dict) else None
        if pre and pre.get("state") == vid:
            continue

        def _step(kept, box, vid=vid, pre=pre):
            def _fn(doc):
                new, did = _push(doc, _entry(vid, "build", 0), pre,
                                 merge_s=merge_s, kept=kept)
                box.update(did)
                return new
            return _fn
        box = _update_judged(cfg.data_dir, _person(actor), name, _step,
                             lambda s, name=name, vid=vid: _kept(cfg.data_dir, actor, name,
                                                                 s, vid))
        if box.get("pushed"):
            pushed.append({"name": name, "pushed": vid,
                           **({"cut": box["cut"]} if box.get("cut") else {}),
                           **({"merged": box["merged"]}
                              if box.get("merged") else {})})
    return {"targets": pushed} if pushed else None


# The source each drafted state was built from: finding it parses the state's whole frozen
# artifact (1.8-2.3 s and ~500 MB for a 53 MB megakernel version), which a list read in the serve
# would hold the GIL for at every step. Kept by the publication of the version item it came from,
# ``(realpath of the data dir, <id>@<nonce>) -> (target, source)``, and served only while that
# publication is the item's live one, so a delete, a replace or an expiry is never answered from
# here, whoever made it. Only a found source is kept; :func:`forget` drops a target's early.
_SOURCES: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_SOURCES_LOCK = forksafe.fresh(threading.Lock())
_SOURCES_MAX = 64


def forget(data_dir: str, name: str) -> None:
    """Drop the sources this process keeps for target ``name`` (its removal)."""
    root = os.path.realpath(data_dir)
    with _SOURCES_LOCK:
        for key in [k for k, v in _SOURCES.items() if k[0] == root and v[0] == name]:
            del _SOURCES[key]


def _publication(data_dir: str, name: str, vid: str):
    """``(base version id, <id>@<nonce> of its live item)`` of the build state ``vid`` of target
    ``name`` comes from (a patch state's base), or None when it has none live."""
    from .. import items
    from ..versions import descriptor_of, version_item
    desc = descriptor_of(data_dir, vid, kernel=name) or {}
    lin = desc.get("lineage") or {}
    base = lin.get("parent_id") if (desc.get("capabilities") or {}).get(
        "source_recompilable") is False else vid
    it = version_item(data_dir, base, kernel=name) if isinstance(base, str) else None
    if it is None:
        return None
    try:
        return base, os.path.basename(items.item_dir(data_dir, "version", it["id"]))
    except items.ItemError:
        return None                         # removed since it was found


def _source_of(data_dir: str, name: str, vid: str, cache: dict) -> Optional[str]:
    """The source a state of target ``name`` was built from (a patch state's base's), or None when
    its version is gone."""
    if vid in cache:
        return cache[vid]
    from ..versions import resolve_snapshot
    src = pub = None
    try:
        pub = _publication(data_dir, name, vid)
        if pub is not None:
            key = (os.path.realpath(data_dir), pub[1])
            with _SOURCES_LOCK:
                kept = _SOURCES.get(key)
                if kept is not None:
                    _SOURCES.move_to_end(key)
                    cache[vid] = kept[1]
                    return kept[1]
            _d, art = resolve_snapshot(data_dir, pub[0], require_cubin=False, kernel=name)
            if isinstance(art, dict):
                files = art.get("files") or []
                src = (files[0].get("orig_source") if files and isinstance(
                    files[0], dict) else None) or art.get("orig_source")
    except Exception:
        src = None
    cache[vid] = src if isinstance(src, str) else None
    # kept only while the publication it was read from is still the live one
    if cache[vid] is not None and pub == _publication(data_dir, name, vid):
        with _SOURCES_LOCK:
            _SOURCES[(os.path.realpath(data_dir), pub[1])] = (name, cache[vid])
            while len(_SOURCES) > _SOURCES_MAX:
                _SOURCES.popitem(last=False)
    return cache[vid]


def unbuilt_lines(draft_text: str, source: Optional[str]) -> int:
    """Draft lines no build has: the longer side of each difference against the source."""
    a = (source or "").splitlines()
    b = (draft_text or "").splitlines()
    n = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            n += max(i2 - i1, j2 - j1)
    return n


def read(cfg, actor, name: str) -> dict:
    """The list as the state bar reads it."""
    from ..marks import position
    from .drafts import _drafts_of
    from .patches import SHARD_PATCH_KIND, _load_patches
    who = _person(actor)
    d = _clean(position(cfg.data_dir, who, name, KIND) if who else None)
    # no workdir: nothing is instant, every step rebuilds (an activate would refuse)
    built = os.path.isdir(os.path.join(cfg.workdir, name))
    ws = (_working(cfg, name) or {}) if built else {}
    pj = _load_patches(cfg.workdir, name) if built else {}
    retained = {}
    for k, rec in ((pj.get("patches") or {}) if not pj.get("_load_error")
                   else {}).items():
        if isinstance(rec, dict) and str(k).isdigit() and rec.get(
                "kind") != SHARD_PATCH_KIND and isinstance(
                rec.get("version_id"), str):
            retained.setdefault(rec["version_id"], int(k))
    drafts = {}
    for dr in (_drafts_of(cfg.data_dir, name) if who else []):
        if dr.get("actor") == who and dr.get("editor", "source") == "source" \
                and isinstance(dr.get("base_state"), str):
            have = drafts.get(dr["base_state"])
            if have is None or (dr.get("t") or 0) > (have.get("t") or 0):
                drafts[dr["base_state"]] = dr
    srcs: dict = {}
    out = []
    for i, e in enumerate(d["entries"]):
        row = {k: e[k] for k in ("state", "label", "t", "patch_id", "was",
                                 "merged")
               if k in e}
        if e["state"] == ws.get("version"):
            row["how"], row["activate"] = "instant", 0
        elif e["state"] in retained:
            row["how"], row["activate"] = "instant", retained[e["state"]]
        else:
            row["how"] = "rebuild"
        dr = drafts.get(e["state"])
        if dr is not None:
            n = unbuilt_lines((dr.get("files") or {}).get("", ""),
                              _source_of(cfg.data_dir, name, e["state"], srcs))
            row["draft"] = {"id": dr.get("id"), "t": dr.get("t"), "lines": n}
        out.append(row)
    cur = d["cursor"]
    undo_to = redo_to = None
    if out:
        if ws.get("state") != out[cur]["state"]:
            undo_to = cur              # moved by someone else: back to yours
        else:
            undo_to = cur - 1 if cur > 0 else None
            redo_to = cur + 1 if cur + 1 < len(out) else None
    out_doc = {"entries": out, "cursor": cur, "undo_to": undo_to,
               "redo_to": redo_to, "tips": d["tips"],
               "working": {k: ws.get(k) for k in ("version", "patch",
                                                  "patch_version", "state")}}
    if who:
        # your stars of this target (serve/bookmarks.py); no person, no stars
        from .bookmarks import read as _bookmarks
        out_doc["bookmarks"] = _bookmarks(cfg.data_dir, actor, name)
    return out_doc


def _op_undo_list(cfg, body: dict) -> Tuple[int, dict]:
    """Your undo list of a target: its states (newest last), the cursor, where ↶/↷ go and whether each is instant or a rebuild."""
    name, err = _req_name(body)
    if err is not None:
        return err
    if not name:
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'name' is required: the target"}
    # A target is its workdir or its artifact: the page reads the list on every
    # load, and read() answers from its positions head after a workdir is removed
    #. "*index.json" is reserved, so "index" is no target.
    from .. import items, versions
    if not (os.path.isdir(os.path.join(cfg.workdir, name))
            or (versions.artifact_claimed(cfg.data_dir, name)
                and not name.lower().endswith("index"))):
        return 404, {"ok": False, "stage": "request", "code": "not_found",
                     "error": f"no target {name!r} on this server"}
    try:
        out = read(cfg, getattr(cfg, "actor", None), name)
    except items.ItemError as e:
        # a positions head that cannot be read: say so by name, never a 500 or an empty list
        return 503, {"ok": False, "stage": "positions", "code": e.code, "error": str(e),
                     "hint": "the target's positions head is unreadable; nothing was changed"}
    return 200, {"ok": True, "stage": "done", "op": "undo_list",
                 "name": name, **out}
