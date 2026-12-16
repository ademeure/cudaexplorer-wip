"""Bookmarks: states a person stars to come back to (docs/EXPERIMENT_TREE.md
"Bookmarks").

A star on one state of a target with an optional short name. Per person (the
request's principal) and target, in the target's ``positions`` head (kind
``bookmarks``, ``{marks: [{state, label, t, kind?, protected?}]}``, newest first,
through marks.py), which goes with the target when it is removed.

``bookmark {name, state, label?, remove?}`` stars (or renames) ``state`` or, with
``remove``, unstars it; ``rename: true`` only renames and never stars an
unstarred state. The reply carries your bookmarks; the page reads them from
``undo_list``, an agent from ``state``. A bookmarked state's runs and traces are
kept like a pinned run's (``run_items.protected_run_ids``, ``captures.cap``).

Shared bookmarks sit under the actor ``system:shared``: every person sees them
beside their own (``shared: true``), and only code writes them. A tutorial's
``original`` is one (``set_original``, ``protected: true``); the previous original
becomes ``shipped until MM-DD`` when an upgrade replaces it. A reset
(serve/reset_ops.py) stars the state it leaves for the person as ``before reset
MM-DD`` (``star_before_reset``) unless someone already starred it.
"""
from __future__ import annotations

import contextlib
import time
from typing import List, Optional, Tuple

from .validate import _req_name, refuse, unknown_keys
from .. import items
# the shared list layer, which the tutorial installer also writes
from ..marks import (KIND, MARK_KINDS, MAX_LABEL, MAX_MARKS, ORIGINAL, _VID_RE,  # noqa: F401
                     _clean, _free_label, _gate, _shared_actor, _thinned, _today,
                     bookmarked_states, original_of, position, set_original, shared,
                     update_position)

BOOKMARK_KEYS = frozenset({"name", "state", "label", "remove", "rename"})


def _person(actor) -> Optional[str]:
    from .undo_list import _person as p
    who = p(actor)
    # the shared list is never a request's own
    return who if who != _shared_actor() else None


def read(data_dir: str, actor, name: str) -> List[dict]:
    """One person's bookmarks of a target, newest first, then the shared ones on states
    they did not star ([] without a person)."""
    who = _person(actor)
    if not who:
        return []
    mine = _clean(position(data_dir, who, name, KIND))
    common = _clean(position(data_dir, _shared_actor(), name, KIND))
    have = {m["state"] for m in mine}
    return mine + [dict(m, shared=True) for m in common if m["state"] not in have]


#: star_before_reset's answer when the person's list holds only stars they set
FULL = {"full": True}


def star_before_reset(data_dir: str, actor, name: str, state: str) -> Optional[dict]:
    """Star ``state`` for the person as ``before reset MM-DD`` -> the new mark; when they or a
    shared bookmark already hold it, that mark with ``existing: true`` (the way back is
    there already); None without a person or for a thinned state. A full list drops an older
    reset's star; one holding only stars the person set gets none (FULL), never losing one
    of theirs."""
    who = _person(actor)
    if not who or not (isinstance(state, str) and _VID_RE.fullmatch(state)):
        return None
    common = {m["state"]: m for m in shared(data_dir, name)}
    if state in common:
        return dict(common[state], existing=True, shared=True)
    box = {}

    def _fn(doc):
        marks = _clean(doc)
        have = next((m for m in marks if m["state"] == state), None)
        if have is not None:
            box["mark"] = dict(have, existing=True)
            return doc
        taken = {m["label"] for m in marks} | {m["label"] for m in common.values()}
        mark = {"state": state, "label": _free_label("before reset " + _today(), taken),
                "t": int(time.time()), "kind": "before-reset"}
        if len(marks) >= MAX_MARKS:
            old = [m for m in marks if m.get("kind") == "before-reset"]
            if not old:
                box["mark"] = FULL
                return doc
            marks.remove(old[-1])
        marks.insert(0, mark)
        box["mark"] = mark
        return {"marks": marks}

    try:
        with _gate(data_dir, name):
            if _thinned(data_dir, state, name) or not _live(data_dir, name, state):
                return None
            items.heads.require_versions(data_dir, [(name, state)])
            update_position(data_dir, who, name, KIND, _fn)
    except items.ItemError as exc:
        if exc.code in ("version_gone", "thinned"):
            return None
        raise
    return box.get("mark")


def _live(data_dir: str, name: str, state: str) -> bool:
    """Whether ``name``'s own instance of ``state`` is live, judged under the heads' lock
    (``_gate``) that a kernel delete removes the kernel's heads and items under, so a star never
    makes a deleted kernel's positions head again."""
    from ..versions import version_item
    return version_item(data_dir, state, kernel=name) is not None


def find(data_dir: str, actor, name: str, label: str) -> Tuple[Optional[str], List[dict]]:
    """The state a bookmark name picks among the person's and the shared bookmarks ->
    ``(state, [])``, or ``(None, matches)`` when none or several carry it."""
    if label == ORIGINAL:
        # the shared original wins, also over a person's star on the same state
        st = original_of(data_dir, name)
        if st is not None:
            return st, []
    marks = read(data_dir, actor, name) if _person(actor) else shared(data_dir, name)
    hits = [m for m in marks if m["label"] == label]
    if len(hits) == 1:
        return hits[0]["state"], []
    return None, hits


def _op_bookmark(cfg, body: dict) -> Tuple[int, dict]:
    """Star a state of a target to come back to (label: an optional name), or unstar it (remove). Yours only."""
    err = unknown_keys(body, BOOKMARK_KEYS, "bookmark")
    if err is not None:
        return err
    name, err = _req_name(body)
    if err is not None:
        return err
    if not name:
        return refuse(400, "request", "bad_request", "'name' is required: the target")
    state = body.get("state")
    if not (isinstance(state, str) and _VID_RE.fullmatch(state)):
        return refuse(400, "request", "bad_request",
                      "'state' must be a state of the target (v_ and 24 hex)")
    label = body.get("label")
    if label is not None and not isinstance(label, str):
        return refuse(400, "request", "bad_request", "'label' must be text")
    label = label.strip() if isinstance(label, str) else None
    if label is not None and len(label) > MAX_LABEL:
        return refuse(400, "request", "bad_request",
                      f"'label' is at most {MAX_LABEL} characters")
    remove = body.get("remove", False)
    if not isinstance(remove, bool):
        return refuse(400, "request", "bad_request", "'remove' must be true or false")
    rename = body.get("rename", False)
    if not isinstance(rename, bool):
        return refuse(400, "request", "bad_request", "'rename' must be true or false")
    if rename and (remove or not label):
        return refuse(400, "request", "bad_request",
                      "'rename' sets a new 'label' of a starred state (not with 'remove')")
    who = _person(getattr(cfg, "actor", None))
    if not who:
        return refuse(403, "request", "no_person",
                      "bookmarks are per person: this request has no known "
                      "principal")
    if not remove and not rename:
        from .history_ops import _target_versions
        v = next((v for v in _target_versions(cfg.data_dir, name)
                  if v["id"] == state), None)
        if v is None:
            return refuse(404, "request", "unknown_version",
                          f"{state} is not one of {name!r}'s states; "
                          "state {name} lists them")
    box = {}

    def _fn(doc):
        marks = _clean(doc)
        have = next((m for m in marks if m["state"] == state), None)
        box["had"] = have is not None
        if remove:
            marks = [m for m in marks if m["state"] != state]
        elif have is not None:
            if label:
                have["label"] = label
        elif rename:
            pass                    # not starred: a rename never stars it
        else:
            # no name until given: the page shows the state's short id and time
            marks.insert(0, {"state": state, "label": label or "",
                             "t": int(time.time())})
            del marks[MAX_MARKS:]
        return {"marks": marks} if marks else None

    try:
        with _gate(cfg.data_dir, name) if not remove else contextlib.nullcontext():
            if not remove and not rename and _thinned(cfg.data_dir, state, name):
                return refuse(409, "request", "thinned",
                              f"version retention deleted {state}'s files a moment ago, so "
                              "it cannot be starred; building the same source brings it back")
            if not remove and not rename and not _live(cfg.data_dir, name, state):
                return refuse(409, "request", "unknown_state",
                              f"{state} is not a state of {name} here: it, or the kernel, was "
                              "removed", hint="star a state the History pane lists")
            if not remove and not rename:
                items.heads.require_versions(cfg.data_dir, [(name, state)])
            update_position(cfg.data_dir, who, name, KIND, _fn)
    except items.ItemError as e:
        if e.code in ("version_gone", "thinned"):
            return refuse(409, "request", "thinned" if e.code == "thinned" else "unknown_state", str(e))
        # a positions head that cannot be read: say so, never 500
        return refuse(503, "positions", e.code, str(e),
                      hint="the star was not saved; the target's positions head is unreadable")
    marks = read(cfg.data_dir, getattr(cfg, "actor", None), name)
    out = {"ok": True, "stage": "done", "op": "bookmark", "name": name,
           "state": state, "bookmarked": bool(not remove and (box["had"] or not rename)),
           "bookmarks": marks}
    if remove:
        out["removed"] = box["had"]
        mark = next((m for m in marks if m["state"] == state and m.get("shared")), None)
        if mark is not None:
            # a shared star is everyone's: only the code that wrote it moves it
            out["shared"] = True
            out["note"] = (f"{state[:10]} keeps the shared bookmark "
                           f"“{mark['label']}”, which nobody can remove")
    if rename:
        out["renamed"] = box["had"]
    return 200, out
