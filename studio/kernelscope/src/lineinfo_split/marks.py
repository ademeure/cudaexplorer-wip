"""Positions and shared bookmark marks: the layer under serve/bookmarks.py and serve/undo_list.py
that code outside the serve also reads and writes (docs/EXPERIMENT_TREE.md "Bookmarks").

A position is one actor's document of one kind on one kernel, in that kernel's ``positions`` head:
``{kind: {actor: doc}}``, with the kinds ``undo``
(serve/undo_list.py) and ``bookmarks`` (``{marks: [{state, label, t, kind?, protected?}]}``, newest
first). The head goes with the kernel when it is removed. The shared marks sit under the actor
``system:shared`` and only code writes them: a tutorial's protected ``original`` (``set_original``,
which the tutorial installer calls after a build) and the ``shipped until MM-DD`` mark the previous
original becomes. A person's own list, the ``bookmark`` op and the reset's ``before reset`` star
stay in serve/bookmarks.py.
"""
from __future__ import annotations

import contextlib
import copy
import re
import time
from typing import Iterator, List, Optional, Tuple

from . import items

KIND = "bookmarks"
# the head every position of a kernel lives in
POSITIONS = "positions"
# the bookmarks every person sees, which only code writes (a tutorial's "original")
SHARED_ACTOR = "system:shared"
# stars per person per target; past it the oldest goes
MAX_MARKS = 100
MAX_LABEL = 80
_VID_RE = re.compile(r"v_[0-9a-f]{24}")
ORIGINAL = "original"
# why code, not a person, wrote a mark
MARK_KINDS = frozenset(("original", "shipped", "before-reset"))


def _shared_actor() -> str:
    return SHARED_ACTOR


def position(data_dir: str, actor: str, kernel: str, kind: str):
    """One actor's ``kind`` document on ``kernel``, or None."""
    per = items.heads.read(data_dir, kernel, POSITIONS).get(kind)
    return per.get(actor) if isinstance(per, dict) else None


def update_position(data_dir: str, actor: str, kernel: str, kind: str, fn):
    """Read-modify-write one position in the kernel's ``positions`` head, under the heads' one lock
    (``items.heads.update``): ``fn(doc) -> doc``, where None deletes it. Returns what ``fn``
    returned. Concurrent writers run one at a time, so none loses another's update. A write that
    changes nothing writes nothing, so an unstar on a deleted kernel never makes its head again."""
    if not all(isinstance(x, str) and x for x in (actor, kernel, kind)):
        raise ValueError("a position needs an actor, a kernel and a kind")
    box = {}
    try:
        with items.heads.update(data_dir, kernel, POSITIONS) as head:
            per = head.get(kind, {})
            if not isinstance(per, dict):
                raise items.ItemError("head_unreadable", f"the {kind!r} positions of {kernel!r} "
                                      "are not an object; nothing was written")
            old = per.get(actor)
            new = box["new"] = fn(copy.deepcopy(old))
            if new == old:
                raise _Unchanged
            if new is None:
                per.pop(actor, None)
            else:
                per[actor] = copy.deepcopy(new)
            if per:
                head[kind] = per
            else:
                head.pop(kind, None)
    except _Unchanged:
        pass
    return box.get("new")


class _Unchanged(Exception):
    """Leaves a heads.update block without writing (it writes only when the block ends cleanly)."""


def all_positions(data_dir: str, kind: str) -> Iterator[Tuple[str, str, object]]:
    """``(kernel, actor, doc)`` of every ``kind`` position on every kernel. A head that cannot be
    read raises, so a reader that protects what a position names never protects less."""
    for kernel, head in items.heads.read_all(data_dir, POSITIONS).items():
        per = head.get(kind)
        if isinstance(per, dict):
            for actor, doc in sorted(per.items()):
                yield kernel, actor, doc


def bookmarked_in(data_dir: str, kernel: str, people_only: bool = False) -> set:
    """The states a bookmark of ``kernel`` names, from that kernel's ``positions`` head alone.
    Each kernel holds its own instance of a version, so another kernel's star never protects
    this one's. A head that cannot be read raises, for this kernel only."""
    out = set()
    per = items.heads.read(data_dir, kernel, POSITIONS).get(KIND)
    for actor, doc in sorted(per.items()) if isinstance(per, dict) else ():
        if people_only and not (actor.startswith("human:") or actor == SHARED_ACTOR):
            continue
        out.update(m["state"] for m in _clean(doc))
    return out


def bookmarked_states(data_dir: str, people_only: bool = False) -> set:
    """Every state a bookmark names. ``people_only``: a ``human:`` principal's or a shared
    bookmark only, since an agent's star never overrides a run cap."""
    out = set()
    for _kernel, actor, doc in all_positions(data_dir, KIND):
        if people_only and not (actor.startswith("human:") or actor == SHARED_ACTOR):
            continue
        out.update(m["state"] for m in _clean(doc))
    return out


def _clean(doc) -> List[dict]:
    """A stored doc's marks made safe (a hand-edited row reads as the nearest valid list)."""
    marks = doc.get("marks") if isinstance(doc, dict) else None
    out, seen = [], set()
    for m in marks if isinstance(marks, list) else []:
        if isinstance(m, dict) and isinstance(m.get("state"), str) \
                and _VID_RE.fullmatch(m["state"]) and m["state"] not in seen:
            seen.add(m["state"])
            c = {"state": m["state"],
                 "label": str(m.get("label") or "")[:MAX_LABEL],
                 "t": m.get("t") if isinstance(m.get("t"), (int, float))
                 and not isinstance(m.get("t"), bool) else 0}
            if m.get("kind") in MARK_KINDS:
                c["kind"] = m["kind"]
            if m.get("protected") is True:
                c["protected"] = True
            out.append(c)
    return out


def shared(data_dir: str, name: str) -> List[dict]:
    """The shared bookmarks of a target, newest first, each with ``shared: true``."""
    return [dict(m, shared=True) for m in _clean(position(data_dir, SHARED_ACTOR, name, KIND))]


def _today(fmt: str = "%m-%d") -> str:
    return time.strftime(fmt, time.gmtime())


def _free_label(base: str, taken) -> str:
    """``base``, else with the time of day, so two marks never share a name."""
    if base not in taken:
        return base
    for fmt in (" %H:%M", " %H:%M:%S"):
        cand = base + _today(fmt)
        if cand not in taken:
            return cand
    return base + " " + str(time.time_ns())


@contextlib.contextmanager
def _gate(data_dir: str, kernel: str):
    """Serialize this kernel's bookmark preparation. Final indexed guards exclude a version
    removed while the bookmark was prepared, without holding other kernels' writers."""
    with items.heads.preparing(data_dir, [kernel]):
        yield


def _thinned(data_dir: str, state: str, kernel: str) -> bool:
    """Whether version retention removed ``kernel``'s build ``state``."""
    from .versions import thinned_of
    return thinned_of(data_dir, state, kernel=kernel) is not None


def set_original(data_dir: str, name: str, state: str) -> dict:
    """Make ``state`` the target's shared, protected ``original``. The previous original
    becomes ``shipped until MM-DD`` (still shared). Doing it again changes nothing.
    -> ``{changed, previous}``."""
    if not (isinstance(state, str) and _VID_RE.fullmatch(state)):
        raise ValueError(f"not a state id: {state!r}")
    box = {"changed": False, "previous": None}

    def _fn(doc):
        marks = _clean(doc)
        cur = next((m for m in marks if m.get("kind") == "original"), None)
        if cur is not None and cur["state"] == state:
            return doc
        taken = {m["label"] for m in marks}
        if cur is not None:
            box["previous"] = cur["state"]
            cur.pop("protected", None)
            cur.update(kind="shipped",
                       label=_free_label("shipped until " + _today(), taken))
        mark = next((m for m in marks if m["state"] == state), None)
        if mark is not None:
            marks.remove(mark)
        marks.insert(0, {"state": state, "label": ORIGINAL, "t": int(time.time()),
                         "kind": "original", "protected": True})
        del marks[MAX_MARKS:]
        box["changed"] = True
        return {"marks": marks}

    try:
        with _gate(data_dir, name):
            if _thinned(data_dir, state, name):
                return dict(box, thinned=True)
            items.heads.require_unthinned(data_dir, name, state)
            update_position(data_dir, SHARED_ACTOR, name, KIND, _fn)
    except items.ItemError as exc:
        if exc.code == "thinned":
            return dict(box, thinned=True)
        raise
    return box


def original_of(data_dir: str, name: str) -> Optional[str]:
    """The state the target's shared ``original`` names, or None."""
    return next((m["state"] for m in shared(data_dir, name)
                 if m.get("kind") == "original"), None)
