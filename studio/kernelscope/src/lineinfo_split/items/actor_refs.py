"""Per-actor refs: "the node I am standing on" (SCHEMA.md §Tables).

Each principal has its own head per artifact, moved only by its own ops or
checkouts (one shared head let one principal's recompile move another's
position). They live in the artifact's ``actors`` head (docs/design/ITEM_STORE.md
section 5), ``{"heads": {actor: {event_id, version_id, t, checkout}}}``, which
goes with the artifact when it is removed. ``version_id`` is the event's own
(an event never changes), so a parent edge needs no read of the event log.
``checkout`` marks a head set by an explicit checkout, which
``exptree._resolve_parent`` never passes off as an observed derivation.
"""
from __future__ import annotations

import time
from typing import List, Optional, Tuple

from .. import items

HEAD = "actors"


def _head_ok(actor, h) -> bool:
    return (isinstance(actor, str) and actor and isinstance(h, dict)
            and isinstance(h.get("event_id"), str) and h["event_id"])


def _row(name: str, actor: str, h: dict) -> dict:
    t = h.get("t")
    return {"actor": actor, "name": name, "kind": "head", "event_id": h["event_id"],
            "t": t if isinstance(t, int) and not isinstance(t, bool) else 0,
            "checkout": bool(h.get("checkout"))}


def _heads_of(doc) -> dict:
    hs = doc.get("heads") if isinstance(doc, dict) else None
    return hs if isinstance(hs, dict) else {}


def rows(data_dir: str, name: Optional[str] = None) -> List[dict]:
    """Every actor's head on every artifact (or on artifact ``name``), as ``{actor, name, kind,
    event_id, t, checkout}`` rows. A head that cannot be read reads as none: the rows are a
    navigation aid, and one broken head must not hide the others."""
    out = []
    for k in (items.heads.kernels(data_dir) if name is None else [name]):
        try:
            doc = items.heads.read(data_dir, k, HEAD)
        except items.ItemError:
            continue
        for actor, h in sorted(_heads_of(doc).items()):
            if _head_ok(actor, h):
                out.append(_row(k, actor, h))
    return out


def head_of(data_dir: str, actor: str,
            name: str) -> Tuple[Optional[str], bool]:
    """This actor's head for one artifact -> (event_id, was_checkout)."""
    h = head_version(data_dir, actor, name)
    return (h["event_id"], bool(h.get("checkout"))) if h else (None, False)


def head_version(data_dir: str, actor: str, name: str) -> Optional[dict]:
    """This actor's head for one artifact as stored (``event_id``, ``version_id``, ``t``,
    ``checkout``), or None."""
    try:
        h = _heads_of(items.heads.read(data_dir, name, HEAD)).get(actor)
    except items.ItemError:
        return None
    return dict(h) if _head_ok(actor, h) else None


def stands_on(data_dir: str, name: str, version_id: str, but: Optional[str] = None) -> bool:
    """Whether an actor other than ``but`` has its head for artifact ``name`` on an event of
    ``version_id``. A head keeps its event's version, so this holds after the event left the log.
    A head that cannot be read answers True: what it might protect is never merged away."""
    try:
        hs = _heads_of(items.heads.read(data_dir, name, HEAD))
    except items.ItemError:
        return True
    return any(a != but and _head_ok(a, h) and h.get("version_id") == version_id
               for a, h in hs.items())


def move_head(data_dir: str, actor: str, name: str, event_id: str, *,
              version_id: Optional[str] = None, checkout: bool = False,
              t: int = None) -> None:
    """Move one actor's head for one artifact to ``event_id`` (whose version is
    ``version_id``), under the head's lock. A failure raises: history writes fail closed."""
    with items.heads.update(data_dir, name, HEAD) as doc:
        move_in(doc, actor, name, event_id, version_id=version_id, checkout=checkout, t=t)


def move_in(doc: dict, actor: str, name: str, event_id: str, *,
            version_id: Optional[str] = None, checkout: bool = False, t: int = None) -> None:
    """Move an actor in the document yielded by a head update or grouped head update."""
    hs = doc.get("heads", {})
    if not isinstance(hs, dict):
        raise items.ItemError("head_unreadable", f"the actors head of {name!r} holds no "
                              "heads object; nothing was moved")
    hs[actor] = {"event_id": event_id, "version_id": version_id,
                 "t": int(t if t is not None else time.time()), "checkout": bool(checkout)}
    doc["heads"] = hs
