"""Is a frozen reference's cubin an inline-SASS marker twin?

A compare runs the reference's frozen cubin on side 0. With ``__sass__`` blocks,
a build is runnable only with an inline SASS apply in its ancestry
(edit_base.apply_under); otherwise its marker loops fault the GPU. The answer
must come from the frozen reference, since a recompile restarts the live patch
history: a SASS patch's version item carries the slice of patch history that
made it (``versions.patch_tree``), and :func:`stamp_for` walks that, so the
stamp is a function of the version alone and is never written anywhere. A
derived version that carries no such slice is judged by its own lineage only: an
inline SASS apply runs (scoped as its lineage says), and anything else with
blocks refuses with a hint, because every SASS patch's version carries its slice
and one without it is a state this server cannot vouch for.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

SCHEMA = "kernelscope/ref-stamp@1"
_VID = re.compile(r"^v_[0-9a-f]{24}$")
# a pin may name one kernel's instance of a version: ``<version id>.<kernel tag>`` (versions.py)
_PIN = re.compile(r"^(v_[0-9a-f]{24})(?:\.[0-9a-f]{12})?$")


def _blocks(art) -> Optional[int]:
    """The frozen artifact's ``__sass__`` block count (0 without a stamp), None when unreadable."""
    stamp = art.get("inline_sass") if isinstance(art, dict) else None
    if stamp is None:
        return 0
    try:
        return int((stamp or {}).get("blocks") or 0)
    except (TypeError, ValueError, AttributeError):
        return None


def _kind(desc: dict) -> Tuple[str, bool]:
    lin = desc.get("lineage") if isinstance(desc.get("lineage"), dict) else {}
    derived = lin.get("kind") == "sass-patch" or lin.get("cubin_derived") is True
    return str(lin.get("kind") or ("derived" if derived else "source-build")), derived


def stamp_for(data_dir: str, desc: dict, art) -> dict:
    """Version ``desc``'s stamp: from its artifact's block count and, for a SASS patch, the
    patch history its version item carries. ``runnable`` is None when that history is absent
    from a derived version that is not itself an inline SASS apply."""
    vid = desc.get("id")
    kind, derived = _kind(desc)
    blocks = _blocks(art)
    kern = (desc.get("target") or {}).get("kernel")
    out = {"schema": SCHEMA, "version_id": vid, "kernel": kern, "kind": kind,
           "derived": derived, "blocks": blocks}
    if blocks is None:
        return dict(out, runnable=False, why="its __sass__ block count is unreadable")
    if blocks == 0:
        return dict(out, runnable=True, why="its source has no __sass__ blocks")
    if not derived:
        return dict(out, runnable=False, why="the source build of a source with __sass__ blocks")
    from ..versions import artifact_of, patch_tree
    # the history of the exact instance ``desc`` was read from, never another kernel's copy
    pj, pid = patch_tree(data_dir, vid, kernel=artifact_of(desc)) \
        if isinstance(vid, str) and _VID.match(vid) \
        else (None, None)
    from .edit_base import apply_under, scope_of
    if pj is None:
        if kind == "inline-sass":
            # the apply itself, scoped as its own lineage says
            fn, left = scope_of(desc.get("lineage"))
            return dict(out, runnable=True, patch_ids=[], why="it is an inline SASS apply",
                        scoped=([{"apply": None, "function": fn, "unpatched_functions": left}]
                                if fn else []))
        return dict(out, runnable=None, patch_ids=[],
                    why="its version carries no patch history to show an inline SASS apply beneath it")
    a = apply_under(pj, pid)
    # a function-scoped apply runs only its own function: the others keep marker loops
    scoped = []
    if a is not None:
        fn, left = scope_of((pj.get("patches") or {}).get(str(a)))
        if fn:
            scoped.append({"apply": f"p{a}", "function": fn, "unpatched_functions": left})
    return dict(out, runnable=a is not None, patch_ids=[pid], scoped=scoped,
                applies={f"p{pid}": (f"p{a}" if a is not None else None)},
                why=("an inline SASS apply is in its ancestry" if a is not None else
                     "it is built on the marker twin (p0): no inline SASS apply in its ancestry"))


def read_stamp(data_dir: str, vid, desc: Optional[dict] = None, art=None, *,
               kernel: Optional[str]) -> Optional[dict]:
    """Version ``vid``'s stamp, or None when the version is gone or its artifact unreadable.
    ``desc`` and ``art``: the version's own descriptor and frozen artifact, when the caller
    holds them. ``vid`` is what a pin stores: an instance id names exactly that instance, and a
    content id ``kernel``'s own (the pinning kernel's)."""
    m = _PIN.match(vid) if isinstance(vid, str) else None
    if m is None:
        return None
    if desc is None or art is None:
        from ..versions import resolve_snapshot
        desc, art = resolve_snapshot(data_dir, vid, require_cubin=False, kernel=kernel)
    if not isinstance(desc, dict) or not isinstance(art, dict) or desc.get("id") != m.group(1):
        return None
    return stamp_for(data_dir, desc, art)


def marker_twin_why(cfg, desc: dict, art, function: Optional[str] = None
                    ) -> Optional[Tuple[str, Optional[str]]]:
    """``(why, hint)`` when frozen reference ``desc`` would dispatch marker loops, else None;
    ``function``: the kernel the measure runs, which a function-scoped apply may have left as
    marker loops."""
    why = _marker_twin_why(cfg, desc, art)
    if why is not None or not function:
        return why
    return _scoped_why(cfg, desc, art, function)


def _scoped_why(cfg, desc: dict, art, function: str) -> Optional[Tuple[str, Optional[str]]]:
    """``(why, hint)`` when a function-scoped apply beneath ``desc`` left ``function`` unpatched."""
    if not _blocks(art):
        return None
    from .edit_base import left_unpatched
    st = stamp_for(cfg.data_dir, desc, art)
    if st.get("runnable") is None or not isinstance(st.get("scoped"), list):
        return (f"whether an inline SASS apply beneath it patched {function} is unknown: "
                "its version carries no patch history",
                "measure the apply itself, or a version of an edit made on it")
    scopes = [(str(x.get("function") or ""), x.get("unpatched_functions")
               if isinstance(x.get("unpatched_functions"), dict) else None)
              for x in st["scoped"] if isinstance(x, dict)]
    for scoped, left in scopes:
        hit, blocks = left_unpatched(scoped, left, function)
        if hit:
            what = (f"block(s) {', '.join(map(str, blocks))}" if blocks else "blocks")
            return (f"it is built on an inline SASS apply scoped to {scoped}, so {function}'s "
                    f"__sass__ {what} are still marker loops in it",
                    f"measure a version of an apply that patched {function} (inline_sass "
                    f"{{function: {function!r}}}, or no function for every kernel)")
    return None


def _marker_twin_why(cfg, desc: dict, art) -> Optional[Tuple[str, Optional[str]]]:
    blocks = _blocks(art)
    if blocks is None:
        return "its frozen artifact's __sass__ block count is unreadable", None
    if blocks == 0:
        return None
    st = stamp_for(cfg.data_dir, desc, art)
    if st["runnable"] is not None:
        return None if st["runnable"] else (str(st.get("why") or "not runnable"), None)
    return ("a derived build of a source with __sass__ blocks whose version carries no "
            "evidence of an inline SASS apply in its ancestry",
            "pin the apply or the no-SASS twin (inline_sass_ref)")
