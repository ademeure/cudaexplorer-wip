"""The cubin a whole-function SASS edit reconciles against. Inline-SASS node 0
is a marker twin whose loops fault the GPU, so an edit uses the inline apply in
the active ancestry or refuses (docs/SASS_EDIT.md).
"""
from __future__ import annotations

import mmap
import os
import re
from typing import NamedTuple, Optional, Tuple

from .ktime_blocks import _APPLY_KIND, apply_beneath
from .patches import (_find_cubin, _history_load_refusal, _no_cubin_refusal,
                      _record_cubin_path)

INLINE_SASS_KIND = _APPLY_KIND


class EditBase(NamedTuple):
    path: str        # the cubin the edit reconciles against
    patch_id: int    # 0: the compile; else the inline SASS apply's node
    kind: str        # "compile" | "inline-sass"
    blocks: int      # the build's __sass__ blocks (0: an ordinary kernel)


def inline_apply_in_chain(pj: dict) -> Optional[int]:
    """The inline-SASS apply beneath the active leaf."""
    stack = pj.get("stack") if isinstance(pj, dict) else None
    return apply_under(pj, stack[-1] if isinstance(stack, list) and stack
                       else 0)


def scope_of(rec) -> Tuple[str, Optional[dict]]:
    """An inline SASS apply's ``(function, unpatched_functions)``: ``("", {})`` for a whole-file
    apply; a None map for a scoped apply recorded before the map existed. Works on a patch record
    and on a version's lineage alike."""
    fn = rec.get("function") if isinstance(rec, dict) else None
    if not isinstance(fn, str) or not fn:
        return "", {}
    left = rec.get("unpatched_functions")
    return fn, (left if isinstance(left, dict) else None)


def left_unpatched(scoped: str, left: Optional[dict], fn: str
                   ) -> Tuple[bool, Optional[list]]:
    """Does an apply scoped to ``scoped`` (leaving ``left``) leave run function ``fn`` as marker
    loops? -> ``(left_unpatched, its block ids or None when unknown)``. ``fn`` may be a short name
    of a mangled symbol (entries.resolve_among); a None map knows only its own function."""
    if not scoped or not isinstance(fn, str) or not fn:
        return False, None
    from ..entries import resolve_among
    if left is None:
        return resolve_among([scoped], fn)[0] is None, None
    sym, _why = resolve_among(sorted(set(left) | {scoped}), fn)
    if sym is None or sym not in left:
        return False, None
    return True, [int(b) for b in left[sym]]


def apply_under(pj: dict, pid: int) -> Optional[int]:
    """The inline apply at or beneath ``pid``, or None for an unwalkable or twin chain."""
    return apply_beneath(pj, pid)[0]


def _runnable(rec) -> bool:
    """A non-shard record whose verification gate passes or waits on pending."""
    from .patches import SHARD_PATCH_KIND, _verification_state
    return (isinstance(rec, dict) and rec.get("kind") != SHARD_PATCH_KIND
            and _verification_state(rec) in ("passed", "pending"))


def latest_apply(pj: dict, *, runnable: bool = False) -> Optional[int]:
    ids = []
    for key, rec in (pj.get("patches") or {}).items():
        if (isinstance(rec, dict) and rec.get("kind") == INLINE_SASS_KIND
                and (not runnable or _runnable(rec))):
            try:
                ids.append(int(key))
            except (TypeError, ValueError):
                continue
    return max(ids) if ids else None


def _chain_runnable(pj: dict, pid: int, apply_id: int) -> bool:
    """Every ancestor down to the apply must be runnable: its bytes survive in the leaf."""
    recs = pj.get("patches") or {}
    cur, seen = pid, set()
    while cur != apply_id:
        if cur in seen or not _runnable(recs.get(str(cur))):
            return False
        seen.add(cur)
        cur = recs[str(cur)].get("based_on")
    return True


def runnable_instead(pj: dict, latest: Optional[int]) -> Optional[str]:
    """The inline apply ``latest`` (None names nothing) and runnable edits on it, excluding
    shards, unproven ancestry and edits on the twin."""
    if latest is None:
        return None
    edits = []
    for key, rec in (pj.get("patches") or {}).items():
        try:
            pid = int(key)
        except (TypeError, ValueError):
            continue
        if pid == latest or not _runnable(rec):
            continue
        if apply_under(pj, pid) == latest and _chain_runnable(pj, pid, latest):
            edits.append(pid)
    words = f"the inline SASS apply (p{latest})"
    if edits:
        shown = sorted(edits, reverse=True)[:6]
        more = len(edits) - len(shown)
        words += (" or an edit of it (" + ", ".join(f"p{e}" for e in shown)
                  + (f" and {more} more" if more else "") + ")")
    return words


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def twin_refusal(name: str, pj: dict, blocks: int,
                 verb: str = "edit") -> Tuple[int, dict]:
    """409 refusal for a marker twin or an edit based on it."""
    active = pj["stack"][-1] if pj.get("stack") else 0
    n = _plural(blocks, "__sass__ block")
    if active:
        head = (f"This listing is p{active}, built on the inline SASS marker "
                f"twin (p0) instead of on an inline SASS apply, so it has "
                f"none of the build's {n}.")
    else:
        loops = ("is a placeholder loop until the inline SASS apply patches "
                 "it in" if blocks == 1 else "are placeholder loops until the "
                 "inline SASS apply patches them in")
        head = (f"This listing is p0, the inline SASS marker twin: the "
                f"build's {n} {loops}, and the twin itself is not a "
                "runnable program.")
    latest = latest_apply(pj, runnable=True)
    fix = (f"Activate the inline SASS apply (p{latest}) or rebuild, then "
           f"{verb} that listing." if latest else
           f"Build the kernel so its blocks are patched in, then {verb} "
           "that listing.")
    return 409, {
        "ok": False, "stage": "edit-base", "code": "inline_sass_twin",
        "name": name, "patch_id": active, "blocks": blocks,
        "error": (f"{head} A SASS {verb} of it would build a program "
                  "without them. To read this listing as it is (diagnosing a "
                  "refused inline build): sass_textedit {name, function, "
                  f"dump_only: true, read_only: true}}. {fix}"),
        "fix": fix,
    }


# escaped JSON letters can spell inline_sass without a literal key match
_KEY_LETTER_ESCAPE = re.compile(rb"\\u00(?:6[159cCeE]|5[fF]|73)")


def _artifact_stamped(cfg, name: str) -> bool:
    """Whether the artifact may carry inline_sass: a literal miss rules it out
    only without escaped key letters ("\\u0069nline_sass") or read errors."""
    from .. import items, versions
    try:
        with open(versions.artifact_path(cfg.data_dir, name), "rb") as f:
            if os.fstat(f.fileno()).st_size == 0:
                return False
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                # a plain payload stays the mapping; a gzip-encoded version payload is decoded
                text = items.decode_payload(m)
                return (text.find(b'"inline_sass"') >= 0
                        or _KEY_LETTER_ESCAPE.search(text) is not None)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True


def _may_have_blocks(cfg, name: str, pj: Optional[dict]) -> bool:
    """Cheap signals (history, manifests, stamp) first; a negative must cover
    every source the authoritative count reads."""
    if pj is not None and latest_apply(pj) is not None:
        return True
    from .inline_sass_build import inline_sass_manifest_path, inline_sass_staged_path
    if (os.path.exists(inline_sass_manifest_path(cfg.workdir, name))
            or os.path.exists(inline_sass_staged_path(cfg.workdir, name))):
        return True
    return _artifact_stamped(cfg, name)


def build_blocks(cfg, name: str, pj: Optional[dict] = None) -> int:
    if not _may_have_blocks(cfg, name, pj):
        return 0
    from .run import inline_sass_block_count
    return inline_sass_block_count(cfg, name)


def resolve(cfg, name: str, pj: dict, *, verb: str = "edit"
            ) -> Tuple[Optional[EditBase], Optional[Tuple[int, dict]]]:
    """(EditBase, None) or (None, refusal). The active inline apply is
    byte-verified; compile only without blocks; never the twin."""
    load_refusal = _history_load_refusal(pj, name)
    if load_refusal is not None:
        return None, load_refusal
    base = _find_cubin(cfg, name)
    if base is None:
        return None, _no_cubin_refusal(name, cfg)
    pid = inline_apply_in_chain(pj)
    if pid is not None:
        path, why = _record_cubin_path(cfg, name, pj["patches"][str(pid)])
        if why is not None:
            return None, (200, {
                "ok": False, "stage": "resolve-cubin", "name": name,
                "patch_id": pid,
                "error": f"the inline SASS apply p{pid} this listing builds "
                         f"on is not an intact immutable history node "
                         f"({why}) — rebuild the kernel before editing"})
        rep = pj["patches"][str(pid)].get("bind_report")
        try:
            blocks = int((rep or {}).get("blocks") or 1)
        except (TypeError, ValueError, AttributeError):
            blocks = 1
        return EditBase(path, pid, INLINE_SASS_KIND, max(1, blocks)), None
    blocks = build_blocks(cfg, name, pj)
    if blocks > 0:
        return None, twin_refusal(name, pj, blocks, verb)
    return EditBase(base, 0, "compile", 0), None


def stamp_path(cfg, name: str, pj: dict, compile_path: str) -> str:
    """Advisory stamp base: the active inline apply, else ``compile_path``."""
    pid = inline_apply_in_chain(pj)
    if pid is not None:
        path, why = _record_cubin_path(cfg, name, pj["patches"][str(pid)])
        if why is None:
            return path
    return compile_path


def twin_chain_refusal(cfg, name: str, pj: dict, *, verb: str
                       ) -> Optional[Tuple[int, dict]]:
    """Refuse an active chain without an inline apply when the build carries blocks."""
    if inline_apply_in_chain(pj) is not None:
        return None
    blocks = build_blocks(cfg, name, pj)
    return twin_refusal(name, pj, blocks, verb) if blocks > 0 else None
