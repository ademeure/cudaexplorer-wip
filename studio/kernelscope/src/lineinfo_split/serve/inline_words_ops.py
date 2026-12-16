"""POST /api/inline_sass_words: pin the control words the active Inline SASS build shipped onto its rows as
explicit spans, or strip every span so the scheduler decides again (docs/INLINE_SASS.md §5, "Pin and strip").

Body: {name, action: "pin" | "strip", line?, source?}. ``line`` picks the block that holds it (else every block of
the kernel's file); ``source`` is the text to rewrite, the page's editor text (a pin refuses one that is not the
build's, since its words belong to the build's lines). The op only reads: it answers with the whole new
``source`` and its ``diff``, and the caller lands it as one change (the page as one editor edit, an agent through
propose_version). The rewriting itself is inline_sass/words.py.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from ..inline_sass import words
from .validate import _OpConfig, _ms, _req_name, unknown_keys

INLINE_WORDS_KEYS = frozenset({"name", "action", "line", "source", "single_instance_only", "mode"})
ACTIONS = ("pin", "strip")


def _refuse(code: str, error: str, **extra) -> Tuple[int, dict]:
    return 200, {"ok": False, "stage": "words", "code": code, "error": error, **extra}


@dataclass
class ActiveBuild:
    """What the kernel's active state was built from: its version's artifact, its main file's source and name, and
    the state as a reply names it."""
    art: dict
    source: str
    label: str
    based_on: dict

    def shipped_refusal(self, cfg: _OpConfig, name: str, source: Optional[str], verb: str,
                        need_apply: bool = True):
        """The refusal of an op that reads the words or rows this build shipped, else None: ``source`` must be the
        build's own text, and the active state must hold an Inline SASS apply with no SASS edit on top.
        ``need_apply`` False lets a state with no Inline SASS apply through, for an op that reads source lines."""
        from .edit_base import inline_apply_in_chain
        from .patches import _load_patches
        if source is not None and source != self.source:
            return _refuse("source_not_built", f"the source has changed since the build, and {verb} reads what the "
                           "build shipped for its lines; build it first", based_on=self.based_on)
        apply = inline_apply_in_chain(_load_patches(cfg.workdir, name))
        if apply is None:
            if not need_apply:
                return None
            return _refuse("no_inline_apply", f"{verb} reads what an Inline SASS build shipped, and the active state "
                           f"of {name!r} has none; build the kernel's Inline SASS first", based_on=self.based_on)
        leaf = self.based_on.get("patch")
        if leaf != apply:
            # a SASS edit on top moves rows but keeps each address's source line, so its rows' lines are stale
            return _refuse("edited_after_build", f"a SASS edit (p{leaf}) sits on the Inline SASS build (p{apply}), and "
                           f"its rows no longer sit on their source lines; undo it, or build again, then {verb}",
                           based_on=self.based_on)
        return None


def active_build(cfg: _OpConfig, name: str) -> Tuple[Optional[ActiveBuild], Optional[Tuple[int, dict]]]:
    """``(build, None)`` for the kernel's active state, or ``(None, refusal)``. An Inline SASS build records its
    patch's version in a tail after its reply (inline_sass_bg), so a read right after a build joins that tail; the
    build before the patch is never read in its place, because its rows are not the ones that shipped."""
    from ..inline_sass_bg import wait_version_snapshot
    from ..versions import resolve_snapshot
    from .checkout_ops import _Fail, working_state
    try:
        ws = working_state(cfg, name)
        if ws.get("patch") and not ws.get("patch_version"):
            wait_version_snapshot(name, ws["patch"], timeout=60.0, data_dir=cfg.data_dir)
            ws = working_state(cfg, name)
    except _Fail as e:
        return None, _refuse(e.code, e.why)
    if ws.get("patch") and not ws.get("patch_version"):
        return None, _refuse("no_patch_version", f"the active patch p{ws['patch']} of {name!r} has no recorded "
                             "version yet, so what it shipped cannot be read; try again in a moment")
    token = ws.get("patch_version") if ws.get("patch") else ws.get("version")
    _desc, art = resolve_snapshot(cfg.data_dir, token, require_cubin=False, kernel=name) if token else (None, None)
    if not isinstance(art, dict):
        return None, _refuse("no_build", f"{name!r} has no saved build to read; build it first")
    files = [f for f in art.get("files") or [] if isinstance(f, dict)]
    built = files[0].get("orig_source") if files else art.get("orig_source")
    label = str((files[0].get("path") if files else None) or f"{name}.cu")
    if not isinstance(built, str):
        return None, _refuse("no_source", f"the active build of {name!r} keeps no source text")
    based_on = {"version": ws.get("version"), "patch": ws.get("patch"), "patch_version": ws.get("patch_version")}
    return ActiveBuild(art, built, label, based_on), None


def _rows_of(art: dict, label: str) -> list:
    """Each function's shipped rows in address order, ``{line, sass, word}``, with ``line`` the row's source
    line in the file ``label`` (None for a row of another file or none)."""
    base = os.path.basename(label)
    out = []
    for fdata in (art.get("functions") or {}).values():
        rows = []
        for r in (fdata or {}).get("split_insns") or []:
            if not isinstance(r, dict) or "label" in r:
                continue
            ic = r.get("ic")
            same = os.path.basename(str(r.get("file") or "")) == base
            rows.append({"line": r.get("src_line") if same else None, "sass": str(r.get("sass") or ""),
                         "word": int(ic, 16) if isinstance(ic, str) and ic else None})
        out.append(rows)
    return out


def _op_inline_sass_words(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Pin or strip the control spans of a kernel's Inline SASS rows, answering the new source and its diff."""
    t0 = time.monotonic()
    err = unknown_keys(body, INLINE_WORDS_KEYS, "inline_sass_words")
    if err is not None:
        return err
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    action = body.get("action")
    if action not in ACTIONS:
        return 400, {"ok": False, "stage": "request", "error": "'action' must be \"pin\" or \"strip\""}
    line = body.get("line")
    if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
        return 400, {"ok": False, "stage": "request", "error": "'line' must be a source line number, 1 or more"}
    source: Optional[str] = body.get("source")
    if source is not None and not isinstance(source, str):
        return 400, {"ok": False, "stage": "request", "error": "'source' must be the source text"}
    single_instance_only = body.get("single_instance_only", False)
    if not isinstance(single_instance_only, bool):
        return 400, {"ok": False, "stage": "request", "error": "'single_instance_only' must be a boolean"}
    mode = body.get("mode", "full")
    if mode not in words.PIN_MODES:
        return 400, {"ok": False, "stage": "request",
                     "error": f"'mode' must be one of {list(words.PIN_MODES)}"}

    build, refusal = active_build(cfg, name)
    if refusal is not None and not (action == "strip" and source is not None):
        return refusal                  # a strip of a given text reads no build
    label = build.label if build else f"{name}.cu"
    based_on = build.based_on if build else None
    try:
        if action == "strip":
            before = build.source if source is None else source
            res = words.strip(before, line=line, file_label=label)
        else:
            refusal = build.shipped_refusal(cfg, name, source, "pin")
            if refusal is not None:
                return refusal
            before = build.source
            res = words.pin(before, _rows_of(build.art, label), line=line, file_label=label,
                            single_instance_only=single_instance_only, mode=mode)
    except Exception as e:          # noqa: BLE001 — a source the scanner cannot read is the caller's to fix
        return _refuse("unreadable", f"the source's __sass__ blocks could not be read: {e}", based_on=based_on)
    if not res["blocks"]:
        where = f"line {line}" if line is not None else "the source"
        return _refuse("no_block", f"no __sass__ block holds {where}", based_on=based_on)
    if (action == "pin" and not single_instance_only and not (res["pinned"] or res["unchanged"])
            and all(s["why"] == words.NO_ROW for s in res["skipped"])):
        # a pin that found no shipped row on any line it was asked for says so, never "done, 0 pinned"
        return _refuse("no_rows", "the build shipped no row on the block's lines, so there is no word to pin",
                       based_on=based_on)
    after = res.pop("source")
    return 200, {"ok": True, "stage": "done", "name": name, "action": action, "file": label,
                 "changed": after != before, "source": after, "diff": words.unified_diff(before, after, label),
                 **res, "based_on": based_on,
                 "next": ("land source as one change: the page applies it to the editor (one undo); an agent "
                          "sends it with propose_version {name, source} and builds"),
                 "elapsed_ms": _ms(t0)}
