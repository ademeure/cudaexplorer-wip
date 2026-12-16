"""``POST /api/sass_pane``: the SASS pane's analyses of the listing the page shows. The serve owns
them, so the page keeps no copy of their rules (docs/WEBUI_MAP.md, "The serve's SASS analyses").

The page posts the listing it draws, or names it (``{name, function, patch_id, generation}``,
listing_src) when it is the loaded build's own: ``insns``, its rows in order (``{idx, sass, ic}``, or
``{label}``), and ``flow``, the fields of the function's flow the analyses read (``ctrl``,
``blocks``, ``edges``, ``calls``, ``sb_deps``, ``cfg_notes``, ``flags``). The flow's rows are
counted by its ``ctrl``, which sassflow writes one per row as it writes ``rw``. Without ``focus`` it gets, per row of ``insns``, ``memory``: the "B in flight" column
(``sassmemory.analyze``, each row with its cell's ``face``), and ``range``: the row's share of the
footer's range readout (``sassrange.row_facts``), which the page sums over the rows between the
selected and the hovered one. It asks once per listing and looks rows up locally. With ``focus`` (``{kind: "wait" | "set",
at, sbs}``) it gets that one scoreboard chip's focus (``sbfocus.wait_focus`` / ``set_focus``),
asked per click; a wait's in-order queues come from the scheduler of record here
(``sbqueue_ops``), and ``queues_absent`` says why when they cannot.

Nothing is kept here: the page keeps a listing's answer by its request text (webui/sasspane.js).
A row is ``{label}`` or carries its text as a string, and a control word is null, ``[]`` (the
row's encoding decides) or its fields in ``sassflow.decode_ctrl``'s order, each within its width
(``reuse`` may be left out); anything else is refused, as a focus is.
"""
from __future__ import annotations

import time
from typing import Optional, Tuple

from rsi_core.ctrl import CTRL_FIELDS

from .. import sassmemory, sassrange, sbfocus
from . import listing_src
from .validate import _OpConfig, _ms, refuse, unknown_keys

SCHEMA = "kernelscope/sass_pane@1"
_KEYS = frozenset({"arch", "insns", "flow", "focus"}) | listing_src.KEYS
_FOCUS_KINDS = ("wait", "set")


def _bad(error: str) -> Tuple[int, dict]:
    return refuse(400, "request", "bad_request", error,
                  hint="post the listing the pane shows: insns (its rows in order, {idx, sass, ic} or "
                       "{label}) and flow (ctrl, blocks, edges, calls, sb_deps, cfg_notes, flags); "
                       "focus {kind: wait|set, at, sbs} for one scoreboard chip")


def queues(cfg, arch, insns) -> Tuple[Optional[dict], Optional[str]]:
    """The in-order queues of the listing's rows (``sbfocus.queues_of``) from the scheduler of
    record, or (None, why)."""
    from .sbqueue_ops import _op_sass_sb_queues
    rows = [i for i in insns if isinstance(i, dict) and i.get("label") is None]
    forms = list(dict.fromkeys(f for f in (sbfocus.form_of(i.get("sass")) for i in rows) if f))[:4096]
    if not forms:
        return None, "no rows"
    try:
        code, ans = _op_sass_sb_queues(cfg, {"arch": arch, "ops": forms})
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if code != 200 or not ans.get("ok"):
        return None, ans.get("error") or f"HTTP {code}"
    return sbfocus.queues_of(rows, ans), None


def _focus(cfg, body: dict, insns: list, flow: dict) -> Tuple[int, dict]:
    f = body["focus"]
    if not isinstance(f, dict) or set(f) - {"kind", "at", "sbs"}:
        return _bad("'focus' must be {kind, at, sbs}")
    kind, at, sbs = f.get("kind"), f.get("at"), f.get("sbs")
    n = len(flow.get("ctrl") or ())
    if kind not in _FOCUS_KINDS:
        return _bad(f"'focus.kind' must be one of {', '.join(_FOCUS_KINDS)}, got {kind!r}")
    if isinstance(at, bool) or not isinstance(at, int) or not 0 <= at < n:
        return _bad(f"'focus.at' must be the chip's flow idx, 0..{n - 1}, got {at!r}")
    if not isinstance(sbs, list) or not sbs or not all(
            isinstance(k, int) and not isinstance(k, bool) and 0 <= k < 6 for k in sbs):
        return _bad(f"'focus.sbs' must list the chip's scoreboards (0..5), got {sbs!r}")
    why = None
    if kind == "wait":
        q, why = queues(cfg, body.get("arch"), insns)
        plan = sbfocus.wait_focus(flow, at, sbs, q)
    else:
        plan = sbfocus.set_focus(flow, at, sbs)
    return 200, {"ok": True, "schema": SCHEMA, "focus": plan, "queues_absent": why}


def _columns(insns: list, flow: dict) -> dict:
    """``memory`` and ``range`` per row."""
    memory = sassmemory.analyze(insns, flow)
    for m in memory:
        if m is not None:
            m["face"] = sassmemory.face(m)
    return {"n": len(insns), "memory": memory, "range": sassrange.row_facts(insns, flow)}


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# a control word's fields as sassflow.decode_ctrl lists them, and the largest value each holds
_CTRL_MAX = tuple((1 << CTRL_FIELDS[k][1]) - 1 for k in ("stall", "yield", "wbar", "rbar", "wait", "reuse"))


def _ctrl_ok(c) -> bool:
    return c is None or c == [] or (isinstance(c, list) and len(c) in (5, 6) and all(
        _int(v) and 0 <= v <= top for v, top in zip(c, _CTRL_MAX)))


def _listing_error(insns: list, flow: dict) -> Optional[str]:
    """Why the posted listing cannot be read, or None."""
    for i, ins in enumerate(insns):
        if not isinstance(ins, dict):
            return f"'insns[{i}]' must be a row: {{idx, sass, ic}} or {{label}}"
        if ins.get("label") is not None:
            continue
        if not isinstance(ins.get("sass"), str):
            return f"'insns[{i}].sass' must be the row's text"
        if "idx" in ins and ins["idx"] is not None and not (_int(ins["idx"]) and ins["idx"] >= 0):
            return f"'insns[{i}].idx' must be the row's flow idx"
        if "ic" in ins and ins["ic"] is not None and not isinstance(ins["ic"], str):
            return f"'insns[{i}].ic' must be the row's encoding in hex"
    ctrl = flow.get("ctrl")
    if ctrl is not None and not isinstance(ctrl, list):
        return "'flow.ctrl' must list the rows' control words"
    for i, c in enumerate(ctrl or ()):
        if not _ctrl_ok(c):
            return (f"'flow.ctrl[{i}]' must be null, [] or [stall 0-15, yield 0-1, wb 0-7, rb 0-7, wait 0-63, "
                    f"reuse 0-15], got {c!r}")[:300]
    return None


def op_sass_pane(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The SASS pane's analyses of a posted listing: the "B in flight" column and the range
    readout's per-row sums, or with ``focus`` one scoreboard chip's focus."""
    t0 = time.monotonic()
    err = unknown_keys(body, _KEYS, "sass_pane")
    if err:
        return err
    if listing_src.by_name(body):
        # the stored listing the page shows, read as the page would post it (listing_src)
        posted = sorted(k for k in ("arch", "insns", "flow") if k in body)
        if posted:
            return _bad(f"send the listing by 'name' or post it, not both (posted: {posted})")
        L, err = listing_src.load(cfg, body, "sass_pane")
        if err is not None:
            return err
        body = dict(listing_src.pane_body(L), **{k: v for k, v in body.items() if k == "focus"})
    insns, flow = body.get("insns"), body.get("flow")
    if not isinstance(insns, list):
        return _bad("'insns' must be the listing's rows in order: {idx, sass, ic} or {label}")
    if not isinstance(flow, dict):
        return _bad("'flow' must be the listing's flow (ctrl, blocks, edges, ...)")
    why = _listing_error(insns, flow)
    if why:
        return _bad(why)
    try:
        if "focus" in body:
            code, out = _focus(cfg, body, insns, flow)
        else:
            code, out = 200, dict(_columns(insns, flow), ok=True, schema=SCHEMA)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as e:
        return _bad(f"the posted listing is malformed: {type(e).__name__}: {e}")
    if code == 200:
        out = dict(out, elapsed_ms=_ms(t0))
    return code, out
