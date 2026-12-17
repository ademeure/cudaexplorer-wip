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
#: True in the guest serve, which every visitor of a box shares and which runs this op in its own process
#: (personal_backend._bootstrap): a visitor's listing, which the door lets come gzipped up to 8 MiB, is refused there
#: before any analysis when it is more than the analyses can walk for one visitor (_visitor_refusal). Each bound is far
#: above what the door's old 96 KiB of plain JSON could carry, about 800 rows, and ten times the shared Llama
#: megakernel's 1,629 rows. A person's own serve takes what it took.
VISITOR = False
MAX_VISITOR_ROWS, MAX_VISITOR_FOCUS_ROWS, MAX_VISITOR_CALL_WORK, MAX_VISITOR_TEXT = 16384, 4096, 1 << 20, 8192
#: the rows one scoreboard's focus walk may push for a visitor (sbfocus.FocusTooBig), some fifty times what a real
#: function of MAX_VISITOR_FOCUS_ROWS pushes
MAX_VISITOR_FOCUS_STEPS = 1 << 19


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
    why, steps = None, MAX_VISITOR_FOCUS_STEPS if VISITOR else None
    try:
        if kind == "wait":
            q, why = queues(cfg, body.get("arch"), insns)
            plan = sbfocus.wait_focus(flow, at, sbs, q, steps)
        else:
            plan = sbfocus.set_focus(flow, at, sbs, steps)
    except sbfocus.FocusTooBig:
        return refuse(413, "request", "visitor_listing_too_big",
                      "This scoreboard's focus walks more of the listing than this preview does for one click.")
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


def _visitor_refusal(body: dict, insns: list, flow: dict) -> Optional[str]:
    """Why a visitor's listing is more than the guest serve analyses for one visitor, or None, in one linear pass over
    each field an analysis walks more than once: the rows, and the rows a scoreboard focus walks once per in-order
    queue state (sbfocus.wait_focus); every row's text, kept to what a long mangled name needs; blocks as sassflow
    writes them, in order, apart, within the rows and each id its place, so sbfocus._Cfg places each row once and walks a
    block's edges from its last row alone; edges and dependencies a bounded number a row; and calls times blocks,
    which bounds sassmemory's pass over each callee's callers and each region entry's merge of every call's state,
    calls being the "call" edges when an older serve's flow has no calls list."""
    n = max(len(v) for v in (insns, flow.get("ctrl"), flow.get("rw")) if isinstance(v, list))
    if n > MAX_VISITOR_ROWS:
        return f"The listing has {n} rows, over the {MAX_VISITOR_ROWS} this preview analyses."
    if "focus" in body and n > MAX_VISITOR_FOCUS_ROWS:
        return f"The listing has {n} rows, over the {MAX_VISITOR_FOCUS_ROWS} a scoreboard focus reads in this preview."
    arch = body.get("arch")
    if arch is not None and not (isinstance(arch, str) and len(arch) <= 64):
        return "The listing's arch is not an arch's name."
    if any(isinstance(v, str) and len(v) > MAX_VISITOR_TEXT for ins in insns for v in ins.values()):
        return f"A row of the listing is longer than the {MAX_VISITOR_TEXT} characters this preview analyses."
    blocks = flow.get("blocks") if isinstance(flow.get("blocks"), list) else []
    end = -1
    for i, b in enumerate(blocks):        # sassmemory reads a block by its place and sbfocus by its id: one and the same
        if not (isinstance(b, dict) and _int(b.get("id")) and b["id"] == i and _int(b.get("first"))
                and _int(b.get("last")) and end < b["first"] <= b["last"] < n):
            return "The listing's blocks are not a function's blocks: in order, each row in one block, each block once."
        end = b["last"]
    edges = flow.get("edges") if isinstance(flow.get("edges"), list) else []
    deps = flow.get("sb_deps") if isinstance(flow.get("sb_deps"), list) else []
    if len(edges) > 16 * n + 1024 or len(deps) > 8 * n + 64:
        return f"The listing has {len(edges)} edges and {len(deps)} dependencies, more than its {n} rows have."
    calls = flow.get("calls")
    calls = len(calls) if isinstance(calls, list) else sum(
        1 for e in edges if isinstance(e, list) and len(e) > 2 and e[2] == "call")
    if calls * len(blocks) > MAX_VISITOR_CALL_WORK:
        return f"The listing has {calls} calls and {len(blocks)} blocks, more than this preview analyses."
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
    why = _visitor_refusal(body, insns, flow) if VISITOR else None
    if why:
        return refuse(413, "request", "visitor_listing_too_big", why)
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
