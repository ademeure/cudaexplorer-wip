"""The SASS pane's column answers for the listing a build's reply carries, sent in that reply.

The page draws a listing once, with its columns (docs/LOADING.md), so after a build's reply it used to
ask ``sass_pane``, ``sass_pipe`` (the bank column's head) and ``profile_source`` (the ncu column) for
the new rows and wait for them: one more round trip before the paint, about 200 ms on Modal. A
phased ``recompile`` that sends ``columns`` gets those answers in its phase A reply instead, computed
here in the serve process, where the page's own reads of a posted listing run, from the rows the reply
carries, read as the pane reads them (``listing_src.of_rows``, the twin of the page's hidden tail) and
posted as the pane posts them (``listing_src.pane_body``, ``post_body``). The page keeps each answer
under the key of the request it would have sent itself (``AppLive.seedSassColumns``), so an answer
it would not have asked for is never read.

``columns`` is ``{function, sass_pane, sass_pipe, profile_source}``, which dispatch takes off the request's body
before the op runs, so neither the op nor its MCP tool ever sees it: the function the pane will draw,
whether its bytes column wants ``sass_pane``, the extras of its ``sass_pipe`` request (``head``,
``mem_cycles``, ``bank_stall_hides``) or null, and whether its ncu column wants ``profile_source``.
The reply's ``columns`` holds the answers the ops gave with 200, each as the op returned it; a column
that failed is left out, and the page then asks for it as before. ``KSCOPE_REPLY_COLUMNS=0`` turns
this off.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Optional

from ..occupancy import canon_arch
from . import listing_src
from .validate import Refusal, _OpConfig

KEY = "columns"
ASK_KEYS = frozenset({"function", "sass_pane", "sass_pipe", "profile_source"})
PIPE_KEYS = frozenset({"head", "mem_cycles", "bank_stall_hides"})


def enabled() -> bool:
    return os.environ.get("KSCOPE_REPLY_COLUMNS", "1") != "0"


def ask_error(ask) -> Optional[str]:
    """Why a request's ``columns`` is malformed, or None."""
    if ask is None:
        return None
    if not isinstance(ask, dict):
        return "'columns' must be an object: {function, sass_pane, sass_pipe, profile_source}"
    extra = sorted(set(ask) - ASK_KEYS)
    if extra:
        return f"'columns' takes {sorted(ASK_KEYS)}, not {extra}"
    if not isinstance(ask.get("function"), str) or not ask["function"]:
        return "'columns.function' must be the function the pane draws"
    pipe = ask.get("sass_pipe")
    if pipe is not None and (not isinstance(pipe, dict) or set(pipe) - PIPE_KEYS):
        return f"'columns.sass_pipe' must be null or an object of {sorted(PIPE_KEYS)}"
    return None


def _view_function(reply: dict, function: str):
    """``(arch, rows, flow)`` of ``function`` in the view the phase A reply carries, or None."""
    for key in ("fast_slice", "fast_view"):
        view = reply.get(key)
        fns = view.get("functions") if isinstance(view, dict) else None
        F = fns.get(function) if isinstance(fns, dict) else None
        if isinstance(F, dict):
            return view.get("arch") or reply.get("arch"), F.get("split_insns"), F.get("flow")
    return None


def _identity_sha(rows: list) -> Optional[str]:
    """The sha256 the ncu column sends as ``sass_sha256``: of the function's split rows' [[addr, encoding], ...]
    JSON, its hidden tail included, as ncusource.js identityOf writes it (the encoding without 0x, lower case,
    32 digits)."""
    pairs = []
    for r in rows:
        if r.get("label") is not None:
            continue
        if r.get("ic") is None or r.get("addr") is None:
            return None
        pairs.append([int(r["addr"]), str(r["ic"]).lower().removeprefix("0x").zfill(32)])
    if not pairs:
        return None
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def _answer(fn, cfg: _OpConfig, body: dict) -> Optional[dict]:
    """The op's 200 reply, a refusal in words included (profile_source's no_matching_profile), or None."""
    try:
        code, out = fn(cfg, body)
    except Refusal:
        return None
    return out if code == 200 and isinstance(out, dict) else None


def attach(cfg: _OpConfig, ask: Optional[dict], reply: dict) -> None:
    """Add ``reply["columns"]`` for a phase A reply whose request asked for them (``ask``, the request's
    ``columns``, which dispatch takes off the body before the op runs); never raises."""
    if not ask or not enabled() or not isinstance(reply, dict) or reply.get("ok") is not True:
        return
    t0 = time.monotonic()
    try:
        _attach(cfg, ask, reply)
    except Exception:       # noqa: BLE001 — an accelerator: the page asks for whatever is missing
        reply.pop(KEY, None)
    stages = reply.get("phase_a_stages")
    if isinstance(stages, dict):
        # what the answers added to the reply's wait, beside op_total_ms (the worker's own)
        stages["columns_ms"] = round(1000 * (time.monotonic() - t0), 1)


def _attach(cfg: _OpConfig, ask: dict, reply: dict) -> None:
    function = ask["function"]
    got = _view_function(reply, function)
    if got is None:
        return
    arch, rows, flow = got
    canon = canon_arch(arch) if isinstance(arch, str) else None
    if canon is None or not isinstance(rows, list) or not isinstance(flow, dict) \
            or not isinstance(flow.get("rw"), list):
        return
    L = listing_src.of_rows(reply.get("name") or "", function, canon, 0, "phase_a", rows, flow)
    out = {"function": function}
    from .validate import advanced_arch_refusal
    if advanced_arch_refusal("sass_pane", canon):
        # a CUDA-only arch has no SASS analyses here (validate.advanced_target_refusal), nor in the page's own asks
        ask = dict(ask, sass_pane=False, sass_pipe=None)
    if ask.get("sass_pane"):
        from .sass_pane_ops import op_sass_pane
        out["sass_pane"] = _answer(op_sass_pane, cfg, listing_src.pane_body(L))
    pipe = ask.get("sass_pipe")
    if isinstance(pipe, dict) and flow.get("blocks"):
        from .pipe_ops import op_sass_pipe
        q = dict(listing_src.post_body(L), format="json")
        q.update({k: pipe[k] for k in PIPE_KEYS if pipe.get(k) is not None and pipe.get(k) is not False})
        if isinstance(q.get("head"), int) and len(flow["rw"]) <= q["head"]:
            del q["head"]        # the head would cover the listing whole: the pane asks the whole answer then
        out["sass_pipe"] = _answer(op_sass_pipe, cfg, q)
    if ask.get("profile_source") and reply.get("name"):
        sha = _identity_sha(rows)
        if sha:
            from .profile_read_ops import _op_profile_source
            ans = _answer(_op_profile_source, cfg, {"name": reply["name"], "function": function,
                                                    "sass_sha256": sha})
            out["profile_source"] = dict(ans, sass_sha256=sha) if ans is not None else None
    reply[KEY] = {k: v for k, v in out.items() if v is not None}
