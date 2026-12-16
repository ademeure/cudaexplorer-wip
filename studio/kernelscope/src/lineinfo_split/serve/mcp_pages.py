"""Over-cap MCP results: outlines with ``$page`` stubs and a page store bound to the calling
principal, whose parts ``get_page`` hands out under each call's own ``max_bytes``.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import itertools
import json
import os
import re
import secrets
import threading
import time
import zlib
from typing import Optional, Tuple

from rsi_core import exact_ints, forksafe


_MAX_TEXT = 4 * 1024 * 1024      # the hard cap: no reply is inlined past it
DEFAULT_MAX_BYTES = 64 * 1024
MIN_MAX_BYTES = 8 * 1024         # a page's envelope and a stub must still fit


def _bad(msg: str, code: str = "bad_request") -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "code": code, "error": msg}


# A refusal's words an over-cap outline keeps verbatim: "why did it fail" never needs a get_page.
# ``short`` is a refusal's five or six words for a person (ktime/refusal_short.py).
_REFUSAL_KEYS = ("ok", "stage", "code", "short", "error", "hint")
_REFUSAL_CHARS = 2000
_WARNING_CHARS = 400        # a deployment's storage_warning in an outline
_OWN_WARNING_CHARS = 600    # a reply's own ``warning`` in an outline
_OUTPUTS_WARNING_CHARS = 200    # a ktime reply's ``outputs_warning`` (output_gate.outputs_line)
_SCHEDULE_LABEL_CHARS = 600     # a ktime reply's ``schedule_label`` (ktime/schedule.py label_text)


def _refusal_head(payload) -> dict:
    """What every outline of a refusal shows first, plus a storage_warning that must not be paged away."""
    out = {}
    if not isinstance(payload, dict):
        return out
    if payload.get("ok") is False:
        for k in _REFUSAL_KEYS:
            v = payload.get(k)
            if isinstance(v, str) and len(v) > _REFUSAL_CHARS:
                v = v[:_REFUSAL_CHARS - 1] + "…"
            if v is not None and not isinstance(v, (dict, list)):
                out[k] = v
    warn = payload.get("storage_warning")
    if isinstance(warn, str) and warn:
        out["storage_warning"] = warn if len(warn) <= _WARNING_CHARS else warn[:_WARNING_CHARS - 1] + "…"
    return out


def _with_own_warning(outline: dict, payload) -> dict:
    """``outline`` with the reply's own ``warning`` after ok/stage, then a ktime reply's
    ``outputs_warning`` (the output gate's outputs it left unchecked), and its ``default_launch``
    block, all kept at any cap, each within its own length. A ktime run's ``schedule_label``
    leads them all."""
    if not isinstance(payload, dict) or not isinstance(outline, dict):
        return outline
    label = payload.get("schedule_label")
    keep_label = isinstance(label, str) and bool(label)
    warn = payload.get("warning")
    ow = payload.get("outputs_warning")
    keep_ow = isinstance(ow, str) and bool(ow)
    dl = payload.get("default_launch")
    keep_dl = isinstance(dl, dict)
    if keep_dl:
        # bounded so the outline fits the smallest cap with its handle
        def bound(v):
            if isinstance(v, str):
                return v if len(v) <= 600 else v[:600] + "…"
            if isinstance(v, list):
                return [bound(x)[:120] if isinstance(x, str) else bound(x) for x in v[:8]]
            if isinstance(v, dict):
                return {k: bound(x) for k, x in v.items()}
            return v
        cut = bound(dl)
        if cut != dl:
            cut["cut"] = "get_page /default_launch has it whole"
        dl = cut
    if not (isinstance(warn, str) and warn) and not keep_dl and not keep_ow and not keep_label:
        return outline
    out = {}
    if keep_label:
        out["schedule_label"] = (label if len(label) <= _SCHEDULE_LABEL_CHARS
                                 else label[:_SCHEDULE_LABEL_CHARS - 1] + "…")
    out.update((k, outline[k]) for k in ("ok", "stage") if k in outline)
    if isinstance(warn, str) and warn:
        out["warning"] = (warn if len(warn) <= _OWN_WARNING_CHARS
                          else warn[:_OWN_WARNING_CHARS - 1] + "…")
    if keep_ow:
        out["outputs_warning"] = (ow if len(ow) <= _OUTPUTS_WARNING_CHARS
                                  else ow[:_OUTPUTS_WARNING_CHARS - 1] + "…")
    out.update((k, v) for k, v in outline.items()
               if k not in out and not (keep_dl and k == "default_launch"))
    if keep_dl:
        out["default_launch"] = dl
    return out


# Over-cap results are held compressed for get_page. The count is wide (every agent of the serve
# holds artifact-sized replies at once) and the byte budget does the work; a result over
# _PAGE_MAX_RAW is not held at all.
_PAGE_TTL_S = 900.0
#: get_page's unknown_page hint: a GPU result is stored, so it names the durable re-reads before a
#: re-run, which would hold a shared GPU for nothing (each tool and key checked against its schema)
_UNKNOWN_PAGE_HINT = (
    "a GPU result is stored, so read it again instead of running it again: run_result {id} or "
    "runs {name, run_id} for a run, sweep_get {name, sweep_id}, profile_get {name, run_id}, "
    "ktime_get {name, run_id}, power_get {run_id}, trace_get {name, id}, sass_trace_get "
    "{name, run_id}, comparison_get {comparison}, with max_bytes: 0 for the whole reply. A page "
    f"handle lasts {int(_PAGE_TTL_S // 60)} minutes and does not survive a serve restart; only "
    "for a build or a read, run the tool again")
_PAGE_MAX_ENTRIES = 256
_PAGE_MAX_BYTES = 64 * 1024 * 1024
_PAGE_MAX_RAW = 256 * 1024 * 1024
# one principal's share: a busy agent drops its own oldest results, never everyone else's
_PAGE_MAX_PER_ACTOR = 64
# Decoded results kept so paging does not re-parse per part (0.33 s a call on 12 MB); decoded JSON
# can take 20x its bytes, so two of up to 4 MiB stay under about 200 MB.
_PAGE_DECODED = 2
_PAGE_DECODED_MAX_RAW = 4 * 1024 * 1024
# An outline's JSON budget, the depth it opens, and the widest object it opens (wider is a stub
# naming its first _STUB_KEYS keys).
_OUTLINE_BUDGET = 64 * 1024
_OUTLINE_DEPTH = 3
_OPEN_MAX_KEYS = 200
_STUB_KEYS = 40                     # object keys a stub lists
_STUB_FIRST = 1024                  # an array stub shows element 0 up to this size
# A longer object key is shown cut and addressed by position, ``~k<index>`` (RFC 6901 escapes only
# ~0 and ~1, so no real key can spell it).
_KEY_SHOW = 4096
_KEYPOS_RE = re.compile(r"~k(0|[1-9][0-9]*)")


class _PageStore:
    """Over-cap tool results held compressed for ``get_page`` under a random handle bound to the
    calling principal; a read by anyone else answers exactly like an unknown handle.

    A page may show any kernel's or project's content, so its store is bound to a durable
    retirement counter before the request reads input. Explicit item or kernel removal and
    project deletion retire those snapshots. Ordinary bounded history/capture replacement and
    run payload replacement keep the pages."""

    def __init__(self, data_dir: Optional[str] = None):
        self._lock = threading.Lock()
        self._items: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
        self._bytes = 0
        self._decoded: "collections.OrderedDict[str, object]" = collections.OrderedDict()
        self._retired = False
        self._data_dir = data_dir
        self._retirement = None

    def retire(self) -> None:
        """Forget every result and refuse a late publication by an older request."""
        with self._lock:
            self._retire()

    def _retire(self) -> None:
        self._retired = True
        self._items.clear()
        self._decoded.clear()
        self._bytes = 0

    def _state(self):
        if self._data_dir is None:
            return ()
        from ..items.database import retirement_state
        return retirement_state(self._data_dir)

    def keep(self) -> bool:
        """Keep pages only in their store incarnation and before its next data retirement."""
        state = self._state()             # never perform store I/O under a page lock
        with self._lock:
            return self._keep(state)

    def _keep(self, state) -> bool:
        if self._retirement is None:
            self._retirement = state
        elif self._retirement != state:
            self._retire()
        return not self._retired

    def _drop(self, handle: str) -> None:
        item = self._items.pop(handle, None)
        self._decoded.pop(handle, None)
        if item is not None:
            self._bytes -= len(item[2])

    def put(self, actor: str, tool: str, raw: bytes) -> Optional[str]:
        if len(raw) > _PAGE_MAX_RAW:
            return None
        z = zlib.compress(raw, 1)
        if len(z) > _PAGE_MAX_BYTES:
            return None
        now = time.monotonic()
        handle = "pg_" + secrets.token_hex(12)
        state = self._state()
        with self._lock:
            if not self._keep(state):
                return None
            for h in [h for h, it in self._items.items() if it[1] <= now]:
                self._drop(h)
            mine = [h for h, it in self._items.items() if it[0] == actor]
            for h in mine[:max(len(mine) - _PAGE_MAX_PER_ACTOR + 1, 0)]:
                self._drop(h)                  # this principal's oldest first
            # under pressure the caller's own oldest go first; another's only when it holds none
            while self._items and (len(self._items) >= _PAGE_MAX_ENTRIES
                                   or self._bytes + len(z) > _PAGE_MAX_BYTES):
                own = next((h for h, it in self._items.items() if it[0] == actor), None)
                self._drop(own if own is not None else next(iter(self._items)))
            self._items[handle] = (actor, now + _PAGE_TTL_S, z, tool)
            self._bytes += len(z)
        return handle

    def get(self, actor: str, handle: str):
        """``(payload, tool)``, or None for an unknown, expired or foreign handle."""
        state = self._state()
        with self._lock:
            if not self._keep(state):
                return None
            item = self._items.get(handle)
            if item is None:
                return None
            owner, expires, z, tool = item
            if expires <= time.monotonic():
                self._drop(handle)
                return None
            if owner != actor:
                return None
            self._items.move_to_end(handle)     # read = recently used
            doc = self._decoded.get(handle)
            if doc is not None:
                self._decoded.move_to_end(handle)
                return doc, tool
        raw = zlib.decompress(z)
        doc = json.loads(raw)
        if len(raw) <= _PAGE_DECODED_MAX_RAW:
            with self._lock:
                if handle in self._items:
                    self._decoded[handle] = doc
                    while len(self._decoded) > _PAGE_DECODED:
                        self._decoded.popitem(last=False)
        # shared and cached: callers must not mutate `doc`
        return doc, tool


_STORE_LOCK = forksafe.fresh(threading.Lock())
_CALL_STORE = contextvars.ContextVar("kscope_mcp_page_store", default=None)


@contextlib.contextmanager
def call_scope(srv):
    """Bind a reply to the retirement state before its operation reads any input."""
    token = _CALL_STORE.set((srv, _pages(srv)))
    try:
        yield
    finally:
        _CALL_STORE.reset(token)


def _pages(srv) -> _PageStore:
    """The serve's page store, replaced after explicit data retirement or workspace replacement."""
    bound = _CALL_STORE.get()
    if bound is not None and bound[0] is srv:
        return bound[1]
    store = getattr(srv, "_mcp_pages", None)
    if store is None or not store.keep():
        with _STORE_LOCK:
            store = getattr(srv, "_mcp_pages", None)
            if store is None or store._retired:
                store = srv._mcp_pages = _PageStore(getattr(srv, "root_data_dir", None))
        store.keep()
    return store


def settle(srv) -> None:
    """Observe durable retirements; ordinary in-place payload replacements keep pages."""
    store = getattr(srv, "_mcp_pages", None)
    if store is not None:
        store.keep()


def forget_workspace(srv, data_dir) -> None:
    """Retire the serve's pages, and refuse an older request's late publication, when its whole
    workspace is forgotten."""
    root = getattr(srv, "root_data_dir", None)
    store = getattr(srv, "_mcp_pages", None)
    if store is not None and root is not None and os.path.realpath(root) == os.path.realpath(data_dir):
        store.retire()


def _after_page_fork() -> None:
    # at the fork: a context variable can only be reset in the context the child runs in
    _CALL_STORE.set(None)


os.register_at_fork(after_in_child=_after_page_fork)


def _dumps(value) -> str:
    """Compact JSON, UTF-8 unless a lone surrogate forces escapes."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    return text


def _nbytes(value) -> int:
    return len(_dumps(value).encode("utf-8"))


def _pointer(path: list) -> str:
    """A path of keys and indices as an RFC 6901 pointer; a positional member is ``~k<i>``."""
    return "".join(("/~k%d" % p[1]) if isinstance(p, tuple)
                   else "/" + str(p).replace("~", "~0").replace("/", "~1")
                   for p in path)


def _key_view(k, i: int, show: int = _KEY_SHOW):
    """``(shown key, path element)``: the key, or a long key's head, length and ``~k<i>`` position."""
    k = str(k)
    if len(k) <= show:
        return k, k
    return f"{k[:show]}…[{len(k)} chars, ~k{i}]", ("~k", i)


def _show_for(budget: int) -> int:
    """Key characters a part with ``budget`` bytes can show (a character may take 12 bytes);
    ``_KEY_SHOW`` whenever it fits, so a key reads the same in the outline and its parts."""
    if budget >= _KEY_SHOW * 12 + 1024:
        return _KEY_SHOW
    return max(64, budget // 16)


def _head_items(value: list, room: int) -> list:
    """The leading items of ``value`` whose JSON fits ``room`` bytes."""
    used, n = 2, 0
    for it in value:
        used += _nbytes(it) + 1
        if used > room:
            break
        n += 1
    return value[:n]


def _head_chars(value: str, room: int) -> str:
    """The longest head of ``value`` whose JSON fits ``room`` bytes, or ""."""
    n = min(len(value), room)
    while n > 0 and _nbytes(value[:n]) > room:
        n = n * 3 // 4
    return value[:n]


def _mini_stub(value, path: list, size: int) -> dict:
    """The smallest honest stub: where, how big, what type and how many."""
    st = {"path": _pointer(path), "bytes": size}
    if isinstance(value, dict):
        st.update(type="object", n_keys=len(value))
    elif isinstance(value, list):
        st.update(type="array", items=len(value))
    elif isinstance(value, str):
        st.update(type="string", chars=len(value))
    else:
        st["type"] = type(value).__name__
    return {"$page": st}


def _stub(value, path: list, size: int, room: int = 0) -> dict:
    """A big value's stub, with as much of its shape as ``room`` holds (first keys, leading items,
    a string's head), so a first answer often needs no get_page."""
    st = _mini_stub(value, path, size)["$page"]
    room = max(room - _nbytes(st) - 64, 0)     # the stub's own fields
    if isinstance(value, dict):
        keys = []
        for i, k in enumerate(itertools.islice(value, _STUB_KEYS)):
            shown = _key_view(k, i)[0]
            room -= _nbytes(shown) + 1
            if room < 0:
                break
            keys.append(shown)
        st["keys"] = keys
        if len(keys) < len(value):
            st["more_keys"] = {"offset": len(keys),
                               "fetch": "get_page {handle, path, keys: true, offset}"}
    elif isinstance(value, list):
        head = _head_items(value, room)
        if head:
            st.update(head=head, next_offset=len(head))
        elif value and _nbytes(value[0]) <= min(_STUB_FIRST, room):
            st["first"] = value[0]
    elif isinstance(value, str):
        head = _head_chars(value, room)
        if head:
            st["head"] = head
    return {"$page": st}


def _outline(value, path: list, budget: int, depth: int, size: int = None):
    """``value`` cut to about ``budget`` JSON bytes: small members verbatim, smallest first, each
    big one opened again (to ``_OUTLINE_DEPTH``) or stubbed."""
    if size is None:
        size = _nbytes(value)
    if size <= budget:
        return value
    if not isinstance(value, dict) or depth >= _OUTLINE_DEPTH or len(value) > _OPEN_MAX_KEYS:
        return _stub(value, path, size, budget)
    items = list(value.items())
    sizes = [_nbytes(v) for _k, v in items]
    views = [_key_view(k, i) for i, (k, _v) in enumerate(items)]
    out, left, big = {}, budget, []
    for i in sorted(range(len(items)), key=lambda i: sizes[i]):
        cost = sizes[i] + len(views[i][0]) + 4
        if cost <= left // 2 or (sizes[i] <= 256 and cost <= left):
            out[i] = items[i][1]
            left -= cost
        else:
            big.append(i)
    share = left // max(len(big), 1)
    for i in big:
        if share < 512:
            # too many big members to show each one's shape: a compact stub each
            out[i] = _mini_stub(items[i][1], path + [views[i][1]], sizes[i])
        else:
            out[i] = _outline(items[i][1], path + [views[i][1]], share, depth + 1, sizes[i])
    return {views[i][0]: out[i] for i in range(len(items))}


def _keys_view(value: dict, path: list, budget: int) -> dict:
    """The outline of last resort: an object as its keys (small values verbatim, big ones stubbed)
    until ``budget``, the rest named by position in ``$more``, so no key goes unnamed."""
    out, used = {}, 2
    for i, (k, v) in enumerate(value.items()):
        shown, tok = _key_view(k, i)
        size = _nbytes(v)
        shown_v = v if size <= 256 else _mini_stub(v, path + [tok], size)
        cost = _nbytes(shown) + _nbytes(shown_v) + 2
        if used + cost > budget:
            out["$more"] = {"path": _pointer(path), "offset": i,
                            "n_keys": len(value),
                            "fetch": "get_page {handle, path, offset}"}
            break
        out[shown] = shown_v
        used += cost
    return out


def cap_note_words(asked) -> Optional[str]:
    """What ``_cap_note`` adds for a max_bytes of ``asked``, or None when it adds nothing."""
    if not (isinstance(asked, int) and not isinstance(asked, bool) and 0 < asked < MIN_MAX_BYTES):
        return None
    return (f"max_bytes {asked} was raised to {MIN_MAX_BYTES}, the least cap "
            "(a page needs room); this reply fits it whole")


def _cap_note(payload, text: str, asked, cap: Optional[int]):
    """``(payload, text)`` with ``cap_note`` when a max_bytes under MIN_MAX_BYTES was raised and the
    reply is longer than asked; never when the note would push the reply past the cap."""
    if not (isinstance(asked, int) and not isinstance(asked, bool)
            and 0 < asked < MIN_MAX_BYTES and isinstance(payload, dict)
            and not payload.get("truncated") and len(text.encode("utf-8")) > asked):
        return payload, text
    out = dict(payload, cap_note=cap_note_words(asked))
    t2 = _dumps(out)
    if len(t2.encode("utf-8")) > (cap or DEFAULT_MAX_BYTES):
        return payload, text
    return out, t2


# A plan save echoed its source and the resolved plan (8 KiB) even at max_bytes 1000, since a small
# cap is raised and a reply under it goes whole. A save answers its verdict: these keys, every
# note-like key and every small value stay whole; the bulk is paged.
_PLAN_SAVE_KEEP = ("ok", "stage", "warning", "saved", "broken", "format", "path",
                   "retired", "copied_from", "subject", "elapsed_ms")
_PLAN_EVAL_KEEP = ("ok", "stage", "code", "error", "hint", "kernel", "step", "target", "function")
_PLAN_NOTE_RE = re.compile(r"(^|_)(note|notes|warning|warnings|why|hint|error|errors|"
                           r"unchecked|on_run|next|stale|at_risk)$")
_PLAN_SMALL = 200
_PLAN_EVAL_ROWS = 32


def is_plan_save(tool: str, args) -> bool:
    """Is this ``plan`` call a save (``source``, ``copy_from`` or ``update`` sent)?"""
    return tool == "plan" and isinstance(args, dict) and any(
        args.get(k) is not None for k in ("source", "copy_from", "update"))


def _eval_verdict(ev):
    """An evaluation's verdict, or each step's of a program save's list."""
    if isinstance(ev, list):
        rows = [_eval_verdict(x) for x in ev[:_PLAN_EVAL_ROWS]]
        if len(ev) > _PLAN_EVAL_ROWS:
            rows.append({"$more": len(ev) - _PLAN_EVAL_ROWS, "path": "/eval"})
        return rows
    if not isinstance(ev, dict):
        return ev
    # a bool is a verdict whatever its key (a program save's ``checked``)
    return {k: (_head_chars(v, 600) if isinstance(v, str) else v)
            for k, v in ev.items() if k in _PLAN_EVAL_KEEP or _PLAN_NOTE_RE.search(k)
            or isinstance(v, bool)}


def plan_save_outline(handler, payload, asked):
    """A successful plan save's outline under a ``max_bytes`` below MIN_MAX_BYTES: the verdict
    whole, every other key a stub, and the page handle.

    None when no such cap was asked, the reply fits, it is a refusal, or it cannot be held (then
    it goes whole).
    """
    if not (isinstance(asked, int) and not isinstance(asked, bool)
            and 0 < asked < MIN_MAX_BYTES and isinstance(payload, dict)
            and payload.get("ok") is True):
        return None
    raw = _dumps(payload).encode("utf-8")
    if len(raw) <= asked:
        return None
    handle = _pages(handler.server).put(getattr(handler, "_actor", "unknown"), "plan", raw)
    if not handle:
        return None
    out = {}
    for k, v in payload.items():
        size = _nbytes(v)
        if k == "eval":
            ev = _eval_verdict(v)
            if ev == v:
                out[k] = v
            elif isinstance(ev, dict):          # the verdict, and where the rest is
                out[k] = {**ev, **_mini_stub(v, [k], size)}
            else:                               # a program save's per-step list
                out[k] = {"steps": ev, **_mini_stub(v, [k], size)}
        elif k in _PLAN_SAVE_KEEP or _PLAN_NOTE_RE.search(str(k)) or size <= _PLAN_SMALL:
            out[k] = v
        else:
            out[k] = _mini_stub(v, [k], size)
    out["truncated"] = True
    out["page"] = {"handle": handle, "bytes": len(raw), "cap": asked,
                   "expires_s": int(_PAGE_TTL_S),
                   "fetch": "get_page {handle, path, offset?, limit?}",
                   "why": "a save answers its verdict; the source you sent and the "
                          "resolved plan are on the page (max_bytes: 0 answers whole)"}
    return out


def _pair_notes_once(sent: dict) -> dict:
    """Keep the full comparison caveats in the brief and point identical copies there."""
    timing, brief = sent.get("timing"), sent.get("brief")
    if not isinstance(timing, dict) or not isinstance(brief, dict):
        return sent
    links = {key: {"$same_as": "/brief/" + key}
             for key in ("caveat", "vouch_caveat", "work_caveat", "l2_caveat")
             if isinstance(timing.get(key), str) and timing[key] == brief.get(key)
             and _nbytes(timing[key]) > _nbytes({"$same_as": "/brief/" + key})}
    return {**sent, "timing": {**timing, **links}} if links else sent


def shape_reply(handler, tool: str, payload, cap: int):
    """``(payload, text, unheld)``: a tool's answer as sent under ``cap`` bytes.

    A GPU verb's success leads with its decision numbers; over the cap it is an outline with a page
    handle (``unheld``: too big to hold for paging).
    """
    from . import mcp_brief
    # a forwarded KernelBox reply arrives under the rule already: its ints come back, so the
    # outline and each page below derive their own big_ints block
    payload = mcp_brief.lead(tool, exact_ints.restore(payload))
    # Integers past 2**53 - 1 go as exact decimal strings (a JavaScript client rounds them), applied
    # to what is sent, after the brief is computed. The page store holds the op's own numbers, so
    # each get_page part goes through this rule again.
    sent = exact_ints.exact_reply(payload)
    text = _dumps(sent)
    raw = text.encode("utf-8")
    unheld = False
    if len(raw) > cap and tool == "bench_pair" and isinstance(sent, dict):
        # The standard two-side comparison can cross the smallest cap just by repeating
        # the same caveat. Use references only if the whole reply then fits. A paged
        # reply must still be derived from unmodified values, so every pointer resolves.
        compact = _pair_notes_once(sent)
        if compact is not sent:
            short = _dumps(compact)
            if len(short.encode("utf-8")) <= cap:
                return compact, short, False
    if len(raw) > cap:
        plain = raw if sent is payload else _dumps(payload).encode("utf-8")
        held = _detail_handle(handler, tool, payload)
        outline = _over_cap_result(handler, tool, payload, plain, cap,
                                   sent_bytes=len(raw), held=held)
        if held is not None and not _stubs_resolve(handler, held, outline):
            # a stub only the compacted reply can answer: page it under its own handle
            outline = _over_cap_result(handler, tool, payload, plain, cap,
                                       sent_bytes=len(raw))
        sent = exact_ints.exact_reply(outline)
        text = _dumps(sent)
        unheld = not (sent.get("page") or {}).get("handle")
    return sent, text, unheld


def _op_page(outline: dict) -> dict:
    """``outline`` with the op's own top-level ``page`` renamed ``op_page``, so the binding's page
    handle does not overwrite it; its stubs still point at ``/page/...`` in the held reply."""
    if "page" not in outline:
        return outline
    return {("op_page" if k == "page" else k): v for k, v in outline.items()}


def _detail_handle(handler, tool: str, payload) -> Optional[str]:
    """The handle a standard detail level already holds the whole reply under, while held.

    An outline of a compacted reply hands out that one handle: every path of the compacted reply
    resolves in the whole one, and no second entry can evict the first.
    """
    from . import mcp_brief
    if tool not in mcp_brief.detail_tools() or not isinstance(payload, dict):
        return None
    for key in ("detail_omitted", "omitted"):
        om = payload.get(key)
        h = om.get("handle") if isinstance(om, dict) else None
        # the standard level only: a brief reply's outline keeps its own
        if isinstance(h, str) and h.startswith("pg_") and om.get("level") == "standard":
            if _pages(handler.server).get(getattr(handler, "_actor", "unknown"), h):
                return h
            return None
    return None


def _stubs_resolve(handler, handle: str, outline) -> bool:
    """Does every ``$page`` stub path ``outline`` advertises resolve in the reply under ``handle``?"""
    got = _pages(handler.server).get(getattr(handler, "_actor", "unknown"), handle)
    if got is None:
        return False
    doc = got[0]
    paths = []

    def walk(v):
        if isinstance(v, dict):
            st = v.get("$page")
            if isinstance(st, dict) and isinstance(st.get("path"), str):
                paths.append(st["path"])
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(outline)
    # _resolve_pointer gives (value, path) on success, (None, error words) on a miss
    return all(isinstance(_resolve_pointer(doc, p)[1], list) for p in paths)


def _over_cap_result(handler, tool: str, payload, raw: bytes,
                     cap: int = _MAX_TEXT, sent_bytes: Optional[int] = None,
                     held: Optional[str] = None) -> dict:
    """An over-cap payload as ``outline + page``, the whole of it under ``cap`` bytes."""
    budget = min(_OUTLINE_BUDGET, cap // 2)
    # a GPU verb's brief and lead keys stay whole, so the first page holds the decision numbers
    from . import mcp_brief
    keep = mcp_brief.pinned(tool, payload, _nbytes)
    pins = {k: payload[k] for k in keep}
    if pins and _nbytes(pins) <= budget - 1024:
        # pinned values held out as null with every key in place, so a positional pointer (~k<i>)
        # still indexes the held reply; rest's size is derived, not re-serialized
        rest = {k: (None if k in pins else v) for k, v in payload.items()}
        size = len(raw) - sum(_nbytes(v) - 4 for v in pins.values())
        cut = _outline(rest, [], budget - _nbytes(pins), 0, size)
        if isinstance(cut, dict) and "$page" not in cut:
            outline = {k: (pins[k] if k in pins else v) for k, v in cut.items()}
        else:
            outline = {"ok": payload.get("ok"), **pins, "result": cut}
    else:
        pins = {}
        outline = _outline(payload, [], budget, 0, len(raw))
    if not isinstance(outline, dict) or "$page" in outline:
        outline = {"ok": payload.get("ok") if isinstance(payload, dict) else None,
                   "result": outline}
    store = _pages(handler.server)
    handle = held if held is not None else store.put(
        getattr(handler, "_actor", "unknown"), tool, raw)
    # the whole reply's bytes as sent (big ints as strings), not as held
    nb = len(raw) if sent_bytes is None else max(len(raw), int(sent_bytes))
    if handle is not None:
        page = {"handle": handle, "bytes": nb, "cap": cap,
                "expires_s": int(_PAGE_TTL_S),
                "fetch": "get_page {handle, path, offset?, limit?}"}
        if nb + 4096 <= _MAX_TEXT:
            # what the whole would cost, so a caller can decide
            need = -(-(nb + 4096) // 1024) * 1024
            page["whole"] = (f"max_bytes: {need} answers it whole, about "
                             f"{max(nb // 3000, 1)}k tokens")
    else:
        page = {"handle": None, "bytes": len(raw),
                # put refuses past either cap, and a full readback passes the compressed one first
                "error": f"the result is {len(raw)} bytes, more than this serve holds for paging "
                         f"({_PAGE_MAX_RAW} bytes, or {_PAGE_MAX_BYTES} once compressed): narrow "
                         "the request; a run's whole outputs are in its h5_path, which h5_slice "
                         "and h5_stats read"}
        if store._retired:
            page.update(code="page_invalidated", error="the result was invalidated by kernel, "
                        "project or workspace removal; repeat the request")
    head = _refusal_head(payload)
    # measured as sent: the big ints' quotes and the big_ints block they add count against the
    # cap, which a retry once could not shrink below MIN_MAX_BYTES
    measure = lambda o: _nbytes(exact_ints.exact_reply(o))  # noqa: E731
    outline = _with_own_warning(
        {**head, **_op_page({k: v for k, v in outline.items() if k not in head}),
         "truncated": True, "page": page}, payload)
    if measure(outline) > cap:
        # the outline itself is too big: every key still named, values stubbed
        base = (_keys_view(payload, [], cap // 2)
                if isinstance(payload, dict) else {})
        if pins and _nbytes(pins) <= cap // 4:
            lead = {k: base[k] for k in ("ok", "stage") if k in base}
            base = {**lead, **pins, **{k: v for k, v in base.items() if k not in pins}}
        outline = _with_own_warning(
            {**head, **_op_page({k: v for k, v in base.items() if k not in head}),
             "truncated": True, "page": page}, payload)
    if measure(outline) > cap and page.get("handle"):
        # the handle alone still reaches all of it (get_page {keys: true})
        outline = _with_own_warning(
            {"ok": payload.get("ok") if isinstance(payload, dict) else None,
             **head, "truncated": True,
             "page": {"handle": page["handle"], "bytes": len(raw)}}, payload)
    if measure(outline) > cap:
        outline = {"ok": False, "truncated": True,
                   "error": "result too large to outline; narrow the request"}
        if head.get("storage_warning"):
            outline["storage_warning"] = head["storage_warning"]
        outline = _with_own_warning(outline, payload)
        if head.get("ok") is False:
            # A refusal keeps its stage, code and as much of its words as the cap holds (long
            # multibyte words once passed the character cut and lost all three).
            small = {k: v for k, v in head.items() if k in ("stage", "code", "storage_warning")
                     and isinstance(v, str) and len(v) <= 200 + (_WARNING_CHARS if k == "storage_warning" else 0)}
            outline = _with_own_warning({"ok": False, **small, "truncated": True}, payload)
            room = cap - _nbytes(dict(outline, error="")) - 64
            words = head.get("error") if isinstance(head.get("error"), str) else ""
            outline["error"] = _head_chars(words, max(room, 0)) or \
                "the refusal's words are too large for max_bytes; raise it"
    return outline


_INDEX_RE = re.compile(r"0|[1-9][0-9]*")    # RFC 6901: no sign, no leading zero


def _resolve_pointer(doc, ptr: str):
    """``(value, path)`` at the JSON pointer ``ptr``, or ``(None, error)``."""
    if ptr in ("", None):
        return doc, []
    if not isinstance(ptr, str) or not ptr.startswith("/"):
        return None, "'path' must be a JSON pointer: \"\" or /key/0/..."
    cur, path = doc, []
    for raw in ptr[1:].split("/"):
        if isinstance(cur, dict) and _KEYPOS_RE.fullmatch(raw):
            i = int(raw[2:])
            if i >= len(cur):
                return None, (f"{_pointer(path) or '/'} has {len(cur)} keys: {raw!r} is past them")
            cur = cur[next(k for j, k in enumerate(cur) if j == i)]
            path.append(("~k", i))
            continue
        tok = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict):
            if tok not in cur:
                return None, f"no key {tok!r} at {_pointer(path) or '/'}"
            cur = cur[tok]
            path.append(tok)
        elif isinstance(cur, list):
            if not _INDEX_RE.fullmatch(tok) or int(tok) >= len(cur):
                return None, (f"{_pointer(path) or '/'} is an array of "
                              f"{len(cur)}: {tok!r} is not an index in it")
            cur = cur[int(tok)]
            path.append(int(tok))
        else:
            return None, f"{_pointer(path) or '/'} is a {type(cur).__name__}, not a container"
    return cur, path


def _fit(items, budget: int) -> int:
    """How many of ``items`` fit in ``budget`` JSON bytes; at least one."""
    used, n = 2, 0
    for it in items:
        used += _nbytes(it) + 1
        if used > budget and n:
            break
        n += 1
    return n


def _fit_part(items: list, budget: int) -> list:
    """The leading ``items`` whose JSON together fits ``budget`` (at least one).

    Measured on the part: one lone surrogate escapes the whole reply and doubles what items
    measured alone.
    """
    if not items:
        return items
    part = items[:_fit(items, budget)]
    while len(part) > 1 and _nbytes(part) > budget:
        part = part[:max(len(part) * 3 // 4, 1)]
    return part


def _page_part(handler, args: dict, cap: Optional[int] = None) -> Tuple[int, dict]:
    """``get_page``: items ``offset..offset+limit`` of a held result's part, cut to fit ``cap``.

    One item still over the cap comes back as its outline; ``keys: true`` pages an object's names.
    """
    cap = DEFAULT_MAX_BYTES if cap is None else cap
    handle = args.get("handle")
    if not isinstance(handle, str) or not handle:
        return _bad("'handle' (a result's page.handle) is required")
    offset, limit = args.get("offset", 0), args.get("limit")
    for key, v, low in (("offset", offset, 0), ("limit", limit, 1)):
        # a limit of 0 would never move next_offset: a pager that loops for ever
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < low):
            return _bad(f"'{key}' must be an integer >= {low}")
    ptr = args.get("path", "")
    if ptr is not None and not isinstance(ptr, str):
        return _bad("'path' must be a JSON pointer string", "bad_path")
    keys_only = args.get("keys", False)
    if not isinstance(keys_only, bool):
        return _bad("'keys' must be true or false")
    got = _pages(handler.server).get(getattr(handler, "_actor", "unknown"), handle)
    if got is None:
        return 404, {"ok": False, "stage": "request", "code": "unknown_page",
                     "error": f"no held result {handle!r}: it expired, the serve "
                              "restarted, or another principal made it",
                     "hint": _UNKNOWN_PAGE_HINT}
    doc, tool = got
    value, path = _resolve_pointer(doc, ptr)
    if isinstance(path, str):
        code, body = _bad(path, "bad_path")
        body["hint"] = ("get_page {handle, keys: true} lists the top-level keys (add path for an "
                        "object below); each $page stub in the outline names its own path")
        return code, body
    out = {"ok": True, "stage": "done", "handle": handle, "tool": tool, "path": _pointer(path)}
    # the envelope and the JSON-RPC frame take the rest of the cap
    budget = max(cap - 1024 - 2 * len(out["path"]), cap // 2)
    if keys_only:
        if not isinstance(value, dict):
            kind = "an array" if isinstance(value, list) else f"a {type(value).__name__}"
            return _bad(f"keys: true lists an object's keys; {out['path'] or '/'} is {kind}")
        total = len(value)
        start = min(offset or 0, total)
        end = total if limit is None else min(total, start + limit)
        # a long key cut short enough that one name always fits the part
        show = _show_for(budget)
        names = [_key_view(k, start + j, show)[0]
                 for j, k in enumerate(itertools.islice(value, start, end))]
        names = _fit_part(names, budget)
        out.update(type="keys", total=total, offset=start, count=len(names), value=names)
        if start + len(names) < total:
            out["next_offset"] = start + len(names)
        return 200, out
    if isinstance(value, (list, dict, str)):
        total = len(value)
        start = min(offset or 0, total)
        end = total if limit is None else min(total, start + limit)
        if isinstance(value, str):
            # measured, not assumed (a character is 1 to 12 bytes of JSON), and a part never
            # reports text it did not return
            end = min(end, start + budget)
            while end - start > 1 and _nbytes(value[start:end]) > budget:
                end = start + (end - start) * 3 // 4
            part = value[start:end]
            kind = "string"
        elif isinstance(value, dict):
            show = _show_for(budget)
            keys = list(itertools.islice(value, start, end))
            views = [_key_view(k, start + j, show) for j, k in enumerate(keys)]
            pairs = _fit_part([[shown, value[k]] for (shown, _t), k in zip(views, keys)], budget)
            keys, views = keys[:len(pairs)], views[:len(pairs)]
            end = start + len(keys)
            part = {shown: value[k] for (shown, _tok), k in zip(views, keys)}
            kind = "object"
        else:
            part = _fit_part(value[start:end], budget)
            end = start + len(part)
            kind = "array"
        out.update(type=kind, total=total, offset=start, count=end - start)
        if end < total:
            out["next_offset"] = end
        if kind != "string" and len(part) == 1 and _nbytes(part) > budget:
            # one item alone is over: its outline, kept to the part's budget
            share = min(_OUTLINE_BUDGET, budget // 2)
            if kind == "object":
                (shown, tok), = views
                item, ipath = value[keys[0]], path + [tok]
            else:
                item, ipath = part[0], path + [start]
            view = _outline(item, ipath, share, 0)
            if _nbytes(view) > share:
                view = (_keys_view(item, ipath, share) if isinstance(item, dict)
                        else _mini_stub(item, ipath, _nbytes(item)))
            part = {shown: view} if kind == "object" else [view]
            out["truncated"] = True
        value = part
    out["value"] = value
    return 200, out


def _holder(handler, tool: str):
    """``hold(payload) -> handle``: hold a whole reply a detail level cut down, for get_page."""
    def hold(payload):
        try:
            return _pages(handler.server).put(getattr(handler, "_actor", "unknown"),
                                              tool, _dumps(payload).encode("utf-8"))
        except Exception:                              # noqa: BLE001 — no handle, still the reply
            return None
    return hold
