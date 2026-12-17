"""The ISA atlas's reading of every ``__sass__`` row for the inline_sass dry run
(``atlas`` in its reply; docs/INLINE_SASS.md §18).

The editor's hover card asks ``/api/atlas_resolve`` row by row; an agent gets the
same verdicts here from sass-isa's ``isa_atlas.resolve_lines`` (reached through
``_extern``), listing only rows not read exactly. The atlas runs on its own
thread beside the engine, joined within ``ATLAS_BUDGET_S`` (a cold arch takes
seconds and ~0.7 GB). Without an atlas the field says ``{available: false,
why}``, never an empty list.
"""
from __future__ import annotations

import json
import re
import threading
import time
import types
from typing import Any, Dict, List, Optional, Tuple

from .. import _extern
from ..inline_sass.conditionals import within
from ..inline_sass.syntax import strip_comments
from ..vsass import REG_NAME

# non-exact rows listed; the rest are counted in ``more``
ATLAS_LINES_MAX = 32
# and at most this many JSON bytes, a small part of the 64 KiB /mcp reply cap
ATLAS_BYTES_MAX = 16 * 1024
# distinct row texts judged per dry run (sass-isa's RESOLVE_LINES_MAX caps it too)
ATLAS_ROWS_MAX = 256
ATLAS_BUDGET_S = 10.0
_TEXT_MAX = 200

_LABEL_RE = re.compile(r"^[A-Za-z_.$][\w.$]*:(?!:)\s*")
_LONE_SPAN_RE = re.compile(r"^\{[^{}]*\}\s*;?\s*$")


class AtlasUnavailable(RuntimeError):
    pass


def _load_atlas():
    """sass-isa's ``isa_atlas.resolve_lines`` and ``ResolveError`` from the resolved checkout,
    with the line cap ``RESOLVE_LINES_MAX`` read from ``isa_atlas_resolve``, which defines it."""
    try:
        tools = _extern.tools_dir()
    except _extern.Unresolved as e:
        raise AtlasUnavailable(f"no sass-isa checkout: {e}") from e
    mod = _extern.import_from_tools(tools, "isa_atlas", AtlasUnavailable)
    lines_max = getattr(_extern.import_from_tools(tools, "isa_atlas_resolve", AtlasUnavailable),
                        "RESOLVE_LINES_MAX", None)
    if not callable(getattr(mod, "resolve_lines", None)) or type(lines_max) is not int:
        raise AtlasUnavailable(f"the sass-isa checkout at {tools} has no isa_atlas.resolve_lines "
                               "or isa_atlas_resolve.RESOLVE_LINES_MAX (older than this CUDA Explorer)")
    return types.SimpleNamespace(resolve_lines=mod.resolve_lines, RESOLVE_LINES_MAX=lines_max,
                                 ResolveError=getattr(mod, "ResolveError", ()))


# webui/inlineatlas.js lineInstr: [a leading control span] [a guard] a head
_HEAD_AT_RE = re.compile(r"^(?:\{[^{}]*\}\s*)?(?:@!?\S+\s+)?[A-Za-z_][A-Za-z0-9_]*")


def schemas_dir(arch: str):
    """``(dir, None)`` for the schema tree the engine reads
    (``sasspatch._load_assembler``), or ``(None, why)``."""
    import os
    try:
        root = _extern.solver_root()
    except Exception as e:
        return None, f"no sass-isa checkout: {e}"
    return os.path.join(root, "schemas"), None


def instruction_text(text: str) -> Optional[str]:
    """A body row's instruction for the atlas, or None for blanks, ``.``
    directives, lone labels and lone spans; a leading ``label:`` is dropped."""
    t = str(text or "").strip()
    if not t or t.startswith("."):
        return None
    m = _LABEL_RE.match(t)
    if m:
        t = t[m.end():].strip()
    if not t or t.startswith(".") or _LONE_SPAN_RE.match(t):
        return None
    # the editor's lineInstr: a head after a leading span and guard, or nothing
    if not _HEAD_AT_RE.match(t):
        return None
    return t


# a block-label branch is judged with a numeric target, the binder's later fix; its guard may be a numbered or a
# named scratch predicate (@VP0, @!VP_more)
_BRANCH_RE = re.compile(
    r"^(?P<head>(?:\{[^{}]*\}\s*)?(?:@!?(?:U?P[0-6T]|U?VP(?:\d+|" + REG_NAME + r"))\s+)?BRA(?:\.[A-Z]+)*\b[^;]*?)"
    r"(?P<sep>(?:,|\s))\s*(?P<lab>[a-z_]\w*)(?P<tail>\s*;?\s*(?:\{[^{}]*\})?\s*)$")


def label_bound_later(ins: str) -> str:
    """``ins`` with a branch's block-label operand replaced by ``0x0``."""
    m = _BRANCH_RE.match(ins)
    if not m:
        return ins
    return f"{m.group('head')}{m.group('sep')} 0x0{m.group('tail')}".replace(
        "  ", " ")


def block_rows(manifests: Any) -> List[Tuple[Dict[str, Any], str]]:
    """``[(row, instruction)]`` for every block row in source order; row is
    ``{file?, block, line, text}`` (``file`` only with several manifests). A row under a
    preprocessor directive is left out: the compile may have dropped it, and a dropped
    row may be another architecture's."""
    out: List[Tuple[Dict[str, Any], str]] = []
    mans = [m for m in (manifests or []) if isinstance(m, dict)]
    for m in mans:
        for b in m.get("blocks") or []:
            if not isinstance(b, dict):
                continue
            governed = [(s["first"], s["last"]) for s in b.get("segments") or []]
            pairs = [(int(r.get("line") or 0), str(r.get("text") or ""))
                     for r in b.get("body") or [] if isinstance(r, dict)]
            for line, text in strip_comments(pairs):
                ins = None if within(governed, line) else instruction_text(text)
                if ins is None:
                    continue
                row = {"block": b.get("id"), "line": line, "text": ins[:_TEXT_MAX]}
                if len(mans) > 1:
                    row = {"file": m.get("file"), **row}
                out.append((row, ins))
    return out


def _clip(v: Any) -> Any:
    if isinstance(v, str):
        return v[:_TEXT_MAX]
    if isinstance(v, list):
        return [_clip(x) for x in v]
    return v


def judge(arch: str, manifests: Any, *, deadline: Optional[float] = None,
          loader=None) -> Dict[str, Any]:
    """``{available: true, arch, rows, exact, lines, more?, unjudged?}`` or
    ``{available: false, why}``."""
    rows = block_rows(manifests)
    if not rows:
        return {"available": None, "rows": 0,
                "why": "no __sass__ instruction rows to judge"}
    try:
        A = (loader or _load_atlas)()
    except AtlasUnavailable as e:
        return {"available": False, "why": str(e)[:400]}
    sdir, why = schemas_dir(arch)
    if sdir is None:
        return {"available": False, "why": why[:400]}
    cap = min(ATLAS_ROWS_MAX, int(A.RESOLVE_LINES_MAX))
    texts: List[str] = []
    seen: Dict[str, int] = {}
    for _row, ins in rows:
        if ins not in seen and len(texts) < cap:
            seen[ins] = len(texts)
            texts.append(label_bound_later(ins))
    try:
        got = A.resolve_lines(arch, texts, context="inline", deadline=deadline,
                              schemas_dir=sdir)
    except getattr(A, "ResolveError", ()) as e:
        return {"available": False, "why": f"{getattr(e, 'code', 'refused')}: {e}"[:400]}
    except MemoryError:
        raise
    except Exception as e:                     # a broken checkout: said, not raised
        return {"available": False,
                "why": f"the ISA atlas failed: {type(e).__name__}: {e}"[:400]}
    by_i = {v.get("i"): v for v in got.get("lines") or [] if isinstance(v, dict)}
    judged = exact = 0
    listed: List[Dict[str, Any]] = []
    more = used = 0
    unjudged = 0
    for row, ins in rows:
        v = by_i.get(seen.get(ins))
        if v is None:
            unjudged += 1
            continue
        judged += 1
        if v.get("verdict") == "exact":
            exact += 1
            continue
        entry = {**row, **{k: _clip(x) for k, x in v.items() if k != "i"}}
        size = len(json.dumps(entry)) + 2
        if len(listed) >= ATLAS_LINES_MAX or used + size > ATLAS_BYTES_MAX:
            more += 1
            continue
        used += size
        listed.append(entry)
    out: Dict[str, Any] = {"available": True, "arch": got.get("arch", arch),
                           # the schema that answered: the engine's own
                           "schema_sha256": got.get("schema_sha256"),
                           "rows": judged, "exact": exact, "lines": listed}
    if more:
        out["more"] = more
    if unjudged:
        # the atlas's own reason (its deadline), else rows past the distinct-row cap
        why = (got.get("unjudged") or {}).get("why") or \
            f"past the {cap} distinct rows one dry run judges"
        capped = any(ins not in seen for _r, ins in rows)
        if capped and (got.get("unjudged") or {}).get("why"):
            why = f"{why}; and rows past the {cap} distinct rows one dry run judges"
        out["unjudged"] = {"count": unjudged, "why": str(why)[:200]}
    return out


class AtlasJob:
    """``judge`` on its own thread, started before the engine and joined within ``budget_s``."""

    def __init__(self, arch: str, manifests: Any, *,
                 budget_s: float = ATLAS_BUDGET_S, loader=None):
        self.arch, self.budget_s = arch, budget_s
        self.t0 = time.monotonic()
        self.deadline = self.t0 + budget_s
        self.result: Optional[Dict[str, Any]] = None
        self._manifests, self._loader = manifests, loader
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="inline-sass-atlas")
        self._thread.start()

    def _run(self) -> None:
        try:
            # stop half a second early so one slow row still lands in budget
            self.result = judge(self.arch, self._manifests,
                                deadline=self.deadline - min(0.5, self.budget_s / 4),
                                loader=self._loader)
        except BaseException as e:             # said in the reply
            self.result = {"available": False,
                           "why": f"the ISA atlas failed: {type(e).__name__}: {e}"[:400]}

    def reply(self) -> Dict[str, Any]:
        self._thread.join(max(0.0, self.deadline - time.monotonic()))
        if self._thread.is_alive() or self.result is None:
            return {"available": False,
                    "why": f"the ISA atlas did not answer within {self.budget_s:g} s "
                           f"(a cold {self.arch} loads for a few seconds); it keeps "
                           "loading, so a later dry run reads it warm"}
        return self.result
