"""POST /api/sass_lint: the SASS editor's live per-row check (docs/SASS_EDIT.md).

The UI sends the rows changed since its last check; row chrome (address or line
prefix, ``[origin]`` token, control span, trailing ``;``) is stripped and the bare
instructions go to the sass-isa assembler in one batch. Each row gets the
assembler's canonical text or its refusal. Nothing is written, scheduled or
dispatched: a green lint is necessary, never sufficient, and apply stays the gate.

Fail-closed in words with HTTP 200 (a status line in the UI): no cubin, no schema
for the cubin's arch or no assembler. Per-row results
are then absent, so an uncomputed verdict never looks like a pass. No kernelbox
import: the resident assembler comes from the inline-SASS engine's cache.
"""
from __future__ import annotations

import os
import re
import time
from typing import Dict, List, Optional, Tuple

from .. import sasspatch
from . import edit_base
from .patches import (_find_cubin, _load_patches, _no_cubin_refusal,
                      _sha256_file)
from .validate import _OpConfig, _ms, _req_name, unknown_keys

# closed vocabulary: a typo'd key must not turn a check into something else
_TOP_VOCAB = frozenset({"name", "function", "lines", "base_sha256"})

# The editor sends only changed rows, so this is already a whole-function paste;
# at ~0.2 ms/row it bounds a request well under a second.
_MAX_LINES = 512
# a longer row is a paste accident
_MAX_TEXT = 4096
_MAX_ERROR = 600

# Row chrome, stripped before assembly. Each pattern is anchored at the start of
# what is left, so `col` points into the row as sent.

_ADDR_PREFIX = re.compile(r"/\*\s*[0-9a-fA-F]+\s*\*/")
# ``[0x40]`` / ``[NEW]``: the batch editor's origin token
_ORIGIN_PREFIX = re.compile(r"\[(?:NEW|new|0x[0-9a-fA-F]+|\d+)\]")
# a bare gutter line number, hex or integer
_NUM_PREFIX = re.compile(r"(?:0x[0-9a-fA-F]+|\d+)[:.]?(?=\s|$)")
_HEX_COMMENT = re.compile(r"/\*\s*0x[0-9a-fA-F]+\s*\*/\s*$")
# a trailing ``// ...`` note: ``/`` never occurs in SASS operands
_LINE_COMMENT = re.compile(r"//.*$")
# a leading ``{...}`` is always a control span: an operand list never opens a row
_LEAD_SPAN = re.compile(r"\{[^{}]*\}")
_COMMENT_ROW = re.compile(r"^(?:#|//)")
_LABEL_ROW = re.compile(r"^[A-Za-z_.$][\w.$]*\s*:$")
# Operands the row cannot resolve alone (`` `(.L_x_1) ``, `` `(vprintf) ``,
# ``32@lo((_Z3fooPf))``): the parser rejects them without address context, so
# the lint substitutes a placeholder target and says so.
_UNRESOLVED_OPERAND = re.compile(
    r"(?:`|(?:32|64)@(?:lo|hi))\s*\((?:[^()]|\([^()]*\))*\)")
# The dump's label spelling of a branch target (``BRA L_0150``, ``BSSY B0,
# L_0040``, ``RET.REL.NODEC R6 L_0010``), which the assembler cannot resolve
# either. Mirrors kerneltools.sass_workflow ``PCREL_RE`` and ``RET_REL_LABEL_RE``
# without importing kernelbox; drift there shows up as a refusal, never a wrong
# verdict.
_PCREL_ROW = re.compile(
    r"^(?P<head>\s*(?:(?:@\S+\s+)?(?:BRA(?:\.[A-Z0-9]+)*|CALL\.REL(?:\.[A-Z0-9]+)*)\s+"
    r"(?:(?:!?U?P\d+|!?UPT|!?PT|~?URZ|~?UR\d+),\s*)*"
    r"|(?:@\S+\s+)?BSSY(?:\.[A-Z0-9]+)*\s+(?:!?P\d+,\s*|!?PT,\s*)?B\d+,\s*"
    r"|(?:@\S+\s+)?WARPSYNC(?:\.[A-Z0-9]+)*\.COLLECTIVE(?:\.[A-Z0-9]+)*\s+"
    r"(?:(?:!?P\d+|!?PT|R\d+|RZ),\s*)*(?!!?(?:P\d+|PT|R\d+|RZ)\s*;?\s*$)))"
    r"(?P<target>-?0x[0-9a-fA-F]+|-?\d+|[A-Za-z_.$][A-Za-z0-9_.$]*)$")
# RET.REL's target is the last token after another operand; matched by a
# last-whitespace split, since a ``\s+.*\s`` regex backtracks quadratically.
_RET_REL_HEAD = re.compile(r"(?:@\S+\s+)?RET\.REL(?:\.[A-Z0-9]+)*\s")
_TARGET = re.compile(r"-?0x[0-9a-fA-F]+|-?\d+|[A-Za-z_.$][A-Za-z0-9_.$]*")
_WS = re.compile(r"\s")
# a legal immediate for every opcode taking such an operand, so the row still
# proves its opcode, modifier and operand shape
_PLACEHOLDER = "0x0"

_PLACEHOLDER_NOTE = (
    "branch/call/relocated target checked against a placeholder "
    "(%s): the row's opcode, modifiers and other operands assemble; the real "
    "target is resolved on apply" % _PLACEHOLDER)


def _strip_prefixes(text: str) -> int:
    """Offset past the leading chrome: address column, origin token and gutter
    number, in any order, each at most once (so an operand number is never eaten)."""
    i = 0
    n = len(text)
    seen = set()
    while i < n:
        while i < n and text[i] in " \t":
            i += 1
        for key, pat in (("addr", _ADDR_PREFIX), ("origin", _ORIGIN_PREFIX),
                         ("num", _NUM_PREFIX)):
            if key in seen:
                continue
            m = pat.match(text, i)
            if m is not None and m.end() > i:
                seen.add(key)
                i = m.end()
                break
        else:
            break
    while i < n and text[i] in " \t":
        i += 1
    return i


def _label_target_placeholder(code: str) -> Tuple[str, int]:
    """``(text, 1)`` with a branch row's label target replaced by the
    placeholder, else ``(text, 0)``; a numeric target is assembled as written."""
    s = code.strip()
    m = _PCREL_ROW.match(s)
    if m is not None:
        head, target = m.group("head"), m.group("target")
    else:
        m = _RET_REL_HEAD.match(s)
        if m is None:
            return code, 0
        i = len(s) - len(_WS.split(s)[-1])     # just past the last whitespace
        if i <= m.end() or not _TARGET.fullmatch(s[i:]):
            return code, 0
        head, target = s[:i], s[i:]
    try:
        int(target, 0)
    except ValueError:
        return head + _PLACEHOLDER, 1
    return code, 0


class _Row:
    """One editor row: ``code`` to assemble, ``col`` where it starts in the row
    as sent, the control ``span``/``span_col`` if any, and its ``kind``."""

    __slots__ = ("n", "raw", "code", "col", "span", "span_col", "kind",
                 "placeholder")

    def __init__(self, n: int, raw: str):
        self.n = n
        self.raw = raw
        self.span: Optional[str] = None
        self.span_col = 0
        self.placeholder = False
        i = _strip_prefixes(raw)
        m = _LEAD_SPAN.match(raw, i)
        if m is not None:
            self.span = m.group(0)
            self.span_col = i
            i = m.end()
            while i < len(raw) and raw[i] in " \t":
                i += 1
        self.col = i
        body = raw[i:].strip()
        # a leading comment marker makes a comment row; later, a trailing note
        comment = bool(_COMMENT_ROW.match(body))
        body = _HEX_COMMENT.sub("", body)
        body = _LINE_COMMENT.sub("", body)
        body = body.strip()
        while body.endswith(";"):
            body = body[:-1].rstrip()
        self.code = body
        if comment:
            self.kind = "comment"
        elif not body:
            self.kind = "blank"
        elif _LABEL_ROW.match(body):
            self.kind = "label"
        else:
            self.kind = "insn"

    def assemble_text(self) -> str:
        """``code`` with unresolved targets replaced by the placeholder."""
        out, k = _UNRESOLVED_OPERAND.subn(_PLACEHOLDER, self.code)
        if not k:
            out, k = _label_target_placeholder(out)
        self.placeholder = bool(k)
        return out


def _one_line(msg: str) -> str:
    """The assembler's words on one capped line, not reworded."""
    flat = " ".join(str(msg).split())
    if len(flat) > _MAX_ERROR:
        flat = flat[:_MAX_ERROR - 1].rstrip() + "…"
    return flat


def _span_error(span: str) -> Optional[str]:
    """The control span's refusal, or None, via ``inline_sass.syntax`` with
    ``block_rules=False``: the control word's grammar and field ranges (stall
    0-15, W/R 0-5 or ``-``, scoreboards 0-5, ``Y`` on stall 0 and 12-15). The
    dropped rule (a row must spell ``S``) belongs to hand-written ``__sass__``
    blocks, not the encoding."""
    from ..inline_sass import syntax
    from ..inline_sass.errors import InlineSassError
    try:
        syntax.span_control(span, block_rules=False)
        return None
    except InlineSassError as e:
        return _one_line(e)
    except Exception as e:                       # never 500 on a row
        return _one_line(f"{type(e).__name__}: {e}")


def _req_lines(body: dict) -> Tuple[Optional[List[_Row]], Optional[Tuple[int, dict]]]:
    raw = body.get("lines")
    if not isinstance(raw, list):
        return None, (400, {"ok": False, "stage": "request",
                            "error": "'lines' must be a list of {n, text} "
                                     "objects (one editor row each)"})
    if len(raw) > _MAX_LINES:
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'lines' holds {len(raw)} rows; the cap "
                                     f"is {_MAX_LINES} per request — send the "
                                     f"changed rows, or split the batch"})
    rows: List[_Row] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            return None, (400, {"ok": False, "stage": "request",
                                "error": f"lines[{idx}] must be an object "
                                         "{n, text}"})
        unknown = sorted(set(item) - {"n", "text"})
        if unknown:
            return None, (400, {"ok": False, "stage": "request",
                                "error": f"lines[{idx}] has unknown key(s) "
                                         f"{unknown} — known: n, text"})
        n = item.get("n", idx)
        if isinstance(n, bool) or not isinstance(n, int):
            return None, (400, {"ok": False, "stage": "request",
                                "error": f"lines[{idx}].n must be an integer "
                                         "(the editor's row number, echoed "
                                         "back on the verdict)"})
        text = item.get("text", "")
        if not isinstance(text, str):
            return None, (400, {"ok": False, "stage": "request",
                                "error": f"lines[{idx}].text must be a string "
                                         "(one editor row)"})
        if len(text) > _MAX_TEXT:
            return None, (400, {"ok": False, "stage": "request",
                                "error": f"lines[{idx}].text is "
                                         f"{len(text)} chars; the cap is "
                                         f"{_MAX_TEXT} for one row"})
        rows.append(_Row(n, text))
    return rows, None


def _arch_for_cubin(path: str) -> Tuple[Optional[str], Optional[str]]:
    """``(schema name, None)`` for the artifact's cubin, else ``(None, why)``.
    The SM comes from the cubin's ELF ``e_flags`` (bits 8-15), so a request's
    ``gpu_type`` cannot change it, and resolves to an installed schema by
    sasspatch's fail-closed rule; two suffixed variants refuse."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(0x34)
    except OSError as e:
        return None, f"cannot read the artifact's cubin ({e})"
    if len(hdr) < 0x34 or hdr[:4] != b"\x7fELF":
        return None, ("the artifact's cubin is not an ELF file, so its SM "
                      "arch cannot be read — recompile the artifact")
    sm = hdr[0x31]
    if not sm:
        return None, ("the artifact's cubin declares no SM arch in its ELF "
                      "header — recompile the artifact")
    try:
        root = sasspatch.solver_root()
    except FileNotFoundError as e:
        return None, f"no sass-isa checkout: {e}"
    schema = sasspatch.schema_for_target(f"sm_{sm}", root)
    if schema is None:
        installed = sasspatch.available_schema_names(root) or ["none"]
        return None, (f"no unambiguous sass-isa schema for the cubin's arch "
                      f"sm_{sm} under {root}/schemas (installed: "
                      f"{', '.join(installed)}) — install that arch's schema, "
                      f"or set SASS_ISA_ROOT to a checkout that ships it")
    return schema, None


def _assembler(arch: str):
    """The process-resident assembler (the engine's warm cache: one ~0.3 s load per worker)."""
    from ..inline_sass import resident
    return resident.assembler(arch)


def _op_sass_lint(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Per-row assembly verdicts for the SASS editor draft.  Writes nothing."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    err = unknown_keys(body, _TOP_VOCAB, "sass_lint", name=name)
    if err is not None:
        return err
    function = body.get("function")
    if function is not None and (not isinstance(function, str)
                                 or not function.strip()):
        return 400, {"ok": False, "stage": "request", "name": name,
                     "error": "'function' must be a non-empty string or "
                              "absent (context only — the check is per row "
                              "and does not depend on the function)"}
    want_sha = body.get("base_sha256")
    if want_sha is not None and not isinstance(want_sha, str):
        return 400, {"ok": False, "stage": "request", "name": name,
                     "error": "'base_sha256' must be the 64-hex stamp a "
                              "dump returned, or absent"}
    rows, lerr = _req_lines(body)
    if lerr is not None:
        return lerr

    def refuse(stage: str, why: str, code: Optional[str] = None,
               hint: Optional[str] = None) -> Tuple[int, dict]:
        # 200 with ``results`` absent: an unavailable checker is a status line,
        # and an uncomputed verdict must not read as a pass
        return 200, {"ok": False, "stage": stage, "op": "lint", "name": name,
                     **({"function": function} if function else {}),
                     **({"code": code} if code else {}),
                     **({"hint": hint} if hint else {}),
                     "error": why, "elapsed_ms": _ms(t0)}

    base = _find_cubin(cfg, name)
    if base is None:
        _http, payload = _no_cubin_refusal(name, cfg)
        return refuse("cubin", payload.get("error", "no cubin for this "
                                                   "artifact — recompile it"),
                      payload.get("code"), payload.get("hint"))
    arch, why = _arch_for_cubin(base)
    if arch is None:
        return refuse("arch", why or "the cubin's arch is unreadable")
    try:
        asm = _assembler(arch)
    except Exception as e:
        return refuse("assembler", _one_line(e))

    # The stamp is advisory: a lint writes nothing, so a rebuild in between is
    # reported (``stale``) rather than refused. It names the dump's edit base
    # (serve/edit_base.py): an inline build's apply, not the marker twin.
    base_sha = _sha256_file(edit_base.stamp_path(
        cfg, name, _load_patches(cfg.workdir, name), base))
    stale = bool(want_sha) and want_sha.lower() != base_sha

    results: List[Optional[dict]] = [None] * len(rows)
    pending: List[int] = []
    texts: List[str] = []
    for i, row in enumerate(rows):
        if row.span is not None:
            err = _span_error(row.span)
            if err is not None:
                results[i] = {"n": row.n, "ok": False, "error": err,
                              "col": row.span_col}
                continue
        if row.kind != "insn":
            results[i] = {"n": row.n, "ok": True, "kind": row.kind}
            continue
        pending.append(i)
        texts.append(row.assemble_text())
    if pending:
        try:
            out = asm.assemble_batch(list(texts))
        except Exception as e:
            # a whole-batch failure is an unavailable checker, not a row verdict
            return refuse("assemble", _one_line(e))
        for i, res in zip(pending, out):
            row = rows[i]
            if isinstance(res, dict):
                rec: Dict[str, object] = {"n": row.n, "ok": True}
                if row.placeholder:
                    # withheld: the canonical text would show the placeholder
                    rec["placeholder"] = True
                    rec["note"] = _PLACEHOLDER_NOTE
                else:
                    rec["canonical"] = str(res.get("sass", "")).rstrip(";").strip()
                results[i] = rec
            else:
                rec = {"n": row.n, "ok": False, "error": _one_line(res),
                       "col": row.col}
                reasons = [_one_line(r) for r in
                           (getattr(res, "reasons", None) or [])[:4]]
                if reasons:
                    rec["reasons"] = reasons
                results[i] = rec
    bad = sum(1 for r in results if r and not r["ok"])
    return 200, {"ok": True, "stage": "done", "op": "lint", "name": name,
                 **({"function": function} if function else {}),
                 "arch": arch, "n_lines": len(results), "n_bad": bad,
                 "base_sha256": base_sha,
                 **({"stale": True} if stale else {}),
                 "results": results, "elapsed_ms": _ms(t0)}


def sasslint_caps() -> dict:
    """Whether the live check is offered at all: a cheap probe (two stats),
    since /api/patches is polled. Schema and binary availability per arch are
    answered by the op itself."""
    try:
        if not sasspatch.solver_available():
            return {"sass_lint_available": False,
                    "sass_lint_unavailable_why":
                        f"no sass-isa checkout at {sasspatch.solver_root()} "
                        f"(set SASS_ISA_ROOT)"}
    except Exception as e:
        return {"sass_lint_available": False,
                "sass_lint_unavailable_why": _one_line(e)}
    return {"sass_lint_available": True}
