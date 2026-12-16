"""``__ref__ { A } else { B }``: one source, two kernels (docs/INLINE_SASS.md §25).

A kernel's build compiles its "new" side, where each block is B. The serve builds the "ref" side, where each
block is A, as the twin ``<name>__ref``, this source's reference, when a compare asks for it
(serve/ref_blocks_build.py), so every comparison against a reference works on the pair unchanged.

A block becomes the text of one branch, as ``#if``/``#else`` would make it: the token, both pairs of braces,
the ``else`` and the other branch turn to spaces with their newlines kept. So names declared in a branch stay
visible after the block, a block works at file scope, and both sides keep every byte offset and line of the
file as written, which is what the line tables, the split and the source pane map back to.

The scanner (rewrite.Scanner) parses a block as a source block (rewrite.SOURCE_BLOCKS) and walks into both
branches, so a ``__sass__`` block, ``__trace__`` or ``__mark__`` in either is checked there. ``side_text``
lowers the blocks first, and every reader that scans a source for what its build compiles scans the side
text, so a ``__sass__`` block in the branch a side drops is never seen by that side.
"""
from __future__ import annotations

import bisect
from typing import Any, Dict, List, Optional

from .errors import InlineSassError

__all__ = ["TOKEN", "SIDES", "SHAPE", "carries", "lower", "side_text", "side_str", "as_built", "blocks"]

TOKEN = "__ref__"
#: "ref" keeps each block's first branch, "new" (what the kernel's own build compiles) its else branch
SIDES = ("ref", "new")
#: The code token before a block that makes the block the body of a statement or a function: only the
#: branch's first statement would stay in that body, so the block refuses.
_BODY_OF = frozenset((")", "else", "do"))
_SHAPE = "__ref__ { reference code } else { new code }"
#: the shape the scanner's refusals name (rewrite.SOURCE_BLOCKS)
SHAPE = _SHAPE + ", with an empty else { } for code only the reference runs"


def carries(src: bytes) -> bool:
    """The cheap first test: the token's bytes anywhere, in code or not."""
    return TOKEN.encode() in src


def _blank(span: str) -> str:
    return "".join(ch if ch in "\r\n" else " " for ch in span)


def _gap(span: str) -> str:
    """``span``'s newlines alone, or one space when it has none, so the tokens on either side stay apart."""
    return "".join(ch for ch in span if ch in "\r\n") or " "


def _refs(sc) -> List[Any]:
    return [sb for sb in sc.source_blocks if sb.kind == "ref"]


def _prev_code(sc, raw_blocks, raw_traces, pos: int) -> str:
    """The code token right before ``pos``: a walked token, or the end of a block or ``__trace__`` call the
    scanner stepped over without recording its tokens."""
    k = bisect.bisect_left(sc._tok_at, pos)
    best_at, best = (sc._tok_at[k - 1], sc._tok[k - 1]) if k else (-1, "")
    for end, tok in [(rb.region_end, "}") for rb in raw_blocks] + [(st.region_end, ")") for st in raw_traces]:
        if best_at < end < pos:
            best_at, best = end, tok
    return best


def _check(sc, text: str, refs: List[Any], raw_blocks, raw_traces) -> None:
    """Refuse a nested block, a block inside a ``__sass__``/``__trace_diff__`` block, and a block that would
    be the body of the statement before it."""
    from .rewrite import code_token_offsets
    for outer in refs:
        for inner in refs:
            if outer.start < inner.start <= outer.else_brace_close:
                raise sc.refuse(
                    f"a {TOKEN} block inside another {TOKEN} block is not allowed: each block chooses "
                    "between two versions of its own code, so write the inner choice out in full in "
                    "both branches of the outer block", inner.start)
    starts = {sb.start for sb in refs}
    for at in code_token_offsets(text.encode("latin-1"), file_label=sc.file_label, token=TOKEN):
        if at in starts:
            continue
        home = next((rb for rb in raw_blocks if rb.start < at <= rb.region_end), None)
        if home is None:
            raise sc.refuse(f"{TOKEN} must start a block of its own, {_SHAPE}, not stand inside an "
                            "argument list", at)
        raise sc.refuse(
            f"{TOKEN} is not allowed inside a {home.token} block: put the {home.token} block inside the "
            f"{TOKEN} branches instead, one version in each", at)
    for sb in refs:
        prev = _prev_code(sc, raw_blocks, raw_traces, sb.start)
        if prev in _BODY_OF:
            raise sc.refuse(
                f"a {TOKEN} block becomes the text of one branch, so right after "
                f"'{prev}' only that text's first statement would be the body of the "
                + ("'if', 'for', 'while' or function" if prev == ")" else f"'{prev}'")
                + " before it: put braces around the block, as in "
                f"if (c) {{ {_SHAPE} }}", sb.start)


def lower(sc, text: str, raw_blocks, raw_traces, side: str, *, compact: bool = False) -> Optional[str]:
    """``text`` (scanned by ``sc``, with its blocks and traces) with every ``__ref__`` block lowered to
    ``side``'s branch, or None when it has none. The result has the same length and lines as ``text``.

    ``compact`` keeps the lines but not the columns: what goes is cut to its newlines, so the text of one
    side does not change when only the other branch's code does (the twin's build then replays)."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, not {side!r}")
    refs = _refs(sc)
    if not refs:
        if TOKEN in text:
            _check(sc, text, refs, raw_blocks, raw_traces)    # a token the scanner stepped over refuses
        return None
    _check(sc, text, refs, raw_blocks, raw_traces)
    out: List[str] = []
    pos = 0
    for sb in sorted(refs, key=lambda b: b.start):
        if side == "ref":
            keep_from, keep_to = sb.brace_open + 1, sb.brace_close
        else:
            keep_from, keep_to = sb.else_brace_open + 1, sb.else_brace_close
        gone = _gap if compact else _blank
        out += [text[pos:sb.start], gone(text[sb.start:keep_from]), text[keep_from:keep_to],
                gone(text[keep_to:sb.else_brace_close + 1])]
        pos = sb.else_brace_close + 1
    out.append(text[pos:])
    lowered = "".join(out)
    if (not compact and len(lowered) != len(text)) or lowered.count("\n") != text.count("\n"):   # unreachable
        raise InlineSassError("internal", f"{sc.file_label}: lowering the {TOKEN} blocks moved text — a "
                                          "rewriter bug; refusing to emit a shifted file")
    return lowered


def side_text(src: bytes, side: str, *, file_label: str = "<src>", compact: bool = False) -> bytes:
    """``src`` with every ``__ref__`` block lowered to ``side``'s branch (``compact``: see :func:`lower`);
    ``src`` itself when it has none. A malformed block raises ``InlineSassError`` (code ``syntax``)."""
    src = bytes(src)
    if not carries(src):
        return src
    from .rewrite import Scanner
    text = src.decode("latin-1")
    sc = Scanner(text, file_label)
    raw_blocks, raw_traces = sc.scan()
    lowered = lower(sc, text, raw_blocks, raw_traces, side, compact=compact)
    return src if lowered is None else lowered.encode("latin-1")


def side_str(text: str, side: str, *, file_label: str = "<src>", compact: bool = False) -> str:
    """:func:`side_text` for the text a request posts (UTF-8)."""
    if TOKEN not in text:
        return text
    return side_text(text.encode("utf-8"), side, file_label=file_label, compact=compact).decode("utf-8")


def as_built(src, *, file_label: str = "<src>"):
    """``src`` (bytes or text) as the kernel's own build compiles it, for a reader that compiles or parses a
    source without the build's pre-pass: each block its else branch, every line kept. A malformed block
    stays as written, for the compiler or the pre-pass to refuse by name."""
    try:
        if isinstance(src, str):
            return side_str(src, "new", file_label=file_label)
        return side_text(src, "new", file_label=file_label)
    except InlineSassError:
        return src


def blocks(src: bytes, *, file_label: str = "<src>") -> List[Dict[str, int]]:
    """Each block's lines, in source order: ``{line, ref: [first, last], new: [first, last]}`` (each branch
    from its ``{`` to its ``}``). [] when the source has none."""
    src = bytes(src)
    if not carries(src):
        return []
    from .rewrite import Scanner
    text = src.decode("latin-1")
    sc = Scanner(text, file_label)
    raw_blocks, raw_traces = sc.scan()
    refs = _refs(sc)
    _check(sc, text, refs, raw_blocks, raw_traces)
    return [{"line": sc.line_of(sb.start),
             "ref": [sc.line_of(sb.brace_open), sc.line_of(sb.brace_close)],
             "new": [sc.line_of(sb.else_brace_open), sc.line_of(sb.else_brace_close)]}
            for sb in sorted(refs, key=lambda b: b.start)]
