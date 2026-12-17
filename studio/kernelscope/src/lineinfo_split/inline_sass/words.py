"""Pin and strip the control words of Inline SASS rows (docs/INLINE_SASS.md §5, "Pin and strip").

:func:`pin` writes each row's shipped control word, read from the built program, onto the row as an explicit
span, and :func:`strip` removes every span, so the scheduler decides again. Each returns the whole new source,
so the page lands it as one edit that one undo reverts and the diff view compares with the text before.

A row whose shipped word cannot be written as a span the build would take back unchanged is left as it is and
listed with the reason, never pinned to some other word. The NOP pads the scheduler put between two rows are
written as pinned ``NOP`` rows marked :data:`PAD_NOTE`, because a pinned block leaves the scheduler no free row
to pad, and strip removes them with the spans. A pinned build is meant to ship the bytes the build before
shipped. The twelve fully pinned kernels of the reported case's count do (tests/test_inline_sass_words.py), but not every block
yet: written spans can change a block's register allocation (bind._pending_rows), and one fully pinned block there
still gains a wait before it.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rsi_core import ctrl

from .rewrite import Scanner
from .syntax import (_LABEL_RE, _is_span_candidate, long_reuse, span_has_barriers, span_scoreboards_only,
                     strip_comments)

#: the comment on a NOP pad that pin wrote; strip removes such a row with the spans
PAD_NOTE = "// scheduler pad"
#: why pin left a row alone when the build shipped no row on its line
NO_ROW = "the build shipped no row for it"


@dataclass
class Row:
    """One instruction row of a block body, cut where pin and strip edit it."""
    indent: str
    code: str                       # the row from its first character to its last, comment excluded
    after: str                      # what follows the code: spaces and the comment
    span: Optional[Tuple[int, int]]  # the control span's [start, end) in code
    base: str                       # the opcode's root (FADD of FADD.FTZ)

    def text(self) -> str:
        return self.indent + self.code + self.after


def parse_row(line: str) -> Tuple[Optional[Row], Optional[str]]:
    """``(row, None)`` for an instruction row, ``(None, why)`` for a row pin cannot edit, ``(None, None)`` for a
    line that holds no instruction (blank, comment, label, directive, preprocessor line or raw ``.word``)."""
    cut = line.find("//")
    code_all, comment = (line, "") if cut < 0 else (line[:cut], line[cut:])
    stripped = code_all.strip()
    if not stripped or stripped.startswith(("#", ".")) or _LABEL_RE.match(stripped):
        return None, None
    if "/*" in code_all or "*/" in code_all:
        return None, "a /* */ comment shares the row"
    indent = code_all[:len(code_all) - len(code_all.lstrip())]
    code = stripped
    after = code_all[len(indent) + len(code):] + comment
    span = None
    if code.startswith("{"):
        end = code.find("}") + 1
        if end > 0 and _is_span_candidate(code[:end]):
            span = (0, end)
    if span is None:
        body = code[:-1].rstrip() if code.endswith(";") else code
        start = body.rfind("{")
        if body.endswith("}") and start >= 0 and _is_span_candidate(body[start:]):
            span = (start, len(body))
    rest = code if span is None else (code[:span[0]] + code[span[1]:]).strip()
    return Row(indent, code, after, span, _root(rest)), None


def lines_of(text: str) -> List[str]:
    """The text's lines with their endings, so joining them gives the text back. Lines end at "\\n" only, as the
    scanner and the compiler count them: str.splitlines also breaks at a form feed or a lone "\\r", which would
    put every line after one off by one."""
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def split_ending(line: str) -> Tuple[str, str]:
    body = line.rstrip("\r\n")
    return body, line[len(body):]


@dataclass
class Block:
    """A ``__sass__`` block: its brace lines and its body's instruction rows by line."""
    open_line: int
    close_line: int
    rows: Dict[int, Row] = field(default_factory=dict)
    edge_rows: List[int] = field(default_factory=list)      # a row on the `{` or `}` line
    unreadable: Dict[int, str] = field(default_factory=dict)  # line -> why pin cannot edit it
    raw: bool = False               # a raw .word row anywhere between the braces, a brace line included


def blocks(text: str, file_label: str = "<src>") -> List[Block]:
    """Every ``__sass__`` block of ``text``, in source order."""
    sc = Scanner(text, file_label)
    lines = lines_of(text)
    out = []
    for rb in sc.blocks():
        if rb.kind != "sass":
            continue
        b = Block(sc.line_of(rb.brace_open), sc.line_of(rb.brace_close))
        # a row written on the `{` or `}` line itself: pin and strip leave it alone
        head_end = text.find("\n", rb.brace_open)
        head = text[rb.brace_open + 1:head_end if head_end >= 0 else len(text)]
        tail = text[text.rfind("\n", 0, rb.brace_close) + 1:rb.brace_close]
        # the parser reads a block's rows from the text after `{`, comments removed, so a .word on the brace line
        # counts too and one in a comment does not
        body = strip_comments(list(enumerate(text[rb.brace_open + 1:rb.brace_close].split("\n"))))
        b.raw = any(ln.lstrip().startswith(".word") for _, ln in body)
        if b.open_line == b.close_line:
            if text[rb.brace_open + 1:rb.brace_close].strip():
                b.edge_rows.append(b.open_line)
        else:
            if head.split("//")[0].strip():
                b.edge_rows.append(b.open_line)
            if tail.strip():
                b.edge_rows.append(b.close_line)
        for ln in range(b.open_line + 1, b.close_line):
            row, why = parse_row(split_ending(lines[ln - 1])[0])
            if row is not None:
                b.rows[ln] = row
            elif why:
                b.unreadable[ln] = why
        out.append(b)
    return out


def _chosen(found: List[Block], line: Optional[int]) -> List[Block]:
    if line is None:
        return found
    return [b for b in found if b.open_line <= line <= b.close_line]


def _root(sass: str) -> str:
    """Base mnemonic root of a SASS instruction line."""
    toks = str(sass).split(";")[0].split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    return toks[0].split(".", 1)[0] if toks else ""


@dataclass
class _Instance:
    """One shipped copy of a block: each body line's word, the NOP pads after a line, lines with several rows."""
    words: Dict[int, int] = field(default_factory=dict)
    pads: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    several: set = field(default_factory=set)
    last: int = 0
    first_idx: Optional[int] = None
    last_idx: Optional[int] = None

    def include(self, row: dict) -> None:
        idx = row.get("idx")
        if isinstance(idx, int):
            if self.first_idx is None:
                self.first_idx = idx
            self.last_idx = idx


def _instances(block: Block, functions: Iterable[Sequence[dict]]) -> List[_Instance]:
    """Each shipped copy of ``block`` in the built program. ``functions``: each function's rows in address
    order, ``{"line", "sass", "word"}`` (``line`` the row's source line in this file, ``word`` its 128-bit
    instruction word or None). The rows of one copy follow the body's line order, so a row at or above the
    last line seen starts the next copy. A NOP the body did not write is the scheduler's pad: it belongs after
    the row before it. A pad carries a brace line or the line of the row before it; a NOP on any other body line
    the parser does not read (a raw ``.word`` row) is the author's, never a pad."""
    out: List[_Instance] = []
    braces = {block.open_line, block.close_line} - set(block.edge_rows)
    for rows in functions:
        cur: Optional[_Instance] = None
        pending: List[int] = []
        for r in rows:
            ln = r.get("line")
            if ln is None or not (block.open_line <= ln <= block.close_line):
                cur, pending = None, []
                continue
            own = block.rows.get(ln)
            is_nop = _root(r.get("sass", "")) == "NOP"
            if (own is None and ln in braces) or (own is not None and is_nop and own.base != "NOP"):
                if is_nop and cur is not None and r.get("word") is not None:
                    pending.append(int(r["word"]))
                    cur.include(r)
                continue
            if own is None:
                continue                     # a row the parser does not read: pin leaves its line alone
            if (cur is not None and ln == cur.last
                    and (len(block.rows) != 1 or _root(r.get("sass", "")) != own.base)):
                cur.several.add(ln)          # a second row of the same line (an LDGSTS guard, glue)
                cur.include(r)
                continue
            if cur is None or ln <= cur.last:
                cur = _Instance()
                out.append(cur)
                pending = []
            if pending and cur.last:
                cur.pads[cur.last] = tuple(pending)
            pending = []
            cur.words[ln] = -1 if r.get("word") is None else int(r["word"])
            cur.include(r)
            cur.last = ln
    return out


def instance_spans(text: str, functions: Iterable[Sequence[dict]], *, line: Optional[int] = None,
                   file_label: str = "<src>") -> List[dict]:
    """Shipped ``[lo, hi)`` idx spans of every ``__sass__`` block copy in ``text``."""
    fn_list = list(functions)
    chosen = _chosen(blocks(text, file_label), line)
    return [
        {"open_line": b.open_line, "close_line": b.close_line,
         "spans": [[i.first_idx, i.last_idx + 1]
                   for i in _instances(b, fn_list)
                   if i.first_idx is not None and i.last_idx is not None]}
        for b in chosen
    ]


def _unwritable(word: int, row: Row, *, mode: str = "full") -> Optional[str]:
    """Why the shipped ``word`` has no span of pin ``mode`` that builds back to it on ``row``, else None."""
    f = ctrl.unpack(word)
    if mode != "stalls_only" and 6 in (f["wbar"], f["rbar"]):
        return "it uses scoreboard 6, which a span cannot spell"
    if mode != "scoreboards_only":
        if f["stall"] == 0 and row.base != "NOP":
            return "it ships stall 0, which a span allows on NOP only"
        if f["yield"] and (f["stall"] == 0 or f["stall"] >= 12):
            return f"it ships stall {f['stall']} without yield, which no span spells"
    # each .reuse the row asks for (or .r, its short spelling) is one reuse bit; fewer shipped means the scheduler
    # cleared one as stale. A partial pin leaves the row to the scheduler, whose reuse bits they stay
    if mode == "full" and f["reuse"].bit_count() < long_reuse(row.code).count(".reuse"):
        return "the scheduler cleared its .reuse; remove the .reuse to pin it"
    return None


PIN_MODES = ("full", "stalls_only", "scoreboards_only")


def format_span_stalls_only(word: int) -> str:
    """Control span containing only stall and yield: ``{S<n>}`` or ``{S<n> Y}``."""
    f = ctrl.unpack(word)
    return "{S%d%s}" % (f["stall"], " Y" if not f["yield"] else "")


def format_span_scoreboards_only(word: int) -> str:
    """Control span pinning only the scoreboards, the stall and yield left to the scheduler:
    ``{S- W<n|-> R<n|-> B<list|->}``."""
    f = ctrl.unpack(word)
    waits = ",".join(str(k) for k in range(6) if (f["wait"] >> k) & 1)
    return "{S- W%s R%s B%s}" % ("-" if f["wbar"] == 7 else f["wbar"],
                                 "-" if f["rbar"] == 7 else f["rbar"], waits or "-")


def _format_span(word: int, mode: str) -> str:
    if mode == "stalls_only":
        return format_span_stalls_only(word)
    if mode == "scoreboards_only":
        return format_span_scoreboards_only(word)
    return ctrl.span(word)


def pin(text: str, functions: Iterable[Sequence[dict]], *, line: Optional[int] = None,
        file_label: str = "<src>", single_instance_only: bool = False,
        mode: str = "full") -> dict:
    """``text`` with every instruction row of the chosen blocks (the one holding ``line``, else all) pinned to
    the control word the built program ships for it. ``{source, pinned, unchanged, pads, skipped, blocks,
    block_instances}``: ``skipped`` lists each row (or whole block under ``single_instance_only``) left as it
    was, with why, and each row whose pads were left to the scheduler, marked ``"pad": True``."""
    if mode not in PIN_MODES:
        raise ValueError(f"pin mode {mode!r} must be one of {PIN_MODES}")
    functions = [list(rows) for rows in functions]
    lines = lines_of(text)
    edits: Dict[int, str] = {}           # line -> its new text (without the line ending)
    inserts: Dict[int, List[str]] = {}   # line -> rows to put after it
    skipped: List[dict] = []
    block_instances: List[dict] = []
    pinned = unchanged = pads = 0
    chosen = _chosen(blocks(text, file_label), line)
    for b in chosen:
        insts = _instances(b, functions)
        block_instances.append({"open_line": b.open_line, "close_line": b.close_line, "instances": len(insts)})
        if single_instance_only and len(insts) != 1:
            why = f"block has {len(insts)} shipped instances (single_instance_only requires 1)"
            skipped.append({"line": b.open_line, "open_line": b.open_line, "close_line": b.close_line,
                            "instances": len(insts), "why": why})
            continue
        skipped += [{"line": ln, "why": "the row shares the block's brace line"} for ln in b.edge_rows]
        skipped += [{"line": ln, "why": why} for ln, why in b.unreadable.items()]
        if not insts:
            skipped += [{"line": ln, "why": NO_ROW} for ln in b.rows]
            continue
        stalls, boards = mode == "stalls_only", mode == "scoreboards_only"
        if mode != "full" and b.raw:
            skipped.append({"line": b.open_line, "why": "a raw word block requires full control spans"})
            continue
        spans: Dict[int, str] = {}
        for ln, row in b.rows.items():
            got = [i.words[ln] for i in insts if ln in i.words]
            if any(ln in i.several for i in insts):
                skipped.append({"line": ln, "why": "it ships as several rows"})
            elif not got:
                skipped.append({"line": ln, "why": NO_ROW})
            # a copy with no row for the line leaves the span to the copies that ship it, as before dd9e3682a6
            # (the tutorials' partial pins in tests/test_inline_sass_words.py build that pinned text back)
            elif -1 in got:
                skipped.append({"line": ln, "why": "its shipped row has no instruction word"})
            elif len(choices := {_format_span(w, mode) for w in got}) > 1:
                skipped.append({"line": ln, "why": "its copies ship different words: " + " and ".join(sorted(choices))})
            else:
                for word in got:
                    why = _unwritable(word, row, mode=mode)
                    if why:
                        skipped.append({"line": ln, "why": why})
                        break
                else:
                    spans[ln] = choices.pop()
        width = max([len(s) for s in spans.values()] or [0])
        left = set()        # rows left as written: no pads are written after them either
        for ln, span in spans.items():
            row = b.rows[ln]
            if row.span is not None:
                old = row.code[row.span[0]:row.span[1]]
                if old == span:
                    unchanged += 1
                    continue
                if stalls and span_has_barriers(old):
                    # the author pinned this row's scoreboards (a whole span or an S- one), and they shipped as written
                    skipped.append({"line": ln, "why": "it has a span with scoreboards, which pin stalls only leaves as written"})
                    left.add(ln)
                    continue
                if boards and not span_scoreboards_only(old):
                    # the mirror: the author pinned this row's stall, which pin scoreboards only would free
                    skipped.append({"line": ln, "why": "it has a span with a stall, which pin scoreboards only leaves as written"})
                    left.add(ln)
                    continue
                code = row.code[:row.span[0]] + span + row.code[row.span[1]:]
            else:
                code = span.ljust(width) + " " + row.code
            edits[ln] = row.indent + code + row.after
            pinned += 1
        for ln in left:
            del spans[ln]
        for ln in sorted(b.rows):
            got = {tuple(_format_span(w, mode) for w in i.pads.get(ln, ())) for i in insts if ln in i.words}
            if got == {()} or not got:
                continue
            # a note about the pads after a row, not a row left alone: "pad" tells the two apart
            if len(got) > 1:
                skipped.append({"line": ln, "pad": True,
                                "why": "its copies have different NOP pads after it, so none is written"})
                continue
            if ln not in spans:
                skipped.append({"line": ln, "pad": True,
                                "why": "the NOP pads after it stay the scheduler's, since the row is not pinned"})
                continue
            if boards:
                # a pad is there for its stall, which pin scoreboards only leaves to the scheduler
                skipped.append({"line": ln, "pad": True,
                                "why": "the NOP pads after it stay the scheduler's, since pin scoreboards only pins no stall"})
                continue
            indent = b.rows[ln].indent
            inserts[ln] = [indent + span.ljust(width) + " NOP  " + PAD_NOTE for span in got.pop()]
            pads += len(inserts[ln])
    out = []
    for k, ln_text in enumerate(lines, start=1):
        body, end = split_ending(ln_text)
        out.append(edits.get(k, body) + end)
        for extra in inserts.get(k, ()):
            out.append(extra + (end or "\n"))
    skipped.sort(key=lambda s: s["line"])
    return {"source": "".join(out), "pinned": pinned, "unchanged": unchanged, "pads": pads,
            "skipped": skipped, "blocks": [[b.open_line, b.close_line] for b in chosen],
            "block_instances": block_instances}


def strip(text: str, *, line: Optional[int] = None, file_label: str = "<src>") -> dict:
    """``text`` with every control span of the chosen blocks' rows removed (the block holding ``line``, else
    all), and the NOP pads :func:`pin` wrote. ``{source, stripped, pads, blocks}``."""
    lines = lines_of(text)
    edits: Dict[int, Optional[str]] = {}    # line -> new text, None to drop the line
    stripped = pads = 0
    chosen = _chosen(blocks(text, file_label), line)
    for b in chosen:
        for ln, row in b.rows.items():
            if row.base == "NOP" and row.after.strip() == PAD_NOTE:
                edits[ln] = None
                pads += 1
                continue
            if row.span is None:
                continue
            a, z = row.span
            if a == 0:
                code = row.code[z:].lstrip()
            else:
                code = row.code[:a].rstrip() + row.code[z:]
            edits[ln] = row.indent + code + row.after
            stripped += 1
    out = []
    for k, ln_text in enumerate(lines, start=1):
        if k not in edits:
            out.append(ln_text)
        elif edits[k] is not None:
            out.append(edits[k] + split_ending(ln_text)[1])
    return {"source": "".join(out), "stripped": stripped, "pads": pads,
            "blocks": [[b.open_line, b.close_line] for b in chosen]}


def unified_diff(before: str, after: str, label: str) -> str:
    """The change as a unified diff with one line of context, as the reply shows it."""
    return "".join(difflib.unified_diff(lines_of(before), lines_of(after),
                                        fromfile=f"a/{label}", tofile=f"b/{label}", n=1))
