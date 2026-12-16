"""Write the order/register optimizer's plan for one ``__sass__`` block back into its source (op
``inline_sass_optimize``, docs/INLINE_SASS.md §5, "Optimize a block").

The optimizer plans on the kernel's whole shipped SASS and changes only the block's rows. Its plan comes back
as the block's rows in their new order, each with the instruction text it shipped as and the text it ships as
now (renamed registers). :func:`apply_plan` puts the block's instruction lines in that order, each line moving
whole with its comment, and spells each rename in the source: a raw register takes the new register, and a
scratch name (``V0``, ``D_acc``) gets a fresh name for the renamed value, which bind places in a
register of its own. A rename the source cannot spell (a binder's register, a part of a quad) is a ValueError,
and the caller plans again without renames. A last-use mark (``!y``) that the new order would leave before
another read of the same binder moves to the new last read. A block with a written span keeps its order
(:func:`written_spans`).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from rsi_core.sass_text import split_operands

from .. import vsass
from . import conditionals
from .rewrite import Scanner, _body_rows
from .words import Block, lines_of, split_ending

#: a physical register in shipped SASS
_PHYS = re.compile(r"(?<![\w.])(U?R\d+|RZ)(?![\w])")
#: a register as the source spells it: a binder reference, a raw register, or a scratch name of any virtual class
#: in vsass's one table, with its part
_NAME_TAIL = r"(?:\d+|[a-z_](?:[A-Za-z0-9_]|-(?![0-9]))*)"
_SRC_REG = re.compile(r"[$!][A-Za-z_]\w*(?:\.\w+)?|(?<![\w.])U?R\d+(?![\w])|(?<![\w.$!])(?:%s|%s)"
                      % (vsass.VREG_ALT, vsass.VPRED_ALT) + _NAME_TAIL + r"(?:\.[\w]+)?(?![\w-])")
#: a scratch name a rename can give a fresh name: a whole single register or pair, no part
_RENAMABLE = re.compile(r"(V|D)" + _NAME_TAIL)
#: a binder reference: its sigil (``$``, a last-use ``!`` or ``!$``), its name, and an element and part it names
_BINDER_REF = re.compile(r"(?<!@)(\$|!\$?)([A-Za-z_]\w*)((?:\[[^\]]+\])?(?:\.\w+)?)")


def written_spans(text: str, block: Block) -> List[int]:
    """The lines of ``block`` whose rows carry a written control span, read as the build reads the block: the source's
    bytes as latin-1 (rewrite.py), its body rows as the build takes them (rewrite._body_rows: the text between the
    braces, each row back in UTF-8), and every row of every branch of a preprocessor conditional parsed as written,
    comments and raw-word pastes included (conditionals.written_rows, syntax.parse_body). A pinned word ships as
    written under ``sched(exact)``, so a block holding one is not reordered: a row's new neighbours may need another
    stall. A body the parser refuses is a ValueError."""
    sc = Scanner(text.encode("utf-8").decode("latin-1"), "<src>")
    rb = next((rb for rb in sc.blocks() if rb.kind == "sass" and sc.line_of(rb.brace_open) == block.open_line
               and sc.line_of(rb.brace_close) == block.close_line), None)
    if rb is None:
        raise ValueError(f"no __sass__ block opens on line {block.open_line}")
    try:
        rows, _directives, segments = _body_rows(sc, rb)
        parsed = conditionals.written_rows(rows, segments)
    except Exception as e:      # noqa: BLE001 — a body the parser refuses cannot be read for its words
        raise ValueError(f"the block's rows could not be read for their control words: {e}") from e
    return sorted({r.line for r in parsed if r.span})


def _instr_operands(sass: str) -> Tuple[str, List[str]]:
    """``(head, operands)`` of a SASS row's text: its guard and opcode, and its top-level operands."""
    text = sass.split(";")[0].strip()
    toks = text.split(None, 1)
    head = ""
    if toks and toks[0].startswith("@"):
        head, text = toks[0] + " ", (toks[1] if len(toks) > 1 else "")
        toks = text.split(None, 1)
    if not toks:
        return head, []
    return head + toks[0], (split_operands(toks[1]) if len(toks) > 1 else [])


def _operand_spans(code: str) -> List[Tuple[int, int]]:
    """The [start, end) of each top-level operand in a source row's code, whose span the caller blanked."""
    end = len(code.rstrip())
    if code[:end].endswith(";"):
        end -= 1
    i = len(code) - len(code.lstrip())
    guard = re.compile(r"@\S+\s+").match(code, i)
    if guard:
        i = guard.end()
    opcode = re.compile(r"\S+").match(code, i)
    if opcode is None:
        return []
    i = begin = opcode.end()
    depth, spans = 0, []
    while i <= end:
        ch = code[i] if i < end else ","
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            a, z = begin, i
            while a < z and code[a].isspace():
                a += 1
            while z > a and code[z - 1].isspace():
                z -= 1
            if z > a:
                spans.append((a, z))
            begin = i + 1
        i += 1
    return spans


def _renames(block: Block, slots: Sequence[dict], text_lines: List[str]) -> Dict[int, List[Tuple[int, int, str]]]:
    """For each source line, the edits ``(start, end, new)`` in its code that spell the optimizer's renames."""
    groups: Dict[Tuple[str, str], List[Tuple[int, int, int, str]]] = {}
    for s in slots:
        ln, old, new = s["line"], s["old"], s["new"]
        if old == new:
            continue
        row = block.rows[ln]
        code = row.code if row.span is None else (row.code[:row.span[0]] + " " * (row.span[1] - row.span[0])
                                                  + row.code[row.span[1]:])
        _h, old_ops = _instr_operands(old)
        _h2, new_ops = _instr_operands(new)
        spans = _operand_spans(code)
        if len(old_ops) != len(new_ops) or len(spans) != len(old_ops):
            raise ValueError(f"line {ln}: its operands do not line up with the SASS it ships as")
        for k, (o_op, n_op) in enumerate(zip(old_ops, new_ops)):
            if o_op == n_op:
                continue
            o_regs, n_regs = _PHYS.findall(o_op), _PHYS.findall(n_op)
            pairs = [(a, b) for a, b in zip(o_regs, n_regs) if a != b]
            a, z = spans[k]
            src = list(_SRC_REG.finditer(code[a:z]))
            if len(o_regs) != len(n_regs) or len(pairs) != 1 or len(src) != 1 or len(o_regs) != 1:
                raise ValueError(f"line {ln}: the rename of {o_op} to {n_op} has no source spelling")
            tok = src[0]
            groups.setdefault(pairs[0], []).append((ln, a + tok.start(), a + tok.end(), tok.group()))
    taken = "".join(text_lines)
    out: Dict[int, List[Tuple[int, int, str]]] = {}
    fresh = 0
    for (old_reg, new_reg), uses in groups.items():
        names = {u[3] for u in uses}
        if len(names) != 1:
            raise ValueError(f"the renamed value in {old_reg} is spelled {', '.join(sorted(names))} in the source")
        name = names.pop()
        if re.fullmatch(r"U?R\d+", name):
            new_name = new_reg                       # a raw register stays raw: it takes the new one
        elif _RENAMABLE.fullmatch(name):
            while True:
                fresh += 1
                new_name = f"{name[0]}_r{fresh}"
                if not re.search(r"(?<![\w.$!])" + re.escape(new_name) + r"(?![\w-])", taken):
                    break
        else:
            raise ValueError(f"the rename of {name} has no source spelling (a binder's or a part's register)")
        for ln, a, z, _tok in uses:
            out.setdefault(ln, []).append((a, z, new_name))
    return out


def _move_last_uses(order: List[int], codes: Dict[int, str]) -> Dict[int, str]:
    """``codes`` (line -> code) with each binder's last-use mark on its last read in ``order``. A mark is spelled
    ``!y``, ``!$y``, ``!y.0`` or ``!v[3]``; a guard's ``@!P0`` is no mark."""
    binders = {m.group(2) for c in codes.values() for m in _BINDER_REF.finditer(c) if "$" in m.group(1)}
    codes = dict(codes)
    any_ref = r"(?<!@)(?:\$|!\$?)"
    for ln in list(order):
        # from the row's end, so the rewrite of one mark leaves the places of the marks before it as they were
        for m in reversed(list(_BINDER_REF.finditer(codes[ln]))):
            if not m.group(1).startswith("!") or m.group(2) not in binders:
                continue
            ref = m.group(2) + m.group(3)
            readers = [r for r in order if r != ln and re.search(any_ref + re.escape(ref) + r"(?![\w.\[])", codes[r])]
            # a read the mark cannot move onto: the whole binder after a part's mark, or a part after the whole's
            other = (any_ref + re.escape(m.group(2)) + r"(?![\w.\[])" if m.group(3)
                     else any_ref + re.escape(m.group(2)) + r"[.\[]")
            others = [r for r in order if r != ln and re.search(other, codes[r])]
            last = max(readers + others + [ln], key=order.index)
            if last == ln:
                continue
            if last not in readers:
                raise ValueError(f"the new order reads ${m.group(2)} after its last-use mark !{ref}")
            codes[ln] = codes[ln][:m.start()] + "$" + codes[ln][m.start() + len(m.group(1)):]
            codes[last] = re.sub(r"(?<!@)\$" + re.escape(ref) + r"(?![\w.\[])", "!" + ref, codes[last], count=1)
    return codes


def apply_plan(text: str, block: Block, slots: Sequence[dict]) -> dict:
    """``text`` with ``block``'s instruction lines in the plan's order and its renames spelled.

    ``slots``: the region's rows in their new order, ``{"line", "old", "new"}`` (``line`` the source line of the
    row, None for a row the block did not write, such as a NOP pad or bind's own row). ``{source, moved,
    renamed}``; a plan the source cannot spell, or one that reorders a block with a written span, is a ValueError."""
    lines = lines_of(text)
    # a reuse flag is no rename: the engine clears stale ones, and the decode-back gate reads texts without them
    slots = [dict(s, old=s["old"].replace(".reuse", ""), new=s["new"].replace(".reuse", "")) for s in slots]
    for s in slots:
        if s["line"] not in block.rows and s["old"] != s["new"]:
            raise ValueError(f"the plan renames a row the block's source does not hold ({s['old']})")
    order = [s["line"] for s in slots if s["line"] in block.rows]
    if len(set(order)) != len(order):
        raise ValueError("a line of the block ships as several rows, so its rows cannot move as lines")
    pinned = written_spans(text, block)
    if pinned and order != sorted(order):
        raise ValueError(f"line {pinned[0]} carries a written control word, so the block's rows keep their order")
    # a row moves only among the rows between the same two fixed lines, so it never crosses a label, a directive,
    # a preprocessor line or a row the parser does not read, all of which stay where they are. A line holding a
    # comment's start or end stays too, even one the row parser reads (`x // y */ FMUL ...`), so no text changes
    # whether it is commented
    held = {ln for ln in range(block.open_line + 1, block.close_line)
            if "/*" in lines[ln - 1] or "*/" in lines[ln - 1]}
    fences = [ln for ln in range(block.open_line + 1, block.close_line)
              if ln in held or (ln not in block.rows and split_ending(lines[ln - 1])[0].split("//")[0].strip())]
    for place, ln in zip(sorted(order), order):
        if ln in held and place != ln:
            raise ValueError(f"line {ln} holds a comment's start or end, so it stays where it is")
        crossed = [f for f in fences if min(place, ln) < f < max(place, ln)]
        if crossed:
            raise ValueError(f"the plan moves line {ln} across line {crossed[0]}, which stays where it is")
    edits = _renames(block, [s for s in slots if s["line"] in block.rows], lines)
    codes: Dict[int, str] = {}
    for ln in order:
        row = block.rows[ln]
        code = row.code
        for a, z, new in sorted(edits.get(ln, ()), reverse=True):
            code = code[:a] + new + code[z:]
        codes[ln] = code
    codes = _move_last_uses(order, codes)
    places = sorted(order)      # the parsed rows' own lines, which the plan's order fills
    out = list(lines)
    moved = 0
    for place, ln in zip(places, order):
        row = block.rows[ln]
        moved += place != ln
        out[place - 1] = row.indent + codes[ln] + row.after + split_ending(lines[place - 1])[1]
    return {"source": "".join(out), "moved": moved, "renamed": sum(len(v) for v in edits.values())}
