"""The author's words for a REFUSED_SCHED inline-SASS patch, from the structured refusal
(``detail["detail"]["sched"]``, built by sched_refusal.py): headline, cause, fix (with a one-click
``fix_edits`` only when one span change provably closes the gap), deduplicated deps and raw records.

Block rows are named by source line, compiler rows by their row in the pre-patch listing (from 1, as the
SASS pane counts): no pane shows the patched program while a patch is refused. Pure; never raises.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ..sasstext import base_opcode
from .errors import InlineSassError
from .sched_refusal import FLOOR_RULES, SPACING_RULES
from .syntax import DEFAULT_SCHED_MODE, FLOOR_SCHED_MODES, canonical_mode, span_control, span_has_barriers

SCHEMA = "kscope/sched-refusal@1"

# presets with a floor layer (exact has nothing to force past)
FLOOR_MODES = FLOOR_SCHED_MODES
MAX_STALL = 15

_SPAN_RE = re.compile(r"\{([^{}]*)\}")
_STALL_RE = re.compile(r"\b[Ss](\d+)\b")
_Y_RE = re.compile(r"\b[Yy]\b")
# a token, `V-tmp` included: a "-" that no digit follows stays inside a name (vsass.REG_NAME)
_TOKEN_RE = re.compile(r"\$?[A-Za-z_](?:\w|-(?![0-9]))*")
# the setting and its values as the web UI labels them (webui/settings.js, edit.inlineSassSbScope)
_SETTING_SCOPE = "Settings › Edit loop › “Reschedule scope”"


def _a(word: str) -> str:
    """``a scoreboard`` or ``an encoding``."""
    return ("an " if word[:1] in tuple("aeiou") else "a ") + word


def _cyc(n: Optional[int]) -> str:
    if n is None:
        return "too few cycles"
    return f"{n} cycle" + ("" if n == 1 else "s")


class _Src:
    """The stored manifests, readable by block: body text per line and each block's file label."""

    def __init__(self, manifests: Any):
        self.by_block: Dict[Tuple[int, int], str] = {}
        self.by_file: Dict[Tuple[Optional[str], int], str] = {}
        self.file_of: Dict[int, str] = {}
        mans = [m for m in (manifests or []) if isinstance(m, dict)]
        for m in mans:
            f = m.get("file")
            base = str(f).split("/")[-1] if f else None
            for b in m.get("blocks") or []:
                if not isinstance(b, dict):
                    continue
                bid = b.get("id")
                if bid is not None and f:
                    self.file_of[int(bid)] = str(f)
                for row in b.get("body") or []:
                    if not isinstance(row, dict) or row.get("line") is None:
                        continue
                    ln, text = int(row["line"]), str(row.get("text") or "")
                    if bid is not None:
                        self.by_block[(int(bid), ln)] = text
                    self.by_file[(base, ln)] = text
                    if len(mans) == 1:
                        self.by_file[(None, ln)] = text

    def text(self, ep: Dict[str, Any]) -> Optional[str]:
        line = ep.get("line")
        if line is None:
            return None
        if ep.get("block") is not None:
            t = self.by_block.get((int(ep["block"]), int(line)))
            if t is not None:
                return t
        f = ep.get("file")
        base = str(f).split("/")[-1] if f else None
        return self.by_file.get((base, int(line)), self.by_file.get((None, int(line))))

    def file(self, ep: Dict[str, Any]) -> Optional[str]:
        """The block's file as the build labelled it, else the endpoint's tag."""
        if ep.get("block") is not None and int(ep["block"]) in self.file_of:
            return self.file_of[int(ep["block"])]
        return ep.get("file")


def split_span(text: str) -> Tuple[Optional[str], str]:
    """``("S2 W- R- B-", "FMUL V1, $y, $y")`` for a body line; the span may
    sit at the line start or before the ``;``."""
    t = str(text or "").strip()
    m = _SPAN_RE.search(t)
    if not m:
        return None, t.rstrip(";").strip()
    rest = (t[:m.start()] + " " + t[m.end():]).strip().rstrip(";").strip()
    return m.group(1).strip(), re.sub(r"\s+", " ", rest)


def short_span(span: Optional[str]) -> str:
    """``S2`` -> ``{S2}``; ``S1 Y`` -> ``{S1 Y}``. A span that writes W, R or B is shown whole (``S2 W0 R- B-`` ->
    ``{S2 W0 R- B-}``), because the short form, typed as advised, would leave those to the scheduler."""
    if not span:
        return ""
    if span_has_barriers(span):
        return "{" + " ".join(span.strip().strip("{}").split()) + "}"
    s = _STALL_RE.search(span)
    bits = [f"S{s.group(1)}"] if s else []
    if _Y_RE.search(span):
        bits.append("Y")
    return "{" + " ".join(bits) + "}" if bits else "{" + span + "}"


def _head(instr: str) -> str:
    """Opcode and destination: ``FMUL V1, $y, $y`` -> ``FMUL V1``."""
    parts = instr.split(None, 1)
    if len(parts) < 2:
        return instr
    return parts[0] + " " + parts[1].split(",", 1)[0].strip()


def _opname(sass: str) -> str:
    t = re.sub(r"^@!?U?P\w+\s+", "", str(sass or "").strip())
    return (t.split(None, 1)[0] if t else "").split(".", 1)[0] or "the producer"


class _End:
    """One endpoint as the author wrote it."""

    def __init__(self, ep: Dict[str, Any], src: _Src):
        self.ep = ep or {}
        # a record that names no row stores -1 (sched_refusal.py), which is no row at all
        row = self.ep.get("row")
        self.row = int(row) if row is not None and int(row) >= 0 else None
        self.line = self.ep.get("line") if self.ep.get("in_block") else None
        self.file = src.file(self.ep)
        self.src = (src.text(self.ep) if self.line is not None and not self.ep.get("glue") else None)
        self.span, self.instr = split_span(self.src) if self.src else (None, "")
        self.sass = str(self.ep.get("sass") or "")

    def tokens(self) -> List[str]:
        return _TOKEN_RE.findall(self.instr or "")

    def full(self) -> str:
        """The instruction as written (no span), or the SASS row."""
        return self.instr or self.sass

    def short(self) -> str:
        """``{S2} FMUL V1`` for a spanned row, ``FMUL V1`` otherwise."""
        if not self.instr:
            return self.sass
        sp = short_span(self.span)
        return (sp + " " if sp else "") + _head(self.instr)

    def where(self) -> str:
        """Where the author finds this row: a source line, else its pre-patch listing row; a row no
        record places, nowhere."""
        if self.line is not None:
            return f"line {self.line}"
        if self.row is None and self.ep.get("base_row") is None:
            return "an unplaced row"
        side = self.ep.get("side")
        base = self.ep.get("base_row")
        at = (f"row {base + 1} of the pre-patch listing" if base is not None else "the compiler's code")
        rel = {"before": ", before your block", "after": ", after your block",
               "between": ", between your blocks"}.get(side or "", "")
        # the compiler row's own source line, from the base cubin's line table
        src = f", compiled from {self.ep['source']}" if self.ep.get("source") else ""
        return f"{at}{src}{rel}"


def _reg_label(dep: Dict[str, Any], p: Optional[_End] = None,
               c: Optional[_End] = None) -> str:
    """``V1``/``UV3`` for a V register, ``$x`` for a binder, else the physical register; among several
    candidates, the one written on the dependency's own row wins."""
    from .sched_refusal import is_vreg
    names = [n for n in dep.get("names") or [] if n]
    if not names:
        return str(dep.get("reg") or "its result")
    for end in (p, c):
        if end is None:
            continue
        toks = end.tokens()
        hit = [n for n in names if n in toks]
        if hit:
            names = hit
            break
    n = names[0]
    return n if n.startswith("$") or is_vreg(n) else "$" + n


#: what a sentence about two of ptxas's own rows leads with, so the author never reads it as a fault of the
#: block (SASS-FLOOR-GB, 2026-11-18: the maintainer's refusal of nvcc's `if (bad) atomicOr(...)` read as his block's)
_COMPILER_PAIR = "Both rows are the compiler's, not your block's: "


def _compilers(e: _End) -> bool:
    """Whether the endpoint is a row ptxas wrote: a row of the pre-patch listing that no block holds. A row
    with no pre-patch row is not known to be ptxas's: when the block rows could not be mapped, the author's
    rows are no block's either."""
    return not e.ep.get("in_block") and e.ep.get("base_row") is not None


def _sentence(dep: Dict[str, Any], p: _End, c: _End) -> str:
    rule = dep.get("rule")
    reg = _reg_label(dep, p, c)
    got, need = dep.get("pinned"), dep.get("need")
    lead_line = p.line if p.line is not None else c.line
    two_rows = rule in ("raw", "war", "waw", "contract", "guard") or rule in FLOOR_RULES
    lead = (f"Line {lead_line}: " if lead_line is not None
            else _COMPILER_PAIR if two_rows and _compilers(p) and _compilers(c) else "")
    pin = "" if p.line is not None else f" ({p.where()})"
    cw = f" ({c.where()})" if (c.line is None or c.line != p.line) else ""
    if rule == "raw":
        return (f"{lead}`{p.short()}`{pin} lets `{c.full()}`{cw} read {reg} "
                f"{_cyc(got)} after it is written; {_opname(p.sass)}'s result needs {need}.")
    if rule == "war":
        return (f"{lead}`{p.short()}`{pin} reads {reg}, and `{c.full()}`{cw} "
                f"overwrites it {_cyc(got)} later; the read needs {need}.")
    if rule == "waw":
        return (f"{lead}`{p.short()}`{pin} writes {reg}, and `{c.full()}`{cw} "
                f"writes it again {_cyc(got)} later; the first write needs {need}.")
    if rule == "contract":
        return (f"{lead}`{p.short()}`{pin} lets `{c.full()}`{cw} read {reg} {_cyc(got)} after it is "
                f"written; NVIDIA's contract for {_opname(p.sass)} → {_opname(c.sass)} needs {need}.")
    if rule == "guard":
        return (f"{lead}`{c.full()}`{cw} reads its guard {reg} {_cyc(got)} after `{p.short()}`{pin} "
                f"writes it; the guard law needs {need}.")
    if rule in FLOOR_RULES:
        return (f"{lead}`{c.full()}`{cw} issues {_cyc(got)} after "
                f"`{p.short()}`{pin}, which it depends on; the pair needs {need}.")
    if rule == "scoreboard":
        if dep.get("walk_rule") == "S7":
            return (f"The instruction on {c.where()} already waits on the barrier set on {p.where()}. "
                    "The wait comes too soon. Rule S7 requires at least two cycles.")
        cl = (f"Line {c.line}: " if c.line is not None
              else _COMPILER_PAIR if p.full() and _compilers(p) and _compilers(c) else "")
        if not p.full():
            # a one-row record (j = -1): the scheduler names the row that waits, and no producer
            who = f"`{c.full()}` ({c.where()})" if c.full() else "A row the record does not place"
            on = f" on {dep['reg']}" if dep.get("reg") else ""
            note = f" The scheduler's note: {dep['note']}." if dep.get("note") else ""
            return (f"{cl}{who} needs a scoreboard wait{on}, the scheduler's record names no producer row, "
                    f"and no row can carry the wait without changing a pinned control word.{note}")
        return (f"{cl}`{c.full()}` needs a scoreboard wait for "
                f"`{p.full()}` ({p.where()}), and no row can carry it without "
                f"changing a pinned control word.")
    if rule == "encoding":
        return (f"{lead}the control word of `{p.short()}` is not legal"
                + (f" ({dep.get('note')})" if dep.get("note") else "") + ".")
    if rule == "pin-plan":
        return (f"{lead}the scoreboard plan cannot keep the pinned SET bits "
                f"of `{p.full()}`.")
    first = (dep.get("texts") or [""])[0].splitlines()[:1]
    return (first[0] if first else f"{lead}the scheduler refused `{p.full()}`.")


_SCOPE_WORDS = {"block": "the block only", "program": "the whole kernel",
                "program+stalls": "the whole kernel + stalls"}
# narrowest first, as a refused attempt widens
_SCOPE_ORDER = tuple(_SCOPE_WORDS)
# the sentence for an attempt that already ran the widest scope, so a refusal never suggests the one it ran
_NO_WIDER_SCOPE = (f"No wider {_SETTING_SCOPE} is left: this attempt ran the widest, "
                   f"“{_SCOPE_WORDS['program+stalls']}”.")


def _scope_of(dep: Dict[str, Any], ctx: Dict[str, Any]) -> str:
    """The ``sb_scope`` the dependency was refused under: the wider of the tiers that reported it and the
    scope the build ran, else block. A tier name that says nothing (exact's own) leaves the build's scope."""
    tiers = [str(t) for t in dep.get("tiers") or []]
    tier_scope = ("program+stalls" if any(t.startswith("full-refill") for t in tiers)
                  else "program" if any(t.startswith("barrier-realloc") for t in tiers)
                  else "block")
    return max(tier_scope, str(ctx.get("sb_scope") or "block"), key=_SCOPE_ORDER.index)


def _wider_scope(dep: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    """The next ``sb_scope`` past the one that refused this dependency, None at the widest."""
    return dict(zip(_SCOPE_ORDER, _SCOPE_ORDER[1:] + (None,)))[_scope_of(dep, ctx)]


def _scope_setting(scope: str) -> str:
    return (f"set {_SETTING_SCOPE} to “{_SCOPE_WORDS[scope]}” "
            f"(sb_scope: \"{scope}\")")


def _block_between(p: _End, c: _End, ctx: Dict[str, Any]) -> Any:
    """The author's block that starts between producer and consumer, so a NOP first in it sits between
    them; False when none does, None when unknown. Judged per block: an endpoint's ``side`` is relative to
    all blocks."""
    blocks = [b for b in ctx.get("blocks") or []
              if isinstance(b, dict) and isinstance(b.get("rows"), list) and b["rows"]]
    if p.row is None or c.row is None or not blocks:
        return None
    return next((b for b in blocks if p.row < b["rows"][0] <= c.row), False)


def _accept_words(kept: List[Dict[str, Any]], p: _End, c: _End) -> str:
    """What the accept rule said of this pair, "" when the rule did not run (a text edit's fill)."""
    judged = [k for k in kept if k.get("accepting")]
    if not judged:
        return ""
    skipped = next((k["accept_skipped"] for k in judged if k.get("accept_skipped")), None)
    if skipped:
        return f" The rule that accepts the compiler's own pairs did not run: {skipped}."
    # a one-row record stores -1 for its producer (sched_refusal.py), which _End reads as no row
    row_p = -1 if p.row is None else p.row
    mine = [r for k in judged for r in k.get("refused") or ()
            if r.get("producer") == row_p and r.get("consumer") == c.row]
    if mine:
        return f" The pair could not be accepted as the compiler's own: {mine[0].get('why')}."
    ok = [k for k in judged if [row_p, c.row] in (k.get("accepted_pairs") or ())]
    if ok:
        return (" This pair was accepted as the compiler's own, but the refusal stands on another "
                f"record: {ok[0].get('why')}.")
    return f" The tier was refused before this pair was judged: {judged[0].get('why')}."


def _compiler_window(dep: Dict[str, Any], p: _End, c: _End,
                     ctx: Dict[str, Any], adjacent: bool
                     ) -> Tuple[str, List[Tuple[str, bool]], Optional[Dict[str, Any]]]:
    """Words for a floor pair no span of the author's sets: what the scope does to compiler rows, the floor
    against the refused spacing, whether a NOP can reach the pair, and the waiver's own reason. Only what the
    records prove: one failed attempt proves no impossibility."""
    got, need = dep.get("pinned"), dep.get("need")
    scope = _scope_of(dep, ctx)
    refill = scope == "program+stalls"
    compiler = p.line is None and c.line is None
    over = adjacent and need is not None and need > MAX_STALL
    floor = (f"The model's floor for this pair is {_cyc(need)}"
             if need is not None else "The model asks more spacing for this pair")
    if got is not None:
        floor += f"; the refused schedule gives {_cyc(got)}"
    if refill:
        rows = (f"With Reschedule scope at “{_SCOPE_WORDS[scope]}”, the scheduler re-stalls the "
                "compiler's rows too, and this attempt found no schedule that meets it")
    elif scope == "program":
        rows = (f"With Reschedule scope at “{_SCOPE_WORDS[scope]}”, the compiler's rows keep "
                "their stalls")
    else:
        rows = (f"With Reschedule scope at “{_SCOPE_WORDS[scope]}”, the compiler's rows keep "
                "their stalls, except that the scheduler may raise one (never lower it)")
    cause = (f"{floor}. {rows}"
             + (f". The two rows are adjacent, and one stall holds at most "
                f"S{MAX_STALL}." if over else "."))
    kept = [k for k in ctx.get("waiver_kept") or [] if isinstance(k, dict)]
    if compiler and kept:
        # only this pair's own reason: the waiver records the first pair it kept per tier
        mine = [k for k in kept if k.get("producer") == p.row
                and k.get("consumer") == c.row]
        if mine:
            k = mine[0]
            cause += (" The pristine-pair waiver, which passes a pair of "
                      "ptxas's own code that the edit left alone, did not "
                      f"apply: {k.get('why') or 'no reason recorded'}.")
        else:
            cause += _accept_words(kept, p, c) or (" The pristine-pair waiver did not pass the refusal; "
                                                   "it recorded no reason for this pair.")
    # the CALL/RET rows the scheduler's CFG does not follow (a proven system call is not one of them)
    calls = [t for t in ctx.get("transfers") or [] if isinstance(t, dict)]
    if compiler and calls and scope == "block":
        cause += (f" The function has a `{calls[0].get('sass')}`, a transfer the scheduler's CFG "
                  f"does not follow, so at “{_SCOPE_WORDS['block']}” it cannot vouch for the "
                  "compiler's own spacing and judges those rows by its model.")
    elif compiler and scope == "block" and ctx.get("transfers") == []:
        # sched_diagnosis found no such row, so this refusal is about the pair itself (t006_sb_ld)
        cause += (f" The function holds no transfer the scheduler cannot follow; at “{_SCOPE_WORDS['block']}” "
                  "the check still holds the compiler's own pairs to its floors, and it declined this one.")
    # the setting first, since it reaches every pair and a NOP only some; each fix says whether it
    # speaks of "the two rows", so a refusal of several pairs can name the pairs it is about
    fixes: List[Tuple[str, bool]] = []
    if not refill:
        wider = _scope_setting("program+stalls")
        wider = wider[0].upper() + wider[1:]
        if over:
            # no stall carries it, but a wider scope may cover the pair with a scoreboard
            fixes.append((f"{wider}: no single stall meets the floor, but a wider scope re-solves the "
                          "scoreboards and may cover the pair with one.", True))
        elif calls and scope == "block":
            fixes.append((f"{wider}: it re-stalls the compiler's rows around that row."
                          + (" Or move the CALL out of this function (a divide or square-root slow path, a "
                             "64-bit trip count)." if base_opcode(calls[0].get("sass") or "").startswith(("CALL", "RET"))
                             else ""), False))
        else:
            fixes.append((f"{wider}: it re-stalls the compiler's rows.", False))
    else:
        fixes.append((_NO_WIDER_SCOPE, False))
    between = _block_between(p, c, ctx)
    if between:
        # no per-pair count, so the pairs it reaches group under one sentence; each dep says its shortfall
        line = (ctx.get("block_lines") or {}).get(between.get("block"))
        which = (f"the block at line {line}" if line is not None
                 else "the block that begins between the two rows")
        fixes.append((f"Start {which} with a NOP the scheduler can pad: its stall adds to the spacing "
                      "between the two rows.", True))
    elif between is False:
        fixes.append(("A NOP at the start of a block cannot help: no block of yours starts between the two "
                      "rows.", True))
    else:
        fixes.append(("A NOP first in a block helps only when that block starts between the two rows.",
                      True))
    return cause, fixes, None


def _stall_change(p: _End, old: int, new: int) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Offer only a span the assembler accepts. The editor can change the stall alone."""
    before = short_span(p.span)
    for extra in ("", " Y"):
        after = _STALL_RE.sub(f"S{new}{extra}", before, count=1)
        try:
            span_control(after)
        except InlineSassError:
            continue
        change = f"Change {before} to {after} on line {p.line}."
        if extra:
            return f"{change} S{new} needs Y.", None
        return change, {"file": p.file, "line": p.line, "from_stall": old, "to_stall": new, "text": p.src}
    return f"Check the control span on line {p.line} before changing its stall.", None


def _s1_trial(span: str, function: Optional[str]) -> str:
    """A rebuild can move the instruction and add waits even when the source pins a full span."""
    import shlex

    kernel = shlex.quote(function or "NAME")
    mask = span_control(span)["wait_mask"]
    return ("To try S1, find the setter’s zero-based ROW in the S2 build. "
            f"Run `kbox sass control built.cubin ROW --kernel {kernel} --stall 1 --force-words -o trial.cubin`. "
            f"This keeps the rebuilt waits. Add `--wait-mask {mask}` for the original waits. "
            "The trial is unverified and can hang or give wrong results.")


def _fix(dep: Dict[str, Any], p: _End, c: _End,
         ctx: Optional[Dict[str, Any]] = None
         ) -> Tuple[str, List[Tuple[str, bool]], Optional[Dict[str, Any]]]:
    """``(cause, fixes, edit)`` for one dependency, each fix a sentence and whether it speaks of "the two
    rows" without naming them. A one-click ``edit`` only when one span change provably closes the gap: the
    producer is the author's span, the consumer the next row, and the stall fits without changing Y."""
    rule = dep.get("rule")
    short, got = dep.get("short"), dep.get("pinned")
    fast_wait = rule == "scoreboard" and dep.get("walk_rule") == "S7"
    if rule in SPACING_RULES or fast_wait:
        # an S- row's ep has no span (sched_refusal: the scheduler gave its stall), unless cycles() pinned the
        # stall of a last row, which then counts as the author's
        pspan = bool(p.ep.get("span")) and p.span is not None
        m = _STALL_RE.search(p.span or "")
        old = int(m.group(1)) if m else None
        adjacent = (p.row is not None and c.row is not None and c.row == p.row + 1)
        if fast_wait:
            # S7 remains a scoreboard rule. Only the adjacent, fully pinned S1 proves a one-line fix.
            cause = "The wait is already present. The setter needs more time before that wait."
            if (adjacent and pspan and p.line is not None and old == 1 and p.ep.get("stall") == 1
                    and span_has_barriers(p.span)):
                change, edit = _stall_change(p, old, 2)
                if edit:
                    trial = _s1_trial(p.span, (ctx or {}).get("function"))
                    bare = "A stall-only span `{S1}` lets the scheduler choose the barriers and raise S1 to S2."
                    return ("The full span pins the setter at S1. The wait needs at least two cycles.",
                            [(change, False), (bare, False), (trial, False)], edit)
            return cause, [("Allow at least two cycles between the barrier setter and its wait.", False)], None
        if pspan and p.line is not None:
            if adjacent and old is not None:
                cause = (f"Your span on line {p.line} pins that stall at "
                         f"{old}, and the scheduler never changes a span you wrote.")
            else:
                cause = (f"The spans you wrote pin the spacing at {_cyc(got)} from line {p.line} to "
                         f"{c.where()}, and the scheduler never changes a span you wrote.")
            if adjacent and old is not None and short:
                new = old + short
                if new <= MAX_STALL:
                    change, edit = _stall_change(p, old, new)
                    return cause, [(change, False)], edit
                return cause, [(f"No stall-only fix exists on line {p.line}: "
                                f"S{MAX_STALL} is the most a span holds, and the pair needs "
                                f"{_cyc(short)} more. Put another row you write between the two and "
                                "give it the rest of the stall, or write that row without a span "
                                "so the scheduler places it.", False)], None
            return cause, [(f"Add {_cyc(short)} of stall across the rows from "
                            f"line {p.line} to {c.where()}, at most S{MAX_STALL} per span, or leave "
                            "one of them without a span so the scheduler can place the spacing.",
                            False)], None
        return _compiler_window(dep, p, c, ctx or {}, adjacent)
    if rule == "scoreboard":
        where = c.line if c.line is not None else p.line
        wider = _wider_scope(dep, ctx or {})
        widen = _scope_setting(wider) if wider else None
        fix = (f"Drop the span on line {where} so the scheduler can place the wait"
               + (f", or {widen}." if widen else ". " + _NO_WIDER_SCOPE) if where is not None
               else (f"{widen[0].upper()}{widen[1:]}." if widen else _NO_WIDER_SCOPE))
        kept = [k for k in (ctx or {}).get("waiver_kept") or [] if isinstance(k, dict)]
        return ("Every row that could carry the wait has a control word the "
                "scheduler may not change: a span you wrote, or the compiler's own row."
                + (_accept_words(kept, p, c) if p.line is None and c.line is None else ""),
                [(fix, False)], None)
    if rule == "encoding":
        return (str(dep.get("note") or "The span asks for a control word the "
                    "hardware cannot encode."),
                [((f"Fix the span on line {p.line}." if p.line is not None
                   else "Fix the control word the edit pins."), False)], None)
    return ("The scheduler found no schedule that keeps every pinned control "
            "word.", [("Let the scheduler fill more rows (drop a span), or widen "
                       f"{_SETTING_SCOPE}.", False)], None)


def dep_entry(dep: Dict[str, Any], src: Any,
              ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One dependency as the author reads it (also ``unverified_schedule.deps``,
    docs/design/UNVERIFIED_SCHEDULE.md). ``ctx``: the sched map's words-only context."""
    return _dep_entry(dep, src, ctx)[0]


def _dep_entry(dep: Dict[str, Any], src: Any, ctx: Optional[Dict[str, Any]] = None
               ) -> Tuple[Dict[str, Any], List[Tuple[str, bool]]]:
    """``(entry, fixes)``: the dependency as the author reads it, and its fix sentences."""
    if not isinstance(src, _Src):
        src = _Src(src)
    # Saved refusals can predate the structured rule. Normalize once for the headline, fix and force advice.
    if (dep.get("rule") == "scoreboard" and not dep.get("walk_rule")
            and "(verify_barriers S7)" in (dep.get("note") or "")):
        dep = dict(dep, walk_rule="S7")
    p, c = _End(dep.get("producer"), src), _End(dep.get("consumer"), src)
    cause, fixes, edit = _fix(dep, p, c, ctx)
    fix = " ".join(t for t, _pair in fixes)
    pair = (f"`{p.short()}` → `{c.full()}`" if dep.get("rule") != "encoding" else f"`{p.short()}`")

    def end(e: _End) -> Dict[str, Any]:
        row = e.row
        base = e.ep.get("base_row")
        return {"row": row,
                # the patched program's row from 1, for the banner drawn once the patch landed
                "sass_row": None if row is None else int(row) + 1,
                **({"base_row": int(base) + 1} if base is not None else {}),
                **({"side": e.ep["side"]} if e.ep.get("side") else {}),
                **({"block": e.ep["block"]} if e.ep.get("in_block") and e.ep.get("block") is not None
                   else {}),
                "where": e.where(),
                # a compiler row's kernel line (sched_diagnosis._kernel_line), where a page shows the refusal
                **({"compiled_from": dict(e.ep["compiled_from"])}
                   if not e.ep.get("in_block") and isinstance(e.ep.get("compiled_from"), dict) else {}),
                "sass": e.sass, "line": e.line, "file": e.file,
                "text": e.src, "in_block": bool(e.ep.get("in_block")),
                "span": bool(e.ep.get("span"))}
    # the mixed mode's label leads the sentence, in the words the record's own text has (kerneltools
    # sched_audit.owned); no other preset's dependency has one
    owner = dep.get("owner")
    sentence = _sentence(dep, p, c)
    if owner:  # the sentence may be a record's own text, which leads with that record's label already
        sentence = f"{owner}: " + re.sub(r"^(?:yours|compiled): ", "", sentence)
    return {"sentence": sentence, "pair": pair,
            **({"owner": owner} if owner else {}),
            "cause": cause, "fix": fix,
            **({"fix_edit": edit} if edit else {}),
            "rule": dep.get("rule"), "rules": list(dep.get("rules") or []),
            **({"walk_rule": dep["walk_rule"]} if dep.get("walk_rule") else {}),
            "reg": dep.get("reg"), "names": list(dep.get("names") or []),
            "reg_label": (_reg_label(dep, p, c) if dep.get("names") else None),
            "need": dep.get("need"), "pinned": dep.get("pinned"),
            "short": dep.get("short"),
            "producer": end(p), "consumer": end(c),
            "note": dep.get("note") or "",
            "tiers": list(dep.get("tiers") or []),
            "records": list(dep.get("texts") or []),
            # the compiled kernel's own pair by its key "<function>:<p>:<c>", which the page counts in one line
            # (sched_refusal.own_pairs)
            **({"compiled_own": dep["compiled_own"]} if isinstance(dep.get("compiled_own"), str) else {})}, fixes


def _end_where(e: Dict[str, Any]) -> str:
    """``line 62``, or ``row 97`` (the pre-patch listing's row, from 1); a row with neither (an unmapped
    block row) by its row in the patched program, from 1."""
    if e.get("line") is not None:
        return f"line {e['line']}"
    if e.get("base_row") is not None:
        return f"row {e['base_row']}"
    return f"patched row {e['sass_row']}" if e.get("sass_row") is not None else "an unplaced row"


def _pair_where(d: Dict[str, Any]) -> str:
    """``line 62 → line 63`` or ``row 97 → row 98``."""
    return f"{_end_where(d.get('producer') or {})} → {_end_where(d.get('consumer') or {})}"


def _pair_key(d: Dict[str, Any]) -> Tuple[Any, Any]:
    """A dependency's two rows, the pair it is about whatever its registers or rules. An end the record
    places on no row is keyed by its label, so a known row on the other end still tells two pairs apart."""
    return tuple(e["row"] if e.get("row") is not None else _end_where(e)
                 for e in (d.get("producer") or {}, d.get("consumer") or {}))


def pair_count(deps: List[Dict[str, Any]]) -> int:
    """How many pairs of rows the dependencies name (two registers on one pair are one pair)."""
    return len({_pair_key(d) for d in deps})


def _which_pairs(mine: List[Any], every: List[Any], label: Dict[Any, str]) -> str:
    if len(every) > 1 and set(mine) == set(every):
        return "every pair"
    if len(mine) <= 2:
        return " and ".join(label[k] for k in mine)
    return (f"{len(mine)} of the {len(every)} pairs ({label[mine[0]]}, {label[mine[1]]} and "
            f"{len(mine) - 2} more)")


def _joined_fix(deps: List[Dict[str, Any]], fixes: List[List[Tuple[str, bool]]]) -> str:
    """The refusal's one fix: each distinct sentence once, the ones that name their own rows (the setting,
    a span's line) first, and a sentence about "the two rows" prefixed with the pairs it is about. Joined
    bare, two pairs' NOP sentences read "cannot help" and "start that block with a NOP" at once."""
    keys = [_pair_key(d) for d in deps]
    label: Dict[Any, str] = {}
    for k, d in zip(keys, deps):
        label.setdefault(k, _pair_where(d))
    # two pairs on different rows can share source lines (a block inlined twice): name their rows too.
    # Only a known row can tell them apart, because two keys with no row have different labels.
    shared = [k for k in label if sum(v == label[k] for v in label.values()) > 1]
    for k in shared:
        p, c = (r + 1 if isinstance(r, int) else None for r in k)
        if p or c:
            label[k] += (f" (patched rows {p} → {c})" if p and c
                         else f" (from patched row {p})" if p else f" (to patched row {c})")
    every = list(dict.fromkeys(keys))
    who: Dict[str, List[Any]] = {}
    bound: Dict[str, bool] = {}
    for k, fl in zip(keys, fixes):
        for text, about_pair in fl:
            if k not in who.setdefault(text, []):
                who[text].append(k)
            bound[text] = bound.get(text, False) or about_pair
    if len(every) <= 1:
        return " ".join(who)
    out = [t for t in who if not bound[t]]
    out += [f"For {_which_pairs(who[t], every, label)}, {t[0].lower()}{t[1:]}" for t in who if bound[t]]
    return " ".join(out)


def _numbering(s: Dict[str, Any]) -> str:
    out = ("Lines are your source lines. A row outside your blocks is named "
           "by its row in the pre-patch listing (the SASS pane's view while "
           "a patch has not landed, counted from 1).")
    raised = list(s.get("raised") or [])
    unrec = [t for t in s.get("unrecorded") or [] if t not in raised]
    if raised:
        out += (" Tier(s) " + ", ".join(raised) + " raised inside the "
                "scheduler and left no record: not passed, just unknown.")
    if unrec:
        out += " Tier(s) " + ", ".join(unrec) + " failed without a record."
    out += (" The scheduler's own words, at the bottom, count rows of the "
            "patched program from 0 (no pane shows it until a patch lands), and their "
            "“edited/inserted instruction(s) at […]” lists only the rows it fills.")
    return out


def _raw_line(d: Dict[str, Any]) -> str:
    """One dependency as the engine recorded it, every rule the tiers reported once."""
    p, c = d.get("producer") or {}, d.get("consumer") or {}
    rules = "/".join(x.upper() for x in (d.get("rules") or [d.get("rule") or "?"]))
    pair = (f"{p.get('where')} `{p.get('sass')}` → "
            f"{c.get('where')} `{c.get('sass')}`")
    need = (f": needs spacing ≥ {d['need']}, the pinned stalls give "
            f"{d.get('pinned')}") if d.get("need") is not None else ""
    tiers = ", ".join(d.get("tiers") or [])
    return (f"[{rules}] " + (f"{d['reg']} " if d.get("reg") else "") + pair
            + need + (f" — {d['note']}" if d.get("note") else "")
            + (f"  (tiers: {tiers})" if tiers else ""))


def structured(detail: Any) -> Optional[Dict[str, Any]]:
    """``detail["detail"]["sched"]`` (the driver nests the engine's detail) or ``detail["sched"]``."""
    if not isinstance(detail, dict):
        return None
    inner = detail.get("detail")
    if isinstance(inner, dict) and isinstance(inner.get("sched"), dict):
        return inner["sched"]
    s = detail.get("sched")
    return s if isinstance(s, dict) else None


def explain_refusal(detail: Any, error: str = "", *, mode: str = "",
                    manifests: Any = None) -> Optional[Dict[str, Any]]:
    """The ``explain`` block of a REFUSED_SCHED reply, or None without structured records."""
    try:
        return _explain(structured(detail), mode, manifests)
    except Exception:
        return None


def explain_sched(s: Optional[Dict[str, Any]], *, mode: str = "",
                  manifests: Any = None) -> Optional[Dict[str, Any]]:
    """The same words for a bare ``sched`` map (an exact build's floor audit)."""
    try:
        return _explain(s, mode, manifests)
    except Exception:
        return None


def _block_lines(src: _Src) -> Dict[int, int]:
    """Each block's first source line, so a fix can name the block it means."""
    out: Dict[int, int] = {}
    for (bid, line) in src.by_block:
        out[bid] = min(out.get(bid, line), line)
    return out


def _force_why(s: Dict[str, Any], deps: List[Dict[str, Any]], ran: str) -> Optional[str]:
    """Why ``force`` cannot build past this refusal, or None when it can: the reason a forced build would
    give, said before anyone asks for one."""
    ran = canonical_mode(ran)
    if ran not in FLOOR_MODES:
        return (f"only a {' or '.join(FLOOR_MODES)} floor refusal can be forced, and this build ran "
                f"{ran or 'an unknown preset'}")
    # spacing records only (a timing floor, NVIDIA's contract, the guard law): the forced re-run in exact,
    # which has no floor layer, ships the spans as written
    other = next((r for d in deps for r in (d.get("rules") or [d["rule"]]) if r not in SPACING_RULES), None)
    if other is not None:
        if other == "scoreboard" and all(d.get("walk_rule") == "S7" for d in deps):
            return "S7 still requires two cycles between setting a barrier and waiting on it"
        return (f"only spacing records (timing floors, NVIDIA's contract, the guard law) can be forced, and "
                f"this refusal also holds {_a(other or 'unnamed')} record, which no forced build skips")
    if s.get("pin_violations"):
        return "the pin audit found a pinned control word the plan cannot keep, and no forced build skips that"
    # a tier that failed without a record leaves an incomplete picture, so nothing is forced
    if s.get("raised") or s.get("unrecorded"):
        return "a scheduler tier failed without a record, so the refusal is not fully known"
    return None


def _explain(s, mode, manifests):
    if not s or not s.get("deps"):
        return None
    src = _Src(manifests)
    ctx = {k: s.get(k) for k in ("function", "sb_scope", "waiver_kept", "transfers", "blocks")}
    ctx["block_lines"] = _block_lines(src)
    entries = [_dep_entry(d, src, ctx) for d in s["deps"]]
    # lead with the pair the pristine-pair waiver kept: its reason stopped the build, where another
    # floor pair may be one the waiver would have passed
    kept = {(k.get("producer"), k.get("consumer")) for k in ctx.get("waiver_kept") or []
            if isinstance(k, dict)}
    if kept:
        entries.sort(key=lambda e: (e[0]["producer"]["row"], e[0]["consumer"]["row"]) not in kept)
    deps = [e for e, _f in entries]
    first = deps[0]
    more = len(deps) - 1
    headline = first["sentence"] + (
        f" ({more} more dependenc{'y' if more == 1 else 'ies'} below.)"
        if more else "")
    edits: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    for d in deps:
        e = d.get("fix_edit")
        if not e:
            continue
        k = (e.get("file"), e.get("line"))
        if k not in edits or e["to_stall"] > edits[k]["to_stall"]:
            edits[k] = dict(e)
    raw: List[str] = [_raw_line(d) for d in deps]
    for v in s.get("pin_violations") or []:
        raw.append("pin audit: " + str(v))
    for t in s.get("raised") or []:
        raw.append(f"tier {t} raised inside the scheduler: no record, not passed")
    # the mode the scheduler ran (a block's sched(...) can override) decides whether a floor can be forced
    ran = str(canonical_mode(s.get("mode") or mode) or "")
    why_not = _force_why(s, deps, ran)
    fix = _joined_fix(deps, [f for _e, f in entries])
    if all(_wider_scope(d, ctx) is None for d in s["deps"]):
        fix += (" `force` can still build past these floors: it ships in exact with your spans as written, "
                "marked unverified." if why_not is None else f" Inline `force` cannot help here because {why_not}.")
    return {
        "schema": SCHEMA,
        "headline": headline,
        "cause": first["cause"],
        "fix": fix,
        "fix_edits": list(edits.values()),
        "deps": deps,
        "function": s.get("function"),
        "mode": ran or None,
        "numbering": _numbering(s) + (
            " A row named “patched row N” is row N of the patched program, counted from 1, which the "
            "scheduler's own words call row N-1. That name marks a row of your block that maps to no "
            "source line, or tells apart two pairs on the same source lines."
            if "patched row" in fix or any("patched row" in _pair_where(d) for d in deps) else ""),
        "raw": raw,
        "forceable": why_not is None,
        **({"unforceable": why_not} if why_not else {}),
    }


def audit_unverified(sched: Optional[Dict[str, Any]],
                     manifests: Any = None) -> Optional[Dict[str, Any]]:
    """The ``unverified_schedule`` of an exact build when KernelBox's floor audit found anything: a floor
    dependency, a row it could pass only by changing, or an audit that could not run. Fails closed: a
    finding the words cannot name still marks the build."""
    audit = (sched or {}).get("audit")
    if not isinstance(audit, dict):
        return None
    ex = explain_sched(audit, mode=DEFAULT_SCHED_MODE, manifests=manifests)
    deps = list((ex or {}).get("deps") or [])
    changes = list(audit.get("changes") or [])
    err = audit.get("error")
    # an unplaced kernel is a finding even beside another kernel's mapped deps (D141)
    unmapped = bool(audit.get("unmapped")) or (
        bool(audit.get("records")) and not deps)
    if not (deps or changes or err or unmapped):
        return None
    notes: List[str] = []
    if changes:
        rows = ", ".join(str(int(c.get("row", -1)) + 1) for c in changes[:8])
        notes.append(f"The floor check passes only if {len(changes)} row(s) "
                     f"change (a raised stall or an added wait): patched "
                     f"row(s) {rows} ship as you wrote them.")
    if err:
        notes.append(str(err))
    if unmapped:
        notes.append("The floor audit found rows below a floor but could "
                     "not map them to your source lines"
                     + (": " + "; ".join(audit["unmapped"][:8])
                        + (f" (and {len(audit['unmapped']) - 8} more)"
                           if len(audit["unmapped"]) > 8 else "") + "."
                        if audit.get("unmapped") else "."))
    # exact has no floor layer, so the audit judges spans and fill alike (D145)
    reason = ("exact ships rows below the scheduling floor (exact has no "
              "floor layer: your spans ship as written, and its fill checks "
              "no floor)" if (deps or changes or unmapped) else
              "exact has no floor layer, and the floor audit failed")
    # the compiled kernel's own pairs stay in deps, which force's block scope reads; the page counts their
    # distinct compiled_own keys in one line
    return {"kind": "exact_pinned_audit", "reason": reason,
            "shipped_mode": "exact", "deps": deps,
            **({"changes": changes} if changes else {}),
            **({"note": " ".join(notes)} if notes else {})}
