"""ktime selection: which points get timed and which warps store a record (docs/KTIME_PLAN.md
D5, D6, D12, D13). The default selection changes nothing; every field only narrows or pins
the ranking's choice::

    points = {"force": ["0x310"], "skip": [40], "kinds": ["sb_wait"],
              "classes": ["global-load"], "anchors": {"loop_exits": True,
              "top_waits": 3, "pcs": ["0x20"]}}

* ``force``: ranks first, no capacity rule drops it. ``skip``: never planned.
* ``kinds`` / ``classes`` (D2.2) / ``opcodes`` (globs on a producer's printed opcode): only
  matching points are timed, filtered before registers are planned; entry and exit stay.
  ``opcode_rule`` says which producers ``opcodes`` reads (``model.OPCODE_RULES``): "own", the
  default, or "any".
* ``anchors``: top waits riding every shard, an anchor where each loop exits, and named rows.
* ``sass_blocks`` (D2.3): spans timed as one point each, first row to the slot after the
  last, surviving every filter. The serve resolves ``true`` to spans; a block it cannot
  place arrives with a ``why`` and is listed as not timed.
* ``marks`` (D2.4): named instants (``at``) and brackets (``first``/``last``) in explicit
  form only, or ``why`` for one not placed; pinned through every filter, with ``source``,
  ``id``, ``status``, ``note`` and ``origin`` echoed. Unique names, at most 256.
* ``sections`` (D2.5): inclusive row ranges to profile, parsed only by
  :func:`parse_sections` (PC, "#41" pane row, or ``.L_x_3`` label; a bare number refuses).
  A point is timed only when every row its reads attach to lies inside a section; the rest
  is listed by name.

A selector is a PC (``"0x310"``), a pane row (``"#41"``, 1-based) or a row index (0-based
int), and names the waiting row, never the inserted read.

``warps`` (D11/D12) narrows which warps store, fields ANDed: ``ctas`` and ``smids`` ranges,
``early``/``late`` groups of ``unit`` (warp or CTA) by ``entry`` or ``exit``, per SM with
``smids``, and ``max_warps`` (counted mode). Groups are tags plus per-group statistics,
chosen on the host by :func:`choose_groups`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from .model import (BRACKET, GLOBALTIMER_TICK_NS, globaltimer_tick_ns, MARK, MARK_NAME_MAX,
                    MARK_SOURCES, MARK_STATUSES, MAX_MARKS, MAX_OPCODE_GLOBS,
                    OPCODE_GLOB_CHARS, OPCODE_GLOB_MAX, OPCODE_RULES, POINT_CLASSES,
                    POINT_KINDS, SM_GHZ_NOMINAL, SPAN_KINDS, WARP_ORDERS,
                    WARP_UNITS, KtimeError, WarpFilter, row_ref, rows_ref)

# Far above any natural rank (a few hundred at most), so forced points sort first and the
# capacity rules reach them last.
FORCED_RANK = 100000.0

ALWAYS_KINDS = ("entry", "exit")

_ANCHOR_KEYS = ("loop_exits", "top_waits", "pcs")
_POINTS_KEYS = ("force", "skip", "kinds", "classes", "anchors", "quick_priority",
                "sass_blocks", "marks", "opcodes", "opcode_rule", "sections")
_SPAN_KEYS = ("first", "last", "block", "label", "lines", "why")
_MARK_KEYS = ("name", "kind", "at", "first", "last", "why", "source", "id",
              "status", "note", "origin")
MAX_MARK_NOTE = 1000
MAX_MARK_ID = 64
MAX_SASS_SPANS = 256
MAX_SPAN_WHY = 1000
QUICK_PRIORITIES = ("start", "middle", "end")
_WARPS_KEYS = ("ctas", "smids", "max_warps", "early", "late", "unit", "by",
               "tail_ctas", "warp_in_cta", "warp_ranges", "cta_ranges")
# D17: how many disjoint ranges direct capture takes.
MAX_RANGES = 4


def _ranges(v, where: str) -> tuple:
    """1..MAX_RANGES ``[lo, hi]`` ranges, sorted and disjoint."""
    if (isinstance(v, (str, bytes)) or not isinstance(v, Sequence)
            or not 1 <= len(v) <= MAX_RANGES):
        raise _refuse(f"{where} takes 1 to {MAX_RANGES} [lo, hi] ranges "
                      f"(got {v!r})")
    out = tuple(_range(r, f"{where}[{i}]") for i, r in enumerate(v))
    for (lo0, hi0), (lo1, hi1) in zip(out, out[1:]):
        if lo1 <= hi0:
            raise _refuse(f"{where}: [{lo0}, {hi0}] and [{lo1}, {hi1}] "
                          f"overlap or are out of order; give the ranges "
                          f"sorted and disjoint")
    return out


def _refuse(message: str, detail: Optional[dict] = None) -> KtimeError:
    return KtimeError("ktime_selection", message, detail or {})


def _selector(v, where: str):
    """One force/skip/anchor entry -> ``("row", i)`` or ``("pc", "0x..")``."""
    if isinstance(v, bool):
        raise _refuse(f"{where}: {v!r} is a bool; use a PC (a hex string like "
                      f"\"0x310\"), a row as the SASS pane shows it (\"#41\") "
                      f"or a row index (an int, counted from 0)")
    if isinstance(v, int):
        if v < 0:
            raise _refuse(f"{where}: row index {v} is negative")
        return ("row", v)
    if isinstance(v, str):
        t = v.strip().lower()
        m = _ROWNUM_RE.match(t)
        if m:
            if int(m.group(1)) < 1:
                raise _refuse(f"{where}: {v!r}: the SASS pane numbers rows from #1")
            return ("row", int(m.group(1)) - 1)
        if not t.startswith("0x"):
            raise _refuse(f"{where}: {v!r} is not a PC or a row; {where.split('[')[0]} "
                          f"takes a PC (a hex string like \"0x310\"), a row as the "
                          f"SASS pane shows it (\"#41\") or a row index (an int, "
                          f"counted from 0: the SASS pane's #1 is 0)")
        try:
            int(t, 16)
        except ValueError:
            raise _refuse(f"{where}: {v!r} is not a hex number") from None
        return ("pc", "0x%x" % int(t, 16))
    raise _refuse(f"{where}: {v!r} is not a PC (a hex string like \"0x310\"), "
                  f"a row as the SASS pane shows it (\"#41\") or a row index "
                  f"(an int, counted from 0)")


def _selector_list(v, where: str) -> tuple:
    if v is None:
        return ()
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise _refuse(f"{where} must be a list of rows or PCs")
    return tuple(_selector(x, where) for x in v)


def _text(sel) -> str:
    """A selector as a refusal names it: the caller's own PC, or the row as the pane shows it."""
    return sel[1] if sel[0] == "pc" else f"row index {sel[1]}"


def _raw(sel):
    """A selector as the request wrote it: an int row, or a PC string."""
    return sel[1]


@dataclass(frozen=True)
class Anchors:
    """What every shard carries, so the merge can align the shards."""
    loop_exits: bool = False
    top_waits: int = 3
    pcs: tuple = ()

    def request(self) -> dict:
        return {"loop_exits": self.loop_exits, "top_waits": self.top_waits,
                "pcs": [_raw(s) for s in self.pcs]}


@dataclass(frozen=True)
class SassSpan:
    """D2.3: one ``__sass__`` block instance to time; ``first``/``last`` are inclusive
    selectors, ``block``, ``label`` and ``lines`` only name it. ``why`` instead of a span: a
    block the serve could not place, never timed but listed with the reason.

    ``served``: True only on a span the serve wrote when it expanded
    ``points.sass_blocks: true`` from this build's own blocks and whose rows are exactly one
    instance's rows in the bind report (serve/ktime_blocks.py:reported_runs, mark_served), so
    its rows are the person's __sass__ code; only such a span earns the NOP workaround
    (points._mark_nop_fix). No request key sets it, so a request's own spans, block id or not,
    never do, and ``request()`` leaves it out: the echo replays as a request, and on the same
    cubin bytes identical spans name the same rows either way. The build memo keys it apart
    (Selection.memo_echo), so a request never gets a served build from the memo, nor the
    reverse."""
    first: Optional[tuple]
    last: Optional[tuple]
    block: Optional[int] = None
    label: Optional[str] = None
    lines: Optional[tuple] = None
    why: Optional[str] = None
    served: bool = False

    def request(self) -> dict:
        out = ({"first": _raw(self.first), "last": _raw(self.last)}
               if self.why is None else {})
        if self.block is not None:
            out["block"] = self.block
        if self.label is not None:
            out["label"] = self.label
        if self.lines is not None:
            out["lines"] = list(self.lines)
        if self.why is not None:
            out["why"] = self.why
        return out


def parse_sass_spans(v, where: str = "points.sass_blocks") -> tuple:
    """``points.sass_blocks`` -> SassSpans. ``true`` is the serve's spelling (it knows the
    build's blocks), so the engine refuses it rather than guess."""
    if v is None:
        return ()
    if v is True:
        raise _refuse(f"{where}: true means every __sass__ block of the "
                      "timed build, which only the serve can resolve (it "
                      "knows the artifact's block spans); pass explicit "
                      "spans [{\"first\": \"0x..\", \"last\": \"0x..\"}]")
    if isinstance(v, bool) or isinstance(v, (str, bytes)) \
            or not isinstance(v, Sequence):
        raise _refuse(f"{where} must be a list of spans "
                      "{first, last[, block, label, lines]} or [first, last] "
                      "pairs (or true on the serve)")
    if len(v) > MAX_SASS_SPANS:
        raise _refuse(f"{where}: {len(v)} spans; at most {MAX_SASS_SPANS}")
    out = []
    for i, item in enumerate(v):
        at = f"{where}[{i}]"
        block = label = lines = why = None
        if isinstance(item, dict):
            unknown = sorted(set(item) - set(_SPAN_KEYS))
            if unknown:
                raise _refuse(f"{at} has unknown key(s) {unknown}; a span "
                              "takes " + ", ".join(_SPAN_KEYS))
            if "why" in item:
                # A declared block with no span: a name and a reason, never half a span.
                why = item["why"]
                if not isinstance(why, str) or not 0 < len(why) <= MAX_SPAN_WHY:
                    raise _refuse(f"{at}.why must be a string of 1.."
                                  f"{MAX_SPAN_WHY} characters")
                if "first" in item or "last" in item:
                    raise _refuse(f"{at} has 'why' and a span: 'why' names a "
                                  "block that has NO span (it is not timed); "
                                  "drop 'first'/'last' or 'why'")
                first = last = None
            elif "first" not in item or "last" not in item:
                raise _refuse(f"{at} needs 'first' and 'last' (rows or PCs), "
                              "or 'why' for a block with no span")
            else:
                first = _selector(item["first"], at + ".first")
                last = _selector(item["last"], at + ".last")
            block = item.get("block")
            if block is not None and (isinstance(block, bool)
                                      or not isinstance(block, int)
                                      or block < 0):
                raise _refuse(f"{at}.block must be a block id (an int >= 0)")
            label = item.get("label")
            if label is not None and (not isinstance(label, str)
                                      or not 0 < len(label) <= 80):
                raise _refuse(f"{at}.label must be a string of 1..80 "
                              "characters")
            ln = item.get("lines")
            if ln is not None:
                if (isinstance(ln, (str, bytes)) or not isinstance(ln, Sequence)
                        or len(ln) != 2 or any(isinstance(x, bool)
                                               or not isinstance(x, int)
                                               or x < 1 for x in ln)
                        or ln[0] > ln[1]):
                    raise _refuse(f"{at}.lines must be [first, last] source "
                                  "lines (ints >= 1, first <= last)")
                lines = (int(ln[0]), int(ln[1]))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) \
                and len(item) == 2:
            first = _selector(item[0], at + "[0]")
            last = _selector(item[1], at + "[1]")
        else:
            raise _refuse(f"{at} must be {{first, last}} or a [first, last] "
                          "pair of rows or PCs")
        out.append(SassSpan(first=first, last=last, block=block, label=label,
                            lines=lines, why=why))
    return tuple(out)


@dataclass(frozen=True)
class MarkSpec:
    """D2.4: one named instant (``kind="mark"``, ``at``) or span (``kind="bracket"``,
    inclusive ``first``/``last``). ``why`` instead of a place: a declared mark that could not
    be placed, never timed but answered. ``source``, ``id``, ``status``, ``note`` and
    ``origin`` are echoed, never decided on."""
    name: str
    kind: str
    at: Optional[tuple] = None
    first: Optional[tuple] = None
    last: Optional[tuple] = None
    why: Optional[str] = None
    source: Optional[str] = None
    id: Optional[str] = None
    status: Optional[str] = None
    note: Optional[str] = None
    # (file, line) of the source line the mark came from.
    origin: Optional[tuple] = None

    @property
    def placed(self) -> bool:
        return self.why is None

    def request(self) -> dict:
        """The echo: exactly the entry, so a replay parses back to it."""
        out = {"name": self.name, "kind": self.kind}
        if self.at is not None:
            out["at"] = _raw(self.at)
        if self.first is not None:
            out["first"] = _raw(self.first)
            out["last"] = _raw(self.last)
        if self.why is not None:
            out["why"] = self.why
        for key in ("source", "id", "status", "note"):
            v = getattr(self, key)
            if v is not None:
                out[key] = v
        if self.origin is not None:
            out["origin"] = {"file": self.origin[0], "line": self.origin[1]}
        return out


def _short_text(v, at: str, what: str, most: int) -> str:
    if not isinstance(v, str) or not 0 < len(v) <= most or not v.strip():
        raise _refuse(f"{at} must be {what}: a string of 1..{most} "
                      f"characters")
    return v


def parse_marks(v, where: str = "points.marks") -> tuple:
    """``points.marks`` -> MarkSpecs (D2.4). ``true`` and bare names are the serve's spellings
    (only it knows the mark store), so the engine refuses them rather than guess."""
    if v is None:
        return ()
    if v is True:
        raise _refuse(f"{where}: true means every mark of the timed "
                      "function, which only the serve can resolve (it "
                      "holds the mark store and the build's source marks); "
                      "pass the explicit list [{\"name\": \"start\", "
                      "\"at\": \"0x..\"}, {\"name\": \"tile\", \"first\": "
                      "\"0x..\", \"last\": \"0x..\"}]")
    if isinstance(v, bool) or isinstance(v, (str, bytes)) \
            or not isinstance(v, Sequence):
        raise _refuse(f"{where} must be a list of marks {{name, at}} and "
                      "brackets {name, first, last} (or, on the serve, true, "
                      "a list of names, or {\"except\": [names]})")
    if len(v) > MAX_MARKS:
        raise _refuse(f"{where}: {len(v)} marks; at most {MAX_MARKS}")
    out, seen = [], {}
    for i, item in enumerate(v):
        at = f"{where}[{i}]"
        if isinstance(item, str):
            raise _refuse(f"{at} is the bare name {item!r}: a name alone is "
                          "the serve's spelling (it looks the mark up); "
                          "the engine takes {\"name\": ..., \"at\": \"0x..\"} "
                          "or {\"name\": ..., \"first\": \"0x..\", \"last\": "
                          "\"0x..\"}")
        if not isinstance(item, dict):
            raise _refuse(f"{at} must be an object {{name, at}} (a mark) or "
                          "{name, first, last} (a bracket)")
        unknown = sorted(set(item) - set(_MARK_KEYS))
        if unknown:
            raise _refuse(f"{at} has unknown key(s) {unknown}; a mark takes "
                          + ", ".join(_MARK_KEYS))
        name = item.get("name")
        if not isinstance(name, str) or not 0 < len(name) <= MARK_NAME_MAX \
                or not name.isprintable() or not name.strip():
            raise _refuse(f"{at}.name must be 1..{MARK_NAME_MAX} printable "
                          f"characters (got {name!r})")
        if name in seen:
            raise _refuse(f"{at}.name {name!r} is also {where}"
                          f"[{seen[name]}]; names are unique per capture "
                          "(the serve suffixes a clash: \"tile (2)\")")
        seen[name] = i
        kind = item.get("kind")
        if kind is not None and kind not in (MARK, BRACKET):
            raise _refuse(f"{at}.kind must be {MARK!r} or {BRACKET!r} "
                          f"(got {kind!r})")
        has_at = "at" in item
        has_span = "first" in item or "last" in item
        why = mark_at = first = last = None
        if "why" in item:
            why = _short_text(item["why"], at + ".why",
                              "the reason the mark is not placed",
                              MAX_MARK_NOTE)
            if has_at or has_span:
                raise _refuse(f"{at} has 'why' and a place: 'why' names a "
                              "mark that has NO row (it is not timed); drop "
                              "'at'/'first'/'last' or 'why'")
            kind = kind or MARK
        elif has_at and has_span:
            raise _refuse(f"{at} has 'at' (a mark) and 'first'/'last' (a "
                          "bracket); pick one")
        elif has_at:
            if kind == BRACKET:
                raise _refuse(f"{at}: a bracket takes 'first' and 'last', "
                              "not 'at'")
            kind = MARK
            mark_at = _selector(item["at"], at + ".at")
        elif has_span:
            if kind == MARK:
                raise _refuse(f"{at}: a mark takes 'at', not 'first'/'last'")
            if "first" not in item or "last" not in item:
                raise _refuse(f"{at}: a bracket needs both 'first' and "
                              "'last' (rows or PCs, inclusive)")
            kind = BRACKET
            first = _selector(item["first"], at + ".first")
            last = _selector(item["last"], at + ".last")
        else:
            raise _refuse(f"{at} needs 'at' (a mark), 'first' and 'last' "
                          "(a bracket), or 'why' (a mark with no row)")
        source = item.get("source")
        if source is not None and source not in MARK_SOURCES:
            raise _refuse(f"{at}.source must be one of "
                          f"{list(MARK_SOURCES)} (got {source!r})")
        status = item.get("status")
        if status is not None:
            if status not in MARK_STATUSES:
                raise _refuse(f"{at}.status must be one of "
                              f"{list(MARK_STATUSES)} (got {status!r}); a "
                              "mark with no row takes 'why' instead")
            if why is not None:
                raise _refuse(f"{at} has 'status' and 'why': a status says "
                              "how a PLACED mark was placed")
        mid = item.get("id")
        if mid is not None:
            mid = _short_text(mid, at + ".id", "the store's id of the mark",
                              MAX_MARK_ID)
        note = item.get("note")
        if note is not None:
            note = _short_text(note, at + ".note", "a sentence about the "
                               "mark's placement", MAX_MARK_NOTE)
        origin = item.get("origin")
        if origin is not None:
            if not isinstance(origin, dict) or set(origin) != {"file", "line"}:
                raise _refuse(f"{at}.origin must be {{\"file\": ..., "
                              "\"line\": ...}: the source line the mark "
                              "came from")
            ofile, oline = origin["file"], origin["line"]
            _short_text(ofile, at + ".origin.file", "a file name", 512)
            if isinstance(oline, bool) or not isinstance(oline, int) \
                    or oline < 1:
                raise _refuse(f"{at}.origin.line must be a line number "
                              "(an int >= 1)")
            origin = (ofile, oline)
        out.append(MarkSpec(name=name, kind=kind, at=mark_at, first=first,
                            last=last, why=why, source=source, id=mid,
                            status=status, note=note, origin=origin))
    return tuple(out)


# B1 (D2.5): the profiled sections.

MAX_SECTIONS = 64
_SECTION_KEYS = ("first", "last", "name")
# An nvdisasm label as printed (``.L_x_12``, ``.L_12``).
_LABEL_RE = re.compile(r"^\.L[A-Za-z0-9_$.]*$")
_HEX_RE = re.compile(r"^0[xX][0-9a-fA-F]+$")
_ROWNUM_RE = re.compile(r"^#([0-9]+)$")
SECTIONS_SYNTAX = ("a section is FIRST-LAST or FIRST..LAST (or one row), "
                   "each end a PC (0x120), a row as the SASS pane shows it "
                   "(#41) or an nvdisasm label (.L_x_3); several are "
                   "separated by commas: 0x120-0x180,0x400-0x460")


@dataclass(frozen=True)
class Section:
    """B1 (D2.5): one profiled section, both ends inclusive selectors (row, pc or label);
    ``text`` is how the caller wrote it."""
    first: tuple
    last: tuple
    text: str
    name: Optional[str] = None

    def request(self) -> dict:
        out = {"first": _raw(self.first), "last": _raw(self.last)}
        if self.name is not None:
            out["name"] = self.name
        return out


def _section_end(v, at: str):
    """One section end -> a selector; a bare number (PC or row?) refuses."""
    if isinstance(v, bool):
        raise _refuse(f"{at}: {v!r} is a bool, not a section end; "
                      + SECTIONS_SYNTAX)
    if isinstance(v, int):
        if v < 0:
            raise _refuse(f"{at}: row index {v} is negative")
        return ("row", v)
    if not isinstance(v, str):
        raise _refuse(f"{at}: {v!r} is not a section end; " + SECTIONS_SYNTAX)
    t = v.strip()
    if _HEX_RE.match(t):
        return ("pc", "0x%x" % int(t, 16))
    m = _ROWNUM_RE.match(t)
    if m:
        if int(m.group(1)) < 1:
            raise _refuse(f"{at}: {t!r}: the SASS pane numbers rows from #1")
        return ("row", int(m.group(1)) - 1)
    if _LABEL_RE.match(t):
        return ("label", t)
    if t.isdigit():
        raise _refuse(f"{at}: {t!r} is a bare number: write 0x{t} for a PC "
                      f"or #{t} for a row as the SASS pane shows it")
    raise _refuse(f"{at}: {t!r} is not a PC, a #row or an nvdisasm label; "
                  + SECTIONS_SYNTAX)


def _section_text(t: str, at: str) -> "Section":
    """``"0x120-0x180"`` / ``"#40..#52"`` / ``"0x400"`` -> a Section."""
    raw = t.strip()
    if not raw:
        raise _refuse(f"{at} is empty; " + SECTIONS_SYNTAX)
    if ".." in raw:
        a, b = raw.split("..", 1)
    elif raw.count("-") == 1:
        a, b = raw.split("-")
    elif "-" in raw:
        raise _refuse(f"{at}: {raw!r} has more than one '-'; "
                      + SECTIONS_SYNTAX)
    else:
        a = b = raw
    if not a.strip() or not b.strip():
        raise _refuse(f"{at}: {raw!r} is missing an end; " + SECTIONS_SYNTAX)
    return Section(first=_section_end(a, at), last=_section_end(b, at),
                   text=raw)


def parse_sections(v, where: str = "points.sections") -> tuple:
    """``points.sections`` -> Sections, the one parser of every surface (None: the whole
    kernel). Order, overlap and bounds need the rows: :func:`resolve_sections`."""
    if v is None:
        return ()
    if isinstance(v, str):
        items = [t for t in v.split(",") if t.strip()]
    elif isinstance(v, bytes) or not isinstance(v, Sequence):
        raise _refuse(f"{where} must be a list of sections or one string; "
                      + SECTIONS_SYNTAX)
    else:
        items = list(v)
    if not items or (isinstance(v, str) and not v.strip()):
        raise _refuse(f"{where} is empty: give at least one section, or "
                      "leave the key out to time the whole kernel")
    if len(items) > MAX_SECTIONS:
        raise _refuse(f"{where}: {len(items)} sections; at most "
                      f"{MAX_SECTIONS}")
    out, names = [], set()
    for i, item in enumerate(items):
        at = f"{where}[{i}]"
        if isinstance(item, str):
            sec = _section_text(item, at)
        elif isinstance(item, dict):
            unknown = sorted(set(item) - set(_SECTION_KEYS))
            if unknown:
                raise _refuse(f"{at} has unknown key(s) {unknown}; a section "
                              "takes " + ", ".join(_SECTION_KEYS))
            if "first" not in item or "last" not in item:
                raise _refuse(f"{at} needs 'first' and 'last' (both "
                              "inclusive)")
            name = item.get("name")
            if name is not None:
                name = _short_text(name, at + ".name", "a section name", 80)
                if name in names:
                    raise _refuse(f"{at}.name {name!r} names two sections")
                names.add(name)
            first = _section_end(item["first"], at + ".first")
            last = _section_end(item["last"], at + ".last")
            sec = Section(first=first, last=last, name=name,
                          text=f"{_raw(first)}-{_raw(last)}")
        elif isinstance(item, Sequence) and not isinstance(item, bytes) \
                and len(item) == 2:
            first = _section_end(item[0], at + "[0]")
            last = _section_end(item[1], at + "[1]")
            sec = Section(first=first, last=last,
                          text=f"{_raw(first)}-{_raw(last)}")
        else:
            raise _refuse(f"{at} must be a string, {{first, last}} or a "
                          "[first, last] pair; " + SECTIONS_SYNTAX)
        out.append(sec)
    return tuple(out)


def resolve_sections(sections, addrs, labels, n_rows: int,
                     where: str = "points.sections") -> tuple:
    """Parsed sections -> ``((first_row, last_row), ...)`` in row order, inclusive. Refuses an
    end that is no row, an undefined label, a reversed section, or two sharing a row."""
    spans = []
    for i, sec in enumerate(sections):
        at = f"{where}[{i}] ({sec.text})"
        ends = []
        for sel in (sec.first, sec.last):
            if sel[0] == "label":
                if sel[1] not in (labels or {}):
                    raise _refuse(f"{at}: the label {sel[1]} is not defined "
                                  f"in this function")
                row = int(labels[sel[1]])
                if not 0 <= row < n_rows:
                    # A label after the last instruction names no row.
                    raise _refuse(f"{at}: the label {sel[1]} follows the "
                                  f"function's last row, so it names no row")
                ends.append(row)
            elif sel[0] == "row" and not 0 <= sel[1] < n_rows:
                raise _refuse(f"{at}: row {row_ref(sel[1])} is outside the "
                              f"function (it has {n_rows} rows, "
                              f"{rows_ref(0, n_rows - 1)})")
            else:
                ends.append(resolve_row(sel, addrs, n_rows, at))
        lo, hi = ends
        if lo > hi:
            raise _refuse(f"{at}: its first row {row_ref(lo)} comes after its "
                          f"last row {row_ref(hi)}; write it "
                          f"{row_ref(hi)}-{row_ref(lo)}")
        spans.append((lo, hi, i, sec))
    spans.sort()
    for (a_lo, a_hi, ai, a), (b_lo, b_hi, bi, b) in zip(spans, spans[1:]):
        if b_lo <= a_hi:
            raise _refuse(
                f"{where}: sections {a.text} ({rows_ref(a_lo, a_hi)}) and "
                f"{b.text} ({rows_ref(b_lo, b_hi)}) overlap at "
                f"{rows_ref(b_lo, min(a_hi, b_hi))}; sections may not share "
                f"a row", {"sections": [ai, bi]})
    return tuple((lo, hi) for lo, hi, _i, _s in spans)


def parse_opcodes(v, where: str = "points.opcodes") -> tuple:
    """``points.opcodes`` -> glob patterns in request order, no repeats (none: no filter). A
    pattern matching no producer is a plan-time note, never a refusal."""
    if v is None:
        return ()
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise _refuse(f"{where} must be a list of opcode patterns such as "
                      "[\"LDG.E.128*\", \"HMMA*\"]")
    if len(v) > MAX_OPCODE_GLOBS:
        raise _refuse(f"{where}: {len(v)} patterns; at most "
                      f"{MAX_OPCODE_GLOBS}")
    out = []
    for i, pat in enumerate(v):
        at = f"{where}[{i}]"
        if not isinstance(pat, str) or not 0 < len(pat) <= OPCODE_GLOB_MAX:
            raise _refuse(f"{at} must be a pattern of 1..{OPCODE_GLOB_MAX} "
                          f"characters (got {pat!r})")
        # nvdisasm prints widths such as LDTM.x8. The editor sends LDTM.X8.
        pat = re.sub(r"(?<=\.)x(?=[0-9*?])", "X", pat)
        bad = sorted(set(pat) - OPCODE_GLOB_CHARS)
        if bad:
            hint = (" (opcodes are upper case)"
                    if pat.upper() != pat and not set(pat.upper())
                    - OPCODE_GLOB_CHARS else "")
            raise _refuse(f"{at} {pat!r} has character(s) {bad}: a pattern "
                          f"takes A-Z, 0-9, '.', '_', '*' and '?'{hint}")
        if pat not in out:
            out.append(pat)
    return tuple(out)


def parse_opcode_rule(v, where: str = "points.opcode_rule") -> str:
    """``points.opcode_rule`` -> one of ``OPCODE_RULES``; absent is the first, "own"."""
    if v is None:
        return OPCODE_RULES[0]
    if v not in OPCODE_RULES:
        raise _refuse(f"{where} must be \"own\" (a wait matches points.opcodes on its own "
                      f"producers) or \"any\" (on any of its producers), not {v!r}")
    return v


def opcode_matches(opcode: str, patterns) -> bool:
    """Match a whole printed opcode against the upper-case globs from parse_opcodes."""
    import fnmatch
    opcode = opcode.upper()
    return any(fnmatch.fnmatchcase(opcode, p) for p in patterns)


@dataclass(frozen=True)
class Selection:
    """A parsed, validated selection. Immutable."""
    force: tuple = ()
    skip: tuple = ()
    kinds: tuple = POINT_KINDS
    classes: tuple = ()  # D2.2: () is every class
    anchors: Anchors = field(default_factory=Anchors)
    quick: bool = False
    warps: WarpFilter = field(default_factory=WarpFilter)
    quick_priority: Optional[str] = None
    sass_blocks: tuple = ()  # D2.3 SassSpans
    marks: tuple = ()  # D2.4 MarkSpecs
    opcodes: tuple = ()  # D2.3 globs
    sections: tuple = ()  # D2.5 Sections; () = the whole kernel
    opcode_rule: str = OPCODE_RULES[0]  # which producers ``opcodes`` reads (item 5)

    def is_default(self) -> bool:
        return (not self.force and not self.skip
                and tuple(self.kinds) == POINT_KINDS
                and not self.classes
                and self.anchors == Anchors() and not self.quick
                and not self.warps and self.quick_priority is None
                and not self.sass_blocks and not self.marks
                and not self.opcodes and not self.sections
                and self.opcode_rule == OPCODE_RULES[0])

    def names_rows(self) -> bool:
        """True when a selector names rows or PCs of the function (force, skip, anchor PCs,
        sass_blocks, marks or sections), which the dual copy's stage 2 cannot yet map onto
        the copy."""
        return bool(self.force or self.skip or self.anchors.pcs or self.sass_blocks
                    or self.marks or self.sections)

    def request(self) -> dict:
        """The echo: exactly a request, so a reader can repeat the run (rows stay ints, PCs hex
        strings). ``quick`` and ``warps`` sit beside ``points``; ``warps`` only when filtered."""
        out = {"force": [_raw(s) for s in self.force],
               "skip": [_raw(s) for s in self.skip],
               "kinds": list(self.kinds),
               "classes": list(self.classes),
               "anchors": self.anchors.request(),
               "quick": self.quick}
        if self.warps:
            out["warps"] = self.warps.request()
        if self.quick_priority is not None:
            out["quick_priority"] = self.quick_priority
        if self.sass_blocks:
            # Absent when none, so an older request's echo stays byte-identical.
            out["sass_blocks"] = [sp.request() for sp in self.sass_blocks]
        if self.marks:
            out["marks"] = [m.request() for m in self.marks]
        if self.opcodes:
            out["opcodes"] = list(self.opcodes)
        if self.opcodes or self.opcode_rule != OPCODE_RULES[0]:
            # With every opcodes filter, the default too, so a replay keeps its rule even if
            # the default changes.
            out["opcode_rule"] = self.opcode_rule
        if self.sections:
            out["sections"] = [sec.request() for sec in self.sections]
        return out

    def memo_echo(self) -> dict:
        """The build memo's key for this selection (memo.json_ready): the echo, and which
        sass_blocks spans the serve marked ``served``, which no request says but which
        decide the NOP workaround in the build's notes. Absent when none is,
        so the key of every request is its echo, as before."""
        out = self.request()
        served = [i for i, sp in enumerate(self.sass_blocks) if sp.served]
        if served:
            out["sass_blocks_served"] = served
        return out


def _range(v, where: str) -> tuple:
    """``[lo, hi]`` -> ``(lo, hi)``, inclusive, ``0 <= lo <= hi``."""
    if (isinstance(v, (str, bytes)) or not isinstance(v, Sequence)
            or len(v) != 2 or any(isinstance(x, bool) or not isinstance(x, int)
                                  for x in v)):
        raise _refuse(f"{where} must be [lo, hi]: two ints, an inclusive "
                      f"range (got {v!r})")
    lo, hi = int(v[0]), int(v[1])
    if lo < 0 or hi < 0:
        near_lo = max(lo, 0)
        raise _refuse(f"{where} [{lo}, {hi}]: a bound is negative; the "
                      f"nearest valid range is [{near_lo}, "
                      f"{max(hi, near_lo)}]")
    if lo > hi:
        raise _refuse(f"{where} [{lo}, {hi}]: lo is above hi; the nearest "
                      f"valid range is [{hi}, {lo}]")
    return (lo, hi)


def parse_warps(warps) -> WarpFilter:
    """Validate a request's ``warps`` (D11/D12); the driver checks ``ctas`` against the grid."""
    if warps is None:
        return WarpFilter()
    if isinstance(warps, WarpFilter):
        return warps
    if not isinstance(warps, dict):
        raise _refuse("'warps' must be an object with the keys "
                      + ", ".join(_WARPS_KEYS))
    unknown = sorted(set(warps) - set(_WARPS_KEYS))
    if unknown:
        raise _refuse(f"'warps' has unknown key(s) {unknown}; it takes "
                      + ", ".join(_WARPS_KEYS))
    sample = warps.get("warp_in_cta")
    if sample is not None and (isinstance(sample, bool)
                               or not isinstance(sample, int)
                               or not 0 <= sample <= 31):
        raise _refuse("warps.warp_in_cta must be an integer from 0 to 31; "
                      "omit it to capture every warp in a CTA")
    ctas = smids = tail = None
    if warps.get("ctas") is not None:
        ctas = _range(warps["ctas"], "warps.ctas")
    if warps.get("smids") is not None:
        smids = _range(warps["smids"], "warps.smids")
    if warps.get("tail_ctas") is not None:
        tail = _range(warps["tail_ctas"], "warps.tail_ctas")
        if ctas is None or ctas[0] != 0 or tail[0] <= ctas[1] + 1:
            raise _refuse(
                "warps.tail_ctas rides beside a warps.ctas range that "
                "starts at block 0 and ends at least one block before "
                "tail_ctas starts (the exit block's two-range slot math, "
                f"D11; got ctas {list(ctas) if ctas else None}, tail_ctas "
                f"{list(tail)})")
    counts = {}
    for key, what in (("max_warps", "how many warps store, the first to "
                                    "finish"),
                      ("early", "the first M units form the EARLY group"),
                      ("late", "the last N units form the LATE group")):
        v = warps.get(key)
        floor = 0 if key == "max_warps" else 1
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)
                              or v < floor):
            raise _refuse(f"warps.{key} must be an int >= {floor} ({what}; "
                          f"got {v!r})")
        counts[key] = v
    unit = warps.get("unit", "warp")
    if unit not in WARP_UNITS:
        raise _refuse(f"warps.unit must be one of {list(WARP_UNITS)} (what "
                      f"'early' and 'late' count; got {unit!r})")
    by = warps.get("by", "entry")
    if by not in WARP_ORDERS:
        raise _refuse(f"warps.by must be one of {list(WARP_ORDERS)} (the "
                      f"stamp that orders the warps; got {by!r})")
    if tail is not None and counts["max_warps"] is not None:
        raise _refuse("warps.tail_ctas (two ranges by launch order) cannot "
                      "combine with warps.max_warps (counted mode): the "
                      "two-range slot math takes no atomic")
    if counts["max_warps"] is not None and unit == "cta" and (
            counts["early"] is not None or counts["late"] is not None):
        raise _refuse("warps.max_warps counts warps, so its groups take "
                      "unit: warp (a CTA's warps fall out of the ring one "
                      "by one); use by: entry for whole CTAs by launch order")
    if counts["max_warps"] == 0 and counts["late"] is None:
        raise _refuse("warps.max_warps=0 stores nothing: give warps.late "
                      "(the last N warps to finish ride a ring) or a cap "
                      ">= 1")
    wr = cr = None
    if warps.get("warp_ranges") is not None:
        wr = _ranges(warps["warp_ranges"], "warps.warp_ranges")
    if warps.get("cta_ranges") is not None:
        cr = _ranges(warps["cta_ranges"], "warps.cta_ranges")
    if wr is not None or cr is not None:
        other = sorted(k for k in warps if warps[k] is not None
                       and k not in ("warp_ranges", "cta_ranges"))
        if (wr is not None and cr is not None) or other:
            raise _refuse(
                "warps.warp_ranges / warps.cta_ranges (one of them) stand "
                "alone: they cannot combine with "
                + ", ".join(other or ["each other"]))
    return WarpFilter(ctas=ctas, smids=smids, max_warps=counts["max_warps"],
                      early=counts["early"], late=counts["late"],
                      unit=unit, by=by, tail_ctas=tail, warp_in_cta=sample,
                      warp_ranges=wr, cta_ranges=cr)


def parse(points: Optional[dict], quick: bool = False,
          warps=None) -> Selection:
    """Validate ``points``, ``quick`` and ``warps``. Every bad field raises ``ktime_selection``
    naming the fix; an empty object is today's behaviour exactly."""
    if not isinstance(quick, bool):
        raise _refuse("'quick' must be true or false")
    if isinstance(points, Selection):
        if quick and not points.quick:
            points = replace(points, quick=True)
        if warps is not None:
            points = replace(points, warps=parse_warps(warps))
        return points
    wf = parse_warps(warps)
    if points is None:
        points = {}
    if not isinstance(points, dict):
        raise _refuse("'points' must be an object with the keys "
                      + ", ".join(_POINTS_KEYS))
    unknown = sorted(set(points) - set(_POINTS_KEYS))
    if unknown:
        raise _refuse(f"'points' has unknown key(s) {unknown}; it takes "
                      + ", ".join(_POINTS_KEYS))
    priority = points.get("quick_priority")
    if "quick_priority" in points and priority not in QUICK_PRIORITIES:
        raise _refuse("points.quick_priority must be start, middle or end")
    force = _selector_list(points.get("force"), "points.force")
    skip = _selector_list(points.get("skip"), "points.skip")
    both = set(force) & set(skip)
    if both:
        raise _refuse("points.force and points.skip name the same point(s) "
                      + ", ".join(sorted(_text(s) for s in both))
                      + "; pick one")
    kinds = points.get("kinds")
    if kinds is None:
        kinds_t = POINT_KINDS
    else:
        if isinstance(kinds, (str, bytes)) or not isinstance(kinds, Sequence):
            raise _refuse("points.kinds must be a list of point kinds: "
                          + ", ".join(POINT_KINDS))
        bad = [k for k in kinds if k not in POINT_KINDS]
        if bad:
            raise _refuse(f"points.kinds has unknown kind(s) {bad}; the "
                          f"kinds are " + ", ".join(POINT_KINDS))
        kinds_t = tuple(k for k in POINT_KINDS
                        if k in set(kinds) | set(ALWAYS_KINDS))
    raw_classes = points.get("classes")
    if raw_classes is None:
        classes_t: tuple = ()
    else:
        if isinstance(raw_classes, (str, bytes)) \
                or not isinstance(raw_classes, Sequence):
            raise _refuse("points.classes must be a list of point classes: "
                          + ", ".join(POINT_CLASSES))
        bad = [c for c in raw_classes if c not in POINT_CLASSES]
        if bad:
            raise _refuse(f"points.classes has unknown class(es) {bad}; the "
                          f"classes are " + ", ".join(POINT_CLASSES))
        classes_t = tuple(c for c in POINT_CLASSES if c in set(raw_classes))
    a = points.get("anchors")
    if a is None:
        a = {}
    if not isinstance(a, dict):
        raise _refuse("points.anchors must be an object with the keys "
                      + ", ".join(_ANCHOR_KEYS))
    a_unknown = sorted(set(a) - set(_ANCHOR_KEYS))
    if a_unknown:
        raise _refuse(f"points.anchors has unknown key(s) {a_unknown}; it "
                      f"takes " + ", ".join(_ANCHOR_KEYS))
    loop_exits = a.get("loop_exits", False)
    if not isinstance(loop_exits, bool):
        raise _refuse("points.anchors.loop_exits must be true or false")
    top = a.get("top_waits", 3)
    if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 64:
        raise _refuse("points.anchors.top_waits must be an int 0..64 "
                      "(how many waits ride in EVERY shard; default 3)")
    apcs = _selector_list(a.get("pcs"), "points.anchors.pcs")
    spans = parse_sass_spans(points.get("sass_blocks"))
    marks = parse_marks(points.get("marks"))
    opcodes = parse_opcodes(points.get("opcodes"))
    opcode_rule = parse_opcode_rule(points.get("opcode_rule"))
    sections = parse_sections(points.get("sections"))
    return Selection(force=force, skip=skip, kinds=kinds_t,
                     classes=classes_t,
                     anchors=Anchors(loop_exits=loop_exits, top_waits=top,
                                     pcs=apcs),
                     quick=quick, warps=wf, quick_priority=priority,
                     sass_blocks=spans, marks=marks, opcodes=opcodes,
                     sections=sections, opcode_rule=opcode_rule)


def prioritize(points, selection: Selection, n_rows: int, first_row: int = 0) -> None:
    """Rank quick captures by distance from a position in the original SASS, rows
    ``first_row..n_rows-1`` (D20: a block range's timed rows), so every budget stage prefers the
    same region. Forced points keep their priority; all-points captures ignore the policy."""
    if not selection.quick or selection.quick_priority is None:
        return
    # Twice the row coordinate represents a half-row midpoint exactly.
    last = max(first_row, n_rows - 1)
    target = {"start": 2 * first_row, "middle": first_row + last, "end": 2 * last}[
        selection.quick_priority]
    ordered = sorted(points, key=lambda p: (
        abs(2 * p.row - target), -p.rank, p.row))
    for i, p in enumerate(ordered):
        # Bounded below one so forced points always outrank; natural rank breaks ties.
        p.rank = (len(ordered) - i) / (len(ordered) + 1)
        if p.forced:
            p.rank += FORCED_RANK



def _nearest(points, row: int, n: int = 4) -> list:
    """The wait points closest to ``row``, for a refusal message."""
    waits = [p for p in points if p.kind in ("sb_wait", "mbar_wait", "bar")]
    waits.sort(key=lambda p: (abs(p.row - row), p.row))
    return [f"{p.pc} ({row_ref(p.row)}, {p.kind})" for p in waits[:n]]


def resolve_row(sel, addrs, n_rows: int, where: str) -> int:
    """A selector -> a row index, or a ``ktime_selection`` refusal."""
    if sel[0] == "row":
        if not 0 <= sel[1] < n_rows:
            raise _refuse(f"{where}: row index {sel[1]} ({row_ref(sel[1])} in the "
                          f"SASS pane) is outside the function (it has {n_rows} "
                          f"rows, #1-#{n_rows})")
        return sel[1]
    want = int(sel[1], 16)
    for i, a in enumerate(addrs):
        if a == want:
            return i
    raise _refuse(f"{where}: {sel[1]} is not an instruction row of this "
                  f"function")


def resolve_point(sel, points, addrs, n_rows: int, where: str):
    """A selector -> the discovered point at that row (the wait, when a bracket or block
    starts on the same row). Naming no point refuses with the nearest wait rows."""
    row = resolve_row(sel, addrs, n_rows, where)
    hits = [p for p in points if p.row == row]
    if hits:
        return next((p for p in hits if p.kind not in SPAN_KINDS), hits[0])
    near = _nearest(points, row)
    raise _refuse(
        f"{where}: {_text(sel)} ({row_ref(row)}) has no ktime point. The "
        f"nearest wait rows are: " + ", ".join(near or ["none"]),
        {"row": row, "nearest": near})


# Warp groups, chosen on the host from the stamps. SR_CLOCKLO is per SM: warps on one SM order
# exactly by it, across SMs not at all. SR_GLOBALTIMERLO is one ns base across SMs (32 ns
# tick, E0430). So per SM (``smids``) both orders use the SM clock; grid-wide, exit is the
# global timer and entry is that minus the warp's span over the SM clock, calibrated from
# warp pairs on one SM at least ten ticks apart, else the nominal clock (and said so).

# Ns between two exit times before their delta calibrates the clock (~30 cy jitter < 2 %).
_CAL_MIN_NS = 1000


def _unwrap(vals: dict) -> dict:
    """u32 stamps -> signed offsets around their median, so order survives a wrap."""
    if not vals:
        return {}
    s = sorted(vals.values())
    ref = s[len(s) // 2]
    out = {}
    for k, v in vals.items():
        d = (int(v) - int(ref)) & 0xFFFFFFFF
        out[k] = d - (1 << 32) if d >= (1 << 31) else d
    return out


def _median(v: list):
    v = sorted(v)
    n = len(v)
    if not n:
        return None
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def calibrate_ghz(rows: list, arch: str, measured=None,
                  measured_how=None) -> dict:
    """The SM clock in GHz for the grid-wide entry estimate. -> {"ghz", "source",
    "ghz_observed", "pairs"}. Uses ``measured`` (the run's ``summary.clock_ghz.body``) when
    given, else the arch's nominal (E0415: no ramp or throttle in kernels). The observed
    ratio (median delta cycles / delta ns over same-SM warps a microsecond or more apart) is
    reported beside it, and used only for an arch with no nominal."""
    by_sm: dict = {}
    for r in rows:
        if r.get("exit_ns") is None or r.get("exit_clk") is None:
            continue
        by_sm.setdefault(r["smid"], []).append(r)
    ratios = []
    for group in by_sm.values():
        if len(group) < 2:
            continue
        ns = _unwrap({id(r): r["exit_ns"] for r in group})
        clk = _unwrap({id(r): r["exit_clk"] for r in group})
        order = sorted(group, key=lambda r: ns[id(r)])
        # Every warp against the SM's first exit: adjacent pairs alone miss a dense stream.
        a = order[0]
        for b in order[1:]:
            dn = ns[id(b)] - ns[id(a)]
            if dn >= max(_CAL_MIN_NS, 8 * globaltimer_tick_ns(arch)):
                ratios.append((clk[id(b)] - clk[id(a)]) / dn)
    ratios = [x for x in ratios if x > 0]
    observed = round(_median(ratios), 4) if ratios else None
    nominal = SM_GHZ_NOMINAL.get(arch)
    if measured:
        return {"ghz": measured,
                "source": ("summary.clock_ghz.body ("
                           + ("the nominal; the exit block's pairs are "
                              "summary.clock_ghz.mean"
                              if ("nominal" in str(measured_how)
                                  if measured_how is not None
                                  else nominal is not None
                                  and measured == nominal)
                              else "measured; summary.clock_ghz.body_source "
                                   "says from which pairs")
                           + ")"),
                "ghz_observed": observed, "pairs": len(ratios),
                "ghz_nominal": nominal}
    if nominal is not None:
        return {"ghz": nominal, "source": "nominal (measured, "
                "E0415)", "ghz_observed": observed, "pairs": len(ratios)}
    return {"ghz": observed, "source": ("observed from this launch"
                                        if observed else "none"),
            "ghz_observed": observed, "pairs": len(ratios)}


def warp_keys(rows: list, per_sm: bool, arch: str, measured=None,
              measured_how=None) -> tuple:
    """-> ``({warp: (entry_key, exit_key)}, time_base)`` from ``{warp, smid, entry_clk,
    exit_clk, exit_ns, total}`` rows. Keys compare only inside one domain (SM or grid)."""
    keys = {}
    if per_sm:
        by_sm: dict = {}
        for r in rows:
            if r.get("entry_clk") is not None:
                by_sm.setdefault(r["smid"], []).append(r)
        for group in by_sm.values():
            ent = _unwrap({r["warp"]: r["entry_clk"] for r in group})
            for r in group:
                e = ent[r["warp"]]
                x = e + r["total"] if r.get("total") is not None else None
                keys[r["warp"]] = (e, x)
        return keys, {"kind": "SR_CLOCKLO per SM", "unit": "cycles"}
    cal = calibrate_ghz(rows, arch, measured, measured_how)
    ghz = cal["ghz"]
    have = [r for r in rows if r.get("exit_ns") is not None]
    ns = _unwrap({r["warp"]: r["exit_ns"] for r in have})
    for r in have:
        x = ns[r["warp"]]
        e = (x - r["total"] / ghz
             if (r.get("total") is not None and ghz) else None)
        keys[r["warp"]] = (e, x)
    return keys, {"kind": "SR_GLOBALTIMERLO at the exit block",
                  "unit": "ns", "tick_ns": globaltimer_tick_ns(arch),
                  "entry": "exit time - span / GHz", **cal}


def choose_groups(wf: WarpFilter, rows: list, arch: str,
                  measured_ghz=None, measured_how=None) -> tuple:
    """The early and late groups over the captured rows (``ctas``/``smids`` already applied).
    -> ``({warp: "early" | "late" | "both"}, info)``, ``info`` naming what was chosen, the
    time base and per-domain counts."""
    if wf.smids is not None:
        rows = [r for r in rows if wf.smids[0] <= r["smid"] <= wf.smids[1]]
    if wf.ctas is not None:
        rows = [r for r in rows
                if wf.ctas[0] <= r["cta"] <= wf.ctas[1]
                or (wf.tail_ctas is not None
                    and wf.tail_ctas[0] <= r["cta"] <= wf.tail_ctas[1])]
    # Order: counted mode by the atomic's finish rank (D11), ``launch`` by linear id, else by
    # the stamps (a counted build without rank words falls back to exit stamps).
    by_rank = wf.counted and any(r.get("rank") is not None for r in rows)
    ranked = by_rank or wf.by == "launch"
    if ranked:
        keys, time_base = {}, {"order": "rank" if by_rank else "launch"}
    else:
        keys, time_base = warp_keys(rows, wf.per_sm, arch, measured_ghz,
                                    measured_how)
    by_warp = {r["warp"]: r for r in rows}
    domains: dict = {}
    for r in rows:
        if not ranked and r["warp"] not in keys:
            continue
        if by_rank and r.get("rank") is None:
            continue
        domains.setdefault(r["smid"] if wf.per_sm else None, []).append(r)
    # Every captured warp of a CTA, keyed or not: a chosen CTA takes them all.
    cta_warps: dict = {}
    for r in rows:
        cta_warps.setdefault(r["cta"], []).append(r["warp"])
    group_of: dict = {}
    dom_info = []
    for dom, members in sorted(domains.items(), key=lambda kv: (kv[0] is None,
                                                                 kv[0])):
        # A unit is a warp, or a CTA from its first warp's start to its last warp's end.
        units: dict = {}
        for r in members:
            uid = r["cta"] if wf.unit == "cta" else r["warp"]
            if by_rank:
                k = r["rank"]
            elif wf.by == "launch":
                k = uid
            else:
                e, x = keys[r["warp"]]
                k = e if wf.by == "entry" else x
            if k is None:
                continue
            cur = units.get(uid)
            if cur is None:
                units[uid] = [k, (cta_warps[uid] if wf.unit == "cta"
                                  else [r["warp"]])]
            else:
                cur[0] = min(cur[0], k) if wf.by == "entry" else max(cur[0], k)
        order = sorted(units, key=lambda u: (units[u][0], u))
        early = order[:wf.early] if wf.early else []
        late = order[-wf.late:] if wf.late else []
        for u in early:
            for w in units[u][1]:
                group_of[w] = "early"
        for u in late:
            for w in units[u][1]:
                group_of[w] = "both" if group_of.get(w) == "early" else "late"
        # Ties: units the clock cannot tell from the boundary unit (same cycle, or same 32 ns
        # tick). A wave's CTAs start within ~100 ns, so its first M is a tie the id breaks.
        rec = {"smid": dom, "units": len(order),
               "early": len(early), "late": len(late)}
        if ranked:
            dom_info.append(rec)  # ranks and ids never tie
            continue
        if early and len(order) > len(early):
            edge = units[early[-1]][0]
            rec["early_ties"] = sum(1 for u in order[len(early):]
                                    if units[u][0] <= edge)
        if late and len(order) > len(late):
            edge = units[late[0]][0]
            rec["late_ties"] = sum(1 for u in order[:len(order) - len(late)]
                                   if units[u][0] >= edge)
        dom_info.append(rec)

    def side(tag: str) -> dict:
        ws = sorted(w for w, g in group_of.items() if g in (tag, "both"))
        return {"warps": ws,
                "ctas": sorted({by_warp[w]["cta"] for w in ws}),
                "smids": sorted({by_warp[w]["smid"] for w in ws})}
    ties = {tag: sum(d.get(f"{tag}_ties", 0) for d in dom_info)
            for tag in ("early", "late")}
    notes = []
    for tag, n in ties.items():
        if n:
            notes.append(
                f"{tag} group: {n} more {wf.unit}(s) "
                f"{'start' if wf.by == 'entry' else 'finish'} in the same "
                + ("cycle" if wf.per_sm else
                   f"{globaltimer_tick_ns(arch)} ns tick")
                + f" as the group's boundary; the order among them is a "
                f"tie the {wf.unit} id broke, not an order the hardware "
                f"gave"
                + ("" if wf.per_sm else
                   ". Use smids for an exact per-SM order"
                   + (", or by: exit" if wf.by == "entry" else "")))
    info = {"mode": "captured", "unit": wf.unit, "by": wf.by,
            "per_sm": wf.per_sm, "time_base": time_base,
            "domains": dom_info, "ties": ties, "notes": notes,
            "early": side("early") if wf.early else None,
            "late": side("late") if wf.late else None}
    return group_of, info
