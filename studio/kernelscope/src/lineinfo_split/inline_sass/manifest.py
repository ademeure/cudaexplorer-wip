"""The ``lineinfo-split/inline_sass@1`` manifest (docs/INLINE_SASS_CONTRACT.md §3.4): per ``__sass__``
block, the marker offsets, binder roles and widths, and the body. Dependency-free: the rewriter, the matcher
and the serve all import it."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from . import arrays as _arrays
from .syntax import DIRECTIVE_KINDS, BLOCK_SCHED_MODES, canonical_mode, line_span, mark_name_why

SCHEMA = "lineinfo-split/inline_sass@1"
# 2: each out/inout load carries the lane guard
# 3: the guard is tested once in C, and an out starts at 0 rather than at the lane mask
REWRITER_VERSION = 3
# 4: the manifest holds an array binder (docs/INLINE_SASS.md §26), whose markers fill numbered slots. Only such a
# manifest carries 4: code that knows only 3 would read an array binder as a scalar, so it must refuse the
# manifest, and every manifest without one stays byte-identical at 3
ARRAY_REWRITER_VERSION = 4
# 5: a block holds preprocessor conditionals (docs/INLINE_SASS.md §27). Code that knows only 4 would bind the rows of
# every branch, so it must refuse the manifest; one without a conditional stays byte-identical at 3 or 4
CONDITIONAL_REWRITER_VERSION = 5
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ROLES = ("in", "out", "inout")
WIDTHS = (32, 64, 128, 256)


#: marker slots an array binder reserves per marker kind, the rewriter's and the matcher's one number
ARRAY_SLOTS = _arrays.SLOTS


@dataclass
class Marker:
    kind: str          # "store" (in/inout), "load" (inout/out), "echo" (out)
    off: int           # shared-memory offset, unique per manifest, 1 mod 4; an array's first slot
    part: int = 0      # the 128-bit half of a 256-bit binder

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "off": self.off, "part": self.part}

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Marker":
        return cls(kind=str(d["kind"]), off=int(d["off"]), part=int(d.get("part", 0)))


@dataclass
class Binder:
    name: str
    role: str                              # in | out | inout
    width: Optional[int] = None            # asserted, or None: learned per instance
    declared: bool = False                 # the binder declares the variable (name = expr)
    expr: Optional[str] = None
    markers: List[Marker] = field(default_factory=list)
    # where the binder's text starts in the original file, which gets its glue (§13); col is display only
    line: Optional[int] = None
    col: Optional[int] = None
    # an array binder (docs/INLINE_SASS.md §26): {"length": text or None, "align128": bool}. Each of its
    # markers is the first of ARRAY_SLOTS offsets; `width` is the element's. Absent from the JSON otherwise
    array: Optional[Dict[str, Any]] = None

    def to_json(self) -> Dict[str, Any]:
        out = {"name": self.name, "role": self.role, "width": self.width,
               "declared": self.declared, "expr": self.expr,
               "line": self.line, "col": self.col,
               "markers": [m.to_json() for m in self.markers]}
        if self.array is not None:
            out["array"] = dict(self.array)
        return out

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Binder":
        return cls(name=str(d["name"]), role=str(d["role"]),
                   width=(None if d.get("width") is None else int(d["width"])),
                   declared=bool(d.get("declared", False)), expr=d.get("expr"),
                   line=(None if d.get("line") is None else int(d["line"])),
                   col=(None if d.get("col") is None else int(d["col"])),
                   markers=[Marker.from_json(m) for m in d.get("markers", [])],
                   array=(None if d.get("array") is None else dict(d["array"])))

    def offsets(self) -> List[Tuple[int, str, int]]:
        """Every offset the binder's markers own, as ``(offset, kind, part)``: an array's every slot, its
        slot number as the part."""
        if self.array is None:
            return [(m.off, m.kind, m.part) for m in self.markers]
        return [(m.off + 4 * s, m.kind, s) for m in self.markers for s in range(ARRAY_SLOTS)]


@dataclass
class BodyRow:
    line: int          # physical line in the original file
    text: str          # as written, span and comments included

    def to_json(self) -> Dict[str, Any]:
        return {"line": self.line, "text": self.text}

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "BodyRow":
        return cls(line=int(d["line"]), text=str(d["text"]))


@dataclass
class Segment:
    """The rows from line ``first`` to ``last``, between two preprocessor directives that govern them
    (conditionals.py): the segment's marker stores to ``off`` in a compile that dropped them and to ``off + 4`` in
    one that kept them."""
    first: int
    last: int
    off: int = 0

    @property
    def name(self) -> str:
        """What a refusal calls it, which no binder can be named: it holds a space."""
        return line_span(self.first, self.last)

    def to_json(self) -> Dict[str, Any]:
        return {"first": self.first, "last": self.last, "off": self.off}

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Segment":
        return cls(first=int(d["first"]), last=int(d["last"]), off=int(d["off"]))


@dataclass
class Block:
    id: int
    prefix: str                            # "__is<id>_"
    line: int                              # the __sass__ token's line
    end_line: int                          # the closing '}', where the write-back calls sit
    col: int
    brace_line: Optional[int] = None  # the body '{': synthesized glue rows' anchor; None means `line`
    options: Dict[str, Any] = field(default_factory=lambda: {"sched": None, "fence": False})
    binders: List[Binder] = field(default_factory=list)
    id_marker: Dict[str, int] = field(default_factory=dict)   # {"off": N}
    body: List[BodyRow] = field(default_factory=list)
    # where the rewriter placed its lambdas (each binder's own on its line, the shared 256-bit ones on
    # free body lines) and the marker loop ({"lambdas": [lines], "loop": line}), which the matcher's
    # lineinfo check reads; None is the legacy layout, so an old manifest keeps matching its cubin
    glue_lines: Optional[Dict[str, Any]] = None
    # the no-SASS reference clause (§14): else line, brace lines and the raw body, so the reference twin
    # needs no re-parse
    ref: Optional[Dict[str, Any]] = None
    # Timeline directives in written order (KTIME_PLAN D2.4); absent from the JSON when empty
    marks: List[Dict[str, Any]] = field(default_factory=list)
    # the rewriter guards each out/inout load with the lane predicate, and the matcher then requires
    # it; False is the legacy glue, which hand-built manifests in tests still describe. Absent when False
    lane_guard: bool = False
    # a #line directive or a GNU line marker renumbers the block's lines or credits them to another file, so the
    # cubin's line table numbers them otherwise than this manifest does (the matcher then trusts only a line
    # translation to place the block). Absent when False
    line_directive: bool = False
    # the physical line of the nearest #line directive or GNU line marker above the block, when that one lies
    # inside a conditional region (#if, #ifdef, #ifndef, #elif or #else). Whether the preprocessor keeps it
    # depends on a condition the rewriter does not evaluate, so the matcher places the block by no numbering
    # (and line_directive is set too). Absent when None, as when a directive outside any conditional region
    # comes between them
    conditional_line_directive: Optional[int] = None
    # the body's preprocessor directives as (line, text), and the segments of ``body`` they govern: a match tells
    # which of them a compiled instance kept, and conditionals.live_block drops the rest. Absent from the JSON when
    # the body has none
    directives: List[Tuple[int, str]] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.brace_line is None:
            self.brace_line = self.line

    @property
    def close_line(self) -> int:
        """Contract §13's name for ``end_line``."""
        return self.end_line

    def to_json(self) -> Dict[str, Any]:
        out = {"id": self.id, "prefix": self.prefix, "line": self.line,
               "end_line": self.end_line, "col": self.col,
               "brace_line": self.brace_line, "close_line": self.close_line,
               "options": dict(self.options),
               "binders": [b.to_json() for b in self.binders],
               "id_marker": dict(self.id_marker),
               "body": [r.to_json() for r in self.body]}
        if self.glue_lines is not None:
            out["glue_lines"] = dict(self.glue_lines)
        if self.ref is not None:
            out["ref"] = dict(self.ref)
        if self.marks:
            out["marks"] = [dict(m) for m in self.marks]
        if self.lane_guard:
            out["lane_guard"] = True
        if self.line_directive:
            out["line_directive"] = True
        if self.conditional_line_directive is not None:
            out["conditional_line_directive"] = self.conditional_line_directive
        if self.directives:
            out["directives"] = [list(d) for d in self.directives]
            out["segments"] = [s.to_json() for s in self.segments]
        return out

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Block":
        end_line = int(d.get("end_line", d["line"]))
        if d.get("close_line") is not None and int(d["close_line"]) != end_line:
            raise ValueError(
                f"inline_sass manifest: block {d.get('id')}: close_line {d['close_line']} "
                f"!= end_line {end_line} (they name the same physical line)")
        return cls(id=int(d["id"]), prefix=str(d["prefix"]), line=int(d["line"]),
                   end_line=end_line, col=int(d.get("col", 0)),
                   brace_line=(None if d.get("brace_line") is None else int(d["brace_line"])),
                   options=_read_options(d.get("options")),
                   binders=[Binder.from_json(b) for b in d.get("binders", [])],
                   id_marker=dict(d.get("id_marker") or {}),
                   body=[BodyRow.from_json(r) for r in d.get("body", [])],
                   glue_lines=(None if d.get("glue_lines") is None
                               else dict(d["glue_lines"])),
                   ref=(None if d.get("ref") is None else dict(d["ref"])),
                   marks=[dict(m) for m in (d.get("marks") or [])],
                   lane_guard=bool(d.get("lane_guard", False)),
                   line_directive=bool(d.get("line_directive", False)),
                   conditional_line_directive=(None if d.get("conditional_line_directive") is None
                                               else int(d["conditional_line_directive"])),
                   directives=[(int(line), str(text)) for line, text in d.get("directives") or []],
                   segments=[Segment.from_json(s) for s in d.get("segments") or []])

    def binder(self, name: str) -> Optional[Binder]:
        for b in self.binders:
            if b.name == name:
                return b
        return None

    def lambda_lines(self) -> Tuple[int, ...]:
        """Lines the marker lambdas sit on (default: the block's first line)."""
        gl = self.glue_lines or {}
        lam = gl.get("lambdas")
        return tuple(int(x) for x in lam) if lam else (int(self.line),)

    def loop_line(self) -> int:
        """The marker do-while's line, where the id marker is attributed (default: the body '{')."""
        gl = self.glue_lines or {}
        return int(gl.get("loop", self.brace_line))

    def all_offsets(self) -> List[int]:
        """Every marker offset of this block, id marker first; an array binder's reserved slots excluded,
        since its length decides which it fills (:meth:`expected_offsets`)."""
        out: List[int] = []
        if "off" in self.id_marker:
            out.append(int(self.id_marker["off"]))
        for b in self.binders:
            if b.array is None:
                out.extend(m.off for m in b.markers)
        return out

    def array_slot_groups(self, found) -> List[List[int]]:
        """For each array binder and each slot that any of its markers filled in ``found``, the offsets of every
        marker kind at that slot: an element with one marker missing then misses it, as a scalar would."""
        have = set(found)
        groups: List[List[int]] = []
        for b in self.binders:
            if b.array is None:
                continue
            filled = sorted({slot for off, _k, slot in b.offsets() if off in have})
            groups.extend([m.off + 4 * slot for m in b.markers] for slot in filled)
        return groups

    def expected_offsets(self, found) -> List[int]:
        """The offsets one complete instance holds, given the block's offsets ``found`` in it: every fixed one,
        and each filled array slot's every marker (arrays.shape_of_slots then judges the slots). A segment's are
        apart (region._dropped_lines): two instances in one function may keep different rows."""
        out = self.all_offsets()
        out.extend(sorted(o for g in self.array_slot_groups(found) for o in g))
        return out


@dataclass
class Manifest:
    file: str = "<src>"
    source_sha256: str = ""
    marked_sha256: str = ""
    counter_base: int = 0
    next_counter: int = 0
    blocks: List[Block] = field(default_factory=list)
    schema: str = SCHEMA
    rewriter_version: int = REWRITER_VERSION
    # the built cubin A's sha, stamped after the compile; when set, the matcher refuses another (§9)
    cubin_sha256: str = ""

    def to_json(self) -> Dict[str, Any]:
        out = {"schema": self.schema, "rewriter_version": self.rewriter_version,
               "file": self.file, "source_sha256": self.source_sha256,
               "marked_sha256": self.marked_sha256, "counter_base": self.counter_base,
               "next_counter": self.next_counter,
               "blocks": [b.to_json() for b in self.blocks]}
        if self.cubin_sha256:
            out["cubin_sha256"] = self.cubin_sha256
        return out

    def dumps(self) -> str:
        return json.dumps(self.to_json(), indent=1, sort_keys=False)

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Manifest":
        schema = str(d.get("schema", ""))
        if schema != SCHEMA:
            raise ValueError(f"inline_sass manifest: schema {schema!r} is not {SCHEMA!r}")
        m = cls(file=str(d.get("file", "<src>")), source_sha256=str(d.get("source_sha256", "")),
                marked_sha256=str(d.get("marked_sha256", "")),
                counter_base=int(d.get("counter_base", 0)), next_counter=int(d.get("next_counter", 0)),
                blocks=[Block.from_json(b) for b in d.get("blocks", [])],
                rewriter_version=int(d.get("rewriter_version", REWRITER_VERSION)),
                cubin_sha256=str(d.get("cubin_sha256", "")))
        m.validate()
        return m

    @classmethod
    def loads(cls, text: str) -> "Manifest":
        return cls.from_json(json.loads(text))

    def block(self, block_id: int) -> Optional[Block]:
        for b in self.blocks:
            if b.id == block_id:
                return b
        return None

    def offset_index(self) -> Dict[int, Tuple[int, Optional[str], str, int]]:
        """offset -> (block_id, binder_name or None for the id marker, kind, part)."""
        idx: Dict[int, Tuple[int, Optional[str], str, int]] = {}
        for b in self.blocks:
            if "off" in b.id_marker:
                idx[int(b.id_marker["off"])] = (b.id, None, "id", 0)
            for v in b.binders:
                for off, kind, part in v.offsets():
                    idx[off] = (b.id, v.name, kind, part)
            for s in b.segments:
                idx[s.off] = (b.id, s.name, "segment", 0)
                idx[s.off + 4] = (b.id, s.name, "segment", 1)
        return idx

    def version_of_content(self) -> int:
        """The rewriter_version this tree writes for these blocks: CONDITIONAL_REWRITER_VERSION when any body holds a
        preprocessor directive, else ARRAY_REWRITER_VERSION when any binder is an array, else REWRITER_VERSION."""
        if any(b.directives for b in self.blocks):
            return CONDITIONAL_REWRITER_VERSION
        has_array = any(v.array is not None for b in self.blocks for v in b.binders)
        return ARRAY_REWRITER_VERSION if has_array else REWRITER_VERSION

    def validate(self) -> None:
        """Structural checks, fail closed: the manifest steers matching and replacement. Offsets must be
        positive (a negative one is also 1 mod 4 in Python), and each binder's markers exactly its role's
        and width's multiset."""
        if self.rewriter_version != self.version_of_content():
            raise ValueError(
                f"inline_sass manifest: rewriter_version {self.rewriter_version!r} does not match "
                f"this tree's rewriter ({self.version_of_content()}); the marker shape may differ. "
                f"Rebuild the source: build it again (the MCP tool propose_version, or POST /api/recompile), "
                f"or in Python regenerate the manifest with rewrite_source() from this tree")
        if not isinstance(self.cubin_sha256, str) or (
                self.cubin_sha256 and not _SHA256_RE.match(self.cubin_sha256)):
            raise ValueError(
                f"inline_sass manifest: cubin_sha256 {self.cubin_sha256!r} is not \"\" or 64 hex chars")
        seen: Dict[int, str] = {}
        ids = set()
        for b in self.blocks:
            if not _int_ge(b.id, 0):
                raise ValueError(f"inline_sass manifest: block id {b.id!r} is not an int >= 0")
            if b.id in ids:
                raise ValueError(f"inline_sass manifest: duplicate block id {b.id}")
            ids.add(b.id)
            _check_block_lines(b)
            _check_offsets(b, seen)
            names: Set[str] = set()
            for v in b.binders:
                _check_binder(b, v, names)
            for r in b.body:
                if not _int_ge(r.line, 1):
                    raise ValueError(f"inline_sass manifest: block {b.id} body line {r.line!r} "
                                     f"is not an int >= 1")
            _check_glue_ref_marks(b)
            _check_segments(b)
            _check_options(b)


def _check_block_lines(b: Block) -> None:
    if b.prefix != f"__is{b.id}_":
        raise ValueError(f"inline_sass manifest: block {b.id} prefix {b.prefix!r} "
                         f"is not '__is{b.id}_'")
    for what, val in (("line", b.line), ("end_line", b.end_line),
                      ("brace_line", b.brace_line)):
        if not _int_ge(val, 1):
            raise ValueError(f"inline_sass manifest: block {b.id} {what} {val!r} "
                             f"is not an int >= 1")
    if b.end_line < b.line:
        raise ValueError(f"inline_sass manifest: block {b.id} end_line {b.end_line} "
                         f"is before line {b.line}")
    if not (b.line <= b.brace_line <= b.end_line):
        raise ValueError(f"inline_sass manifest: block {b.id} brace_line "
                         f"{b.brace_line} is outside [line {b.line}, end_line {b.end_line}]")
    if not _int_ge(b.col, 0):
        raise ValueError(f"inline_sass manifest: block {b.id} col {b.col!r} is not an int >= 0")


def _check_offsets(b: Block, seen: Dict[int, str]) -> None:
    """Every marker offset positive, 1 mod 4, and unique across the manifest (``seen``)."""
    if "off" not in b.id_marker:
        raise ValueError(f"inline_sass manifest: block {b.id} has no id marker")
    offs = [(b.id_marker["off"], f"block {b.id} id")] + [
        (off, f"block {b.id} binder {v.name} {kind}[{part}]")
        for v in b.binders for off, kind, part in v.offsets()] + [
        (off, f"block {b.id} segment {s.name}") for s in b.segments for off in (s.off, s.off + 4)]
    for off, who in offs:
        if not _int_ge(off, 1):
            raise ValueError(f"inline_sass manifest: offset {off!r} ({who}) is not an int > 0")
        if off % 4 != 1:
            raise ValueError(f"inline_sass manifest: offset {off} ({who}) is not 1 mod 4")
        if off in seen:
            raise ValueError(f"inline_sass manifest: offset {off} used twice ({seen[off]} and {who})")
        seen[off] = who


def _check_binder(b: Block, v: Binder, names: Set[str]) -> None:
    if v.role not in ROLES:
        raise ValueError(f"inline_sass manifest: block {b.id} binder {v.name}: role {v.role!r}")
    if v.width is not None and v.width not in WIDTHS:
        raise ValueError(f"inline_sass manifest: block {b.id} binder {v.name}: width {v.width}")
    if v.name in names:
        raise ValueError(f"inline_sass manifest: block {b.id}: binder {v.name!r} declared twice")
    names.add(v.name)
    # §13: the binder text sits between the __sass__ line and the body '{'
    if v.line is not None:
        if not isinstance(v.line, int) or isinstance(v.line, bool) \
                or not (b.line <= v.line <= b.brace_line):
            raise ValueError(
                f"inline_sass manifest: block {b.id} binder {v.name}: line {v.line!r} "
                f"is outside [block line {b.line}, brace_line {b.brace_line}]")
    if v.col is not None and not _int_ge(v.col, 1):
        raise ValueError(f"inline_sass manifest: block {b.id} binder {v.name}: "
                         f"col {v.col!r} is not an int >= 1")
    if v.array is not None:
        a = v.array
        if not isinstance(a, dict) or set(a) != {"length", "align128"} \
                or not (a["length"] is None or isinstance(a["length"], str)) or not isinstance(a["align128"], bool):
            raise ValueError(f"inline_sass manifest: block {b.id} binder {v.name}: array {a!r} is not "
                             "{\"length\": text or null, \"align128\": bool}")
        if v.width == 256:
            raise ValueError(f"inline_sass manifest: block {b.id} binder {v.name}: an array element is 32, 64 "
                             "or 128 bits, not 256")
    # a duplicate, missing or orphaned part all show as a multiset mismatch
    parts = (0, 1) if v.width == 256 else (0,)
    kinds = {"in": ("store",), "out": ("load", "echo"), "inout": ("store", "load")}[v.role]
    want = sorted((k, p) for k in kinds for p in parts)
    got = sorted((m.kind, m.part) for m in v.markers)
    if got != want:
        raise ValueError(
            f"inline_sass manifest: block {b.id} binder {v.name} ({v.role}, width {v.width}): markers "
            f"{got} != required {want} (one marker per kind per 128-bit part; parts (0, 1) only for 256)")


def _check_segments(b: Block) -> None:
    """Segments lie inside the body, in order and apart, so a row is in at most one; and only under a directive."""
    at = b.brace_line
    for s in b.segments:
        if not (at < s.first <= s.last < b.end_line):
            raise ValueError(f"inline_sass manifest: block {b.id} segment {s.name} is not below line {at} and above "
                             f"the block's end_line {b.end_line}")
        at = s.last
    if b.segments and not b.directives:
        raise ValueError(f"inline_sass manifest: block {b.id} has segments and no directive")


def _check_glue_ref_marks(b: Block) -> None:
    if b.glue_lines is not None:
        if not isinstance(b.glue_lines, dict) or \
                set(b.glue_lines) - {"lambdas", "loop"}:
            raise ValueError(
                f"inline_sass manifest: block {b.id} glue_lines {b.glue_lines!r} "
                "is not an object with keys from ('lambdas', 'loop')")
        lam = b.glue_lines.get("lambdas", [])
        lp = b.glue_lines.get("loop", b.brace_line)
        for what, val in [("loop", lp)] + [("lambdas", x) for x in
                                           (lam if isinstance(lam, list) else [lam])]:
            if not isinstance(val, int) or isinstance(val, bool) \
                    or not (b.line <= val <= b.end_line):
                raise ValueError(
                    f"inline_sass manifest: block {b.id} glue_lines {what} {val!r} "
                    f"is not an int inside [line {b.line}, end_line {b.end_line}]")
        if not isinstance(lam, list):
            raise ValueError(f"inline_sass manifest: block {b.id} glue_lines lambdas {lam!r} is not a list")
    if b.ref is not None:
        if not isinstance(b.ref, dict) or set(b.ref) != {
                "line", "brace_line", "end_line", "body"}:
            raise ValueError(
                f"inline_sass manifest: block {b.id} ref {b.ref!r} is not an object "
                "with exactly the keys ('line', 'brace_line', 'end_line', 'body')")
        for what in ("line", "brace_line", "end_line"):
            val = b.ref[what]
            if not _int_ge(val, 1):
                raise ValueError(f"inline_sass manifest: block {b.id} ref {what} {val!r} is not an int >= 1")
        if not (b.end_line <= b.ref["line"] <= b.ref["brace_line"]
                <= b.ref["end_line"]):
            raise ValueError(
                f"inline_sass manifest: block {b.id} ref lines ({b.ref['line']}, {b.ref['brace_line']}, "
                f"{b.ref['end_line']}) are not ordered after the block's end_line {b.end_line}")
        if not isinstance(b.ref["body"], str):
            raise ValueError(f"inline_sass manifest: block {b.id} ref body is not a string")
    for mk in b.marks:
        if not isinstance(mk, dict) or set(mk) != {"kind", "name", "line"} \
                or mk.get("kind") not in DIRECTIVE_KINDS \
                or mark_name_why(mk.get("name")) is not None \
                or not isinstance(mk.get("line"), int) \
                or isinstance(mk.get("line"), bool) \
                or not (b.brace_line <= mk["line"] <= b.end_line):
            raise ValueError(
                f"inline_sass manifest: block {b.id} mark {mk!r} is not "
                "{kind: mark|begin|end, name, line} with the line inside "
                f"the block's body [{b.brace_line}, {b.end_line}]")


def _read_options(options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A stored block's options, its sched in today's spelling: a manifest stored before the presets says
    sched(exact_safe), which reads back as nvidia_mimicry with the old name kept as ``sched_spelled``."""
    out = dict(options or {"sched": None, "fence": False})
    sched = out.get("sched")
    new = canonical_mode(sched)
    if sched is not None and new != sched:
        out["sched"] = new
        out.setdefault("sched_spelled", sched)
    return out


def _check_options(b: Block) -> None:
    if not isinstance(b.options, dict):
        raise ValueError(f"inline_sass manifest: block {b.id} options is not an object")
    sched = b.options.get("sched")
    if sched is not None and sched not in BLOCK_SCHED_MODES:
        raise ValueError(f"inline_sass manifest: block {b.id}: sched {sched!r} not in {BLOCK_SCHED_MODES}")
    spelled = b.options.get("sched_spelled")
    if spelled is not None and canonical_mode(spelled) != sched:
        raise ValueError(f"inline_sass manifest: block {b.id}: sched_spelled {spelled!r} does not name "
                         f"sched {sched!r}")
    fence = b.options.get("fence", False)
    if not isinstance(fence, bool):
        raise ValueError(f"inline_sass manifest: block {b.id}: fence {fence!r} is not a bool "
                         f"(JSON true/false; the string 'false' is truthy and would flip it)")
    # raw words (INLINE_SASS_RAW.md R1a, R3a); absent on older blocks
    arch = b.options.get("arch")
    if arch is not None and not (isinstance(arch, str)
                                 and re.fullmatch(r"sm_\d+[a-z]?", arch)):
        raise ValueError(f"inline_sass manifest: block {b.id}: arch {arch!r} is "
                         "not a canonical arch name like sm_120a")
    forced = b.options.get("force", False)
    if not isinstance(forced, bool):
        raise ValueError(f"inline_sass manifest: block {b.id}: force {forced!r} "
                         "is not a bool")
    unguarded = b.options.get("no_ldgsts_guard", False)
    if not isinstance(unguarded, bool):
        raise ValueError(f"inline_sass manifest: block {b.id}: no_ldgsts_guard "
                         f"{unguarded!r} is not a bool")
    auto_reuse = b.options.get("auto_reuse", False)
    if not isinstance(auto_reuse, bool):
        raise ValueError(f"inline_sass manifest: block {b.id}: auto_reuse {auto_reuse!r} is not a bool")
    clob = b.options.get("clobber")
    if clob is not None and not (
            isinstance(clob, list) and clob and all(
                isinstance(u, str) and re.fullmatch(r"(?:UR|R|UP|P)\d+", u)
                for u in clob)):
        raise ValueError(f"inline_sass manifest: block {b.id}: clobber {clob!r} "
                         "is not a non-empty list of register names")
    # the timing rows' binder (cycles.py): a 32-bit out of this block
    cyc = b.options.get("cycles")
    if cyc is not None and not any(v.name == cyc and v.role == "out" and v.width == 32 for v in b.binders):
        raise ValueError(f"inline_sass manifest: block {b.id}: cycles {cyc!r} names no 32-bit out binder")


def _int_ge(v: Any, lo: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= lo


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
