"""Array binders (docs/INLINE_SASS.md §26): ``in(v[])``, ``inout(v[N] = p)``, ``out_x128(v[])``.

The rewriter cannot know an array's length, which the compiler alone may know (``float v[N]`` with ``N`` from
a ``#define``), so it reserves :data:`SLOTS` marker offsets per marker kind and the compiled marker code fills
the ones the array needs: slot ``i`` holds element ``i``, or, in an ``_x128`` array, slot
``GROUP_SLOTS * c + g`` holds 128-bit group ``g`` of an array whose elements are ``4 << c`` bytes. The matcher
reads the length and the element width off the slots it finds (:func:`shape_of_slots`) and binds each element,
or each group, as a binder of its own (:func:`unit_names`). The body names them through :func:`resolve`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .errors import InlineSassError

#: marker slots reserved per marker kind of one array binder
SLOTS = 256
#: an array holds at most this many elements and bytes (256 registers; the register file binds first)
MAX_ELEMS = 256
MAX_BYTES = 1024
#: slots per element-width class in an _x128 array: 1,024 bytes are 64 groups
GROUP_SLOTS = 64
#: the element widths an array may have, in 32-bit units
ELEM_UNITS = (1, 2, 4)
#: the alignment suffix
ALIGN_SUFFIX = "_x128"


@dataclass(frozen=True)
class ArrayShape:
    """One instance's array: what the match learned from its slots."""
    name: str
    count: int            # elements
    elem_units: int       # 32-bit units per element: 1, 2 or 4
    align128: bool

    @property
    def groups(self) -> int:
        return self.count * self.elem_units // 4

    def unit_names(self) -> Tuple[str, ...]:
        return unit_names(self.name, self.count, self.elem_units, self.align128)


def unit_names(name: str, count: int, elem_units: int, align128: bool) -> Tuple[str, ...]:
    """The binder names an array binds as: ``v[0]`` .. ``v[N-1]``, or an _x128 array's groups ``v.q0`` .."""
    if align128:
        return tuple(f"{name}.q{g}" for g in range(count * elem_units // 4))
    return tuple(f"{name}[{i}]" for i in range(count))


def array_of(unit_name: str) -> str:
    """The array a unit binder belongs to (``v[3]`` and ``v.q1`` -> ``v``); any other name is its own."""
    return unit_name.split("[", 1)[0].split(".", 1)[0]


_INT_LITERAL_RE = re.compile(
    r"(?:0[xX](?P<hex>[0-9a-fA-F][0-9a-fA-F']*)|0[bB](?P<bin>[01][01']*)|(?P<oct>0[0-7']*)|(?P<dec>[1-9][0-9']*))"
    r"(?:[uU](?:ll|LL|l|L|z|Z)?|(?:ll|LL|l|L|z|Z)[uU]?)?")


def written_length(text: Optional[str]) -> Optional[int]:
    """The length a binder's brackets write as one C++ integer literal (``8``, ``0x10``, ``010``, ``8u``,
    ``1'024``), or None when they write anything else, a macro or an expression, which only the compile reads."""
    m = _INT_LITERAL_RE.fullmatch((text or "").strip())
    if m is None:
        return None
    for key, base in (("hex", 16), ("bin", 2), ("oct", 8), ("dec", 10)):
        if m.group(key) is not None:
            return int(m.group(key).replace("'", ""), base)
    return None


def shape_of_slots(name: str, slots: Sequence[int], *, align128: bool, elem_units: Optional[int],
                   function: str) -> ArrayShape:
    """The shape a set of filled slots spells, or a refusal. ``elem_units`` is the unaligned elements' marker
    width (the aligned ones spell theirs in the slot numbers)."""
    got = sorted(set(slots))

    def refuse(why: str) -> InlineSassError:
        return InlineSassError(
            "partial_instance",
            f"function {function}: array binder {name!r}: {why}. The rewriter's marker code fills one slot per "
            f"{'128-bit group' if align128 else 'element'}, so ptxas dropped or merged part of the array. The "
            "fix: rebuild; if it persists, report the kernel shape",
            detail={"function": function, "binder": name, "slots": got})
    if not got:
        raise refuse("no marker slot is filled")
    if align128:
        classes = {s // GROUP_SLOTS for s in got}
        if len(classes) != 1 or min(classes) >= len(ELEM_UNITS):
            raise refuse(f"its slots {got} mix element widths")
        c = classes.pop()
        groups = [s % GROUP_SLOTS for s in got]
        if groups != list(range(len(groups))):
            raise refuse(f"its 128-bit groups {groups} are not 0 to {len(groups) - 1}")
        units = ELEM_UNITS[c]
        return ArrayShape(name, len(groups) * 4 // units, units, True)
    if got != list(range(len(got))):
        raise refuse(f"its elements {got} are not 0 to {len(got) - 1}")
    if elem_units not in ELEM_UNITS:
        raise refuse(f"its element markers are {elem_units} registers wide, not 1, 2 or 4")
    return ArrayShape(name, len(got), elem_units, False)


def resolve(shape: ArrayShape, idx: Optional[int], group: Optional[str], ref_text: str,
            line: Optional[int]) -> Tuple[str, int, int]:
    """The registers ``ref_text`` names in an array: ``(unit binder, first unit in it, unit count)``. ``idx`` is
    ``$v[idx]``'s element, ``group`` an _x128 array's ``q<k>`` or ``d<k>`` (``$v.q1``). The caller then reads
    the reference's member suffix (``$v[2].y``) on those units, as on a binder of that width."""
    n, eu = shape.count, shape.elem_units
    if idx is not None:
        if not 0 <= idx < n:
            raise InlineSassError(
                "array_index",
                f"{ref_text}: {shape.name} has {n} element{'s' if n != 1 else ''}, so its index runs from 0 "
                f"to {n - 1}: write ${shape.name}[0] to ${shape.name}[{n - 1}]",
                line=line, detail={"ref": ref_text, "length": n, "index": idx})
        if not shape.align128:
            return f"{shape.name}[{idx}]", 0, eu
        per = 4 // eu
        return f"{shape.name}.q{idx // per}", (idx % per) * eu, eu
    assert group is not None and shape.align128
    size = 4 if group[0] == "q" else 2
    k = int(group[1:])
    have = n * eu // size
    if k >= have:
        names = f"${shape.name}.{group[0]}0" + (f" to ${shape.name}.{group[0]}{have - 1}" if have > 1 else "")
        raise InlineSassError(
            "array_index",
            f"{ref_text}: {shape.name} is {n * eu * 32} bits, so it has {have} {size * 32}-bit "
            f"part{'s' if have != 1 else ''}: write {names}",
            line=line, detail={"ref": ref_text, "parts": have, "index": k})
    return f"{shape.name}.q{k * size // 4}", (k * size) % 4, size


def ref_units(unit_map: Dict[str, Tuple[str, ...]], arrays: Optional[Dict[str, ArrayShape]], name: str,
              idx: Optional[int], sub, ref_text: str,
              line: Optional[int]) -> Tuple[str, Tuple[str, ...], object]:
    """``(the binder that owns the units, the units of the value a reference names, the member suffix left to
    read on them)``: for a plain binder its own name, units and ``sub``; for an array reference the element's
    units with ``sub``, or a group's with none (:func:`resolve`)."""
    shape = (arrays or {}).get(name)
    if shape is None:
        return name, unit_map[name], sub
    group = group_part(sub) if idx is None else None
    owner, first, count = resolve(shape, idx, group, ref_text, line)
    return owner, unit_map[owner][first:first + count], (None if group is not None else sub)


def group_part(sub) -> Optional[str]:
    """``sub`` (vsass.normal_part's form) when it names a 128- or 64-bit part (``q0``, ``d5``, ``q12``), which on
    an array reference without an index is one of an _x128 array's groups, else None."""
    if not isinstance(sub, str) or len(sub) < 2 or sub[0] not in "dq" or not sub[1:].isdigit():
        return None
    return sub


def describe(shapes: Sequence[ArrayShape]) -> List[Dict[str, object]]:
    """The instance report's line per array: its length, element width and alignment."""
    return [{"name": s.name, "length": s.count, "element_bits": s.elem_units * 32, "align128": s.align128,
             "binders": list(s.unit_names())} for s in shapes]
