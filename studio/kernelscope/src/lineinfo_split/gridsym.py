"""Symbolic grid dimensions: the ``num_sms`` vocabulary, in one copy."""
# Grid X may be ``"num_sms"`` or ``"N*num_sms"`` (Y and Z literal): the SM count of the GPU that
# runs it. The worker resolves it (``kernelbox.launch_plan``, the source of truth); the serve
# resolves a number from the GPU catalog for its own gates, refusing in words when unknown. The
# one pure parser of the vocabulary; ``SYMBOL`` is pinned to ``kerneltools.launch_limits.GRID_SYMBOLS``
# by a parity test (docs/LAUNCH_PLAN.md).
from __future__ import annotations

import re
from operator import index as _index
from typing import Optional, Tuple

#: the symbol; new ones go into GRID_SYMBOLS on the kernelbox side first
SYMBOL = "num_sms"

#: cap on N in ``N*num_sms`` (64 blocks per SM; resolved geometry is still range-checked)
MAX_MULT = 64

#: N's digits are bounded before int(), so a huge N refuses structurally, not with a raw ValueError
_FORM = re.compile(r"^(?:(\d{1,6})\s*\*\s*)?num_sms$")
#: the symbol as a word: "num_sms_total" is an ordinary dims name
_NAMES = re.compile(r"(?<![A-Za-z0-9_])num_sms(?![A-Za-z0-9_])")


class GridSymbolError(ValueError):
    """A grid value that names the symbol but is not a valid form."""


def _forms() -> str:
    return (f'"{SYMBOL}" or "N*{SYMBOL}" (N an int 1..{MAX_MULT}; '
            "X dimension only, Y/Z stay literal ints)")


def parse_token(tok) -> Optional[int]:
    """One dim component -> the multiplier, or None when not symbolic (word match); any other
    form naming the symbol raises :class:`GridSymbolError`."""
    if not isinstance(tok, str):
        return None
    s = tok.strip()
    if not _NAMES.search(s):
        return None
    m = _FORM.match(s)
    if not m:
        raise GridSymbolError(
            f"bad symbolic grid dim {tok!r}: accepted forms are {_forms()}")
    mult = int(m.group(1)) if m.group(1) else 1
    if not 1 <= mult <= MAX_MULT:
        raise GridSymbolError(
            f"bad symbolic grid dim {tok!r}: the multiplier must be "
            f"1..{MAX_MULT} (it scales the GPU's SM count)")
    return mult


def split(value) -> Tuple[Optional[int], object]:
    """A grid value -> ``(mult, (y, z))`` when dim X is symbolic (scalar, CSV, or a 1-3 list
    starting with the symbol), else ``(None, value)``; the symbol elsewhere or a non-int Y/Z
    raises :class:`GridSymbolError`."""
    if isinstance(value, str):
        # climb's "(num_sms, 1, 1)" is the bracketed CSV form
        from .abi import _strip_tuple_brackets
        parts = [p.strip() for p in _strip_tuple_brackets(value).split(",")]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        return None, value
    mult = parse_token(parts[0]) if parts else None
    for i, p in enumerate(parts[1:], start=1):
        if isinstance(p, str) and _NAMES.search(p):
            raise GridSymbolError(
                f"bad grid {value!r}: only dim X (the first component) may "
                f"be symbolic — accepted forms are {_forms()}")
    if mult is None:
        return None, value
    if not 1 <= len(parts) <= 3:
        raise GridSymbolError(
            f"bad grid {value!r}: expected 1-3 components, got {len(parts)}")
    rest = []
    for i, p in enumerate(parts[1:], start=1):
        # an int, __index__ integer or digit string; never a bool or float
        if isinstance(p, bool):
            raise GridSymbolError(
                f"bad grid {value!r}: component {i} must be a positive int "
                "beside a symbolic X")
        try:
            if isinstance(p, str):
                if len(p.strip()) > 10:
                    raise ValueError("too many digits")
                n = int(p.strip())
            else:
                n = _index(p)
        except (TypeError, ValueError):
            raise GridSymbolError(
                f"bad grid {value!r}: component {i} ({p!r}) must be a "
                "positive int beside a symbolic X") from None
        if n < 1:
            raise GridSymbolError(
                f"bad grid {value!r}: component {i} must be >= 1")
        rest.append(n)
    rest += [1] * (2 - len(rest))
    return mult, (rest[0], rest[1])


def wire(mult: int) -> str:
    """The canonical worker-side expression for dim X."""
    return SYMBOL if mult == 1 else f"{mult}*{SYMBOL}"


def resolve(mult: int, num_sms: int) -> int:
    """The literal X dim for a known SM count."""
    return int(mult) * int(num_sms)
