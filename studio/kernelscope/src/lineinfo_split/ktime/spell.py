"""``lower(text, arch)``: one emitted row in the arch's own spelling. Emitters write Blackwell
text; older arches print the same instruction differently (no ``PT, PT`` carry pair and ULDC
before sm_100, no ``+URZ`` before sm_90, ``[R4]`` and ``.SYS`` on sm_75). Each rename is checked
against the assembler and nvdisasm on every fleet arch (tests/test_ktime_spell.py).
"""
from __future__ import annotations

import re
from typing import Optional

from rsi_core.arches import canonical_arch

__all__ = ["sm_number", "has_elect", "has_uniform_branch", "has_mov64", "has_bra_u_any",
           "lower", "mad_imm", "min_u32"]

_SM_RE = re.compile(r"sm_(\d+)")


def sm_number(arch: Optional[str]) -> Optional[int]:
    """``"sm_89"`` -> 89, ``"sm_100a"`` -> 100; None for anything else."""
    a = canonical_arch(arch) if arch else None
    m = _SM_RE.match(a or "")
    return int(m.group(1)) if m else None


def has_elect(arch: Optional[str]) -> bool:
    """Does ``arch`` have ELECT (sm_90+)? Unknown: True (the assembler refuses if wrong)."""
    n = sm_number(arch)
    return n is None or n >= 90


def has_uniform_branch(arch: Optional[str]) -> bool:
    """Can a branch read a uniform predicate on ``arch``? Not sm_75 or sm_80; unknown: True."""
    n = sm_number(arch)
    return n is None or n >= 89


def has_mov64(arch: Optional[str]) -> bool:
    """Does ``arch`` support 64-bit ``MOV.64`` into an even R pair? Only sm_120a."""
    return bool(arch) and canonical_arch(arch) == "sm_120a"


def has_bra_u_any(arch: Optional[str]) -> bool:
    """Does ``arch`` support ``@P BRA.U.ANY``? sm_90a and newer (not sm_89)."""
    n = sm_number(arch)
    return n is not None and n >= 90


# The arches whose nvdisasm prints the unsigned VIMNMX with its PT, PT predicate pair.
_VIMNMX_PAIR_ARCHES = ("sm_100a", "sm_103a")


def min_u32(dst: int, src: int, imm: int, arch: Optional[str]) -> str:
    """``R{dst} = min(R{src}, imm)`` unsigned, in nvdisasm's spelling on ``arch``: VIMNMX with
    the PT, PT pair on sm_100a and sm_103a (and an unknown arch), without it on sm_90a and
    sm_120a, and IMNMX before sm_90, which has no VIMNMX."""
    n = sm_number(arch)
    if n is not None and n < 90:
        return f"IMNMX.U32 R{dst}, R{src}, {hex(imm)}, PT"
    if n is None or canonical_arch(arch) in _VIMNMX_PAIR_ARCHES:
        return f"VIMNMX.U32 R{dst}, PT, PT, R{src}, {hex(imm)}, PT"
    return f"VIMNMX.U32 R{dst}, R{src}, {hex(imm)}, PT"


def mad_imm(dst: int, src: int, factor: int, add: int) -> str:
    """``R{dst} = R{src} * factor + R{add}`` in nvdisasm's spelling. A factor of 1 prints as
    ``IMAD.IADD``, so a plain ``IMAD ..., 0x1, ...`` has no encoding the assembler can match
    (a rebuilt record address on a 1 x 256 x 1 grid)."""
    op = "IMAD.IADD" if factor == 1 else "IMAD"
    return f"{op} R{dst}, R{src}, {hex(factor)}, R{add}"


# ``[U]IADD3 dst, [U]PT, [U]PT, `` with an optional guard.
_CARRY_PAIR = re.compile(
    r"^(\s*(?:@!?U?P[T0-9]+\s+)?U?IADD3(?:\.[A-Z0-9_]+)*\s+U?R[Z0-9]+,\s*)"
    r"U?PT,\s*U?PT,\s*")
_LDCU = re.compile(r"^(\s*(?:@!?U?P[T0-9]+\s+)?)LDCU\b")
# Global-memory roots whose address operand older spellings change.
_GLOBAL_ROOTS = ("LDG", "STG", "ATOM", "ATOMG", "RED", "REDG")
_ROOT = re.compile(r"^\s*(?:@!?U?P[T0-9]+\s+)?([A-Z0-9_]+)((?:\.[A-Z0-9_]+)*)")
_ADDR_URZ = re.compile(r"(\[R[0-9Z]+\.64)\+URZ")
_ADDR_64 = re.compile(r"\[(R[0-9Z]+)\.64")
# A modifier that already names the access's strength or scope.
_SCOPED = re.compile(r"\.(STRONG|CONSTANT|SYS|MMIO|VOLATILE|LU|CTA|GPU)\b")


def _global_root(text: str):
    m = _ROOT.match(text)
    if m and m.group(1) in _GLOBAL_ROOTS and ".E" in (m.group(2) + "."):
        return m
    return None


def lower(text: str, arch: Optional[str]) -> str:
    """``text`` in ``arch``'s spelling; unchanged for an unknown arch."""
    n = sm_number(arch)
    if n is None or n >= 100 or not isinstance(text, str):
        return text
    out = _CARRY_PAIR.sub(r"\1", text)
    out = _LDCU.sub(r"\1ULDC", out)
    m = _global_root(out)
    if m is None:
        return out
    if n < 90:
        out = _ADDR_URZ.sub(r"\1", out)
    if n < 80:
        out = _ADDR_64.sub(r"[\1", out)
        mods = m.group(2)
        if not _SCOPED.search(mods):
            out = out[:m.end(2)] + ".SYS" + out[m.end(2):]
    return out
