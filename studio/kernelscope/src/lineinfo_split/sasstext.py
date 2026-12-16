"""The one copy of SASS mnemonic and guard text parsing."""
# The guard is a leading ``@`` token; the base opcode is the next token cut at the first ``.``
# or ``?`` (some nvdisasm trigger suffixes). Fall-through and taken rules are rsi_core.sass_text's.
# The roots mirror sass-isa's BOUNDARY_ROOTS plus JMXU and CALLU; EXIT_ROOTS is the path solver's.

from __future__ import annotations

import functools

from rsi_core import serve_mode
from rsi_core.sass_text import never_transfers

__all__ = [
    "guard", "strip_guard", "base_opcode", "own_ret_base",
    "BOUNDARY_ROOTS", "INDIRECT_ROOTS", "CALL_ROOTS", "EXIT_ROOTS",
]



def guard(sass: str) -> str:
    """The ``@``-guard prefix, or '' when the instruction is unguarded."""
    tokens = sass.split(None, 1)
    return tokens[0] if tokens and tokens[0].startswith("@") else ""


def strip_guard(sass: str) -> str:
    """The instruction text after an optional ``@``-guard token."""
    t = sass.strip()
    if t.startswith("@"):
        parts = t.split(None, 1)
        t = parts[1] if len(parts) > 1 else ""
    return t


def own_ret_base(texts, addrs, function) -> list:
    """``texts`` with ``function``'s own name, as the base of a RET.REL, replaced by its first pc:
    the same base as a number, which is how sass-isa's proofs and its BSYNC pairing read one.
    Any other symbol stays, because it may name another function."""
    if not function:
        return list(texts)
    name = "`(%s)" % function
    first = hex(int(addrs[0])) if addrs else "0x0"
    return [t.replace(name, first) if "RET.REL" in (t or "") else t for t in texts]


# kept per text (a pure parse): the inline SASS matcher reads every row of a function many times in one match; a
# guest build's worker keeps it for one build, since a row's text holds a visitor's immediates (clear_at_sweep, below)
@functools.lru_cache(maxsize=1 << 14)
def base_opcode(sass: str) -> str:
    """First mnemonic token without guard and ``.``/``?`` suffixes; a control row that can never
    transfer (``BRA.U !UPT``, ``@!PT RET``) reads ``NOP``, as sass-isa's classifier reads it."""
    t = strip_guard(sass)
    tok = t.split(None, 1)[0] if t else ""
    root = tok.split(".", 1)[0].split("?", 1)[0]
    if root.rstrip(";") in _CONTROL_ROOTS and never_transfers(sass, root.rstrip(";")):
        return "NOP"
    return root


serve_mode.clear_at_sweep(base_opcode.cache_clear)


# sass-isa BOUNDARY_ROOTS plus the uniform JMXU and CALLU (same indirect and call rules)
BOUNDARY_ROOTS = frozenset(
    "BRA BRX BRXU JMP JMX JMXU CALL CALLU RET EXIT KILL WARPSYNC BSYNC "
    "BREAK".split())
INDIRECT_ROOTS = frozenset("BRX BRXU JMX JMXU".split())
CALL_ROOTS = frozenset(("CALL", "CALLU"))
EXIT_ROOTS = frozenset(("EXIT", "RET", "KILL"))
#: the roots base_opcode reads as NOP when the row can never transfer
_CONTROL_ROOTS = BOUNDARY_ROOTS | frozenset(
    "BSSY ENDCOLLECTIVE CALLA RETU LONGJMP JCAL".split())
