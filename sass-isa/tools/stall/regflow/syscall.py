#!/usr/bin/env python3
'regflow.syscall: the register summary of a call to a system routine.'

import re

from regflow.program import ALL_MASK, CLASS_BASE, CLASS_SIZE, unit_of
from rsi_core.arches import canonical_arch

#: the argument registers of a call to a system routine
ARG_R = tuple(range(4, 16))
#: the return-address pair ``LEPC R20`` writes and the routine returns through
RETURN_PAIR = (20, 21)
#: the ABI stack pointer
STACK_R = 1
_PROBED_R = frozenset({16, 17, 18, 19}) | frozenset(range(22, 114))
#: per arch, the R registers ptxas keeps a value in across the call (the module docstring has
#: the evidence); every other R, and every R on an arch with no evidence, is the routine's
KEPT_R = {"sm_100a": _PROBED_R | {STACK_R, 2}, "sm_103a": _PROBED_R | {STACK_R, 2},
          "sm_120a": _PROBED_R | {STACK_R},
          **{a: frozenset({STACK_R}) for a in ("sm_75", "sm_89", "sm_90a")}}

KEPT_UR = {a: frozenset(range(36, 44)) for a in ("sm_100a", "sm_103a", "sm_120a")}
#: vprintf's result, which the program may read after the call
RESULT_R = (4,)

_CALL_RE = re.compile(r"^CALL\.ABS\.NOINC\s+R(\d+)\s*;?\s*$")


def _mask(cls, idxs):
    base = CLASS_BASE[cls]
    m = 0
    for i in idxs:
        if 0 <= i < CLASS_SIZE[cls]:
            m |= 1 << (base + i)
    return m


def _arch(arch):
    return canonical_arch(str(arch or ""), alias=True)


def kept_mask(arch):
    """The units the routine leaves as they were on ``arch``: 0 for an arch no probe ran on."""
    a = _arch(arch)
    return _mask("R", KEPT_R.get(a, ())) | _mask("UR", KEPT_UR.get(a, ()))


def clobber_mask(arch):
    """Every unit the routine may overwrite on ``arch``."""
    return ALL_MASK & ~kept_mask(arch)


RESULT = _mask("R", RESULT_R)
#: what every such call reads besides its own operands
ABI_READS = _mask("R", (STACK_R,) + ARG_R + RETURN_PAIR)


def check_rows(program, rows):
    """Refuse (ValueError) a declared row that is not an unguarded
    ``CALL.ABS.NOINC Rn``: a guarded call's clobber would kill where the
    routine never ran."""
    for i in sorted(rows):
        if not 0 <= i < program.n:
            raise ValueError(f"syscall row {i} is outside the program "
                             f"({program.n} rows)")
        text = program.texts[i].strip()
        if program.insts[i].root != "CALL" or _CALL_RE.match(text) is None:
            raise ValueError(
                f"row {i} ({text!r}) is declared a system call, but only an "
                f"unguarded CALL.ABS.NOINC Rn is one (regflow.syscall)")


#: what every such call reads besides its own operands and its arguments
_FRAME_READS = _mask("R", (STACK_R,) + RETURN_PAIR)


def gen_of(inst, args=True):
    """The units the call reads. ``args=False`` leaves out R4..R15 for the ABI
    check, since a routine takes only some of them."""
    return (ABI_READS if args else _FRAME_READS) | inst.reads


def crossing(live_out, arch):
    """Units live out of the call that the routine may overwrite on ``arch`` and does
    not produce; 0 when the ABI holds here."""
    return live_out & clobber_mask(arch) & ~RESULT


def is_kept(name, arch):
    """Does the routine leave unit ``name`` as it was on ``arch``? Unknown names and
    arches are not kept."""
    u = unit_of(name)
    return u is not None and bool((kept_mask(arch) >> u) & 1)
