"""The suspended-arch output gate: no KernelBox write changes a control word on a suspended arch. The arches and
comparison come from ``rsi_core.edit_suspension``; a changed control field (bits 105-127), row
count, or a missing input refuses (kind ``sched``). Called by ``cubin.patch_words``,
``verdict.write_cubin`` and apply-project after ``cuda-edit apply``, so every writer is covered."""
from __future__ import annotations

import functools

from rsi_core import edit_suspension as _es

from kerneltools.sassedit import common as _common


def cubin_sm(data):
    """The SM of an ELF64 cubin (e_flags byte 0 for ELF ABI versions 1 to 7, else byte 1), else None."""
    return _es.cubin_sm(data)


def edit_suspended(sm) -> bool:
    """True when schedule-changing edits on ``sm`` (any spelling) refuse."""
    return _es.edit_suspended(sm)


def suspension_message(sm) -> str:
    """The suspended-arch refusal sentence for ``sm`` (any spelling)."""
    return _es.suspension_message(sm)


def _as_refusal(call):
    try:
        call()
    except _es.SuspendedEditError as e:
        raise _common.refusal("sched", "refused: %s; nothing written" % e) from None


def check_slots(data, pairs, what="patch-words"):
    """Refuse on a suspended arch when any (old, new) 16-byte pair about to replace each other changes
    control."""
    sm = cubin_sm(data)
    if sm is None or not pairs:
        return
    _as_refusal(lambda: _es.refuse_changed_words(
        sm, [int.from_bytes(bytes(o), "little") >> 64 for o, _n in pairs],
        [int.from_bytes(bytes(n), "little") >> 64 for _o, n in pairs], what))


def check_cubin(base, out, what="write"):
    """Refuse a suspended-arch cubin ``out`` whose control differs from ``base`` or has no ``base``;
    containers are the caller's."""
    if cubin_sm(out) is None:
        return
    _as_refusal(lambda: _es.refuse_changed_cubin(
        None if base is None else bytes(base), bytes(out), what))


def as_refusal(fn):
    """A scheduler ``SuspendedEditError`` becomes a ``sched`` refusal, not a traceback."""
    @functools.wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except RuntimeError as e:
            if type(e).__name__ != "SuspendedEditError":
                raise
            raise _common.refusal("sched", "refused: %s; nothing written" % e) from None
    return run
