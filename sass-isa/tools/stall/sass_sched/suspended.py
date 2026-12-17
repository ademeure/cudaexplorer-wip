'Arches whose schedule-changing edits are suspended.'
from __future__ import annotations

from rsi_core.edit_suspension import (  # noqa: F401  (re-exported)
    SUSPENDED_EDIT_ARCHS, SuspendedEditError, cubin_sm, edit_suspended,
    refuse_if_changed, suspension_message, text_sections,
)
from rsi_core import edit_suspension as _core

__all__ = ["SUSPENDED_EDIT_ARCHS", "SuspendedEditError", "SuspendedEditGrant",
           "edit_suspended", "suspension_message", "edit_refusal",
           "refuse_changed_words", "refuse_if_changed", "cubin_sm",
           "text_sections", "refuse_changed_cubin"]

class SuspendedEditGrant:
    """Lets the Scheduler or cubin_patch.patch call it is passed to write changed
    words on a suspended arch. Nothing checks the caller at run time: `make
    api-check` refuses any module that names this class and is not in
    SUSPENDED_GRANT_ALLOW (scripts/api_check_allow.py)."""

    __slots__ = ("holder",)

    def __init__(self, holder):
        if not isinstance(holder, str) or not holder.strip():
            raise ValueError("a SuspendedEditGrant names its holder")
        self.holder = holder

    def __repr__(self):
        return "SuspendedEditGrant(%r)" % self.holder


def _granted(grant):
    return isinstance(grant, SuspendedEditGrant)


def edit_refusal(arch, grant=None):
    """The refusal a Scheduler for ``arch`` stamps on its results, or None."""
    if not edit_suspended(arch) or _granted(grant):
        return None
    return suspension_message(arch)


def refuse_changed_words(arch, before, after, what="edit", grant=None):
    """``rsi_core.edit_suspension.refuse_changed_words`` with the grant."""
    _core.refuse_changed_words(arch, before, after, what, allow=_granted(grant))


def refuse_changed_cubin(base, out, what="write", grant=None):
    """``rsi_core.edit_suspension.refuse_changed_cubin`` with the grant."""
    _core.refuse_changed_cubin(base, out, what, allow=_granted(grant))
