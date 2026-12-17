"""Torch-free producer-side evidence receipts for task-store volume publications.

Volume writers (returns store head-full backing files, volume returns, coredumps, and NCU
reports) emit an :class:`ArtifactReceipt` immediately after durable publication.
``_modal_committer`` reads the call's :class:`ExecutionRecord` directly to decide whether a
volume commit is unnecessary (``None``), background (``"behind"``), or blocking (``"now"``),
instead of guessing by substring-matching response JSON.

Any future thread-pool or child-process boundary must propagate or return :class:`ExecutionRecord`
explicitly; ContextVars never automatically travel across child processes or raw threads.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
from typing import Literal

ReceiptKind = Literal["head_full", "volume_return", "coredump", "ncu_report", "spill"]
CommitPolicy = Literal["behind", "now"]


@dataclass(frozen=True, slots=True)
class ArtifactReceipt:
    """Receipt emitted immediately after a durable volume artifact is published."""

    relpath: str
    sha256: str
    nbytes: int
    kind: ReceiptKind
    commit_policy: CommitPolicy
    item_index: int | None = None


@dataclass(slots=True)
class ExecutionRecord:
    """Explicit volume-publication receipts accumulated during one evaluation batch."""

    receipts: list[ArtifactReceipt] = field(default_factory=list)
    tracked: bool = False


_RECORD_VAR: contextvars.ContextVar[ExecutionRecord | None] = contextvars.ContextVar(
    "kbox_execution_record", default=None
)


@contextlib.contextmanager
def receipt_scope():
    """Enter a fresh call-scoped :class:`ExecutionRecord` ContextVar binding."""
    rec = ExecutionRecord()
    token = _RECORD_VAR.set(rec)
    try:
        yield rec
    finally:
        _RECORD_VAR.reset(token)


def current_record() -> ExecutionRecord | None:
    """Return the active call's :class:`ExecutionRecord`, or None outside a receipt scope."""
    return _RECORD_VAR.get()


def emit_receipt(receipt: ArtifactReceipt) -> None:
    """Record a durable volume artifact publication in the active call's scope, if any."""
    rec = _RECORD_VAR.get()
    if rec is not None:
        rec.tracked = True
        rec.receipts.append(receipt)


def mark_tracked() -> None:
    """Mark the active receipt scope as covered by an instrumented evaluator."""
    rec = _RECORD_VAR.get()
    if rec is not None:
        rec.tracked = True
