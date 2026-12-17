"""Torch-free structured internal failure and refusal taxonomy for KernelBox.

Wire envelopes continue to expose top-level ``error_code`` strictly for infrastructure and
explicitly opted-in ``kbox_error_code`` failures so KernelScope's ``kernel_failed()`` contract and
MCP wire goldens stay unchanged. Internal callers and MCP exception handlers can inspect
:class:`ErrorCode` and :class:`RunFailure` uniformly without parsing prose error messages.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

FailureCategory = Literal["infra", "refusal", "echo_gate", "kernel", "internal"]


class ErrorCode(StrEnum):
    """Canonical error codes across WorkerStartError, MCP refusals, and internal run failures."""

    # Worker / host infrastructure failures (wire error_code emitted on run_cubin_result@1)
    WORKER_START_TIMEOUT = "worker_start_timeout"
    WORKER_EXITED_EARLY = "worker_exited_early"
    WORKER_SPAWN_FAILED = "worker_spawn_failed"
    WORKER_CONNECT_FAILED = "worker_connect_failed"
    WORKER_HANDSHAKE_TIMEOUT = "worker_handshake_timeout"
    WORKER_SETUP_TIMEOUT = "worker_setup_timeout"
    PAGEABLE_HOST_MEMORY = "pageable_host_memory"
    PAGEABLE_ACCESS_UNKNOWN = "pageable_access_unknown"
    CONFINEMENT_UNAVAILABLE = "confinement_unavailable"
    GPU_RECOVERING = "gpu_recovering"
    PROFILER_BUSY = "profiler_busy"
    COMPARE_COMPILE_STUCK = "compare_compile_stuck"
    BENCH_VERIFY_LAST_LAUNCH_REFUSED = "bench_verify_last_launch_refused"
    BENCH_VERIFY_SAMPLE_REFUSED = "bench_verify_sample_refused"
    BENCH_POISON_REFUSED = "bench_poison_refused"
    BENCH_REFRESH_REFUSED = "bench_refresh_refused"

    # Admission / MCP / policy refusals
    GPU_REFUSAL = "gpu_refusal"
    AGENT_GPU_LIMIT_EXCEEDED = "agent_gpu_limit_exceeded"
    GPU_TIMEOUT = "gpu_timeout"
    TABLE_FULL = "table_full"
    RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
    STORELESS = "storeless"
    PERSON_TIER = "person_tier"
    BUDGET = "budget"
    SPEND_BUSY = "busy"
    KEEP_WARM_OUT_OF_RANGE = "keep_warm_out_of_range"
    POOL_ADMIN_DISABLED = "pool_admin_disabled"
    CPU_POOL_BUSY = "cpu_pool_busy"

    # Internal non-infra result classifications (kept off top-level wire error_code)
    ECHO_GATE_FAILED = "echo_gate_failed"
    KERNEL_TIMEOUT = "kernel_timeout"
    KERNEL_FAULT = "kernel_fault"
    STALE_MOUNT = "stale_mount"
    INTERNAL_ERROR = "internal_error"


@dataclass(frozen=True, slots=True)
class RunFailure:
    """Normalized internal description of a run, profile, or MCP refusal failure."""

    code: ErrorCode | str
    category: FailureCategory
    error_type: str
    message: str
    retryable: bool | None = None
    retry_after_s: float | None = None
    spawn_s: float | None = None
    stage: str | None = None
    hint: str | None = None

    def to_infra_fields(self) -> dict[str, Any]:
        """Return exact wire fields for infrastructure failures, or {} otherwise."""
        if self.category != "infra":
            return {}
        out: dict[str, Any] = {
            "error_code": str(self.code),
            "retryable": bool(self.retryable),
        }
        if self.retry_after_s is not None:
            out["retry_after_s"] = self.retry_after_s
        if self.spawn_s is not None:
            out["worker_spawn_s"] = self.spawn_s
        return out


def failure_from_exception(exc: BaseException) -> RunFailure:
    """Classify an arbitrary exception into a :class:`RunFailure` without mutating wire semantics."""
    exc_type = type(exc).__name__
    msg = str(exc)
    kbox_code = getattr(exc, "kbox_error_code", None)
    if getattr(exc, "_kbox_worker_start_error", False):
        return RunFailure(
            code=getattr(exc, "code", ErrorCode.WORKER_SPAWN_FAILED),
            category="infra",
            error_type=exc_type,
            message=msg,
            retryable=bool(getattr(exc, "retryable", False)),
            retry_after_s=getattr(exc, "retry_after_s", None),
            spawn_s=getattr(exc, "spawn_s", None),
        )
    if isinstance(kbox_code, str) and kbox_code:
        return RunFailure(
            code=kbox_code,
            category="infra",
            error_type=exc_type,
            message=msg,
            retryable=getattr(exc, "kbox_retryable", False) is True,
        )
    if getattr(exc, "_kbox_worker_timeout_error", False):
        req = getattr(exc, "_kbox_worker_request", None)
        is_setup = req is not None and req != "RUN"
        return RunFailure(
            code=ErrorCode.WORKER_SETUP_TIMEOUT if is_setup else ErrorCode.KERNEL_TIMEOUT,
            category="internal" if is_setup else "kernel",
            error_type=exc_type,
            message=msg,
            stage=req,
        )
    code = getattr(exc, "_failure_code", None)
    if not (isinstance(code, str) and code):
        code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        retry_after = getattr(exc, "retry_after_s", None)
        if retry_after is None:
            retry_after = getattr(exc, "retry_after", None)
        return RunFailure(
            code=code,
            category="refusal",
            error_type=exc_type,
            message=msg,
            retry_after_s=retry_after,
            hint=getattr(exc, "hint", None),
        )
    return RunFailure(
        code=ErrorCode.INTERNAL_ERROR,
        category="internal",
        error_type=exc_type,
        message=msg,
    )
