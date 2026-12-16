"""The refusal envelopes a launch answers with, the same ones every serve op answers with."""
from __future__ import annotations

import traceback
from typing import Optional, Tuple


def refuse(http: int, stage: str, code: str, error: str, *, hint: Optional[str] = None,
           detail: Optional[dict] = None, **extra) -> Tuple[int, dict]:
    """The refusal envelope every op answers with: ``{ok: false, stage, code,
    error[, hint][, detail], ...}``. ``code`` is what an agent branches on;
    ``hint`` names the call that fixes it; ``http`` is the HTTP status."""
    body = {"ok": False, "stage": stage, "code": code, "error": error}
    if hint:
        body["hint"] = hint
    if detail:
        body["detail"] = detail
    body.update(extra)
    return http, body


def exc_payload(stage: str, exc: BaseException, **extra) -> dict:
    """Structured error for an unexpected exception: ``"<Type>: <message>"``.
    The traceback rides under ``_trace``, which LiveHandler moves to the op log
    and strips before replying."""
    return {"ok": False, "stage": stage,
            "error": f"{type(exc).__name__}: {exc}",
            "_trace": traceback.format_exc(limit=8)[-4000:], **extra}


def refusal_text(refusal) -> str:
    """A ``(code, payload)`` refusal's words: its ``error``, else the payload itself."""
    code, payload = refusal
    if isinstance(payload, dict):
        return str(payload.get("error") or payload)
    return str(payload)


def req400(msg: str, code: str = "bad_request", *, hint: Optional[str] = None) -> Tuple[int, dict]:
    return refuse(400, "request", code, msg, hint=hint)


def codeless_refusal(http: int, stage: str, error: str, **extra) -> Tuple[int, dict]:
    """The older envelope without refuse's `code`; these replies keep their shape."""
    return http, {"ok": False, "stage": stage, "error": error, **extra}


def bad_request(error: str, **extra) -> Tuple[int, dict]:
    return codeless_refusal(400, "request", error, **extra)
