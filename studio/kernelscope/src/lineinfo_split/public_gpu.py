"""How long one press may hold the GPU on a public serve, and the words of a press cut there.

A public serve (``KSCOPE_PUBLIC=1``) shares one GPU among its visitors, so each GPU call it sends
carries KernelBox's whole-call deadline, ``gpu_task_timeout_s``, which any caller may lower and which
stops the call there, its start-up and read-back included. The limit depends on the press's kind:
``KSCOPE_PUBLIC_GPU_CALL_MAX_S`` is a number of seconds for every kind, optionally followed by named
kinds, as in ``20,sweep=30,run=10``. Unset, it is :data:`DEFAULT_LIMITS`. The setting it replaced,
``KSCOPE_PUBLIC_NCU_MAX_S``, is still the profile's limit when it names none. No limit goes above
KernelBox's own deadline (:func:`kbox_deadline_s`). A private serve, and a visitor's page that runs
on their own KernelBox (``rsi_core.mcp.relayed``), sends no deadline of its own.

The op worker names each op's kind (:func:`set_kind`); a run, Perf or Power press is told apart by
its items (:func:`call_limit`). A call cut at its deadline is re-raised with :data:`CUT_MARK` in
front, which the serve's browser words (``serve/boundary_words.py``) turn into a short note."""
from __future__ import annotations

import contextvars
import math
import os
import re
import sys
from typing import Optional

from rsi_core import mcp as _mcp
from rsi_core.mcp import KboxMcpError

LIMIT_ENV = "KSCOPE_PUBLIC_GPU_CALL_MAX_S"
#: the setting LIMIT_ENV replaced, which held an NCU profile alone: a deployment that still sets it keeps that
#: profile limit, unless LIMIT_ENV names one
OLD_PROFILE_ENV = "KSCOPE_PUBLIC_NCU_MAX_S"
#: the default limits in seconds: every kind not named gets "call"
DEFAULT_LIMITS = {"call": 20.0, "run": 10.0, "perf": 15.0, "power": 25.0, "pair": 20.0, "sweep": 30.0,
                  "ktime": 30.0, "ktime_probe": 15.0, "hang": 10.0, "sass_trace": 20.0, "trace": 15.0,
                  "crossval": 15.0, "profile": 20.0}
#: what each kind is called in a person's words
KIND_WORDS = {"call": "GPU call", "run": "Run", "perf": "Perf", "power": "Power", "pair": "pair timing",
              "sweep": "Sweep", "ktime": "Warp Timeline", "ktime_probe": "Warp Timeline probe", "hang": "Hang",
              "sass_trace": "SASS Trace", "trace": "CUDA Trace", "crossval": "cross-check", "profile": "NCU profile"}
#: the op table's names of the ops whose kind is the op itself; any other op that reaches the GPU is
#: a run, a Perf or a Power press, told apart by its items
_OP_KINDS = {"profile": "profile", "trace": "trace", "project_trace": "trace", "sass_trace": "sass_trace",
             "sass_capture": "sass_trace", "bench_pair": "pair", "ref_compare": "pair", "crossval": "crossval",
             "sweep": "sweep"}

CUT_CODE = "public_gpu_limit"
#: what a cut call's error leads with: the kind, then the limit in seconds
CUT_MARK = "public_gpu_limit"
CUT_RE = re.compile(CUT_MARK + r" \[(\w+) ([0-9]+(?:\.[0-9]+)?) s\]")
#: the note a person reads in place of an error (five or six words); the limit is on hover
CUT_SHORT = "Stopped at this server's GPU limit"

#: {setting's name: the bad value it last said it ignored}
_warned: dict = {}


def _seconds(text: str) -> Optional[float]:
    """``text`` as a finite number of seconds of at least 1, else None."""
    try:
        seconds = float(text)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 1.0 else None


def _parse(raw: str) -> Optional[tuple]:
    """``(limits, names)``: the limits a setting gives and the kinds it names, or None when it is not of the
    form ``20,sweep=30``."""
    out, named = dict(DEFAULT_LIMITS), set()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    for i, part in enumerate(parts):
        name, _, value = part.rpartition("=")
        name = name.strip() or ("call" if i == 0 else "")
        seconds = _seconds(value)
        if name not in DEFAULT_LIMITS or seconds is None:
            return None
        if i == 0 and not part.count("="):
            # a bare first number is every kind's limit, the named ones after it excepted
            out = {k: seconds for k in DEFAULT_LIMITS}
        else:
            out[name] = seconds
            named.add(name)
    return out, named


def _ignored(env: str, raw: str, why: str) -> None:
    if _warned.get(env) != raw:
        _warned[env] = raw
        print(f"[kscope] {env}={raw!r} {why}", file=sys.stderr)


def limits() -> dict:
    """Every kind's limit in seconds as this serve's settings give it: :data:`LIMIT_ENV`, and
    :data:`OLD_PROFILE_ENV` for the profile when LIMIT_ENV names none (below a bare number of LIMIT_ENV only). A bad value of either sets nothing and is
    said once. :func:`limit_s` holds each under KernelBox's own deadline."""
    raw = os.environ.get(LIMIT_ENV, "").strip()
    parsed = _parse(raw) if raw else None
    if raw and parsed is None:
        _ignored(LIMIT_ENV, raw, f"is not of the form 20,sweep=30 (seconds of at least 1, kinds "
                                 f"{', '.join(DEFAULT_LIMITS)}), so it sets no limit")
    table, named = parsed or (dict(DEFAULT_LIMITS), set())
    # a bare first number holds every kind, so the old setting may lower the profile's limit but never raise it
    every_kind = parsed is not None and "=" not in raw.split(",")[0]
    old = os.environ.get(OLD_PROFILE_ENV, "").strip()
    if old and "profile" not in named:
        seconds = _seconds(old)
        if seconds is None:
            _ignored(OLD_PROFILE_ENV, old, f"is not a number of seconds of at least 1, so the profile's limit "
                                           f"stays {table['profile']:g} s")
        else:
            table["profile"] = min(seconds, table["profile"]) if every_kind else seconds
    return table


def kbox_deadline_s() -> float:
    """KernelBox's own deadline for a whole call (``config.gpu_task_timeout_s`` of the cached capabilities, else its
    default of 120 s). It refuses a longer deadline from a caller who is not its admin, and holds an admin's call
    longer than a private serve's, so no public limit goes above it. Never a network call."""
    from .mcp_bench import task_timeout_s
    return task_timeout_s()


def public_switch() -> bool:
    """Whether this normal serve faces the public (``KSCOPE_PUBLIC``): "1" is on, and unset, empty or
    "0" is off. Any other value raises ValueError naming the variable, so a typo refuses the serve at
    start rather than leaving it open. A public serve keeps its retention and its one shared
    workspace, but answers only what the page sends: no /mcp, the page's own ops, keys and paths
    (serve/page_surface.py), none of PUBLIC_FORBIDDEN_OPS, no server settings or file-watch posts, no
    Python launch plan, and no principal that counts as the local human (a gateway on the same host
    makes every request a loopback one). The host-read and host-write env opt-ins
    (rsi_core.serve_mode.public_env_conflicts) refuse it too. The serve reads it as
    ``serve.server.public_switch``; it lives here so that this module needs no import of the serve."""
    raw = os.environ.get("KSCOPE_PUBLIC")
    value = (raw or "").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"KSCOPE_PUBLIC={raw!r} is invalid: use 1 for a public serve, or 0 or unset for "
                     f"none")


def public() -> bool:
    """Whether this process sends public limits: a public serve's own KernelBox calls, never a
    visitor's page on their own KernelBox."""
    return public_switch() and not _mcp.relayed()


def limit_s(kind: str) -> Optional[float]:
    """The seconds one ``kind`` call may hold the GPU here, never above KernelBox's own deadline, or None on a
    private serve."""
    if not public():
        return None
    table = limits()
    return min(table.get(kind, table["call"]), kbox_deadline_s())


# The kind of the op this worker runs now: process-wide (an op's helper threads share it), and a
# thread that outlives its op (a build's early run) pins its own.
_kind_default = [None]
_kind_pinned: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("kscope_gpu_kind", default=None)


def kind_of_op(op: str, body) -> Optional[str]:
    """The kind of the op table's ``op`` with ``body``, or None for a run, Perf or Power press."""
    if op == "ktime":
        mode = body.get("capture_mode") if isinstance(body, dict) else None
        # a malformed mode (a list, say) is the mode validator's to refuse in words, so it is plain ktime here
        return {"probe": "ktime_probe", "hang": "hang"}.get(mode, "ktime") if isinstance(mode, str) else "ktime"
    return _OP_KINDS.get(op)


def set_kind(kind: Optional[str]) -> None:
    """This process's kind for every call from now on (:func:`kind_of_op`)."""
    _kind_default[0] = kind


def pin_kind(kind: str) -> None:
    """This thread's calls are of ``kind`` whatever the process's says ("run": a run, Perf or Power press)."""
    _kind_pinned.set(kind)


def _kind_of_items(items) -> str:
    benches = [it.get("benchmark") for it in items if isinstance(it, dict) and it.get("benchmark")]
    if any(isinstance(b, dict) and (b.get("phased") or b.get("power")) for b in benches):
        return "power"
    return "perf" if benches else "run"


def call_limit(items=()) -> Optional[dict]:
    """``{"kind", "limit_s"}`` of a GPU call of ``items`` from here, or None on a private serve."""
    if not public():
        return None
    kind = _kind_pinned.get() or _kind_default[0]
    if kind in (None, "run"):
        kind = _kind_of_items(items)
    return {"kind": kind, "limit_s": limit_s(kind)}


def held(args: dict, items=()) -> Optional[dict]:
    """Add a public serve's deadline to the KernelBox call ``args``; what it holds the call to, or None."""
    limit = call_limit(items)
    if limit is not None:
        args["gpu_task_timeout_s"] = limit["limit_s"]
    return limit


def cut(error_text: str) -> bool:
    """Whether KernelBox's refusal says it cut a call that had started at its deadline, rather than
    one that never got a GPU (a placement wait) or one a person's own ceiling cut."""
    return ("Evaluation timed out after" in error_text and "waiting for placement" not in error_text
            and "person_gpu_call_limit" not in error_text)


def marked(error, limit: Optional[dict]):
    """``error`` (a KboxMcpError) led by :data:`CUT_MARK` with code :data:`CUT_CODE` when ``limit``
    cut it, else ``error`` itself."""
    if not limit or not cut(str(error)) or CUT_RE.search(str(error)):
        return error
    out = KboxMcpError(error.stage, f"{CUT_MARK} [{limit['kind']} {limit['limit_s']:g} s]: {error}",
                       hint=error.hint, detail=error.detail, reason=error.reason)
    out.operator_words = getattr(error, "operator_words", None)
    out.code = CUT_CODE
    out.__cause__ = error
    return out


def cut_fields(kind: str, seconds: float, hover: Optional[str] = None) -> dict:
    """The fields of a reply whose press the limit stopped, which the page draws as a note (boundary_catalog.js
    gpuLimitHtml): the code, the short words, the kind and limit, and the words on hover."""
    return {"code": CUT_CODE, "short": CUT_SHORT, "limit_kind": kind, "limit_s": seconds,
            "limit_words": hover or hover_words(kind, seconds)}


def cut_in(text) -> Optional[dict]:
    """:func:`cut_fields` of a text :func:`marked` led, else None."""
    m = CUT_RE.search(text) if isinstance(text, str) else None
    return cut_fields(m.group(1), float(m.group(2))) if m else None


def hover_words(kind: str, seconds: float) -> str:
    """What a cut press says on hover: its limit, that it was stopped, and that nothing faulted."""
    what = KIND_WORDS.get(kind, "GPU call")
    if kind == "profile":
        return (f"This kernel's profile is too long for a shared server: one NCU profile may hold its GPU at most "
                f"{seconds:g} s here, so NCU was stopped. Nothing here says the kernel faulted. Collect less "
                f"(the hardware sections, or fewer metrics), or profile it on a private server.")
    return (f"One {what} press may hold this shared server's GPU at most {seconds:g} s, and this one reached it, "
            f"so it was stopped. Nothing here says the kernel faulted. Ask for less work, or use a private server.")
