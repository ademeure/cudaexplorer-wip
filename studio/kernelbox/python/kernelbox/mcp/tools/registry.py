"""The ``@tool`` marker and the one list of the server's tools, in advertised order.

A tool's docstring is its documentation: the first paragraph is the
tools/list description (keep it short: every agent pays for it on every
scan), the rest the long form ``kbox_help(<tool>)`` returns.
"""
import contextvars
import importlib
import inspect
import time

MODULES = ("build", "meta", "gpu", "run", "batch", "profile", "sass",
           "artifacts", "blobs", "compileiq")
ORDER = ("precompile_kernels", "disassemble_kernel", "kbox_orient", "gpu_catalog",
         "gpu_warm", "run_cubin", "run_cubin_batch", "submit_cubin_batch",
         "batch_status", "batch_result", "batch_cancel", "run_harness",
         "profile_cubin", "profile_cubin_batch", "sass_lookup", "sass_analyze",
         "sass_reschedule", "sass_resize", "kbox_help", "gpu_queue",
         "gpu_lease_prefetch", "server_status", "artifact_list", "artifact_read",
         "artifact_delete", "stage_blob_status", "stage_blob", "fetch_blob",
         # New tools go last: every older one keeps its tools/list position.
         "compileiq_capabilities", "compileiq_start", "compileiq_status",
         "compileiq_result", "compileiq_cancel", "compileiq_list",
         "promote_blob", "sass_textedit", "session_end", "gpu_queue_cancel", "share_blob")


#: The tools that start a GPU job, which Modal bills by the second. A value says when a tool
#: does, for one that does only for some arguments. cx.py's gpu_call gates the same calls.
GPU_JOBS = {"run_cubin": None, "run_cubin_batch": None, "submit_cubin_batch": None,
            "profile_cubin": None, "profile_cubin_batch": None, "run_harness": None,
            "compileiq_start": None, "gpu_warm": "action boot or set keeps GPU workers running"}
#: Tools that change nothing, so a client may call them in parallel or repeat one. A reader that
#: marks a result as collected (batch_result) or can delete it (fetch_blob) is not one.
READ_ONLY = frozenset({
    "kbox_orient", "gpu_catalog", "kbox_help", "gpu_queue", "server_status", "artifact_list",
    "artifact_read", "stage_blob_status", "sass_lookup", "sass_analyze", "compileiq_capabilities",
    "compileiq_status", "compileiq_result", "compileiq_list"})
#: Tools that can delete or stop something (gpu_warm's stop with force cancels running work).
DESTRUCTIVE = frozenset({"artifact_delete", "batch_cancel", "gpu_queue_cancel", "compileiq_cancel",
                         "fetch_blob", "gpu_warm"})
#: Tools that tools/list leaves out where they cannot work (unlisted). They stay callable.
COMPILEIQ = frozenset(name for name in ORDER if name.startswith("compileiq_"))
OPTIONAL = COMPILEIQ | {"gpu_lease_prefetch", "session_end"}


def gpu_note(name: str) -> str:
    """The start of a tool's description when it can start a GPU job."""
    if name not in GPU_JOBS:
        return ""
    when = GPU_JOBS[name]
    return f"GPU job (costs money on Modal){' when ' + when if when else ''}. "


def annotations(name: str) -> dict:
    """The tool's MCP annotations, only the hints that differ from the protocol's defaults or
    matter to a client (a read-only call may be repeated or run in parallel)."""
    if name in READ_ONLY:
        return {"readOnlyHint": True}
    return {"readOnlyHint": False, "destructiveHint": name in DESTRUCTIVE}


def unlisted(st) -> set:
    """The OPTIONAL tools that cannot work on this server, which tools/list leaves out."""
    hidden = {"session_end"}        # a compatibility answer for older KernelScope serves
    if not getattr(getattr(st, "gpu_lease", None), "prefetches", False):
        hidden.add("gpu_lease_prefetch")
    if not _compileiq_offered(st):
        hidden |= COMPILEIQ
    return hidden


_COMPILEIQ_OFFERED = None


def _compileiq_offered(st) -> bool:
    """Whether this process can run a CompileIQ campaign: the optional package is installed."""
    global _COMPILEIQ_OFFERED
    if getattr(getattr(st, "settings", None), "storeless", False):
        return False
    if _COMPILEIQ_OFFERED is None:
        from kernelbox import compileiq
        try:
            _COMPILEIQ_OFFERED = bool(compileiq.capabilities().get("available"))
        except Exception:
            _COMPILEIQ_OFFERED = False
    return _COMPILEIQ_OFFERED


#: When the tool call in this context started (time.monotonic()), marked by app._bind before its
#: checks, so that a tool's own time limit also covers what they waited for, such as the GPU's
#: driver probe before a disassemble_kernel that names a gpu_type. None outside a call.
_call_started = contextvars.ContextVar("kbox_call_started", default=None)


def mark_call_start() -> None:
    _call_started.set(time.monotonic())


def call_started() -> float:
    """When this tool call started (time.monotonic()): app._bind's mark, else now, for a tool
    that is called directly."""
    started = _call_started.get()
    return time.monotonic() if started is None else started


def tool(*, settings_defaults=None, off_loop=False, prepare=None, probe_wait_arg=None,
         probe_when=None, **kwargs):
    """Mark an MCP tool (state as its first parameter, ``st``).
    ``settings_defaults`` maps a parameter to the Settings field advertised as its default.
    ``off_loop`` serves a synchronous tool on a worker thread rather than on the event loop, for
    one that may wait (the task-store gate, volume_gate.py).
    ``prepare`` is called with the server state before the tool runs, and the awaitable it
    returns is awaited first, on the event loop: it does elsewhere, or waits for without a thread,
    the slow work the tool's call would otherwise do on the loop or on one of its worker threads
    (server_status: meta._probe_off_loop; the SASS tools: sass._sass_tools_imported).
    ``probe_wait_arg`` names the tool's argument, in seconds, that also bounds the call's wait for
    the local GPU's driver probe before it runs (app._bind): disassemble_kernel's timeout_s.
    ``probe_when`` says, from a call's arguments, whether the tool reads the local GPU's facts
    as it runs: app._bind then waits for the driver's probe first, on the event loop, so that the
    tool's read, made on the loop where it never probes, gets the probe's answer, and it leaves a
    probe that fails to the tool's own answer for it (sass_lookup with no arch, which then takes
    sm_100a)."""
    def mark(fn):
        fn.__kbox_tool__ = kwargs
        fn.__kbox_defaults__ = dict(settings_defaults or {})
        fn.__kbox_off_loop__ = off_loop
        fn.__kbox_prepare__ = prepare
        fn.__kbox_probe_wait_arg__ = probe_wait_arg
        fn.__kbox_probe_when__ = probe_when
        return fn
    return mark


def _paragraphs(fn) -> list[str]:
    # cleandoc: 3.13 dedents docstrings at compile time, 3.12 (the Modal image) does not.
    return inspect.cleandoc(fn.__doc__ or "").split("\n\n", 1)


def description(fn) -> str:
    return " ".join(line.strip() for line in _paragraphs(fn)[0].splitlines())


def long_doc(fn) -> str | None:
    parts = _paragraphs(fn)
    return parts[1] + "\n" if len(parts) > 1 else None


def tool_functions() -> list:
    found = {}
    for name in MODULES:
        module = importlib.import_module(f"kernelbox.mcp.tools.{name}")
        for fn in vars(module).values():
            if callable(fn) and hasattr(fn, "__kbox_tool__"):
                found[fn.__kbox_tool__["name"]] = fn
    if set(found) != set(ORDER):
        raise RuntimeError(f"tools and ORDER disagree: {sorted(set(found) ^ set(ORDER))}")
    return [found[name] for name in ORDER]
