"""compute-sanitizer for the ``run_cubin@1`` path.

A run_cubin@1 payload has no submission to re-import (kbox-arena's ``modal_sanitizer.py`` reran
those), so the wrap goes on the process that launches kernels: the worker daemon, which
``_worker_spawn._spawn_worker_daemon`` can start under the tool. This is the payload side:
:func:`normalize` checks ``payload["sanitizer"]``, :func:`begin` arms the wrap for this task,
:func:`finish` parses the log after the worker exits, :func:`end` disarms it. The report is
structured so a consumer holding the cubin (KernelScope) can map ``faults[].pc_offset`` to one
SASS instruction and source line."""
from __future__ import annotations

import contextvars
import glob
import os
import re
import shutil
import tempfile
import time

# The spawn side's allowlist, repeated so a typo refuses instead of falling back to memcheck.
TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")

# The records carry the signal; the tail shows what the tool said when the
# parse misses a new output shape.
_MAX_RAW_TAIL = 8192
# A kernel faulting in every thread emits thousands; the first few identify the defect.
_MAX_FAULTS = 32
_MAX_FAULT_LINES = 16
# Per log file: a kernel faulting everywhere writes without bound, inside a long-lived evaluator.
# Head (records) and tail (summary) are kept, the middle marked.
_MAX_LOG_HEAD = 4 * 1024 * 1024
_MAX_LOG_TAIL = 64 * 1024
# A ContextVar, not os.environ: the MCP server runs up to ten dispatches at once through
# ``asyncio.to_thread``, and a process-global env would put an unrelated caller's kernel under
# memcheck. to_thread copies the caller's context, so the value is this dispatch's alone. The
# operator's deploy-wide ``KBOX_WORKER_SANITIZER`` still applies; this wins per payload.
_ACTIVE: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_run_sanitizer", default=None)

# How long ``finish`` waits for the summary after the worker is gone.
_FLUSH_WAIT_S = 5.0
# The tool adds seconds to daemon startup, past the ordinary 5 s socket deadline, which would fail
# as "the worker never started". Not more than 30 s: start, launch and shutdown must fit the MCP's
# 120 s gpu_task_timeout_s (studio/kernelscope/docs/SANITIZE.md "Cost").
START_TIMEOUT_S = 30
# compute-sanitizer writes its summary after the worker daemon exits, so a sanitized worker's
# graceful shutdown waits this long, where a plain one waits 3 s. 20 s keeps the start, the
# launch and this wait inside the 120 s dispatch budget.
WORKER_SHUTDOWN_S = 20.0


def normalize(spec):
    """``payload["sanitizer"]`` -> ``{"tool": str}`` or None; ``true`` means memcheck. Anything
    else raises: "no errors found" and "the tool never ran" must not look alike."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return {"tool": "memcheck"}
    if not isinstance(spec, dict):
        raise ValueError(
            "payload.sanitizer must be true/false or a dict "
            '{"tool": "memcheck"|"racecheck"|"synccheck"|"initcheck"}')
    tool = spec.get("tool", "memcheck")
    if tool not in TOOLS:
        raise ValueError(
            f"payload.sanitizer.tool must be one of {list(TOOLS)}, "
            f"got {tool!r}")
    return {"tool": tool}


def find_binary():
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/compute-sanitizer",
                 "/usr/local/cuda/compute-sanitizer/compute-sanitizer"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def begin(cfg):
    """Arm the wrap for one payload on this task. ``ctx["available"]`` False means the tool is
    missing: the run goes ahead unsanitized and the report says so."""
    tool = cfg["tool"]
    binary = find_binary()
    ctx = {"tool": tool, "binary": binary, "log": None,
           "available": bool(binary), "token": None}
    if not binary:
        return ctx
    # A directory with a ``%p`` log pattern: a respawned worker's second sanitizer would otherwise
    # truncate the first one's report, losing the fault. ``_read_log`` concatenates whatever
    # landed, which also covers a build that does not expand ``%p``.
    d = tempfile.mkdtemp(prefix="kbox_run_san_")
    path = os.path.join(d, "san.%p.log")
    ctx["dir"] = d
    ctx["log"] = path
    ctx["token"] = _ACTIVE.set({
        "binary": binary, "tool": tool, "log": path,
        "start_timeout_s": START_TIMEOUT_S,
    })
    return ctx


def active():
    """The wrap config for this task's payload, or None; read by ``_worker_spawn._spawn_worker_daemon``
    and ``one_off_eval._build_session``."""
    return _ACTIVE.get()


def deploy_wide():
    """The operator's KBOX_WORKER_SANITIZER puts every worker this process spawns under the tool, so
    each run needs what a payload sanitizer gets: a worker of its own and the watchdog floor."""
    return bool(os.environ.get("KBOX_WORKER_SANITIZER"))


def finish(ctx):
    """Read and parse the log after the session closed: the tool writes its summary
    when the wrapped process exits."""
    tool = ctx.get("tool") or "memcheck"
    if not ctx.get("available"):
        return {"tool": "compute-sanitizer", "sanitizer_tool": tool,
                "status": "unavailable", "error_count": None, "faults": [],
                "note": ("compute-sanitizer was not found on the worker "
                         "(looked for `compute-sanitizer` on PATH and under "
                         "/usr/local/cuda/bin). The kernel ran UNSANITIZED — "
                         "this is not evidence that it is clean.")}
    text = _read_log(ctx.get("dir"))
    return parse(text, tool=tool)


def end(ctx):
    """Disarm the wrap and drop the log file."""
    token = ctx.get("token")
    if token is not None:
        try:
            _ACTIVE.reset(token)
        except ValueError:
            # The token belongs to another context: clearing beats leaving it armed.
            _ACTIVE.set(None)
        ctx["token"] = None
    d = ctx.get("dir")
    if d:
        shutil.rmtree(d, ignore_errors=True)


# racecheck ends with RACECHECK SUMMARY; polling for the wrong one re-read the log ~50 times.
_SUMMARY_MARKERS = ("ERROR SUMMARY:", "RACECHECK SUMMARY:")


def _read_one(path):
    """One log file, bounded: head and tail, the middle marked."""
    try:
        size = os.path.getsize(path)
        with open(path, "r", errors="replace") as fh:
            if size <= _MAX_LOG_HEAD + _MAX_LOG_TAIL:
                return fh.read()
            head = fh.read(_MAX_LOG_HEAD)
            fh.seek(max(0, size - _MAX_LOG_TAIL))
            return (head + "\n[... log truncated: "
                    f"{size} bytes, kept head+tail ...]\n" + fh.read())
    except OSError:
        return ""


def _read_log(log_dir):
    """Every log file in name order, waiting briefly for the summary, so a respawned worker's
    report does not replace the first."""
    if not log_dir:
        return ""
    deadline = time.monotonic() + _FLUSH_WAIT_S
    while True:
        text = "".join(_read_one(f)
                       for f in sorted(glob.glob(os.path.join(log_dir, "*"))))
        if (any(m in text for m in _SUMMARY_MARKERS)
                or time.monotonic() >= deadline):
            return text
        time.sleep(0.25)


# memcheck's record shape (CUDA 12/13)::
#
# ========= Invalid __global__ write of size 4 bytes =========     at 0x70 in
# demo.cu:12:mykernel(float *) =========     by thread (33,0,0) in block (0,0,0) =========
# Address 0x7f... is out of bounds ========= ERROR SUMMARY: 1 error
#
# Some builds write ``at mykernel(float *)+0x70`` instead; both are parsed.

_PREFIX_RE = re.compile(r"^=+\s?")
# racecheck counts hazards under RACECHECK SUMMARY; reading only ERROR SUMMARY called a racecheck
# report clean. "N errors were not printed" is part of the count.
_SUMMARY_RE = re.compile(
    r"(?:ERROR|RACECHECK) SUMMARY:\s*(\d+)\s+(?:error|hazard)s?\b"
    r"(?!\s+were\s+not\s+printed)",
    re.IGNORECASE)
# Both location forms, matched after the last " at ": a memcheck line and a racecheck header that
# buries the location mid-sentence.
_AT_SPLIT_RE = re.compile(r"(?:^|\s)at\s+")
_LOC_IN_RE = re.compile(r"^0x([0-9a-fA-F]+)\s+in\s+(.+)$")
_LOC_PLUS_RE = re.compile(
    r"^(.+?)\+0x([0-9a-fA-F]+)(?:\s+in\s+(.+?))?\s*$")
_FILE_LINE_RE = re.compile(r"^(?P<file>\S[^:]*):(?P<line>\d+)\s*$")
_BY_RE = re.compile(
    r"^by thread \((\d+),(\d+),(\d+)\) in block \((\d+),(\d+),(\d+)\)")
# CUDA 12: "Address 0x.. is out of bounds"; CUDA 13.x: "Access to 0x.. is not writable"
_ADDR_RE = re.compile(r"^(?:Address|Access to) (0x[0-9a-fA-F]+)\b(.*)$")
_KIND_RE = re.compile(
    r"^(Invalid|Misaligned)\s+(__global__|__shared__|__local__|global|"
    r"shared|local)?\s*(read|write|atomic)?[^\n]*?"
    r"(?:of size (\d+) bytes?)?$", re.IGNORECASE)
_RECORD_HEADS = ("Invalid ", "Misaligned ", "Race reported ",
                 "Barrier error", "Uninitialized ", "Program hit ",
                 # racecheck's analysis labels are stripped first (_head_of).
                 "Race reported between", "Potential ")
# Stripped so ``Error: Race reported between ...`` opens a record instead of being dropped.
_RECORD_LABELS = ("Error: ", "Warning: ", "Info: ")
_NOISE = ("Saved host backtrace", "Host Frame:", "Device Frame:",
          "Saved device backtrace",
          # The run-wide summary is not part of the last record.
          "ERROR SUMMARY:", "RACECHECK SUMMARY:")


# What a clean memcheck cannot vouch for. Global: inputs and outputs share arena allocations, so an
# overrun lands in a neighbour or padding memcheck sees as valid (a kernel reading 24 floats past
# each row reported 0 errors). Shared: without compile-time patching memcheck bounds a shared
# access by the block's whole window (static + dynamic), not by the array (lesson recordings).
MEMCHECK_BLIND_SPOT = (
    "memcheck saw no bad access. Two kinds of overrun are invisible to it. "
    "Global memory: KernelBox's buffers share one allocation (the buffer "
    "arena), so a read or write a little past a buffer lands in the next "
    "buffer or in padding. Shared memory: memcheck checks an access "
    "against the block's whole shared window (static plus dynamic), not "
    "against one array, so an access a few bytes past a shared array "
    "lands in the next array or in unused space. "
    "To catch a global overrun, use a guard pad: make the buffer longer "
    "and fill the tail with a known value (NaN in an input shows up in "
    "the outputs; an output's tail keeps its seed fill: step 0's default "
    "clear keeps a seed, but \"clear_outputs\": true zeroes it). "
    "For either kind, check the output values.")
ARENA_BLIND_SPOT = MEMCHECK_BLIND_SPOT

# What a clean initcheck cannot vouch for: the worker runs it on global memory only (no
# --initcheck-address-space), and every plan buffer is written before the launch, so in practice
# only device-heap (in-kernel malloc) reads can show up (lesson recordings).
INITCHECK_BLIND_SPOT = (
    "initcheck saw no uninitialized read. It checks global memory, not "
    "shared memory. KernelBox writes every plan buffer before the launch "
    "(inputs, output seeds or clears, scratch), so a plan buffer never "
    "counts as uninitialized, even where the kernel reads bytes it never "
    "wrote. In practice it can flag only memory the kernel allocates "
    "itself with malloc (the device heap). To catch a read of a value the "
    "kernel never wrote, seed the buffer with a marker value and check "
    "the outputs.")

# racecheck and synccheck check neither bounds nor initialization: no note.
CLEAN_NOTES = {"memcheck": MEMCHECK_BLIND_SPOT, "initcheck": INITCHECK_BLIND_SPOT}


def parse(text, *, tool="memcheck"):
    """compute-sanitizer output -> the ``sanitizer`` result block, stable even for garbage::

    {"tool": "compute-sanitizer", "sanitizer_tool": "memcheck", "status":
    "clean"|"errors"|"no_output"|"truncated"|"unavailable", "error_count": int|None, "faults":
    [{"kind", "access", "space", "size_bytes", "function", "pc_offset", "source", "thread",
    "block", "address", "detail", "lines"}...], "faults_truncated": bool, "raw_tail": str}"""
    if not isinstance(text, str):
        text = str(text or "")
    stripped = "\n".join(_PREFIX_RE.sub("", ln) for ln in text.splitlines())
    # Sum every summary: a respawned worker writes a second, and the first alone let a
    # clean process hide a later fault.
    counts = [int(m.group(1)) for m in _SUMMARY_RE.finditer(stripped)]
    error_count = sum(counts) if counts else None

    faults = []
    truncated = False
    current = None
    for line in stripped.splitlines():
        bare = line.strip()
        if not bare:
            continue
        indented = line[:1].isspace()
        bare = _strip_label(bare)
        if not indented and any(bare.startswith(h) for h in _RECORD_HEADS):
            if len(faults) >= _MAX_FAULTS:
                truncated = True
                current = None
                continue
            current = _new_fault(bare)
            faults.append(current)
            continue
        if current is None:
            continue
        if any(bare.startswith(n) for n in _NOISE):
            # A host backtrace ends the useful part.
            current = None
            continue
        _absorb(current, bare)

    for f in faults:
        f["lines"] = f["lines"][:_MAX_FAULT_LINES]
        if not f["also_at"]:
            # Absent, not empty: an empty list would claim we looked for more.
            f.pop("also_at")

    # Parsed faults outrank a zero count: calling that run clean would hide a real fault.
    if faults:
        status = "errors"
    elif error_count == 0:
        status = "clean"
    elif error_count:
        status = "errors"
    elif not stripped.strip():
        status = "no_output"
    else:
        # Output but no summary: the tool was killed (a watchdog reaps the group). Not ok.
        status = "truncated"
    out = {
        "tool": "compute-sanitizer",
        "sanitizer_tool": tool,
        "status": status,
        "error_count": error_count,
        "faults": faults,
        "faults_truncated": truncated,
        "raw_tail": _tail(text),
    }
    if status == "clean" and tool in CLEAN_NOTES:
        out["note"] = CLEAN_NOTES[tool]
    if status == "truncated":
        out["note"] = ("the tool wrote output but no summary line — it was "
                       "killed before it finished (a hung kernel is reaped "
                       "group-wide). Anything below is what it managed to "
                       "write; absence of a fault here is NOT evidence.")
    return out


def _strip_label(bare):
    for lab in _RECORD_LABELS:
        if bare.startswith(lab):
            return bare[len(lab):].lstrip()
    return bare


def _new_fault(header):
    kind = {"kind": header, "access": None, "space": None,
            "size_bytes": None, "function": None, "pc_offset": None,
            "source": None, "thread": None, "block": None,
            "address": None, "detail": None, "also_at": [], "lines": []}
    low = header.lower()
    for word in ("read", "write", "atomic"):
        if f" {word} " in low or low.endswith(f" {word}"):
            kind["access"] = word
            break
    for space in ("__global__", "__shared__", "__local__"):
        if space in header:
            kind["space"] = space.strip("_")
            break
    m = re.search(r"of size (\d+) byte", header)
    if m:
        kind["size_bytes"] = int(m.group(1))
    # racecheck's header carries the location too.
    _locate(kind, header)
    return kind


def _locate(fault, text) -> bool:
    """Read a location out of one line; True when found. The first is the record's primary one,
    later ones (a race has two ends) go to ``also_at``."""
    parts = _AT_SPLIT_RE.split(text)
    if len(parts) < 2:
        return False
    tail = parts[-1].strip()
    pc = fn = src = None
    m = _LOC_IN_RE.match(tail)
    if m:
        pc = int(m.group(1), 16)
        fn, src = _split_where_parts(m.group(2).strip())
    else:
        m = _LOC_PLUS_RE.match(tail)
        if not m:
            return False
        pc = int(m.group(2), 16)
        fn = m.group(1).strip()
        loc = (m.group(3) or "").strip()
        sm = _FILE_LINE_RE.match(loc)
        if sm:
            src = {"file": sm.group("file"), "line": int(sm.group("line"))}
    where = {"pc_offset": pc, "function": fn, "source": src}
    if fault["pc_offset"] is None:
        fault.update(where)
    elif where not in fault["also_at"]:
        fault["also_at"].append(where)
    return True


def _absorb(fault, bare):
    """One continuation line into the record."""
    fault["lines"].append(bare)
    if _locate(fault, bare):
        return
    m = _BY_RE.match(bare)
    if m:
        fault["thread"] = [int(m.group(i)) for i in (1, 2, 3)]
        fault["block"] = [int(m.group(i)) for i in (4, 5, 6)]
        return
    m = _ADDR_RE.match(bare)
    if m:
        fault["address"] = m.group(1)
        rest = (m.group(2) or "").strip()
        if rest:
            fault["detail"] = (fault["detail"] + " " + rest).strip() \
                if fault["detail"] else rest
        return
    if bare.startswith("and is "):
        fault["detail"] = (fault["detail"] + " " + bare).strip() \
            if fault["detail"] else bare


def _split_where_parts(where):
    """``demo.cu:12:mykernel(float *)`` -> ``(function, source)``; without line info the
    whole token is the signature."""
    m = re.match(r"^(?P<file>[^:\s][^:]*):(?P<line>\d+):(?P<fn>.+)$", where)
    if m:
        return (m.group("fn").strip(),
                {"file": m.group("file"), "line": int(m.group("line"))})
    return where, None


def _tail(text):
    from .nvrtc import _scrub_paths_in_text
    if len(text) > _MAX_RAW_TAIL:
        text = "...\n" + text[-_MAX_RAW_TAIL:]
    return _scrub_paths_in_text(text)
