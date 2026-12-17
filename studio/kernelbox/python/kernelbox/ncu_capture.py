"""Profile a pre-built cubin under Nsight Compute (docs/MEASUREMENT_SUBSTRATE.md, primitive b).

A one-shot private worker is spawned wrapped in ``[sudo -n] timeout --signal=KILL <s> ncu`` (a
root-owned reaper isolates GPU hangs), runs exactly one :mod:`kernelbox.cubin_run` launch between
profile_start/stop and exits: the one-shot attach external harnesses rely on. A shared session's
resident daemon is never profiled.

CLI: python -m kernelbox.ncu_capture k.cubin --metrics m1,m2 --grid 1 --block 1024 --buf
A:67108864 --args A,64 --json"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import stat
import threading
import time
import zlib
from dataclasses import dataclass, field

from rsi_core import forksafe
from rsi_core.io import atomic_open

from .cubin_run import (  # noqa: F401  (re-exported for callers)
    cubin_kernel_names,
    make_plan,
    run_cubin,
)

# A failed capture keeps its report dir for its log; a process keeps the newest few. A forked
# child owns none of its parent's failed dirs.
FAILED_REPORT_DIRS_KEPT = 8
_FAILED_DIRS: list = forksafe.fresh([])
_FAILED_LOCK = forksafe.fresh(threading.Lock())


# A host that refuses to lock the GPU clocks (ncu: "Profile begin failed (LockingClocksFailed)",
# every Modal GPU since about 10-02) fails every clock_control "base" profile. A profile that did
# not ask for "base" then runs with clocks free instead (ncu_run), and this process remembers the
# refusal so the next one skips the locked attempt, for an hour, so a host that regains clock
# control gets locked profiles back.
CLOCK_LOCK_REFUSAL_TTL_S = 3600.0
_clock_lock_refused_at: "float | None" = None


def note_clock_lock_refused(now: "float | None" = None) -> None:
    global _clock_lock_refused_at
    _clock_lock_refused_at = time.monotonic() if now is None else now


def clock_lock_recently_refused(now: "float | None" = None) -> bool:
    at = _clock_lock_refused_at
    now = time.monotonic() if now is None else now
    return at is not None and now - at < CLOCK_LOCK_REFUSAL_TTL_S


def _keep_failed(scratch: str) -> None:
    """Keep a failed capture's directory (its NCU log) for an operator, the newest
    FAILED_REPORT_DIRS_KEPT only. A request that keeps nothing (a person-tier guest's) keeps none:
    the directory holds what its kernel printed and outlives the request."""
    from rsi_core import serve_mode
    if serve_mode.keep_nothing():
        shutil.rmtree(scratch, ignore_errors=True)
        return
    with _FAILED_LOCK:
        _FAILED_DIRS.append(scratch)
        drop = _FAILED_DIRS[:max(0, len(_FAILED_DIRS) - FAILED_REPORT_DIRS_KEPT)]
        del _FAILED_DIRS[:len(drop)]
    for d in drop:
        shutil.rmtree(d, ignore_errors=True)


# The default fits an ordinary artifact (base64 inflates by 4/3; the store's cap is 32 MiB). The most a caller may
# ask for is 50 MiB (ruling, 2026-11-17, after a full set's 289 MB report was refused at 24 MiB): its 67 MiB of base64
# is filed under the store's larger cap for reports (mcp/tools/profile.py, _MAX_NCU_ARTIFACT_BYTES), and the
# KernelScope serve pages it home 4 MiB at a time. Keep in lockstep with mcp/profile_items._MAX_NCU_REPORT_BYTES.
DEFAULT_REPORT_MAX_BYTES = 16 * 1024 * 1024
MAX_REPORT_MAX_BYTES = 50 * 1024 * 1024
# An inline report rides the GPU result as base64, and the router refuses a result over 64 MiB
# (_gpu_client._MAX_RESPONSE_BYTES), with the profile's metrics in it: 24 MiB is 32 MiB of base64, which leaves
# room for the rest. Only the volume sink takes more.
MAX_INLINE_REPORT_BYTES = 24 * 1024 * 1024
# The longest ncu log line a verdict quotes: the log also holds the kernel's printf output.
_VERDICT_LINE_MAX = 500
# "==ERROR== For more information, see /tmp/nsight-compute-4bf6-e366.log": ncu's own log
_NCU_OWN_LOG_RE = re.compile(r"see (/\S*/nsight-compute-[0-9A-Fa-f-]{1,64}\.log)\b")
# The id becomes a filename, and stage_report_to_volume is directly callable: check it here too.
_REPORT_ID_RE = re.compile(r"^[0-9a-f]{8,32}$")
# Mirrors kbox_mcp._NCU_SECTION_RE: alphabetic first, so it can never read as an argv flag.
_SECTION_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")

# The volume sink. An inline report rides the GPU function's result, which dies past ~1.8 MB raw as
# an opaque blob-auth 401 (kernelscope mcp_trace.py), so a `--set full` report could not come back.
# The kbox-task-store Volume is mounted in the GPU container and the MCP server at the same path:
# write the report there and return its id. The container cannot commit (restricted, no network),
# but Modal's runtime commits background-commit volumes on exit. Keep in lockstep with
# modal_shared.TASK_STORE_MOUNT (no modal import here).
REPORT_VOLUME_ROOT = "/var/kbox-task-store"
REPORT_VOLUME_SUBDIR = "ncu_reports"
REPORT_SINKS = ("inline", "volume")

# The only `--clock-control` values accepted anywhere (each becomes an ncu argv element). "base"
# pins the SM clock far below boost (1.124 GHz over 236 B200 samples vs 1.83-1.91 unprofiled);
# "none" profiles in the frame an unprofiled run executes in. Older NCU rejects boost.
NCU_CLOCK_CONTROLS = ("base", "boost", "none")

# `--cache-control`: "all" flushes and invalidates L1/L2 before each replay pass; under "none" each
# pass starts from the previous pass's cache state. Whitelisted like the clock.
NCU_CACHE_CONTROLS = ("all", "none")

# Only "kernel" replay works here. "application"/"app-range" relaunch the profiled process per
# pass, but that is the worker daemon, driven once by this host; "range" would measure the arena
# setup, seeding and readback too. ncu_run and the MCP layer mirror this (test-pinned).
NCU_REPLAY_MODES = ("kernel",)


@dataclass
class NcuCapture:
    ok: bool
    kernel_name: str
    metrics: dict = field(default_factory=dict)   # NCU names verbatim -> float|None
    report_file: str | None = None
    error: str | None = None
    killed: bool = False                          # reaper fired / report never appeared
    # Raw .ncu-rep, opt-in (``return_report=True``); see ``read_report_artifact``.
    report: dict | None = None
    # Setup-plan outcome, always set: ``ok: False`` with ``failed_step``/``kernel``/``error`` when
    # a setup launch died (not the profiled kernel), ``ok: None`` without a step to blame. An
    # absent key means a worker that predates setup plans.
    setup: dict | None = None
    # ``metric_instances=True``: per-unit-instance floats; ``metric_instances_raw`` keeps ncu's CSV
    # cells so a format drift is visible.
    metric_instances: dict | None = None
    metric_instances_raw: dict | None = None
    kernels: list[dict] | None = None  # session-owned bytes before CUDA IPC
    mlop: dict | None = None  # observed before session teardown
    # page_side@1 tables measured in the unprofiled parent, or the refusal that stopped the run.
    page_side: dict | None = None
    # A failed capture whose ncu named LockingClocksFailed in its own log: the host refused to lock
    # the clocks (ncu_run reruns a profile that named no clock_control at "none").
    clock_lock_refused: bool = False
    # Cooperative RUNs the session sent, counted where the wire flag is written (dev.py).
    cooperative_launches: int = 0
    # Launches that carried the plan's smem_carveout (the worker's launch attributes report).
    smem_carveout_launches: int = 0
    # What `ncu --version` printed for the binary that took this profile (2026.4.0.0), set on a
    # harvested capture; None when ncu would not say.
    ncu_version: str | None = None


def _mib(n: int) -> str:
    return f"{n / (1 << 20):.1f} MiB"


def report_too_big(size: int, max_bytes: int, ceiling: int = MAX_REPORT_MAX_BYTES) -> dict:
    """The ``omitted`` block of a report over ``max_bytes``: its size, the limit, and what makes it fit. ``ceiling``
    is the most its sink takes."""
    raise_it = (f"raise report_max_bytes (at most {_mib(ceiling)}), or " if max_bytes < ceiling else "")
    return {"reason": (f"the report is {_mib(size)}, over report_max_bytes {_mib(max_bytes)}, and is never "
                       f"cut short (Nsight cannot open half a report): {raise_it}profile fewer sections or "
                       "fewer launches so it fits"),
            "bytes": size, "max_bytes": max_bytes}


def read_report_artifact(path: str, *, max_bytes: int = DEFAULT_REPORT_MAX_BYTES,
                         compression: str = "none") -> dict:
    """Package a finalized .ncu-rep for transport: ``{available, file_bytes, filename,
    encoding?, encoded_bytes?, data_b64?, omitted?, error?}``. Never truncates: an oversized
    report comes back ``omitted`` with its real size, since a prefix is a file Nsight rejects."""
    info: dict = {"available": False, "filename": os.path.basename(path)}
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info["available"] = True
    info["file_bytes"] = size
    if size <= 0:
        info["omitted"] = {"reason": "report file is empty", "bytes": size}
        return info
    max_bytes = min(max_bytes, MAX_INLINE_REPORT_BYTES)     # it rides the GPU result, whoever asks
    if size > max_bytes:
        info["omitted"] = report_too_big(size, max_bytes, MAX_INLINE_REPORT_BYTES)
        return info
    try:
        with open(path, "rb") as fh:
            raw = fh.read(size + 1)
    except OSError as exc:
        # The metrics are already harvested: a vanished report degrades the report block only.
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    if len(raw) != size:
        # ncu was still writing: a partial report is not openable.
        info["omitted"] = {
            "reason": "report changed size during read (ncu had not finished "
                      "finalizing) — re-run with a larger report_wait_s",
            "bytes": len(raw), "expected_bytes": size}
        return info
    if compression == "zlib":
        blob, info["encoding"] = zlib.compress(raw, 6), "zlib+b64"
    else:
        blob, info["encoding"] = raw, "b64"
    info["data_b64"] = base64.b64encode(blob).decode("ascii")
    info["encoded_bytes"] = len(info["data_b64"])
    return info


class _ReportChanged(Exception):
    """The report's size moved while it was copied, so its temp copy is not published."""


def stage_report_to_volume(path: str, *, report_id: str,
                           root: str = REPORT_VOLUME_ROOT,
                           max_bytes: int = MAX_REPORT_MAX_BYTES) -> dict:
    """Put a finalized .ncu-rep on the shared Volume and return only its id (the MCP server
    reads it from its own mount), keeping the result far below the transport cliff. Oversized
    reports are refused, never truncated; a failure here never fails the profile."""
    info: dict = {"available": False, "sink": "volume",
                  "report_id": report_id,
                  "filename": os.path.basename(path)}
    if not isinstance(report_id, str) or not _REPORT_ID_RE.fullmatch(report_id):
        info["error"] = (
            f"report_id must match {_REPORT_ID_RE.pattern}, got {report_id!r}")
        return info
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    info["file_bytes"] = size
    if size <= 0:
        info["omitted"] = {"reason": "report file is empty", "bytes": size}
        return info
    if size > max_bytes:
        info["omitted"] = report_too_big(size, max_bytes)
        return info
    from ._ncu_profile import REPORT_EXTS                      # noqa: PLC0415
    ext = next((e for e in REPORT_EXTS if path.endswith(e)), ".ncu-rep")
    stored_name = f"{report_id}{ext}"
    try:
        dest_dir = os.path.join(root, REPORT_VOLUME_SUBDIR)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, stored_name)
        h = hashlib.sha256()
        copied = 0
        try:
            # Flushed, and the rename synced, before the runtime's exit commit snapshots the
            # volume. Any failure removes the temp: a leaked one eats volume quota.
            with open(path, "rb") as src, atomic_open(dest, fsync_dir=True) as out:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    copied += len(chunk)
                    if copied > max_bytes:
                        # The source grew after the stat: stop at the cap, or
                        # the copy could fill the volume.
                        break
                    h.update(chunk)
                    out.write(chunk)
                if copied != size:
                    raise _ReportChanged
        except _ReportChanged:
            # ncu was still finalizing: a partial report is not openable.
            info["omitted"] = {
                "reason": ("report changed size while being staged (ncu "
                           "had not finished finalizing) — re-run with a "
                           "larger report_wait_s"),
                "bytes": size, "copied_bytes": copied}
            return info
    except OSError as exc:
        info["error"] = (
            f"could not stage the report on the volume at {root!r}: "
            f"{type(exc).__name__}: {exc}")
        return info
    info.update({
        "available": True,
        "stored_name": stored_name,
        "relpath": f"{REPORT_VOLUME_SUBDIR}/{stored_name}",
        "sha256": h.hexdigest(),
        "note": ("staged on the kbox-task-store volume; a single-use "
                 "container commits it on exit, a trusted one before its "
                 "result leaves"),
    })
    from ._receipts import ArtifactReceipt, emit_receipt
    emit_receipt(ArtifactReceipt(
        relpath=info["relpath"], sha256=info["sha256"], nbytes=int(copied),
        kind="ncu_report", commit_policy="now",
    ))
    return info


def _wait_for_report(path: str, wait_s: float) -> bool:
    """ncu finalizes the report after the worker exits: wait for a stable size. Both extensions:
    newer ncu writes ``.ncu-repz`` by default, and polling only for ``.ncu-rep`` once reported a
    clean profile as a hung kernel."""
    deadline = time.monotonic() + wait_s
    last = -1
    while time.monotonic() < deadline:
        try:
            size = os.path.getsize(path)
        except OSError:
            from ._ncu_profile import resolve_report          # noqa: PLC0415
            alt = resolve_report(path)
            if alt and alt != path:
                path = alt          # ncu chose the other extension; follow it
                continue
            time.sleep(0.2)
            continue
        if size > 0 and size == last:
            return True
        last = size
        time.sleep(0.3)
    return last > 0


def _ncu_tmp_dirs() -> set:
    """Where ncu keeps its own log: /tmp, and the temp folder an ncu under a worker takes from TMPDIR, the one temp
    variable a worker's environment holds (_worker_spawn._ncu_temp_dir, where a confined profile's copies go too).
    Never tempfile's fallback, the working directory, nor a relative value."""
    from ._worker_spawn import _ncu_temp_dir
    return {"/tmp", _ncu_temp_dir(os.environ)}


def _ncu_own_logs() -> frozenset:
    """Every ncu own log in the temp dirs now, so a run reads only one that appeared during it."""
    import glob
    return frozenset(p for d in _ncu_tmp_dirs()
                     for p in glob.glob(os.path.join(d, "nsight-compute-*.log")))


def _read_own_log(path: str) -> "tuple[int, str] | None":
    """(the offset read from, the text) of the last 64 KiB of one ncu own log, or None unless it
    opens, without following a link or blocking, as a regular file this process owns with one
    link."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_nlink != 1:
            return None
        start = max(0, st.st_size - 64 * 1024)
        os.lseek(fd, start, os.SEEK_SET)
        return start, os.read(fd, 64 * 1024).decode(errors="replace")
    except OSError:
        return None
    finally:
        os.close(fd)


def _reads_temp_dirs(kept) -> bool:
    """Whether a profile's own ncu logs are looked for in the temp dirs, beside the copies ``kept`` of them: where
    none were kept from a run folder (None, an ncu without the wrapper), or where a launch of the profile had a run
    folder without the wrapper's mark (_worker_spawn._KeptNcuLogs.temp_too)."""
    return kept is None or getattr(kept, "temp_too", False)


def _new_own_logs_refuse_clock_lock(logs_before, kept=None) -> bool:
    """Whether an ncu own log of this run names the refusal to lock the clocks: the copies kept of a confined ncu's
    own logs, which went with its run folder (``kept``, from _worker_spawn._take_kept_ncu_logs), so another
    profile's log never counts, and, where the profile's logs are looked for in the temp dirs too
    (_reads_temp_dirs: an ncu without the wrapper, or a launch its wrapper could not confine under "on"), one that
    appeared there since ``logs_before``. Only ncu writes those files, so unlike the launcher log, whose ERROR
    lines a kernel's printf can forge, their text is ncu's own."""
    paths = sorted((kept or {}).values())
    if _reads_temp_dirs(kept) and logs_before is not None:
        paths += sorted(_ncu_own_logs() - logs_before)
    for path in paths:
        got = _read_own_log(path)
        if got is not None and "LockingClocksFailed" in got[1]:
            return True
    return False


def _ncu_own_log_tail(err: str, logs_before, kept=None) -> "str | None":
    """The error lines of the log that ncu's "For more information, see <path>" names, where it
    puts the driver's own error. The log ncu runs under also holds the kernel's printf output, so
    that path is attacker text: for a confined ncu it is read only as the copy kept of that log from
    this run's own run folder (``kept``, from _worker_spawn._take_kept_ncu_logs), and otherwise, where the profile's
    logs are looked for in the temp dirs (_reads_temp_dirs), only when it is a temp dir's ncu log that appeared
    since ``logs_before`` (taken at the launch), so never another
    run's; either only when it opens, without following a link or blocking, as a regular file this process
    owns with one link. For a confined ncu those checks are of the copy, which this process made; the outer
    layer gives no folder but the run folder the right to link a file from elsewhere. Only its last 64 KiB is
    read, and only lines that name an error or a failure are quoted."""
    m = _NCU_OWN_LOG_RE.search(err)
    if not m:
        return None
    path = m.group(1)
    copy = (kept or {}).get(path)
    if copy is not None:
        path = copy
    elif not _reads_temp_dirs(kept) or logs_before is None or os.path.dirname(path) not in _ncu_tmp_dirs() \
            or path in logs_before or path not in _ncu_own_logs():
        return None
    got = _read_own_log(path)
    if got is None:
        return None
    start, text = got
    lines = text.splitlines()[1 if start else 0:]     # a seek mid-file starts mid-line
    picked = [ln.strip() for ln in lines if "error" in ln.lower() or "fail" in ln.lower()]
    return " | ".join(ln[:_VERDICT_LINE_MAX] for ln in picked[-3:]) or None


def _log_verdict(log_path, *, errors_only=False, own_logs_before=None, kept=None):
    """The ncu log line that explains a failure: ``==ERROR== ERR_NVGPUCTRPERM`` (ncu was
    refused) versus ``[worker] root daemon; authorized peer`` (sudo worked, nothing reached
    ncu). Telling them apart once nearly got a never-reboot box rebooted.

    ``errors_only`` leaves out "No kernels were profiled", for a run that failed: a worker that
    died or was killed profiles nothing, and the ncu that profile_stop respawns appends the same
    line to this log, so there it follows the failure rather than explaining it. The log also
    holds the kernel's printf output, so it is read a line at a time and each line is capped.
    ``own_logs_before``, the ncu own logs that existed at the launch, lets the verdict quote the
    one ncu's error names (_ncu_own_log_tail); without it, none is read. ``kept``, a confined ncu's
    own logs copied out of its run folder, makes the verdict quote and name the copy instead."""
    err, take_next, sudo_ok, no_kernels = None, False, False, False
    try:
        with open(log_path, errors="replace") as f:
            for ln in f:
                # A kernel's printf can leave a partial line. Give ncu's error the whole allowance,
                # including a lock path near its end, even then.
                start = max(0, ln.find("==ERROR==")) if err is None or take_next else 0
                ln = ln[start:start + _VERDICT_LINE_MAX].rstrip()
                if take_next:
                    # "An error was reported by the driver:" names the error on the next line
                    if ln.strip():
                        err = f"{err} {ln.strip()}"
                    take_next = False
                elif err is None and ("==ERROR==" in ln or "ERR_NVGPUCTRPERM" in ln):
                    err, take_next = ln, ln.endswith(":")
                sudo_ok = sudo_ok or "root daemon; authorized peer uid" in ln
                no_kernels = no_kernels or "No kernels were profiled" in ln
    except OSError:
        return None, False
    if err and "ERR_NVGPUCTRPERM" in err:
        # The way out docs/SELFHOST.md gives first: a server that requires the worker's rule set refuses a profile
        # run as root through sudo (_worker_spawn._root_profile_refusal)
        hint = ("ncu REFUSED (not an absence of input): " + err.strip()
                + (" -- the daemon was NOT running as root; let the driver allow profiling without root (put "
                   "options nvidia NVreg_RestrictProfilingToAdminUsers=0 in a file under /etc/modprobe.d/ and "
                   "reload the module or reboot), or, only where the server does not "
                   "require the worker's rule set (KBOX_WORKER_CONFINE; a self-host install whose people run "
                   "kernels requires it and refuses a root profile), set KBOX_NCU_SUDO=1 (sudo -n ncu) or run as root."
                   if not sudo_ok else
                   " -- the daemon WAS root, so this is a driver-level "
                   "restriction rather than the harness."))
        return hint, True
    if err:
        detail = _ncu_own_log_tail(err, own_logs_before, kept)
        # a confined ncu names its log in its run folder, which went with its worker: name the copy kept of it
        for gone, copy in (kept or {}).items():
            err = err.replace(gone, copy)
        return "ncu reported: " + err.strip() + (f" [its log: {detail}]" if detail else ""), True
    if no_kernels and not errors_only:
        return ("ncu ran but profiled ZERO kernels ('No kernels were "
                "profiled') -- nothing reached it."), True
    return None, False


def profile_cubin_ncu(cubin, spec: dict, *, metrics, kernel_regex: str = "kernel",
                      launch_count: int = 1, clock_control: str = "base",
                      cache_control: str = "all", replay_mode: str = "kernel",
                      sudo=None,
                      kill_timeout_s: float | None = None, ncu_bin: str | None = None,
                      timeout_s: float = 60.0, target_processes: str = "all",
                      import_timeout_s: float = 20.0,
                      report_wait_s: float = 10.0,
                      ncu_set: str = "", sections=None,
                      return_report: bool = False,
                      report_max_bytes: int = DEFAULT_REPORT_MAX_BYTES,
                      report_compression: str = "none",
                      report_sink: str = "inline",
                      report_id: "str | None" = None,
                      metric_instances: bool = False,
                      report_volume_root: str = REPORT_VOLUME_ROOT,
                      keep_report: bool = False,
                      smem_carveout: "int | None" = None,
                      ) -> NcuCapture:
    """Profile one launch of ``cubin`` (``spec`` from :func:`make_plan`). ``ok``: the launch ran
    and the metrics were harvested.

    ``timeout_s`` must cover NCU's replay passes. ``ncu_set``/``sections`` choose what is collected
    ("" is a metrics-only single replay). ``return_report`` brings the .ncu-rep back,
    ``report_sink`` "inline" (base64) or "volume" (an id; the only way a multi-MB report survives).
    ``clock_control`` defaults to "base", which runs the SM far below its unprofiled clock (~1.12
    vs ~1.85 GHz on B200): quote the clock measured in the same run (``ncu_run.derive_clock``),
    never a constant. ``cache_control`` and ``replay_mode`` always go on the argv, so the echo is
    what ncu was told.

    Setup launches in ``spec`` run first in the same ``run_cubin`` call (the same buffers) and
    are excluded by ``--kernel-name`` on the mangled symbol; a failed one is reported in
    ``cap.setup``, never as the profiled kernel's failure. The scratch dir is removed after a
    delivered capture unless ``keep_report``; a failure keeps it for its log, the newest
    ``FAILED_REPORT_DIRS_KEPT`` per process."""

    from kerneltools.launch_limits import resolve_gpu_count
    gpu_count = resolve_gpu_count(spec.get("plan") or {})
    if gpu_count == "auto":
        import torch
        gpu_count = resolve_gpu_count(spec.get("plan") or {}, available=torch.cuda.device_count())
    if gpu_count != 1:
        raise ValueError("multi-GPU NCU profiling requires whole-process replay; "
                         "the worker currently supports only kernel replay")

    # The whitelist holds here too: this API is directly callable (analysis/sass_pipeline) and the
    # value goes verbatim into the ncu argv.
    if clock_control not in NCU_CLOCK_CONTROLS:
        raise ValueError(
            f"clock_control must be one of {list(NCU_CLOCK_CONTROLS)}, got "
            f"{clock_control!r}")
    if cache_control not in NCU_CACHE_CONTROLS:
        raise ValueError(
            f"cache_control must be one of {list(NCU_CACHE_CONTROLS)}, got "
            f"{cache_control!r}")
    if replay_mode not in NCU_REPLAY_MODES:
        raise ValueError(
            f"replay_mode must be one of {list(NCU_REPLAY_MODES)}, got "
            f"{replay_mode!r} (see NCU_REPLAY_MODES for why the other ncu "
            "replay modes cannot describe this runner's kernel)")
    # Same for the selectors: they become argv elements, and only names some ncu offers.
    from ._ncu_profile import NCU_SECTIONS                     # noqa: PLC0415
    for s in (sections or ()):
        if not isinstance(s, str) or not _SECTION_RE.fullmatch(s):
            raise ValueError(
                f"sections entries must match {_SECTION_RE.pattern}, got "
                f"{s!r}")
        if s not in NCU_SECTIONS:
            raise ValueError(f"{s!r} is not an ncu section; the sections are {list(NCU_SECTIONS)}")
    if ncu_set and (not isinstance(ncu_set, str)
                    or not _SECTION_RE.fullmatch(ncu_set)):
        raise ValueError(
            f"ncu_set must match {_SECTION_RE.pattern}, got {ncu_set!r}")
    if isinstance(cubin, str):
        with open(cubin, "rb") as f:
            cubin = f.read()
    metrics = list(metrics)

    # Setup steps first, the measured launch last.
    plan_steps = list((spec.get("plan") or {}).get("steps") or [{}])
    setup_count = max(0, len(plan_steps) - 1)
    setup_info: dict = {"steps": setup_count, "ok": True}
    func_names = [str(n) for n in (spec.get("func_names")
                                   or [spec["func_name"]])]

    # Refuse a setup kernel missing from the cubin here: the worker only reports a generic load
    # failure, and a setup that never ran leaves the profiled kernel reading uninitialised state.
    present = cubin_kernel_names(cubin)
    if present is not None and setup_count:
        for i, step in enumerate(plan_steps):
            ki = step.get("kernel", 0)
            name = func_names[ki] if 0 <= ki < len(func_names) else None
            if name is None or name in present:
                continue
            stage = "setup" if i < setup_count else "profiled"
            err = (f"{stage} kernel {name!r} not found in the cubin; it "
                   f"contains: {', '.join(sorted(present))}")
            if stage == "setup":
                bad = {"steps": setup_count, "ok": False, "failed_step": i,
                       "kernel": name, "error": err}
            else:
                # Nothing launched, setup included: ok=True would be a lie.
                bad = {"steps": setup_count, "ok": None,
                       "error": "the payload was rejected before any launch, "
                                "so the setup launches did not run"}
            return NcuCapture(ok=False, kernel_name=spec["func_name"],
                              error=err, setup=bad)

    from ._ncu_profile import new_report_dir
    scratch = new_report_dir()
    own_logs_before = _ncu_own_logs()
    kept = None                     # the copies of ncu's own logs this profile takes, removed once read
    try:
        raw: dict = {
            "report_dir": scratch,
            "metrics": metrics,
            "kernel_name": kernel_regex,
            # Match the mangled symbol: with the default demangled base `foo` also matches
            # `_Z3fooi`, so a setup launch with the same base name would be profiled instead.
            "kernel_name_base": "mangled",
            "launch_count": launch_count,
            "clock_control": clock_control,
            "cache_control": cache_control,
            # Explicit although it is ncu's default: the echo is only true if the argv said it.
            "replay_mode": replay_mode,
            "target_processes": target_processes,
            "set": str(ncu_set or ""),
            "metric_instances": bool(metric_instances),
        }
        if sections:
            raw["section"] = list(sections)
        if sudo is not None:
            raw["sudo"] = sudo
        if kill_timeout_s is not None:
            raw["kill_timeout_s"] = kill_timeout_s
        if ncu_bin is not None:
            raw["bin"] = ncu_bin

        from .dev import KernelSession

        bufs = spec["buffers"]
        try:
            session = KernelSession(
                kernel_source=(bytes(cubin) if len(func_names) == 1
                               else [bytes(cubin)] * len(func_names)),
                func_name=(spec["func_name"] if len(func_names) == 1
                           else func_names),
                outputs=[f"int32;n={b['dwords']}" for b in bufs],
                timeout=timeout_s, profile_ncu=raw,
                gpu_count=gpu_count)
        except BaseException:
            shutil.rmtree(scratch, ignore_errors=True)    # nothing ran: nothing to keep
            raise
        ncu_cfg = session._profile_ncu
        report_file = ncu_cfg["report_file"]
        # read before the binary runs (profile_start wraps the worker in it), from the path that
        # then runs, so an ncu upgraded during the session is not credited with this profile
        from ._ncu_profile import ncu_version
        from ._worker_spawn import _take_kept_ncu_logs, _tool_path
        if ncu_cfg.get("bin"):
            # one path for the probe and the profile, which the session's spawn then runs as it is
            ncu_cfg["bin"] = _tool_path(ncu_cfg["bin"])
        # a session's config without a binary (a stand-in session) names no version, never fails
        version = ncu_version(ncu_cfg["bin"]) if ncu_cfg.get("bin") else None
        from ._worker_ipc import WorkerStartError
        no_worker = False
        started = False
        carveout_launches = 0
        try:
            try:
                session.profile_start()
                started = True
                if smem_carveout is not None:
                    # the preferred carveout on every launch of the profiled session, as a run's
                    # launch_attrs sets it (kernelbox._launch_attrs)
                    from . import _launch_attrs
                    _launch_attrs.set_attrs(session, {"smem_carveout": smem_carveout}, n_inputs=0)
                res = run_cubin(bytes(cubin), spec, session=session)
                coop_launches = int(getattr(session, "_cooperative_launch_count", 0) or 0)
                if smem_carveout is not None and res.ok:
                    carveout_launches = _launch_attrs._clear(session, report=True)["launches"]
                if res.ok:
                    from .one_off_run import kernel_provenance
                    kernels = kernel_provenance(session)
                    from ._run_launch import placement_block
                    mlop = placement_block(session)
            except WorkerStartError:
                no_worker = True
                raise
            finally:
                # A worker that never started has no profiler to stop, and
                # the stop would spawn another.
                if started and not no_worker:
                    try:
                        session.profile_stop()
                    except Exception:
                        pass
        finally:
            try:
                session.close()             # worker exits -> wrapping ncu finalizes
            except Exception:
                pass
        # A confined ncu's own logs went with its run folder when its worker stopped: the copies kept of them, this
        # profile's alone, read with the temp dirs where a launch of it was not confined (the "on" fallback, or a
        # respawn that failed first). None where it had no run folder: its own logs are in the temp dirs, read as
        # before the wrapper.
        kept = _take_kept_ncu_logs(ncu_cfg.get("log_path"))

        if not res.ok:
            killed = "timed out" in (res.error or "").lower()
            failed = res.failed_step_index
            if setup_count and failed is not None and failed < setup_count:
                # A setup launch died: the profiled kernel never ran, so do not blame it.
                ki = plan_steps[failed].get("kernel", 0)
                name = func_names[ki] if 0 <= ki < len(func_names) else "?"
                err = (f"SETUP step {failed} ({name}) failed before the profiled "
                       f"launch, so {spec['func_name']!r} never ran: {res.error}")
                return NcuCapture(
                    ok=False, kernel_name=spec["func_name"],
                    report_file=report_file, error=err, killed=killed,
                    setup={"steps": setup_count, "ok": False,
                           "failed_step": failed, "kernel": name,
                           "error": res.error})
            if setup_count and failed is None:
                # No step index: the run died before any launch, so setup
                # did not demonstrably complete.
                setup_info = {
                    "steps": setup_count, "ok": None,
                    "error": "the run failed with no step attribution, so it is "
                             "not known whether the setup launches ran"}
            # A worker that died under ncu says only that its socket closed; ncu's own reason is
            # in its log, which the caller never sees, so the error carries it.
            verdict, decisive = _log_verdict(ncu_cfg.get("log_path"), errors_only=True,
                                             own_logs_before=own_logs_before, kept=kept)
            error = f"{res.error} ({verdict})" if decisive else res.error
            return NcuCapture(ok=False, kernel_name=spec["func_name"],
                              report_file=report_file, error=error,
                              killed=killed, setup=setup_info,
                              page_side=getattr(res, "page_side", None),
                              clock_lock_refused=_new_own_logs_refuse_clock_lock(
                                  own_logs_before, kept))

        from ._ncu_profile import REPORT_EXTS as _REPORT_EXTS, resolve_report  # noqa: PLC0415,E501
        if _wait_for_report(report_file, report_wait_s):
            report_file = resolve_report(report_file) or report_file
        else:
            verdict, decisive = _log_verdict(ncu_cfg.get("log_path"),
                                             own_logs_before=own_logs_before, kept=kept)
            if decisive:
                # The log already says why: return that, not a filename and a list of maybes.
                return NcuCapture(
                    ok=False, kernel_name=spec["func_name"],
                    report_file=report_file,
                    error=verdict + "  [log: " + str(ncu_cfg.get("log_path")) + "]",
                    killed=True, setup=setup_info,
                    clock_lock_refused=_new_own_logs_refuse_clock_lock(own_logs_before, kept))
            return NcuCapture(
                ok=False, kernel_name=spec["func_name"], report_file=report_file,
                error=(
                    "no ncu report at " + str(ncu_cfg.get("report_base"))
                    + "{" + ",".join(_REPORT_EXTS) + "}. "
                    "READ THE NCU LOG FIRST: " + str(ncu_cfg.get("log_path"))
                    + " — it holds ncu's own stderr plus every [worker] line, and "
                    "it is written on every run. A missing report USUALLY means "
                    "NOTHING REACHED NCU (it writes no file at all when zero "
                    "kernels are profiled — '==WARNING== No kernels were "
                    "profiled'), NOT that ncu was refused. Read it as an "
                    "absence-of-input symptom until the log says otherwise."),
                killed=True, setup=setup_info)

        from ._ncu_profile import collect_metrics_csv
        # ``instances`` only when asked: older callers and seams predate the keyword.
        got = collect_metrics_csv(ncu_cfg["bin"], report_file, metrics,
                                  timeout_s=import_timeout_s,
                                  **({"instances": True} if metric_instances else {}),
                                  **({"all_metrics": True} if ncu_set or sections else {}))
        err = got.pop("_error", None)
        inst = got.pop("_instances", None)
        inst_raw = got.pop("_instances_raw", None)
        report = None
        if return_report:
            # After the harvest, which re-imports the same file.
            if report_sink == "volume":
                report = stage_report_to_volume(
                    report_file,
                    report_id=report_id or hashlib.sha256(
                        f"{time.time_ns()}:{os.getpid()}:{report_file}".encode()
                    ).hexdigest()[:24],
                    root=report_volume_root, max_bytes=report_max_bytes)
            else:
                report = read_report_artifact(
                    report_file, max_bytes=report_max_bytes,
                    compression=report_compression)
        delivered = (not return_report or (isinstance(report, dict)
                                           and not report.get("error")
                                           and not report.get("omitted")))
        if err is None and delivered and not keep_report:
            shutil.rmtree(scratch, ignore_errors=True)   # harvested: nothing reads it now
        return NcuCapture(ok=err is None, kernel_name=spec["func_name"],
                          metrics=got, report_file=report_file, error=err,
                          report=report, setup=setup_info,
                          metric_instances=inst, metric_instances_raw=inst_raw,
                          kernels=kernels, mlop=mlop,
                          page_side=getattr(res, "page_side", None),
                          cooperative_launches=coop_launches,
                          smem_carveout_launches=carveout_launches,
                          ncu_version=version)
    finally:
        if kept:
            # the copies served this capture's verdict and its clock-lock retry alone: the verdict quotes their lines
            from ._worker_spawn import _remove_kept_copies
            _remove_kept_copies(kept)
        # Removed already when harvested; else kept for its log within the per-process bound.
        if not keep_report and os.path.isdir(scratch):
            from ._worker_ipc import PREEMPT_EVENT
            event = PREEMPT_EVENT.get()
            if event is not None and event.is_set():
                shutil.rmtree(scratch, ignore_errors=True)
            else:
                _keep_failed(scratch)


def _cli(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m kernelbox.ncu_capture",
        description="NCU-profile a pre-built cubin through the kernelbox worker")
    ap.add_argument("cubin")
    ap.add_argument("--metrics", required=True, help="comma-separated NCU metric names")
    ap.add_argument("--kernel", default="kernel")
    ap.add_argument("--grid", default="1")
    ap.add_argument("--block", default="1024")
    ap.add_argument("--smem", type=int, default=0)
    ap.add_argument("--buf", action="append", default=[], metavar="NAME:DWORDS")
    ap.add_argument("--args", default="")
    ap.add_argument("--launch-count", type=int, default=1)
    ap.add_argument("--clock-control", default="base",
                    choices=list(NCU_CLOCK_CONTROLS))
    ap.add_argument("--cache-control", default="all",
                    choices=list(NCU_CACHE_CONTROLS))
    ap.add_argument("--replay-mode", default="kernel",
                    choices=list(NCU_REPLAY_MODES))
    ap.add_argument("--sudo", action="store_true", default=None)
    ap.add_argument("--kill-timeout-s", type=float, default=None)
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    from .cubin_run import BufferSpec

    def dims(s):
        return tuple(int(x) for x in s.split(","))

    buffers = []
    for spec_s in a.buf:
        name, _, dwords = spec_s.partition(":")
        buffers.append(BufferSpec(name, int(dwords)))
    names = {b.name for b in buffers}
    args = []
    for tok in filter(None, (t.strip() for t in a.args.split(","))):
        if tok in names:
            args.append(tok)
        else:
            try:
                args.append(int(tok))
            except ValueError:
                args.append(float(tok))
    spec = make_plan(kernel=a.kernel, grid=dims(a.grid), block=dims(a.block),
                     smem=a.smem, buffers=buffers, args=args)
    cap = profile_cubin_ncu(
        a.cubin, spec, metrics=a.metrics.split(","), kernel_regex=a.kernel,
        launch_count=a.launch_count, clock_control=a.clock_control,
        cache_control=a.cache_control, replay_mode=a.replay_mode, sudo=a.sudo,
        kill_timeout_s=a.kill_timeout_s, timeout_s=a.timeout_s,
        keep_report=True)              # the payload prints the report's path
    payload = {"ok": cap.ok, "kernel": cap.kernel_name, "metrics": cap.metrics,
               "report_file": cap.report_file, "error": cap.error,
               "killed": cap.killed}
    print(json.dumps(payload) if a.json else payload)
    return 0 if cap.ok else 2


if __name__ == "__main__":
    raise SystemExit(_cli())
