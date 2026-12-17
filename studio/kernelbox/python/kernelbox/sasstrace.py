"""``kernelbox.sass_trace``: every destination write of every SASS row of a warp range
(studio/kernelscope/docs/SASS_TRACE.md); ``kernelbox.sass_trace_records``: one page of a stored
capture.

Thin subprocess seams over ``lineinfo-split sass-trace`` / ``sass-trace-get``, resolved as
``kernelbox.ktime`` resolves the CLI. The CLI instruments the cubin, runs base and traced through
the KernelBox MCP boundary and writes ``<out>/<kernel>.sasstrace.json``
(``kernelscope/sasstrace@1``) beside ``.sasstrace.bin``, the read-back buffer compressed with zlib as
the document's ``records_encoding`` says (a document without the key is a raw buffer). Read records
with :func:`sass_trace_records`, or inflate the file with ``lineinfo_split.sasstrace.decode.records_of``.

    doc = sass_trace("k.cu", "k_main", plan="k.toml", warps=(0, 4))
    page = sass_trace_records(doc["_kbox"]["path"], warp=3, lanes=[0, 1, 2, 3])"""
from __future__ import annotations

import json
import numbers
import os
import subprocess
import sys
import tempfile
from typing import Optional, Sequence

from ._kscope_cli import InlineSassError, cli_env, inline_sass_cli, run_kscope_cli
from .ktime import KtimeError, _invoke_cli, run_cli
from .ktime import _dim as _ktime_dim

ERROR_SCHEMA = "kernelscope/sasstrace_error@1"
PROFILES = ("auto", "vector", "ustgr", "dead")
FORMATS = ("rows", "csv", "columns", "table")


class SassTraceError(RuntimeError):
    """The CLI refused or failed: ``code`` is the engine's refusal code (SASS_TRACE.md §6) or
    ``sasstrace_failed``; ``stage`` is plan, build or run when known."""

    def __init__(self, message, code="sasstrace_failed", stage=None,
                 detail=None):
        super().__init__(message)
        self.code = code
        self.stage = stage
        # The records the message names (the CLI's ``detail``), or {}.
        self.detail = detail or {}


def _dim(d) -> str:
    """ktime's launch-dimension text, with this verb's error type."""
    try:
        return _ktime_dim(d)
    except KtimeError as e:
        raise SassTraceError(str(e), code="bad_request") from e


def _cli():
    try:
        return inline_sass_cli()
    except InlineSassError as e:
        raise SassTraceError(str(e), code="unavailable") from e


def _lanes_text(lanes) -> Optional[str]:
    if lanes is None:
        return None
    if isinstance(lanes, str):
        return lanes
    try:
        vals = [int(v) for v in lanes]
    except (TypeError, ValueError) as exc:
        raise SassTraceError("lanes must be a list of lane indices 0..31, a string "
                             "like '0-7', or None (every lane)", code="bad_request") from exc
    if any(isinstance(v, bool) or not 0 <= v < 32 for v in vals):
        raise SassTraceError("lanes must be lane indices 0..31", code="bad_request")
    return ",".join(str(v) for v in vals)


def sass_trace(target: str, kernel: str, *, arch: Optional[str] = None,
               grid=None, block=None, args: Optional[Sequence[dict]] = None,
               plan: Optional[str] = None, source: Optional[str] = None,
               shape: Optional[str] = None,
               boundary: Optional[str] = None,
               shmem: Optional[int] = None, warps=None, ring_bytes: Optional[int] = None,
               rows_range: Optional[Sequence[int]] = None, profile: str = "auto",
               gpu_type: Optional[str] = None, out_dir: Optional[str] = None,
               plan_only: bool = False, build_only: bool = False,
               timeout_s: float = 1800.0, dispatch_timeout_s: Optional[float] = None,
               includes: Sequence[str] = (), capture_mode: str = "checked",
               fence: str = "none", cta=None, warp_in_cta=0,
               reads: Optional[str] = None, keep: Optional[str] = None) -> dict:
    """Record every destination write of every SASS row of ``warps = (first, count)`` (global,
    block-major) of ``kernel`` in ``target`` on the GPU; ``cta`` with ``warp_in_cta`` picks a
    block's warps instead. None lets the CLI pick every warp of block 0, up to 8 (in whole
    warpgroups for warpgroup MMA). ``reads`` ("memory", the CLI's default, "all" or "none") picks the
    source registers each row records before it runs (studio/kernelscope/docs/SASS_TRACE.md §3b). ``keep`` ("first",
    the CLI's default for a checked capture, or "newest", its default for a crash one) picks which
    records a full ring keeps (§2).

    ``capture_mode="crash"`` traces a kernel that faults or hangs (§9); ``fence`` ("gpu", "sys")
    fences after each row's records. ``args``, ``plan``, ``source``, ``shape``, ``grid``,
    ``block``, ``shmem`` and ``arch`` resolve as in :func:`kernelbox.ktime.ktime`. ``ring_bytes``
    is per warp, a power of two from 8 KiB to 2 GiB (default: sized from the program, 32 passes of
    its records when it cannot loop and 256 when it may, at most the largest ring whose buffer fits
    the read-back budget, 128 MiB by default); ``rows_range = (lo, hi)`` limits the rows; ``profile`` is "auto", "vector",
    "ustgr" or "dead". ``plan_only`` returns the ``sasstrace_plan@1`` preview; ``build_only`` ``{"built",
    "stdout", "out_dir"}``.

    Returns the ``kernelscope/sasstrace@1`` document with ``_kbox = {path, records_path, stdout,
    how}``, where ``records_path`` is the zlib-compressed ``.sasstrace.bin`` (read it with
    :func:`sass_trace_records`); raises :class:`SassTraceError` with the CLI's refusal record."""
    grid_text = None if grid is None else _dim(grid)
    block_text = None if block is None else _dim(block)
    if shmem is not None and (isinstance(shmem, bool)
                              or not isinstance(shmem, numbers.Integral) or shmem < 0):
        raise SassTraceError("shmem must be a non-negative integer", code="bad_request")
    if shape is not None and plan is None:
        raise SassTraceError("shape names a shape of a plan: give plan=")
    if plan is not None and args is not None:
        raise SassTraceError("args and plan are two spellings of one launch: "
                             "pass one", code="bad_request")
    for name, value in (("plan", plan), ("source", source),
                        ("boundary", boundary), ("arch", arch)):
        if value is not None and (not isinstance(value, str) or not value):
            raise SassTraceError(f"{name} must be a non-empty string or None",
                                 code="bad_request")
    first = count = None
    if warps is not None:
        try:
            first, count = ((int(warps[0]), int(warps[1])) if len(warps) == 2
                            else (int(warps[0]), 1))
        except (TypeError, ValueError, IndexError) as exc:
            raise SassTraceError("warps must be (first, count) or (first,)",
                                 code="bad_request") from exc
        if first < 0 or not 1 <= count <= 64:
            raise SassTraceError("warps: first >= 0 and 1 <= count <= 64", code="bad_request")
    if ring_bytes is not None and (isinstance(ring_bytes, bool) or type(ring_bytes) is not int
                                   or ring_bytes < 8192 or ring_bytes > (1 << 31)
                                   or ring_bytes & (ring_bytes - 1)):
        raise SassTraceError("ring_bytes must be a power of two from 8192 to 2^31 or None "
                             f"(the largest that fits), not {ring_bytes!r}", code="bad_request")
    if rows_range is not None:
        try:
            lo, hi = int(rows_range[0]), int(rows_range[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise SassTraceError("rows_range must be (lo, hi)", code="bad_request") from exc
        if not 0 <= lo < hi:
            raise SassTraceError("rows_range needs 0 <= lo < hi", code="bad_request")
    if profile not in PROFILES:
        raise SassTraceError(f"profile must be one of {PROFILES}, not {profile!r}",
                             code="bad_request")
    if capture_mode not in ("checked", "crash"):
        raise SassTraceError(f"capture_mode must be checked or crash, not {capture_mode!r}",
                             code="bad_request")
    if fence not in ("none", "gpu", "sys"):
        raise SassTraceError(f"fence must be none, gpu or sys, not {fence!r}",
                             code="bad_request")
    if reads not in (None, "memory", "all", "none"):
        raise SassTraceError(f"reads must be memory, all or none, not {reads!r}",
                             code="bad_request")
    if keep not in (None, "first", "newest"):
        raise SassTraceError(f"keep must be first or newest, not {keep!r}", code="bad_request")
    cta_text = None
    if cta is not None:
        parts = [cta] if isinstance(cta, numbers.Integral) and not isinstance(cta, bool) \
            else list(cta) if isinstance(cta, (list, tuple)) else None
        if (not parts or len(parts) > 3
                or any(isinstance(v, bool) or not isinstance(v, numbers.Integral) or v < 0
                       for v in parts)):
            raise SassTraceError("cta must be a block's linear index or (x, y, z), "
                                 "non-negative ints", code="bad_request")
        if warp_in_cta != "all" and (isinstance(warp_in_cta, bool)
                                     or not isinstance(warp_in_cta, numbers.Integral)
                                     or warp_in_cta < 0):
            raise SassTraceError("warp_in_cta must be a warp index or \"all\"",
                                 code="bad_request")
        cta_text = ",".join(str(int(v)) for v in parts)
    if not isinstance(plan_only, bool) or not isinstance(build_only, bool):
        raise SassTraceError("plan_only and build_only must be true or false", code="bad_request")
    if plan_only and build_only:
        raise SassTraceError("plan_only and build_only are mutually exclusive", code="bad_request")
    for name, value in (("timeout_s", timeout_s), ("dispatch_timeout_s", dispatch_timeout_s)):
        if name == "dispatch_timeout_s" and value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 < value <= sys.float_info.max):
            raise SassTraceError(f"{name} must be a positive finite number", code="bad_request")
    argv, env_extra, how = _cli()
    auto_dir = not out_dir
    out_dir = out_dir or tempfile.mkdtemp(prefix="kbox_sasstrace.")
    cmd = list(argv) + ["sass-trace", target, "--kernel", kernel, "--out", out_dir,
                        "--profile", profile]
    if warps is not None:
        cmd += ["--warps", f"{first},{count}"]
    for flag, value in (("--arch", arch), ("--grid", grid_text),
                        ("--block", block_text), ("--plan-file", plan), ("--shape", shape),
                        ("--source", source), ("--boundary", boundary)):
        if value is not None:
            cmd += [flag, value]
    if shmem is not None:
        cmd += ["--shmem", str(int(shmem))]
    if ring_bytes is not None:
        cmd += ["--ring-bytes", str(ring_bytes)]
    if rows_range is not None:
        cmd += ["--range", f"{lo},{hi}"]
    if gpu_type:
        cmd += ["--gpu-type", gpu_type]
    if plan_only:
        cmd.append("--plan")
    if build_only:
        cmd.append("--build-only")
    if dispatch_timeout_s is not None:
        cmd += ["--timeout", str(dispatch_timeout_s)]
    if cta_text is not None:
        cmd += ["--cta", cta_text, "--warp", str(warp_in_cta)]
    if capture_mode != "checked":
        cmd += ["--capture-mode", capture_mode]
    if fence != "none":
        cmd += ["--fence", fence]
    if reads is not None:
        cmd += ["--reads", reads]
    if keep is not None:
        cmd += ["--keep", keep]
    for inc in includes:
        cmd += ["-I", inc]
    env = cli_env(env_extra)
    doc = _invoke_cli(
        cmd, verb="sass-trace", run=run_cli, env=env, how=how, args=args,
        timeout_s=timeout_s, budget_argv=lambda: ["--total-timeout", str(timeout_s)],
        out_dir=out_dir, auto_dir=auto_dir, kernel=kernel,
        suffix="sasstrace-plan" if plan_only else "sasstrace",
        build_only=build_only, err_cls=SassTraceError, schema=ERROR_SCHEMA)
    if not build_only:
        doc["_kbox"]["records_path"] = (os.path.join(out_dir, doc["records_file"])
                                        if doc.get("records_file") else None)
    return doc


def sass_trace_records(doc_path: str, *, warp: Optional[int] = None, lanes=None,
                       offset: int = 0, limit: int = 1024, fmt: str = "rows",
                       timeout_s: float = 300.0):
    """One page of one warp's records of the capture at ``doc_path``: ``warp`` None for
    the first traced warp, ``lanes`` a list, a range string ("0-7") or None. ``fmt``
    "rows" (a dict per record), "columns" (the UI's form), "csv" or "table". Refusals
    raise :class:`SassTraceError`."""
    if fmt not in FORMATS:
        raise SassTraceError(f"fmt must be one of {FORMATS}", code="bad_request")
    if warp is not None and (isinstance(warp, bool) or type(warp) is not int or warp < 0):
        raise SassTraceError("warp must be a global warp index (int) or None", code="bad_request")
    for name, value in (("offset", offset), ("limit", limit)):
        if isinstance(value, bool) or type(value) is not int or value < 0:
            raise SassTraceError(f"{name} must be a non-negative integer", code="bad_request")
    lanes_text = _lanes_text(lanes)
    argv, env_extra, how = _cli()
    args = ["sass-trace-get", doc_path, "--offset", str(offset),
            "--limit", str(limit), "--format", fmt]
    if warp is not None:
        args += ["--warp", str(warp)]
    if lanes_text is not None:
        args += ["--lanes", lanes_text]
    try:
        proc = run_kscope_cli(args, resolved=(argv, env_extra, how),
                              timeout_s=timeout_s, runner=run_cli)
    except subprocess.TimeoutExpired as exc:
        raise SassTraceError(f"sass-trace-get timed out after {timeout_s:.0f}s",
                             code="timeout") from exc
    except OSError as exc:
        raise SassTraceError(f"sass-trace-get could not run {argv[0]!r} ({how}): {exc}",
                             code="unavailable") from exc
    if proc.returncode != 0:
        raise SassTraceError((proc.stdout or "").strip()[-2000:] or (proc.stderr or "").strip()[-2000:]
                             or f"sass-trace-get exited {proc.returncode}",
                             code="bad_request" if proc.returncode == 2 else "sasstrace_failed")
    if fmt in ("csv", "table"):
        return proc.stdout
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise SassTraceError(f"sass-trace-get wrote no JSON page: {exc}\n"
                             f"{(proc.stdout or '')[-1500:]}") from exc
