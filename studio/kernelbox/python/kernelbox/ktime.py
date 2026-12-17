"""``kernelbox.ktime``: automated SASS timing of one kernel (docs/KTIME_PLAN.md).

A thin subprocess seam over the KernelScope CLI (``lineinfo-split ktime``), resolved as inline SASS
resolves it: ``KSCOPE_INLINE_SASS_CLI``, the console script on PATH, then a sibling checkout. The
CLI instruments the cubin, runs base and shards through the KernelBox MCP boundary and writes
``<out>/<kernel>.ktime.json`` (``kernelscope/ktime@1``; a name over 128 bytes is capped by
``rsi_core.names.cap_stem``), which :func:`ktime` returns parsed:

    doc = ktime("k.cu", "k_main", plan="k.toml", boundary="modal")"""
from __future__ import annotations

import json
import numbers
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Optional, Sequence

from rsi_core import names as _names

from ._kscope_cli import InlineSassError, cli_env, inline_sass_cli
from rsi_core import pidreclaim


class KtimeError(RuntimeError):
    """The CLI refused or failed: ``code`` is its refusal code (D13) or ``ktime_failed``;
    ``stage`` is "plan", "build" or "run" when known."""

    def __init__(self, message, code="ktime_failed", stage=None, detail=None):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.detail = detail or {}


ERROR_SCHEMA = "kernelscope/ktime_error@1"
# The engine's bounds (lineinfo_split.ktime.model), which this seam cannot import; kernelscope's
# test_ktime_selection pins them equal.
RING_MIN_BYTES, RING_MAX_BYTES = 64, 131072
GLOBAL_RING_MAX_BYTES = 1 << 20
# lineinfo_split.ktime.schedule.VALUES, which this seam cannot import either;
# kernelscope's test_ktime_selection pins them equal. A value rides to the CLI as asked, and the
# CLI plans its default ("repair") as no value.
SCHEDULES = ("proven", "repair", "reschedule", "force")
# How the CLI announces an arch it resolved; forwarded to this process's stderr.
ARCH_LINE = "lineinfo-split: arch "


def _refusal(path: str, schema: str = ERROR_SCHEMA) -> dict:
    """The ``schema`` record the CLI wrote at ``path`` for this run (``{code, stage, message[,
    detail]}``), or ``{}``. Prose is never parsed."""
    try:
        with open(path) as f:
            rec = json.load(f)
        out = {k: rec[k] for k in ("code", "stage", "message")}
        if rec.get("schema") != schema or not all(
                isinstance(v, str) for v in out.values()) or not all(
                out[k] for k in ("code", "stage")):
            return {}
        if isinstance(rec.get("detail"), dict):
            out["detail"] = rec["detail"]
    except (OSError, ValueError, TypeError, KeyError):
        return {}
    return out


def run_cli(cmd, *, timeout, env):
    """Own the CLI's process group, including tools that inherit it, through cleanup."""
    if not hasattr(os, "killpg"):
        raise OSError("ktime process-group deadlines require a POSIX host")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, env=env, start_new_session=True) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
        finally:
            try:
                pidreclaim.signal_group(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _invoke_cli(cmd: list, *, verb: str, run, env: dict, how: str, args,
                timeout_s: float, budget_argv, out_dir: str, auto_dir: bool,
                kernel: str, suffix: str, build_only: bool, err_cls,
                schema: str, summary: bool = False) -> dict:
    """Run one ``lineinfo-split <verb>`` capture and load its document (ktime and sass_trace).

    The args file and refusal record live in a fresh private directory, so concurrent calls
    sharing ``out_dir`` never share them. A refusal raises ``err_cls`` with the CLI's record,
    else its output; an ``out_dir`` this call created is removed on refusal but kept on timeout
    (the message names it). ``build_only`` returns ``{built, stdout, out_dir}``; else the
    document gains ``_kbox`` = ``{path, stdout, how}`` (and a ktime run measured on a changed
    kernel or an unverified build leads with ``schedule_label``), or with ``summary`` the CLI's
    ``--summary-file`` is returned instead."""
    try:
        with tempfile.TemporaryDirectory(prefix=f"kbox_{suffix}_err.") as err_dir:
            err_path = os.path.join(err_dir, "error.json")
            sum_path = os.path.join(err_dir, "summary.json") if summary else None
            if sum_path is not None:
                cmd += ["--summary-file", sum_path]
            if args is not None:
                args_path = os.path.join(err_dir, "args.json")
                with open(args_path, "w", encoding="utf-8") as f:
                    json.dump([dict(a, seed_bytes=list(a["seed_bytes"]))
                               if isinstance(a, dict) and isinstance(a.get("seed_bytes"), (bytes, bytearray))
                               else a for a in args], f)
                cmd += ["--args-file", args_path]
            cmd += ["--error-file", err_path, *budget_argv()]
            try:
                proc = run(cmd, env=env, timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                raise err_cls(f"{verb} timed out after {timeout_s:.0f}s; "
                              f"files may already have been saved under {out_dir}. "
                              "The local process group was stopped; this does not "
                              "establish remote cancellation.", code="timeout") from exc
            except OSError as exc:
                raise err_cls(f"{verb} could not run {cmd[0]!r} ({how}): {exc}",
                              code="unavailable") from exc
            text = (proc.stdout or "") + (proc.stderr or "")
            for line in (proc.stderr or "").splitlines():
                # The arch the CLI resolved and where from: a person must see it.
                if line.startswith(ARCH_LINE):
                    print(line, file=sys.stderr, flush=True)
            if proc.returncode != 0:
                refusal = _refusal(err_path, schema)
                if not refusal and proc.returncode == 2 and "unrecognized arguments:" in text:
                    raise err_cls(
                        f"The selected CLI ({how}) does not support this {verb} invocation; "
                        f"update KernelScope with KernelBox. {text.strip()[-1500:]}",
                        code="unavailable")
                raise err_cls(refusal.get("message") or text.strip()[-2000:]
                              or f"{verb} exited {proc.returncode}",
                              **({"code": refusal["code"]} if refusal else {}),
                              **({"detail": refusal["detail"]}
                                 if refusal.get("detail") else {}),
                              stage=refusal.get("stage"))
            if sum_path is not None and not build_only:
                try:
                    with open(sum_path) as f:
                        view = json.load(f)
                    if not isinstance(view, dict):
                        raise ValueError("not a JSON object")
                except (OSError, ValueError) as exc:
                    raise err_cls(f"{verb} wrote no summary at {sum_path}: {exc}\n"
                                  f"{text[-1500:]}") from exc
                view["_kbox"] = {"path": view.get("path"), "stdout": proc.stdout, "how": how}
                return view
        if build_only:
            return {"built": True, "stdout": proc.stdout, "out_dir": out_dir}
        # The CLI caps a long kernel name the same way (lineinfo_split.cli._kernel_out).
        path = os.path.join(out_dir, f"{_names.cap_stem(kernel)}.{suffix}.json")
        try:
            with open(path) as f:
                doc = json.load(f)
        except (OSError, ValueError) as exc:
            raise err_cls(f"{verb} wrote no readable document at {path}: {exc}\n"
                          f"{text[-1500:]}") from exc
    except err_cls as exc:
        if auto_dir and exc.code != "timeout":
            shutil.rmtree(out_dir, ignore_errors=True)
        raise
    # a run measured on a changed kernel or an unverified build leads with its label, ahead
    # of every number; a document of your kernel is returned as the CLI wrote it
    sched = doc.get("schedule") if isinstance(doc, dict) else None
    label = sched.get("label") if isinstance(sched, dict) else None
    if isinstance(label, str) and label:
        doc = {"schedule_label": label, **doc}
    doc["_kbox"] = {"path": path, "stdout": proc.stdout, "how": how}
    return doc


def _dim(d) -> str:
    if isinstance(d, numbers.Integral) and not isinstance(d, bool):
        values = [d]
    else:
        if isinstance(d, (str, bytes, dict)):
            raise KtimeError("launch dimensions must be positive integers", code="bad_request")
        try:
            values = list(d)
        except TypeError as exc:
            raise KtimeError("launch dimensions must be positive integers", code="bad_request") from exc
    if not 1 <= len(values) <= 3 or any(isinstance(v, bool)
            or not isinstance(v, numbers.Integral) or v < 1 for v in values):
        raise KtimeError("launch dimensions need 1-3 positive integers", code="bad_request")
    return ",".join(str(int(v)) for v in values)


def ktime(target: str, kernel: str, *, arch: Optional[str] = None,
          grid=None, block=None, args: Optional[Sequence[dict]] = None,
          plan: Optional[str] = None, source: Optional[str] = None,
          shape: Optional[str] = None,
          boundary: Optional[str] = None,
          shmem: Optional[int] = None, cooperative: bool = False,
          ring_bytes: Optional[int] = None,
          ring_storage: str = "smem",
          ring_scope: str = "loops",
          num_sms: Optional[int] = None, readback_bytes: Optional[int] = None,
          gpu_type: Optional[str] = None, out_dir: Optional[str] = None,
          persistent: bool = False, wait_shape: str = "auto",
          loops: str = "last", exit_yield: str = "free-warp",
          points: Optional[dict] = None, quick: bool = False,
          classes: Optional[Sequence[str]] = None,
          sections=None,
          warps: Optional[dict] = None,
          max_shards: int = 8, max_registers: Optional[int] = None,
          register_mode: Optional[str] = None,
          homes: Optional[str] = None,
          latency: Optional[str] = None,
          timebase: Optional[str] = None,
          gpu_state: Optional[str] = None,
          gpu_state_ms: Optional[int] = None,
          capture_mode: Optional[str] = None,
          log_overflow: Optional[str] = None,
          log_k: Optional[int] = None,
          spill: Optional[bool] = None,
          dual_copy: Optional[str] = None,
          schedule: Optional[str] = None,
          store_width: Optional[str] = None,
          store_cache: Optional[str] = None,
          ur_capture: Optional[str] = None,
          pristine_cubin: bool = False,
          plan_only: bool = False, build_only: bool = False,
          timeout_s: float = 1800.0, dispatch_timeout_s: Optional[float] = None,
          includes: Sequence[str] = (), return_doc: bool = True) -> dict:
    """Time ``kernel`` in ``target`` (a .cu or .cubin) on the GPU; every option maps to the
    ``lineinfo-split ktime`` flag of the same name, and None keeps the CLI's default.

    ``arch`` None lets the CLI choose (a .cubin's own, else the selected boundary's GPU) and it
    says which on stderr. ``plan`` is a TOML launch plan (docs/LAUNCH_PLAN.md) in place of ``args``
    (the run_cubin@1 args_spec); ``grid``, ``block``, ``shmem``, ``gpu_type`` and
    ``dispatch_timeout_s`` given here outrank it; ``source`` is a .cubin's .cu, ``shape`` one of
    the plan's shapes. ``loops``: "last", "immediate" or "ring" ("stats" and "totals" were
    removed: "last" records each loop's start clock and iteration count). ``points`` (D5/D6)
    holds ``force``, ``skip``, ``kinds``, ``anchors``, ``quick_priority``, ``classes`` (D2.2),
    ``opcodes`` with ``opcode_rule`` ("own", the default, or "any"), ``sass_blocks`` (D2.3),
    ``marks`` (D2.4) and ``sections`` (D2.5), rows named by PC (``"0x310"``), ``"#41"`` or 0-based
    index; ``classes`` and ``sections`` merge into it. ``quick`` builds one shard. ``warps``
    (D11) selects ``ctas``, ``smids``, ``early``/``late`` units ``by`` entry or exit;
    ``max_warps`` is counted mode.

    ``register_mode``, ``max_registers``, ``homes``, ``latency`` (D4.6), ``timebase``,
    ``gpu_state`` and ``gpu_state_ms`` (D12, :mod:`kerneltools.gpu_state`), ``store_width``,
    ``store_cache``, ``ur_capture`` and ``capture_mode`` ("detailed", "lifetime", "hang" (D15):
    every stamp stored as taken, one launch under a watchdog, so a deadlocked kernel still shows
    where every warp is; or "direct" (D17): each stamp stored from a register dead around its
    point) pass through. Direct only: ``log_overflow`` ("ring" keeps the last K firings, "cap"
    the first K-1 and the latest) and ``log_k`` (K, a power of two from 16 to 4096; None
    is the largest K whose log fits half the read-back budget) shape ``loops="immediate"``'s
    per-warp log; ``spill`` (D19) spills live registers to the stack (STL/LDL) where a site has
    too few dead ones, None takes ``KTIME_SPILL`` and False is off whatever it says.
    ``dual_copy`` (D18, direct with a warp filter): "auto" (the CLI's default) builds the dual
    copy and falls back to the single copy when it refuses, "on" makes its refusal the build's,
    "off" builds the single copy.
    ``schedule`` says what of your kernel ktime may change when the scheduler cannot
    prove its build: "proven" changes only ktime's own rows and refuses an unproven pair;
    "repair" (the CLI's default) frees that pair's own rows of your kernel, builds again and
    labels the run as measured on a changed kernel; "reschedule" lets the scheduler re-solve the
    kernel's control words, labelled the same way; "force" ships an unproven pair of the
    compiler's own rows and labels the run unverified. The document's ``schedule`` block holds
    the label and every changed row or forced pair, and a labelled run's returned document has
    ``schedule_label`` as its first key. A hang capture builds as "proven" whatever ``schedule``
    says, so it sends none.
    ``pristine_cubin`` marks a .cubin as unedited compiler output, so hazards ptxas's own schedule
    has are waived as warnings (D7). ``timeout_s`` is one absolute deadline including startup and
    compile.

    Returns the ``kernelscope/ktime@1`` document; ``plan_only`` a ``ktime_plan@1`` preview;
    ``build_only`` ``{"built", "stdout", "out_dir"}`` with no GPU; ``return_doc=False`` the
    ``kernelscope/ktime_summary@1`` lens with the stored document's ``path``. Raises
    :class:`KtimeError` with the CLI's refusal record, else ``ktime_failed``."""
    # Types only: the CLI and engine own numeric policy. None: the plan's
    # value, else the CLI's default.
    grid_text = None if grid is None else _dim(grid)
    block_text = None if block is None else _dim(block)
    if shmem is not None and (isinstance(shmem, bool)
                              or not isinstance(shmem, numbers.Integral)):
        raise KtimeError("shmem must be an integer", code="bad_request")
    if shape is not None and plan is None:
        raise KtimeError("shape names a shape of a plan: give plan=")
    if plan is not None and args is not None:
        raise KtimeError("args and plan are two spellings of one launch: "
                         "pass one", code="bad_request")
    for name, value in (("plan", plan), ("source", source),
                        ("boundary", boundary), ("arch", arch)):
        if value is not None and (not isinstance(value, str) or not value):
            raise KtimeError(f"{name} must be a non-empty string or None",
                             code="bad_request")
    if isinstance(store_width, int) and not isinstance(store_width, bool):
        store_width = str(store_width)          # 128 / 256, the CLI's words
    for name, value, allowed in (("store_width", store_width, ("auto", "128", "256")),
                                 ("store_cache", store_cache, ("normal", "evict-first", "evict-last")),
                                 ("ur_capture", ur_capture, ("auto", "courier"))):
        if value is not None and value not in allowed:
            raise KtimeError(f"{name} must be one of {', '.join(allowed)}; "
                             f"got {value!r}", code="ktime_selection")
    if not isinstance(cooperative, bool):
        raise KtimeError("cooperative must be true or false", code="bad_request")
    if not isinstance(pristine_cubin, bool):
        raise KtimeError("pristine_cubin must be true or false", code="bad_request")
    if num_sms is not None and (type(num_sms) is not int or num_sms < 1):
        raise KtimeError("num_sms must be a positive integer", code="bad_request")
    if readback_bytes is not None and (type(readback_bytes) is not int
                                       or readback_bytes < 1):
        raise KtimeError("readback_bytes must be a positive integer",
                         code="bad_request")
    if ring_storage not in ("smem", "global"):
        raise KtimeError(f"ring_storage must be 'smem' or 'global'; got {ring_storage!r}",
                         code="ktime_selection")
    if ring_scope not in ("loops", "all"):
        raise KtimeError(f"ring_scope must be 'loops' or 'all'; got {ring_scope!r}",
                         code="ktime_selection")
    if ring_storage != "smem" and capture_mode not in ("direct", "lifetime") and loops not in ("ring", "early"):
        raise KtimeError(f"ring_storage {ring_storage!r} applies to loops='ring' or 'early' only",
                         code="ktime_selection")
    if ring_scope != "loops" and capture_mode not in ("direct", "lifetime") and loops not in ("ring", "early"):
        raise KtimeError(f"ring_scope {ring_scope!r} applies to loops='ring' or 'early' only",
                         code="ktime_selection")
    max_ring_bytes = GLOBAL_RING_MAX_BYTES if ring_storage == "global" else RING_MAX_BYTES
    if ring_bytes is not None and (
            isinstance(ring_bytes, bool) or type(ring_bytes) is not int
            or ring_bytes < RING_MIN_BYTES or ring_bytes > max_ring_bytes
            or ring_bytes & (ring_bytes - 1)):
        raise KtimeError(f"ring_bytes must be a power of two from "
                         f"{RING_MIN_BYTES} to {max_ring_bytes} or None (the "
                         f"plan sizes it), not {ring_bytes!r}",
                         code="bad_request")
    if type(max_shards) is not int:
        raise KtimeError("max_shards must be an integer", code="bad_request")
    if max_registers is not None and type(max_registers) is not int:
        raise KtimeError("max_registers must be an integer or None",
                         code="ktime_selection")
    if register_mode is not None and register_mode not in (
            "no-change", "same-occupancy", "same-waves", "lower-occupancy"):
        raise KtimeError("register_mode must be one of no-change, same-occupancy, same-waves, "
                         f"lower-occupancy; got {register_mode!r}", code="ktime_selection")
    if homes is not None and homes not in ("auto", "auto-unsafe", "uniform", "register"):
        raise KtimeError("homes must be one of auto, auto-unsafe, uniform, register; "
                         f"got {homes!r}", code="ktime_selection")
    if latency is not None and latency not in ("exposed", "total", "total-global"):
        raise KtimeError("latency must be one of exposed, total, total-global; "
                         f"got {latency!r}", code="ktime_selection")
    if timebase is not None and timebase not in ("on", "off"):
        raise KtimeError("timebase must be one of on, off; "
                         f"got {timebase!r}", code="ktime_selection")
    if gpu_state is not None and gpu_state not in ("off", "idle", "load"):
        raise KtimeError("gpu_state must be one of off, idle, load; "
                         f"got {gpu_state!r}", code="ktime_selection")
    if gpu_state_ms is not None:
        from kerneltools.gpu_state import MAX_MS, MIN_MS
        if (isinstance(gpu_state_ms, bool) or type(gpu_state_ms) is not int
                or not MIN_MS <= gpu_state_ms <= MAX_MS):
            raise KtimeError(f"gpu_state_ms must be an int from {MIN_MS} to "
                             f"{MAX_MS}; got {gpu_state_ms!r}",
                             code="ktime_selection")
        if gpu_state in (None, "off"):
            raise KtimeError("gpu_state_ms is how long the GPU-state kernel "
                             "runs: name gpu_state idle or load, or leave "
                             "gpu_state_ms out", code="ktime_selection")
    if capture_mode is not None and capture_mode not in ("detailed", "lifetime", "hang", "direct"):
        raise KtimeError("capture_mode must be one of detailed, lifetime, hang, direct; "
                         f"got {capture_mode!r}", code="ktime_selection")
    if log_overflow is not None and log_overflow not in ("ring", "cap"):
        raise KtimeError("log_overflow must be one of ring, cap; "
                         f"got {log_overflow!r}", code="ktime_selection")
    if log_k is not None and (type(log_k) is not int or not 16 <= log_k <= 4096
                              or log_k & (log_k - 1)):
        raise KtimeError("log_k must be a power of two from 16 to 4096 or None "
                         f"(the read-back budget's K), not {log_k!r}",
                         code="ktime_selection")
    if spill is not None and not isinstance(spill, bool):
        raise KtimeError(f"spill must be true, false or None, not {spill!r}",
                         code="ktime_selection")
    if spill and capture_mode != "direct":
        raise KtimeError("spill (D19) places for capture_mode 'direct' only; "
                         f"got capture_mode {capture_mode!r}",
                         code="ktime_selection")
    if dual_copy not in (None, "auto", "on", "off"):
        raise KtimeError(f"dual_copy must be one of auto, on, off or None, not {dual_copy!r}",
                         code="ktime_selection")
    if dual_copy not in (None, "auto") and capture_mode != "direct":
        raise KtimeError("dual_copy (D18) chooses how a warp-filtered direct capture builds; "
                         f"got capture_mode {capture_mode!r}", code="ktime_selection")
    if schedule is not None and schedule not in SCHEDULES:
        raise KtimeError(f"schedule must be one of {', '.join(SCHEDULES)} or None, not "
                         f"{schedule!r}", code="ktime_selection")
    if not isinstance(plan_only, bool) or not isinstance(build_only, bool):
        raise KtimeError("plan_only and build_only must be true or false", code="bad_request")
    if not isinstance(return_doc, bool):
        raise KtimeError("return_doc must be true or false", code="bad_request")
    if plan_only and build_only:
        raise KtimeError("plan_only and build_only are mutually exclusive", code="bad_request")
    for name, value in (("timeout_s", timeout_s), ("dispatch_timeout_s", dispatch_timeout_s)):
        if name == "dispatch_timeout_s" and value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 < value <= sys.float_info.max):
            raise KtimeError(f"{name} must be a positive finite number", code="bad_request")
    if loops in ("stats", "totals"):
        # KernelScope's D8 removal, refused here by the same code before any subprocess.
        raise KtimeError(f"loops {loops!r} was removed: 'last' (the default) now records each "
                         f"loop's start clock and iteration count",
                         code="ktime_loop_mode_removed")
    if loops not in ("last", "immediate", "ring", "early"):
        raise KtimeError(f"loops must be 'last', 'immediate', 'ring' or 'early', not {loops!r}",
                         code="bad_request")
    if exit_yield not in ("work-first", "free-warp"):
        raise KtimeError(f"exit_yield must be 'work-first' or 'free-warp', "
                         f"not {exit_yield!r}", code="bad_request")
    # A bad selection refuses with the engine's own code and words on every surface (D13).
    if points is not None and not isinstance(points, dict):
        raise KtimeError("'points' must be an object with the keys force, "
                         "skip, kinds, classes, anchors, quick_priority, sass_blocks, "
                         "marks, opcodes, opcode_rule, sections", code="ktime_selection")
    if classes is not None:
        if isinstance(classes, (str, bytes)) or not isinstance(classes, Sequence):
            raise KtimeError("classes must be a list of point class names "
                             "(see the ktime topic in KernelScope MCP help)", code="ktime_selection")
        # The engine validates the names; here they only merge into points.
        points = {**(points or {}), "classes": list(classes)}
    if sections is not None:
        # D2.5: the engine's parser judges the ranges.
        if "sections" in (points or {}):
            raise KtimeError("sections and points['sections'] both name the "
                             "profiled sections; give one",
                             code="ktime_selection")
        points = {**(points or {}), "sections": sections}
    if not isinstance(quick, bool):
        raise KtimeError("'quick' must be true or false",
                         code="ktime_selection")
    if warps is not None and not isinstance(warps, dict):
        raise KtimeError("'warps' must be an object with the keys ctas, "
                         "smids, max_warps, early, late, unit, by, tail_ctas, warp_in_cta, "
                         "warp_ranges, cta_ranges",
                         code="ktime_selection")
    try:
        argv, env_extra, how = inline_sass_cli()
    except InlineSassError as e:
        raise KtimeError(str(e), code="unavailable") from e
    auto_dir = not out_dir
    out_dir = out_dir or tempfile.mkdtemp(prefix="kbox_ktime.")
    cmd = list(argv) + ["ktime", target, "--kernel", kernel,
                        "--out", out_dir, "--wait-shape", wait_shape,
                        "--loops", loops, "--exit-yield", exit_yield,
                        "--max-shards", str(max_shards)]
    for flag, value in (("--arch", arch), ("--grid", grid_text),
                        ("--block", block_text), ("--plan-file", plan), ("--shape", shape),
                        ("--source", source), ("--boundary", boundary),
                        ("--store-width", store_width),
                        ("--store-cache", store_cache),
                        ("--ur-capture", ur_capture)):
        if value is not None:
            cmd += [flag, value]
    if shmem is not None:
        cmd += ["--shmem", str(int(shmem))]
    if loops in ("ring", "early"):
        if ring_bytes is not None:
            cmd += ["--ring-bytes", str(ring_bytes)]
        if ring_storage != "smem":
            cmd += ["--ring-storage", ring_storage]
        if ring_scope != "loops":
            cmd += ["--ring-scope", ring_scope]
    if readback_bytes is not None:
        cmd += ["--readback-bytes", str(readback_bytes)]
    if cooperative:
        cmd.append("--cooperative")
    if num_sms is not None:
        cmd += ["--num-sms", str(num_sms)]
    if max_registers is not None:
        cmd += ["--max-registers", str(max_registers)]
    if register_mode is not None:
        cmd += ["--register-mode", register_mode]
    if homes is not None:
        cmd += ["--homes", homes]
    if latency is not None:
        cmd += ["--latency", latency]
    if timebase is not None:
        cmd += ["--timebase", timebase]
    if gpu_state is not None:
        cmd += ["--gpu-state", gpu_state]
    if gpu_state_ms is not None:
        cmd += ["--gpu-state-ms", str(gpu_state_ms)]
    if capture_mode is not None:
        cmd += ["--capture-mode", capture_mode]
    if log_overflow is not None:
        cmd += ["--log-overflow", log_overflow]
    if log_k is not None:
        cmd += ["--log-k", str(log_k)]
    if spill is True:
        cmd.append("--spill")
    elif spill is False:
        # an explicit no beats the process default (KTIME_SPILL=1)
        cmd.append("--no-spill")
    if dual_copy is not None:
        cmd += ["--dual-copy", dual_copy]
    if schedule is not None and capture_mode != "hang":
        # a hang capture builds as proven whatever schedule says, so it sends none
        cmd += ["--schedule", schedule]
    if pristine_cubin:
        cmd.append("--pristine-cubin")
    if plan_only:
        cmd.append("--plan")
    if dispatch_timeout_s is not None:
        cmd += ["--timeout", str(dispatch_timeout_s)]
    if points:
        cmd += ["--points", json.dumps(points)]
    if quick:
        cmd.append("--quick")
    if warps:
        cmd += ["--warps", json.dumps(warps)]
    if gpu_type:
        cmd += ["--gpu-type", gpu_type]
    if persistent:
        cmd.append("--persistent")
    if build_only:
        cmd.append("--build-only")
    for inc in includes:
        cmd += ["-I", inc]
    env = cli_env(env_extra, {"KSCOPE_KTIME_GROUP_OWNED": "1"})
    suffix = "ktime-plan" if plan_only else "ktime"
    return _invoke_cli(
        cmd, verb="ktime", run=run_cli, env=env, how=how, args=args,
        timeout_s=timeout_s,
        budget_argv=lambda: ["--deadline", str(time.monotonic() + timeout_s)],
        out_dir=out_dir, auto_dir=auto_dir, kernel=kernel, suffix=suffix,
        build_only=build_only, err_cls=KtimeError, schema=ERROR_SCHEMA,
        summary=not (return_doc or plan_only or build_only))
