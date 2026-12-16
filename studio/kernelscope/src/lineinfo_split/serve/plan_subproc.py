"""The python-plan evaluator child: a minimal environment, bounded output, a group kill."""
from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import threading
import time
from typing import Optional, Tuple

from ..plan_eval import PlanError
from .validate import _ms

_log = logging.getLogger(__name__)


# The evaluator's environment is minimal: the serve carries boundary credentials and every
# KSCOPE_* knob, and a plan is user code. Extend by name, never by copying os.environ.
_EVAL_ENV_KEEP = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR",
                  "TMP", "TEMP", "VIRTUAL_ENV", "USER", "LOGNAME")
# torch's import alone maps 1-2 GB, so the address-space cap is generous but finite.
EVAL_MAX_MEM_BYTES = int(os.environ.get("KSCOPE_PLAN_EVAL_MEM_BYTES",
                                        str(8 << 30)))
EVAL_MAX_FILE_BYTES = int(os.environ.get("KSCOPE_PLAN_EVAL_FILE_BYTES", str(4 << 30)))
EVAL_MAX_OUTPUT_CHARS = 200_000          # stdout/stderr read from the child


def _eval_env() -> dict:
    env = {k: os.environ[k] for k in _EVAL_ENV_KEEP if k in os.environ}
    # The evaluator must import the same kerneltools the dispatch uses (else the eval digest and the
    # shipped recipe come from two versions) and rsi_core (sasspatch needs it). KernelScope imports
    # nothing of KernelBox (KERNELTOOLS step 1b), so kernelbox is not among them. The helper locates
    # each without importing it, so the serve process still imports nothing, and leaves out an
    # absent one, whose users refuse in words. Nothing is inherited: a plan is user code, so the
    # evaluator's path is only these roots.
    from rsi_core.paths import child_pythonpath
    env["PYTHONPATH"] = child_pythonpath(("lineinfo_split", "kerneltools", "rsi_core"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    # `python -m` would put the working directory, which is the plan's own directory, first on
    # sys.path, so a json.py or shutil.py beside the plan would run in place of the module that
    # plan_eval imports at startup, before the trust check. plan_eval.evaluate puts the directory
    # back once the plan has passed that check.
    env["PYTHONSAFEPATH"] = "1"
    env["KSCOPE_PLAN_EVAL_MEM_BYTES"] = str(EVAL_MAX_MEM_BYTES)
    env["KSCOPE_PLAN_EVAL_FILE_BYTES"] = str(EVAL_MAX_FILE_BYTES)
    # A plan is bounded host work. Automatic BLAS/Rayon pools can exhaust its address-space cap
    # on a many-core host before computing even a small fill digest.
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    # the serve's mode reaches the plan too: rsi_core refuses every KernelBox call under it, and
    # with discovery off the plan cannot find a token in HOME
    from rsi_core import serve_mode
    if serve_mode.CPU_ONLY_ENV in os.environ:
        env[serve_mode.CPU_ONLY_ENV] = os.environ[serve_mode.CPU_ONLY_ENV]
    if serve_mode.cpu_only():
        env["KBOX_MCP_DISCOVER"] = "0"
        env["KBOX_MCP_OFFLINE"] = "1"
    return env


_EXIT_POLL_S = 0.05
# After the evaluator exits, only a detached grandchild can still write: drain until quiet.
_DRAIN_QUIET_S = 0.05
_DRAIN_MAX_S = 2.0


def _collect(proc, payload: str, timeout: float) -> Tuple[str, str]:
    """``(stdout, stderr)`` of the evaluator, fed ``payload`` on stdin.

    Waits for the evaluator's exit, not EOF (as communicate() does): a child the plan started holds
    the pipes open, and the plan's own error then read as a timeout. After the exit the group is
    killed and the pipes drained without waiting for EOF, since a child in its own session survives
    the kill. Reads use os.read after select: a text stream's read(n) blocks until n chars or EOF.
    ``subprocess.TimeoutExpired`` propagates; the caller kills the group.
    """
    import selectors

    def feed():
        with contextlib.suppress(OSError, ValueError):
            proc.stdin.write(payload)
            proc.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    raw = {"out": [], "err": []}
    sel = selectors.DefaultSelector()
    for key, stream in (("out", proc.stdout), ("err", proc.stderr)):
        sel.register(stream.fileno(), selectors.EVENT_READ, key)

    def pump(wait: float) -> bool:
        got = False
        for k, _ in sel.select(wait):
            try:
                data = os.read(k.fd, 65536)
            except BlockingIOError:
                continue
            except OSError:
                data = b""
            if data:
                raw[k.data].append(data)
                got = True
            else:
                sel.unregister(k.fd)
        return got

    deadline = time.monotonic() + timeout
    try:
        while proc.poll() is None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            if sel.get_map():
                pump(min(left, _EXIT_POLL_S))
            else:
                proc.wait(timeout=left)      # both pipes at EOF: just wait
        _kill_group(proc, only_if_running=True)
        drain_end = time.monotonic() + _DRAIN_MAX_S
        while sel.get_map() and time.monotonic() < drain_end:
            if not pump(_DRAIN_QUIET_S):
                break
    finally:
        sel.close()
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError):
                stream.close()

    def text(key, stream):
        enc = getattr(stream, "encoding", None) or "utf-8"
        out = b"".join(raw[key]).decode(enc, errors="replace")
        # the universal newlines the text-mode Popen promised
        return out.replace("\r\n", "\n").replace("\r", "\n")

    return text("out", proc.stdout), text("err", proc.stderr)


def _kill_group(proc, only_if_running: bool = False):
    """Kill the evaluator's process group; ``only_if_running`` is the post-eval sweep of grandchildren."""
    if proc is None:
        return
    # The child leads its own session, so its pid is the pgid, and POSIX keeps a pid reserved as a
    # group id while any member lives. Never os.getpgid(): it raises ESRCH once the child is reaped.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        if only_if_running:
            return
        with contextlib.suppress(OSError):
            proc.kill()
    if not only_if_running:
        with contextlib.suppress(Exception):     # reaped already, or past the wait: gone either way
            proc.wait(timeout=5)


def _evaluate_declarative(job: dict, rj: str, t0: float, deadline: Optional[float] = None) -> dict:
    """The toml plan in this process: the subprocess's resolver minus the user code. ``deadline`` (a ktime check's)
    stops it at the next fill or digest chunk past it (plan_eval.evaluation_deadline), as the stage ``deadline``, and
    a check that gives way to another op stops at the same checkpoints (plan_eval.evaluation_gives_way), as the stage
    ``yield``."""
    from .. import plan_eval
    from .memnote import eval_memory, peak_kib
    peak0 = peak_kib()
    try:
        with plan_eval.evaluation_deadline(deadline):
            out = plan_eval.evaluate(job)
    except plan_eval.FillHashTimeout:
        _drop(rj)
        return {"ok": False, "stage": "deadline",
                "error": f"it stopped at its deadline after {time.monotonic() - t0:.1f} s", "elapsed_ms": _ms(t0)}
    except plan_eval.EvaluationGaveWay:
        _drop(rj)
        return {"ok": False, "stage": "yield",
                "error": f"it gave way after {time.monotonic() - t0:.1f} s to another op that waits for the plan's "
                         "evaluation lock", "elapsed_ms": _ms(t0)}
    except PlanError as e:
        _drop(rj)
        return {"ok": False, "stage": e.stage, "error": str(e),
                **({"code": e.code} if getattr(e, "code", None) else {}),
                "elapsed_ms": _ms(t0)}
    except MemoryError:
        _drop(rj)
        return {"ok": False, "stage": "contract",
                "error": "the plan's buffers do not fit in memory on the "
                         "serve host — shrink the counts", "elapsed_ms": _ms(t0)}
    except Exception as e:                   # a bug here, still structured
        import traceback
        _drop(rj)
        return {"ok": False, "stage": "eval",
                "error": f"{type(e).__name__}: {e}",
                "tb": traceback.format_exc()[-4000:], "elapsed_ms": _ms(t0)}
    if not out.get("ok"):
        _drop(rj)
    out["elapsed_ms"] = _ms(t0)
    out["memory"] = eval_memory(peak0, rj if out.get("ok") else None)
    return out


def _drop(path: str) -> None:
    """Remove a plan file an evaluation leaves stale. Only a file that is really not there counts as gone
    (as plan_files._unpublish has it); any other failure is logged, because a normal serve, which has no
    seal to refuse, keeps going with that file in place."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        _log.warning("plan file %s could not be removed: %s: %s", path, type(e).__name__, e)


def _per_gpu_summary(resolved: dict, bufs: list) -> dict:
    """``{"h5_every_gpu": {"gpus", "per_gpu_bytes", "bytes"}}``: how much the plan's per-GPU
    copies add to a run's .h5 at most, each buffer sized as the run sizes it
    (abi.per_gpu_copy_elems)."""
    from ..abi import ELEM_BYTES, per_gpu_copy_elems
    from ..sasspatch import _MAX_READBACK
    one = 0
    for a in bufs:
        rb = a.get("read_back")
        # the run never reads past _MAX_READBACK (serve/run/prepare.py:_launch_arguments)
        n = per_gpu_copy_elems(a.get("count"), None if rb is None else min(rb, _MAX_READBACK))
        one += n * ELEM_BYTES.get(a.get("elem"), 4)
    gpus = int(resolved["gpu_count"])
    return {"h5_every_gpu": {"gpus": gpus, "per_gpu_bytes": one, "bytes": one * gpus}}


def _summary(resolved: Optional[dict], default_gpu: Optional[str] = None) -> dict:
    """The pane's one-line summary source: what the plan resolves to."""
    if not resolved:
        return {}
    bufs = [a for a in resolved.get("args") or [] if a.get("kind") == "buffer"]
    # a symbolic grid's number where the GPU is known: "grid num_sms (= 148)"
    grid_num_sms = None
    try:
        from .. import gridsym
        mult, _rest = gridsym.split(resolved.get("grid"))
        if mult is not None:
            from .run import num_sms_for
            # a summary never probes, and num_sms_for reads only cached catalogs
            grid_num_sms, _why = num_sms_for(resolved.get("gpu_type") or default_gpu,
                                             exec_side=resolved.get("exec"))
    except Exception:
        grid_num_sms = None
    return {"grid": resolved.get("grid"), "block": resolved.get("block"),
            **({"grid_num_sms": grid_num_sms}
               if grid_num_sms is not None else {}),
            "shmem": resolved.get("shmem"), "buffers": len(bufs),
            "expected": [a["name"] for a in bufs if a.get("expected")],
            "gpu_type": resolved.get("gpu_type"),
            **({"allowed_arches": list(resolved["allowed_arches"])}
               if isinstance(resolved.get("allowed_arches"), list) and resolved["allowed_arches"] else {}),
            "gpu_count": resolved.get("gpu_count", 1),
            **({"multi_gpu": resolved["multi_gpu"]} if "multi_gpu" in resolved else {}),
            **(_per_gpu_summary(resolved, bufs) if resolved.get("h5_every_gpu_on") else {}),
            # whether a plain run is timed: a table with timed = false keeps its settings for timed runs only
            "bench": bool(resolved.get("bench")) and resolved.get("bench_timed") is not False,
            "cooperative": bool(resolved.get("cooperative")),
            "warp": (resolved.get("trace") or {}).get("warp"),
            # a set of warps in place of the one warp, as the plan wrote it
            **({"warps": resolved["trace"]["warps"]} if (resolved.get("trace") or {}).get("warps") is not None
               else {}),
            "format": resolved.get("format"),
            **({"shape_name": resolved["shape_name"],
                "shapes": list(resolved.get("shapes") or [])}
               if resolved.get("shape_name") else {}),
            **({"task": (resolved.get("task") or {}).get("name")}
               if resolved.get("task") else {}),
            **({"packs": {g: int((e or {}).get("bytes") or 0)
                          for g, e in resolved["packs"].items()}}
               if isinstance(resolved.get("packs"), dict)
               and resolved["packs"] else {}),
            # a run with side-pinned buffers is not the same experiment as one without
            **({"places": {str(a["name"]): a["place"] for a in bufs
                           if isinstance(a.get("place"), str) and a["place"]}}
               if any(isinstance(a.get("place"), str) and a["place"]
                      for a in bufs) else {}),
            "notes": resolved.get("notes") or []}
