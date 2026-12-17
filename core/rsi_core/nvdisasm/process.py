"""One nvdisasm process: spawn it, bound it, and read its verdict."""
from __future__ import annotations

import os
import re
import subprocess
import sys

from rsi_core import proc as _proc

from . import admission, nvbinary


# nvdisasm builds about 39 MB of tables in small steps before it reads a word. Asking glibc for the room
# at once made a listing take 310 ms instead of 405 ms in Modal's sandbox, where each step costs more.
_ONE_HEAP = {"MALLOC_TOP_PAD_": "67108864", "MALLOC_MMAP_THRESHOLD_": "1073741824",
             "MALLOC_TRIM_THRESHOLD_": "1073741824"}

# ---- one spawn ---------------------------------------------------------------------------------

def spawn(argv, *, timeout=None, out_cap=None, mem_cap=None, pass_fds=(), env=None,
           run_timeout=None, wait=True) -> str:
    """stdout of one capped nvdisasm run under a slot. Raises Error (never caches). ``timeout``
    covers the wait for a slot plus the run; ``run_timeout`` bounds the run alone. wait=False runs
    only on a slot free now (_slot)."""
    nvbinary._refuse_if_off()
    shown = " ".join(argv[1:-1])
    env = {**(os.environ if env is None else env), **_ONE_HEAP}
    cancel = getattr(admission._cancel, "event", None)
    if cancel is not None and cancel.is_set():
        raise nvbinary.Cancelled(f"nvdisasm {shown} cancelled before it ran")
    with admission._slot(timeout, wait) as left:
        by_run = run_timeout is not None and (left is None or run_timeout < left)
        limit = run_timeout if by_run else left
        try:
            if cancel is not None:
                out, err, rc = _run_cancellable(argv, limit, out_cap, mem_cap, pass_fds, env,
                                                cancel, shown)
            elif out_cap is None:
                p = _proc.run_unpaused(_proc.capped_argv(argv, mem_cap), capture_output=True,
                                       text=True, errors="replace", timeout=limit,
                                       pass_fds=pass_fds, env=env)
                out, err, rc = p.stdout, p.stderr, p.returncode
            else:
                out, err, rc = _proc.run_capped(argv, limit, out_cap, pass_fds=pass_fds,
                                                mem_cap=mem_cap)
        except subprocess.TimeoutExpired as e:
            admission._ran()
            raise nvbinary.Timeout(f"nvdisasm {shown} ran past its {run_timeout if by_run else timeout} s "
                          + ("run bound" if by_run else "budget"), cmd=list(argv),
                          tag="run-timeout" if by_run else "timeout",
                          timeout=run_timeout if by_run else timeout,
                          stderr=_text(e.stderr), output=_text(e.output),
                          truncated=bool(getattr(e, "truncated", False))) from None
        except _proc.OutputCapExceeded as e:
            admission._ran()
            raise nvbinary.Error(f"nvdisasm {shown} output exceeded {out_cap} bytes (runaway output): "
                        "killed, nothing stored", tag="output-cap", stderr=e.stderr,
                        returncode=e.returncode, output=e.output, truncated=True) from None
        except OSError as e:
            raise nvbinary.Error(f"cannot run {argv[0]}: {e}", tag="spawn") from None
    admission._ran()
    return _checked(shown, out, err, rc, mem_cap)


def _run_cancellable(argv, limit, out_cap, mem_cap, pass_fds, env, cancel, shown):
    """spawn's run for a thread with a cancel event: (stdout, stderr, rc) as subprocess.run or
    run_capped give them, the same TimeoutExpired past ``limit``, and Cancelled once ``cancel`` is
    set, with the child killed and reaped first."""
    if out_cap is not None:
        try:
            return _proc.run_capped(argv, limit, out_cap, pass_fds=pass_fds, mem_cap=mem_cap,
                                    cancel=cancel)
        except _proc.Cancelled:
            admission._ran()
            raise nvbinary.Cancelled(f"nvdisasm {shown} cancelled: killed") from None
    p = subprocess.Popen(_proc.capped_argv(argv, mem_cap), stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, errors="replace", pass_fds=pass_fds,
                         env=env)
    deadline = _proc.Deadline(limit)
    try:
        while True:
            step = deadline.slice(0.05)
            try:
                out, err = p.communicate(timeout=step)
                return out, err, p.returncode
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    p.kill()
                    p.communicate()
                    admission._ran()
                    raise nvbinary.Cancelled(f"nvdisasm {shown} cancelled: killed") from None
                if deadline.expired():
                    p.kill()
                    out, err = p.communicate()
                    raise subprocess.TimeoutExpired(p.args, limit, output=out,
                                                    stderr=err) from None
    finally:
        if p.poll() is None:            # an exception of our own: the child never outlives it
            p.kill()
            p.wait()


#: an allocation the address-space cap refused, in nvdisasm's own words: a refused allocation exits 1 with
#: "nvdisasm fatal : Memory allocation failure", or aborts on std::bad_alloc. Such a run judged nothing.
ALLOC_FAILED_RE = re.compile(
    r"bad_alloc|memory allocation fail|cannot allocate memory|out of memory|memory exhausted", re.I)


def _checked(shown, out, err, rc, mem_cap) -> str:
    """A run's stdout, or the Error its exit code or error lines make it."""
    if rc != 0:
        cap, hint = (_proc.mem_cap_bytes() if mem_cap is None else mem_cap), ""
        if cap and (rc < 0 or "alloc" in err.lower() or "memory" in err.lower()):
            hint = (f" -- the child hit the {cap / (1 << 30):.3g} GiB address-space cap; raise or "
                    "disable it with $NVDISASM_MEM_CAP if this input is legitimately that large")
        raise nvbinary.Error(
            f"nvdisasm {shown} failed (rc={rc}){hint}",
            tag="signal" if rc < 0 else "exit",
            stderr=err,
            returncode=rc,
        )
    if "nvdisasm error" in out or "nvdisasm error" in err:   # exit 0 with error lines: no success
        lines = [ln for ln in (out + "\n" + err).splitlines() if "nvdisasm error" in ln]
        raise nvbinary.Error(f"nvdisasm {shown} printed {len(lines)} error line(s) despite exit 0",
                    tag="error-lines", stderr="\n".join(lines), returncode=0, output=out)
    return out


def _text(v) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else (v or "")


#: nvdisasm reads the hashed descriptor through /proc/self/fd; elsewhere the path plus a stat
#: re-check. Tests flip it.
_PROC_FD = sys.platform.startswith("linux")


def _write_all(fd, data) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]
