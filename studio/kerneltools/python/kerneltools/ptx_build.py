"""Build a small PTX kernel into a cubin with ptxas, cached by SM, PTX hash and the ptxas that built
it: the phase dither, its null twin (``kerneltools.phase_dither``) and the GPU-state kernel
(``kerneltools.gpu_state``). It writes through rsi_core.io, and a build keys and bounds its cache with
rsi_core.identity; ``phase_dither`` re-exports every name."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile

from rsi_core.io import atomic_write_bytes


class DitherError(Exception):
    """The dither cannot be built or applied (said, never silently skipped)."""


def _root_ptxas() -> str | None:
    from kerneltools._cuda_roots import system_cuda_roots
    for root in system_cuda_roots():
        p = os.path.join(root, "bin", "ptxas")
        if os.path.isfile(p):
            return p
    return None


def cuda_roots_have_ptxas() -> bool:
    return _root_ptxas() is not None


def _ptxas() -> str:
    from rsi_core import toolkit
    try:        # under an epoch the root's alone, never PATH's
        found = toolkit.resolve("ptxas", lambda: shutil.which("ptxas") or _root_ptxas())
    except ValueError as exc:
        raise DitherError(f"{exc}, or time with --no-dither") from None
    if found:
        return found
    raise DitherError("ptxas not found (the dither kernel is built here for "
                      "the timed cubin's arch): put the pinned CUDA toolkit's bin on PATH "
                      "or set KBOX_CUDA_HOME, or time with --no-dither")


def _cache_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "kernelbox", "phase_dither")


def ptx_cubin(arch: str, ptx: str, what: str, *, ptxas: str | None = None) -> bytes:
    import re
    from rsi_core import identity as _rsi_identity
    m = re.fullmatch(r"sm_(\d+)[af]?", arch) if isinstance(arch, str) else None
    if not m:
        raise DitherError(f"dither: not an arch: {arch!r}")
    arch = "sm_%s" % m.group(1)
    exe = ptxas or _ptxas()
    if os.sep not in exe:
        exe = shutil.which(exe) or exe       # a bare name runs from PATH, so key the file PATH finds
    from rsi_core import toolkit
    why = toolkit.epoch_refusal(exe, "ptxas") if ptxas else None    # _ptxas() answers from the root
    if why:
        raise DitherError(why)
    try:
        # the ptxas that builds the kernel is part of what its cubin depends on
        tool = _rsi_identity.tool(exe)
    except OSError as e:
        raise DitherError(f"ptxas {exe} cannot be read to key the {what} kernel: {e}") from None
    key = hashlib.sha256(f"{tool}\0{ptx}".encode()).hexdigest()[:12]
    d = _cache_dir()
    path = os.path.join(d, f"{arch}-{key}.cubin")
    try:
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] == b"\x7fELF":
            _rsi_identity.mark_used(path)          # what a sweep of the directory keeps
            return data
    except OSError:
        pass
    with tempfile.TemporaryDirectory(prefix="kbox_dither_") as tmp:
        src, out = os.path.join(tmp, "d.ptx"), os.path.join(tmp, "d.cubin")
        try:
            with open(src, "w") as f:
                f.write(ptx)
            p = subprocess.run([exe, f"-arch={arch}", "-o", out, src],
                               capture_output=True, text=True, timeout=120)
            if p.returncode != 0:
                raise DitherError(f"ptxas -arch={arch} failed on the {what} "
                                  f"kernel: {(p.stdout + p.stderr).strip()[:400]}")
            with open(out, "rb") as f:
                data = f.read()
        except (OSError, subprocess.SubprocessError) as e:
            raise DitherError(f"ptxas -arch={arch} could not build the {what} "
                              f"kernel: {e}") from None
    try:
        os.makedirs(d, exist_ok=True)
        # a temp file of its own per writer: KernelScope's serve builds dither salts from
        # concurrent dispatches, and two threads of one process share a pid
        atomic_write_bytes(path, data, fsync=False)
        _rsi_identity.sweep(d)       # rsi_core.identity's retention rule bounds the directory
    except OSError:
        pass                         # a cache we cannot write is only slower
    return data
