"""Where the CUDA stubs and the worker daemon are (stdlib only)."""
from __future__ import annotations

import os
import shutil

# os.path.join validates nothing: a malformed CUDA_HOME would reach the child env.
from ._compile_helpers import _validate_cuda_home

# Real lib dirs are under 200 chars; 1024 matches the CUDA_HOME cap.
_LIBRARY_PATH_ENTRY_MAX_LEN = 1024


def _sanitize_library_path(val):
    """LIBRARY_PATH with entries holding nulls or control chars, over-long or empty dropped;
    missing dirs stay (they may be mounted later). It reaches Triton's GCC subprocess."""
    if not isinstance(val, str) or not val:
        return ""
    kept = []
    for entry in val.split(os.pathsep):
        if not entry:
            continue
        if len(entry) > _LIBRARY_PATH_ENTRY_MAX_LEN:
            continue
        bad = False
        for ch in entry:
            if ch == "\x00" or ord(ch) < 0x20 or ord(ch) == 0x7F:
                bad = True
                break
        if bad:
            continue
        kept.append(entry)
    return os.pathsep.join(kept)


def _ensure_library_path_has_cuda_stubs():
    """Add the CUDA stubs dir to LIBRARY_PATH: Triton's GCC link needs the unversioned
    libcuda.so ("cannot find -lcuda"). CUDA_HOME is validated and every entry sanitized first."""
    raw = os.environ.get("CUDA_HOME")
    cuda_home = _validate_cuda_home(raw) if raw else None
    if cuda_home is None:
        # ``which nvcc`` only when its toolkit root passes the shape check too.
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            return
        if os.path.basename(nvcc) == "nvcc":
            derived = os.path.dirname(os.path.dirname(nvcc))
        else:
            derived = nvcc
        cuda_home = _validate_cuda_home(derived)
        if cuda_home is None:
            return
    stubs = os.path.join(cuda_home, "targets", "x86_64-linux", "lib", "stubs")
    if not os.path.isdir(stubs):
        stubs = os.path.join(cuda_home, "lib64", "stubs")
    if not os.path.isdir(stubs):
        return
    lib_path = _sanitize_library_path(os.environ.get("LIBRARY_PATH", ""))
    entries = lib_path.split(os.pathsep) if lib_path else []
    # This toolkit's stubs under another name (the devel image sets lib64/stubs, a link to
    # targets/.../stubs) already link -lcuda; leaving the image's value keeps a later
    # load_inline cacheable. Only an existing dir holding libcuda.so counts: any
    # other libcuda.so may be the wrong one, and a missing dir links nothing.
    same = {os.path.realpath(d) for d in (stubs, os.path.join(cuda_home, "lib64", "stubs"))
            if os.path.isfile(os.path.join(d, "libcuda.so"))}
    if stubs not in entries and not any(
            os.path.isdir(e) and os.path.realpath(e) in same for e in entries):
        os.environ["LIBRARY_PATH"] = (
            stubs + (os.pathsep + lib_path if lib_path else ""))
    elif lib_path != os.environ.get("LIBRARY_PATH", ""):
        # Re-export the cleaned value for the child GCC.
        os.environ["LIBRARY_PATH"] = lib_path


def _find_worker_daemon():
    """Find the kbox_worker_daemon binary."""
    # Relative to the package, so a wheel install finds its sibling build/.
    pkg_dir = os.path.dirname(__file__)
    candidates = [
        'build/tools/kbox_worker_daemon',
        'tools/kbox_worker_daemon',
        os.path.join(pkg_dir, '../../build/tools/kbox_worker_daemon'),
        os.path.join(pkg_dir, '../../tools/kbox_worker_daemon'),
        os.path.join(pkg_dir, '_native', 'kbox_worker_daemon'),
    ]
    for c in candidates:
        c = os.path.abspath(c)
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    found = shutil.which('kbox_worker_daemon')
    if found:
        return found
    raise FileNotFoundError(
        "kbox_worker_daemon not found. "
        "Build it with: make -C studio/kernelbox tools    "
        "(NOT `make tools/kbox_worker_daemon` -- that is the SOURCE path, not "
        "a target; make falls back to its implicit C rule, compiles the one "
        ".c file without src/ipc.o and dies on `undefined reference to "
        "ipc_send_bytes`. The real target is $(TOOL_BIN)/kbox_worker_daemon, "
        "which `tools` builds.)"
    )


def _worker_preexec_noop():
    """Any ``preexec_fn`` disables posix_spawn, giving the fork/exec
    launch Nsight Compute needs."""

    return None
