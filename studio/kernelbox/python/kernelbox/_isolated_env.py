"""Isolated planner executable discovery, child environment and import pruning.

The planner sees no GPUs and imports the parent's kernelbox and kerneltools before pruning both
from the hardened child. Submission-local imports remain available.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from ._runtime_paths import _find_worker_daemon

# Values reaching the child env (HOME, TMPDIR, PYTHONPATH) are checked for nulls, control chars and
# length: a null breaks execve's C string, a control char confuses logs and startup.
_ENV_VALUE_MAX_LEN = 4096
_PYTHONPATH_ENTRY_MAX_LEN = 1024


def _is_control_char(ch):
    return ch == "\x00" or ord(ch) < 0x20 or ord(ch) == 0x7F


def _is_shape_safe(val):
    """Shape-only validation; HOME/TMPDIR need not exist yet."""
    return (isinstance(val, str) and 0 < len(val) <= _ENV_VALUE_MAX_LEN
            and not any(_is_control_char(ch) for ch in val))


def _validate_dir_env(val, default):
    """``val`` if shape-safe, else ``default``: a malformed
    HOME/TMPDIR wedges the child at exec."""
    return val if _is_shape_safe(val) else default


def _sanitize_pythonpath(val):
    """Drop malformed entries; preserve legitimate relative paths."""
    if not isinstance(val, str):
        return ""
    return os.pathsep.join(entry for entry in val.split(os.pathsep)
                           if 0 < len(entry) <= _PYTHONPATH_ENTRY_MAX_LEN
                           and not any(_is_control_char(ch) for ch in entry))


def _planner_script_path():
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "tools" / "kbox_isolated_kernel_mode.py",
        here.parents[3] / "libexec" / "kbox" / "kbox_isolated_kernel_mode.py",
    ]
    # The worker-sibling candidate needs the worker, which CUDA-less hosts lack
    # (FileNotFoundError): still try tools/, and stay lazy.
    try:
        candidates.append(
            Path(_find_worker_daemon()).resolve().with_name(
                "kbox_isolated_kernel_mode.py"))
    except FileNotFoundError:
        pass
    found = shutil.which("kbox_isolated_kernel_mode.py")
    if found:
        candidates.append(Path(found).resolve())
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("kbox_isolated_kernel_mode.py not found")


def _planner_env():
    """A GPU-hidden planner env that imports this source tree. PYTHONNOUSERSITE is always set
    (empty outside a venv); inherited paths are sanitized; malformed HOME/TMPDIR get defaults."""
    env = build_child_env(gpu_hidden=True)
    env["PYTHONUNBUFFERED"] = "1"
    # "1" in a venv (hide ~/.local), "" otherwise; the key is always present.
    env["PYTHONNOUSERSITE"] = (
        "1" if os.environ.get("VIRTUAL_ENV") else "")
    # The planner imports this kernelbox and kerneltools (worktrees' venvs may point elsewhere);
    # every PYTHONPATH entry is sanitized, inherited or read.
    from rsi_core.paths import child_pythonpath
    existing = _sanitize_pythonpath(
        env.get("PYTHONPATH")
        or os.environ.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = child_pythonpath(("kernelbox", "kerneltools"), existing)
    # A minimal env may lack HOME/TMPDIR: validated defaults.
    env["HOME"] = _validate_dir_env(
        env.get("HOME") or os.environ.get("HOME"), "/tmp")
    env["TMPDIR"] = _validate_dir_env(
        env.get("TMPDIR") or os.environ.get("TMPDIR"), "/tmp")
    return env


# The one allowlist for every kernelbox subprocess (copies drifted); callers pass their GPU
# visibility and PYTHONPATH needs.
_BASE_ENV_ALLOWLIST = (
    "PATH", "HOME", "TMPDIR", "PYTHONPATH", "PYTHONHOME",
    "LD_LIBRARY_PATH", "LIBRARY_PATH", "DYLD_LIBRARY_PATH",
    "CUDA_HOME", "VIRTUAL_ENV",
)
# LD_PRELOAD is excluded on purpose: a library-injection vector.
_GPU_HIDE_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "NVIDIA_VISIBLE_DEVICES": "void",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "HSA_VISIBLE_DEVICES": "",
}


def build_child_env(*, gpu_hidden: bool = False,
                    extra_allowlist: tuple = (), source_env=None) -> dict:
    """An allowlisted child env from a request snapshot or the process env; GPU-hidden planners
    override visibility, ``extra_allowlist`` extends the base, LD_PRELOAD never passes."""
    allowlist = set(_BASE_ENV_ALLOWLIST) | set(extra_allowlist)
    source = os.environ if source_env is None else source_env
    env = {k: source[k] for k in allowlist if k in source}
    if gpu_hidden:
        env.update(_GPU_HIDE_ENV)
    return env


# The harness a submission must not import: KernelBox, and the library under it (kerneltools),
# which holds harness code too.
_HARNESS_PACKAGES = ("kernelbox", "kerneltools")
# where installed packages share one directory with everything else
_SHARED_ROOTS = ("site-packages", "dist-packages")


def _in_harness(name) -> bool:
    return isinstance(name, str) and any(
        name == p or name.startswith(p + ".") for p in _HARNESS_PACKAGES)


def _harness_roots() -> list:
    """The sys.path entries the harness packages import from in this process, as real paths. An
    installed package's site-packages is never one: the submission's own dependencies live there
    too, so only the harness modules are purged from it."""
    from rsi_core.paths import package_root
    roots = []
    for name in _HARNESS_PACKAGES:
        if name == "kernelbox":
            root = str(Path(__file__).resolve().parents[1])      # this module's own package
        else:
            mod = sys.modules.get(name)
            f = getattr(mod, "__file__", None)
            root = (os.path.dirname(os.path.dirname(os.path.realpath(f))) if f
                    else package_root(name))
        if root and root not in roots and os.path.basename(root) not in _SHARED_ROOTS:
            roots.append(root)
    return roots


def _purge_kernelbox_modules():
    """Drop every harness module from sys.modules, including an old name the compatibility table
    serves, whose entry holds a kerneltools module under a kernelbox name."""
    for name, mod in list(sys.modules.items()):
        if _in_harness(name) or _in_harness(getattr(mod, "__name__", None)):
            sys.modules.pop(name, None)


def _prune_kernelbox_imports_all():
    """Remove every harness path from sys.path and every harness module from sys.modules."""
    _prune_kernelbox_imports(None)


def _prune_kernelbox_imports(kernel_mode_path):
    """Hide the harness (kernelbox and kerneltools), keeping the submission's directory if given."""
    keep = (os.path.dirname(os.path.abspath(kernel_mode_path))
            if kernel_mode_path is not None else None)
    roots = _harness_roots()

    def harness(path):
        return any(path == r or path.startswith(r + os.sep) for r in roots)

    pruned = []
    for entry in sys.path:
        absolute = os.path.abspath(entry or os.getcwd())
        if absolute == keep or not (harness(absolute) or harness(os.path.realpath(absolute))):
            pruned.append(entry)
    sys.path[:] = pruned
    _purge_kernelbox_modules()
