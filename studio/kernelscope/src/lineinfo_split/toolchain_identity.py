"""Compiler identity shared by build memos and dependency scans.

Both caches must identify the same nvcc, profile, dry-run settings and component files, so a
compiler change cannot file an old dependency closure under a new build identity.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Tuple

from rsi_core.io import sha256_file as file_digest

# key -> (fingerprint, value). The fingerprint is revalidated on every read: the
# op worker is warm and lives for days, so an import-time value would outlive a
# swapped toolchain.
_TOOL_CACHE: Dict[str, Tuple[object, str]] = {}


def _cached_while_unchanged(key: str, fingerprint, compute) -> str:
    hit = _TOOL_CACHE.get(key)
    if hit is not None and hit[0] == fingerprint:
        return hit[1]
    value = compute()
    _TOOL_CACHE[key] = (fingerprint, value)
    return value


def forget_unreadable() -> int:
    """Drop every cached value that marks a tool as unreadable (:data:`UNREADABLE`), so its next call
    tries again, and return how many it dropped. A zygote calls this after its warm
    (serve/zygote.py): an ``nvcc -dryrun`` that timed out there on a loaded box would otherwise turn
    the memo off for every op the zygote forks, where each op used to try for itself."""
    gone = [k for k, (_fp, v) in _TOOL_CACHE.items()
            if UNREADABLE in (v if isinstance(v, str) else repr(v))]
    for k in gone:
        del _TOOL_CACHE[k]
    return len(gone)


def _stat_fingerprint(path: str):
    """Stat identity including ``st_ctime_ns``, which no rewrite can restore."""
    from .statkey import from_stat
    try:
        st = os.stat(path)
    except OSError as e:
        return ("unstatable", path, type(e).__name__, str(e))
    return (path, *from_stat(st))


# Marks a tool identity that could not be read, so neither cache may reuse an answer.
UNREADABLE = "unreadable:"
# How long an unreadable nvcc plan stands before a call runs the dry run again: one that failed once (a loaded box's
# timeout) would otherwise key nothing for a long-lived process's whole life, the guest serve's reply memo among them.
UNREADABLE_RETRY_S = 60.0


def _tool_path(tool: str) -> str:
    """The binary a subprocess will actually run: ``nvtools.tool_path`` may return a
    bare name, and stat'ing that would fingerprint the working directory."""
    from . import nvtools
    path = nvtools.tool_path(tool)
    if os.path.isabs(path) and os.path.exists(path):
        return path
    return shutil.which(path) or path


def _tool_identity(tool: str) -> str:
    """``<path> size=<n> sha256=<32 hex> <release line>`` for one toolchain binary.

    Content, not ``--version``: a patched toolkit at the same path reports the
    same release. Rehashed only when the stat fingerprint moves."""
    path = _tool_path(tool)

    def _compute() -> str:
        rel = "unavailable"
        try:
            out = subprocess.run([path, "--version"], capture_output=True,
                                 text=True, timeout=30)
            if out.returncode == 0:
                rel = " ".join(ln.strip() for ln in out.stdout.splitlines()
                               if "release" in ln or "Build" in ln)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            st = os.stat(path)
            digest = file_digest(path)[:32]
            return "%s size=%d sha256=%s %s" % (path, st.st_size, digest, rel)
        except OSError as e:
            # say it differently from any readable one
            return "%s %s%s %s" % (path, UNREADABLE, type(e).__name__, rel)

    return _cached_while_unchanged("tool:" + tool, _stat_fingerprint(path),
                                   _compute)


# What an ``nvcc -dryrun`` plan depends on besides its files, including the env
# variables its settings block expands.
_PLAN_ENV = ("PATH", "LD_LIBRARY_PATH", "CUDAFE_FLAGS", "PTXAS_FLAGS",
             "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN",
             "CUDA_PATH", "CUDA_HOME", "CUDA_ROOT")


def _component_identity(path: str) -> str:
    """One file nvcc uses, by stat identity: hashing ~170 MB of ptxas, cicc and
    the rest would cost every fresh worker a quarter second. Absent is stable;
    unstatable is UNREADABLE and turns the memo off."""
    fp = _stat_fingerprint(path)
    if fp[0] != "unstatable":
        return "%s dev=%d ino=%d size=%d mtime=%d ctime=%d" % fp
    if fp[2] == "FileNotFoundError":
        return "%s absent" % path
    return "%s %s%s" % (path, UNREADABLE, fp[2])


def _nvcc_dirs(nvcc: str) -> List[str]:
    """nvcc's dir as invoked and as resolved: through a symlink nvcc reads the
    nvcc.profile beside the link."""
    out: List[str] = []
    for d in (os.path.dirname(os.path.abspath(nvcc)),
              os.path.dirname(os.path.realpath(nvcc))):
        if d not in out:
            out.append(d)
    return out


def _nvcc_plan(nvcc: str) -> Tuple[Tuple[str, ...], str]:
    """``(files, settings)``: what ``nvcc -dryrun`` says it uses to make a cubin.

    Each printed command is resolved on the PATH it prints, plus libdevice and
    the readable nvcc.profile files. ``settings`` keeps the whole PATH and
    LD_LIBRARY_PATH on purpose: a restart under another PATH rebuilds once,
    which is cheaper than proving which variables the tools read. A plan with
    no command is UNREADABLE."""
    dirs = _nvcc_dirs(nvcc)
    profiles = [os.path.join(d, "nvcc.profile") for d in dirs]
    fp = (tuple(_stat_fingerprint(p) for p in [nvcc] + profiles),
          tuple(os.environ.get(k) for k in _PLAN_ENV))

    def _compute():
        import tempfile
        from . import nvtools, toolbox
        try:
            # its own dir, which a sandboxed process's tools may write and take as their TMPDIR, since nvcc writes a
            # temp file there even for a dry run: outside an op's scope their roots grant none (the guest serve's
            # reply memo)
            with tempfile.TemporaryDirectory(prefix="kscope-memo-plan-") as td, toolbox.tools_write(td):
                src = os.path.join(td, "k.cu")
                with open(src, "w") as f:
                    f.write("__global__ void k() {}\n")
                # nvcc's default arch: always one it can target
                out = subprocess.run(
                    [nvcc, "-dryrun", "-cubin", "-o",
                     os.path.join(td, "k.cubin"), src],
                    capture_output=True, text=True, errors="replace",
                    timeout=60, env=nvtools._tool_env())
        except (OSError, subprocess.SubprocessError) as e:
            return (), "%sdryrun %s" % (UNREADABLE, type(e).__name__)
        if out.returncode != 0:
            return (), "%sdryrun rc=%d" % (UNREADABLE, out.returncode)
        names: Dict[str, str] = {}
        progs: List[str] = []
        settings: List[str] = []
        for line in (out.stdout + out.stderr).splitlines():
            if not line.startswith("#$ "):
                continue
            body = line[3:].strip()
            m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)$", body)
            if m:
                names[m.group(1)] = m.group(2)
                settings.append(body)
                continue
            try:
                prog = shlex.split(body)[0]
            except (ValueError, IndexError):
                continue
            progs.append(re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?",
                                lambda v: names.get(v.group(1), ""), prog))
        if not progs:
            # an empty plan says nothing about the programs nvcc runs
            return (), "%sdryrun named no command" % UNREADABLE
        path = names.get("PATH", os.environ.get("PATH", ""))
        found = {p: shutil.which(p, path=path) for p in progs if os.sep not in p}
        lookups[:] = [(p, path, w) for p, w in found.items()]
        files = [os.path.normpath(p if os.sep in p else (found[p] or p)) for p in progs]
        if names.get("NVVMIR_LIBRARY_DIR"):
            files.append(os.path.normpath(os.path.join(
                names["NVVMIR_LIBRARY_DIR"], "libdevice.10.bc")))
        return tuple(dict.fromkeys(files + profiles)), "; ".join(settings)

    # A program the dry run names by its bare name is found on the PATH it prints, so a compiler
    # that appears earlier on that PATH changes the plan with no stat or variable above moving: the
    # plan holds only while each of those names still resolves where it did. A long-lived worker,
    # and every worker forked from a zygote that warmed the plan, would otherwise key builds by the
    # old compiler while nvcc runs the new one.
    # An unreadable plan stands for UNREADABLE_RETRY_S only.
    key = "plan:" + nvcc
    hit = _TOOL_CACHE.get(key)
    if (hit is not None and isinstance(hit[0], tuple) and len(hit[0]) == 3 and hit[0][0] == fp
            and time.monotonic() < hit[0][2]
            and all(shutil.which(p, path=path) == w for p, path, w in hit[0][1])):
        return hit[1]
    lookups: List[Tuple[str, str, Optional[str]]] = []
    value = _compute()
    until = time.monotonic() + UNREADABLE_RETRY_S if UNREADABLE in value[1] else float("inf")
    _TOOL_CACHE[key] = ((fp, tuple(lookups), until), value)
    return value


def nvcc_release() -> str:
    """Compiler identity: nvcc's content, its dry-run settings and the stat
    identity of every file the dry run names, each once. The dependency cache
    keys on it too (depscache._compiler_identity), so a compiler change drops
    its closures exactly when it drops memo entries and scan records."""
    nvcc = _tool_path("nvcc")
    files, settings = _nvcc_plan(nvcc)
    seen = set()
    parts = []
    for p in files:
        real = os.path.realpath(p)
        if real not in seen:
            seen.add(real)
            parts.append(_component_identity(p))
    return " | ".join([_tool_identity("nvcc"), settings] + parts)
