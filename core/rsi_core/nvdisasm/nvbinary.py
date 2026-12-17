"""Errors and results, and which nvdisasm binary is in use (path, identity, sha256)."""
from __future__ import annotations

import collections
import errno
import hashlib
import os
import shutil
import stat
import subprocess
from typing import NamedTuple

from rsi_core import proc as _proc
from rsi_core import toolkit as _toolkit
from rsi_core.toolkit import NVDISASM_FIX, epoch_refusal, prefer_oracle


# ---- errors and results ------------------------------------------------------------------------


class Error(RuntimeError):
    """nvdisasm did not answer for this input or run. .tag: spawn | timeout | admission-timeout |
    run-timeout | exit | signal | error-lines | output-cap | incomplete-listing | cancelled.
    The other fields are .stderr, .returncode, .output
    (partial stdout for output-cap, full for error-lines), .truncated."""

    def __init__(self, msg, *, tag="exit", stderr="", returncode=None, output=None,
                 truncated=False):
        # By name, not super(): in Timeout's MRO the next __init__ after RuntimeError's is
        # TimeoutExpired's, and Python 3.14's RuntimeError has none of its own, so super() reached
        # TimeoutExpired.__init__(cmd, timeout) and every Timeout raised a TypeError.
        RuntimeError.__init__(self, msg)
        self.tag, self.stderr, self.returncode = tag, stderr, returncode
        self.output, self.truncated = output, truncated

    @property
    def soft_tag(self) -> str:
        """The Outcome.error spelling: "exit:<rc>", "signal:<rc>", "spawn:<msg>", else the tag."""
        if self.tag in ("exit", "signal"):
            return "%s:%s" % (self.tag, "?" if self.returncode is None else self.returncode)
        return "spawn:%s" % self if self.tag == "spawn" else self.tag


class Timeout(Error, subprocess.TimeoutExpired):
    """A deadline passed: "timeout" (the call's, admission plus the run), "admission-timeout" (no
    slot freed; nvdisasm never ran) or "run-timeout" (the run's own bound, run_timeout, apart from
    any wait for a slot). Also a subprocess.TimeoutExpired, so older callers catch it."""
    __str__ = BaseException.__str__

    def __init__(self, msg, *, tag="timeout", cmd=None, timeout=None, stderr="", output=None,
                 truncated=False):
        Error.__init__(self, msg, tag=tag, stderr=stderr, output=output, truncated=truncated)
        self.cmd, self.timeout = cmd, timeout


class Cancelled(Error):
    """The calling thread's cancel event (cancelled_by) was set: the wait for a slot ended, or the
    running nvdisasm was killed and reaped. tag "cancelled"; never stored, and a caller waiting on
    the same input runs it itself."""

    def __init__(self, msg):
        super().__init__(msg, tag="cancelled")


class Unavailable(RuntimeError):
    """No verdict is possible: .tag "binary" (none, or not executable), "identity" (cannot hash
    it or read its banner), "admission" (the slot dir is broken) or "refused" (this process starts
    no nvdisasm: refuse_runs). soft=True never hides it."""

    def __init__(self, msg, *, tag="binary"):
        super().__init__(msg)
        self.tag = tag


class Outcome(NamedTuple):
    """What soft=True returns instead of raising an Error. error: None or a stable tag
    ("timeout", "admission-timeout", "run-timeout", "spawn:<msg>", "exit:<rc>", "signal:<rc>",
    "error-lines", "output-cap");
    "admission-timeout" is no verdict on the input. Failures are never stored."""
    text: str | None
    error: str | None = None
    stderr: str = ""
    returncode: int | None = 0
    truncated: bool = False


class Identity(NamedTuple):
    path: str       # the real binary that runs
    version: str    # the banner's last line, e.g. "Build cuda_13.4.r13.4/compiler.38855100_0"
    sha256: str     # of its bytes: two builds with one banner differ
    tag: str        # 16 hex of sha256(version, sha256): the one string derived caches key on
    banner: str     # all of `--version`


DEFAULT_CUDA_ROOT = "/usr/local/cuda"


FIX = NVDISASM_FIX              # the one action that fixes a missing or wrong nvdisasm


_OFF = ("0", "off", "no", "false", "none")


_paths: dict = {}               # resolver memo: inputs -> path


_ids: dict = {}                 # path -> (stat key, Identity)


_shas: dict = {}                # path -> (stat key, sha256 of its bytes)


# ---- which nvdisasm ----------------------------------------------------------------------------

def _executable(spelling: str) -> str | None:
    """A configured spelling as execution resolves it: a bare name through PATH, a path as is."""
    found = shutil.which(spelling) if os.sep not in spelling else spelling
    if found and os.path.isfile(found) and os.access(found, os.X_OK):
        return os.path.abspath(found)
    return None


def _not_found() -> str:
    home = os.environ.get("CUDA_HOME")
    where = ["$NVDISASM (unset)", "PATH",
             f"$CUDA_HOME/bin={os.path.join(home, 'bin')}" if home else "$CUDA_HOME/bin (unset)",
             os.path.join(DEFAULT_CUDA_ROOT, "bin")]
    return f"nvdisasm not found. Looked at, in order: {', '.join(where)}. Fix: {FIX}."


def path(exe=None) -> str:
    """The nvdisasm a call runs: `exe`, else $NVDISASM (it must name an executable: a bad value
    is refused, never skipped), else PATH, $CUDA_HOME/bin, /usr/local/cuda/bin, where a hit in another
    CUDA release's install yields to the oracle release's (rsi_core.toolkit.prefer_oracle), so a
    /usr/local/cuda moved to a newer toolkit leaves the oracle where the evidence was earned. A
    spelling that names the old nvdisasm_warm drop-in reads as $NVFS_REAL_NVDISASM. Under a toolkit
    epoch (rsi_core.toolkit.EPOCH) only the epoch root's nvdisasm runs: nothing is looked up on PATH
    or $CUDA_HOME, and an explicit choice outside the root is refused (toolkit.epoch_refusal).
    Raises Unavailable."""
    env = os.environ
    key = (None if exe is None else os.fspath(exe), env.get("NVDISASM"),
           env.get("NVFS_REAL_NVDISASM"), env.get("PATH"), env.get("CUDA_HOME"), DEFAULT_CUDA_ROOT)
    hit = _paths.get(key)
    if hit is not None:
        return hit
    named = key[0] if exe is not None else (env.get("NVDISASM") or "").strip()
    if named:
        found = _executable(named)
        what = f"{named}" if exe is not None else f"$NVDISASM={named}"
        if found is None:
            why = "not executable" if os.path.exists(named) else "no such file"
            raise Unavailable(f"nvdisasm not found: {what} ({why}). Fix: {FIX}.")
        if os.path.basename(found) == "nvdisasm_warm":
            real = env.get("NVFS_REAL_NVDISASM", "")
            found = _executable(real) if real else None
            if found is None:
                raise Unavailable(f"{what} is the nvdisasm_warm drop-in and $NVFS_REAL_NVDISASM "
                                  f"({real or 'unset'}) names no executable. Fix: point "
                                  f"NVDISASM at a real nvdisasm.")
        if _toolkit.EPOCH is not None:
            # pinned to the file it names now, so a link retargeted later cannot run another release
            found = os.path.realpath(found)
        why = epoch_refusal(found, "nvdisasm")
        if why:
            raise Unavailable(f"{what}: {why}. Fix: {FIX}.")
    elif _toolkit.EPOCH is not None:      # never ambient: the epoch root's nvdisasm or a refusal
        root_tool = os.path.join(_toolkit.ORACLE_ROOT, "bin", "nvdisasm")
        if _executable(root_tool) is None:
            raise Unavailable(f"toolkit epoch {_toolkit.EPOCH}'s nvdisasm {root_tool} is missing. "
                              f"Fix: {FIX}.")
        why = epoch_refusal(root_tool, "nvdisasm")     # a link out of the root
        if why:
            raise Unavailable(f"{root_tool}: {why}. Fix: {FIX}.")
        found = os.path.realpath(root_tool)
    else:
        cands = (shutil.which("nvdisasm"),
                 os.path.join(env["CUDA_HOME"], "bin", "nvdisasm") if env.get("CUDA_HOME") else None,
                 os.path.join(DEFAULT_CUDA_ROOT, "bin", "nvdisasm"))
        hit = next(filter(None, (_executable(c) for c in cands if c)), None)
        found = prefer_oracle(hit, "nvdisasm")
        if found is None and hit is not None:
            raise Unavailable(f"nvdisasm {hit} is another CUDA release's ({os.path.realpath(hit)}), "
                              f"and the ISA oracle's install is missing. Fix: {FIX}.")
        if found is None:
            raise Unavailable(_not_found())
    _paths[key] = found
    return found


def identity(exe=None) -> Identity:
    """The binary's identity, hashed once per process and again only when its
    (dev, ino, size, mtime_ns, ctime_ns) or a symlink on the way to it changes (_bin_key): ctime
    cannot be put back. Raises Unavailable."""
    return _identity(exe)[1]


def identity_key(exe=None) -> tuple:
    """``(tag, stat key)`` of the binary a call runs, as the door reads it to decide whether to keep
    an answer (_identity, _same_binary): a caller that reads it before and after relying on answers
    keeps them exactly when the door would. Raises Unavailable."""
    st_key, ident = _identity(exe)
    return ident.tag, st_key


def _same_binary(st_key, p) -> bool:
    """The binary at p still is the file whose stat key was hashed (an answer made by another
    build must not be stored under this one's key)."""
    try:
        return _bin_key(p) == st_key
    except OSError:
        return False


def _bin_key(p) -> tuple:
    """The stat key of the binary at p, then the (inode, ctime) of each symlink that resolving p
    passes through, links inside a link's target included: a link switched to another binary and
    back during a call has a new ctime, so the listing that binary made is not kept under this
    one's identity. Raises OSError."""
    links, cur, todo = [], os.sep, collections.deque(p.split(os.sep))
    while todo:
        name = todo.popleft()
        if name in ("", "."):
            continue
        if name == "..":
            cur = os.path.dirname(cur)
            continue
        nxt = os.path.join(cur, name)
        st = os.lstat(nxt)
        if not stat.S_ISLNK(st.st_mode):
            cur = nxt
            continue
        if len(links) >= 40:
            raise OSError(errno.ELOOP, "too many symlinks", p)
        links.append((st.st_ino, st.st_ctime_ns))
        target = os.readlink(nxt)
        if target.startswith(os.sep):
            cur = os.sep
        todo.extendleft(reversed(target.split(os.sep)))
    return _stat_key(os.stat(p)) + tuple(links)


def _identity(exe=None) -> tuple:
    """(stat key, Identity) of the binary a call runs."""
    _refuse_if_off()
    p = path(exe)
    key, sha = _hashed(p)
    hit = _ids.get(p)
    if hit is not None and hit[0] == key:
        return hit
    try:
        r = _proc.run_unpaused(_proc.capped_argv([p, "--version"]), capture_output=True,
                               text=True, errors="replace", timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unavailable(f"cannot read {p} --version: {e}", tag="identity") from e
    if r.returncode != 0:           # a banner from a failing binary names nothing it can do
        raise Unavailable(f"{p} --version exited {r.returncode}: "
                          f"{(r.stderr or r.stdout).strip()[:200]}", tag="identity")
    banner = r.stdout.strip()
    version = banner.splitlines()[-1].strip() if banner else "unknown"
    ident = Identity(p, version, sha,
                     hashlib.sha256(f"{version}\0{sha}".encode()).hexdigest()[:16], banner)
    _ids[p] = (key, ident)
    return key, ident


def _hashed(p) -> tuple:
    """(stat key, sha256) of the binary at p, read from its bytes once per stat key. It never runs
    the binary, so binary_sha256 answers in a process that refuses runs."""
    for _ in range(3):
        try:
            key = _bin_key(p)
            hit = _shas.get(p)
            if hit is not None and hit[0] == key:
                return hit
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            after = _bin_key(p)
        except OSError as e:
            raise Unavailable(f"cannot hash nvdisasm binary {p}: {e}", tag="identity") from e
        if after == key:                                 # else rewritten while hashed: again
            _shas[p] = (key, h.hexdigest())
            return _shas[p]
    raise Unavailable(f"nvdisasm binary {p} kept changing while it was hashed", tag="identity")


def binary_sha256(exe=None) -> str:
    """The sha256 of the nvdisasm binary a call would run (identity().sha256), read from its bytes and
    never by running it, so a process that refuses runs can still bind an artifact to the binary
    that made it. Raises Unavailable as identity() does when there is no binary to read."""
    return _hashed(path(exe))[1]


# ---- a process that starts no nvdisasm ---------------------------------------------------------

_no_runs = [None]               # the sentence refuse_runs set, or None while runs are allowed


def refuse_runs(sentence: str | None) -> None:
    """From now on this process starts no nvdisasm process, whatever path asks: disasm(), words(), a
    run (spawn), the banner read behind identity() and every use of a warm pipe daemon, one started
    earlier included, raise Unavailable(sentence, tag="refused") before anything starts. A shared
    viewer sets it at startup, because a studio many people share runs no NVIDIA tool
    (sass-isa/viewer/server/app.py main); binary_sha256 still answers. None allows runs again."""
    _no_runs[0] = sentence or None


def runs_refused() -> str | None:
    """The sentence refuse_runs set, or None while this process may run nvdisasm."""
    return _no_runs[0]


def _refuse_if_off() -> None:
    if _no_runs[0] is not None:
        raise Unavailable(_no_runs[0], tag="refused")


def arch_flag(arch) -> str:
    """'sm_100a' / 'SM100a' / '100a' -> '--binary=SM100a' (nvdisasm wants a lowercase suffix)."""
    return "--binary=SM" + str(arch).strip().lower().removeprefix("sm_").removeprefix("sm")


def _stat_key(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
