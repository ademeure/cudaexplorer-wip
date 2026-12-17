"""The gate result cache: reuse a gate's PASS while none of its inputs changed.

What the key covers, the CLI and the knobs: core/README.md, "The gate result cache". A file
modified less than RACY_S before it was hashed is not memoized: a second write in the same tick
would leave its stat unchanged. Standard library only."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import treewalk
from .io import atomic_write_bytes

__all__ = ["FORMAT", "Spec", "GateCacheError", "GateCacheMismatch", "NotStored", "mode", "store_dir",
           "digest", "file_identity", "env_identity", "system_libs_selected", "git_blob_id", "tree_digest", "dir_stat",
           "resolve_tool", "key", "watch", "run",
           "check", "entries", "clear", "main"]

#: Key format; bump to retire entries made without current input coverage.
FORMAT = 3
#: a file modified this recently is hashed but not memoized
RACY_S = 2.0
DEFAULT_MAX_AGE_S = 7 * 24 * 3600
#: entries kept per gate (newest first), whatever their age
KEEP_PER_GATE = 200
_MEMO_MAX = 60000

#: names always in the env part of the key
ENV_ALWAYS = (
    "HOME", "PYTHONPATH", "PYTHONHASHSEED", "PYTHONOPTIMIZE", "PYTHONNOUSERBASE",
    "PYTHONSAFEPATH", "PYTHONWARNINGS", "PYTHONUTF8", "PYTHONIOENCODING",
    "LD_LIBRARY_PATH", "LD_PRELOAD", "LANG", "LC_ALL", "LC_CTYPE", "LC_COLLATE",
    "CUDA_HOME", "CUDA_PATH", "CUDA_VISIBLE_DEVICES",
    "CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "AR",
    "PYTEST_ADDOPTS", "PYTEST_PLUGINS",
)
#: name families always in the env part of the key
ENV_PREFIXES = ("CARGO_", "RUST", "SASS_", "NVDISASM", "CUOBJDUMP", "CORPUS", "REGEN_",
                "RSI_", "STALL_", "KBOX_MCP_OFFLINE")
#: Cargo cc/pkg-config/-sys build inputs (cargo:rerun-if-env-changed). LIBC_: the libc crate's build script
#: (LIBC_BUILD_VERBOSE and others), which sass-isa/sched_rs pulls in.
BUILD_SCRIPT_ENV_PREFIXES = ("CC_", "CFLAGS", "CXX", "AR_", "ARFLAGS", "HOST_", "TARGET_",
                             "CRATE_CC_", "PKG_CONFIG", "ZSTD_", "LIBC_")
ENV_PREFIXES += BUILD_SCRIPT_ENV_PREFIXES
#: per-run scratch names, never in the key: a temp dir, a worker id, a log dir,
#: a scheduling hint (a job count). Every other name that reaches the key is an input.
VOLATILE = frozenset({
    "TMPDIR", "TMP", "TEMP", "SYNTH_TMP", "PWD", "OLDPWD", "SHLVL", "_",
    "PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT",
    "PYTEST_XDIST_TESTRUNUID", "TIER_LOG_DIR", "TIER_PARALLEL", "TIER_LOCK_T0",
    "XDG_RUNTIME_DIR", "KBOX_MCP_PRIORITY", "MAKEFLAGS", "MAKELEVEL", "MFLAGS", "TIER_RUN_DIR",
    "MAKEOVERRIDES", "CARGO_MAKEFLAGS", "CARGO_BUILD_JOBS",
    # Progress grows during runs; keying it prevents PASS storage.
    "RSI_PROGRESS_FILE", "RSI_PROGRESS_OWNER",
    # tier.py --since: the run's reach.json, a new path every run (it orders the work, never the result)
    "RSI_REACH_FILE",
    # Inherited test scratch changes every run and grows during it.
    "RSI_TEST_RUN_DIR",
    # testing/reap_leftovers.py: "<pid>:<SYNTH_TMP>" of the session that owns the scratch, new per pytest session
    "RSI_REAP_SESSION",
    # testing/membudget.py: the file a box-level gate touches to ask a run to yield (kg-memgate); a scheduling hint
    "RSI_TIER_YIELD_FILE",
    # Admission/caps govern where and how much work runs, not its verdict.
    "KG_MEM_MAX_GB", "KG_SWAP_MAX_GB", "KG_MEM_FLOOR_GB", "KG_MEM_SCOPE", "RSI_GB_PER_WORKER",
    # kg-memgate's full-suite slot (0 or 1): whichever was free at launch
    "KG_FULLSUITE_SLOT",
    # testing/boxrun.py: the slot file of the boxrun a command runs inside, new at each launch
    "KG_BOXRUN_SLOT",
    # testing/boxslots.py: the landing's and the release's runs claim memory first; admission, never a verdict
    "KG_BOX_PRIORITY",
    # The agent session a suite was started from: rsi_core.mcp hashes it into the KernelBox
    # client id (fair share), never a verdict; new in every session.
    "CLAUDE_CODE_SESSION_ID",
    # What systemd sets in a unit or a scope: the launch's id, journal socket, pid and cgroup
    # file, the user manager's pid, the timer or path that started it; new at each launch or
    # manager start.
    "INVOCATION_ID", "JOURNAL_STREAM", "SYSTEMD_EXEC_PID", "MEMORY_PRESSURE_WATCH", "MEMORY_PRESSURE_WRITE",
    "MANAGERPID", "MANAGERPIDFDID", "TRIGGER_UNIT", "TRIGGER_PATH", "TRIGGER_TIMER_REALTIME_USEC",
    "TRIGGER_TIMER_MONOTONIC_USEC",
})
#: Normalize paths under volatile scratch roots as <NAME>/..., so fresh
#: run directories key identically (tier logs/configs and test verdicts).
SCRATCH_ROOTS = ("TIER_RUN_DIR", "RSI_TEST_RUN_DIR")
#: a name like this is keyed by value but its digest is never written to the store
_SECRETISH = re.compile(r"TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|_KEY$|^KEY_|APIKEY", re.I)


class GateCacheError(RuntimeError):
    """An input could not be read, so no key: the gate runs uncached."""


class GateCacheMismatch(AssertionError):
    """GATECACHE=verify: the gate failed where a PASS is stored."""


@dataclasses.dataclass(frozen=True)
class NotStored:
    """What ``check``'s ``fn`` returns for a pass that must not be stored, such as one that may depend on the
    box: check reports the PASS, says why it stores nothing, and stores nothing."""
    why: str



def mode() -> str:
    """'on' (the default), 'off' or 'verify', from GATECACHE."""
    v = (os.environ.get("GATECACHE") or "on").strip().lower()
    if v in ("", "on", "1", "yes", "true"):
        return "on"
    if v in ("off", "0", "no", "false"):
        return "off"
    if v == "verify":
        return "verify"
    raise GateCacheError(f"GATECACHE={v!r}: want off, on or verify")


def store_dir() -> str:
    d = os.environ.get("GATECACHE_DIR")
    if d:
        return os.path.abspath(os.path.expanduser(d))
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "cudaexplorer", "gatecache")


def max_age_s() -> float:
    v = os.environ.get("GATECACHE_MAX_AGE_S")
    try:
        return float(v) if v else float(DEFAULT_MAX_AGE_S)
    except ValueError:
        raise GateCacheError(f"GATECACHE_MAX_AGE_S={v!r} is not a number") from None


def _say(msg: str) -> None:
    print(f"gatecache: {msg}", file=sys.stderr, flush=True)



class _Memo:
    def __init__(self) -> None:
        self._d: Optional[Dict[str, list]] = None
        self._new: Dict[str, list] = {}
        self._path: Optional[str] = None

    def _load(self) -> Dict[str, list]:
        path = os.path.join(store_dir(), "digest-memo.json")
        if self._d is None or self._path != path:
            self._path, self._new = path, {}
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                self._d = d if isinstance(d, dict) else {}
            except (OSError, ValueError):
                self._d = {}
        return self._d

    @staticmethod
    def _sig(st: os.stat_result) -> list:
        return list(treewalk.stat_sig(st))

    def get(self, k: str, st: os.stat_result) -> Optional[str]:
        e = self._load().get(k)
        return e[5] if isinstance(e, list) and len(e) == 6 and e[:5] == self._sig(st) else None

    def put(self, k: str, st: os.stat_result, value: str) -> None:
        if not treewalk.is_settled(self._sig(st), check_mtime=True, racy_ns=int(RACY_S * 1e9)):
            return  # racy: a second write in this tick would keep the same stat
        e = self._sig(st) + [value]
        self._load()[k] = e
        self._new[k] = e

    def save(self) -> None:
        if not self._new or self._path is None:
            return
        try:
            with open(self._path, encoding="utf-8") as f:
                disk = json.load(f)
            if not isinstance(disk, dict):
                disk = {}
        except (OSError, ValueError):
            disk = {}
        disk.update(self._new)
        if len(disk) > _MEMO_MAX:
            disk = dict(list(disk.items())[-_MEMO_MAX:])
        try:
            _atomic_write(self._path, json.dumps(disk, separators=(",", ":")).encode())
            self._new = {}
        except OSError:
            pass  # a memo is only a speed-up


_MEMO = _Memo()

#: Under _reading(), each file a key reads, by path, with its stat signature when read. A run that writes an input
#: and puts its bytes back leaves the content key as it was, but not the file's ctime, which no user tool can set
#: back: _finish compares the two keys' signatures and stores no PASS when one moved.
_SEEN: Optional[Dict[str, list]] = None
#: Under _reading(), where each path _real() resolved leads, so a folder many files share is walked once a key.
_FOLLOWED: Dict[str, str] = {}


@contextlib.contextmanager
def _reading():
    global _SEEN, _FOLLOWED
    outer = _SEEN, _FOLLOWED
    _SEEN, _FOLLOWED = {}, {}
    try:
        yield _SEEN
    finally:
        _SEEN, _FOLLOWED = outer


def _saw(path: str, st: os.stat_result) -> None:
    if _SEEN is not None:
        _SEEN[path] = _Memo._sig(st)


def watch(path: str | os.PathLike) -> None:
    """Hold ``path`` to the check gatecache makes of each file it reads itself: a run that writes the file it leads
    to, or retargets a link on the way (one a link's target passes through included), even back to the same bytes
    or target, stores no PASS. A plain folder on the way, renamed away and put back, is not seen: its times move
    with every file made in it, so it is not recorded. For a Spec.extra, which reads by routes gatecache cannot
    name; outside the making of a key it does nothing."""
    if _SEEN is None:
        return
    real = _real(path)
    _saw(real, os.stat(real))


def _real(path: str | os.PathLike) -> str:
    """os.path.realpath, but while a key is made (_reading) through _follow, which records the links on the way.
    The path is joined to the cwd as it is, never normalised first: a ".." after a link climbs from where the
    link leads, as the kernel climbs."""
    path = os.fspath(path)
    if _SEEN is None:
        return os.path.realpath(path)
    return _follow(path if os.path.isabs(path) else os.path.join(os.getcwd(), path))


def _follow(path: str) -> str:
    """The real path of ``path``, resolved a name at a time as the kernel does, recording each link on the way by
    its lstat (before its text is read, as the kernel order walk did here before treewalk)."""
    return treewalk.resolve_links(path, seen=_FOLLOWED, on_link=_saw)[0]


def _hash_file(path: str, kind: str) -> Tuple[str, os.stat_result]:
    for _ in range(3):
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):
            raise GateCacheError(f"{path}: not a regular file")
        h = hashlib.sha1(b"blob %d\0" % st.st_size) if kind == "gitblob" else hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        st2 = os.stat(path)
        if _Memo._sig(st) == _Memo._sig(st2):
            return h.hexdigest(), st
    raise GateCacheError(f"{path}: changed while it was hashed")


def digest(path: str, *, kind: str = "sha256") -> str:
    """The content digest of a regular file (symlinks followed, and while a key is made each one recorded for
    _finish's check): hex sha256, or with kind='gitblob' the git blob id."""
    real = _real(path)
    k = f"{kind}:{real}"
    st = os.stat(real)
    hit = _MEMO.get(k, st)
    if hit:
        _saw(real, st)
        return hit
    value, st = _hash_file(real, kind)
    _saw(real, st)
    _MEMO.put(k, st, value)
    return value


#: Large input files use dev/inode/size/mtime/ctime identity rather than
#: content; edits move ctime, which user tools cannot restore.
FILE_READ_MAX = 256 << 20


def file_identity(path: str) -> str:
    """The content digest of a file, or past FILE_READ_MAX its stat identity; '+x' when its owner
    may run it (git's one mode bit: a gate may run the file or check that it can)."""
    st = os.stat(path)
    x = "+x" if st.st_mode & stat.S_IXUSR else ""
    if st.st_size > FILE_READ_MAX:
        return _stat_identity(path, st) + x
    return digest(path) + x


def _stat_identity(path: str, st: os.stat_result) -> str:
    # A write through a shared mmap can change the bytes without moving any of these fields, so a stat-keyed
    # file can reuse a PASS. git's index accepts the same hole, and so does this file past FILE_READ_MAX.
    sig = _Memo._sig(st)
    if not treewalk.is_settled(sig, racy_ns=int(RACY_S * 1e9)):
        # a second same-size write in this timestamp tick would keep the same stat, so a stored PASS
        # could outlive it. Every write and utime moves the ctime, and no user tool can set it ahead.
        raise GateCacheError(f"{path}: past FILE_READ_MAX and changed within RACY_S, so its stat is not keyed yet")
    _saw(_real(path), st)
    return "stat:" + ":".join(map(str, sig))


_ABS_PATH_RX = re.compile(r"""/[^\s=,:;'"]+""")
_REL_PATH_RX = re.compile(r"""\.\.?/[^\s=,:;'"]*""")
#: set to anything but 0, a -sys crate links the system library pkg-config
#: finds (ZSTD_SYS_USE_PKG_CONFIG, LIBZ_SYS_STATIC, ...): bytes no key reads
_SYSTEM_LIB_RX = re.compile(r"_SYS_USE_PKG_CONFIG$|_USE_PKG_CONFIG$|_USE_SYSTEM(_LIBS?)?$")


def system_libs_selected() -> str:
    """The env name that makes a -sys build link a system library, or ''."""
    for n in sorted(os.environ):
        if _SYSTEM_LIB_RX.search(n) and os.environ[n].strip() not in ("", "0"):
            return n
    return ""


def _checkout_of(path: str) -> Optional[str]:
    d = os.path.realpath(path)
    while not os.path.exists(os.path.join(d, ".git")):
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up
    p = subprocess.run(["git", "-C", path, "rev-parse", "--show-toplevel"], env=_git_env(),
                       capture_output=True)
    top = os.fsdecode(p.stdout).strip()
    return os.path.realpath(top) if p.returncode == 0 and top else None


def _other_checkout_dirs(value: str, cwd: str, repo: Optional[str]) -> List[str]:
    """Directories in other checkouts keyed by their files; one in no checkout (or in a containing
    one, a dotfiles HOME repo) by name only."""
    out = []
    here = os.path.realpath(repo) if repo else None
    parts = [value] + (value.split(os.pathsep) if os.pathsep in value else [])
    for c in dict.fromkeys(p for p in parts if p):
        d = os.path.join(cwd, os.path.expanduser(c))
        if not os.path.isdir(d):
            continue
        d = _real(d)
        top = _checkout_of(d)
        if top is None or top == here or (here and here.startswith(top.rstrip("/") + "/")):
            continue
        rel = os.path.relpath(d, top)
        specs = [] if rel == "." else [":(literal)" + rel]
        ign = _ignored_digest(specs, top)["digest"]
        out.append(f"tree:{c}:{tree_digest(specs, repo=top)}:{ign}")
    return out


def env_identity(name: str, value: str, cwd: str, repo: Optional[str] = None) -> str:
    """What an env value adds to a key beyond its text: the file it names (SASS_SERVE_BIN,
    NVDISASM, RUSTC_WRAPPER) by file_identity, for the pkg-config search path the stat listing
    of each directory it lists, and a directory it names (itself or as an os.pathsep list entry)
    in a git checkout other than ``repo`` (default: the one ``cwd`` is in) by that directory's
    files, as a tree keys them."""
    if not value or "\n" in value or _SECRETISH.search(name):
        return ""
    f = os.path.join(cwd, os.path.expanduser(value))
    try:
        if os.path.isfile(f):
            return "file:" + file_identity(f)
        if name.startswith("PKG_CONFIG"):
            return "dirs:" + ",".join(dir_stat(os.path.join(cwd, os.path.expanduser(d)))
                                       for d in value.split(os.pathsep) if d)
        if repo is None:
            repo = _checkout_of(cwd) if os.path.isdir(cwd) else None
        out = _other_checkout_dirs(value, cwd, repo)
        # Resolve every bare program word through PATH, including flag values.
        for w in re.split(r"[\s=,]+", value):
            if not w or w.startswith("-") or "/" in w:
                continue
            prog = resolve_tool(w, cwd)
            if prog and os.path.isfile(prog) and os.access(prog, os.X_OK):
                out.append(f"prog:{w}:" + file_identity(prog))
        # Absolute file paths, joined to options or separate.
        out += ["file:" + file_identity(t) for t in _ABS_PATH_RX.findall(value) if os.path.isfile(t)]
        # Relative file paths and joined options resolve from cwd.
        for t in re.split(r"[\s=,:;]+", value):
            cands = _REL_PATH_RX.findall(t)
            if "/" in t and not t.startswith(("/", "-")):
                cands.append(t)
            for c in dict.fromkeys(cands):
                f = os.path.join(cwd, c)
                if os.path.isfile(f):
                    out.append(f"rel:{c}:" + file_identity(f))
        if out:
            return ",".join(out)
    except OSError as e:
        raise GateCacheError(f"env {name} names {f}: {e}") from None
    return ""


def git_blob_id(path: str) -> Tuple[str, str]:
    """(mode, blob id) of the file at ``path`` as git would stage it; a symlink is its target,
    ('deleted', '') when nothing is there, and a file past FILE_READ_MAX its stat identity (a
    multi-GB untracked dump is never read whole on each cold key)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return "deleted", ""
    if stat.S_ISLNK(st.st_mode):
        _saw(path, st)      # as tree_digest records a clean one: the link itself, by lstat
        target = os.fsencode(os.readlink(path))
        return "120000", hashlib.sha1(b"blob %d\0" % len(target) + target).hexdigest()
    if stat.S_ISDIR(st.st_mode):
        # Nested repository/submodule contents are unread: refuse the key.
        raise GateCacheError(f"{path}: a directory where git expects a file (a submodule or "
                             "a nested repository); its contents are not keyed")
    blob = _stat_identity(path, st) if st.st_size > FILE_READ_MAX else digest(path, kind="gitblob")
    return ("100755" if st.st_mode & stat.S_IXUSR else "100644"), blob


def _git_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX",
                        "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return env


def _git(repo: str, *args: str) -> bytes:
    p = subprocess.run(["git", "-C", repo, *args], env=_git_env(), capture_output=True)
    if p.returncode:
        raise GateCacheError(f"git {' '.join(args[:2])} in {repo}: {p.stderr.decode(errors='replace')[-300:]}")
    return p.stdout


def repo_root(start: str) -> str:
    return os.path.realpath(_git(start, "rev-parse", "--show-toplevel").decode().strip())


def tree_digest(pathspecs: Sequence[str], *, repo: str) -> str:
    """sha256 over (mode, blob id, path) of every file the pathspecs select in the worktree: the
    index's blob id for an unchanged tracked file, the disk's for a modified, deleted or
    untracked (not ignored) one."""
    specs = ["--", *pathspecs] if pathspecs else ["--", "."]
    rows: Dict[str, Tuple[str, str]] = {}
    # -v: lowercase assume-unchanged and S skip-worktree hide disk changes;
    # re-read them like conflicts (H is a plain cached file).
    for rec in _git(repo, "ls-files", "-s", "-v", "-z", *specs).split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        tag, m, sha, stage = meta.decode().split()
        p = path.decode("utf-8", "surrogateescape")
        if m == "160000":
            raise GateCacheError(f"{p}: a submodule; its commit and worktree are not keyed")
        rows[p] = (m, sha) if stage == "0" and tag == "H" else ("?", "")
    changed = {p.decode("utf-8", "surrogateescape")
               for p in _git(repo, "diff-files", "--name-only", "-z", *specs).split(b"\0") if p}
    if _SEEN is not None:
        # the index's blob id stands for a file read by no one here, so its stat is taken for _finish
        for p in sorted(p for p, (m, _) in rows.items() if m != "?" and p not in changed):
            with contextlib.suppress(FileNotFoundError):    # gone since git listed it: missing from one key
                _saw(os.path.join(repo, p), os.lstat(os.path.join(repo, p)))
    for p in [p for p, (m, _) in rows.items() if m == "?"] + sorted(changed):
        rows[p] = git_blob_id(os.path.join(repo, p))
    for rec in _git(repo, "ls-files", "-o", "--exclude-standard", "-z", *specs).split(b"\0"):
        if rec:
            p = rec.decode("utf-8", "surrogateescape")
            rows[p] = git_blob_id(os.path.join(repo, p))
    h = hashlib.sha256()
    for p in sorted(rows):
        m, sha = rows[p]
        h.update(f"{m} {sha} {p}\0".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


#: Derived build/bytecode outputs only; declare executed binaries as tools.
#: Every other ignored input is keyed.
IGNORED_SKIP = ("target", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                "*.egg-info", "*.pyc", "*.pyo", ".git")


def _skipped(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, pat) for pat in IGNORED_SKIP)


def _is_venv(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "pyvenv.cfg"))


#: Refuse unbounded ignored walks instead of hashing on every key.
IGNORED_MAX_ENTRIES = 200_000


def ignored_files(pathspecs: Sequence[str], *, repo: str) -> Dict[str, str]:
    """{path: identity} of what a tree holds that git does not see: ignored entries under pathspecs
    and what each link leads to (git keys only a link's text). Bounded by IGNORED_MAX_ENTRIES."""
    specs = ["--", *pathspecs] if pathspecs else ["--", "."]
    out: Dict[str, str] = {}
    norm = _Norm(repo)
    visited = [0]

    def count(n: int, rel: str) -> None:
        visited[0] += n     # every entry the walk meets, recorded or not, once
        if visited[0] > IGNORED_MAX_ENTRIES:
            raise GateCacheError(f"over {IGNORED_MAX_ENTRIES} ignored entries under the declared "
                                 f"trees (at {rel}); declare what the gate reads instead")

    keyed_links: set = set()        # the directory links keyed so far, by the path the walk names them

    def unlistable(err: OSError, path: str) -> None:
        # A directory that cannot be listed may hold what the gate reads, so its error escapes and
        # run() says "no key; running uncached" rather than store a PASS without it. So does a
        # directory link that was keyed and cannot be walked after all, whether its target went or
        # the link went with it: its key stands for the target's contents, which were never read.
        # Only a real directory gone since its parent was listed is left out, as a stat of it would
        # find nothing to key.
        if path in keyed_links or os.path.lexists(path):
            raise err

    def one(rel: str) -> None:
        p = os.path.join(repo, rel)
        if os.path.isdir(p) and _is_venv(p):
            return
        found: Dict[str, str] = {}
        # A link's text and real path are read right before the walk opens where it leads, as the
        # walk before treewalk read them right before its listdir: the root's here, and a link's
        # below it when its dir_link entry comes, which the walk yields at the link's turn. Read
        # after the listing, they could name a target the link was moved to since, beside the
        # contents of the one it led to before. Read when the parent was listed, the hashing of the
        # link's siblings would lie between the text and the contents.
        root_link = _link_target(p, norm)
        try:
            entries = treewalk.walk_tree(
                p,
                skip_dir=lambda n, path: _skipped(n) or _is_venv(path),
                skip_file=lambda n, _dir: _skipped(n),
                follow_dir_symlinks=True,
                on_error=unlistable,
                max_entries=IGNORED_MAX_ENTRIES,
                dedup_dirs=False,
                yield_dirs=True,
                entry_counter=visited,
            )
            for entry in entries:
                full_rel = rel if entry.rel == "." else os.path.join(rel, entry.rel)
                if entry.kind == "dir":
                    # Key directory contents; an empty directory remains an input itself (the root
                    # of a walk only when it is a link).
                    if entry.rel == ".":
                        if entry.is_link:
                            found[full_rel] = "dir:" + root_link
                    elif entry.is_link:
                        pass                              # keyed already, by its dir_link entry
                    elif entry.empty:
                        found[full_rel] = "dir:"
                elif entry.kind == "dir_link":
                    keyed_links.add(entry.path)
                    found[full_rel] = "dir:" + _link_target(entry.path, norm)
                elif entry.kind == "cycle":
                    # with the text its dir_link entry read, for the same reason
                    found[full_rel] = "cycle:" + found.get(full_rel, "dir:")[len("dir:"):]
                elif entry.kind == "file":
                    found[full_rel] = _link_target(entry.path, norm) + file_identity(entry.path)
                elif entry.kind == "special":
                    found[full_rel] = "special:" + _link_target(entry.path, norm)
                elif entry.kind == "broken" and entry.target is not None:
                    found[full_rel] = "broken:" + entry.target     # dangling, or a link loop (ELOOP)
                # a broken entry with no link text is gone since its directory was listed
        except treewalk.WalkLimitError as e:
            at = rel if e.rel == "." else os.path.join(rel, e.rel)
            raise GateCacheError(
                f"over {IGNORED_MAX_ENTRIES} ignored entries under the declared "
                f"trees (at {at}); declare what the gate reads instead") from None
        # In the order the recursive walk before treewalk keyed them: a directory's entries by name,
        # each subdirectory's own at its place (a/f before z), where treewalk gives a directory's
        # files before its subdirectories. The digest sorts its keys, so only a reader of this dict
        # sees the order.
        out.update(sorted(found.items(), key=lambda kv: kv[0].split(os.sep)))

    def keep(rels: List[str]) -> List[str]:
        count(len(rels), "the git listing")
        return [rel for rel in rels
                if rel and not any(_skipped(part) for part in rel.split("/")) and not any(
                    _is_venv(os.path.join(repo, *rel.split("/")[:i])) for i in range(1, rel.count("/") + 1))]

    def listed(*args: str) -> List[str]:
        return [rec.decode("utf-8", "surrogateescape").rstrip("/")
                for rec in _git(repo, "ls-files", "-z", *args, *specs).split(b"\0") if rec]

    for rel in keep(listed("-o", "-i", "--exclude-standard", "--directory")):
        one(rel)
    # Git keys link text; independently key its changing destination bytes.
    tracked_links = [rec.split(b"\t", 1)[1].decode("utf-8", "surrogateescape")
                     for rec in _git(repo, "ls-files", "-z", "-s", *specs).split(b"\0")
                     if rec.startswith(b"120000 ")]
    for rel in keep(tracked_links + listed("-o", "--exclude-standard")):
        if os.path.islink(os.path.join(repo, rel)) and rel not in out:
            one(rel)
    return out


def _ignored_digest(pathspecs: Sequence[str], repo: str) -> dict:
    files = ignored_files(pathspecs, repo=repo)
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(f"{p}\0{files[p]}\0".encode("utf-8", "surrogateescape"))
    return {"files": len(files), "digest": h.hexdigest()}


def dir_stat(path: str, files_only: bool = False) -> str:
    """sha256 over (name, type, size, mtime, inode, ctime) of a directory's entries, one level,
    links followed: an in-place edit changes ctime, which no user tool can set back. While a key is made, each
    link on the way to the directory is recorded for _finish's check."""
    h = hashlib.sha256()
    try:
        path = _real(path)
        names = sorted(os.listdir(path))
    except FileNotFoundError:
        return "absent"
    for n in names:
        try:
            st = os.stat(os.path.join(path, n))
        except FileNotFoundError:
            h.update(f"{n}\0dangling\0".encode())
            continue
        t = "d" if stat.S_ISDIR(st.st_mode) else "f"
        if files_only and t == "d":
            continue
        h.update(f"{n}\0{t}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_dev}:{st.st_ino}\0"
                 f"{st.st_ctime_ns}\0".encode("utf-8", "surrogateescape"))
    return h.hexdigest()



@dataclasses.dataclass
class Spec:
    """The declared inputs of one gate (paths relative to ``cwd``; pathspecs relative to the repo
    root)."""
    gate: str
    version: str = ""
    trees: Sequence[str] = ()
    files: Sequence[str] = ()
    dirs: Sequence[str] = ()
    dir_files: Sequence[str] = ()
    files_from: Sequence[str] = ()
    tools: Sequence[str] = ()
    probes: Sequence[str] = ()
    env: Sequence[str] = ()
    env_scan: Sequence[str] = ()
    #: registered names this gate never reads (a caller states why), an entry ending in * every name
    #: with that prefix: left out of the key, and the list itself is key material
    env_exclude: Sequence[str] = ()
    cwd: Optional[str] = None
    #: what the gate reads that no field above can name as it should (a corpus by content through
    #: another memo, say): a callable returning a JSON value, called on every key, so a value that
    #: moved during the run stores nothing. Its JSON, with the checkout written <repo>, is hashed into
    #: the manifest's "extra" field, one digest per top-level key of a dict. Raising means no key.
    extra: Optional[Callable[[], object]] = None
    #: this gate's own bound on how long a PASS is reused, in seconds, where it is shorter than
    #: GATECACHE_MAX_AGE_S (never part of the key)
    max_age_s: Optional[float] = None


def _registered_env() -> List[str]:
    try:
        from . import env as _env
        return list(_env.registry())
    except Exception:   # a checkout without env.tsv still keys the fixed names
        return []


_ENV_READ_RX = re.compile(
    r'env::var(?:_os)?\(\s*"([A-Z][A-Z0-9_]*)"|(?:option_)?env!\(\s*"([A-Z][A-Z0-9_]*)"'
    r"""|(?:environ(?:\.get)?\s*[\[(]|getenv\s*\()\s*['"]([A-Z][A-Z0-9_]*)['"]""")


_ENV_LITERAL_RX = re.compile(r"""["']([A-Z][A-Z0-9]*_[A-Z0-9_]+)["']""")


def scan_env(pathspecs: Sequence[str], *, repo: str) -> List[str]:
    """The env names the .rs and .py files under pathspecs may read: literal reads plus every
    NAME_WITH_UNDERSCORE literal, since a name can reach a read through a helper."""
    names = set()
    out = _git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *pathspecs)
    for rec in out.split(b"\0"):
        p = rec.decode("utf-8", "surrogateescape")
        if p.endswith((".rs", ".py")):
            try:
                with open(os.path.join(repo, p), encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except OSError:
                continue
            for m in _ENV_READ_RX.finditer(text):
                names.add(m.group(1) or m.group(2) or m.group(3))
            names.update(_ENV_LITERAL_RX.findall(text))
    return sorted(names)


def _env_names(extra: Iterable[str]) -> List[str]:
    names = set(_registered_env()) | set(ENV_ALWAYS) | set(extra)
    names |= {n for n in os.environ if n.startswith(ENV_PREFIXES)}
    return sorted(n for n in names if n not in VOLATILE and not n.startswith("GATECACHE"))


def _excluded(name: str, exclude: Sequence[str]) -> bool:
    """Whether a Spec's env_exclude leaves ``name`` out: by name, or by prefix for an entry ending in *."""
    return any(name == e or (e.endswith("*") and name.startswith(e[:-1])) for e in exclude)


class _Norm:
    """Repo and SCRATCH_ROOTS prefixes written as <repo>/<NAME>, so worktrees and fresh run dirs
    key alike."""

    def __init__(self, repo: str, scratch: bool = False) -> None:
        roots = {r: "<repo>" for r in (repo, os.path.realpath(repo))}
        self.pid_rx = None
        if scratch:
            for n in SCRATCH_ROOTS:
                v = os.environ.get(n, "").rstrip("/")
                if len(v) > 1 and os.path.isabs(v):
                    for r in (v, os.path.realpath(v)):
                        roots.setdefault(r, f"<{n}>")
            labels = "|".join(re.escape(f"<{n}>") for n in SCRATCH_ROOTS)
            pids = "|".join(str(p) for p in sorted({os.getpid(), os.getppid()}))
            self.pid_rx = re.compile(rf"^((?:{labels})/[^/]*?)-(?:{pids})(?=/|$)")
        self.roots = sorted(roots.items(), key=lambda kv: len(kv[0]), reverse=True)

    def __call__(self, s: str) -> str:
        for r, label in self.roots:
            s = s.replace(r, label)
        return s

    def per_process(self, s: str) -> str:
        """A PER_PROCESS_DIR_ENV value: also its ``-<pid>`` name suffix, when that is this
        process's pid or its parent's (a child gatecache run inherits its parent's)."""
        s = self(s)
        return self.pid_rx.sub(r"\1-<pid>", s) if self.pid_rx is not None else s


#: names whose value is a scratch dir made per process, rsi_core.testrun.subdir(per_process=True),
#: whose name carries the pid: the conftests' empty KernelBox config dir (live_optin.blind), new
#: in every pytest process. Only these: another value's per-process dir, a CFLAGS include dir
#: say, is a different input in another process.
PER_PROCESS_DIR_ENV = frozenset({"KBOX_MCP_CONFIG_DIR"})


def resolve_tool(name: str, cwd: str) -> Optional[str]:
    """The file a tool name runs: a path as given (relative to ``cwd``), a bare name by PATH; a
    rustup proxy (cargo, rustc, ...) by ``rustup which`` in ``cwd``, where a rust-toolchain file
    can pick the toolchain."""
    if os.sep in name:
        p = name if os.path.isabs(name) else os.path.join(cwd, name)
        return p if os.path.exists(p) else None
    p = shutil.which(name)
    if p and name != "rustup" and os.path.basename(os.path.realpath(p)).startswith("rustup"):
        r = subprocess.run(["rustup", "which", name], cwd=cwd, capture_output=True, text=True)
        if r.returncode or not r.stdout.strip():
            raise GateCacheError(f"{name} is a rustup proxy and `rustup which {name}` failed: "
                                 f"{r.stderr.strip()[-200:]}")
        return r.stdout.strip()
    return p


_resolve_tool = resolve_tool


def _files_from(cmd: str, cwd: str) -> List[str]:
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True)
    if p.returncode:
        raise GateCacheError(f"--files-from {cmd!r} exited {p.returncode}: "
                             f"{p.stderr.decode(errors='replace')[-300:]}")
    out = os.fsdecode(p.stdout)     # a name need not be UTF-8
    if "\0" in out:                # NUL-separated: a path may hold a newline
        return [f for f in out.split("\0") if f]
    return [ln for ln in out.splitlines() if ln.strip()]


def _link_target(path: str, norm: Callable[[str], str]) -> str:
    """Both link text and real path: an alias resolver can refuse an identical file at another
    target."""
    if not os.path.islink(path):
        return ""
    return "link:" + norm(os.readlink(path)) + ">" + norm(os.path.realpath(path)) + ":"


def _missing_or(path: str, norm: Callable[[str], str]) -> str:
    """A broken alias differs from absence, even beside a usable .zst sibling."""
    try:
        return _link_target(path, norm) + file_identity(path)
    except FileNotFoundError:
        try:
            return "dangling:" + norm(os.readlink(path))
        except OSError:
            return "absent"


def _extra_digests(extra: Callable[[], object], norm: Callable[[str], str]):
    """The manifest's "extra" field: the sha256 of the JSON ``extra()`` returns, with the checkout written
    <repo>, or for a dict one per top-level key, so a manifest says which part moved."""
    try:
        value = extra()
        parts = value if isinstance(value, dict) else {"": value}
        texts = {k: json.dumps(v, sort_keys=True, ensure_ascii=False) for k, v in parts.items()}
    except Exception as e:      # an input it could not read, or no JSON: no key, the gate runs uncached
        raise GateCacheError(f"Spec.extra: {e!r}") from None
    digests = {k: hashlib.sha256(norm(t).encode("utf-8", "surrogateescape")).hexdigest() for k, t in texts.items()}
    return digests if isinstance(value, dict) else digests[""]


def key(spec: Spec, argv: Sequence[str]) -> Tuple[str, dict]:
    """(hex key, public manifest)."""
    cwd = os.path.abspath(spec.cwd or os.getcwd())
    repo = repo_root(cwd)
    norm = _Norm(repo)
    man: dict = {"format": FORMAT, "gate": spec.gate, "version": spec.version,
                 "argv": [norm(a) for a in argv], "cwd": norm(cwd)}
    if spec.trees:
        man["trees"] = {"specs": list(spec.trees), "digest": tree_digest(spec.trees, repo=repo),
                        "ignored": _ignored_digest(spec.trees, repo)}
    files = {}
    for f in spec.files:
        p = os.path.join(cwd, os.path.expanduser(f))
        try:
            files[norm(f)] = _missing_or(p, norm)
        except OSError as e:
            raise GateCacheError(f"--file {f}: {e}") from None
    if files:
        man["files"] = files
    if spec.dirs:
        man["dirs"] = {norm(d): dir_stat(os.path.join(cwd, os.path.expanduser(d))) for d in spec.dirs}
    if spec.dir_files:
        man["dir_files"] = {norm(d): dir_stat(os.path.join(cwd, os.path.expanduser(d)), files_only=True)
                            for d in spec.dir_files}
    lists = {}
    for cmd in spec.files_from:
        h = hashlib.sha256()
        for f in _files_from(cmd, cwd):
            p = os.path.join(cwd, f)
            try:
                d = _missing_or(p, norm)
            except OSError as e:
                raise GateCacheError(f"--files-from {f}: {e}") from None
            h.update(f"{norm(os.path.abspath(p))}\0{d}\0".encode("utf-8", "surrogateescape"))
        lists[norm(cmd)] = h.hexdigest()
    if lists:
        man["files_from"] = lists
    tools = {}
    for t in spec.tools:
        p = _resolve_tool(os.path.expanduser(t), cwd)
        if p is None:
            tools[norm(t)] = "absent"
            continue
        real = os.path.realpath(p)
        try:
            # whether this account may run it (os.access, so a shared tool whose owner took the group's or
            # others' execute bit away counts too, not only the owner's bit): a tool that can no longer run fails
            # where it passed. Only a missing right is written, so a runnable tool's key stays what it was
            x = "" if os.access(p, os.X_OK) else " -x"
            tools[norm(t)] = f"{norm(real)} {digest(p)}{x}"    # by p, so each link from PATH to it is recorded
        except OSError as e:
            raise GateCacheError(f"--tool {t}: {e}") from None
    if tools:
        man["tools"] = tools
    probes = {}
    for cmd in spec.probes:
        try:
            p = subprocess.run(shlex.split(cmd), cwd=cwd, capture_output=True, timeout=60)
            out = b"rc=%d\n" % p.returncode + p.stdout + p.stderr
        except FileNotFoundError:
            out = b"absent"
        except subprocess.TimeoutExpired:
            raise GateCacheError(f"--probe {cmd!r} timed out") from None
        probes[norm(cmd)] = hashlib.sha256(norm(out.decode("utf-8", "surrogateescape"))
                                           .encode("utf-8", "surrogateescape")).hexdigest()
    if probes:
        man["probes"] = probes
    if spec.extra is not None:
        man["extra"] = _extra_digests(spec.extra, norm)
    env_full, env_pub = {}, {}
    scanned = scan_env(spec.env_scan, repo=repo) if spec.env_scan else []
    if spec.env_scan:
        man["env_scan"] = list(spec.env_scan)
    env_norm = _Norm(repo, scratch=True)
    if spec.env_exclude:
        man["env_exclude"] = sorted(spec.env_exclude)
    for n in _env_names([*spec.env, *scanned]):
        v = os.environ.get(n)
        if v is None or _excluded(n, spec.env_exclude):
            # Unset names add no material; explicitly empty names still key.
            continue
        if n == "PATH":
            # a later duplicate entry never decides what a name resolves to, and a nested
            # shell adds them
            v = os.pathsep.join(dict.fromkeys(v.split(os.pathsep)))
        nv = env_norm.per_process(v) if n in PER_PROCESS_DIR_ENV else env_norm(v)
        d = hashlib.sha256(nv.encode("utf-8", "surrogateescape")).hexdigest()
        extra = env_identity(n, v, cwd, repo) if v else ""
        if extra:   # the file (or pkg-config dirs) the value names: an input too
            d = hashlib.sha256(f"{d}\0{extra}".encode()).hexdigest()
        env_full[n] = d
        env_pub[n] = "set" if _SECRETISH.search(n) else d[:16]
    man["env"] = env_pub
    if picked := system_libs_selected():
        raise GateCacheError(f"{picked} is set: a -sys build links system libraries found by "
                             "pkg-config, whose bytes the key does not read")
    material = dict(man, env=env_full)
    _MEMO.save()
    k = hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return k, man



_GATE_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


def _gate_dir(gate: str) -> str:
    if not _GATE_RX.match(gate):
        raise GateCacheError(f"gate name {gate!r}: letters, digits, '.', '_', '-' only")
    return os.path.join(store_dir(), gate)


def _atomic_write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_bytes(path, data, create_mode=0o600, fsync=False)


def _load(spec: Spec, k: str) -> Optional[dict]:
    """The PASS stored under key ``k`` that the gate may reuse: no older than GATECACHE_MAX_AGE_S, nor than
    the gate's own Spec.max_age_s."""
    path = os.path.join(_gate_dir(spec.gate), k + ".json")
    try:
        with open(path, encoding="utf-8") as f:
            e = json.load(f)
    except (OSError, ValueError):
        return None
    age = max_age_s() if spec.max_age_s is None else min(spec.max_age_s, max_age_s())
    ok = (isinstance(e, dict) and e.get("format") == FORMAT and e.get("key") == k
          and e.get("gate") == spec.gate and e.get("verdict") == "PASS"
          and time.time() - float(e.get("created", 0)) <= age)
    return e if ok else None


def _drop(gate: str, k: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(_gate_dir(gate), k + ".json"))


def _head(cwd: str) -> str:
    try:
        return _git(cwd, "rev-parse", "HEAD").decode().strip()
    except GateCacheError:
        return ""


def _store(gate: str, k: str, man: dict, wall: float, cwd: str) -> None:
    e = {"format": FORMAT, "gate": gate, "key": k, "verdict": "PASS", "created": time.time(),
         "created_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_s": round(wall, 2),
         "host": socket.gethostname(), "checkout": cwd, "head": _head(cwd), "manifest": man}
    _atomic_write(os.path.join(_gate_dir(gate), k + ".json"),
                  json.dumps(e, indent=1, sort_keys=True).encode())
    _prune(gate)


#: a key lock with no stored PASS beside it (a failed or unmeasured run's, or
#: one whose entry was pruned) is removed once unused this long
LOCK_IDLE_S = 600


def _prune(gate: str) -> None:
    d = _gate_dir(gate)
    try:
        names = os.listdir(d)
    except OSError:
        return
    now, age = time.time(), max_age_s()
    rows, locks = [], []
    for n in names:
        p = os.path.join(d, n)
        with contextlib.suppress(OSError):
            mt = os.stat(p).st_mtime
            if n.endswith(".lock"):
                locks.append((mt, p))
            elif now - mt > max(age, 3600) or (now - mt > 3600 and
                    (n.startswith(".tmp.") or re.fullmatch(r"\..+\.[0-9a-f]{12}\.tmp", n))):
                os.unlink(p)
            elif n.endswith(".json"):
                rows.append((mt, p))
    for _mt, p in sorted(rows, reverse=True)[KEEP_PER_GATE:]:
        with contextlib.suppress(OSError):
            os.unlink(p)
    for mt, p in locks:
        if now - mt > LOCK_IDLE_S and not os.path.exists(p[:-5] + ".json"):
            _unlink_lock(p)


def _unlink_lock(path: str) -> None:
    """Unlink only while locked and still naming this inode, so two runs never lock different
    inodes for one key."""
    import fcntl
    try:
        fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.path.samestat(os.fstat(fd), os.stat(path)):
            os.unlink(path)
    except OSError:
        pass   # held by a run, or already gone
    finally:
        os.close(fd)


@contextlib.contextmanager
def _key_lock(gate: str, k: str):
    """Serialize one (gate, key), so waiting runs reuse the first PASS; reopen a lock pruned
    between open and acquire."""
    import fcntl
    d = _gate_dir(gate)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, k + ".lock")
    said = False
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not said:
                    _say(f"{gate}: an identical run is in progress; waiting for its verdict")
                    said = True
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                same = os.path.samestat(os.fstat(fd), os.stat(path))
            except FileNotFoundError:
                same = False
        except BaseException:
            os.close(fd)
            raise
        if same:
            break
        os.close(fd)
    try:
        with contextlib.suppress(OSError):
            os.utime(fd)   # its mtime says when a run last used it (LOCK_IDLE_S)
        yield
    finally:
        os.close(fd)


def _age(e: dict) -> str:
    s = time.time() - float(e.get("created", 0))
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def _hit_line(gate: str, k: str, e: dict) -> str:
    return (f"HIT {gate}: PASS reused (key {k[:12]}, recorded {_age(e)} ago at "
            f"{(e.get('head') or '?')[:10]}, the run took {e.get('wall_s', '?')} s); every "
            f"declared input is unchanged. GATECACHE=off runs it, GATECACHE=verify checks it.")



def _call(argv: Sequence[str], cwd: str) -> Tuple[int, bool]:
    """Even a trapped signal followed by exit 0 counts as stopped (128 + signal); off the main
    thread a PASS is never stored."""
    import threading
    if threading.current_thread() is not threading.main_thread():
        rc = subprocess.call(list(argv), cwd=cwd)
        return (128 - rc if rc < 0 else rc), False
    sigs = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old, got, child = {}, [], []

    def forward(n, _f):
        got.append(n)
        for c in child:
            c.send_signal(n)
    try:
        for s in sigs:      # before the child starts: no window for a lost signal
            with contextlib.suppress(ValueError):   # not the main thread
                old[s] = signal.signal(s, forward)
        p = subprocess.Popen(list(argv), cwd=cwd)
        child.append(p)
        if got:
            p.send_signal(got[0])
        rc = p.wait()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    if rc < 0:
        return 128 - rc, False
    if got and rc == 0:
        _say(f"the run was sent signal {got[0]} and exited 0: not a PASS")
        return 128 + got[0], False
    return rc, not got


def run(spec: Spec, argv: Sequence[str]) -> int:
    """Run ``argv`` as the gate ``spec.gate`` unless its PASS is stored; the exit status."""
    cwd = os.path.abspath(spec.cwd or os.getcwd())
    m = mode()
    if m == "off":
        _say(f"{spec.gate}: GATECACHE=off: running, storing nothing")
        return _call(argv, cwd)[0]
    try:
        with _reading() as seen:
            k, man = key(spec, argv)
    except (GateCacheError, OSError) as e:
        _say(f"{spec.gate}: no key ({e}); running uncached")
        return _call(argv, cwd)[0]
    if m == "on":
        e = _load(spec, k)
        if e:
            _say(_hit_line(spec.gate, k, e))
            return 0
    try:
        return _run_keyed(spec, argv, cwd, m, k, man, seen)
    finally:
        _prune(spec.gate)   # a failed run's idle lock too


def _run_keyed(spec: Spec, argv: Sequence[str], cwd: str, m: str, k: str, man: dict, seen: dict) -> int:
    with contextlib.ExitStack() as stack:
        if m == "on":
            stack.enter_context(_key_lock(spec.gate, k))
            e = _load(spec, k)
            if e:
                _say(_hit_line(spec.gate, k, e))
                return 0
        prior = _load(spec, k) if m == "verify" else None
        _say(f"MISS {spec.gate} (key {k[:12]}): running")
        t0 = time.monotonic()
        rc, storable = _call(argv, cwd)
        wall = time.monotonic() - t0
        if rc != 0:
            if prior is not None:
                _drop(spec.gate, k)
                _say(f"GATECACHE VERIFY MISMATCH {spec.gate}: a PASS is stored under key {k[:12]} "
                     f"(recorded {_age(prior)} ago at {(prior.get('head') or '?')[:10]}) but the "
                     f"real run exited {rc}. The entry is dropped. An input the gate reads is "
                     f"not declared: find it with `python3 -m rsi_core.gatecache audit`.")
            return rc
        if not storable:
            _say(f"{spec.gate}: signals cannot be watched off the main thread: PASS not stored")
            return 0
        _finish(spec, argv, k, man, wall, cwd, seen)
        return 0


def _finish(spec: Spec, argv: Sequence[str], k: str, man: dict, wall: float, cwd: str, seen: dict) -> None:
    """Store the PASS of a run keyed ``k``, whose key read the files ``seen``, when a second key reads the same."""
    try:
        with _reading() as again:
            k2, _ = key(spec, argv)
    except (GateCacheError, OSError) as e:
        _say(f"{spec.gate}: PASS not stored: the inputs could not be re-read ({e})")
        return
    if k2 != k:
        _say(f"{spec.gate}: PASS not stored: an input changed during the run")
        return
    written = sorted(p for p in seen.keys() | again.keys() if seen.get(p) != again.get(p))
    if written:
        _say(f"{spec.gate}: PASS not stored: {len(written)} input(s) were written during the run, though their "
             f"bytes read the same again ({written[0]})")
        return
    try:
        _store(spec.gate, k, man, wall, cwd)
        _say(f"{spec.gate}: PASS stored (key {k[:12]}, {wall:.1f} s)")
    except OSError as e:
        _say(f"{spec.gate}: PASS not stored ({e})")


def check(fn: Callable[[], object], spec: Spec, argv: Sequence[str] = ()) -> bool:
    """The in-process form of ``run``: call ``fn`` (which raises on a failure, and returns NotStored for
    a pass that must not be stored) unless the gate's PASS is stored. True when a stored PASS was
    reused."""
    m = mode()
    if m == "off":
        fn()
        return False
    cwd = os.path.abspath(spec.cwd or os.getcwd())
    try:
        with _reading() as seen:
            k, man = key(spec, argv)
    except (GateCacheError, OSError) as e:
        _say(f"{spec.gate}: no key ({e}); running uncached")
        fn()
        return False
    if m == "on":
        e = _load(spec, k)
        if e:
            _say(_hit_line(spec.gate, k, e))
            return True
    prior = _load(spec, k) if m == "verify" else None
    t0 = time.monotonic()
    try:
        with _signals_seen() as got:
            result = fn()
    except BaseException as exc:
        if prior is not None and not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            _drop(spec.gate, k)
            raise GateCacheMismatch(
                f"GATECACHE VERIFY MISMATCH {spec.gate}: a PASS is stored under key {k[:12]} "
                f"but the real check failed: {exc!r}") from exc
        raise
    if got:
        _say(f"{spec.gate}: the check was sent signal {got[0]} and returned: not a PASS, not stored")
        return False
    if got is None:
        _say(f"{spec.gate}: signals cannot be watched off the main thread: PASS not stored")
        return False
    if isinstance(result, NotStored):
        _say(f"{spec.gate}: PASS not stored: {result.why}")
        return False
    _finish(spec, argv, k, man, time.monotonic() - t0, cwd, seen)
    return False


@contextlib.contextmanager
def _signals_seen():
    """Yields None off the main thread, where handlers cannot be installed."""
    import threading
    if threading.current_thread() is not threading.main_thread():
        yield None
        return
    got: List[int] = []
    old = {}

    def seen(n, frame):
        got.append(n)
        prev = old.get(n)
        if callable(prev):
            prev(n, frame)
        elif prev == signal.SIG_DFL:
            signal.signal(n, signal.SIG_DFL)
            os.kill(os.getpid(), n)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        with contextlib.suppress(ValueError):   # not the main thread
            old[s] = signal.signal(s, seen)
    try:
        yield got
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def entries(gate: Optional[str] = None) -> List[dict]:
    """The stored PASS entries (of one gate, or of all), as written."""
    root = store_dir()
    if gate:
        gates = [gate]
    elif os.path.isdir(root):
        gates = sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n)))
    else:
        gates = []
    out = []
    for g in gates:
        d = _gate_dir(g)
        for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if n.endswith(".json") and not n.startswith("."):
                with contextlib.suppress(OSError, ValueError):
                    with open(os.path.join(d, n), encoding="utf-8") as f:
                        out.append(json.load(f))
    return out


def clear(gate: Optional[str] = None) -> int:
    n = 0
    for e in entries(gate):
        _drop(e["gate"], e["key"])
        n += 1
    return n



_STRACE_RX = re.compile(r'^(\d+)\s+(\w+)\((AT_FDCWD, |-?\d+, )?"((?:[^"\\]|\\.)*)"(.*)$')
_FORK_RX = re.compile(r'^(\d+)\s+(?:<\.\.\. )?(?:clone3?|vfork|fork)\b.*= (\d+)$')
_INTERP_RX = re.compile(r"(/lib/python3\.[0-9]+/|/site-packages(/|$)|/pyvenv\.cfg$|\._?pth$|"
                        r"/__pycache__(/|$)|\.pyc$|/__editable__\.)")
_SHLIB_RX = re.compile(r"(\.so(\.[0-9]+)*$|/glibc-hwcaps(/|$)|/tls(/|$))")
_SYSTEM = ("/proc/", "/sys/", "/dev/", "/etc/", "/usr/lib", "/usr/share/", "/lib", "/usr/include/",
           "/run/", "/var/", "/usr/local/lib", "/snap/")


def audit(spec: Spec, argv: Sequence[str], ignores: Sequence[str] = ()) -> int:
    """Run ``argv`` under strace and list every path it opened, stat-ed or ran that the declared
    inputs do not cover (the repo root written <repo>). rc 1 when there is any: declare them, or
    show why each cannot change the verdict."""
    if not shutil.which("strace"):
        _say("audit needs strace")
        return 2
    cwd = os.path.abspath(spec.cwd or os.getcwd())
    repo = repo_root(cwd)
    norm = _Norm(repo)
    with tempfile.TemporaryDirectory(prefix="gatecache-audit-") as td:
        log = os.path.join(td, "trace")
        rcfile = os.path.join(td, "rc")
        # Once the gate exits, detach strace (-I1 permits SIGTERM) so surviving
        # oracle daemons do not hold it open.
        st = subprocess.Popen(["strace", "-f", "-I1", "--seccomp-bpf", "-qq", "-s", "4096", "-o", log, "-e",
                               "trace=open,openat,openat2,execve,stat,lstat,newfstatat,statx,access,"
                               "faccessat,faccessat2,readlink,readlinkat,chdir,clone,clone3,fork,vfork",
                               "--", "sh", "-c", '"$@"; echo $? > "$0"', rcfile, *argv], cwd=cwd)
        while st.poll() is None and not os.path.exists(rcfile):
            time.sleep(0.2)
        if st.poll() is None:
            time.sleep(1.0)
            st.terminate()
        st.wait()
        try:
            with open(rcfile) as f:
                rc = int(f.read().strip() or 1)
        except (OSError, ValueError):
            rc = st.returncode or 1
        touched: Dict[str, str] = {}
        pid_cwd: Dict[str, str] = {}
        with open(log, errors="replace") as f:
            for ln in f:
                ln = ln.rstrip("\n")
                fm = _FORK_RX.match(ln)
                if fm:
                    pid_cwd[fm.group(2)] = pid_cwd.get(fm.group(1), cwd)
                    continue
                m = _STRACE_RX.match(ln)
                if not m:
                    continue
                pid, call, dirfd, path, rest = m.groups()
                here = pid_cwd.get(pid, cwd)
                if call == "chdir":
                    if rest.endswith("= 0"):
                        pid_cwd[pid] = os.path.normpath(os.path.join(here, path))
                    continue
                if not path or "\\" in path or (dirfd and dirfd != "AT_FDCWD, " and not path.startswith("/")):
                    continue
                p = os.path.normpath(os.path.join(here, path))
                what = "exec" if call == "execve" else ("dir" if "O_DIRECTORY" in rest else "file")
                if "= -1 ENOENT" in rest:
                    what += " (absent)"
                if p not in touched or touched[p].endswith("(absent)") or what == "exec":
                    touched[p] = what
    if not any(what == "exec" for what in touched.values()):
        # Empty tracing (e.g. refused ptrace) proves no input coverage.
        _say(f"audit {spec.gate}: strace recorded no exec, so nothing was traced "
             "(ptrace not permitted?); this is not a clean audit")
        return 2
    covered = _covered(spec, cwd, repo)
    skip = [store_dir(), sys.prefix, sys.base_prefix, tempfile.gettempdir(),
            os.path.join(repo, ".git"), os.path.realpath(os.path.join(repo, ".git"))]
    skip += [os.environ[v] for v in ("TMPDIR", "SYNTH_TMP") if os.environ.get(v)]
    gitdir = _git(repo, "rev-parse", "--git-common-dir").decode().strip()
    skip.append(os.path.realpath(os.path.join(repo, gitdir)))
    libdirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if d]
    bindirs = {os.path.normpath(d) for d in os.environ.get("PATH", "").split(os.pathsep) if d}
    ignore = [os.path.realpath(os.path.join(cwd, os.path.expanduser(i))) for i in ignores]

    def under(p: str, dirs: Iterable[str]) -> bool:
        return any(p == d or p.startswith(d.rstrip("/") + "/") for d in dirs if d)
    rows, programs = [], set()
    for p, what in sorted(touched.items()):
        in_repo = under(p, [repo])
        if what.endswith("(absent)") and (_SHLIB_RX.search(p) or os.path.dirname(p) in bindirs):
            continue   # the loader's library search, the shell's PATH search
        if what == "file" and os.path.isdir(p):
            continue   # a stat of a directory reads no content; a listing is "dir"
        if _INTERP_RX.search(p) or under(p, ignore):
            continue   # an interpreter's own installation; an --ignore prefix
        if what == "file" and os.path.dirname(p) in bindirs and os.access(p, os.X_OK):
            what = "exec?"   # found by a PATH search
        if not in_repo and (p.startswith(_SYSTEM) or under(p, skip) or under(p, libdirs)
                            or _SHLIB_RX.search(p)):
            continue
        if in_repo and under(p, [os.path.join(repo, ".git")] + skip[-1:]):
            continue
        if covered(p):
            continue
        if what in ("exec", "exec?") and p.startswith(("/usr/bin/", "/bin/", "/usr/sbin/", "/sbin/")):
            programs.add(p)
            continue
        rows.append(f"  {what:16} {norm(p)}")
    print(f"gatecache audit {spec.gate}: the command exited {rc}; "
          f"{len(rows)} touched path(s) no declared input covers")
    print("\n".join(rows))
    if programs:
        print("system programs it ran (declare the ones whose version can change the verdict "
              "as --tool): " + " ".join(sorted(programs)))
    return 1 if rows else 0


def _covered(spec: Spec, cwd: str, repo: str) -> Callable[[str], bool]:
    tracked = set()
    if spec.trees:
        for rec in _git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                        "--", *spec.trees).split(b"\0"):
            if rec:
                tracked.add(os.path.join(repo, rec.decode("utf-8", "surrogateescape")))
    tree_dirs = {os.path.dirname(p) for p in tracked}
    for d in list(tree_dirs):
        while d.startswith(repo) and d != repo:
            d = os.path.dirname(d)
            tree_dirs.add(d)
    files = {os.path.realpath(os.path.join(cwd, os.path.expanduser(f))) for f in spec.files}
    dirs = [os.path.realpath(os.path.join(cwd, os.path.expanduser(d)))
            for d in (*spec.dirs, *spec.dir_files)]
    listed = set()
    for cmd in spec.files_from:
        with contextlib.suppress(GateCacheError):
            listed |= {os.path.realpath(os.path.join(cwd, f)) for f in _files_from(cmd, cwd)}
    tools = set()
    for t in spec.tools:
        p = _resolve_tool(os.path.expanduser(t), cwd)
        if p:
            tools |= {p, os.path.realpath(p)}

    tree_roots = [os.path.join(repo, t).rstrip("/") for t in spec.trees
                  if os.path.isdir(os.path.join(repo, t))]

    def covered(p: str) -> bool:
        real = os.path.realpath(p)
        return (p in tracked or real in tracked or p in tree_dirs or real in files or p in files
                or real in listed or p in tools or real in tools
                or any(real == d or os.path.dirname(real) == d for d in dirs)
                # under a tree: its files, ignored ones too (ignored_files),
                # but not an ignored build output IGNORED_SKIP leaves out
                or (any(p.startswith(r + "/") for r in tree_roots)
                    and (not any(_skipped(c) for c in os.path.relpath(p, repo).split(os.sep))
                         or not _ignored(repo, p))))
    return covered


def _ignored(repo: str, path: str) -> bool:
    p = subprocess.run(["git", "-C", repo, "check-ignore", "-q", "--no-index", "--", path],
                       env=_git_env(), capture_output=True)
    return p.returncode == 0



def _spec_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--gate", required=True)
    ap.add_argument("--version", default="", help="bump to retire this gate's entries")
    ap.add_argument("--tree", action="append", default=[], help="git pathspec (repo-relative)")
    ap.add_argument("--file", action="append", default=[], help="a file by content")
    ap.add_argument("--dir", action="append", default=[], help="a directory by entry stat")
    ap.add_argument("--dir-files", action="append", default=[],
                    help="a directory's regular files by stat (its subdirectories left out)")
    ap.add_argument("--files-from", action="append", default=[],
                    help="shell command printing the files the gate reads")
    ap.add_argument("--tool", action="append", default=[], help="a program by content")
    ap.add_argument("--probe", action="append", default=[], help="a version command by output")
    ap.add_argument("--env", action="append", default=[], help="an env name beyond the default set")
    ap.add_argument("--env-scan", action="append", default=[],
                    help="pathspec: key every env name its .rs/.py files read by a literal name")
    ap.add_argument("--cwd", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)


def _spec(a: argparse.Namespace) -> Tuple[Spec, List[str]]:
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        raise SystemExit("gatecache: no command after --")
    return Spec(gate=a.gate, version=a.version, trees=a.tree, files=a.file, dirs=a.dir, dir_files=a.dir_files,
                files_from=a.files_from, tools=a.tool, probes=a.probe, env=a.env,
                env_scan=a.env_scan, cwd=a.cwd), cmd


def parse_spec(args: Sequence[str]) -> Tuple[Spec, List[str]]:
    """The Spec and the wrapped command that a ``run`` or ``key`` argument list (the words after
    the op) names, read as the CLI reads them."""
    ap = argparse.ArgumentParser(prog="python3 -m rsi_core.gatecache run")
    _spec_args(ap)
    return _spec(ap.parse_args(list(args)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m rsi_core.gatecache",
                                 description="Reuse a gate's PASS while none of its inputs changed.")
    sub = ap.add_subparsers(dest="op", required=True)
    for op in ("run", "key", "audit"):
        sp = sub.add_parser(op)
        if op == "audit":
            sp.add_argument("--ignore", action="append", default=[],
                            help="a path prefix the audit accepts (a derived cache, say)")
        _spec_args(sp)
    for op in ("ls", "clear"):
        sub.add_parser(op).add_argument("--gate")
    a = ap.parse_args(argv)
    try:
        if a.op == "run":
            return run(*_spec(a))
        if a.op == "key":
            k, man = key(*_spec(a))
            print(json.dumps({"key": k, "manifest": man}, indent=1, sort_keys=True))
            return 0
        if a.op == "audit":
            return audit(*_spec(a), ignores=a.ignore)
        if a.op == "ls":
            for e in sorted(entries(a.gate), key=lambda e: e.get("created", 0)):
                print(f"{e['gate']:24} {e['key'][:12]}  {_age(e):>9} ago  {e.get('wall_s', '?'):>7} s  "
                      f"{(e.get('head') or '?')[:10]}  {e.get('checkout', '')}")
            return 0
        if a.op == "clear":
            print(f"gatecache: cleared {clear(a.gate)} entr(y/ies)")
            return 0
    except GateCacheError as e:
        _say(str(e))
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
