"""Tool provenance: git state, the dependency report and its disk cache, the
workflow lock, and the `locate` verb."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from rsi_core import identity as _rsi_identity
from rsi_core.io import atomic_write_json
from rsi_core import serve_mode
from rsi_core import spans as _spans

from kerneltools.sassedit import session as _session

_S = _session.current


def _git_output(path: Path, args: list[str]) -> str | None:
    # --no-optional-locks: a provenance probe must never write; `git status` takes index.lock, and a
    # probe killed mid-way left it behind for every later git command. No git on the host
    # (the Modal image) answers like no repository.
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(path), *args], check=False, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None
    if proc.returncode:
        return None
    return proc.stdout.strip()


def _git_metadata(path: Path, by_root: dict | None = None) -> dict[str, object] | None:
    """The root and HEAD of the repository that holds ``path``, the git facts the workflow lock
    records and checks, or None outside a repository. ``by_root`` keeps one answer per repository for
    a caller asking about several paths: the roundtrip root, the freeform root and cuda-edit usually
    share one."""
    git_path = path if path.is_dir() else path.parent
    root = _git_output(git_path, ["rev-parse", "--show-toplevel"])
    if not root:
        return None
    if by_root is not None and root in by_root:
        return copy.deepcopy(by_root[root])
    root_path = Path(root)
    out = {"root": str(root_path), "head": _git_output(root_path, ["rev-parse", "HEAD"])}
    if by_root is not None:
        by_root[root] = copy.deepcopy(out)
    return out


def _git_root_metadata(root_path: Path) -> dict[str, object]:
    """Everything `locate` prints about the repository at ``root_path``: its HEAD, branch, upstream,
    origin/main, how far HEAD is ahead of and behind each, and whether the tree is dirty."""
    branch = _git_output(root_path, ["symbolic-ref", "--quiet", "--short", "HEAD"])
    head = _git_output(root_path, ["rev-parse", "HEAD"])
    upstream = _git_output(root_path, ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    upstream_head = _git_output(root_path, ["rev-parse", "--verify", upstream]) if upstream else None
    upstream_ahead, upstream_behind = _ahead_behind(root_path, head, upstream)
    origin_main = _git_output(root_path, ["rev-parse", "--verify", "refs/remotes/origin/main"])
    origin_main_ahead, origin_main_behind = _ahead_behind(
        root_path, head, "refs/remotes/origin/main" if origin_main else None)
    status = _git_output(root_path, ["status", "--porcelain"])
    return {
        "root": str(root_path), "head": head, "branch": branch, "detached": branch is None,
        "upstream": upstream, "upstream_head": upstream_head,
        "at_upstream": bool(head and upstream_head and head == upstream_head),
        "upstream_ahead": upstream_ahead, "upstream_behind": upstream_behind,
        "origin_main": origin_main,
        "at_origin_main": bool(head and origin_main and head == origin_main),
        "origin_main_ahead": origin_main_ahead, "origin_main_behind": origin_main_behind,
        "dirty": bool(status),
    }


def _ahead_behind(root_path: Path, head: str | None, other: str | None) -> tuple[int | None, int | None]:
    """How many commits ``head`` has that ``other`` lacks, and the reverse, or (None, None) when either
    is missing or git cannot say."""
    if not head or not other:
        return None, None
    relation = _git_output(root_path, ["rev-list", "--left-right", "--count", f"{head}...{other}"])
    parts = relation.split() if relation else []
    if len(parts) == 2 and all(part.isdigit() for part in parts):
        return int(parts[0]), int(parts[1])
    return None, None


# The provenance disk cache. The workflow lock's report of where sass_isa, the schema and cuda-edit
# came from records each repository's root and HEAD and the tool files' hashes, and one ktime build
# starts fifteen workflow processes. The cache serves the same bytes back while every input looks
# unchanged: the tool files by content, the solver
# sources the report fingerprints, each repository's HEAD and the values of its upstream and
# origin/main refs, and every binary the probe can run (probe_binaries), all in the key; and the
# Python code that made the report, which every entry names by the code map it was made under (in
# the ``.code`` directory beside the file, see _code_maps) and which must still be the code a reader
# runs. The report holds no working-tree state, so the TTL (KBOX_DEPCAPS_TTL, 600 s) only bounds an
# entry's age. KBOX_DEPCAPS_CACHE moves the file or, as `0`, turns it off; so does
# GIT_DIR / GIT_WORK_TREE / GIT_COMMON_DIR. Nothing is stored while the code is unknown. The
# RET.REL/RET.ABS probe is not part of the report: `locate` and `session-info` ask for its answer too
# (_dependency_capabilities(ret_probe=True)), which is kept with the report, in the session's slot and
# inside the report's own disk entry (_RET_IN_ENTRY), so it expires and is evicted with the report, and
# behind that for an hour under the probe's own key (_ret_probe), because it depends on the toolchain
# alone. A failed probe is never stored on disk.

_DEPCAPS_TTL_DEFAULT = 600.0


def _git_bytes(path: Path) -> bytes:
    """Public Git control bytes, inherited by a fork only while their native stat holds.

    Request-local Sessions hold user files. The existing public Session keeps these
    small tool metadata reads so a confined child can validate them without opening
    its parent checkout. A cache miss still performs the ordinary, fallible read.
    """
    from . import files
    with _session.bound(_session.DEFAULT):
        return files._cached_file(path)[1]


def _git_dir_for(path: Path) -> Path | None:
    """The `.git` directory that owns ``path`` (a worktree's `.git` file followed), by walking up: a
    subprocess would cost what the cache saves."""
    start = path if path.is_dir() else path.parent
    for candidate in [start, *start.parents]:
        marker = candidate / ".git"
        if marker.is_dir():
            return marker
        if marker.is_file():
            try:
                text = _git_bytes(marker).decode()
            except OSError as exc:
                raise _UnreadableRef(str(marker)) from exc
            if not text.startswith("gitdir:"):
                return None
            target = Path(text.split(":", 1)[1].strip())
            if not target.is_absolute():
                target = (candidate / target).resolve()
            return target if target.is_dir() else None
    return None


class _UnreadableRef(Exception):
    pass


def _refused_ref(path: Path, exc: OSError, name: str, refused_by_stat: bool) -> tuple:
    """What a ref file that exists but cannot be read keys as. With ``refused_by_stat``, a read refused
    by permission keys as the file's stat identity (rsi_core.identity.file_sig: device, inode, size,
    mtime, ctime), which moves whenever the file does. A person's read jail lets its serve stat the
    shared .git but never read it, so a ref another checkout rewrote cannot be read again, and without
    this the dependency report was probed again at every workflow lock for the serve's life. A
    file changed within RACY_NS of now is not keyed yet, because another write in the same clock tick
    could leave the same stat over other bytes. The stand-in keys a reuse only, never a git fact. Any
    other failure raises _UnreadableRef: a constant stand-in would never move."""
    if refused_by_stat and isinstance(exc, PermissionError):
        sig = _rsi_identity.file_sig(path)
        if sig is not None and time.time_ns() - sig[4] >= _rsi_identity.RACY_NS:
            return ("unreadable", str(path), sig)
    raise _UnreadableRef(name) from exc


def _read_ref(ref: str, dirs: tuple[Path, ...], common: Path, *, refused_by_stat: bool = False) -> object:
    """The value of ``ref``: its loose file, else its ``packed-refs`` line, else None. A file that exists
    but cannot be read raises _UnreadableRef, or keys by its stat with ``refused_by_stat`` (_refused_ref)."""
    for base in dirs:
        try:
            return _git_bytes(base / ref).strip()
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            continue
        except OSError as exc:
            return _refused_ref(base / ref, exc, ref, refused_by_stat)
    try:
        packed = _git_bytes(common / "packed-refs")
    except FileNotFoundError:
        return None
    except OSError as exc:
        return _refused_ref(common / "packed-refs", exc, "packed-refs", refused_by_stat)
    want = b" " + ref.encode()
    for line in packed.splitlines():
        if line.endswith(want) and not line.startswith((b"#", b"^")):
            return line[:-len(want)].strip()
    return None


_CONFIG_SECTION_RE = re.compile(r'\[\s*([A-Za-z0-9.-]+)(?:\s+"((?:[^"\\]|\\.)*)")?\s*\]')


def _config_value(raw: str) -> str:
    out, quoted = [], False
    for ch in raw.strip():
        if ch == '"':
            quoted = not quoted
            continue
        if ch in "#;" and not quoted:
            break
        out.append(ch)
    return "".join(out).strip()


def _refspec_match(src: str, ref: str) -> str | None:
    if "*" not in src:
        return "" if src == ref else None
    if src.count("*") != 1:
        return None
    pre, post = src.split("*")
    if (len(ref) < len(pre) + len(post) or not ref.startswith(pre) or not ref.endswith(post)):
        return None
    return ref[len(pre):len(ref) - len(post)]


def _refspec_destination(spec: str, ref: str) -> str | None:
    src, sep, dst = spec.lstrip("+").partition(":")
    if not sep or not dst or src.startswith("^"):
        return None
    mid = _refspec_match(src, ref)
    if mid is None or ("*" in src) != ("*" in dst) or dst.count("*") > 1:
        return None
    return dst.replace("*", mid)


# _branch_upstream_ref's answer for a config it cannot follow (an include, a negative refspec): ask git
_UPSTREAM_VIA_GIT = object()


def _parse_config(text: str, values: dict[tuple, list[str]]) -> None:
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("["):
            m = _CONFIG_SECTION_RE.match(line)
            if m is None:
                section = None
                continue
            name, sub = m.group(1), m.group(2)
            if sub is not None:
                section = (name.lower(), re.sub(r"\\(.)", r"\1", sub))
            elif "." in name:
                head, _, tail = name.partition(".")
                section = (head.lower(), tail.lower())
            else:
                section = (name.lower(), None)
            continue
        if section is None:
            continue
        key, eq, val = line.partition("=")
        values.setdefault((*section, key.strip().lower()), []).append(
            _config_value(val) if eq else "true")


def _config_true(vals: list[str] | None) -> bool:
    v = (vals or ["false"])[-1].strip().lower()
    if v in ("true", "yes", "on"):
        return True
    try:
        return int(v) != 0
    except ValueError:
        return False


def _branch_upstream_ref(common: Path, branch: str, git_dir: Path | None = None,
                         read: list | None = None) -> object:
    """The ref ``branch`` tracks (``@{upstream}``): branch.<b>.remote/merge through the remote's fetch
    refspecs, the first that maps it winning, with ``config.worktree`` read after the shared config as
    git does. An include or a negative refspec returns _UPSTREAM_VIA_GIT for git to answer. ``read``,
    once the config was read, gets every file the answer depends on: the config, config.worktree under
    the extension, and each file an include names (git reads those)."""
    try:
        text = (common / "config").read_text(errors="replace")
    except OSError:
        return None
    texts, shared, local, files = [text], {}, {}, [common / "config"]
    _parse_config(text, shared)
    if git_dir is not None and _config_true(shared.get(("extensions", None, "worktreeconfig"))):
        files.append(git_dir / "config.worktree")
        try:
            texts.append(files[-1].read_text(errors="replace"))
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise _UnreadableRef("config.worktree") from exc
        else:
            _parse_config(texts[-1], local)
    if read is not None:
        read.extend(files)
        read.extend(Path(base) / os.path.expanduser(p) for base, vals in ((common, shared), (git_dir, local))
                    for (section, _sub, key), paths in vals.items()
                    if section in ("include", "includeif") and key == "path" for p in paths)
    if any(re.search(r"^\s*\[\s*include", t, re.I | re.M) for t in texts):
        return _UPSTREAM_VIA_GIT

    def values(key: tuple) -> list[str]:
        return shared.get(key, []) + local.get(key, [])     # the worktree's after the shared
    remote = (values(("branch", branch, "remote")) or [None])[-1]
    merge = (values(("branch", branch, "merge")) or [None])[-1]
    if not remote or not merge:
        return None
    if remote == ".":
        return merge
    # no fetch line reads as git's default refspec
    specs = (values(("remote", remote, "fetch")) or [f"+refs/heads/*:refs/remotes/{remote}/*"])
    if any(spec.lstrip("+").startswith("^") for spec in specs):
        return _UPSTREAM_VIA_GIT
    return next((d for d in (_refspec_destination(s, merge) for s in specs) if d is not None), None)


def _git_upstream_ref(where: Path, branch: str) -> str | None:
    """Ask git, run in the worktree so it reads config.worktree too, what ``branch@{upstream}`` is.
    ``for-each-ref %(upstream)`` tells "no upstream" from "no answer"; anything git cannot answer
    raises _UnreadableRef, so the caller does not cache."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(where), "for-each-ref",
             "--format=%(refname) %(upstream)", f"refs/heads/{branch}"],
            check=False, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise _UnreadableRef(f"git upstream query: {exc}") from exc
    if proc.returncode:
        raise _UnreadableRef(f"git upstream query exited {proc.returncode}")
    for line in proc.stdout.splitlines():
        name, _, upstream = line.partition(" ")
        if name == f"refs/heads/{branch}":
            return upstream.strip() or None
    raise _UnreadableRef(f"branch {branch!r} not listed by git")


_UPSTREAM_MEMO_MAX = 64


def _upstream_ref(common: Path, branch: str, git_dir: Path, where: Path) -> str | None:
    """``branch``'s upstream (_branch_upstream_ref, else git), kept on the process's public Session by
    the stat identity (rsi_core.identity.file_sig) of every file the answer depends on, never by their
    text. A person's jailed fork may not read the shared config, so it reuses the answer its template
    found while those files hold, and no process keeps the config's text or values, where a
    remote URL can carry a credential. Not kept: a config that could not be read, or one changed
    within RACY_NS, whose stat could stay the same over other bytes. An include inside an included
    file is not keyed."""
    s, key = _session.DEFAULT, (str(common), str(git_dir), branch)
    with s.upstream_refs_lock:
        kept = s.upstream_refs.get(key)
    if kept is not None and all(_rsi_identity.file_sig(p) == sig for p, sig in kept[0]):
        return kept[1]
    pre = {p: _rsi_identity.file_sig(p) for p in (common / "config", git_dir / "config.worktree")}
    read: list[Path] = []
    up = _branch_upstream_ref(common, branch, git_dir, read)
    sigs = tuple((p, _rsi_identity.file_sig(p)) for p in read)
    if up is _UPSTREAM_VIA_GIT:
        up = _git_upstream_ref(where, branch)
    now = time.time_ns()
    if (read and all(pre.get(p, sig) == sig == _rsi_identity.file_sig(p) for p, sig in sigs)
            and all(sig is None or now - sig[4] >= _rsi_identity.RACY_NS for _p, sig in sigs)):
        with s.upstream_refs_lock:
            if len(s.upstream_refs) >= _UPSTREAM_MEMO_MAX:
                s.upstream_refs.clear()
            s.upstream_refs[key] = (sigs, up)
    return up


def _git_signature(path: Path, *, refs: bool = True, refused_by_stat: bool = False) -> tuple | None:
    """Cheap identity of the git facts the dependency report records for ``path``: HEAD and its commit,
    the upstream ref and commit, origin/main. Values, never mtimes: in a shared .git other worktrees
    move ref files constantly. ``refs=False`` leaves out the refs other checkouts move, for the pool
    and memo identity (origin/main moved 12 times in three hours on 2026-09-26, rebuilding every
    ktime press). ``refused_by_stat``: a ref whose read is refused keys by its stat (_refused_ref), for
    the dependency report's session stamp only. ``("no-git", path)``: no repository; None: unreadable,
    do not cache."""
    try:
        return _git_signature_values(path, refs=refs, refused_by_stat=refused_by_stat)
    except _UnreadableRef:
        return None


def _git_signature_values(path: Path, *, refs: bool = True, refused_by_stat: bool = False) -> tuple | None:
    git_dir = _git_dir_for(path)
    if git_dir is None:
        return ("no-git", str(path))
    common = git_dir
    marker = git_dir / "commondir"
    if marker.is_file():
        try:
            text = _git_bytes(marker).decode().strip()
        except OSError:
            return None
        common = Path(text)
        if not common.is_absolute():
            common = (git_dir / common).resolve()
    dirs = (git_dir,) if common == git_dir else (git_dir, common)
    try:
        head = _git_bytes(git_dir / "HEAD").decode("utf-8", "replace").strip()
    except FileNotFoundError:
        head = None
    except OSError:
        return None
    out: list[object] = [str(git_dir), str(common), head]

    def value(ref):
        return _read_ref(ref, dirs, common, refused_by_stat=refused_by_stat)
    if head and head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        out.append((ref, value(ref)))
        if refs and ref.startswith("refs/heads/"):
            branch = ref[len("refs/heads/"):]
            up = _upstream_ref(common, branch, git_dir, path if path.is_dir() else path.parent)
            # the report's at_upstream compares HEAD with this ref: key the ref and its commit
            out.append(("upstream", up, value(up) if up is not None else None))
    if refs:
        out.append(("origin/main", value("refs/remotes/origin/main")))
    return tuple(out)


def _path_signature(path: Path) -> tuple | None:
    """Path, size, mtime and content sha256: ~40 ms, and it catches a rebuilt file with the same size and
    mtime."""
    try:
        st = path.stat()
        digest = _tools._sha256_bytes(path.read_bytes())
    except OSError:
        return None
    return (str(path), st.st_size, st.st_mtime_ns, digest)


def _depcaps_cache_path() -> Path | None:
    env = os.environ.get("KBOX_DEPCAPS_CACHE")
    if env is not None:
        if env.strip() in ("", "0", "off", "no", "false"):
            return None
        return Path(env).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "kernelbox" / "provenance-v1.json"


def _depcaps_ttl() -> float:
    raw = os.environ.get("KBOX_DEPCAPS_TTL")
    if raw is None:
        return _DEPCAPS_TTL_DEFAULT
    try:
        return float(raw)
    except ValueError:
        return _DEPCAPS_TTL_DEFAULT


# a few entries: one build runs dump, edit and apply-project under different ambient arches
_PROVENANCE_MAX_ENTRIES = 16
# RET probe answers (an hour) live in a file of their own: checkouts on older code cut the shared
# report file to its 16 newest entries on every write, which evicted them within minutes
_RET_PROBE = "ret_probe"
# an hour, not the report's 600 s: what the key does not name (an uncommitted edit outside the
# keyed solver surfaces, a server already running from an older binary) goes stale at most that long
_RET_PROBE_TTL_S = 3600.0
# an hour of a busy machine's keys. At 64 the file held 51 code maps' keys on 2026-11-10, the oldest
# 202 s old, so a key was evicted and probed again long before its hour was up. A write first drops
# the entries past the TTL, which no reader would serve.
_RET_PROBE_MAX_ENTRIES = 1024
# how long a write waits for another process's write of the same file (a few ms) before it writes
# anyway, as every write did before the lock
_PROVENANCE_WRITE_WAIT_S = 2.0


def _provenance_file(name: str) -> Path | None:
    path = _depcaps_cache_path()
    if path is None or name != _RET_PROBE:
        return path
    return path.with_name(path.stem + ".ret-probe" + path.suffix)


def _provenance_code_dir() -> Path | None:
    """Where the code maps the entries were made under live."""
    path = _depcaps_cache_path()
    return None if path is None else path.with_name(path.stem + ".code")


def _report_code():
    """The code a report is made by: rsi_core.identity.code() without the entry script, or None when
    the code is unknown. Each kind of process has its own entry script (a serve, a workflow worker,
    a kbox command) and they share these reports, which the modules they import decide."""
    return _rsi_identity.code(entry=False)


def _code_maps(where: Path):
    """The rsi_core.identity.CodeMaps of the reports' code maps, one per Session and directory. A
    reader holds an entry while every module of its map is the one it loaded or, for one it has
    not loaded, the file the writer recorded is still what an import of it would find (the sass-isa
    tools a report runs become importable only after a sys.path edit made later in the process)."""
    memo = _S().provenance_code_maps
    maps = memo.get(str(where))
    if maps is None:
        # looked up on each call, so a test's stand-in for _report_code takes effect
        maps = memo[str(where)] = _rsi_identity.CodeMaps(where, code_of=lambda: _report_code())
    return maps


def _provenance_disk_read(name: str, key: str) -> dict[str, object] | None:
    entry = _provenance_disk_entry(name, key)
    return None if entry is None else entry[0]


def _provenance_disk_entry(name: str, key: str) -> tuple[dict[str, object], float] | None:
    """(value, the time it was stored) under ``name`` and ``key`` while it is fresh and made by this
    code, else None."""
    path = _provenance_file(name)
    ttl = _depcaps_ttl()
    if path is None or ttl <= 0:
        return None
    try:
        blob = json.loads(path.read_text())
        entry = blob["entries"][f"{name}:{key}"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(entry, dict) or entry.get("key") != key:
        return None             # a hand-edited or foreign entry is a miss, not a crash
    at = _at(entry)
    if at is None or not 0.0 <= time.time() - at <= (_RET_PROBE_TTL_S if name == _RET_PROBE else ttl):
        return None
    where = _provenance_code_dir()
    if where is None or not _code_maps(where).holds(entry.get("code")):
        return None             # made by other code than this process runs
    value = entry.get("value")
    return (copy.deepcopy(value), at) if isinstance(value, dict) else None


def _provenance_disk_write(name: str, key: str, value: dict[str, object],
                           into_entry: tuple[dict[str, object], float] | None = None) -> None:
    """Store ``value`` under ``name`` and ``key``, stamped now. ``into_entry``, an entry as
    _provenance_disk_entry read it, replaces only that entry, while it is stored unchanged, and keeps
    its time, so what is added to it expires with it."""
    path = _provenance_file(name)
    where = _provenance_code_dir()
    if path is None or where is None or _depcaps_ttl() <= 0:
        return
    code = _report_code()
    if code is None:
        return                  # this process cannot name the code that made the value
    try:
        sha = _code_maps(where).save(code)
    except OSError:
        return
    record = {"key": key, "at": time.time(), "code": sha, "value": value}
    # The read, merge and replace below is one step across processes and threads (each opens the
    # lock file, so threads exclude each other too), so two writers of different keys do not drop
    # each other's entry (the RET probe's one lock for every key used to order its writers). A write
    # that cannot take the lock in time is skipped: its snapshot could replace a newer file and drop
    # another writer's entry, while skipping costs only this entry. Each writer waits at most
    # _PROVENANCE_WRITE_WAIT_S, side by side with the others, not one after another.
    with contextlib.ExitStack() as stack:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        if not _flock(stack, path.with_name(path.name + ".write-lock"), _PROVENANCE_WRITE_WAIT_S):
            return
        try:
            try:
                blob = json.loads(path.read_text())
                entries = blob["entries"]
                if not isinstance(entries, dict):
                    raise ValueError("entries is not an object")
            except (OSError, ValueError, KeyError, TypeError):
                entries = {}
            if into_entry is not None:
                old = entries.get(f"{name}:{key}")
                if (not isinstance(old, dict) or old.get("key") != key or _at(old) != into_entry[1]
                        or old.get("value") != into_entry[0]):
                    return              # gone, or replaced since it was read
                record["at"] = into_entry[1]
            entries[f"{name}:{key}"] = record
            if name == _RET_PROBE:
                now = time.time()
                for k in [k for k, e in entries.items() if not _within_hour(e, now)]:
                    entries.pop(k)
            cap = _RET_PROBE_MAX_ENTRIES if name == _RET_PROBE else _PROVENANCE_MAX_ENTRIES
            if len(entries) > cap:
                for stale in sorted(
                        entries,
                        key=lambda k: _at(entries[k]) or float("-inf")
                )[:len(entries) - cap]:
                    entries.pop(stale, None)
            # 0600, as the mkstemp temp this replaced made it
            atomic_write_json(path, {"entries": entries}, create_mode=0o600, fsync=False)
        except OSError:
            return


def _at(entry: object) -> float | None:
    """An entry's time as a finite float, or None: a string, a bool, NaN, an infinity or an integer
    float() refuses (``10**400``) is no time, so its entry is never served and is evicted first."""
    at = entry.get("at") if isinstance(entry, dict) else None
    if isinstance(at, bool) or not isinstance(at, (int, float)):
        return None
    try:
        at = float(at)
    except OverflowError:
        return None
    return at if math.isfinite(at) else None


def _within_hour(entry: object, now: float) -> bool:
    """A RET probe answer a reader could still serve: made between now and _RET_PROBE_TTL_S ago."""
    at = _at(entry)
    return at is not None and 0.0 <= now - at <= _RET_PROBE_TTL_S


def _flock(stack: contextlib.ExitStack, lock_path: Path, wait_s: float) -> bool:
    """Take ``lock_path``'s exclusive flock for the rest of ``stack``, waiting at most ``wait_s``.
    False when it was not taken (a wedged holder, an unwritable directory)."""
    import fcntl
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context(open(lock_path, "a+"))
    except OSError:
        return False
    end = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= end:
                return False
            time.sleep(0.05)
        except OSError:
            return False


def _git_walk_agrees(path: Path, git_report: object) -> bool:
    """The cheap walk-up and `git rev-parse` agree on whether ``path`` sits in a repository; the report
    is stored only then."""
    try:
        found = _git_dir_for(path) is not None
    except _UnreadableRef:
        return False
    return found == (git_report is not None)


# the environment that steers the RET.REL/RET.ABS probe: nvdisasm, arch, assembler, schema and
# oracle. The report does not run the probe, but its key and session stamp key the probe's kept
# answers (the report's entry, _ret_probe_key, the session slot); over-keying the report only costs a
# rebuild. Left out: what can only make a working oracle fail, since a failed probe is never stored on
# disk, and NVDISASM_CACHE_DB, which says only where nvdisasm's answers are kept: a person's fork names its own
# (personal_backend.environment), so keying it missed the report its template had made in every
# person's workers.
_PROBE_ENV_KEYS = (
    "NVDISASM", "QRC_SM", "SASS_SERVE_BIN",
    "SASS_ISA_ROOT", "SASS_ISA_SCHEMA", "KBOX_SASS_ASSEMBLER_DIR",
    "SASS_ASSEMBLE_ORACLE_VERIFY", "SASS_ASSEMBLE_ORACLE_CACHE",
    "SASS_ASSEMBLE_ORACLE_ARCH", "SYNTH_ORACLE_SERVER", "SYNTH_SASS_BIN",
    "SYNTH_RUST_PROBE_BIN", "SYNTH_ROOT",
)


def stat_signature(path: Path) -> tuple:
    """Path, device, inode, size, mtime and ctime, no hash: new bytes move the ctime however they arrive,
    and no utime sets it back. A missing file keys as missing."""
    try:
        st = path.stat()
    except OSError:
        return (str(path), "missing")
    return (str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


# content_signature's memo lives on the session (stat identity -> sha256), shared through a small
# file so a spawned worker does not rehash ~0.8 GB; full-stat keys never match another machine's.
# The file keeps the entries processes used last: one machine's ~30 checkouts fill it.
_CONTENT_SHA_MAX = 16384


# the shared file's format: 2 left the inode out, 3 holds only digests the racy guard let through, so a
# file of an older format is read as empty and replaced
_CONTENT_SHA_FORMAT = 3


def _content_sha_cache_path() -> Path | None:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "kernelbox" / "content-sha-v2.json"


def _content_sha_load(sess) -> None:
    """Merge the machine's shared entries in, once per session (caller holds ``sess.content_sha_lock``),
    noting how many more entries the file takes before each one falls off (oldest first)."""
    if sess.content_sha_loaded:
        return
    sess.content_sha_loaded = True
    entries = _content_sha_read()
    room = _CONTENT_SHA_MAX - len(entries)
    for i, (ident, v) in enumerate(entries.items()):
        sess.content_sha.setdefault(ident, v)
        sess.content_sha_left[ident] = room + i


def _ident_of(path: Path) -> tuple | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), st.st_dev, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _content_sha_read() -> dict:
    path = _content_sha_cache_path()
    out: dict = {}
    try:
        doc = json.loads(path.read_text()) if path else None
        if not isinstance(doc, dict) or doc.get("v") != _CONTENT_SHA_FORMAT:
            return out
        entries = doc.get("entries")
        if not isinstance(entries, dict):
            return out
        for k, v in entries.items():
            try:
                ident = json.loads(k)
            except ValueError:
                continue
            if isinstance(ident, list) and len(ident) == 5 and isinstance(v, str):
                out[tuple(ident)] = v
    except (OSError, ValueError, TypeError, AttributeError):
        return {}
    return out


def content_sha_flush() -> None:
    """Write the entries this process used to the shared file's newest end, merged and pruned of entries
    whose file changed, atomically and owner-only. Best effort, never raises."""
    sess = _session.current()
    with sess.content_sha_lock:
        if not sess.content_sha_dirty:
            return
        sess.content_sha_dirty = False
        mine = {k: sess.content_sha[k] for k in sess.content_sha_used if k in sess.content_sha}
        sess.content_sha_used = dict.fromkeys(mine)     # bounded as the memo is
    path = _content_sha_cache_path()
    if path is None:
        return
    try:
        entries = _content_sha_read()
        for k, v in mine.items():           # what this session used goes to the newest end
            entries.pop(k, None)
            entries[k] = v
        live = {k: v for k, v in entries.items() if _ident_of(Path(k[0])) == k}
        if len(live) > _CONTENT_SHA_MAX:
            live = dict(list(live.items())[-_CONTENT_SHA_MAX:])
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"v": _CONTENT_SHA_FORMAT,
                                 "entries": {json.dumps(list(k)): v for k, v in live.items()}},
                          mode=0o600, fsync=False)
        with sess.content_sha_lock:
            sess.content_sha_left.update(dict.fromkeys(mine, _CONTENT_SHA_MAX))
    except OSError:
        pass


# files up to this size are hashed whole; bigger ones (bundle pickles run to 2 GB) by sampled blocks
_CONTENT_FULL_MAX = 16 << 20
_CONTENT_SAMPLE = 1 << 20
_CONTENT_SAMPLES = 8


def _hash_file(path: Path) -> str:
    """sha256 of the file (rsi_core.identity.digest), or past _CONTENT_FULL_MAX of evenly spaced 1 MiB
    blocks with their offsets (a cold key reads ~0.5 GB, not 24 GB). The caller adds size and mtime,
    so only an in-place rewrite restoring both and sparing the sampled blocks is missed."""
    if os.stat(path).st_size <= _CONTENT_FULL_MAX:
        return _rsi_identity.digest(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size <= _CONTENT_FULL_MAX:       # shrank since the stat: hashed whole all the same
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            return h.hexdigest()
        last = size - _CONTENT_SAMPLE
        for i in range(_CONTENT_SAMPLES):
            off = last * i // (_CONTENT_SAMPLES - 1)
            f.seek(off)
            h.update(off.to_bytes(8, "little") + f.read(_CONTENT_SAMPLE))
    return "sampled:" + h.hexdigest()


def _settled_ident(ident: tuple) -> bool:
    """Whether a digest of the bytes under ``ident`` (_ident_of's tuple) may be memoized: the file has
    not changed within rsi_core.identity.RACY_NS of now, so no later write in the same clock tick can
    leave the same stat over other bytes (tools-core-F11)."""
    return time.time_ns() - max(ident[3], ident[4]) >= _rsi_identity.RACY_NS


def content_signature(path: Path) -> tuple:
    """Path, size and content sha256: a file's identity across machines. A cross-process memo key must
    not hold device, inode or ctime: every Modal container re-materializes the image with new ones
    (14-16 s per kernel version per container). ``KBOX_BUILD_STAMP`` (an immutable image's identity)
    keys by path, size, mtime and stamp, reading no bytes.

    The memo below keys on the stat without the inode, because a Modal snapshot restore gives every
    file a new inode while its device, size, mtime and ctime hold, which rsi_core.identity's own memo
    (keyed on the inode) would rehash; it takes rsi_core.identity's digest and racy guard instead."""
    try:
        st = path.stat()
    except OSError:
        return (str(path), "missing")
    if stat.S_ISDIR(st.st_mode):
        return (str(path), "dir")
    stamp = (os.environ.get("KBOX_BUILD_STAMP") or "").strip()
    if stamp:
        return (str(path), st.st_size, st.st_mtime_ns, "stamp", stamp)
    # the memo's identity leaves the inode out: a Modal snapshot restore gives every file a new inode.
    # New bytes always move the ctime, so the ctime says "changed".
    ident = (str(path), st.st_dev, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    sess = _session.current()
    with sess.content_sha_lock:
        _content_sha_load(sess)
        digest = sess.content_sha.get(ident)
        if digest is not None:
            sess.content_sha_used[ident] = None
            if sess.content_sha_left.get(ident, _CONTENT_SHA_MAX) < _CONTENT_SHA_MAX // 4:
                sess.content_sha_dirty = True   # near the old end: the flush moves it to the new end
    if digest is None:
        try:
            with _spans.span("sassedit.content-hash"):      # a memo miss: the release's STAGE lines show it
                digest = _hash_file(path)
        except OSError:
            return (str(path), "unreadable")
        if _ident_of(path) == ident and _settled_ident(ident):  # unchanged while read, and settled
            with sess.content_sha_lock:
                if len(sess.content_sha) >= _CONTENT_SHA_MAX:
                    # drop the oldest, never the lot (a memo that cleared itself rehashed everything)
                    sess.content_sha.pop(next(iter(sess.content_sha)))
                sess.content_sha[ident] = digest
                sess.content_sha_used[ident] = None
                sess.content_sha_dirty = True
    if digest.startswith("sampled:"):
        return (str(path), st.st_size, st.st_mtime_ns, digest)
    return (str(path), st.st_size, digest)


# what sass-isa synthlib runs when its variable is unset, mirrored rather than imported (the key
# must stay a few stats; synthlib costs ~20 ms). The `sass` engine is not here: rsi_core.paths.sass_bin
# finds it for the assembler and the oracle alike (_engine_binary).
_SYNTH_BINARIES = (("SYNTH_RUST_PROBE_BIN", "regen-rs/target/fast/seed-gen"),)  # one-shot `seed-gen probe`


def _synth_roots(roots) -> list[Path]:
    """Where synthlib's binaries default to: $SYNTH_ROOT, else the sass-isa root its file resolves into."""
    env = os.environ.get("SYNTH_ROOT")
    if env is not None:
        return [Path(env)]
    out: list[Path] = []
    for root in roots:
        if root is None:
            continue
        found = (Path(root) / "tools" / "synthlib.py").resolve().parents[1]
        if found not in out:
            out.append(found)
    return out


def probe_binaries(roots) -> list[tuple[str, str | None]]:
    """(role, path) of every binary the RET.REL/RET.ABS probe can run besides nvdisasm (the door's
    identity keys that one), resolved as its caller resolves it, missing ones included: the `sass`
    engine its assembler and oracle run, and the oracle's `seed-gen`."""
    out: list[tuple[str, str | None]] = [("sass", _engine_binary())]
    synth_roots = _synth_roots(roots)
    for name, rel in _SYNTH_BINARIES:
        value = os.environ.get(name)
        if value is not None:
            out.append((name, str(Path(value))))
        else:
            out += [(name, str(base / rel)) for base in synth_roots]
    return out


def _nvdisasm_tag() -> str:
    """The identity of the nvdisasm every probe call runs (rsi_core.nvdisasm: hashed once per
    process, again when its stat moves), or 'missing'."""
    from rsi_core import nvdisasm as nvd
    try:
        return nvd.identity().tag
    except nvd.Unavailable:
        return "missing"


def _engine_binary() -> str | None:
    """The `sass` engine the probe's assembler and oracle run: rsi_core.paths.sass_bin(), the one
    finder, else the file it expected (keyed as missing or by its bytes), else None when its
    environment names disagree (the probe then refuses, and a failed probe is never stored)."""
    from rsi_core import paths
    try:
        return paths.sass_bin()
    except paths.Unresolved as e:
        return e.expected


def _probe_tool_signature(roots=(), *, ambient_sm: bool = True) -> tuple:
    env = tuple((name, os.environ.get(name)) for name in _PROBE_ENV_KEYS)
    # a binary rebuilt or replaced at the same path must move the key, not just its variable
    binaries = tuple((role, content_signature(Path(path)) if path else "missing")
                     for role, path in probe_binaries(roots)) + (("nvdisasm", _nvdisasm_tag()),)
    # the RET probe disassembles with the material's SM; without ambient_sm, a fresh process's SM
    sm = _jsonl._nvdisasm_sm() if ambient_sm else (os.environ.get("QRC_SM") or _common.DEFAULT_SM)
    return (env, sm, binaries)


_GIT_ENV_OVERRIDES = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")


def _git_env_overridden() -> bool:
    """`git` answers for a repository the walk-up cannot see: the walk-up's key would name another
    repository's report."""
    return any(os.environ.get(name) for name in _GIT_ENV_OVERRIDES)


def _locate_toolchain(schema: bool = True, require_arch: bool = False) -> tuple:
    """(nv, nv_free, schema, cuda_edit) as the report finds them, in that order. A missing one raises
    SystemExit (or OSError), a missing freeform root is None, and ``schema=False`` leaves the schema
    unlocated (None). ``require_arch`` refuses, before cuda-edit is looked for, a schema that names
    no arch under SYNTH_REQUIRE_ARCH=1, as the report's RET probe did when a freeform root ran it."""
    nv = _tools.locate_nv_root(require_freeform=False)
    try:
        nv_free = _tools.locate_nv_root(require_freeform=True)
    except SystemExit:
        nv_free = None
    found = _tools.locate_schema(nv_free or nv) if schema else None
    if require_arch and nv_free is not None:
        try:
            _tools.require_schema_arch(found)
        except Exception:
            pass    # a schema it cannot read: the probe reported that as "missing", and so it still does
    return nv, nv_free, found, Path(_tools.locate_cuda_edit())


def locate_dependencies() -> tuple | None:
    """(nv, nv_free, schema, cuda_edit) as the report finds them, or None when one cannot be found."""
    try:
        return _locate_toolchain()
    except (SystemExit, OSError):
        return None


def preload_git_identity() -> None:
    """Read only public Git control facts before a personal fork is confined.

    The existing stat-validated file cache carries them across the fork and across
    request-local Sessions. Changed or evicted metadata needs a new ordinary read;
    a confined process cannot silently substitute old facts.
    """
    located = locate_dependencies()
    if located is None:
        return
    nv, nv_free, _schema, cuda_edit = located
    for path in (nv, nv_free, cuda_edit, _common.WORKFLOW_SCRIPT):
        if path is not None:
            _git_signature(Path(path), refs=False)


def dependency_capabilities_key(*, ambient_sm: bool = True, refs: bool = True) -> str | None:
    """Everything that can change the dependency report, or None (then do not cache).
    ``ambient_sm=False`` keys a fresh worker's SM (workflow_pool.identity_key); ``refs=False`` is the
    pool/memo identity."""
    if _git_env_overridden():
        return None
    located = locate_dependencies()
    if located is None:
        return None
    nv, nv_free, schema, cuda_edit = located
    parts: list[object] = [str(nv), str(nv_free)]
    for probe in (nv, nv_free, cuda_edit):
        if probe is None:
            parts.append(None)
            continue
        signature = _git_signature(Path(probe), refs=refs)
        if signature is None:
            return None
        parts.append(signature)
    for probe in (schema, cuda_edit):
        signature = _path_signature(Path(probe))
        if signature is None:
            return None
        parts.append(signature)
    try:
        parts.append(_solver_code_sha256(nv, nv_free))
    except OSError:
        return None
    parts.append(_probe_tool_signature((nv, nv_free), ambient_sm=ambient_sm))
    return _tools._sha256_bytes(repr(parts).encode())


def _workflow_code_files() -> list[Path]:
    """The workflow's code: the old flat shim modules, the lent-verb registry (sass_verbs.py, which
    decides the verbs a command line has and the entry a project guide names) and every module of
    this package."""
    pkg = Path(__file__).resolve().parent
    return ([pkg.parent / name for name in _common.FAMILY_SHIMS] + [pkg.parent / "sass_verbs.py"]
            + sorted(pkg.glob("*.py")))


def _workflow_fingerprint() -> dict[str, object]:
    """The size and sha256 of the workflow's code, which the workflow lock records. SystemExit names
    a missing file: the fingerprint is not computed over less than the whole family."""
    base = _common.WORKFLOW_SCRIPT.parent
    h = hashlib.sha256()
    size = 0
    for p in _workflow_code_files():
        try:
            data = p.read_bytes()
        except FileNotFoundError:
            raise SystemExit(
                f"the SASS workflow's code is incomplete: {p} is missing, so its fingerprint "
                f"cannot be computed and no workflow lock is written or checked. "
                f"sassedit/common.py:FAMILY_SHIMS names the module files beside the sassedit "
                f"package; restore the file, or update that table if the module moved") from None
        size += len(data)
        h.update(p.relative_to(base).as_posix().encode() + b"\0" + data + b"\0")
    return {"path": str(_common.WORKFLOW_SCRIPT), "size": size, "sha256": h.hexdigest()}


def workflow_script_key(*, refs: bool = True) -> str | None:
    """The workflow script report's key: the files its fingerprint reads (_workflow_code_files) by
    content and the script checkout's git signature, or None (do not cache). The code that makes the
    report is the entry's own code identity, never this key's."""
    if _git_env_overridden():
        return None
    script = _common.WORKFLOW_SCRIPT
    signature = _git_signature(script, refs=refs)
    path_signatures = [_path_signature(p) for p in _workflow_code_files()]
    if signature is None or any(sig is None for sig in path_signatures):
        return None
    return _tools._sha256_bytes(repr([path_signatures, signature]).encode())


def _dependency_refs_stamp() -> tuple | None:
    """The git facts other checkouts move (_git_signature with refs): a session's report is reused only
    while this holds, so a warm worker that outlives a push re-reads them. A ref this process may not
    read (a person's read jail) holds by its stat, so the report probed after it moved is reused until it
    moves again, rather than probed at every lock; that report holds no git fact the probe could not
    read. None: nothing is reused."""
    try:
        nv, nv_free, _schema, cuda_edit = _locate_toolchain(schema=False)
    except (SystemExit, OSError):
        return None
    out = []
    for probe in (nv, nv_free, cuda_edit):
        if probe is None:
            out.append(None)
            continue
        sig = _git_signature(Path(probe), refused_by_stat=True)
        if sig is None:
            return None
        out.append(sig)
    return tuple(out)


def _refs_held(stamp, read) -> bool:
    """``stamp`` is readable and ``read()`` still returns it after the reads it bracketed."""
    return stamp is not None and read() == stamp


def _dependency_session_inputs() -> tuple | None:
    """What the disk key holds besides the git facts, read by stat: roots, schema, cuda-edit, solver code
    and the RET probe's env, SM and binaries, and every file beside the schema, because the assembler the
    RET probe runs reads its sidecars (silicon_legality.json) too. The report runs no probe, but the
    stamp also keys the probe's answer a session keeps in the report's slot. None: nothing is reused."""
    # each part timed apart, so a slower stamp names its part on the release's STAGE lines
    with _spans.span("sassedit.provenance-stamp-locate"):
        located = locate_dependencies()
    if located is None:
        return None
    nv, nv_free, schema, cuda_edit = located
    roots = [nv] if nv_free is None or nv_free == nv else [nv, nv_free]
    solver = tuple(stat_signature(Path(root) / rel) for root in roots for rel in SOLVER_CODE_SURFACES)
    try:
        # beside the schema's real file: the default schema.json is a symlink into schemas/<arch>/
        with _spans.span("sassedit.provenance-stamp-beside"):
            beside = tuple(stat_signature(p) for p in sorted(Path(schema).resolve().parent.iterdir())
                           if p.is_file())
    except OSError:
        return None
    with _spans.span("sassedit.provenance-stamp-tools"):
        tools = _probe_tool_signature((nv, nv_free))
    return (str(nv), str(nv_free), stat_signature(Path(schema)),
            stat_signature(Path(cuda_edit)), solver, tools, beside)


def _dependency_session_stamp() -> tuple | None:
    """What a session's report is reused under: its git refs and every other disk-key input. The refs
    alone let a report outlive the SM, env and binaries it was probed with. None: nothing is reused."""
    if _git_env_overridden():
        return None
    with _spans.span("sassedit.provenance-stamp-refs"):
        refs = _dependency_refs_stamp()
    inputs = _dependency_session_inputs()
    if refs is None or inputs is None:
        return None
    return (refs, inputs)


def _session_reports(s) -> dict:
    """``s``'s dependency reports as {SM: (stamp, report, ret)}, ``ret`` being the RET probe's
    (ok, lines) once a caller asked for it, else None; the legacy reset empties it."""
    reports = s.dependency_reports
    if reports is None:
        reports = s.dependency_reports = {}
    return reports


def _session_report(s, sm: str, stamp, ret_probe: bool = False) -> dict[str, object] | None:
    """The report in ``sm``'s slot while ``stamp`` is the one it was read under, with the RET probe's
    answer when ``ret_probe`` asks for it and the slot holds one; else None."""
    kept = _session_reports(s).get(sm)
    if kept is None or stamp is None or kept[0] != stamp or (ret_probe and kept[2] is None):
        return None
    return _with_ret(kept[1], kept[2] if ret_probe else None)


def _with_ret(report: dict[str, object], ret) -> dict[str, object]:
    """A copy of ``report``, with the RET probe's answer ``ret`` added to its sass_isa entry as
    `locate` and `session-info` print it, unless ``ret`` is None."""
    report = copy.deepcopy(report)
    if ret is not None:
        ok, lines = ret
        report["sass_isa"]["ret_rel_abs_selector"] = "ok" if ok else "missing"
        report["sass_isa"]["ret_rel_abs_reason"] = "" if ok or not lines else lines[-1]
    return report


def _dependency_capabilities(ret_probe: bool = False) -> dict[str, object]:
    """The session's report for the SM nvdisasm runs at while its stamp holds, else the disk
    cache's, else a new one. One slot per SM (a dump and apply-project's redump use different SMs);
    report and stamp enter together, after the stamp held, so no reader pairs them wrongly.

    ``ret_probe`` adds the RET.REL/RET.ABS probe's answer, as `locate` and `session-info` print it.
    It is kept as the report used to keep it when the report ran the probe: in the report's slot, a
    failure too, so a new stamp drops it; on disk under the report's key while the report's TTL
    holds, inside the report's own entry (_RET_IN_ENTRY); and behind that for an hour under the probe's own key (_ret_probe)."""
    s = _S()
    sm = _jsonl._nvdisasm_sm()
    with _spans.span("sassedit.provenance-stamp"):
        stamp = _dependency_session_stamp()
    report = _session_report(s, sm, stamp, ret_probe)
    if report is not None:
        return report
    # one probe per session: a background prewarm and a foreground op must not both probe
    with s.report_lock:
        # the refs or inputs may have moved while this call waited for the lock
        stamp = _dependency_session_stamp()
        report = _session_report(s, sm, stamp, ret_probe)
        if report is not None:
            return report
        kept = _session_reports(s).get(sm)
        key = dependency_capabilities_key()
        ret = entry = None      # entry: the report's disk entry and its time, read once
        built = False
        if stamp is not None and kept is not None and kept[0] == stamp:
            report, ret = kept[1], kept[2]       # the report is kept; only the probe's answer is new
            if ret_probe and ret is None and key is not None:
                entry = _provenance_disk_entry("dependencies", key)
                if entry is not None and {k: v for k, v in entry[0].items() if k != _RET_IN_ENTRY} != report:
                    entry = None                 # it holds another report than this session's
        else:
            with _spans.span("sassedit.provenance-disk"):
                entry = _provenance_disk_entry("dependencies", key) if key is not None else None
            if entry is not None:
                report = {k: v for k, v in entry[0].items() if k != _RET_IN_ENTRY}
            else:
                with _spans.span("sassedit.provenance-probe"):
                    report = _dependency_capabilities_uncached()
                built = True
        probed = False
        if ret_probe and ret is None:
            ret = _stored_ret(entry[0] if entry is not None else None)
            if ret is None and report["sass_isa"].get("freeform"):
                ret, probed = _ret_probe(Path(report["sass_isa"]["schema"])), True
            elif ret is None:
                ret = (False, [])
        # the stamp read before the key and the git reads counts only when it held across them: a ref
        # that moved meanwhile neither stamps the report nor enters the disk cache under the older key
        held = _refs_held(stamp, _dependency_session_stamp)
        # A passing probe's answer goes into the report's own entry, which keeps its age, so it expires
        # and is evicted with the report. A failed probe is never stored, and a report the disk would
        # refuse (a walk-up git disagrees with) is not stored at all.
        store_ret = probed and ret[0]
        with_ret = {**report, _RET_IN_ENTRY: {"ok": True, "lines": list(ret[1])}} if store_ret else report
        if key is not None and held:
            if built and _dependency_report_cacheable(report):
                _provenance_disk_write("dependencies", key, with_ret)
            elif store_ret and entry is not None and _dependency_report_cacheable(report):
                _provenance_disk_write("dependencies", key, with_ret, into_entry=entry)
        if held:
            _session_reports(s)[sm] = (stamp, copy.deepcopy(report), ret)
        return _with_ret(report, ret if ret_probe else None)


# the key of a report's disk entry that holds the RET probe's passing answer, once `locate`,
# `session-info` or `schema-check` asked for it; never part of the report itself
_RET_IN_ENTRY = "ret_probe"


def _stored_ret(value) -> tuple[bool, list[str]] | None:
    """The RET probe's passing answer inside a report's disk entry's value, else None."""
    stored = value.get(_RET_IN_ENTRY) if value is not None else None
    if not isinstance(stored, dict) or stored.get("ok") is not True or not isinstance(stored.get("lines"), list):
        return None
    return True, [str(line) for line in stored["lines"]]


def _dependency_report_cacheable(report: dict[str, object]) -> bool:
    """Whether ``report`` may enter the disk cache: not when the walk-up and git disagree."""
    try:
        nv, nv_free, _schema, cuda_edit = _locate_toolchain(schema=False)
    except (SystemExit, OSError):
        return False
    sass_isa = report.get("sass_isa") or {}
    pairs: list[tuple[Path, object]] = [
        (Path(nv), sass_isa.get("roundtrip_git")),
        (cuda_edit, (report.get("cuda_edit") or {}).get("git")),
    ]
    if nv_free is not None:
        pairs.append((Path(nv_free), sass_isa.get("freeform_git")))
    return all(_git_walk_agrees(path, git) for path, git in pairs)


def _dependency_capabilities_uncached() -> dict[str, object]:
    nv, nv_free, schema, cuda_edit = _locate_toolchain(require_arch=True)
    git: dict = {}
    report = {
        "sass_isa": {
            "roundtrip": str(nv), "roundtrip_git": _git_metadata(nv, git),
            "freeform": str(nv_free) if nv_free is not None else None,
            "freeform_git": _git_metadata(nv_free, git) if nv_free is not None else None,
            "schema": str(schema), "schema_sha256": _tools._sha256_bytes(schema.read_bytes()),
            "code_sha256": _solver_code_sha256(nv, nv_free),
        },
        "cuda_edit": {
            **_project._file_fingerprint(cuda_edit),
            "git": _git_metadata(cuda_edit, git),
        },
    }
    # the caller keeps it in the session with the stamp it read before these reads
    return report


def _ret_probe_key() -> str | None:
    """What the RET.REL/RET.ABS probe's answer depends on besides the code that ran it (the entry's
    own code identity), or None (not kept): the toolchain key at the ambient SM without the refs
    other checkouts move (HEAD and the branch still key it, as do the schema, solver sources, binaries
    and oracle environment)."""
    dep = dependency_capabilities_key(refs=False)
    if dep is None:
        return None
    # the assembler's and oracle's environment (SASS_SILICON_LEGALITY, ...) and the files it names;
    # a cache file by its path only, as the pool keys it (its bytes move with every write)
    from kerneltools import workflow_pool as _pool
    env = tuple(kv for kv in _pool._env_signature() if kv[0].startswith(("SASS_", "SYNTH_")))
    files = tuple(content_signature(Path(v)) for k, v in env
                  if k not in _pool._ENV_CACHE_NAMES and os.path.isfile(v))
    return _tools._sha256_bytes(repr(("ret-probe", dep, env, files)).encode())


def _ret_probe_read(key: str) -> tuple[bool, list[str]] | None:
    hit = _provenance_disk_read(_RET_PROBE, key)
    if hit is None or hit.get("ok") is not True or not isinstance(hit.get("lines"), list):
        return None
    return True, [str(line) for line in hit["lines"]]


_RET_PROBE_WAIT_S = 15.0  # well inside a client's 30 s wait for a spawning worker


def _ret_probe_lock(path: Path, key: str) -> Path:
    """The lock a probe of ``key`` holds: one of 256 files, by the first byte of the key's sha256,
    so the files stay bounded and two keys share one only by chance (1 in 256)."""
    stripe = hashlib.sha256(key.encode()).hexdigest()[:2]
    return path.with_name(path.name + ".locks") / f"{stripe}.lock"


def _ret_probe_releasing(schema: Path) -> tuple[bool, list[str]]:
    """``_asm._ret_rel_abs_probe(schema)``, then the assembler server the probe started is given
    back. The probe asks the root schema, which is rarely the arch this process edits, so its server
    (~0.7 GB) otherwise stays until the worker's idle park. A person's serve cannot reach the disk
    memo below, so each of its workers probes: on a 59 GiB box that was 0.7 GiB per person. A server
    that was already live is left alone, and one given back respawns on its next request."""
    import sys
    client = sys.modules.get("sass_client")
    before = {path for path, _pid in client.live_servers()} if client is not None else set()
    try:
        return _asm._ret_rel_abs_probe(schema)
    finally:
        try:                                    # memory only: never the probe's answer
            client = sys.modules.get("sass_client")
            # the probe's own schema only: a server another thread started meanwhile is that thread's
            mine = os.path.realpath(str(schema))
            for path, _pid in (client.live_servers() if client is not None else ()):
                if os.path.realpath(path) == mine and path not in before:
                    client.park_server(path)
        except Exception:                       # noqa: BLE001
            pass


def _ret_probe(schema: Path) -> tuple[bool, list[str]]:
    """``_asm._ret_rel_abs_probe(schema)``, kept on disk under ``_ret_probe_key`` for an hour. The
    probe starts an assembler server of its own for the root schema (~3 s, and ~0.7 GB until it is
    given back), so a fresh probe on every `locate` and `session-info` was slow. One process
    probes a key at a time; the others with that key wait (at most ``_RET_PROBE_WAIT_S``) and read
    its answer. A process with another key, another checkout's, does not wait: the lock is the key's
    stripe (_ret_probe_lock), not one for the machine, which lined 8 checkouts up for 14 s. A
    failed probe is never stored."""
    path = _provenance_file(_RET_PROBE)
    key = _ret_probe_key() if path is not None and _depcaps_ttl() > 0 else None
    if key is None:
        return _ret_probe_releasing(schema)
    hit = _ret_probe_read(key)
    if hit is not None:
        return hit
    with contextlib.ExitStack() as stack:
        # not taken in _RET_PROBE_WAIT_S: a wedged prober, so probe here
        _flock(stack, _ret_probe_lock(path, key), _RET_PROBE_WAIT_S)
        hit = _ret_probe_read(key)                  # probed while this one waited
        if hit is not None:
            return hit
        ok, lines = _ret_probe_releasing(schema)
        if ok and _ret_probe_key() == key:          # its inputs held across the probe
            _provenance_disk_write(_RET_PROBE, key, {"ok": True, "lines": list(lines)})
        return ok, lines


def _script_refs_stamp(script: Path) -> tuple | None:
    """The script checkout's refs its session report is reused under; None when git answers for a
    repository the walk-up cannot see."""
    return None if _git_env_overridden() else _git_signature(script)


def _workflow_script_report() -> dict[str, object]:
    s = _S()
    script = _common.WORKFLOW_SCRIPT
    # reused only while the script checkout's refs hold
    stamp = _script_refs_stamp(script)
    if (s.workflow_script_report is not None and stamp is not None
            and s.workflow_script_report_refs == stamp):
        return copy.deepcopy(s.workflow_script_report)
    # the report and its stamp change together, under the report lock
    with s.report_lock:
        stamp = _script_refs_stamp(script)  # the refs may have moved meanwhile
        if (s.workflow_script_report is not None and stamp is not None
                and s.workflow_script_report_refs == stamp):
            return copy.deepcopy(s.workflow_script_report)
        key = workflow_script_key()
        if key is not None:
            cached = _provenance_disk_read("workflow_script", key)
            if cached is not None:
                held = _refs_held(stamp, lambda: _script_refs_stamp(script))
                s.workflow_script_report = copy.deepcopy(cached)
                s.workflow_script_report_refs = stamp if held else None
                return cached
        report = {**_workflow_fingerprint(), "git": _git_metadata(script)}
        # stamped and stored only when the refs held across the key and the git reads
        held = _refs_held(stamp, lambda: _script_refs_stamp(script))
        if key is not None and held and _git_walk_agrees(script, report.get("git")):
            _provenance_disk_write("workflow_script", key, report)
        s.workflow_script_report = copy.deepcopy(report)
        s.workflow_script_report_refs = stamp if held else None
        return report


def _workflow_script_check_report() -> dict[str, object]:
    script = _common.WORKFLOW_SCRIPT
    return {**_workflow_fingerprint(), "git": _git_metadata(script)}


# The solver code whose decisions a dump or workspace stores (decoded rows, assembled words,
# dehumanize-text's SCHED marks) and the modifier-order seed: the import closure of _load_nv, lazy
# imports too, with tools/ and tools/stall as roots (sass_assemble loads sass_rw's operand roles from
# there). Their bytes and resolved locations are the session lock's content twin for the solver git
# heads; tests/sassedit/test_solver_code_surfaces.py holds the list to that closure. The scheduler
# (sass_sched) and tools/f2fp stay out: the scheduler's one stored output, a recipe's
# optimize_seam_waits words, is re-walked by apply's final gate (sched.shipped_hazards) with the
# current scheduler, and hashing it would fail open dumps' lock checks at each of its frequent
# commits. workflow_pool's key and the verdict identity cover both trees.
SOLVER_CODE_SURFACES = (
    "tools/sass_client.py", "tools/claim_walk.py", "tools/ctrl_fields.py",
    "tools/sass_engine_native.py",
    "tools/pinned_engine.py", "tools/engine_inputs.py", "tools/ruler.py", "tools/rust_tokens.py",
    "tools/ctrl_layout.py", "tools/float_codec.py",
    "tools/incr_audit.py", "tools/input_ledger.py", "tools/modcombo.py",
    "tools/oracle_variant_mint.py", "tools/probe_decompose.py", "tools/roundtrip.py",
    "tools/roundtrip_checks.py", "tools/roundtrip_cli.py", "tools/roundtrip_scale.py",
    "tools/roundtrip_text.py", "tools/rowcache_io.py", "tools/sass_assemble.py",
    "tools/sass_assemble_advice.py", "tools/sass_assemble_augment.py", "tools/sass_assemble_errors.py",
    "tools/sass_assemble_reserved.py", "tools/sass_assemble_sched.py",
    "tools/sass_assemble_text.py", "tools/sass_legality.py", "tools/schema_decode.py",
    "tools/stall/artifact_io.py", "tools/stall/bundle_pins.py", "tools/stall/floor_shards.py",
    "tools/stall/liferange.py", "tools/stall/native_lib.py", "tools/stall/sass_rw.py",
    "tools/stall/sass_rw_roles.py", "tools/stall/sass_rw_rules.py", "tools/stall/sassrw_native.py",
    "tools/stall/synth_rw.py",
    "tools/stall/synthelf.py", "tools/suggest.py", "tools/suggest_llm.py",
    "tools/synth_sidecache.py", "tools/synthlib.py", "tools/witness_contract.py",
    "tools/witness_search.py", "tools/variant_resolve.py", "tools/viewerstore.py",
    "tools/modifier_order.json",
)


def _solver_code_sha256(nv: Path, nv_free: Path | None) -> str:
    h = hashlib.sha256()
    roots = [nv] if nv_free is None or nv_free == nv else [nv, nv_free]
    for root in roots:
        for rel in SOLVER_CODE_SURFACES:
            path = root / rel
            h.update(str(path).encode())
            if path.exists():
                h.update(path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def _dependency_check_capabilities() -> dict[str, object]:
    nv, nv_free, schema, cuda_edit = _locate_toolchain()
    return {
        "sass_isa": {
            "roundtrip_git": _git_metadata(nv),
            "freeform_git": _git_metadata(nv_free) if nv_free is not None else None,
            "schema_sha256": _tools._sha256_bytes(schema.read_bytes()),
            "code_sha256": _solver_code_sha256(nv, nv_free),
        },
        "cuda_edit": {
            "sha256": _tools._sha256_file(cuda_edit),
            "git": _git_metadata(cuda_edit),
        },
    }


def _workflow_lock_check_current() -> dict[str, object]:
    s = _S()
    if s.lock_check_current is not None:
        return copy.deepcopy(s.lock_check_current)
    current = {
        "qrc_sass_workflow": _workflow_script_check_report(),
        "dependencies": _dependency_check_capabilities(),
    }
    s.lock_check_current = copy.deepcopy(current)
    return current


def _public_reports():
    """Bind the process's Session for the workflow lock's two reports inside a kernel-owned scope, where
    the op's Session ends with its batch (session.current). That includes a Session the caller bound
    there, as a check does with its batch's own (textedit._check_fill). Both reports describe only
    public tools, hold no user data and are reused only while their stamps hold, but on a fresh
    Session each SASS dump probed them again from cold memos: about 0.2 s of a 0.25 s dump on a
    shared serve (rearch UI review N12). The kernel's own reads stay on its batch Session."""
    return _session.bound(_session.DEFAULT if serve_mode.owned_memos() else None)


def _workflow_lock_payload(
    input_path: str, dump_dir: Path, *, recorded_dump_dir: Path | None = None,
) -> dict[str, object]:
    shown_dump_dir = recorded_dump_dir or dump_dir
    with _public_reports():
        script, dependencies = _workflow_script_report(), _dependency_capabilities()
    return {
        "format": "qrc-workflow-lock-v1",
        "created_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dump_dir": str(shown_dump_dir), "input": str(input_path),
        "qrc_sass_workflow": script, "dependencies": dependencies,
    }


def _write_workflow_lock(
    input_path: str, dump_dir: Path, *, recorded_dump_dir: Path | None = None,
) -> None:
    lock = _workflow_lock_payload(input_path, dump_dir, recorded_dump_dir=recorded_dump_dir)
    (dump_dir / _common.WORKFLOW_LOCK_NAME).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


def _load_workflow_lock(dump_dir: Path) -> dict[str, object]:
    path = dump_dir / _common.WORKFLOW_LOCK_NAME
    if not path.exists():
        raise ValueError(f"{dump_dir}: missing {_common.WORKFLOW_LOCK_NAME}; re-dump with current python -m kernelbox.sass_workflow")
    lock = json.loads(path.read_text())
    if not isinstance(lock, dict):
        raise ValueError(f"{path}: lock root must be an object")
    if lock.get("format") != "qrc-workflow-lock-v1":
        raise ValueError(f"{path}: unsupported workflow lock format {lock.get('format')!r}")
    return lock


# (field, path, content_twin): content hashes are authoritative, git heads advisory. In the monorepo
# every commit moves every head, so a head drift with matching content must not invalidate a
# session; a head check applies in full when the twin is missing on either side.
_WORKFLOW_LOCK_CHECKS: tuple[tuple[str, list[str], list[str] | None], ...] = (
    ("qrc_sass_workflow.sha256", ["qrc_sass_workflow", "sha256"], None),
    ("qrc_sass_workflow.git.head", ["qrc_sass_workflow", "git", "head"], ["qrc_sass_workflow", "sha256"]),
    (
        "sass_isa.roundtrip.git.head", ["dependencies", "sass_isa", "roundtrip_git", "head"],
        ["dependencies", "sass_isa", "code_sha256"],
    ),
    (
        "sass_isa.freeform.git.head", ["dependencies", "sass_isa", "freeform_git", "head"],
        ["dependencies", "sass_isa", "code_sha256"],
    ),
    ("sass_isa.schema_sha256", ["dependencies", "sass_isa", "schema_sha256"], None),
    ("sass_isa.code_sha256", ["dependencies", "sass_isa", "code_sha256"], None),
    ("cuda_edit.sha256", ["dependencies", "cuda_edit", "sha256"], None),
    ("cuda_edit.git.head", ["dependencies", "cuda_edit", "git", "head"], ["dependencies", "cuda_edit", "sha256"]),
)


def _lock_get_path(root: object, path: list[str]) -> object:
    cur = root
    for item in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(item)
    return cur


def _workflow_lock_mismatches(
    lock: dict[str, object],
    current: dict[str, object],
) -> list[dict[str, object]]:
    mismatches: list[dict[str, object]] = []
    for field, path, content_twin in _WORKFLOW_LOCK_CHECKS:
        recorded = _lock_get_path(lock, path)
        observed = _lock_get_path(current, path)
        if recorded == observed:
            continue
        if content_twin is not None:
            twin_recorded = _lock_get_path(lock, content_twin)
            if twin_recorded is not None and twin_recorded == _lock_get_path(current, content_twin):
                continue  # bytes identical: the head drift is an unrelated commit
        mismatches.append({"field": field, "recorded": recorded, "current": observed})
    return mismatches


def _compare_workflow_lock(
    lock: dict[str, object], *, full_current: bool = False,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    current = (
        {
            "qrc_sass_workflow": _workflow_script_report(),
            "dependencies": _dependency_capabilities(ret_probe=True),
        }
        if full_current
        else _workflow_lock_check_current()
    )
    return current, _workflow_lock_mismatches(lock, current)


def _print_git_text(prefix: str, git: dict[str, object] | None) -> None:
    if git is None:
        _session.emit(f"{prefix}.git_root=(not found)")
        return
    _session.emit(f"{prefix}.git_root={git['root']}")
    _session.emit(f"{prefix}.git_head={git['head'] or '(unknown)'}")
    _session.emit(f"{prefix}.git_branch={git['branch'] or '(detached)'}")
    _session.emit(f"{prefix}.git_upstream={git['upstream'] or '(none)'}")
    if git.get("upstream") is None:
        _session.emit(f"{prefix}.git_at_upstream=unknown")
    else:
        _session.emit(f"{prefix}.git_upstream_head={git['upstream_head'] or '(unknown)'}")
        _session.emit(f"{prefix}.git_at_upstream={'yes' if git['at_upstream'] else 'no'}")
        if git.get("upstream_ahead") is not None and git.get("upstream_behind") is not None:
            _session.emit(
                f"{prefix}.git_upstream_relation="
                f"ahead={git['upstream_ahead']} behind={git['upstream_behind']}"
            )
    _session.emit(f"{prefix}.git_origin_main={git['origin_main'] or '(none)'}")
    if git.get("origin_main") is None:
        _session.emit(f"{prefix}.git_at_origin_main=unknown")
    else:
        _session.emit(f"{prefix}.git_at_origin_main={'yes' if git['at_origin_main'] else 'no'}")
    if git.get("origin_main_ahead") is not None and git.get("origin_main_behind") is not None:
        _session.emit(
            f"{prefix}.git_origin_main_relation="
            f"ahead={git['origin_main_ahead']} behind={git['origin_main_behind']}"
        )
    _session.emit(f"{prefix}.git_dirty={'yes' if git['dirty'] else 'no'}")


def cmd_locate(args: argparse.Namespace) -> int:
    """Print (or emit JSON for) the resolved sass_isa / cuda-edit toolchain and fingerprints every
    command depends on."""
    info = {"qrc_sass_workflow": _workflow_script_report(), **_dependency_capabilities(ret_probe=True)}
    # the reports record each repository's root and HEAD; the rest of its state is read here
    states: dict = {}
    for entry, key in ((info["qrc_sass_workflow"], "git"), (info["sass_isa"], "roundtrip_git"),
                       (info["sass_isa"], "freeform_git"), (info["cuda_edit"], "git")):
        if entry.get(key) is not None:
            root = entry[key]["root"]
            if root not in states:
                states[root] = _git_root_metadata(Path(root))
            entry[key] = copy.deepcopy(states[root])
    if args.json:
        _common.emit_json(info, indent=2)
        return 0
    qrc_info = info["qrc_sass_workflow"]
    nv_info = info["sass_isa"]
    cuda_info = info["cuda_edit"]
    assert isinstance(qrc_info, dict)
    assert isinstance(nv_info, dict)
    assert isinstance(cuda_info, dict)
    _session.emit(f"qrc_sass_workflow={qrc_info['path']}")
    _session.emit(f"qrc_sass_workflow.size={qrc_info['size']}")
    _session.emit(f"qrc_sass_workflow.sha256={qrc_info['sha256']}")
    _print_git_text("qrc_sass_workflow", qrc_info.get("git"))
    _session.emit(f"sass_isa.roundtrip={nv_info['roundtrip']}")
    _print_git_text("sass_isa.roundtrip", nv_info.get("roundtrip_git"))
    _session.emit(f"sass_isa.freeform={nv_info['freeform'] or '(not found)'}")
    _print_git_text("sass_isa.freeform", nv_info.get("freeform_git"))
    _session.emit(f"sass_isa.schema={nv_info['schema']}")
    _session.emit(f"sass_isa.schema_sha256={nv_info['schema_sha256']}")
    _session.emit(f"sass_isa.ret_rel_abs_selector={nv_info['ret_rel_abs_selector']}")
    if nv_info.get("ret_rel_abs_reason"):
        _session.emit(f"sass_isa.ret_rel_abs_reason={nv_info['ret_rel_abs_reason']}")
    _session.emit(f"cuda_edit={cuda_info['path']}")
    _session.emit(f"cuda_edit.size={cuda_info['size']}")
    _session.emit(f"cuda_edit.sha256={cuda_info['sha256']}")
    _print_git_text("cuda_edit", cuda_info.get("git"))
    return 0


# imported last: import cycles are harmless
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
