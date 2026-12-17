"""cudaexplorer scrub: the current release read back against its bundle, once a night, and a flipped file repaired.

A server's memory has been caught flipping bits, after one bit of a 36 MB corpus file had flipped on its way to the
disk in two installs. An install reads every file it writes back against the bundle before it switches
(installer.verify_layer), but a file can still change after that. So once a night the supervisor starts `cudaexplorer
scrub --repair` (Supervisor.nightly_scrub, due()), and the owner can run `cudaexplorer scrub`, with or without --repair.

What a scrub does, at nice 19 and the idle IO class (lower_priority), one at a time (LOCK):

- It reads the layers the release was built from, as the install recorded them (installer.record_bundle's "layers",
  which a hot release carries over from its base), from the bundle cache, KG_HOME/cache/blobs, each proven against
  its digest and size and again by the pass that reads it (installer.each_member). It downloads nothing, so a layer
  whose blob is gone or damaged there is reported as not checked. A release installed before the record named its
  layers, or patched by hand (installer.HAND_MARK), is not scrubbed.
- It looks each file of a layer up in the release one plain folder at a time from the release's own folder, never
  through a link (walk_to, look), so it reads and writes nothing a link in the release points at, and reads each
  file from the disk: its cached pages are dropped first, except those a running program maps (the corpus, loaded
  libraries), which the kernel keeps and the read then sees.
- It judges only a file that may have changed by itself: a regular file it could read, last written before the
  layers were laid down ("layers_at"; a flip leaves the mtime alone, and hotupdate.py tells a hand edit by the same
  rule, WRITE_SLACK_S), and not one a hot update wrote. Anything else that differs differs on purpose (a hot update's
  change or deletion, a link, an edit, a file it may not read), so it is named under left_alone and left alone.
- With --repair, each judged file is written again from the layer into the scrub's own folder, KG_HOME/tmp/scrub
  (STAGING), and renamed over the file only when it reads back from the disk as the first pass's sha256 of the
  layer's file, not the bytes this pass unpacked, up to installer.REWRITE_TRIES writes (publish, repair). Only the
  renames take the update lock (an install or an update refuses while it is held), once the release is proven still
  the current one and not patched by hand, and each file still holds the bytes the first pass read and is still the
  very inode with the ctime it had just before the lock, so an edit made since is kept. A file renamed over is read
  back once and not written again in that run. A repaired Python source gets an mtime one second past the layer's
  and the one it had, so bytecode compiled from the bytes it replaced no longer matches it, and the folder's mtime is
  set back after the rename, since the scheduler bundle's stamp binds the mtime of its slim/ folder
  (bundle_pins.bundle_state).
- What the scrub cannot tell from a flip: a file the owner replaced with a copy that keeps an mtime from before the
  install (cp -p, rsync -a) and with nothing of HAND_MARK beside .complete. Such a release must carry HAND_MARK. Nor
  can a rename check a file in the same instant it replaces it: an edit saved in the microseconds between the last
  comparison of its inode and ctime and the rename is replaced too, since no lock orders a plain edit.
- A running program keeps what it read or loaded before the repair (an imported module, a mapped corpus, a loaded
  library) until its next start, so a report with repaired files says that a restart is wanted.
- It writes the report of a --repair run to KG_HOME/run/scrub.json (release-relative paths and counts), which
  `cudaexplorer status` prints (status_line), and that of a check without --repair to run/scrub-check.json.

It reads only the release folder, the bundle cache and its own reports, and writes only the release's judged files,
its STAGING folder, its reports and its lock, so nothing of people (data/, door/, the people's folders) is read or
written.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import tarfile
import time
from pathlib import Path

import installer
from hotupdate import WRITE_SLACK_S

REPORT = "run/scrub.json"             # the last --repair run's (the night's): status prints it, due() reads it
CHECK_REPORT = "run/scrub-check.json"  # the last run without --repair (an owner's check)
LOCK = "run/scrub.lock"               # one scrub at a time, also across a restart of the supervisor that started it
STAGING = "tmp/scrub"                 # the scrub's own folder, where a repair writes each file before it renames it in
#: the UTC hours in which the supervisor starts the night's scrub, once a UTC day
SCRUB_HOUR_UTC, SCRUB_HOURS = 3, 6
#: install.json's switch: false keeps the supervisor from starting the nightly scrub
SETTING = "nightly_scrub"
#: the most paths of one kind `cudaexplorer status` and the command print (the report keeps them all)
STATUS_PATHS = 20


class _Stop(Exception):
    """The repair must stop and the scrub try again later: an update holds the lock, or switched the release."""


LOCK_HELD = "an install, an update or a prune held the update lock, so it was not repaired yet"
SWITCHED = "the current release changed before the repair"


def lower_priority() -> str:
    """This process at nice 19 and in the idle IO class (ioprio_set: IOPRIO_WHO_PROCESS, this process, class 3),
    whose system call number is known here for Linux on x86_64 and aarch64. -> what was set, in words (an IO
    scheduler without classes takes the call and ignores the class)."""
    said = []
    try:
        os.nice(19)
        said.append("nice 19")
    except OSError:
        said.append("nice unchanged (refused)")
    number = {"x86_64": 251, "aarch64": 30}.get(platform.machine())
    idle = False
    if number is not None and sys.platform.startswith("linux"):
        try:
            import ctypes
            idle = ctypes.CDLL(None, use_errno=True).syscall(number, 1, 0, 3 << 13) == 0
        except (OSError, AttributeError):
            idle = False
    said.append("the idle IO class" if idle else "the IO class unchanged (refused or unknown here)")
    return " and ".join(said)


def read_json(path, limit: int = 4 << 20, dir_fd: "int | None" = None) -> "dict | None":
    """A small JSON object from a regular file reached through no link at its last part, or None, never waiting on
    a FIFO in its place."""
    try:
        with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd), "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
                return None
            got = json.loads(f.read(limit + 1))
        return got if isinstance(got, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


def cached_blob(home: Path, digest, size) -> "Path | None":
    """The layer's blob in the bundle cache, proven against its digest and size, or None when it is not there whole."""
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return None
    blob = home / "cache/blobs" / digest[7:]
    try:
        if blob.is_symlink() or not blob.is_file() or (isinstance(size, int) and blob.stat().st_size != size):
            return None
        return blob if installer.sha256_file(blob) == digest[7:] else None
    except OSError:
        return None


def current_release(home: Path) -> "Path | None":
    """The release KG_HOME/current names, fully resolved, when it is a complete one under KG_HOME/releases."""
    cur = home / "current"
    rel = Path(os.path.realpath(cur)) if cur.is_symlink() else None
    if rel is None or rel.parent != Path(os.path.realpath(home / "releases")) or not (rel / ".complete").is_file():
        return None
    return rel


def still_current(home: Path, rel: Path, rel_fd: int) -> bool:
    """Whether KG_HOME/current still names the very folder the scrub read (by its inode, so a release removed and
    built again at the same path is another one)."""
    try:
        now, read = os.stat(rel), os.fstat(rel_fd)
    except OSError:
        return False
    return current_release(home) == rel and (now.st_dev, now.st_ino) == (read.st_dev, read.st_ino)


def walk_to(rel_fd: int, path: str) -> "tuple[int, str]":
    """(a descriptor of the folder that holds ``path`` in the release, its last part), reached from the release's
    folder one plain folder at a time, never through a link (O_NOFOLLOW), else OSError. The caller closes it."""
    parts = path.lstrip("/").split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise OSError(errno.EINVAL, "not a plain path in the release")
    fd = os.dup(rel_fd)
    try:
        for part in parts[:-1]:
            inner = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = inner
    except BaseException:
        os.close(fd)
        raise
    return fd, parts[-1]


def disk_sha256(f) -> str:
    """An open file's sha256 as the disk holds it: its cached pages are dropped first (installer.disk_sha256)."""
    with contextlib.suppress(AttributeError, OSError):
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    h = hashlib.sha256()
    while chunk := f.read(1 << 20):
        h.update(chunk)
    return h.hexdigest()


def look(rel_fd: int, path: str) -> "tuple[os.stat_result, str] | None":
    """(the file's stat, its sha256 as the disk holds it) for a regular file of the release reached through plain
    folders, or None for anything else: gone, a link, reached through a link, of another kind, or not readable."""
    try:
        parent, name = walk_to(rel_fd, path)
    except OSError:
        return None
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
    except OSError:
        return None
    finally:
        os.close(parent)
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode):
            with open(fd, "rb", closefd=False) as f:
                return st, disk_sha256(f)
    except OSError:
        pass
    finally:
        os.close(fd)
    return None


def read_back(home: Path, layer: dict, rel_fd: int) -> "dict | None":
    """One pass over the layer's cached blob, proven against its digest (installer.each_member), with each of its
    files looked up in the release. -> {"flips": {path: (the layer's sha256, the file's sha256, its stat)} for each
    regular file whose bytes differ, "other": [what differs in kind: a file gone, unreadable or reached through a link, or a link
    whose target differs], "bytes": the layer's file bytes read}. Made again once when the pass read other bytes than
    the digest's; None when the blob is not in the cache whole or both passes read wrong."""
    for _ in range(2):
        blob = cached_blob(home, layer.get("digest"), layer.get("size"))
        if blob is None:
            return None
        found = {"flips": {}, "other": [], "bytes": 0}

        def visit(m, src):
            if m.isreg():
                want = hashlib.sha256()
                while chunk := src.read(1 << 20):
                    want.update(chunk)
                found["bytes"] += m.size
                got = look(rel_fd, m.name)
                if got is None:
                    found["other"].append(m.name)
                elif got[1] != want.hexdigest():
                    found["flips"][m.name] = (want.hexdigest(), got[1], got[0])
            elif m.issym():
                try:
                    parent, name = walk_to(rel_fd, m.name)
                    try:
                        same = os.readlink(name, dir_fd=parent) == m.linkname
                    finally:
                        os.close(parent)
                except OSError:
                    same = False
                if not same:
                    found["other"].append(m.name)
        try:
            installer.each_member(blob, layer["digest"], visit)
            return found
        except installer.LayerReadWrong:
            continue
        except OSError:                           # the blob went from the cache under it
            return None
    return None


def open_dir(path, dir_fd=None) -> int:
    """A descriptor of a plain folder, never through a link at its last part (O_NOFOLLOW), else OSError."""
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)


def stage(blob: Path, rel: Path, want: dict, digest: str, staging_fd: int) -> "list[tuple[str, str]]":
    """Each file of ``want`` ({path: (sha256s, its stat)}) written afresh from the layer into the STAGING folder with
    the mode tar's extraction gives it and the layer's mtime. A Python source gets one second past both the layer's
    mtime and the one it had (a repair before may have set it), so bytecode compiled from the bytes it replaces (whose
    header records the source's mtime and size) no longer matches it and Python compiles the repaired source again.
    One pass, which proves the bundle's blob (installer.each_member raises LayerReadWrong when it was not).
    -> [(the staged file's name in STAGING, its path in the layer)]."""
    staged = []

    def visit(m, src):
        if m.name not in want or not m.isreg():
            return
        tmp = str(len(staged))
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                     dir_fd=staging_fd)
        with open(fd, "wb") as f:
            shutil.copyfileobj(src, f, 1 << 20)
            f.flush()
            os.fsync(f.fileno())
            os.chmod(f.fileno(), stat.S_IMODE(tarfile.data_filter(m, str(rel)).mode))
            mtime = max(m.mtime, want[m.name][2].st_mtime) + 1 if m.name.endswith(".py") else m.mtime
            os.utime(f.fileno(), (m.mtime, mtime))
        staged.append((tmp, m.name))
    installer.each_member(blob, digest, visit)
    return staged


def take_update_lock(run_fd: int) -> "int | None":
    """installer.take_update_lock's lock, KG_HOME/run/update.lock, opened through run/'s descriptor and never through
    a link, taken without waiting: an fd its caller closes, or None while an install, an update or a prune holds it."""
    fd = os.open("update.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=run_fd)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, BlockingIOError):
            return None
        raise
    return fd


def same_folder(path: Path, fd: int) -> bool:
    """Whether ``path``, not followed if it is a link, is still the very folder ``fd`` holds."""
    try:
        now, held = os.stat(path, follow_symlinks=False), os.fstat(fd)
    except OSError:
        return False
    return stat.S_ISDIR(now.st_mode) and (now.st_dev, now.st_ino) == (held.st_dev, held.st_ino)


def publish(home: Path, rel: Path, rel_fd: int, run_fd: int, staging_fd: int, staged: list,
            judged: dict) -> "tuple[list, list]":
    """Rename staged copies over their files, under the update lock, held only for the renames. A copy goes in when
    it reads back from the disk as the first pass's sha256 of the layer's file (so a flip in this pass's memory is
    never put in place), its file still holds the bytes and mtime the first pass read (looked at again just before
    the lock, so a link or a chmod, which move only the ctime, is no edit), the file is still that very inode with
    that ctime under the lock, and the release is still the current one and not patched by hand. The folder's mtime is
    set back after each rename (see the module's docstring). -> (the paths renamed over, those changed since the
    first pass, which are left alone); a copy that read back wrong, or a file that moved in the last moment, is
    neither, and is written again by the next try."""
    ready, moved = [], []
    for tmp, name in staged:
        want, seen, st = judged[name]
        with open(os.open(tmp, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=staging_fd), "rb") as f:
            if disk_sha256(f) != want:
                continue
        now = look(rel_fd, name)
        if now is None or now[1] != seen or now[0].st_mtime_ns != st.st_mtime_ns:
            moved.append(name)
        else:
            ready.append((tmp, name, now[0]))
    lock = take_update_lock(run_fd)
    if lock is None:
        raise _Stop(LOCK_HELD)
    renamed = []
    try:
        if not same_folder(home / "run", run_fd):  # else an install would lock another KG_HOME/run/update.lock
            raise _Stop(LOCK_HELD)
        if not still_current(home, rel, rel_fd) or (rel / installer.HAND_MARK).exists():
            raise _Stop(SWITCHED)
        for tmp, name, was in ready:
            try:
                parent, leaf = walk_to(rel_fd, name)
            except OSError:
                continue
            try:
                st = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
                if (st.st_ino, st.st_ctime_ns) != (was.st_ino, was.st_ctime_ns):
                    continue
                folder = os.fstat(parent)
                os.replace(tmp, leaf, src_dir_fd=staging_fd, dst_dir_fd=parent)
                renamed.append(name)
                with contextlib.suppress(OSError):
                    os.utime(parent, ns=(folder.st_atime_ns, folder.st_mtime_ns))
            except OSError:
                continue
            finally:
                os.close(parent)
    finally:
        os.close(lock)
    return renamed, moved


def repair(home: Path, layer: dict, rel: Path, rel_fd: int, tmp_fd: int, run_fd: int, judged: dict) -> dict:
    """Write the files of ``judged`` ({path: (the layer's sha256, the first pass's sha256 of the file, its stat)})
    again from the layer, staged in KG_HOME/tmp/scrub (reached through ``tmp_fd``) and published, up to
    installer.REWRITE_TRIES writes. A file renamed over is read back once: the layer's bytes are repaired, other bytes
    were written by someone since, and a file that cannot be read back is not proven, so it failed. -> {"repaired",
    "failed", "left_alone", "renamed": whether any file was renamed over, and "stop": why an update stopped it}."""
    left, out = dict(judged), {"repaired": [], "failed": [], "left_alone": [], "renamed": False}
    name_ = STAGING.rsplit("/", 1)[-1]
    for _ in range(installer.REWRITE_TRIES):
        blob = cached_blob(home, layer.get("digest"), layer.get("size"))
        if blob is None:
            break
        with contextlib.suppress(OSError):
            shutil.rmtree(name_, dir_fd=tmp_fd)                 # the scrub's own folder, as a stopped one left it
        try:
            os.mkdir(name_, 0o700, dir_fd=tmp_fd)
            staging_fd = open_dir(name_, tmp_fd)
        except OSError:
            break
        try:
            renamed, moved = publish(home, rel, rel_fd, run_fd, staging_fd,
                                     stage(blob, rel, left, layer["digest"], staging_fd), left)
        except installer.LayerReadWrong:
            continue                                            # nothing was renamed: again from a proven blob
        except OSError:
            break                                               # the report names what is left
        except _Stop as why:                                    # what earlier tries renamed stays in the report
            out["stop"] = str(why)
            break
        finally:
            os.close(staging_fd)
            with contextlib.suppress(OSError):
                shutil.rmtree(name_, dir_fd=tmp_fd)
        out["renamed"] |= bool(renamed)
        for name in moved:
            out["left_alone"].append(name)
            del left[name]
        for name in renamed:
            got = look(rel_fd, name)
            out["failed" if got is None else "repaired" if got[1] == left[name][0] else "left_alone"].append(name)
            del left[name]
        if not left:
            break
    out["failed"] += [] if "stop" in out else sorted(left)
    return out


def new_report(fix: bool) -> dict:
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repair": fix, "release": None,
            "layers_checked": 0, "bytes_read": 0, "differ": [], "repaired": [], "failed": [], "not_checked": [],
            "left_alone": [], "restart_wanted": False, "note": "", "retry": False}


def scrub(home: Path, fix: bool) -> dict:
    """One scrub of the current release (see the module's docstring). -> the report, also written (_written) once
    KG_HOME/run is open. KG_HOME/run, where its lock and reports live, the release and, for a repair, KG_HOME/tmp,
    where it stages, are each opened once as a plain folder, never through a link, and used through those
    descriptors."""
    t0 = time.monotonic()
    report = new_report(fix)
    rel = current_release(home)
    if rel is None or installer.read_marker(home) is None:
        report["note"] = "there is no complete current release"
        return report
    report["release"] = rel.name
    fds = []
    try:
        try:
            fds.append(open_dir(installer.private_dir(home / "run")))
        except OSError as exc:
            report["note"] = f"KG_HOME/run is not a plain folder ({type(exc).__name__})"
            return report
        run_fd = fds[0]
        try:
            fds.append(os.open(LOCK.rsplit("/", 1)[-1], os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                               dir_fd=run_fd))
            fcntl.flock(fds[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report["note"] = "another scrub runs"
            return report
        except OSError as exc:
            return _written(home, run_fd, report, t0, f"its lock (KG_HOME/{LOCK}) cannot be taken "
                                                      f"({type(exc).__name__})")
        try:
            rel_fd, tmp_fd = open_dir(rel), -1
            fds.append(rel_fd)
            if fix:
                tmp_fd = open_dir(installer.private_dir(home / "tmp"))
                fds.append(tmp_fd)
        except OSError as exc:
            return _written(home, run_fd, report, t0, f"the release or KG_HOME/tmp is not a plain folder "
                                                      f"({type(exc).__name__})")
        return _scrub(home, fix, report, t0, rel, rel_fd, tmp_fd, run_fd)
    finally:
        for fd in fds:
            os.close(fd)


def _scrub(home: Path, fix: bool, report: dict, t0: float, rel: Path, rel_fd: int, tmp_fd: int, run_fd: int) -> dict:
    """The scrub with its folders open (scrub); ``tmp_fd`` is -1 for a check without --repair."""
    def written(note: str) -> dict:
        return _written(home, run_fd, report, t0, note)

    def again(why: str, dropped: bool = False) -> dict:
        """The report of a scrub cut short by an update, which the supervisor makes again at its next look (due)."""
        if dropped:
            report.update(differ=[], left_alone=[])
            why += ", so what it found was dropped"
        report["retry"] = True
        return written(why + "; the next scrub tries again")
    record = read_json(rel / ".complete")
    if record is None:
        return written("its record (.complete) cannot be read")
    if (rel / installer.HAND_MARK).exists():
        return written(f"it was patched by hand ({installer.HAND_MARK}), so it is not scrubbed")
    layers, laid_at = record.get("layers"), record.get("layers_at")
    if not isinstance(layers, dict) or not layers or not isinstance(laid_at, (int, float)):
        return written("its record names no bundle layers (it was installed before the installer recorded them), so "
                       "it was not scrubbed; the next install records them")
    hot = record.get("hot") if isinstance(record.get("hot"), dict) else {}
    patched = {f"repo/{p}" for p in (hot.get("files") or {}) if isinstance(p, str)}   # hotupdate writes repo / p
    to_repair = {}                                    # {layer name: (its record, {path: (sha256s, stat)})}
    for name, layer in sorted(layers.items()):
        got = read_back(home, layer, rel_fd) if isinstance(layer, dict) else None
        if got is None:
            report["not_checked"].append(f"{name}: its blob is not whole in the bundle cache")
            continue
        report["layers_checked"] += 1
        report["bytes_read"] += got["bytes"]
        judged = {p: seen for p, seen in got["flips"].items()
                  if p not in patched and seen[2].st_mtime <= laid_at - WRITE_SLACK_S}
        report["left_alone"] += sorted(set(got["flips"]) - set(judged) | set(got["other"]))
        report["differ"] += sorted(judged)
        if judged:
            to_repair[name] = (layer, judged)
    if not still_current(home, rel, rel_fd):
        return again("the current release changed while it was read (an update)", dropped=True)
    if to_repair and fix and os.fstat(tmp_fd).st_dev != os.fstat(rel_fd).st_dev:
        report["failed"] = list(report["differ"])
        return written("KG_HOME/tmp is on another filesystem than the release, so no file could be renamed in")
    for name, (layer, judged) in sorted(to_repair.items()) if fix else ():
        done = repair(home, layer, rel, rel_fd, tmp_fd, run_fd, judged)
        report["repaired"] += done["repaired"]
        report["failed"] += done["failed"]
        report["left_alone"] += done["left_alone"]
        report["differ"] = [p for p in report["differ"] if p not in done["left_alone"]]
        report["restart_wanted"] |= done["renamed"]
        if "stop" in done:                        # what was found is dropped only when nothing was renamed over
            return again(done["stop"], dropped=done["stop"] == SWITCHED and not report["restart_wanted"])
    if not still_current(home, rel, rel_fd):      # a rollback takes no update lock: tonight's scrub reads the other
        return again("the current release changed during the scrub (an update or a rollback)")
    return written("")


def _written(home: Path, run_fd: int, report: dict, t0: float, note: str) -> dict:
    """The report, written through KG_HOME/run's descriptor to REPORT (a --repair run) or CHECK_REPORT, unless KG_HOME
    no longer holds an install. A --repair run after one an update cut short on the same release keeps its call for
    a restart, since files that run renamed in are read only from the next start."""
    report["note"] = note
    report["seconds"] = round(time.monotonic() - t0, 1)
    if not report["repair"]:
        name = CHECK_REPORT
    else:
        name, last = REPORT, read_json(REPORT.rsplit("/", 1)[-1], dir_fd=run_fd) or {}
        if last.get("retry") is True and last.get("release") == report["release"] and last.get("restart_wanted"):
            report["restart_wanted"] = True
    if installer.read_marker(home) is None or not (home / "current").is_symlink():
        return report
    name, tmp = name.rsplit("/", 1)[-1], f".{name.rsplit('/', 1)[-1]}.{os.getpid()}"
    try:                                          # a KG_HOME/run it may not write keeps the old report
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=run_fd)
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                          dir_fd=run_fd), "w") as f:
            f.write(json.dumps(report, indent=1) + "\n")
        os.replace(tmp, name, src_dir_fd=run_fd, dst_dir_fd=run_fd)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp, dir_fd=run_fd)
    return report


def exit_code(report: dict) -> int:
    """3 when a file still differs from the bundle (left as it is, or not repaired), 4 when a part was not checked,
    0 otherwise."""
    if report["failed"] or set(report["differ"]) - set(report["repaired"]):
        return 3
    return 4 if report["not_checked"] or report["note"] else 0


def result(report: dict) -> str:
    unrepaired = set(report["differ"]) - set(report["repaired"]) - set(report["failed"])
    tail = (f"; {len(report['left_alone'])} differ on purpose and were left alone" if report["left_alone"] else "") \
        + ("; some layers were not checked" if report["not_checked"] else "")
    if report["failed"]:
        return f"{len(report['failed'])} file(s) still differ from the bundle{tail}"
    if unrepaired and report["repair"]:
        return (f"{len(unrepaired)} file(s) differ from the bundle (an update cut the repair short: the next scrub "
                f"tries){tail}")
    if unrepaired:
        return f"{len(unrepaired)} file(s) differ from the bundle (not repaired: run cudaexplorer scrub --repair){tail}"
    if report["note"] and not report["layers_checked"]:
        return "not scrubbed"
    if report["repaired"]:
        return f"{len(report['repaired'])} file(s) repaired{tail}"
    return f"every file it judged matches the bundle{tail}"


def status_line(home: Path) -> "dict | None":
    """The last --repair scrub's report as `cudaexplorer status` prints it, or None before the first one."""
    report = read_json(home / REPORT)
    if report is None:
        return None
    try:
        line = {"result": result({**new_report(True), **report})}
        for k in ("at", "release", "differ", "repaired", "failed", "not_checked", "left_alone", "restart_wanted",
                  "note"):
            v = report.get(k)
            if isinstance(v, list) and len(v) > STATUS_PATHS:
                v = v[:STATUS_PATHS] + [f"... and {len(v) - STATUS_PATHS} more (KG_HOME/{REPORT})"]
            if v:
                line[k] = v
        return line
    except (TypeError, KeyError, AttributeError, ValueError):
        return {"result": f"its report (KG_HOME/{REPORT}) cannot be read"}


def due(home: Path, cfg: dict, now: float) -> bool:
    """Whether the supervisor starts tonight's scrub: in the SCRUB_HOURS hours from SCRUB_HOUR_UTC (a box that is down
    then skips a night rather than read everything at a busy hour), unless install.json's nightly_scrub is false,
    until a --repair run of that UTC day ended without being cut short by an update (``retry``)."""
    if cfg.get(SETTING) is False or not SCRUB_HOUR_UTC <= time.gmtime(now).tm_hour < SCRUB_HOUR_UTC + SCRUB_HOURS:
        return False
    last = read_json(home / REPORT) or {}
    today = str(last.get("at", "")).startswith(time.strftime("%Y-%m-%d", time.gmtime(now)))
    return not (today and last.get("repair") is True and last.get("retry") is False)


def run(home: Path, fix: bool, as_json: bool) -> int:
    """`cudaexplorer scrub [--repair] [--json]`."""
    said = lower_priority()
    report = scrub(home, fix)
    if as_json:
        print(json.dumps(report, indent=1))
        return exit_code(report)
    print(f"cudaexplorer scrub: at {said}; release {report['release'] or 'none'}: {result(report)}")
    unrepaired = sorted(set(report["differ"]) - set(report["repaired"]) - set(report["failed"]))
    for paths, words in ((report["repaired"], "repaired"), (report["failed"], "still differs"),
                         (unrepaired, "differs"), (report["not_checked"], "not checked"),
                         (report["left_alone"], "differs on purpose (a hot update's, written since, a link or "
                                                "gone), left alone")):
        for p in paths[:STATUS_PATHS]:
            print(f"  {words}: {p}")
        if len(paths) > STATUS_PATHS:
            print(f"  ... and {len(paths) - STATUS_PATHS} more (the report in KG_HOME/run)")
    if report["restart_wanted"]:
        print("  running programs read the repaired files from their next start (cudaexplorer stop, then start)")
    if report["note"]:
        print(f"  {report['note']}")
    return exit_code(report)
