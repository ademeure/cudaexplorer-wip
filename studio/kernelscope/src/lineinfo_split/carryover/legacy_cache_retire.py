"""The cut-over bridge's one-time, stopped-writer retirement of pre-cutover unowned source caches.

Planning resolves the producers' ordinary CLI roots without creating them. Applying a reviewed
plan is deliberately offline: the owner establishes a quiet window, stops the old managed
services and cache users, and this module refuses any remaining descriptor or mapping holder.
Future CLI producers retain their ordinary cache behavior after the quiet window ends.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import sys

from .links import _inside

SCHEMA = "kscope-legacy-cache-retirement@1"


class Refused(RuntimeError):
    pass


def _candidates(work_roots):
    # These are the producers' actual root resolvers, not cache identity dependencies.
    from rsi_core import identity, nvdisasm, serve_mode
    from kerneltools.workflow_pool import pool_dir
    from kerneltools.sassedit import verdict_root, legacy_dump_replay_roots
    from .. import clang_setup, ktime_db, pipeline, toolbox
    from ..inline_sass import patch, srcdir
    from ..ktime import pristine_cache
    if serve_mode.owned_memos() or serve_mode.keep_nothing():
        raise Refused("legacy_cache_scope: planning requires an ordinary operator process")
    database = nvdisasm.db_path()
    for suffix in ("", "-wal", "-shm", "-journal"):
        yield "nvdisasm" + suffix, database + suffix
    yield "clang-pch", clang_setup._pch_dir(create=False)
    yield "missing-headers", clang_setup._missing_headers_dir(create=False)
    yield "ktime-pristine", pristine_cache.cache_dir()
    yield "capture-databases", ktime_db.cache_directory()
    yield "inline-source", srcdir.src_root()
    yield "inline-bundles", patch.bundle_parent(create=False)[0]
    yield "pipeline-products", pipeline._PRODUCT_DIR
    yield "workflow-pool", pool_dir(create=False)
    yield "verdicts", verdict_root()
    yield "identity-metadata", identity.cache_root()
    for root in legacy_dump_replay_roots():
        yield "dump-replay", root
    for work in work_roots:
        scratch = toolbox.workspace_tmp_path(work, create=False)
        yield "tool-scratch", scratch
        yield "tool-scratch-locks", scratch + ".locks"


def _safe(path, work_roots):
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    protected = [os.path.expanduser("~"), os.getcwd(), os.environ.get("XDG_CACHE_HOME") or
                 os.path.expanduser("~/.cache"), *work_roots]
    if path == os.path.abspath(os.sep) or any(
            os.path.commonpath((path, os.path.abspath(p))) == path for p in protected):
        raise Refused(f"legacy_cache_root: a producer resolved a broad or protected root: {path}")
    if path != os.path.realpath(path):
        raise Refused(f"legacy_cache_symlink: a producer resolved a symbolic link: {path}")
    return path


def _stamp(path):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if st.st_uid != os.getuid() or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        raise Refused(f"legacy_cache_owner: expected this user's regular file or directory: {path}")
    return [st.st_dev, st.st_ino, stat.S_IFMT(st.st_mode), st.st_uid]


def plan(work_roots=()):
    """A read-only receipt, made using the old services' environment and original work roots."""
    work_roots = sorted({os.path.abspath(p) for p in work_roots})
    roots = {}
    for producer, path in _candidates(work_roots):
        if path is None:
            continue
        path = _safe(path, work_roots)
        roots.setdefault(path, []).append(producer)
    # If two configured producers share a tree, erase it once.
    paths = sorted(roots, key=lambda p: (len(Path(p).parts), p))
    selected = []
    for path in paths:
        if any(path.startswith(parent + os.sep) for parent in selected):
            continue
        selected.append(path)
    return {"schema": SCHEMA, "uid": os.getuid(), "work_roots": work_roots,
            "roots": [{"path": path, "producers": roots[path], "identity": _stamp(path)}
                      for path in selected]}


def holders(roots):
    """Actual open files and mappings in these trees; unrelated same-UID processes are allowed."""
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            for fd in (proc / "fd").iterdir():
                try:
                    target = os.readlink(fd).removesuffix(" (deleted)")
                except FileNotFoundError:
                    continue
                if target.startswith("/") and _inside(os.path.normpath(target), roots):
                    found.append({"pid": int(proc.name), "via": "fd", "path": target})
            for line in (proc / "maps").read_text().splitlines():
                fields = line.split(None, 5)
                if len(fields) == 6:
                    target = fields[5].removesuffix(" (deleted)")
                    if target.startswith("/") and _inside(os.path.normpath(target), roots):
                        found.append({"pid": int(proc.name), "via": "mapping", "path": target})
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as exc:
            raise Refused(f"legacy_cache_holder_unknown: cannot inspect process {proc.name}") from exc
    return found


def retire(receipt, *, quiet_window=False):
    """Erase a reviewed plan only after its owner established that no cache user can restart."""
    if not quiet_window:
        raise Refused("legacy_cache_quiet_window: stop managed services and cache users before retirement")
    if receipt.get("schema") != SCHEMA or receipt.get("uid") != os.getuid():
        raise Refused("legacy_cache_manifest: the receipt is not this user's retirement plan")
    if receipt != plan(receipt["work_roots"]):
        raise Refused("legacy_cache_changed: roots or identities changed; review a fresh plan")
    roots = [row["path"] for row in receipt["roots"]]
    busy = holders(roots)
    if busy:
        raise Refused("legacy_cache_busy: " + json.dumps(busy, sort_keys=True))
    files, directories = [], []
    for root in roots:
        pending = [Path(root)]
        while pending:
            path = pending.pop()
            try:
                st = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid():
                raise Refused(f"legacy_cache_owner: unexpected owner or symlink: {path}")
            if stat.S_ISDIR(st.st_mode):
                directories.append(path)
                pending.extend(path.iterdir())
            elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                files.append((path, st.st_dev, st.st_ino))
            elif not stat.S_ISSOCK(st.st_mode):
                raise Refused(f"legacy_cache_inode: unexpected linked or special file: {path}")
            else:
                files.append((path, None, None))       # an inactive workflow socket
    # Every ownership/holder check above precedes the first mutation.
    for path, dev, ino in files:
        if dev is not None:
            fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                st = os.fstat(fd)
                if (st.st_dev, st.st_ino, st.st_nlink) != (dev, ino, 1):
                    raise Refused(f"legacy_cache_changed: file changed during retirement: {path}")
                os.ftruncate(fd, 0)
                os.fsync(fd)
            finally:
                os.close(fd)
        path.unlink()
    for path in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        path.rmdir()
    return {"ok": True, "retired_roots": roots, "files": len(files)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("plan", "retire"))
    ap.add_argument("--workdir", action="append", default=[])
    ap.add_argument("--manifest")
    ap.add_argument("--quiet-window-established", action="store_true")
    args = ap.parse_args()
    try:
        if args.action == "plan":
            result = plan(args.workdir)
        else:
            if not args.manifest:
                raise Refused("legacy_cache_manifest: retirement needs the reviewed --manifest")
            result = retire(json.loads(Path(args.manifest).read_text()),
                            quiet_window=args.quiet_window_established)
        print(json.dumps(result, indent=2))
        return 0
    except (Refused, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
