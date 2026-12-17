"""The source tree a build compiled, recorded when it commits.

A build rewrites ``<workdir>/<name>/tree`` before it compiles: it materializes the posted files,
and the inline-SASS pre-pass and forced unroll rewrite them in place. A build that fails after
that leaves its tree beside the previous build's cubin, and a value trace, which compiles the
tree's sources, would then trace code that never built under the previous build's version. So a
build that commits records each file's sha256 with its cubin's, under its build lock, and a trace
holds its copy of the tree to that record. A failed build never reaches the commit, so the record
keeps describing the build whose cubin is on disk.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from rsi_core import identity
from rsi_core.io import atomic_write_json

SCHEMA = "lineinfo-split/tree_record@1"
FILE = "tree_record.json"


def _path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, FILE)


def _entries(tree: str) -> Dict[str, str]:
    """{relpath: full path} of every file under ``tree``, symlinks to directories included, read from
    the directory listings alone."""
    out = {}
    for root, dirs, names in os.walk(tree):
        dirs.sort()
        # one relpath per directory, not per file: a catalog listing walks every kernel's tree
        here = os.path.relpath(root, tree).replace(os.sep, "/")
        prefix = "" if here == "." else here + "/"
        for n in sorted(names) + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
            out[prefix + n] = os.path.join(root, n)
    return out


def content_sha(path: str) -> str:
    """The sha256 of the bytes at ``path`` (a symlink followed), read in chunks. Anything but a regular file
    raises OSError unread, as stat_sha does, so a FIFO left in a tree cannot block the check that reads it."""
    h = hashlib.sha256()
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NONBLOCK)) as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", path)
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stat_sha(path: str) -> str:
    """:func:`content_sha`, remembered by the file's full stat (rsi_core.identity.digest), which is never
    remembered for a file changed within RACY_NS of its hash. Freshness reads it, as it reads the files beside
    a single source (staleness._regular_digest), because a catalog listing holds every kernel's tree to its
    record, about 10,000 files on the owner's store. A write through a shared writable mmap can change the
    bytes and keep the stat, so a check that guards an overwrite or a trace reads the bytes."""
    return identity.digest(path)


def file_sha(full: str, sha=content_sha) -> str:
    """The sha256 of the file at ``full`` (``sha``), or of a symlink as one, not followed."""
    return "symlink:" + os.readlink(full) if os.path.islink(full) else sha(full)


def digest(tree: str) -> Dict[str, str]:
    """{relpath: sha256} of every file under ``tree``; a symlink is recorded as one, not followed."""
    return {rel: file_sha(full) for rel, full in _entries(tree).items()}


def differs(tree: str, want: Dict[str, str], sha=content_sha) -> Optional[str]:
    """What differs between ``tree`` and ``want`` ({relpath: sha256}), or None, each file read through
    ``sha``. Names are compared before any file is read, so a file that was added is never
    read."""
    have = _entries(tree)
    with identity.batched():        # stat_sha's memo is written once, not once per new file
        for rel in sorted(set(want) | set(have)):
            if rel not in have:
                return f"{rel} is missing"
            if rel not in want:
                return f"{rel} was added"
            if file_sha(have[rel], sha) != want[rel]:
                return f"{rel} changed"
    return None


def record(workdir: str, name: str, tree: str, cubin_sha256: Optional[str],
           files: Optional[Dict[str, str]] = None) -> None:
    """Record ``tree`` as the one the build with this cubin compiled. The caller holds the build
    lock. ``files`` is digest(tree) when the build already read it, under the source lock
    (serve/source_stamps.py)."""
    # whole, so a reader never sees half of one; no fsync, as every committed build writes it
    atomic_write_json(_path(workdir, name),
                      {"schema": SCHEMA, "cubin_sha256": cubin_sha256,
                       "files": digest(tree) if files is None else dict(files)},
                      sort_keys=True, fsync=False)


def files_beside(path: str, closure) -> Dict[str, str]:
    """{relpath: sha256} of every file in ``closure``, the real paths a build's preprocessor read,
    that lies in ``path``'s directory, other than ``path`` and its ``.orig`` twin.
    ``closure`` maps each path to the sha256 its scan took, or to None to read the file now; a
    plain list of paths reads every one."""
    here = os.path.realpath(os.path.dirname(os.path.abspath(path)))
    own = {os.path.realpath(path), os.path.realpath(path + ".orig")}
    out = {}
    if not isinstance(closure, dict):
        closure = dict.fromkeys(closure)
    for p, sha in sorted(closure.items()):
        real = os.path.realpath(p)
        if real in own or not real.startswith(here + os.sep):
            continue
        if sha is None:
            with open(real, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
        out[os.path.relpath(real, here).replace(os.sep, "/")] = sha
    return out


def source_files(path: str) -> Dict[str, str]:
    """{file name: sha256} of a single source and the ``.orig`` twin beside it, where they are."""
    files = {}
    for p in (path, path + ".orig"):
        if os.path.isfile(p):
            files[os.path.basename(p)] = content_sha(p)      # as source_moved reads it
    return files


def record_source(workdir: str, name: str, path: str, cubin_sha256: Optional[str],
                  refuse: Optional[str] = None, beside: Optional[Dict[str, str]] = None,
                  posted_sha256: Optional[str] = None,
                  files: Optional[Dict[str, str]] = None) -> None:
    """Record the single source a build compiled, and the ``.orig`` twin the inline-SASS
    pre-pass keeps beside it, with the cubin it committed. A single-file build
    writes ``<name>.cu`` before it compiles too, so one that fails leaves its text there. The
    caller holds the build lock. ``refuse`` says why the source is not the text the cubin was
    built from even so, and every reader refuses with it. ``beside`` is files_beside() of the
    build's include closure: a reader compiles the source with its directory on the include
    path, where a failed tree build of the same name rewrites ``tree/``.
    ``posted_sha256`` is the posted text's (demo_state.source_sha256), before the unroll and
    inline-SASS rewrites: it ties the record to the text a version holds. ``files`` is
    source_files(path) when the build already read it, under the source lock
    (serve/source_stamps.py)."""
    doc = {"schema": SCHEMA, "cubin_sha256": cubin_sha256,
           "files": source_files(path) if files is None else dict(files),
           "source": os.path.basename(path)}
    if posted_sha256:
        doc["posted_sha256"] = posted_sha256
    if beside is not None:
        doc["beside"] = dict(beside)
    if refuse:
        doc["refuse"] = refuse
    atomic_write_json(_path(workdir, name), doc, sort_keys=True, fsync=False)   # as record() does


#: how a refusal names a file beside the source, which no failed build of this
#: source rewrote: another build of the name did, or an edit
BESIDE = "'s build read beside it"


def about_beside(why: str) -> bool:
    """Whether ``why`` is about a file beside the source rather than the source itself."""
    return BESIDE in (why or "")


def _inside(rel) -> bool:
    """Whether ``rel`` names a place inside the directory it is relative to, as files_beside()
    writes every one."""
    parts = rel.split("/") if isinstance(rel, str) else [""]
    return not os.path.isabs(rel) and all(p not in ("", ".", "..") for p in parts)


def beside(workdir: str, name: str) -> Optional[List[str]]:
    """The files beside the single source that its build read, relative to its directory, or
    None for a record that does not list them: a tree's, or one written before the original report, whose
    readers still find the source's includes beside the original."""
    doc = read(workdir, name)
    if doc is None or "source" not in doc or not isinstance(doc.get("beside"), dict):
        return None
    return sorted(doc["beside"])


def stored_refusal(workdir: str, name: str) -> Optional[str]:
    """The ``refuse`` a single-source record carries, or None."""
    doc = read(workdir, name)
    return str(doc["refuse"]) if doc is not None and doc.get("refuse") else None


def built_as_tree(workdir: str, name: str) -> bool:
    """Whether the build whose cubin is on disk compiled a tree. A tree build leaves an earlier
    single-file build's ``<name>.cu`` behind, so that file's presence says nothing."""
    doc = read(workdir, name)
    return doc is not None and "source" not in doc


def lists(workdir: str, name: str, path: str) -> bool:
    """Whether the single-source record names ``path``'s file, as it names a pre-pass's twin."""
    doc = read(workdir, name)
    return doc is not None and "source" in doc and os.path.basename(path) in doc["files"]


def forget(workdir: str, name: str) -> None:
    """Drop the record, for a build without a tree, whose sources no trace reads from the tree."""
    try:
        os.unlink(_path(workdir, name))
    except FileNotFoundError:
        pass


def read(workdir: str, name: str) -> Optional[dict]:
    """The record, or None when there is none or it is unreadable."""
    try:
        with open(_path(workdir, name)) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    if not (isinstance(doc, dict) and doc.get("schema") == SCHEMA
            and isinstance(doc.get("files"), dict)):
        return None
    return doc


def moved(workdir: str, name: str, tree: str, cubin_sha256: Optional[str],
          doc: Optional[dict] = None, sha=content_sha) -> Optional[str]:
    """What differs between ``tree`` and the record of the build whose cubin is ``cubin_sha256``,
    or None. A record of another cubin refuses, because nothing then says which tree this cubin
    was built from: a build cut off between its commit and its record leaves one. No record at
    all is a build from before records, which is not checked until it builds again, and no cubin
    is nothing a trace runs. ``doc`` is the record to hold the tree to, read from disk without
    one, and ``sha`` reads a file's digest (:func:`differs`)."""
    if not cubin_sha256:
        return None
    if doc is None:
        doc = read(workdir, name)
    if doc is None:
        return None
    if doc.get("cubin_sha256") != cubin_sha256 or "source" in doc:
        return "the tree's record is of another build"
    try:
        return differs(tree, doc["files"], sha)
    except OSError as e:
        return f"the tree is unreadable ({e})"


#: a copy older than this belongs to a trace that was cut off before it could remove it (a
#: cancelled op's worker is killed, so its ``finally`` never runs); no trace lasts this long
STALE_COPY_S = 6 * 3600


def source_moved(workdir: str, name: str, path: str, cubin_sha256: Optional[str]) -> Optional[str]:
    """What differs between the file at ``path``, a single source or its ``.orig`` twin (or a copy
    of one, under the same name), with the files its build read beside it in ``path``'s
    directory, and the record of the build whose cubin is ``cubin_sha256``, or None. The rules
    are moved()'s: a record of another cubin, or of a tree, refuses, and no record at all is a
    build from before records."""
    if not cubin_sha256:
        return None
    doc = read(workdir, name)
    if doc is None:
        return None
    if doc.get("cubin_sha256") != cubin_sha256 or "source" not in doc:
        return "the source's record is of another build"
    if doc.get("refuse"):
        return str(doc["refuse"])
    rel = os.path.basename(path)
    try:
        with open(path, "rb") as f:
            have = hashlib.sha256(f.read()).hexdigest()
    except OSError as e:
        return f"{rel} is unreadable ({e})"
    want = doc["files"].get(rel)
    if want is None:
        return f"{rel} was added"
    if have != want:
        return f"{rel} changed"
    return beside_moved(os.path.dirname(path), doc)


def _sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def beside_moved(here: str, doc: dict, digest=_sha256_file) -> Optional[str]:
    """The first file that ``doc``, a single source's record, lists beside its source and that
    differs in ``here`` (changed, missing or unreadable), named as a refusal names it, or None.
    ``digest`` reads a file's sha256; freshness passes the memo's stat-keyed one."""
    for dep, want in sorted((doc.get("beside") or {}).items()):
        if not _inside(dep):
            return f"the source's record names {dep!r}, which is no file beside it"
        try:
            have = digest(os.path.join(here, dep))
        except FileNotFoundError:
            return f"{dep}, which {doc['source']}{BESIDE}, is missing"
        except OSError as e:
            return f"{dep}, which {doc['source']}{BESIDE}, is unreadable ({e})"
        if have != want:
            return f"{dep}, which {doc['source']}{BESIDE}, changed"
    return None


def private_copy(src: str, parent: str, beside=()) -> Tuple[Optional[str], Optional[str]]:
    """A copy of ``src`` in a new directory under ``parent`` that only this request uses ->
    ``(realpath of that directory, None)`` or ``(None, why)``. A tree is copied whole; a single
    source file lands in it under its own name, with each file of ``beside`` (relative to its
    directory, as beside() lists them) at the same place, so the copy can be held to the record
   ; one that is gone is left for source_moved() to name. The caller holds the build
    lock while it copies, so no build rewrites the source mid-copy, and removes the copy when its
    trace ends; two traces never share one. A symlink refuses: no build
    writes one, and copied as a link it would read the live tree after the copy."""
    own = None
    try:
        own = os.path.realpath(tempfile.mkdtemp(prefix="source_tree.", dir=parent))
        if os.path.isdir(src):
            shutil.copytree(src, own, symlinks=True, dirs_exist_ok=True)
        else:
            shutil.copy2(src, os.path.join(own, os.path.basename(src)))
            here = os.path.dirname(os.path.abspath(src))
            for rel in filter(_inside, beside):
                dst = os.path.join(own, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    shutil.copy2(os.path.join(here, rel), dst)
                except FileNotFoundError:
                    pass
    except OSError as exc:
        if own is not None:
            shutil.rmtree(own, ignore_errors=True)
        return None, f"cannot copy the source to compile it again: {exc}"
    for root, dirs, names in os.walk(own):
        for n in dirs + names:
            if os.path.islink(os.path.join(root, n)):
                shutil.rmtree(own, ignore_errors=True)
                return None, (f"refusing the trace: the source tree holds a symlink "
                              f"({os.path.relpath(os.path.join(root, n), own)}), which no build "
                              "writes")
    return own, None


def prune_copies(trace_root: str, now: Optional[float] = None) -> None:
    """Remove the copies under ``trace_root`` (and one level of per-kernel directories below it)
    that are older than STALE_COPY_S, by their inode change time, which the copy sets when it is
    made (copytree's copystat leaves the mtime the live tree's)."""
    now = time.time() if now is None else now
    try:
        tops = [trace_root] + [e.path for e in os.scandir(trace_root)
                               if e.is_dir(follow_symlinks=False)
                               and not e.name.startswith("source_tree.")]
    except OSError:
        return
    for top in tops:
        try:
            entries = list(os.scandir(top))
        except OSError:
            continue
        for e in entries:
            if not (e.name.startswith("source_tree.") and e.is_dir(follow_symlinks=False)):
                continue
            try:
                stale = now - e.stat(follow_symlinks=False).st_ctime > STALE_COPY_S
            except OSError:
                continue
            if stale:
                shutil.rmtree(e.path, ignore_errors=True)


def flags_into_copy(flags, live: str, copy: str):
    """``flags`` with every header-search path under the tree ``live`` moved to its place in
    ``copy``, in each spelling nvcc takes (spaced, ``=`` and attached) -> ``(flags, None)``, or
    ``(None, why)`` for a relative header-search path, which names another directory in the
    trace's compile than in the build's, so no copy can be held to it (a raw -I
    into the live tree, which an operator's flag policy can allow, would read it
    after the lock). The flags are read as the final gate reads them
    (nvtools_compile.search_options), so an option that takes another tool's flags, a macro or a
    file keeps its value, and of the host compiler values, read in order as one run of the host
    compiler's options, only the search folders move, or refuse when relative
    (nvtools_compile.host_search_folders), so ``-Xcompiler -I/tree/inc,-Wall`` keeps its ``-Wall``.
    Other flags stay as they are."""
    if not flags:
        return flags, None
    from ..depscache import _HOST_OPTS
    from ..nvtools_compile import HEADER_SEARCH, host_search_folders, search_options, spelled
    live = os.path.realpath(live)
    relative = []

    def moved(name: str, v: str) -> str:
        if not os.path.isabs(v) and name in ("-include", "--pre-include") and "/" not in v:
            return v        # a bare file name: the include search finds it, as for the build
        if not os.path.isabs(v):
            relative.append(f"{name} {v}")
        elif os.path.realpath(v) == live:
            return copy
        elif os.path.realpath(v).startswith(live + os.sep):
            return os.path.join(copy, os.path.relpath(os.path.realpath(v), live))
        return v
    out = []
    waiting = None          # a host search option whose folder is the next host value's first option
    for name, value, form in search_options(flags):
        if name in HEADER_SEARCH and isinstance(value, str):
            # nvcc splits a header-search value at commas
            value = ",".join(moved(name, v) for v in value.split(","))
        elif name in _HOST_OPTS and isinstance(value, str):
            value, waiting = host_search_folders(value, lambda v, name=name: moved(name, v), waiting)
        out += spelled(name, value, form)
    if relative:
        return None, (f"the build's nvcc flags name a header-search directory by a relative path "
                      f"({', '.join(relative)}), which the trace's compile would resolve from "
                      "another directory than the build's, so no copy of the tree can be held to "
                      "it: name it by an absolute path")
    return out, None


def reaches(flags, live: str) -> bool:
    """Whether an absolute header-search path in ``flags``, a host compiler value's search folder
    among them, names the tree ``live`` or a directory in it: flags_into_copy moves it somewhere no
    real flag names."""
    moved, _why = flags_into_copy(flags, live, "\0copy")
    return moved is not None and moved != list(flags or [])

