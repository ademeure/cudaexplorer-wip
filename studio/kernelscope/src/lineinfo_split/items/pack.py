"""A workspace as one portable file, the ``.kscopepack``.

A pack is a gzip tar, deterministic for the files it holds (sorted members, no times, no owners). Its
first member ``pack.json`` is the stamp ``{"format": "kscopepack@3"}``. The rest is what a user owns:

- ``metadata.json``: native kernel claims, publication documents and heads, exported through
  ``items.export_metadata`` without memo keys or operational jobs;
- ``data/items/<kind>/<dir>/...``: the corresponding immutable payload files;
- ``data/<kernel>.json`` and ``data/<kernel>.fast.json``: each kernel's artifacts;
- ``work/<kernel>/...``: each kernel's work directory, without its memos and build scratch;
- ``data/projects/...``: the projects.

A kernel has an authoritative claim, never a name the data dir keeps for itself
(``names.RESERVED_NAMES`` and the views). A pack never holds a view, a lock, a stage, the trash, the
old store or the layout stamp: export lists what it carries, so anything else is left out by
construction.

:func:`import_pack` adds each kernel of the pack whose name this data dir does not have, whole (its
items, heads and files), and each project whose id it does not have; a kernel or project that is
here already is skipped and named in the result. An upload is a new item, so every imported item is
published again with the running op's clock as its creation, in the pack's publication order with
each owner before what it owns. Imported history receives local sequence numbers. If another
kernel holds a version's content id, the import uses this kernel's instance id and rewrites item
references to it. The content id still identifies the same bytes. References name an item
(``items.ref``, no directory name), so they survive a new publication; an older ``<id>@<nonce>``
path in imported data reads as ``item_gone``. Pending jobs stay with the exporting serve.

Export takes one snapshot and writes it through temporary files (:func:`export_pack_file`), so its
size is limited by the disk and not by memory. Import validates the whole input first, so anything that would go wrong
is refused before the first write. Then it claims each kernel it adds, and the projects, with a
``pack_import`` head that names each file it will lay with the digest of its bytes, durable before
any file is laid. Each kernel's files come next, and its items, its heads and the end of its claim
commit in one SQLite transaction. A store that holds no kernel takes its kernels in batches instead
(:func:`_batches`), each batch's files in one flush wave and its records in one transaction, which is
the same guarantee for the batch's kernels together. The projects' files are laid last, and
then their claim ends. A failure, or else the next import that brings what a killed one claimed,
settles the claims left (:func:`_settle_claims`). What holds only the claim's own bytes was half made
and is retired, and what changed or was added since is someone's later work, which stays. So nothing
half made survives, no later work is erased, and a retry finishes. No mode refuses either one here: the
ops' on and off switch is the serve's op lists.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import time
import zlib
from typing import BinaryIO, Dict, List, Optional, Tuple, Union

from rsi_core import io as _rio

from ..names import KERNEL_MARK_FILES, RESERVED_NAMES, SHELL_LIVE, path_size_error
from ..nofollow import open_nofollow
from . import (KINDS, ItemError, _item_document, _kind_dir, check_id, current_clock, database, existing_ids, family,
               flush, get, heads, list_items, live_kernels, logical_size, publish_many, retire_kernels, views)
from . import work_memo
from ..served_lifetimes import note_kernels

FORMAT = "kscopepack@3"
METADATA = "metadata.json"
SUFFIX = ".kscopepack"
STAMP = "pack.json"

# What a pack holds in all once unpacked (every member's real size, a sparse one's included) and how
# many members it has are capped, so a small pack cannot expand without bound. A caller may pass a
# lower cap.
MAX_PACK_BYTES = 1 << 30
MAX_PACK_MEMBERS = 200_000
# The tar's own headers on top of its members' bytes, for the cap on the decompressed stream.
_HEADER_ALLOWANCE = MAX_PACK_MEMBERS * 1024
# A member's name, at most: wider than any store's own files need (a posted file is at most
# names.MAX_PATH_BYTES under work/<kernel>/tree/), and small enough that the checks below, which
# walk every directory above a member, stay cheap.
MAX_MEMBER_PARTS = 128
MAX_MEMBER_BYTES = 4096               # PATH_MAX

_KERNEL = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}")
_HEAD = re.compile(r"[a-z][a-z0-9_]{0,63}\.json")
_PROJECT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")
_ARTIFACT = re.compile(r"(.+?)(\.fast)?\.json")

# A kernel's work directory without what a build makes again: its build memo, and the folders
# items.work_memo names, which the offline carry-over leaves out too.
_WORK_SKIP_NAMES = frozenset({"build_memo.json", ".deps_digests.json"})
# Nor, at the work directory's top level only, its marks of who made or touched it
# (serve/kernel_marks.py), which say what happened here: an imported kernel has none. A file of
# the same name deeper in its tree is a person's and travels.
_WORK_SKIP_TOP = frozenset(KERNEL_MARK_FILES)
# A memo key is a build memo too (a later build key that made a version's bytes): never carried.
# Nor is a check's outcome (verifications.py): the run gate trusts only the checks this store ran,
# so a pack, which anyone can make by hand, never vouches for bytes, and an import writes none.
_SKIP_KINDS = frozenset({"memokey", "verification"})
# Pending jobs belong to the exporting process and cannot be resumed elsewhere.
_IMPORT_HEAD = "pack_import"
_SKIP_HEADS = frozenset({"run_jobs", _IMPORT_HEAD, "agent_copy", heads.LIFETIME})
# Lock and marker files hold no state, and a temporary or partial file is a write in progress.
_SKIP_SUFFIXES = (".lock", ".buildlock", ".tmp", ".part", "-shm")
# How much of a member an export holds at a time.
_COPY_BYTES = 1 << 20


class PackError(ItemError):
    """A pack that is refused; ``code`` names why (``pack_format``, ``pack_member``,
    ``pack_corrupt``, ``pack_too_large``, ``pack_incomplete``, ``item_exists``, ``pack_dest``)."""


class _MemberShrank(Exception):
    """A file got shorter while an export copied it, so that attempt's tar is abandoned."""


def _reserved() -> frozenset:
    return RESERVED_NAMES | {os.path.splitext(views.VIEWS[n][0])[0] for n in views.names()}


def _skip(name: str) -> bool:
    return (name.endswith(_SKIP_SUFFIXES) or name.startswith(".staging.")
            or (name.startswith(".") and name.endswith(".claim")))


# ---- export -----------------------------------------------------------------------------------

def _project_plan_stage(above: List[str], name: str) -> bool:
    """Whether the folder ``name`` in ``above`` (below data/projects/) is a project plan's stage: ``.planstage``
    directly in ``<id>.plans/`` or in a target's folder ``<id>.plans/<tid>/``, where the serve stages a Python
    plan's evaluation (serve/plan_files.py:STAGE_DIR), in the shape a hosted save skips it
    (studio/cloud/persist.py:_authored_scratch). Old stores' folders of the removed no-retention serve there go with
    it, as a kernel's plan stage does (work_memo)."""
    return (name == ".planstage" and 1 <= len(above) <= 2 and above[0].endswith(".plans")
            and not (len(above) == 2 and above[1].startswith(".")))


def _files_under(top: str, memo=False, skip_names=frozenset(), *, include_dirs=False,
                 skip_top=frozenset(), project_tree=False) -> List[Tuple[str, str]]:
    """(path relative to ``top`` with "/" separators, absolute path) of every regular file under
    ``top``, never following a symlink, sorted. Include directories when requested for identity checks.
    ``memo``: ``top`` is a kernel's work directory, whose memos and build scratch are left out
    (items.work_memo). ``skip_top``: names left out directly under ``top`` only. ``project_tree``:
    ``top`` is data/projects/, whose plan stages are left out (:func:`_project_plan_stage`), so an
    evaluation staging there neither reaches a pack nor starts its snapshot again."""
    out = []
    for dirpath, dirs, files in os.walk(top):
        rel = os.path.relpath(dirpath, top).replace(os.sep, "/")
        above = [] if rel == "." else rel.split("/")
        dirs[:] = sorted(d for d in dirs if not (memo and work_memo([*above, d]))
                         and not (project_tree and _project_plan_stage(above, d))
                         and not os.path.islink(os.path.join(dirpath, d)))
        if include_dirs:
            out.append((rel, dirpath))
        for n in sorted(files):
            p = os.path.join(dirpath, n)
            if (n in skip_names or not above and n in skip_top or _skip(n)
                    or not os.path.isfile(p) or os.path.islink(p)
                    or memo and work_memo([*above, n], directory=False)):
                continue
            out.append((os.path.relpath(p, top).replace(os.sep, "/"), p))
    return sorted(out)


def kernels(data_dir: str) -> List[str]:
    """Every kernel this data dir holds something of: a head or an item. A loose ``<name>.json``
    that no claim names is no kernel (a kernel's artifact is exported with its claim), so a stray
    file, or a link to one, in the data dir is never packed as a kernel."""
    names = set(heads.kernels(data_dir))
    for kind in sorted(KINDS):
        names.update(d["kernel"] for d in list_items(data_dir, kind)
                     if isinstance(d.get("kernel"), str))
    reserved = _reserved()
    return sorted(n for n in names if _KERNEL.fullmatch(n) and n.lower() not in reserved)


def _open(path: str) -> BinaryIO:
    return os.fdopen(open_nofollow(path, os.O_RDONLY), "rb")


def _read(path: str) -> bytes:
    with _open(path) as f:
        return f.read()


def _snapshot_signature(data_dir):
    from rsi_core import identity
    from . import metadata_stamp
    projects = os.path.join(data_dir, 'projects')
    # Authoring files have their own atomic writers. Include directory identities
    # so transient additions/removals also invalidate this explicit snapshot.
    files = (() if os.path.islink(projects) else
             tuple((rel, identity.file_sig(path))
                   for rel, path in _files_under(projects, include_dirs=True, project_tree=True)))
    return metadata_stamp(data_dir), identity.file_sig(data_dir), files


def export_pack_file(data_dir: str, workdir: str) -> BinaryIO:
    """The data dir's workspace as one ``.kscopepack``, read as one snapshot, in an unnamed temporary
    file under ``workdir`` positioned at its start. Closing the file removes it.

    A workspace can be many GB, so no member's bytes stay in memory, and the work dir holds the
    temporary files because /tmp may be RAM. The plain tar is written under the kernels' locks and
    compressed after they are released, because compressing takes far longer than copying and
    every writer of every kernel waits on those locks. So the disk briefly holds the whole
    workspace again, plus the pack."""
    data_dir, workdir = os.path.abspath(data_dir), os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    with tempfile.TemporaryFile(dir=workdir) as tar:
        _write_snapshot(data_dir, workdir, tar)
        tar.seek(0)
        pack = tempfile.TemporaryFile(dir=workdir)
        try:
            # no file name and no time in the gzip header, so the same files make the same bytes
            with gzip.GzipFile(filename="", fileobj=pack, mode="wb", compresslevel=6, mtime=0) as gz:
                shutil.copyfileobj(tar, gz, _COPY_BYTES)
            pack.seek(0)
        except BaseException:
            pack.close()
            raise
    return pack


def export_pack(data_dir: str, workdir: str) -> bytes:
    """The pack whole in memory, for a workspace known to be small."""
    with export_pack_file(data_dir, workdir) as pack:
        return pack.read()


def _write_snapshot(data_dir: str, workdir: str, out: BinaryIO) -> None:
    """Write one snapshot of the workspace to ``out`` as a plain tar, with every kernel locked."""
    for attempt in range(3):
        selected = kernels(data_dir)
        with contextlib.ExitStack() as locks:
            for kernel in selected:
                locks.enter_context(heads.kernel_lock(data_dir, kernel))
            if selected != kernels(data_dir):
                continue
            before = _snapshot_signature(data_dir)
            if heads.read_all(data_dir, _IMPORT_HEAD):
                raise PackError("pack_incomplete", "finish the interrupted pack import before exporting")
            # member name -> the path of its file, or the bytes of what has no file
            members: Dict[str, Union[str, bytes]] = {}
            from . import export_metadata, publication_file
            metadata = export_metadata(data_dir)
            for entry in metadata['items']:
                doc,name = entry['document'],entry['name']
                kind = doc['kind']
                if kind in _SKIP_KINDS:
                    continue
                directory = os.path.join(_kind_dir(data_dir,kind),name)
                for filename in doc.get('files',{}):
                    members[f'data/items/{kind}/{name}/{filename}'] = publication_file(directory,filename)
            metadata['kernels'] = selected
            metadata['items'] = [entry for entry in metadata['items'] if entry['document']['kind'] not in _SKIP_KINDS]
            metadata['heads'] = [head for head in metadata['heads'] if head['kernel'] in selected and head['name'] not in _SKIP_HEADS]
            members[METADATA] = json.dumps(metadata,sort_keys=True).encode()
            for k in selected:
                for fname in (f"{k}.json", f"{k}.fast.json"):
                    p = os.path.join(data_dir, fname)
                    if os.path.isfile(p) and not os.path.islink(p):
                        members[f"data/{fname}"] = p
                wdir = os.path.join(workdir, k)
                if os.path.isdir(wdir) and not os.path.islink(wdir):
                    # A work file whose name the import would refuse (_name_error) stays out, since one of them would
                    # stop the whole pack's import; only a hand on the box makes one, as no posted name holds it.
                    # Every other member goes in as it is, since the metadata names it.
                    for rel, p in _files_under(wdir, True, _WORK_SKIP_NAMES, skip_top=_WORK_SKIP_TOP):
                        if _name_error(f"work/{k}/{rel}") is None:
                            members[f"work/{k}/{rel}"] = p
            pdir = os.path.join(data_dir, "projects")
            if os.path.isdir(pdir) and not os.path.islink(pdir):
                for rel, p in _files_under(pdir, project_tree=True):
                    members[f"data/projects/{rel}"] = p
            out.seek(0)
            out.truncate()
            try:
                _write_tar(out, members)
            except _MemberShrank:
                continue
            if before == _snapshot_signature(data_dir) and selected == kernels(data_dir):
                note_kernels(data_dir, None, selected)
                return
    raise PackError("pack_busy", "the workspace changed during export; try again")


def _write_tar(out: BinaryIO, members: Dict[str, Union[str, bytes]]) -> None:
    with tarfile.open(fileobj=out, mode="w", format=tarfile.GNU_FORMAT, copybufsize=_COPY_BYTES) as tf:
        _add(tf, STAMP, json.dumps({"format": FORMAT}, sort_keys=True).encode() + b"\n")
        for name in sorted(members):
            member = members[name]
            if isinstance(member, bytes):
                _add(tf, name, member)
            else:
                _add_file(tf, name, member)


def _info(name: str, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = size, 0, 0o644
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    return ti


def _add(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    tf.addfile(_info(name, len(data)), io.BytesIO(data))


def _add_file(tf: tarfile.TarFile, name: str, path: str) -> None:
    """Copy one file into the tar without holding it in memory. A file gone by now is left out. The
    tar's header states the size first, so a file that gets shorter during its copy cannot be
    completed and the snapshot starts again. Bytes that a writer appends meanwhile wait for the next
    export, as they would had the read come a moment earlier."""
    try:
        stream = _open(path)
    except FileNotFoundError:
        return
    with stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(0)
        try:
            tf.addfile(_info(name, size), stream)
        except OSError:
            if stream.seek(0, os.SEEK_END) >= size:
                raise                  # the disk's own failure, which another try will not mend
            raise _MemberShrank(name) from None


# ---- reading a pack ---------------------------------------------------------------------------

def expanded_bytes(data: bytes) -> int:
    """What a pack's members hold in all once unpacked, a sparse member at its real size, read
    without unpacking any (``pack_corrupt`` for a pack that is not a tar.gz)."""
    total = n = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for m in tf:
                n += 1
                if n > MAX_PACK_MEMBERS:
                    raise PackError("pack_too_large", f"the pack has over {MAX_PACK_MEMBERS} members")
                total += max(m.size, 0)
    except (tarfile.TarError, OSError, EOFError, zlib.error, ValueError) as e:
        raise PackError("pack_corrupt", f"not a {SUFFIX} ({e})") from e
    return total


def _inflate(blob: bytes, max_bytes: int) -> bytes:
    cap = max_bytes + _HEADER_ALLOWANCE
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = d.decompress(bytes(blob), cap)
        if d.unconsumed_tail:
            raise PackError("pack_too_large", f"the pack inflates past {cap} bytes")
        out += d.flush()
        if not d.eof:
            raise PackError("pack_corrupt", f"not a {SUFFIX} (gzip: incomplete stream)")
    except zlib.error as e:
        raise PackError("pack_corrupt", f"not a {SUFFIX} (gzip: {e})") from e
    return out


def _name_error(name: str) -> Optional[str]:
    """Why ``name`` may name no pack member, or None: past the caps, or a name that could leave its root. This is the
    one name rule: the import refuses a pack holding such a member (_parts), and the export leaves out a work file
    with such a name (_write_snapshot)."""
    too_big = path_size_error(name, max_bytes=MAX_MEMBER_BYTES, max_parts=MAX_MEMBER_PARTS)
    if too_big is not None:
        return f"a member's name {too_big}"
    if not name or name.startswith("/") or "\\" in name or "\x00" in name:
        return f"member {name!r} leaves the pack's roots"
    if any(p in ("", ".", "..") for p in name.split("/")):
        return f"member {name!r} leaves the pack's roots"
    if any(c in name for c in SHELL_LIVE):
        # no posted name holds one (serve/validate.py:_relpath_error), and nvcc would read it live in its shell lines
        return f"member {name!r} holds a character no posted file name may hold"
    return None


def _parts(name: str) -> List[str]:
    """A member's path components, refusing one that the name rule refuses (_name_error)."""
    error = _name_error(name)
    if error is not None:
        raise PackError("pack_member", error)
    return name.split("/")


def _members(blob: bytes, max_bytes: int) -> Dict[str, bytes]:
    """Every file of the pack, by name, with every byte read counted against ``max_bytes``."""
    raw = _inflate(blob, max_bytes)
    files: Dict[str, bytes] = {}
    total = declared = count = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
            for m in tf:
                count += 1
                if count > MAX_PACK_MEMBERS:
                    raise PackError("pack_too_large", f"the pack has over {MAX_PACK_MEMBERS} members")
                declared += max(m.size, 0)
                if declared > max_bytes:
                    raise PackError("pack_too_large", f"the pack unpacks to over {max_bytes} bytes")
                _parts(m.name)
                if m.isdir():
                    continue
                # only a plain file whose bytes are all in the tar: a sparse member's holes are
                # filled on read, past every size the tar shows
                if m.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or m.sparse is not None:
                    raise PackError("pack_member", f"member {m.name!r} is not a plain file")
                if m.name in files:
                    raise PackError("pack_member", f"member {m.name!r} is in the pack twice")
                data = tf.extractfile(m).read(max_bytes + 1)
                total += len(data)
                if total > max_bytes:
                    raise PackError("pack_too_large",
                                    f"the pack's files pass the cap at member {m.name!r}")
                files[m.name] = data
    except tarfile.TarError as e:
        raise PackError("pack_corrupt", f"not a {SUFFIX} (tar: {e})") from e
    return files


class _Pack:
    """A pack read and checked whole, before anything is written. ``checked`` is None, or the kernels an import's
    ``vet`` checked the files of (:func:`adding`), and the import then adds no other (_import_locked)."""

    checked = None

    def __init__(self, blob: bytes, max_bytes: int = MAX_PACK_BYTES):
        files = _members(blob, max_bytes)
        try:
            stamp = json.loads(files.pop(STAMP))
        except (KeyError, ValueError):
            stamp = None
        if not isinstance(stamp, dict) or stamp.get('format') != FORMAT:
            got = stamp.get("format") if isinstance(stamp, dict) else None
            raise PackError("pack_format", f"the pack's format is {got!r}; this serve reads {FORMAT}")
        # a file named where another file's directory is would fail late, mid-import; with the names
        # sorted by their parts, a file's first descendant comes right after it
        ordered = sorted(n.split("/") for n in files)
        for a, b in zip(ordered, ordered[1:]):
            if b[:len(a)] == a:
                raise PackError("pack_member", f"member {'/'.join(a)!r} is both a file and a directory")
        # (kind, dir name) -> {"doc": item document, "files": {rel: bytes}}
        self.items: Dict[Tuple[str, str], dict] = {}
        self.heads: Dict[str, Dict[str, dict]] = {}
        self.artifacts: Dict[str, Dict[str, bytes]] = {}
        self.work: Dict[str, Dict[str, bytes]] = {}
        self.projects: Dict[str, Dict[str, bytes]] = {}
        try:
            self._metadata(json.loads(files.pop(METADATA)))
        except (KeyError,ValueError,TypeError,AttributeError) as error:
            raise PackError('pack_member','the native metadata inventory is invalid') from error
        for name, data in files.items():
            self._place(_parts(name), name, data)
        for (kind, dname), it in self.items.items():
            self._check_item(kind, dname, it["doc"])
        self._by_id = {(r[0], it["doc"]["id"]): r for r, it in self.items.items()}
        if len(self._by_id) != len(self.items):
            raise PackError("pack_member", "the pack holds one item id twice")
        # the kernel each item goes with, by (kind, dir name): its top owner's
        self.kernel_of = {r: self._top_kernel(r) for r in self.items}
        if not set(self.kernel_of.values()) <= self.claims:
            raise PackError('pack_member','an item has no claimed kernel in the metadata inventory')
        reserved = _reserved()
        bad = [k for k in self.kernels() if k.lower() in reserved]
        if bad:
            raise PackError("pack_member", f"kernel name {bad[0]!r} is one the data dir keeps for "
                            "itself")

    def _metadata(self,metadata):
        from . import ITEM_SCHEMA
        if metadata.get('schema') != database.SCHEMA:
            raise PackError('pack_member','the native metadata schema is unknown')
        kernels = metadata['kernels']
        if not isinstance(kernels,list) or any(not isinstance(k,str) or not _KERNEL.fullmatch(k) for k in kernels):
            raise PackError('pack_member','invalid claimed kernel names')
        self.claims = set(kernels)
        if len(self.claims) != len(kernels):
            raise PackError('pack_member','duplicate kernel claims')
        for entry in metadata['items']:
            doc,name = entry['document'],entry['name']
            if not isinstance(doc,dict) or doc.get('schema') != ITEM_SCHEMA or not _split(name):
                raise PackError('pack_member','invalid native item metadata')
            kind = doc.get('kind')
            if kind not in KINDS or (kind,name) in self.items:
                raise PackError('pack_member','invalid or duplicate item kind')
            self.items[kind,name] = {'doc':doc,'files':{}}
        for head in metadata['heads']:
            kernel,name,doc = head['kernel'],head['name'],head['document']
            if (kernel not in self.claims or not isinstance(name,str) or not _HEAD.fullmatch(name+'.json')
                    or not isinstance(doc,dict) or name in self.heads.get(kernel,{})):
                raise PackError('pack_member','invalid or duplicate native head')
            self.heads.setdefault(kernel,{})[name] = doc

    def _place(self, parts: List[str], name: str, data: bytes) -> None:
        bad = PackError("pack_member", f"member {name!r} is not part of a workspace")
        if parts[0] == "work":
            if len(parts) < 3 or not _KERNEL.fullmatch(parts[1]):
                raise bad
            if len(parts) == 3 and parts[2] in KERNEL_MARK_FILES:
                return                  # an export leaves them out, and an import never lays one
            rel = parts[2:]
            # What an export leaves out is a cache a build reads back (the product memo's pickles in
            # .products among them). A pack from before 2026-11-06 still carries them, and one made
            # by hand may plant one, so an import lays none of them: the build makes each again.
            if (rel[-1] in _WORK_SKIP_NAMES or work_memo(rel, directory=False)
                    or any(work_memo(rel[:i]) for i in range(1, len(rel)))):
                return
            self.work.setdefault(parts[1], {})["/".join(rel)] = data
            return
        if parts[0] != "data" or len(parts) < 2:
            raise bad
        if len(parts) == 2:
            m = _ARTIFACT.fullmatch(parts[1])
            if not m or not _KERNEL.fullmatch(m.group(1)):
                raise bad
            self.artifacts.setdefault(m.group(1), {})[parts[1]] = data
        elif (parts[1] == "items" and len(parts) >= 5 and (parts[2], parts[3]) in self.items
              and parts[4:] != ["item.json"]):
            # a payload file of an item in the metadata; an item's document is never a file
            self.items[parts[2], parts[3]]["files"]["/".join(parts[4:])] = data
        elif parts[1] == "projects" and len(parts) >= 3:
            pid = project_id(parts[2])
            if not _PROJECT.fullmatch(pid):
                raise bad
            self.projects.setdefault(pid, {})["/".join(parts[2:])] = data
        else:
            raise bad

    def _check_item(self, kind: str, dname: str, doc: dict) -> None:
        iid = _split(dname)[0]
        if doc.get("id") != iid or not isinstance(doc.get("meta"), dict):
            raise PackError("pack_member", f"item {kind}/{dname} in the pack has no valid document")
        owner = doc.get("owner")
        if owner is not None and not (isinstance(owner, dict) and owner.get("kind") in KINDS
                                      and isinstance(owner.get("id"), str)):
            raise PackError("pack_member", f"item {kind}/{iid} in the pack names a bad owner")
        kernel = doc.get("kernel")
        if kernel is not None and not (isinstance(kernel, str) and _KERNEL.fullmatch(kernel)):
            raise PackError("pack_member", f"item {kind}/{iid} in the pack names a bad kernel")
        if kernel is None and owner is None:
            raise PackError("pack_member", f"item {kind}/{iid} in the pack has no kernel or owner")

    def owner_of(self, ref: Tuple[str, str]) -> Optional[Tuple[str, str]]:
        o = self.items[ref]["doc"].get("owner")
        if not o:
            return None
        up = self._by_id.get((o["kind"], o["id"]))
        if up is None:
            raise PackError("pack_member", f"item {ref[0]}/{ref[1]}'s owner {o['kind']}/{o['id']} "
                            "is not in the pack")
        return up

    def _top_kernel(self, ref: Tuple[str, str]) -> str:
        """The kernel an item goes with: its top owner's, since removing that owner removes it. An
        item that names a kernel other than its top owner's would plant data in that kernel."""
        top, seen = ref, 0
        while (up := self.owner_of(top)) is not None:
            top, seen = up, seen + 1
            if seen > 16:
                raise PackError("pack_member", f"item {ref[0]}/{ref[1]}'s owners loop")
        k = self.items[top]["doc"].get("kernel")
        own = self.items[ref]["doc"].get("kernel")
        if not k or (own is not None and own != k):
            raise PackError("pack_member", f"item {ref[0]}/{ref[1]} names kernel {own!r}, but its "
                            f"top owner's is {k!r}")
        return k

    def kernels(self) -> List[str]:
        return sorted(self.claims | set(self.heads) | set(self.artifacts) | set(self.work)
                      | set(self.kernel_of.values()))

    def leave_out(self, kernels) -> set:
        """Drop ``kernels`` and all they own, before anything is laid: a vet that lays only some of a pack's kernels
        (serve/starting_bake.py:take) -> ``kernels`` and every kernel of the pack dropped with them. Every item goes
        with its top owner's kernel (kernel_of), a kernel goes with its reference twin and a twin with its kernel
        (names.py), and so does each kernel that names an item that goes (an alias pinned to another kernel's
        version, a comparison of two kernels), so nothing left names what goes.

        A kernel names an item in the heads the import lays and in its items' metadata by the item's id, or by its
        exact instance id when it holds a version's plain content id, which an alias names as
        ``<content id>.<its kernel's tag>`` (versions.py:_exact). It names one by an item path
        ``items/<kind>/<id>/...`` (its kind and id) there and in the JSON files of its items, its artifacts and its
        work, which the import rewrites (_remap_file). A name of one of the kernel's own items is no reference to
        another kernel's, as a head names the kernel's own copy of a version by its content id
        (versions.py:_alias_value)."""
        from ..names import kernel_of as base_of, twin_name
        from ..versions import content_id, instance_id
        asked, present = set(kernels), set(self.kernels())
        if not present & ({base_of(k) for k in asked} | {twin_name(base_of(k)) for k in asked}):
            return asked                    # a new person's first take, which reads no file of the pack
        named, own = {kernel: set() for kernel in present}, {kernel: set() for kernel in present}
        for kernel, kheads in self.heads.items():
            # a head the import never lays names nothing it lays (_SKIP_HEADS)
            named[kernel] |= _names({name: doc for name, doc in kheads.items() if name not in _SKIP_HEADS})
        for ref, it in self.items.items():
            kernel, meta = self.kernel_of[ref], it["doc"].get("meta")
            named[kernel] |= _names(meta) | _file_names(it["files"])
            own[kernel] |= {it["doc"]["id"], (ref[0], it["doc"]["id"])}
            if ref[0] == "version":                 # a head names its own instance by its content id
                own[kernel] |= {content_id(it["doc"]["id"])} - {None}
            if isinstance(meta, dict) and isinstance(meta.get("id"), str):
                own[kernel].add(meta["id"])         # a version's copy holds the content id of the one it copies
        for part in (self.artifacts, self.work):
            for kernel, files in part.items():
                named[kernel] |= _file_names(files)
        named = {kernel: names - own[kernel] for kernel, names in named.items()}
        gone = set(asked)
        while True:
            gone |= {base_of(k) for k in gone} | {twin_name(base_of(k)) for k in gone}
            ids = set()
            for ref, it in self.items.items():
                if self.kernel_of[ref] in gone:
                    iid = it["doc"]["id"]
                    ids |= {iid, instance_id(iid, self.kernel_of[ref]), (ref[0], iid)}
            more = {kernel for kernel, names in named.items() if kernel not in gone and names & ids}
            if not more:
                break
            gone |= more
        gone &= present | asked
        for ref in [r for r, k in self.kernel_of.items() if k in gone]:
            del self.items[ref], self.kernel_of[ref]
        self._by_id = {(r[0], it["doc"]["id"]): r for r, it in self.items.items()}
        for part in (self.heads, self.artifacts, self.work):
            for kernel in gone:
                part.pop(kernel, None)
        self.claims -= gone
        return gone

    def order(self, refs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """``refs`` in the pack's publication order, each owner before what it owns."""
        want = sorted(refs, key=lambda r: (self.items[r]["doc"].get("published_ns") or 0, r))
        done, out = set(), []
        while want:
            later = []
            for r in want:
                up = self.owner_of(r)
                if up is None or up in done:
                    out.append(r)
                    done.add(r)
                else:
                    later.append(r)
            if len(later) == len(want):
                raise PackError("pack_member", "the pack's owners loop")
            want = later
        return out


# ---- import -----------------------------------------------------------------------------------

def present(data_dir: str, workdir: str, kernel: str, live: set) -> bool:
    """Whether the store holds ``kernel`` already, so an import skips it: an artifact claims its name, its fast
    record or its work folder is there, or it is in ``live`` (live_kernels of the kernels asked about)."""
    from ..versions import artifact_claimed
    if artifact_claimed(data_dir, kernel) or os.path.lexists(
            os.path.join(data_dir, f"{kernel}.fast.json")):
        return True
    return os.path.lexists(os.path.join(workdir, kernel)) or kernel in live


def adding(data_dir: str, workdir: str, p: "_Pack") -> set:
    """The kernels of pack ``p`` an import may add, read now and before its hold: each one not present(), and each
    one a killed import left claimed, which _settle_claims may retire before the import decides (import_pack's
    ``creating``). A vet that checks these sets ``p.checked`` to them, and an import that would then add another,
    because the store changed meanwhile, is refused as incomplete (_import_locked)."""
    incoming = p.kernels()
    alive, claimed = live_kernels(data_dir, incoming), set(heads.read_all(data_dir, _IMPORT_HEAD))
    return {k for k in incoming if k in claimed or not present(data_dir, workdir, k, alive)}


def _names(value, bare: bool = True) -> set:
    """What a JSON ``value`` (a head, an item's metadata) may name an item by (leave_out): ``(kind, id)`` of each item
    path ``items/<kind>/<id>/...`` in it, as _remap_refs reads one, and with ``bare`` every string it holds, as a
    value or a key (an alias's version id, a comparison's input)."""
    out, stack = set(), [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            parts = v.split("/", 3)
            if len(parts) >= 3 and parts[0] == "items":
                out.add((parts[1], parts[2]))
            if bare:
                out.add(v)
        elif isinstance(v, dict):
            if bare:
                out.update(k for k in v if isinstance(k, str))
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
    return out


def _file_names(files: dict) -> set:
    """``(kind, id)`` of the item paths in the JSON files of ``files`` ({name: bytes}), the paths the import rewrites
    (_remap_file); a bare string in a file is no reference, as a version's own files hold its content id."""
    out = set()
    for name, data in files.items():
        if name.endswith(".json"):
            with contextlib.suppress(ValueError, UnicodeError):
                out |= _names(json.loads(data), bare=False)
    return out


def _remap_refs(value, ids: dict):
    """Rewrite item paths, leaving content ids (which identify bytes) unchanged."""
    if not ids:
        return value
    if isinstance(value, str):
        parts = value.split("/", 3)
        if len(parts) == 4 and parts[0] == "items":
            iid = ids.get((parts[1], parts[2]))
            if iid is not None:
                return "/".join((parts[0], parts[1], iid, parts[3]))
        return value
    if isinstance(value, dict):
        return {k: _remap_refs(v, ids) for k, v in value.items()}
    if isinstance(value, list):
        return [_remap_refs(v, ids) for v in value]
    return value


def _remap_file(name: str, data: bytes, ids: dict) -> bytes:
    if not ids or not name.endswith(".json"):
        return data
    try:
        value = json.loads(data)
    except (ValueError, UnicodeError):
        return data
    changed = _remap_refs(value, ids)
    return data if changed == value else json.dumps(changed, separators=(",", ":")).encode()


def project_id(component):
    """The project owning a document, generated index, saved plans or input bucket."""
    for suffix in ('.index.json', '.json', '.plans', '.inputs'):
        if component.endswith(suffix):
            return component[:-len(suffix)]
    return component


def _project_present(data_dir: str, pid: str) -> bool:
    directory = os.path.join(data_dir, 'projects')
    if any(os.path.lexists(os.path.join(directory, pid + suffix))
           for suffix in ('.json', '.index.json', '.plans', '.inputs')):
        return True
    # A bare legacy project tree is a directory. A <base>.json file and a
    # <base>.plans or <base>.inputs directory belongs to that base, even when another id spells it.
    if pid.endswith(('.plans', '.inputs')):
        return False
    try:
        return stat.S_ISDIR(os.lstat(os.path.join(directory, pid)).st_mode)
    except FileNotFoundError:
        return False


class _Writes:
    """Lays an import's files. A destination is refused (``pack_dest``) when anything between its
    root and it is a symlink or not a directory, so nothing is written outside the root, and when
    it is there already, so nothing is replaced."""

    def __init__(self, data_dir=None):
        self.data_dir = data_dir

    @staticmethod
    def check(top: str, rel: str, *, existing=False) -> None:
        """Refuse a destination whose existing directories on the way are not all plain ones, or
        that is there already, before anything is written."""
        cur = top
        for p in rel.split("/")[:-1]:
            cur = os.path.join(cur, p)
            try:
                st = os.lstat(cur)
            except FileNotFoundError:
                return
            if not stat.S_ISDIR(st.st_mode):
                raise PackError("pack_dest", f"{cur} is not a plain directory")
        if not existing and os.path.lexists(os.path.join(top, *rel.split("/"))):
            raise PackError("pack_dest", f"{os.path.join(top, rel)} is there already")

    def write(self, top: str, rel: str, data: bytes, *, kernel=None) -> None:
        parts = rel.split("/")
        cur = top
        for p in parts[:-1]:
            cur = os.path.join(cur, p)
            try:
                st = os.lstat(cur)
            except FileNotFoundError:
                os.mkdir(cur)
                continue
            if not stat.S_ISDIR(st.st_mode):
                raise PackError("pack_dest", f"{cur} is not a plain directory")
        dest = os.path.join(cur, parts[-1])
        # A data-dir file is prepared in its kernel's stage, which retiring the kernel erases. A
        # top-level temp file would escape a later kernel deletion entirely.
        preparation_dir = os.path.join(self.data_dir,'items','.stage',kernel) \
            if self.data_dir == top and kernel is not None else cur
        os.makedirs(preparation_dir,mode=0o700,exist_ok=True)
        try:
            # linked into place, never over what appeared meanwhile; unflushed here, because the
            # import syncs its files together before it ends their claim
            _rio.atomic_write_bytes(dest, data, create_mode=0o644, fsync=False, overwrite=False,
                                    tmp_dir=preparation_dir)
        except FileExistsError as exc:
            raise PackError("pack_dest", f"{dest} appeared during import; it was left alone") from exc


def import_pack(data_dir: str, workdir: str, blob: bytes, max_bytes: int = MAX_PACK_BYTES,
                vet=None, batch=None) -> dict:
    """Add the pack's kernels and projects that this data dir lacks -> ``{"imported": n, "skipped":
    [kernel names], "skipped_projects": [project ids]}``. A pack whose members hold more than
    ``max_bytes`` in all is refused (``pack_too_large``) before anything is unpacked. ``vet(pack,
    workdir)`` sees the parsed pack before anything is laid, and may change it or raise
    :class:`PackError`; the serve passes the checks that live above this layer (serve/store_ops.py). ``batch`` True lays
    the kernels in batches (_batches) even where the store holds a kernel, as the starting kernels' second take does
    after its first laid the start kernel (serve/starting_bake.py:take); None batches only in a store that holds none."""
    data_dir, workdir = os.path.abspath(data_dir), os.path.abspath(workdir)
    p = _Pack(blob, max_bytes)
    if vet is not None:
        vet(p, workdir)
    for top in (data_dir, workdir):
        if os.path.islink(top) or not os.path.isdir(top):
            raise PackError("pack_dest", f"{top} is not a plain directory")
    from . import ensure_work_layout
    from .workspace_records import locked_projects
    from .event_keys import SEQ_KERNEL
    ensure_work_layout(workdir)
    subjects = p.kernels() + (['projects'] if p.projects else [])
    # Like every creator, the import holds what it may create exclusively, and what a failed import
    # left claimed, so no request that names them sees either before it is whole or retired. A whole
    # catalog holds no family (items/views.py), so it may show a pack's kernels one by one, or batch by
    # batch in a new store (_batches), as they are laid, each whole. Then come every kernel's write lock
    # (sorted, as a delete takes a family's), the heads' lock and the store's,
    # so no writer of a pack kernel and no delete of one runs while the import lays it.
    # Recovery may restore a lost sequence head. Keep that rollback outside the initial
    # floor read and all later reservations; normal event writers only advance the counter.
    alive, claimed = live_kernels(data_dir, subjects), set(heads.read_all(data_dir, _IMPORT_HEAD))
    creating = [s for s in subjects if s == 'projects' or s in claimed or s not in alive]
    families = subjects + ([SEQ_KERNEL] if any(kind == "event" for kind, _ in p.items) else [])
    with family.hold(data_dir, families, what='pack import', exclusive=creating,
                     wait_s=family.EXCLUSIVE_WAIT_S), contextlib.ExitStack() as locks:
        for k in sorted(subjects):
            locks.enter_context(heads.kernel_lock(data_dir, k))
        for pid in p.projects:
            _Writes.check(data_dir, 'projects/' + pid + '.json', existing=True)
        pids = set(p.projects)
        if pids:
            # the projects an earlier import claimed are settled here too, so they are locked as well
            pids |= set(heads.read(data_dir, 'projects', _IMPORT_HEAD).get('laid', {}))
        locks.enter_context(locked_projects(data_dir, pids))
        _settle_claims(data_dir, workdir, creating)
        shared = set(subjects) - set(creating)
        if shared - live_kernels(data_dir, shared) or shared & set(heads.read_all(data_dir, _IMPORT_HEAD)):
            # one that was whole when this import began was deleted, or claimed by another import
            # that was then killed, before this one held it
            raise PackError('pack_incomplete',
                            'these kernels changed while the import waited for them; try again')
        try:
            return _import_locked(data_dir, workdir, p, batch)
        except BaseException:
            with contextlib.suppress(Exception):
                _settle_claims(data_dir, workdir, creating)
            raise


def _found(top: str, name: str, memo=False, skip_names=frozenset(), skip_top=frozenset()) -> Dict[str, str]:
    """{path under ``top``: digest} of each file at or under ``top``/``name``, never following a
    symlink (a retirement erases a link, never what it names)."""
    path = os.path.join(top, *name.split('/'))
    if os.path.islink(path):
        return {}
    if os.path.isfile(path):
        return {name: _digest(_read(path))}
    return {f'{name}/{rel}': _digest(_read(file))
            for rel, file in _files_under(path, memo, skip_names, skip_top=skip_top)}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _settle_claims(data_dir, workdir, subjects):
    """End the claims that a failed or killed import left on ``subjects`` (held exclusively, their
    projects locked). A claim names each file its import lays there with the digest of its bytes.
    A kernel holding nothing else, no item and no head but the claim and an agent copy's, is half
    made and is retired whole. A project is retired when some of its files are missing and kept
    when all are there. Anything else is someone's work since the import, so it stays as it is."""
    claims = heads.read_all(data_dir, _IMPORT_HEAD)
    retired, paths, released = [], [], []
    for subject in sorted(set(subjects) & set(claims)):
        laid = claims[subject].get('laid', {})
        if subject == 'projects':
            retired.append(subject)                     # it holds nothing but this claim
            for files in laid.values():
                names = sorted({rel.split('/')[1] for rel in files})
                found = {rel: digest for name in names
                         for rel, digest in _found(data_dir, 'projects/' + name).items()}
                if found.items() <= files.items() and found.keys() != files.keys():
                    paths.extend((subject, os.path.join(data_dir, 'projects', name)) for name in names)
            continue
        found = {**_found(data_dir, subject + '.json'), **_found(data_dir, subject + '.fast.json'),
                 **_found(workdir, subject, True, _WORK_SKIP_NAMES, _WORK_SKIP_TOP)}
        if (found.items() <= laid.items()
                and set(heads.names(data_dir, subject)) <= {_IMPORT_HEAD, 'agent_copy', heads.LIFETIME}
                and not any(list_items(data_dir, kind, kernel=subject) for kind in KINDS)):
            retired.append(subject)
            paths.extend((subject, os.path.join(top, name)) for top, name in (
                (data_dir, subject + '.json'), (data_dir, subject + '.fast.json'), (workdir, subject)))
        else:
            released.append(subject)
    if released:
        with heads.updates(data_dir, [(k, _IMPORT_HEAD) for k in released]) as documents:
            for document in documents.values():
                document.clear()
    if retired:
        retire_kernels(data_dir, retired, paths=paths)


def _import_locked(data_dir: str, workdir: str, p: "_Pack", batch=None) -> dict:
    from . import copy_keys, event_keys
    from ..versions import _identity, _legacy_ids, content_id, instance_id
    incoming = p.kernels()
    fresh = _holds_no_kernel(data_dir) if batch is None else batch      # a new store (the batches below)
    alive = live_kernels(data_dir, incoming)
    added, skipped = [], []
    for kernel in incoming:
        (skipped if present(data_dir, workdir, kernel, alive) else added).append(kernel)
    if p.checked is not None and set(added) - p.checked:
        # one was present when the vet ran, and was removed before this import held it: its files were not checked
        raise PackError('pack_incomplete', 'these kernels changed while the import waited for them; try again')
    projects, skipped_projects = [], []
    for pid in sorted(p.projects):
        (skipped_projects if _project_present(data_dir, pid) else projects).append(pid)
    adding = set(added)
    refs = p.order([r for r in p.items if p.kernel_of[r] in adding and r[0] not in _SKIP_KINDS])
    requested = {}
    for kind, dname in refs:
        doc = p.items[(kind, dname)]["doc"]
        requested.setdefault(kind, set()).add(doc["id"])
        if kind == "version":
            cid = content_id(doc["id"])
            if cid:
                requested[kind].add(instance_id(cid, p.kernel_of[(kind, dname)]))
    existing = {kind: existing_ids(data_dir, kind, values) for kind, values in requested.items()}
    ids = {}
    for kind, dname in refs:
        iid = p.items[(kind, dname)]["doc"]["id"]
        if iid in existing[kind]:
            if kind == "version":
                cid = content_id(iid)
                incoming_doc = p.items[kind,dname]['doc']
                current = get(data_dir,kind,iid)
                if (current is not None and (_identity(current['meta']) != _identity(incoming_doc['meta'])
                        or cid not in _legacy_ids(incoming_doc['meta']))):
                    raise PackError('version_identity_conflict','the imported immutable version ID belongs to different bytes')
                new_id = instance_id(cid, p.kernel_of[(kind, dname)]) if cid else iid
                if new_id != iid and new_id not in existing[kind]:
                    ids[(kind, iid)] = new_id
                    existing[kind].add(new_id)
                    continue
            raise PackError("item_exists", f"item {kind}/{iid} of kernel "
                            f"{p.kernel_of[(kind, dname)]} is here already under another "
                            "kernel; nothing was imported")
    # (root, path under it, the bytes laid there) of each file the import lays, per subject
    def lay(top, rel, data):
        return top, rel, _remap_file(rel, data, ids)
    kernel_files = {kernel: [lay(data_dir, name, data) for name, data in sorted(p.artifacts.get(kernel, {}).items())]
                    + [lay(workdir, f"{kernel}/{rel}", data) for rel, data in sorted(p.work.get(kernel, {}).items())]
                    for kernel in added}
    project_files = {pid: [lay(data_dir, f"projects/{rel}", data) for rel, data in sorted(p.projects[pid].items())]
                     for pid in projects}
    for files in [*kernel_files.values(), *project_files.values()]:
        for top, rel, _data in files:
            _Writes.check(top, rel)
    created = current_clock() or time.time_ns()
    events = sorted((ref for ref in refs if ref[0] == 'event'),
        key=lambda ref: (p.kernel_of[ref], p.items[ref]['doc']['meta'].get('seq')
            if type(p.items[ref]['doc']['meta'].get('seq')) is int else 0,
            p.items[ref]['doc'].get('published_ns') or 0, p.items[ref]['doc']['id']))
    positions = {}
    if events:
        floor = event_keys.bounds(data_dir)[0] + 1
        heads.claim(data_dir,event_keys.SEQ_KERNEL)
        with heads.update(data_dir, event_keys.SEQ_KERNEL, event_keys.SEQ_HEAD) as counter:
            seq = max(counter.get('next') if type(counter.get('next')) is int else 1, floor)
            positions = {ref: seq + i for i, ref in enumerate(events)}
            counter['next'] = seq + len(events)
    records = {kernel: [] for kernel in added}
    for ref in refs:
        doc = p.items[ref]['doc']
        owner = doc.get('owner')
        meta = _remap_refs(doc['meta'], ids)
        if ref in positions:
            meta = dict(meta, seq=positions[ref])
        records[p.kernel_of[ref]].append(dict(kind=ref[0], id=ids.get((ref[0], doc['id']), doc['id']),
            meta=meta, files={name: _remap_file(name, body, ids) for name, body in p.items[ref]['files'].items()},
            kernel=doc.get('kernel'), owner=(owner['kind'], ids.get((owner['kind'], owner['id']), owner['id']))
                if owner else None, created_ns=created, role=doc.get('role', 'record')))
    # One durable boundary claims every subject before any file is laid, so a kill leaves the claims
    # that name what it half made, each file with the digest of the bytes it lays there.
    def laid(files):
        return {rel: _digest(data) for _top, rel, data in files}
    claims = {(kernel, _IMPORT_HEAD): {'laid': laid(kernel_files[kernel])} for kernel in added}
    if projects:
        claims['projects', _IMPORT_HEAD] = {'laid': {pid: laid(files) for pid, files in project_files.items()}}
    if claims:
        from . import written
        with written.importing():           # no importer makes these (serve/kernel_marks.py)
            heads.claim_many(data_dir, [subject for subject, _name in claims], documents=claims)
        flush(data_dir)
    writes = _Writes(data_dir)
    # A store that held no kernel (a new person's, which takes the starting kernels' bake, serve/starting_bake.py)
    # gets its kernels in batches, each in one flush wave and one transaction. Kernel by kernel, each wave and each
    # commit waited for the one before: 10 to 12 s for the bake's 28 kernels on a busy disk, against 1 to 2 s of CPU
    #. Every other store is laid kernel by kernel as before, so each of its kernels shows once it is whole.
    sizes = {kernel: _batch_bytes(kernel_files[kernel], records[kernel], p.heads.get(kernel, {}))
             for kernel in added} if fresh else {}
    for batch in _batches(added, sizes, fresh):
        files = [f for kernel in batch for f in kernel_files[kernel]]
        for kernel in batch:
            for top, rel, data in kernel_files[kernel]:
                writes.write(top, rel, data, kernel=kernel)
        _sync_authored(files)
        marked = [kernel for kernel in batch if any(top == workdir and rel == f'{kernel}/{copy_keys.MARKER}'
                                                    for top, rel, _data in kernel_files[kernel])]
        if marked:
            copy_keys.seed_copies(data_dir, workdir, names=marked)
        imported = {(kernel, name): _remap_refs(doc, ids) for kernel in batch
                    for name, doc in sorted(p.heads.get(kernel, {}).items()) if name not in _SKIP_HEADS}
        publish_many(data_dir, [r for kernel in batch for r in records[kernel]],
                     head_documents={**imported, **{(kernel, _IMPORT_HEAD): {} for kernel in batch}})
    every_project_file = [f for files in project_files.values() for f in files]
    for top, rel, data in every_project_file:
        writes.write(top, rel, data, kernel='projects')
    _sync_authored(every_project_file)
    if projects:
        with heads.update(data_dir, 'projects', _IMPORT_HEAD) as claim:
            claim.clear()
    flush(data_dir)
    return {"imported": len(added), "skipped": skipped, "skipped_projects": skipped_projects}


#: the most kernels, and the most bytes they write (_batch_bytes), that a new store takes in one batch (_batches),
#: after a first batch of one kernel alone: the starting kernels' bake (28 kernels, about 4.5 MB) takes two commits,
#: and a whole workspace moved into a new serve keeps each batch it committed when it is cut off or its op's budget
#: runs out, so a retry goes on from there
BATCH_KERNELS, BATCH_BYTES = 32, 16 << 20


def _batches(added: list, sizes: dict, fresh: bool) -> list:
    """The kernels ``added``, in the order they are laid, as the lists each laid in one flush wave and one
    transaction: one by one unless the store held no kernel (``fresh``), else the first kernel alone and then runs of
    at most BATCH_KERNELS kernels and BATCH_BYTES of ``sizes`` (``{kernel: _batch_bytes}``), or one kernel where a
    kernel alone is more. The first kernel goes alone so that an import whose batch outlasts its op's budget still
    commits one kernel, and its retry, into a store that then holds a kernel, goes on kernel
    by kernel."""
    if not fresh:
        return [[kernel] for kernel in added]
    out, size = [], 0
    for kernel in added:
        if len(out) < 2 or len(out[-1]) >= BATCH_KERNELS or size + sizes[kernel] > BATCH_BYTES:
            out.append([])
            size = 0
        out[-1].append(kernel)
        size += sizes[kernel]
    return out


#: what a batch counts for each file it lays and each row it writes on top of their bytes (_batch_bytes): each file is
#: one fsync of it and of its folder, and each row is part of the commit, so a kernel of many small items is no
#: cheaper than a few large ones
WRITE_BYTES = 4 << 10


def _batch_bytes(files, records, head_documents) -> int:
    """What one kernel's import writes in its batch: its files, its items as the store counts a stored item
    (items.logical_size: its document, with its metadata, owner, stamps and files' manifest, and its files), and its
    heads' documents as the store keeps them, with WRITE_BYTES more for each file and each row."""
    now = time.time_ns()

    def stored(r):
        owner = r['owner'] and {'kind': r['owner'][0], 'id': r['owner'][1]}
        document = _item_document(r['kind'], r['id'], r['meta'], r['kernel'], owner, r['created_ns'], now, r['role'])
        document['files'] = {name: len(body) for name, body in r['files'].items()}
        return logical_size(document)
    writes = len(files) + len(records) + sum(len(r['files']) for r in records) + len(head_documents)
    return (sum(len(data) for _top, _rel, data in files) + sum(stored(r) for r in records)
            + sum(len(database.encode(doc).encode()) for doc in head_documents.values()) + WRITE_BYTES * writes)


def _holds_no_kernel(data_dir: str) -> bool:
    """Whether the data dir holds no kernel, as a new store holds none: the kernels table (heads.kernels) less the
    reserved names, one query, so an import into a big store costs no more (kernels() reads every item)."""
    reserved = _reserved()
    return not any(_KERNEL.fullmatch(n) and n.lower() not in reserved for n in heads.kernels(data_dir))


def _split(name):
    iid,at,nonce = name.partition('@')
    try:
        check_id(iid)
    except ItemError:
        return None
    return (iid,nonce) if at and re.fullmatch('[0-9a-f]{32}',nonce) else None


def _sync_authored(files):
    from . import sync_files
    directories = set()
    paths = []
    for top,rel,_body in files:
        target = os.path.join(top,rel)
        paths.append(target)
        directory = os.path.dirname(target)
        while True:
            directories.add(directory)
            if directory == top:
                break
            directory = os.path.dirname(directory)
    sync_files(paths,directories)
