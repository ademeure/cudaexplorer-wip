"""The import bundle (``lineinfo-split/import-bundle@1``): build and validate.

A bundle carries one DSL-built cubin to KernelScope with the Python files its line table names,
the DSL's IR stages and the launch metadata (docs/IMPORT_BINARY.md §3). The capture client builds
with :func:`write_bundle`; the serve checks with :func:`validate_bundle` / :func:`unpack_bundle`
before reading a byte. Standard library only (the client must install anywhere). Refusals are
:class:`BundleError` with a stable ``code``.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import struct
import tarfile
import tempfile
import zlib
from typing import Any, Iterable, Iterator, Mapping

SCHEMA = "lineinfo-split/import-bundle@1"

# caps: 64 MiB is far past any real cubin
MAX_CUBIN_BYTES = 64 << 20
MAX_SOURCES = 256                      # a CUDA megakernel's line table names 150; MAX_TOTAL_BYTES bounds them all
MAX_SOURCE_BYTES = 2 << 20
MAX_LIBRARY_FILES = 64
MAX_LIBRARY_BYTES = 4 << 20            # all library files together
MAX_IR_STAGES = 16
MAX_IR_BYTES = 16 << 20
MAX_PTX_BYTES = 16 << 20
MAX_LAUNCH_BYTES = 1 << 20
MAX_MANIFEST_BYTES = 1 << 20
MAX_TOTAL_BYTES = 128 << 20
#: launch content files (``launch/<n>.bin``, import-launch@1 §8.2): one per buffer, 1 MiB total
MAX_LAUNCH_CONTENT_FILES = 64
MAX_FILES = (1 + 1 + 1 + 1 + MAX_SOURCES + MAX_LIBRARY_FILES + MAX_IR_STAGES
             + MAX_LAUNCH_CONTENT_FILES)
#: the most directories, and the most files, one line program's header may list. The reader holds
#: each entry while it reads the unit, and an entry can take one byte of the cubin, so without it a
#: hostile 64 MiB .debug_line would hold gigabytes in the worker that checks a person's import.
MAX_LINE_TABLE_ENTRIES = 1 << 16
#: the most path text one line section's file tables may spell out: each directory joined to each file name, and
#: each DWARF 5 name read from .debug_line_str. Real tables come to well under 1 MiB, while a hostile one can join a
#: long directory to many files, or name one long string from many entries, and so hold gigabytes under the entry
#: cap alone.
MAX_LINE_TABLE_PATH_BYTES = 16 << 20
#: the longest LEB128 number a line program may hold. A 64-bit value takes 10 bytes, and each further byte costs the
#: reader time in the length so far, so a long run of them could hold a worker for hours.
MAX_LEB128_BYTES = 16
#: the section names one cubin's header table may spell out, as a multiple of the cubin's size. Names may share a
#: tail in the name table, so their total can pass the table's size, but a hostile table names one long string from
#: many headers.
MAX_SECTION_NAME_SHARE = 4
#: Real sm_100 cubins let .nv.merc copies name the same bytes as the original sections.
MAX_SECTION_BYTES_SHARE = 4

#: largest ``.tar.gz`` POSTed inline to ``/api/import_binary`` (bigger goes in chunks): 6 MB is
#: 8 MB of base64, under the serve's and gateway's 8 MiB body cap (docs/IMPORT_BINARY.md §5)
INLINE_MAX_BYTES = 6_000_000

DSLS = ("triton", "cutedsl", "cutile", "other")
DIALECTS = ("mlir", "llvm", "tileir", "ptx", "text")
PARAM_KINDS = ("ptr", "scalar", "struct", "tensormap", "bytes")

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_ARCH_RE = re.compile(r"^sm_[0-9]{2,3}[af]?$")
_SUBJECT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,159}$")
_STAGE_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_FILE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")   # one path component

_SOURCE_DIR, _LIBRARY_DIR, _IR_DIR = "sources", "library", "ir"
_FIXED = {"cubin": "kernel.cubin", "ptx": "kernel.ptx", "launch": "launch.json"}


class BundleError(ValueError):
    """A bundle the importer refuses. ``code`` is stable; tests match on it."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# the manifest's closed shape
_TOP_REQUIRED = {"schema", "subject", "producer", "arch", "cubin", "kernels", "sources"}
_TOP_OPTIONAL = {"ptx", "library", "ir", "launch"}
_PRODUCER_REQUIRED = {"dsl", "version"}
_PRODUCER_OPTIONAL = {"capture", "host", "captured_at", "options", "env"}
_FILEREF_KEYS = {"path", "sha256"}
_SOURCE_KEYS = {"path", "origin", "sha256"}
_LIBRARY_KEYS = {"path", "origin", "display", "sha256"}
_IR_KEYS = {"stage", "dialect", "path", "sha256"}
_KERNEL_REQUIRED = {"symbol"}
_KERNEL_OPTIONAL = {"name", "block", "cluster", "smem_static", "smem_dynamic",
                    "params"}
_PARAM_REQUIRED = {"kind"}
_PARAM_OPTIONAL = {"name", "elem", "hidden", "bytes", "offset", "buffer_bytes",
                   "fields"}
_FIELD_REQUIRED = {"offset", "kind"}
_FIELD_OPTIONAL = {"name", "bytes"}


def _keys(where: str, obj: Any, required: set, optional: set = frozenset()) -> None:
    if not isinstance(obj, dict):
        raise BundleError("bad_type", f"{where} must be an object")
    unknown = sorted(set(obj) - required - set(optional))
    if unknown:
        raise BundleError("unknown_key", f"{where} has unknown key(s) {unknown}")
    missing = sorted(required - set(obj))
    if missing:
        raise BundleError("missing_key", f"{where} lacks required key(s) {missing}")


def _str(where: str, v: Any, *, empty: bool = False) -> str:
    if not isinstance(v, str) or (not empty and not v):
        raise BundleError("bad_type", f"{where} must be a non-empty string")
    return v


def _int(where: str, v: Any, *, lo: int = 0, hi: int = 1 << 40,
         none: bool = False) -> None:
    if v is None and none:
        return
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise BundleError("bad_type", f"{where} must be an integer in [{lo}, {hi}]")


def _dim3(where: str, v: Any) -> None:
    if v is None:
        return
    if not isinstance(v, list) or len(v) != 3:
        raise BundleError("bad_type", f"{where} must be [x, y, z] or null")
    for i, d in enumerate(v):
        _int(f"{where}[{i}]", d, lo=1, hi=1 << 31)


def _rel_path(where: str, p: Any, top: str | None) -> str:
    p = _str(where, p)
    if "\\" in p or "\0" in p or p.startswith("/") or posixpath.normpath(p) != p:
        raise BundleError("path_escape", f"{where} {p!r} is not a plain relative path")
    parts = p.split("/")
    if any(c in ("", ".", "..") or not _FILE_RE.match(c) for c in parts):
        raise BundleError("path_escape", f"{where} {p!r} has a bad path component")
    if top is not None and (len(parts) < 2 or parts[0] != top):
        raise BundleError("bad_path", f"{where} {p!r} must live under {top}/")
    return p


def _display(where: str, p: Any) -> str:
    p = _str(where, p)
    if ("\\" in p or "\0" in p or p.startswith("/") or posixpath.normpath(p) != p
            or any(c in ("", ".", "..") for c in p.split("/"))):
        raise BundleError("path_escape", f"{where} {p!r} is not a plain relative path")
    return p


def check_manifest(m: Any) -> dict:
    _keys("bundle.json", m, _TOP_REQUIRED, _TOP_OPTIONAL)
    if m["schema"] != SCHEMA:
        raise BundleError("bad_schema", f"schema is {m['schema']!r}, expected {SCHEMA!r}")
    if not isinstance(m["subject"], str) or not _SUBJECT_RE.match(m["subject"]):
        raise BundleError("bad_subject", f"subject {m['subject']!r} must match "
                          f"{_SUBJECT_RE.pattern}")
    if not isinstance(m["arch"], str) or not _ARCH_RE.match(m["arch"]):
        raise BundleError("bad_arch", f"arch {m['arch']!r} must look like sm_100a")

    p = m["producer"]
    _keys("producer", p, _PRODUCER_REQUIRED, _PRODUCER_OPTIONAL)
    if p["dsl"] not in DSLS:
        raise BundleError("bad_dsl", f"producer.dsl {p['dsl']!r} is not one of {list(DSLS)}")
    _str("producer.version", p["version"])
    for k in ("capture", "host", "captured_at"):
        if k in p:
            _str(f"producer.{k}", p[k])
    if "options" in p and not isinstance(p["options"], dict):
        raise BundleError("bad_type", "producer.options must be an object")
    if "env" in p:
        if not isinstance(p["env"], dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in p["env"].items()):
            raise BundleError("bad_type", "producer.env must map strings to strings")

    paths: set[str] = set()

    def fileref(where: str, ref: Any, keys: set, fixed: str | None,
                top: str | None) -> str:
        _keys(where, ref, keys)
        path = _rel_path(f"{where}.path", ref["path"], top)
        if fixed is not None and path != fixed:
            raise BundleError("bad_path", f"{where}.path must be {fixed!r}")
        if not isinstance(ref["sha256"], str) or not _SHA_RE.match(ref["sha256"]):
            raise BundleError("bad_sha", f"{where}.sha256 must be 64 lowercase hex digits")
        if path in paths:
            raise BundleError("duplicate_path", f"{where}.path {path!r} is listed twice")
        paths.add(path)
        return path

    fileref("cubin", m["cubin"], _FILEREF_KEYS, _FIXED["cubin"], None)
    if "ptx" in m:
        fileref("ptx", m["ptx"], _FILEREF_KEYS, _FIXED["ptx"], None)
    if "launch" in m:
        fileref("launch", m["launch"], _FILEREF_KEYS, _FIXED["launch"], None)

    origins: set[str] = set()

    def origin(where: str, o: Any) -> None:
        o = _str(where, o)
        if "\0" in o:
            raise BundleError("bad_origin", f"{where} {o!r} must be a path "
                              "exactly as the line table spells it")
        if o in origins:
            raise BundleError("duplicate_origin", f"{where} {o!r} is shipped twice")
        origins.add(o)

    if not isinstance(m["sources"], list):
        raise BundleError("bad_type", "sources must be a list")
    if len(m["sources"]) > MAX_SOURCES:
        raise BundleError("too_many_files", f"{len(m['sources'])} sources > {MAX_SOURCES}")
    for i, s in enumerate(m["sources"]):
        fileref(f"sources[{i}]", s, _SOURCE_KEYS, None, _SOURCE_DIR)
        origin(f"sources[{i}].origin", s["origin"])

    lib = m.get("library", [])
    if not isinstance(lib, list):
        raise BundleError("bad_type", "library must be a list")
    if len(lib) > MAX_LIBRARY_FILES:
        raise BundleError("too_many_files", f"{len(lib)} library files > {MAX_LIBRARY_FILES}")
    displays: set[str] = set()
    for i, s in enumerate(lib):
        fileref(f"library[{i}]", s, _LIBRARY_KEYS, None, _LIBRARY_DIR)
        origin(f"library[{i}].origin", s["origin"])
        d = _display(f"library[{i}].display", s["display"])
        if d in displays:
            raise BundleError("duplicate_display", f"library[{i}].display {d!r} is used twice")
        displays.add(d)

    ir = m.get("ir", [])
    if not isinstance(ir, list):
        raise BundleError("bad_type", "ir must be a list")
    if len(ir) > MAX_IR_STAGES:
        raise BundleError("too_many_files", f"{len(ir)} IR stages > {MAX_IR_STAGES}")
    stages: set[str] = set()
    for i, s in enumerate(ir):
        fileref(f"ir[{i}]", s, _IR_KEYS, None, _IR_DIR)
        if not isinstance(s["stage"], str) or not _STAGE_RE.match(s["stage"]):
            raise BundleError("bad_stage", f"ir[{i}].stage {s['stage']!r} must match "
                              f"{_STAGE_RE.pattern}")
        if s["stage"] in stages:
            raise BundleError("duplicate_stage", f"ir[{i}].stage {s['stage']!r} is used twice")
        stages.add(s["stage"])
        if s["dialect"] not in DIALECTS:
            raise BundleError("bad_dialect", f"ir[{i}].dialect {s['dialect']!r} is not "
                              f"one of {list(DIALECTS)}")

    ks = m["kernels"]
    if not isinstance(ks, list) or not ks:
        raise BundleError("bad_type", "kernels must be a non-empty list")
    syms: set[str] = set()
    for i, k in enumerate(ks):
        w = f"kernels[{i}]"
        _keys(w, k, _KERNEL_REQUIRED, _KERNEL_OPTIONAL)
        sym = _str(f"{w}.symbol", k["symbol"])
        if sym in syms:
            raise BundleError("duplicate_kernel", f"{w}.symbol {sym!r} is listed twice")
        syms.add(sym)
        if "name" in k:
            _str(f"{w}.name", k["name"])
        _dim3(f"{w}.block", k.get("block"))
        _dim3(f"{w}.cluster", k.get("cluster"))
        for f in ("smem_static", "smem_dynamic"):
            _int(f"{w}.{f}", k.get(f), hi=1 << 30, none=True)
        if "params" in k:
            if not isinstance(k["params"], list):
                raise BundleError("bad_type", f"{w}.params must be a list")
            for j, prm in enumerate(k["params"]):
                _param(f"{w}.params[{j}]", prm)
    return m


def _param(where: str, prm: Any) -> None:
    _keys(where, prm, _PARAM_REQUIRED, _PARAM_OPTIONAL)
    if prm["kind"] not in PARAM_KINDS:
        raise BundleError("bad_param", f"{where}.kind {prm['kind']!r} is not one of "
                          f"{list(PARAM_KINDS)}")
    for k in ("name", "elem"):
        if k in prm:
            _str(f"{where}.{k}", prm[k])
    if "hidden" in prm and not isinstance(prm["hidden"], bool):
        raise BundleError("bad_type", f"{where}.hidden must be true or false")
    for k in ("bytes", "offset", "buffer_bytes"):
        if k in prm:
            _int(f"{where}.{k}", prm[k], hi=1 << 40)
    if "fields" in prm:
        if prm["kind"] != "struct" or not isinstance(prm["fields"], list):
            raise BundleError("bad_param", f"{where}.fields is only for kind struct, as a list")
        for n, f in enumerate(prm["fields"]):
            fw = f"{where}.fields[{n}]"
            _keys(fw, f, _FIELD_REQUIRED, _FIELD_OPTIONAL)
            _int(f"{fw}.offset", f["offset"], hi=1 << 20)
            _str(f"{fw}.kind", f["kind"])
            if "name" in f:
                _str(f"{fw}.name", f["name"])
            if "bytes" in f:
                _int(f"{fw}.bytes", f["bytes"], hi=1 << 20)


# reading a bundle's files safely
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _read_dir(root: str) -> dict[str, bytes]:
    if os.path.islink(root):
        raise BundleError("symlink", f"bundle directory {root!r} is a symlink")
    if not (_O_NOFOLLOW and _O_DIRECTORY) or os.open not in os.supports_dir_fd:
        return _read_dir_paths(root)          # no dir fds here (Windows)
    try:
        fd = os.open(root, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)
    except OSError as e:
        raise BundleError("symlink" if os.path.islink(root) else "missing_file",
                          f"bundle directory {root!r} cannot be opened safely: {e}") from None
    try:
        return read_dir_fd(fd)
    finally:
        os.close(fd)


def read_dir_fd(dirfd: int) -> dict[str, bytes]:
    """All files of the bundle directory open as ``dirfd``, each opened relative to its parent's
    descriptor without following links, so no path part can be swapped for a symlink mid-read."""
    import stat as _stat
    files: dict[str, bytes] = {}
    state = {"total": 0}

    def walk(fd: int, prefix: str) -> None:
        with os.scandir(fd) as it:
            names = sorted(e.name for e in it)
        for name in names:
            rel = prefix + name
            try:
                st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except OSError as e:
                raise BundleError("bad_member", f"{rel!r} cannot be read: {e}") from None
            if _stat.S_ISLNK(st.st_mode):
                raise BundleError("symlink", f"{rel!r} is a symlink")
            if _stat.S_ISDIR(st.st_mode):
                try:
                    sub = os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW, dir_fd=fd)
                except OSError as e:
                    raise BundleError("symlink", f"{rel!r} cannot be opened safely: {e}") from None
                try:
                    walk(sub, rel + "/")
                finally:
                    os.close(sub)
                continue
            if not _stat.S_ISREG(st.st_mode):
                raise BundleError("bad_member", f"{rel!r} is not a regular file")
            if len(files) >= MAX_FILES:
                raise BundleError("too_many_files", f"more than {MAX_FILES} files")
            state["total"] += st.st_size
            if state["total"] > MAX_TOTAL_BYTES:
                raise BundleError("too_big", f"bundle is over {MAX_TOTAL_BYTES} bytes")
            try:   # O_NOFOLLOW: a file swapped for a link after the stat is refused
                ffd = os.open(name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=fd)
            except OSError as e:
                raise BundleError("symlink", f"{rel!r} cannot be opened safely: {e}") from None
            with os.fdopen(ffd, "rb") as fh:
                if not _stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                    raise BundleError("bad_member", f"{rel!r} is not a regular file")
                data = fh.read(st.st_size + 1)
            if len(data) != st.st_size:
                raise BundleError("bad_member", f"{rel!r} changed while it was read")
            files[rel] = data

    walk(dirfd, "")
    return files


def _read_dir_paths(root: str) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in sorted(dirnames + filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            st = os.lstat(full)
            if os.path.islink(full):
                raise BundleError("symlink", f"{rel!r} is a symlink")
            if name in dirnames:
                continue
            if not os.path.isfile(full):
                raise BundleError("bad_member", f"{rel!r} is not a regular file")
            if len(files) >= MAX_FILES:
                raise BundleError("too_many_files", f"more than {MAX_FILES} files")
            total += st.st_size
            if total > MAX_TOTAL_BYTES:
                raise BundleError("too_big", f"bundle is over {MAX_TOTAL_BYTES} bytes")
            with open(full, "rb") as fh:
                data = fh.read(st.st_size + 1)
            if len(data) != st.st_size:
                raise BundleError("bad_member", f"{rel!r} changed while it was read")
            files[rel] = data
    return files


def _gunzip(data: bytes) -> bytes:
    cap = MAX_TOTAL_BYTES + (1 << 20)          # the files plus tar headers
    out = bytearray()
    while data:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            out += d.decompress(data, cap + 1 - len(out))
        except zlib.error as e:
            raise BundleError("bad_archive", f"not a readable tar.gz: {e}") from None
        if len(out) > cap:
            raise BundleError("too_big", f"the archive expands past {cap} bytes")
        if not d.eof:
            raise BundleError("bad_archive", "the gzip stream is truncated")
        data = d.unused_data                   # a further gzip member, if any
    return bytes(out)


def _read_tar(data: bytes) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    total = members = 0
    if data[:2] == b"\x1f\x8b":
        data = _gunzip(data)
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
            for mem in tf:
                # directories too: tarfile keeps every member it reads, and a bundle's few folders never come near
                members += 1
                if members > 2 * MAX_FILES:
                    raise BundleError("too_many_files", f"more than {2 * MAX_FILES} archive members")
                name = mem.name
                while name.startswith("./"):
                    name = name[2:]
                if mem.issym() or mem.islnk():
                    raise BundleError("symlink", f"{mem.name!r} is a link")
                if mem.isdir():
                    if name not in ("", "."):
                        _rel_path(f"member {mem.name!r}", name.rstrip("/"), None)
                    continue
                if not mem.isfile():
                    raise BundleError("bad_member", f"{mem.name!r} is not a regular file")
                _rel_path(f"member {mem.name!r}", name, None)
                if name in files:
                    raise BundleError("duplicate_path", f"{name!r} appears twice in the archive")
                if len(files) >= MAX_FILES:
                    raise BundleError("too_many_files", f"more than {MAX_FILES} files")
                total += mem.size
                if total > MAX_TOTAL_BYTES:
                    raise BundleError("too_big", f"bundle is over {MAX_TOTAL_BYTES} bytes")
                fh = tf.extractfile(mem)
                files[name] = fh.read(mem.size + 1)
                if len(files[name]) != mem.size:
                    raise BundleError("bad_member", f"{name!r} size does not match its header")
    except (tarfile.TarError, EOFError, gzip.BadGzipFile, OSError) as e:
        raise BundleError("bad_archive", f"not a readable tar.gz: {e}") from None
    return files


def read_bundle_files(src: str | os.PathLike | bytes) -> dict[str, bytes]:
    if isinstance(src, (bytes, bytearray, memoryview)):
        return _read_tar(bytes(src))
    path = os.fspath(src)
    if os.path.isdir(path):
        return _read_dir(path)
    if os.path.islink(path):
        raise BundleError("symlink", f"{path!r} is a symlink")
    if not os.path.isfile(path):
        raise BundleError("missing_file", f"no bundle at {path!r}")
    if os.path.getsize(path) > MAX_TOTAL_BYTES:
        raise BundleError("too_big", f"{path!r} is over {MAX_TOTAL_BYTES} bytes")
    with open(path, "rb") as fh:
        return _read_tar(fh.read())


# validation
class Bundle:
    """A validated bundle: its manifest and every file's bytes."""

    def __init__(self, manifest: dict, files: dict[str, bytes]):
        self.manifest = manifest
        self.files = files

    @property
    def cubin(self) -> bytes:
        return self.files[self.manifest["cubin"]["path"]]

    @property
    def digest(self) -> str:
        return bundle_digest(self.manifest)

    def text(self, path: str) -> str:
        return self.files[path].decode("utf-8")

    def sources_by_origin(self) -> dict[str, str]:
        out = {}
        for s in self.manifest["sources"] + self.manifest.get("library", []):
            out[s["origin"]] = self.text(s["path"])
        return out


def bundle_digest(manifest: Mapping) -> str:
    """sha256 of the canonical manifest, which names every file's sha."""
    return sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode())


def _no_dup_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise BundleError("bad_manifest", f"bundle.json repeats the key {k!r}")
        out[k] = v
    return out


def _no_constant(name):
    raise BundleError("bad_manifest", f"bundle.json uses {name}, which is not JSON")


def validate_bundle(src: str | os.PathLike | bytes | Mapping[str, bytes], *,
                    check_line_table: bool = True) -> Bundle:
    """Validate a bundle (dir, ``.tar.gz`` path or bytes, or a ``{path: bytes}`` map) -> the
    :class:`Bundle`, else :class:`BundleError`. Checks closed keys and types, every listed file
    present with its sha256 and nothing else, no escapes or links, size caps, UTF-8 text, a real
    ELF whose SM matches ``arch``, and (``check_line_table``) every ``.debug_line`` file shipped."""
    files = dict(src) if isinstance(src, Mapping) else read_bundle_files(src)
    raw = files.get("bundle.json")
    if raw is None:
        raise BundleError("missing_manifest", "the bundle has no bundle.json")
    if len(raw) > MAX_MANIFEST_BYTES:
        raise BundleError("too_big", f"bundle.json is over {MAX_MANIFEST_BYTES} bytes")
    try:
        m = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup_keys,
                       parse_constant=_no_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BundleError("bad_manifest", f"bundle.json is not JSON: {e}") from None
    check_manifest(m)

    listed: dict[str, tuple[str, str, int]] = {}   # path -> (where, sha, cap)
    listed[m["cubin"]["path"]] = ("cubin", m["cubin"]["sha256"], MAX_CUBIN_BYTES)
    if "ptx" in m:
        listed[m["ptx"]["path"]] = ("ptx", m["ptx"]["sha256"], MAX_PTX_BYTES)
    if "launch" in m:
        listed[m["launch"]["path"]] = ("launch", m["launch"]["sha256"], MAX_LAUNCH_BYTES)
    for i, s in enumerate(m["sources"]):
        listed[s["path"]] = (f"sources[{i}]", s["sha256"], MAX_SOURCE_BYTES)
    for i, s in enumerate(m.get("library", [])):
        listed[s["path"]] = (f"library[{i}]", s["sha256"], MAX_LIBRARY_BYTES)
    for i, s in enumerate(m.get("ir", [])):
        listed[s["path"]] = (f"ir[{i}]", s["sha256"], MAX_IR_BYTES)

    launch_content: dict[str, bytes] = {}
    launch = None
    if "launch" in m:
        # launch_schema checks the record's own content files (docs §8.3)
        from . import launch_schema as LS
        raw_launch = files.get(m["launch"]["path"])
        if raw_launch is not None and len(raw_launch) <= MAX_LAUNCH_BYTES:
            try:
                launch = json.loads(raw_launch.decode("utf-8"), object_pairs_hook=_no_dup_keys,
                                    parse_constant=_no_constant)
            except (UnicodeDecodeError, ValueError) as e:
                raise BundleError("bad_launch", f"launch.json is not JSON: {e}") from None
            if not isinstance(launch, dict):
                raise BundleError("bad_launch", "launch.json is not a JSON object")
            LS.check_record(launch)          # its shape first: content names come from it
            names = LS.content_paths(launch)
            if len(names) > MAX_LAUNCH_CONTENT_FILES:
                raise BundleError("too_many_files", f"launch.json names {len(names)} content "
                                  f"files > {MAX_LAUNCH_CONTENT_FILES}")
            for path in names:
                if path in listed or path == "bundle.json":
                    raise BundleError("duplicate_path", f"launch content {path!r} is also "
                                      "another bundle file")
                if path in files:
                    launch_content[path] = files[path]
    extra = sorted(set(files) - set(listed) - set(launch_content) - {"bundle.json"})
    if extra:
        raise BundleError("unlisted_file", f"file(s) not named by bundle.json: {extra}")
    lib_total = 0
    for path, (where, want, cap) in listed.items():
        if path not in files:
            raise BundleError("missing_file", f"{where} names {path!r}, which the bundle lacks")
        data = files[path]
        if len(data) > cap:
            raise BundleError("too_big", f"{where} {path!r} is {len(data)} bytes > {cap}")
        if where.startswith("library"):
            lib_total += len(data)
        got = sha256(data)
        if got != want:
            raise BundleError("sha_mismatch", f"{where} {path!r} has sha256 {got}, "
                              f"bundle.json says {want}")
        if where != "cubin":
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                raise BundleError("not_text", f"{where} {path!r} is not UTF-8 text") from None
    if lib_total > MAX_LIBRARY_BYTES:
        raise BundleError("too_big", f"library files total {lib_total} bytes > "
                          f"{MAX_LIBRARY_BYTES}")
    cubin = files[m["cubin"]["path"]]
    if launch is not None:
        # POST /api/import_launch's validator: the launch must be of this cubin (§8.3, §8.4)
        from . import launch_schema as LS
        LS.validate_launch(launch, launch_content, cubin=cubin)
    named = line_table_files(cubin)
    _embedded_text_capped(cubin)
    sm = elf_arch(cubin)
    want = int(re.match(r"sm_([0-9]+)", m["arch"]).group(1))
    if sm != want:
        raise BundleError("arch_mismatch", f"bundle.json says {m['arch']}, the cubin is "
                          f"for sm_{sm}")
    if check_line_table:
        shipped = {s["origin"] for s in m["sources"]}
        shipped |= {s["origin"] for s in m.get("library", [])}
        missing = sorted(named - shipped)
        if missing:
            raise BundleError("missing_source", "the cubin's line table names file(s) "
                              f"the bundle does not ship: {missing}")
    return Bundle(m, files)


def unpack_bundle(src: str | os.PathLike | bytes, dest: str) -> Bundle:
    """Validate, then write the files under the new directory ``dest`` (nothing on failure)."""
    b = validate_bundle(src)
    _write_tree(dest, b.files)
    return b


# the cubin's sections and line table (ELF + DWARF .debug_line, stdlib only)
#: one ``Elf64_Shdr``, its name decoded (latin-1) in place of the offset into the name table
Section = collections.namedtuple("Section", "name type flags addr offset size link info "
                                            "addralign entsize")


def section_headers(elf: bytes) -> list[Section]:
    """Return every :class:`Section` of a 64-bit little-endian cubin in index order.

    The reader refuses with ``bad_cubin`` when the header table, a name or a section's bytes lie
    outside the file. A NOBITS section has no file bytes to check. Even if the name table is
    NOBITS, every name must still lie inside the file.

    Sections may share bytes. The sum of all non-NOBITS section sizes may be at most
    ``MAX_SECTION_BYTES_SHARE`` times the file size. The total length of the section names may
    be at most ``MAX_SECTION_NAME_SHARE`` times the file size. These limits bound how much each
    reader copies. This package has its own section walker because it uses only the standard
    library and cannot import ``rsi_core.elf_sections``."""
    if elf[:4] != b"\x7fELF" or len(elf) < 0x40:
        raise BundleError("bad_cubin", "the cubin is not an ELF file")
    if elf[4] != 2 or elf[5] != 1:
        raise BundleError("bad_cubin", "the cubin is not a 64-bit little-endian ELF")
    shoff, = struct.unpack_from("<Q", elf, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
    if shentsize < 64 or shstrndx >= shnum or shoff + shnum * shentsize > len(elf):
        raise BundleError("bad_cubin", "the cubin's section table is truncated")
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize)
            for i in range(shnum)]
    # a name table that runs past the file is refused below as a section past the file
    stroff, strsize = hdrs[shstrndx][4], hdrs[shstrndx][5]
    out = []
    names = held = 0           # the bytes of the names, and of the sections' contents, so far
    for h in hdrs:
        end = elf.find(b"\0", stroff + h[0], stroff + strsize)
        if end < 0:
            raise BundleError("bad_cubin", "a section name lies outside the section name table")
        names += end - (stroff + h[0])
        if names > MAX_SECTION_NAME_SHARE * len(elf):
            raise BundleError("bad_cubin", "the cubin's section names come to more than "
                              f"{MAX_SECTION_NAME_SHARE} times its size")
        sec = Section(elf[stroff + h[0]: end].decode("latin-1"), *h[1:])
        if sec.type != 8:                                     # SHT_NOBITS has no file bytes
            if sec.offset + sec.size > len(elf):
                raise BundleError("bad_cubin", f"section {sec.name!r} runs past the file")
            # Count shared bytes once for each section that names them because readers copy each section.
            held += sec.size
            if held > MAX_SECTION_BYTES_SHARE * len(elf):
                raise BundleError("bad_cubin", "the cubin's sections name more than "
                                  f"{MAX_SECTION_BYTES_SHARE} times its bytes")
        out.append(sec)
    return out


def elf_sections(elf: bytes) -> dict[str, bytes]:
    """``{section name: bytes}`` of a 64-bit LE cubin (NOBITS left out); ``bad_cubin`` otherwise.
    The serve reads ``.nv_debug_ptx_txt``, ``.nv.info`` and ``.nv.tileir.*`` through this."""
    return {s.name: elf[s.offset: s.offset + s.size] for s in section_headers(elf) if s.type != 8}


def _embedded_text_capped(cubin: bytes) -> None:
    """Refuse a cubin whose embedded PTX or Tile IR is over the cap a bundle's own PTX or IR file meets
    (``too_big``). The serve reads them line by line (import_artifact.embedded_ptx, embedded_tileir),
    and the PTX's records are NUL-separated, so a section of 64 MiB of NULs would be 64 million lines."""
    for s in section_headers(cubin):
        cap = (MAX_PTX_BYTES if s.name == ".nv_debug_ptx_txt" else
               MAX_IR_BYTES if s.name.startswith(".nv.tileir.debug_txt") else None)
        if cap is not None and s.type != 8 and s.size > cap:
            raise BundleError("too_big", f"the cubin's {s.name} section is over {cap} bytes")


def elf_arch(elf: bytes) -> int:
    if elf[:4] != b"\x7fELF" or len(elf) < 0x40:
        raise BundleError("bad_cubin", "the cubin is not an ELF file")
    flags, = struct.unpack_from("<I", elf, 0x30)
    abiver = elf[8]
    # CUDA >= 12.8 (ABI version 8+) keeps the SM in bits 8..15; older in 0..7
    return (flags >> 8) & 0xFF if abiver >= 8 else flags & 0xFF


def _uleb(b: bytes, i: int) -> tuple[int, int]:
    v = shift = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << shift
        shift += 7
        if not c & 0x80:
            return v, i
        if shift >= 7 * MAX_LEB128_BYTES:
            raise ValueError(f"a LEB128 number runs past {MAX_LEB128_BYTES} bytes")


def _sleb(b: bytes, i: int) -> tuple[int, int]:
    v, j = _uleb(b, i)
    return (v - (1 << 7 * (j - i)) if b[j - 1] & 0x40 else v), j


def _cstr(b: bytes, i: int, end: int | None = None) -> tuple[str, int]:
    """The NUL-terminated string at ``i``, ending before ``end`` (ValueError otherwise), and the offset past it."""
    j = b.index(b"\0", i) if end is None else b.index(b"\0", i, end)
    return b[i:j].decode("utf-8", "replace"), j + 1


def line_table_files(cubin: bytes) -> set[str]:
    """:func:`_line_table_files`, with any malformation a ``bad_cubin`` :class:`BundleError`."""
    try:
        return _line_table_files(cubin)
    except BundleError:
        raise
    except (IndexError, ValueError, struct.error, UnicodeDecodeError) as e:
        raise BundleError("bad_cubin", f"the cubin's ELF or .debug_line is malformed: "
                          f"{type(e).__name__}: {e}") from None


def _line_table_files(cubin: bytes) -> set[str]:
    """Every file the line program selects, spelled as ``nvdisasm -g`` prints it (dir joined to
    name). cuTile's ``.nv.tileir.debug_line`` is not read: it names the shipped Tile IR text."""
    secs = elf_sections(cubin)
    if not secs.get(".debug_line"):
        return set()
    named: set[str] = set()
    for seq, _addr, fi, _line in line_program(secs, ".debug_line"):
        if not (0 <= fi < len(seq["files"]) and seq["files"][fi]):
            raise BundleError("bad_cubin", f".debug_line selects file {fi}, "
                              "which its file table lacks")
        named.add(seq["files"][fi])
    return named


#: the LEB128 operand count of each standard opcode 1-12 (DWARF 5 §6.2.5.2)
_STD_ARGS = (0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1)


def line_program(secs: Mapping[str, bytes], name: str) -> Iterator[tuple[dict, int, int, int]]:
    """Every row of the DWARF 2-5 line section ``secs[name]`` (32- or 64-bit), in order, as
    ``(seq, address, file index, line)``, decoded as it is read so a caller keeps only what it
    needs.

    ``seq`` is one dict per sequence: ``files``, the unit's file table with each directory joined
    to its name as ``nvdisasm -g`` prints it (index 0 is None before DWARF 5);
    ``set_address_at``, the section offset of the sequence's last DW_LNE_set_address operand (a
    relocation there names the function) or None; and ``end``, the address of its
    DW_LNE_end_sequence row, which is its last row. A unit's rows after its last end_sequence
    form a last sequence without ``end``. ``set_address_at`` and ``end`` are final once the
    sequence's last row is out. The serve reads cuTile's ``.nv.tileir.debug_line`` through this
    too. A malformed section raises ValueError, IndexError or struct.error. That includes a
    version outside 2-5, a unit past the section, line_range 0, an extended opcode of length 0,
    a standard opcode whose operand count in the header is not DWARF's, a LEB128 number longer than
    MAX_LEB128_BYTES, a DW_LNE_set_address operand over 8 bytes, a header or a directory or file
    table that runs past where the header says it ends, and, as a BundleError (a ValueError), a
    header listing more than MAX_LINE_TABLE_ENTRIES directories or files, or file tables that spell
    out more than MAX_LINE_TABLE_PATH_BYTES of paths. So each unit's header is read within its own
    bytes, once, and the reader's work stays in proportion to the section."""
    dl = secs[name]
    strtabs = {0x1F: secs.get(".debug_line_str", b""), 0x0E: secs.get(".debug_str", b"")}
    paths = 0                  # the path text the file tables spell out so far (_paths_capped)
    off = 0
    while off < len(dl):
        unit_len, = struct.unpack_from("<I", dl, off)
        p = off + 4
        if unit_len == 0xFFFFFFFF:
            unit_len, = struct.unpack_from("<Q", dl, p)
            p += 8
            osz = 8
        else:
            osz = 4
        end = p + unit_len
        if end > len(dl):
            raise ValueError("line program runs past its section")
        version, = struct.unpack_from("<H", dl, p)
        if not 2 <= version <= 5:
            raise ValueError("line program version %d is not supported" % version)
        p += 4 if version >= 5 else 2  # DWARF 5 adds address_size, segment_selector_size
        hdr_len = struct.unpack_from("<Q" if osz == 8 else "<I", dl, p)[0]
        p += osz
        prog = p + hdr_len
        if prog > end:
            raise ValueError("a line program header runs past its unit")
        min_inst = dl[p]
        p += 2 if version >= 4 else 1  # DWARF 4 adds maximum_operations_per_instruction
        line_base, line_range, opcode_base = struct.unpack_from("<xbBB", dl, p)
        if not line_range:
            raise ValueError("the line program's line_range is 0")
        p += 4
        std_lens = dl[p: p + opcode_base - 1]
        p += opcode_base - 1
        if version < 5:
            # each string ends inside the header (_cstr), so a table never reads on into the next unit
            dirs = [""]
            while dl[p]:
                d, p = _cstr(dl, p, prog)
                dirs.append(d)
                _entries_capped(len(dirs) - 1)
            p += 1
            files = [None]             # DWARF < 5 file numbers start at 1
            while dl[p]:
                _entries_capped(len(files))
                fname, p = _cstr(dl, p, prog)
                di, p = _uleb(dl, p)
                _, p = _uleb(dl, p)
                _, p = _uleb(dl, p)
                if p > prog:
                    raise ValueError("a line program's file table runs past its header")
                d = dirs[di] if di < len(dirs) else ""
                paths = _paths_capped(paths + len(d) + 1 + len(fname))
                files.append(_join(d, fname))
        else:
            dirs, p, paths = _v5_entries(dl, p, osz, strtabs, paths, prog)
            ents, p, paths = _v5_entries(dl, p, osz, strtabs, paths, prog)
            if not all(isinstance(e.get(1, ""), str) and isinstance(e.get(2, 0), int)
                       for e in dirs + ents):
                raise BundleError("bad_cubin", "a DWARF 5 line table path is not a string "
                                  "or its directory index is not a number")
            dirs = [d.get(1, "") for d in dirs]
            files = []
            for e in ents:
                d = dirs[e.get(2, 0)] if e.get(2, 0) < len(dirs) else ""
                paths = _paths_capped(paths + len(d) + 1 + len(e.get(1, "")))
                files.append(_join(d, e.get(1, "")))
        # the file register starts at 1 in every DWARF version (DWARF 5 table 6.4)
        p, addr, file, line, seq = prog, 0, 1, 1, {"files": files, "set_address_at": None}
        while p < end:
            op = dl[p]
            p += 1
            if op >= opcode_base:                  # special opcode: a row
                adj = op - opcode_base
                addr += adj // line_range * min_inst
                line += line_base + adj % line_range
                yield seq, addr, file, line
            elif op == 0:                          # extended
                n, p = _uleb(dl, p)
                if not n:
                    raise ValueError("a line program extended opcode has length 0")
                if dl[p] == 1:                     # DW_LNE_end_sequence: its row ends the sequence
                    seq["end"] = addr
                    yield seq, addr, file, line
                    addr, file, line, seq = 0, 1, 1, {"files": files, "set_address_at": None}
                elif dl[p] == 2:                   # DW_LNE_set_address
                    # a cubin's addresses are 8 bytes: a longer one would make every later row's sum a huge number
                    if n > 9:
                        raise ValueError("a DW_LNE_set_address operand is longer than 8 bytes")
                    seq["set_address_at"] = p + 1
                    addr = int.from_bytes(dl[p + 1:p + n], "little")
                p += n
            elif op == 1:                          # DW_LNS_copy
                yield seq, addr, file, line
            elif op == 2:                          # advance_pc
                v, p = _uleb(dl, p)
                addr += v * min_inst
            elif op == 3:                          # advance_line
                v, p = _sleb(dl, p)
                line += v
            elif op == 4:                          # set_file
                file, p = _uleb(dl, p)
            elif op == 9:                          # fixed_advance_pc (uhalf)
                addr += struct.unpack_from("<H", dl, p)[0]
                p += 2
            else:                                  # the other standard opcodes: skip operands
                if op == 8:                        # const_add_pc
                    addr += (255 - opcode_base) // line_range * min_inst
                n = std_lens[op - 1]
                if op <= len(_STD_ARGS) and n != _STD_ARGS[op - 1]:
                    raise ValueError(f"line program standard opcode {op} has {n} operands, "
                                     f"not DWARF's {_STD_ARGS[op - 1]}")
                for _ in range(n):
                    _, p = _uleb(dl, p)
        off = end


def _join(d: str, name: str) -> str:
    if not d or name.startswith("/"):
        return name
    return d.rstrip("/") + "/" + name


_FORM_SIZES = {0x0B: 1, 0x05: 2, 0x06: 4, 0x07: 8, 0x1E: 16}   # data1/2/4/8/16


def _entries_capped(count: int) -> None:
    """Refuse a line program header that lists more than MAX_LINE_TABLE_ENTRIES directories or files."""
    if count > MAX_LINE_TABLE_ENTRIES:
        raise BundleError("bad_cubin", f"a .debug_line header lists more than {MAX_LINE_TABLE_ENTRIES} "
                          "directories or files")


def _paths_capped(total: int) -> int:
    """``total``, the path text a line section's file tables spell out so far; ``bad_cubin`` past
    MAX_LINE_TABLE_PATH_BYTES."""
    if total > MAX_LINE_TABLE_PATH_BYTES:
        raise BundleError("bad_cubin", f"a .debug_line's file tables spell out more than "
                          f"{MAX_LINE_TABLE_PATH_BYTES} bytes of paths")
    return total


#: the DWARF 5 entry contents the reader keeps: DW_LNCT_path and DW_LNCT_directory_index
_KEPT_CONTENT = (1, 2)


def _v5_entries(b: bytes, p: int, osz: int, strtabs: dict, paths: int, end: int):
    """A DWARF 5 directory or file table at ``p`` -> ``(entries, the offset past it, paths)``, where
    each entry keeps only its path and directory index (_KEPT_CONTENT), and ``paths`` counts on the
    text each kept string from a string section adds (_paths_capped). The table must end by ``end``,
    where its header does."""
    fmt_count = b[p]
    p += 1
    fmt = []
    for _ in range(fmt_count):
        ct, p = _uleb(b, p)
        form, p = _uleb(b, p)
        fmt.append((ct, form))
    count, p = _uleb(b, p)
    if count > end - p or (count and not fmt):
        raise BundleError("bad_cubin", "a DWARF 5 line table entry count runs past its header")
    _entries_capped(count)
    out = []
    for _ in range(count):
        ent = {}
        for ct, form in fmt:
            kept = ct in _KEPT_CONTENT
            if form == 0x08:                                   # DW_FORM_string
                v, p = _cstr(b, p, end)
            elif form in (0x1F, 0x0E):                         # line_strp / strp
                o = struct.unpack_from("<Q" if osz == 8 else "<I", b, p)[0]
                p += osz
                v = None
                if kept:
                    tab = strtabs[form]
                    # many entries may name one string, so each copy counts
                    paths = _paths_capped(paths + tab.index(b"\0", o) - o)
                    v = _cstr(tab, o)[0]
            elif form == 0x0F:                                 # udata
                v, p = _uleb(b, p)
            elif form in _FORM_SIZES:
                n = _FORM_SIZES[form]
                v = int.from_bytes(b[p:p + n], "little")
                p += n
            elif form == 0x09:                                 # block
                n, p = _uleb(b, p)
                v, p = (b[p:p + n] if kept else None), p + n
            else:
                raise BundleError("bad_cubin", f"DWARF 5 line table form {form:#x} "
                                  "is not supported")
            if p > end:
                raise ValueError("a DWARF 5 line table runs past its header")
            if kept:
                ent[ct] = v
        out.append(ent)
    return out, p, paths


# building
# the CUDA toolkit's headers, which nvcc reads from <toolkit>/targets/<platform>/include
TOOLKIT_INCLUDE = re.compile(r"/targets/[^/]+/include/")


def library_display_path(origin: str) -> str:
    """``.../site-packages/triton/language/core.py`` -> ``triton/language/core.py``, and a CUDA
    toolkit header ``.../targets/x86_64-linux/include/crt/math_functions.hpp`` ->
    ``crt/math_functions.hpp``; anywhere else the caller must pass the display path."""
    parts = origin.split("/")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in ("site-packages", "dist-packages") and i + 1 < len(parts):
            return "/".join(parts[i + 1:])
    if m := TOOLKIT_INCLUDE.search(origin):
        return origin[m.end():]
    raise BundleError("bad_origin", f"library file {origin!r} is not under a site-packages "
                      "directory or the CUDA toolkit's include directory; give its display path")


def _ext(name: str, default: str) -> str:
    m = re.search(r"\.([A-Za-z0-9]{1,8})$", name)
    return m.group(1) if m else default


_IR_EXT = {"mlir": "mlir", "llvm": "ll", "tileir": "mlir", "ptx": "ptx", "text": "txt"}


def make_bundle_files(*, cubin: bytes, arch: str, subject: str, producer: Mapping,
                      kernels: Iterable[Mapping], sources: Mapping[str, str],
                      library: Mapping[str, str | tuple[str, str]] | None = None,
                      ptx: str | None = None,
                      ir: Iterable[tuple[str, str, str]] = (),
                      launch: Mapping | None = None,
                      launch_files: Mapping[str, bytes] | None = None) -> dict[str, bytes]:
    """The validated bundle as ``{path: bytes}`` with ``bundle.json``. ``sources``: ``{origin:
    text}``; ``library``: ``{origin: text}`` or ``{origin: (display, text)}`` (display defaults
    to the part after ``site-packages/``); ``ir``: ``[(stage, dialect, text)]`` in pipeline
    order; ``launch``: an import-launch@1 record with its ``launch_files``."""
    files: dict[str, bytes] = {"kernel.cubin": bytes(cubin)}
    m: dict[str, Any] = {
        "schema": SCHEMA, "subject": subject, "producer": dict(producer),
        "arch": arch, "cubin": {"path": "kernel.cubin", "sha256": sha256(cubin)},
    }
    if ptx is not None:
        files["kernel.ptx"] = ptx.encode()
        m["ptx"] = {"path": "kernel.ptx", "sha256": sha256(files["kernel.ptx"])}
    m["kernels"] = [dict(k) for k in kernels]
    m["sources"] = []
    for n, (origin, text) in enumerate(sources.items()):
        path = f"{_SOURCE_DIR}/{n}.{_ext(origin, 'py')}"
        files[path] = text.encode()
        m["sources"].append({"path": path, "origin": origin, "sha256": sha256(files[path])})
    if library:
        m["library"] = []
        for n, (origin, v) in enumerate(library.items()):
            display, text = v if isinstance(v, tuple) else (library_display_path(origin), v)
            path = f"{_LIBRARY_DIR}/{n}.{_ext(origin, 'py')}"
            files[path] = text.encode()
            m["library"].append({"path": path, "origin": origin, "display": display,
                                 "sha256": sha256(files[path])})
    ir = list(ir)
    if ir:
        m["ir"] = []
        for n, (stage, dialect, text) in enumerate(ir):
            path = f"{_IR_DIR}/{n}.{stage}.{_IR_EXT.get(dialect, 'txt')}"
            files[path] = text.encode()
            m["ir"].append({"stage": stage, "dialect": dialect, "path": path,
                            "sha256": sha256(files[path])})
    if launch is not None:
        files["launch.json"] = (json.dumps(launch, indent=1, sort_keys=True) + "\n").encode()
        m["launch"] = {"path": "launch.json", "sha256": sha256(files["launch.json"])}
        for path, data in (launch_files or {}).items():
            files[path] = bytes(data)
    files["bundle.json"] = (json.dumps(m, indent=1) + "\n").encode()
    validate_bundle(files)
    return files


def write_bundle(out: str, files: Mapping[str, bytes] | None = None, **kw) -> str:
    """Write a bundle atomically (temp + rename): a directory, or ``.tar.gz`` by suffix. Pass
    ``files`` or :func:`make_bundle_files`'s keywords; ``out`` must not exist. Returns ``out``."""
    if files is None:
        files = make_bundle_files(**kw)
    else:
        validate_bundle(files)
    if os.path.lexists(out):
        raise FileExistsError(out)
    if out.endswith(".tar.gz"):
        data = tar_bytes(files)
        d = os.path.dirname(os.path.abspath(out))
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".bundle-", suffix=".partial")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(tmp, out)          # fails if out appeared meanwhile
            except FileExistsError:
                raise
            except OSError:                # a file system without hard links, such as a USB drive's
                _write_new(out, data)
        finally:
            os.unlink(tmp)
    else:
        _write_tree(out, files)
    return out


def _write_new(out: str, data: bytes) -> None:
    """Write ``out``, which must not exist yet, and remove it again when the write fails, so no cut-off file stays."""
    fh = open(out, "xb", opener=lambda path, flags: os.open(path, flags, 0o600))   # the person's alone, as mkstemp's
    try:
        with fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        os.unlink(out)
        raise


def _write_tree(dest: str, files: Mapping[str, bytes]) -> None:
    parent = os.path.dirname(os.path.abspath(dest))
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=parent, prefix=".bundle-", suffix=".partial")
    try:
        for rel, data in files.items():
            full = os.path.join(tmp, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "wb") as fh:
                fh.write(data)
        os.rename(tmp, dest)           # fails if dest exists and is non-empty
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def tar_bytes(files: Mapping[str, bytes]) -> bytes:
    """A deterministic ``.tar.gz`` (sorted, mtime 0, no owner)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for rel in sorted(files):
            info = tarfile.TarInfo(rel)
            info.size = len(files[rel])
            info.mode = 0o644
            info.mtime = 0
            tf.addfile(info, io.BytesIO(files[rel]))
    return gzip.compress(raw.getvalue(), mtime=0)
