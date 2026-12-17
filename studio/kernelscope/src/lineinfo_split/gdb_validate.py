"""Kernel discovery: the ``__global__`` kernels a CUDA source defines, by libclang (the module
name is historical: its cuda-gdb register-map check was removed on 2026-09-23)."""
from __future__ import annotations

import collections
import hashlib
import os
import threading
import time
from typing import List, Optional, Tuple


def list_kernel_defs(source_path: str,
                     includes: Optional[List[str]] = None, *,
                     templates: bool = False, defines: Optional[List[str]] = None
                     ) -> List[Tuple[str, Optional[str]]]:
    """``(kernel, defining file)`` per ``__global__`` definition the TU reaches (``templates``:
    the templates instead, which only launch as named instantiations). The walk sees through
    includes, so a header-defined kernel maps to its header (/api/trace instruments only the
    parsed file); pass the artifact's include dirs and defines, or libclang silently reports
    only the main file's kernels, and none its build's defines enable."""
    from . import cuda_shim, disk_memo, entries
    src = open(source_path).read()
    if not entries._AST_UNCACHEABLE_SRC.search(src):
        # an include-free TU: reuse the entry catalog's memoised parse (a re-trace once
        # re-parsed for 310-370 ms)
        incs = list(includes or [])
        root = os.path.realpath(os.path.dirname(os.path.abspath(
            source_path)))
        dkey = _plain_disk_key(source_path, src, incs, root, defines, templates)
        res = None
        if dkey is not None:
            res = entries.list_global_entries(source_path, includes=incs, defines=defines,
                                              memo_only=True, src=src)
            if res is None:
                kept = _kept_plain(dkey)
                if kept is not None:
                    return kept
        computed = res is None
        started = time.time_ns() - entries._CLOSURE_SETTLE_NS
        system: list = []
        if computed:
            # the text the key was made from, never a second read a save may have changed
            res = entries.list_global_entries(source_path, includes=incs, defines=defines,
                                              src=src, system_out=system)
        out = [(e["name"], os.path.join(root, e["file"]))
               for e in res["entries"] if bool(e["is_template"]) == templates]
        # kept on disk only as the entry catalog kept it in process, its closure by content (the
        # shim's headers), and with the names the key read unmoved by the parse
        if computed and dkey is not None \
                and entries.list_global_entries(source_path, includes=incs, defines=defines,
                                                memo_only=True, src=src) is not None \
                and _plain_disk_key(source_path, src, incs, root, defines, templates) == dkey \
                and _libclang_loaded(dkey[-1]):
            deps = _closure_by_content(res.get("deps"), started)
            trees = None
            if deps is not None and system and all(st is not None for _r, _p, st in system):
                trees = disk_memo.system_trees(
                    [p for _r, p, _st in system],
                    _system_search_dirs(cuda_shim.clang_args(incs)), started)
            if trees is not None:
                disk_memo.put("kernel_defs_plain", dkey, [out, deps, system, trees])
        return out
    return _list_kernel_defs_parsed(source_path, src, includes,
                                    templates=templates, defines=defines)


def _kept_plain(dkey: tuple) -> Optional[List[Tuple[str, Optional[str]]]]:
    """An include-free TU's answer from the disk tier while its closure has the bytes it had, as
    the entry catalog's memo checks a hit (``_depfile_fresh``), every system header it read is the
    file it was, and the system trees it searched stand as they did, else None."""
    from . import disk_memo, entries
    kept = disk_memo.get("kernel_defs_plain", dkey, disk_memo.MAX_AGE_S)
    try:
        out = [(str(n), f if f is None else str(f)) for n, f in kept[0]]
        deps = [(str(p), str(sha)) for p, sha in kept[1]]
        system = [(str(raw), str(real), disk_memo.tupled(st)) for raw, real, st in kept[2]]
        trees = kept[3]
    except (TypeError, ValueError, IndexError):
        return None
    if not (entries._depfile_fresh(deps) and _system_holds(system)):
        return None
    return out if disk_memo.system_trees_hold(trees) else None


def _system_search_dirs(args: List[str]) -> List[str]:
    """The system directories a parse with ``args`` searches by name: each ``-isystem``, any other
    search directory under the system prefixes, and libclang's resource headers. The rest of its
    search on Linux (gcc's C++ headers, the target's) lies under ``disk_memo.SYSTEM_DIRS``."""
    from .clang_setup import _lib_major_version, _resource_dir_for, _search_path_args, configure
    from .parse_inputs import SKIP_PREFIXES
    out = [path for option, path in _search_path_args(args)
           if option == "-isystem" or (option != "-include"
                                       and os.path.realpath(path).startswith(SKIP_PREFIXES))]
    try:
        lib = configure()
        res = _resource_dir_for(_lib_major_version(lib), lib)
    except Exception:  # noqa: BLE001 — no resource directory to name
        res = None
    if res:
        out.append(os.path.join(res, "include"))
    return out


def _system_holds(system: list) -> bool:
    """Every system header a parse read still resolves to the file it did, with its identity and
    times: a toolkit or gcc header replaced or edited under the same path turns the answer stale."""
    for raw, real, st in system:
        try:
            if os.path.realpath(raw) != real or _file_stamp(real) != st:
                return False
        except (OSError, ValueError):
            return False
    return True


def _closure_by_content(paths, started: int) -> Optional[list]:
    """``[(path, sha256)]`` of the files besides the source a parse read, or None when one does not
    read or was written at or after ``started`` (the bytes may not be the ones it parsed)."""
    from . import entries
    out = []
    for p in paths or []:
        sha = entries._sha_file(p)
        if sha is None or entries._written_since(p, started):
            return None
        out.append((p, sha))
    return out


def _plain_disk_key(source_path: str, src: str, includes: List[str], root: str,
                    defines: Optional[List[str]], templates: bool) -> Optional[tuple]:
    """The disk name of an include-free TU's answer: what the entry catalog's include-free memo is
    keyed by (the source's bytes, its search dirs and their names, the shim's arguments and the
    build's defines), and libclang's file. None when that memo would not keep it, or outside a
    disk scope."""
    from . import cuda_shim, disk_memo, entries, parse_inputs
    from .clang_setup import defines_to_flags
    if disk_memo._SCOPE.get() is None or not entries._ast_cache_enabled() \
            or parse_inputs.cache_bypassed():
        return None
    scan = entries._scan_text(src.encode())
    if entries._UNREADABLE.search(scan) or entries._AST_UNCACHEABLE_SCAN.search(scan):
        return None
    walked = set()
    names = entries._names_fingerprint(list(includes) + [root], walked)
    shim = cuda_shim.clang_args() + defines_to_flags(defines)
    lib = _libclang_id()
    if names is None or lib is None:
        return None
    # which file the source is, as the entry catalog's memo keys it, and None where that memo keeps
    # nothing (the listing left its directory out): a spelling alone served a retargeted link's old
    # file
    ident = entries._main_identity(source_path, walked)
    if ident is None:
        return None
    return (ident, hashlib.sha256(src.encode()).hexdigest(),
            tuple(os.path.realpath(d) for d in includes), root, tuple(shim), names,
            bool(templates), _search_dirs_id(shim), lib)


def _search_dirs_id(args: List[str]) -> tuple:
    """Each directory the shim's arguments search, system ones included, by identity and time: the
    entry catalog's closure leaves out files under them (a toolkit or a gcc header), and a package
    upgrade replaces them, which moves their directory's time."""
    from .clang_setup import _search_path_args
    out = []
    for option, path in _search_path_args(args):
        if option == "-include":
            continue
        try:
            real = os.path.realpath(path)
            st = os.stat(real)
            out.append((path, real, st.st_dev, st.st_ino, st.st_mtime_ns))
        except OSError:
            out.append((path, None))
    return tuple(out)


# A walk of a TU with includes, reused while everything its answer rests on holds (_defs_stamp).
# The page-open launch_spec read re-walked the megakernel each time (0.65-0.9 s, holding the lane).
_DEFS_MEMO: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_DEFS_MEMO_MAX = 8
_DEFS_LOCK = threading.Lock()


def _list_kernel_defs_parsed(source_path: str, src: str,
                             includes: Optional[List[str]], *,
                             templates: bool = False, defines: Optional[List[str]] = None
                             ) -> List[Tuple[str, Optional[str]]]:
    """:func:`list_kernel_defs` by a libclang walk of the whole TU, memoised as above."""
    from . import cuda_shim, disk_memo, entries, parse_inputs
    from .clang_setup import _parse_cache_max, get_index
    from .splitter import is_global_fn, safe_kind
    args = cuda_shim.clang_args(includes, defines=defines)
    # where a quoted include of the source looks first: the directory its path names, resolved as
    # written (abspath would fold a '..' across a link), and its target's; the stamp lists both
    main_dirs = [os.path.dirname(os.path.join(os.getcwd(), source_path)),
                 os.path.dirname(os.path.realpath(source_path))]
    raw = src.encode("utf-8", "surrogatepass")
    key = None
    # the include-free tier's admission (_plain_disk_key): no key holds a clock macro's value
    if _parse_cache_max() > 0 and not parse_inputs.cache_bypassed() \
            and not entries._UNREADABLE.search(entries._scan_text(raw)):
        # the source as the entry catalog's memo keys it, so two spellings of one path through a
        # link are two entries
        ident = entries._main_identity(source_path, {os.path.realpath(d) for d in main_dirs})
        if ident is not None:
            key = (ident, hashlib.sha256(raw).hexdigest(), tuple(args), templates)
    if key is not None:
        with _DEFS_LOCK:
            hit = _DEFS_MEMO.get(key)
        # an answer read from the disk tier ages from when it was computed, here too
        if hit is not None and disk_memo.fresh(hit[2]) and _defs_stamp_holds(hit[1]):
            return list(hit[0])
    dkey = _parsed_disk_key(key)
    if dkey is not None:
        kept, written_ns = disk_memo.get_dated("kernel_defs", dkey, disk_memo.MAX_AGE_S)
        try:
            out, stamp = tuple(tuple(x) for x in kept[0]), disk_memo.tupled(kept[1])
            held = _defs_stamp_holds(stamp) and disk_memo.system_trees_hold(kept[2])
        except (TypeError, ValueError, IndexError):
            held = False
        if held:
            with _DEFS_LOCK:
                _DEFS_MEMO[key] = (out, stamp, written_ns)
                _DEFS_MEMO.move_to_end(key)
                while len(_DEFS_MEMO) > _DEFS_MEMO_MAX:
                    _DEFS_MEMO.popitem(last=False)
            return list(out)
    t0_ns = time.time_ns()
    tu = get_index().parse(source_path, args=args,
                           unsaved_files=[(source_path, src)])
    out: List[Tuple[str, Optional[str]]] = []
    kind = "FUNCTION_TEMPLATE" if templates else "FUNCTION_DECL"
    for c in tu.cursor.walk_preorder():
        # __global__ only: the artifact's -I exposes every header helper, unlaunchable
        if (safe_kind(c) == kind and c.is_definition() and is_global_fn(c)
                and "void" in c.result_type.spelling):
            f = c.location.file
            out.append((c.spelling, str(f.name) if f is not None else None))
    stamp = _defs_stamp(tu, args, main_dirs, t0_ns) if key is not None else None
    if stamp is not None:
        with _DEFS_LOCK:
            _DEFS_MEMO[key] = (tuple(out), stamp, None)
            _DEFS_MEMO.move_to_end(key)
            while len(_DEFS_MEMO) > _DEFS_MEMO_MAX:
                _DEFS_MEMO.popitem(last=False)
        if dkey is not None and _libclang_loaded(dkey[-1]):
            from .parse_inputs import SKIP_PREFIXES
            trees = disk_memo.system_trees(
                [real for _raw, real, _st in stamp[0] if real.startswith(SKIP_PREFIXES)],
                _system_search_dirs(args), t0_ns - _DEFS_SETTLE_NS)
            if trees is not None:
                disk_memo.put("kernel_defs", dkey, [out, stamp, trees])
    return out


def _parsed_disk_key(key: Optional[tuple]) -> Optional[tuple]:
    """The disk name of a walk the in-process memo keys by ``key``, with libclang's file; an entry
    is used only while its stamp holds, as a memo hit is. None outside a disk scope."""
    from . import disk_memo
    if key is None or disk_memo._SCOPE.get() is None:
        return None
    lib = _libclang_id()
    return None if lib is None else key + (lib,)


def _libclang_id() -> Optional[tuple]:
    """The libclang file a parse here loads, by identity (``disk_memo.tool_id``), without loading
    it; None when there is none. An entry is read under it, since a hit runs no parse."""
    from . import disk_memo
    from .clang_setup import configure
    try:
        return disk_memo.tool_id(configure())
    except Exception:  # noqa: BLE001 — no libclang: nothing is kept
        return None


def _libclang_loaded(lib: Optional[tuple]) -> bool:
    """Is the libclang this process parsed with the file ``lib`` names? A library replaced after
    the process loaded it keeps answering from the old one, so its answers are not written under
    the new file's name. /proc/self/maps names the file each mapping came from by device and
    inode."""
    if not lib:
        return False
    real, dev, ino = lib[0], lib[1], lib[2]
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].rstrip("\n") == real:
                    major, minor = (int(x, 16) for x in parts[3].split(":"))
                    if int(parts[4]) == ino and os.makedev(major, minor) == dev:
                        return True
    except (OSError, ValueError):
        return False
    return False


# A file or directory changed this close to the parse's start, or after it, may not be what the
# parse read, so the walk is not kept (timestamps are coarser than the clock).
_DEFS_SETTLE_NS = 1_000_000_000
# Paths a stamp may name, counting directories: past it the walk is not kept, so a hit's check
# stays bounded.
_DEFS_NAMES_MAX = 2048
# Text that makes a parse depend on a file that may not exist yet.
_DEFS_PROBES = (b"__has_include", b"__has_embed", b"#embed")


def _file_stamp(path: str) -> tuple:
    from .statkey import from_stat
    return from_stat(os.stat(path))


def _defs_stamp(tu, args: List[str], main_dirs: List[str], t0_ns: int) -> Optional[tuple]:
    """What a walk's answer rests on, or None when it cannot be kept.

    Each included file as clang spelled it, the file it resolved to and that file's stat (a
    retargeted directory link moves the resolution, and any write moves the ctime), system headers
    too. The names in every non-system directory an include search reads: the -I dirs, the
    source's (``main_dirs``) and each including file's (a new file there can shadow a header). Not
    kept: a parse that missed a header or probed for one (``__has_include``), since it may appear,
    and one whose files or directories changed around the parse."""
    from .clang_setup import _MISSING_INCLUDE_RE, _include_dirs, cindex
    from .parse_inputs import SKIP_PREFIXES
    settled = t0_ns - _DEFS_SETTLE_NS
    try:
        for d in tu.diagnostics:
            if d.severity >= cindex.Diagnostic.Error and _MISSING_INCLUDE_RE.match(d.spelling):
                return None
        links, dirs, seen = [], list(main_dirs), set()
        for inc in tu.get_includes():
            # clang's own spelling: a lexical normpath would fold '..' across a link wrongly
            raw = str(inc.include)
            if raw in seen:
                continue
            seen.add(raw)
            real = os.path.realpath(raw)
            st = _file_stamp(real)
            links.append((raw, real, st))
            if real.startswith(SKIP_PREFIXES):
                continue
            if st[3] >= settled:
                return None
            with open(real, "rb") as f:
                text = f.read()
            if any(p in text for p in _DEFS_PROBES):
                return None
            if os.path.dirname(raw) not in dirs:
                dirs.append(os.path.dirname(raw))
    except (OSError, ValueError, UnicodeError):
        return None
    dirs = _include_dirs(args) + dirs
    names = _defs_names(dirs, settled)
    return None if names is None else (tuple(links), tuple(dirs), names)


def _defs_names(dirs, settled: Optional[int] = None) -> Optional[tuple]:
    """The paths (and link targets) under ``dirs``, or None when unreadable, past
    ``_DEFS_NAMES_MAX`` paths counting directories, or holding a directory changed at or after
    ``settled``."""
    names, seen = set(), set()
    stack = [os.path.realpath(d) for d in dirs]
    try:
        while stack:
            d = stack.pop()
            if d in seen or not os.path.isdir(d):
                continue
            seen.add(d)
            if settled is not None and os.stat(d).st_mtime_ns >= settled:
                return None
            with os.scandir(d) as it:
                for e in it:
                    names.add(e.path)
                    if e.is_symlink():
                        names.add(e.path + "\0" + os.readlink(e.path))
                    if e.is_dir(follow_symlinks=True):
                        stack.append(os.path.realpath(e.path))
                    if len(names) + len(seen) > _DEFS_NAMES_MAX:
                        return None
    except (OSError, ValueError):
        return None
    return tuple(sorted(names))


def _defs_stamp_holds(stamp: tuple) -> bool:
    links, dirs, names = stamp
    try:
        for raw, real, st in links:
            if os.path.realpath(raw) != real or _file_stamp(real) != st:
                return False
    except (OSError, ValueError):
        return False
    return _defs_names(list(dirs)) == names


def list_kernels(source_path: str,
                 includes: Optional[List[str]] = None) -> List[str]:
    """Names of the __global__ kernels the file defines."""
    return list(dict.fromkeys(
        n for n, _ in list_kernel_defs(source_path, includes)))
