"""Shared filesystem tree walking, symlink resolution, settle guards, and dist-info RECORD helpers.

Standard library only (Python >= 3.11). rsi_core.identity imports this module, and every unit
imports rsi_core.identity at start, so its imports at module level are no more than identity's own:
the csv module is imported only by the function that reads a RECORD file, and the classes are
typing.NamedTuple rather than dataclasses.

:func:`walk_tree` here is a general walk through opened directory descriptors, for
the harness extension cache's include trees. It is not the verifier identity's walk,
rsi_core.identity.walk_tree, whose entries, order and skip rules are pinned by its native twin in
libidwalk (core/native/idwalk) and whose Python twin walks with os.walk.
"""
from __future__ import annotations

# _csv rather than csv: built into the interpreter, so it never enters a code map, and identity's
# own work (a cold memo, a check of another process's map) loads nothing that a map made before it
# would lack
import _csv
import errno
import os
import stat
import time
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from ._import_watch import RACY_NS

__all__ = [
    "RACY_NS",
    "Sig",
    "WalkLimitError",
    "ScannedDir",
    "TreeEntry",
    "stat_sig",
    "is_settled",
    "links_settled",
    "resolve_links",
    "trace_links",
    "ancestor_chain",
    "scan_dir",
    "walk_tree",
    "parse_record_rows",
    "iter_record_paths",
    "iter_site_dists",
]

Sig = Tuple[int, int, int, int, int]
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


class WalkLimitError(OSError):
    """Raised when ``walk_tree`` exceeds ``max_entries`` or ``max_bytes``. Its ``rel`` names the
    directory (for max_entries) or the file (for max_bytes) where the limit was passed, relative to
    the walk's root."""

    rel = "."


def _limit_error(message: str, rel: str) -> WalkLimitError:
    err = WalkLimitError(message)
    err.rel = rel
    return err


class ScannedDir(NamedTuple):
    """Listing of one directory opened with ``O_DIRECTORY | O_NOFOLLOW``, in the directory's own
    order. ``st`` is the stat the listing was checked against (the caller's, or the second lstat
    that agreed with the descriptor), else the descriptor's own."""

    st: os.stat_result
    files: List[str]
    dirs: List[Tuple[str, Optional[str], Optional[Tuple[int, int]]]]
    dlinks: List[str]
    kinds: List[Tuple[str, bool]]
    raw_count: int
    proc_path: Optional[str]


class TreeEntry(NamedTuple):
    """One entry yielded by :func:`walk_tree`."""

    rel: str
    path: str
    real_dir: str
    name: str
    kind: str
    is_link: bool
    st: Optional[os.stat_result]
    lst: Optional[os.stat_result]
    target: Optional[str] = None
    real_path: Optional[str] = None
    empty: bool = False


def stat_sig(st: os.stat_result) -> Sig:
    """Return ``(dev, ino, size, mtime_ns, ctime_ns)`` for ``st``."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def is_settled(sig: Sequence[int], now_ns: Optional[int] = None, *,
               check_mtime: bool = False, racy_ns: int = RACY_NS) -> bool:
    """Whether ``sig`` is at least ``racy_ns`` older than ``now_ns``."""
    if now_ns is None:
        now_ns = time.time_ns()
    stamp = max(sig[3], sig[4]) if check_mtime else sig[4]
    return now_ns - stamp >= racy_ns


def links_settled(path: str, limit_ns: int, settled: Optional[set] = None, *,
                  seen: Optional[dict] = None) -> bool:
    """Whether no symlink prefix along ``path`` has ``ctime_ns >= limit_ns``."""
    parts = path.split(os.sep)
    for i in range(2, len(parts) + 1):
        prefix = os.sep.join(parts[:i])
        if seen is not None and prefix in seen:
            ctime = seen[prefix]
        else:
            if settled is not None and prefix in settled:
                continue
            try:
                st = os.lstat(prefix)
            except (OSError, ValueError):
                return False
            ctime = st.st_ctime_ns if stat.S_ISLNK(st.st_mode) else None
            if i < len(parts):
                if seen is not None:
                    seen[prefix] = ctime
                elif settled is not None and ctime is None:
                    settled.add(prefix)
        if ctime is not None and ctime >= limit_ns:
            return False
        if seen is None and settled is not None and i < len(parts):
            settled.add(prefix)
    return True


def _walk_components(path: str | os.PathLike[str], *, max_hops: int,
                     seen: Optional[dict], stop_on_missing: bool,
                     on_link: Optional[Callable[[str, os.stat_result], None]],
                     ) -> Tuple[str, list]:
    """Walk ``path`` component-by-component in kernel order."""
    raw = os.fspath(path)
    full = raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw)
    real, todo, hops = os.sep, full.split(os.sep)[::-1], 0
    links: list = []
    while todo:
        name = todo.pop()
        if isinstance(name, tuple):                 # the end of a link's target: where that link leads
            if seen is not None:
                seen[name[1]] = real
            continue
        if name in ("", "."):
            continue
        if name == "..":
            real = os.path.dirname(real)
            continue
        q = os.path.join(real, name)
        if seen is not None and q in seen:
            real = seen[q]
            continue
        try:
            st = os.lstat(q)
        except OSError:
            if stop_on_missing:
                links.append((q, None))
                break
            raise
        if stat.S_ISLNK(st.st_mode):
            hops += 1
            if not stop_on_missing and hops > max_hops:
                raise OSError(errno.ELOOP, "too many levels of links", full)
            # recorded before its text is read, so a link that goes between the lstat and the
            # readlink is still recorded by the lstat that saw it
            if on_link is not None:
                on_link(q, st)
            target = os.readlink(q)
            links.append((q, st, target))
            if stop_on_missing and hops > max_hops:
                break                               # a loop: the stat of the file says it is not there
            todo.append(("end", q))
            todo.extend(target.split(os.sep)[::-1])
            if target.startswith(os.sep):
                real = os.sep
            continue
        real = q
        if seen is not None:
            seen[q] = q
    return real, links


def resolve_links(path: str | os.PathLike[str], *, max_hops: int = 40,
                  seen: Optional[dict] = None,
                  on_link: Optional[Callable[[str, os.stat_result], None]] = None,
                  ) -> Tuple[str, Tuple[Tuple[str, str], ...]]:
    """Resolve ``path`` component-by-component matching kernel order.

    Returns ``(resolved_path, ((link_path, target), ...))``. ``on_link(link_path, lstat)`` is
    called for each link met, before its text is read.
    """
    real, raw_links = _walk_components(
        path, max_hops=max_hops, seen=seen, stop_on_missing=False, on_link=on_link)
    return real, tuple((q, target) for q, _st, target in raw_links)


def trace_links(path: str | os.PathLike[str], *, max_hops: int = 40) -> tuple:
    """Return ``((link, ino, ctime_ns, target), ...)`` stopping at the first missing component.

    The path is joined to the working directory whether or not it is absolute, so a working
    directory that is gone raises for every path."""
    full = os.path.join(os.getcwd(), os.fspath(path))
    _real, raw_links = _walk_components(
        full, max_hops=max_hops, seen=None, stop_on_missing=True, on_link=None)
    out = []
    for entry in raw_links:
        if len(entry) == 2:
            out.append(entry)
        else:
            q, st, target = entry
            out.append((q, st.st_ino, st.st_ctime_ns, target))
    return tuple(out)


def ancestor_chain(path: str | os.PathLike[str]) -> tuple:
    """``((path, dev, ino, link text or None), ...)`` of the absolute spelled ``path`` and of every
    directory above it up to ``/``, each by lstat and following no link. A directory on the way that
    another of the same name replaced shows in its inode, and a symlink on the way in its text."""
    out, cur = [], os.path.abspath(path)
    while True:
        st = os.lstat(cur)
        link = os.readlink(cur) if os.path.islink(cur) else None
        out.append((cur, st.st_dev, st.st_ino, link))
        up = os.path.dirname(cur)
        if up == cur:
            return tuple(out)
        cur = up


def _safe_readlink(path: str) -> Optional[str]:
    try:
        return os.readlink(path)
    except OSError:
        return None


def _safe_lstat(path: str) -> Optional[os.stat_result]:
    try:
        return os.lstat(path)
    except OSError:
        return None


def _entry_is_dir(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False


def scan_dir(real: str, st: Optional[os.stat_result] = None, *,
             skip_dir: Optional[Callable[[str, str], bool]] = None,
             skip_file: Optional[Callable[[str, str], bool]] = None,
             follow_dir_symlinks: bool = True) -> Optional[ScannedDir]:
    """List the directory at ``real`` through a descriptor opened without following a symlink, in
    the directory's own order, or None when it could not be read whole: it cannot be opened or
    listed, an entry's type cannot be read, or (given ``st``) the directory opened is not the one
    ``st`` was taken of and a second stat does not agree."""
    try:
        fd = os.open(real, _DIR_FLAGS | _CLOEXEC)
    except OSError:
        return None
    files: List[str] = []
    dirs: List[Tuple[str, Optional[str], Optional[Tuple[int, int]]]] = []
    dlinks: List[str] = []
    kinds: List[Tuple[str, bool]] = []
    raw_count = 0
    try:
        opened = os.fstat(fd)
        if st is None:
            st = opened
        elif (opened.st_dev, opened.st_ino) != (st.st_dev, st.st_ino):
            # its open mounted something there (an automount point, which a stat does not mount),
            # or another directory took its place: read on only once a second stat agrees
            st = os.lstat(real)
            if (not stat.S_ISDIR(st.st_mode)
                    or (st.st_dev, st.st_ino) != (opened.st_dev, opened.st_ino)):
                return None
        with os.scandir(fd) as it:
            for e in it:
                raw_count += 1
                path = os.path.join(real, e.name)
                link = e.is_symlink()
                # a directory symlink too, walked once; an error here (a link loop, say) means the
                # directory was not read whole
                is_dir = e.is_dir()
                if link:
                    kinds.append((path, is_dir))
                if is_dir:
                    if skip_dir is None or not skip_dir(e.name, path):
                        dirs.append((path, None, None) if link
                                    else (path, path, (st.st_dev, e.inode())))
                        if link:
                            if follow_dir_symlinks:
                                files.append(path)
                            dlinks.append(path)
                elif skip_file is None or not skip_file(e.name, real):
                    files.append(path)
        try:
            # where the directory read is now
            proc_path: Optional[str] = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            proc_path = None                        # unknown: listed, never kept
    except OSError:
        return None
    finally:
        os.close(fd)
    return ScannedDir(st, files, dirs, dlinks, kinds, raw_count, proc_path)


def _walk_non_dir(root_str: str, lst: os.stat_result, is_link: bool,
                  follow_dir_symlinks: bool, max_bytes: Optional[int]) -> Optional[TreeEntry]:
    """Handle a ``walk_tree`` root that is not a followed directory."""
    target = _safe_readlink(root_str) if is_link else None
    if is_link:
        try:
            st = os.stat(root_str)
        except OSError:
            return TreeEntry(".", root_str, os.path.dirname(root_str), os.path.basename(root_str),
                             "broken", True, None, lst, target, None, True)
    else:
        st = lst
    if stat.S_ISDIR(st.st_mode):
        if is_link and not follow_dir_symlinks:
            return TreeEntry(".", root_str, os.path.dirname(root_str), os.path.basename(root_str),
                             "dir_link", True, st, lst, target, os.path.realpath(root_str), False)
        return None
    kind = "file" if stat.S_ISREG(st.st_mode) else "special"
    if kind == "file" and max_bytes is not None and st.st_size > max_bytes:
        raise _limit_error(f"exceeded max_bytes ({max_bytes}) at .", ".")
    rpath = os.path.realpath(root_str) if is_link else root_str
    return TreeEntry(".", root_str, os.path.dirname(root_str), os.path.basename(root_str),
                     kind, is_link, st, lst, target, rpath, False)


def walk_tree(root: str | os.PathLike[str], *,
              skip_dir: Optional[Callable[[str, str], bool]] = None,
              skip_file: Optional[Callable[[str, str], bool]] = None,
              follow_dir_symlinks: bool = True,
              on_dir_check: Optional[Callable[[], None]] = None,
              on_error: Optional[Callable[[OSError, str], None]] = None,
              max_entries: Optional[int] = None,
              max_bytes: Optional[int] = None,
              dedup_dirs: bool = True,
              yield_dirs: bool = False,
              entry_counter: Optional[List[int]] = None) -> Iterator[TreeEntry]:
    """Walk ``root`` safely using ``O_DIRECTORY | O_NOFOLLOW``, ``fstat``, and ``os.scandir(fd)``.

    Each directory's own entries come first (its directory links when links are not followed, then
    its other entries, each in name order), then its subdirectories, each walked whole in name
    order, as os.walk walks top-down with its lists sorted. A directory link that is followed is
    yielded as ``dir_link`` when its turn among the subdirectories comes, right before the walk
    opens where it leads, so that its text is read next to its listing. An entry listed as a directory is
    opened as one; any other entry is classed by a stat taken after the listing, not by the
    listing's type, which may be stale, so one replaced by a directory since the listing is walked
    as a directory.

    A directory that cannot be opened or listed is left out, as os.walk leaves it, unless
    ``on_error`` is given: it is then called with the OSError and the directory's path as spelled
    under ``root``, and may raise. That includes a directory link whose target is gone by the time
    the walk opens it, and a directory listed as a real one and no longer one when it is opened
    (a file or a link took its place), which is never followed as if it were the directory listed.
    An entry that cannot be statted is yielded as ``broken`` with its link text when it is a link,
    and with ``target`` None when its text cannot be read (it is gone).

    A walk that follows directory links yields a directory whose (device, inode) repeats one of its
    ancestors' as ``cycle`` and does not walk it, since a link can make
    the walk endless. A walk that follows none can meet such a directory only through a mount (a
    bind mount of an ancestor) or a file system that reuses inode numbers, both finite, and walks it
    as os.walk did. With ``dedup_dirs`` a directory met again elsewhere is yielded as ``same``.
    This is not the verifier identity's walk (rsi_core.identity.walk_tree): see the module docstring.
    """
    root_str = os.fspath(root)
    lst = _safe_lstat(root_str)
    if lst is None:
        return
    root_is_link = stat.S_ISLNK(lst.st_mode)
    leaf = _walk_non_dir(root_str, lst, root_is_link, follow_dir_symlinks, max_bytes)
    if leaf is not None:
        yield leaf
        return

    # no place kept for a root that is a link either: it is followed where it leads when it is opened
    root_real = None if root_is_link else os.path.abspath(root_str)
    root_target = _safe_readlink(root_str) if root_is_link else None
    seen: Dict[Tuple[int, int], str] = {}
    counter = entry_counter if entry_counter is not None else [0]
    bytes_seen = 0
    # (path as spelled, path under the root, real path to open or None for a link, is a link, link text,
    #  the ancestors' identities, the real path of the directory that lists it)
    stack: List[Tuple[str, str, Optional[str], bool, Optional[str], frozenset, Optional[str]]] = [
        (root_str, ".", root_real, root_is_link, root_target, frozenset(), None)
    ]

    while stack:
        if on_dir_check is not None:
            on_dir_check()
        dir_path, rel_dir, real_dir, is_link, link_target, ancestors, parent_real = stack.pop()
        if is_link and rel_dir != ".":
            # A followed link is announced now, when its turn comes and right before it is opened, and
            # not when its parent was listed. A consumer that keys the link's text then reads it next
            # to the listing of where the link leads, with no sibling's work in between, as a walk that
            # read a link and listed it at once did.
            link_target = _safe_readlink(dir_path)
            yield TreeEntry(rel_dir, dir_path, parent_real, os.path.basename(dir_path), "dir_link",
                            True, None, None, link_target, os.path.realpath(dir_path), False)
        open_path = real_dir if real_dir is not None else os.path.realpath(dir_path)
        try:
            fd = os.open(open_path, _DIR_FLAGS | _CLOEXEC)
        except OSError as err:
            fd, error = None, err
            if follow_dir_symlinks and is_link:
                # the link may have been retargeted between its resolution and the open: once more,
                # where it leads now. A directory listed as a real one is never reopened through a
                # link that took its place, which would walk another directory's entries under the
                # name listed.
                open_path = os.path.realpath(dir_path)
                try:
                    fd = os.open(open_path, _DIR_FLAGS | _CLOEXEC)
                except OSError as err2:
                    error = err2
        if fd is None:
            if on_error is not None:
                on_error(error, dir_path)
            continue

        try:
            opened = os.fstat(fd)
        except BaseException:
            os.close(fd)
            raise
        ident = (opened.st_dev, opened.st_ino)
        repeat = ("cycle" if follow_dir_symlinks and ident in ancestors
                  else "same" if dedup_dirs and ident in seen else None)
        if repeat is not None:
            # closed before the entry is yielded, so a consumer that raises on it leaves no
            # descriptor open until the generator is collected
            os.close(fd)
            yield TreeEntry(rel_dir, dir_path, open_path, os.path.basename(dir_path), repeat,
                            is_link, None, None, link_target if repeat == "cycle" else seen[ident],
                            open_path, False)
            continue
        seen[ident] = rel_dir
        next_ancestors = ancestors | {ident}

        subdirs: List[Tuple[str, str, Optional[str], bool, Optional[str], frozenset, Optional[str]]] = []
        file_entries: List[TreeEntry] = []
        dir_link_entries: List[TreeEntry] = []
        try:
            try:
                with os.scandir(fd) as it:
                    raw_entries = list(it)
            except OSError as err:
                if on_error is not None:
                    on_error(err, dir_path)
                continue
            raw_count = len(raw_entries)
            counter[0] += raw_count
            if max_entries is not None and counter[0] > max_entries:
                raise _limit_error(f"exceeded max_entries ({max_entries}) at {rel_dir}", rel_dir)
            raw_entries.sort(key=lambda e: e.name)

            for e in raw_entries:
                name = e.name
                epath = os.path.join(dir_path, name)
                erel = name if rel_dir == "." else os.path.join(rel_dir, name)
                e_link = e.is_symlink()
                is_dir = _entry_is_dir(e)
                if not is_dir:
                    if skip_file is not None and skip_file(name, open_path):
                        continue
                    # a stat taken now through the directory's descriptor, not the listing's type:
                    # an entry replaced since the listing is classed by what it is now, as a stat of
                    # each entry would classify it
                    try:
                        lst = os.stat(name, dir_fd=fd, follow_symlinks=False)
                        e_link = stat.S_ISLNK(lst.st_mode)
                        fst = os.stat(name, dir_fd=fd) if e_link else lst
                    except OSError:
                        # its text read whatever its listed type, so an entry turned into a dangling
                        # link since the listing still says where it leads
                        file_entries.append(
                            TreeEntry(erel, epath, open_path, name, "broken",
                                      e_link, None, _safe_lstat(epath), _safe_readlink(epath), None, False))
                        continue
                    is_dir = stat.S_ISDIR(fst.st_mode)
                if is_dir:
                    if skip_dir is not None and skip_dir(name, epath):
                        continue
                    if e_link and follow_dir_symlinks:
                        # no place kept for the open and no entry yet: the link is announced and
                        # followed where it leads when its turn comes (see the top of the loop)
                        subdirs.append((epath, erel, None, True, None, next_ancestors, open_path))
                    elif e_link:
                        dir_link_entries.append(
                            TreeEntry(erel, epath, open_path, name, "dir_link", True, None, None,
                                      _safe_readlink(epath), os.path.realpath(epath), False))
                    else:
                        ereal = os.path.join(open_path, name)
                        subdirs.append((epath, erel, ereal, False, None, next_ancestors, open_path))
                    continue
                ltarget = _safe_readlink(epath) if e_link else None
                if stat.S_ISREG(fst.st_mode):
                    if max_bytes is not None:
                        bytes_seen += fst.st_size
                        if bytes_seen > max_bytes:
                            raise _limit_error(f"exceeded max_bytes ({max_bytes}) at {erel}", erel)
                    ereal = os.path.realpath(epath) if e_link else os.path.join(open_path, name)
                    file_entries.append(
                        TreeEntry(erel, epath, open_path, name, "file",
                                  e_link, fst, None, ltarget, ereal, False))
                else:
                    file_entries.append(
                        TreeEntry(erel, epath, open_path, name, "special",
                                  e_link, fst, None, ltarget, None, False))
        finally:
            os.close(fd)

        if yield_dirs:
            yield TreeEntry(rel_dir, dir_path, open_path, os.path.basename(dir_path),
                            "dir", is_link, opened, None, link_target, open_path, raw_count == 0)
        yield from dir_link_entries
        yield from file_entries
        stack.extend(reversed(subdirs))


def parse_record_rows(text: str) -> Iterator[Tuple[str, str]]:
    """Yield ``(path, hash_spec)`` pairs from ``RECORD`` CSV text, a CSV file of path, hash and size.
    A row with no quote, which is nearly every one, is split by hand, which is about three times as
    fast as the csv module; a quoted row, which few RECORDs have, goes through the built-in ``_csv``."""
    for line in text.splitlines():
        if not line:
            continue
        row = next(_csv.reader([line]), []) if '"' in line else line.rsplit(",", 2)
        if row:
            yield row[0], row[1] if len(row) > 1 else ""


def iter_record_paths(dist_info_dir: str | os.PathLike[str]) -> Iterator[Tuple[str, str]]:
    """Enumerate ``(path, hash_spec)`` entries from ``<dist_info_dir>/RECORD`` with the csv module,
    the file opened as kerneltools.workflow_pool opened it before this helper: in the locale's
    encoding with strict errors, so a RECORD that encoding cannot decode raises UnicodeDecodeError,
    and a missing one raises FileNotFoundError at the first row asked for."""
    import csv  # here, not at module level: see the module docstring

    with open(os.path.join(dist_info_dir, "RECORD"), newline="") as f:
        for row in csv.reader(f):
            if row:
                yield row[0], row[1] if len(row) > 1 else ""


def iter_site_dists(site_dir: str | os.PathLike[str]) -> Iterator[Tuple[str, str, Optional[str]]]:
    """Yield sorted ``(dist_name, kind, record_path_or_None)`` for a site-packages directory."""
    site = os.fspath(site_dir)
    for name in sorted(os.listdir(site)):
        if name.endswith(".dist-info"):
            yield name, "dist", os.path.join(site, name, "RECORD")
        elif name.endswith((".egg-info", ".egg")):
            yield name, "egg", None
