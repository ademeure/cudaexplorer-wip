"""The library headers a build's line table can cite: what each is called and where it is read.

A kernel that uses CUB, Thrust, CUTLASS or the toolkit's own headers has SASS whose inlining chain
runs through those headers. Each such header belongs to one library root, a directory this server's
compiles search:

- a shipped library's include directories, under the pin's name (``cutlass``; libraries.py);
- ``cccl``, the toolkit's CUB, Thrust and libcudacxx;
- ``toolkit``, the rest of the toolkit's include directory;
- ``host``, the C++ and C library's headers and gcc's own, the system's and a release's own
  compiler's (``host_prefixes``).

A header's label is its path below its root (``cub/block/block_scan.cuh``), which is how a source
includes it. Rows and frames name a library header by its label, never by its file name alone, so
two headers named ``mma_sm50.h`` stay two files. gcc's own directories hold a ``stdint.h`` and a
``limits.h`` as the C library's do, so their labels begin ``gcc/``. Two shipped libraries that hold
one relative path still give one label, which the build lists as ambiguous. Any other path keeps
its file name, as before.

:func:`roots` is the one list of these directories: it labels a header, and it bounds what a
``#line`` can make a serve's build size and hash (:func:`header_dirs`).

:func:`read` is the one reader of a library header's text for the page. It takes a root's name and
a label, never a path, and returns the text only while the file still has the sha256 its build
recorded. :func:`read_at` opens a header the same way for the line a compiler message names, which
no build recorded.
"""
from __future__ import annotations

import contextlib
import glob
import gzip
import hashlib
import json
import os
import shutil
import stat
from typing import Callable, Dict, List, Optional, Tuple

from rsi_core.io import atomic_write_bytes

from . import libraries, toolbox

#: the roots that are not a shipped library's, most specific first
CCCL, TOOLKIT, HOST = "cccl", "toolkit", "host"
#: what a label begins with in gcc's own include directories. gcc and the C library each ship a
#: stdint.h, stddef.h and limits.h, so gcc's is gcc/stdint.h and the C library's stays stdint.h.
GCC = "gcc/"
# Under each host compiler's prefix (the system's /usr, and a release's own gcc in conda-forge's
# layout, with its C++ and C library headers under its triple): gcc's own directories, and the C++
# and C library's. Never the prefix itself, which also holds the compiler's programs.
_GCC_DIRS = "lib/gcc/*/*/include*"
_LIBC_DIRS = ("*/include", "*/sysroot/usr/include")
_HOST_DIRS = ("/usr/include", "/usr/local/include")
#: the largest header the page is handed (CUTLASS's largest is 0.2 MB)
MAX_BYTES = 2 * 1024 * 1024

#: The prefixes of the host compiler a release runs in place of the system's. The serve layer sets
#: it (serve/tool_roots.py), because only it decides which compiler it trusts, so a process that
#: never imports the serve labels the system's host headers alone.
host_prefixes: Callable[[], List[str]] = lambda: []

_ROOTS: Dict[tuple, List[Tuple[str, str, str]]] = {}


def _dirs(paths) -> List[str]:
    """The real directories among ``paths``, each once, in order."""
    return list(dict.fromkeys(os.path.realpath(p) for p in paths if os.path.isdir(p)))


def _toolkit_includes() -> List[str]:
    """The compiling toolkit's include directories: its ``include`` and each ``targets/*/include``."""
    from . import nvtools              # local: nvtools imports this module
    nvcc = shutil.which(nvtools.tool_path("nvcc"))
    if nvcc is None:
        return []
    top = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    return _dirs([os.path.join(top, "include"), *sorted(glob.glob(os.path.join(top, "targets", "*", "include")))])


def roots() -> List[Tuple[str, str, str]]:
    """``(root name, real directory, label prefix)`` for every directory a library header is
    labelled under, the most specific first. A header's label is the prefix and its path below the
    directory. A shipped library is listed by where its pin puts it, intact or not: a label only
    names a file, and :func:`read` and the compile each check what they open."""
    try:
        pins, base = libraries.pins(), libraries.shipped_dir()
    except (OSError, ValueError):
        pins, base = {}, None
    incs, prefixes = _toolkit_includes(), ("/usr", *host_prefixes())
    key = (base, libraries.pins_path() if pins else None, tuple(incs), prefixes)
    if key not in _ROOTS:
        out: List[Tuple[str, str, str]] = []
        if base is not None:
            for name in sorted(pins):
                tree = libraries.tree_path(base, name, pins[name])
                out += [(name, os.path.realpath(os.path.join(tree, d)), "") for d in pins[name]["include"]]
        out += [(CCCL, os.path.join(i, "cccl"), "") for i in incs] + [(TOOLKIT, i, "") for i in incs]
        found = lambda *patterns: [d for p in prefixes for pat in patterns
                                   for d in sorted(glob.glob(os.path.join(p, pat)))]
        out += [(HOST, d, GCC) for d in _dirs(found(_GCC_DIRS))]
        out += [(HOST, d, "") for d in _dirs([*_HOST_DIRS, *found(*_LIBC_DIRS)])]
        _ROOTS[key] = out
    return _ROOTS[key]


def dependency_rows(deps) -> List[List[str]]:
    """``[[label, root, sha256]]``, sorted, of the dependencies ``(real path, sha256)`` under a
    library root other than ``host``: what the serve keeps of the headers a build read
    (:func:`record_deps`), so Go to Definition can open one that no frame cites
    (serve/library_ops.py). No path on disk is kept."""
    label, out = labeller(), set()
    for path, sha in deps:
        hit = label(path) if isinstance(path, str) and isinstance(sha, str) else None
        if hit is not None and hit[0] != HOST:
            out.add((hit[1], hit[0], sha))
    return [list(r) for r in sorted(out)]


#: where a kernel keeps the :func:`dependency_rows` of the build that made its version on screen,
#: gzip JSON under its work directory. The folder is hidden, so it is the serve's own state: no
#: export, share or import carries it (items.work_memo), nor a hosted studio's save
#: (studio/cloud/persist.py:_pruned), and the kernel's delete removes it with its work directory.
DEPS_FILE = os.path.join(".library_deps", "rows.json.gz")


def record_deps(workdir: str, kernel: str, rows: Optional[list]) -> None:
    """Keep ``rows`` as the library headers the build that made ``kernel``'s version on screen
    read; empty or None removes the record, for a build whose list is unknown. The same rows write
    nothing, and a record that cannot be written is removed, never left as another build's. A
    ``.library_deps`` that is a link is never written through, nor read (:func:`deps_of`)."""
    path = os.path.join(workdir, kernel, DEPS_FILE)
    if os.path.islink(os.path.dirname(path)):
        return
    data = gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0) if rows else None
    try:
        with open(path, "rb") as f:
            if data is not None and f.read() == data:
                return
    except OSError:
        if data is None:
            return
    try:
        if data is None:
            os.unlink(path)
        else:
            atomic_write_bytes(path, data, fsync=False, mkdir=True)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(path)


def deps_of(workdir: str, kernel: str) -> Optional[list]:
    """The rows :func:`record_deps` kept for ``kernel``, or None when there are none (a build
    with library headers or the memo off, a build before builds kept them, a hosted restart)."""
    path = os.path.join(workdir, kernel, DEPS_FILE)
    if os.path.islink(os.path.dirname(path)):
        return None
    try:
        with open(path, "rb") as f:
            rows = json.loads(gzip.decompress(f.read()))
    except (OSError, ValueError, EOFError):
        return None
    ok = isinstance(rows, list) and all(isinstance(r, list) and len(r) == 3 and all(isinstance(x, str) for x in r)
                                        for r in rows)
    return rows if ok else None


def header_dirs() -> List[str]:
    """Every directory of headers this server's compiles search beyond a kernel's own, as real
    paths, none inside another: what a ``#line`` may make a serve's build size and hash
    (serve/recompile_prepare._embed_roots)."""
    found = _dirs(d for _name, d, _prefix in roots())
    return [d for d in found if not any(d.startswith(o + os.sep) for o in found)]


#: Each path's label, kept for the process under the roots and the read jail it was worked out
#: with, so a rebuild that reads the same headers labels none again (a CUB build reads 822, about
#: 19 ms to label). A link under a root moved later keeps its old label until the process ends;
#: a label only names a file, and :func:`read` follows no link and checks the recorded sha256.
_LABELS: Dict[tuple, Dict[str, Optional[Tuple[str, str]]]] = {}
_LABELS_MAX = 50_000


def labeller() -> Callable[[str], Optional[Tuple[str, str]]]:
    """``path -> (root name, label)`` for a path under a library root, else None. Each path is
    resolved once per process, through the read jail's own rule (toolbox.visible_path), so a path
    the jail hides has no label."""
    known, seen = roots(), {}
    key = (tuple(known), toolbox.read_layers())
    memo = _LABELS.get(key)
    if memo is None or len(memo) > _LABELS_MAX:
        _LABELS.clear()
        memo = _LABELS[key] = {}

    def label(path: str) -> Optional[Tuple[str, str]]:
        if path not in memo:
            hit = _under_root(known, toolbox.visible_path(path, seen))
            memo[path] = None if hit is None else (hit[0], hit[2] + hit[3])
        return memo[path]
    return label


def _under_root(known, real: Optional[str]) -> Optional[Tuple[str, str, str, str]]:
    """``(root name, directory, label prefix, path below the directory)`` of the real path
    ``real`` in the first of ``known`` that holds it, else None."""
    return next(((name, d, prefix, real[len(d) + 1:]) for name, d, prefix in known
                 if real is not None and real.startswith(d + os.sep)), None)


def file_key() -> Callable[[str], str]:
    """What a row or a frame calls the file at ``path``: a library header's label, else the file
    name (nvtools.parse_disasm's default)."""
    label, names = labeller(), {}

    def key(path: str) -> str:
        name = names.get(path)
        if name is None:
            hit = label(path)
            name = names[path] = hit[1] if hit is not None else os.path.basename(path)
        return name
    return key


def _clean(label: object) -> bool:
    return (isinstance(label, str) and bool(label) and "\\" not in label and "\0" not in label
            and all(p not in ("", ".", "..") for p in label.split("/")))


def _read_below(d: str, label: str) -> Optional[bytes]:
    """The bytes of the regular file ``label`` below the directory ``d``, opened without following
    a link in any part of it, or None when there is none of at most :data:`MAX_BYTES`."""
    try:
        fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        parts = label.split("/")
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            nxt = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
                          | (0 if last else os.O_DIRECTORY), dir_fd=fd)
            os.close(fd)
            fd = nxt
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_BYTES:
            return None
        with os.fdopen(os.dup(fd), "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    return data if len(data) <= MAX_BYTES else None


def read(root: str, label: str, sha256: str) -> Tuple[Optional[str], Optional[str]]:
    """``(text, None)`` of the header ``label`` under the root named ``root``, or ``(None, why)``.

    The file is opened below one of that root's directories without following a link in any part
    of the label, it is a regular file of at most :data:`MAX_BYTES`, and its bytes have ``sha256``,
    the hash its build recorded. So a caller that takes ``root``, ``label`` and ``sha256`` from a
    build's record reads exactly a file that build read, or nothing. One root may hold a label in
    several of its directories (the C library's and gcc's own, say), so each is tried, and the
    header has changed only when none has the recorded bytes."""
    if not _clean(label) or not isinstance(root, str):
        return None, "not a library header"
    found = False
    for name, d, prefix in roots():
        if name != root or not label.startswith(prefix) or not _clean(label[len(prefix):]):
            continue
        data = _read_below(d, label[len(prefix):])
        found = found or data is not None
        if data is not None and hashlib.sha256(data).hexdigest() == sha256:
            return data.decode("utf-8", "replace"), None
    if found:
        return None, "this header has changed since this build read it"
    return None, "this header is not on this server"


def read_at(path: str) -> Optional[str]:
    """The text of the library header at ``path``, for a header no build recorded (the line a
    compiler message names, requote.py): opened as :func:`read` opens one, below the directory
    :func:`labeller` finds the path in. None for a path under no library root."""
    hit = _under_root(roots(), toolbox.visible_path(path, {}))
    data = None if hit is None else _read_below(hit[1], hit[3])
    return None if data is None else data.decode("utf-8", "replace")


def hidden_from(data_dir: Optional[str], private: bool) -> frozenset:
    """The roots whose text a reader may not see: :func:`owner_only`'s in a person's workspace
    (the serve's ``cfg.private_workspace``), and none for the owner."""
    return owner_only(data_dir) if private else frozenset()


def owner_only_reason(root: str) -> str:
    """What stands where the text of a header under ``root``, one of :func:`owner_only`'s, would
    stand for anyone but the owner."""
    return ("NVIDIA's licence does not allow showing this file." if root == TOOLKIT
            else "This studio shows this library's files to its owner only.")


# -- the two settings (settings.json of a workspace; serve/server.py:update_settings writes them) --

#: a person's own: false shows a row's nearest frame in their own code and no library header
DEPTH_SETTING = "library_depth"
#: the serve's: the roots whose header text only the studio's owner reads (a frame still shows
#: its file and line to everyone)
OWNER_ONLY_SETTING = "library_text_owner_only"
#: With nothing stored, the toolkit's own headers. Each carries NVIDIA's notice that "reproduction
#: or disclosure of the Licensed Deliverables to any third party without the express written consent
#: of NVIDIA is prohibited". Attachment A of the toolkit's licence (section 2.6 of EULA.txt) lists a
#: few of them (cuda_fp16, cuda_fp8, cuda_occupancy) as distributable with an application, and the
#: owner ruled on 2026-11-11 that none is shown. CCCL (BSD-3, Apache-2.0) and CUTLASS (BSD-3-Clause)
#: are open source and shown to everyone.
OWNER_ONLY_DEFAULT = frozenset({TOOLKIT})


def _settings(data_dir: Optional[str]) -> dict:
    if not data_dir:
        return {}
    try:
        import json
        with open(os.path.join(data_dir, "settings.json")) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def coerce_depth(v) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"'{DEPTH_SETTING}' must be true or false, or null for the default (true)")
    return v


def coerce_owner_only(v) -> List[str]:
    if (not isinstance(v, list) or len(v) > 32
            or not all(isinstance(r, str) and r and set(r) <= libraries._NAME_OK for r in v)):
        raise ValueError(f"'{OWNER_ONLY_SETTING}' must be a list of library root names "
                         "(cccl, toolkit, host or a shipped library's name), or null for the "
                         "default (toolkit)")
    return sorted(set(v))


def depth(data_dir: Optional[str]) -> bool:
    """Whether this workspace shows library frames and headers; only a stored false turns it off."""
    return _settings(data_dir).get(DEPTH_SETTING) is not False


def owner_only(data_dir: Optional[str]) -> frozenset:
    """The roots whose header text only the studio's owner reads: the stored list, an empty one
    included, else :data:`OWNER_ONLY_DEFAULT`. An invalid value reads as the default."""
    stored = _settings(data_dir).get(OWNER_ONLY_SETTING)
    if stored is None:
        return OWNER_ONLY_DEFAULT
    try:
        return frozenset(coerce_owner_only(stored))
    except ValueError:
        return OWNER_ONLY_DEFAULT
