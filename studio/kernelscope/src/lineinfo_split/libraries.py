"""The header libraries a kernel may include beyond the toolkit's own, shipped read-only beside
this server.

The toolkit brings CUB, Thrust, libcudacxx and cooperative groups, which every build finds with no
help. A library outside it (CUTLASS with CuTe) is pinned in ``libraries.json`` by commit and by the
sha256 of its tree, and a deployment lays it down once in one directory (``$KSCOPE_LIBRARY_DIR``,
as ``<name>/<pin id>/``). :func:`fetch` is the one writer, run when a deployment is built or
installed; nothing downloads at runtime.

Every compile and parse of posted source searches the include directories of each tree that still
has its pinned hash (:func:`system_flags`), after the build's own directories, as it searches the
toolkit's. So a kernel uses a shipped library by including its headers, and a request names no
library, path or URL. A tree that is missing or changed is not searched, and the include fails as
it does for a header that does not exist.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import os
import shutil
import signal
import stat
import sys
import tarfile
import tempfile
import time
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

ENV = "KSCOPE_LIBRARY_DIR"
# another pin file, for a deployment that ships other libraries and for tests' fixture library
PINS_ENV = "KSCOPE_LIBRARY_PINS"
SCHEMA = "lineinfo-split/library-pins@1"
PINS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libraries.json")
_CHUNK = 1 << 20
_FETCH_TIMEOUT_S = 300
_NAME_OK = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")

_PINS: Dict[str, Dict[str, dict]] = {}
# (root, the pin's tree hash, its members) -> (the state of every entry under the root, whether the
# tree there has that hash, when that state was last read)
_INTACT: Dict[tuple, Tuple[str, bool, float]] = {}
# (library directory, pin file) -> the names that were intact when this process first looked
_FIRST_LOOK: Dict[tuple, Tuple[str, ...]] = {}
#: how long one read of a tree's state answers the next asks. A build asks about twenty times
#: (once per compiler command line), and a walk of CUTLASS's 875 files takes 3 ms.
_STATE_TTL_S = 1.0


def pins_path() -> str:
    """The pin file in force: ``$KSCOPE_LIBRARY_PINS`` when it is set, else the shipped one. A
    relative override is refused, since a serve and its workers do not share a directory."""
    given = os.environ.get("KSCOPE_LIBRARY_PINS", "").strip()
    if not given:
        return PINS_PATH
    if not os.path.isabs(given):
        raise ValueError("%s=%r is not an absolute path" % (PINS_ENV, given))
    return given


def pins() -> Dict[str, dict]:
    """``{name: pin}``; ValueError when the file is not this schema or a pin is malformed."""
    path = pins_path()
    if path not in _PINS:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA \
                or not isinstance(data.get("libraries"), dict):
            raise ValueError("%s is not a %s file" % (path, SCHEMA))
        out = dict(data["libraries"])
        for name, pin in out.items():
            _check_pin(name, pin)
        _PINS[path] = out
    return _PINS[path]


def _clean_rel(rel: object) -> bool:
    """``rel`` is a relative path with no empty, ``.`` or ``..`` part."""
    return (isinstance(rel, str) and bool(rel) and "\\" not in rel and "\0" not in rel
            and all(p not in ("", ".", "..") for p in rel.split("/")))


def _check_pin(name: str, pin: dict) -> None:
    if not name or set(name) - _NAME_OK:
        raise ValueError("library name %r: lower-case letters, digits and _ only" % name)
    if not isinstance(pin, dict):
        raise ValueError("library %s: its pin is not an object" % name)
    archive = pin.get("archive")
    if not (isinstance(archive, dict) and isinstance(archive.get("url"), str)
            and isinstance(archive.get("prefix", ""), str)):
        raise ValueError("library %s: archive needs a url and may give a prefix" % name)
    if not all(isinstance(pin.get(k), int) and pin[k] > 0 for k in ("files", "bytes")):
        raise ValueError("library %s: files and bytes are the tree's counts" % name)
    commit = pin.get("commit")
    if not (isinstance(commit, str) and len(commit) == 40 and set(commit) <= set("0123456789abcdef")):
        raise ValueError("library %s: commit is not a 40-digit hash" % name)
    sha = pin.get("tree_sha256")
    if not (isinstance(sha, str) and len(sha) == 64):
        raise ValueError("library %s: tree_sha256 is not a sha256" % name)
    for key in ("include", "keep"):
        if not isinstance(pin.get(key) or [], list) or not all(_clean_rel(d) for d in pin.get(key) or ()):
            raise ValueError("library %s: %s holds a path that is not a clean relative one" % (name, key))
    if not pin.get("include"):
        raise ValueError("library %s: no include directory" % name)


def shipped_dir() -> Optional[str]:
    """The directory this deployment ships its libraries in, or None when it ships none (a relative
    path counts as none; :func:`check` names it)."""
    root = os.environ.get("KSCOPE_LIBRARY_DIR", "").strip()
    return root if os.path.isabs(root) else None


def pin_id(pin: dict) -> str:
    """What names one pin's tree: the sha256 of its tree hash and of the members it keeps. A pin
    that keeps other members of the same commit is another pin, even when the extra member is an
    empty directory, which the tree hash does not count."""
    return hashlib.sha256(json.dumps([pin["tree_sha256"], sorted(_members(pin))]).encode()).hexdigest()


def tree_path(base: str, name: str, pin: dict) -> str:
    """Where ``pin``'s tree lies under the library directory ``base``: a directory named by
    :func:`pin_id`. Two pins never share one, so a release that is being prepared never changes
    the tree a running serve reads."""
    return os.path.join(base, name, pin_id(pin))


def _members(pin: dict) -> Tuple[str, ...]:
    """The tree's top-level parts a pin covers: its include directories and the files it keeps
    beside them (the licence)."""
    return tuple(pin["include"]) + tuple(pin.get("keep") or ())


def tree_digest(root: str, members, *, only: bool = False) -> Tuple[str, int, int]:
    """``(sha256, files, bytes)`` of the regular files under ``root``'s ``members``, over each
    file's relative path, size and sha256 in path order. Mode bits and empty directories are not in
    it. Under a member, and on the way down to one, anything but a plain file or directory raises
    ValueError, a link included, and so does a member that is missing. With ``only``, so does any
    entry of ``root`` that is neither a member nor on the way to one: a shipped tree holds its
    pinned files and nothing else."""
    members = sorted(members)
    rows: List[Tuple[str, int, str]] = []
    seen = set()

    def walk(rel: str, inside: bool) -> None:
        path = os.path.join(root, rel) if rel else root
        st = os.lstat(path)
        inside = inside or rel in members
        leads = any(m.startswith(rel + "/") for m in members) if rel else True
        if rel in members:
            seen.add(rel)
        if not inside and not leads:
            if only:
                raise ValueError("%s is not part of the pinned tree" % path)
            return
        if stat.S_ISDIR(st.st_mode):
            for name in sorted(os.listdir(path)):
                walk(rel + "/" + name if rel else name, inside)
        elif stat.S_ISREG(st.st_mode) and inside:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(_CHUNK), b""):
                    h.update(chunk)
            rows.append((rel, st.st_size, h.hexdigest()))
        else:
            raise ValueError("%s is not a plain file or directory of the library" % path)

    walk("", False)
    for m in members:
        if m not in seen:
            raise ValueError("%s is missing" % os.path.join(root, m))
    total = hashlib.sha256()
    for rel, size, sha in sorted(rows):
        total.update(("%s\0%d\0%s\n" % (rel, size, sha)).encode())
    return total.hexdigest(), len(rows), sum(r[1] for r in rows)


def _state(root: str) -> str:
    """One hash over every entry under ``root``: its path, kind, inode, size, mtime and ctime. A
    write to a file, a new or removed name and a swapped file each change it, and nothing can set
    a ctime back, so two equal states are one tree (import_ptxas._is_pinned, per file)."""
    h = hashlib.sha256()
    stack = [root]
    while stack:
        d = stack.pop()
        with os.scandir(d) as it:
            for e in sorted(it, key=lambda e: e.name):
                st = e.stat(follow_symlinks=False)
                h.update(("%s\0%o\0%d\0%d\0%d\0%d\n" % (e.path, st.st_mode, st.st_ino, st.st_size,
                                                      st.st_mtime_ns, st.st_ctime_ns)).encode())
                if stat.S_ISDIR(st.st_mode):
                    stack.append(e.path)
    return h.hexdigest()


def _intact(root: str, pin: dict, *, strict: bool = False) -> bool:
    """The tree at ``root`` has ``pin``'s hash. It is hashed again whenever any entry under it
    changed (:func:`_state`, a few milliseconds for CUTLASS's 875 files against 30 to hash them),
    and its state is read again once the last read is a second old. A tree that cannot be read is
    not intact now, and that answer is not kept."""
    key = (root, pin["tree_sha256"], _members(pin))
    try:
        kept = _INTACT.get(key)
        if kept is not None and time.monotonic() - kept[2] < _STATE_TTL_S:
            return kept[1]
        if not stat.S_ISDIR(os.lstat(root).st_mode):
            return False
        state = _state(root)
        if kept is not None and kept[0] == state:
            _INTACT[key] = (state, kept[1], time.monotonic())
        if kept is None or kept[0] != state:
            try:
                ok = tree_digest(root, _members(pin), only=True)[0] == pin["tree_sha256"]
            except ValueError:
                ok = False            # a link, a stray entry or a missing member
            # hashed between two equal states, so the answer is that state's
            if _state(root) != state:
                return False
            kept = _INTACT[key] = (state, ok, time.monotonic())
        return kept[1]
    except (FileNotFoundError, NotADirectoryError):
        return False                  # no tree there
    except OSError:
        if strict:
            raise                     # it could not be read: the caller asks again
        return False


def root(name: object, *, strict: bool = False) -> Optional[str]:
    """The shipped tree of the library pinned as ``name``, or None: no such pin, this deployment
    ships none, or the tree there is not the pinned one."""
    base = shipped_dir()
    pin = pins().get(name) if isinstance(name, str) else None
    if base is None or pin is None:
        return None
    path = tree_path(base, name, pin)
    # no link on the way down: the tree is where its name says, inside the library directory
    if os.path.realpath(path) != tree_path(os.path.realpath(base), name, pin):
        return None
    return path if _intact(path, pin, strict=strict) else None


def system_flags() -> List[str]:
    """``-isystem DIR`` for each include directory of each library this process searches
    (:func:`roots`), by name. Empty when this deployment ships none."""
    return [x for n, tree in roots() for d in pins()[n]["include"]
            for x in ("-isystem", os.path.join(tree, d))]


def roots() -> List[Tuple[str, str]]:
    """``(name, real tree)`` of each pinned library this process searches, by name: the ones that
    were intact when it first looked and still are. A pin file that cannot be read ships none, and
    :func:`check` says why.

    The first look is kept for the life of the process, because what a process fixed at its start
    follows it: the tool sandbox's read roots, and caches of a preprocess that asked whether a
    header exists. So a library laid down while a process runs is never searched by half of it.
    A serve's op workers are processes of their own, started as they are needed, so one started
    after a fetch searches the library while older ones do not; each is consistent with itself,
    and the caches on disk are keyed by :func:`identity`. A tree that stops being intact is dropped
    at once. A first look that could not read a tree is not kept: the next call looks again."""
    try:
        base, known = shipped_dir(), pins()
        key = (base, pins_path())
        found = [(n, os.path.realpath(tree)) for n in sorted(known)
                 if (tree := root(n, strict=key not in _FIRST_LOOK)) is not None]
        first = _FIRST_LOOK.setdefault(key, tuple(n for n, _tree in found))
    except (OSError, ValueError):
        return []
    return [(n, tree) for n, tree in found if n in first]


def identity() -> List[List[str]]:
    """``[[name, pin id], ...]`` of the libraries a compile searches now (:func:`pin_id`): what a
    memo of a build keys beside the toolchain, since another pin changes what an include reads,
    whether it is another commit or other members of the same one."""
    return [[n, pin_id(pins()[n])] for n, _tree in roots()]


def forget() -> None:
    """Read the pin file, the trees and the first look afresh, as a restarted process does."""
    _PINS.clear()
    _INTACT.clear()
    _FIRST_LOOK.clear()


def available() -> List[str]:
    """The pinned libraries this deployment ships intact, by name."""
    return [n for n, _tree in roots()]


def _archive_path(name: str, pin: dict, archives: Optional[str], work: str, log: Callable) -> str:
    """The pin's source archive: the copy in ``archives`` (as ``<name>-<commit>.tar.gz``) when
    that file is there, else its URL's, downloaded into ``work``. Its bytes are not pinned, because a
    forge may pack one commit two ways; the extracted tree is."""
    fname = "%s-%s.tar.gz" % (name, pin["commit"])
    path = os.path.join(archives, fname) if archives else None
    if path is None or not os.path.isfile(path):
        path = os.path.join(work, fname)
        url = pin["archive"]["url"]
        if not url.startswith("https://"):
            raise ValueError("library %s: its archive URL is not https" % name)
        log("libraries: downloading %s" % url)
        with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT_S) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f, _CHUNK)
    return path


def _extract(archive: str, pin: dict, into: str) -> None:
    """The pin's members out of ``archive`` into ``into``. Under a member, anything but a regular
    file or a directory refuses, and so does a file or a byte more than the pin counts, before it
    is written. The rest of the archive is not read."""
    prefix = pin["archive"].get("prefix", "")
    wanted = _members(pin)
    files = size = 0
    with tarfile.open(archive, "r:gz") as t:
        for m in t:
            if not m.name.startswith(prefix):
                continue
            rel = m.name[len(prefix):].rstrip("/")
            if not any(rel == w or rel.startswith(w + "/") for w in wanted):
                continue
            if not _clean_rel(rel) or not (m.isfile() or m.isdir()):
                raise ValueError("%s holds %r, which is not a plain file or directory inside the "
                                 "library" % (pin["archive"]["url"], m.name))
            dst = os.path.join(into, rel)
            if m.isdir():
                os.makedirs(dst, exist_ok=True)
                continue
            files, size = files + 1, size + m.size
            if files > pin["files"] or size > pin["bytes"]:
                raise ValueError("%s holds more than the pinned tree's %d files and %d bytes"
                                 % (pin["archive"]["url"], pin["files"], pin["bytes"]))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            src = t.extractfile(m)
            with src, open(dst, "xb") as f:
                shutil.copyfileobj(src, f, _CHUNK)


def _set_mode(path: str, mode: int, flags: int = 0) -> None:
    """chmod of what ``path`` names itself, never of what a link there names: a link swapped in is
    refused. O_PATH opens a mode-000 directory too."""
    fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC | flags)
    try:
        if stat.S_ISLNK(os.fstat(fd).st_mode):
            raise OSError(errno.ELOOP, "a link, not a file of the library", path)
        os.chmod("/proc/self/fd/%d" % fd, mode)
    finally:
        os.close(fd)


def _chmod_tree(tree: str, dirs: int, files: Optional[int] = None) -> None:
    """Every directory under ``tree`` to mode ``dirs`` and, with ``files``, every file to that
    (:func:`_set_mode`). ``tree`` itself is left alone: it stays writable until it is renamed,
    because renaming a directory writes its ``..`` entry. A directory is made listable before it
    is listed, so a tree with an unreadable directory can still be removed."""
    def walk(d: str) -> None:
        with os.scandir(d) as it:
            entries = list(it)
        for e in entries:
            if e.is_dir(follow_symlinks=False):
                _set_mode(e.path, 0o755, os.O_DIRECTORY)
                walk(e.path)
                _set_mode(e.path, dirs, os.O_DIRECTORY)
            elif files is not None:
                _set_mode(e.path, files)

    walk(tree)


def fetch(dest: str, *, archives: Optional[str] = None, log: Callable = print) -> int:
    """Put every pinned library in ``dest``/<name>/<pin id>/, read-only, and return the bytes they
    take. A tree already there with its pin's hash is kept. Any other is extracted from the pin's
    archive into a temporary directory, hashed, and renamed into place only when the hash is the
    pin's, so a mismatch publishes nothing. A tree in the way that is not the pinned one is
    removed first."""
    os.makedirs(dest, exist_ok=True)
    total = 0
    for name in sorted(pins()):
        pin = pins()[name]
        out = tree_path(dest, name, pin)
        if _intact(out, pin):
            log("libraries: %s kept (%d bytes)" % (name, pin["bytes"]))
            total += pin["bytes"]
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        work = tempfile.mkdtemp(prefix=".fetch.", dir=os.path.dirname(out))
        try:
            tree = os.path.join(work, "tree")
            os.mkdir(tree)
            _extract(_archive_path(name, pin, archives, work, log), pin, tree)
            sha, files, size = tree_digest(tree, _members(pin), only=True)
            if sha != pin["tree_sha256"]:
                raise ValueError("%s at %s is not the pinned tree (sha256 %s over %d files, %d "
                                 "bytes)" % (name, pin["commit"], sha, files, size))
            _chmod_tree(tree, 0o555, files=0o444)
            # What is in the way leaves by one rename and goes with the work directory. Another
            # fetch may have moved it first, or put the pinned tree there: then its tree is kept.
            try:
                if os.path.isdir(out) and not os.path.islink(out):
                    _set_mode(out, 0o755, os.O_DIRECTORY)
                os.rename(out, os.path.join(work, "old"))
            except FileNotFoundError:
                pass
            try:
                os.rename(tree, out)
            except OSError:
                if not _intact(out, pin):
                    raise
            else:
                _set_mode(out, 0o555, os.O_DIRECTORY)
            # hashed again where it now lies: a file swapped while it was published is found here.
            # Afresh, since the answer kept a moment ago is the tree this fetch just replaced.
            _INTACT.pop((out, pin["tree_sha256"], _members(pin)), None)
            if not _intact(out, pin):
                raise ValueError("%s changed while it was laid down; it is not searched, and the "
                                 "next fetch replaces it" % out)
        finally:
            with contextlib.suppress(OSError):
                _chmod_tree(work, 0o755)
            shutil.rmtree(work, ignore_errors=True)
        log("libraries: %s written (%d files, %d bytes)" % (name, files, size))
        total += size
    log("libraries: %d in %s, %d bytes" % (len(pins()), dest, total))
    return total


def check(dest: Optional[str] = None) -> List[str]:
    """What is wrong with the shipped libraries in ``dest`` (default ``$KSCOPE_LIBRARY_DIR``): one
    line per pinned library that is missing or not its pin; empty when all are in place."""
    base = dest or shipped_dir()
    if base is None:
        given = os.environ.get("KSCOPE_LIBRARY_DIR", "").strip()
        return [("%s=%r is not an absolute path, so this deployment ships no libraries" % (ENV, given))
                if given else "%s is not set, so this deployment ships no libraries" % ENV]
    return ["%s is missing or is not the pinned tree" % tree_path(base, n, pins()[n])
            for n in sorted(pins())
            if not _intact(tree_path(base, n, pins()[n]), pins()[n])]


class OverLimit(Exception):
    """A fetch took longer than its ``--limit``. Not an OSError, which the tree checks catch as
    "this tree cannot be read" and so would swallow."""


@contextlib.contextmanager
def _time_limit(seconds: Optional[float]):
    """:class:`OverLimit` in the main thread once ``seconds`` pass. A fetch that hangs then ends
    through its own ``finally``, which removes its work directory; a kill from outside would leave
    it."""
    if not seconds:
        yield
        return

    def over(_signal, _frame):
        raise OverLimit("the fetch took more than %g s" % seconds)
    old = signal.signal(signal.SIGALRM, over)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lineinfo_split.libraries",
                                 description="Ship the pinned header libraries a kernel may include.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="put every pinned library in DEST (a deployment's build step)")
    f.add_argument("dest")
    f.add_argument("--archives", help="a directory holding the source archives already downloaded")
    f.add_argument("--warn", action="store_true",
                   help="for a release's step: stdout is one line, what was laid down or a WARNING "
                        "for any failure, and the exit is 0, because a serve runs without a library "
                        "whose tree is not whole")
    f.add_argument("--limit", type=float, help="seconds the whole fetch may take")
    c = sub.add_parser("check", help="exit 1 unless every pinned library is in DEST, intact")
    c.add_argument("dest", nargs="?")
    d = sub.add_parser("digest", help="print the tree hash of a checkout, to write a pin")
    d.add_argument("tree")
    d.add_argument("members", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "digest":
        sha, files, size = tree_digest(a.tree, a.members)
        print(json.dumps({"tree_sha256": sha, "files": files, "bytes": size}))
        return 0
    if a.cmd == "fetch":
        try:
            with _time_limit(a.limit):
                fetch(a.dest, archives=a.archives, log=lambda s: print(s, file=sys.stderr))
        except Exception as e:  # noqa: BLE001 - with --warn nothing a fetch does may fail a release
            if a.warn:
                print("WARNING libraries: the fetch failed, so a kernel that includes a library missing "
                      "from %s does not compile: %s" % (a.dest, e))
                return 0
            if not isinstance(e, (OSError, ValueError, tarfile.TarError, OverLimit)):
                raise
            print("libraries: refused: %s" % e, file=sys.stderr)
            return 1
        if a.warn:
            print("libraries: every pinned library is in %s" % a.dest)
        return 0
    wrong = check(a.dest)
    for line in wrong:
        print("libraries: " + line, file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
