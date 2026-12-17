"""The exact ptxas builds an import may have been built with, shipped beside this server's own
(docs/IMPORT_BINARY.md §11).

A DSL can build its cubins with its own ptxas: Triton 3.7 to 3.9 bring NVIDIA's ptxas 12.8.93,
12.9.86, 13.1.80, 13.3.33 and 13.4.59, and CuTe DSL 4.8 and 4.9 build with 13.4.59 in their [cu13] packages. This server's ptxas then builds other code or kernel attributes from
the same PTX, so the import reads unverified although nothing is wrong with it. A deployment ships
those exact builds in one directory (``$KSCOPE_IMPORT_PTXAS_DIR``, as ``<version>/ptxas``), each
taken from NVIDIA's own CUDA redistributable (the cuda_nvcc archive of that version) and pinned by
sha256 in ``import_ptxas.json``. :func:`fetch` is the one writer, run when a deployment is built
or installed; nothing downloads at runtime.

:func:`shipped` hands the import check a binary only while the file still has its pinned sha256
and size. The check picks one by the version the cubin's build note names, the exact one first and
then the nearest newer one (import_verify.candidates). The note comes from an uploaded file, so it
only orders these binaries; it never names a path, and a note that lies about its version just
gets a build that does not match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import stat
import sys
import tarfile
import tempfile
import urllib.request
from typing import Callable, Dict, List, Optional

# A release's deploy script runs this file as a plain
# script with `-s -P` and only core/ on its path, so it imports the standard library and rsi_core
# alone: a relative import of another lineinfo_split module fails there and stops the release.
from rsi_core import io as _rio

ENV = "KSCOPE_IMPORT_PTXAS_DIR"
SCHEMA = "lineinfo-split/import-ptxas-pins@1"
PINS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "import_ptxas.json")
_PLATFORM = "linux-x86_64"
_CHUNK = 1 << 20
_FETCH_TIMEOUT_S = 300

_PINS: Optional[Dict[str, dict]] = None
# (path, dev, inode, size, mtime, ctime) -> whether the file there has its pin's sha256
_HASHED: Dict[tuple, bool] = {}


def pins() -> Dict[str, dict]:
    """``{version: pin}`` from ``import_ptxas.json``; ValueError when the file is not this schema."""
    global _PINS
    if _PINS is None:
        with open(PINS_PATH) as f:
            data = json.load(f)
        if data.get("schema") != SCHEMA or data.get("platform") != _PLATFORM:
            raise ValueError("%s is not a %s file for %s" % (PINS_PATH, SCHEMA, _PLATFORM))
        _PINS = dict(data["ptxas"])
    return _PINS


def shipped_dir() -> Optional[str]:
    """The directory this deployment ships its pinned ptxas builds in, or None when it ships none.
    A relative path counts as none, because the check runs ptxas from another directory;
    :func:`check` names it."""
    root = os.environ.get("KSCOPE_IMPORT_PTXAS_DIR", "").strip()
    return root if os.path.isabs(root) else None


def _sha256_fd(fd: int) -> str:
    h = hashlib.sha256()
    with os.fdopen(os.dup(fd), "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_pinned(path: str, pin: dict) -> bool:
    """``path`` is a regular file, not a link, with ``pin``'s size and sha256, hashed once per
    inode, mtime and ctime (a write sets the ctime, and nothing can set it back). This answers
    which builds are shipped; the check runs a build only through :func:`open_shipped`."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size != pin["size"]:
            return False
        # statkey.from_stat's fields, spelled out because this file runs as a script (see the imports)
        key = (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if key not in _HASHED:
            _HASHED[key] = _sha256_fd(fd) == pin["sha256"]
        return _HASHED[key]
    finally:
        os.close(fd)


def shipped(version: Optional[str]) -> Optional[str]:
    """The path of the shipped ptxas of exactly ``version`` (``13.1.80``), or None: no build of that
    version is pinned, this deployment ships none, or the file there is not the pinned one."""
    root = shipped_dir()
    pin = pins().get(version) if isinstance(version, str) else None
    if root is None or pin is None:
        return None
    path = os.path.join(root, version, "ptxas")
    return path if _is_pinned(path, pin) else None


def open_shipped(version: Optional[str]) -> Optional[int]:
    """A read-only descriptor of the shipped ptxas of exactly ``version``, hashed now on that
    descriptor and found to be the pinned build, or None. The caller runs it as
    ``/proc/self/fd/<fd>`` (passing the descriptor) and closes it, so what runs is the file that
    was hashed, even if the path is replaced after this call."""
    root = shipped_dir()
    pin = pins().get(version) if isinstance(version, str) else None
    if root is None or pin is None or not os.path.isdir("/proc/self/fd"):
        return None
    try:
        fd = os.open(os.path.join(root, version, "ptxas"),
                     os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if (stat.S_ISREG(st.st_mode) and st.st_size == pin["size"]
                and _sha256_fd(fd) == pin["sha256"]):
            fd, kept = -1, fd
            return kept
        return None
    finally:
        if fd >= 0:
            os.close(fd)


def takes(version: str, arch: str) -> bool:
    """Whether the pinned build of ``version`` builds for ``arch`` (``sm_103a``), by the -arch
    values its ``--help`` allows (the pin's ``arches``)."""
    return arch in (pins().get(version) or {}).get("arches", ())


def available() -> List[str]:
    """The pinned versions this deployment ships intact, oldest first."""
    return sorted((v for v in pins() if shipped(v)), key=_version_key)


def _version_key(v: str):
    return tuple(int(p) for p in v.split("."))


def _archive_path(pin: dict, archives: Optional[str], work: str, log: Callable) -> str:
    """The pin's archive with its sha256 and size checked: the copy in ``archives`` when there is
    one, else NVIDIA's, downloaded into ``work``."""
    want = pin["archive"]
    name = want["url"].rsplit("/", 1)[1]
    path = os.path.join(archives, name) if archives else None
    if path is None or not os.path.isfile(path):
        path = os.path.join(work, name)
        log("import-ptxas: downloading %s" % want["url"])
        with urllib.request.urlopen(want["url"], timeout=_FETCH_TIMEOUT_S) as r, \
                open(path, "wb") as f:
            for chunk in iter(lambda: r.read(_CHUNK), b""):
                f.write(chunk)
    fd = os.open(path, os.O_RDONLY)
    try:
        size, sha = os.fstat(fd).st_size, _sha256_fd(fd)
    finally:
        os.close(fd)
    if size != want["size"] or sha != want["sha256"]:
        raise ValueError("%s is not NVIDIA's archive its pin names (sha256 %s, %d bytes; the pin "
                         "says %s, %d bytes)" % (path, sha, size, want["sha256"], want["size"]))
    return path


def fetch(dest: str, *, archives: Optional[str] = None, log: Callable = print) -> int:
    """Put every pinned ptxas build in ``dest``/<version>/ptxas, read-only, and return the bytes they
    take. A build already there with its pin is kept. Any other comes out of its NVIDIA archive (from
    ``archives`` when it holds one, else downloaded), whose sha256 is checked before it is opened, and
    the binary's sha256 after; a mismatch refuses and writes nothing for that build."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError("the import ptxas builds are pinned for %s only, not %s-%s"
                         % (_PLATFORM, platform.system(), platform.machine()))
    os.makedirs(dest, exist_ok=True)
    total = 0
    with tempfile.TemporaryDirectory(prefix=".import-ptxas.", dir=dest) as work:
        for version in sorted(pins(), key=_version_key):
            pin = pins()[version]
            out = os.path.join(dest, version, "ptxas")
            if _is_pinned(out, pin):
                log("import-ptxas: %s kept (%d bytes)" % (version, pin["size"]))
            else:
                with tarfile.open(_archive_path(pin, archives, work, log), "r:xz") as t:
                    member = t.getmember(pin["member"])
                    src = t.extractfile(member) if member.isfile() else None
                    if src is None:
                        raise ValueError("%s holds no file %s" % (pin["archive"]["url"],
                                                                  pin["member"]))
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    # read-only, its temp in the work directory; unflushed, since a fetch is
                    # run again and check() proves what is there
                    with _rio.atomic_open(out, mode=0o555, fsync=False, tmp_dir=work) as f:
                        h, size = hashlib.sha256(), 0
                        for chunk in iter(lambda: src.read(_CHUNK), b""):
                            h.update(chunk)
                            f.write(chunk)
                            size += len(chunk)
                        # a mismatch publishes nothing
                        if h.hexdigest() != pin["sha256"] or size != pin["size"]:
                            raise ValueError("the ptxas in %s is not the pinned build (sha256 %s)"
                                             % (pin["archive"]["url"], h.hexdigest()))
                log("import-ptxas: %s written (%d bytes)" % (version, pin["size"]))
            total += pin["size"]
    log("import-ptxas: %d build(s) in %s, %d bytes" % (len(pins()), dest, total))
    return total


def check(dest: Optional[str] = None) -> List[str]:
    """What is wrong with the shipped builds in ``dest`` (default ``$KSCOPE_IMPORT_PTXAS_DIR``): one
    line per pinned build that is missing or not its pin; empty when all are in place."""
    root = dest or shipped_dir()
    if root is None:
        given = os.environ.get(ENV, "").strip()
        return [("%s=%r is not an absolute path, so this deployment ships no import ptxas builds"
                 % (ENV, given)) if given else
                "%s is not set, so this deployment ships no import ptxas builds" % ENV]
    return ["%s/%s/ptxas is missing or is not the pinned build" % (root, v)
            for v in sorted(pins(), key=_version_key)
            if not _is_pinned(os.path.join(root, v, "ptxas"), pins()[v])]


def main(argv: Optional[List[str]] = None) -> int:
    # the design is docs/IMPORT_BINARY.md §11; the package's strings name no repo doc an MCP
    # agent can't open (test_mcp_help.py), so the description leaves it out
    ap = argparse.ArgumentParser(prog="python -m lineinfo_split.import_ptxas",
                                 description="Ship the pinned ptxas builds the import check rebuilds "
                                             "imports with.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="put every pinned build in DEST (a deployment's build step)")
    f.add_argument("dest")
    f.add_argument("--archives", help="a directory holding the NVIDIA archives already downloaded")
    c = sub.add_parser("check", help="exit 1 unless every pinned build is in DEST, intact")
    c.add_argument("dest", nargs="?")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        try:
            fetch(a.dest, archives=a.archives, log=lambda s: print(s, file=sys.stderr))
        except (OSError, ValueError, tarfile.TarError) as e:
            print("import-ptxas: refused: %s" % e, file=sys.stderr)
            return 1
        return 0
    wrong = check(a.dest)
    for line in wrong:
        print("import-ptxas: " + line, file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
