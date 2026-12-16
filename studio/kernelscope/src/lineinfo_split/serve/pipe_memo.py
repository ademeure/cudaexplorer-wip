"""sass_pipe's kept answers (docs/PIPELINE_VIEW.md "Kept answers").

An answer is named by everything it is computed from: the request, every data file the model reads
(by its bytes) and the sass engine the decode can start (by its bytes). pipe_ops keeps answers under
that name in process and under its kernel's ``.products/sass-pipe/``, so a serve that restarts, or a worker, answers
a listing it modelled before without running the model. A kept answer also holds the code that
computed it (``code_identity``: every module the process loaded, the interpreter's included) and is
read back only by a process whose code is the same; a process that cannot say which code it runs (a
module edited under it) keeps and reads nothing on disk. One whose data files changed since it
started keeps nothing new, since the model's own caches may hold the old bytes (some key a file by
its mtime and size alone).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import pickle
import shutil
import threading
from rsi_core import forksafe
import time
import zlib
from typing import Optional

from rsi_core import identity, plain_pickle
from rsi_core.io import atomic_write_bytes

from .. import bankmodel, code_identity, pipemodel, product_cache
from ..statkey import stat_key
from .validate import _checked_dir

DIR = ".pipememo"
#: the answers' directory's bound, swept back to it by least recent use (rsi_core.identity.sweep);
#: an 11k-row listing's answer is about 0.6 MB
DISK_CAP = 256 * 1024 * 1024
#: how often a put may start that sweep, so the directory may overrun DISK_CAP by what is put in
#: between
SWEEP_EVERY_S = 3600.0

_CONTENT: "dict[str, tuple]" = {}
_CONTENT_LOCK = forksafe.fresh(threading.Lock())


def content(path) -> Optional[str]:
    """A file's bytes as a memo key: their digest, read again only when the file's stat identity
    moves; None when there is no such file."""
    if not isinstance(path, str):
        return None
    sk = stat_key(path)
    if sk is None:
        return None
    with _CONTENT_LOCK:
        hit = _CONTENT.get(path)
    if hit is not None and hit[0] == sk:
        return hit[1]
    try:
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None
    # a write between the stat and the read moves the next stat, which reads it again
    with _CONTENT_LOCK:
        _CONTENT[path] = (sk, digest)
    return digest


def _fresh(paths) -> bool:
    """None of these files has changed since this process started."""
    started = _started_ns()
    return all((sk := stat_key(p)) is None or sk[4] < started for p in paths)


def by_content(stamp: tuple) -> tuple:
    """A pipemodel stamp (``contract_stamp``: one ``(path, *identity)`` per file, other entries
    as they are) with each file's identity replaced by its content (None for a file that is not
    there); a relative path (a relative ``SASS_SCHED_DATA``) is read from the working directory,
    as the model reads it."""
    return _by_content(stamp)[0]


def _by_content(stamp: tuple) -> tuple:
    files = [os.path.abspath(e[0]) if _names_file(e) else None for e in stamp]
    return tuple((e[0], content(f)) if f else e for e, f in zip(stamp, files)), [f for f in files if f]


def _names_file(e) -> bool:
    # a (path, mtime, size) entry, the file there or not; ("contract_rules", rules) is not one
    return isinstance(e, tuple) and len(e) == 3 and isinstance(e[0], str) and (
        os.path.isabs(e[0]) or os.sep in e[0] or os.path.lexists(e[0]))


def _dir_content(d: Optional[str], suffix: str = "", seen: Optional[list] = None) -> tuple:
    """Every file directly in ``d`` (ending in ``suffix``) by content, by name; () without it.
    ``seen`` collects their paths."""
    try:
        with os.scandir(d) as it:
            names = sorted(e.name for e in it if e.name.endswith(suffix) and not e.name.startswith(".")
                           and e.is_file())
    except (OSError, TypeError):
        return ()
    paths = [os.path.join(d, n) for n in names]
    if seen is not None:
        seen += paths
    return tuple((n, content(p)) for n, p in zip(names, paths))


def data_stamp(canon: str) -> tuple:
    return _data_stamp(canon)[0]


def _data_stamp(canon: str) -> tuple:
    """Every data file the model reads for ``canon``, by content, and where it read them (an answer's
    words can name a path): the timing law's directory; the schema directories of the arch, of the
    arch its pipe catalog is filed under (sm_120 reads sm_120a's), of its port-map arch and of its
    identical-law donor (pipe catalogs, port maps, MMA operand widths); the silicon latency results
    and calibration the class table comes from; the tables beside this package (bank law, L1-hit
    latency), beside sass-isa's tools (modifier order) and in kerneltools' data, which the model's
    imports read."""
    from .. import _extern, latency as _lat
    from rsi_core.arches import canonical_arch
    try:
        root = _extern.solver_root()
    except Exception as e:
        return (("no sass-isa", repr(e)),), []
    archs = {canon, canonical_arch(canon, alias=True) or canon, bankmodel.port_map_arch(canon)}
    try:
        archs.add((pipemodel.timing().identical().get(canon) or {}).get("donor") or canon)
    except Exception as e:
        archs.add(repr(e))                       # the resolver's own refusal names it
    try:
        silicon = _lat.silicon_results_dir(arch=canon)
    except Exception:
        silicon = None
    here = os.path.dirname(os.path.abspath(pipemodel.__file__))
    try:
        tools = _extern.tools_dir()
    except Exception:
        tools = None
    seen: list = []
    cal = _lat.calibration_path(canon)
    out = (("roots", root, here, silicon, os.environ.get("SASS_SCHED_DATA")),
           ("timing", _dir_content(os.path.join(root, "timing"), seen=seen)),
           *((a, _dir_content(os.path.join(root, "schemas", a), seen=seen)) for a in sorted(archs)),
           ("silicon", _dir_content(silicon, seen=seen)), ("calibration", content(cal)),
           ("tables", _dir_content(here, ".json", seen=seen)),
           ("tools", _dir_content(tools, ".json", seen=seen)),
           ("kerneltools", _dir_content(_kerneltools_data(), ".json", seen=seen)))
    return out, seen + [cal]


def _kerneltools_data() -> Optional[str]:
    """kerneltools' data directory, found without importing it; None where it is not installed."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("kerneltools")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.join(list(spec.submodule_search_locations)[0], "data")


def has_port_map(canon: str) -> bool:
    """Whether the arch's port-map schema is there: a bank answer missing beside it failed for a
    reason the data does not explain (a read that failed, a model that raised), while one missing
    without it is the data's own answer, which a new schema changes through the key."""
    from .. import _extern
    try:
        return os.path.isfile(os.path.join(_extern.solver_root(), "schemas", bankmodel.port_map_arch(canon),
                                           "schema.json"))
    except Exception:
        return True


# ------------------------------------------------ the code an answer came from
_CODE: list = []                    # [digest or None, [(path, stat key)], content digest or None]
_CODE_LOCK = forksafe.fresh(threading.Lock())


def _code_roots() -> list:
    """``[(label, directory)]`` of the code: lineinfo_split, rsi_core, the timing law's package
    and sass-isa's tools directory."""
    from .. import _extern
    import rsi_core
    roots = [("lineinfo_split", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
             ("rsi_core", os.path.dirname(os.path.abspath(rsi_core.__file__)))]
    with contextlib.suppress(Exception):
        roots.append(("timing", os.path.join(_extern.solver_root(), "timing")))
    with contextlib.suppress(Exception):
        roots.append(("tools", _extern.tools_dir()))
    return roots


def _code_files() -> list:
    """Every Python file of lineinfo_split and rsi_core, of the timing law's package, and of
    sass-isa's tools directory, its subdirectories included (the port map's reader ``reuse_ports``
    and what it loads, such as ``migrate/replay/decoder/ctllaw.py``)."""
    out = []
    for _label, root in _code_roots():
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not x.startswith("."))
            out += [os.path.join(d, f) for f in sorted(files) if f.endswith(".py") and not f.startswith(".")]
    return out


def _process_start_ns() -> int:
    """When this process started, on the wall clock: now, less the time since boot, plus the
    process's start after boot (/proc/self/stat), less 50 ms. The wall clock is read first, so a
    pause before the boot clock is read, like the start's tick rounding, moves the estimate earlier:
    a file written just before the start may read as newer, never one written after it as older.
    Where /proc/self/stat cannot be read, the time its parent stamped before starting it
    (:func:`stamp_child`), and 0 without one, so every file is newer and nothing is kept on disk."""
    try:
        with open("/proc/self/stat") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        now = time.time_ns()
        boot = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        return now - boot + ticks * 1_000_000_000 // os.sysconf("SC_CLK_TCK") - 50_000_000
    except (OSError, ValueError, IndexError, AttributeError):
        return _stamped_start_ns()


def stamp_child(env: dict) -> dict:
    """``env`` for a Python child that starts now, with the wall clock as a time before its start.
    A person's read jail grants /proc/self as their serve's own pid directory, so a child of the serve
    cannot read its own /proc/self/stat (serve/personal_backend.py:confine_reads). Without this its
    code digest was None and every snapshot a new person's starting-kernels install wrote recorded no
    code identity, so their first open showed no split view until they pressed Build. Less 50 ms, as
    the /proc reading is: a file's ctime comes from the kernel's coarse clock, so one written just
    after the stamp can carry a time a tick before it."""
    env["KSCOPE_SPAWNED_AFTER_NS"] = str(time.time_ns() - 50_000_000)
    return env


def _stamped_start_ns() -> int:
    """The time :func:`stamp_child` set, which is before this process started and so errs the safe
    way; 0 when there is none or it is in the future."""
    try:
        stamped = int(os.environ.get("KSCOPE_SPAWNED_AFTER_NS", ""))
    except ValueError:
        return 0
    return stamped if 0 < stamped <= time.time_ns() else 0


# taken at import: a process's code loads after its start (lane workers are spawned, each with its own)
_STARTED_NS = _process_start_ns()


def _started_ns() -> int:
    return _STARTED_NS


def _root_ids() -> tuple:
    """Where this package's and rsi_core's code is, by directory identity: a tree swapped under the
    same path (a symlink retargeted, a directory renamed into place) is another directory."""
    import rsi_core
    from ..statkey import inode_key
    out = []
    for d in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
              os.path.dirname(os.path.abspath(rsi_core.__file__))):
        try:
            out.append((os.path.realpath(d), *inode_key(os.stat(d))))
        except OSError:
            out.append((d, None, None))
    return tuple(out)


# the code's place when this module loads, which is when the serve loads its ops
_ROOTS_AT_IMPORT = _root_ids()


def _place(p: str, roots: list) -> str:
    """``p`` as its directory's label and its path under it (the longest directory that holds it),
    so a checkout elsewhere names the file alike; ``p`` itself when no directory holds it."""
    held = [(len(root), label, root) for label, root in roots if p.startswith(os.path.join(root, ""))]
    if not held:
        return p
    _n, label, root = max(held)
    return label + "/" + os.path.relpath(p, root).replace(os.sep, "/")


def _code_state() -> list:
    """``_CODE``, computed on the first call (the lock held)."""
    if not _CODE:
        try:
            files = _code_files()
            roots = _code_roots()
            keys = [stat_key(p) for p in files]
            h, c = hashlib.sha256(), hashlib.sha256()
            for p in files:
                with open(p, "rb") as f:
                    d = hashlib.sha256(f.read()).digest()
                h.update(os.fsencode(p) + b"\0" + d)
                c.update(os.fsencode(_place(p, roots)) + b"\0" + d)
            started = _started_ns()
            fresh = _root_ids() == _ROOTS_AT_IMPORT and all(k is not None and k[4] < started for k in keys)
            _CODE[:] = [h.hexdigest() if fresh else None, list(zip(files, keys)),
                        c.hexdigest() if fresh else None]
        except Exception:                        # a file that does not read: nothing on disk, once
            _CODE[:] = [None, [], None]
    elif _CODE[0] is not None and any(stat_key(p) != k for p, k in _CODE[1]):
        _CODE[0] = _CODE[2] = None
    return _CODE


def code_digest() -> Optional[str]:
    """The code's digest, or None (keep nothing on disk) when any of its files is newer than this
    process, moved since the digest was taken, or did not read, or when the code's directories are
    not the ones this module loaded from: the code running may not be what the files say."""
    with _CODE_LOCK:
        return _code_state()[0]


def content_digest() -> Optional[str]:
    """:func:`code_digest` of the same files by their bytes and their place under their directory,
    never their absolute path, for a digest that lands in content: a patch's version id carries the
    latency snapshot's, and two checkouts of one tree must agree on it. None whenever code_digest is
    None. Computed in code_digest's one pass, which the zygote warms."""
    with _CODE_LOCK:
        return _code_state()[2]


# ------------------------------------------------ the disk
def disk_dir(cfg) -> Optional[str]:
    """The current kernel's own product directory, or the standalone library's memo."""
    wd = getattr(cfg, "workdir", None)
    if os.environ.get("KSCOPE_PIPE_MEMO") == "0" or not isinstance(wd, str) or not wd:
        return None
    owner = product_cache.current()
    if owner is not None:
        if owner.directory is None:
            return None
        parent, name = os.path.split(owner.directory)
        products, _why = _checked_dir(parent, name, 'kernel products', 'the kernel workdir')
        if products is None:
            return None
        path, _why = _checked_dir(products, 'sass-pipe', 'kept-answer directory', 'kernel products', create=False)
        return path
    path, _why = _checked_dir(wd, DIR, "kept-answer directory", "the server workdir", create=False)
    return path


def clear(cfg) -> None:
    """Remove kept derived user listings after deletion has retired their writers.

    Answers are shared by content across kernels, so deleting a kernel clears the whole memo.
    Unrelated readers can compute their answers again.
    """
    work = getattr(cfg, "workdir", None)
    if not work:
        return
    path, why = _checked_dir(work, DIR, "kept-answer directory", "the server workdir", create=False)
    if path is None:
        raise ValueError(why)
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass


def engine() -> tuple:
    """The sass engine this process would start (``rsi_core.paths.sass_bin``) by its bytes, or why
    there is none: the port maps' decode can run it, so an answer names it."""
    from rsi_core import paths
    try:
        return ("sass", identity.tool(paths.sass_bin()))
    except (OSError, paths.Unresolved) as e:
        return ("no sass engine", type(e).__name__)


def disk_key(key: tuple) -> Optional[str]:
    """The answer's name on disk, or None when this process cannot say which code it runs."""
    if not code_identity.known():
        return None
    return hashlib.sha256(repr(key + (engine(),)).encode()).hexdigest()


def get(d: str, dk: str) -> Optional[dict]:
    """The answer kept under ``dk`` while the code that computed it is this process's code."""
    path = os.path.join(d, dk[:40] + ".pz")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    try:
        head, _, body = raw.partition(b"\n")
        name, _, code = head.decode().partition(" ")
        if name != dk:
            raise ValueError("another answer's key")
        if not code_identity.holds(d, code):
            return None                    # other code computed it: a miss, kept for that code
        # an answer is plain data, so a body that names any class is refused unmade
        hit = plain_pickle.loads(zlib.decompress(body))
        if not isinstance(hit, dict):
            raise ValueError("not an answer")
    except Exception:
        # a torn or foreign file is dropped, and the model answers
        with contextlib.suppress(OSError):
            os.unlink(path)
        return None
    identity.mark_used(path)
    return hit


def put(d: str, dk: str, hit: dict) -> None:
    try:
        parent, comp = os.path.split(d)
        if _checked_dir(parent, comp, "kept-answer directory", "the server workdir")[0] is None:
            return
        code = code_identity.record(d)
        if code is None:
            return
        blob = f"{dk} {code}".encode() + b"\n" + zlib.compress(
            pickle.dumps(hit, protocol=pickle.HIGHEST_PROTOCOL), 1)
        # no fsync: a kept answer the model computes again
        atomic_write_bytes(os.path.join(d, dk[:40] + ".pz"), blob, create_mode=0o600, fsync=False)
        identity.sweep(d, max_bytes=DISK_CAP, every_s=SWEEP_EVERY_S)
    except Exception:
        pass                    # a full or read-only disk only loses the answer for next time


#: contract words that say a lookup failed (pipemodel.contract_floors, _contract_edges), not that the
#: data has none: such an answer is not kept on disk, so the next process asks again
_CONTRACT_FAILED = ("timing/contract.py does not load", "NVIDIA's floors are not readable",
                    "the contract lookup failed")


def keepable(hit: dict, failed: bool, canon: str, key: tuple, dk: str) -> bool:
    """Whether an answer may outlive this process. Not when a lookup failed for a reason the data
    does not explain (``failed``: the class table did not read, or a bank law gave no bank answer
    though the port map's schema is there), or the contract lookup failed though its floor files
    are there, which the next run may not (a floor file that is not there is the data's own answer,
    which its arrival changes through the key); not when the code or a data file
    changed, appeared or went while the model ran (the answer may come from the new one, its name
    from the old); and not once a data file changed under this process (the model's caches may hold
    the old bytes)."""
    if failed or disk_key(key) != dk:
        return False
    # key[1] is the data stamp and key[4] the contract's files by content (pipe_ops' key)
    stamp, paths = _data_stamp(canon)
    contract, cpaths = _by_content(pipemodel.contract_stamp())
    if stamp != key[1] or contract != key[4] or not _fresh(paths + cpaths):
        return False
    return not contract_failed(hit)


def contract_failed(hit: dict) -> bool:
    """Whether the answer's contract lookup failed though its floor files are there, which the
    next run may not: such an answer is kept neither in memory nor on disk. A floor file that is
    not there is the data's own answer, which its arrival changes through the key."""
    reason = (hit.get("contract") or {}).get("reason") if isinstance(hit.get("contract"), dict) else None
    if not (isinstance(reason, str) and reason.startswith(_CONTRACT_FAILED)):
        return False
    try:
        floors = [os.path.abspath(p) for p in pipemodel.contract_module().paths()]
    except Exception:
        return True
    return all(os.path.lexists(p) for p in floors)
