"""Strict storage wrapper for scheduler artifacts.

The logical artifact name stays unchanged when its bytes move from ``NAME``
to ``NAME.zst``.  Readers accept either representation, reject divergent
coexisting aliases, and expose the decompressed byte stream.  Compressed
artifacts must be one checksummed zstd frame; decompression is bounded and
the zstd process must consume the complete frame successfully.
"""

from __future__ import annotations

import copyreg
import gc
import hashlib
import importlib
import io
import os
import pickle
try:
    import pwd
except ImportError:  # non-POSIX
    pwd = None
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Iterator, TextIO

from rsi_core import plain_pickle

ZSTD_LEVEL = 9
DEFAULT_MAX_BYTES = 16 << 30
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_CHUNK = 1 << 20
_ZSTD_MEMORY_LIMIT = "128MB"


class ArtifactError(RuntimeError):
    """A scheduler artifact is ambiguous, corrupt, or unsafe to decode."""


_GC_DEPTH = 0


@contextmanager
def gc_disabled() -> Iterator[None]:
    """Run a bulk-allocation section with the cycle collector parked
    (re-entrant): unpickling pred_floors.pkl builds ~12.8M containers and no
    garbage, 73.5 s CPU with the collector on, 4.9 s off."""
    global _GC_DEPTH
    outermost = _GC_DEPTH == 0
    was_enabled = outermost and gc.isenabled()
    _GC_DEPTH += 1
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        _GC_DEPTH -= 1
        if was_enabled:
            gc.enable()


def _stat_key(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _key(path: Path) -> tuple[int, int, int, int, int]:
    return _stat_key(path.stat())


def _aliases(path: str | os.PathLike[str]) -> tuple[Path, Path, bool]:
    requested = Path(os.path.expanduser(os.fspath(path)))
    explicit_zstd = requested.suffix == ".zst"
    raw = Path(os.fspath(requested)[:-4]) if explicit_zstd else requested
    return raw, Path(f"{raw}.zst"), explicit_zstd


def alias_paths(path: str | os.PathLike[str]) -> tuple[str, str]:
    """(raw, compressed): the two files :func:`resolve` may read for a logical name, so a caller that
    vouches for what a load read can name the one that is absent too (one appearing beside the other
    changes what resolve reads, or makes it refuse)."""
    raw, compressed, _ = _aliases(path)
    return str(raw), str(compressed)


class _LimitedReader(io.RawIOBase):
    def __init__(self, pipe: BinaryIO, limit: int, label: str) -> None:
        super().__init__()
        self.pipe = pipe
        self.limit = limit
        self.label = label
        self.total = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer)
        if not view:
            return 0
        data = self.pipe.read(min(len(view), self.limit - self.total + 1))
        self.total += len(data)
        if self.total > self.limit:
            raise ArtifactError(
                f"{self.label} exceeds {self.limit:,} decompressed bytes"
            )
        view[: len(data)] = data
        return len(data)


def _inspect_zstd(stream: BinaryIO, size: int, path: Path, max_bytes: int) -> None:
    """Require one complete, checksummed ordinary zstd frame."""

    def read_exact(n: int) -> bytes:
        data = stream.read(n)
        if len(data) != n:
            raise ArtifactError(f"truncated zstd artifact: {path}")
        return data

    def skip(n: int) -> None:
        if stream.seek(n, os.SEEK_CUR) > size:
            raise ArtifactError(f"truncated zstd artifact: {path}")

    stream.seek(0)
    if read_exact(4) != _ZSTD_MAGIC:
        raise ArtifactError(f"invalid zstd magic: {path}")
    descriptor = read_exact(1)[0]
    if descriptor & 0x18:
        raise ArtifactError(f"invalid zstd frame descriptor: {path}")
    single_segment = bool(descriptor & 0x20)
    if not descriptor & 0x04:
        raise ArtifactError(f"zstd artifact has no content checksum: {path}")
    if not single_segment:
        read_exact(1)  # window descriptor
    read_exact((0, 1, 2, 4)[descriptor & 0x03])
    content_flag = descriptor >> 6
    content_size_bytes = (1 if single_segment else 0, 2, 4, 8)[content_flag]
    content_size = int.from_bytes(read_exact(content_size_bytes), "little")
    if content_size_bytes == 2:
        content_size += 256
    if content_size_bytes and content_size > max_bytes:
        raise ArtifactError(f"artifact {path} exceeds {max_bytes:,} decompressed bytes")
    while True:
        block = int.from_bytes(read_exact(3), "little")
        last, block_type, block_size = block & 1, (block >> 1) & 3, block >> 3
        if block_type == 3:
            raise ArtifactError(f"reserved zstd block type: {path}")
        skip(1 if block_type == 1 else block_size)
        if last:
            break
    read_exact(4)  # content checksum
    if stream.tell() != size:
        raise ArtifactError(f"zstd artifact has trailing data or frames: {path}")
    stream.seek(0)


@contextmanager
def _open_physical(path: Path, max_bytes: int, seen: list | None = None) -> Iterator[BinaryIO]:
    if max_bytes < 0:
        raise ValueError("max_bytes must be nonnegative")
    try:
        physical = path.open("rb", buffering=0)
    except FileNotFoundError:
        raise FileNotFoundError(f"scheduler artifact missing: {path}") from None
    with physical:
        before = _stat_key(os.fstat(physical.fileno()))
        if _key(path) != before:
            raise ArtifactError(f"scheduler artifact changed while opening: {path}")
        if seen is not None:
            # the stat key of the very file the bytes come from, for a cache that keys on it
            seen.append(before)
        magic = physical.read(4)
        physical.seek(0)
        compressed = magic == _ZSTD_MAGIC
        if path.suffix == ".zst" and not compressed:
            raise ArtifactError(f"invalid zstd magic: {path}")
        if not compressed:
            if before[2] > max_bytes:
                raise ArtifactError(
                    f"scheduler artifact {path} exceeds {max_bytes:,} bytes"
                )
            stream: BinaryIO = io.BufferedReader(physical, _CHUNK)
            try:
                yield stream
            finally:
                stream.close()
        else:
            _inspect_zstd(physical, before[2], path, max_bytes)
            binary = shutil.which("zstd")
            if binary is None:
                raise ArtifactError("compressed scheduler artifacts require zstd")
            with tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(
                    [binary, "-q", "-d", "-c", f"-M{_ZSTD_MEMORY_LIMIT}"],
                    stdin=physical,
                    stdout=subprocess.PIPE,
                    stderr=errors,
                )
                assert process.stdout is not None
                stream = io.BufferedReader(
                    _LimitedReader(process.stdout, max_bytes, f"artifact {path}"),
                    _CHUNK,
                )
                try:
                    yield stream
                    while stream.read(_CHUNK):
                        pass
                except BaseException:
                    process.kill()
                    process.wait()
                    raise
                finally:
                    stream.close()
                    process.stdout.close()
                returncode = process.wait()
                if returncode:
                    errors.seek(0)
                    detail = errors.read(_CHUNK).decode("utf-8", "replace").strip()
                    raise ArtifactError(
                        f"zstd failed for {path} (rc={returncode}): {detail}"
                    )
        try:
            after = _key(path)
        except OSError as exc:
            raise ArtifactError(
                f"scheduler artifact changed while open: {path}"
            ) from exc
        if before != after:
            raise ArtifactError(f"scheduler artifact changed while open: {path}")


def _logical_digest(path: Path, max_bytes: int) -> tuple[int, bytes]:
    digest = hashlib.sha256()
    total = 0
    with _open_physical(path, max_bytes) as stream:
        for data in iter(lambda: stream.read(_CHUNK), b""):
            total += len(data)
            digest.update(data)
    return total, digest.digest()


_ALIAS_CACHE: set[tuple[tuple[int, ...], tuple[int, ...], int]] = set()


def resolve(path: str | os.PathLike[str], max_bytes: int = DEFAULT_MAX_BYTES) -> Path:
    """Resolve a logical raw/``.zst`` name to one physical artifact."""
    raw, compressed, explicit_zstd = _aliases(path)
    raw_exists = os.path.lexists(raw)
    compressed_exists = os.path.lexists(compressed)
    if raw_exists and compressed_exists:
        key = (_key(raw), _key(compressed), max_bytes)
        if key not in _ALIAS_CACHE:
            if _logical_digest(raw, max_bytes) != _logical_digest(
                compressed, max_bytes
            ):
                raise ArtifactError(
                    f"divergent scheduler artifact aliases: {raw} and {compressed}"
                )
            if len(_ALIAS_CACHE) >= 128:
                _ALIAS_CACHE.clear()
            _ALIAS_CACHE.add(key)
    if explicit_zstd:
        return compressed
    if raw_exists:
        return raw
    return compressed if compressed_exists else raw


def exists(path: str | os.PathLike[str], max_bytes: int = DEFAULT_MAX_BYTES) -> bool:
    """Whether one unambiguous raw or compressed artifact exists."""
    return resolve(path, max_bytes).is_file()


@contextmanager
def open_artifact(
    path: str | os.PathLike[str],
    mode: str = "rb",
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    seen: list | None = None,
) -> Iterator[BinaryIO | TextIO]:
    """Open an unambiguous artifact as its decompressed logical stream. ``seen``: a list the
    stat key of the file read is appended to; it is the same when the stream ends."""
    if mode not in ("r", "rb"):
        raise ValueError("scheduler artifacts can only be opened for reading")
    physical = resolve(path, max_bytes)
    with _open_physical(physical, max_bytes, seen) as binary:
        if mode == "rb":
            yield binary
        else:
            text = io.TextIOWrapper(binary, encoding="utf-8")
            try:
                yield text
            finally:
                text.detach()


#: The artifact classes written in Python whose pickles make them bare, through NEWOBJ and then BUILD,
#: as the default reduce does. A pickle never calls one, so its __init__ never runs on a load.
_ARTIFACT_CLASSES = frozenset({
    ("predict_stall", "Tables"),
    ("predict_stall", "PairFloors"),
    ("predict_stall", "ExactFloors"),
    ("analyze_deps", "Stats"),
})

#: The artifact classes written in Python whose own __reduce_ex__ calls them with their contents.
_ARTIFACT_CALLED = frozenset({
    ("floor_bounds", "FloorTable"),
    ("floor_bounds", "FloorGroup"),
    ("floor_bounds", "_State"),
})

#: Globals admitted as they are: array.array, a C type whose attributes cannot be set and which
#: array's own reconstructor checks for, and that reconstructor.
_ARTIFACT_CALLABLES = frozenset({
    ("array", "array"),
    ("array", "_array_reconstructor"),
})


def _stand_in(cls: type, called: bool, real: dict) -> type:
    """The class a load gets in place of the class ``cls``, which is written in Python, so a BUILD
    on it would set attributes on it for the whole process.

    NEWOBJ on it, or a call, makes an instance of ``cls`` itself: ``cls(*args)`` when ``called``,
    since that is how such a class's pickle remakes it, and else ``cls.__new__(cls)`` with no
    arguments, so a pickle that calls ``Tables(path, arch)`` never runs __init__ on a path of its
    choosing. A pickle that BUILDs the class sets attributes on the stand-in and never on ``cls``,
    which every floor chain in the process reads. ``real`` maps the load's stand-ins to their
    classes, and a call gets the real class for a stand-in argument, so ``defaultdict(Counter)``
    keeps Counter as its default factory and pickles again."""
    def __new__(_stand_in, *args, **kwargs):
        if called:
            return cls(*(real.get(a, a) if isinstance(a, type) else a for a in args), **kwargs)
        if args or kwargs:
            raise pickle.UnpicklingError(
                f"the pickle calls {cls.__qualname__} with arguments, which its writer never does"
            )
        return cls.__new__(cls)

    stand_in = type(cls.__name__, (), {"__new__": __new__})
    real[stand_in] = cls
    return stand_in

#: A deps pickle written by analyze_deps run as a script names its Stats ``__main__.Stats``.
#: Plain pickle found that name in the reader's own ``__main__``, where build_latency_tables imports
#: analyze_deps.Stats for the purpose, so it is read as that class. ``__main__`` admits no other name.
_ARTIFACT_ALIASES = {("__main__", "Stats"): ("analyze_deps", "Stats")}

#: numpy pickles a scalar such as np.int64(6) as ``scalar(dtype('i8', False, True), <its bytes>)``,
#: with a BUILD of the dtype's state between, and floor tables hold such numbers (see
#: test_role_floors' held pair). These names are read with _DtypeName and _numpy_number, never with
#: numpy's own dtype and scalar: a dtype's state can give it object items behind a number kind, and
#: then a scalar of it hands back a pointer the pickle's bytes chose.
_NUMPY_SCALARS = frozenset({("numpy._core.multiarray", "scalar"), ("numpy.core.multiarray", "scalar")})
_NUMBER_DTYPE = re.compile(r"[biufc][0-9]{1,2}")


def _shown(value: Any) -> str:
    """A refused value, for a message: a short repr of a string or number, else its type's name only.
    The repr of a pickle's tuples can be exponential, because a pickle may share one tuple twice at
    each of many levels."""
    if isinstance(value, (str, bytes, int, float)):
        return repr(value)[:80]
    return f"a {type(value).__name__}"


class _DtypeName:
    """What a pickle's ``numpy.dtype(name, align, copy)`` gives: a number type's name and, from the
    BUILD that follows, its byte order. A state that sets anything else (a subarray, fields) is
    refused, and _numpy_number makes the dtype afresh from the name, so no pickle sets state on a
    numpy dtype."""

    __slots__ = ("name", "order")

    def __init__(self, name: Any, align: Any = False, copy: Any = False) -> None:
        if not isinstance(name, str) or not _NUMBER_DTYPE.fullmatch(name):
            raise pickle.UnpicklingError(f"artifact_io admits numpy number dtypes only, not {_shown(name)}")
        self.name, self.order = name, "="

    def __setstate__(self, state: Any) -> None:
        if not (isinstance(state, tuple) and len(state) >= 4 and state[1] in ("<", ">", "|", "=")
                and state[2] is None and state[3] is None):
            raise pickle.UnpicklingError(f"artifact_io admits a plain number dtype's state only, not {_shown(state)}")
        self.order = state[1]


def _numpy_number(dtype: Any, data: Any) -> Any:
    """numpy's scalar reconstructor for number dtypes only, because a scalar of an object dtype
    would hand back whatever object the pickle carries."""
    import numpy

    name, order = getattr(dtype, "name", None), getattr(dtype, "order", None)   # unset after a bare NEWOBJ
    if (not isinstance(dtype, _DtypeName) or not isinstance(data, bytes) or not isinstance(name, str)
            or not _NUMBER_DTYPE.fullmatch(name) or order not in ("<", ">", "|", "=")):
        raise pickle.UnpicklingError(f"artifact_io admits numpy scalars of number dtypes only, not {_shown(dtype)}")
    made = numpy.dtype(order + name)
    if made.kind not in "biufc" or len(data) != made.itemsize:
        raise pickle.UnpicklingError(f"artifact_io admits numpy scalars of number dtypes only, not {made!r}")
    return numpy.frombuffer(data, made)[0]


def _maker(name: str, make: Any) -> type:
    """A class a load gets in place of the function ``make``: a call makes what ``make`` makes, and a
    BUILD on it sets attributes on this class, never on the function."""
    return type(name, (), {"__new__": lambda _maker, *args: make(*args)})


class _ArtifactUnpickler(pickle.Unpickler):
    """Restricted unpickler for scheduler/corpus artifacts (#sass-isa pickle hardening): the plain
    types of rsi_core.plain_pickle, numpy's numbers and the globals above, each class and function
    through a stand-in made once per name and load, never another global. It reads its stream as it
    goes, as plain ``pickle.load`` does, so a load never holds the artifact's whole decompressed
    bytes beside the value it builds. A persistent id is refused by pickle itself, and load_pickle
    refuses extension codes."""

    _PLAIN = plain_pickle.class_table()

    def __init__(self, file: Any) -> None:
        super().__init__(file)
        self._found: dict = {}   # (module, name) -> what find_class gave, so a name read again makes no new class
        self._real: dict = {}    # this load's stand-ins -> their classes

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self._found:
            self._found[module, name] = self._admit(module, name)
        return self._found[module, name]

    def _admit(self, module: str, name: str) -> Any:
        cls = self._PLAIN.get((module, name))
        if isinstance(cls, type):
            # Counter is written in Python, so a BUILD could change it; defaultdict takes a default
            # factory, which may be Counter's stand-in. Each plain type a pickle names is called.
            return _stand_in(cls, True, self._real)
        if (module, name) == ("numpy", "dtype"):
            return _DtypeName
        if (module, name) in _NUMPY_SCALARS:
            return _maker("scalar", _numpy_number)
        key = _ARTIFACT_ALIASES.get((module, name), (module, name))
        if key in _ARTIFACT_CALLABLES:
            return getattr(importlib.import_module(key[0]), key[1])
        if key in _ARTIFACT_CLASSES or key in _ARTIFACT_CALLED:
            obj = getattr(importlib.import_module(key[0]), key[1])
            if isinstance(obj, type):
                return _stand_in(obj, key in _ARTIFACT_CALLED, self._real)
        raise pickle.UnpicklingError(
            f"the pickle names {module}.{name}, which artifact_io does not admit"
        )


def load_pickle(
    path: str | os.PathLike[str], *, max_bytes: int = DEFAULT_MAX_BYTES,
    seen: list | None = None,
) -> Any:
    """Load exactly one pickle and reject logical bytes after it. ``seen``: as open_artifact's,
    the stat key of the file the pickle was read from."""
    try:
        with open_artifact(path, max_bytes=max_bytes, seen=seen) as stream, gc_disabled():
            # An EXT opcode takes an object from copyreg's extension cache without find_class
            # (see rsi_core.plain_pickle). Nothing here registers an extension, so a process whose
            # cache holds one reads no artifact, as corpus135.load_chunk does.
            if copyreg._extension_cache:
                raise pickle.UnpicklingError("copyreg's extension cache is not empty")
            value = _ArtifactUnpickler(stream).load()
            # the unpickler reads no further than the pickle's STOP
            if stream.read(1):
                raise ArtifactError(f"pickle artifact has trailing bytes: {path}")
            return value
    except ArtifactError:
        raise
    except (EOFError, MemoryError, RecursionError, OSError, pickle.UnpicklingError, ValueError, TypeError,
            AttributeError, ImportError, IndexError) as exc:
        raise ArtifactError(f"invalid pickle artifact {path}: {exc}") from exc


def dump_pickle_atomic(value: Any, path: str | os.PathLike[str]) -> None:
    """Atomically write one raw or level-9 checksummed zstd pickle."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb", buffering=0) as output:
            if destination.suffix != ".zst":
                pickle.dump(value, output, protocol=5)
            else:
                binary = shutil.which("zstd")
                if binary is None:
                    raise ArtifactError("compressed scheduler artifacts require zstd")
                with tempfile.TemporaryFile() as errors:
                    process = subprocess.Popen(
                        [binary, "-q", f"-{ZSTD_LEVEL}", "--check", "-c"],
                        stdin=subprocess.PIPE,
                        stdout=output,
                        stderr=errors,
                    )
                    assert process.stdin is not None
                    try:
                        pickle.dump(value, process.stdin, protocol=5)
                        process.stdin.close()
                    except BaseException:
                        process.kill()
                        process.wait()
                        raise
                    returncode = process.wait()
                    if returncode:
                        errors.seek(0)
                        detail = errors.read(_CHUNK).decode("utf-8", "replace").strip()
                        raise ArtifactError(
                            f"zstd writer failed for {destination} "
                            f"(rc={returncode}): {detail}"
                        )
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def paths(directory: str | os.PathLike[str], suffix: str) -> list[str]:
    """List logical artifacts once, including compressed-only aliases."""
    root = Path(os.path.expanduser(os.fspath(directory)))
    logical = {
        Path(os.fspath(path)[:-4]) if path.name.endswith(f"{suffix}.zst") else path
        for path in root.iterdir()
        if path.name.endswith(suffix) or path.name.endswith(f"{suffix}.zst")
    }
    result = sorted(map(os.fspath, logical))
    for path in result:
        resolve(path)
    return result


# Construction fast-load cache: pickles of derived state (rw_synth tier, floor
# tables) keyed on every input that shaped them. A miss or read error rebuilds,
# so the cache only makes construction faster. SASS_SCHED_FASTLOAD=0 disables it.
# A lane writes its entries to the lanes folder, never to the shared one (see Lanes below).

_FASTLOAD_ENV = "SASS_SCHED_FASTLOAD"
#: the fast-load folder itself, when it is not the bundle's own _fastload: a self-host release's guest folder, which
#: its bake fills and a guest serve reads (KernelScope's guest builds)
_FASTLOAD_DIR_ENV = "SASS_SCHED_FASTLOAD_DIR"
#: env knobs that change how scheduler state is derived; part of every key
KNOB_PREFIXES = ("CONS_", "LIFT_", "FLOOR_", "PF_", "SASS_SCHED_",
                  "SASS_RW_")
KNOB_NAMES = ("SAFEFIX", "FIX_FSEL", "PRED_FLOORS", "EXACT_FLOORS",
               "ALLOW_RW_NARROWING")
# storage and retention knobs do not derive table values
_CACHE_CONTROL_ENV = frozenset((_FASTLOAD_ENV, _FASTLOAD_DIR_ENV, "SASS_RW_SYNTH_DIR",
                               "SASS_RW_VERBOSE",
                               "SASS_SCHED_CACHE", "SASS_SCHED_DIGEST_DIR",
                               "SASS_SCHED_QUIET",
                               "SASS_SCHED_MEM_ARCHES",
                               "SASS_SCHED_FASTLOAD_KEEP_DAYS",
                               "SASS_SCHED_FASTLOAD_MAX_GB",
                               # the Rust scheduler's switch and library path:
                               # it runs on these same tables, so neither
                               # derives them, and an explicit "0" keys as unset
                               "SASS_SCHED_RS", "SASS_SCHED_RS_NATIVE_LIB"))


def fastload_enabled(base: str | None = None) -> bool:
    """Whether the cache is on for the bundle at ``base`` (None: the installed one). SASS_SCHED_FASTLOAD=0
    turns it off, and so does, for a lane, a lanes folder that is the shared folder or lies inside it,
    because nothing of a lane's may reach the shared folder."""
    if os.environ.get(_FASTLOAD_ENV, "1") == "0":
        return False
    if _explicit_fastload_dir():
        return True
    d = _bundle_fastload_dir(base)
    if not _is_lane(d):
        return True
    lanes = os.path.realpath(FASTLOAD_LANES)      # a lane's d is the shared folder
    try:
        return not (_same_folder(lanes, d) or _under(lanes, os.path.realpath(d)))
    except OSError:
        return False


def _rsi_core(name: str):
    """rsi_core's module ``name``, "paths", "identity", "serve_mode" or "io"; a run with no venv
    finds it through tools/'s rsi_core link."""
    try:
        return _import_rsi_core(name)
    except ImportError:
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return _import_rsi_core(name)


def _import_rsi_core(name: str):
    # plain imports, not importlib, so a reader of import statements sees each edge
    if name == "paths":
        from rsi_core import paths
        return paths
    if name == "serve_mode":
        from rsi_core import serve_mode
        return serve_mode
    if name == "io":
        from rsi_core import io
        return io
    from rsi_core import identity
    return identity


def _explicit_fastload_dir() -> str:
    return os.environ.get(_FASTLOAD_DIR_ENV, "").strip()


def _bundle_fastload_dir(base: str | None) -> str:
    """The bundle's own fast-load folder, ``<bundle>/_fastload`` (the installed bundle's for None),
    or ``SASS_SCHED_FASTLOAD_DIR`` when explicitly set."""
    moved = _explicit_fastload_dir()
    if moved:
        return os.path.expanduser(moved)
    if not base:
        base = _rsi_core("paths").sched_data_dir()
    return os.path.join(os.path.expanduser(base), "_fastload")


def fastload_dir(base: str | None = None) -> str:
    """The fast-load folder this process writes its entries to and reads them from:
    ``SASS_SCHED_FASTLOAD_DIR`` when set, else ``<bundle>/_fastload``, but a lane's (_is_lane)
    is the lanes folder, ``FASTLOAD_LANES`` with its links followed. A lane also reads floor tables
    from the shared folder (_fastload_find). The folder is storage only, so it names nothing in a
    key (_CACHE_CONTROL_ENV), and a key names its bundle, so two bundles' entries never meet."""
    d = _bundle_fastload_dir(base)
    if _explicit_fastload_dir():
        return d
    return os.path.realpath(FASTLOAD_LANES) if _is_lane(d) else d


# Lanes. A box laid out for releases has a release root under the account's home, rsi-releases or
# rsi-release-sources, the folders a release deploy installs its trees into, and a sass-isa tree under
# either is a release tree. On such a box the release trees keep their fast-load entries in the shared
# folder, ~/stall_data/_fastload, and any other tree that reads that bundle (a development worktree, a
# test run's checkout) is a lane: it reads the shared folder's floor tables, read only, and writes
# everything it builds to the lanes folder, which every lane shares and which has a sweep of its own
# (_fastload_sweep), so that no lane changes a byte, name or time in the shared folder. A box
# with no release root, such as a plain install that keeps its bundle at ~/stall_data, has no lanes,
# and nor does a process whose bundle is elsewhere (its own SASS_SCHED_DATA, a self-host release's
# <release>/sched, or an explicit SASS_SCHED_FASTLOAD_DIR): each writes its bundle's own folder.

def _account_home() -> str:
    """The account's home from the password database, because preview builds and the tests' conftest
    move HOME; HOME only for a uid the database does not know (a container's)."""
    if pwd is not None:
        try:
            return pwd.getpwuid(os.getuid()).pw_dir
        except KeyError:
            pass
    return os.path.expanduser("~")


ACCOUNT_HOME = _account_home()
#: the folder every lane writes to, followed through links (outside every bundle, so no bundle
#: copier sees it)
FASTLOAD_LANES = os.path.join(ACCOUNT_HOME, ".cache", "kernelgod", "fastload-lanes")
#: the LEG marker: the path of a file that a long job on the box (a test run that reads the lanes
#: folder, say) keeps beginning with b"LEG" while it runs, so that no lanes sweep removes an entry
#: the job may still read. None takes the path from KG_FASTLOAD_LEG_MARKER, and with neither set no
#: marker holds a lanes sweep back.
LEG_MARKER: str | None = None
_LEG_MARKER_ENV = "KG_FASTLOAD_LEG_MARKER"
#: the release roots: the folders under the account's home that hold release trees, which write the
#: shared folder. A box with neither has no lanes (_release_layout).
_RELEASE_ROOTS = ("rsi-releases", "rsi-release-sources")


def _under(path: str, root: str) -> bool:
    """Whether ``path`` is ``root`` or lies inside it, as spelled."""
    rel = os.path.relpath(path, root)
    return rel != os.pardir and not rel.startswith(os.pardir + os.sep)


def _same_folder(a: str, b: str) -> bool:
    """Whether ``a`` and ``b`` name one folder: the same real path, or the same device and inode (a
    bind mount). A missing folder is no match; any other stat error raises."""
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        sa, sb = os.stat(a), os.stat(b)
    except FileNotFoundError:
        return False
    return (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)


_RELEASE_TREE: dict = {}    # (_SASS_ISA, ACCOUNT_HOME) -> _release_tree's answer, asked once


def _release_tree() -> bool:
    """Whether this file's sass-isa tree lies under ~/rsi-releases or ~/rsi-release-sources, the tree
    and the roots each taken as spelled and with their links resolved. A tree does not move under a
    running process, so the answer is kept, and a cache lookup resolves no path for it again."""
    key = (_SASS_ISA, ACCOUNT_HOME)
    if key not in _RELEASE_TREE:
        trees = (_SASS_ISA, os.path.realpath(_SASS_ISA))
        roots = [f(os.path.join(ACCOUNT_HOME, r)) for r in _RELEASE_ROOTS
                 for f in (os.path.abspath, os.path.realpath)]
        _RELEASE_TREE[key] = any(_under(t, r) for t in trees for r in roots)
    return _RELEASE_TREE[key]


def _release_layout() -> bool:
    """Whether this box is laid out for releases: a release root (_RELEASE_ROOTS) exists under the
    account's home, as a folder or a link. A missing root is none; any other stat error raises."""
    for root in _RELEASE_ROOTS:
        try:
            os.lstat(os.path.join(ACCOUNT_HOME, root))
        except FileNotFoundError:
            continue
        return True
    return False


def _is_lane(folder: str) -> bool:
    """Whether this process is a lane for the bundle fast-load folder ``folder``: it is the shared
    folder, ~/stall_data/_fastload, on a box laid out for releases, and this tree is no release tree.
    A doubt (an error) makes a lane, which only ever writes elsewhere."""
    try:
        return (_same_folder(folder, os.path.join(ACCOUNT_HOME, "stall_data", "_fastload"))
                and _release_layout() and not _release_tree())
    except Exception:
        return True


def is_lanes_folder(folder: str) -> bool:
    """Whether ``folder`` is the lanes folder, by its real path. A lanes folder that is the shared folder or lies
    in it is none, so its rules (an 8 GB cap among them) never reach the release tree's sweep of the shared
    folder; a lane writes nothing there (fastload_enabled)."""
    lanes = os.path.realpath(FASTLOAD_LANES)
    shared = os.path.realpath(os.path.join(ACCOUNT_HOME, "stall_data", "_fastload"))
    return os.path.realpath(folder) == lanes and not _under(lanes, shared)


def _leg_running() -> bool:
    """Whether a LEG runs on this box: LEG_MARKER (else KG_FASTLOAD_LEG_MARKER) begins with
    b"LEG", or it cannot be read for any reason but its absence."""
    marker = LEG_MARKER if LEG_MARKER is not None else os.environ.get(_LEG_MARKER_ENV, "").strip()
    if not marker:
        return False
    try:
        with open(os.path.expanduser(marker), "rb") as f:
            return f.read(3) == b"LEG"
    except FileNotFoundError:
        return False
    except OSError:
        return True


def env_knobs(rooted: bool = True) -> tuple:
    """Every env var that can shape scheduler-state derivation. A value that is an absolute path is
    written by rooted_path, so a bundle reached under another root (SASS_SCHED_DATA and
    SASS_RW_LEARNED of another release's folder) keys the same. ``rooted=False`` gives each value
    as set, for a key that lives only in this process (sass_sched.loader's engines)."""
    out = []
    for k, v in os.environ.items():
        if k.startswith(KNOB_PREFIXES) or k in KNOB_NAMES:
            if k not in _CACHE_CONTROL_ENV:
                out.append((k, rooted_path(v) if rooted and os.path.isabs(v) else v))
    return tuple(sorted(out))


# Rooted paths. A persisted key names each input by its content and by its path, and the path is
# written relative to the root it lies under, so one release's cache serves another whose files hold
# the same bytes in another folder. A self-host release is reached both through KG_HOME/current and
# through its own KG_HOME/releases/<id>, and the next release is a hard-linked copy of the whole
# release with only the changed files replaced (studio/cloud/selfhost/hotupdate.py:prepare).

#: the tags of the two roots: the scheduler bundle (SASS_SCHED_DATA) and the sass-isa tree this file
#: runs from, which holds the default schema tree and the files the code reads beside itself (the rw
#: trust table, the decoder's modifier order). A schema tree that SASS_RW_SYNTH_DIR moves elsewhere is
#: no root: that knob is storage (_CACHE_CONTROL_ENV), so it must move no name in a key, and a tables
#: key with a bundle inside the moved tree would otherwise change with it. The cost: a file under such a
#: tree keeps its absolute path as spelled, so two processes that spell one tree two ways (such as
#: /kg/current/served and /kg/releases/a/served) key the rw tier's evidence and answers files apart and
#: build each twice. No deploy in the tree spells one schema tree two ways.
BUNDLE_ROOT = "$SASS_SCHED_DATA"
_SASS_ISA_TAG = "$sass-isa"
_SASS_ISA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def schemas_root() -> str:
    """The schema tree, by sass_rw.schemas_root's rule: SASS_RW_SYNTH_DIR, else sass-isa/schemas
    beside this file's tools. The rule is written here a second time because importing sass_rw would
    load the classifier into every process that keys a cache, and sass_rw.py's bytes are bound into
    rowrw_trusted.json; tests/test_fastload_rooted.py holds the two equal."""
    default = os.path.join(_SASS_ISA, "schemas")
    return os.path.expanduser((os.environ.get("SASS_RW_SYNTH_DIR") or "").strip() or default)


def rooted_path(path) -> str:
    """``path`` written relative to the root it lies under, tagged by that root, such as
    "$SASS_SCHED_DATA/learned_rw_v3.json" or "$sass-isa/schemas/sm_100a/rw_synth.json.gz", and the
    root itself as its tag alone. A path under no root stays absolute. The bundle is tried first,
    then the sass-isa tree, so a file under both (a bundle kept inside the sass-isa tree) is the
    bundle's. At any one moment each tag names one root, so no two different files share a name;
    a key holds each file's size and digest beside its name, so it changes with the file's bytes.
    Each root is tried as spelled and with its links resolved, and the path itself is never
    resolved: KG_HOME/current/sched/x and the KG_HOME/releases/<id>/sched/x it leads to are both
    "$SASS_SCHED_DATA/x", whether SASS_SCHED_DATA names current/sched or releases/<id>/sched,
    while a file whose real path leaves every root (through a link to another disk) keeps its
    absolute path."""
    p = os.path.abspath(os.fspath(path))
    for tag, root in ((BUNDLE_ROOT, _rsi_core("paths").sched_data_dir()), (_SASS_ISA_TAG, _SASS_ISA)):
        for base in dict.fromkeys((os.path.abspath(root), os.path.realpath(root))):
            rel = os.path.relpath(p, base)
            if rel != os.pardir and not rel.startswith(os.pardir + os.sep):
                return tag if rel == os.curdir else tag + os.sep + rel
    return p


# Code identity. A persisted value the scheduler derives records the code that made it
# (code_identity, kept in a code_maps root beside the entries), and a lookup serves it only while
# that code is the code this process would make it with. Nobody lists the deriving modules, so a
# helper a builder calls is covered without its caller naming it.

#: The packages a scheduler computation never runs: the other units that load the scheduler
#: (sass-isa imports no other unit, root rule 1) and the repo's test runner. Each is left out
#: where this process loaded it, so another checkout's copy is found as well as this one's.
_LEFT_OUT_PACKAGES = ("kernelbox", "kerneltools", "lineinfo_split", "rsi_pytest")
_SCOPE: dict = {}       # a module's file -> whether code_identity names it
_LEFT: list = [None, ()]    # [the left-out packages' module objects, their directories]


def _left_out_roots() -> tuple:
    """The directories of the left-out packages as this process loaded them, each as written
    and with its links resolved, with a trailing separator. A package that loads later changes
    them, and every verdict is then taken again."""
    mods = tuple(sys.modules.get(name) for name in _LEFT_OUT_PACKAGES)
    if _LEFT[0] is None or any(a is not b for a, b in zip(mods, _LEFT[0])):
        roots = set()
        for m in mods:
            dirs = list(getattr(m, "__path__", None) or ())
            if not dirs and isinstance(getattr(m, "__file__", None), str):
                dirs = [os.path.dirname(m.__file__)]        # a plain module: its directory
            for d in dirs:
                if isinstance(d, str):
                    roots.update(os.path.join(f(d), "") for f in (os.path.abspath,
                                                                   os.path.realpath))
        _SCOPE.clear()
        _LEFT[:] = [mods, tuple(sorted(roots))]
    return _LEFT[1]


#: The repository's test directories: tests/ and the release's extra-tests/.
_TEST_DIRS = tuple(os.sep + name + os.sep for name in ("tests", "extra-tests"))


def _left_out(path: str, roots: tuple) -> bool:
    return (path.startswith(roots) or os.path.basename(path) == "conftest.py"
            or any(d in path for d in _TEST_DIRS))


def _in_scope(path: str) -> bool:
    """Whether code_identity names the module file ``path``: every file but those of the
    left-out packages and the repo's tests (a ``tests`` or ``extra-tests`` directory, or a
    ``conftest.py``). A file is left out only when it is out both as written and with its links
    resolved, so a doubt names it: naming a module costs a miss at most, and leaving out one a
    computation ran could serve its old answers."""
    roots = _left_out_roots()
    got = _SCOPE.get(path)
    if got is None:
        got = not (_left_out(os.path.abspath(path), roots)
                   and _left_out(os.path.realpath(path), roots))
        _SCOPE[path] = got
    return got


def code_identity():
    """The code a scheduler computation in this process can run (an rsi_core.identity Code), or
    None when it cannot be known. That is every loaded module but the other units' packages
    (``_LEFT_OUT_PACKAGES``), the repo's tests and the entry script: sass-isa may import no other
    unit (root rule 1), so leaving them out keeps an edit to KernelScope, or the script that
    differs between a server, a command and a pool worker, from missing the caches the others
    wrote. A script that computes a cached value does its work in a module. Everything else is
    named, wherever it was loaded from: a scheduler module
    reached through ``SASS_ISA_STALL``, the user site and ``PYTHONPATH`` included."""
    return _rsi_core("identity").code(entry=False, scope=_in_scope)


_MAPS: dict = {}


def code_maps(root, max_age_s: float | None = 30 * 86400):
    """The code maps of a persisted cache, kept in ``root`` (rsi_core.identity.CodeMaps over
    code_identity): ``save(code)`` returns the sha an entry records, and ``holds(sha)`` says
    whether the code that made such an entry is the code this process would make it with. A map
    no save or hold used for ``max_age_s`` is swept; None leaves that to the cache's own sweep."""
    root = os.fspath(root)
    maps = _MAPS.get((root, max_age_s))
    if maps is None:
        maps = _MAPS[(root, max_age_s)] = _rsi_core("identity").CodeMaps(
            root, code_of=lambda: code_identity(), max_age_s=max_age_s)
    return maps


def fastload_code_maps(directory: str):
    """The code maps of the fast-load entries in ``directory`` (a fastload_dir), kept beside them
    as ``<code sha>.json``: the directory stays flat, and the fast-load sweep retires a map as it
    retires an entry (a hit marks its map used)."""
    return code_maps(directory, max_age_s=None)


_DIGESTS: dict = {}


def _digest_dir() -> str:
    override = os.environ.get("SASS_SCHED_DIGEST_DIR")
    if override:
        return override
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "sass_sched", "digests")


def content_digest(path) -> str:
    """blake2b (hex) of a file's bytes, memoized in process and on disk under
    its full stat key, so a copy (new inode and ctime) is hashed once and a
    rewrite is hashed again. A stat taken within rsi_core.identity.RACY_NS of
    the file's last change is never memoized nor answered from a memo, because a
    second write in the same clock tick can keep every stat field. Raises
    OSError when the file changes mid-hash."""
    return content_digest_keyed(path)[1]


def _ns(ns, seconds) -> int:
    """A stat time in ns, from its float seconds when the stat result carries no ns field (one
    built from a 10-tuple)."""
    return ns if ns is not None else int(seconds * 1e9)


def content_digest_keyed(path) -> tuple:
    """``(stat key, content_digest)``: the digest and the stat key of the file it is the digest
    of, so a reader that keeps the key its bytes came from (``load_pickle(seen=)``) can prove
    they are the bytes this digest names."""
    real = os.path.realpath(path)
    st = os.stat(real)
    key = (real,) + _stat_key(st)
    changed = max(_ns(st.st_mtime_ns, st.st_mtime), _ns(st.st_ctime_ns, st.st_ctime))
    settled = time.time_ns() - changed >= _rsi_core("identity").RACY_NS
    got = _DIGESTS.get(real)
    if settled and got and got[0] == key:
        return key[1:], got[1]
    memo = os.path.join(_digest_dir(), hashlib.sha256(repr(key).encode()).hexdigest()[:32])
    got = ""
    if settled:
        try:
            with open(memo) as f:
                got = f.read().strip()
        except OSError:
            got = ""
    if len(got) != 128:
        with open(real, "rb") as f:
            got = hashlib.file_digest(f, "blake2b").hexdigest()
        if _stat_key(os.stat(real)) != key[1:] or os.path.realpath(path) != real:
            raise OSError("%s changed (or a link on its path moved) while it was hashed"
                          % real)
        if not settled:
            return key[1:], got
        try:
            _rsi_core("io").atomic_write_text(memo, got, fsync=False, mkdir=True)
        except OSError:
            pass  # a read-only cache: the process memo holds it
    _DIGESTS[real] = (key, got)
    return key[1:], got


def physical_stamp(p):
    """(path, physical path, size, content_digest) through the loaders' alias
    resolution. By content, not inode, so baked fast-load tables still hit in
    a container whose bundle is a fresh layer copy. Its paths are this process's
    own, and the physical one is the file to open (sass_rw._read_stamped_bytes
    reads it); a persisted key takes rooted_stamp."""
    if p is None:
        return None
    try:
        phys = resolve(p)
        return (str(p), str(phys), os.stat(phys).st_size, content_digest(phys))
    except Exception:
        return (str(p), None, None, None)


def stamp_of(path, physical, size, digest) -> tuple:
    """The key stamp of ``digest``, the digest of the ``size`` bytes read from ``physical`` for the
    logical name ``path``: (path, physical's real path, size, digest), each path by rooted_path."""
    return (rooted_path(path), rooted_path(os.path.realpath(physical)), size, digest)


def rooted_stamp(p):
    """physical_stamp for a persisted key: its two paths written by rooted_path (stamp_of), so the
    same bytes reached under another root have the same stamp. None for None, and a file that cannot
    be stamped is (its rooted path, None, None, None)."""
    got = physical_stamp(p)
    if got is None:
        return None
    if got[1] is None:
        return (rooted_path(p),) + got[1:]
    return stamp_of(p, got[1], got[2], got[3])


#: The SYNTH_ env vars that shape the rw tier's audit and that no process sets for itself, which an
#: rw_synth entry's name holds (_synth_env). Only SYNTH_WITNESS_SEEDS: the source-form audit's
#: witness minting reads its seeds file (oracle_variant_mint._seeds_for). Left out on purpose:
#: - SYNTH_ARCH and SYNTH_REQUIRE_ARCH, which only refuse (synthlib's import-time gate, and
#:   _seeds_for's check of the seeds' arch) and never change the audited tier, whose arch the load
#:   passes explicitly (the schema it audits against). The SASS editor also sets SYNTH_ARCH in its
#:   own process on its first schema load (kerneltools sassedit/tools.py), so naming it would move
#:   every serve worker's entries away from the bake's.
#: - SYNTH_SASS_BIN, one of the engine's three names (rsi_core.paths.SASS_BIN_ENV): the anchor
#:   names the engine those names resolve to by its bytes (_audit_engine), whichever name picks it.
#: - The rest (SYNTH_TMP, SYNTH_ROOT, the corpus and oracle knobs), which synthlib may read at
#:   import but which no function the audit calls uses.
_AUDIT_SYNTH_ENV = ("SYNTH_WITNESS_SEEDS",)


def _synth_env() -> tuple:
    """Each _AUDIT_SYNTH_ENV var that is set: a value naming a file as that file's size and digest,
    any other absolute value as its real path, so files reached through KG_HOME/current and through
    the KG_HOME/releases/<id> it names, or another release's copies of the same bytes, give the
    same values."""
    out = []
    for k in _AUDIT_SYNTH_ENV:
        v = os.environ.get(k)
        if v is not None:
            if os.path.isfile(v):
                v = ("bytes",) + physical_stamp(v)[2:]
            elif os.path.isabs(v):
                v = os.path.realpath(v)
            out.append((k, v))
    return tuple(out)


def _audit_engine():
    """The sass engine the audit's decoder runs (rsi_core.paths.sass_bin), by its file name and
    bytes (rsi_core.identity.tool, kept in memory and on disk under the file's stat, so a call after
    the first stats the file and reads the memo); None when there is no engine to run."""
    try:
        return _rsi_core("identity").tool(_rsi_core("paths").sass_bin())
    except OSError:
        return None


def _rw_synth_anchor() -> tuple:
    """The trees an rw_synth entry is made in, which its file name holds besides its key:
    sass_rw.synth_fastload_key names the artifact by its bytes alone, while the load's audits also
    read the trust table, a schema and the decoder's files from these trees, and render words with
    the engine. They are the real sass-isa tree and schema tree, with the witness seeds the audit
    reads (_synth_env) and the engine by its bytes (_audit_engine), since a hit skips the
    source-form audit another engine's renderings might fail. So an entry is read only in the trees
    that made it: a release's bake under KG_HOME/releases/<id> and its serve through
    KG_HOME/current share it, and another release or worktree builds its own once. Two holes stay
    as they are on main: a tree changed in place (a git pull in a worktree) keeps its entries, and
    an artifact outside the schema tree, whose audit reads the schema beside it, is named by its
    bytes alone."""
    return (os.path.realpath(_SASS_ISA), os.path.realpath(schemas_root()), _synth_env(),
            _audit_engine())


def _fastload_name(name: str, key: tuple, code: str | None = None) -> str:
    if name == "rw_synth":
        key = (key, _rw_synth_anchor())
    digest = hashlib.sha256(repr(key).encode()).hexdigest()[:24]
    return f"{name}-{digest}.pkl" if code is None else f"{name}-{digest}-{code}.pkl"


def _fastload_path(name: str, key: tuple, base: str | None, code: str | None = None) -> str:
    return os.path.join(fastload_dir(base), _fastload_name(name, key, code))


def _code_entries(name: str, key: tuple, d: str) -> list:
    """[(path, code sha)] of the entries for (name, key) in folder ``d`` that record their code,
    newest first."""
    head = _fastload_name(name, key)[:-len(".pkl")] + "-"
    try:
        names = os.listdir(d)
    except OSError:
        return []
    got = []
    for n in names:
        sha = n[len(head):-len(".pkl")]
        if n.startswith(head) and n.endswith(".pkl") and _SHA_RE.fullmatch(sha):
            try:
                got.append((os.stat(os.path.join(d, n)).st_mtime_ns, n, sha))
            except OSError:
                continue
    return [(os.path.join(d, n), sha) for _, n, sha in sorted(got, reverse=True)]


def fastload_get(name: str, key: tuple, base: str | None = None, code: bool = False):
    """The cached value for (name, key), or None.  Never raises. ``code``: the entries record the
    code that made them (fastload_put's), and one is served only while that code is the code this
    process would make it with; an entry of other code stays, for the processes that run it."""
    return _fastload_find(name, key, base, code)[1]


def fastload_has(name: str, key: tuple, base: str | None = None, code: bool = False) -> bool:
    """Whether the cache holds an entry fastload_get would look at for (name, key): one under its
    name and, with ``code``, made by code this process would make it with, reading none. Never
    raises. A process that may not build an entry asks before a load would build it."""
    if not fastload_enabled(base):
        return False
    try:
        if not code:
            return os.path.isfile(_fastload_path(name, key, base))
        d = fastload_dir(base)
        folders = [(d, False)]
        if name.startswith("tables-") and is_lanes_folder(d) and not _explicit_fastload_dir():
            folders.append((_bundle_fastload_dir(base), True))
        for folder, shared in folders:
            maps = fastload_code_maps(folder)
            if any(maps.holds(sha, mark=not shared) for _path, sha in _code_entries(name, key, folder)):
                return True
        return False
    except Exception:
        return False


def _fastload_find(name: str, key: tuple, base: str | None, code: bool):
    """(path, value) of the entry served for (name, key), else (None, None). A lane looks for floor
    tables in its own folder first, then in the shared folder, where it only reads: it touches, marks
    and removes nothing there. It reads every other entry in its own folder alone, since an rw_synth
    entry's name holds the tree that made it (_rw_synth_anchor)."""
    if not fastload_enabled(base):
        return None, None
    if not code:
        path = _fastload_path(name, key, base)
        got = _synth_read(path, key) if name == "rw_synth" else _fastload_read(path, key, None)
        return (path, got) if got is not None else (None, None)
    try:
        d = fastload_dir(base)
        folders = [(d, False)]
        if name.startswith("tables-") and is_lanes_folder(d) and not _explicit_fastload_dir():
            folders.append((_bundle_fastload_dir(base), True))
        for folder, shared in folders:
            maps = fastload_code_maps(folder)
            for path, sha in _code_entries(name, key, folder):
                if maps.holds(sha, mark=not shared):
                    got = _fastload_read(path, key, sha, shared=shared)
                    if got is not None:
                        if not shared:
                            _fastload_touch(os.path.join(folder, sha + ".json"))
                        return path, got
    except Exception:
        pass
    return None, None













_SYNTH_READS: dict = {}
_SYNTH_READS_MAX = 2
_SYNTH_READS_LOCK = threading.Lock()


def _bytes_digest(path: str) -> str:
    """blake2b of the file's bytes as they are now, read here: no memo vouches for them."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "blake2b").hexdigest()


def _synth_keep(path: str, entry) -> None:
    with _SYNTH_READS_LOCK:
        _SYNTH_READS.pop(path, None)
        if entry is not None:
            _SYNTH_READS[path] = entry          # most recently read last
        while len(_SYNTH_READS) > _SYNTH_READS_MAX:
            _SYNTH_READS.pop(next(iter(_SYNTH_READS)))


def forget_synth_reads() -> int:
    """Empty _SYNTH_READS and say how many entries went. The first read of an entry after it
    unpickles its file again and keeps it, as any read does, but a read already under way puts back
    the entry it read, which the next forget empties."""
    with _SYNTH_READS_LOCK:
        gone = len(_SYNTH_READS)
        _SYNTH_READS.clear()
    return gone


def _synth_read(path: str, key: tuple):
    """_fastload_read of an rw_synth entry, served from _SYNTH_READS while the file at path holds
    the bytes that were unpickled. That is proven by an unchanged signature older than the clock's
    tick (rsi_core.identity.RACY_NS: a second write inside one tick can keep every stat field), or
    else by the same inode and size with the same digest of its bytes, hashed again here: a
    refresh of its mtime (this process's or another's _fastload_touch) moves the signature and
    keeps the bytes. Only an entry unchanged across its read is kept."""
    identity = _rsi_core("identity")
    _fastload_touch(path)       # first: the touch moves the signature, at most once an hour
    sig = identity.file_sig(path)
    with _SYNTH_READS_LOCK:
        held = _SYNTH_READS.get(path)
    if sig is not None and held is not None and held[2] == key and held[0][:3] == sig[:3]:
        settled = time.time_ns() - sig[4] >= identity.RACY_NS
        try:
            same = (held[0] == sig and settled) or (_bytes_digest(path) == held[1]
                                                    and identity.file_sig(path) == sig)
        except OSError:
            same = False
        if same:
            _synth_keep(path, (sig,) + held[1:])
            return held[3]
    try:
        digest = _bytes_digest(path)
    except OSError:
        digest = None
    got = _fastload_read(path, key, None)
    kept = got is not None and sig is not None and digest is not None and identity.file_sig(path) == sig
    _synth_keep(path, (sig, digest, key, got) if kept else None)
    return got


def _fastload_read(path: str, key: tuple, code: str | None, shared: bool = False):
    """The value the entry at path holds for key (and, when given, the code sha), else None.
    ``shared``: an entry of the shared folder, which a lane only reads, so it is neither touched nor,
    when it cannot be loaded, removed."""
    for _attempt in range(3):
        try:
            # touch before reading so a concurrent sweep keeps the entry
            if not shared:
                _fastload_touch(path)
            before = _stat_key(os.stat(path))
        except OSError:
            return None
        try:
            doc = load_pickle(path)
            # the filename holds only a digest prefix: compare the full key
            if isinstance(doc, dict) and doc.get("key") == key and doc.get("code") == code:
                return doc["value"]
        except Exception:
            pass
        try:
            if _stat_key(os.stat(path)) != before:
                # changed under us by another process: not corruption, retry
                continue
        except OSError:
            return None
        if shared:
            return None
        try:  # unchanged while read, so stale or corrupt
            os.unlink(path)
        except OSError:
            pass
        return None
    return None


def fastload_put(name: str, key: tuple, value,
                 base: str | None = None, code: bool = False) -> None:
    """Write-through, to fastload_dir (a lane's lanes folder); best-effort (a full disk must not fail
    a build). ``code``: the entry records the code this process runs now (code_identity, taken after
    the value was made, so the modules its build loaded are in it), and nothing is written when that
    cannot be known."""
    if not fastload_enabled(base):
        return
    sha = None
    if code:
        made_by = code_identity()
        if made_by is None:
            return
        try:
            sha = fastload_code_maps(fastload_dir(base)).save(made_by)
        except OSError:
            return
    path = _fastload_path(name, key, base, sha)
    doc = {"key": key, "value": value} if sha is None else {"key": key, "code": sha, "value": value}
    try:
        dump_pickle_atomic(doc, path)
    except Exception:
        return
    _fastload_maybe_sweep(os.path.dirname(path))


# Fast-load retention: keys hold the code sha and many trees share a folder, so
# last use decides. A read refreshes the mtime; at most hourly, one process
# sweeps the folder it just wrote, removing only regular files with names the
# cache writes (never following symlinks). A removed entry costs a rebuild.
# A bundle's folder, the shared one included (only release trees write it),
# keeps entries KEEP_DAYS and MAX_GB (20 GB). The lanes folder, which every lane
# writes, has rules of its own on top: an 8 GB cap, no file under two hours old,
# no sweep while the LEG marker, where one is set, says a LEG runs, and no
# evidence file a reader holds nor the rw_synth entries a kept one names
# (_fastload_sweep's ``lanes``).

try:
    import fcntl
except ImportError:  # no flock: never sweep
    fcntl = None

_SWEEP_INTERVAL_S = 3600.0
# a refresh changes the ctime, which a concurrent reader's open-to-close check
# sees as a change: refresh rarely
_TOUCH_AFTER_S = 3600.0
_TEMP_KEEP_S = 86400.0
#: the lanes folder's cap in GB unless SASS_SCHED_FASTLOAD_MAX_GB sets it, as that knob sets a bundle's
_LANES_MAX_GB = 8.0
#: no lanes sweep removes a file younger than this: a read marks an entry at most hourly
#: (_TOUCH_AFTER_S), so one in use is under an hour old plus the gap between two reads
_LANES_YOUNG_S = 7200.0
_SWEEP_STAMP = ".last_sweep"
_SWEEP_LOCK = ".sweep.lock"
# Every name the cache writes; an unlisted name is never swept.
# A name may end in the code sha of the entry's code (fastload_put(code=True), rowrw's answers),
# whose map is <code sha>.json beside it (fastload_code_maps).
_ENTRY = (r"(?:(?:rw_synth|tables-sm_[0-9]+[a-z]?)-[0-9a-f]{24}(?:-[0-9a-f]{64})?\.pkl"
          r"|rowrw-[0-9a-f]{24}(?:-[0-9a-f]{64})?\.jsonl|rowrw-ev-[0-9a-f]{24}\.(?:sqlite|unbaked)"
          r"|[0-9a-f]{64}\.json)")
_ENTRY_RE = re.compile(_ENTRY)
_SHA_RE = re.compile(r"[0-9a-f]{64}")
# dump_pickle_atomic's mkstemp names, and rsi_core.io's (rowrw's answers and evidence, a code map,
# the sweep stamp)
_TEMP_RE = re.compile(r"\.(?:" + _ENTRY + "|" + re.escape(_SWEEP_STAMP)
                      + r")\.(?:[a-z0-9_]{8}|[0-9a-f]{12}\.tmp)")
# The sassrw image folder (sassrw_native.default_cache_dir) is swept by the same code with its own
# names: an image is <artifact sha256>.srw (an older library's) or <artifact sha256>-<builder>.srw,
# and its temp files are libsassrw's persist name (.tmp.<pid>.<seq>.srw, format.rs) and the sweep
# stamp's (rsi_core.io). Neither sweep matches a name of the other's.
_IMAGE_ENTRY_RE = re.compile(r"[0-9a-f]{64}(?:-[0-9a-f]{16})?\.srw")
_IMAGE_TEMP_RE = re.compile(r"\.tmp\.[0-9]+\.[0-9]+\.srw|\." + re.escape(_SWEEP_STAMP)
                            + r"\.[0-9a-f]{12}\.tmp")


def _fastload_limit(raw: str | None, default: float) -> float:
    """A retention knob's value: the default when unset or unreadable; <= 0 disables."""
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else 0.0


def _fastload_touch(path: str) -> None:
    """Mark a regular-file entry used, at most once an hour.  Never raises."""
    try:
        st = os.lstat(path)
        if (stat.S_ISREG(st.st_mode)
                and time.time() - st.st_mtime >= _TOUCH_AFTER_S):
            os.utime(path, follow_symlinks=False)
    except Exception:
        pass


def _sweep_due(dfd: int) -> bool:
    try:
        st = os.stat(_SWEEP_STAMP, dir_fd=dfd, follow_symlinks=False)
    except FileNotFoundError:
        return True
    return not 0 <= time.time() - st.st_mtime < _SWEEP_INTERVAL_S


def image_cache_touch(path: str) -> None:
    """Mark a sassrw image used (sass_rw.load_synth), as _fastload_touch does.  Never raises."""
    _fastload_touch(path)


def image_cache_sweep(directory: str) -> None:
    """Sweep the sassrw image folder ``directory`` by the fast-load sweep's limits, removing only
    images and their temp files (_IMAGE_ENTRY_RE, _IMAGE_TEMP_RE).  Never raises.

    The rule on symlinks: the folder's own name may not be a symlink, and then nothing is swept; a
    symlink higher up the path (a cache relocated to another disk) is allowed; and nothing inside
    the folder is ever followed.  The name is normalised with os.path.normpath before the
    O_NOFOLLOW open, because the kernel resolves a last component that a trailing slash, ``/.``
    or a doubled slash follows (``link/``, ``link/.``, ``link//``), and normpath leaves the
    folder's own name last in every such spelling.  normpath also folds ``a/../link`` to ``link``
    without reading the disk, so a path whose ``a`` is a symlink names another folder than the
    kernel would reach; that folder is still opened without following its own name.  An empty
    name sweeps nothing (normpath would make it ``.``, the working folder).  An image folder that
    is a symlink is still written into by persist_atomic, and since it is never swept, it grows
    until it is cleaned by hand."""
    if not directory:
        return
    _fastload_maybe_sweep(os.path.normpath(directory), entry_re=_IMAGE_ENTRY_RE,
                          temp_re=_IMAGE_TEMP_RE, nofollow=True)


def _fastload_maybe_sweep(directory: str, *, entry_re=_ENTRY_RE, temp_re=_TEMP_RE,
                          nofollow: bool = False) -> None:
    """Sweep ``directory`` unless a process did in the last hour or one is
    sweeping now (non-blocking flock), and the lanes folder not while a LEG
    runs, which leaves its stamp unmoved, so the first write after the LEG
    sweeps.  ``nofollow`` refuses a ``directory`` that is a symlink
    (image_cache_sweep); the fast-load folder's open follows one, as it always
    has.  Never raises."""
    if fcntl is None:
        return
    lanes_dir = entry_re is _ENTRY_RE and is_lanes_folder(directory)
    if lanes_dir and _leg_running():
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if nofollow:
        flags |= os.O_NOFOLLOW
    try:
        dfd = os.open(directory, flags)
    except Exception:
        return
    try:
        if not _sweep_due(dfd):
            return
        lock = os.open(_SWEEP_LOCK,
                       os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                       0o644, dir_fd=dfd)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return  # another process is sweeping
            if not _sweep_due(dfd):
                return  # one just finished
            if lanes_dir and _leg_running():
                return
            # a new stamp renamed over the old one, never a touch of it: a release made by
            # hard-linking another (studio/cloud/selfhost/installer.py:link_tree) shares the
            # old stamp's inode, and each release sweeps its own directory
            _rsi_core("io").atomic_write_bytes(_SWEEP_STAMP, b"", fsync=False, create_mode=0o644,
                                               dir_fd=dfd)
            _fastload_sweep(dfd, lanes=os.path.realpath(directory) if lanes_dir else None,
                            entry_re=entry_re, temp_re=temp_re)
        finally:
            os.close(lock)  # releases the flock
    except Exception:
        pass
    finally:
        os.close(dfd)


def _fastload_sweep(dfd: int, *, now: float | None = None,
                    dry_run: bool = False, lanes: str | None = None,
                    entry_re=_ENTRY_RE, temp_re=_TEMP_RE) -> list:
    """Remove from the directory open at ``dfd``: (a) entries unused for
    SASS_SCHED_FASTLOAD_KEEP_DAYS, (b) dump_pickle_atomic temp files older
    than a day, then (c) the least recently used entries while the rest
    exceed SASS_SCHED_FASTLOAD_MAX_GB (20 GB by default, or _LANES_MAX_GB in the
    lanes folder).  When ``lanes`` is the folder's real path, nothing under
    _LANES_YOUNG_S old goes, nothing goes while a LEG runs, no evidence file
    a reader holds goes (rowrw's _EvidenceFile keeps a shared flock on it), and
    no rw_synth entry that an evidence file still there names (its ready() needs
    them).  Returns [(name, bytes, reason)] (``dry_run`` removes nothing).
    A failed unlink is skipped; never raises.  An entry is a name ``entry_re``
    matches and a temp file one ``temp_re`` matches (the fast-load folder's by
    default, the sassrw image folder's for image_cache_sweep)."""
    now = time.time() if now is None else now
    keep_s = _fastload_limit(
        os.environ.get("SASS_SCHED_FASTLOAD_KEEP_DAYS"), 3.0) * 86400
    cap = _fastload_limit(
        os.environ.get("SASS_SCHED_FASTLOAD_MAX_GB"),
        20.0 if lanes is None else _LANES_MAX_GB) * 1e9
    removed: list = []
    named: dict = {}    # the lanes folder's evidence files still here -> the rw_synth entries each names

    def drop(name: str, seen: os.stat_result, reason: str) -> bool:
        # still the same regular file, unused since it was listed; in the lanes folder also old
        # enough, with no LEG running, named by no evidence file and, as an evidence file, held by
        # no reader
        if lanes is not None and (now - seen.st_mtime < _LANES_YOUNG_S or _leg_running()
                                  or any(name in pickles for pickles in named.values())):
            return False
        held = None
        try:
            if lanes is not None and name.endswith(".sqlite") and fcntl is not None:
                # locked before the check below, so a reader that locks after it finds the file gone
                # (rowrw's _EvidenceFile._held)
                held = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dfd)
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)    # fails while a reader holds it
            st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
            if (not stat.S_ISREG(st.st_mode) or (st.st_ino, st.st_mtime_ns)
                    != (seen.st_ino, seen.st_mtime_ns)
                    or (held is not None and os.fstat(held).st_ino != st.st_ino)):
                return False
            if not dry_run:
                os.unlink(name, dir_fd=dfd)
        except OSError:
            return False
        finally:
            if held is not None:
                os.close(held)
        removed.append((name, seen.st_size, reason))
        named.pop(name, None)
        return True

    try:
        names = os.listdir(dfd)
        if lanes is not None:
            named.update(_evidence_pickles(lanes, names))
        kept = []
        for name in names:
            entry = entry_re.fullmatch(name) is not None
            if not entry and temp_re.fullmatch(name) is None:
                continue
            try:
                st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            age = now - st.st_mtime
            if not entry:
                if age > _TEMP_KEEP_S:
                    drop(name, st, "temp")
            elif keep_s and age > keep_s:
                if not drop(name, st, "age") and lanes is not None:
                    # kept for a reader (or young, or a LEG runs): it still takes room, so the cap counts it
                    kept.append((st.st_mtime_ns, name, st))
            else:
                kept.append((st.st_mtime_ns, name, st))
        if cap:
            total = sum(st.st_size for _, _, st in kept)
            for _, name, st in sorted(kept):
                if total <= cap:
                    break
                if lanes is not None and now - st.st_mtime < _LANES_YOUNG_S:
                    break       # the rest are younger still: the lanes folder waits over its cap
                if drop(name, st, "cap"):
                    total -= st.st_size
    except Exception:
        pass
    return removed


def _evidence_pickles(folder: str, names) -> dict:
    """{evidence file: the rw_synth entries its meta names} for each rowrw-ev-*.sqlite among ``names``
    in ``folder``, read only: rowrw's _EvidenceFile.ready needs each of them beside it. A file that
    cannot be read names none."""
    out = {}
    for name in names:
        if name.startswith("rowrw-ev-") and name.endswith(".sqlite"):
            import json
            import sqlite3
            try:
                db = sqlite3.connect("file:%s?mode=ro" % os.path.join(folder, name), uri=True)
                try:
                    row = db.execute("SELECT value FROM meta WHERE name = 'pickles'").fetchone()
                finally:
                    db.close()
                out[name] = set(json.loads(row[0]))
            except Exception:
                continue
    return out
