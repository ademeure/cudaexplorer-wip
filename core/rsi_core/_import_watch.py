"""Which bytecode each import ran, for rsi_core.identity's code identity.

The import system runs a module's cached bytecode file when its header matches the source's size
and mtime second, and that file can be rewritten or deleted after the import ran it (compileall,
py_compile, another process), so the file there later need not be the file that ran. So the
first import of rsi_core wraps the import system's SourceLoader.get_code, which every import of a
.py file by the standard finders goes through, with the bytecode read and load inside it. For
each loader the wrap records how the code its module runs was made: compiled from the source, or
loaded from a bytecode file, with that file's stat signature and header (identity._stale_bytecode
reads the record). A get_code for a module that has already run, a reload's or any other, records
it as unknown for the rest of the process, because a reload keeps the names the new code does
not set, so the module may run old functions beside new ones. pytest's assertion rewriter keeps
bytecode of its own, so when pytest is loaded first, as in a pytest run, its two cache functions
are wrapped too and record the same per source file.

The wrap reads the bytecode file exactly as the import's own get_data does, through open_code
and the stream's read(), and takes the file's stat from the open stream before and after the
read, so the record costs no file access of its own. A stream with no file descriptor, or a file
that changed during the read, leaves the record unknown. An open-code hook
(PyFile_SetOpenCodeHook) whose stream gives other bytes than the file holds is not seen: the
record names the file, and so does the note of a module imported before the watch. That is a
stated limit. A module imported before the watch began (``STARTED``) has no record, so the watch
also notes the bytecode file of every module loaded by then as it was when the watch began, with
its stat signature (``BEFORE``) and header (``NOTED``), read from the open file, or, where there
is none, whether the nearest directory on its way that exists had changed shortly before
(``ABSENT``). Processes that start together compile the same modules, and each replaces the
bytecode file the others ran, so a noted file is judged as noted, whatever is there later.
Wrapping the import system is this module's one effect, and it happens once per process however
many copies of this module load: the check and the install hold the interpreter's import lock, so
no other import begins meanwhile.
"""
from __future__ import annotations

import _imp
import _thread
import importlib
import importlib.machinery
import marshal
import os
import sys
import time
import weakref

# A file-system timestamp comes from a coarse clock, one scheduler tick (10 ms at most on Linux)
# behind time.time_ns(), so a change this close to a moment may not look later than it. A network
# file system whose server clock lags by more than this breaks the guard. (identity.RACY_NS.)
RACY_NS = 100_000_000
# Bytecode written this soon before the watch began, or after, may be the compile of a process
# that started at the same time, and another such compile may replace it before code() looks. So
# such a file is judged as it is read (_judge_read) or as the watch notes it when it begins
# (_noted), while it is still the file that ran.
FRESH_NS = 1_000_000_000

# .ctx of the get_code running on this thread: [its loader, the os.fstat of the first file it
# read, (the bytecode it loaded, that file's path, the source's path) once it loads one]
_TLS = _thread._local()
_SOURCE = ("source",)
_UNKNOWN = ("unknown",)


def _sig(st: os.stat_result) -> tuple:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _held(before: os.stat_result, after: os.stat_result) -> bool:
    """Whether an open file whose stat was ``before`` held the same bytes until its stat was
    ``after``: the same size and mtime, and the same ctime too unless its link count fell or is
    now 0. Another compile's rename over the file, or an unlink, moves its ctime that way (tmpfs
    moves it twice, once before the count falls and once after) and leaves its bytes as they
    were; a write in place moves the mtime, and the ctime even where the mtime is set back."""
    return (after.st_ino, after.st_size, after.st_mtime_ns) == \
        (before.st_ino, before.st_size, before.st_mtime_ns) and \
        (after.st_ctime_ns == before.st_ctime_ns or after.st_nlink < before.st_nlink or
         after.st_nlink == 0)


def _held_read(before: os.stat_result, fd: int, fstat=os.fstat) -> bool:
    """_held for the open file at descriptor fd, whose stat was ``before`` as its read began,
    looked at again up to five times, 0.2 ms apart, while only its ctime moved: tmpfs moves the
    ctime of a file that another compile renames over a moment before its link count falls (46 of
    20,000 imports beside four such compiles), and a write in place, which also moves
    the ctime alone where the mtime is set back, never lets the count fall. Raises OSError when
    the descriptor is gone (a stream that closes it once read)."""
    after = fstat(fd)
    for _ in range(5):
        if _held(before, after) or (after.st_ino, after.st_size, after.st_mtime_ns,
                                    after.st_nlink) != (before.st_ino, before.st_size,
                                                        before.st_mtime_ns, before.st_nlink):
            break
        time.sleep(0.0002)
        after = fstat(fd)
    return _held(before, after)


def which_bytecode(path, data) -> tuple:
    """(stat signature, header) of the bytecode file at path that an import has just read as
    ``data`` (the part past the header, as a memoryview of the whole bytes) through a get_data of
    the loader's own, whose bytes need not be the file's. The signature is None unless the file
    there now holds exactly those bytes."""
    whole = getattr(data, "obj", data)
    head = bytes(whole[:16])
    try:
        with open(path, "rb") as f:
            opened = _sig(os.fstat(f.fileno()))
            same = f.read() == whole
    except (OSError, TypeError, ValueError):
        return None, head
    return (opened if same else None), head


def compiled(text: bytes, path: str):
    """The code the source ``text`` of the file at path compiles to, as an import compiles it,
    with its warnings (an invalid escape, say) left unshown, since the import showed them when it
    compiled the source."""
    import warnings     # loaded already in any process that compiles
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compile(text, path, "exec", dont_inherit=True)


def _judge(source_path, src: os.stat_result, written: tuple, data, verdicts: dict) -> None:
    """Put in verdicts whether bytecode ``data`` (past the header) of the file with stat
    signature ``written`` holds other code than the source at source_path (stat ``src``)
    compiles to, keyed by both signatures: (source, bytecode) -> stale."""
    with open(source_path, "rb") as f:
        text = f.read()
    if _sig(os.stat(source_path)) != _sig(src):
        return                          # changed while it was read: code() judges it
    verdicts[(_sig(src), written)] = marshal.loads(data) != compiled(text, source_path)


def _judge_read(source_path, st: os.stat_result, data, verdicts: dict) -> None:
    """Judge fresh bytecode an import has just read as ``data`` (past the header), with stat
    ``st``, against its source when it was written before the source's ctime, so that code()
    would have to compare the two (identity._judged_stale), into verdicts. Bytecode written after
    the source's ctime needs no look."""
    try:
        src = os.stat(source_path)
        if st.st_mtime_ns < src.st_ctime_ns:
            _judge(source_path, src, _sig(st), data, verdicts)
    except Exception:   # noqa: BLE001 -- no verdict: code() judges the file it finds
        pass


def how_made(loader):
    """How the code a loader's module runs was made, or None when the watch did not see it."""
    rec = RECORD.get(id(loader))
    return rec[1] if rec is not None and rec[0]() is loader else None


def rewriter_pyc(loader, path: str):
    """The bytecode file pytest's assertion rewriter keeps for a test module it loaded from
    path; None when ``loader`` is not that rewriter, "" when its file cannot be named."""
    rw = sys.modules.get("_pytest.assertion.rewrite")
    hook = getattr(rw, "AssertionRewritingHook", None)
    if not isinstance(hook, type) or not isinstance(loader, hook):
        return None
    try:
        from pathlib import Path        # loaded already wherever pytest is
        return os.fspath(rw.get_cache_dir(Path(path)) / (Path(path).name[:-3] + rw.PYC_TAIL))
    except Exception:   # noqa: BLE001 -- another pytest: its bytecode cannot be found
        return ""


# BEFORE's signature for a file that changed while the watch noted it: no file has it, so the
# module is unknown
CHANGED = (-1, -1, -1, -1, -1)


def _noted(cached: str, source: str, judge: bool, recent: int, verdicts: dict) -> tuple:
    """(stat signature, header) of the bytecode file at cached as the watch notes it when it
    begins, both from the open file, whose stat is taken again once it is read: (CHANGED, None)
    when the two differ, as for a file rewritten in place meanwhile. One written since
    ``recent`` before its source's ctime is judged now (_judge), while it is still the file
    noted, except where it holds rewritten code that no compile matches (``judge`` False:
    pytest's)."""
    with open(cached, "rb") as f:
        st = os.fstat(f.fileno())
        sig = _sig(st)
        head = f.read(16)
        data = src = None
        if judge and sig[3] >= recent:
            try:
                src = os.stat(source)
                if sig[3] < src.st_ctime_ns:
                    data = f.read()
            except OSError:
                pass
        if not _held_read(st, f.fileno()):
            return CHANGED, None
    if data is not None:
        try:
            _judge(source, src, sig, data, verdicts)
        except Exception:   # noqa: BLE001 -- no verdict: code() judges the file it finds
            pass
    return sig, head


def _absent_since(path: str, limit: int, memo: dict) -> bool:
    """Whether no file can have been at path, where there is none, since limit: the nearest
    directory on its way that exists has had no entry added, removed or renamed since then.
    ``memo`` keeps the answer for each directory walked."""
    d, walked = os.path.dirname(path), []
    while d not in memo:
        walked.append(d)
        try:
            st = os.stat(d)
        except FileNotFoundError:
            up = os.path.dirname(d)
            if up != d:
                d = up
                continue
            memo[d] = False
        except (OSError, ValueError):
            memo[d] = False
        else:
            memo[d] = st.st_ctime_ns < limit    # the ctime: an mtime can be set ahead (a tar)
    for w in walked:
        memo[w] = memo[d]
    return memo[d]


def _before(get_code, cache_from_source, recent: int, limit: int, verdicts: dict) -> tuple:
    """(the bytecode file of each module loaded now, by the standard finders or pytest's
    rewriter, mapped to its stat signature, or None where there is none; each such file's header;
    for each of those with none, whether none can have been there since ``limit``)."""
    out, heads, absent, dirs = {}, {}, {}, {}
    for m in list(sys.modules.values()):
        try:
            spec = getattr(m, "__spec__", None)
            origin, loader = getattr(spec, "origin", None), getattr(spec, "loader", None)
            if not isinstance(origin, str) or not origin.endswith(".py"):
                continue
            standard = getattr(type(loader), "get_code", None) is get_code
            cached = cache_from_source(origin) if standard else rewriter_pyc(loader, origin)
        except Exception:   # noqa: BLE001 -- a module object of its own kind: not noted
            continue
        if cached:
            try:
                out[cached], head = _noted(cached, origin, standard, recent, verdicts)
                if head is not None:
                    heads[cached] = head
            except FileNotFoundError:
                out[cached] = None
                absent[cached] = _absent_since(cached, limit, dirs)
            except OSError:
                try:            # there but not readable: noted by its stat alone
                    out[cached] = _sig(os.stat(cached))
                except OSError:
                    out[cached] = None
    return out, heads, absent


class _Ref(weakref.ref):
    """A weak reference to a loader that knows the loader's key in the record."""
    __slots__ = ("key",)


def _watch() -> tuple:
    """Wrap SourceLoader.get_code with the bytecode read and load inside it, or find the wrap a
    copy of this module already made, and return (the record, the wrapped get_code, when the
    watch began, the bytecode files of the modules loaded by then, their headers, which of the
    missing ones cannot have been there shortly before, the verdicts on fresh bytecode); ({},
    None, None, {}, {}, {}, {}) where the import system is not CPython's. The record maps
    id(loader) to (a weak reference to the loader, how the code its module runs was made):
    ("source",), ("bytecode", stat signature or None, header) or ("unknown",). An entry goes when
    its loader does."""
    mro = importlib.machinery.SourceFileLoader.__mro__
    try:
        base = next(c for c in mro if "get_code" in vars(c))
        files = next(c for c in mro if "get_data" in vars(c))
    except StopIteration:
        return {}, None, None, {}, {}, {}, {}
    _imp.acquire_lock()
    try:
        get_code = vars(base)["get_code"]
        seen = getattr(get_code, "_rsi_imports", None)
        if isinstance(seen, dict):
            return seen, get_code, get_code._rsi_started, get_code._rsi_before, \
                getattr(get_code, "_rsi_noted", {}), getattr(get_code, "_rsi_absent", {}), \
                getattr(get_code, "_rsi_verdicts", {})
        where = getattr(get_code, "__globals__", {})
        load, cache_from_source = where.get("_compile_bytecode"), where.get("cache_from_source")
        io, get_data = where.get("_io"), vars(files)["get_data"]
        if load is None or cache_from_source is None or getattr(io, "open_code", None) is None:
            return {}, None, None, {}, {}, {}, {}
        seen = {}
        verdicts: dict = {}
        modules = sys.modules
        fstat = os.fstat

        def drop(ref):
            if seen.get(ref.key, (None,))[0] is ref:
                del seen[ref.key]

        def get_code_watched(self, fullname):
            prev = getattr(_TLS, "ctx", None)
            ctx = _TLS.ctx = [self, None, None]
            try:
                out = get_code(self, fullname)
            finally:
                _TLS.ctx = prev
            loaded = ctx[2]
            if loaded is None:
                how = _SOURCE
            else:
                try:
                    st = ctx[1]
                    if st is None:      # read by a get_data of the loader's own
                        how = ("bytecode", *which_bytecode(loaded[1], loaded[0]))
                    elif st:
                        how = ("bytecode", (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
                                            st.st_ctime_ns), loaded[0].obj[:16])
                        if st.st_mtime_ns >= recent:
                            _judge_read(loaded[2], st, loaded[0], verdicts)
                    else:               # a stream with no file of its own, or a file that changed
                        how = _UNKNOWN
                except Exception:   # noqa: BLE001 -- the record never fails an import
                    how = _UNKNOWN
            key = id(self)
            had = seen.get(key)
            if had is not None and had[0]() is not self:
                had = None              # the id of a loader that has gone
            if had is not None:
                how = _UNKNOWN          # this loader made code before: a reload, or a call later
            else:
                m = modules.get(fullname)
                if m is not None:
                    try:
                        d = object.__getattribute__(m, "__dict__")
                        ran = "__builtins__" in d and \
                            getattr(d.get("__spec__"), "loader", None) is self
                    except Exception:   # noqa: BLE001 -- an object of its own kind in sys.modules
                        ran = False
                    if ran:
                        # the module has run, and this loader now makes its code again: a reload
                        # keeps the names the new code does not set, and any other call (runpy's,
                        # say) is not the code the module runs
                        how = _UNKNOWN
                try:
                    ref = _Ref(self, drop)
                except TypeError:
                    return out  # a loader that cannot be referred to weakly goes unrecorded
                ref.key = key
                had = (ref,)
            seen[key] = (had[0], how)
            return out

        def get_data_watched(self, path):
            ctx = getattr(_TLS, "ctx", None)
            if ctx is None or ctx[0] is not self or ctx[1] is not None:
                return get_data(self, path)
            # the first file a watched get_code reads, which is its bytecode file when it loads
            # one: read exactly as FileLoader.get_data reads it, through open_code and the
            # stream's read(). A stat of the open file before and after the read says which file
            # it was, when the stream has a descriptor, the file did not change meanwhile, and
            # the read gave as many bytes as it holds.
            ctx[1] = 0
            with io.open_code(str(path)) as f:
                try:
                    fd = f.fileno()
                    st = fstat(fd)
                except Exception:   # noqa: BLE001 -- a stream with no file of its own
                    return f.read()
                data = f.read()
                try:
                    # a stream may close its descriptor once read: the bytes stand, unrecorded
                    held = len(data) == st.st_size and _held_read(st, fd, fstat)
                except Exception:   # noqa: BLE001 -- the record never fails an import
                    held = False
            if held:
                ctx[1] = st
            return data

        def load_watched(data, name=None, bytecode_path=None, source_path=None):
            ctx = getattr(_TLS, "ctx", None)
            if ctx is not None:
                ctx[2] = (data, bytecode_path, source_path)    # get_code_watched records it
            return load(data, name, bytecode_path, source_path)

        started = time.time_ns()        # before the wrap goes in, so nothing after it is missed
        recent = started - FRESH_NS     # bytecode written since may be another start's compile
        before, noted, absent = _before(get_code, cache_from_source, recent, started - RACY_NS,
                                        verdicts)
        get_code_watched._rsi_imports = seen
        get_code_watched._rsi_started = started
        get_code_watched._rsi_before = before
        get_code_watched._rsi_noted = noted
        get_code_watched._rsi_absent = absent
        get_code_watched._rsi_verdicts = verdicts
        base.get_code = get_code_watched
        files.get_data = get_data_watched
        where["_compile_bytecode"] = load_watched
        return seen, get_code_watched, started, before, noted, absent, verdicts
    finally:
        _imp.release_lock()


RECORD, WATCHED, STARTED, BEFORE, NOTED, ABSENT, VERDICTS = _watch()

# source path -> how pytest's assertion rewriter last made that test module's code, as RECORD's
PYTEST: dict = {}


def watch_pytest() -> bool:
    """Wrap pytest's rewriter cache functions (``_read_pyc``, ``_rewrite_test``) once, when pytest
    is loaded; whether they are wrapped. A test module the rewriter loaded before then has no
    record."""
    global PYTEST
    rw = sys.modules.get("_pytest.assertion.rewrite")
    read, rewrite = getattr(rw, "_read_pyc", None), getattr(rw, "_rewrite_test", None)
    if not callable(read) or not callable(rewrite):
        return False
    _imp.acquire_lock()
    try:
        read, rewrite = rw._read_pyc, rw._rewrite_test
        shared = getattr(read, "_rsi_pytest", None)
        if isinstance(shared, dict):
            PYTEST = shared             # wrapped by another copy of this module: its record
            return True
        record = PYTEST
        # a file written since the watch began may have been rewritten around the rewriter's read
        recent = (STARTED or 0) - RACY_NS

        def read_watched(source, pyc, *args, **kwargs):
            co = read(source, pyc, *args, **kwargs)
            if co is not None:
                try:
                    with open(pyc, "rb") as f:
                        sig, head = _sig(os.fstat(f.fileno())), f.read(16)
                        if sig[4] >= recent and marshal.loads(f.read()) != co:
                            sig = None  # rewritten around the read: maybe not the bytes it ran
                except Exception:   # noqa: BLE001 -- the record never fails a test's import
                    sig, head = None, b""
                record[os.fspath(source)] = ("bytecode", sig, head)
            return co

        def rewrite_watched(fn, *args, **kwargs):
            out = rewrite(fn, *args, **kwargs)
            record[os.fspath(fn)] = ("source",)
            return out

        read_watched._rsi_pytest = rewrite_watched._rsi_pytest = record
        rw._read_pyc, rw._rewrite_test = read_watched, rewrite_watched
        return True
    finally:
        _imp.release_lock()


watch_pytest()
