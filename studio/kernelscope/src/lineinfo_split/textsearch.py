"""The text search of a person's kernels: which kernels' source files hold a query, and the lines that do
(docs/KERNEL_TEXT_SEARCH.md).

The serve's ``kernel_text_search`` op (serve/textsearch_ops.py) hands each query to a searcher: one process per
serve, which :func:`main` runs. The searcher

- runs at idle priority. It sets SCHED_IDLE, nice 19 and the idle I/O class on itself, and it also backs off by
  itself whenever it had to wait for a CPU (:class:`Pacer`). That second part is the one that protects other
  people: each person's serve sits in a cgroup that weighs the same as every other person's, so the kernel's idle
  class only yields to that person's own work, and an NVMe disk without an I/O scheduler ignores the I/O class;
- reads a kernel through the reader the page's own open of a kernel uses (``versions.artifact_paths``), in the
  serve's own data dir only, so a person's search reads nothing their page could not open;
- reads only the text the Source pane shows: each file of the artifact's ``files`` list, else its ``orig_source``
  (webui/app_load.js deriveFiles). Never a cubin, the SASS, a run or a build output;
- keeps the text it read, keyed by the payload file's stat (a version's payload file never changes), up to
  CACHE_MAX bytes, so a second search reads no artifact;
- answers one query at a time, and a newer query stops the older one between kernels;
- ends when its input closes (the serve is gone) or after IDLE_EXIT_S without a query.

The wire is one JSON object per line each way: ``{id, q, names, wall_s}`` in, ``{id, ok, ...}`` out.
"""
from __future__ import annotations

import codecs
import collections
import json
import os
import select
import stat
import sys
import time
import zlib
from typing import List, Optional, Tuple

from .statkey import from_stat as _stat_key

QUERY_MIN, QUERY_MAX = 3, 200          # characters of a query
NAMES_MAX = 5000                       # kernels one query may name (list_kernels' own cap)
KERNELS_MAX = 50                       # kernels one answer lists, in the order the query named them
LINES_PER_KERNEL = 3                   # matching lines one kernel lists; the rest are counted
MORE_MAX = 99                          # the count of further matching lines stops here
LINE_CHARS = 160                       # characters of one listed line, around its match
PATH_CHARS = 1024                      # characters of a file's path; a file with a longer one is left out
WALL_S, WALL_MAX_S = 3.0, 10.0         # how long one query may take, by default and at most
FILE_TEXT_MAX = 1 << 20                # bytes of one source file searched; the rest is left out
PAYLOAD_MAX = 16 << 20                 # bytes of one artifact, in its file and decoded, read to find its files
FILES_MAX = 256                        # files of one kernel searched; the rest are left out
WHOLE_PARSE_MAX = 8 << 20              # an artifact with no files list is parsed whole only up to this
CACHE_MAX = 64 << 20                   # bytes of source text kept between queries, FILE_COST each file more
FILE_COST = 256                        # what the cache counts for one file beside its text: its path and its entry
SWEEP_STEP = 512                       # kept entries one query checks for a file gone, before it searches
IDLE_EXIT_S = 120.0                    # the searcher ends after this long without a query
LINE_MAX = 4 << 20                     # bytes of one query line on the wire

_GZIP_MAGIC = b"\x1f\x8b"
_READ_CHUNK = 64 << 10
_FIRST_PREFIX = 64 << 10               # decoded bytes read first; each retry reads four times as many


# ---- idle priority ----------------------------------------------------------------------------------------------

# ioprio_set(IOPRIO_WHO_PROCESS, 0, IOPRIO_CLASS_IDLE << IOPRIO_CLASS_SHIFT), by system call number per machine
_IOPRIO_SET = {"x86_64": 251, "aarch64": 30}
_IOPRIO_WHO_PROCESS, _IOPRIO_CLASS_IDLE, _IOPRIO_CLASS_SHIFT = 1, 3, 13


def lower_priority() -> dict:
    """Make this process idle work: nice 19, then SCHED_IDLE, then the idle I/O class. Each is allowed to a
    person's serve on itself (personal_backend.syscall_filter's _SELF_ONLY). Returns what took effect, by name."""
    took = {}
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
        took["nice"] = 19
    except (AttributeError, OSError):
        pass
    try:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
        took["cpu"] = "SCHED_IDLE"
    except (AttributeError, OSError):
        pass
    nr = _IOPRIO_SET.get(os.uname().machine)
    if nr is not None:
        try:
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.syscall(nr, _IOPRIO_WHO_PROCESS, 0, _IOPRIO_CLASS_IDLE << _IOPRIO_CLASS_SHIFT) == 0:
                took["io"] = "idle"
        except (OSError, AttributeError):
            pass
    return took


class OutOfTime(Exception):
    """The query's time ran out in the middle of a kernel."""


class Superseded(Exception):
    """A newer query arrived, or the serve went, while this one slept: it stops here."""


class Pacer:
    """Keeps the searcher off the CPUs and the disk other work wants, and to its query's time.

    Every CHECK_CPU_S of its own CPU time it compares that with the wall time that passed meanwhile. More than
    STALL_S of difference means it was runnable but not running, so no CPU was idle for it (or the disk kept it
    waiting). It then sleeps, twice as long each time the stall goes on (BACKOFF_MIN_S up to BACKOFF_MAX_S), and
    runs at full speed again once a check finds none. This needs nothing from /proc, which a person's serve does
    not let its children read. Bytes it reads from artifact files are held to READ_BYTES_PER_S, with bursts of
    READ_BURST. A sleep that a newer query wakes (``wake``) raises :class:`Superseded`, so the old query stops rather
    than going on unpaced, and no sleep goes past the query's ``deadline``: at the deadline :meth:`tick` raises
    :class:`OutOfTime`."""

    CHECK_CPU_S = 0.005
    STALL_S = 0.001
    BACKOFF_MIN_S, BACKOFF_MAX_S = 0.05, 0.4
    READ_BYTES_PER_S, READ_BURST = 64 << 20, 8 << 20

    def __init__(self, wake=None):
        self._wake = wake                        # (timeout) -> True when a newer query arrived
        self._backoff = 0.0
        self._carry_cpu = self._carry_wall = 0.0  # what earlier queries used since the last check
        self.deadline = None                     # time.monotonic() at which the query's time is up
        self.slept_s = 0.0                       # what this pacer's sleeps added, for the answer's account
        self.stalled_s = 0.0                     # the stalls it saw, for the same account
        self._mark()
        self._tokens, self._filled = float(self.READ_BURST), time.monotonic()

    def start(self, deadline: float) -> None:
        """A new query, whose time is up at ``deadline``. The wait for it was no stall, so the sample starts now."""
        self.deadline, self.slept_s, self.stalled_s = deadline, 0.0, 0.0
        self._mark()

    def finish(self) -> None:
        """The query ended. What it used since the last check counts toward the next query's, so a stream of
        queries each too short to reach a check is paced as one long one would be."""
        self._carry_cpu += time.thread_time() - self._cpu
        self._carry_wall += time.monotonic() - self._wall
        self.deadline = None

    def _mark(self) -> None:
        self._cpu, self._wall = time.thread_time(), time.monotonic()

    def _sleep(self, seconds: float) -> None:
        if self.deadline is not None:
            seconds = min(seconds, self.deadline - time.monotonic())
        if seconds <= 0:
            return
        t0 = time.monotonic()
        woken = self._wake(seconds) if self._wake is not None else time.sleep(seconds)
        slept = time.monotonic() - t0
        self.slept_s += slept
        self._wall += slept                      # a sleep is no stall
        if woken:
            raise Superseded()

    def tick(self) -> None:
        """Between two pieces of work: sleep when the work since the last check stalled, and stop the query when
        its time is up."""
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise OutOfTime()
        used = self._carry_cpu + time.thread_time() - self._cpu
        if used < self.CHECK_CPU_S:
            return
        stalled = (self._carry_wall + time.monotonic() - self._wall) - used
        if stalled >= self.STALL_S:
            self.stalled_s += stalled
            self._backoff = min(max(2 * self._backoff, self.BACKOFF_MIN_S), self.BACKOFF_MAX_S)
            self._sleep(self._backoff)
        else:
            self._backoff = 0.0
        self._carry_cpu = self._carry_wall = 0.0
        self._mark()

    def read(self, n: int) -> None:
        """``n`` more bytes were read from an artifact file: sleep while the reads run ahead of READ_BYTES_PER_S."""
        now = time.monotonic()
        self._tokens = min(float(self.READ_BURST), self._tokens + (now - self._filled) * self.READ_BYTES_PER_S) - n
        self._filled = now
        if self._tokens < 0:
            self._sleep(-self._tokens / self.READ_BYTES_PER_S)


# ---- one artifact's source files --------------------------------------------------------------------------------

class _Truncated(Exception):
    """The decoded prefix ended inside the value being read: read more of the payload."""


class _TooBig(Exception):
    """The payload's file holds more than PAYLOAD_MAX bytes before what is wanted of it."""


class _Payload:
    """An artifact's payload file read as decoded prefixes, plain or gzip-encoded (items.decode_payload), so
    finding its files list reads and decodes only as far as that list ends."""

    def __init__(self, f, pacer: Pacer):
        self._f, self._pacer = f, pacer
        self._gz = f.read(2) == _GZIP_MAGIC
        f.seek(0)
        self._inflate = zlib.decompressobj(wbits=31) if self._gz else None
        self._buf = bytearray()
        self._eof = False
        self._read_bytes = 0

    def _read(self) -> bytes:
        # the file's bytes are capped as well as the decoded ones: gzip members that decode to nothing cost reads
        # and CPU while the decoded prefix stays short
        if self._read_bytes > PAYLOAD_MAX:
            raise _TooBig()
        data = self._f.read(_READ_CHUNK)
        self._read_bytes += len(data)
        self._pacer.read(len(data))
        return data

    def prefix(self, want: int) -> Tuple[bytes, bool]:
        """The first ``want`` decoded bytes or fewer, and whether they are all the payload holds. A gzip encoding
        may hold several members, one after another, as GzipFile reads them; one cut short is damage."""
        while len(self._buf) < want and not self._eof:
            self._pacer.tick()                             # the time cap and the backing off, each chunk and member
            if not self._gz:
                data = self._read()
                self._buf += data
                self._eof = not data
                continue
            if self._inflate.eof:                          # a member ended: the next one, if the file goes on
                data = self._inflate.unused_data or self._read()
                if not data:
                    self._eof = True
                    break
                self._inflate = zlib.decompressobj(wbits=31)
            else:
                data = self._inflate.unconsumed_tail or self._read()
                if not data:
                    raise ValueError("a gzip-encoded payload ends inside a member")
            self._buf += self._inflate.decompress(data, want - len(self._buf))
        return bytes(self._buf[:want]), self._eof and len(self._buf) <= want


_DECODER = json.JSONDecoder()
_WS = " \t\n\r"


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in _WS:
        i += 1
    return i


def _top_value(text: str, key: str, stop: str, complete: bool):
    """``(True, value)`` for the top-level ``key`` of the JSON object ``text`` begins, or ``(False, None)`` when
    the object has none or the walk meets the top-level key ``stop`` first. The walk decodes each value before
    ``key`` and drops it. Raises _Truncated when ``text`` is a prefix that ends too soon, and ValueError for a
    text that is no JSON object."""
    try:
        i = _skip_ws(text, 0)
        if text[i:i + 1] != "{":
            raise ValueError("not a JSON object")
        i += 1
        while True:
            i = _skip_ws(text, i)
            if text[i:i + 1] == "}":
                return False, None
            name, i = _DECODER.raw_decode(text, i)
            i = _skip_ws(text, i)
            if text[i:i + 1] != ":":
                raise ValueError("no colon after a key")
            i = _skip_ws(text, i + 1)
            if name == stop:
                return False, None
            value, i = _DECODER.raw_decode(text, i)
            if name == key:
                return True, value
            i = _skip_ws(text, i)
            if text[i:i + 1] == ",":
                i += 1
            elif text[i:i + 1] != "}":
                raise ValueError("no comma between values")
    except (ValueError, IndexError) as exc:
        if not complete:
            raise _Truncated() from exc
        raise ValueError(str(exc)) from exc


def _capped(text: str) -> bytes:
    """A source file's text as UTF-8, cut to FILE_TEXT_MAX bytes at a line's end."""
    data = text.encode("utf-8", "replace")
    if len(data) <= FILE_TEXT_MAX:
        return data
    cut = data.rfind(b"\n", 0, FILE_TEXT_MAX)
    return data[:cut + 1 if cut >= 0 else FILE_TEXT_MAX]


def source_files(f, pacer: Pacer) -> Optional[List[Tuple[Optional[str], bytes]]]:
    """``[(path, text)]`` of the artifact payload file ``f``: what the Source pane shows when it opens the kernel.
    None for a payload too big to read (PAYLOAD_MAX, WHOLE_PARSE_MAX). ValueError for a damaged one."""
    try:
        return _source_files(_Payload(f, pacer))
    except _TooBig:
        return None


def _source_files(payload: _Payload):
    want = _FIRST_PREFIX
    while True:
        raw, complete = payload.prefix(want)
        # bytes past the files list are never parsed, so a damaged byte there must not stop the read; a damaged one
        # inside a source text comes out as U+FFFD (_capped)
        text = codecs.getincrementaldecoder("utf-8")("surrogateescape").decode(raw, final=complete)
        try:
            # "functions" holds the bulk of an artifact and is written after "files", in key order and in
            # the order the pipeline builds it (pipeline.py _view), so a walk that meets it has no files list
            found, files = _top_value(text, "files", "functions", complete)
            break
        except _Truncated:
            if want >= PAYLOAD_MAX:
                return None
            want = min(want * 4, PAYLOAD_MAX)
    if found and isinstance(files, list) and files:
        out = []
        for one in files[:FILES_MAX]:
            if isinstance(one, dict) and isinstance(one.get("path"), str) and len(one["path"]) <= PATH_CHARS \
                    and isinstance(one.get("orig_source"), str):
                out.append((one["path"], _capped(one["orig_source"])))
        return out
    # an older single-file artifact: the page shows its orig_source as <kernel>.cu (deriveFiles)
    raw, complete = payload.prefix(WHOLE_PARSE_MAX + 1)
    if not complete or len(raw) > WHOLE_PARSE_MAX:
        return None
    art = json.loads(raw)
    src = art.get("orig_source") if isinstance(art, dict) else None
    if not isinstance(src, str) or not src or art.get("origin") == "import":
        return []                                      # an import with no source shows a placeholder tab
    kernel = art.get("kernel")
    named = isinstance(kernel, str) and kernel and len(kernel) < PATH_CHARS - 3
    return [((kernel if named else "source") + ".cu", _capped(src))]


def _opened_inside(fd: int, root: str) -> bool:
    """Whether the file open on ``fd`` lies under ``root``, by the path the kernel holds for it (/proc/self/fd), so
    a folder renamed and replaced by a link between the check of a path and its open cannot move the open
    elsewhere. True where /proc cannot say (not Linux): the path check before the open stands alone there."""
    try:
        held = os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return not os.path.isdir("/proc/self/fd")
    return held.startswith(root + os.sep)


class Texts:
    """The source files of the artifacts the searcher read, by payload path, while each file keeps its stat, and
    which payloads are too big to read. Past CACHE_MAX bytes the least recently used go first, but never one the
    query running now used: a person whose text passes the bound then keeps a fixed part of it between queries,
    where plain LRU under queries that walk the same list in the same order would keep nothing."""

    def __init__(self, root: str, pacer: Pacer, limit: int = CACHE_MAX):
        self._root, self._pacer, self._limit = root, pacer, limit
        # path -> [stat key, files, why not, counted bytes, the query that last used it]
        self._memo: "collections.OrderedDict[str, list]" = collections.OrderedDict()
        self.bytes = 0
        self._query = 0
        self._sweep_left: List[str] = []         # the kept paths forget_gone has still to look at, the last first
        self._sweep_again = False                # whether the store moved during the sweep under way

    def next_query(self) -> None:
        self._query += 1

    def _lstat_inside(self, path: str):
        """The lstat of ``path`` when it is a regular file that the root reaches through real folders only, else
        None: one lstat of each step below the root, at every hit, so a kept text is served without a realpath but
        never once its path leads through a link, whenever in a query the link was made.

        A folder swapped for a link after its own lstat, within this one walk, is not seen. That can only
        serve text this searcher already read from the person's own data dir: a hit needs the same device, inode,
        size and times as the file it read through a descriptor checked inside the root, and the searcher's read
        jail grants no other person's home. A descriptor-based walk (openat with O_NOFOLLOW) would close it."""
        if not path.startswith(self._root + os.sep):
            return None
        parts = path[len(self._root) + 1:].split(os.sep)
        at = self._root
        for i, part in enumerate(parts):
            at = at + os.sep + part
            last = i == len(parts) - 1
            try:
                st = os.lstat(at)
            except OSError:
                return None
            if last:
                return st if stat.S_ISREG(st.st_mode) else None
            if not stat.S_ISDIR(st.st_mode):
                return None
        return None

    def _keep(self, path: str, key, files, why: Optional[str], size: int) -> None:
        old = self._memo.pop(path, None)
        if old is not None:
            self.bytes -= old[3]
        while self.bytes + size > self._limit and self._memo:
            first = next(iter(self._memo.values()))
            if first[4] == self._query:
                return                                   # everything left was used by this query: keep it
            self.bytes -= self._memo.popitem(last=False)[1][3]
        self._memo[path] = [key, files, why, size, self._query]
        self.bytes += size

    def of(self, path: Optional[str]):
        """``(files, why)``: the files, or None and why not ("too_big", "unreadable")."""
        if not isinstance(path, str):
            return None, "unreadable"
        # A hit is the same device, inode, size and time as the file read and checked inside the root when it was
        # kept, reached from the root through real folders only (_lstat_inside).
        hit = self._memo.get(path)
        if hit is not None:
            st = self._lstat_inside(path)
            if st is not None and hit[0] == _stat_key(st):
                self._memo.move_to_end(path)
                hit[4] = self._query
                return hit[1], hit[2]
        # versions.artifact_paths resolved it inside the data dir. A link swapped in since, at the file or at any
        # folder above it, is refused: by the path first, then by where the opened file really is.
        real = os.path.realpath(path)
        if not real.startswith(self._root + os.sep):
            return None, "unreadable"
        try:
            fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        except OSError:
            return None, "unreadable"
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or not _opened_inside(f.fileno(), self._root):
                return None, "unreadable"
            key = _stat_key(st)
            try:
                files = source_files(f, self._pacer)
            except OSError:
                return None, "unreadable"
            except (ValueError, zlib.error, EOFError):     # damaged: kept as such, so no later query decodes it again
                self._keep(path, key, None, "unreadable", FILE_COST)
                return None, "unreadable"
        if files is None:                                # its size is its verdict: no later query reads it again
            self._keep(path, key, None, "too_big", FILE_COST)
            return None, "too_big"
        self._keep(path, key, files, None, FILE_COST + sum(FILE_COST + len(p or "") + len(t) for p, t in files))
        return files, None

    def sweep_from_start(self) -> None:
        """The store moved: forget_gone looks at every kept entry again, the least recently used first, since a
        deleted kernel is never used again. A sweep under way finishes first and then one more starts, so moves that
        come faster than a sweep cannot keep it from the oldest entries."""
        if self._sweep_left:
            self._sweep_again = True
        else:
            self._sweep_left = list(self._memo)[::-1]

    def forget_gone(self) -> None:
        """Drop the kept entries whose files are gone or changed, so a deleted kernel's text leaves this process's
        memory once the store moves, not only when the bound pushes it out. Each query looks at SWEEP_STEP entries at
        most, paced, and the next one goes on where it stopped, so a long sweep never starves the searches."""
        for _ in range(min(SWEEP_STEP, len(self._sweep_left))):
            if self._pacer is not None and len(self._sweep_left) % 64 == 0:
                self._pacer.tick()
            path = self._sweep_left.pop()
            entry = self._memo.get(path)
            if entry is None:
                continue
            st = self._lstat_inside(path)
            if st is None or entry[0] != _stat_key(st):
                self.bytes -= entry[3]
                del self._memo[path]
        if not self._sweep_left and self._sweep_again:
            self._sweep_again = False
            self._sweep_left = list(self._memo)[::-1]


class Names:
    """Each kernel name's artifact path as ``versions.artifact_paths`` resolves it, the reader the page's open of a
    kernel uses. The paths are kept while the item store's database files keep their stat, since a kernel's current
    version changes only by a commit to them; a stat changed within SETTLE_NS is not trusted, because a second commit
    in the same clock tick could leave it as it was. A query resolves its names a chunk at a time as it reaches them
    (:func:`_each_path`), so one cut short has resolved no more than it searched, and the next query goes on from
    the paths it kept."""

    SETTLE_NS = 100_000_000
    KEPT_MAX = 4 * NAMES_MAX
    CHUNK = 16                                           # names resolved in one read of the store, about 4 ms of CPU

    def __init__(self, data_dir: str, root: str):
        self._data_dir, self._root = data_dir, root
        self._key, self._paths = None, {}

    def _store_key(self):
        from .items.database import FILENAME
        from .statkey import stat_key
        base = os.path.join(self._data_dir, FILENAME)
        key = (stat_key(base), stat_key(base + "-wal"))
        newest = max((k[3] for k in key if k), default=0)
        return key if time.time_ns() - newest > self.SETTLE_NS else None

    def begin(self) -> bool:
        """At a query's start: forget the kept paths when the store moved since they were resolved. True when it
        moved. The key is taken now, so the paths this query resolves are kept even when its time runs out."""
        key = self._store_key()
        moved = key is None or key != self._key or len(self._paths) > self.KEPT_MAX
        if moved:
            self._paths = {}
        self._key = key
        return moved

    def paths(self, names: list) -> dict:
        """The path of each of ``names``, those not kept resolved in one read of the store."""
        missing = [n for n in names if n not in self._paths]
        if missing:
            from . import versions
            self._paths.update(versions.artifact_paths(self._data_dir, missing, root=self._root)[0])
        return {n: self._paths.get(n) for n in names}

    def end(self) -> None:
        """At a query's end, however it ended: a commit during it leaves its paths untrusted for the next one."""
        if self._key is not None and self._store_key() != self._key:
            self._key = None


def _each_path(names: list, resolve: Names, pacer: Pacer):
    """``(name, path)`` in the order named, resolved a chunk at a time with the pacer between chunks."""
    for at in range(0, len(names), Names.CHUNK):
        pacer.tick()
        chunk = names[at:at + Names.CHUNK]
        paths = resolve.paths(chunk)
        for name in chunk:
            yield name, paths[name]


# ---- matching ---------------------------------------------------------------------------------------------------

def _clip(line: bytes, at: int, n: int) -> str:
    """One matching line for the answer: no indent and no line end, cut to LINE_CHARS around the match."""
    lead = len(line) - len(line.lstrip(b" \t"))
    line, at = line[lead:].rstrip(b"\r"), max(0, at - lead)
    if len(line) > LINE_CHARS:
        start = max(0, min(at - LINE_CHARS // 3, len(line) - LINE_CHARS))
        line = (b"\xe2\x80\xa6" if start else b"") + line[start:start + LINE_CHARS] \
            + (b"\xe2\x80\xa6" if start + LINE_CHARS < len(line) else b"")
    return line.decode("utf-8", "replace")


def matches(files, needle: bytes, pacer: Optional[Pacer] = None) -> Tuple[list, int]:
    """``(hits, more)``: the first LINES_PER_KERNEL lines of ``files`` that hold ``needle`` (lowercase UTF-8,
    matched ignoring ASCII case), each ``{file, line, text}`` with its 1-based line number, and how many more
    lines hold it, counted up to MORE_MAX. The ``pacer`` ticks between files."""
    hits, more = [], 0
    for path, text in files:
        if pacer is not None:
            pacer.tick()
        low = text.lower()
        at = low.find(needle)
        line, counted = 1, 0
        while at >= 0:
            line += low.count(b"\n", counted, at)
            counted = at
            start = low.rfind(b"\n", 0, at) + 1
            end = low.find(b"\n", at)
            end = len(low) if end < 0 else end
            if len(hits) < LINES_PER_KERNEL:
                hits.append({"file": path, "line": line, "text": _clip(text[start:end], at - start, len(needle))})
            else:
                more += 1
                if more >= MORE_MAX:
                    return hits, more
            at = low.find(needle, end)                  # the next line that holds it
    return hits, more


def needle_of(q: str) -> bytes:
    """The bytes a query matches: its UTF-8, lowercased in ASCII as bytes.lower() lowers the text."""
    return q.encode("utf-8").lower()


def query_refusal(q, names) -> Optional[str]:
    """Why a query cannot run, or None: the one rule the serve's op and the searcher both apply."""
    if not isinstance(q, str) or not QUERY_MIN <= len(q.strip()) or len(q) > QUERY_MAX:
        return f"'q' must be text of {QUERY_MIN} to {QUERY_MAX} characters"
    if "\n" in q or "\r" in q:
        return "'q' is one line: it holds no line break"
    if not isinstance(names, list) or not 1 <= len(names) <= NAMES_MAX \
            or not all(isinstance(n, str) and n for n in names):
        return f"'kernels' must be a list of 1 to {NAMES_MAX} kernel names"
    return None


# ---- the searcher process ---------------------------------------------------------------------------------------

class Inbox:
    """The queries on a pipe: whole lines, read without blocking. ``closed`` once the writer is gone."""

    def __init__(self, fd: int = 0):
        self.fd = fd
        os.set_blocking(fd, False)
        self._buf = b""
        self.lines: List[bytes] = []
        self.closed = False

    def _fill(self) -> None:
        while not self.closed:
            try:
                chunk = os.read(self.fd, 1 << 16)
            except BlockingIOError:
                return
            except OSError:
                chunk = b""
            if not chunk:
                self.closed = True
                return
            *done, self._buf = (self._buf + chunk).split(b"\n")
            self.lines.extend(done)
            if len(self._buf) > LINE_MAX:            # a line past the cap is dropped whole
                self._buf = b""
                self.lines.append(b"")

    def arriving(self) -> bool:
        """Whether part of a line has come and the rest has not yet."""
        return bool(self._buf)

    def pending(self) -> bool:
        """Whether a newer query, or the end of the input, is waiting."""
        self._fill()
        return bool(self.lines) or self.closed

    def wait(self, timeout: float) -> bool:
        """Sleep up to ``timeout`` s or until a whole line or the end of the input is pending; True when one is. Part
        of a line arriving reads it in and sleeps on, so a long query, handed over a pipe's worth at a time, cuts no
        backing off short."""
        deadline = time.monotonic() + max(0.0, timeout)
        while not self.pending():
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            try:
                select.select([self.fd], [], [], left)
            except (OSError, ValueError):
                return self.pending()
        return True


def search(req: dict, resolve: Names, texts: Texts, pacer: Pacer, inbox: Inbox) -> Optional[dict]:
    """One query's answer, or None when a newer query or the end of the input stopped it."""
    q, names = req.get("q"), req.get("names")
    why = query_refusal(q, names)
    if why is not None:
        return {"ok": False, "code": "bad_request", "error": why}
    wall = req.get("wall_s", WALL_S)
    wall = WALL_S if isinstance(wall, bool) or not isinstance(wall, (int, float)) else min(max(wall, 0.1), WALL_MAX_S)
    t0 = time.monotonic()
    pacer.start(t0 + wall)
    try:
        return _search(q, names, t0, resolve, texts, pacer, inbox)
    finally:
        pacer.finish()


def _search(q, names, t0, resolve, texts, pacer, inbox) -> Optional[dict]:
    from . import items
    texts.next_query()
    needle = needle_of(q)
    found, searched, cut, timed_out = [], 0, False, False
    skipped = collections.Counter()
    if resolve.begin():
        texts.sweep_from_start()                        # the store moved: drop what a deleted kernel left behind
    try:
        texts.forget_gone()
        # the chunks' reads of the store share one connection: opening one costs more than a chunk's read
        with items.database.operation():
            for name, path in _each_path(names, resolve, pacer):
                if inbox.pending():
                    return None
                pacer.tick()                            # the time cap, and backing off between kernels
                files, why = texts.of(path)
                if files is None:
                    skipped[why] += 1
                    searched += 1
                    continue
                hits, more = matches(files, needle, pacer)
                if hits and len(found) == KERNELS_MAX:
                    cut = True
                    break
                searched += 1
                if hits:
                    found.append({"name": name, "hits": hits, **({"more": more} if more else {})})
    except (OSError, items.ItemError) as exc:
        return {"ok": False, "code": "store_unreadable", "error": f"the kernel store cannot be read: {exc}"}
    except OutOfTime:
        timed_out = True                                # the kernel it was in is not counted as searched
    except Superseded:
        return None
    finally:
        resolve.end()
    # where the time went: ms in all, slept_ms backing off, stalled_ms runnable but not running
    return {"ok": True, "kernels": found, "searched": searched, "of": len(names), "cut": cut,
            "timed_out": timed_out, "skipped": dict(skipped), "ms": round((time.monotonic() - t0) * 1e3),
            "slept_ms": round(pacer.slept_s * 1e3), "stalled_ms": round(pacer.stalled_s * 1e3)}


def _send(out, obj: dict) -> None:
    out.write(json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n")
    out.flush()


def main(data_dir: str) -> None:
    """The searcher: answer queries on stdin until it closes or IDLE_EXIT_S pass without one."""
    took = lower_priority()
    inbox = Inbox(0)
    out = sys.stdout.buffer
    pacer = Pacer(wake=inbox.wait)
    root = os.path.realpath(data_dir)
    resolve, texts = Names(root, root), Texts(root, pacer)    # every path spelled under the real root
    _send(out, {"id": None, "ready": True, "priority": took})
    while True:
        if not inbox.wait(IDLE_EXIT_S) and inbox.arriving():
            continue                                    # a query still coming through the pipe
        if not inbox.lines:                             # idle for IDLE_EXIT_S, or the serve is gone
            return
        lines, inbox.lines = inbox.lines, []
        for line in lines[:-1]:                         # a newer query stands in for every older one
            _send(out, {"id": _id_of(line), "ok": False, "code": "superseded"})
        req = _parse(lines[-1])
        if req is None:
            _send(out, {"id": None, "ok": False, "code": "bad_request", "error": "not a JSON object line"})
            continue
        try:
            answer = search(req, resolve, texts, pacer, inbox)
        except Exception as exc:                        # one query's failure is that query's answer
            answer = {"ok": False, "code": "search_failed", "error": f"{type(exc).__name__}: {exc}"}
        if answer is None:
            if inbox.closed and not inbox.lines:
                return
            _send(out, {"id": req.get("id"), "ok": False, "code": "superseded"})
            continue
        answer["id"] = req.get("id")
        answer["cache_bytes"] = texts.bytes
        _send(out, answer)


def _parse(line: bytes) -> Optional[dict]:
    try:
        req = json.loads(line)
    except ValueError:
        return None
    return req if isinstance(req, dict) else None


def _id_of(line: bytes):
    req = _parse(line)
    return req.get("id") if req is not None else None


if __name__ == "__main__":
    main(sys.argv[1])
