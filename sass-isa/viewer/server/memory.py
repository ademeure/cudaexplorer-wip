"""The viewer's memory ceiling (`memory_max`): what this process and the engines it started hold,
and the evictions and refusals that keep them under it.

Each architecture a request names
loads its schema, the atlas its inputs and documents and the Encoding lab its index, each a number
of bytes per byte of the arch's schema.json (the *_PER_BYTE constants); a decode, an assemble or the
lab starts that arch's `sass serve` engines. A lab index of a schema the native store holds keeps
its large value tables in the file, so it holds all it will hold once it is built, but a confirmed
page reads each hit's variant whole for as long as it works on that hit: room for that
(NATIVE_LAB_PAGES) is admitted with the index and stays reserved, once for the process, while any
such index lives (`lab_index`; one request at a time holds a variant whole). Nothing else grows
with use: every memo is bounded by count.

An arch is the unit. A request holds each arch it resolves (`hold`, from app._arch_ctx) until it
ends (`request`), and nothing a request holds is given back under it, so a request never loses a
context, an index or the schema file its engine reads. Before a load or an engine start (`admitted`,
`engine_check`), room for it is made, cheapest first: the memos, then the siblings no request holds,
least recently used first (each with its engines, atlas inputs and lab index), then the primary's
atlas inputs and lab index, then the idle engines. A load that still does not fit is refused
(`Refused`, which http._guarded answers as 503 `memory_limit`) instead of growing past the ceiling.
After a request (`after_request`, at most once a second), a process found over the ceiling gives
memory back the same way. The primary's schema always stays, and each step drops only what is
rebuilt on demand from the same files, so no answer changes. Under a ceiling, a serving viewer also
gives back what nobody has used for `idle_release_s` (`release_idle`, run by `start_idle_sweep`):
the idle engines, the siblings no request holds, and the primary's atlas inputs and lab index, so
one person's visit does not keep what it loaded against everyone else's for the rest of the day. A
shared viewer keeps the primary's atlas inputs through the idle sweep, so no visitor pays their rebuild
(3.7 s) after a quiet spell; only the pressure step drops them there. A shared studio also stops the
corpus-index helpers nobody has used (corpus.State.stop_idle).
Whenever it gives back something of its own, idle or over the ceiling, it also empties the rw_synth
tiers artifact_io keeps for the atlases that read them (`_forget_synth_reads`). A sweep runs one full
collection only when something was given back since the last one, and only while no request scope
is open (`_collect_if_no_request`); the pressure step never collects.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import ctypes
import gc
import os
import sys
import threading
import time
import weakref

import viewerstore as VS
from rsi_core import forksafe

# Bytes per byte of an arch's schema.json, with margin. Measured 2026-10-25 on the repo's schemas:
# the parsed schema 14 (tracemalloc, sm_103a); the atlas inputs and index 17.5-31 and its documents
# 3-4.4 (process PSS after malloc_trim, sm_120a, sm_100a and sm_75); the lab index 15 (its deep size,
# sm_120a, an undercount); a `sass serve` engine 28-35 (PSS, 467 MiB for sm_80's). The first three
# are the legacy Python store's (VIEWER_NATIVE_STORE=0, and a file the native store loads through
# Python), LEGACY; the self-hosted server reads all four names.
CTX_PER_BYTE = 16
ATLAS_PER_BYTE = 40
LAB_PER_BYTE = 24
ENGINE_PER_BYTE = 36
# The same for a file the native store holds (tools/viewerstore.py, mode 1): the largest peak RSS
# growth per byte of schema.json, plus 15%. Measured on the build box, 2026-12-03, by
# `viewer/tests/memory_steps.py ARCH` (its per_byte, on sm_120a, sm_100a and sm_89): the schema
# loaded with every member and variant read 3.1, 2.4 and 4.8 (the legacy store's load alone 6.4 on
# sm_120a); the atlas inputs, index, F2FP document, ptx_correlation and rw_synth 41.7 and 25.1 on
# the first two. The atlas costs what the legacy one does, since its index and documents are not
# the schema. The lab's number is its index and eight cold queries at once, measured on 2026-12-04
# by `viewer/tests/lab_memory.py ARCH burst` (its per_byte) on sm_120a and sm_89: 0.5 and 0.7 (the
# legacy store's 17.1 and 19.2); the index itself keeps 2 to 4 MiB.
NATIVE_CTX_PER_BYTE = 6
NATIVE_ATLAS_PER_BYTE = 48
NATIVE_LAB_PER_BYTE = 1
# What a native lab index's confirmed pages hold for a time above the index, which is about the
# same whatever the schema's size: a page reads each hit's variant whole while it builds that hit's
# candidate words, and the largest variants (value tables of up to 262,144 values) are 75 and
# 99 MiB of peak RSS growth on sm_120a and sm_89 (lab_memory.py's pages_mib), so the largest plus
# 15%. One request at a time holds a variant whole (modcombo._WHOLE), so pages at once need the
# room of one. lab_index admits it with the index and keeps it reserved while the index lives.
NATIVE_LAB_PAGES = 115 << 20
_AFTER_REQUEST_EVERY_S = 1.0
# How long a load waits for another thread's make_room before it is refused. Nothing that holds the
# lock waits on an arch a request holds, so this is a backstop.
_ROOM_WAIT_S = 30.0
# How long an engine start waits for another thread's make_room before it decides on what is in use
# then (engine_check). One pass of room-making stops a sibling's engines (up to 2 s each,
# sass_client._kill) and measures the process, so a few seconds covers it.
_ENGINE_ROOM_WAIT_S = 5.0
# How often the idle sweep looks for what nobody has used for idle_release_s (start_idle_sweep).
_IDLE_EVERY_S = 60.0
# An admitted engine's reservation: all of it until its process exists, then what that process does
# not hold yet, for at most _ENGINE_LOAD_S (a `sass serve` loads its schema in 1 to 7 s,
# sass_client.park_idle), and nothing once the start failed or the process has gone.
_ENGINE_LOAD_S = 10.0

# What LRU.pop gives for a sibling another thread took first.
_GONE = object()
# The archs the running request holds (`request`, `hold`); None outside one.
_held: contextvars.ContextVar = contextvars.ContextVar("viewer_memory_held", default=None)


class Refused(BaseException):
    """A load or an engine start that the ceiling leaves no room for, once everything no request
    holds is given back. It derives from BaseException, as a cancellation does, so it passes every
    `except Exception` between the load and http._guarded, which answers 503 `memory_limit`: no
    route turns it into an answer of its own, and no memo keeps what the request had built."""


class State:
    def __init__(self, app):
        self.lock = threading.Lock()        # one make_room at a time
        # pins and reserved; held across no call; free in a forked child (forksafe keeps the lock
        # for the life of the process, a few dozen bytes per app)
        self.pin_lock = forksafe.fresh(threading.Lock())
        self.pins = collections.Counter()   # arch -> requests holding it
        self.requests = 0                   # request scopes open now; release_idle collects only at 0
        self.collecting = False             # the sweep's collection runs; a request starting waits
        self.collected = threading.Condition(self.pin_lock)    # notified as that collection ends
        self.collect_owed = False           # a give-back since the last collection (release_idle)
        self.releasing: set = set()         # archs a drop is giving back now; hold() waits for them
        self.released = threading.Condition(self.pin_lock)     # notified as a drop ends
        self.used: dict = {}                # arch -> when a request last held it (time.monotonic)
        self.reserved = 0                   # bytes admitted loads may not show in usage yet
        self.labs = weakref.WeakSet()       # native lab indexes alive: the pages' room (_reserved)
        # id(schema) -> [the admissions (admitted's [held bytes]) of the lab index builds running
        # for it], whose pages' room passes to the index as it is first registered (_lab_held)
        self.lab_builds: dict = {}
        self.start_lock = threading.Lock()  # one engine admission decision at a time; held across no wait
        self.starting: list = []            # [began, bytes, process or None] of engines admitted, loading
        self.checked_at = 0.0
        self.trim = _malloc_trim()


def _malloc_trim():
    """glibc's malloc_trim(0), which hands freed heap back to the system, or None elsewhere."""
    try:
        return ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return None


def _pss_kib(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def usage() -> int:
    """Bytes this process and every process it started hold (their PSS: a page shared by several
    counts a share in each)."""
    from rsi_core import proc
    me = os.getpid()
    return sum(_pss_kib(pid) for pid in [me, *proc.descendants(me)]) * 1024


@contextlib.contextmanager
def request(app):
    """One request's scope, or a warm-up's: each arch it holds stays loaded until it ends. The
    threads it hands work to share it (http.carry_context)."""
    held: set = set()
    token = _held.set(held)
    with app.memory.pin_lock:
        while app.memory.collecting:        # the sweep's collection started with no request scope open
            app.memory.collected.wait()
        app.memory.requests += 1
    try:
        yield
    finally:
        _held.reset(token)
        now = time.monotonic()
        with app.memory.pin_lock:
            app.memory.requests -= 1
            for arch in held:
                app.memory.pins[arch] -= 1
                if app.memory.pins[arch] <= 0:
                    del app.memory.pins[arch]
                app.memory.used[arch] = now     # in use until the request ended (release_idle)
        siblings = app.siblings
        if (held - {app.arch} and siblings.maxsize is not None and len(siblings) > siblings.maxsize
                and app.siblings_lock.acquire(blocking=False)):
            # the count bound waited for what this request held; when the lock is busy, the next
            # request that resolves a sibling trims instead (_load_arch_ctx trims on every hit)
            try:
                siblings.trim()
            finally:
                app.siblings_lock.release()


def hold(app, arch: str) -> None:
    """Keep `arch` loaded until the running request ends (outside a request, nothing is held). Either
    way it counts as a use of `arch`, which release_idle reads. While a drop gives `arch` back
    (_release_primary_atlas), this waits for it to end."""
    held = _held.get()
    with app.memory.pin_lock:
        while arch in app.memory.releasing:
            app.memory.released.wait()
        app.memory.used[arch] = time.monotonic()
        if held is not None and arch not in held:
            held.add(arch)
            app.memory.pins[arch] += 1


def held(app, arch: str) -> bool:
    """Whether a running request holds `arch` (the sibling LRU's `keep`)."""
    with app.memory.pin_lock:
        return arch in app.memory.pins


def _held_now(app) -> set:
    with app.memory.pin_lock:
        return set(app.memory.pins)


def _reserved(app) -> int:
    """Bytes admitted loads, starting engines and the native lab indexes' confirmed pages may not
    show in usage() yet."""
    return sum(_reservations(app))


def _reservations(app) -> tuple:
    """(bytes admitted loads and starting engines may not show in usage() yet, the room kept
    reserved for the variants the native lab indexes' confirmed pages read). That room stands while
    any such index lives, once for the process whatever their number, because one request at a
    time holds a variant whole (modcombo._WHOLE). Both are read in one step under pin_lock, where
    a lab index's room passes from its admission to the standing reservation in one step too
    (_lab_held), so a reader counts the first index's room once, before the handoff or after it.
    A later index's admission holds the room again while it builds and gives it back at its
    handoff."""
    with app.memory.pin_lock:
        reserved, starting = app.memory.reserved, list(app.memory.starting)
        labs = len(app.memory.labs)
    now, done = time.monotonic(), []
    for ent in starting:
        began, size, proc = ent
        if proc is None:
            reserved += size             # the start has not returned yet: its settle ends this
            continue
        left = size - _pss_kib(proc.pid) * 1024 if proc.poll() is None else 0
        if left > 0 and now - began < _ENGINE_LOAD_S:
            reserved += left
        else:
            done.append(ent)
    if done:
        _settle(app, done)
    return reserved, NATIVE_LAB_PAGES if labs else 0


def _settle(app, ents) -> None:
    with app.memory.pin_lock:
        app.memory.starting = [e for e in app.memory.starting if not any(e is d for d in ents)]


def need(app, arch: str, per_byte: int) -> int:
    """What loading `arch` adds: `per_byte` bytes per byte of its schema file."""
    path = app.arch_paths.get(arch) or (app.schema_path if arch == app.arch else None)
    try:
        size = os.path.getsize(path) if path else 0
    except OSError:
        size = 0
    return size * per_byte


# Memos a family keeps (family attribute, its LRU): each answers from the same files when cleared.
_MEMOS = (("disasm", "cache"), ("disasm", "func"), ("disasm", "section_ic"), ("disasm", "symidx"),
          ("search", "cache"), ("search", "kernels"), ("decode", "cross_decode"),
          ("decode", "modcombo_synth"), ("decode", "suggest"), ("explain", "oracle_cache"),
          ("http", "static_gz"), ("http", "schema_gz"), ("http", "public_gz"), ("http", "ptx_lean"),
          ("timing_law", "ops"))


def _forget_synth_reads() -> int:
    """Empty the rw_synth tiers artifact_io keeps for whoever read them last, and say how many went.
    The atlas reads one per arch (isa_atlas_forms, through sass_rw.load_synth), and artifact_io keeps
    the last two, which outlived every arch the viewer gave back: 1.59 GB at idle (on a
    shared server). The first atlas build of an arch after it reads that arch's tier from the file again
    and keeps it; a build already under way puts its tier back, and the next give-back empties it."""
    artifact_io = sys.modules.get("artifact_io")
    return artifact_io.forget_synth_reads() if artifact_io is not None else 0


def _collect_if_no_request(app) -> "float | None":
    """One full collection, started only while no request scope is open, and its seconds (None while
    a request or warm-up scope was open). What a give-back lets go of, the rw_synth tiers above all,
    is held in cycles through the atlas's own copies of sass_rw, which no automatic collection frees
    while the viewer is idle, since only allocation starts one: on the shared server this one found 8,520,163 objects in
    4.574 s at load 24.67 and took the viewer from 2,992,733 to 689,049 KiB.
    The check and the mark are one step under pin_lock, so a request that arrives after them waits at
    its start (request()) until the collection ends, so no request scope is open while it runs. Work
    in no request scope (some of http.py's routes, and the writing of a reply after its scope has
    closed) does not wait there, but it stalls too, as the collection holds the interpreter while it
    runs. gc.freeze() after the primary's load made the collection longer (6.493 s at load 15.33),
    so the viewer does not freeze (asks whether the cycles can be broken instead)."""
    with app.memory.pin_lock:
        if app.memory.requests:
            return None
        app.memory.collecting = True
    started = time.perf_counter()
    try:
        gc.collect()
    finally:
        with app.memory.pin_lock:
            app.memory.collecting = False
            app.memory.collected.notify_all()
    return time.perf_counter() - started


def _drop_memos(app, engine=None):
    for family, name in _MEMOS:
        memo = getattr(getattr(app, family, None), name, None)
        if memo is not None:
            memo.clear()
    with app.atlas.inputs.lock:
        entries = list(app.atlas.inputs.values())
    for ent in entries:
        ent.docs.clear()
        ent.rows.clear()
    _forget_synth_reads()
    yield "memos"


def _engine_paths(app, arch: str) -> set:
    """The schema files `arch`'s engines serve: its assembler's (an augmented copy, perhaps) and
    its decoder's, the same file unless the decoder has to route on a spill."""
    ctx = app.primary if arch == app.arch else (app.siblings.get(arch) or {})
    paths = {app.arch_paths.get(arch), getattr(ctx.get("asm"), "_path", None)}
    decoder = sys.modules.get("schema_decode")
    ent = decoder.ENGINE_CLIENTS.get(id(ctx.get("schema"))) if decoder is not None else None
    if ent is not None and ent[0] is not None:
        paths.add(ent[0].schema_path)
    return paths


def _evict_siblings(app, engine=None):
    """The siblings no request holds, least recently used first, each released as the LRU releases
    one it evicts (its on_evict: its engines, atlas inputs and lab index). What is held is read
    under the lock a request takes after it holds an arch, so a request that holds one either keeps
    it or finds it gone and loads it again. For an engine start (`engine`, the schema file it
    serves), the sibling lock is only tried, since the start may run under it (a sibling's load
    starts its assembler), and the sibling whose engine it is stays, since the start holds that
    engine's entry lock, which the release waits on."""
    while True:
        if engine is None:
            app.siblings_lock.acquire()
        elif not app.siblings_lock.acquire(blocking=False):
            return
        try:
            held = _held_now(app)
            arch = next((a for a in app.siblings if a not in held
                         and (engine is None or engine not in _engine_paths(app, a))), None)
            if arch is None:
                return
            app.siblings.on_evict(arch, app.siblings.pop(arch))
        finally:
            app.siblings_lock.release()
        yield f"sibling {arch}"


def _release_primary_atlas(app, idle_s: "float | None" = None,
                           now: "float | None" = None) -> "bool | None":
    """Drop the primary's atlas inputs and lab index, which its next Atlas or lab request builds
    again through admission; the primary's schema stays. Whether either was built, or None when
    nothing went: a request holds the primary, or (with `idle_s`) a drop is already giving it back
    or a request used the primary within `idle_s` of `now`. Without `idle_s` (the pressure step), a
    drop the idle sweep has begun is waited for instead, and the answer is False, so the step still
    counts and make_room measures what that drop freed. On a shared viewer,
    whose idle sweep keeps the atlas inputs, the step then drops them itself.

    For requests, the check and the drop are one step: under pin_lock the primary is checked and
    marked as being given back (`releasing`), and hold() waits until the mark goes. So a request
    either holds the primary first and keeps both, or waits and builds them again through
    admission. A check before the drop with nothing in between let a request find the lab index
    built, skip admission, and build it again after the drop. The drop
    itself runs after pin_lock, because modcombo holds its index lock for seconds while it builds
    another arch's index, and freeing up to about 2 GB of objects takes time too. So hold() makes
    only the primary's requests wait for a drop. A pressure step's make_room keeps its own lock
    across the drop, as it always did, so another load that needs room waits for it too.

    On a shared viewer the idle sweep keeps the atlas inputs and drops only the lab index, because
    their rebuild (2.84 s of CPU and 0.99 GiB of growth on the shared server) would fall on the next visitor after
    any quiet spell. Keeping them costs about 0.6 to 1.0 GiB at rest."""
    keep_inputs = idle_s is not None and app.cfg.shared
    with app.memory.pin_lock:
        if idle_s is None and app.arch in app.memory.releasing:
            while app.arch in app.memory.releasing:
                app.memory.released.wait()
            if not app.cfg.shared:
                return False
            # a shared viewer's idle sweep kept the atlas inputs, so this step goes on to drop them itself
        if app.arch in app.memory.pins or app.arch in app.memory.releasing:
            return None
        if idle_s is not None:
            # a primary with no use on record (nothing has asked for it since the start) counts from now
            if now - app.memory.used.setdefault(app.arch, now) <= idle_s:
                return None
        app.memory.releasing.add(app.arch)
    try:
        had = not keep_inputs and app.atlas.inputs.pop(app.arch, None) is not None
        modcombo = sys.modules.get("modcombo")
        if modcombo is not None:
            had = modcombo.invalidate(app.schema) or had
        app.atlas.forget_warm(app.arch)
        return had
    finally:
        with app.memory.pin_lock:
            app.memory.releasing.discard(app.arch)
            app.memory.released.notify_all()


def _drop_primary_atlas(app, engine=None):
    """The primary's atlas inputs and lab index, when no request holds the primary. A drop the idle
    sweep has begun is waited for and counts here, so what it frees is measured after this step; on a
    shared viewer, whose idle drop keeps the inputs, this step then drops them."""
    if _release_primary_atlas(app) is not None:
        yield f"{app.arch} atlas"


def _park_engines(app, engine=None):
    """Every idle `sass serve`; each starts again on its next request and replays its sessions
    (its modifier order), so it answers as before."""
    if "sass_client" in sys.modules:
        sys.modules["sass_client"].park_idle(0, _busy=engine)
    yield "idle engines"


_STEPS = (_drop_memos, _evict_siblings, _drop_primary_atlas, _park_engines)


def _in_use(app) -> int:
    """usage() and what admitted loads and starting engines may not show in it yet. The
    reservations are read first, because a starting engine's shrinks as its process grows: its PSS
    read after the usage sample would hide what it grew in between."""
    reserved = _reserved(app)
    return usage() + reserved


def _measure(app) -> int:
    if app.memory.trim is not None:
        app.memory.trim(0)
    return _in_use(app)


def _room_locked(app, need: int, engine=None) -> bool:
    limit = app.cfg.memory_max
    used = _in_use(app)
    if used + need <= limit:
        return True
    if need > limit:                    # nothing given back makes this room, so nothing is
        print(f"memory: {need / 2**30:.2f} GiB is more than all of {limit / 2**30:.2f} GiB, so it "
              "is refused", file=sys.stderr)
        return False
    gave = []
    for step in _STEPS:
        for what in step(app, engine):
            gave.append(what)
            used = _measure(app)
            if used + need <= limit:
                break
        if used + need <= limit:
            break
    fits = used + need <= limit
    print(f"memory: gave back {', '.join(gave) or 'nothing'}; {used / 2**30:.2f} of "
          f"{limit / 2**30:.2f} GiB in use" + ("" if fits else
          f", so {need / 2**30:.2f} GiB more is refused"), file=sys.stderr)
    return fits


def make_room(app, need: int, *, reserve: bool = False) -> bool:
    """Give memory back, cheapest first, until `need` more bytes fit under the ceiling; whether
    they do. With `reserve`, bytes that fit are reserved before another thread can count the same
    room (admitted releases them): the last check and the reservation run under the lock engine
    starts decide under (_start_engine), which an engine start may take while this one runs."""
    if not app.memory.lock.acquire(timeout=_ROOM_WAIT_S):
        return False
    try:
        for _ in range(2):              # again once, when an engine start took the room meanwhile
            if not _room_locked(app, need):
                return False
            if not reserve:
                return True
            with app.memory.start_lock:
                if _in_use(app) + need <= app.cfg.memory_max:
                    with app.memory.pin_lock:
                        app.memory.reserved += need
                    return True
        return False
    finally:
        app.memory.lock.release()


def _gib(n: int) -> str:
    return f"{n / 2**30:.1f} GiB"


def _and(words) -> str:
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _keys(lru) -> list:
    """The keys of an LRU read without its lock, which a bound drop holds while it waits on an
    engine's entry lock (LRU.trim), so a refusal under that entry lock must not take it."""
    for _ in range(3):
        try:
            return list(lru)
        except RuntimeError:            # it changed while being read
            pass
    return []


def _engine_arch(app, path: str, files: "dict | None" = None) -> "str | None":
    """The arch whose engine serves the schema file `path`: the arch of one of this viewer's files
    (`files`, {real path: arch}, read now when None), else the arch the file names
    (sass_client.server_arch), else None (the inline ops' own engine, on an empty schema)."""
    if files is None:
        files = {os.path.realpath(p): arch for arch in [app.arch, *_keys(app.siblings)]
                 for p in _engine_paths(app, arch) - {None}}
    client = sys.modules.get("sass_client")
    return files.get(os.path.realpath(path)) or (client.server_arch(path) if client else None)


def _engine_archs(app) -> dict:
    """{arch: bytes its live `sass serve` engines hold (their PSS)}."""
    client = sys.modules.get("sass_client")
    if client is None:
        return {}
    files = {os.path.realpath(p): arch for arch in [app.arch, *_keys(app.siblings)]
             for p in _engine_paths(app, arch) - {None}}
    out = collections.Counter()
    for path, pid in client.live_servers():
        arch = _engine_arch(app, path, files)
        if arch:
            out[arch] += _pss_kib(pid) * 1024
    return dict(out)


def _holding(app) -> str:
    """What the viewer holds besides its own arch's schema, in words: the engines of each arch and
    their measured size, the siblings it has loaded, the arches it keeps Atlas data for, which of
    them another request is using now (nothing gives those back until it ends), what loads still
    starting have reserved, and what the Encoding lab keeps reserved for its confirmed pages."""
    engines = _engine_archs(app)
    siblings, atlas = sorted(_keys(app.siblings)), sorted(_keys(app.atlas.inputs))
    parts = []
    if engines:
        parts.append("engines for " + _and(f"{a} ({_gib(n)})" for a, n in sorted(engines.items())))
    if siblings:
        parts.append(f"schema{'s' if len(siblings) > 1 else ''} for {_and(siblings)}")
    if atlas:
        parts.append(f"Atlas data for {_and(atlas)}")
    words = [f"it holds {_and(parts)}" if parts else f"it holds only its own {app.arch} schema"]
    mine = _held.get() or set()
    with app.memory.pin_lock:
        others = {a for a, n in app.memory.pins.items() if n > (a in mine)}
    busy = sorted(others & (set(engines) | set(siblings) | set(atlas)))
    if busy:
        words.append(f"Requests in progress are using {_and(busy)}")
    starting, labs = _reservations(app)
    if starting >= 1 << 20:
        words.append(f"Loads that are still starting have reserved {_gib(starting)} more")
    if labs >= 1 << 20:
        words.append(f"The Encoding lab keeps {_gib(labs)} more reserved for the variants its "
                     "confirmed pages read")
    return ". ".join(words)


def _refused(app, what: str, need: int = 0) -> Refused:
    """The refusal of `what`, naming what holds the memory, so the person reading it knows whether
    waiting will help (an idle arch goes back on its own) or someone else is using it now; and,
    for a load that needs more than the whole ceiling, that waiting will not help."""
    limit = app.cfg.memory_max
    if need > limit:
        return Refused(f"the ISA Viewer cannot {what}: it needs about {_gib(need)}, more than all "
                       f"{_gib(limit)} it may use, so trying again will not help")
    return Refused(f"the ISA Viewer is at its memory limit ({_gib(limit)}), so it cannot {what} "
                   f"now: {_holding(app)}. Try again in a minute.")


@contextlib.contextmanager
def admitted(app, arch: str, per_byte: int, what: str = "", extra: int = 0):
    """Room for loading `arch` (`per_byte` bytes per byte of its schema file, and `extra` bytes),
    kept for it while it loads; Refused when there is none. `what` names the load in the refusal.
    It gives [the bytes it keeps reserved], which the lab lowers as it hands its pages' room on
    to the index it built (_lab_held)."""
    room = need(app, arch, per_byte) + extra if app.cfg.memory_max else 0
    if room and not make_room(app, room, reserve=True):
        raise _refused(app, what or f"load {arch}", room)
    held = [room]
    try:
        yield held
    finally:
        with app.memory.pin_lock:
            app.memory.reserved -= held[0]


@contextlib.contextmanager
def room_for(app, size: int):
    """Under a ceiling, room for `size` more bytes, made cheapest first and kept for the caller while
    it starts what needs them, so two starts at once never count the same room (as admitted keeps it
    for a load). A start that finds no room goes on without it: corpus.py's helper restart, which
    must not fail because the memory a helper gave back is in other use for now."""
    held = size if app.cfg.memory_max and size > 0 and make_room(app, size, reserve=True) else 0
    try:
        yield
    finally:
        if held:
            with app.memory.pin_lock:
                app.memory.reserved -= held


def _per_byte(legacy: int, native: int, loads_natively: bool) -> int:
    """Bytes per schema byte a load reserves: `native` for one the native store holds in mode 1,
    `legacy` for one that loads through Python (LEGACY: VIEWER_NATIVE_STORE=0, or a file the
    library refuses), and both under the shadow modes, which hold both copies."""
    m = VS.mode()
    if m.startswith("shadow"):
        return legacy + native
    return native if loads_natively and m != "0" else legacy


def ctx_per_byte(native: bool = True) -> int:
    """What a schema load reserves; `native` False for a file the library refused (app._arch_ctx
    then loads it again through Python)."""
    return _per_byte(CTX_PER_BYTE, NATIVE_CTX_PER_BYTE, native)


def atlas_per_byte(schema, ptx_native: bool = True) -> int:
    """What an atlas build reserves for `schema`; `ptx_native` False when the library refused its
    ptx_correlation (atlas._inputs then reads it through Python)."""
    return _per_byte(ATLAS_PER_BYTE, NATIVE_ATLAS_PER_BYTE, VS.is_native(schema) and ptx_native)


def lab_index(app, arch: str, schema: dict):
    """The Encoding lab's index for `arch`'s `schema` (modcombo.support_index), admitted first
    when it is not built yet. A native schema's index is admitted with the room its confirmed pages
    need (NATIVE_LAB_PAGES), and that room stays reserved while the index lives (`_reserved`), so
    a page never grows the process past what admission allowed."""
    import modcombo as MC
    if MC.indexed(schema):
        return _lab_held(app, MC.support_index(schema))
    native = VS.is_native(schema)
    per_byte = _per_byte(LAB_PER_BYTE, NATIVE_LAB_PER_BYTE, native)
    with admitted(app, arch, per_byte, f"index {arch} for the Encoding lab",
                  extra=NATIVE_LAB_PAGES if native else 0) as held:
        if not (native and held and held[0]):       # no ceiling: no room to hand on
            return _lab_held(app, MC.support_index(schema))
        # listed before the index can be published, so whoever registers it first, this request
        # or one that finds it built, hands this admission's pages' room on to it (_lab_held)
        builds = app.memory.lab_builds
        with app.memory.pin_lock:
            builds.setdefault(id(schema), []).append(held)
        try:
            # between the index's publication (support_index's last step under its lock) and
            # _lab_held nothing raises on a reachable path but a MemoryError when the process is
            # out of memory (WeakSet.add allocates), because in the server lab_index runs only on
            # threads other than the main thread (its request threads and atlas's warm-up), which
            # get no signals; a caller on the main thread, as tests are, could also take a
            # KeyboardInterrupt there. Either lets the room go before the index is registered, and
            # the index then has no standing reservation until a later request registers it
            return _lab_held(app, MC.support_index(schema))
        finally:
            with app.memory.pin_lock:   # a build that raised, or a stand-in index: nothing passed
                left = [h for h in builds.get(id(schema), ()) if h is not held]
                if left:
                    builds[id(schema)] = left
                else:
                    builds.pop(id(schema), None)


def _lab_held(app, idx):
    """`idx`, the pages' room reserved from now while it lives, when it reads a native schema
    (SupportIndex.native; a test's stand-in for the index may not say). The admissions of the
    builds listed for its schema (lab_index) hold that room until then: it passes from them to the
    standing reservation in the same step under pin_lock that registers the index,
    whichever request registers it first, and _reservations reads both under that lock. A request
    that found no index keeps its admission's room until the first registration after it lists
    that admission, at the latest its own. Until then the room counts once for each admission that
    holds it, and once more for the standing reservation while any native index is registered
    (main admits `need` once per request that finds no index in the same way)."""
    if app is not None and getattr(idx, "native", False):
        with app.memory.pin_lock:
            app.memory.labs.add(idx)
            for held in app.memory.lab_builds.pop(id(idx.schema), ()):
                held[0] -= NATIVE_LAB_PAGES
                app.memory.reserved -= NATIVE_LAB_PAGES
    return idx


def _start_engine(app, size: int):
    """The reservation of `size` more bytes for an engine start when they fit now, else None; one
    decision at a time, so two starts never count the same room."""
    with app.memory.start_lock:
        if _in_use(app) + size > app.cfg.memory_max:
            return None
        ent = [time.monotonic(), size, None]
        with app.memory.pin_lock:
            app.memory.starting.append(ent)
        return ent


def engine_check(app):
    """The check sass_client runs before it starts an engine (sass_client.set_spawn_check): room
    for ENGINE_PER_BYTE bytes per byte of the schema file it will load, reserved while it loads, or
    Refused. It makes room under room-making's lock, only trying the sibling lock and never
    releasing its own engine (_evict_siblings, park_idle's `_busy`), so it never waits on another
    engine or the sibling lock. When another thread is making room, it waits for that thread up
    to _ENGINE_ROOM_WAIT_S, then makes room itself; past that wait it fits or is refused on what is
    in use then, as it did before it waited at all.

    Why the wait is bounded: the check runs under its engine's entry lock, and perhaps under the
    sibling lock (a sibling's load starts its assembler), and the thread making room may be
    waiting on either, to release that sibling. Waiting for that thread's lock without a bound
    would then be a deadlock. The wait for room-making's lock is the only wait this check adds, so
    any cycle through it ends when the wait does: the start goes on without the lock, ends, and
    lets go of its entry lock and the sibling lock, and the room-making goes on. The worst case
    stalls both by _ENGINE_ROOM_WAIT_S once; a room-making that waits on nothing this start holds,
    the usual case, ends in its own time, which is well inside it."""
    def check(path: str) -> None:
        if not app.cfg.memory_max:
            return
        try:
            size = os.path.getsize(path) * ENGINE_PER_BYTE
        except OSError:
            return                       # the start fails on its own, naming the file
        if app.memory.lock.acquire(timeout=_ENGINE_ROOM_WAIT_S):
            try:
                _room_locked(app, size, engine=path)
            finally:
                app.memory.lock.release()
        ent = _start_engine(app, size)
        if ent is None:
            arch = _engine_arch(app, path)
            raise _refused(app, f"start {arch}'s `sass serve` engine" if arch
                           else "start another `sass serve` engine", size)

        def settle(proc) -> None:
            # A failed start reserves nothing more, nor does a shared engine's connection (its
            # memory is not this process's); a started one holds the rest until it has loaded or
            # gone (_reserved).
            if proc is None or getattr(proc, "pid", None) is None:
                _settle(app, [ent])
            else:
                ent[2] = proc
        return settle
    return check


def after_request(app) -> None:
    """At most once a second: give memory back while the process is over its ceiling."""
    if not app.cfg.memory_max:
        return
    now = time.monotonic()
    if now - app.memory.checked_at < _AFTER_REQUEST_EVERY_S:
        return
    app.memory.checked_at = now
    if usage() > app.cfg.memory_max:
        make_room(app, 0)


def release_idle(app, idle_s: float, now: "float | None" = None) -> list:
    """Give back what nobody has used for more than `idle_s` seconds, and say what went: each
    sibling that no request holds and none has held for that long, with its engines, atlas inputs
    and lab index (the sibling LRU's on_evict), then the primary's atlas inputs and lab index on the
    same rule (on a shared viewer only its lab index), then each `sass serve` engine no request has
    used for that long
    (sass_client.park_idle, which leaves one mid-request alone and keeps its sessions, so it starts
    again as it was). The primary's schema always stays. On a shared studio, last, each corpus
    member's corpus-index helpers that no request has used for that long stop
    (corpus.State.stop_idle; the next use starts them again). When anything of this process went,
    so do the rw_synth tiers artifact_io keeps (_forget_synth_reads), which the log line counts but
    the answer does not name, and then, if no request scope is open, one full collection frees what
    they and the rest held in cycles (_collect_if_no_request: 4.6 s on the shared server, which a request arriving
    meanwhile waits out). One put off because a request scope was open stays owed
    (State.collect_owed), and the next sweep with none open makes it up once, whether or not that
    sweep gives anything back. A stopped helper's memory was its own process's, so its stop empties
    no tiers and asks for no collection. What is held is read under the sibling lock, which a
    request takes after it holds an arch, as in _evict_siblings. For the primary's requests, its
    check and drop are one step (_release_primary_atlas)."""
    now = time.monotonic() if now is None else now
    gave = []
    with app.siblings_lock:
        with app.memory.pin_lock:
            for arch in _keys(app.siblings):
                # a sibling with no use on record (loaded outside a request) counts from now
                app.memory.used.setdefault(arch, now)
        lru = app.siblings
        for arch in _keys(lru):
            # The check and the removal are one step under pin_lock, where a request holds an arch
            # before it looks the arch up, so a request either holds it first and keeps it, or finds it
            # gone and loads it again through admission.
            # The LRU's own lock is only tried there, because a bound drop holds it while it waits on
            # pin_lock (the LRU's keep) or an engine's entry lock; a busy one waits for the next sweep.
            with app.memory.pin_lock:
                if arch in app.memory.pins or now - app.memory.used.get(arch, now) <= idle_s:
                    continue
                if not lru.lock.acquire(blocking=False):
                    continue
                try:
                    ctx = lru.pop(arch, _GONE)
                finally:
                    lru.lock.release()
            if ctx is _GONE:
                continue
            lru.on_evict(arch, ctx)
            gave.append(f"sibling {arch}")
    if _release_primary_atlas(app, idle_s, now):
        gave.append(f"{app.arch} lab index" if app.cfg.shared else f"{app.arch} atlas")
    client = sys.modules.get("sass_client")
    if client is not None:
        parked = client.park_idle(0, idle_s=idle_s)
        if parked:
            gave.append(f"{parked} idle engine" + ("s" if parked > 1 else ""))
    # other processes' memory, so they join `gave` after the collection and the trim are decided
    helpers = app.corpus.stop_idle(idle_s, now) if app.cfg.shared else []
    tiers = 0
    if gave:
        ctx = None      # the last sibling given back goes now, so the collection and the trim see it gone
        tiers = _forget_synth_reads()
        app.memory.collect_owed = True
    # Once a sweep, and only here (_measure never collects): after a give-back since the last
    # collection, so one put off by an open request scope is made up by the next sweep with none.
    seconds = _collect_if_no_request(app) if app.memory.collect_owed else None
    if seconds is not None:
        app.memory.collect_owed = False
    if (gave or seconds is not None) and app.memory.trim is not None:
        app.memory.trim(0)              # hand the freed heap back to the system, as _measure does
    gave += helpers
    swept = (f"; a full collection took {seconds:.1f} s" if seconds is not None
             else "; the full collection waits for a sweep with no request scope open"
             if app.memory.collect_owed else "")
    if gave:
        # The tiers may belong to an arch still in use, so they are not among what nobody used.
        also = (f", and artifact_io let go of the {tiers} rw_synth tier" + ("s" if tiers > 1 else "")
                + " it kept") if tiers else ""
        print(f"memory: gave back {', '.join(gave)}, which nobody used for {idle_s / 60:g} min{also}"
              f"{swept}", file=sys.stderr)
    elif seconds is not None:
        print(f"memory: made up the full collection an open request scope put off{swept}",
              file=sys.stderr)
    return gave


def start_idle_sweep(app):
    """Under a ceiling, start the thread that runs release_idle every _IDLE_EVERY_S (or every
    `idle_release_s`, when that is shorter), and return what stops it and waits for it; None when
    there is no ceiling or `idle_release_s` is 0. Without a ceiling nothing needs the room, and a
    viewer that warmed every sibling at boot keeps them for the first cross-arch request."""
    idle_s = app.cfg.idle_release_s
    if not (app.cfg.memory_max and idle_s):
        return None
    stop = threading.Event()

    def sweep() -> None:
        while not stop.wait(min(_IDLE_EVERY_S, idle_s)):
            try:
                release_idle(app, idle_s)
            except Exception as e:      # the sweep must outlive one bad pass
                print(f"memory: idle sweep failed: {type(e).__name__}: {e}", file=sys.stderr)

    thread = threading.Thread(target=sweep, daemon=True, name="memory-idle-sweep")
    thread.start()

    def halt() -> None:
        stop.set()
        thread.join(timeout=10)
    return halt
