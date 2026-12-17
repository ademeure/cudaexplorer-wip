"""Shared client for the resident regen-rs `sass serve` JSONL server.

A per-schema-path registry with lazy spawn, restart-on-death with one retry, file-identity
invalidation and atexit teardown; no Python fallback (a missing binary is a build error).
SassServeClient wraps the proto-2 decode ops after a `caps` handshake. Must not import
schema_decode or sass_assemble, which both import this module.

SASS_ENGINE_NATIVE puts libsass_engine (sass_engine_native) inside this process where a server
would run; beside an engine binary named by SASS_SERVE_BIN or an alias, only as the pin's pair (`_tie`).
"""

from __future__ import annotations

import atexit
import errno
import fcntl
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import weakref

_TOOLS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_TOOLS)
from rsi_core import forksafe  # noqa: E402
from rsi_core import paths as _paths  # noqa: E402
from rsi_core import serve_mode as _serve_mode  # noqa: E402

_native = None          # the module sass_engine_native, imported once SASS_ENGINE_NATIVE is set


def _native_mode():
    """None for the `sass serve` subprocess, as when SASS_ENGINE_NATIVE is unset or empty, without
    importing the library's loader; else the loader's word for the variable (sass_engine_native.mode)."""
    global _native
    if not os.environ.get("SASS_ENGINE_NATIVE", "").strip():
        return None
    if _native is None:
        import sass_engine_native
        _native = sass_engine_native
    return _native.mode()


def _is_engine(proc):
    """Whether `proc` is the library's engine (sass_engine_native.Engine), not a `sass serve` process."""
    return _native is not None and isinstance(proc, _native.Engine)


SERVE_PROTO = 2
DECODE_OPS = ("caps", "condholds", "decparts", "decv", "modorder", "opdec",
              "opstr", "routedisq", "routen")


_SPILL_GRACE_S = 60


def _pid_alive(pid):
    """/proc/<pid> on Linux, else signal 0. Both call a zombie or another user's process alive, so a
    reap errs toward leaking."""
    if sys.platform.startswith("linux"):
        return os.path.exists("/proc/%d" % pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _all_visible() -> bool:
    """Can /proc see every possible owner? Not from a private pid namespace (a bwrap sandbox shares
    /tmp), so then reap nothing (rsi_core.pidreclaim.sees_all_processes)."""
    if not sys.platform.startswith("linux"):
        return True
    try:
        from rsi_core.pidreclaim import sees_all_processes
    except ImportError:
        return False
    return sees_all_processes()


def spill_tempfile(prefix, suffix=".json"):
    """mkstemp whose name carries the owning pid, reaping dead owners' spills.

    A spill must outlive the call, and atexit does not run on SIGKILL or default SIGTERM: one sweep
    found 4.70 GB of orphans. A recycled pid makes the reap skip, so it leaks rather than unlink a
    live file.
    """
    import glob
    import time
    pat = os.path.join(tempfile.gettempdir(), prefix + "*")
    try:
        now = time.time()
        for p in (glob.glob(pat) if _all_visible() else ()):
            base = os.path.basename(p)[len(prefix):]
            pid = base.split("_", 1)[0]
            if not pid.isdigit() or _pid_alive(int(pid)):
                continue
            if now - os.stat(p).st_mtime < _SPILL_GRACE_S:
                continue
            os.unlink(p)
    except Exception:
        pass
    fd, path = tempfile.mkstemp(prefix="%s%d_" % (prefix, os.getpid()),
                                suffix=suffix)
    global _spill_owner
    with _spills_lock:
        if _spill_owner != os.getpid():
            # One atexit handler per process; a forked child starts its own set.
            _spill_owner = os.getpid()
            _owned_spills.clear()
            atexit.register(_unlink_owned_spills, _spill_owner)
        _owned_spills.add(os.path.realpath(path))   # a client holds the real path (schema_path)
    return fd, path


_owned_spills = set()
_spill_owner = None
_spills_lock = forksafe.fresh(threading.Lock())


def _unlink_owned_spills(owner):
    # A forked child's normal exit must not delete a spill its parent's server still reads.
    if os.getpid() != owner:
        return
    for q in list(_owned_spills):
        try:
            os.unlink(q)
        except OSError:
            pass


def release_spill(path):
    """Remove a spill this process made. A forked child that gives up its parent's (one its read jail
    hides, schema_decode._readable) leaves the file to the parent, whose server may still read it, as
    _unlink_owned_spills does at the child's exit."""
    path = os.path.realpath(path)
    with _spills_lock:
        mine = _spill_owner == os.getpid() and path in _owned_spills
        _owned_spills.discard(path)
    if not mine:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _engine():
    """The engine binary rsi_core.paths.sass_bin() names: one answer per process, the same file every
    other reader gets. Its refusal (rsi_core.paths.Unresolved, a FileNotFoundError) propagates and
    names the setting to fix: a missing build, an alias that is not an executable file, or names
    that disagree."""
    return _paths.sass_bin()


def __getattr__(name):
    # SASS_BIN stays importable for its readers, but is the engine this client runs at the moment
    # it is read, never a value frozen at import. `from sass_client import SASS_BIN` still copies
    # the value at that import, so code that keeps a binary reads sass_client.SASS_BIN each time.
    if name == "SASS_BIN":
        return _engine()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


BUILD_HINT = ("sass serve binary not found (looked at $SASS_SERVE_BIN, then "
              "regen-rs/target/{fast,release}/sass) — set SASS_SERVE_BIN or "
              "build it with `make sass-native` at the repo root")


# One server per schema realpath; the stat identity at spawn makes a rewritten schema get a fresh
# server.

_servers = {}
_sessions = {}  # Sticky requests replayed on every (re)spawn.
_session_owners = {}
_pinned_sessions = set()  # Sessions set without an owner, kept until exit.
_servers_lock = forksafe.fresh(threading.Lock())
_atexit_armed = False
_last_used = forksafe.fresh({})


def _env_live_cap():
    """$SASS_SERVE_LIVE_CAP read once at import, so every process of a run inherits it (sass-
    isa/conftest.py sets it). Unset or empty is 0, no cap; anything but a whole number refuses."""
    raw = os.environ.get("SASS_SERVE_LIVE_CAP", "").strip()
    if not raw:
        return 0
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"SASS_SERVE_LIVE_CAP={raw!r}: want a whole number >= 0 "
                         f"(0 or unset: no cap)")
    return n


_live_cap = _env_live_cap()
_spawn_check = None                     # set_spawn_check


def _after_fork_child():
    """A forked child must not inherit the parent's servers, and runs at the fork because it closes
    descriptors: the child's copies of a server's pipes would keep that server from seeing EOF when
    its own process lets go, and the inherited atexit would kill the parent's server. Drop the
    registry, close inherited pipe ends, never signal or reap the parent's process. Keep the
    sessions: a surviving client believes its sticky state is installed, so the child's first spawn
    must replay it. (forksafe renews the locks.)
    """
    global _atexit_armed
    for ent in list(_servers.values()):
        proc = ent[0]
        if _is_engine(proc):
            # The library's engine goes without its lock or a call into the library; its shadow-strict
            # `sass serve` goes like any other server.
            proc.forget()
            proc = proc.shadow
        if proc is None:
            continue
        for f in (proc.stdin, proc.stdout):
            # Close the fd, not the file object: its flush lock may be held forever by a parent
            # thread that was mid-write at fork. `_orphaned` keeps the finalizer from closing it
            # either.
            try:
                os.close(f.fileno())
            except Exception:
                pass
            _orphaned.append(f)
        # Mark it reaped so Popen.__del__ never waitpid()s a pid this process did not fork.
        try:
            proc.returncode = 0
        except Exception:
            pass
        _close_errfd(proc)                      # nor keep its stderr file alive
    _servers.clear()
    _atexit_armed = False


_orphaned: list = []
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _statkey(path):
    return _statkey_of(path, os.stat(path))


def _statkey_of(path, st):
    """`_statkey`'s key for the stat `st` of the file at `path` (an fstat of a descriptor open on it)."""
    # Atomic replacement can preserve size+mtime; inode/ctime still invalidate.
    if _is_augment_cache_entry(path):
        # A shared aug_<hash>.json cache entry gets a new inode on rebuild, but every cache hit
        # touches its timestamps; keying on them respawned every server on each hit (a 10 s census
        # took 20 min).
        return (st.st_dev, st.st_ino, st.st_size)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


_BIN_SHA = {}


def _bin_stamp(exe):
    """sha256 of the `sass serve` binary `exe` (memoized by stat), None when missing. Content, not
    stat: a touch keeps the server, a rebuild retires it."""
    try:
        st = os.stat(exe)
    except OSError:
        return None
    key = (exe, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    got = _BIN_SHA.get(key)
    if got is None:
        import hashlib
        try:
            with open(exe, "rb") as f:
                got = hashlib.file_digest(f, "sha256").hexdigest()
        except OSError:
            return None
        _BIN_SHA.clear()
        _BIN_SHA[key] = got
    return got


def _entry_stamp(exe):
    """What a server answers as: the engine binary's sha256 (`_bin_stamp`), and when the library is
    asked for, that with the mode, so that a change of either retires the server. Every request comes
    through here, so one for which the library is asked and cannot be used raises NativeRefusal here."""
    stamp = _bin_stamp(exe)
    mode = _native_mode()
    if mode is None:
        return stamp
    # refuses when it cannot load, is not the pin's beside a named binary, or is no longer the file loaded
    _native.library(**_refuse_native(mode, exe))
    return (stamp, mode)


def _is_augment_cache_entry(path):
    n = os.path.basename(os.fspath(path))
    return n.startswith("aug_") and n.endswith(".json")


def _kill(proc):
    if proc is None:
        return
    if _is_engine(proc):
        proc.close()
        _kill(proc.shadow)
        return
    if proc.poll() is None:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            # Unbounded on purpose: the caller drops `proc` on return, so an unreaped child stays a
            # zombie.
            try:
                proc.wait()
            except Exception:
                pass
    for pipe in (proc.stdin, proc.stdout):
        try:
            pipe.close()
        except Exception:
            pass
    _close_errfd(proc)


def _close_errfd(proc):
    """Drop this process's hold on a server's stderr file (_spawn), which has no name left."""
    fd, proc._sass_errfd = getattr(proc, "_sass_errfd", None), None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def _force_stop(proc):
    """Closing stdin can wait on the writer's lock; killing first wakes that writer with EPIPE."""
    if _is_engine(proc):
        proc = proc.shadow                      # the library has no writer; its shadow's may wait
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.kill()
        proc.wait(timeout=2)
    except Exception:
        pass


def _stderr_tail(proc):
    if _is_engine(proc):
        # why the library's engine stopped, else the tail of its shadow's stderr
        return proc.death or _stderr_tail(proc.shadow)
    try:
        fd = proc._sass_errfd                   # pread: the server writes at the shared offset
        lines = os.pread(fd, os.fstat(fd).st_size, 0).decode(errors="replace").strip().splitlines()
        return lines[-1] if lines else ""
    except Exception:
        return ""


def _shutdown_all():
    with _servers_lock:
        entries = list(_servers.values())
        _servers.clear()
        _last_used.clear()
        for ent in entries:
            ent[3] = False
    for ent in entries:
        with ent[1]:
            _kill(ent[0])
            ent[0] = None


def park_idle(keep=0, *, idle_s=None, now=None, _busy=None):
    """Stop every live server but the `keep` most recently used; return how many were stopped.
    With `idle_s`, stop only those that no request has used for more than `idle_s` seconds (a
    request's start marks its use, and one still running is left alone anyway), counted back from
    `now` (time.monotonic(), unless a caller's clock says otherwise).

    A parked server respawns on its next request (1-7 s, 0.5-2 GB each) and replays its sticky
    sessions; one mid-request is left alone, as is `_busy`. Sessions stay only while a client that
    set them is alive (or one was set without an owner): a respawn without them would decode under
    the default modifier order, a silent wrong answer.
    """
    with _servers_lock:
        ents = [(p, e, e[0]) for p, e in _servers.items() if p != _busy and e[3]]
    live = [(p, e) for p, e, proc in ents if proc is not None and proc.poll() is None]
    live.sort(key=lambda pe: _last_used.get(pe[0], 0.0), reverse=True)
    live = live[max(0, keep):]
    since = None if idle_s is None else (time.monotonic() if now is None else now) - idle_s
    if since is not None:
        live = [(p, e) for p, e in live if _last_used.get(p, 0.0) < since]
    stopped = 0
    for path, ent in live:
        if not ent[1].acquire(blocking=False):
            continue
        try:
            if ent[0] is None or not ent[3]:
                continue
            # a request may have used it while an earlier one was stopping
            if since is not None and _last_used.get(path, 0.0) >= since:
                continue
            _kill(ent[0])
            ent[0] = None
            stopped += 1
            with _servers_lock:  # Entry lock, then the registry's: set_session's order.
                if _servers.get(path) is ent:
                    ent[3] = False  # A caller holding it retries on a fresh entry.
                    del _servers[path]
                    _last_used.pop(path, None)
        finally:
            ent[1].release()
    with _servers_lock:
        # Every path without a server whose owners have gone since.
        for path in [p for p in _sessions if p not in _servers]:
            _forget_sessions_locked(path)
    return stopped


def forget_all():
    """Drop every server entry and sticky session this process holds, and signal no process: a
    fork pool's worker starts with no client state (the at-fork hook has already dropped the
    parent's servers, but keeps their sessions)."""
    with _servers_lock:
        _servers.clear()
        _sessions.clear()


def _forget_sessions_locked(path):
    """Drop `path`'s sessions unless a server, a live owner, or an ownerless session relies on them.
    Caller holds _servers_lock.
    """
    if path in _servers or path in _pinned_sessions:
        return
    owners = _session_owners.get(path)
    if owners is not None and len(owners):
        return
    _sessions.pop(path, None)
    _session_owners.pop(path, None)


def _hold_cap():
    """Back under the cap after a request; concurrent requests on distinct schemas can exceed it
    while they run."""
    if _live_cap > 0:
        park_idle(_live_cap)


def set_spawn_check(fn):
    """Have ``fn(path)`` run before a server for ``path`` starts (None: nothing runs); it may make
    room, or raise to refuse the start (the ISA viewer's memory ceiling). It may return a callable,
    which is called once the start has ended with the new process, or None when it failed; what
    that call raises is ignored, so it never changes the start. Returns
    the previous one. It runs under that path's entry lock, so it must not wait on another entry's
    (park_idle does not) or on any lock a thread holding one may wait for."""
    global _spawn_check
    prev, _spawn_check = _spawn_check, fn
    return prev


def set_live_cap(n):
    """At most `n` live servers (0: no cap); returns the previous cap. A spawn beyond it parks the
    least recently used; a lower cap parks idle excess immediately."""
    global _live_cap
    prev, _live_cap = _live_cap, max(0, int(n))
    if _live_cap > 0:
        park_idle(_live_cap)
    return prev


def server_paths():
    """The schema paths that hold a resident server entry, live or not: what drop_server takes."""
    with _servers_lock:
        return list(_servers)


def live_servers():
    """(path, pid) of each live server. The pid is None for the library's engine, which runs in this
    process (sass_engine_native.Engine), including one with a shadow-strict `sass serve` beside it."""
    with _servers_lock:
        procs = [(p, e[0]) for p, e in _servers.items()]
    # One read per entry: a park may clear it.
    return [(p, proc.pid) for p, proc in procs if proc is not None and proc.poll() is None]


def _open_regular(path):
    """`path` opened for binary reading without blocking, so a FIFO or a lease on it never hangs a
    caller that may hold a lock, and only as a regular file. A FIFO, a socket, a device, a leased file
    and one this process may not read (a read jail granted an older inode of it) raise
    PermissionError, which augmented-cache recovery counts as a missing entry
    (sass_assemble_reserved._is_missing_augmented); a missing file raises FileNotFoundError."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.ENXIO, errno.EACCES, errno.EPERM):
            raise PermissionError(e.errno, os.strerror(e.errno), path) from e
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PermissionError(errno.EACCES, "not a regular file", path)
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _spawn(path):
    """A `sass serve` on the schema at `path`, with `_sass_schema_key`: the stat key of the very file
    it loads. The server reads the schema through a descriptor opened here (`/dev/fd/N`), so a
    directory on the way swapped and put back cannot hand it another file under that key.
    The open never blocks and takes a regular file only (`_open_regular`), so a FIFO at the path
    cannot hang it. The server keeps the descriptor for its life, so an evicted augmented entry it
    serves stays on disk until it exits. When SASS_ENGINE_NATIVE asks for the library, the library's
    engine loads the bytes of that same open file instead, and in shadow-strict mode a `sass serve` on
    it runs beside the engine."""
    exe = _engine()
    if not os.path.isfile(exe):
        raise RuntimeError(BUILD_HINT)
    mode = _native_mode()
    if mode is not None:
        tie = _refuse_native(mode, exe)
        try:
            with open(exe, "rb") as f:
                script = f.read(2) == b"#!"
        except OSError as e:
            raise _native.NativeRefusal(f"SASS_ENGINE_NATIVE asks for the library, and the engine {exe} "
                                        f"cannot be read ({e})") from e
        if script:
            raise _native.NativeRefusal(f"SASS_ENGINE_NATIVE asks for the library, and the engine {exe} "
                                        "is a script, which the library cannot stand in for")
    with _open_regular(path) as schema:
        st = os.fstat(schema.fileno())      # before the bytes are read, as `sass serve` reads them after it
        if mode is not None:
            data = schema.read()
            schema.seek(0)      # the duplicate below shares this offset (on macOS so does /dev/fd)
        # at 3 or above: in a caller whose stdin is closed it would be 0, and the request pipe
        # Popen puts there would be read as the schema
        schema_fd = fcntl.fcntl(schema.fileno(), fcntl.F_DUPFD_CLOEXEC, 3)
    try:
        if mode is None:
            proc = _spawn_serve(exe, schema_fd)
        else:
            proc = _native.Engine(_native.library(**tie), data)
            if mode == "shadow-strict":
                try:
                    proc.shadow = _spawn_serve(exe, schema_fd)
                except BaseException:
                    proc.close()
                    raise
    finally:
        os.close(schema_fd)
    proc._sass_schema_key = _statkey_of(path, st)
    return proc


def _spawn_serve(exe, schema_fd):
    """`exe serve` on the schema open at `schema_fd`."""
    # A temp file, never a pipe: an unread pipe fills and wedges the server. Pid-tagged like
    # spills. Its name goes once the server holds it, and this process reads it through the fd
    # it keeps (/proc/<pid>/fd/2 still shows it).
    fd, errfile = spill_tempfile("sass_serve_stderr_", suffix=".log")
    try:
        proc = subprocess.Popen(
            [exe, "serve", "--schema", f"/dev/fd/{schema_fd}"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=fd, text=True, pass_fds=(schema_fd,))
    except BaseException:
        os.close(fd)
        raise
    finally:
        release_spill(errfile)
    proc._sass_errfd = fd
    return proc


def _refuse_native(mode, exe):
    """Raise NativeRefusal when the library, asked for as `mode`, cannot stand in for the engine `exe` in
    this process; else return what sass_engine_native.library takes to load it (`_tie`). `_spawn` adds the
    one check that reads the engine's file (a script)."""
    named = [n for n in _paths.SASS_BIN_ENV if os.environ.get(n, "").strip()]
    if _READ_TIMEOUT_S > 0:
        why = "SASS_CLIENT_READ_TIMEOUT_S is set, and a call into the library cannot time out"
    elif _serve_mode.guest_worker():
        why = ("this is a guest build's worker, whose memory limits a schema loaded inside it would "
               "break (KernelScope's serve/guest_build.py)")
    elif _spawn_check is not None:
        why = ("a spawn check is installed, and it measures a server's process, which the library's "
               "engine does not have")
    elif mode == "native" and named:
        # A release names its pinned engine this way, so the library answers in its place only as the
        # pin's pair.
        tie, why = _tie(named[0], exe)
        if why is None:
            return tie
    else:
        return {}
    raise _native.NativeRefusal(f"SASS_ENGINE_NATIVE={os.environ.get('SASS_ENGINE_NATIVE')!r}: {why}")


def _tie(name, exe):
    """(the arguments of sass_engine_native.library, None) when the library may stand in for the engine
    binary `exe` that the variable `name` names, else (None, why). This is the whole allow-list, the pin's
    two sha256s and nothing wider: `exe` must be the pin's sass (its `_bin_stamp`), and the pin must name a
    library, whose sha256 the loader compares with the pin's before it loads the file."""
    try:
        sass, library = _pinned_pair()
    except Exception as e:      # no pin, no reader of it in this tools folder, a malformed one: all refuse
        return None, (f"{name} names the engine binary {exe}, which the library stands in for only as the "
                      f"pin's pair, and the pin gives none here ({type(e).__name__}: {e})")
    stamp = _bin_stamp(exe) or "unreadable"
    if library is None:
        return None, (f"{name} names the engine binary {exe} (sha256 {stamp[:12]}, the pin's sass {sass[:12]}), "
                      "and the pin names no library to stand in for it")
    if stamp != sass:
        return None, (f"{name} names the engine binary {exe}, whose sha256 {stamp[:12]} is not the pin's sass "
                      f"{sass[:12]}, so the pin's library {library[:12]} does not stand in for it")
    return {"beside": exe, "want": library}, None


_PIN_PAIR = {}


def _pinned_pair():
    """pinned_engine.pinned_pair of the pin above sass-isa (pinned_engine.find_pin): the full sha256s of the
    pin's engine binary and library, library None when it names none. Every request asks, so the pin's
    path is looked for once and the pair is memoized by the pin file's stat. It raises when there is no
    pin, no reader of it, or the pin disagrees with the record (pinned_engine.Refused)."""
    import pinned_engine
    pin = _PIN_PAIR.get("pin")
    if pin is None:
        pin = pinned_engine.find_pin()
        if pin is None:
            raise pinned_engine.Refused("there is no ops/release/engine_pin.json above sass-isa")
    st = os.stat(pin)
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    got = _PIN_PAIR.get(key)
    if got is None:
        got = pinned_engine.pinned_pair(pin)
        _PIN_PAIR.clear()
        _PIN_PAIR.update({"pin": pin, key: got})
    return got


def _entry(path):
    """The [proc, lock, statkey, active, bin_stamp] entry for `path`, invalidated when the schema
    file or the binary's bytes changed. ent[2] is the schema's stat key, and once a server starts,
    the key of the very file it loaded (`_spawn`; sass_assemble._bound_to_engine reads it). A
    deleted file is not stale: only a respawn needs it back."""
    global _atexit_armed
    # Outside the try: the finder's refusal (a missing build, an alias that is not an executable
    # file, names that disagree) is a FileNotFoundError too, and must refuse the request rather
    # than let a live server answer it.
    exe = _engine()
    try:
        # A replaced `sass serve` respawns, so a server never answers as the old binary under the
        # new name.
        key = _statkey(path)
        stamp = _entry_stamp(exe)
    except FileNotFoundError:
        with _servers_lock:
            ent = _servers.get(path)
            proc = ent[0] if ent is not None else None
            live = (ent is not None and ent[3] and proc is not None
                    and proc.poll() is None)
        if live:
            mode = _native_mode()
            if (ent[4][1] if isinstance(ent[4], tuple) else None) != mode:
                raise       # another engine is asked for now than the one that lives, and none starts without the file
            if mode is not None:
                _native.library(**_refuse_native(mode, exe))
            return ent
        raise
    stale = None
    with _servers_lock:
        if not _atexit_armed:
            atexit.register(_shutdown_all)
            _atexit_armed = True
        ent = _servers.get(path)
        if ent is not None and (ent[2] != key or ent[4] != stamp):
            ent[3] = False
            stale = ent
            ent = None
        if ent is None:
            ent = [None, threading.Lock(), key, True, stamp]
            _servers[path] = ent
    if stale is not None:
        # Wait for a running request; a waiter that fetched it sees active=False and retries.
        with stale[1]:
            _kill(stale[0])
            stale[0] = None
    return ent


def _registry_key(path) -> str:
    """The registry's key for ``path``: the name itself when a server or its sticky sessions are registered
    under it (a key from server_paths, or a parked server's, which re-resolving would move to another server
    once its file became a symlink), else its real path, as request keys a new server."""
    path = os.fspath(path)
    return path if path in _servers or path in _sessions else os.path.realpath(path)


def drop_server(path):
    path = _registry_key(path)
    with _servers_lock:
        ent = _servers.pop(path, None)
        _sessions.pop(path, None)
        _session_owners.pop(path, None)
        _pinned_sessions.discard(path)
        _last_used.pop(path, None)
        if ent is not None:
            ent[3] = False
    if ent is not None:
        with ent[1]:
            _kill(ent[0])
            ent[0] = None


def park_server(path):
    """Stop ``path``'s live server as :func:`park_idle` stops one, and return whether it did. Unlike
    :func:`drop_server`, which forgets the path's sticky sessions with it for a caller that drops the
    client too (schema_decode.invalidate_schema), the sessions stay while a client that set them is
    alive, so the next request respawns the server with them. A client that has sent its modifier
    order never sends it again (schema_decode._sync_modorder), so a respawn without it decodes under
    the default order, a silent wrong answer. A server mid-request is left alone."""
    path = _registry_key(path)
    with _servers_lock:
        ent = _servers.get(path)
    if ent is None or not ent[1].acquire(blocking=False):
        return False
    try:
        if ent[0] is None or not ent[3] or ent[0].poll() is not None:
            return False
        _kill(ent[0])
        ent[0] = None
        with _servers_lock:     # entry lock, then the registry's: set_session's order
            if _servers.get(path) is ent:
                ent[3] = False  # a caller holding it retries on a fresh entry
                del _servers[path]
                _last_used.pop(path, None)
            _forget_sessions_locked(path)
    finally:
        ent[1].release()
    return True


#: how much of a schema file :func:`server_arch` reads: an augmented schema's ``_meta`` comes first
#: and names its arch within its first few hundred bytes
_SCHEMA_HEAD_BYTES = 4096


def server_arch(path):
    """The fleet arch (rsi_core.arches) of the server on schema ``path``, or None when it names none.
    A schema of record sits in its arch's directory (``.../sm_120a/schema.json``). An augmented copy
    (sass_assemble's ``augmented/aug_<sha>.json`` cache entry or spill) sits in no arch's directory,
    so its arch is the first ``"arch"`` of its head, which is its ``_meta``'s (``SM120a``)."""
    import re
    from rsi_core.arches import ALL_ARCHS, canonical_arch
    arch = os.path.basename(os.path.dirname(os.fspath(path)))
    if arch in ALL_ARCHS:
        return arch
    try:
        with open(path, "rb") as f:
            head = f.read(_SCHEMA_HEAD_BYTES)
    except OSError:
        return None
    m = re.search(rb'"arch"\s*:\s*"([^"]{1,32})"', head)
    if m is None:
        return None
    arch = canonical_arch(m.group(1).decode("ascii", "replace"), alias=True)
    return arch if arch in ALL_ARCHS else None


def park_other_arches(keep):
    """Park (:func:`park_server`) every server whose :func:`server_arch` is a fleet arch not in
    ``keep`` (canonical arch names), keeping one that names no fleet arch; return how many stopped.
    A process that serves one arch calls it after a warm-up that also started another's server."""
    stopped = 0
    for path in server_paths():
        arch = server_arch(path)
        if arch is not None and arch not in keep and park_server(path):
            stopped += 1
    return stopped


_RETIRED = object()


def _install_session(path, ent, key, req, owner):
    """Snapshot the caller's request before sending and retaining the acknowledged state."""
    from copy import deepcopy
    req = deepcopy(req)
    response = _request_locked(path, ent, req)
    if not isinstance(response, dict) or not response.get("ok"):
        return response
    with _servers_lock:
        if not ent[3] or _servers.get(path) is not ent:
            return _RETIRED
        _sessions.setdefault(path, {})[key] = req
        if owner is None:
            _pinned_sessions.add(path)
        else:
            _session_owners.setdefault(path, weakref.WeakSet()).add(owner)
        if req.get("op") == "modorder" and "table" in req:
            ent[0]._sass_decode_order = req["table"]
    return response


def set_session(path, key, req, *, owner=None):
    """Apply and register a sticky request replayed on every respawn."""
    path = os.path.realpath(os.fspath(path))
    try:
        while True:
            ent = _entry(path)
            with ent[1]:
                if ent[3]:
                    response = _install_session(path, ent, key, req, owner)
                    if response is not _RETIRED:
                        return response
    finally:
        _hold_cap()


def _prepare_decode_order(path, ent, desired):
    """Hold the requested order for this decode and for a respawn during its batch."""
    if desired is None:
        return
    owner, table = desired
    proc = _ensure_proc(path, ent)
    if getattr(proc, "_sass_decode_order", _RETIRED) == table:
        return
    response = _install_session(path, ent, "modorder", {"op": "modorder", "table": table}, owner)
    if not isinstance(response, dict) or not response.get("ok"):
        raise RuntimeError("sass serve refused the decode modifier order")


def _ensure_proc(path, ent):
    """Live process for `ent`, spawning it and replaying sessions; caller holds ent's lock."""
    if not ent[3]:
        raise RuntimeError(f"retired sass serve entry for {path}")
    _last_used[path] = time.monotonic()
    proc = ent[0]
    if proc is None or proc.poll() is not None:
        if not os.path.exists(path):
            # A server parked or dead since _entry saw it fails as a missing file.
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        if _live_cap > 0:
            # Make room first: the new server's schema load is the peak.
            park_idle(_live_cap - 1, _busy=path)
        settle = _spawn_check(path) if _spawn_check is not None else None
        started = None
        try:
            if _is_engine(proc):
                _kill(proc)                     # the library's engine, and what is left of its shadow
            elif proc is not None:
                _close_errfd(proc)              # it died on its own: nothing else closes it
            ent[0] = proc = started = _spawn(path)
            ent[2] = proc._sass_schema_key      # the file it loads, which a stat before it may not name
        finally:
            if callable(settle):
                try:
                    settle(started)
                except Exception:       # the caller's bookkeeping: the start, and its replay, go on
                    pass
        _replay_sessions(path, ent, proc)
    return proc


def _replay_sessions(path, ent, proc):
    """Install `path`'s sticky sessions on a server that has none yet; caller holds ent's lock."""
    with _servers_lock:
        sessions = list(_sessions.get(path, {}).values())
    for req in sessions:
        try:
            line, _ = _ask_one(proc, json.dumps(req) + "\n")
            ack = json.loads(line) if line else None
            if not isinstance(ack, dict) or not ack.get("ok"):
                raise RuntimeError(f"sticky session replay failed: {ack!r}")
        except (BrokenPipeError, OSError, ValueError, RuntimeError) as e:
            _kill(proc)
            ent[0] = None
            if _native is not None and isinstance(e, _native.NativeRefusal):
                raise                           # the library and its shadow differed: not a replay fault
            raise RuntimeError(f"sticky session replay failed for {path}: {e}")
        except BaseException:
            # interrupted midway (MemoryError, a signal): a server with some of its sessions would
            # answer as if it had all of them, so it goes
            _kill(proc)
            ent[0] = None
            raise


# Opt-in; 0 blocks forever. A silent live server otherwise starves every thread on that schema.
_READ_TIMEOUT_S = float(os.environ.get("SASS_CLIENT_READ_TIMEOUT_S", "0") or 0)
if not math.isfinite(_READ_TIMEOUT_S):
    raise ValueError("SASS_CLIENT_READ_TIMEOUT_S must be finite")


def _read_reply_line(proc):
    """One complete reply. A worker can also stop partway through its JSON line."""
    try:
        return next(_batch_reply_lines(proc, 1), ""), False
    except TimeoutError:
        return "", True


def _batch_reply_lines(proc, count):
    """Read exactly one reply per request, including replies already together in the pipe."""
    if _READ_TIMEOUT_S <= 0:
        for _ in range(count):
            yield proc.stdout.readline()
        return

    import select
    # A TextIOWrapper can read several lines ahead. Poll the underlying pipe only when
    # this buffer holds no complete reply. At a batch boundary the preceding request
    # consumed its last reply, and a later request cannot be sent until the lock is released.
    fd = proc.stdout.fileno()
    reader = select.poll()
    reader.register(fd, select.POLLIN)
    pending = bytearray()
    start = 0
    for _ in range(count):
        deadline = time.monotonic() + _READ_TIMEOUT_S
        end = pending.find(b"\n", start)
        if end < 0:
            del pending[:start]
            start = 0
        while end < 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for the next batch reply")
            # poll takes signed 32-bit milliseconds. A longer deadline spans several waits.
            if not reader.poll(min(remaining * 1000, 2_147_483_647)):
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                return
            offset = len(pending)
            pending.extend(chunk)
            end = pending.find(b"\n", offset)
        yield pending[start:end + 1]
        start = end + 1


def _start_writer(proc, lines):
    """A daemon thread that writes the request `lines` to `proc`'s stdin, one write each, so that reading
    the replies never waits on a full pipe. Killing a server that stopped reading wakes it with EPIPE
    (`_force_stop`)."""
    def write():
        try:
            for line in lines:
                proc.stdin.write(line + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    return writer


def _native_replies(engine, text):
    """The library engine's reply lines to the request lines in `text`, as `_batch_reply_lines` gives a
    server's, fewer when it died. In shadow-strict mode the `sass serve` beside it must give the same
    lines, or NativeRefusal. A generator, so that what the call raises reaches the caller's handlers."""
    replies = engine.call(text)
    if engine.shadow is not None and replies:
        theirs = _shadow_replies(engine.shadow, text.split("\n")[:len(replies)])
        for i, (ours, its) in enumerate(zip(replies, theirs)):
            if ours != its:
                raise _native.NativeRefusal(
                    f"shadow-strict: reply {i + 1} of {len(replies)} differs: the library gave "
                    f"{ours.rstrip()!r}, sass serve {its.rstrip()!r}")
        if len(theirs) < len(replies):
            # the shadow died: so does the pair, and the caller's retry starts both again
            engine.death = engine.death or f"its shadow sass serve died: {_stderr_tail(engine.shadow)}"
            engine.close()
            replies = theirs
    yield from replies


def _shadow_replies(sub, lines):
    """The reply lines of the `sass serve` `sub` to the request `lines`, fewer when it dies: a line it
    did not end counts as none. When replies are missing it is killed before its writer is joined, which
    wakes that writer."""
    writer = _start_writer(sub, lines)
    got = []
    try:
        for line in _batch_reply_lines(sub, len(lines)):
            if not line.endswith("\n"):
                break
            got.append(line)
    finally:
        if len(got) < len(lines):
            _force_stop(sub)
        writer.join()
    return got


def _ask_one(proc, payload):
    """Send one request line to `proc` -> (its reply line, "" when it died; whether it went silent)."""
    if _is_engine(proc):
        return next(_native_replies(proc, payload), ""), False
    proc.stdin.write(payload)
    proc.stdin.flush()
    return _read_reply_line(proc)


def _request_locked(path, ent, req):
    line = ""
    timed_out = False
    payload = json.dumps(req) + "\n"
    for _attempt in (0, 1):
        proc = _ensure_proc(path, ent)
        if req.get("op") == "modorder" and "table" in req:
            proc.__dict__.pop("_sass_decode_order", None)
        # Single requests may mutate the session; retire the generation memo first.
        if hasattr(proc, "_sass_asm_cache"):
            proc._sass_asm_cache.clear()
        try:
            line, timed_out = _ask_one(proc, payload)
        except (BrokenPipeError, OSError):
            line = ""
        except BaseException:
            # Interrupted between the request and its reply (MemoryError, KeyboardInterrupt): the
            # unread reply would answer the next request, so this server is done.
            _kill(proc)
            ent[0] = None
            raise
        if line:
            try:
                return json.loads(line)
            except ValueError:
                pass
        # Died or went silent mid-request: reap it and retry once.
        tail = _stderr_tail(proc)
        _kill(proc)
        ent[0] = None
    if timed_out:
        raise RuntimeError(
            f"sass serve went silent for {_READ_TIMEOUT_S:.0f}s (twice) on "
            f"{path}; request op={req.get('op')!r}"
            + (f": {tail}" if tail else ""))
    raise RuntimeError(
        f"sass serve died for {path}" + (f": {tail}" if tail else ""))


# The stat key each live server was spawned at, of every server that answered a request on this
# thread, by path as asked: sass_assemble judges a reply by the server that gave it, not by the one
# the registry holds when it judges. Noted on a reply only, so a request that failed (a
# server that died, an evicted file) names no server. `seq` counts the replies, so a judgement
# weighs those after its own mark and a nested one cannot hide them.
_answered = threading.local()


def _note_answered(path, ent):
    _answered.seq = seq = getattr(_answered, "seq", 0) + 1
    if getattr(_answered, "keys", None) is None:
        _answered.keys = {}
    _answered.keys.setdefault(path, {})[ent[2]] = seq


def spawn_key(path):
    """The stat key the live server the registry holds under `path` was spawned at, or None. The
    registry spells a path as the realpath it had when asked, so a caller passes the realpath it
    bound, never one resolved now: a path that became a symlink since names another file."""
    ent = _servers.get(os.fspath(path))
    return ent[2] if ent is not None else None


def answered_mark():
    """A mark of the replies this thread has had, for `answered_since`."""
    return getattr(_answered, "seq", 0)


def answered_since(path, mark):
    """The spawn stat keys of the servers that answered this thread's requests for `path`, spelled as
    asked (a symlink there may have named another file), after `mark`."""
    keys = (getattr(_answered, "keys", None) or {}).get(os.fspath(path), {})
    return {key for key, seq in keys.items() if seq > mark}


def forget_answered():
    """Forget every server that answered this thread, once no judgement is open on it."""
    _answered.keys = {}


def request(path, req, *, _decode_order=None):
    asked = os.fspath(path)
    path = os.path.realpath(asked)
    try:
        while True:
            ent = _entry(path)
            with ent[1]:
                if ent[3]:
                    _prepare_decode_order(path, ent, _decode_order)
                    reply = _request_locked(path, ent, req)
                    _note_answered(asked, ent)
                    return reply
    finally:
        _hold_cap()


_ASM_CACHE_MAX = 16384


def assembly_batch(path, reqs):
    """Memo native assembly responses within one live server session (generation results, not
    verdicts). Failures are never cached; single requests and non-assembly batches invalidate it."""
    return request_batch(path, reqs, _memo_asm=True)


def request_batch(path, reqs, *, _memo_asm=False, _decode_order=None):
    """Pipelined requests -> responses aligned with `reqs`. A server dying mid-batch is respawned
    once and the unanswered tail re-sent (every op is pure)."""
    reqs = list(reqs)
    lines = [json.dumps(r) for r in reqs]
    if not lines:
        return []
    asked = os.fspath(path)
    path = os.path.realpath(asked)
    raw = [None] * len(lines)
    while True:
        ent = _entry(path)
        ent[1].acquire()
        if ent[3]:
            break
        ent[1].release()
    try:
        _prepare_decode_order(path, ent, _decode_order)
        initial_proc = _ensure_proc(path, ent)
        if any(req.get("op") == "modorder" and "table" in req for req in reqs):
            initial_proc.__dict__.pop("_sass_decode_order", None)
        memo = None
        if _memo_asm and _ASM_CACHE_MAX > 0 and all(r.get("op") == "asm" for r in reqs):
            memo = getattr(initial_proc, "_sass_asm_cache", None)
            if memo is None:
                # in a guest build's worker (KernelScope's serve/guest_build.py) a line no request has used for
                # serve_mode.LAST_USE_S goes at its next sweep, since a line holds a visitor's instruction text
                initial_proc._sass_asm_cache = memo = _serve_mode.LastUse(lock=ent[1])
        elif hasattr(initial_proc, "_sass_asm_cache"):
            initial_proc._sass_asm_cache.clear()
        indices = []
        for i, line in enumerate(lines):
            hit = None if memo is None else memo.get(line)
            if hit is None:
                indices.append(i)
            else:
                memo.move_to_end(line)          # its last use
                raw[i] = json.loads(hit)
        if len(indices) < len(lines):
            _note_answered(asked, ent)          # the memo's words: this server answered them
        if not indices:
            return raw
        done = 0
        for _attempt in (0, 1):
            proc = _ensure_proc(path, ent)
            failure, start = None, done
            todo = [lines[i] for i in indices[start:]]
            wt = None if _is_engine(proc) else _start_writer(proc, todo)
            try:
                if wt is None:
                    replies = _native_replies(proc, "".join(line + "\n" for line in todo))
                else:
                    replies = _batch_reply_lines(proc, len(todo))
                for line in replies:
                    if not line:
                        break
                    try:
                        raw[indices[done]] = json.loads(line)
                    except ValueError:
                        # A partial JSON line at EOF is a death, not a result.
                        failure = "malformed JSON response"
                        break
                    done += 1
            except TimeoutError:
                failure = f"went silent for {_READ_TIMEOUT_S:g}s during a batch"
            except (BrokenPipeError, OSError):
                failure = "response pipe failed"
            except BaseException:
                # interrupted mid-batch: its unread replies would answer the next request
                _force_stop(proc)
                _kill(proc)
                ent[0] = None
                raise
            if done < len(indices):
                tail = _stderr_tail(proc)
                # A protocol-broken server may stop reading stdin; kill before join to wake a
                # blocked writer.
                _force_stop(proc)
            if wt is not None:
                wt.join()
            if done > start:
                # the words this server gave, under its key, before a respawn re-keys the entry
                _note_answered(asked, ent)
            if done == len(indices):
                break
            _kill(proc)
            ent[0] = None
            if _attempt == 1:
                raise RuntimeError(
                    f"sass serve {failure or 'died'} for {path}"
                    + (f": {tail}" if tail else ""))
        if memo is not None and proc is initial_proc:
            for i in indices[-_ASM_CACHE_MAX:]:
                if isinstance(raw[i], dict) and raw[i].get("ok"):
                    memo.put(lines[i], json.dumps(raw[i]), max_items=_ASM_CACHE_MAX)
        return raw
    finally:
        ent[1].release()
        _hold_cap()


def _hex_ic(ic):
    if isinstance(ic, int):
        return f"{ic:032x}"
    return str(ic)


class SassServeClient:
    """Typed proto-2 client for one schema's resident server; `caps` in the constructor fails an old
    binary early."""

    def __init__(self, schema_path):
        self._path = os.path.realpath(os.fspath(schema_path))
        r = request(self._path, {"op": "caps"})
        ops = tuple(r.get("ops") or ()) if isinstance(r, dict) else ()
        missing = sorted(set(DECODE_OPS) - set(ops))
        if (not isinstance(r, dict) or not r.get("ok")
                or r.get("proto", 0) < SERVE_PROTO or missing):
            raise RuntimeError(
                f"sass serve at {_engine()} does not speak proto-{SERVE_PROTO} "
                f"decode ops (caps -> {r}; missing={missing}) — rebuild it with "
                f"`make sass-native` at the repo root")
        self.proto = r["proto"]
        self.ops = ops

    @property
    def schema_path(self):
        return self._path

    def _op(self, req, *, order=None):
        r = request(self._path, req, _decode_order=(self, order) if order is not None else None)
        if not isinstance(r, dict) or not r.get("ok"):
            raise RuntimeError(f"sass serve {req.get('op')}: "
                               f"{r.get('error', 'unknown error') if isinstance(r, dict) else r!r}")
        return r

    def caps(self):
        r = self._op({"op": "caps"})
        return {"proto": r["proto"], "ops": list(r["ops"])}

    @staticmethod
    def _decv_request(ics, variant, lossless_fi, anchor):
        req = {"op": "decv", "ics": [_hex_ic(i) for i in ics], "lossless": bool(lossless_fi)}
        if anchor is not None:
            req["anchor"] = bool(anchor)
        if variant is not None:
            req["variant"] = variant
        return req

    def decv(self, ics, variant=None, lossless_fi=False, anchor=None, *, order=None):
        """Batched decode with an inline variant, or route each word on the server."""
        req = self._decv_request(ics, variant, lossless_fi, anchor)
        r = self._op(req, order=order)
        if variant is not None:
            return list(r["sass"])
        return list(zip(r["vks"], r["sass"]))

    def decv_groups(self, groups, lossless_fi=False, anchor=None, *, order=None):
        """Decode inline variants in one pipeline. A refused group has no texts."""
        requests = [self._decv_request(ics, variant, lossless_fi, anchor)
                    for variant, ics in groups]
        replies = request_batch(self._path, requests,
                                _decode_order=(self, order) if order is not None else None)
        if len(replies) != len(requests):
            raise RuntimeError("incomplete batched decode")
        out = []
        for req, reply in zip(requests, replies):
            texts = reply.get("sass") if isinstance(reply, dict) and reply.get("ok") else None
            valid = (isinstance(texts, list) and len(texts) == len(req["ics"])
                     and all(isinstance(text, str) for text in texts))
            out.append(texts if valid else None)
        return out

    def routen(self, ics):
        """[vk|None, ...]: the audit's Resolver, served."""
        r = self._op({"op": "routen", "ics": [_hex_ic(i) for i in ics]})
        return list(r["vks"])

    def decparts(self, ics, variant=None, lossless_fi=False, anchor=None):
        """Per IC {vk, pred, base_name, mods, operands:[{text,sep}], sass}; None if unroutable
        without `variant`."""
        req = {"op": "decparts", "ics": [_hex_ic(i) for i in ics],
               "lossless": bool(lossless_fi)}
        if anchor is not None:
            req["anchor"] = bool(anchor)
        if variant is not None:
            req["variant"] = variant
        return list(self._op(req)["parts"])

    def condholds(self, variant, ics, when):
        """conditional_modifiers `when` evaluation on `variant` per IC."""
        r = self._op({"op": "condholds", "variant": variant, "when": when,
                      "ics": [_hex_ic(i) for i in ics]})
        return list(r["holds"])

    def routedisq(self, variant, ics):
        """routing_disqualified on `variant` per IC, shared with the Resolver."""
        r = self._op({"op": "routedisq", "variant": variant,
                      "ics": [_hex_ic(i) for i in ics]})
        return list(r["disq"])

    def opstr(self, ics, operand=None, sub=None, base=None, base_name="",
              variant=None, lossless_fi=False):
        """Operand rendering: give exactly one of `operand`, `sub` or `base` (where `ics` carry raw
        field values)."""
        req = {"op": "opstr", "ics": [_hex_ic(i) for i in ics],
               "base_name": base_name, "lossless": bool(lossless_fi)}
        if operand is not None:
            req["operand"] = operand
            if variant is not None:
                req["variant"] = variant
        elif sub is not None:
            req["sub"] = sub
        elif base is not None:
            req["base"] = base
        else:
            raise ValueError("opstr needs an operand, sub, or base object")
        return list(self._op(req)["texts"])

    def opdec(self, variant, operand, ics):
        r = self._op({"op": "opdec", "variant": variant, "operand": operand,
                      "ics": [_hex_ic(i) for i in ics]})
        return list(r["dec"])

    def modorder(self, variant=None, mnemonic=None):
        """(order_list|None, source in 'variant', 'table', 'none')."""
        req = {"op": "modorder"}
        if variant is not None:
            req["variant"] = variant
        elif mnemonic is not None:
            req["mnemonic"] = mnemonic
        else:
            raise ValueError("modorder needs a variant or a mnemonic")
        r = self._op(req)
        return r["order"], r["source"]

    def set_modifier_order(self, table):
        """Replace the server-side modifier-order table (None clears)."""
        if table is not None and not isinstance(table, dict):
            raise TypeError("table must be a dict or None")
        req = {"op": "modorder", "table": table}
        # Apply and register under one lock so no request sees a half-installed session.
        r = set_session(self._path, "modorder", req, owner=self)
        if not isinstance(r, dict) or not r.get("ok"):
            raise RuntimeError(f"sass serve modorder: {r!r}")


def _smoke(schema_path, n):
    """Round-trip the proto-2 ops on `n` sample words of the schema (samples.json beside it) and
    cross-check them against the `sass decode` CLI."""
    with open(os.path.join(os.path.dirname(schema_path), "samples.json")) as f:
        samples = json.load(f)
    ics = [v["sample_ic"][2:] for k, v in sorted(samples.items()) if k != "_meta" and v.get("sample_ic")][:n]
    assert len(ics) == n, f"samples.json has only {len(ics)} sample words"
    cli = SassServeClient(schema_path)
    print(f"caps: proto={cli.proto} ops={','.join(cli.ops)}")

    vks = cli.routen(ics)
    out = subprocess.run([_engine(), "decode", schema_path] + ics,
                         capture_output=True, text=True, check=True).stdout
    cli_rows = [l.split("\t") for l in out.splitlines() if l]
    assert len(cli_rows) == n
    for i, (hexic, row) in enumerate(zip(ics, cli_rows)):
        assert int(row[0], 16) == int(hexic, 16), (i, row[0], hexic)
        cli_vk = row[1] or None
        assert vks[i] == cli_vk, f"routen mismatch at {hexic}: {vks[i]} != {cli_vk}"
    routed = sum(1 for v in vks if v)
    print(f"routen: {routed}/{n} routed, all == `sass decode` CLI routing")

    dec = cli.decv(ics)
    parts = cli.decparts(ics)
    with open(schema_path) as f:
        variants = json.load(f)["variants"]
    inline_checked = 0
    for i, (hexic, (vk, sass), p) in enumerate(zip(ics, dec, parts)):
        cli_sass = cli_rows[i][2] if len(cli_rows[i]) > 2 else ""
        assert (sass or "") == cli_sass, f"decv mismatch at {hexic}"
        if vk is None:
            assert p is None
            continue
        joined = (f"{p['pred']} " if p["pred"] else "") + p["base_name"]
        joined += "".join("." + m for m in p["mods"])
        if p["operands"]:
            joined += " " + p["operands"][0]["text"] + "".join(
                o["sep"] + o["text"] for o in p["operands"][1:])
        joined += ";"
        assert joined == p["sass"] == sass, f"decparts mismatch at {hexic}"
        # The variant JSON shipped inline must decode like the routed path.
        if inline_checked < 25:
            got = cli.decv([hexic], variant=variants[vk])
            assert got == [sass], f"inline decv mismatch at {hexic} ({vk})"
            inline_checked += 1
    print(f"decv: {n}/{n} == CLI; decparts reassembly {routed}/{routed}; "
          f"inline-variant round-trip {inline_checked}/{inline_checked}")

    vk0 = next(v for v in vks if v)
    var0 = variants[vk0]
    ic0 = next(h for h, v in zip(ics, vks) if v)
    assert cli.condholds(var0, [ic0], []) == [True]         # empty when = true
    assert cli.routedisq(var0, [ic0]) == [False]            # it routed there
    order, source = cli.modorder(variant=var0)
    assert source in ("variant", "table", "none")
    print(f"condholds/routedisq ok; modorder({var0.get('base_name')}) "
          f"source={source} order={'-' if order is None else len(order)} tokens")
    print("OK")


if __name__ == "__main__":
    args = sys.argv[1:]
    schema = args[0] if args else os.path.join(_ROOT, "schema.json")
    n = int(args[1]) if len(args) > 1 else 100
    _smoke(os.path.realpath(schema), n)
