"""The warm paths: the nvfs fork server and its two-pipe mode (NVDISASM_WARM).

Only raw instruction words (--binary) run warm. A whole listing of an ELF cubin always runs cold,
because nvdisasm's ELF mode leaves no point at which a warm process could be handed another input.
It reads the whole input twice (fopen, fseek, ftell, fread, fclose) in its first millisecond, then
builds the tables for the architecture that the ELF names, and makes no further file call until it
writes the listing. A second call of its main() in the same process builds the tables again. That
start-up is nvdisasm's own CPU work, 250 to 300 ms for sm_100a and 360 to 450 ms for sm_120a
depending on the host, and neither page faults (64 MiB in 5 to 7 ms), the allocator (1.6% of the
cycles) nor glibc's huge-page and malloc tunables shorten it. All of this was measured with LD_PRELOAD probes in
the Modal studio container (gVisor, CUDA 13.5) on 2026-12-17."""
from __future__ import annotations

import atexit
import contextlib
import itertools
import os
import subprocess
import threading
import time

from rsi_core import proc as _proc

from . import admission, nvbinary, process, worddecode


_warm_memo: dict = {}           # (setting, real path) -> (drop-in, env) | None


def _run_bytes(binp, flags, data, warm, run, ready_only=False) -> tuple:
    """(stdout, whether a fork server gave it rather than nvdisasm itself) of one run over
    in-memory bytes: a memfd (cold) or a private temp file (warm: the daemon opens by path). A
    call no pipe daemon could answer runs cold, in what is left of its budget. ``ready_only``:
    only a fork-server decoder already running answers, on an nvdisasm slot free now, so no daemon
    starts, nothing runs cold in its place and nothing waits (the socket wrapper under
    NVFS_NO_SPAWN and NVFS_REQUIRE_WARM, a pipe daemon already started); _NotReady when there is
    none."""
    if ready_only and warm is None:
        raise admission._NotReady
    if warm == _PIPE:
        budget = _proc.Deadline(run.get("timeout"))   # in unfrozen time, as every wait here
        got = _pipe_run(binp, flags, data, run, start=not ready_only)
        if got is not None:
            return got, True
        if ready_only:
            raise admission._NotReady
        warm = None                             # the pipe daemon could not answer: run it cold,
        if run.get("timeout") is not None:      # so the call still ends within its timeout
            left = budget.left()
            if left <= 0:
                raise nvbinary.Timeout(f"nvdisasm {' '.join(flags)} ran past its {run['timeout']} s budget "
                              "on a pipe daemon that could not answer", cmd=[binp, *flags],
                              timeout=run["timeout"])
            run = dict(run, timeout=left)
    fd = -1
    if process._PROC_FD and warm is None and hasattr(os, "memfd_create"):
        try:
            fd = os.memfd_create("nvdisasm-input")
        except OSError:                         # refused, as in the no-retention jail: use a file
            fd = -1
    if fd >= 0:
        try:
            process._write_all(fd, data)
            return process.spawn([binp, *flags, f"/proc/self/fd/{fd}"], pass_fds=(fd,), **run), False
        finally:
            os.close(fd)
    if ready_only:
        warm = (warm[0], dict(warm[1], NVFS_NO_SPAWN="1", NVFS_REQUIRE_WARM="1"))
    import tempfile
    with tempfile.NamedTemporaryFile(prefix="nvdisasm-", suffix=".bin") as tf:
        tf.write(data)
        tf.flush()
        try:
            return (process.spawn([warm[0] if warm else binp, *flags, tf.name], env=warm[1] if warm else None,
                          wait=not ready_only, **run), warm is not None)
        except nvbinary.Error as e:
            # nvdisasm_warm's exit when no daemon was up for it (NVFS_REQUIRE_WARM): nothing ran
            if ready_only and e.returncode == _WARM_REQUIRED_RC and "nvdisasm_warm:" in (e.stderr or ""):
                raise admission._NotReady from e
            raise


#: core/native/nvdisasm_forkserver, beside the rsi_core package. Its build.sh makes the binaries. The path
#: is the package's real one: a serve's worker imports rsi_core through sass-isa/tools/rsi_core, a symlink,
#: and the folder beside that link holds no fork server, so its word calls all ran cold.
FORKSERVER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))),
                          "native", "nvdisasm_forkserver")


def forkserver_dir() -> str | None:
    """The nvfs fork server's directory word calls use: $NVDISASM_WARM when it names one, else this
    checkout's core/native/nvdisasm_forkserver, built or not. None when it is turned off. A process
    that set_pipe_scope gave a scope uses the checkout's whatever its setting."""
    setting = "" if _scope_of is not None else os.environ.get("NVDISASM_WARM", "").strip()
    if setting.lower() in nvbinary._OFF:
        return None
    if setting and setting.lower() != _PIPE:
        return setting
    return FORKSERVER


def _warm_base(flags) -> bool:
    """True when the flags name no --base-address, or 0 or FAR_BASE. nvdisasm_warm keys a daemon
    and its worker reserve on the full flag set, so a word decoded at its own pc would start one
    daemon per pc and keep each for NVFS_IDLE_EXIT_S (936 workers, 47 GB in one corpus leg). A
    one-off base gains nothing from a daemon: those calls run cold."""
    flags = list(flags)
    for i, f in enumerate(flags):
        val = (flags[i + 1] if i + 1 < len(flags) else "") if f in ("--base-address", "-base") else (
            f.split("=", 1)[1] if f.startswith(("--base-address=", "-base=")) else None)
        if val is not None:
            try:
                if int(val, 0) not in (0, worddecode.FAR_BASE):
                    return False
            except ValueError:
                return False
    return True


# What build.sh makes each fork-server binary from.
_NVFS_SOURCES = {"nvdisasm_warm": ("nvdisasm_warm.c", "nvfs_proto.h"),
                 "nvfs.so": ("nvfs.c", "nvfs_proto.h")}


def _stale_build(d, binaries=tuple(_NVFS_SOURCES)) -> bool:
    """True when a fork-server binary in d is older than a source beside it: a build of other code,
    which its build script remakes. Builds made before the idle exit started daemons that
    never left, each holding its starter's systemd scope open (2026-10-15: some 41 h old). An
    absent source is not checked. The pipe mode names only nvfs.so, since it runs no client."""
    for binary in binaries:
        sources = _NVFS_SOURCES[binary]
        try:
            built = os.stat(os.path.join(d, binary)).st_mtime_ns
        except OSError:
            return True
        for src in sources:
            try:
                if os.stat(os.path.join(d, src)).st_mtime_ns > built:
                    return True
            except FileNotFoundError:
                pass
    return False


def forkserver_wrapper_and_env(binp):
    """The fork server's drop-in wrapper and the environment to run it with, as (path, env), when
    the nvfs fork server is built from its current sources and not turned off, else None. It
    launches nothing itself. It is None under NVDISASM_WARM=pipe, which runs no wrapper."""
    key = (os.environ.get("NVDISASM_WARM", "").strip(), binp)
    if key in _warm_memo:
        return _warm_memo[key]
    found, d = None, forkserver_dir()
    if d and key[0].lower() != _PIPE:
        drop, so = os.path.join(d, "nvdisasm_warm"), os.path.join(d, "nvfs.so")
        if os.access(drop, os.X_OK) and os.path.isfile(so) and not _stale_build(d):
            # the resolved binary, never an inherited one: the wrapper and the identity agree.
            # No pretouched heap: it was 16 MiB per worker, 161 against 32 MiB of PSS for each
            # daemon shape (a serve keeps about six), and word calls are no slower without it
            # (33 words 3.6 / 3.7 ms, 2046 words 31.6 / 27.3 ms p50, on the build box).
            found = (os.path.abspath(drop),
                     dict(os.environ, NVFS_REAL_NVDISASM=binp, NVFS_SO=os.path.abspath(so),
                          NVFS_PREFORK="8", NVFS_PRETOUCH_MB="0", NVFS_IDLE_EXIT_S="600",
                          **{_proc.RESIDENT_HELPER_ENV: "1"}))
    _warm_memo[key] = found
    return found


def _warm_mode(binp):
    """How a warm-shaped call runs: forkserver_wrapper_and_env's (path, env), or _PIPE when the
    fork server runs on pipes and nvfs.so is built from its current source and holds
    _PIPE_IDLE_MARK (the pipe mode runs no client, so nvdisasm_warm is not needed), else None.
    A shim that cannot be read is used, unremembered. NVDISASM_WARM=pipe asks for the pipes. A
    process that set_pipe_scope gave a scope runs on pipes whatever its setting, which then speaks
    for its children alone."""
    setting = (_PIPE if _scope_of is not None
               else os.environ.get("NVDISASM_WARM", "").strip().lower())
    if setting != _PIPE:
        return forkserver_wrapper_and_env(binp)
    key = (_PIPE, setting, binp)                # never a (setting, binp) key of the wrapper's
    if key not in _warm_memo:
        d = forkserver_dir()
        so = os.path.join(d, "nvfs.so") if d else None
        if not so or not os.path.isfile(so) or _stale_build(d, ("nvfs.so",)):
            _warm_memo[key] = None
        else:
            try:
                with open(so, "rb") as f:
                    _warm_memo[key] = _PIPE if _PIPE_IDLE_MARK in f.read() else None
            except OSError:                     # one EMFILE must not keep this process cold
                return _PIPE
    return _warm_memo[key]


# ---- the fork server on two pipes (NVDISASM_WARM=pipe) ------------------------------------------
# A sandbox that refuses bind and connect (KernelScope's per-op tool sandbox) cannot reach the
# socket daemon, and nvdisasm_warm then waits for a daemon that never binds. nvfs.c's pipe mode
# needs neither: the warm nvdisasm builds its decode tables once, then reads one request per line
# ("in\tout\terr", absolute paths) from NVFS_REQ_FD, forks a worker that decodes it into out and
# err, and writes its exit code ("rc", or "ERR what") to NVFS_RSP_FD. A daemon answers one call at a
# time, so this process keeps up to min(slots(), _PIPE_PER_SHAPE) of them per flag shape and runs a
# call cold when all are busy, never waiting past its budget. A fork starts its own, since two
# processes on one pair of pipes would read each other's replies. It writes no store: each call's
# files are private temp files, removed when it is answered, the sentinel goes at the first reply,
# and a daemon leaves at EOF, when this process exits, or by itself after _PIPE_IDLE_S with no
# request (nvfs.c's NVFS_IDLE_EXIT_S). That is the only idle timeout, so a quiet process keeps
# none, and a shim built before it (without _PIPE_IDLE_MARK) is not used. This process stops an
# idle daemon only to make room for another (_pipe_room) and when its work at an arch ends
# (pipe_stop_other_arches). A call that finds its daemon gone, or meets EOF as it asks, runs cold,
# and the next call starts another.
# In a jail it runs 20 decodes at 11-14 ms each against 197-312 ms cold (the build box).
# The call that takes a new daemon starts it before it waits for a slot, so the table build
# overlaps the wait. A process whose tools run under rights that change from call to call
# (KernelScope's per-op tool sandbox) keys its daemons on those rights too (set_pipe_scope), since a
# daemon keeps the rights it started with. It keeps them for the small calls a person waits on
# (_pipe_small), at most _PIPE_KEEP in all whatever their rights and flags, and stops the idle one
# used longest ago to start another. Its calls start their daemons within their own slots instead,
# so a start costs what the cold run it replaces would, plus 2.5 ms (the median of 32 paired first
# calls on the build box, 2026-10-30; 7.4 ms with the box at load 117), and never runs past the box's slots.
# A cancelled call (cancelled_by) stops its daemon as spawn kills a cold run, since the daemon's
# worker may still answer. _PIPE_FAILS failed starts in a row of one flag shape stop that shape
# from starting more daemons in this process, whatever their scopes (_pipe_fails), and an answer
# from one of its daemons clears the count. Only a daemon that started and then failed before its
# first answer (its pipe broken as it is asked, EOF, or an ERR or garbled reply) is a failed start.
# A start that made no process (no fork, file or descriptor to be had) counts for nothing, so a
# passing failure costs one cold call. A call whose own files cannot be made or read (EMFILE, a
# full temp dir) runs cold and keeps its daemon, and a daemon that answered before is replaced at
# the next call. Live daemons of a stopped shape still serve.
# A call no daemon answered runs cold in what is left of its budget, so a failed start never takes
# a call past its timeout. On a host where the shim cannot serve (the loader skips it), each of a
# shape's first two calls pays about a cold run before its own, so a call with a budget under two
# cold runs can time out there where a cold run would answer; the budgets the product gives calls
# on words are 20 s and up. A call's words, out and err are named files because a pipe cannot hand
# a running daemon a descriptor, and nvdisasm opens its input by name, twice: a caller killed
# mid-call leaves them in its temp dir (an op's own, in a scoped process) until that dir is swept.

_PIPE = "pipe"


_SENTINEL = bytes.fromhex("2302090a0b0000000000000000000000")   # nvdisasm_warm.c's warm word


_CANCELLED = object()   # _PipeDaemon._line's answer once the caller's cancel event is set


_PIPE_IDLE_S = 600      # seconds a daemon waits for a request before it leaves by itself


_PIPE_IDLE_MARK = b"nvfs-pipe-idle-exit"   # in a shim whose pipe daemons do that (nvfs.c)


_PIPE_FAILS = 2         # a flag shape whose daemons left before their first answer this often in


                        # a row starts no more (_pipe_fails)
_PIPE_PER_SHAPE = 4     # at most this many daemons (and slots()) for one shape, about 45 MB each


_PIPE_SMALL = 256       # the most words a scoped process's call may send a daemon (_pipe_small)


# the daemons a scoped process keeps in all: a kernel's calls take two flag shapes, decode's
# FAR_BASE pass being the second, so two kernels (or one kernel's two arches) used in turn stay
# warm, at 33-47 MiB of PSS each by arch (the build box)
_PIPE_KEEP = 4


_pipes: dict = {}       # (binary, flags, scope) -> [_PipeDaemon]


_pipe_fails: dict = {}  # (binary, flags) -> its daemons in a row that left unanswered (_PIPE_FAILS)


_pipe_reaps: list = []  # the Popens of daemons stopped without a wait, reaped by later calls


_pipe_fds: set = set()      # every pipe end this process holds for its daemons, which a fork closes


# held while an end is made or closed, and across os.fork. Reentrant, because a signal handler that
# forks runs on the thread it interrupts, which may hold it (_pipe_ends)
_pipe_fds_lock = threading.RLock()


_pipes_lock = threading.Lock()


_scope_of = None        # set_pipe_scope's function, or None: the whole process is one scope


def set_pipe_scope(fn) -> None:
    """Run this process's warm-shaped calls on its own pipe daemons, whatever NVDISASM_WARM says,
    keyed by the rights its tools run under, for a process where those change between its calls
    (KernelScope's per-op tool sandbox, lineinfo_split/toolbox.py, which decides from its
    operator's setting and leaves its children's NVDISASM_WARM off). A daemon reads its requests
    and writes its answers with the rights it started with, so it serves only the calls made under
    the same ones. ``fn()`` returns ``(scope, pin)`` from one read of the rights: ``scope`` keys the
    daemons (hashable), and ``pin()`` is a context manager that holds the calling thread to exactly
    those rights while its call starts a daemon and makes its request files. An ``fn`` that raises
    says no daemon could serve the call, which then runs cold. None unsets it."""
    global _scope_of
    _scope_of = fn


def _pipe_small(n) -> bool:
    """Whether a call of n words may run on a daemon: any in a process of one scope; in one that
    keys its daemons by scope, one of at most _PIPE_SMALL words, as the calls a person waits on are.
    decode never splits a batch that small, and it chunks a larger one as with no fork server."""
    return _scope_of is None or n <= _PIPE_SMALL


def _pipe_ends() -> tuple:
    """os.pipe(), both ends in _pipe_fds before any fork can copy them. A fork on another thread
    waits for _pipe_fds_lock in its before-fork hook. A fork in a signal handler on this thread
    does not wait, since the lock is reentrant, and it cannot fall between the pipe and its record
    either, because a Python handler runs only between bytecodes, and the pipe is made and recorded
    inside one C call: filterfalse calls os.pipe, then _pipe_fds.update, which returns None."""
    with _pipe_fds_lock:
        return next(itertools.filterfalse(_pipe_fds.update, itertools.starmap(os.pipe, ((),))))


def _pipe_end_close(fd) -> None:
    """Close one of _pipe_fds and drop it from the set in one C call, for _pipe_ends' reason."""
    with _pipe_fds_lock:
        try:
            _pipe_fds.difference_update(itertools.filterfalse(os.close, (fd,)))
        except OSError:
            _pipe_fds.discard(fd)


class _PipeDaemon:
    """One warm nvdisasm for one flag shape, answering over two pipes, started by the call that
    takes it new (start). A caller holds ``lock`` for its whole call, so a daemon serves one call
    at a time."""

    def __init__(self, binp, flags, ident):
        self.lock = threading.Lock()
        self.binp, self.flags = binp, list(flags)
        self.dead, self.buf, self.used, self.proc = False, b"", time.monotonic(), None
        self.ident = ident                      # the binary's stat key when the daemon was taken
        self.reaped = False                     # someone else waited for it: its pid is not ours
        self.served = False                     # it has answered a call
        self.qw = self.rr = self.sentinel = None

    def start(self) -> bool:
        """Start the nvdisasm unless it started or stopped before -> whether it runs. It builds its
        tables as a cold run does and then serves. It leads a process group of its own in this
        process's session, so close() stops its forked worker with it, and whatever ends this
        session's processes ends it too, from its first instant. One that cannot start is closed,
        with no process (proc None). In a process that refuses runs it raises Unavailable first, so a
        daemon started earlier serves no further call either."""
        nvbinary._refuse_if_off()
        if self.proc is None and not self.dead:
            try:
                self._start()
            except OSError:
                self.close()
        return not self.dead

    def _start(self) -> None:
        import tempfile
        qr = sw = None
        fd, name = tempfile.mkstemp(prefix="nvfs-warm-", suffix=".bin")
        self.sentinel = os.path.realpath(name)
        try:
            try:
                process._write_all(fd, _SENTINEL)
            finally:
                os.close(fd)
            qr, self.qw = _pipe_ends()
            self.rr, sw = _pipe_ends()
            # when capped_argv puts a shell in front, that shell loads nvfs.so too and ignores it,
            # because it never opens the sentinel
            so = os.path.join(forkserver_dir() or "", "nvfs.so")
            env = dict(os.environ, LD_PRELOAD=os.path.abspath(so), NVFS_SENTINEL=self.sentinel,
                       NVFS_REQ_FD=str(qr), NVFS_RSP_FD=str(sw),
                       NVFS_IDLE_EXIT_S=str(int(_PIPE_IDLE_S)))   # nvfs.c reads whole seconds
            env.pop("NVFS_SOCKET", None)
            # the cold runs' address-space cap and OOM score, which each forked worker inherits
            self.proc = subprocess.Popen(_proc.capped_argv([self.binp, *self.flags, self.sentinel]),
                                         env=env, pass_fds=(qr, sw), stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         process_group=0)
        finally:
            for f in (qr, sw):                  # this daemon's own ends are closed by close()
                if f is not None:
                    _pipe_end_close(f)

    def run(self, data, timeout):
        """(rc, stdout, stderr) from the started daemon; ("timeout", stdout, stderr) with what the
        stopped worker had written; ("cancelled",) once the caller's cancel event is set (the
        daemon is then stopped); or None when this call gets no answer from it, and runs cold. The
        daemon is then stopped if the failure was its own, from its request to its answer, and
        kept if the call's own files could not be made or read. The caller holds ``lock`` and a
        slot."""
        import tempfile
        self.used = time.monotonic()
        names, asked = [], False
        try:
            for suffix in (".bin", ".out", ".err"):
                fd, name = tempfile.mkstemp(prefix="nvfs-", suffix=suffix)
                names.append(os.path.realpath(name))
                try:
                    if suffix == ".bin":
                        process._write_all(fd, data)
                finally:
                    os.close(fd)
            asked = True
            process._write_all(self.qw, ("\t".join(names) + "\n").encode())
            reply = self._line(timeout)
            if reply is None or reply is _CANCELLED:
                self.close()                    # its worker may still be decoding: kill the group
                if reply is _CANCELLED:
                    return ("cancelled",)
                return ("timeout", *self._partial(names))
            if not reply or reply.startswith(b"ERR"):
                self.close()
                return None
            rc = int(reply)
            self.served, asked = True, False
            self._drop_sentinel()               # the daemon is serving: it never reads it again
            with open(names[1], encoding="utf-8", errors="replace") as f:
                out = f.read()
            with open(names[2], encoding="utf-8", errors="replace") as f:
                err = f.read()
            return rc, out, err
        except BaseException as e:
            # whatever stopped this call between its request and the answer (an interrupt too),
            # the worker may still be decoding, and a reply left unread would answer the next
            # call: stop the daemon and its worker. Before or after that, the daemon is as it was
            if asked:
                self.close()
            if isinstance(e, (OSError, ValueError)):
                return None
            raise
        finally:
            for name in names:
                with contextlib.suppress(OSError):
                    os.unlink(name)

    def _line(self, timeout):
        """The next reply line before the timeout (b"" at EOF), None past it, or _CANCELLED once
        this thread's cancel event (cancelled_by) is set, looked at as often as spawn looks."""
        from rsi_core import fdwait
        cancel = getattr(admission._cancel, "event", None)
        deadline = _proc.Deadline(timeout)
        while b"\n" not in self.buf:
            if cancel is not None and cancel.is_set():
                return _CANCELLED
            if deadline.expired():
                return None
            left = deadline.slice(admission._CANCEL_POLL_S if cancel is not None else _proc.WAIT_SLICE_S)
            if not fdwait.readable(self.rr, left):
                continue                        # past the deadline or a cancel look: the top says
            chunk = os.read(self.rr, 4096)
            if not chunk:
                return b""
            self.buf += chunk
        line, _, self.buf = self.buf.partition(b"\n")
        return line.strip()

    @staticmethod
    def _partial(names):
        """What a stopped worker had written to its out and err files, as a cold run's Timeout
        carries it."""
        got = []
        for name in names[1:]:
            try:
                with open(name, encoding="utf-8", errors="replace") as f:
                    got.append(f.read())
            except OSError:
                got.append("")
        return got

    def exited(self) -> bool:
        """Whether the daemon left, without reaping it: until close() reaps it, its pid, and so
        its process group's id, cannot be reused, so killing the group never hits a stranger.
        False before it starts."""
        if self.proc is None:
            return False
        try:
            return os.waitid(os.P_PID, self.proc.pid,
                             os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            self.reaped = True
            return True

    def _drop_sentinel(self) -> None:
        if self.sentinel is not None:
            with contextlib.suppress(OSError):
                os.unlink(self.sentinel)
            self.sentinel = None

    def close(self, wait=True) -> None:
        """Stop the daemon and its worker (its process group), and reap it unless ``wait`` is
        False, which leaves that to the caller (_pipe_take hands it to _pipe_reaps)."""
        if self.dead:
            return
        self.dead = True
        for f in (self.qw, self.rr):
            if f is not None:
                _pipe_end_close(f)
        self.qw = self.rr = None
        if self.proc is not None:
            # the whole group, even when the daemon itself already left: a worker it forked may
            # still be decoding. Its pid is not reaped yet (see exited), so the group's id is still
            # its own; once anything has reaped it, the id may name a stranger's group, and nothing
            # is killed
            self.exited()                       # learns of a reap by another waiter, if any
            if not self.reaped and self.proc.returncode is None:
                with contextlib.suppress(OSError):
                    os.killpg(self.proc.pid, 9)
            if wait:
                with contextlib.suppress(Exception):
                    self.proc.wait(5)
        self._drop_sentinel()


def _pipe_room(key, drop) -> bool:
    """With _pipes_lock held, whether key may have one more daemon. A process of one scope keeps up
    to min(slots(), _PIPE_PER_SHAPE) for each flag shape, as many of its calls as may run at once.
    One that keys its daemons by scope keeps at most _PIPE_KEEP in all, whatever their keys: past
    that, the idle one used longest ago gives up its place, into ``drop`` for the caller to stop,
    and while every one is busy there is no room."""
    if _scope_of is None:
        return len(_pipes.get(key, ())) < max(1, min(admission.slots(), _PIPE_PER_SHAPE))
    held = [(x.used, k, x) for k, ds in _pipes.items() for x in ds]
    if len(held) < _PIPE_KEEP:
        return True
    # a daemon's lock is only ever taken under _pipes_lock: an unlocked one stays idle
    idle = [h for h in held if not h[2].lock.locked()]
    if not idle:
        return False
    _used, k, x = min(idle, key=lambda h: h[0])
    _pipes[k].remove(x)                         # out of _pipes now, so nobody can take it
    if not _pipes[k]:
        del _pipes[k]
    drop.append(x)
    return True


def _pipe_take(key, binp, flags, start=True):
    """A daemon for key, its lock held: a free one, else a new one, which the call starts, when
    there is room for it (_pipe_room) and fewer than _PIPE_FAILS of its flag shape's daemons in a
    row left before their first answer (_pipe_fails). start=False takes only a free one already
    started, and never a new one. None otherwise: the call then runs cold,
    never waiting for a daemon past its budget. The daemons it finds stale or takes the room of
    are killed here without a wait, so no call waits for one to die (3-15 ms each), and a later
    call reaps them."""
    try:
        ident = nvbinary._stat_key(os.stat(binp))
    except OSError:
        return None
    d, drop = None, []
    with _pipes_lock:
        # the stopped daemons that have died since, without a wait: a SIGKILLed one dies in well
        # under the time between two calls, and no zombie outlives the next call
        _pipe_reaps[:] = [p for p in _pipe_reaps if p.poll() is None]
        for k in list(_pipes):                  # drop the daemons that left (an idle one leaves
            live = []                           # by itself) or run a binary since replaced; never
            for x in _pipes[k]:                 # a busy one, whose caller still reads its pipes
                gone = x.dead or x.exited() or (k == key and x.ident != ident)
                if gone and x.lock.acquire(blocking=False):
                    x.lock.release()            # out of _pipes now, so nobody can take it
                    drop.append(x)
                else:
                    live.append(x)
            if live:
                _pipes[k] = live
            else:
                del _pipes[k]
        ds = _pipes.get(key, [])                # every one counts against the cap, busy ones of a
        d = next((x for x in ds if x.ident == ident and not x.dead   # replaced binary too
                  and (start or x.proc is not None) and x.lock.acquire(blocking=False)), None)
        if d is None and start and _pipe_fails.get(key[:2], 0) < _PIPE_FAILS and _pipe_room(key, drop):
            # it starts outside _pipes_lock: Popen may run code (an audit hook) that forks, and a
            # fork must never find this thread holding a lock the child's hook takes
            d = _PipeDaemon(binp, flags, ident)
            d.lock.acquire()
            _pipes.setdefault(key, []).append(d)
    for x in drop:
        x.close(wait=False)
    if drop:
        with _pipes_lock:
            _pipe_reaps.extend(x.proc for x in drop if x.proc is not None)
    return d


def _pipe_run(binp, flags, data, run, start=True):
    """stdout of one call on one of this process's pipe daemons for these flags, raising what a
    cold run would (Cancelled too, as spawn does); None when no daemon can answer it, so the call
    runs cold. A call that takes a new daemon starts it under the pin of the scope that keys it,
    so the daemon's rights, its key and the call's files agree. start=False takes only a daemon
    already started (_pipe_take), and only on a slot free now (_slot)."""
    if any(_options_file(f) for f in flags):
        return None                             # the daemon read that file once, at its start
    if not _pipe_small(len(data) // 16):
        return None                             # chunked and run cold, as with no fork server
    timeout, bound, shown = run.get("timeout"), run.get("run_timeout"), " ".join(flags)
    cancel = getattr(admission._cancel, "event", None)
    if cancel is not None and cancel.is_set():
        raise nvbinary.Cancelled(f"nvdisasm {shown} cancelled before it ran")
    scope, pin = None, contextlib.nullcontext
    if _scope_of is not None:
        try:
            scope, pin = _scope_of()
        except Exception:                       # noqa: BLE001 - no daemon could serve it here
            return None
    key = (binp, tuple(flags), scope)
    with pin():                                 # the daemon starts, and the call's files land,
        d = _pipe_take(key, binp, flags, start)  # under exactly the rights the key names
        if d is None:
            return None
        got, by_run = None, False
        try:
            # a new daemon builds its tables as a cold run does: before the slot wait, which the
            # build then overlaps, unless this process is scoped, whose calls start theirs within
            # their slots, as one more cold run (start() does nothing for one already started)
            if _scope_of is not None or d.start():
                with admission._slot(timeout, start) as left:
                    by_run = bound is not None and (left is None or bound < left)
                    if d.start():
                        got = d.run(data, bound if by_run else left)
        except admission._NotReady:
            raise                               # no slot free for it: the daemon stays, unasked
        except BaseException:
            # it never answered (admission failed): stop it, so a child leaving by os._exit leaves
            # no file of its own
            if d.sentinel is not None:
                d.close()
            raise
        finally:
            d.lock.release()
    if got is None:
        if d.dead and d.proc is not None and not d.served:  # it failed before its first answer
            with _pipes_lock:
                _pipe_fails[key[:2]] = _pipe_fails.get(key[:2], 0) + 1
        return None
    admission._ran()
    if got[0] == "cancelled":
        raise nvbinary.Cancelled(f"nvdisasm {shown} cancelled: killed")
    if got[0] == "timeout":
        raise nvbinary.Timeout(f"nvdisasm {shown} ran past its {bound if by_run else timeout} s "
                      + ("run bound" if by_run else "budget") + " (fork server)",
                      cmd=[binp, *flags], tag="run-timeout" if by_run else "timeout",
                      timeout=bound if by_run else timeout, output=got[1], stderr=got[2])
    if key[:2] in _pipe_fails:                  # an answer clears its shape's failed starts
        with _pipes_lock:
            _pipe_fails.pop(key[:2], None)
    rc, out, err = got
    return process._checked(shown, out, err, rc, run.get("mem_cap"))


def pipe_stop_other_arches(keep) -> int:
    """Stop this process's idle pipe daemons that decode for an arch not in ``keep`` (fleet spellings),
    for a resident process after a warm-up that also decoded at another arch (a workflow worker's
    provenance probe decodes at the root schema's arch) and that serves only ``keep`` from then on,
    and with ``keep`` empty for a process whose op has ended (a personal session's finish). A busy
    daemon and a daemon with no arch flag are kept. Returns how many it stopped; never raises."""
    want = {nvbinary.arch_flag(a) for a in keep}
    stale = []
    try:
        with _pipes_lock:
            for k in list(_pipes):
                _binp, flags, _scope = k
                arch_flags = [f for f in flags if str(f).startswith("--binary=")]
                if not arch_flags or all(f in want for f in arch_flags):
                    continue
                kept = []
                for d in _pipes[k]:
                    if d.lock.acquire(blocking=False):
                        d.lock.release()            # out of _pipes now, so nobody can take it
                        stale.append(d)
                    else:
                        kept.append(d)
                if kept:
                    _pipes[k] = kept
                else:
                    del _pipes[k]
        for d in stale:
            d.close()
    except Exception:                           # noqa: BLE001 - memory only
        pass
    return len(stale)


def _options_file(flag) -> bool:
    """nvdisasm_warm.c's options_file(): an options file is read at the start, so it runs cold."""
    return flag in ("--options-file", "-optf") or flag.startswith(("--options-file=", "-optf="))


def pipe_pids() -> set:
    """The pids of this process's pipe daemons, live or stopped and not yet reaped: the children it keeps across calls
    on purpose, which it stops and reaps itself (a guest build's worker leaves them, lineinfo_split's
    serve/guest_build.py)."""
    with _pipes_lock:
        return {p.pid for p in [*(d.proc for ds in _pipes.values() for d in ds), *_pipe_reaps] if p is not None}


def _pipes_after_fork() -> None:
    # a fork never uses its parent's daemons, and closing its copies of their pipes lets each
    # daemon leave when its own process does. The parent held _pipe_fds_lock across the fork, and
    # no fork falls inside the C call that makes or closes an end (_pipe_ends), so _pipe_fds names
    # exactly the ends this child holds.
    # A fork that returns into a call its parent was making (from a signal handler) is unsupported
    global _pipes_lock, _pipe_fds_lock
    _pipes_lock, _pipe_fds_lock = threading.Lock(), threading.RLock()
    for f in _pipe_fds:
        with contextlib.suppress(OSError):
            os.close(f)
    _pipe_fds.clear()
    for ds in _pipes.values():
        for d in ds:
            d.qw = d.rr = None                  # closed above: never close their numbers again
            d.dead = True
    _pipes.clear()
    _pipe_fails.clear()
    _pipe_reaps.clear()                         # the parent's children, which only it can reap


def _pipes_at_exit() -> None:
    for ds in list(_pipes.values()):
        for d in ds:
            d.close()


os.register_at_fork(before=lambda: _pipe_fds_lock.acquire(),
                    after_in_parent=lambda: _pipe_fds_lock.release(),
                    after_in_child=_pipes_after_fork)


atexit.register(_pipes_at_exit)


_WARM_REQUIRED_RC = 125     # nvdisasm_warm's exit under NVFS_REQUIRE_WARM when no daemon answered
