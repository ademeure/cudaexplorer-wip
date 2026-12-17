"""The repo lints' worker pool: one scan per file, in up to eight forked workers.

A lint reads a few thousand files and parses each one, and no file's scan depends on another's, so
the scans run side by side, as independent parses can. Each worker is a fork
of the lint, so it sees the lint's module as the parent has it and nothing but its results is
pickled. It scans every n-th file and sends its results back once, on a pipe of its own. When every
worker has answered, the results are handed out in the order of the files.

When a worker has not answered (a scan raised or exited, the worker died, a result did not pickle,
the box refused a fork, a signal came), the pool's work is dropped and the plain loop runs in this
process instead. So an error surfaces where and how the plain loop raises it. A pipe has one
writer, its worker, and one reader, the lint: a worker that is gone reads as a closed pipe, and
when the lint itself is gone, its workers' sends fail and they exit.

What the pool asks of a scan, of which a pooled lint must keep the first two:
- It gives plain data, which a pickle carries unchanged. A result that runs code when it is
  unpickled runs it in the lint, where it could end the lint early.
- It starts no process and no thread. A child a scan forked would hold a dead worker's pipe open,
  and a thread left running keeps its worker from exiting, so either could leave the lint waiting.
- It leaves nothing behind that a second scan of the same file would meet (a file, a cache entry),
  because after a failed worker the plain loop scans every file again.

Signals. A caller's signal handler may raise anything, at any line (an interrupt, its own deadline
as a TimeoutError, a type of its own), and several handlers that are due raise one after another.
No code that holds workers can be made safe against that line by line: multiprocessing's waits,
reaps, getters and finalizers each catch some error and carry on, and a clean-up can be raised out
of before it has killed anything. So no handler runs while the lint has workers. Every signal but
the four that a fault raises (BLOCKED) is blocked from before the first fork until the last worker
is reaped, and the kernel delivers none of those. The lint waits 100 ms at a time and looks at
what is pending before each wait. A signal that would do something once the caller's mask is back
ends the pool: the workers are killed and reaped, the mask goes back, and only then do the
handlers run, with nothing of the pool left for them to interrupt. What one raises is the
caller's. When none raises, the plain loop scans the files. A signal that comes after the last
look at what is pending is delivered as the mask goes back, like one that comes just after the
scan, and the pool's results stand unless its handler raises.
"""
from __future__ import annotations

import _signal
import multiprocessing
import os
import select
import signal
import sys
import threading
import time

WORKERS = 8
#: fewer files than this are scanned in less time than the workers take to start
SERIAL_BELOW = 64
#: what the pool blocks: every signal but the four a fault in this process raises, which the kernel
#: would turn into a plain kill were they blocked, with no traceback from faulthandler
BLOCKED = signal.valid_signals() - {signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL}
#: signals that do nothing unless the caller gave them a handler, so one pending is no reason to stop.
#: SIGCHLD is here, and every worker that exits sends one.
QUIET = {signal.SIGCHLD, signal.SIGURG, signal.SIGWINCH, signal.SIGCONT}
#: how long the clean-up waits for the workers it killed to be gone, in all. A killed worker is gone
#: in milliseconds, unless the kernel holds it (a read from a disk that hangs).
STOP_WAIT_S = 5.0


def _share(scan, items, conn, readers, mask) -> None:
    """A worker's whole job: scan its share and send the results, or say what stopped it."""
    for reader in readers:          # the reading ends it inherited: once the lint alone holds them, a
        reader.close()              # lint that is gone is a failed send here, never a wait
    try:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)    # the lint held every signal back while it forked
        conn.send(("ok", [scan(item) for item in items]))
    except BaseException as e:      # an exit too: the parent's own loop meets it again, at its file
        try:
            conn.send(("failed", f"{type(e).__name__}: {e}"))
        except OSError:             # nobody reads any more
            pass
    finally:
        conn.close()


def _readable(fd: int, ms: int) -> bool:
    """Whether ``fd`` has something to read or is at its end, within ``ms`` milliseconds."""
    waiter = select.poll()
    waiter.register(fd, select.POLLIN)
    return bool(waiter.poll(ms))    # the signals are blocked, so no handler cuts the wait short


def _due(mask) -> list:
    """The names of the pending signals that will do something once the caller's ``mask`` is back."""
    due = []
    for sig in signal.sigpending():
        handler = signal.getsignal(sig)
        if sig not in mask and handler is not signal.SIG_IGN and not (handler is signal.SIG_DFL and sig in QUIET):
            due.append(getattr(sig, "name", str(sig)))
    return sorted(due)


def _wait(fd: int, mask) -> list:
    """Wait until ``fd`` has something to read or is at its end: [] then, or the signals that are due.

    It looks at the signals before each wait of 100 ms, so one that came while a result was read
    is seen before the next worker is waited for."""
    while True:
        due = _due(mask)
        if due or _readable(fd, 100):
            return due


def _start(ctx, scan, items, jobs, unread, mask):
    """Fork the workers, each put on ``unread`` before it starts.

    Returns None, or what the box said when it refused a pipe or a fork."""
    try:
        for i in range(jobs):           # interleaved: big and small files spread out
            recv, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_share, daemon=True,
                               args=(scan, items[i::jobs], send, [recv, *(r for _proc, r in unread)], mask))
            unread.append((proc, recv))
            proc.start()
            send.close()                # the worker holds the only writing end now
    except OSError as e:
        return f"a worker did not start ({type(e).__name__}: {e})"
    return None


def _read(recv):
    """A worker's answer from its pipe, which has one or is at its end."""
    try:
        return recv.recv()
    except (EOFError, OSError) as e:    # the pipe closed with no message, or within one
        return "failed", f"no result came back ({type(e).__name__})"
    finally:
        recv.close()


def _reap(proc):
    """Reap a worker that has exited and give its exit status. Its descriptors are closed now and
    not in a finalizer later, which would run after the signals are let in again."""
    proc.join()
    code = proc.exitcode
    if code is not None:                # None under a caller whose children are reaped for it (SIGCHLD
        proc.close()                    # ignored): close() would refuse, so the finalizer has them
    return code


def _stop(unread) -> None:
    """Kill every worker still on record, then reap each one that is gone within STOP_WAIT_S."""
    for proc, recv in unread:
        recv.close()
        if proc.pid is not None:
            proc.kill()                 # not terminate(): a worker inherits a caller's ignored SIGTERM
    until = time.monotonic() + STOP_WAIT_S
    for proc, _recv in unread:
        if proc.pid is not None and _readable(proc.sentinel, max(0, int((until - time.monotonic()) * 1000))):
            _reap(proc)


def scan_all(scan, items):
    """An iterator over ``scan(item)`` for each item, in the order of the items."""
    items = list(items)
    jobs = min(WORKERS, os.cpu_count() or 1)
    # Only a single-threaded process forks, since a lock another thread holds would stay held in the
    # child, and a pool's own daemonic worker may not have children.
    if jobs < 2 or len(items) < SERIAL_BELOW or threading.active_count() > 1 \
            or "fork" not in multiprocessing.get_all_start_methods() or multiprocessing.current_process().daemon:
        return map(scan, items)
    ctx = multiprocessing.get_context("fork")
    sys.stdout.flush()                          # a child must not write it again
    sys.stderr.flush()
    out = [None] * len(items)
    unread = []                                 # the workers not yet read and reaped
    # The mask as it is, read and not changed. Both here and at the end it is the C function and not
    # signal's wrapper of it, which runs a few lines of Python of its own while signals can come.
    mask = _signal.pthread_sigmask(signal.SIG_BLOCK, ())
    try:
        # From here to the finally's last line the signals are blocked, and no handler runs (see
        # "Signals" above). A handler that is due right now raises inside this call, which has
        # blocked by then, so the call sits under the finally that puts the mask back. A worker
        # takes the mask back first thing.
        signal.pthread_sigmask(signal.SIG_BLOCK, BLOCKED)
        failed = _start(ctx, scan, items, jobs, unread, mask)
        for i in range(jobs if failed is None else 0):  # every worker is read and reaped, whatever the others did
            proc, recv = unread[0]
            came = _wait(recv.fileno(), mask)   # the result, or the pipe's end
            if not came:
                status, payload = _read(recv)   # a result that does not load is raised on, which plain data cannot be
                came = _wait(proc.sentinel, mask)   # the worker's exit, which can come after its pipe's end
            if came:
                failed = failed or f"{', '.join(came)} came while the workers ran"
                break
            del unread[0]                       # it has exited, so there is nothing left of it to stop
            code = _reap(proc)
            if status == "ok":
                out[i::jobs] = payload
            elif failed is None:
                failed = f"a worker failed ({payload.splitlines()[0]}; it exited with {code})"
    finally:
        try:
            _stop(unread)                       # a signal, an error on the way, or a refused fork: no worker is left
            unread.clear()                      # the last pipes and workers are let go here, so that what
            proc = recv = None                  # their finalizers run is run under the block too
        finally:
            _signal.pthread_sigmask(signal.SIG_SETMASK, mask)   # what came meanwhile is delivered in this call
    if failed is None:
        return iter(out)
    print(f"lint_pool: {failed}, so the {len(items)} files are scanned in this process", file=sys.stderr)
    return map(scan, items)
