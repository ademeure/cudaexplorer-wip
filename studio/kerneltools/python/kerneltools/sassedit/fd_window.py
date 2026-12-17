"""Whether a block of code wrote anything to fds 1 and 2, whatever kind of file they are (``printed``).

A fill is kept for later requests only when it printed nothing (sched._quiet_call), and the size of a regular
file or the null device tells that (``written``). A pipe, a socket or a terminal shows no size, and a serve
under systemd writes to the journal's socket. So in a serve's worker, for the block's length, a window points
each such fd at a capture, a memfd whose size tells instead, and writes on to the real fd what the capture holds
when the window ends. One window serves every block open at once in the process, under a lock and a count: the
first block opens it, and the last one to end closes it.

Whenever the window cannot be opened, held or closed cleanly, the block tells None, so its fill is not kept, as
where there is no window at all. The real fds are never closed while fds 1 and 2 may still point at a capture: a
close that cannot point them back leaves the window open, and the next block to end tries again. A process
outside a serve (the CLI) opens no window, because a terminal's Ctrl-C could land inside the window's own steps.
Output written inside a window reaches the real fd only when the window ends, and the limits that follow are
listed in KernelScope's docs/AGENT_REFERENCE.md (Pitfalls)."""
from __future__ import annotations

import contextlib
import os
import stat
import sys
import threading
import time
from typing import Optional

# how long the window waits for a real fd that is full and non-blocking before it drops the rest
_SEND_WAIT_S = 10.0


def _flush() -> None:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()


def _size(st: os.stat_result) -> Optional[int]:
    """A regular file's size, 0 for the null device, which loses whatever is written, and None for a pipe,
    a socket, a terminal or anything else whose size does not show what was written."""
    if stat.S_ISREG(st.st_mode):
        return st.st_size
    null = os.stat(os.devnull)
    if (st.st_dev, st.st_ino) == (null.st_dev, null.st_ino):
        return 0
    return None


def written() -> tuple:
    """How much this process has written to fds 1 and 2 (the Speculation child's capture files, or a
    window's captures): each fd's size as ``_size`` tells it, and None for a closed fd."""
    _flush()
    sizes = []
    for fd in (1, 2):
        try:
            sizes.append(_size(os.fstat(fd)))
        except OSError:
            sizes.append(None)
    return tuple(sizes)


class _Window:
    """This process's window. ``swaps`` holds, for each fd pointed at a capture, (fd, capture, the real
    fd's copy, whether the real fd was inheritable), and is empty when there is no window; ``sent`` is how
    much of each capture has been written on, and ``depth`` how many blocks hold the window. A window whose
    close could not point the fds back has swaps and no depth, and the next block joins it. ``lost`` is set
    in a child forked inside a window that could not point its fds back off its parent's capture: no block
    there can be told."""
    lock = threading.Lock()
    swaps: tuple = ()
    sent: dict = {}
    depth = 0
    lost = False


def _reset() -> None:
    _Window.swaps, _Window.sent, _Window.depth = (), {}, 0


def _window_fds() -> set:
    return {cap for _, cap, _, _ in _Window.swaps} | {real for _, _, real, _ in _Window.swaps}


def _close_fds(fds) -> None:
    for fd in fds:
        with contextlib.suppress(OSError):
            os.close(fd)


def _restore() -> bool:
    """Point each swapped fd back at its real one; True when every one is."""
    restored = True
    for fd, _cap, real, inheritable in _Window.swaps:
        try:
            os.dup2(real, fd, inheritable=inheritable)
        except OSError:
            restored = False
    return restored


def _forget_window_in_child() -> None:
    """A child forked inside a window points its fds 1 and 2 back at the real ones and drops the window:
    it never closes the parent's window, and opens a window of its own if it needs one. The real fds'
    copies are the child's own after the fork. A child whose fds cannot be pointed back writes into the
    parent's capture, keeps the copies open and tells None for every block (``lost``)."""
    _Window.lock = threading.Lock()
    if _Window.swaps:
        if _restore():
            _close_fds(_window_fds())
        else:
            _Window.lost = True
    _reset()


# A hook of this module's own, because rsi_core.forksafe's renewal (a lock free, a container empty, a local's values
# gone) has no step that moves or closes a descriptor: a child forked inside a window points its fds 1 and 2 back off
# the parent's capture and closes its copies of the window's descriptors before its own code runs. When an fd cannot
# be pointed back, the child stays on the capture, keeps the copies open and marks the window lost.
os.register_at_fork(after_in_child=_forget_window_in_child)


def _open_window() -> bool:
    """Point each of fds 1 and 2 that cannot be counted at a capture, under _Window.lock: both at one
    capture when they are the same file (a serve's journal socket), so the order between them is kept,
    and else each at its own. False when either fd is closed or a step fails, and then the fds are as they
    were, or, when they cannot be pointed back, the window waits for the next block to close it. The caller
    has just flushed Python's streams (``written``)."""
    if not hasattr(os, "memfd_create"):
        return False    # an interpreter built without it (some uv-managed CPython builds): no window
    made: list = []
    swaps: list = []
    caps: dict = {}
    try:
        # both read before anything is made, so a capture never takes the number of a closed fd 2
        stats = {fd: os.fstat(fd) for fd in (1, 2)}
        for fd, st in stats.items():
            if _size(st) is not None:
                continue
            same = (st.st_dev, st.st_ino)
            if same not in caps:
                caps[same] = os.memfd_create(f"kerneltools-fill-fd{fd}", os.MFD_CLOEXEC)
                made.append(caps[same])
            made.append(os.dup(fd))
            swaps.append((fd, caps[same], made[-1], os.get_inheritable(fd)))
    except BaseException as e:
        _close_fds(made)
        if isinstance(e, OSError):
            return False
        raise
    # published before any swap, so a fork or a failure from here on knows what to point back
    _Window.swaps, _Window.sent = tuple(swaps), {cap: 0 for cap in caps.values()}
    try:
        for fd, cap, _real, inheritable in swaps:
            os.dup2(cap, fd, inheritable=inheritable)
        _Window.depth = 1
    except BaseException as e:
        _Window.depth = 0
        _close_window()
        if isinstance(e, OSError):
            return False
        raise
    return True


def _close_window() -> bool:
    """End the window, under _Window.lock: write on what each capture holds, point fds 1 and 2 back at the
    real ones, write on what came in meanwhile, and close the captures and copies. True when it ended
    cleanly; False when some bytes could not be written on, or when the fds could not be pointed back, in
    which case the window stays open for the next block to close. The callers have just flushed Python's
    streams (``written``)."""
    sent = False
    try:
        sent = _send_all()
    finally:
        restored = _restore()
    if not restored:
        return False
    fds = _window_fds()
    try:
        sent = _send_all() and sent
    finally:
        _reset()
        _close_fds(fds)
    return sent


def _send_all() -> bool:
    """Write on what each capture holds past what was sent, to the real fd it stands for (the first one,
    for a capture both fds share). False when a capture could not be read or a real fd did not take a chunk."""
    sent, done = True, set()
    for _fd, cap, real, _inheritable in _Window.swaps:
        if cap in done:
            continue
        done.add(cap)
        try:
            size = os.fstat(cap).st_size
            while _Window.sent[cap] < size:
                chunk = os.pread(cap, min(size - _Window.sent[cap], 1 << 20), _Window.sent[cap])
                if not chunk:
                    break
                if not _write_all(real, chunk):
                    sent, _Window.sent[cap] = False, size
                    break
                _Window.sent[cap] += len(chunk)
        except OSError:
            sent = False
    return sent


def _write_all(fd: int, data: bytes) -> bool:
    """Write ``data`` to ``fd``; False when it could not all be written."""
    import select
    deadline = None
    while data:
        try:
            data = data[os.write(fd, data):]
        except BlockingIOError:
            deadline = deadline or time.monotonic() + _SEND_WAIT_S
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            poll = select.poll()
            poll.register(fd, select.POLLOUT)
            poll.poll(left * 1000)
        except OSError:
            return False
    return True


def _told(before: tuple, after: tuple) -> Optional[bool]:
    return None if _Window.lost or None in before or None in after else after != before


@contextlib.contextmanager
def printed():
    """A list that, once the block ends, holds whether anything was written to fds 1 or 2 inside it: True,
    False, or None when that cannot be told (a closed fd, a window that could not be opened or closed cleanly, a
    block a child inherited from its parent, or any block in a child that could not leave its parent's
    capture). Inside a window the captures are regular files, so ``written``
    tells for every block alike: each block compares the sizes at its own start and end, and so counts output
    of other threads too."""
    from rsi_core import serve_mode
    told: list = []
    pid, joined, before = os.getpid(), False, (None,)
    try:
        with _Window.lock:
            before = written()
            if _Window.swaps:
                _Window.depth += 1
                joined = True
            elif None in before and serve_mode.owned_memos():
                joined = _open_window()
                if joined:
                    before = written()
        yield told
    finally:
        if os.getpid() != pid:
            told.append(None)
        elif not joined:
            told.append(_told(before, written()))
        else:
            with _Window.lock:
                try:
                    after = written()
                finally:
                    _Window.depth -= 1
                    clean = _Window.depth > 0 or _close_window()
                told.append(_told(before, after) if clean else None)
