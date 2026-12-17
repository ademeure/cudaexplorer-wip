"""Hand open descriptors to another process without sending them over a socket.

The usual way (SCM_RIGHTS: multiprocessing.reduction.sendfds, socket.send_fds) puts each descriptor
"in flight" until the receiver reads it. The kernel counts descriptors in flight for the whole Unix
user and refuses a send once that count is over the sender's open-file limit. Every person's serve
on a personal-retention box runs as one user, so one person who leaves descriptors in flight stops
every other person's sends.

Here nothing is in flight. The sender writes its pid and the descriptors' numbers on the socket it
already shares with the receiver, the receiver takes each one out of the sender with pidfd_getfd,
and answers one byte. The kernel allows the take only where the receiver may trace the sender:
the same user, and the sender inside the receiver's own Landlock domain. So a person's processes
can hand descriptors to each other, and no other person's process can take one. A process of the
same user with no Landlock domain at all (the front, the box's own serve) can, as it could already
read and write that person's files. Two more
rules of the kernel shape the rest of this module:

  - yama lets a process trace only its descendants unless the target says otherwise, so a process
    that hands descriptors over says so once, at its first hand-over (PR_SET_PTRACER_ANY). Landlock still refuses every process outside the domain: measured from
    inside a person's jail against a process that had said so.
  - a thread that took one more Landlock layer than the sender has cannot take from it, and a
    lane worker takes such a layer. The layer is per thread, so a worker starts one thread before
    it takes its layer (:func:`keep_taker`), and that thread does the takes for the others. The
    worker's layer narrows inside one person, so the thread is still inside that person's jail.

A process tree turns this on for itself (:func:`use`), and :func:`send` and :func:`recv` (or
:func:`send_handle` and :func:`recv_handle`, for a multiprocessing Connection) then replace the
socket calls on both ends. Both ends must agree, so turn it on before the first fork.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import queue
import resource
import select
import socket
import struct
import threading
import time
from typing import Optional

_NR_PIDFD_OPEN, _NR_PIDFD_GETFD = 434, 438          # x86_64 and every newer arch
_PR_SET_PTRACER, _PR_SET_PTRACER_ANY = 0x59616D61, (1 << 64) - 1
_HEAD = struct.Struct("<4sII")                       # magic, the sender's pid, how many descriptors
_EACH = struct.Struct("<iQQ")                        # a descriptor's number, and its file's device and inode
#: how long a sender waits to hear that its descriptors were taken
ANSWER_S = 30.0
_MAGIC = b"FDPL"
_ACK, _NAK = b"A", b"N"
_MAX_FDS = 253                                       # as SCM_RIGHTS allows in one message

_on = False
# the pid that has told the kernel its children may take from it (_allow_takers)
_allowed = None
# (pid, jobs) of the thread that takes for this process (keep_taker); a fork leaves it behind
_taker = None


_ROOM_LOCK = threading.Lock()
_ROOM = {"depth": 0, "soft": None}        # sends under way, and the soft limit to put back


@contextlib.contextmanager
def room_to_pass():
    """This process's soft open-file limit at its hard one while it passes descriptors over a
    socket the old way. The kernel compares the Unix user's descriptors in flight with the
    sender's soft limit, which is 1,024 by default and 65,536 in a KernelScope serve that raised its
    own (zygote.raise_serve_open_files), and a person's process can hold the count above that (its
    own hard limit is lower than the box's, zygote.limit_person_files, so it cannot reach a sender
    that raised its limit here). Every sender outside a person's serve goes through this: the
    front's fork exchange, the box's own serve, and KernelBox's workers. The limit goes back when
    the last send under way ends, because code that reads the soft limit, such as a sampler that
    sizes how many files it keeps open by it, expects the one the process runs with."""
    with _ROOM_LOCK:
        if _ROOM["depth"] == 0:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            _ROOM["soft"] = None
            if soft != hard:
                with contextlib.suppress(ValueError, OSError):
                    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
                    _ROOM["soft"] = soft
        _ROOM["depth"] += 1
    try:
        yield
    finally:
        with _ROOM_LOCK:
            _ROOM["depth"] -= 1
            if _ROOM["depth"] == 0 and _ROOM["soft"] is not None:
                hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
                with contextlib.suppress(ValueError, OSError):
                    resource.setrlimit(resource.RLIMIT_NOFILE, (_ROOM["soft"], hard))


def use(on: bool = True) -> None:
    """Turn the pull on (or off) for this process and everything it forks from now on. A program
    started afresh does not know: tell it by its arguments, as the warm NVRTC server is told."""
    global _on
    _on = bool(on)


def _allow_takers() -> None:
    """Let any process the kernel's other rules allow take from this one. yama alone lets only an
    ancestor take from its descendant, and a serve hands descriptors down to its children; Landlock
    is what keeps every process outside a person's jail from taking (see the module's words)."""
    global _allowed
    if _allowed != os.getpid():
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_PTRACER, ctypes.c_ulong(_PR_SET_PTRACER_ANY), 0, 0, 0) != 0:
            err = ctypes.get_errno()
            # EINVAL is a kernel without yama, where there is nothing to allow
            if err != 22:
                raise OSError(err, f"this process could not let its children take from it: {os.strerror(err)}")
        _allowed = os.getpid()


def on() -> bool:
    return _on


def keep_taker() -> None:
    """Start this process's taking thread now, before the caller takes a further Landlock layer,
    so that it keeps the layers the process has at this moment. Nothing when the pull is off."""
    global _taker
    if not _on or (_taker is not None and _taker[0] == os.getpid()):
        return
    jobs: queue.Queue = queue.Queue()

    def run() -> None:
        while True:
            pid, named, answer = jobs.get()
            try:
                answer.put((True, _take(pid, named)))
            except BaseException as exc:                  # the caller raises it
                answer.put((False, exc))

    threading.Thread(target=run, daemon=True, name="fdpull-taker").start()
    _taker = (os.getpid(), jobs)


def _take(pid: int, named) -> list:
    """This process's own copies of the descriptors ``named`` (number, device, inode) of process
    ``pid``; all or none. A number is only a name in the sender's table, and the sender may have
    closed it and opened something else since it wrote the name, so each copy must be the file the
    sender named, or the take is refused."""
    taken: list = []
    pidfd = _syscall(_NR_PIDFD_OPEN, pid, 0)
    try:
        for number, dev, ino in named:
            fd = _syscall(_NR_PIDFD_GETFD, pidfd, number, 0)
            taken.append(fd)
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != (dev, ino):
                raise OSError(f"descriptor {number} of process {pid} is no longer the file it named")
    except BaseException:
        for fd in taken:
            os.close(fd)
        raise
    finally:
        os.close(pidfd)
    return taken


def _syscall(nr: int, *args: int) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    got = libc.syscall(nr, *[ctypes.c_long(a) for a in args])
    if got < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return got


def _read(sock: socket.socket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        more = sock.recv(n - len(data))
        if not more:
            raise EOFError("the other end closed before its descriptors were handed over")
        data += more
    return data


def _words(fds) -> bytes:
    fds = [int(fd) for fd in fds]
    if len(fds) > _MAX_FDS:
        raise ValueError(f"at most {_MAX_FDS} descriptors go in one hand-over, not {len(fds)}")
    _allow_takers()
    body = b""
    for fd in fds:
        st = os.fstat(fd)
        body += _EACH.pack(fd, st.st_dev, st.st_ino)
    return _HEAD.pack(_MAGIC, os.getpid(), len(fds)) + body


def offer(sock: socket.socket, fds) -> None:
    """Name ``fds`` to the process at the other end of ``sock`` and return at once, without its
    answer: for a packet socket several senders share. The caller keeps the descriptors open
    until it knows by other means that they were taken (:func:`taken_without_answer` on the other
    end). A name it closes before then is refused by the taker and not mistaken for another file
    (a file is told by its device and inode, which the kernel reuses for a socket or a pipe only
    after billions of others)."""
    # one send, so that two senders' words never mix on a shared socket
    sock.sendall(_words(fds))


def send(sock: socket.socket, fds, *, answer_s: float = ANSWER_S) -> None:
    """Hand ``fds`` to the process at the other end of ``sock``; return once it holds its own
    copies. The descriptors must stay open until then, and the caller closes its own afterwards as
    it would after a socket send. OSError when the receiver could not take them, or said nothing
    for ``answer_s``.

    The answer does not come back on ``sock``: other messages may be waiting there (a worker's
    progress), and one byte of them would read as the answer. The sender makes a pipe for each
    hand-over and names its write end last; the receiver writes its one byte there."""
    read_end, write_end = os.pipe()
    try:
        sock.sendall(_words([*fds, write_end]))
        # poll, not select: a descriptor numbered 1,024 or more is ordinary in a busy serve. The
        # socket is watched for a hang-up only, so a receiver that died does not cost the whole wait.
        waits = select.poll()
        waits.register(read_end, select.POLLIN)
        waits.register(sock.fileno(), select.POLLRDHUP)
        deadline = time.monotonic() + answer_s
        answered = False
        while not answered:
            left = deadline - time.monotonic()
            events = dict(waits.poll(max(0.0, left) * 1000.0)) if left > 0 else {}
            if events.get(read_end, 0) & select.POLLIN:
                answered = True
            elif not events or any(ev & (select.POLLHUP | select.POLLRDHUP | select.POLLERR | select.POLLNVAL)
                                   for ev in events.values()):
                break
        if not answered or os.read(read_end, 1) != _ACK:
            raise OSError(f"the receiver did not take the {len(list(fds))} descriptor(s) handed to it")
    finally:
        os.close(read_end)
        os.close(write_end)


def taken_without_answer(sock: socket.socket, nfds: int) -> list:
    """The ``nfds`` descriptors one sender named with :func:`offer`, as this process's own."""
    return _receive(sock, nfds, None, answered=False)


def recv(sock: socket.socket, nfds: int, *, from_pid: Optional[int] = None) -> list:
    """The ``nfds`` descriptors the other end of ``sock`` handed over (:func:`send`), as this
    process's own, each close-on-exec. OSError when the kernel refuses a take or the sender is not
    ``from_pid`` (when given), after telling the sender so; nothing is left open then."""
    taken = _receive(sock, nfds, from_pid, answered=True)
    answer = taken.pop()
    try:
        os.write(answer, _ACK)
    except OSError:
        for fd in taken:
            os.close(fd)
        raise
    finally:
        os.close(answer)
    return taken


def _receive(sock: socket.socket, count: int, from_pid: Optional[int], *, answered: bool) -> list:
    """Read one hand-over of ``count`` descriptors (and, when ``answered``, the sender's answer
    pipe after them) and take them all."""
    if sock.gettimeout() == 0:
        raise ValueError("a hand-over is read from a blocking socket")
    if sock.type == socket.SOCK_SEQPACKET:
        # one packet is one hand-over, whole: a short or long packet is something else
        data = sock.recv(_HEAD.size + _EACH.size * (_MAX_FDS + 1) + 1)   # one more: a longer packet shows
        if not data:
            raise EOFError("the other end closed before its descriptors were handed over")
    else:
        # exactly the hand-over's bytes: whatever follows on a stream is the caller's
        data = _read(sock, _HEAD.size)
        if data[:4] == _MAGIC:
            data += _read(sock, _EACH.size * min(_HEAD.unpack(data)[2], _MAX_FDS + 1))
    if len(data) < _HEAD.size or data[:4] != _MAGIC:
        raise OSError("expected a hand-over of descriptors, got something else")
    _magic, pid, said = _HEAD.unpack(data[:_HEAD.size])
    if len(data) != _HEAD.size + _EACH.size * said:
        raise OSError("a hand-over of descriptors was cut short")
    named = [_EACH.unpack_from(data, _HEAD.size + _EACH.size * i) for i in range(said)]
    try:
        if said != count + answered:
            raise OSError(f"expected a hand-over of {count} descriptor(s), got {said - answered}")
        if from_pid is not None and pid != from_pid:
            raise OSError(f"a hand-over from process {pid}, where process {from_pid} was expected")
        return _on_taker(pid, named)
    except BaseException:
        if answered and named and (from_pid is None or pid == from_pid):
            # tell the sender now, where it would otherwise wait out its answer time
            try:
                (answer,) = _on_taker(pid, named[-1:])
                try:
                    os.write(answer, _NAK)
                finally:
                    os.close(answer)
            except (OSError, ValueError):
                pass
        raise


def _on_taker(pid: int, named) -> list:
    """:func:`_take`, on this process's taking thread when it keeps one (:func:`keep_taker`)."""
    if _taker is not None and _taker[0] == os.getpid():
        done: queue.Queue = queue.Queue()
        _taker[1].put((pid, named, done))
        ok, got = done.get()
        if not ok:
            raise got
        return got
    return _take(pid, named)


def send_handle(conn, fd: int, destination_pid: int) -> None:
    """multiprocessing.reduction.send_handle, by the pull when it is on. Without the pull, the
    descriptor goes over the socket in multiprocessing's message, but with no answer byte on any
    system. multiprocessing waits for one on macOS, and that byte shares the connection with the
    op's own messages: a worker that sent a message first had it read as a wrong answer, and both
    ends then failed. macOS keeps a descriptor in flight valid after the sender closes its copy."""
    with socket.fromfd(conn.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        if _on:
            return send(sock, [fd])
        with room_to_pass():
            socket.send_fds(sock, [b"\x01"], [fd])


def recv_handle(conn) -> int:
    """multiprocessing.reduction.recv_handle, by the pull when it is on (see send_handle)."""
    with socket.fromfd(conn.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        if _on:
            return recv(sock, 1)[0]
        msg, fds, flags, _ = socket.recv_fds(sock, 1, 1)
    if not msg and not fds:
        raise EOFError
    if len(fds) != 1 or flags & socket.MSG_CTRUNC:
        for fd in fds:
            os.close(fd)
        raise RuntimeError(f"received {len(fds)} descriptors where one was sent")
    return fds[0]


def send_fds_checked(sock: socket.socket, payload, fds) -> int:
    """Send ``fds`` over ``sock`` via SCM_RIGHTS inside :func:`room_to_pass`. Each descriptor must be an int:
    the send refuses anything else, as packing it for the kernel always did, and none is converted here."""
    fd_list = list(fds)
    if not fd_list:
        raise ValueError("send_fds_checked requires at least one file descriptor")
    if len(fd_list) > _MAX_FDS:
        raise ValueError(f"at most {_MAX_FDS} descriptors go in one send, not {len(fd_list)}")
    buffers = [payload] if isinstance(payload, (bytes, bytearray, memoryview)) else list(payload)
    if not buffers:
        raise ValueError("send_fds_checked requires non-empty payload")
    with room_to_pass():
        return socket.send_fds(sock, buffers, fd_list)
