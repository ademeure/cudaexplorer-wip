"""A file response stops within thirty seconds of a delete of what it read (ruling S3a).

It watches exactly what it read, by identity: each file it opened (that inode, until its last
link goes), each catalog or export snapshot's kernels (each by its claim's lifetime, so a name
deleted and claimed again reads as deleted, and by its first and last publication, which a
replace leaves, as a cap trim does unless it takes them both). The sending thread rechecks
between short sends. Erased before the first byte, it resets at once, unless it was sent inside
resendable(), which leaves the connection to its sender to read and send again. Later, it resets
after 29/30 of the budget. A store locked for over five seconds counts as erased from when the
lock was seen.
Otherwise a client is cut off only after taking nothing for the connection's whole timeout, and
since Linux reports a socket writable only once a third of its buffer drains, a client slower
than a few KiB/s may meet it. Bytes already in a proxy or the kernel's send buffer are out of
scope.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import os
import socket
import struct
import time

FILE_SEND_SECONDS = 30.0
TICK_SECONDS = 0.25
UNKNOWN_GRACE_SECONDS = 5.0
_CHUNK = 65536
_SENDER = contextvars.ContextVar('file_sender', default=None)
# Every watched kernel's claim lifetime and first and last publication, in one statement. json_each stays
# outside the LEFT JOIN, so each kernel is one primary-key read and two steps of pubs_kernel, whose rows run in
# rowid order. A plain JOIN to the lifetime heads let SQLite scan every lifetime head and the list inside each,
# and a statement per end of each kernel followed: 0.32 s of every catalog response on the owner's store
# (2,292 kernels), where this one statement takes 22 ms and gives the same witness.
# A claims-only watch (the kernel listing) reads no publication, so its ends are NULL.
_WATCH = ("SELECT k.value,h.document,{ends} "
          "FROM json_each(?) k LEFT JOIN heads h ON h.kernel=k.value AND h.name='lifetime'")
_ENDS = ("(SELECT json_array(kind,iid) FROM pubs WHERE kernel=k.value ORDER BY rowid LIMIT 1),"
         "(SELECT json_array(kind,iid) FROM pubs WHERE kernel=k.value ORDER BY rowid DESC LIMIT 1)")
# a kernel is gone when its claim is, or was claimed again (another lifetime; a legacy claim has
# none), or when every publication witnessed of it is (none witnessed: the claim alone counts)
_GONE = """SELECT 1 FROM json_each(?) w
WHERE NOT EXISTS (SELECT 1 FROM kernels WHERE kernel=w.key)
   OR (SELECT document FROM heads WHERE kernel=w.key AND name='lifetime') IS NOT json_extract(w.value,'$.l')
   OR (json_array_length(w.value,'$.p') AND NOT EXISTS (SELECT 1 FROM json_each(w.value,'$.p') p JOIN pubs
       ON pubs.kind=json_extract(p.value,'$[0]') AND pubs.iid=json_extract(p.value,'$[1]')))
LIMIT 1"""


class Unsent(Exception):
    """A resendable() response found what it read deleted before any of its bytes went out. Its
    connection is untouched and the checks noted inside resendable() are dropped, so its sender can
    read again and send the new answer."""


def note_file(fd):
    """The response being sent opened this file: watch its inode until the response ends."""
    sender = _SENDER.get()
    if sender is not None:
        mine = os.dup(fd)       # outlives the reader's own close, so it names the same inode
        sender.fds.append(mine)
        sender.checks.append(lambda: os.fstat(mine).st_nlink == 0)


def note_kernels(data_dir, db, kernels, *, publications=True):
    """The response's catalog or export snapshot ``db`` (None: a fresh read under the snapshot's
    leases) included ``kernels``: watch them. ``publications`` False watches the claims alone, for
    a response that sends none of their publications (the kernel listing), which a trim of a live
    kernel's publications then leaves alone."""
    sender = _SENDER.get()
    if sender is None:
        return
    from .items import database, reading
    if db is None:
        with reading(data_dir) as db:
            return note_kernels(data_dir, db, kernels, publications=publications)
    watched = db.execute(_WATCH.format(ends=_ENDS if publications else "NULL,NULL"), (json.dumps(sorted(kernels)),))
    witness = json.dumps({kernel: {"l": lifetime, **({"p": [json.loads(first), json.loads(last)] if first else []}
                                                     if publications else {})}
                          for kernel, lifetime, first, last in watched})

    def gone():                 # a removed store reads as locked, so it arms after the grace
        rows = database.peek(data_dir, _GONE, (witness,))
        return None if rows is None else bool(rows)
    sender.checks.append(gone)


@contextlib.contextmanager
def resendable(on=True):
    """While it is open (and ``on``), a response cut off before its first byte raises Unsent instead
    of resetting its connection, and the checks noted since it opened are dropped with it."""
    sender = _SENDER.get()
    if sender is None or not on:
        yield
        return
    sender.resend_from = len(sender.checks)
    try:
        yield
    finally:
        sender.resend_from = None


class FileSender:
    """The response's writer: short sends, each preceded by the erasure checks."""

    def __init__(self, stream, connection):
        self.stream, self.connection = stream, connection
        self.checks, self.fds = [], []
        self.started = self.checked = self.deadline = self.unknown_since = self.resend_from = None

    def _check(self, now):
        if self.deadline is not None or (self.started and now - self.checked < TICK_SECONDS):
            return
        self.checked = now
        results = [check() for check in self.checks]
        since = now
        if True not in results:
            self.unknown_since = (self.unknown_since or now) if None in results else None
            if self.unknown_since is None or now - self.unknown_since < UNKNOWN_GRACE_SECONDS:
                return
            since = self.unknown_since
        self.deadline = now if not self.started else since + FILE_SEND_SECONDS * 29 / 30

    def write(self, data):
        view = memoryview(data).cast('B')
        stall = self.connection.gettimeout()
        last = time.monotonic()
        self.connection.settimeout(TICK_SECONDS)
        try:
            while view:
                now = time.monotonic()
                self._check(now)
                if self.deadline is not None and now >= self.deadline:
                    if not self.started and self.resend_from is not None:
                        del self.checks[self.resend_from:]
                        self.deadline = self.unknown_since = self.checked = None
                        raise Unsent('what this response read was deleted before it was sent')
                    with contextlib.suppress(OSError):
                        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
                        self.connection.shutdown(socket.SHUT_RDWR)
                    raise ConnectionAbortedError('the data this response sends was deleted')
                try:
                    sent = self.connection.send(view[:_CHUNK])
                except (TimeoutError, BlockingIOError):
                    if stall is not None and time.monotonic() - last >= stall:
                        raise TimeoutError('the client took nothing for the whole timeout') from None
                    continue
                view, last, self.started = view[sent:], time.monotonic(), True
            return len(data)
        finally:
            self.connection.settimeout(stall)

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextlib.contextmanager
def deadline(handler):
    if isinstance(handler.wfile, FileSender):
        yield
        return
    sender = FileSender(handler.wfile, handler.connection)
    handler.wfile, token = sender, _SENDER.set(sender)
    try:
        yield
    except (TimeoutError, ConnectionError):
        handler.close_connection = True
    finally:
        _SENDER.reset(token)
        handler.wfile = sender.stream
        for fd in sender.fds:
            os.close(fd)


def http_files(fn):
    @functools.wraps(fn)
    def run(handler, *args, **kwargs):
        clean = handler._decoded_path(handler.path)
        if not (hasattr(handler, 'connection') and (handler._is_data_path(clean) or clean == '/api/store_export')):
            return fn(handler, *args, **kwargs)
        with deadline(handler):       # an aborted response ends here; it never runs again
            fn(handler, *args, **kwargs)
    return run
