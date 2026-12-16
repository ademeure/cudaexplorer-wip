"""A release's notice: this serve restarts at a set time, so every open page counts down to it
(docs/release/the host_RELEASE_WINDOW.md).

The release writes the notice as a file in the serve's work directory, ``<workdir>/.release-notice``, whose one line
is the restart's time in epoch seconds. On the host `kernelgod notice --in S` writes it as the kernelgod user, in the
people front's work directory, as `kernelgod update` writes the drain's file there (drain.py). Only a process on
the box that may write that directory can raise or clear a notice, so no request can, and it holds a time and nothing
else: the words a page shows are the page's own.

A serve deletes the file when it starts, because a restarted serve has nothing to announce, and ignores one whose
time is more than STALE_S past, which a release that died before its restart left. A people front passes the time on
to each person's serve in the header it sends with every request (people.FRONT_HEADER, ``release_at``), which the
front strips from what a person sends, as it does every header of its own, and which a person's serve takes only
from the front's hop; and it answers a page's poll itself while that person's serve rests.

``GET /api/activity``, which a page asks about once a second (webui/agentactivity.js), carries ``release: {"in_s":
N}`` while a notice stands (webui/releasenotice.js counts down from it). While one stands, a new GPU request that
could not finish before the restart is refused with 503 ``release_soon`` (:func:`refusal_for`), and the page sends it
again after the restart, as it does a request the drain refused (webui/kssession.js).
"""
from __future__ import annotations

import math
import os
import secrets
import stat
import time

from ..statkey import stat_key, still

NAME = ".release-notice"
# a token of this serve process's life, which every activity reply carries (``boot``) and a restart changes, so a
# page reads its restart from the token rather than only from a poll that failed; random, so it tells
# nothing of when the serve started. A person's serve forked from a process that had imported this module carries
# that process's token, so the token may outlive a person's serve, but never the front: a release restarts the
# whole service, front and all, and each new process imports it afresh
BOOT = secrets.token_hex(4)
# a notice this long past its time belongs to a release that died before its restart
STALE_S = 300
# the most one person's GPU call may hold the GPU on a shared machine's KernelBox (KBOX_MCP_PERSON_GPU_CALL_MAX_S's
# default), and the most a release's drain waits for it after the countdown (kernelgod.py DRAIN_MAX_S)
GPU_CALL_MAX_S = 60
DRAIN_MAX_S = 60
RETRY_AFTER_S = 30
# a cached KernelBox queue older than this, or one still being asked, is unknown here, so it counts as one run ahead
QUEUE_FRESH_MS = 10000

# (workdir, stat key, the time it read), swapped as one tuple: a serve is threaded
_cache = (None, None, None)


def path(workdir: str) -> str:
    return os.path.join(workdir, NAME)


def write(workdir: str, at: float) -> None:
    """The notice that this serve restarts at ``at`` (epoch seconds), put in place whole over any before it."""
    from rsi_core.io import atomic_write_text
    atomic_write_text(path(workdir), f"{at:.3f}\n", fsync=False)      # to the ms: the page rounds the seconds up once


def clear(workdir: str) -> bool:
    """Remove the notice; -> whether there was one. At a serve's start, and when a release is called off. Anything
    odd at the path (a directory, a file it may not remove) is left, since a serve must start whatever is there, and
    file_at reads anything but a regular file as no notice."""
    try:
        os.unlink(path(workdir))
        return True
    except OSError:
        return False


def file_at(workdir) -> "float | None":
    """The restart time the notice file in ``workdir`` holds, or None: no file, an unreadable one, anything but a
    regular file (opened without following a link and without waiting, so a FIFO never holds a poll), or one whose
    time is more than STALE_S past."""
    global _cache
    if workdir is None:
        return None
    p = path(workdir)
    cached_dir, key, at = _cache
    if cached_dir != workdir or key is None or not still(p, key):
        key = stat_key(p)
        at = None
        if key is not None:
            try:
                fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                try:        # closed here, since a directory opens but is no file to wrap
                    if stat.S_ISREG(os.fstat(fd).st_mode):
                        at = float(os.read(fd, 40).split()[0])
                finally:
                    os.close(fd)
            except (OSError, ValueError, IndexError):
                at = None
        _cache = (workdir, key, at)
    if at is None or not math.isfinite(at) or time.time() - at > STALE_S:
        return None
    return at


def at_for(srv) -> "float | None":
    """When the serve ``srv`` restarts for a release, or None. A person's serve behind a people front has it from
    the front's header (personal_backend.Person.front), every other serve from its own work directory."""
    person = getattr(srv, "person", None)
    if person is not None:
        at = (person.front or {}).get("release_at")
        if type(at) not in (int, float) or not math.isfinite(at) or time.time() - at > STALE_S:
            return None
        return float(at)
    return file_at(getattr(srv, "workdir", None))


def field(srv) -> "dict | None":
    """The ``release`` field of a page's activity poll: ``{"in_s": seconds left, at least 0}``, or None."""
    at = at_for(srv)
    return None if at is None else {"in_s": max(0, int(math.ceil(at - time.time())))}


def gpu_rows(srv) -> "int | None":
    """How many runs are running or waiting at the serve's KernelBox now, from its cached queue read
    (status.py gpu_queue_status), or None when it has none at most QUEUE_FRESH_MS old: a read that nothing asked for
    lately returns the snapshot before (and starts a new one), which may be minutes old."""
    read = getattr(srv, "gpu_queue_status", None)
    try:
        q = read() if read is not None else None
    except Exception:                   # noqa: BLE001 - an unknown queue counts as one run ahead
        return None
    if not isinstance(q, dict) or q.get("pending") is True or type(q.get("age_ms")) is not int \
            or not 0 <= q["age_ms"] <= QUEUE_FRESH_MS:
        return None
    totals = q.get("totals")
    total = totals.get("total") if isinstance(totals, dict) else None
    return total if type(total) is int and total >= 0 else None


def refusal_for(srv, gpu: bool) -> "dict | None":
    """The 503 ``release_soon`` for a request that starts GPU work (``gpu``: dispatch passes gpu_ops.gpu_use less
    what a drain lets through, so a read, a collect or a cancel never meets it) while a notice stands, when it could
    not finish before the restart: (the runs at the KernelBox ahead of it + 1) x GPU_CALL_MAX_S is more than the
    seconds left plus the drain's DRAIN_MAX_S. An unknown queue counts as one run ahead. None lets it start."""
    if not gpu:
        return None
    at = at_for(srv)
    if at is None:
        return None
    left = max(0.0, at - time.time())
    ahead = gpu_rows(srv)
    ahead = 1 if ahead is None else ahead
    if (ahead + 1) * GPU_CALL_MAX_S <= left + DRAIN_MAX_S:
        return None
    return {"ok": False, "stage": "release_soon", "code": "release_soon", "retry_after_s": RETRY_AFTER_S,
            "restart_in_s": int(math.ceil(left)),
            "error": f"CUDA Explorer restarts for an update in {int(math.ceil(left))} s, and this GPU run could not "
                     "finish before then, so it was not started. Send it again after the restart."}
