"""An item's GPU-active time (docs/BATCH_ENVELOPE_TIMING.md, gpu_active_s): kernel execution plus
launch latency, about 10 us a launch more than the kernels alone on an L4.

The worker times every foreground launch and timing window and reports the total since its last
report in replies the session reads anyway: a synchronous RUN's reply float, and four more bytes
after a SYNC or a synchronous END_TIMING (WORKER_FLAG_KERNEL_TIME). Each connection starts the
worker's count at 0. The session adds the reports up in its KernelTime, and an item takes the
difference between two marks (gpu_active_mark). A mark sends nothing: while the worker may hold
time it has not reported, the mark is None, and so is the item's time. A phased run times its
kernels itself and adds them here.

KBOX_TIME_SPLIT=0 turns the whole time split off (ENV_VARS.md): no session asks the worker for
its kernel time, so the worker records no event pairs and sends no report, and neither the items
nor the envelopes carry the split's fields. The router and the GPU containers both read it here.
"""
from __future__ import annotations

import math
import os

#: KBOX_TIME_SPLIT, read once: on unless it is "0".
TIME_SPLIT_ON = os.environ.get("KBOX_TIME_SPLIT", "1").strip() != "0"


def new_kernel_time() -> KernelTime | None:
    """A new session's count, or None with KBOX_TIME_SPLIT=0."""
    return KernelTime() if TIME_SPLIT_ON else None


class KernelTime:
    """A session's running count of the GPU-active time (kernel execution plus launch latency)
    its worker reported."""

    def __init__(self):
        self.ms = 0.0               # what the reports said (count_kernel_report)
        self.untimed = 0            # reports that said a launch or window could not be timed
        self.phased_ms = 0.0        # phased runs' own GPU time (count_phased_gpu_ms)
        self.unreported = False     # the worker may hold time it has not reported yet
        self.window_open = False    # a START_TIMING window is open
        self.window_queued = False  # the last START_TIMING or END_TIMING is not sent yet


def _count(session) -> KernelTime | None:
    kt = getattr(session, "_kernel_time", None)
    return kt if isinstance(kt, KernelTime) else None       # None: a stand-in keeps no count


def count_kernel_report(session, report) -> None:
    """Add a reply's report: the worker's kernel ms since its last report, or a negative number
    when it could not time a launch or window in that time. The worker holds nothing more then."""
    kt = _count(session)
    if kt is None:
        return
    if math.isfinite(report) and report >= 0:
        kt.ms += report
    else:
        kt.untimed += 1
    kt.unreported = False


def note_unreported(session) -> None:
    """The worker may now hold kernel time it has not reported: a queued launch, or a window
    closed without a sync."""
    kt = _count(session)
    if kt is not None:
        kt.unreported = True


def note_window(session, is_open: bool) -> None:
    """A START_TIMING or END_TIMING, queued until the next flush."""
    kt = _count(session)
    if kt is not None:
        kt.window_open = is_open
        kt.window_queued = True


def note_queue_emptied(session) -> None:
    """The queue went out (flush), or was dropped with the connection."""
    kt = _count(session)
    if kt is not None:
        kt.window_queued = False


def note_new_connection(session) -> None:
    """A new connection to the worker, which starts its count at 0 with no window open: what the
    worker held for the last connection is gone, so a mark taken before it can no longer give a
    number. Requests still queued go out on the new connection: a queued launch keeps the worker
    holding time, and a queued START_TIMING opens its window there, so the marks stay None until
    a report or an END_TIMING. A window opened on the last connection is gone with it."""
    kt = _count(session)
    if kt is None or not (kt.unreported or kt.window_open):
        return
    kt.untimed += 1
    kt.unreported = kt.unreported and bool(getattr(session, "_recv_queue", None))
    kt.window_open = kt.window_open and kt.window_queued


def count_phased_gpu_ms(session, gpu_ms) -> None:
    """Add a phased run's measured GPU time."""
    kt = _count(session)
    if (kt is not None and isinstance(gpu_ms, (int, float)) and math.isfinite(gpu_ms)
            and gpu_ms > 0):
        kt.phased_ms += float(gpu_ms)


def gpu_active_mark(session) -> tuple | None:
    """The kernel time reported so far: (ms, untimed reports, phased ms), or None when it is not
    known now: a stand-in session that keeps no count, a session on more than one GPU (the
    worker's events see GPU 0's stream only), or a worker that may hold time it has not reported
    (a queued launch or an open window, an earlier item's say). It sends nothing, so it can
    neither fail nor wait."""
    kt = _count(session)
    if (kt is None or getattr(session, "gpu_count", 1) != 1 or kt.unreported
            or kt.window_open):
        return None
    return kt.ms, kt.untimed, kt.phased_ms


def gpu_active_between(start, end) -> float | None:
    """Seconds of kernel time between two marks, or None when unknown: a mark is missing, or the
    worker could not time a launch or window in between."""
    if start is None or end is None or start[1] != end[1]:
        return None
    ms = (end[0] - start[0]) + (end[2] - start[2])
    return round(ms / 1e3, 6) if ms >= 0 else None


def gpu_active_since(session, mark) -> float | None:
    """Seconds of kernel time since ``mark`` (gpu_active_mark), or None when unknown."""
    return gpu_active_between(mark, gpu_active_mark(session))
