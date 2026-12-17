"""Run a test's HTTP server so that its teardown does not wait.

socketserver's shutdown() returns only at serve_forever's next poll, 0.5 s by default, so each server
a test stopped cost its teardown up to that long. These helpers make the loop poll every 20 ms."""
from __future__ import annotations

import functools
import threading

#: how often a test server's loop looks for a shutdown request, in seconds
POLL_S = 0.02


def poll_fast(srv):
    """Bind ``srv``'s serve_forever to POLL_S and return ``srv``, for a server that product code
    starts itself (``frontdoor.serve_in_thread(poll_fast(srv))``)."""
    srv.serve_forever = functools.partial(srv.serve_forever, poll_interval=POLL_S)
    return srv


def serve(srv) -> threading.Thread:
    """Start ``srv.serve_forever`` at POLL_S in a daemon thread and return the thread."""
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": POLL_S}, daemon=True)
    t.start()
    return t
