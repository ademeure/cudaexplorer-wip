"""Who owns the other end of a loopback TCP socket.

The self-host supervisor and the standalone door both ask before they send a backend anything, so a
program of another user that took the backend's port gets no request and no credential. The check lives in a
module of its own, standard library only, so that a hot patch can carry it: the patch's own applier runs
kernelgod.py beside an older release's front door, which may have no such check to import
(selfhost/hotupdate.py APPLIER_FILES; docs/release/HOT_UPDATE.md, "With the patch's own applier").
"""
from __future__ import annotations

import ipaddress
import sys
from pathlib import Path


def proc_address(host: str, port: int) -> str:
    """An address as /proc/net/tcp and tcp6 print it: each 32-bit word of the address in hex, in the host's byte
    order, then the port in hex."""
    raw = ipaddress.ip_address(host).packed
    return "".join(f"{int.from_bytes(raw[i:i + 4], sys.byteorder):08X}" for i in range(0, len(raw), 4)) + f":{port:04X}"


def peer_uid(sock) -> "int | None":
    """The uid that owns the other end of ``sock``, a connected loopback TCP socket: the program that will read
    what is sent on it. None when the socket tables do not show it.

    The handshake ends before the server calls accept(), so the other end may still wait in its listener's queue.
    A kernel from 2025 on prints such a socket with the uid it copied from its listener. An older one (Ubuntu
    24.04's 6.8, for one) prints root's uid until accept() gives it a file: 0, or 65534 in a user namespace that
    does not map root. So a row with no file (inode 0) is read as the listener's on that address and port. A
    listener that closes takes its queue with it, so the queued socket can only belong to the listener the table
    shows, and a row with no file that is not queued is a closed socket that reads
    nothing."""
    me, peer = sock.getsockname()[:2], sock.getpeername()[:2]
    pairs = [(proc_address(*peer), proc_address(*me))]
    if ":" not in peer[0]:
        # a dual-stack listener's end of an IPv4 connection sits in tcp6, with both addresses IPv4-mapped
        pairs.append((proc_address("::ffff:" + peer[0], peer[1]), proc_address("::ffff:" + me[0], me[1])))
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = [row.split() for row in Path(name).read_text().splitlines()[1:]]
        except OSError:
            continue
        for theirs, ours in pairs:
            # sl, local, remote, state (0A: listening), queues, timer, retrans, uid, timeout, inode
            other = next((f for f in rows if len(f) > 9 and f[1] == theirs and f[2] == ours), None)
            if other is None:
                continue
            if other[9] != "0":                                   # it has a file: its owner is its own uid
                return int(other[7])
            wildcard = "0" * (len(theirs) - 5) + theirs[-5:]      # 0.0.0.0 or [::] on the same port
            listeners = {int(f[7]) for f in rows if len(f) > 9 and f[3] == "0A" and f[1] in (theirs, wildcard)}
            return listeners.pop() if len(listeners) == 1 else None
    return None
