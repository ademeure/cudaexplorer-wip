"""A follow job's helper process: page a run's volume returns into its snapshot.

    python -P -m lineinfo_split.serve.returns_pager < spec.json

A run whose batch came back while its kernel's write lane or a capacity slot was busy has its volume returns paged
into its snapshot before it waits for them, because KernelBox deletes a return KBOX_RETURNS_TTL_S (300 s) after
writing it (serve/run_follow.py:_page_aside). Paging decodes and hashes every byte, about 1.65 ms of CPU a MiB
holding the GIL (fourth review), so it runs here, in a process of its own, and the serve only waits for it.

The spec on stdin is JSON: ``boundary`` (the KernelBox boundary's name, or null for the default), ``client`` (the
user client id and weight the run's calls go as, rsi_core.mcp.user_client), ``deadline_s`` (how long the helper may
page, run_follow.PAGE_ASIDE_S), ``parent`` (the serve's PID) and ``blobs``, a list of ``[returns/ name, sha256, bytes,
file]``. Each return is paged to its file a chunk at a time (kbox_client.fetch_blob_to, which renames the file into
place only once it is whole and hashes right), then deleted at KernelBox. The helper prints ``kept <name>`` and
``deleted <name>`` as each step ends, and goes on past a return that fails, which stays at KernelBox for the finish
to page.

The serve kills the helper by its PID when the run is cancelled. The helper ends itself once ``deadline_s`` has
passed (SIGALRM's default action), since past the returns' TTL there is nothing left to keep, and it dies with the
serve: PR_SET_PDEATHSIG kills it when the serve thread that started it ends, and that thread waits for the helper,
so only the serve's death ends it first. So a serve killed while its helper pages leaves no orphan writing into a
snapshot (fifth review, ruling Y).
"""
from __future__ import annotations

import json
import os
import signal
import sys


def page(spec: dict, out=None) -> None:
    from rsi_core import mcp as _mcp
    from lineinfo_split import kbox_client
    out = out or sys.stdout
    client, weight = spec.get("client") or ("", None)
    with _mcp.using(spec.get("boundary")), _mcp.user_client(client or "", weight):
        for blob, sha256, _nbytes, dest in spec.get("blobs") or ():
            try:
                got = kbox_client.fetch_blob_to(blob, dest, sha256=sha256)
                print("kept", blob, file=out, flush=True)
                kbox_client.delete_blob(blob, got)
                print("deleted", blob, file=out, flush=True)
            except Exception as e:              # noqa: BLE001 - left at KernelBox, where the finish pages it
                print("failed", blob, type(e).__name__, file=out, flush=True)


def _tie_to_parent() -> None:
    """Be killed when the serve that started the helper dies (PR_SET_PDEATHSIG)."""
    from rsi_core import proc
    try:
        proc.set_pdeathsig(signal.SIGKILL)
    except OSError:
        sys.exit("returns_pager: PR_SET_PDEATHSIG was refused")


def main() -> None:
    _tie_to_parent()
    spec = json.load(sys.stdin)
    if os.getppid() != spec.get("parent"):
        sys.exit("returns_pager: the serve that started it is gone")     # before the tie: nothing is paged
    deadline = spec.get("deadline_s")
    if deadline:
        signal.setitimer(signal.ITIMER_REAL, float(deadline))
    page(spec)


if __name__ == "__main__":
    main()
