"""rsi_core.fdpull hands a descriptor over the connection a worker already shares with its serve."""
import multiprocessing
import os

from rsi_core import fdpull


def _worker(conn):
    # A worker may send a message of its own before it reads the descriptors of its job.
    conn.send("progress")
    count = conn.recv()
    conn.send([os.read(fdpull.recv_handle(conn), 6) for _ in range(count)])


def test_a_message_sent_first_does_not_break_the_hand_over(tmp_path):
    # multiprocessing answers each descriptor with a byte on macOS, which read that message instead.
    path = tmp_path / "held"
    path.write_bytes(b"family")
    ctx = multiprocessing.get_context("spawn")
    mine, theirs = ctx.Pipe()
    worker = ctx.Process(target=_worker, args=(theirs,))
    worker.start()
    try:
        mine.send(2)
        for _ in range(2):
            fd = os.open(path, os.O_RDONLY)
            fdpull.send_handle(mine, fd, worker.pid)
            os.close(fd)        # a descriptor in flight stays open after the sender closes its copy
        assert mine.recv() == "progress"
        assert mine.recv() == [b"family", b"family"]
    finally:
        worker.join(timeout=30)
