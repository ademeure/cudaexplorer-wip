"""rsi_core.pidfd calls pidfd_open and pidfd_send_signal itself where Python was built without them, as uv's
managed CPython for Linux is, so the serve's warm parent (serve/zygote.py) runs under `uv run local.py` too, and
still says no where the kernel lacks them."""
import errno
import os
import signal
import subprocess
import sys

import pytest

from rsi_core import pidfd

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="pidfds are Linux's")


@pytest.fixture
def no_python_pidfd(monkeypatch):
    """This Python as uv's managed one is: without os.pidfd_open and signal.pidfd_send_signal."""
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    monkeypatch.setattr(pidfd, "_AVAILABLE", [])


@linux
def test_a_python_without_pidfd_calls_still_pins_and_signals_a_process(no_python_pidfd):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert pidfd.available()
        handle = pidfd.PidFd(child.pid)
        assert not handle.poll_exit(0.0)
        handle.send_signal(signal.SIGKILL)
        assert handle.poll_exit(10.0, strict=True)
        handle.close()
    finally:
        child.kill()
        child.wait()


@linux
def test_a_kernel_without_pidfds_is_still_refused(no_python_pidfd, monkeypatch):
    def enosys(number, *args):
        raise OSError(errno.ENOSYS, "Function not implemented")
    monkeypatch.setattr(pidfd, "_call", enosys)
    assert not pidfd.available()
    with pytest.raises(OSError) as e:
        pidfd.PidFd(os.getpid())
    assert e.value.errno == errno.ENOSYS


def _probe_with(monkeypatch, opens, signals):
    """available() over stand-in system calls: ``opens`` and ``signals`` are the errnos each call raises in turn
    (None: it succeeds)."""
    monkeypatch.setattr(pidfd, "_AVAILABLE", [])

    def fake_open(pid, flags=0):
        e = opens.pop(0)
        if e is not None:
            raise OSError(e, os.strerror(e))
        return os.open(os.devnull, os.O_RDONLY)

    def fake_signal(fd, sig):
        e = signals.pop(0)
        if e is not None:
            raise OSError(e, os.strerror(e))
    monkeypatch.setattr(pidfd, "pidfd_open", fake_open)
    monkeypatch.setattr(pidfd, "pidfd_send_signal", fake_signal)


def test_a_probe_out_of_descriptors_is_asked_again(monkeypatch):
    """An EMFILE at the first probe must not turn the warm parent off for the process's life."""
    _probe_with(monkeypatch, [errno.EMFILE, None], [None])
    assert not pidfd.available()
    assert pidfd.available()


def test_a_refused_signal_means_no_pidfds(monkeypatch):
    """An open that worked is not taken for pidfds that work when the signal call is refused."""
    _probe_with(monkeypatch, [None], [errno.ENOSYS])
    assert not pidfd.available()
