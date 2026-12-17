"""Start a Python child that on Linux dies with the thread that starts it, from a process that may have other threads.

Such a child used to be started with a ``preexec_fn`` that tied it. With one, subprocess forks and runs Python in the
copy before the exec: the ``after_in_child`` hooks of ``os.register_at_fork``, then the function itself. A lock that
another thread held at the fork stays held there for good, and the parent's thread waits for the exec inside ``Popen``,
whose timeout has not begun. Here subprocess starts a bare interpreter with no ``preexec_fn``, so no Python and
no such hook runs in a copy of this process. The bare interpreter, a process of its own with one thread, ties itself and
execs the command in its place, so its pid, its session and the descriptors it was passed are the command's."""
from __future__ import annotations

import os
import sys
from typing import List

from rsi_core import proc as _proc

#: run as ``python -S -P -c _START <parent> <nice> <cgroup> <command>...``: no site packages, and no current directory
#: put before the PYTHONPATH, which is the command's own. The cgroup comes first, and the write names no pid (0 is the
#: writer). The tie comes before the look at the parent: a parent that died before the tie is gone at the look, and one
#: that dies later kills this one.
# Uses _proc.PR_SET_PDEATHSIG rather than importing rsi_core inside _START because python -S -P omits site-packages.
_START = f"""\
import os, sys
parent, nice, cgroup, *command = sys.argv[1:]
if cgroup:
    fd = os.open(os.path.join(cgroup, "cgroup.procs"), os.O_WRONLY)
    os.write(fd, b"0")
    os.close(fd)
if nice != "0":
    os.nice(int(nice))
if sys.platform == "linux":                 # elsewhere there is no such tie, and the nice still holds
    import ctypes, signal
    if ctypes.CDLL(None, use_errno=True).prctl({_proc.PR_SET_PDEATHSIG}, signal.SIGKILL, 0, 0, 0) != 0:     # PR_SET_PDEATHSIG
        sys.exit("tied_start: the kernel refused the tie to the process that started this one: "
                 + os.strerror(ctypes.get_errno()))
    if os.getppid() != int(parent):
        sys.exit("tied_start: the process that started this one is gone")
os.execv(command[0], command)
"""


def argv(args: List[str], *, nice: int = 0, cgroup: str = "") -> List[str]:
    """The command that runs ``python ARGS`` tied to this process. On Linux the kernel kills it when the thread that
    started it ends, so that thread waits for it, and it never begins once this process is gone or where the kernel
    refuses the tie (it exits 1 and says so). ``nice`` is added to its niceness, and with ``cgroup`` (a cgroup's folder)
    it moves there first, so its memory and the files it is first to read are charged there."""
    return [sys.executable, "-S", "-P", "-c", _START, str(os.getpid()), str(nice), cgroup, sys.executable, *args]
