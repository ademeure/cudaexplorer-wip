"""Run the offline producer without leaving a writer after its installer dies."""
import ctypes
import os
import signal
import sys


def main():
    parent = int(sys.argv[1])
    libc = ctypes.CDLL(None, use_errno=True)
    # Arm this only after exec, while this process is single threaded. A preexec
    # callback in the installer could inherit a lock held by one of its threads.
    if parent <= 0 or libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        return 127
    from ..cli import main as cli_main
    return cli_main(sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
