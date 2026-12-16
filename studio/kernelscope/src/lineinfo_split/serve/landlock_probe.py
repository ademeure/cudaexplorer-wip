"""Which Landlock ABI this host's kernel has, and whether personal retention may serve here.

Run it on any host before starting a personal front, with nothing but the system Python:

    python3 studio/kernelscope/src/lineinfo_split/serve/landlock_probe.py

It prints the kernel, its Landlock ABI, which guard of a person's serve each ABI step carries, and
a last line that says whether ``serve --retention personal`` would start. It exits 0 when it would
and 1 when it would refuse, so a script can use it as a check.

A person's serve needs ABI 6 (:data:`PERSONAL_ABI`). ABI 3 confines its file writes, including
truncation (toolbox.py:confine_workspace), and its file reads (personal_backend.py:confine_reads).
ABI 4 limits TCP bind and connect by port, and ABI 6 keeps signals and abstract UNIX sockets inside
the person's own processes (personal_backend.py:confine_reach). Below ABI 6 one person's serve could
stop another's with a signal, or reach the front's loopback port, where a request counts as the
owner's, so the front refuses to start and names this module's reason
(serve/people.py:check_people_policy). There is no degraded mode.

This file imports only the standard library, so it runs from a release tree or a checkout without
the studio's virtual environment.
"""
from __future__ import annotations

import os
import platform
import sys

if __package__:
    from ..landlock import abi
else:
    # The supported system-Python entry point has no installed package, even with -I. Load
    # the stdlib-only query from this tree without importing the studio or changing sys.path.
    import runpy
    abi = runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "landlock.py"))["abi"]

#: The Landlock ABI a person's serve needs: ABI 6 adds the signal and abstract-socket scopes, and
#: it includes ABI 4's TCP rules and ABI 3's truncation right.
PERSONAL_ABI = 6

#: What each ABI step gives a person's serve, for the printout.
STEPS = (
    (1, "file reads and writes limited to named directories"),
    (3, "file truncation governed too, so a person's serve cannot shorten files outside its home"),
    (4, "TCP bind and connect limited to named ports (the KernelBox boundaries)"),
    (6, "signals and abstract UNIX sockets limited to the person's own processes"),
)


def personal_refusal(found: int) -> str | None:
    """The named reason a personal front refuses to start on a kernel with Landlock ABI ``found``,
    or None when it may start. A person's serve also needs x86_64, the one arch whose system call
    numbers its filter knows (personal_backend.py:syscall_filter)."""
    if platform.machine() != "x86_64":
        return (f"personal_arch_unsupported: personal retention's system call filter knows only "
                f"x86_64, and this host is {platform.machine()}")
    if found >= PERSONAL_ABI:
        return None
    return (f"personal_landlock_unavailable: personal retention needs Landlock ABI {PERSONAL_ABI} "
            f"(TCP rules from ABI 4, signal and abstract-socket scopes from ABI 6), and this kernel "
            f"has {found or 'no Landlock'}")


def _read(path: str) -> str:
    try:
        with open(path) as stream:
            return stream.read().strip()
    except OSError:
        return "unknown"


def main() -> int:
    found = abi()
    print(f"host: {platform.node()}, kernel {platform.release()} ({platform.machine()})")
    print(f"landlock abi: {found}")
    for step, what in STEPS:
        print(f"  abi {step}: {'yes' if found >= step else 'NO '}  {what}")
    print(f"yama ptrace_scope: {_read('/proc/sys/kernel/yama/ptrace_scope')}")
    refusal = personal_refusal(found)
    print("personal retention: " + ("can start" if refusal is None else "refuses, " + refusal))
    return 0 if refusal is None else 1


if __name__ == "__main__":
    sys.exit(main())
