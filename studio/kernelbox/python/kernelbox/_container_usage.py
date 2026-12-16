"""What a Modal container has used so far, for the cost log (docs/USAGE_LOG.md).

Modal bills each container's CPU and memory every second at the larger of what it requested and
what it uses, so the log records the use: the CPU-seconds of the whole container since it started,
and the memory it holds now. Both come from the container's cgroup when it has one, which counts a
page shared by several processes once, as Modal's own metering does. Without a cgroup they are
summed over /proc, which inside a Modal container lists only the container's own processes, and
then a shared page counts once per process that maps it (``mem_src: "proc"`` says so). Outside a
Modal container, /proc and the cgroup are the host's, so ``container_usage`` returns nothing there.

Stdlib only, because the GPU image imports it."""
from __future__ import annotations

import os

_TICKS = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
#: cgroup v2's files, then v1's: (CPU file, its unit in seconds, memory file)
_CGROUPS = (("/sys/fs/cgroup/cpu.stat", 1e-6, "/sys/fs/cgroup/memory.current"),
            ("/sys/fs/cgroup/cpuacct/cpuacct.usage", 1e-9,
             "/sys/fs/cgroup/memory/memory.usage_in_bytes"))


def task_id() -> str | None:
    """This Modal container's id (MODAL_TASK_ID), or None outside Modal. The router's cost log
    names its files after it, and reads it here because only settings and auth read the
    environment inside the mcp package."""
    return os.environ.get("MODAL_TASK_ID") or None


def in_modal_container() -> bool:
    return task_id() is not None


def proc_usage(root: str = "/proc") -> dict:
    """``{"cpu_total_s", "mem_gib", "mem_src": "proc"}`` summed over every process under ``root``:
    user and system time, with the time of children already reaped (so a process that ended still
    counts, through its parent), and resident memory. Empty when ``root`` cannot be read."""
    ticks = pages = 0
    seen = False
    try:
        names = os.listdir(root)
    except OSError:
        return {}
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(root, name, "stat"), "rb") as f:
                data = f.read()
        except OSError:
            continue                       # the process ended while we listed
        # the command (field 2) may hold spaces and parentheses
        fields = data[data.rfind(b")") + 2:].split()
        try:
            # utime, stime, cutime, cstime are fields 14 to 17; rss (pages) is field 24
            ticks += sum(int(x) for x in fields[11:15])
            pages += int(fields[21])
        except (IndexError, ValueError):
            continue
        seen = True
    if not seen:
        return {}
    return {"cpu_total_s": round(ticks / _TICKS, 2),
            "mem_gib": round(pages * _PAGE / 2**30, 3), "mem_src": "proc"}


def cgroup_usage(cgroups=_CGROUPS) -> dict:
    """``{"cpu_total_s", "mem_gib", "mem_src": "cgroup"}`` from the first cgroup layout whose
    files read, or ``{}``."""
    for cpu_file, unit, mem_file in cgroups:
        try:
            with open(cpu_file) as f:
                text = f.read()
            with open(mem_file) as f:
                mem = int(f.read().split()[0])
            if cpu_file.endswith("cpu.stat"):
                cpu = next(int(ln.split()[1]) for ln in text.splitlines()
                           if ln.startswith("usage_usec "))
            else:
                cpu = int(text.split()[0])
        except (OSError, ValueError, IndexError, StopIteration):
            continue
        return {"cpu_total_s": round(cpu * unit, 2), "mem_gib": round(mem / 2**30, 3),
                "mem_src": "cgroup"}
    return {}


def container_usage() -> dict:
    """This Modal container's use so far (its cgroup, else ``proc_usage``), or ``{}`` outside a
    Modal container."""
    if not in_modal_container():
        return {}
    return cgroup_usage() or proc_usage()
