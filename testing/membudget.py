"""Memory admission for the tier runner: how much memory a run may use, and how much each leg holds.

A run's budget is KG_MEM_MAX_GB when set, else the memory this machine (or the cgroup this run sits in) has
available when the run starts, less a reserve (KG_MEM_RESERVE_GB, default 10% of the machine's memory and at
least 2 GB) so the machine stays usable. tier.py charges each leg its estimate (workers x the unit's
gb_per_worker, at least its gb_leg_min) and starts a leg only while the charges fit the budget. While a leg
runs, the runner samples the resident memory of its process group, so the end of a run can compare each leg's
peak with its estimate.

Works on Linux (/proc and cgroup v2) and macOS (sysctl and vm_stat). Other runs on the same machine are seen
only through the available memory the budget starts from."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

GB = 1024 ** 3


def _meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, rest = line.partition(":")
        out[name] = int(rest.split()[0]) * 1024
    return out


def cgroup_limit_gb(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """The memory this process's cgroup v2 may still take (memory.max less memory.current), or None."""
    try:
        rel = next(line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                   if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    group = root / rel.lstrip("/")
    best = None
    for d in (group, *group.parents):        # the tightest limit on the way up
        if not str(d).startswith(str(root)):
            break
        try:
            limit = (d / "memory.max").read_text().strip()
            used = int((d / "memory.current").read_text())
        except (OSError, ValueError):
            continue
        if limit != "max":
            free = (int(limit) - used) / GB
            best = free if best is None else min(best, free)
    return best


def total_gb() -> float:
    if sys.platform == "darwin":
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                  timeout=10).stdout) / GB
    return _meminfo()["MemTotal"] / GB


def available_gb() -> float:
    """Memory a new process can take without swapping: MemAvailable (and the cgroup's room) on Linux; free,
    inactive, purgeable and speculative pages on macOS."""
    if sys.platform == "darwin":
        text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        page = int(re.search(r"page size of (\d+)", text).group(1))
        pages = {m.group(1): int(m.group(2)) for m in re.finditer(r'^"?Pages ([\w ]+?)"?:\s+(\d+)', text, re.M)}
        free = sum(pages.get(k, 0) for k in ("free", "inactive", "purgeable", "speculative"))
        return free * page / GB
    avail = _meminfo()["MemAvailable"] / GB
    group = cgroup_limit_gb()
    return avail if group is None else min(avail, group)


def reserve_gb(total: float) -> float:
    if os.environ.get("KG_MEM_RESERVE_GB"):
        return float(os.environ["KG_MEM_RESERVE_GB"])
    return max(2.0, 0.1 * total)


def budget_gb() -> float:
    """The memory one run may charge its legs: KG_MEM_MAX_GB, else what is available less the reserve."""
    if os.environ.get("KG_MEM_MAX_GB"):
        return float(os.environ["KG_MEM_MAX_GB"])
    return max(1.0, available_gb() - reserve_gb(total_gb()))


def group_rss_gb() -> dict[int, float]:
    """{process group id: resident GB of its processes}, from one `ps` call (works on Linux and macOS)."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    groups: dict[int, float] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            groups[int(parts[0])] = groups.get(int(parts[0]), 0.0) + int(parts[1]) * 1024 / GB
    return groups


def leg_charge_gb(workers: int, gb_per_worker: float, gb_leg_min: float) -> float:
    """What a leg is charged against the budget: its workers' memory, and never less than its floor."""
    return max(workers * gb_per_worker, gb_leg_min)


def workers_that_fit(budget: float, gb_per_worker: float, cap: int) -> int:
    """The most workers, up to ``cap``, whose memory fits ``budget``; at least one."""
    return max(1, min(cap, int(budget // gb_per_worker) if gb_per_worker > 0 else cap))
