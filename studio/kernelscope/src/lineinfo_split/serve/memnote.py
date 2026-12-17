"""Memory words for two replies: a worker killed by SIGKILL names the likely
memory limit with the cgroup's limit, peak and OOM count (:func:`killed_words`),
and a TOML plan evaluation reports the serve's memory and hashed fill MiB
(:func:`eval_memory`). Cheap guards for an evaluation that died at "exitcode=-9"
with no other words."""
from __future__ import annotations

import json
import os
import resource
from typing import Optional

_MIB = 1 << 20


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read(4096)
    except OSError:
        return None


def own_cgroup(cgroup_root: str, proc_cgroup: str) -> Optional[str]:
    """This process's cgroup v2 directory, or None (never the root's own files)."""
    for ln in (_read(proc_cgroup) or "").splitlines():
        if ln.startswith("0::"):
            rel = ln[3:].strip().lstrip("/")
            d = os.path.realpath(os.path.join(cgroup_root, rel))
            root = os.path.realpath(cgroup_root)
            if (d == root or d.startswith(root + os.sep)) and os.path.isdir(d):
                return d
    return None


def killed_words(exitcode, cgroup_root: str = "/sys/fs/cgroup",
                 proc_cgroup: str = "/proc/self/cgroup") -> str:
    """Extra words for a SIGKILLed (-9) worker, else "", with this serve's
    cgroup numbers when they resolve."""
    if exitcode != -9:
        return ""
    nums = []
    cg = own_cgroup(cgroup_root, proc_cgroup)
    cgroup_root = cg or os.path.join(os.devnull, "none")
    mx = (_read(os.path.join(cgroup_root, "memory.max")) or "").strip()
    if mx.isdigit():
        nums.append(f"memory.max {int(mx) // _MIB} MiB")
    pk = (_read(os.path.join(cgroup_root, "memory.peak")) or "").strip()
    if pk.isdigit():
        nums.append(f"peak {int(pk) // _MIB} MiB")
    for ln in (_read(os.path.join(cgroup_root, "memory.events")) or "").splitlines():
        k, _, v = ln.partition(" ")
        if k == "oom_kill" and v.strip().isdigit():
            nums.append(f"oom_kill {int(v)}")
    return ("; killed by SIGKILL, which is most often the memory limit (the "
            "kernel's OOM killer)" + (f": this host's cgroup {', '.join(nums)}"
                                      if nums else ""))


def peak_kib() -> int:
    """Peak RSS so far, KiB (ru_maxrss)."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _rss_mib() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / _MIB
    except (OSError, ValueError, IndexError):
        return 0.0


_ELEM_BYTES = {"f64": 8, "i64": 8, "u64": 8, "f32": 4, "i32": 4, "u32": 4,
               "f16": 2, "bf16": 2, "i16": 2, "u16": 2, "i8": 1, "u8": 1}


def eval_memory(peak_before_kib: int, resolved_path: Optional[str]) -> dict:
    """``{rss_mib, peak_mib, peak_rise_mib, fills_mib}``: memory now, its peak,
    this evaluation's rise, and the recipe-fill bytes it hashed."""
    fills = 0
    try:
        with open(resolved_path) as f:
            doc = json.load(f)
        for a in doc.get("args") or []:
            if isinstance(a, dict) and (a.get("fill_digest") or a.get("fill_sha256")) \
                    and a.get("kind") == "buffer":
                fills += int(a.get("count") or 0) * _ELEM_BYTES.get(a.get("elem"), 4)
    except (OSError, TypeError, ValueError, AttributeError):
        pass
    rss = _rss_mib()
    # ru_maxrss lags the live RSS a little: the peak is at least now
    peak = max(peak_kib(), int(rss * 1024))
    return {"rss_mib": round(rss, 1), "peak_mib": round(peak / 1024, 1),
            "peak_rise_mib": round(max(0, peak - peak_before_kib) / 1024, 1),
            "fills_mib": round(fills / _MIB, 2)}
