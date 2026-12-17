#!/usr/bin/env python3
"""Check the nvdisasm fork server where it is deployed: word decodes through it match nvdisasm run
cold, text for text, and the fork server is what answered them.

usage: python3 core/native/nvdisasm_forkserver/smoke.py [--arch ARCH] [--n N] [--service UNIT]

It decodes a fixed word set, a legal FFMA and the 32 flips of its high bits (a mix of legal and
illegal words on Blackwell), through rsi_core.nvdisasm.words and never from its store: N times
warm, through the fork server this tree built (NVFS_REQUIRE_WARM=1, so a call the fork server
cannot answer fails instead of quietly running cold), and N times cold, with NVDISASM_WARM naming a
directory that does not exist. Each round is timed on the whole set and on its legal words alone,
since a silent answer is always confirmed cold. It prints the p50 of each and exits 1 when an answer
differs or the fork server is not built here.

--service names a systemd user unit (for example kernelscope-live) and lists the fork server's
processes in its cgroup with their RSS and PSS. It then uses only a daemon that serve already runs
(NVFS_NO_SPAWN=1): one this check started would sit in the caller's own cgroup, outside the serve's
memory limit, and serve the serve's calls from there until its idle exit. With no such daemon it
fails and starts nothing. Without --service (a container) it starts what it needs.
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# This file sits in core/native/nvdisasm_forkserver/, and core/ holds rsi_core.
if os.fspath(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, os.fspath(HERE.parents[1]))

SENTINEL = bytes.fromhex("2302090a0b0000000000000000000000")   # FFMA, the daemon's own warm word


def word_set() -> list:
    ic = int.from_bytes(SENTINEL, "little")
    return [SENTINEL] + [(ic ^ (1 << b)).to_bytes(16, "little") for b in range(64, 96)]


def rounds(nvd, words, arch, n, env):
    """(answers of the first round, per-call seconds); every round must answer the same."""
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    nvd.forget(listings=False, binaries=False)   # the door reads its wrapper's env once, at first use
    try:
        first, times = None, []
        for _ in range(n):
            t0 = time.perf_counter()
            got = nvd.words(words, arch, cache=False)
            times.append(time.perf_counter() - t0)
            if first is None:
                first = got
            elif got != first:
                raise SystemExit(f"FAIL two rounds under {env} answered differently")
        return first, times
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        nvd.forget(listings=False, binaries=False)


def _ms(times) -> str:
    return f"{statistics.median(times) * 1000:.1f} ms"


def _cgroup_procs(unit: str) -> list:
    cg = subprocess.run(["systemctl", "--user", "show", "-p", "ControlGroup", "--value", unit],
                        capture_output=True, text=True, check=False).stdout.strip()
    if not cg:
        return []
    pids = []
    for procs in Path("/sys/fs/cgroup" + cg).rglob("cgroup.procs"):
        try:
            pids += [int(p) for p in procs.read_text().split()]
        except OSError:
            pass
    return pids


def _status(pid: int, key: str) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _pss_kib(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def service_report(unit: str) -> None:
    rows = []
    for pid in _cgroup_procs(unit):
        try:
            maps = Path(f"/proc/{pid}/maps").read_text()
        except OSError:
            continue
        if "/nvfs.so" in maps:
            rows.append((pid, _status(pid, "PPid"), _status(pid, "VmRSS"), _pss_kib(pid)))
    pids = {r[0] for r in rows}
    daemons = [r for r in rows if r[1] not in pids]
    print(f"{unit}: {len(daemons)} fork-server daemon(s), {len(rows) - len(daemons)} worker(s)")
    for pid, ppid, rss, pss in rows:
        role = "daemon" if pid in {d[0] for d in daemons} else f"worker of {ppid}"
        print(f"  pid {pid} {role}: RSS {rss / 1024:.1f} MiB, PSS {pss / 1024:.1f} MiB")
    if rows:
        print(f"  total: RSS {sum(r[2] for r in rows) / 1024:.1f} MiB, "
              f"PSS {sum(r[3] for r in rows) / 1024:.1f} MiB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", default="sm_103a")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--service", default="")
    a = ap.parse_args()
    from rsi_core import nvdisasm as nvd

    d = nvd.forkserver_dir()
    print(f"fork server dir: {d}")
    for name in ("nvfs.so", "nvdisasm_warm"):
        p = Path(d or "/nonexistent") / name
        print(f"  {name}: {'present' if p.is_file() else 'MISSING'}")
    binp = nvd.path()
    print(f"nvdisasm: {binp}")
    if nvd.forkserver_wrapper_and_env(binp) is None:
        print("FAIL the fork server is not built from its current sources here, so decodes run cold")
        return 1
    words = word_set()
    cold_env = {"NVDISASM_WARM": str(HERE / "missing-on-purpose"), "NVFS_REQUIRE_WARM": "0"}
    warm_env = {"NVFS_REQUIRE_WARM": "1", "NVFS_NO_SPAWN": "1" if a.service else "0"}
    want, cold_t = rounds(nvd, words, a.arch, a.n, cold_env)
    legal = [w for w, t in zip(words, want) if t is not None]
    want_l, cold_l = rounds(nvd, legal, a.arch, a.n, cold_env)
    try:
        got, warm_t = rounds(nvd, words, a.arch, a.n, warm_env)
        got_l, warm_l = rounds(nvd, legal, a.arch, a.n, warm_env)
    except nvd.Error as e:
        if a.service:
            print(f"FAIL no running fork-server daemon answered for {a.arch} in this tree's key (none, or "
                  f"one that did not reply); --service never starts one, so nothing was started "
                  f"({str(e).splitlines()[0][:160]})")
            service_report(a.service)
        else:
            print(f"FAIL the fork server did not answer: {str(e).splitlines()[0][:200]}")
        return 1
    same = got == want and got_l == want_l
    print(f"{len(words)} words ({len(legal)} legal) on {a.arch}, {a.n} rounds each")
    print(f"  all words:   warm p50 {_ms(warm_t)}, cold p50 {_ms(cold_t)}")
    print(f"  legal words: warm p50 {_ms(warm_l)}, cold p50 {_ms(cold_l)}")
    print("  answers:", "identical" if same else "DIFFER")
    if not same:
        for w, x, y in zip(words, want, got):
            if x != y:
                print(f"    {w.hex()}: cold {x!r} warm {y!r}")
    if a.service:
        service_report(a.service)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
