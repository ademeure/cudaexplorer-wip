#!/usr/bin/env python3
"""What one KernelScope operation costs on a scratch serve: the wait, the serve's CPU and its memory.

    op_costs.py --config CONFIG.json --run DIR [--lock-fd N]
    op_costs.py --sweep          (for the caller's exit trap: see sweep())

It starts a scratch serve per round (the config's argv and environment), makes the round's operations one at a
time over the serve's loopback API, and writes one JSON line per event to DIR/records.jsonl. DIR must not exist,
so a run never overwrites another's evidence. It changes nothing in the serve: it starts it, sends it requests and reads counters. --lock-fd names an open
descriptor of the caller's lane lock, which every serve process inherits, so the lock stays held while the
caller, this script or a serve lives. The serve's zygote and lane workers do not hold it (the zygote is a
multiprocessing spawn child, which gets only its own pipes, and its workers call setsid), so after all three have
gone only boxrun's end-of-command kill of its scope clears them.

Where each number comes from:

- **wall_ms**: the request as this client saw it, from the send to the whole reply (time.monotonic).
- **cpu_reply_ms**, **cpu_idle_ms**: the CPU of the cgroup this script runs in (cpu.stat usage_usec) less this
  script's own (getrusage RUSAGE_SELF, all its threads) and, in a page round, its browser's (the Playwright
  driver's tree, /proc/<pid>/stat in clock ticks: client_cpu_us), from the send to the reply, and from the send
  until the serve is idle. Run this script as the only command of one boxrun scope, so that cgroup holds the
  serve, its lane workers, the zygote, every tool child they start and the browser, and nothing else. A tick is
  10 ms, and each of the four fields is cut to a tick, so a page round's figures carry up to about 40 ms of rounding
  per browser process; `client_cpu_ms` says what the browser and this script took, and `client_cpu_not_judged` that a
  browser process could not be read. Idle is under IDLE_MS_PER_S of
  CPU for IDLE_S, and also under IDLE_IO_BYTES_PER_S of disk IO when the cgroup has an io.stat (`idle_io_judged`
  says whether it had); `idle_reached` false means the second figure runs to the wait's cap instead. Up to about
  half a second of a quiet serve's own CPU is in the second figure. The CPU of background work that runs during
  the operation, such as a start-up warm-up, is in these figures too, so each record gives `cpu_before_ms_per_s`,
  the cgroup's rate over the PRE_S just before the send, and `since_ready_s`.
- **memory**: `peak_bytes` is the cgroup's memory.peak since the send (written "reset" on an open descriptor,
  Linux 6.12 and later; null with `peak_not_judged` when that fails). It counts everything the cgroup holds, the
  standing serve and its page cache included, so `mem_before` and `mem_after` give memory.current, memory.stat's
  anon and file, and memory.events' max and oom_kill on each side. A sampler reads /proc/<pid>/status of every
  process in the cgroup but this script's chain every SAMPLE_S during the operation and keeps each one's largest
  VmRSS and RssAnon and its parent, so a process that exits before the end is still counted; once idle each live
  one gets its Pss and private bytes (smaps_rollup's Private_Clean plus Private_Dirty). A forked worker's VmRSS
  and RssAnon count the pages it shares with the zygote, so `private` is the figure for what it holds alone, read
  once idle, not a peak. In a page round the cgroup's figures (`peak_bytes`, `mem_before`, `mem_after`) count the
  browser too, while the sampled processes, the worker, `serve_pss_bytes` and `serve_private_bytes` (the serve's
  whole tree once idle; `serve_pss_not_judged` when a live one's smaps_rollup could not be read) leave it out, and
  `client_rss_bytes` adds up the browser's processes' VmRSS. `browser_in_serve` names any browser process seen
  among the serve's, which leaves that record's figures out of the summary.
- **worker**: the new Python process whose parent is the zygote (`forked` true) or the serve (`forked` false,
  spawned), the largest by sampled VmRSS when there are several: a new kernel's lane worker for a kernel_new.
- **zygote**: `zygote_before` (at the send) and `zygote_after` (once idle) say what the serve's own log says:
  the zygote's pid once it printed "warm in", and the archs it said did not warm.
- **stages**: every step of the reply's `timings.rollup` (ms), plus `server`.

Each record carries the box's load (/proc/loadavg, /proc/pressure/cpu and io avg10), because other work on the machine moves the timings.

The serve's environment is this script's own, less the names a self-hosted serve's supervisor drops
(DROPPED_PREFIXES and DROPPED_NAMES below), plus the config's "env" and then the round's. So a SASS_SCHED_DATA or KBOX_MCP_OFFLINE that the caller exports never reaches
the serve, which then uses the live defaults: the shared scheduler folder ~/stall_data and the configured KernelBox
boundary, which can be a billed one. run() therefore refuses, before any
serve starts, a round whose config and round env set neither SASS_SCHED_DATA nor KBOX_MCP_OFFLINE, unless the
config says "live_defaults": true. Each round prints its serve's scheduler folder and boundary as it starts
(serve_setup). Nothing else here prints an environment value.

The run stops (exit 3, with a line that says why) before its next operation when the config's stop file
exists, when the cgroup's memory.events reaches MAX_EVENTS_STOP "max" events or cannot be read, when a delete
cannot be verified, when a stopped serve leaves processes behind or the cgroup's processes cannot be read, when
a warm-up round did not make every kernel_new ok, or when less than FINISH_S is left of the config's
`deadline_s` (every wait is also cut to what is left of it). A TERM inside a round stops the serve with a fast stop
and exits 143, except when a page round has not ended TERM_EXIT_S after it: its watchdog then exits it with 143
and leaves the serve to the caller's sweep (on_term). Either way the caller's exit trap removes the temp folder only
once its sweep finds the cgroup empty. Exit 0 means every round ran; each record says whether its operation was ok.
Once its arguments are read, and before a run or a sweep starts, main() exits 2 with a NOT STARTED line when
rsi_core.pidreclaim.sees_all_processes() is false, because this harness finds its processes by pid.

The config (JSON):

    {"serve_argv": ["/path/to/venv/bin/python", "-m", "lineinfo_split.cli", "serve", "--host", "127.0.0.1",
                    "--port", "0"],
     "serve_cwd": "/path/to/studio/kernelscope", "stop_file": "/path/STOP",
     "env": {"SASS_SCHED_DATA": "/scratch/sched", "KBOX_MCP_OFFLINE": "1"}, "deadline_s": 1500,
     "rounds": [{"tag": "g1", "cond": "g35", "warmup": false, "args": ["--arch", "sm_120a"], "env": {},
                 "first_after_s": 35, "ops": [...]}, ...]}

Each round starts a fresh serve with its own data and work folders under DIR and its args added to serve_argv,
waits `first_after_s` after the serve first answers GET /api/status (or, when it is "idle", until the cgroup is
idle; if it never is, the round's `cond` gets "-busy" added), makes its ops in order, and stops the serve. A
round is not started with less than ROUND_BUDGET_S left of the deadline. `cond` names the round's condition for
the summary, and a `warmup` round is left out of it. An op is {"label": ..., "op": "kernel_new", "body": {...}}
for POST /api/<op>, {"label": ..., "get": "api/subjects"} for a GET, or {"label": ..., "delete": "NAME"} for
kernel_delete as the release's person smoke makes it. In a body or a name, "{tag}" is replaced by the round's
tag, and a "source_file" key is replaced by "source" holding that file's text, with "source_suffix" appended.

A round with "page": true opens a headless Chromium on its serve once the serve is ready (page_costs.py, loaded
by its path beside this file, with Playwright), and an op {"label": ..., "page": "open", "args": {"file": ...}}
is that page action: its untimed setup first (Page.prepare, outside any measurement), then the action itself,
measured like a request. Its `wall_ms` is the page's own, from the action to its painted result, and its CPU
leaves the browser's out. The browser's own processes are not the serve's, so the memory sampler, the worker
pick and a serve's stop leave them out too; the caller's sweep ends any left at the end. {"label": ...,
"close_page": true} closes the round's browser, so the operations after it run with no page beside them, and
{"label": ..., "gone": "NAME"} checks, unmeasured, that a page action's delete left no kernel NAME (a "check"
record).
"""
from __future__ import annotations

import argparse
import functools
import http.client
import importlib.util
import json
import os
import re
import resource
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

#: idle: under IDLE_MS_PER_S of CPU (and IDLE_IO_BYTES_PER_S of disk IO where io.stat exists) for IDLE_S, polled
#: every POLL_S, for at most IDLE_MAX_S
IDLE_MS_PER_S = 100.0
IDLE_IO_BYTES_PER_S = 2 << 20
IDLE_S = 5.0
POLL_S = 0.5
IDLE_MAX_S = 60.0
#: the cgroup's CPU rate over this many seconds just before each send is recorded (`cpu_before_ms_per_s`)
PRE_S = 1.0
#: the memory sampler's period during an operation (its reads are this script's CPU, which the figures leave out)
SAMPLE_S = 0.5
#: a round is not started with less than this left of the deadline, and an operation not with less than FINISH_S,
#: which is what a serve's stop and the summary may take
ROUND_BUDGET_S = 360.0
FINISH_S = 120.0
#: how long a serve may take to print its port line and then to answer GET /api/status
START_MAX_S = 300.0
#: how long a serve may take to exit after a TERM, and its processes to leave the cgroup after that
STOP_MAX_S = 45.0
LEAVE_MAX_S = 30.0
#: one operation's longest wait for its reply; a delete's retries
OP_TIMEOUT_S = 300.0
DELETE_MAX_S = 120.0
#: the time an operation is given beyond FINISH_S before it may start, so the deadline's cap does not cut a
#: normal one short (a kernel_new of the saxpy demo takes 8 to 16 s and its idle wait up to IDLE_MAX_S)
OP_BUDGET_S = {"kernel_new": 120.0}
OP_BUDGET_DEFAULT_S = 45.0
#: a page action's, by its name (page_costs.py's paint limits plus SETTLE_MAX_S and the idle wait)
PAGE_BUDGET_S = {"first": 300.0, "reload": 300.0, "open": 240.0, "edit_build": 300.0, "build_unchanged": 300.0,
                 "new": 360.0, "plan_edit": 150.0}
PAGE_BUDGET_DEFAULT_S = 150.0
#: stop before the next operation once the cgroup's memory.events "max" reaches this
MAX_EVENTS_STOP = 1000
#: what a self-host supervisor drops from the environment it gives its children, with
#: KERNELSCOPE_ (the test tiers' switches) and NVDISASM_CACHE_DB (a cache outside the scratch) besides
DROPPED_PREFIXES = ("KBOX_MCP_", "KSCOPE_", "SASS_", "CUDA_", "KG_STUDIO_", "KERNELSCOPE_")
DROPPED_NAMES = frozenset({"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "NVCC_CCBIN",
                           "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "LD_PRELOAD", "KG_ORACLE_BUILD",
                           "NVDISASM_CACHE_DB"})
PORT_LINE = re.compile(r"^\[serve\] http://127\.0\.0\.1:(\d+)/")
ZYGOTE_WARM = re.compile(r"^\[serve\] worker zygote pid=(\d+) warm in ")
ZYGOTE_COLD_ARCH = re.compile(r"^\[zygote\] (\S+)'s inline-SASS engine did not warm")

#: the run's deadline on time.monotonic(), set by run()
DEADLINE = float("inf")
#: set by the TERM handler: a stop then waits STOP_FAST_S, not STOP_MAX_S, because the inner timeout's KILL
#: follows its TERM within a minute. With no browser the handler raises Stop only while IN_ROUND (a round's serve
#: start, waits and operations, whose `finally` stops the serve); once a page round's browser driver is up it never
#: raises (on_term). Elsewhere it only sets the flag, which guard() and the long waits read.
TERMINATING = False
IN_ROUND = False
STOP_FAST_S = 8.0
#: once a page round's browser is up, how long after a TERM the run may take to end by itself before the watchdog
#: start_pages starts ends it (exit_after_term)
TERM_EXIT_S = 40.0
#: --sweep's wait after each of its TERM and KILL
SWEEP_WAIT_S = 5.0


class Stop(Exception):
    """The run must stop before its next operation; the message says why."""


def left_s() -> float:
    return DEADLINE - time.monotonic()


def stop_if_terminating(where: str) -> None:
    """Stop once a TERM came: the long waits call it, because in a page round on_term does not raise."""
    if TERMINATING:
        raise Stop(f"TERM received {where}, and the run is NOT JUDGED")


def capped(limit: float) -> float:
    """`limit`, cut so a wait ends FINISH_S before the deadline (at least 1 s)."""
    return max(1.0, min(limit, left_s() - FINISH_S))


# ---------------------------------------------------------------- the cgroup this script runs in

def own_cgroup() -> str:
    """The cgroup v2 folder of this process (its one "0::" line)."""
    with open("/proc/self/cgroup") as f:
        for line in f:
            if line.startswith("0::"):
                return "/sys/fs/cgroup" + line[3:].strip()
    raise SystemExit("op_costs: no cgroup v2 line in /proc/self/cgroup")


def read_keyed(path: str) -> dict:
    """A flat "key value" cgroup file as {key: int}; raises OSError when it cannot be read."""
    out = {}
    with open(path) as f:
        for line in f:
            k, _, v = line.partition(" ")
            if v.strip().isdigit():
                out[k] = int(v)
    return out


def read_int(path: str):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def cgroup_cpu_us(cg: str) -> int:
    return read_keyed(os.path.join(cg, "cpu.stat"))["usage_usec"]


def cgroup_io_bytes(cg: str):
    """Bytes read and written by the cgroup over every device (io.stat), or None when it has no io.stat (a scope
    whose parent does not enable the io controller)."""
    try:
        with open(os.path.join(cg, "io.stat")) as f:
            total = 0
            for line in f:
                for field in line.split()[1:]:
                    k, _, v = field.partition("=")
                    if k in ("rbytes", "wbytes") and v.isdigit():
                        total += int(v)
            return total
    except OSError:
        return None


def self_cpu_us() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return int((r.ru_utime + r.ru_stime) * 1e6)


#: each serve's pid, and the browser driver's (start_pages): a child of this script that is in neither, such as a
#: serve a TERM caught before its pid was recorded, counts as the serve's
SERVE_PIDS: set = set()
CLIENT_ROOTS: set = set()
CLK_TCK = os.sysconf("SC_CLK_TCK")
#: how many times a browser process's CPU could not be read while it was still there (measure() resets it)
CLIENT_MISSES = 0
#: set by children_of when a children list could not be read twice while its process was there (client_cpu_us)
WALK_SHORT = False
#: the names a browser process has (/proc/<pid>/comm), so one that left the driver's tree is seen among the serve's
BROWSER_NAMES = ("node", "headless_shell", "chrome")


def children_of(pid: int) -> list:
    """The pids whose parent is `pid` (every thread's /proc/<pid>/task/<tid>/children), [] once it is gone. A thread
    that ends while this reads gives no file; its children move to another thread of the process as it ends, so the
    threads are read a second time, and only a second failure while `pid` is still there sets WALK_SHORT (the list
    may be short, and client_cpu_us reads the tree again)."""
    global WALK_SHORT
    out, got = [], set()
    for _ in range(2):
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            WALK_SHORT = WALK_SHORT or os.path.exists(f"/proc/{pid}")    # short unless it is gone
            return out
        failed = False
        for tid in tids:
            try:
                with open(f"/proc/{pid}/task/{tid}/children") as f:
                    kids = [int(x) for x in f.read().split()]
            except (OSError, ValueError):
                failed = True
                continue
            out += [k for k in kids if k not in got]
            got.update(kids)
        if not failed:
            return out
    if os.path.exists(f"/proc/{pid}"):
        WALK_SHORT = True
    return out


def client_pids() -> list:
    """The browser driver and every process under it (the browser and its helpers), each parent before its
    children. Empty before a page round starts the driver."""
    out, seen, todo = [], set(), list(CLIENT_ROOTS)
    while todo:
        p = todo.pop(0)
        if p not in seen:
            seen.add(p)
            out.append(p)
            todo += children_of(p)
    return out


def proc_cpu_us(pid: int):
    """utime, stime, cutime and cstime of /proc/<pid>/stat in µs, or None when it cannot be read (gone, or
    unreadable). Each is kept in clock ticks (10 ms), so a difference of two reads is off by up to about 40 ms per
    process; a child that exits and is waited for moves into its parent's cutime and cstime, so a sum over a tree
    whose root stays loses no CPU."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return sum(int(x) for x in fields[11:15]) * 1_000_000 // CLK_TCK
    except (OSError, ValueError, IndexError):
        return None


def client_cpu_us() -> int:
    """This script's own CPU and its browser's, which the serve's figures leave out. The tree is read parents first,
    so a child that exits during the read is either read itself or already in its parent's cutime, except when it is
    waited for between its parent's read and its own; then its read fails and the tree is read again, up to three
    times. A tree that still changes, or a process that cannot be read while it is there, counts in CLIENT_MISSES,
    which makes the operation's CPU NOT JUDGED."""
    global CLIENT_MISSES, WALK_SHORT
    for _ in range(3):
        WALK_SHORT = False
        total = 0
        pids = client_pids()
        short = WALK_SHORT                  # a thread's children list could not be read: the tree may be short
        for p in pids if not short else ():
            us = proc_cpu_us(p)
            if us is None:
                short = True
                break
            total += us
        if not short:
            return self_cpu_us() + total
    CLIENT_MISSES += 1
    return self_cpu_us() + total


def serve_cpu_us(cg: str) -> int:
    """The cgroup's CPU less this script's and its browser's: the serve, its workers, the zygote and their tools."""
    return cgroup_cpu_us(cg) - client_cpu_us()


class Peak:
    """memory.peak since this object was made, through a descriptor written "reset" (Linux 6.12 and later)."""

    def __init__(self, cg: str):
        self.fd = None
        try:
            fd = os.open(os.path.join(cg, "memory.peak"), os.O_RDWR)
            try:
                os.write(fd, b"reset\n")
                self.fd = fd
            except OSError:
                os.close(fd)
        except OSError:
            pass

    def read(self):
        if self.fd is None:
            return None
        try:
            return int(os.pread(self.fd, 64, 0).decode().strip())
        except (OSError, ValueError):
            return None

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def box_load() -> dict:
    out = {}
    try:
        with open("/proc/loadavg") as f:
            out["loadavg"] = [float(x) for x in f.read().split()[:3]]
    except (OSError, ValueError):
        pass
    for kind in ("cpu", "io"):
        try:
            with open(f"/proc/pressure/{kind}") as f:
                some = f.readline().split()
            out[f"psi_{kind}_some_avg10"] = float(some[1].split("=")[1])
        except (OSError, ValueError, IndexError):
            pass
    return out


def counters(cg: str) -> dict:
    """The cgroup's memory counters, with `not_judged` when one cannot be read."""
    out = {"peak_scope_bytes": read_int(os.path.join(cg, "memory.peak")), "not_judged": []}
    if out["peak_scope_bytes"] is None:
        out["not_judged"].append("memory.peak unreadable")
    try:
        out["events"] = read_keyed(os.path.join(cg, "memory.events"))
    except OSError:
        out["events"] = None
        out["not_judged"].append("memory.events unreadable")
    try:
        out["workingset_refault_file"] = read_keyed(os.path.join(cg, "memory.stat")).get("workingset_refault_file")
    except OSError:
        out["workingset_refault_file"] = None
    return out


def memory_now(cg: str) -> dict:
    """The cgroup's memory.current, memory.stat anon and file, and memory.events max and oom_kill, now."""
    out = {"current": read_int(os.path.join(cg, "memory.current"))}
    try:
        st = read_keyed(os.path.join(cg, "memory.stat"))
        out.update(anon=st.get("anon"), file=st.get("file"))
    except OSError:
        out.update(anon=None, file=None)
    try:
        ev = read_keyed(os.path.join(cg, "memory.events"))
        out.update(events_max=ev.get("max"), oom_kill=ev.get("oom_kill"))
    except OSError:
        out.update(events_max=None, oom_kill=None)
    return out


# ---------------------------------------------------------------- the serve's processes (this script's own)

@functools.lru_cache(maxsize=1)
def ancestors() -> frozenset:
    """This script and the chain above it (timeout, bash), which are not the serve's; read once, because the
    chain does not change while the script runs."""
    out, pid = set(), os.getpid()
    while pid > 1:
        out.add(pid)
        try:
            with open(f"/proc/{pid}/status") as f:
                pid = next(int(line.split()[1]) for line in f if line.startswith("PPid:"))
        except (OSError, StopIteration, ValueError):
            break
    return frozenset(out)


def strangers(cg: str) -> list:
    """The cgroup's processes outside this script's chain, [{pid, name}]: the serve and everything it started, a
    process that left its tree (a setsid daemon) included. Raises Stop when cgroup.procs cannot be read."""
    try:
        with open(os.path.join(cg, "cgroup.procs")) as f:
            pids = [int(x) for x in f.read().split()]
    except (OSError, ValueError):
        raise Stop("the cgroup's cgroup.procs cannot be read, so its processes cannot be told") from None
    out, mine = [], ancestors() | set(client_pids())
    for p in pids:
        if p in mine:
            continue
        try:
            with open(f"/proc/{p}/comm") as f:
                out.append({"pid": p, "name": f.read().strip()})
        except OSError:
            pass                            # gone between the two reads
    return out


def unsampled(cg: str, seen: dict) -> list:
    """The serve's processes in the cgroup now that the sampler never read (strangers() leaves out one whose comm
    cannot be read, and Sampler one whose status cannot), so a total over `seen` misses them; ["cgroup.procs"]
    when the cgroup's process list cannot be read."""
    try:
        with open(os.path.join(cg, "cgroup.procs")) as f:
            pids = [int(x) for x in f.read().split()]
    except (OSError, ValueError):
        return ["cgroup.procs"]
    mine = ancestors() | set(client_pids())
    return [p for p in pids if p not in mine and p not in seen and proc_state(p, cg) in ("live", "unknown")]


def proc_status(pid: int):
    """{pid, name, ppid, rss, rss_anon} in bytes for one of the serve's processes, or None once it is gone."""
    rec = {"pid": pid}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k == "Name":
                    rec["name"] = v.strip()
                elif k == "PPid":
                    rec["ppid"] = int(v.split()[0])
                elif k in ("VmRSS", "RssAnon"):
                    rec["rss" if k == "VmRSS" else "rss_anon"] = int(v.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return rec


def proc_private(pid: int) -> dict:
    """{pss, private} in bytes from smaps_rollup (private: Private_Clean plus Private_Dirty, the pages this
    process alone maps), or {} once it is gone."""
    out = {}
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k == "Pss":
                    out["pss"] = int(v.split()[0]) * 1024
                elif k in ("Private_Clean", "Private_Dirty"):
                    out["private"] = out.get("private", 0) + int(v.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return {}
    return out


def proc_state(pid: int, cg: str) -> str:
    """"live", "zombie" (/proc/<pid>/stat state Z), "gone" (no longer in this cgroup, a pid given to another
    process included) or "unknown" (there, but its cgroup or stat cannot be read)."""
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            here = any(line.startswith("0::") and "/sys/fs/cgroup" + line[3:].strip() == cg for line in f)
    except OSError:
        return "unknown" if os.path.exists(f"/proc/{pid}") else "gone"
    if not here:
        return "gone"
    try:
        with open(f"/proc/{pid}/stat") as f:
            return "zombie" if f.read().rsplit(")", 1)[1].split()[0] == "Z" else "live"
    except (OSError, IndexError):
        return "unknown"


def in_cgroup(pid: int, cg: str) -> bool:
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            return any(line.startswith("0::") and "/sys/fs/cgroup" + line[3:].strip() == cg for line in f)
    except OSError:
        return False


def signal_in_cgroup(pid: int, sig: int, cg: str) -> None:
    """`sig` to `pid` through a pidfd, sent only when that very process is in this cgroup, so a pid the box has
    given to another process since it was read is never signalled."""
    try:
        fd = os.pidfd_open(pid)
    except OSError:
        return                              # gone
    try:
        if in_cgroup(pid, cg):
            signal.pidfd_send_signal(fd, sig)
    except OSError:
        pass
    finally:
        os.close(fd)


class Sampler(threading.Thread):
    """Each of the serve's processes, every SAMPLE_S until stopped: its parent and its largest VmRSS and RssAnon."""

    def __init__(self, cg: str):
        super().__init__(daemon=True)
        self.cg, self.seen, self.done, self.error, self.partial = cg, {}, threading.Event(), None, None

    def run(self) -> None:
        try:
            while not self.done.is_set():
                self.take()
                self.done.wait(SAMPLE_S)
            self.take()
        except Stop as e:
            self.error = str(e)
        except Exception as e:             # noqa: BLE001 - said in the record; the sample so far stays
            self.partial = f"{type(e).__name__}: {e}"

    def take(self) -> None:
        for p in strangers(self.cg):
            s = proc_status(p["pid"])
            if s is None:
                continue
            m = self.seen.setdefault(p["pid"], {"pid": p["pid"], "name": s.get("name"), "ppid": s.get("ppid"),
                                                "max_rss": 0, "max_rss_anon": 0})
            m["max_rss"] = max(m["max_rss"], s.get("rss", 0))
            m["max_rss_anon"] = max(m["max_rss_anon"], s.get("rss_anon", 0))

    def stop(self) -> dict:
        self.done.set()
        self.join(timeout=10)
        if self.is_alive():
            # its sample is not whole, so the record is left out of the summary; and since the thread may still
            # add to `seen`, none of it is handed on
            self.partial = self.partial or "the sampler was still reading 10 s after it was stopped"
            return {}
        if self.error:
            raise Stop(self.error)
        return self.seen


# ---------------------------------------------------------------- the scratch serve

def serve_env(cfg_env: dict, round_env: dict) -> dict:
    """This script's environment less what the self-host supervisor drops, plus the config's and the round's."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROPPED_PREFIXES) and k not in DROPPED_NAMES}
    env.update(cfg_env or {})
    env.update(round_env or {})
    return env


def serve_setup(cfg: dict, r: dict) -> str:
    """What round ``r``'s serve will use: ``"scheduler folder X, KernelBox Y"``. Raises Stop when the config and the
    round set neither SASS_SCHED_DATA nor KBOX_MCP_OFFLINE in their env, unless the config has "live_defaults": true,
    because a caller's own exports of them never reach the serve (serve_env drops them)."""
    env = {**(cfg.get("env") or {}), **(r.get("env") or {})}
    # read as the serve reads them: a blank folder is ~/stall_data (rsi_core.paths.sched_data_dir), and "0", "off",
    # "no", "false" or blank leave KernelBox online (rsi_core._mcp_boundaries._flag)
    sched = str(env.get("SASS_SCHED_DATA") or "").strip()
    offline = str(env.get("KBOX_MCP_OFFLINE") or "").strip().lower() not in ("", "0", "false", "no", "off")
    if not sched and not offline and cfg.get("live_defaults") is not True:
        raise Stop(f"round {r.get('tag')}'s serve would use the live defaults, the shared scheduler folder "
                   "~/stall_data and the configured KernelBox boundary, which can be billed: set SASS_SCHED_DATA and "
                   "KBOX_MCP_OFFLINE in the config's \"env\" (or the round's), because the ones this script inherits "
                   "are dropped, or say \"live_defaults\": true in the config if the live defaults are meant")
    return (f"scheduler folder {sched or '~/stall_data (the live default)'}, KernelBox "
            + ("offline" if offline else "the configured boundary (the live default)"))


class Serve:
    """One scratch serve: started with a log of its own, its port read from its port line, stopped with TERM."""

    def __init__(self, log_path: str):
        self.log = open(log_path, "x")
        self.log_path = log_path
        self.proc = None
        self.port = None

    def start(self, argv: list, cwd: str, env: dict, lock_fd) -> None:
        """Starts the serve. Its caller holds this object first, so a TERM during the start still reaches stop()."""
        self.proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, pass_fds=() if lock_fd is None else (lock_fd,))
        SERVE_PIDS.add(self.proc.pid)

    def wait_ready(self) -> float:
        """Waits for the first GET /api/status that answers 200, and returns the time.monotonic() it did."""
        t0, limit = time.monotonic(), capped(START_MAX_S)
        while self.port is None:
            stop_if_terminating("while the serve started")
            if self.proc.poll() is not None or time.monotonic() - t0 > limit:
                raise Stop(f"the serve printed no port line (rc {self.proc.poll()}); see {self.log_path}")
            with open(self.log_path, errors="replace") as f:
                for line in f:
                    m = PORT_LINE.match(line)
                    if m:
                        self.port = int(m.group(1))
                        break
            time.sleep(0.1)
        while True:
            stop_if_terminating("while the serve started")
            code, _raw, _ms = self.request("GET", "api/status", None, timeout=10)
            if code == 200:
                return time.monotonic()
            if self.proc.poll() is not None or time.monotonic() - t0 > limit:
                raise Stop(f"the serve never answered /api/status (last {code}); see {self.log_path}")
            time.sleep(0.25)

    def request(self, method: str, path: str, body, timeout: float = OP_TIMEOUT_S):
        """(http code, raw reply bytes, wall ms). 599 means no answer within `timeout` (cut to the deadline) or an
        answer cut short. The socket's own timeout bounds each read, not the whole reply, so the request runs on a
        thread and the wait for it is bounded as a whole; a request still running then is left to the serve's
        stop, which closes its connection."""
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        limit, got = capped(timeout), {}

        def go() -> None:
            try:
                with urllib.request.urlopen(req, timeout=limit) as r:
                    got["raw"], got["code"] = r.read(), r.status
            except urllib.error.HTTPError as e:
                try:
                    got["raw"], got["code"] = e.read(), e.code
                except (http.client.HTTPException, OSError):
                    pass
            except (urllib.error.URLError, http.client.HTTPException, OSError):
                pass
        t0 = time.monotonic()
        th = threading.Thread(target=go, daemon=True)
        th.start()
        end = t0 + limit
        while th.is_alive() and time.monotonic() < end and not TERMINATING:     # a TERM ends the wait
            th.join(min(0.25, max(0.0, end - time.monotonic())))
        wall_ms = (time.monotonic() - t0) * 1000.0
        if th.is_alive() or "code" not in got:
            return 599, b"", wall_ms
        return got["code"], got["raw"], wall_ms

    def stop(self, cg: str) -> dict:
        """TERM the serve and wait for it; then each process it left in the cgroup gets a TERM, and after
        LEAVE_MAX_S / 2 a KILL, each through a pidfd. `left` lists what was there once the serve exited and its
        own children had LEAVE_MAX_S / 2 to leave, `kept` what was still there at the end (the run stops when
        `kept` is not empty)."""
        def wait_s() -> float:      # read at each check, so a TERM that comes during a stop shortens it
            return STOP_FAST_S if TERMINATING else STOP_MAX_S

        def leave_s() -> float:
            return STOP_FAST_S / 2 if TERMINATING else LEAVE_MAX_S / 2
        t0, stuck, proc = time.monotonic(), None, self.proc
        # proc is None when a TERM came before Popen returned: whatever it started is in the cgroup, and the
        # loop below ends it as it ends what a serve leaves
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        while proc is not None and proc.poll() is None and time.monotonic() - t0 < wait_s():
            time.sleep(0.2)
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stuck = {"pid": proc.pid, "name": "the serve, still there 10 s after its KILL"}
        exited_s = round(time.monotonic() - t0, 2)
        first_left = None
        try:
            t1, left = time.monotonic(), strangers(cg)
            while left and time.monotonic() - t1 < leave_s():     # some leave by themselves
                time.sleep(0.5)
                left = strangers(cg)
            first_left = left
            for sig in (signal.SIGTERM, signal.SIGKILL):
                for p in left:
                    signal_in_cgroup(p["pid"], sig, cg)
                t2 = time.monotonic()
                while left and time.monotonic() - t2 < leave_s():
                    time.sleep(0.5)
                    left = strangers(cg)
        except Stop as e:
            left = [{"pid": None, "name": str(e)}]
        if stuck is not None:
            left = [stuck] + [p for p in left if p.get("pid") != stuck["pid"]]
        self.log.close()
        return {"rc": None if proc is None else proc.returncode, "exited_s": exited_s, "left": first_left,
                "kept": left}


# ---------------------------------------------------------------- one operation

def wait_idle(cg: str, limit: float = IDLE_MAX_S) -> dict:
    """{"s": seconds until the cgroup was idle (or the wait's cap), "reached": bool, "io_judged": bool}."""
    t0, limit = time.monotonic(), capped(limit)
    window = []                     # (time, cpu usage_us, io bytes or None)
    io_judged = cgroup_io_bytes(cg) is not None
    while time.monotonic() - t0 < limit:
        if TERMINATING:                     # a TERM in a page round returns here, and measure() then stops
            return {"s": round(time.monotonic() - t0, 2), "reached": False, "io_judged": io_judged}
        window.append((time.monotonic(), serve_cpu_us(cg), cgroup_io_bytes(cg)))
        while len(window) > 1 and window[-1][0] - window[0][0] > IDLE_S + POLL_S:
            window.pop(0)
        span = window[-1][0] - window[0][0]
        if span >= IDLE_S:
            cpu_rate = (window[-1][1] - window[0][1]) / 1000.0 / span
            io_quiet = (not io_judged or window[-1][2] is None or window[0][2] is None
                        or (window[-1][2] - window[0][2]) / span < IDLE_IO_BYTES_PER_S)
            if cpu_rate < IDLE_MS_PER_S and io_quiet:
                return {"s": round(time.monotonic() - t0 - IDLE_S, 2), "reached": True, "io_judged": io_judged}
        time.sleep(POLL_S)
    return {"s": round(time.monotonic() - t0, 2), "reached": False, "io_judged": io_judged}


def stages_of(reply) -> dict:
    """server and every timings.rollup step's ms."""
    out = {}
    if not isinstance(reply, dict):
        return out
    if isinstance(reply.get("server_ms"), (int, float)):
        out["server"] = reply["server_ms"]
    t = reply.get("timings") if isinstance(reply.get("timings"), dict) else {}
    rollup = t.get("rollup") if isinstance(t.get("rollup"), dict) else {}
    for name, step in rollup.items():
        if isinstance(step, dict) and isinstance(step.get("ms"), (int, float)):
            out[f"rollup.{name}"] = step["ms"]
    return out


def log_marks(log_path: str) -> dict:
    """What the serve's own log says so far about its worker zygote: its pid once it printed "warm in", the
    archs it said did not warm, and its "spawning instead" and refused-fork lines (serve/zygote.py); and how many
    workers its reaper retired, and how many of those for the memory budget (serve/worker_pool.py), so the counts on
    each side of an operation say whether a warm action met a worker retired since the last one."""
    out = {"zygote_pid": None, "cold_archs": [], "spawning_lines": 0, "fork_refused_lines": 0,
           "retired_workers": 0, "retired_over_budget": 0}
    try:
        with open(log_path, errors="replace") as f:
            for line in f:
                m = ZYGOTE_WARM.match(line)
                if m:
                    out["zygote_pid"] = int(m.group(1))
                    continue
                m = ZYGOTE_COLD_ARCH.match(line)
                if m:
                    out["cold_archs"].append(m.group(1))
                elif line.startswith("[serve] worker zygote"):
                    out["spawning_lines"] += "spawning instead" in line
                    out["fork_refused_lines"] += "one fork refused" in line or "could not fork" in line
                elif line.startswith("[serve] lane ") and ": retiring worker pid=" in line:
                    out["retired_workers"] += 1
                    out["retired_over_budget"] += "over the memory budget" in line
    except OSError:
        out["unreadable"] = True
    return out


def pick_worker(new: list, serve_pid: int, zygote_pid) -> dict | None:
    """The new Python process whose parent is the zygote (forked) or the serve (spawned), the zygote itself left
    out, the largest by sampled VmRSS when there are several, or None. `candidates` says how many there were: a
    zygote that started during the operation and had not yet said "warm in" is one of them, so more than one
    spawned candidate is not a clean pick."""
    workers = [m for m in new if str(m.get("name", "")).startswith("python") and m["pid"] != zygote_pid
               and m.get("ppid") in (serve_pid, zygote_pid)]
    if not workers:
        return None
    w = dict(max(workers, key=lambda m: m["max_rss"]))
    w["forked"] = zygote_pid is not None and w.get("ppid") == zygote_pid
    w["candidates"] = len(workers)
    return w


def request_part(serve: Serve, method: str, path: str, body) -> dict:
    """One request's own part of its record: the serve's answer, as this client saw it, and its stages."""
    timeout_s = round(capped(OP_TIMEOUT_S), 1)
    code, raw, wall_ms = serve.request(method, path, body, timeout=timeout_s)
    try:
        reply = json.loads(raw) if raw else None
    except (ValueError, RecursionError):
        reply = None
    part = {"http": code, "ok": isinstance(reply, dict) and reply.get("ok") is True,
            "code": reply.get("code") if isinstance(reply, dict) else None,
            "wall_ms": round(wall_ms, 1), "request_timeout_s": timeout_s,
            "stages": stages_of(reply), "reply_bytes": len(raw)}
    if isinstance(reply, dict) and reply.get("ok") is not True:
        part["error"] = str(reply.get("error") or "")[:300]
    return part


def measure(serve: Serve, cg: str, send) -> dict:
    """One operation and what it cost: `send()` makes it and returns its own part of the record (a request's,
    request_part, or a page action's, page_costs.Page.act). Just before it: the serve's CPU rate over PRE_S, then
    the serve's processes, the memory counters and the zygote's state in the serve's log, which are cheap reads.
    The CPU figures leave out this script's and its browser's (client_cpu_us). A TERM that came during it stops
    the run here (in a page round on_term does not raise, see on_term)."""
    global CLIENT_MISSES
    pre0 = serve_cpu_us(cg)
    time.sleep(PRE_S)
    stop_if_terminating("before an operation")
    cpu_before = (serve_cpu_us(cg) - pre0) / 1000.0 / PRE_S
    before = {p["pid"] for p in strangers(cg)}
    mem_before, marks = memory_now(cg), log_marks(serve.log_path)
    load = box_load()
    peak, sampler = Peak(cg), Sampler(cg)
    CLIENT_MISSES = 0
    try:
        sampler.start()
        cpu0, own0, t0 = cgroup_cpu_us(cg), client_cpu_us(), time.monotonic()
        part = send()
        cpu1, own1 = cgroup_cpu_us(cg), client_cpu_us()
        peak_reply = peak.read()
        if TERMINATING:
            raise Stop("TERM received during an operation, and the run is NOT JUDGED")
        idle = wait_idle(cg)
        if TERMINATING:
            raise Stop("TERM received while an operation's work went idle, and the run is NOT JUDGED")
        cpu2, own2 = cgroup_cpu_us(cg), client_cpu_us()
        seen = sampler.stop()
        peak_end = peak.read()
    finally:
        sampler.done.set()
        peak.close()
    # Pss only from a process still in this cgroup, not a zombie and not the browser's now: a pid given since to
    # another process outside it, or to a browser process inside it, is not the serve's, and a zombie has no memory
    # left. One that is there but could not be read leaves the tree's Pss short: NOT JUDGED.
    browser_now, pss_unread = set(client_pids()), []
    for m in seen.values():
        state = "gone" if m["pid"] in browser_now else proc_state(m["pid"], cg)
        if state == "live":
            m.update(proc_private(m["pid"]))
        if state == "unknown" or (state == "live" and "pss" not in m):
            pss_unread.append(m["pid"])
    # and a process in the cgroup now that the sampler never read (its comm or status unreadable) is missing too
    pss_unread += unsampled(cg, seen)
    # a browser process among the serve's (one that left the driver's tree) would count as the serve's
    browsers = sorted({str(m.get("name")) for m in seen.values()
                       if str(m.get("name") or "").startswith(BROWSER_NAMES)})
    marks_after = log_marks(serve.log_path)
    new = sorted((m for pid, m in seen.items() if pid not in before), key=lambda m: -m["max_rss"])
    client = [proc_status(p) for p in client_pids()]
    return {
        **part, "sampler_error": sampler.partial,
        "cpu_before_ms_per_s": round(cpu_before, 1),
        "cpu_reply_ms": round(((cpu1 - cpu0) - (own1 - own0)) / 1000.0, 1),
        "cpu_idle_ms": round(((cpu2 - cpu0) - (own2 - own0)) / 1000.0, 1),
        "client_cpu_ms": round((own2 - own0) / 1000.0, 1),
        "client_cpu_not_judged": CLIENT_MISSES > 0,
        # the browser's processes' VmRSS added up, so a page they share counts once in each of them
        "client_rss_bytes": sum(c.get("rss", 0) for c in client if c) or None,
        # what the serve's whole tree holds once idle: Pss splits each shared page among the processes that map it,
        # so this sum is the serve's own share of the box, and private is what no other process maps
        "serve_pss_bytes": sum(m.get("pss", 0) for m in seen.values()),
        "serve_private_bytes": sum(m.get("private", 0) for m in seen.values()),
        "serve_pss_not_judged": bool(pss_unread), "browser_in_serve": browsers,
        "idle_after_s": idle["s"], "idle_reached": idle["reached"], "idle_io_judged": idle["io_judged"],
        "peak_reply_bytes": peak_reply, "peak_bytes": peak_end, "peak_not_judged": peak_end is None,
        "mem_before": mem_before, "mem_after": memory_now(cg),
        "worker": pick_worker(new, serve.proc.pid, marks_after["zygote_pid"]), "new_procs": new,
        "procs": sorted(seen.values(), key=lambda m: m["pid"]),
        "zygote_before": marks, "zygote_after": marks_after,
        "load": load, "started_mono": round(t0, 3),
    }


def delete(serve: Serve, cg: str, name: str) -> dict:
    """kernel_delete as the release's person smoke makes it: a dry run for the fingerprint (not measured), the
    delete that names it (measured, the first try), retries while the kernel is busy (409), and a last dry run
    that must say unknown_artifact (`deleted`)."""
    def dry() -> dict:
        _c, raw, _ms = serve.request("POST", "api/kernel_delete", {"name": name, "scope": "kernel", "dry_run": True},
                                     timeout=120)
        try:
            d = json.loads(raw) if raw else {}
        except (ValueError, RecursionError):
            d = {}
        return d if isinstance(d, dict) else {}
    rec, tries, t_end = None, 0, time.monotonic() + capped(DELETE_MAX_S)
    while True:
        stop_if_terminating("during a delete")
        d = dry()
        if d.get("code") == "unknown_artifact":
            break
        fp = d.get("fingerprint") or d.get("expect_fingerprint")
        body = {"name": name, "scope": "kernel", **({"expect_fingerprint": fp} if fp else {})}
        tries += 1
        if rec is None:
            rec = measure(serve, cg, lambda: request_part(serve, "POST", "api/kernel_delete", body))
            ok, status = rec["ok"], rec["http"]
        else:
            status, raw, _ms = serve.request("POST", "api/kernel_delete", body, timeout=120)
            try:
                ok = json.loads(raw).get("ok") is True
            except (ValueError, RecursionError, AttributeError):
                ok = False
        if ok or status != 409 or time.monotonic() > t_end:
            break
        stop_if_terminating("during a delete's retries")
        time.sleep(5)
    if rec is None:
        rec = {"http": None, "ok": False, "error": "the first dry run already said unknown_artifact", "stages": {}}
    rec["tries"] = tries
    rec["deleted"] = dry().get("code") == "unknown_artifact"
    stop_if_terminating("during a delete's check")
    return rec


def fill(value, tag: str):
    if isinstance(value, str):
        return value.replace("{tag}", tag)
    if isinstance(value, dict):
        return {k: fill(v, tag) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, tag) for v in value]
    return value


def body_of(op: dict, tag: str) -> dict:
    body = fill(dict(op.get("body") or {}), tag)
    src = body.pop("source_file", None)
    suffix = body.pop("source_suffix", None)
    if src is not None:
        with open(src) as f:
            body["source"] = f.read() + (suffix or "")
    return body


# ---------------------------------------------------------------- the run

def guard(cfg: dict, cg: str, need_s: float) -> None:
    """Raise Stop when the run must stop before its next step, which needs `need_s` of the deadline."""
    if TERMINATING:
        raise Stop("TERM received: the run stops here, and it is NOT JUDGED")
    if os.path.exists(cfg["stop_file"]):
        raise Stop(f"the stop file {cfg['stop_file']} exists")
    try:
        events = read_keyed(os.path.join(cg, "memory.events"))
    except OSError:
        raise Stop("memory.events is unreadable, so a kill could not be seen: NOT JUDGED") from None
    if events.get("max", 0) >= MAX_EVENTS_STOP:
        raise Stop(f"memory.events max is {events['max']}, at or past {MAX_EVENTS_STOP}")
    if left_s() < need_s:
        raise Stop(f"{left_s():.0f} s are left of deadline_s, under the {need_s:.0f} s the next step needs")


def run_round(cfg: dict, cg: str, r: dict, run_dir: str, write, lock_fd) -> list:
    """One round; returns its operation records. A TERM raises Stop only inside its `try`, whose `finally` stops
    the serve (IN_ROUND)."""
    global IN_ROUND
    tag, cond = r["tag"], r.get("cond")
    rdir = os.path.join(run_dir, tag)
    os.mkdir(rdir)
    argv = list(cfg["serve_argv"]) + ["--data", os.path.join(rdir, "data"),
                                      "--workdir", os.path.join(rdir, "work")] + list(r.get("args") or [])
    left = strangers(cg)
    if left:
        raise Stop(f"processes from before round {tag} are still in the cgroup: {left}")
    recs, serve, page, stopped = [], None, None, {"kept": []}
    cpu0, t_spawn = serve_cpu_us(cg), time.monotonic()
    try:
        IN_ROUND = True
        if TERMINATING:
            raise Stop("TERM received before the round's serve started, and the run is NOT JUDGED")
        print(f"op_costs: round {tag}'s serve: {serve_setup(cfg, r)}", flush=True)
        serve = Serve(os.path.join(rdir, "serve.log"))
        serve.start(argv, cfg["serve_cwd"], serve_env(cfg.get("env"), r.get("env")), lock_fd)
        t_ready = serve.wait_ready()
        first = r.get("first_after_s", 35)
        settled = None
        if first == "idle":
            settled = wait_idle(cg, START_MAX_S)
            stop_if_terminating("while the serve's start-up went idle")
            if not settled["reached"]:
                cond = f"{cond}-busy"
        write({"kind": "serve", "round": tag, "cond": cond, "ready_s": round(t_ready - t_spawn, 2),
               "settled": settled, "start_cpu_ms": round((serve_cpu_us(cg) - cpu0) / 1000.0, 1),
               "procs": [proc_status(p["pid"]) for p in strangers(cg)], "zygote": log_marks(serve.log_path),
               **counters(cg), "load": box_load()})
        if first != "idle":
            # measure() reads the CPU rate over PRE_S before it sends, so it sends `first` s after ready
            send_at = t_ready + float(first) - PRE_S
            while time.monotonic() < send_at:
                stop_if_terminating("before the round's first operation")
                time.sleep(min(0.25, max(0.0, send_at - time.monotonic())))
        if r.get("page"):
            stop_if_terminating("before the round's browser started")
            try:
                page = PAGES.Page(PLAYWRIGHT, f"http://127.0.0.1:{serve.port}/", os.path.join(rdir, "browser"))
            except Exception as e:          # noqa: BLE001 - a browser that will not start stops the run
                if isinstance(e, Stop):
                    raise
                raise Stop(f"round {tag}'s browser did not start: {type(e).__name__}: {str(e)[:300]}") from e
        for i, op in enumerate(r["ops"]):
            stop_if_terminating("between operations")
            if "close_page" in op:
                # the rows after this one are the API's own, with no page polling or reacting beside them
                closed = {"kind": "page_close", "round": tag, "label": op["label"], "ok": True}
                if page is not None:
                    try:
                        page.close()
                    except Exception as e:  # noqa: BLE001 - said; the sweep ends what is left
                        closed.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
                    page = None
                write(closed)
                continue
            if "gone" in op:
                # a check, not a measurement: the kernel a page action deleted is gone (its dry run says so)
                name = fill(op["gone"], tag)
                code, raw, _ms = serve.request("POST", "api/kernel_delete",
                                               {"name": name, "scope": "kernel", "dry_run": True}, timeout=120)
                stop_if_terminating("during a check")
                try:
                    said = json.loads(raw).get("code") if raw else None
                except (ValueError, RecursionError, AttributeError):
                    said = None
                write({"kind": "check", "round": tag, "label": op["label"], "name": name, "http": code,
                       "said": said, "ok": said == "unknown_artifact"})
                if said != "unknown_artifact":
                    raise Stop(f"{name}, which a page action deleted, is still there (its dry run said {said!r}), so "
                               "the round's later samples would share the box with it")
                continue
            if "page" in op:
                guard(cfg, cg, FINISH_S + PAGE_BUDGET_S.get(op["page"], PAGE_BUDGET_DEFAULT_S))
            else:
                guard(cfg, cg, FINISH_S + OP_BUDGET_S.get(op.get("op"), OP_BUDGET_DEFAULT_S))
            if "page" in op:
                if page is None:
                    raise Stop(f"{op['label']} is a page action in round {tag}, which has no open page")
                args = fill(op.get("args") or {}, tag)
                try:
                    # the action's setup first, outside the measurement, then the action alone inside it
                    prep = page.prepare(op["page"], args)
                    if prep["ok"]:
                        # the serve work the setup started (a tab's first reads, a setting's save) ends first
                        prep["idle"] = wait_idle(cg)
                        stop_if_terminating("after a page action's setup")
                        rec = measure(serve, cg, lambda: page.act(op["page"], args))
                        # a serve still busy from the setup puts that work in the action's figures
                        rec["setup_busy"] = not prep["idle"]["reached"]
                    else:
                        rec = {"ok": False, "error": f"its setup failed: {prep.get('error')}"}
                except Exception as e:      # noqa: BLE001 - only to say a TERM's stop as one
                    if TERMINATING and not isinstance(e, Stop):
                        raise Stop("TERM received during a page action, and the run is NOT JUDGED") from e
                    raise
                rec["prepare"] = prep
            elif "get" in op:
                rec = measure(serve, cg, lambda: request_part(serve, "GET", op["get"], None))
            elif "delete" in op:
                rec = delete(serve, cg, fill(op["delete"], tag))
            else:
                rec = measure(serve, cg, lambda: request_part(serve, "POST", f"api/{op['op']}", body_of(op, tag)))
            rec.update(kind="op", round=tag, cond=cond, warmup=bool(r.get("warmup")), label=op["label"],
                       index=i, since_ready_s=round(rec.get("started_mono", t_ready) - t_ready, 2))
            write(rec)
            recs.append(rec)
            w = rec.get("worker") or {}
            print(f"op_costs: {tag} {op['label']} http {rec.get('http')} ok {rec.get('ok')} wall "
                  f"{rec.get('wall_ms')} ms cpu {rec.get('cpu_idle_ms')} ms wave "
                  f"{rec.get('stages', {}).get('rollup.wave')} ms forked {w.get('forked')}", flush=True)
            if "delete" in op and not rec["deleted"]:
                raise Stop(f"{fill(op['delete'], tag)} could not be deleted (http {rec.get('http')}): the round's "
                           "later samples would share the box with it")
            if op.get("op") == "kernel_new" and rec.get("http") == 599:
                raise Stop(f"{op['label']} of round {tag} got no answer in time, so its build may still be running "
                           "and would overlap the round's later samples")
    finally:
        IN_ROUND = False
        # after a TERM on_term has killed the browser, and a close over its broken connection could wait past the
        # inner timeout's KILL; the caller's sweep ends whatever of it is left
        if page is not None and not TERMINATING:
            try:
                page.close()
            except Exception as e:          # noqa: BLE001 - said; the sweep ends what is left
                write({"kind": "page_close", "round": tag, "error": f"{type(e).__name__}: {str(e)[:300]}"})
        if serve is not None:
            stopped = serve.stop(cg)
            write({"kind": "serve_stop", "round": tag, **stopped, **counters(cg)})
    if stopped["kept"]:
        raise Stop(f"round {tag}'s serve left processes that would not stop: {stopped['kept']}")
    return recs


#: page_costs.py (loaded by its path beside this file) and the Playwright driver, once a round has a page
PAGES = None
PLAYWRIGHT = None


def start_pages() -> None:
    """Loads page_costs.py and starts the Playwright driver. The driver is the one new child of this script
    (CLIENT_ROOTS), so it and the browser under it are left out of the serve's figures; a driver that will not start,
    or one no /proc children file shows, stops the run, since its processes could not be told from the serve's."""
    global PAGES, PLAYWRIGHT
    before = set(children_of(os.getpid()))
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page_costs.py")
        spec = importlib.util.spec_from_file_location("page_costs", path)
        PAGES = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(PAGES)
        PAGES.STAGES_OF, PAGES.PASS, PAGES.TERMINATED = stages_of, (Stop,), lambda: TERMINATING
        from playwright.sync_api import sync_playwright
        PLAYWRIGHT = sync_playwright().start()
    except Exception as e:                  # noqa: BLE001 - said as the run's stop
        raise Stop(f"the browser driver did not start: {type(e).__name__}: {str(e)[:300]}") from e
    CLIENT_ROOTS.update(set(children_of(os.getpid())) - before - SERVE_PIDS)
    if not CLIENT_ROOTS:
        raise Stop("the browser driver started, but no /proc children file of this script shows it, so its "
                   "processes could not be told from the serve's")
    threading.Thread(target=exit_after_term, daemon=True, name="term-exit").start()


def on_term(_signum, _frame) -> None:
    """The inner timeout's TERM (or one passed on). Once a page round has started the browser driver, it kills the
    browser and returns: a raise here could land inside Playwright's own event loop and leave its next call waiting
    for ever, while with the browser gone every Playwright call fails at once, and measure(), wait_idle() and the
    round see TERMINATING and stop, so the round's `finally` stops the serve with the fast stop. With no browser,
    inside a round it stops now, the same way. Elsewhere it only sets TERMINATING, which shortens a stop under way
    and stops the run at the next guard."""
    global TERMINATING
    if TERMINATING:
        return
    TERMINATING = True
    if CLIENT_ROOTS:
        cg = own_cgroup()
        for p in client_pids():
            signal_in_cgroup(p, signal.SIGKILL, cg)
        # Whether every Playwright call fails at once with its driver gone is Playwright's own behaviour, which this
        # script cannot prove: if the run has not ended TERM_EXIT_S after the TERM, the watchdog start_pages started
        # ends it, so the caller's exit trap (its sweep ends the serve) still runs before the inner timeout's KILL, 60 s
        # after its TERM.
    elif IN_ROUND:
        raise Stop("TERM received: the serve is stopped with the fast stop, and the run is NOT JUDGED")


def exit_after_term() -> None:
    """The page round's watchdog (start_pages starts it, outside any signal handler): TERM_EXIT_S after a TERM, if the
    run has not ended by itself, it ends here."""
    while not TERMINATING:
        time.sleep(0.5)
    time.sleep(TERM_EXIT_S)
    print(f"op_costs: STOPPED: TERM received and the run had not ended {TERM_EXIT_S:.0f} s later; it exits now, "
          "NOT JUDGED, and its caller's sweep ends the serve", flush=True)
    os._exit(143)


def run(cfg: dict, run_dir: str, lock_fd=None) -> int:
    global DEADLINE
    DEADLINE = time.monotonic() + float(cfg.get("deadline_s", float("inf")))
    signal.signal(signal.SIGTERM, on_term)
    cg = own_cgroup()
    os.mkdir(run_dir)
    out = open(os.path.join(run_dir, "records.jsonl"), "x")

    def write(rec: dict) -> None:
        out.write(json.dumps(rec) + "\n")
        out.flush()

    rc = 0
    try:
        write({"kind": "start", "cgroup": cg, "strangers": strangers(cg), "io_stat": cgroup_io_bytes(cg) is not None,
               **counters(cg), "load": box_load()})
        for r in cfg["rounds"]:
            serve_setup(cfg, r)             # every round's refusal before any serve starts
        if any(r.get("page") for r in cfg["rounds"]):
            start_pages()
        for r in cfg["rounds"]:
            guard(cfg, cg, ROUND_BUDGET_S)
            recs = run_round(cfg, cg, r, run_dir, write, lock_fd)
            if r.get("warmup"):
                news = [x for x in recs if x["label"].startswith("kernel_new")]
                bad = [x["label"] for x in news if not x.get("ok")]
                zy = news[-1]["zygote_after"] if news else {}
                if not news or bad or zy.get("zygote_pid") is None or zy.get("cold_archs"):
                    raise Stop(f"the warm-up round {r['tag']} did not make every kernel_new ok with a warm zygote "
                               f"(failed {bad}, zygote {zy}), so the measured rounds would not all meet the same "
                               "warm state")
        write({"kind": "end", **counters(cg)})
    except Stop as e:
        print(f"op_costs: STOPPED: {e}", flush=True)
        write({"kind": "stopped", "why": str(e), "term": TERMINATING, **counters(cg)})
        rc = 3
    if PLAYWRIGHT is not None and not TERMINATING:
        try:
            PLAYWRIGHT.stop()
        except Exception as e:              # noqa: BLE001 - said; the sweep ends what is left
            print(f"op_costs: the browser driver did not stop: {type(e).__name__}: {e}", flush=True)
    if TERMINATING:
        rc = 143                            # a TERM that came at any point leaves the run NOT JUDGED
    out.close()
    summary(os.path.join(run_dir, "records.jsonl"))
    return rc


def summary(path: str) -> None:
    """Per condition and label, over the operations of rounds that are not warm-ups. The wave's median is over
    every ok reply (it is the reply's own figure); wall, CPU and memory medians are over the ok operations that
    reached idle, and the others are counted apart."""
    rows, torn = {}, 0
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                torn += 1                   # a line a TERM cut short
                continue
            if rec.get("kind") == "op" and not rec.get("warmup"):
                rows.setdefault((rec.get("cond"), rec["label"]), []).append(rec)
    if torn:
        print(f"op_costs summary: {torn} record line(s) could not be read", flush=True)
    print("op_costs summary: cond label | ok (failed, ok but not idle or not judged) | rollup.wave ms over ok | "
          "wall ms | cpu ms to idle | worker private MiB once idle (forked n/N, unclear picks) | "
          "serve tree Pss MiB once idle")
    med = lambda xs: round(statistics.median(xs), 1) if xs else None     # noqa: E731
    for (cond, label), recs in sorted(rows.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        ok = [r for r in recs if r.get("ok")]
        # medians over the ok operations that reached idle, began on an idle serve, whose sampler ran whole and whose
        # CPU was judged (no browser process unread or among the serve's); the rest are counted apart
        good = [r for r in ok if r.get("idle_reached") and not r.get("client_cpu_not_judged")
                and not r.get("browser_in_serve") and not r.get("setup_busy") and not r.get("sampler_error")]
        wave = [r["stages"]["rollup.wave"] for r in ok if "rollup.wave" in r.get("stages", {})]
        # a clean pick: forked from the zygote, or the one candidate; more than one spawned candidate may hold a
        # zygote that had not yet said "warm in", so it is counted apart
        picked = [r["worker"] for r in good if r.get("worker")]
        workers = [w for w in picked if w.get("forked") or w.get("candidates") == 1]
        private = [w["private"] / 2**20 for w in workers if w.get("private")]
        forked = sum(1 for w in workers if w.get("forked"))
        pss = [r["serve_pss_bytes"] / 2**20 for r in good
               if r.get("serve_pss_bytes") and not r.get("serve_pss_not_judged")]
        print(f"op_costs summary: {cond} {label} | {len(ok)} ({len(recs) - len(ok)}, {len(ok) - len(good)}) | "
              f"{med(wave)} (n={len(wave)}, {sorted(round(x) for x in wave)}) | {med([r['wall_ms'] for r in good])} | "
              f"{med([r['cpu_idle_ms'] for r in good])} | {med(private)} ({forked}/{len(workers)}, "
              f"{len(picked) - len(workers)} unclear) | {med(pss)}", flush=True)


def sweep() -> int:
    """--sweep, for the caller's exit trap: TERM, then KILL, every process in this script's cgroup outside its own
    chain, each through a pidfd and only while that process is in this cgroup, each signal followed by up to
    SWEEP_WAIT_S for them to go. Exit 0 when none is left, 1 when some still are, 2 when cgroup.procs cannot be
    read (main() also exits 2 before the sweep when this process cannot tell that it sees every process); only 0
    lets the caller remove the temp folder they may write to."""
    cg = own_cgroup()
    try:
        left = strangers(cg)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not left:
                break
            print(f"op_costs --sweep: {signal.Signals(sig).name} to {left}", flush=True)
            for p in left:
                signal_in_cgroup(p["pid"], sig, cg)
            t0 = time.monotonic()
            while left and time.monotonic() - t0 < SWEEP_WAIT_S:
                time.sleep(0.25)
                left = strangers(cg)
    except Stop as e:
        print(f"op_costs --sweep: {e}", flush=True)
        return 2
    if left:
        print(f"op_costs --sweep: still in the cgroup after the KILL: {left}", flush=True)
        return 1
    print("op_costs --sweep: no other process is in the cgroup", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--run", help="the run's folder, which must not exist")
    ap.add_argument("--lock-fd", type=int, default=None, help="an open descriptor every serve inherits")
    ap.add_argument("--sweep", action="store_true", help="end every other process in this cgroup (sweep())")
    a = ap.parse_args(argv)
    # The harness finds its job's processes by pid. children_of and proc_state take a missing /proc/<pid> as a
    # process that ended, so in a pid namespace of its own, or under a /proc mounted with hidepid=2 or 4, a live
    # process can look ended and short figures could pass as judged. The sweep (strangers) passes over a pid whose
    # /proc/<pid>/comm it cannot read, which a pid namespace of its own or hidepid=1, 2 or 4 can cause, so it could
    # call the cgroup empty while a process still runs, and the caller may then remove its temp folder. So the run
    # and the sweep both refuse here unless this process can tell that it sees every process.
    from rsi_core.pidreclaim import sees_all_processes
    if not sees_all_processes():
        print("op_costs: NOT STARTED: rsi_core.pidreclaim.sees_all_processes() is false (not the initial pid "
              "namespace, /proc mounted with a hidepid option, or /proc/self/ns/pid or /proc/self/mountinfo "
              "unreadable), so a live process could read as ended", file=sys.stderr)
        return 2
    if a.sweep:
        return sweep()
    if not a.config or not a.run:
        ap.error("--config and --run go together, unless --sweep")
    with open(a.config) as f:
        cfg = json.load(f)
    rc = run(cfg, a.run, a.lock_fd)
    return 143 if TERMINATING else rc      # a TERM during the summary, after run() chose its rc, counts too


if __name__ == "__main__":
    sys.exit(main())
