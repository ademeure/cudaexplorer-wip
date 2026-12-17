"""Whether the box is too busy for visitors and new accounts: the door's overload rule.

While the box is heavily loaded, the door makes no new account and lets no visitor build, so the people who already
work there keep the room they have (frontdoor.py: Door._new_account and Door._visitor_build). Three readings decide
it, each a small read in /proc or the unit's sibling cgroup: the 1-minute load average for each CPU, the host memory
the kernel says is available as a share of all memory, and, when running inside a delegated systemd unit alongside
the personal front's people/ cgroup, the people's shared memory share and OOM counter. Any reading past its line makes
the box busy, and once triggered the door holds the busy state for HOLD_BUSY_S after readings recover so it does not
flap open immediately after a serve stops or a compile dies.

A box whose /proc or cgroup files cannot be read is never called busy, because this rule only sheds load and must
never lock everyone out by mistake. Readings are cached for READ_EVERY_S, so a crowd of requests reads them once.

Below that line, a loaded box can ask a temporary account for the captcha first (door_temporary.challenge_required,
the captcha file's "load"): pressed() reads the memory really used and the 5-minute load average, cached for
PRESSURE_READ_EVERY_S, and an unreadable reading is not high, for the same reason.
"""
from __future__ import annotations

import os
import threading
import time

#: busy at or above this 1-minute load average for each CPU, as os.cpu_count() counts them, which is
#: threads (24 on the host's 16)
LOAD_PER_CPU_MAX = 1.5
#: busy below this share of MemTotal in MemAvailable (about 9 GB of a 60 GB box)
MEM_AVAILABLE_MIN = 0.15
#: busy above this share of the unit's sibling people/ cgroup memory.max (matches person_cgroups.SHARED_MARK)
PEOPLE_MEM_MAX_SHARE = 7 / 8
#: how long one reading stands
READ_EVERY_S = 2.0
#: how long a busy trigger stays conservative after readings recover (matches RETRY_AFTER_S)
HOLD_BUSY_S = 120.0

#: what a refused request is told: the same words for a sign-up and a visitor's build
BUSY = "The studio is very busy right now, so it makes no new accounts and runs no work for visitors. " \
       "Try again in a few minutes."
CODE = "box_busy"
RETRY_AFTER_S = 120

#: the captcha's load mode (pressed): high at this much memory really used, MemTotal minus MemAvailable, in GiB...
PRESSED_USED_GIB = 75.0
#: ...or at this 5-minute load average for each CPU, as os.cpu_count() counts them (12 on a machine with 16 threads)
PRESSED_LOAD5_PER_CPU = 0.75
#: how long one reading for the captcha stands
PRESSURE_READ_EVERY_S = 10.0

LOADAVG = "/proc/loadavg"
MEMINFO = "/proc/meminfo"
PROC_CGROUP = "/proc/self/cgroup"
CGROUP_FS = "/sys/fs/cgroup"

_last = (float("-inf"), None)          # (monotonic time of the reading, its answer); reset clears the sampler
#: (monotonic time of the reading, (GiB used, 5-minute load)), replaced whole, so pressure() needs no lock
_pressure: tuple = (float("-inf"), (None, None))


class _Sampler:
    """Cached overload reading state: conservative cooldown hold and sibling people/ cgroup OOM watermark."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.hold: "tuple[float, str | None]" = (float("-inf"), None)
        self.last_oom: "int | None" = None

    def reset(self) -> None:
        self.hold = (float("-inf"), None)
        self.last_oom = None

    def people_busy(self) -> "str | None":
        """Why the sibling people/ cgroup is pressed (over PEOPLE_MEM_MAX_SHARE, or its shared cap ran out again since
        the last reading, _shared_ooms), else None."""
        people_dir = _people_cgroup_dir()
        if people_dir is None:
            return None
        try:
            from rsi_core import proc as _rproc
            stats = _rproc.cgroup_memory_stats(people_dir)
        except Exception:
            return None
        oom = _shared_ooms(people_dir)
        if oom is not None:
            if self.last_oom is None:
                self.last_oom = oom
            elif oom > self.last_oom:
                self.last_oom = oom
                return "the people's shared memory limit was reached"
            elif oom < self.last_oom:
                self.last_oom = oom
        current = stats.get("current")
        cap = stats.get("max")
        stat = stats.get("stat")
        if isinstance(current, int) and isinstance(cap, int) and cap > 0:
            inactive = stat.get("inactive_file", 0) if isinstance(stat, dict) else 0
            used = max(0, current - (inactive if isinstance(inactive, int) else 0))
            if used > PEOPLE_MEM_MAX_SHARE * cap:
                return f"the people's memory is at {used * 100 // cap}% of its cap"
        return None


_sampler = _Sampler()


def _shared_ooms(people_dir: str) -> "int | None":
    """How many times the people's shared cap itself ran out: people/'s memory.events.local "oom". It is local, so a
    person who reaches the cap of their own child cgroup counts nowhere here; the hierarchical memory.events would let
    any one person's heavy build close the door to every newcomer. None when unreadable."""
    for line in _read(os.path.join(people_dir, "memory.events.local")).splitlines():
        key, _, value = line.partition(" ")
        if key == "oom" and value.strip().isdigit():
            return int(value)
    return None


def judge(loadavg: str, meminfo: str, cpus: int) -> "str | None":
    """Why the box is busy, by the texts of /proc/loadavg and /proc/meminfo and its CPU count, or None when it is
    not, or when a text does not say."""
    try:
        load = float(loadavg.split()[0])
    except (IndexError, ValueError):
        load = None
    if load is not None and cpus > 0 and load >= LOAD_PER_CPU_MAX * cpus:
        return f"the 1-minute load average is {load:.1f} on {cpus} CPUs"
    total, available = _memory_kib(meminfo)
    if total and available is not None and available < MEM_AVAILABLE_MIN * total:
        return f"{available * 100 // total}% of memory is available"
    return None


def _memory_kib(meminfo: str) -> "tuple[int | None, int | None]":
    """MemTotal and MemAvailable from the text of /proc/meminfo, in KiB, each None when the text does not say."""
    fields = {}
    for line in meminfo.splitlines():
        name, _, rest = line.partition(":")
        if name in ("MemTotal", "MemAvailable"):
            try:
                fields[name] = int(rest.split()[0])
            except (IndexError, ValueError):
                pass
    return fields.get("MemTotal"), fields.get("MemAvailable")


def pressure() -> "tuple[float | None, float | None]":
    """The memory really used, in GiB (MemTotal minus MemAvailable), and the 5-minute load average, each None when its
    file does not say, read at most once in PRESSURE_READ_EVERY_S. Two requests at once may each read: either answer
    stands."""
    global _pressure
    now = time.monotonic()
    at, reading = _pressure
    if now - at < PRESSURE_READ_EVERY_S:
        return reading
    total, available = _memory_kib(_read(MEMINFO))
    used = (total - available) / 2 ** 20 if total and available is not None else None
    try:
        load5 = float(_read(LOADAVG).split()[1])
    except (IndexError, ValueError):
        load5 = None
    if now >= _pressure[0]:                # a reading that took long never replaces a newer one
        _pressure = (now, (used, load5))
    return used, load5


def pressed(used_gib: float = PRESSED_USED_GIB, load5: "float | None" = None) -> bool:
    """Whether the box is loaded enough for a temporary account to take the captcha first: ``used_gib`` or more
    memory really used, or a 5-minute load average of ``load5`` or more (PRESSED_LOAD5_PER_CPU for each CPU when not
    given). A reading that fails is not high."""
    used, load = pressure()
    if load5 is None:
        load5 = PRESSED_LOAD5_PER_CPU * (os.cpu_count() or 0) or None
    return (used is not None and used >= used_gib) or (load is not None and load5 is not None and load >= load5)


def _read(path: str) -> str:
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read(65536)
    except OSError:
        return ""


def _people_cgroup_dir() -> "str | None":
    """Sibling people/ cgroup directory when running inside a delegated systemd unit, else None."""
    text = _read(PROC_CGROUP)
    path = next((line[3:].strip() for line in text.splitlines() if line.startswith("0::")), None)
    if not path:
        return None
    leaf = os.path.normpath(CGROUP_FS + path)
    unit = os.path.dirname(leaf)
    if not unit.endswith((".service", ".scope")) or leaf.endswith((".service", ".scope")):
        return None
    people_dir = os.path.join(unit, "people")
    return people_dir if os.path.isdir(people_dir) else None


def busy() -> "str | None":
    """Why the box is busy now (judge and sibling people/ cgroup), read at most once in READ_EVERY_S, and held for
    HOLD_BUSY_S after a busy reading so the door stays conservative while the box settles."""
    global _last
    with _sampler.lock:
        now = time.monotonic()           # taken under the lock, so a thread that waited for it reads no stale time
        if _last[0] == float("-inf"):
            _sampler.reset()
        if now - _last[0] < READ_EVERY_S:
            return _last[1]
        # Always sample both host /proc and sibling people/ cgroup so the OOM watermark stays current even during host
        # load spikes and never swallows an OOM kill as the first baseline once host load clears.
        host_why = judge(_read(LOADAVG), _read(MEMINFO), os.cpu_count() or 0)
        people_why = _sampler.people_busy()
        why = host_why if host_why is not None else people_why
        if why is not None:
            _sampler.hold = (now + HOLD_BUSY_S, why)
            _last = (now, why)
            return why
        if now < _sampler.hold[0]:
            _last = (now, _sampler.hold[1])
            return _sampler.hold[1]
        _sampler.hold = (float("-inf"), None)
        _last = (now, None)
        return None


def refusal() -> dict:
    """The JSON answer of a request refused for it."""
    return {"error": BUSY, "code": CODE, "retry": True}
