"""Per-person cgroups: each person's serve, and every tool it starts, in a cgroup of its own.

A personal front (people.py:PersonalFront) runs under a systemd unit with Delegate=yes and
DelegateSubgroup= (kernelgod.py:unit_text writes DelegateSubgroup=supervisor), so the serve sits in a
leaf of the unit's cgroup and may make siblings of that leaf. The front makes one sibling, people/,
which holds every person's cgroup. Its memory.max bounds all people together, and its cpu.weight
equals the supervisor leaf's, so the people together take at most an equal share of the CPU from the
owner's side and share it equally among themselves. On a studio whose visitors may build, a second sibling,
guests/, holds the one serve that builds for them (serve/guests.py) under GUEST_LIMITS, with memory the
people's cap gives up, and only where the unit is given the cpu controller (guests_refusal). For each
person's serve the front makes people/kgp-<front>-<random id>, sets its caps, and sends its path with the
serve's configuration. The serve joins it (join()) as the first thing it does with that configuration,
before it starts any thread or process, so everything it starts runs inside it.

The serve's Landlock write rule (toolbox.confine_workspace) refuses every write and directory creation
under /sys/fs/cgroup, and its read rule (personal_backend.confine_reads) refuses listing it. Landlock
does not see clone3's CLONE_INTO_CGROUP, which the serve's seccomp filter refuses
(personal_backend.confine_syscalls, from the isolation guards), so a person cannot leave the cgroup
once those guards are in.

A cgroup guards fairness, not confidentiality, so a host without delegation still serves personal
retention, and status() says why the cgroups are off. Each cgroup is named by a random id, never the
person's, because /proc/self/cgroup shows the name to the person.
"""
from __future__ import annotations

import collections
import contextlib
import mmap
import os
import re
import secrets
import signal
import threading
import time

from rsi_core import pidfd as _pidfd, pidreclaim as _pidreclaim, proc as _proc

FS = "/sys/fs/cgroup"
PROC = "/proc/self/cgroup"
REQUIRED = ("memory", "pids")       # the caps; cpu is enabled too when the unit is given it
PEOPLE = "people"
GUESTS = "guests"
#: The guest serve's cgroup, beside people/: visitors' builds get the lowest CPU weight against the people's 100 and
#: at most two CPUs, a task count a guest build never meets (a build is one worker and a compiler's few processes,
#: and at most two run at once), and GUEST_MEM_MAX, which comes out of the people's shared cap, so the box holds no
#: more than it held for people alone. An out-of-memory kill takes one process (memory.oom.group 0), a compiler
#: rather than the serve, so one visitor's build never ends the others'.
#: 2.5 GiB holds two visitors' first inline-SASS builds at once on a fresh guest serve with a quarter to spare: on
#: the host one such build took the guests from 200 MiB at rest to 877 MiB of anon plus 50 MiB of kernel,
#: page tables and files (its assembler 312 MiB, three nvdisasm 47 MiB each, its worker 312 MiB more), so 1 GiB
#: killed every inline build, and two at once, with a second assembler, come to about 1.6 GiB.
GUEST_MEM_MAX = 2560 << 20
GUEST_LIMITS = {"memory.max": str(GUEST_MEM_MAX), "memory.swap.max": "0", "memory.oom.group": "0",
                "pids.max": "256", "cpu.weight": "1", "cpu.max": "200000 100000"}
#: Inline SASS for up to N arches beside the box's own (guest_build.arch_lanes): N is KSCOPE_GUEST_EXTRA_ARCHES
#: (extra_arches), and each such arch adds GUEST_ARCH_MEM and GUEST_ARCH_PIDS to the guests' cgroup (guest_limits).
#: An arch lane's worker loads its arch's scheduler from the release's guest folder (serve/guest_sched.py) in 5.0 to
#: 6.4 s and holds 705 to 868 MiB after it, and a worker and its children came to at most 1.85e9 B through a first
#: build (sm_107a, on the host). Each lane's share is 2,048 MiB, about 16% above that
#: peak. N is 2, as the owner asked for guests, and 0 turns the lanes off. The front
#: takes the lanes' shares out of the people's cap with GUEST_MEM_MAX when it starts (PersonCgroups), live or idle.
GUEST_EXTRA_ARCHES_DEFAULT, GUEST_EXTRA_ARCHES_ALL = 2, 5
GUEST_ARCH_MEM, GUEST_ARCH_PIDS = 2048 << 20, 64
EXTRA_ARCHES_ENV = "KSCOPE_GUEST_EXTRA_ARCHES"
MEM_ENV = "KSCOPE_PERSON_MEM_MAX"
PEOPLE_MEM_ENV = "KSCOPE_PEOPLE_MEM_MAX"
# Tasks, threads included. On the host an idle person's serve held 9 and an nvcc build
# peaked at 30, so this stops a fork bomb long before the box's own limit while no real build meets it.
PIDS_MAX = 4096
# kgp-<the owning front's pid>-<its start time>-<random>: a front removes only the cgroups of a front that
# is gone, so a second front starting in the same unit never takes the first one's people
_NAME = re.compile(r"kgp-([0-9]+)-([0-9]+)-[0-9a-f]+\Z")
_EMPTY_S = 2.0          # how long a kill waits for the killed processes to leave their cgroups
# Past this share of the people's shared cap, the front stops idle people's serves (over_mark()).
SHARED_MARK = 7 / 8
# The people's memory.high, halfway from the mark to the cap: past it the kernel slows the people's allocations and
# reclaims, rather than kill a process at the cap, while the front's relief takes idle memory back.
SHARED_HIGH = 15 / 16
# cpu_pressure(): the window a person's CPU use is measured over (the one the kernel's own "avg10" reading
# has), and how close to the heaviest person's use a person must be to count as held to the same share.
CPU_WINDOW_S = 10.0
NEAR_HEAVIEST = 0.8
# The compilers the front may kill to make room (heavy_compilers(), stop_compiler()), by the name the kernel gives
# each process (its comm): the two that hold a heavy build's memory. nvcc only drives them, so killing it frees
# little, and the host compilers stay small.
COMPILERS = frozenset({"cicc", "ptxas"})


class Off(Exception):
    """Why this front makes no per-person cgroups."""


def _pages(n):
    return n // mmap.PAGESIZE * mmap.PAGESIZE     # the kernel keeps whole pages


def _parse_size(name: str, raw: str):
    """``raw`` (a size like 16G; 0 is no cap) in whole pages, or None for no cap."""
    m = re.fullmatch(r"([0-9]+)([KMGT]?)I?B?", raw.upper())
    cap = m and int(m.group(1)) * 1024 ** " KMGT".index(m.group(2) or " ")
    if not m or 0 < cap < mmap.PAGESIZE:
        raise ValueError(f"personal_cgroup_memory: {name}={raw!r} is not a size like 16G (0 is no cap)")
    return _pages(cap) or None


#: each person's cap on a public front that sets none: strangers sign up there, and a quarter of a
#: large box each lets a few of them reach the people's total and get one another's builds killed. The heaviest
#: known build (CuTe example 79a, sm_120a) finished under it in three runs (the host): the cgroup peaked at
#: 5.8 GiB with the person idle and at the cap, held there by reclaim of page cache, straight after their starting
#: install. So it has no headroom for that case, and a kill there ends that person's serve alone. A self-hosted
#: studio is public when it is page-only (kernelgod.py:serve_env); any other sets KSCOPE_PERSON_MEM_MAX to get one.
PUBLIC_MEM_MAX = 8 << 30


def memory_max(environ=None):
    """Each person's memory cap in bytes: KSCOPE_PERSON_MEM_MAX (a size like 16G, 0 is no cap), else a
    quarter of the memory this serve may use (rsi_core.proc.effective_ram_bytes), and on a public front
    (KSCOPE_PUBLIC=1) at most PUBLIC_MEM_MAX. None is no cap."""
    environ = os.environ if environ is None else environ
    raw = environ.get(MEM_ENV, "").strip()
    if raw:
        return _parse_size(MEM_ENV, raw)
    from rsi_core import proc
    quarter = proc.effective_ram_bytes() // 4
    if environ.get("KSCOPE_PUBLIC", "").strip() == "1":
        quarter = min(quarter, PUBLIC_MEM_MAX) if quarter else PUBLIC_MEM_MAX
    return _pages(quarter) or None


def shared_max(environ=None):
    """All people's memory together: KSCOPE_PEOPLE_MEM_MAX (a size like 24G, 0 is no cap), which an owner
    sets to what the box can really spare (kernelgod people --memory-max), else three quarters of the
    memory this serve may use, so the owner's side keeps a quarter however many people are busy. None
    when the box's memory is unknown."""
    raw = (os.environ.get("KSCOPE_PEOPLE_MEM_MAX", "") if environ is None
           else environ.get(PEOPLE_MEM_ENV, "")).strip()
    if raw:
        return _parse_size(PEOPLE_MEM_ENV, raw)
    from rsi_core import proc
    return _pages(proc.effective_ram_bytes() * 3 // 4) or None


def extra_arches(environ=None) -> int:
    """How many arches beside the box's own a visitor's inline SASS may build for: KSCOPE_GUEST_EXTRA_ARCHES, a count
    from 0 (the box's own alone) or "all" (each of guest_build.GUEST_ARCHES), at most GUEST_EXTRA_ARCHES_ALL;
    GUEST_EXTRA_ARCHES_DEFAULT when unset, or when not one of those, which the front's log names (PersonCgroups)."""
    raw = (os.environ.get("KSCOPE_GUEST_EXTRA_ARCHES", "") if environ is None
           else environ.get(EXTRA_ARCHES_ENV, "")).strip().lower()
    if raw == "all":
        return GUEST_EXTRA_ARCHES_ALL
    if raw.isdigit():
        return min(int(raw), GUEST_EXTRA_ARCHES_ALL)
    return GUEST_EXTRA_ARCHES_DEFAULT


def guest_limits(arches: int) -> dict:
    """GUEST_LIMITS for a guest serve with ``arches`` arch lanes beside its own arch's (extra_arches)."""
    return {**GUEST_LIMITS, "memory.max": str(GUEST_MEM_MAX + arches * GUEST_ARCH_MEM),
            "pids.max": str(int(GUEST_LIMITS["pids.max"]) + arches * GUEST_ARCH_PIDS)}


def guest_arches_fitting(asked: int, shared) -> int:
    """The most arch lanes, at most ``asked``, whose memory the people's cap ``shared`` can give up and keep as much
    for people (guests_refusal's rule), 0 when not even one fits; ``asked`` where there is no cap (None)."""
    if shared is None:
        return asked
    fits = (shared - 2 * GUEST_MEM_MAX) // (2 * GUEST_ARCH_MEM)
    return max(0, min(asked, fits))


def _arches_said(asked: int, got: int, environ=None) -> str:
    """The front's log line on the guests' arch lanes: how many it keeps, and why fewer than asked."""
    raw = (os.environ if environ is None else environ).get(EXTRA_ARCHES_ENV, "").strip()
    others = "alone" if got == 0 else f"and up to {got} other{'' if got == 1 else 's'}"
    said = (f"visitors' inline SASS builds for the box's own arch {others} "
            f"(guests' cap {int(guest_limits(got)['memory.max']) >> 20} MiB)")
    if raw and raw.lower() != "all" and not raw.isdigit():
        said += f"; {EXTRA_ARCHES_ENV}={raw!r} is not a count or \"all\", so the default {asked} was asked for"
    elif raw.isdigit() and int(raw) > GUEST_EXTRA_ARCHES_ALL:
        said += f"; {EXTRA_ARCHES_ENV}={raw} asks for more than the {GUEST_EXTRA_ARCHES_ALL} other arches there are"
    if got < asked:
        said += (f"; {asked} were asked for, but the people's memory cap cannot give up more and keep as much for "
                 "people")
    return said


def limits(environ=None) -> dict:
    """{cgroup file: value} for each person's cgroup. An out-of-memory kill takes the whole cgroup
    (memory.oom.group), so no tool outlives its serve, and a capped person cannot spill into the
    shared swap (memory.swap.max, where the kernel accounts swap)."""
    cap = memory_max(environ)
    return {**({"memory.max": str(cap)} if cap else {}), "memory.swap.max": "0",
            "memory.oom.group": "1", "pids.max": str(PIDS_MAX)}


def _read(path, name):
    with open(os.path.join(path, name)) as stream:
        return stream.read()


def _write(path, name, value):
    with open(os.path.join(path, name), "w") as stream:
        stream.write(value)


def _rmdir(path):
    os.rmdir(path)      # a cgroup goes with rmdir alone, its interface files with it


def _events(path, name):
    """{key: count} from a cgroup's flat-keyed events file, {} when it cannot be read."""
    return _proc.cgroup_events(path, name)


def memory_of(path):
    """(the bytes held, memory.max, oom_kill) of the cgroup at ``path``, read now: the bytes held leave out the page
    cache the kernel can drop, which a cgroup keeps charged after its processes are gone (PersonCgroups.used), or keep
    memory.current whole when memory.stat cannot be read, and are 0 when memory.current cannot be;
    memory.max is None where there is no cap, and oom_kill None when it cannot be read, which is no
    kill. The guest serve's relay watches its cgroup by it (serve/guests.py)."""
    stats = _proc.cgroup_memory_stats(path)
    current = 0 if stats["current"] is None else stats["current"]
    if stats["stat"] is not None:
        current -= stats["stat"].get("inactive_file", 0)
    oom = None if stats["events"] is None else stats["events"].get("oom_kill")
    return current, stats["max"], oom


def kill_and_wait(*paths):
    """Kill every process in the cgroups at ``paths`` and wait, at most _EMPTY_S, for them to leave, so a process that
    joins one next is not charged beside what the killed ones still hold. A refused kill is left to the wait, and a
    cgroup whose events file cannot be read raises, as it did when this module read the file itself."""
    _proc.cgroup_kill_and_wait(*paths, timeout_s=_EMPTY_S, poll_s=0.01, write=_write)


def _size(n):
    return f"{n / (1 << 30):.1f} GiB"


def _started(pid):
    """The kernel's start time of ``pid`` (/proc/<pid>/stat field 22), None when it is gone."""
    t = _pidreclaim.start_time(pid)
    return None if t == "x" else t


def _process(pid):
    """(name, start time in clock ticks, resident bytes) of ``pid`` from /proc/<pid>/stat, or None when it is
    gone. The name is the one between the first "(" and the last ")", since a process may put either in it."""
    try:
        with open(f"/proc/{pid}/stat") as stream:
            text = stream.read()
        head, _, tail = text.rpartition(")")
        fields = tail.split()
        return head.partition("(")[2], int(fields[19]), int(fields[21]) * mmap.PAGESIZE
    except (OSError, IndexError, ValueError):
        return None


def _members(path):
    """The pids in the cgroup at ``path`` (its cgroup.procs), as this process's pid namespace numbers them."""
    return _proc.cgroup_procs(path)


def _gone(name):
    """Whether the front that made the cgroup ``name`` has exited (always, for a name of no front)."""
    m = _NAME.fullmatch(name)
    return m is None or _started(m.group(1)) != m.group(2)


#: descriptors of this person's cgroup's memory.current and memory.stat and of the people's shared cgroup's
#: memory.current, memory.stat and memory.max, which join() opens before the read jail hides /sys/fs/cgroup
#: (None for one it could not open). Every process of the serve sits in that cgroup and its forks inherit
#: them, so each reads what the kernel charges (charged(), people_short()).
_MEMORY_FDS: dict = {}
_MEMORY_PATHS: dict = {}
#: what joined() answers: whether this serve is in a person's cgroup of its own, and whether that shares the CPU
_JOINED: dict = {"on": False}


def join(path):
    """In a person's serve, before it uses its configuration: move this process into its cgroup. A process
    moving itself names no pid, so a pid the kernel has given to another process cannot be moved instead."""
    if path:
        _write(path, "cgroup.procs", "0")
        try:
            cpu = "cpu" in _read(path, "cgroup.controllers").split()
        except OSError:
            cpu = False
        try:
            memory = _read(path, "memory.max").strip() != "max"
        except OSError:
            memory = False
        _JOINED.update(on=True, cpu=cpu, memory=memory)
        for fd in _MEMORY_FDS.values():
            if fd is not None:
                os.close(fd)
        _MEMORY_FDS.clear()
        _MEMORY_PATHS.clear()
        people = os.path.dirname(os.path.normpath(path))
        _MEMORY_PATHS.update(current=os.path.join(path, "memory.current"), stat=os.path.join(path, "memory.stat"),
                             people=os.path.join(people, "memory.current"),
                             people_stat=os.path.join(people, "memory.stat"),
                             people_max=os.path.join(people, "memory.max"))
        reopen()


def joined() -> dict:
    """In a person's serve, for its status: ``{"on": True, "cpu": whether the cgroup shares the CPU, "memory":
    whether it has a memory cap of its own (none with KSCOPE_PERSON_MEM_MAX=0)}`` once join() moved it into its
    own cgroup, else ``{"on": False}``: the box gave the front no delegation, so this
    person has no memory cap, no process limit and no CPU share of their own."""
    return dict(_JOINED)


def reopen():
    """Open the counters join() named again, by their paths as this process sees them now. A serve
    calls it once it has entered its own view of the filesystem (person_view.py): a descriptor from
    before the view belongs to the box's writable mount, and its file's mode could be changed
    through it, which for the people's shared counters would blind every other serve."""
    for key, at in _MEMORY_PATHS.items():
        if _MEMORY_FDS.get(key) is not None:
            os.close(_MEMORY_FDS[key])
        try:
            _MEMORY_FDS[key] = os.open(at, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            _MEMORY_FDS[key] = None


def _held(key):
    """The text of the counter join() kept for ``key``, or None when it has none or cannot read it."""
    fd = _MEMORY_FDS.get(key)
    if fd is None:
        return None
    try:
        return os.pread(fd, 1 << 16, 0).decode("ascii")
    except (OSError, UnicodeDecodeError):
        return None


def _working_set(current, stat):
    """memory.current less the inactive file pages the kernel drops before it reaches the cap, as
    over_mark counts it; None when either cannot be read. A cgroup with no memory.high keeps its page
    cache until the cap, so the raw count stayed past half the cap once a person's builds had read
    enough files, and every warm worker was retired."""
    try:
        used = int(_held(current))
        inactive = int(dict(line.split() for line in _held(stat).splitlines()).get("inactive_file", 0))
    except (TypeError, ValueError, AttributeError):
        return None
    return max(0, used - inactive)


def charged():
    """The bytes the kernel charges this person's serve's cgroup now, page cache it can drop left out,
    or None outside one or when it cannot be read."""
    return _working_set("current", "stat") if _MEMORY_FDS else None


def people_short(grows):
    """Whether ``grows`` more bytes would take the people's shared cgroup past SHARED_MARK of its cap, the
    mark where the front stops idle people's serves. False outside a person's cgroup or with no shared
    cap; True when its counters cannot be read, as an unreadable usage counts as full."""
    if not _MEMORY_FDS:
        return False
    cap = _held("people_max")
    if cap is not None and cap.strip() == "max":
        return False
    used = _working_set("people", "people_stat")
    try:
        return used is None or used + grows > int(cap) * SHARED_MARK
    except (TypeError, ValueError):
        return True


def delegated_root(fs=None, proc=None):
    """(the cgroup of the systemd unit this serve runs in, the serve's own leaf, whether cpu is shared),
    with memory and pids (and cpu when the unit is given it) enabled for the unit's children. Off when the serve does not sit in a subgroup
    of a unit (DelegateSubgroup=), which only a delegated unit has, or when the unit refuses this
    serve's writes."""
    fs, proc = fs or FS, proc or PROC
    try:
        lines = _read("", proc).splitlines()
    except OSError as exc:
        raise Off(f"{proc} is unreadable ({exc.strerror})") from None
    path = next((line[3:] for line in lines if line.startswith("0::")), None)
    if path is None or not os.path.isfile(os.path.join(fs, "cgroup.controllers")):
        raise Off(f"the host has no cgroup v2 hierarchy at {fs}")
    leaf = os.path.normpath(fs + path)
    unit = os.path.dirname(leaf)
    if not unit.endswith((".service", ".scope")) or leaf.endswith((".service", ".scope")) \
            or re.fullmatch(r"user@[0-9]+\.service", os.path.basename(unit)):
        raise Off(f"the serve runs in {path}, not in a subgroup of a delegated systemd unit; start it "
                  "under a unit with Delegate=yes and DelegateSubgroup=")
    if not os.path.isdir(leaf):
        # a cgroup2 mount of a subtree, seen from outside its cgroup namespace
        raise Off(f"the serve's cgroup {path} is not at {leaf}")
    try:
        given = _read(unit, "cgroup.controllers").split()
        missing = [c for c in REQUIRED if c not in given]
        if missing:
            raise Off(f"the unit's cgroup is not given the {' and '.join(missing)} controller")
        enabled = _read(unit, "cgroup.subtree_control").split()
        wanted = " ".join("+" + c for c in ("cpu", *REQUIRED) if c in given and c not in enabled)
        if wanted:
            _write(unit, "cgroup.subtree_control", wanted)
    except OSError as exc:
        raise Off(f"the unit's cgroup {unit[len(fs):]} is not delegated to this serve ({exc.strerror})") from None
    return unit, leaf, "cpu" in given


def _guest_cgroup(unit, caps):
    """guests/ in the unit's cgroup, made or emptied of a front that is gone, with ``caps`` (guest_limits) -> its
    path."""
    path = os.path.join(unit, GUESTS)
    os.makedirs(path, exist_ok=True)
    kill_and_wait(path)                             # a guest serve a front that is gone left behind
    for key, value in caps.items():
        if key != "memory.swap.max" or os.path.exists(os.path.join(path, key)):
            _write(path, key, value)
    return path


def guests_refusal(cpu, shared):
    """Why the guest serve gets no cgroup here, or None: guests/ needs the CPU controller, whose cpu.weight and cpu.max
    keep visitors' builds below people's, and a people's cap (``shared``, None for none) that keeps at least as much
    for people as it gives up to visitors."""
    if not cpu:
        return "the unit's cgroup is not given the cpu controller, which holds visitors' builds below people's"
    if shared is not None and shared < 2 * GUEST_MEM_MAX:
        return (f"the people's memory cap ({shared >> 20} MiB) cannot give up {GUEST_MEM_MAX >> 20} MiB to visitors' "
                "builds and keep as much for people")
    return None


class PersonCgroups:
    """The front's per-person cgroups under ``root`` (the unit's people/), or None and ``why`` they are off."""

    def __init__(self, fs=None, proc=None, environ=None, guests=False):
        self.root, self.why, self.limits, self._left, self._born = None, None, {}, set(), {}
        # the guest serve's cgroup, with ``guests`` (guest_limits), or None and ``guests_off`` saying why not; and its
        # arch lanes, the most of those KSCOPE_GUEST_EXTRA_ARCHES asks for whose memory the people's cap can give up
        # and keep as much (guest_arches_fitting), with the front's log line saying so
        self.guests, self.guests_off = None, None if guests else "the front was started without visitors' builds"
        self.guest_arches, self.guest_arches_said = 0, None
        # set before the cgroups come on, so a front whose cgroups stay off can answer the loop's questions every
        # second; a later step that turns them off can leave these set, and every reader checks root first
        self.leaf, self.shared, self.cpu = None, None, False
        self._cpu_samples = collections.deque()     # (when, each person's CPU microseconds), for cpu_pressure()
        unit = None
        self._mu = threading.Lock()
        try:
            unit, self.leaf, self.cpu = delegated_root(fs, proc)
            self.limits = limits(environ)
            self.shared = shared_max(environ)
            if guests:
                # the guests' memory comes out of the people's cap, never on top of it (guests_refusal)
                self.guests_off = guests_refusal(self.cpu, self.shared)
                if self.guests_off is None:
                    asked = extra_arches(environ)
                    self.guest_arches = guest_arches_fitting(asked, self.shared or None)
                    if self.shared:
                        self.shared -= int(guest_limits(self.guest_arches)["memory.max"])
                    self.guest_arches_said = _arches_said(asked, self.guest_arches, environ)
            people = os.path.join(unit, PEOPLE)
            os.makedirs(people, exist_ok=True)
            # no cap writes "max", so a cap an earlier start wrote does not stay behind
            _write(people, "memory.max", str(self.shared) if self.shared else "max")
            _write(people, "memory.high", str(int(self.shared * SHARED_HIGH)) if self.shared else "max")
            if self.cpu:
                _write(people, "cpu.weight", "100")         # the supervisor leaf's, the kernel's default
            _write(people, "cgroup.subtree_control", " ".join(
                "+" + c for c in ("cpu", *REQUIRED) if c != "cpu" or self.cpu))
            stale = [name for name in os.listdir(people) if name.startswith("kgp-") and _gone(name)]
            if _started(os.getpid()) is None:
                raise Off("this front cannot read its own start time, which names its people's cgroups")
            if guests and self.guests_off is None:
                self.guests = _guest_cgroup(unit, guest_limits(self.guest_arches))
        except (Off, ValueError) as exc:        # ValueError: a bad KSCOPE_PERSON_MEM_MAX, named
            self.why = self.guests_off = str(exc)
            return
        except OSError as exc:
            self.why = self.guests_off = f"the people's cgroup could not be made in {unit} ({exc.strerror})"
            return
        self.root = people
        self._owner = f"{os.getpid()}-{_started(os.getpid())}"
        # A front that is gone left these: its people's leftover tools are stopped and their cgroups removed.
        self._kill(stale)
        with self._mu:
            self._left.update(stale)
        self.sweep()

    @property
    def person_max(self):
        """The memory cap a person's serve sizes itself by, None when there is none."""
        return int(self.limits["memory.max"]) if "memory.max" in self.limits else None

    def status(self) -> dict:
        if self.root is None:
            return {"on": False, "why": self.why}
        with self._mu:
            left = len(self._left)
        return {"on": True, "limits": dict(self.limits), "shared_memory_max": self.shared,
                "cpu_shared": self.cpu, "leftover": left}

    def prepare(self) -> "str | None":
        """A new cgroup with the caps for one person's serve, which the serve joins itself (join()) ->
        its name, or None when the cgroups are off. OSError when it cannot, with nothing left behind."""
        if self.root is None:
            return None
        name = f"kgp-{self._owner}-{secrets.token_hex(6)}"
        path = os.path.join(self.root, name)
        os.mkdir(path)
        try:
            for key, value in self.limits.items():
                if key != "memory.swap.max" or os.path.exists(os.path.join(path, key)):
                    _write(path, key, value)
        except OSError:
            with contextlib.suppress(OSError):
                _rmdir(path)
            raise
        with self._mu:
            self._born[name] = self.counts(name)
        return name

    def path(self, name):
        return None if self.root is None or name is None else os.path.join(self.root, name)

    def counts(self, name):
        """This person's cap counters now, to compare a request's or a serve's end against (hit()):
        (kills by the kernel, out-of-memory events at their own cap, failed forks, out-of-memory events at
        the people's shared cap). None when the cgroups are off."""
        if self.root is None or name is None:
            return None
        memory = _events(os.path.join(self.root, name), "memory.events")
        tasks = _events(os.path.join(self.root, name), "pids.events")
        return (memory.get("oom_kill", 0), memory.get("oom", 0), tasks.get("max", 0),
                _events(self.root, "memory.events").get("oom", 0))

    def hit(self, name, before, tasks=True):
        """(code, sentence) for the cap that stopped this person since ``before`` (counts()), or None. The
        kernel's kill names the person's own cap when they reached it, the people's shared cap when that
        was reached, and else the machine; a failed fork names the tasks cap, unless ``tasks`` is False."""
        now = self.counts(name)
        if now is None or before is None:
            return None
        if now[0] > before[0]:
            if now[1] > before[1] and self.person_max:
                why = f"it used all of its memory, {_size(self.person_max)}"
            elif now[3] > before[3] and self.shared:
                why = f"all workspaces together used their shared memory, {_size(self.shared)}"
            else:
                why = "the machine ran out of memory"
            return ("personal_memory_cap", f"Your workspace was stopped because {why}; its next request "
                    "starts it again.")
        if tasks and now[2] > before[2]:
            return ("personal_pids_cap", "Your workspace could not start a process because it already "
                    f"runs {PIDS_MAX} tasks, its limit.")
        return None

    def _kill(self, names):
        kill_and_wait(*(os.path.join(self.root, name) for name in names))

    def release(self, name):
        """After the person's serve is reaped: the cap that stopped it, if one did (hit()), and its
        cgroup emptied and removed. One that will not go yet is retried by sweep()."""
        if self.root is None or name is None:
            return None
        with self._mu:
            born = self._born.pop(name, None)
        # memory.oom.group: a kill by the kernel ended the serve; a failed fork never stops a serve
        capped = self.hit(name, born, tasks=False)
        self._kill([name])
        with self._mu:
            self._left.add(name)
        self.sweep()
        return capped

    def over_mark(self):
        """Whether the people together hold more than SHARED_MARK of their shared cap, page cache the kernel
        can drop left out. Each person's warm workers fit that person's own cap but nothing bounds them all
        together, and at the shared cap the kernel kills a whole person's serve, busy or not, so above the
        mark the front stops idle people's serves (people.py:PersonalFront._relieve_shared_cap). False when
        the cgroups are off, the shared cap is unset or a file cannot be read."""
        return (self.memory_share() or 0.0) > SHARED_MARK

    def heavy_compilers(self, names, over):
        """The compilers (COMPILERS) in the person cgroups ``names`` that hold more than ``over`` bytes resident,
        youngest first, each as (start time, resident bytes, name, cgroup name, pid). The pids are this front's,
        whatever pid namespace a person's serve runs in. [] when the cgroups are off."""
        if self.root is None:
            return []
        found = []
        for cgroup in names:
            for pid in _members(self.path(cgroup)):
                seen = _process(pid)
                if seen is not None and seen[0] in COMPILERS and seen[2] > over:
                    found.append((seen[1], seen[2], seen[0], cgroup, pid))
        return sorted(found, reverse=True)

    def stop_compiler(self, cgroup, pid, started, over):
        """Kill ``pid`` with SIGKILL if it is still the compiler heavy_compilers() found in ``cgroup``, started at
        ``started``, and still holds more than ``over`` bytes resident -> whether it was killed. A pidfd holds the
        process first, so one the kernel gave the pid to meanwhile is never signalled: /proc is read for the
        process the pidfd holds while it lives (a reused pid has a later start time), and the signal goes through
        the pidfd, to that process or to none."""
        try:
            with _pidfd.PidFd(pid) as pfd:
                seen = _process(pid)
                if seen is None or seen[0] not in COMPILERS or seen[1] != started or seen[2] <= over \
                        or pid not in _members(self.path(cgroup)):
                    return False
                pfd.send_signal(signal.SIGKILL)
                return True
        except OSError:
            return False

    def memory_share(self):
        """The people's memory together over their shared cap, page cache the kernel can drop left out, or
        None when the cgroups are off, the shared cap is unset or a file cannot be read."""
        used = self.used() if self.shared else None
        return None if used is None else used / self.shared

    def used(self, name=None):
        """The bytes the people together hold now, or the person whose cgroup is ``name``, page cache the
        kernel can drop left out, or None when the cgroups are off or a file cannot be read."""
        if self.root is None:
            return None
        path = self.root if name is None else os.path.join(self.root, name)
        stats = _proc.cgroup_memory_stats(path, ("current", "stat"))
        if stats["current"] is None or stats["stat"] is None:
            return None
        return stats["current"] - stats["stat"].get("inactive_file", 0)

    def anon(self, name):
        """The anonymous memory of the person whose cgroup is ``name``: what stopping their serve gives back, since a
        cgroup's page cache stays charged to its parent when it goes (release). None when it cannot be read."""
        if self.root is None:
            return None
        stats = _proc.cgroup_memory_stats(os.path.join(self.root, name), ("stat",))
        return None if stats["stat"] is None else stats["stat"].get("anon")

    def cpu_pressure(self):
        """How long people's work waits for a thread, as far as more than one person causes it: the second
        highest of the own readings (the percent of the last 10 s in which a task of that person waited, their
        cgroup's cpu.pressure) among the people who used about as much CPU as the heaviest person over the same
        10 s (at least NEAR_HEAVIEST of it), or 0 with fewer than two of them.

        Waiting alone cannot tell a busy box from one busy person: someone who runs more work than there are
        threads waits a lot, and makes a light neighbour wait a little (7 to 12 % measured on a 4-thread
        rehearsal). Use can. The cgroups give each person an equal weight, so when threads run short everyone
        who wants more than their share is held to the same amount, which is the most anyone gets. A person
        well under the heaviest one's use has all they asked for: their waiting is that one person's doing and
        does not count. Two people at the top who both wait are the box running out, whoever else is on it.
        So no one person's load raises the level for the others (box_level.py), however many light people
        share the box, and a person alone reads 0.

        Each call adds a sample, so it reads 0 until one is a second old. A cgroup made since the oldest
        sample had used nothing then. None when the cgroups are off."""
        from rsi_core.proc import cpu_pressure
        if self.root is None:
            return None
        now, used, waits = time.monotonic(), {}, {}
        try:
            names = [n for n in os.listdir(self.root) if _NAME.match(n)]
        except OSError:
            names = []
        for name in names:
            person = os.path.join(self.root, name)
            try:
                stat = dict(line.split()[:2] for line in _read(person, "cpu.stat").splitlines())
                used[name] = int(stat["usage_usec"])
            except (OSError, ValueError, KeyError):
                continue
            waits[name] = cpu_pressure(os.path.join(person, "cpu.pressure")) or 0.0
        samples = self._cpu_samples
        samples.append((now, used))
        while len(samples) > 2 and now - samples[1][0] >= CPU_WINDOW_S:
            samples.popleft()                       # keep one sample at least the window old
        then, before = samples[0]
        if now - then < 1.0:
            return 0.0
        threads = {n: max(0, used[n] - before.get(n, 0)) / 1e6 / (now - then) for n in used}
        most = max(threads.values(), default=0.0)
        if most <= 0:
            return 0.0
        top = sorted((waits[n] for n, t in threads.items() if t >= NEAR_HEAVIEST * most), reverse=True)
        return top[1] if len(top) > 1 else 0.0

    def sweep(self):
        """Remove each released or stale cgroup that is empty now."""
        with self._mu:
            names = list(self._left)
        for name in names:
            try:
                _rmdir(os.path.join(self.root, name))
            except FileNotFoundError:
                pass
            except OSError:
                continue
            with self._mu:
                self._left.discard(name)
