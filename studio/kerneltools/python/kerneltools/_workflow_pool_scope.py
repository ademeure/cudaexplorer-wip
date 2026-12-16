"""Slot sizing, memory pressure tiers, and cgroup scope helpers extracted from workflow_pool."""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Optional

from kerneltools.knobs import env_float, env_int
from rsi_core import serve_mode
from rsi_core.proc import RESIDENT_HELPER_ENV


def _wp():
    """kerneltools.workflow_pool, looked up when called, so that a test's patch of a name there
    reaches the code moved out of it: this module's, and _workflow_pool_identity's and
    _workflow_pool_serve's, which import this helper."""
    mod = sys.modules.get(__package__ + '.workflow_pool' if __package__ else 'kerneltools.workflow_pool')
    if mod is None:
        from . import workflow_pool as mod
    return mod


def pool_dir(*, create=True) -> Optional[Path]:
    owner = serve_mode.local_memo_owner()
    if owner is not None:
        if owner[0] is None:
            return None
        private = str(Path(owner[0]) / 'wf')
    else:
        private = None
    raw = os.environ.get("KBOX_WORKFLOW_POOL_DIR")
    if private:
        base = Path(private)
    elif raw:
        base = Path(raw).expanduser()
    else:
        cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        base = Path(cache) / "kernelbox" / "workflow-pool"
    if not create:
        return base.absolute()
    try:
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(base, 0o700)
    except OSError:
        return None
    return base


def enabled() -> bool:
    return os.environ.get("KBOX_WORKFLOW_POOL", "1").strip().lower() not in (
        "0", "off", "no", "false")


def _env_int(name: str, default: int, low: int = 0) -> int:
    return env_int(name, default, low=low, low_mode="clamp")


def _env_float(name: str, default: float, low: float = 5.0) -> float:
    return env_float(name, default, low=low, low_mode="clamp")


# Under a cgroup limit below RAM, one slot per this many GiB of the limit (the request when
# memory.low sets one: Modal may kill past it), both tiers together. A worker may reach 3 GB plus
# its `sass serve` children; a 4/32 GiB Modal studio gets 1 slot, a 16/32 GiB one 4.
_SLOT_GB_DEFAULT = 4.0
# An idle worker leaves early while free room is under limit / this (as KernelScope's serve does):
# a short worker at its next tick, a warm one after a grace, so short goes first.
_PRESSURE_SHARE = 8
_WARM_PRESSURE_GRACE_S = 60.0


def _slot_gb() -> float:
    """GiB of the container's limit per slot; 0 turns the container rules off."""
    v = env_float("KBOX_WORKFLOW_SLOT_GB", _SLOT_GB_DEFAULT, low=0.0,
                  low_mode="clamp")
    return v if v == v and v != float("inf") else _SLOT_GB_DEFAULT


def _container_limit() -> Optional[int]:
    """min(memory.max, memory.high, the request) when the cgroup bounds this process below RAM
    and the rules are on, else None (a broken read included: the count tiers hold)."""
    if _slot_gb() <= 0:
        return None
    try:
        from rsi_core import proc as _rproc
        return _rproc.container_memory_bound()
    except Exception:       # noqa: BLE001 — never take a batch down
        pass
    return None


def _memory_slots() -> Optional[int]:
    """The slot cap the container's memory sets (at least 1), or None."""
    lim = _container_limit()
    if lim is None:
        return None
    return max(1, int(lim // (_slot_gb() * (1 << 30))))


def _memory_pressed() -> bool:
    lim = _container_limit()
    if lim is None:
        return False
    try:
        from rsi_core import proc as _rproc
        room = _rproc.cgroup_memory_headroom(request=True)
    except Exception:       # noqa: BLE001
        return False
    # a bound of 0 (a cgroup file that does not read) never presses: _memory_slots already caps it at 1
    return room is not None and room < lim // _PRESSURE_SHARE


def _tier_counts() -> tuple:
    """(warm slots, short slots), cut to the container slot cap, short tier first."""
    warm = _env_int("KBOX_WORKFLOW_WARM_WORKERS", 2)
    short = _env_int("KBOX_WORKFLOW_WORKERS", 8)
    cap = _memory_slots()
    if cap is not None:
        warm = min(warm, cap)
        short = min(short, max(0, cap - warm))
    return warm, short


def _warm_workers() -> int:
    return _tier_counts()[0]


def _warm_idle_s() -> float:
    return _env_float("KBOX_WORKFLOW_WARM_IDLE_S", 7200.0)


def _workers_cap() -> int:
    return _tier_counts()[1]


def _idle_s() -> float:
    return _env_float("KBOX_WORKFLOW_IDLE_S", 120.0)


def _total_slots() -> int:
    return max(1, sum(_tier_counts()))


def capacity() -> int:
    """The ordinary resident pool's existing memory and slot bound."""
    return _wp()._total_slots()


def _slot_idle_s(i: int) -> float:
    return _warm_idle_s() if i < _warm_workers() else _idle_s()


def _live_wait_s() -> float:
    """How long a batch waits for a live worker busy with a sibling batch of this process before
    it starts a cold one: about one cold start (a spawn loads for 8-10 s, the slot logs' warm-up),
    while a small function's shard batch frees its worker in about a second. 0: never wait."""
    return _env_float("KBOX_WORKFLOW_LIVE_WAIT_S", 8.0, low=0.0)


def _slot_pressure_grace_s(i: int) -> float:
    """How long slot ``i``'s idle worker stays while free room is short: warm grace, else 0."""
    return _WARM_PRESSURE_GRACE_S if i < _warm_workers() else 0.0


def _cubin_arch(path: str) -> Optional[str]:
    """A cubin's arch (``sm_103a``) from its ELF e_flags; duplicated from sass_workflow so the
    client never imports the workflow to spawn a worker. None for a non-ELF file."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(0x34)
    except OSError:
        return None
    if len(hdr) < 0x34 or hdr[:4] != b"\x7fELF" or not hdr[0x31]:
        return None
    sm = hdr[0x31]
    return f"sm_{sm}a" if sm >= 90 else f"sm_{sm}"


def _plan_arch(plan: dict) -> Optional[str]:
    """The arch of the cubin the plan's first ``dump`` names, or None."""
    try:
        for step in plan.get("steps") or []:
            args = step.get("args") if isinstance(step, dict) else None
            if (isinstance(args, list) and len(args) >= 2
                    and args[0] == "dump" and isinstance(args[1], str)):
                return _cubin_arch(args[1])
    except Exception:                          # noqa: BLE001 — advisory
        return None
    return None


def _warm_arch_for(plan: dict) -> Optional[str]:
    """``KBOX_WORKFLOW_WARM_ARCH``, else the plan's own arch."""
    return os.environ.get("KBOX_WORKFLOW_WARM_ARCH") or _plan_arch(plan)


# The module a spawn runs (`-m <it> serve`).
WORKER_MODULE = "kerneltools.workflow_pool"
# Every name a live worker's command line may hold. kerneltools.workflow_pool moves from the kernelbox
# package to kerneltools, and a worker spawned under either name must still count as a pool worker: one that
# looked dead would get a second worker spawned into its busy slot, and the stale-directory sweep
# would misjudge its pool. The names are joined here, so a rename of the literal above cannot fold
# the two into one.
_WORKER_MODULES = tuple(package + ".workflow_pool" for package in ("kernelbox", "kerneltools"))
_WORKER_MODULE_BYTES = tuple(m.encode() for m in _WORKER_MODULES)


def _is_pool_worker(pid: int) -> bool:
    """``pid`` is a live process whose command line names a pool module (either package)."""
    if sys.platform == "darwin":
        from rsi_core import darwin_proc
        try:
            args = darwin_proc.cmdline_args(pid)
        except OSError:
            return False
        return bool(args) and any(m in a for a in args for m in _WORKER_MODULES)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return (stat.rsplit(")", 1)[-1].split()[0] != "Z"
            and any(m in cmdline for m in _WORKER_MODULE_BYTES))


def _slot_live(d: Path, i: int) -> bool:
    """Slot ``i``'s worker is up: its socket is bound and its pid file names a pool worker. A spawn
    still warming up has no socket yet; a killed worker leaves its socket behind."""
    if not (d / f"w{i}.sock").exists():
        return False
    try:
        return _wp()._is_pool_worker(int((d / f"w{i}.pid").read_text()))
    except (OSError, ValueError):
        return False


def _spawn_in_progress(d: Path, i: int) -> bool:
    """A spawn on slot ``i`` within the spawn window is still importing or warming up. A spawn
    that died (an identity mismatch exits 3) is not, so the caller spawns instead of waiting."""
    if (d / f"w{i}.sock").exists():
        return False
    try:
        if _wp().time.time() - (d / f"w{i}.log").stat().st_mtime >= _wp().SPAWN_WAIT_S:
            return False
        pid = int((d / f"w{i}.pid").read_text())
    except (OSError, ValueError):
        return False
    return _wp()._is_pool_worker(pid)


# Marks every worker and its env-keeping children (oracle server, sass serve, cuda-edit) as pool
# processes, never owners.
_MEMBER_ENV = "KBOX_WORKFLOW_POOL_MEMBER"
_MEMBER_MARK = (_MEMBER_ENV + "=1").encode()
# ...and a resident helper a job left in the cgroup, no owner either
_HELPER_MARK = (RESIDENT_HELPER_ENV + "=1").encode()
_SCOPED_DIR_RE = re.compile(r"k[0-9a-f]{16}s([0-9a-f]{10})")


def _read_file(path: str, limit: int = 1 << 20) -> Optional[bytes]:
    """A whole regular file, or None when unreadable or over ``limit``. Read to EOF: a seq_file
    answers a page per read(). Non-blocking and regular-only, so a planted FIFO cannot hang."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, ValueError):
        return None
    try:
        import stat as _stat
        if not _stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        out = bytearray()
        while len(out) <= limit:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                return bytes(out)
            out += chunk
        return None                             # longer than limit: no prefix
    except OSError:
        return None
    finally:
        os.close(fd)


def _own_cgroup() -> Optional[str]:
    """This process's cgroup v2 path (the ``0::`` line), or None."""
    try:
        from rsi_core import proc as _rproc
        raw = _read_file(_rproc.PROC_SELF_CGROUP, 1 << 16)
    except Exception:                          # noqa: BLE001 — no scope
        return None
    if raw is None:
        return None
    for ln in raw.decode(errors="replace").splitlines():
        hid, _, rest = ln.partition(":")
        ctrls, sep, path = rest.partition(":")
        if hid == "0" and ctrls == "" and sep and path.startswith("/"):
            return path
    return None


def _cgroup_ns() -> str:
    """``cgroup:[ino]`` or "": paths are relative to it, and two containers both read ``0::/``."""
    try:
        return os.readlink(os.path.join(_wp()._PROC_ROOT, "self", "ns", "cgroup"))
    except OSError:
        return ""


def _scope_tag(cg: Optional[str]) -> Optional[str]:
    if not cg:
        return None
    return hashlib.sha256(f"{_wp()._cgroup_ns()}\0{cg}".encode()).hexdigest()[:10]


def _cgroup_pids(procs_path: str) -> Optional[list]:
    raw = _read_file(procs_path, 16 << 20)
    if raw is None:
        return None
    try:
        return [int(x) for x in raw.split()]
    except ValueError:
        return None


def _proc_state(pid: int) -> Optional[tuple]:
    """-> (state letter, session id) of ``pid``, or None when it is gone."""
    raw = _read_file(os.path.join(_wp()._PROC_ROOT, str(pid), "stat"), 4096)
    if not raw:
        return None
    try:
        f = raw.decode(errors="replace").rsplit(")", 1)[1].split()
        return f[0], int(f[3])                  # state, ppid, pgrp, SESSION
    except (IndexError, ValueError):
        return None


def _owners(pids: list) -> list:
    """Owners among ``pids``: unreadable processes count; marked pool members and resident helpers,
    their sessions and zombies do not."""
    me = os.getpid()
    live, marked, blind = {}, set(), []
    for pid in pids:
        st = _proc_state(pid) if pid > 0 else None
        if st is None:
            if pid <= 0 or os.path.exists(os.path.join(_wp()._PROC_ROOT, str(pid))):
                blind.append(pid)               # there, but not visible to us
            continue
        if st[0] in ("Z", "X", "x"):
            continue
        live[pid] = st[1]
        env = _read_file(os.path.join(_wp()._PROC_ROOT, str(pid), "environ"), 1 << 20)
        if pid == me or (env is not None and not {_MEMBER_MARK, _HELPER_MARK}.isdisjoint(env.split(b"\0"))):
            marked.add(pid)
    leaders = {pid for pid in marked if live.get(pid) == pid}
    return blind + [pid for pid, sid in live.items()
                    if pid not in marked and sid not in leaders]


class _Scope:
    """The cgroup a worker serves; built only when the worker can see itself there."""

    def __init__(self, cg: str, procs_path: str):
        self.cg = cg
        self.procs_path = procs_path

    @classmethod
    def here(cls, cg: Optional[str]) -> Optional["_Scope"]:
        """The scope of ``cg`` (read once by the caller, the read its directory tag was checked
        against), or None when the cgroup.procs of its directory (rsi_core.proc.cgroup_v2_dir) is
        unreadable or does not list this pid."""
        if cg is None:
            return None
        from rsi_core import proc as _rproc
        found = _rproc.cgroup_v2_dir(cg)
        path = os.path.join(found, "cgroup.procs") if found else None
        pids = _cgroup_pids(path) if path else None
        if not pids or os.getpid() not in pids:
            return None
        return cls(cg, path)

    def why_leave(self) -> Optional[str]:
        """Why an idle worker must leave: moved to another cgroup, its cgroup gone, or only pool
        processes left in it. A failed read keeps it (its idle exit holds)."""
        now = _wp()._own_cgroup()
        if now is not None and now != self.cg:
            return f"it was moved from {self.cg} to {now}"
        pids = _cgroup_pids(self.procs_path)
        if pids is None:
            if not os.path.isdir(os.path.dirname(self.procs_path)):
                return f"its cgroup {self.cg} is gone"
            return None
        if not _owners(pids):
            return f"only pool processes are left in its cgroup {self.cg}"
        return None

