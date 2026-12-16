"""The serve's side of the lane workers: spawn, warm, reap, retire and kill them, under a
count cap and a resident-byte budget.

The code lives in three modules, and this one re-exports every name they define, so
``worker_pool.<name>`` and ``from .worker_pool import <name>`` work as before:

- worker_sessions.py: killing a worker's process session and the PTX compiles it left, its scratch,
  and the KernelBox in-flight journals a retire and the shutdown cancel or hand over;
- worker_memory.py: the op slots, the worker count cap, the byte budget and the cgroup's room, each
  worker's measured bytes and its word on its background work, and the rules the reap judges by;
- worker_lifecycle.py: the reap (:func:`_reap_pass`) and the retires it starts, the shared lanes'
  starts, and :class:`WorkerPoolMixin`, LiveServer's side of its workers.

The person's cgroup cap (``_PERSON_CAP``, which :func:`set_person_cap` rebinds with a global statement)
stays here, and so do :func:`_worker_budget_env`, :func:`_cgroup_limit_rules` and
:func:`_cgroup_pressure_bytes`, which studio/cloud/tests/test_worker_budget.py reads in this file's
text. Every name this module imported before the split stays bound here too.

Tests patch names here. So each of the modules above reads a name a test patches through its own
``_wp()``, which looks this module up when the code runs, and a patch here reaches the code there. A
new test that patches a name here needs the same for each use of that name, or it should patch the
module that reads the name.
"""
from __future__ import annotations

import contextlib  # noqa: F401 - re-exported, as is every import here this module does not read
import dataclasses  # noqa: F401
import multiprocessing  # noqa: F401
import os
import signal  # noqa: F401
import socket  # noqa: F401
import sys  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401
from typing import List, Optional, Tuple  # noqa: F401

from rsi_core import forksafe  # noqa: F401
from rsi_core import pidfd as _pidfd, pidreclaim  # noqa: F401

from .. import box_level, product_cache  # noqa: F401
from ..names import twin_name  # noqa: F401
from . import background_work, phased  # noqa: F401
from . import sched_setting as _sched_setting  # noqa: F401
from . import textedit as _textedit  # noqa: F401
from . import person_cgroups as _person_cgroups  # noqa: F401
from . import zygote as _zygote  # noqa: F401
from .lanes import (GUEST_ARCH_LANES, GUEST_LANES, GUEST_SLOTS, _LANE_SASSDUMP, _PAGE_LANE_SUFFIX,  # noqa: F401
                    _SHARED_LANES, _SIDE_LANE_SUFFIXES, WARM_UNAVAILABLE, _LaneRun, _SpawnRefused, _fan_out,
                    _is_live_run, _lane_artifact)
from .op_worker import HOLDS_BUILD, _PREWARM_FULL, _prewarm_profile, _worker_main  # noqa: F401
from .validate import _sanitize_name  # noqa: F401
from .worker_sessions import (  # noqa: F401 - re-exported: worker_pool is the seam callers and tests use
    _JOURNAL_CANCEL_S, _JOURNAL_PURPOSE, _JOURNAL_REAP_S, _SHUTDOWN_CANCEL_BY_S, _begin_hand_over,
    _cancel_journals, _cancel_left_at_shutdown, _cancel_worker_journal, _close_scratch, _freeze_group,
    _hand_over, _held_by_scratch_dir, _held_scratch, _journal_dir_lock, _journals_left, _journals_left_lock,
    _kill_pinned, _kill_process_tree, _kill_session, _log, _new_journal_path, _pin_session, _remove_scratch,
    _scratch_left, _session_members, _stop_session, _sweep_ptx_groups, _unpin, _wait_stopped,
    finish_personal_session, journals_left_status,
)
from .worker_memory import (  # noqa: F401 - re-exported: worker_pool is the seam callers and tests use
    _BackgroundAnswer, _CGROUP_BUDGET_FLOOR, _CGROUP_FIXED_RESERVE, _CGROUP_PRESSURE_SHARE, _EDIT_WARM_POLL_S,
    _EDIT_WARM_WAIT_S, _HOLD_S, _LANE_IDLE_REAP_S, _PERSON_BUDGET_SHARE, _PERSON_IDLE_REAP_S,
    _PERSON_WARM_WORKER_FLOOR, _PHASE_B_BOUND_S, _PRESSED_KEEP_S,
    _REAP_ASK_WAIT_S, _RSS_TREE_MAX, _SAID_UNREADABLE, _SHUTDOWN_DETACHED_S, _WARM_WORKER_BYTES,
    _WARM_WORKER_FLOOR, _ZYGOTE_IDLE_S, _accept_status, _ask_fresh, _ask_together, _await_status,
    _box_short_of_warm_room, _cgroup_short_bytes, _drain_last, _drain_one, _exact_sizes, _gate_sizes,
    _held_lane, _idle_keep_s, _inline_sass_lane, _lane_bytes, _lane_idle_reap_s, _lane_marker, _lane_pid,
    _live_lanes, _live_phase_b, _max_parallel_ops, _max_workers, _memory_tree, _owes_background_work,
    _owners_own_serve, _person_ops, _person_ops_wanted, _person_used, _pid_pss_bytes, _pid_rss_bytes,
    _record_pss, _retire_why, _sample_workers, _send_status_ask, _unsure, _usable, _warm_note, _warm_refusal,
    _warm_slot, _worker_bytes_over_budget, _worker_mem_budget_bytes, _worker_roots, _worker_rss_bytes,
    _worker_shared_mem, _zygote_idle_s, ask_workers,
)
from .worker_lifecycle import (  # noqa: F401 - re-exported: worker_pool is the seam callers and tests use
    WorkerPoolMixin, _claim_victim, _reap_pass, _retire_beside, _retire_victims, _spawn_lane_worker,
    _spawn_sassdump_worker, _take_for_beside,
)


# The cap of the cgroup of its own that the personal front placed this serve in (set_person_cap), or None.
_PERSON_CAP: Optional[int] = None


def set_person_cap(cap: Optional[int]) -> None:
    """Say this person's serve sits in a cgroup of its own capped at ``cap`` bytes, as the front placed it
    (personal_backend.bootstrap). A serve that only inherited RSI_MEMORY_MAX keeps the container rule."""
    global _PERSON_CAP
    _PERSON_CAP = int(cap) if cap else None


def _worker_budget_env() -> Optional[int]:
    """KSCOPE_WORKER_MEM_BUDGET_GB in bytes; set, it replaces the whole default rule."""
    env = os.environ.get("KSCOPE_WORKER_MEM_BUDGET_GB")
    if env:
        try:
            return max(0, int(float(env) * (1 << 30)))
        except ValueError:
            pass
    return None


def _cgroup_limit_rules() -> Optional[int]:
    """What the container may use safely when its cgroup bounds this process: min of
    memory.max, memory.high and the request (memory.low), since memory lent above the
    request can be killed well under memory.max."""
    try:
        from rsi_core import proc as _rproc
        return _rproc.container_memory_bound()
    except Exception:       # a broken read must not take the reaper down
        pass
    return None


def _cgroup_pressure_bytes(extra: int = 0) -> int:
    """Bytes idle workers must give back for the cgroup's free room to reach
    bound / _CGROUP_PRESSURE_SHARE once ``extra`` more bytes are in use (_cgroup_short_bytes),
    or 0 with the env override (KSCOPE_WORKER_MEM_BUDGET_GB), which replaces this rule."""
    return 0 if _worker_budget_env() is not None else _cgroup_short_bytes(extra)
