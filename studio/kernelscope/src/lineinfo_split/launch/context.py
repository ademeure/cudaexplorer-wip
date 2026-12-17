"""The state a launch resolves against: :class:`PlanContext`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class PlanContext:
    """Picklable snapshot of the state a launch resolves against: the serve's per-op snapshot
    (``serve/validate.py`` names it ``_OpConfig``) for an op in a spawned worker, or the plan
    reader's for a CLI verb (``plan_file._cfg``)."""
    workdir: str
    data_dir: str
    arch: str
    # the GPU type on the op's boundary; None = the server default
    gpu_type: Optional[str]
    sources: dict
    cubins: dict
    nvcc_flags_policy: str = "safe"
    # "human:<user>", "agent:<id>", "human:local" or "unknown". Decides at
    # request time what may run locally; stored actor rows are audit only.
    actor: str = "unknown"
    # serve/providers.py; this default keeps direct test constructors on the
    # trusted local path (the serve resolves its own).
    trust_local_python: str = "always"
    # full = phase B now; manual = parked until asked; off = never, and the
    # unsplit artifact persists with verified:false
    verify_mode: str = "full"
    # the local-python gate needs a loopback transport too: a signed header can
    # shape the actor string but not the connection
    from_loopback: bool = True
    # Minted by the dispatcher: a parent whose worker died reconciles only the
    # records bearing this id, since two serves may share a workdir.
    op_nonce: Optional[str] = None
    # The dispatcher's word that this op looks at its cooperative stop, which a human's
    # cancel asks by op_nonce (serve/op_stop.py); any other op is killed when cancelled.
    op_stops: bool = False
    # The named KernelBox boundary (boundaries.json) the worker selects
    # process-wide; None = the env/config-dir path.
    boundary: Optional[str] = None
    # None = interactive, "background" = the scheduler's background line
    gpu_priority: Optional[str] = None
    # how long the op's submit_cubin_batch jobs may wait for a Modal placement
    # (kbox_client.set_default_placement_wait); None = KernelBox's own allowance. The request's
    # placement_wait_s until op_runner settles it (validate.op_placement_wait), which also sets
    # where it came from ("asked", "person") and whether the op takes the key
    placement_wait_s: Optional[float] = None
    placement_wait_from: Optional[str] = None
    placement_wait_key: bool = False
    # the request came over /mcp, the agents' channel, whatever its actor string says; set for
    # in-serve ops (a worker op's config does not carry it yet)
    via_mcp: bool = False
    # compile only: the arch every build targets, and no GPU (None = off)
    compile_only: Optional[str] = None
    # fair forks (serve/fair_forks.py): the serve's gate file, which the op's processes read at every
    # speculation fork (None = no gate)
    fork_gate: Optional[str] = None
    # Personal clients read only their namespace, even when the operator allowed host read roots.
    private_workspace: bool = False
    # how busy the box is (box_level.py), as the front last told this person's serve; None on a serve no
    # front tells, whose compiles then have no limit by level
    box_level: Optional[str] = None
