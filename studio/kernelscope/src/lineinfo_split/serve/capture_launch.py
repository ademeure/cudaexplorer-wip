"""The launch a capture verb (ktime, profile) measures under, checked as a run checks it."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

from .. import sasspatch
from .run import literal_grid_value, default_launch_block, note_default_launch
from .validate import _check_launch_bounds, _dim, raise_bad_request


def launch_dims(name: str, body: dict, res, gpu_type: Optional[str],
                bad: Callable[[Optional[str]], None] = raise_bad_request,
                cfg=None) -> Tuple[tuple, tuple, object]:
    """``(grid, block, shmem)`` of a resolved launch on ``gpu_type``; ``bad`` raises the op's 400.

    A grid or block nobody set runs, and the reply says so first: the note comes before the
    shared-memory cap refuses. ``cfg`` lets the note tell a lost plan from none.
    """
    grid, why = literal_grid_value(body.get("grid"), gpu_type,
                                   (getattr(res, "plan", None) or {}).get("exec"))
    bad(why)
    try:
        grid = _dim(grid, (1, 1, 1))
        block = _dim(body.get("block"), (32, 1, 1))
    except (ValueError, TypeError) as e:
        bad(str(e))
    bad(_check_launch_bounds(grid, block))
    shmem = body.get("shmem", 0)
    note_default_launch(default_launch_block(
        name, body.get("function"), res.launch_from, body, grid, block, shmem,
        has_plan=getattr(res, "plan", None) is not None,
        plan_pending=bool(getattr(res, "plan_pending", None)), cfg=cfg,
        plan=getattr(res, "plan", None)))
    bad(sasspatch.shmem_over_cap(shmem))
    return grid, block, shmem
