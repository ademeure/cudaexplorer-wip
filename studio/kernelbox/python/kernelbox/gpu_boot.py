"""What code outside KernelBox may use to boot the GPU app's classes as the router does: the
class handles, the cancel, and the memory-snapshot setting.

Its one user is the KernelBox deploy's background snapshot step, ops/mcp/modal_snapshots.py,
which boots each class with exactly the handle the router dispatches a run with, because Modal
keeps a snapshot per with_options variant. Its three functions hand on to KernelBox's own code
when they are called, so each is always what the router and the GPU app use, and nothing here
decides anything. SNAPSHOT_ENV, the setting's name, is _gpu_snapshot's constant, re-exported when
this module is imported.
"""
from __future__ import annotations

from ._gpu_snapshot import SNAPSHOT_ENV

__all__ = ["SNAPSHOT_ENV", "cancel", "class_handle", "deploy_setting"]


def class_handle(posture: str, gpu_type: str):
    """The Modal class handle the router dispatches a run of ``posture`` ("trusted" or
    "untrusted") on ``gpu_type`` with, outside a scheduled task, so with no task budget
    (_gpu_client's _trusted_gpu_cls and _one_off_gpu_cls)."""
    from . import _gpu_client               # it imports the Modal SDK, so only when called
    make = _gpu_client._trusted_gpu_cls if posture == "trusted" else _gpu_client._one_off_gpu_cls
    return make(gpu_type)


def cancel(call, *, single_use: bool) -> bool:
    """Cancel the GPU call ``call`` as the router cancels a call of its class
    (_gpu_cancel.cancel) -> whether Modal took the cancel. A single-use call's container is
    ended with it; a TrustedGpu call gets a cancel mark instead. It never raises."""
    from . import _gpu_cancel
    return _gpu_cancel.cancel(call, single_use=single_use)


def deploy_setting(environ=None) -> bool:
    """Whether ``environ`` (a mapping, the process's environment when None) turns the GPU app's
    memory snapshots on, judged as the GPU app judges it (_gpu_snapshot.deploy_setting): unset,
    empty or "0" is off, "1" is on, and anything else raises RuntimeError."""
    from . import _gpu_snapshot
    return _gpu_snapshot.deploy_setting(environ)
