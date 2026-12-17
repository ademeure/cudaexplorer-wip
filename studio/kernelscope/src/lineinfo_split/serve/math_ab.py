"""The warning a KernelScope A/B of two builds leads with when they were compiled
with different math (rsi_core.mathmode): a fast-math side against an IEEE one
differs in outputs and timings for reasons no edit made. Warn, never refuse."""
from __future__ import annotations

from typing import Optional

from rsi_core.mathmode import math_mismatch_warning

from .. import versions


def version_nvcc_flags(data_dir: str, version_id, kernel: Optional[str] = None) -> Optional[list]:
    """The nvcc flags a version's frozen artifact was built with (as ``kernel``'s build, or the one
    build of it there is); None when unknown."""
    if not isinstance(version_id, str) or not version_id:
        return None
    try:
        _desc, art = versions.resolve_snapshot(data_dir, version_id, require_cubin=False,
                                               kernel=kernel)
    except (OSError, ValueError):
        return None
    flags = (art or {}).get("nvcc_flags")
    return flags if isinstance(flags, list) else None


def lead_with_math_warning(payload, flags_a, flags_b, labels=("A", "B")):
    """``payload`` with the mismatch sentence as its ``warning``, right after ok/stage; an
    earlier warning follows as "Also:". Unchanged when the math matches or a side is unknown."""
    why = math_mismatch_warning(flags_a, flags_b, labels)
    if not why or not isinstance(payload, dict):
        return payload
    had = payload.get("warning")
    out = {k: payload[k] for k in ("ok", "stage") if k in payload}
    out["warning"] = why + (f" Also: {had}" if isinstance(had, str) and had else "")
    out.update((k, v) for k, v in payload.items() if k not in out)
    return out
