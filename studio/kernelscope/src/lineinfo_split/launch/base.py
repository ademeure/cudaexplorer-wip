"""The caps and marks every launch layer shares."""
from __future__ import annotations

import secrets

# All-buffers allocation cap (2 GiB), and its per-boundary overrides; a packed plan on a big GPU
# may raise it. inputs.run_total_cap picks the one a run gets.
from ..sasspatch import _RUN_MAX_TOTAL_BYTES as RUN_MAX_TOTAL_BYTES
from ..sasspatch import _RUN_MAX_TOTAL_BYTES_BY_BOUNDARY as RUN_MAX_TOTAL_BYTES_BY_BOUNDARY


_RUN_SCALAR_RANGE = {"i32": (-(1 << 31), (1 << 31) - 1), "u32": (0, (1 << 32) - 1),
                     "i64": (-(1 << 63), (1 << 63) - 1), "u64": (0, (1 << 64) - 1),
                     "i16": (-(1 << 15), (1 << 15) - 1), "u16": (0, (1 << 16) - 1),
                     "i8": (-128, 127), "u8": (0, 255)}


def size_text(n: int) -> str:
    if n >= 1 << 20:
        return f"{n / (1 << 20):.4g} MiB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.4g} KiB"
    return f"{n} B"


RUN_DEFAULT_TOL = 1e-5


# Per-process secret that serve.run.plan_exact_input writes in ``_exact_from``, so a
# request cannot forge it; inputs.parse_fill refuses any other value.
PLAN_EXACT_MARK = "plan:" + secrets.token_hex(8)
