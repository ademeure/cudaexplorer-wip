"""A long function: one with more SASS rows than LONG_FUNCTION_ROWS. The SM Latency Model, the Warp timeline, the
SASS trace and the CUDA trace work on a section of one, never on all of it, and the sections of one request
reach at most LONG_FUNCTION_ROWS rows together. /api/status publishes the number as ``long_function_rows``, so
the page refuses the same requests without asking (docs/MEGA_ARTIFACTS.md "Long functions")."""
from __future__ import annotations

from typing import Optional, Tuple

from rsi_core.elf_sections import sections as elf_sections

from ..launch.refusal import refuse

#: On a 190,152-row composed kernel the SM Latency Model's walk took the serve 94 s cold and answered 94.8 MB, which
#: the page then drew in 16 s. Callers read it as long_function.LONG_FUNCTION_ROWS, so a test can lower it.
LONG_FUNCTION_ROWS = 32_768


def function_rows(cubin: bytes, symbol: str) -> Optional[int]:
    """The SASS rows of ``symbol`` in ``cubin``, its .text section's bytes over 16, from the ELF section table
    alone. None when the cubin has no such section or is no ELF, which the op's own later check names."""
    try:
        table = elf_sections(cubin)
    except ValueError:
        return None
    return next((s.size // 16 for s in table if s.name == ".text." + symbol), None)


def needs_section(rows: int, subject: str, feature: str, hint: str) -> Tuple[int, dict]:
    """The one refusal of a request that would reach more than LONG_FUNCTION_ROWS rows. ``hint`` names the
    op's own keys for a section."""
    return refuse(400, "request", "needs_section",
                  f"{subject} has {rows:,} rows, more than {LONG_FUNCTION_ROWS:,}, so {feature} needs a section "
                  "of it", hint=hint, detail={"rows": rows, "most": LONG_FUNCTION_ROWS})
