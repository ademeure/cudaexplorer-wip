"""regsite: where a row inserted into a kernel may write. It holds the dead-register query
(``sites``: ``dead_at``, ``site_busy``, the return-address proofs and the scoreboard
dataflow) and D19's STL/LDL spill (``spill``), shared by ktime's direct capture and SASS
trace (docs/KTIME_PLAN.md D17, D19).
``spill`` is imported by name (``from lineinfo_split.regsite import spill``)."""
from .sites import (  # noqa: F401
    COLLECTIVE_ROOTS, PRIOR_WRITES, Site, dead_at, dead_words, depbar_indices, forbid_at, pair_of,
    reads_live, retaddr_busy, retaddr_proofs, reuse_blocked, row_bits, sb_live, site_busy,
    site_units, slot_reused, stops_walk, unit_bit, units_bits,
)
