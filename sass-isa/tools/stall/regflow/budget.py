#!/usr/bin/env python3
"""regflow.budget: the highest R register a rename may target.

An explicit max_reg wins, else roundup(max_seen + 1, 8) - 2 gives advisory
headroom. A known regcount is a hard ceiling: regcount - 3 where
regcount = max_used + 3 is measured (sm_120), else min(max_seen, regcount - 3),
so an unproven mapping grants no headroom. UR, P and UP are bounded by the arch.
"""

_REGCOUNT_MEASURED_ARCH_PREFIXES = ("sm_120",)


def compute(max_seen_r, max_reg=None, regcount=None, round_x=8, round_z=2,
            arch=None):
    """The highest R index a rename target may occupy, with the bound that won."""
    formula = -(-(max_seen_r + 1) // round_x) * round_x - round_z
    formula = max(formula, max_seen_r)  # never below what the kernel uses
    if max_reg is not None:
        adv, bound = max_reg, "max_reg"
    else:
        adv, bound = formula, "round_formula"
    hard = None
    if regcount is not None:
        measured = bool(arch) and str(arch).startswith(
            _REGCOUNT_MEASURED_ARCH_PREFIXES)
        hard = (regcount - 3 if measured
                else min(max_seen_r, regcount - 3))
        if hard < adv:
            adv, bound = hard, "regcount_ceiling"
    return {"max_index": min(adv, 254), "bound": bound,
            "max_seen": max_seen_r, "hard_ceiling": hard,
            "formula": formula, "arch": arch}
