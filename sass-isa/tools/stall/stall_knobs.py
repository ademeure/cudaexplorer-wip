"""The predictor's environment knobs and arch tables, read once at import.

A knob that conflicts or does not parse never fails the import: a long-running process imports the
scheduler early and would die on one bad env var. It is recorded in ``KNOB_ERRORS`` and ``check()``
refuses every engine build (Scheduler, Tables) in its words."""

import os

from rsi_core import sched_presets


class KnobError(ValueError):
    """A scheduler env knob that conflicts or does not parse."""


#: what the knobs read at import got wrong; check() refuses while any stands
KNOB_ERRORS: list = []


def check() -> None:
    """Raise KnobError naming every bad knob read at import."""
    if KNOB_ERRORS:
        raise KnobError("; ".join(KNOB_ERRORS))


def _num(v, name, default, kind=float):
    try:
        return kind(v)
    except ValueError:
        KNOB_ERRORS.append("%s must be %s; got %r" % (
            name, "a number" if kind is float else "an integer", v))
        return kind(default)


ARCH_ALIAS = {"sm_100f": "sm_100a", "sm_100": "sm_100a", "sm_103": "sm_103a",
              "sm_90": "sm_90a", "sm_120": "sm_120a"}




D120_PROVEN_SPELLINGS = {
    ("sm_120a", "MOV64IUR", "IMAD"): frozenset({"IMAD.U32", "IMAD.SHL.U32"}),
    ("sm_120a", "MOV64IUR", "FADD"): frozenset({"FADD.FTZ"}),
}

# caps on mined charges for the hw-interlock generation (gnew6)
_G_MUFU = 4   # uncovered MUFU RAW
_G_WAW = 7    # same-dest WAW
_G_WAR = 3    # WAR hold

NO_PLUS1 = bool(os.environ.get("CONS_NO_PLUS1"))
NO_PF = bool(os.environ.get("CONS_NO_PF"))
NO_REPAIR = bool(os.environ.get("CONS_NO_REPAIR"))
# Modes (CONSERVATIVE_SAFETY.md sec 10).  Risky (CONS_RISKY / CONS_LEAN) drops the quantile
# lift: not a guaranteed-safe minimum, since the lift's padding also covered floor-model
# gaps.  Ultra (CONS_ULTRA) caps unknown pairs at the observed ceiling.
RISKY = bool(os.environ.get("CONS_RISKY") or os.environ.get("CONS_LEAN"))
ULTRA = bool(os.environ.get("CONS_ULTRA"))
if RISKY and ULTRA:
    KNOB_ERRORS.append("CONS_RISKY/CONS_LEAN and CONS_ULTRA are mutually "
                       "exclusive — pick one mode")
CLASS_EQUIV = os.environ.get("SASS_SCHED_NO_CLASS_EQUIV") != "1"


SETWAIT = os.environ.get("CONS_SETWAIT", "2")
if SETWAIT not in ("0", "2"):
    KNOB_ERRORS.append("CONS_SETWAIT must be 0 (off) or 2 (the silicon "
                       "set->wait floor); got %r" % SETWAIT)
SETWAIT2 = SETWAIT == "2"





RESEARCH_SET = tuple(name for name, on in (
    ("CONS_RISKY", bool(os.environ.get("CONS_RISKY"))),
    ("CONS_LEAN", bool(os.environ.get("CONS_LEAN"))),
    ("CONS_ULTRA", ULTRA),
    ("CONS_NO_PLUS1", NO_PLUS1),
    ("CONS_NO_PF", NO_PF),
    ("CONS_NO_REPAIR", NO_REPAIR),
    ("CONS_SETWAIT", SETWAIT == "0"),
    ("CONS_EXACT_BASE", bool(os.environ.get("CONS_EXACT_BASE"))),
    ("CONS_NOCAP", bool(os.environ.get("CONS_NOCAP"))),
    ("SAFEFIX", os.environ.get("SAFEFIX") == "0"),
    ("EXACT_FLOORS", os.environ.get("EXACT_FLOORS") == "0")) if on)
PF_TRACE = bool(os.environ.get("PF_TRACE"))
# Lift knobs, defaults measured.  "skipdomeps" skips the coarse-tier lift where the exact
# twin already sits on a dominant cell mode; WINQ caps lifts in PHASECHK poll windows.
LIFT_POLICY = os.environ.get("LIFT_POLICY", "skipdomeps")
LIFT_DOM = _num(os.environ.get("LIFT_DOM", "0.90"), "LIFT_DOM", "0.90")
LIFT_EPS = _num(os.environ.get("LIFT_EPS", "0.01"), "LIFT_EPS", "0.01")
FLOOR_MINSUP = _num(os.environ.get("FLOOR_MINSUP", "5"), "FLOOR_MINSUP", "5", int)
LIFT_MARGIN = _num(os.environ.get("LIFT_MARGIN", "0"), "LIFT_MARGIN", "0", int)
WINQ = os.environ.get("WINQ", "1") != "0"


# FP64 law batch: mined minima with library code as held-out evidence, each commented at
# its site.  FP64LAWS=0 disables all; a comma list enables a subset.
FP64_ALL = sched_presets.LAW_GROUPS["FP64LAWS"]


def _law_tokens(var, known):
    v = os.environ.get(var, "all")
    if v in ("0", ""):
        return frozenset()
    if v in ("1", "all"):
        return known
    toks = frozenset(x.strip() for x in v.split(","))
    if toks - known:
        # a mistyped token dropping a raise-only law would ship less stall than was gated
        KNOB_ERRORS.append("%s: unknown law token(s) %s (known: %s)"
                           % (var, ", ".join(sorted(toks - known)), ", ".join(sorted(known))))
        return known
    return toks


FP64LAWS = _law_tokens("FP64LAWS", FP64_ALL)

# V3 laws: train-pool mined raises (purity >= 99.5% at n >= 30), each commented at its site
# in kernel_laws.py.  V3LAWS=0 disables all; a comma list enables a subset.
V3_ALL = sched_presets.LAW_GROUPS["V3LAWS"]


V3LAWS = _law_tokens("V3LAWS", V3_ALL)

# V3PLACE moves a convention stall to NVIDIA's slot instead of raising (uatoms: UMOV ->
# UTCATOMSWS at 5 so atoms13 back-loads the residual); only with atoms13, or the pair
# total would shrink.
V3PLACE_ALL = sched_presets.LAW_GROUPS["V3PLACE"]

V3PLACE = _law_tokens("V3PLACE", V3PLACE_ALL)
# Keep the effective choices even if the process later clears its environment.
RESEARCH_SET += tuple(name for name, enabled in (
    ("FP64LAWS", FP64LAWS), ("V3LAWS", V3LAWS), ("V3PLACE", V3PLACE))
    if enabled != sched_presets.LAW_GROUPS[name])
PF_TRACE_LOG = []
