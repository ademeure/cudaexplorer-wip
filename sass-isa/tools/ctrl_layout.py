"""The SASS control-word bit layout: a re-export of rsi_core.ctrl (core/).

rsi_core.ctrl is the one definition (the control-word layout). This module keeps
the names its importers use; new code imports rsi_core.ctrl directly.
"""
from rsi_core.ctrl import (BARRIER_NONE, CANON_STALL, CTRL_FIELDS, CTRL_MASK,  # noqa: F401
                           REUSE_MASK, SCHED_MASK, legality_ctrl)
