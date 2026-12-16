#!/usr/bin/env python3
"""regflow.memdeps: conservative memory and side-effect classes and edges.

Each instruction gets one memory class from its root and textual modifiers,
never from schema guesses. Only ``non_mem`` (register-only and on the
certified-movable allowlist) is invisible to the movement model, and only
plain loads commute with each other; everything else that touches memory is
mutually ordered. Membership in a permissive class is a positive
certification, never a fall-through. The one relaxation, "load-over-store",
lets a plain load pass a store, never an atomic, fence, TMA or opaque op.

The root sets come from the audited sass_sched/barriers.py, never re-listed.
pairs.py's LDG-merge rule imports ``memory_blocked`` from here.
"""

import os
import re
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw  # noqa: E402


PLAIN_LOAD = "plain_load"
STORE = "store"
ATOMIC = "atomic"
FENCE_LIKE = "fence_like"
TMA_ASYNC = "tma_async"
OPAQUE_MEM = "opaque_mem"
NON_MEM = "non_mem"

PLAIN_LOAD_ROOTS = frozenset({"LDG", "LD", "LDL", "LDS", "LDC", "LDCU",
                              "LDSM", "LDTM"})
# .STRONG/.MMIO plus the scope tokens: a scope normally rides a strength
# token, but a scoped load without one must still fail closed
ORDERED_LOAD_MODS = frozenset({"STRONG", "MMIO", "VOLATILE",
                               "CTA", "SM", "GPU", "SYS", "CLUSTER"})
# Roots below ELECT gained exact (often empty) register rules in sass_rw, so
# their ordering is pinned by name: leader election, wgmma sync, implicit
# convergence-barrier reads, cluster reductions, pc-relative LEPC, and the
# system/sync ops (CGA barriers, ACQBULK, BPT, ...). A CCTL.IVALL was once
# hoisted over UCGABAR_WAIT on cub::DeviceScanKernel and labelled verified.
FENCE_ROOTS = frozenset({
    "MEMBAR", "FENCE", "ERRBAR", "LDGDEPBAR", "DEPBAR", "ARRIVES", "BAR",
    "BARWARP", "SYNCS", "USYNCS", "WARPSYNC", "BSYNC", "BSSY", "BREAK",
    "BMOV",
    "USETMAXREG", "NANOSLEEP", "YIELD",
    "ELECT", "WARPGROUP", "B2R", "CREDUX", "LEPC", "ULEPC",
    "ACQBULK", "ACQSHMINIT", "ENDCOLLECTIVE", "UCGABAR_ARV",
    "UCGABAR_WAIT", "CGAERRBAR", "UTCBAR", "BPT", "PMTRIG", "RPCMOV"})
# UREDGR is a read-modify-write like RED, but barriers.STORE_R lists it for its
# UR sources (KNOWN_DEFECTS D93), so it must class before the store test
_ATOMIC_PREFIXES = ("ATOM", "RED", "UREDG")
_TMA_PREFIXES = ("UTMA", "TMA", "UTC", "QGMMA", "UBLKCP")
_STORE_PREFIXES = ("ST",)
_OPAQUE_PREFIXES = ("SU", "CCTL")
# Certifying an op's register roles must never relax its memory ordering, so
# these system ops stay opaque by name: UGETNEXTWORKID pops a persistent-kernel
# work queue, QSPC queries an address space.
SYSTEM_OPAQUE_ROOTS = frozenset({"UGETNEXTWORKID", "QSPC"})

# A timing read (SR_CLOCKLO, SR_GLOBALTIMER) moved across the work it brackets
# measures an arbitrary interval, and the latency corpus the tables come from
# is built on that idiom. Only special registers fixed for the thread's
# lifetime stay mobile; unrecognized renderings fence.
SREG_ROOTS = frozenset({"S2R", "CS2R", "S2UR", "CS2UR"})


_SR_INVARIANT_RE = re.compile(
    r"(?:SR_TID|SR_CTAID|SR_NTID|SR_NCTAID)(?:\.[XYZW])?"
    r"|SR_LANEID|SR_EQMASK|SR_LTMASK|SR_LEMASK|SR_GTMASK|SR_GEMASK"
    r"|SR_CgaCtaId|SR_CgaSize"
    r"|SRZ")
_PLAIN_REG_RE = re.compile(r"(?:R|UR|P|UP)\d+|RZ|URZ|PT|UPT")


def _load_movable_roots():
    """The committed certified-movable allowlist (movable.py --regen).

    A rule-bearing register-only root missing from it classifies FENCE_LIKE,
    so a new exact rule in sass_rw can never silently un-fence its root.
    A missing or unreadable file gives the empty set."""
    import json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "movable_roots.json")
    try:
        with open(path) as f:
            return frozenset(json.load(f)["roots"])
    except (OSError, ValueError, KeyError):
        return frozenset()


MOVABLE_ROOTS = _load_movable_roots()

# relaxations are opt-in and echoed in every consumer's JSON
RELAX_LOAD_OVER_STORE = "load-over-store"
RELAXATIONS = (RELAX_LOAD_OVER_STORE,)

_BARSETS = None


def _barsets():
    # lazy: barriers pulls verify_barriers and analyze_deps
    global _BARSETS
    if _BARSETS is None:
        from sass_sched import barriers as _bar
        _BARSETS = {
            "atomics": frozenset(_bar.ATOMICS),
            "stores": frozenset(_bar.STORE_R),
            "tma": frozenset(_bar.TOKEN_R | _bar.TOKEN_WAITERS),
            "modal": frozenset(_bar.MODAL),
        }
    return _BARSETS


def classify_mem(inst):
    """program.Inst -> memory class; anything not certified plain-load or register-only blocks."""
    if inst.barrier or inst.opaque or inst.unknown:
        return OPAQUE_MEM
    root = inst.root
    if root in SYSTEM_OPAQUE_ROOTS:
        return OPAQUE_MEM
    if root in FENCE_ROOTS:
        return FENCE_LIKE
    bs = _barsets()
    if root in bs["atomics"] or root.startswith(_ATOMIC_PREFIXES):
        return ATOMIC
    if root in bs["tma"] or root.startswith(_TMA_PREFIXES) \
            or root == "LDGSTS":
        return TMA_ASYNC
    if root in bs["modal"]:
        # defensive: every MODAL root is caught above today
        return OPAQUE_MEM
    try:
        parsed = sass_rw.parse_inst(inst.text)
    except Exception:
        return OPAQUE_MEM
    if root in PLAIN_LOAD_ROOTS:
        if set(parsed[3]) & ORDERED_LOAD_MODS:
            return OPAQUE_MEM
        return PLAIN_LOAD
    # SUST/SURED/SUATOM ride barriers.STORE_R for their read barrier (D98);
    # a load must not pass them under --allow-load-over-store
    if root.startswith(_OPAQUE_PREFIXES):
        return OPAQUE_MEM
    if root in bs["stores"] or root.startswith(_STORE_PREFIXES):
        return STORE
    if root in SREG_ROOTS:
        # the selector is the operand that is not a plain register; none
        # found means an unmodeled rendering, which fences
        srs = [op for op in parsed[4]
               if not _PLAIN_REG_RE.fullmatch(op.lstrip("!-~|"))]
        if not srs or any(not _SR_INVARIANT_RE.fullmatch(s) for s in srs):
            return FENCE_LIKE
    # backstop: a bracketed operand outside the constant banks is uncertified memory
    for op in parsed[4]:
        core = op.lstrip("!-~|")
        if "[" in core and not core.startswith(("c[", "cx[")):
            return OPAQUE_MEM
    if root in MOVABLE_ROOTS:
        return NON_MEM
    # Not on the allowlist: presumed a sync/system op the register model cannot
    # see. Over-fencing is safe; regen the allowlist for a genuine data-path root.
    return FENCE_LIKE


def memory_blocked(inst):
    """True unless `inst` is provably a plain load or a register-only op."""
    return classify_mem(inst) not in (PLAIN_LOAD, NON_MEM)


def ordered(cls_a, cls_b, relaxations=frozenset()):
    """True iff two memory classes must keep their program order (either direction)."""
    if cls_a == NON_MEM or cls_b == NON_MEM:
        return False
    if cls_a == PLAIN_LOAD and cls_b == PLAIN_LOAD:
        return False
    if RELAX_LOAD_OVER_STORE in relaxations \
            and {cls_a, cls_b} == {PLAIN_LOAD, STORE}:
        return False
    return True


def check_relaxations(relaxations):
    """Validate and sort relaxation tokens; unknown tokens raise rather than fail open."""
    out = sorted(set(relaxations))
    bad = [t for t in out if t not in RELAXATIONS]
    if bad:
        raise ValueError("unknown memory relaxation(s): %s (known: %s)"
                         % (",".join(bad), ",".join(RELAXATIONS)))
    return out
