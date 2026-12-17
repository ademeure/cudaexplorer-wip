"""Opcode sets, compiled regexes, token parsers, and pipe resolution for pristine_waiver.

Pure, standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Callable, Dict, Optional

from ..sass_text import may_fall_through


#: the verify_barriers classes a waiver may cover: (rule, kind) -> the
#: normalized kind (the -nosb spelling is the same dependency)
ELIGIBLE = {
    ("S1", "raw"): "raw", ("S1", "raw-nosb"): "raw",
    ("S1", "waw"): "waw", ("S1", "waw-nosb"): "waw",
    ("S4", "war"): "war", ("S4", "war-nosb"): "war",
    ("S7", "fast-wait"): "fast-wait",
    # Fixed-latency floors carry their dependency class and no register.
    ("floor", "raw"): "raw", ("floor", "waw"): "waw", ("floor", "war"): "war",
    # STRONG-contract reads normalize to RAW floors; BAR floors stay distinct.
    # Both require the compiler window proof.
    ("floor", "contract"): "raw", ("floor", "bar"): "bar",
}

#: the rule name of a fixed-latency floor record (ELIGIBLE)
FLOOR = "floor"

#: S5 readb-less mbarrier init: syncs-run, both pcs are the init's. The same record on a TMA load
#: (TMA_COVER) is a tma-run, on a tensor-core MMA (UTC_COVER) a utc-run.
SYNCS_RUN = ("S5", "missing-readb")

#: the shared-memory loads whose address read a later one's waited write
#: barrier covers (``_recheck_mio``): one in-order queue
MIO_COVER = frozenset(("LDS", "LDSM"))

#: Paced-prefetch UR reads use a later waited READ barrier.
#: Match opcode FORM: UBLKL2CCTL also has unproven .PM/.DM/.RM forms.
BULK_PF_COVER = frozenset(("UBLKPF.L2", "UBLKL2CCTL.PF"))

#: Queue members, covering barrier, producer noun/read description,
#: and whether both guards must retain their original inputs.
_QUEUE_COVERS = ((MIO_COVER, "wbar", "shared-memory load", "address", False),
                 (BULK_PF_COVER, "rbar", "bulk L2 prefetch", "address or size",
                  True))

#: S5's TMA loads: ptxas leaves a UTMALDG of a run with no read barrier when a later UTMALDG of
#: the same in-order queue sets one, waited before any row rewrites the first one's operands
#: (the CuTe DSL group GEMMs of the GPU MODE fixtures)
TMA_COVER = frozenset(("UTMALDG",))
_TMA_QUEUE = (TMA_COVER, "rbar", "TMA load", "operands", False)
#: S5's tensor-core MMAs, the same way: ptxas leaves a UTCHMMA of a k-block's run with no read
#: barrier when a later UTCHMMA of the run sets one (TE's row_col_rht_gemm, libtransformer_engine.83)
UTC_COVER = frozenset(("UTCHMMA",))
_UTC_QUEUE = (UTC_COVER, "rbar", "tensor-core MMA", "operands", False)
#: the S5 runs a later queue op's read barrier covers: kind -> (queue, the row's noun)
_RUN_QUEUES = {"tma-run": (_TMA_QUEUE, "load"), "utc-run": (_UTC_QUEUE, "MMA")}

#: rows an instrumenter may insert inside a waived window: clock and uniform
#: moves (sass_sched.api._INSERTED_WINDOW_ROOTS is the same list)
INSERTED_ROOTS = frozenset(("CS2R", "CS2UR", "R2UR", "S2UR", "UMOV", "MOV", "NOP"))

#: a row that moves control, or may: none sits in a waived window
_CONTROL_ROOTS = frozenset((
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT", "BSYNC", "BSSY", "BREAK",
    "CALL", "RET", "WARPSYNC", "YIELD", "KILL", "NANOSLEEP", "BPT", "RTT",
    "TRAP", "ACQBULK", "BMOV", "BAR", "DEPBAR", "ENDCOLLECTIVE"))
#: control rows a waived window may hold: a BSSY only arms its barrier's resume point, so lanes run
#: straight through it, and its target lands only where a BSYNC of that barrier resumes them; an
#: unguarded BAR always runs and then falls through (a BAR.SYNC once the block's threads arrive).
#: ptxas may rest a pair on the BAR itself (a plain BAR.SYNC completes an earlier STS's
#: source read), so ``_bar_gaps`` keeps its own stall and its spacing to the consumer. The case
#: that asked for it: the Llama megakernel's top-k, STG -> BAR.SYNC -> LDS.128 of the STG's address
_STRAIGHT_CONTROL = frozenset(("BSSY", "BAR"))
#: rows that end a straight line for the issue floors: a floor that reaches one has a second
#: record, to the issue after it (sass-isa verify_schedule.ISSUE_FLOOR_BREAKS, which
#: sass-isa/tests/test_waiver_flow_breaks.py keeps equal to this)
FLOW_BREAKS = frozenset((
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "KILL", "BPT", "BREAK",
    "BSYNC", "WARPSYNC", "ENDCOLLECTIVE", "NANOSLEEP"))

#: control rows whose target no one resolves: with one in the program a
#: branch may land anywhere, so nothing is waived
_INDIRECT_ROOTS = frozenset(("BRX", "BRXU", "JMX", "JMXU"))
#: the transfers ``Program.resolved`` may name: a jump table (JMXU names no
#: table), a RET, and a BSYNC (the BSSY targets whose arming reaches it)
_RESOLVABLE_ROOTS = frozenset(("BRX", "BRXU", "JMX", "RET", "BSYNC"))

_BARRIER_NONE = 7
_TOP = None                  # every register may be live (an unknown transfer)

#: Lane-dependent results: exchanges, first-active-lane R2UR, CTA
#: reductions/B2R, and SR_ACTIVEMASK reads (_lane_row).
_LANE_ROOTS = frozenset(("VOTE", "VOTEU", "SHFL", "MATCH", "REDUX", "CREDUX",
                         "ELECT", "R2UR", "B2R", "BAR", "UBAR"))
#: a predicate-bank move that writes the predicates its mask selects (R2P,
#: UR2UP): an inserted one is refused outright when the pair is guarded
_BANK_WRITERS = frozenset(("R2P", "UR2UP"))

#: Vector loads with unconditional full-width destinations, in registers.
_VECTOR_LOAD_ROOTS = frozenset(("LDS", "LDG", "LDL", "LD", "LDC", "LDCU"))
_VECTOR_WIDTH = {"64": 2, "128": 4, "256": 8}

#: every register, uniform register, predicate and uniform predicate: what
#: a call to a callee outside the program may read and write
_ALL_REGS = frozenset(["R%d" % k for k in range(256)] + ["UR%d" % k for k in range(256)]
                      + ["P%d" % k for k in range(7)] + ["UP%d" % k for k in range(7)])
CALL_ROOTS = frozenset(("CALL", "CALLU", "CALLA", "JCAL"))

#: control-flow & liveness root classifications
_FALL_ENDS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT", "RET", "KILL"))
#: a row that may end the lanes that reach it (``_next_kept``'s exit)
_ENDS_LANES = frozenset(("EXIT", "KILL", "RET", "BRK", "TRAP", "BPT"))
#: rows that decide which lanes run together: deleting one regroups them
_RECONVERGES = frozenset(("BSYNC", "BSSY", "WARPSYNC", "BMOV", "BREAK", "ENDCOLLECTIVE"))
#: rows that wait on or signal threads besides the lanes running them: a lane on an exit path
#: (_exit_only) runs none, so it meets no other thread before it leaves
_MEETS_OTHERS = frozenset(("BAR", "UBAR", "B2R", "SYNCS", "ARRIVES", "WARPSYNC", "BSSY",
                           "BSYNC", "BREAK", "BMOV", "ENDCOLLECTIVE"))

#: roots that write memory, synchronize or move control: an inserted one's
#: reads always count (its effect is not a register the walk can follow)
_IMPURE_PREFIXES = ("ST", "ATOM", "RED", "SU", "CCTL", "MEMBAR", "FENCE",
                    "SYNCS", "UBLK", "UTMA", "UTC", "ERRBAR", "BAR", "ARRIVE",
                    "WARPSYNC", "VOTE", "MATCH", "SHFL", "REDUX", "ELECT",
                    "NANOSLEEP", "YIELD", "LDGSTS", "LDGDEPBAR", "DEPBAR",
                    "TMA", "UGETNEXTWORKID", "ACQ", "CS2R", "S2R", "S2UR",
                    "CS2UR")

#: Caller-owned global/shared/uniform stores and reductions only
#: (ktime/pristine.py STORES_PRIVATE). Atomics that return a register
#: propagate a use and are excluded below.
PRIVATE_STORE_ROOTS = frozenset(("STG", "STS", "USTGR", "REDG"))
#: no atomic: ktime's only one (the slot claim's ATOM.E.ADD) writes a register
PRIVATE_ATOM_ROOTS: frozenset = frozenset()

#: an inserted transfer: what it reads chooses a path, which the path rules judge
_TRANSFER_ROOTS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT"))
#: transfers that read their operands when they issue and leave only after it
_READING_TRANSFERS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT"))

#: roots that load a register from memory a store can change (a constant bank load, LDC or LDCU,
#: reads what no store writes), and roots that may write memory (REDUX is a register reduction)
_LOAD_ROOTS = ("LDG", "LDS", "LDL", "LD", "LDSM", "ATOM", "SULD", "SUATOM", "TEX", "TLD", "TXD",
               "TMML")
_STORE_ROOTS = ("ST", "ATOM", "RED", "SU", "UBLK", "UTMA", "LDGSTS", "UTC")

#: roots a stand-in run may not hold: their effect reaches past the run other than as a register
_STAND_IN_REFUSED = ("ST", "ATOM", "RED", "SU", "LDGSTS", "LDGDEPBAR", "UBLK", "UTMA", "UTC",
                     "BAR", "UBAR", "UCGABAR", "CGAERRBAR", "SYNCS", "ARRIVE", "WARPGROUP",
                     "MEMBAR", "FENCE", "CCTL", "ERRBAR", "WARPSYNC", "BSSY", "BSYNC", "BMOV",
                     "UGETNEXTWORKID")
#: roots that read or write memory, or order it
_MEMORY_ROOTS = _STAND_IN_REFUSED + ("LD",)

#: registers that hold a constant
_CONST_REGS = frozenset(("RZ", "URZ", "PT", "UPT"))
#: what a stand-in's branch may decide on besides a clock read: moves and integer, logic and
#: predicate arithmetic, vector and uniform. A list of what is allowed, because a row of any other
#: kind may read machine state a kept row can read again (GETLMEMBASE, a lane id) or memory.
_EXIT_ARITH = frozenset(
    "MOV IMAD IADD IADD3 IABS IMNMX IMUL IDP I2I LEA LOP3 SHF ISETP PLOP3 P2R R2P SEL PRMT FLO "
    "POPC BMSK BREV SGXT R2UR VIADD VIMNMX VIMNMX3 VIADDMNMX "
    "UMOV MOV64IUR UIMAD UIADD3 UIABS UIMNMX ULEA ULOP3 USHF UISETP UPLOP3 UP2UR UR2UP USEL UPRMT "
    "UFLO UPOPC UBMSK UBREV USGXT UVIADD UVIMNMX".split())

#: rows whose result depends on which lanes run together. (An R2UR reads one lane of a value ptxas proved
#: uniform, and a barrier counts threads, so neither is here though ``_LANE_ROOTS`` holds them)
_MASK_ROOTS = frozenset(("VOTE", "VOTEU", "SHFL", "MATCH", "REDUX", "CREDUX", "ELECT"))
#: rows that may send a lane somewhere other than the next row (``_run_reconverges``); an exit ends it
_RUN_TRANSFERS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "BREAK", "BPT", "RTT",
                            "TRAP", "EXIT", "KILL"))
#: rows after which a BSYNC may let the lanes waiting at it go on without the ones that ran them: on an A100
#: no BSYNC regrouped lanes that had run a NANOSLEEP while the warp was split, ptxas's own included
#: (analysis/inline_sass_split_3456/); YIELD gives up the turn the same way, untested
_GIVES_UP_TURN = frozenset(("NANOSLEEP", "YIELD"))

#: a path this many cycles long clears any fixed-latency floor of the arch's tables whatever it holds
_FLOOR_FAR_CYCLES = 64
#: how many CALLs deep a walk keeps where each callee returns; deeper, a RET may go to any return site
CALL_DEPTH = 4

# ---- Compiled regexes -------------------------------------------------------
# Each guard spelling below is the one main's own parser used: ``_opcode_tok``, ``_region_defs`` and
# ``_pred_writers`` strip P0-P6 and PT, ``_sure_writes`` and ``opcode_root`` P0-P7 and PT. Merging
# them widened what ``_opcode_tok`` read as a queue op (``@!UP7 UBLKPF.L2`` became a covering
# prefetch), so they stay apart.

#: a guard under which a row may not run (``@!PT`` never does; ``@PT`` and ``@UPT`` always do)
_MAYBE_SKIPPED = re.compile(r"^\s*@(?!U?PT\s)")
_TRAILING_HEX = re.compile(r"(?<![-\w])0x([0-9a-fA-F]+)\s*$")
_ROOT = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?([A-Z][A-Z0-9_]*)")
_NEVER = re.compile(r"^\s*@!U?PT(?![0-9A-Za-z_])")
_NEVER_PT_PREFIX = re.compile(r"^\s*@!U?PT\b")
_ANY_REG = re.compile(r"(?<![A-Za-z0-9_])(UR|R|UP|P)(\d+)(?![0-9])")
_GUARD = re.compile(r"^\s*@!?(U?P[0-6])(?![0-9A-Za-z_])")
_GUARD_TEXT = re.compile(r"^\s*(@!?U?P[0-6])(?![0-9A-Za-z_])")
#: a row's guard, so the sure writes of a guarded row that always runs can be read without it
_GUARD_PREFIX = re.compile(r"^\s*@!?U?P[0-6T]\s+")
#: the guard ``_sure_writes`` strips before it reads a row's destinations (P7 and UP7 too)
_SURE_WRITES_GUARD = re.compile(r"^\s*@!?U?P[0-7T]\s+")
_ALWAYS_RUNS_RE = re.compile(r"^\s*@(\S+)\s")
_TOK_RE = re.compile(r"\s*(\S+)")
_SYNC_TOK_RE = re.compile(r"^\s*(?:@U?PT\s+)?(\S+)")

#: a load's one address operand and nothing after it
_ADDR_ONLY = re.compile(r"^(?:desc\[UR\d+\]|c\[[^\]]*\])?\[[^\]]*\]$")
_FULL_WIDTH_RE = re.compile(r"^([A-Z0-9_.]+)\s+(U?R)(\d+)\s*,\s*(.*)$")

#: ktime's spill slots, ``STL [R1-S+4k], Rv`` and ``LDL Rv, [R1-S+4k]`` (regsite/spill.py)
#: (ktime spells a negative slot ``[R1+-0x10]``)
_SPILL = re.compile(r"^(STL|LDL)((?:\.\w+)*)\s+(?:\[(R1(?:\s*\+?\s*-?\s*0x[0-9a-fA-F]+)?)\],"
                    r"\s*(R\d+)|(R\d+),\s*\[(R1(?:\s*\+?\s*-?\s*0x[0-9a-fA-F]+)?)\])\s*;?\s*$")

#: ktime's counted exit site (ktime/epilogue.py _counting_site_rows): the ballot of the lanes the
#: EXIT ends, their removal from the remaining lanes (URr &= ~URt, UPk = URr != 0), and the
#: uniform branch to the exit block when none remain
_SITE_VOTE = re.compile(r"^\s*VOTEU\.ANY\s+(UR\d+),\s*UPT,\s*(!?U?P(?:[0-6]|T))\s*;?\s*$")
_SITE_REMOVE = re.compile(r"^\s*ULOP3\.LUT\s+(UP[0-6]),\s*(UR\d+),\s*(UR\d+),\s*(UR\d+),\s*URZ,"
                          r"\s*0x30,\s*!UPT\s*;?\s*$")
_SITE_BRANCH = re.compile(r"^\s*BRA\.U\s+!(UP[0-6]),\s*\S")

#: special registers whose value no compiler knows
_UNKNOWN_SR = re.compile(r"\bSR_(?:CLOCK|GLOBALTIMER)")
#: an access narrower than a register
_SUBWORD = re.compile(r"\.[US](?:8|16)(?:\.|$)")
#: a memory operand of one base register and an immediate offset
_MEM_OFFSET = re.compile(r"\[\s*(U?R(?:\d+|Z))\s*\+\s*(-?(?:0x[0-9a-fA-F]+|\d+))\s*\]")
#: an unguarded move of zero, which gives a marker's base
_ZERO_MOVE = re.compile(r"^\s*U?MOV\s+(U?R\d+)\s*,\s*(?:U?RZ|0x0|0)\s*;?\s*$")
#: an unguarded CTA-scope memory barrier, as ptxas spells `membar.cta` on sm_100a, sm_103a and sm_120a: what
#: an inline SASS block's `fence` option puts at both ends of its marker code
#: (studio/kernelscope/docs/INLINE_SASS.md §4), deleted with that code. A region may hold it anywhere, because a
#: barrier returns no value; other spellings (`MEMBAR.ALL.CTA`, which `fence.proxy.async` starts with) stay
#: memory rows.
_MARKER_FENCE = re.compile(r"^\s*MEMBAR\.SC\.CTA\s*;?\s*$")
#: a constant-bank operand, bound (``c[0x0][0x160]``) or bindless (``cx[UR4][0x160]``)
_CBANK = re.compile(r"\bcx?\[")
_SRZ_RE = re.compile(r"\bSRZ\b")
#: a marker access's width in bytes, by its opcode's size suffix (32-bit without one)
_ACCESS_BYTES = re.compile(r"\.(64|128)(?:\.|$)")

#: The marker lane guard. Inline SASS's glue loads each value a block hands on under ``@p``, with p
#: a test that the lane's SR_EQMASK is not zero, and first moves the mask into the register, so
#: ptxas knows nothing of the value a lane ends with. A running lane's own bit is set in its mask,
#: so p is true in every lane that runs, and the guarded load always overwrites the move.
_LANE_MASK_RE = re.compile(r"^\s*S2R\s+(R\d+)\s*,\s*SR_EQMASK\s*;?\s*$")
_LANE_TEST_RE = re.compile(r"^\s*ISETP\.NE(?:\.U32)?\.AND\s+(P[0-6])\s*,\s*PT\s*,\s*(R\d+)(?:\.reuse)?"
                           r"\s*,\s*RZ\s*,\s*PT\s*;?\s*$")
#: the register copies the matcher follows from the mask (inline_sass/region.py's _lane_shape): a
#: plain MOV, IMAD.MOV.U32 of RZ times RZ plus the source, and MOV.64 unit by unit
_REG_COPY_RE = re.compile(r"^\s*(?:MOV|IMAD\.MOV\.U32\s+(?=R\d+\s*,\s*RZ\s*,\s*RZ\s*,))\s*(R\d+)\s*,"
                          r"(?:\s*RZ\s*,\s*RZ\s*,)?\s*(R\d+)(?:\.reuse)?\s*;?\s*$")
_MOV64_RE = re.compile(r"^\s*MOV\.64\s+R(\d+)\s*,\s*R(\d+)(?:\.reuse)?\s*;?\s*$")
#: an unguarded ``PLOP3.LUT d, PT, a, b, c, lut, lut2`` that writes one predicate (ptxas copies the
#: lane guard with it, spelling lut2 0x0 on sm_90a and before and 0x8 after)
_PLOP3_RE = re.compile(r"^\s*PLOP3\.LUT\s+(P[0-6])\s*,\s*PT\s*,\s*(!?P[0-6T])\s*,\s*(!?P[0-6T])\s*,"
                       r"\s*(!?P[0-6T])\s*,\s*(0x[0-9a-fA-F]+)\s*,\s*0x[0-9a-fA-F]+\s*;?\s*$")

#: a RET's head: its opcode and the register it returns through
_RET_HEAD = re.compile(r"^(\s*(?:@\S+\s+)?RET(?:\.[A-Z0-9]+)*\s+R\d+)\b")
#: a return-address bake (sass_sched.retaddr's spellings): its head, then the address
_BAKE = re.compile(r"^(\s*(?:@\S+\s+)?(?:MOV|IMAD\.MOV\.U32)\s+R\d+,\s*(?:RZ,\s*RZ,\s*)?)"
                   r"(0x[0-9a-fA-F]+|\d+)\s*;?$")

#: Removing .reuse reads the register file; adding it can read stale
#: cache past a write. A clone may drop flags, never add them.
_REUSE = re.compile(r"\.reuse\b")
_BAR_RE = re.compile(r"\bB(\d+)\b")
_SLOT_RE = re.compile(r"\[[^\]]*\]")
_WARPSYNC_ALL_RE = re.compile(r"\.ALL\b|\b0xffffffff\b")


# ---- Token helpers ----------------------------------------------------------


def opcode_root(text: str) -> str:
    m = _ROOT.match(text or "")
    return m.group(1) if m else ""


def _opcode_tok(text: str) -> str:
    t = _GUARD_PREFIX.sub("", text or "")
    m = _TOK_RE.match(t)
    return m.group(1).rstrip(";") if m else ""


def _in_queue(text: str, queue) -> bool:
    return opcode_root(text) in queue[0] or _opcode_tok(text) in queue[0]


def _queue_of(text: str):
    return next((q for q in _QUEUE_COVERS if _in_queue(text, q)), None)


def _always_runs(text: str) -> bool:
    """No guard, or ``@PT`` / ``@UPT`` (``@!PT`` never runs, so the row falls through)."""
    m = _ALWAYS_RUNS_RE.match(text or "")
    return m is None or m.group(1) in ("PT", "UPT")


def guard_text(text: str) -> Optional[str]:
    m = _GUARD_TEXT.match(text or "")
    return m.group(1) if m else None


def _guard_pred(text: str) -> Optional[str]:
    m = _GUARD.match(text or "")
    return m.group(1) if m else None


def _lane_row(text: str) -> bool:
    return opcode_root(text) in _LANE_ROOTS or "ACTIVEMASK" in (text or "")


def _uniform(reg: str) -> bool:
    return reg.startswith("UR") or reg.startswith("UP")


def _ends(text: str) -> bool:
    return opcode_root(text) == "EXIT" and not may_fall_through(text)


def _loads(text: str) -> bool:
    root = opcode_root(text)
    return root in _LOAD_ROOTS or root.startswith(("ATOM", "SU", "TEX"))


def _stores(text: str) -> bool:
    root = opcode_root(text)
    return root.startswith(_STORE_ROOTS) and root != "REDUX"


def _slot(text: str) -> str:
    """A load's or store's address operands, as written (``[R1+0x10]``)."""
    return "".join(_SLOT_RE.findall(text or ""))


def _barrier(v) -> int:
    return _BARRIER_NONE if v is None else v


def _conv_barrier(text: str) -> Optional[str]:
    """The convergence barrier (``B0``..) a BSSY arms or a BSYNC waits on, or None if none is named."""
    m = _BAR_RE.search((text or "").split(None, 1)[-1])
    return m.group(0) if m else None


def _regroup_key(text: str) -> Optional[str]:
    """The barrier a BSYNC waits on, "warp" for a WARPSYNC of the whole warp, else None. A WARPSYNC of a
    register's mask or a collective one may regroup only some lanes."""
    root = opcode_root(text)
    if root == "BSYNC":
        return _conv_barrier(text)
    if root == "WARPSYNC" and ".COLLECTIVE" not in text and _WARPSYNC_ALL_RE.search(text):
        return "warp"
    return None


def _syncs_init(text: str) -> bool:
    if guard_text(text) is not None:
        return False
    m = _SYNC_TOK_RE.match(text or "")
    tok = m.group(1) if m else ""
    return tok.startswith("SYNCS.EXCH") or tok.startswith("USYNCS.EXCH")


def _queued(text: str, queue) -> bool:
    return guard_text(text) is None and opcode_root(text) in queue[0]


# ---- Pipe resolver ----------------------------------------------------------

# path -> (sha256 of the pipes.json bytes it was parsed from, its opcode -> pipe catalog). Only a
# parsed catalog is kept, so a file that could not be read or parsed is read again next time.
_PIPE_CATALOGS: Dict[str, tuple] = {}


def _pipe_catalog(path: str) -> Optional[dict]:
    """The opcode -> pipe catalog of the pipes.json at path, or None when it cannot be read; one
    stat per call while the file keeps its bytes."""
    from .. import identity
    try:
        sha = identity.digest(path)
    except OSError:
        return None
    identity.note(path)
    hit = _PIPE_CATALOGS.get(path)
    if hit is not None and hit[0] == sha:
        return hit[1]
    try:
        with open(path, "rb") as f:
            data = f.read()
        raw = json.loads(data)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    cat = {k: (v["scheduling_pipe"] if "scheduling_pipe" in v else v.get("pipe"))
           for k, v in raw.items() if isinstance(v, dict)}
    # keyed by the bytes parsed, so a file rewritten since the digest is read again next time
    _PIPE_CATALOGS[path] = (hashlib.sha256(data).hexdigest(), cat)
    return cat


def pipe_resolver(arch: Optional[str]) -> Callable[[str], Optional[str]]:
    """``text -> pipe`` from the arch's committed pipes.json, without loading it into
    analyze_deps's global; one resolver for both sides of the waiver. An unknown pipe never
    waives a window an inserted row sits in."""
    from .. import arches, paths
    cat = None
    try:
        canon = arches.canonical_arch(arch, alias=True) if arch else None
        if canon:
            cat = _pipe_catalog(os.path.join(paths.unit_root("sass-isa"), "schemas", canon,
                                             "pipes.json"))
    except Exception:                                   # noqa: BLE001 - unresolved
        cat = None

    def pipe_of(text: str) -> Optional[str]:
        if cat is None:
            return None
        root = opcode_root(text)
        if not root:
            return None
        got = cat.get(root)
        if got is not None:
            return got
        return "pipe_uniform" if root.startswith("U") else None
    return pipe_of
