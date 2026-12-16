"""The barrier rule tables: which ops complete in order, which waits cover which
writes and reads, and the per-arch rule sets the scan and the cfg walk read."""

import bisect
import collections
import functools
import operator
import os
import re
from collections import namedtuple

import sass_rw
from predict_stall import ARCH_ALIAS
from rsi_core.arches import ALL_ARCHS as _ALL_ARCHS, canonical_arch
from rsi_core.sass_text import depbar_drains, depbar_form, may_skip, never_runs as guard_never_runs
from rsi_core import serve_mode
from rsi_core import paths as rsi_paths

DEFAULT_DATA = rsi_paths.sched_data_dir()
SCRATCH = os.path.join(DEFAULT_DATA, "under_dive", "scratch_barver")

# rule, kind, row i, producer j (-1 none), reg, barrier (-1 none), issued-cycle spacing,
# severity, note
Hazard = namedtuple("Hazard", "rule kind i j reg bar spacing sev note")

# S0: a row only the no-rule guess classified has no dependency model: refused in every
# posture (INFO under the sass_rw.GUESS_ENV research opt-in)
GUESS_RULE = "S0"

# U1: a dependency NVIDIA's reference covers and the schedule does not
# (undercoverage_vs_reference only)
UNDERCOVER_RULE = "U1"
_COVER_HAZ_KINDS = {
    "raw": "raw", "waw": "waw", "war": "war",
    "raw-nosb": "raw", "waw-nosb": "waw", "war-nosb": "war",
}

# KernelScope's ktime and inline SASS readers still match this (lane p2-fixes moves them to
# rsi_core.sass_text.depbar_form); sass-isa reads every DEPBAR through depbar_form.
DEPBAR_RE = re.compile(
    r"\bDEPBAR(?:\.LE)?\s+SB(\d)\s*,\s*(0x[0-9a-fA-F]+|\d+)\b")
HEXRE = re.compile(r"0x[0-9a-fA-F]+")


def s10_depbar(t):
    """A DEPBAR that S10 floors: every one, ``DEPBAR.LE SBn, k`` and ``DEPBAR {..}``
    alike (both hold nothing back at stall 1-2 on sm_120a), and a spelling
    the parser does not know, which may be either."""
    return depbar_form(t) is not None


LANE_RE = re.compile(r"_t(\d+)_t(\d+)")

BOUNDARY_ROOTS = {"BRA", "BRX", "BRXU", "JMP", "JMX", "EXIT", "RET", "CALL",
                  "KILL", "BREAK", "BSYNC", "WARPSYNC"}
FLOWBREAK = {"BRA", "BRX", "BRXU", "JMP", "JMX", "EXIT", "RET", "KILL",
             "BREAK"}
# The S6 / S10 scans follow every CFG successor here.  CALL is not a FLOWBREAK,
# which also clears the linear unsb state.
WALK_BREAKS = FLOWBREAK | {"CALL"}
_STRAIGHT = object()
# successor landings one S6 / S10 walk takes before refusing
FOLLOW_CAP = 4096



TOKEN_WAITERS = frozenset({
    "SYNCS", "USYNCS", "UTMALDG", "UTMASTG", "UTMACCTL", "UTMACMDFLUSH",
    "UTMAREDG",
    "UBLKCP", "UBLKRED", "STAS", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCIMMA",
    "UTCBAR", "UTCCP", "UTCATOMSWS", "LDTM", "STTM", "REDAS"})
# S6 token FENCEs: .S = fence.proxy.async (next BAR or async op), .T = tcgen05.wait (next
# TMEM access)
FENCE_TOKENS = ("FENCE.VIEW.ASYNC.S", "FENCE.VIEW.ASYNC.T")






FENCE_S_WAITERS = TOKEN_WAITERS - {"LDTM", "STTM", "UTMACMDFLUSH"}

def depbar_le(text):
    """``(n, k)`` for any ``DEPBAR.LE SBn, k`` the parser knows, guarded or not and the
    combined form's list aside: the index the wait names and its count (None for a
    register, which may be any count).  None for every other row."""
    f = depbar_form(text)
    return (f.sb, f.count) if f is not None and f.known and f.sb is not None else None


def depbar_set(text):
    """The indices a bare ``DEPBAR {..}`` lists, guarded or not, or None for any other row
    (the combined ``DEPBAR.LE SBn, k, {..}`` is a .LE wait whose list drains nothing)."""
    f = depbar_form(text)
    return f.listed if f is not None and f.known and f.sb is None else None


def _depbar_count(s):
    """Hex or decimal (int(s, 0) refuses a leading-zero decimal).  KernelScope's ktime
    reads it with DEPBAR_RE until lane p2-fixes moves it to depbar_form."""
    return int(s, 16) if s[:2].lower() == "0x" else int(s)


def depbar_group_waits(texts):
    """``[(row, n)]``: each ``DEPBAR.LE SBn, k`` (a register count included), the group
    waits a completion token's index must match."""
    return [(i, le[0]) for i, t in enumerate(texts)
            if (le := depbar_le(t)) and (le[1] is None or le[1] <= 15)]


def depbar_set_waits(texts):
    """``[(row, indices)]``: each bare ``DEPBAR {..}`` that drains an index.  One under a
    guard that may be false drains nothing, so it is none (S6 refuses it as
    guarded-depbar)."""
    return [(i, s) for i, t in enumerate(texts)
            if depbar_set(t) is not None and (s := depbar_drains(depbar_form(t)))]


def token_drained_inline(texts, metas, watdb, i, idx, brk=None):
    """True when the completion token row ``i`` sets on ``idx`` is fully drained in
    straight-line code before any flow break or other DEPBAR: a wait bit, an unguarded
    ``DEPBAR.LE SBidx, 0`` or ``DEPBAR {..idx..}``.

    Law Z3 exists because a group wait names its index; a token drained outright first
    needs no group wait (triton ``tma_matmul``'s tensormap update).  The row's own wait
    bits do not count (S8).  The exemption only moves the token's completion earlier, so
    no read loses protection."""
    for j in range(i + 1, len(texts)):
        if (watdb[j] >> idx) & 1:
            return True
        t = texts[j]
        rj = metas[j][3]
        if rj == "DEPBAR":
            # unlike a wait bit, it drains nothing under a false guard, nor by a count
            return idx in depbar_drains(depbar_form(t))
        if (rj in WALK_BREAKS) if brk is None else brk(j):
            return False
    return False





COUNTED_INORDER_WQ = frozenset(("ldgdepbar_wq",))

COUNTED_INORDER_WROOTS = frozenset(("LDS",))
COUNTED_INORDER_W_ARCHES = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")


COUNTED_INORDER_WQ_ARCHES = {"fp64_wq": ("sm_103a", "sm_120a"),
                             "xu_wq": ("sm_120a",)}


COUNTED_PTXAS_WROOTS = {"DMMA": ("sm_100a", "sm_103a", "sm_120a")}
# cp.async.bulk.wait_group k lowers to UTMACMDFLUSH then DEPBAR.LE SBn, k (law Z3).
# Unguarded only: a predicated FLUSH's arming is unmeasured.
COUNTED_INORDER_RTOKEN = frozenset(("UTMACMDFLUSH",))


SYNCS_ROOTS = frozenset({"SYNCS", "USYNCS"})













MBAR_ROOTS = SYNCS_ROOTS | frozenset({
    "UTMALDG", "UBLKCP", "UBLKRED", "STAS", "REDAS", "UGETNEXTWORKID", "UTCBAR",
    "ARRIVES"})
USYNCS_ARCHES = frozenset()
_FLEET_ARCHES = frozenset(_ALL_ARCHS)












BAR_SYNC_STS_READ_ARCHES = frozenset(("sm_80", "sm_89"))





BAR_SYNC_STS_READ_GAP = 6


def bar_sync_completes_sts(canon, stall):
    """True when an unguarded plain ``BAR.SYNC`` with stall count ``stall`` completes the
    pending STS source holds on ``canon``, False when it only marks them synced, as
    ``BAR.SYNC.DEFER_BLOCKING`` does.  Any spelling ``canonical_arch`` reads works
    (``SM80`` is sm_80); anything else is no measured arch.  The stall count is the least
    issue gap to every later row."""
    return (canonical_arch(canon, alias=True) in BAR_SYNC_STS_READ_ARCHES
            and stall >= BAR_SYNC_STS_READ_GAP)


def syncs_tok(text):
    tok = opcode_tok(text)
    return tok[1:] if tok.startswith("USYNCS.") else tok


def _syncs_token_form(text):
    """The dest-less mbarrier init / invalidate forms, whose wrtdb is a completion token
    (S6)."""
    return syncs_tok(text).startswith(("SYNCS.EXCH", "SYNCS.CCTL"))


_SYNCS_INIT_RE = re.compile(
    r"\bU?SYNCS\.EXCH\S*\s+URZ\s*,\s*\[([^\]]*)\]")


_ADDR_RE = re.compile(r"^(\w+)(?:([+-])(0x[0-9a-fA-F]+|\d+))?$")


def syncs_init_address(text):
    """A dest-less ``SYNCS.EXCH``'s address, canonical ``(base, offset)`` for ``[URn+imm]``
    spellings, else the text without spaces; None for any other row. A request that keeps nothing
    (rsi_core.serve_mode) keeps its rows in its batch's own memo only."""
    if not serve_mode.keep_nothing():
        return _syncs_init_memo(text)
    kept = serve_mode.memo(("barrier_rules", "syncs_init"), None)
    if kept is None:
        return _syncs_init_address(text)
    if text not in kept:
        kept[text] = _syncs_init_address(text)
    return kept[text]


def _syncs_init_address(text):
    m = _SYNCS_INIT_RE.search(text)
    if not m:
        return None
    a = m.group(1).replace(" ", "")
    p = _ADDR_RE.match(a)
    if not p:
        return a
    off = int(p.group(3), 0) if p.group(3) else 0
    return (p.group(1), -off if p.group(2) == "-" else off)


_syncs_init_memo = functools.lru_cache(maxsize=65536)(_syncs_init_address)


def syncs_init_token_waiter(init_text, root, text):
    """True when row (``root``, ``text``) consumes the completion token of the mbarrier
    init or invalidate ``init_text``: an op that names an mbarrier (MBAR_ROOTS) or a BAR,
    except an init at another address.

    ptxas writes runs of inits at stall 1 and waits none (99.92% of 2.77M), while every
    first real use is waited.  A re-init at the same address stays a waiter; two base
    registers read as two mbarriers.  An op with no mbarrier operand is no
    waiter: NVIDIA issues the UTMACMDFLUSH right after an invalidate with its token
    pending (TE's quantize_gated_mxfp8_kernel, sm_100a)."""
    if root == "BAR":
        return True
    if root not in MBAR_ROOTS:
        return False
    if root not in SYNCS_ROOTS:
        return True
    a = syncs_init_address(init_text)
    b = syncs_init_address(text)
    return a is None or b is None or a == b


def depbar_token_index(texts, at=None, waits=None, sets=None, roots=None):
    "The scoreboard index a kernel's cp.async group wait names, or None."
    named = depbar_group_waits(texts) if waits is None else waits
    if at is not None:
        pin = token_index_pin(texts, at, named, sets, roots)
        return None if pin is None else pin[0]
    if not named:
        return None
    cnt = collections.Counter(b for _, b in named)
    return min(cnt, key=lambda b: (-cnt[b], b))


def token_index_pin(texts, at, waits=None, sets=None, roots=None):
    """The generator's pin for the token row ``at``, a tuple of the indices to try in
    order, or None when any index will do.  The .LE's index alone whenever
    ``token_index_allowed`` leaves it (origin/main's pin: NVIDIA's words keep their
    plans), and when none fits (S6 names the conflict); else the allowed indices, and
    the allocator takes the first free one, so a live index is not waited a cycle after
    the token (S7).  An _le_conflict conflict leaves the .LE's index or none, the pin either way,
    so the CFG walk is S6's alone."""
    waits = depbar_group_waits(texts) if waits is None else waits
    sets = depbar_set_waits(texts) if sets is None else sets
    allowed, _why = _token_index_by_sets(texts, at, waits, sets, roots)
    le = _group_wait_at(waits, at)[1] if waits else None
    if le is not None and (le in allowed or not allowed):
        return (le,)
    if not allowed or allowed == _ALL_SB:
        return None
    return tuple(sorted(allowed))


_ALL_SB = frozenset(range(6))


def _sbs(idx):
    return ", ".join("SB%d" % b for b in sorted(idx))


def _le_count(texts, row):
    """The count of the group wait at ``row``: None for a register, which may be any."""
    return depbar_le(texts[row])[1]


def _class_metas(texts):
    from analyze_deps import classify_cached, refine_metas
    return refine_metas(texts, [classify_cached(t, allow_guess=True) for t in texts])


def _class_roots(texts):
    """The rows' roots as the classifier reads them (a control row that never
    transfers is a NOP), for a caller that passes none."""
    return [m[3] for m in _class_metas(texts)]


def _flow_break(roots, texts, j):
    """Straight-line control may not continue past row ``j``: WALK_BREAKS, or a
    transfer (BSYNC, a collective region, BRXU / JMXU)."""
    from barrier_flow import transfer_candidate  # barrier_flow imports this module
    return roots[j] in WALK_BREAKS or transfer_candidate(roots[j], texts[j])


def token_index_allowed(texts, at, waits=None, sets=None, roots=None, follow=None,
                        others=None):
    '``(indices, why)``: the indices the completion token row ``at`` sets may take (an\n    LDGDEPBAR\'s; by law Z3 a UTMACMDFLUSH\'s read barrier), and S6\'s reason for any other,\n    after "<op> sets SBn but".'
    waits = depbar_group_waits(texts) if waits is None else waits
    sets = depbar_set_waits(texts) if sets is None else sets
    allowed, why = _token_index_by_sets(texts, at, waits, sets, roots)
    if waits and len({b for _r, b in waits}) > 1 and len(allowed) == 1:
        le = _group_wait_at(waits, at)
        if allowed == {le[1]}:
            hit = _le_conflict(texts, at, le[1], waits, sets, follow, others)
            if hit is not None:
                return frozenset(), hit
    return allowed, why


def _token_index_by_sets(texts, at, waits, sets, roots):
    le = _group_wait_at(waits, at) if waits else None
    one, why = ((frozenset((le[1],)), "DEPBAR.LE names SB%d" % le[1]) if le
                else (_ALL_SB, ""))
    if not sets:
        return one, why
    roots = _class_roots(texts) if roots is None else roots
    set_at, le_at = dict(sets), dict(waits)
    pending = None  # the counted .LE the token may still be pending past
    for j in range(at + 1, len(texts)):
        s = set_at.get(j)
        if s is not None:
            if pending is not None:
                return (one, why) if le[1] in s else (frozenset(), (
                    "the DEPBAR at %d after the counted DEPBAR.LE at %d drains only %s"
                    % (j, pending, _sbs(s))))
            if le is not None and le[1] in s:
                return one, why     # origin/main's pin and check fit
            if le is None or _le_count(texts, le[0]) == 0:
                return s, "the DEPBAR at %d it meets first drains only %s" % (j, _sbs(s))
            return frozenset(), ("the DEPBAR at %d drains it first, and not SB%d that the "
                                 "counted DEPBAR.LE at %d counts" % (j, le[1], le[0]))
        if j in le_at:
            if pending is None:          # le itself: the first .LE past the token
                if _le_count(texts, j) == 0:
                    return one, why
                pending = j
            elif le_at[j] == le[1] and _le_count(texts, j) == 0:
                return one, why
            continue
        if _flow_break(roots, texts, j):
            if roots[j] == "EXIT" and not may_skip(texts[j]):
                return one, why
            break
    every = functools.reduce(operator.and_, (s for _r, s in sets), one)
    if every == one:
        return one, why
    return every, ("a flow break comes before it is drained, so it must sit in every "
                   "DEPBAR {..}%s: %s" % (" and on DEPBAR.LE's SB%d" % le[1] if le else "",
                                          _sbs(every) or "no index"))


def _le_conflict(texts, at, n, waits, sets, follow=None, others=None):
    """S6's reason when, on some path from the token row ``at`` (on index n, the
    first .LE's), a ``DEPBAR.LE`` on another index may be its group wait, or the walk
    gives no verdict before the token drains; else None.

    Every path is walked until the token drains: a full .LE on n, a bare set with n
    in it, an unguarded EXIT.  A .LE on another index met first, or a full
    one met while the token may still be pending past a counted .LE on n, may be the
    wait the read sits behind, and it never waits n.  NVIDIA drains other queues
    between cp.async waits, and those pass: a counted .LE on another index while
    pending (multistage GEMMs, ``DEPBAR.LE SB5, 0xf``: 748 tokens) and the combined
    form on another index (``DEPBAR.LE SB1, 0x0, {3,2}``, cuBLAS trsm on sm_89: 16;
    ptxas lowers cp.async.wait_group to the plain form), but only
    on an index no other token rides (``others``): a .LE there is that token's group
    wait, and wait_group counts every group, so it may be this one's
    (copy A; token A; `DEPBAR.LE SB5, 0x1`; copy B; token B on SB0;
    `DEPBAR.LE SB0, 0x1`; `LDS` of A).  The walk reads no wait bits: each rule that let
    one end a path opened a hole.  The paths are
    the other S6 scans' (``follow``, ``barrier_flow.RowPaths``): a resolvable CALL
    enters its callee and falls through with the pre-call state, which may only add
    conflicts (a callee can only leave the token pending or drain it), and a RET
    inside the callee ends its path; an indirect branch, a RET with no CALL on the
    path, an unproven RET and the walk's cap refuse."""
    le_at = {r: (b, _le_count(texts, r)) for r, b in waits}
    set_rows = {r for r, _s in sets}
    if follow is None:
        from barrier_flow import RowPaths  # barrier_flow imports this module
        follow = RowPaths(texts, _class_metas(texts)).follow
    hit = []

    def step(j, pend):
        if hit or j in set_rows:
            return pend, True
        if j not in le_at:
            return pend, False
        m, cnt = le_at[j]
        if m == n:
            return True, cnt == 0
        # a register count may hold 0, a full drain, so only an immediate one is counted here
        if (depbar_form(texts[j]).listed or (pend and cnt is not None and cnt != 0)) \
                and others is not None and m not in others:
            return pend, False      # the combined form, or a counted drain of another queue
        hit.append(
            "the DEPBAR.LE SB%d at %d may be its group wait on a path where the one on SB%d "
            "is not met first" % (m, j, n) if not pend else
            "the full DEPBAR.LE SB%d at %d may be its group wait while it is pending past a "
            "counted one on SB%d" % (m, j, n) if cnt == 0 else
            "the DEPBAR.LE SB%d at %d may be its group wait while it is pending past a counted "
            "one on SB%d: %s" % (m, j, n, "its register count may be 0, a full drain"
                                 if cnt is None else "another token rides SB%d" % m
                                 if others is not None
                                 else "the indices other tokens ride are unknown"))
        return pend, True

    lost = follow(at, False, step)
    if hit:
        return hit[0]
    if lost is not None:
        return "the walk from it gives no verdict before it drains%s" % lost
    return None


def _group_wait_at(waits, at):
    """The (row, index) group wait row ``at`` answers to: the first past it, else the
    last."""
    k = bisect.bisect_right(waits, (at, 10))
    return waits[k] if k < len(waits) else waits[-1]


def _group_wait_full(texts, at, waits):
    """True when the group wait depbar_token_index picks is a full drain."""
    if not waits:
        return False
    return depbar_le(texts[_group_wait_at(waits, at)[0]])[1] == 0


# S1 variable-latency write producers: the generator's full complement, so foreign
# schedules cannot drop waits on the rest.  The tensor roots are trimmed per arch in
# arch_rule_sets.
VL_W_ROOTS = frozenset(
    "LDG LD LDL LDC LDCU LDGMC S2R S2UR ATOM ATOMG ATOMS ATOMCAS REDUX "
    "MATCH FCHK MUFU I2F F2I F2F SHFL LDS LDSM LDTM POPC FLO CCTL "
    "QSPC B2R BREV TEX TLD TLD4 TMML TXD TXQ IMMA MOVM FRND HMMA "
    "R2UR HSET2 "
    # SYNCS's ARRIVE state and PHASECHK predicate; dest-less forms are S5/S6's
    "SYNCS "



    "CLMAD "

    "SULD SUATOM".split())


DMMA_SB_ARCHES = ("sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a",
                  "sm_120a")
# S1 (allocates a write barrier) and S4 (holds its sources) have different evidence, so
# the tensor gates split.  S1: the pipeorder shape-b baseline (54/54 per cell).  sm_80's
# .049 IMMA wrtdb is the cover-elided chain signature, so it stays off.
DMMA_S1_ARCHES = ("sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a",
                  "sm_120a")
IMMA_S1_ARCHES = ("sm_75", "sm_100a", "sm_103a")
HMMA_S1_ARCHES = ("sm_75", "sm_80")





HMMA_NOOP_ARCHES = ("sm_80",)
# sm_80 HMMA wrtdb 9.4% is the cover-elided signature.  The demand tier admits only
# arches with zero demand noise (sm_80 measured 168 blocking records on NVIDIA's words).
HMMA_DEMAND_ARCHES = ("sm_75",)




S2_ROOTS = frozenset(
    "STG STS STL ST STSM STTM STAS REDG LDGSTS USTGR UREDGR UTMALDG UTMASTG "
    "UTMACCTL UTMACMDFLUSH UTMAREDG UBLKCP UTCHMMA UTCQMMA UTCOMMA UTCIMMA "
    "UTCBAR UTCCP UGETNEXTWORKID MEMBAR BAR "
    "SUST SURED REDAS UBLKRED UMEMSETS RED UBLKPF UBLKL2CCTL".split())

# S3 fixed-latency roots: zero allocations over 100.7M instructions in 11 datasets; CCTL
# deliberately absent.
S3_ROOTS = frozenset(
    "IMAD UIADD3 UMOV BRA ISETP FFMA LOP3 FMUL IADD3 MOV F2FP SHF LEA "
    "NOP R2UR FADD VIADD ULEA FSEL FMUL2 HADD2 UISETP SEL USHF PRMT "
    "FMNMX3 FSETP USEL BSSY BSYNC HMMA FFMA2 ULOP3 NANOSLEEP FMNMX IADD "
    "UIMAD FADD2 HFMA2 PLOP3 CALL CS2R IABS WARPSYNC ELECT EXIT HMNMX2 "
    "ENDCOLLECTIVE I2FP LEPC ULDC BPT VIMNMX VOTEU UPRMT VIADDMNMX R2P "
    "P2R DEPBAR QMUL4 ACQBULK RET VOTE UPLOP3 FSET HMUL2 IDP ARRIVES "
    "BREAK YIELD CGAERRBAR ERRBAR SGXT UFLO PREEXIT HSET2 UVIRTCOUNT "
    "UP2UR F2IP BRX UCGABAR_WAIT WARPGROUP UCGABAR_ARV VIMNMX3 VHMNMX "
    "QMMA HSETP2 HGMMA OMMA KILL JMP JMX BRXU TRAP".split())




R2UR_S1_ARCHES = ("sm_75", "sm_80", "sm_89")
HFP16_S1_ARCHES = ("sm_75",)
HFP16_S1_ROOTS = frozenset("HSET2 HSETP2 HFMA2 HMUL2 HADD2".split())

# S4 unsb WAR-tracked producers.  The XU class collects sources when the op leaves its
# queue, so a nearby ALU overwriter can land first (BREV raced 88/200 without the readb).
S4_XU_ROOTS = frozenset("MUFU I2F F2I F2F FRND FLO POPC BREV FCHK".split())
# S1: results always scoreboarded (P(wrt) 0.96-1.0); verifier VL_W_ROOTS in lockstep
ALWAYS_W = frozenset({
    "LDG", "LD", "LDL", "LDCU", "LDGMC", "S2R", "S2UR",
    "LDGDEPBAR", "QSPC", "MATCH", "B2R", "BREV", "FCHK", "REDUX",
    "POPC", "FLO", "TEX", "TLD", "TLD4", "TMML", "TXD", "TXQ",
    # arch-gated with the verifier's R2UR_S1_ARCHES / HFP16_S1_ARCHES:
    # R2UR on sm_75/sm_89 (wrtdb 1215/1215, 3069/3069), packed fp16 on sm_75
    "R2UR", "HSET2", "HSETP2", "HFMA2", "HMUL2", "HADD2",
    # surface load/atomic results land at memory latency
    "SULD", "SUATOM",
})
# variable latency, elidable only by in-order same-pipe cover (ELIDE_W)
VAR_W = frozenset({
    "MUFU", "I2F", "F2I", "F2F", "SHFL", "LDS", "LDSM", "LDTM",
    "MOVM", "FRND",
    # gated off on IMMA_FIXED_ARCHES (sm_120a IMMA releases at issue)
    "IMMA",
    # sm_75 only (HMMA_S1_ARCHES): variable latency on Turing
    "HMMA",
    # never seen in the tables, yet sm_120a reads it stale under stall-only
    # protection; verifier VL_W_ROOTS in lockstep
    "CLMAD",
})

ARCH_W = frozenset({"DADD", "DMUL", "DFMA", "DSETP", "DSET", "DMNMX", "DMMA"})
# DMMA scoreboards on every arch (DMMA_S1_ARCHES), so the fixed-latency skip is D-ops only
FP64_ARCH_W = ARCH_W - {"DMMA"}
# S2 store-class readb clients: they read sources after issue;
# UR sources via verify_barriers.ur_war_sources. Verifier S4_UNSB_ROOTS in lockstep.
STORE_R = frozenset({
    "STG", "STS", "STL", "ST", "STSM", "STTM", "RED", "REDG",
    "LDGSTS", "USTGR", "UREDGR",
    "SUST", "SURED", "SUATOM", "REDAS", "UMEMSETS",
})
# WAR-deadline readb clients: allocate iff a later writer reaches a source and
# the producer's own wrtdb wait does not cover it (S4); IMMA on IMMA_SB_ARCHES only.
WAR_R = frozenset({
    "LDG", "LD", "LDL", "LDC", "LDS", "LDSM", "LDTM", "SHFL",
    "MUFU", "I2F", "F2I", "F2F", "DMMA", "IMMA", "LDGMC", "CCTL",
    "POPC", "TLD", "FLO", "MATCH", "REDUX", "FRND", "MOVM", "BREV",
    "FCHK", "SULD",
})




ATOMICS = frozenset({"ATOM", "ATOMG", "ATOMS", "ATOMCAS"})
S4_UNSB_ROOTS = (
    frozenset("LDG LD LDL LDGMC LDS LDSM SHFL LDTM MATCH REDUX MOVM "


              "SULD "
              # The bulk unit reads its sources after issue
              "UBLKPF UBLKL2CCTL".split())
    # NVIDIA sets a read barrier on 95-99% (RED REDG, in STORE_R)
    | STORE_R
    # The atomics always set a read barrier
    | ATOMICS
    | S4_XU_ROOTS
)









S4_FP64_ROOTS = FP64_ARCH_W


F64_CONVERT_WAR = frozenset("F2F I2F F2I FRND".split())
CONVERT_HOLD_MODS = frozenset(("F64", "S64", "U64"))
# roots whose mods steer the kind split
MODAL = frozenset({"SYNCS", "USYNCS", "USETMAXREG", "UTCATOMSWS", "ATOMS", "ATOM", "ATOMG", "MEMBAR"})
# roots whose _policy depends on the mods; only MODAL is also memdeps'
# vocabulary (F2F or FENCE there would make every one a motion fence)
MODS_NEEDED = MODAL | F64_CONVERT_WAR | {"FENCE"}


def convert_holds_source(mods):
    return any(m in CONVERT_HOLD_MODS for m in mods)


_LDC_INDEXED_RE = re.compile(r"\[\s*R\d+")


def indexed_ldc(root, text):
    'indexed ldc.'
    return root == "LDC" and _LDC_INDEXED_RE.search(text) is not None


FP64_WAR_ARCHES = ("sm_120a", "sm_103a", "sm_89", "sm_80", "sm_75")




FP64_FIXED_LAT_ARCHES = ("sm_90a", "sm_100a")











FP64_INORDER_ARCHES = ('sm_103a', 'sm_120a', 'sm_89', 'sm_80', 'sm_75')
#: A DSETP's predicate is read late whatever its scoreboard says (A100:
#: guard reads wrong at 11-13 with the scoreboard waited).  The walks record DSETP
#: barrier-free and the RAW chain charges the law (silicon_rules.json sb_raw_floors).


#: The fp64 RAW floors that hold whatever any scoreboard says
#: (silicon_rules.json sb_raw_floors).
DOP_RAW_PRODUCERS = frozenset(("DFMA", "DMUL", "DADD"))
#: An sm_100a IMMA's write scoreboard is released at issue, so its RAW readers
#: take sb_raw_floors (NVIDIA's minimum spacing, an inference) while the barrier stays.
IMMA_RAW_PRODUCERS = frozenset(("IMMA",))
SB_FP64_CONSUMERS = frozenset(("DFMA", "DMUL", "DADD", "DSETP", "DMNMX", "DSET"))
SB_CONV_CONSUMERS = frozenset(("F2F", "F2I", "I2F", "F2FP", "I2FP", "FRND", "I2I",
                               "F2IP", "I2IP"))
SB_PRED_SOURCES = frozenset(("FSEL", "SEL", "USEL", "PLOP3", "P2R", "ISETP", "FSETP",
                             "HSETP2", "UPLOP3"))


def sb_raw_table(arch):
    """``{producer class: {consumer class: cycles}}`` of ``arch``, or None."""
    import silicon_rules
    t = silicon_rules.data().get("sb_raw_floors", {})
    a = ARCH_ALIAS.get(arch, arch)
    if a in t:
        return t[a]
    if a not in FP64_WAR_ARCHES and a not in FP64_FIXED_LAT_ARCHES:
        return t.get("default")
    return None


_ARCH_PIPES = {}    # input_identity.cached: (path, sha256 of the bytes read) -> {root: pipe}


def _arch_pipe(arch, root):
    """``root``'s scheduling pipe on ``arch``: the active classifier owner's catalog when it is
    ``arch``'s (inside an engine, the engine's own), else ``arch``'s per-arch catalog, read again
    when the file changes. A catalog that cannot be read answers "?", never another arch's pipe."""
    import analyze_deps
    a = ARCH_ALIAS.get(arch, arch) if arch else None
    if a is None or analyze_deps._resource_state()._PIPES_ARCH == a:
        return analyze_deps.pipe_of(root)
    import input_identity
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                        "schemas", a, "pipes.json")
    try:
        tab = input_identity.cached(_ARCH_PIPES, path, _pipe_table)
    except (OSError, ValueError, AttributeError, RuntimeError):   # RuntimeError: changed mid-read
        return "?"
    if root in tab:
        return tab[root]
    return "pipe_uniform" if root.startswith("U") else "?"


def _pipe_table(raw):
    import json
    return {r: (v["scheduling_pipe"] if "scheduling_pipe" in v else v.get("pipe", "?"))
            for r, v in json.loads(raw).items() if isinstance(v, dict)}


def sb_consumer_class(pclass, croot, kr, arch=None):
    """The consumer class of a read of a ``pclass`` producer's result, or None, which
    takes its row's max."""
    if pclass == "IMMA":
        return "imma" if croot == "IMMA" else "other"
    if pclass == "DSETP" and kr == "P.G":
        return "guard"
    if croot in SB_FP64_CONSUMERS:
        return "fp64"
    if pclass == "DSETP" and croot in SB_PRED_SOURCES:
        return "pred"
    # any register-pipe consumer takes the ALU floor (ptxas spaces DADD -> I2I at 10)
    p = _arch_pipe(arch, croot)
    if p in ("pipe_alu", "pipe_fma", "pipe_fmaheavy"):
        return "alu"
    if pclass == "DOP" and croot in SB_CONV_CONSUMERS:
        return "conv"
    if pclass == "DOP" and p == "pipe_xu":
        return "xu"
    return None


def dop_raw_law(arch):
    t = sb_raw_table(arch)
    return t.get("DOP") if t else None


def imma_raw_law(arch):
    t = sb_raw_table(arch)
    return t.get("IMMA") if t else None


def dsetp_pred_law(arch):
    t = sb_raw_table(arch)
    return t.get("DSETP") if t else None


FP64_UNCLASSIFIED_ARCHES = ()


def fp64_war_arch(arch) -> bool:
    """True (D-op sources are read late) unless ``arch`` is fixed-latency fp64, so an
    unknown arch is WAR (fail closed)."""
    return ARCH_ALIAS.get(arch, arch) not in FP64_FIXED_LAT_ARCHES


FP64_INORDER_ROOTS = frozenset("DADD DMUL DFMA DSETP".split())
# Tensor source-hold WAR is a tensor-pipe property, not FP64 throttling (DMMA readb 29-39%
# everywhere): untracked, a pinned DMMA readb=7 plus an overwriter passed fill_partial.
S4_TENSOR_ROOTS = frozenset(("DMMA", "IMMA"))
# IMMA scoreboard tracking per arch (readb .941 / .283, wrtdb 1.000 / .821 on sm_100a /
# sm_103a, exactly 0 on sm_120a / sm_90a): a demand elsewhere would flag NVIDIA's words.
IMMA_SB_ARCHES = ("sm_100a", "sm_103a")


IMMA_FIXED_ARCHES = ("sm_120a",)
# lockstep with barriers.py's GMEM_W
OWSB_GMEM_W = frozenset("LDG LD LDL LDCU".split())
# a wrtdb-carrying global load overwriting an xu source is not S4-flagged, except where
# the source is held (src_hold)
OWSB_XU_ROOTS = frozenset("MUFU I2F F2I F2F".split())
# owsb WAR relaxation (v2 readb pass), exempt like the verifier's OWSB_GMEM_W
OWSB_SAFE = frozenset({"DMMA", "LDC"}) | OWSB_XU_ROOTS
# A same-pipe overwriter writes back after the earlier op completes, which follows its
# operand read.  The fp64 queue only (nvcc leaves DFMA-over-DFMA uncovered); the event
# stays alive for later cross-pipe overwriters.
WAR_SAMEPIPE_OK = frozenset(("fp64_wq",))


def cover_r_set(canon):
    out = COVER_R_OK
    if canon in FP64_RCOVER_ARCHES:
        out = out | frozenset(("fp64_rq",))
    if canon in XU_RCOVER_ARCHES:
        out = out | frozenset((_XU_RCOVER,))
    if canon in XU_RCOVER_BIT_ONLY:
        out = out | frozenset((_XU_RCOVER_BIT,))
    return out


def xu_rcover_reader(canon, text):
    ent = XU_RCOVER.get(canon)
    return ent is not None and (ent[0] is None or opcode_tok(text) in ent[0])


def xu_rcover_coverer(canon, text):
    ent = XU_RCOVER.get(canon)
    return ent is not None and (ent[1] is None or opcode_tok(text) in ent[1])


def xu_war_result_rows(arch, texts, cq):
    """The stall walks' WAR result-queue cover tokens, scoped by XU_RCOVER: ``(cwr,
    cwo)``, row i's token as a reader and whether it may act as the coverer."""
    canon = ARCH_ALIAS.get(arch, arch)
    cwr, cwo = [], []
    for t, q in zip(texts, cq):
        if q is None or not (q == "XU" or q.startswith(_STRICT_XU_PREFIX)):
            cwr.append(q)
            cwo.append(True)
            continue
        narrow = q == "XU"
        cwr.append(q if narrow and xu_rcover_reader(canon, t) else None)
        cwo.append(narrow and xu_rcover_coverer(canon, t))
    return cwr, cwo


# S5 buffer-lifetime readb roots (and SYNCS.EXCH): barriers.py's token set but the roots
# NVIDIA ships readb-less in whole families
S5_ROOTS = frozenset(
    "UTMALDG UTMASTG UTMACCTL UTMACMDFLUSH UTMAREDG UBLKCP UBLKRED STAS "
    "UTCHMMA UTCQMMA UTCOMMA UTCIMMA UTCBAR UTCCP".split())
# S5 buffer-lifetime readb tokens (includes generator-only UGETNEXTWORKID/UBLKPF/UBLKL2CCTL).
# UBLKRED/UBLKPF read URs late and take no wrtdb; UGETNEXTWORKID and UBLKPF
# readbs are optional for NVIDIA, safe here.
TOKEN_R = S5_ROOTS | frozenset({"UGETNEXTWORKID", "UBLKPF", "UBLKL2CCTL"})


def reads_late(root, text):
    """S5: does this row read its sources late, so that only a read barrier guards them (a row of
    S5_ROOTS or a SYNCS.EXCH)? Without one (S5 missing-readb) no wait can cover the read, so no row
    may overwrite a source before the compiler's own next write of it."""
    return root in S5_ROOTS or (root in SYNCS_ROOTS and syncs_tok(text).startswith("SYNCS.EXCH"))

# in-order coverage families (scratch_bar_1/bar_scan.py, 136M instructions)
GRP = {
    'MUFU': 'xu', 'I2F': 'xu', 'F2I': 'xu', 'POPC': 'xu', 'FLO': 'xu',
    'BREV': 'xu', 'FRND': 'xu', 'F2F': 'xu',
    'DFMA': 'fp64', 'DADD': 'fp64', 'DMUL': 'fp64', 'DSETP': 'fp64',
    'DSET': 'fp64', 'DMNMX': 'fp64',
    'LDG': 'gmem', 'LD': 'gmem', 'ATOMG': 'gmem', 'ATOM': 'gmem',
    'ATOMCAS': 'gmem',
    'RED': 'gmem', 'REDG': 'gmem', 'LDGMC': 'gmem', 'CCTL': 'gmem',
    'LDS': 'smem', 'LDSM': 'smem', 'ATOMS': 'smem', 'SHFL': 'smem',
    'LDL': 'lmem', 'STL': 'lmem',
    'LDC': 'ldc', 'LDCU': 'ldcu', 'S2UR': 's2ur', 'S2R': 's2r',
    'STG': 'gst', 'ST': 'gst',
    'STS': 'sst', 'STSM': 'sst', 'STAS': 'sst', 'STTM': 'sttm',
    'LDGSTS': 'ldgsts', 'LDTM': 'ldtm',
    'DMMA': 'dmma', 'IMMA': 'imma', 'MOVM': 'movm',
    # sm_75 elides HMMA<-HMMA but allocates across IMMA.  I2FP / F2FP are fixed-latency
    # XU converts; the tag only names their queue.
    'HMMA': 'hmma', 'I2FP': 'xu', 'F2FP': 'xu',
    # here for grp_coverage_audit only: neither queue is an accepted cover
    'R2UR': 'r2ur',
    'HSET2': 'hfp16', 'HSETP2': 'hfp16', 'HFMA2': 'hfp16',
    'HMUL2': 'hfp16', 'HADD2': 'hfp16',
    'QSPC': 'qspc', 'FCHK': 'fchk', 'REDUX': 'redux', 'MATCH': 'match',
    'B2R': 'b2r', 'BMOV': 'bmov', 'FENCE': 'fence', 'MEMBAR': 'membar',
    'BAR': 'bar', 'LDGDEPBAR': 'ldgdepbar', 'USETMAXREG': 'usetmax',
    'SYNCS': 'syncs', 'USYNCS': 'syncs',
}
for _r in ('UTMALDG', 'UTMASTG', 'UTMACCTL', 'UTMACMDFLUSH', 'UTMAPF',
           'UTMAREDG', 'UBLKCP', 'UBLKPF', 'UBLKL2CCTL'):
    GRP[_r] = 'tma'
for _r in ('UTCHMMA', 'UTCQMMA', 'UTCOMMA', 'UTCIMMA', 'UTCBAR',
           'UTCATOMSWS', 'UTCCP', 'UGETNEXTWORKID'):
    GRP[_r] = 'utc'

# completion queues: a waited later W implies earlier same-queue writebacks
WQ = {'gst': 'gmemq', 'gmem': 'gmemq', 'sst': 'smemq', 'smem': 'smemq',
      'sttm': 'tmemq', 'ldtm': 'tmemq', 'lmem': 'lmemq',
      'dmma': 'tensorq', 'imma': 'tensorq', 'movm': 'tensorq'}
# collection queues: a waited later W or R implies earlier same-queue operand reads
RQ = {'gmem': 'mioq', 'gst': 'mioq', 'smem': 'mioq', 'sst': 'mioq',
      'lmem': 'mioq', 'ldgsts': 'mioq',
      'ldtm': 'tmemq', 'sttm': 'tmemq'}
# One MIO dispatch-order queue spans global / shared / store / local; TMEM separate.  The
# bulk L2 prefetch is no cover queue: nothing observable races it.
COVER_R_OK = frozenset(("mioq", "tmemq"))



FP64_RCOVER_ARCHES = ("sm_103a",)





XU_XG_READERS = frozenset((
    "F2F.BF16.F32", "F2I.TRUNC.NTZ", "I2F", "MUFU.EX2", "MUFU.RCP",
    "MUFU.SIN", "MUFU.TANH", "POPC"))
XU_XG_COVERERS = frozenset(("MUFU.EX2", "F2F.BF16.F32"))
XU_XG2_READERS = XU_XG_READERS | frozenset((
    "I2F.U16.RZ", "I2F.U16", "I2F.S16", "I2F.RP", "I2F.U32.RP"))
XU_XG2_COVERERS = XU_XG_COVERERS | frozenset((
    "MUFU.RCP", "POPC", "F2I.FTZ.U32.TRUNC.NTZ", "I2F.U32.RP"))

XU_XG3_READERS = XU_XG2_READERS | frozenset(("F2I.FTZ.TRUNC.NTZ", "F2I.FTZ.U32.TRUNC.NTZ"))
XU_XG3_COVERERS = XU_XG2_COVERERS | frozenset(("F2I.FTZ.TRUNC.NTZ", "F2I.TRUNC.NTZ"))
XU_RCOVER = {
    "sm_103a": (None, None),
    "sm_120a": (None, None),
    "sm_100a": (XU_XG3_READERS, XU_XG3_COVERERS),
    "sm_90a": (XU_XG_READERS, XU_XG_COVERERS),
}
XU_RCOVER_ARCHES = tuple(XU_RCOVER)
_XU_RCOVER = "xu_rq@w"     # cover_r_set token (not a queue name)
# These arches measured only a wait bit (or DEPBAR_LE_COVER's full DEPBAR.LE)
XU_RCOVER_BIT_ONLY = ("sm_120a", "sm_100a", "sm_90a")
_XU_RCOVER_BIT = "xu_rq@wbit"   # cover_r_set token (not a queue name)





class _AnyGroup(frozenset):
    """Every event group (``grp in ANY_GROUP`` is always true)."""

    def __contains__(self, g):
        return True


ANY_GROUP = _AnyGroup()
# S10 refuses every read under the floor after a DEPBAR.LE here, so a full drain
# covers wherever a wait bit does (tests/test_barrier_vocabulary.py DepbarLeCoverTest).
DEPBAR_LE_COVER = ("sm_120a",)


def guarded_cover_grps(canon):
    return ANY_GROUP


# B2's read-side exception: a predicated-off LDG keeps its place in the MIO queue, so its
# waited read barrier covers earlier narrow LDG.E reads (guardcover_sm_120a.json, d >= 2;
# Triton's masked loads).  A wait bit only.
GUARDED_RCOVER_FORMS = {"sm_120a": frozenset(("LDG.E",))}


def guarded_rcover_forms(canon):
    return GUARDED_RCOVER_FORMS.get(canon, frozenset())


# XU issue order: the XU accepts the orderer only after the reader collected, so later
# overwrites land after the read (sm_120a cells xc1-xc4: 0 wrong; the NOP control
# 1,000/1,000 wrong).  Strict mode only; the stall walks take the same table.
XU_ORDER_PAIRS = {"sm_120a": {   # orderer form -> the reader forms it orders
    "I2F.S16": frozenset(("MUFU.RCP", "I2F.S16", "I2F.S8")),
    "I2F.S8": frozenset(("I2F.S8", "I2F.S16")),
    "MUFU.TANH": frozenset(("MUFU.TANH",)),
}}


def xu_order_pairs(canon):
    return XU_ORDER_PAIRS.get(canon, {})


def xu_ordered_forms(text, pairs):
    rd = pairs.get(opcode_tok(text))
    if not rd or guard_never_runs(guard_of(text)):
        return frozenset()
    return rd


def _fp64_grp(canon, anywhere=False):
    """The fp64 D-ops' group: 'fp64' (an in-order cover) on FP64_INORDER_ARCHES, 'fp64x' on
    the fixed-latency family, where a later D-op's wait proves nothing, and 'fp64v'
    on any other arch, whose order nothing shows.  ``anywhere`` reads that last case as
    'fp64' (wait_keep's reading of ptxas's own counts, which relied on the order)."""
    if canon in FP64_FIXED_LAT_ARCHES:
        return "fp64x"
    return "fp64" if anywhere or canon in FP64_INORDER_ARCHES else "fp64v"


# a wide convert's own cover_pipe_of() token (same-variant elides 48/48)
_STRICT_XU_PREFIX = "XU64:"

# Strict mode splits the tensor queue: the pipeorder matrix refutes cross-root covers,
# so IMMA rides a per-root queue accepted only where same-root elides are measured;
# DMMA keeps 'tensorq'.  Broad mode follows NVIDIA's words.
_STRICT_TQ_SELF = "TQ:"     # accepted per-root tensor self-cover queue
_STRICT_TQ_NONE = "TQX:"    # refused per-root queue: no in-order cover
STRICT_TENSOR_SELF_ARCHES = {
    "IMMA": ("sm_75", "sm_103a"),
    "MOVM": None,           # None = every arch (self-cover only)
}


@functools.lru_cache(maxsize=None)
def _fixed_lat_roots(arch):
    """The arch's fixed-latency roots (S3).  One sharing an in-order queue's group writes
    through the ALU and can land first: never same-pipe for WAW."""
    return frozenset(arch_rule_sets(arch)[2])


UN_AGE = 600     # unsb tracking age cap, instructions (bar_scan value)


UNSB_CAP = 64
UNSB_OVERFLOW_ROOT = "<unsb-overflow>"
# The summary that folds a read with no measured read time (verify_barriers.held_reader):
# only its S4 record reads "held"; the plain one folds the rest.
UNSB_OVERFLOW_HELD_ROOT = "<unsb-overflow-held>"
UNSB_OVERFLOW_ROOTS = frozenset((UNSB_OVERFLOW_ROOT, UNSB_OVERFLOW_HELD_ROOT))


def _wq(grp):
    return WQ.get(grp, grp + "_wq")


def rq_of(grp):
    return RQ.get(grp, grp + "_rq")


_rq = rq_of


def guard_of(t):
    """@-guard token of one instruction ('' = unguarded), whitespace-tolerant."""
    t = t.lstrip()
    return t.split(None, 1)[0] if t.startswith("@") else ""


def rcls(x):
    if x.startswith("UR"):
        return "UR"
    if x.startswith("UP"):
        return "UP"
    if x.startswith("P"):
        return "P"
    if x.startswith("B"):
        return "B"
    return "R"


def opcode_tok(t):
    # an indented "  @P0 F2F ..." must not read as opcode "@P0"
    parts = t.split()
    if not parts:
        return ""
    return parts[1] if parts[0].startswith("@") and len(parts) > 1 else parts[0]


class Ev:
    """A linear-scan event.  cov / sibw / xcu: a later covering wait, the own sibling's
    wait, an unadmitted narrow-XU completion's wait (as the cfg walk's events, whose
    widening joins taint; a linear event never is)."""
    __slots__ = ("kind", "b", "pos", "cyc", "root", "grp", "regs", "sib",
                 "waited", "fu", "guard", "sync", "prw", "cov", "sibw", "xcu", "taint")

    def __init__(self, kind, b, pos, cyc, root, grp, regs, guard):
        self.kind, self.b, self.pos, self.cyc = kind, b, pos, cyc
        self.root, self.grp, self.regs, self.guard = root, grp, regs, guard
        self.sib = None
        # prw: dj_guard, the guard's predicate was rewritten
        self.waited = self.fu = self.sync = self.prw = self.cov = self.sibw = self.xcu = self.taint = False


def _strict_grps(texts, roots, arch=""):
    """Per-instruction event groups for strict mode.  The XU family rides the generator's
    width-aware cover token, so the verifier and the generator key on one
    classification; an unrecognised spelling fails closed to wide.  The tensor family
    splits per (root, arch).  Lazy import: sass_sched.barriers imports this module."""
    from sass_sched.barriers import xu_widths, cover_pipe_of
    canon = ARCH_ALIAS.get(arch, arch)
    grps = []
    for k, root in enumerate(roots):
        grp = GRP.get(root, root)
        if grp == "xu":
            tok = cover_pipe_of(root, texts[k])
            if tok is None:     # not generator-elidable; width decides
                dw, sw = xu_widths(root, sass_rw.parse_inst(texts[k])[3])
                tok = "XU" if not (dw or sw) else (
                    "%s%s:%d%d" % (_STRICT_XU_PREFIX, root, dw, sw))
            grp = "xu" if tok == "XU" else tok
        elif root in STRICT_TENSOR_SELF_ARCHES:
            ok = STRICT_TENSOR_SELF_ARCHES[root]
            grp = ((_STRICT_TQ_SELF if ok is None or canon in ok
                    else _STRICT_TQ_NONE) + root)
        grps.append(grp)
    return grps


def arch_rule_sets(arch):
    """The per-arch rule tables, shared with s3_census_audit: (canon, vl_w, s3_roots,
    s4_unsb, floors_na).  The tensor roots ride their measured S1 baselines; a barrier is
    demanded (vl_w) only on tiers whose demand noise measured zero.  floors_na: groups the
    --war-floors whitelist never exempts, since throttled-FP64 operand collection is
    queue-delayed (~70cy divergence)."""
    canon = ARCH_ALIAS.get(arch, arch)
    vl_w = VL_W_ROOTS
    s3_roots = S3_ROOTS
    if canon in DMMA_S1_ARCHES:
        vl_w = vl_w | {"DMMA"}
    if canon not in FP64_FIXED_LAT_ARCHES:
        # ptxas's rolling-SB idiom passes through the in-order fp64_wq cover
        vl_w = vl_w | FP64_INORDER_ROOTS
    if canon not in IMMA_S1_ARCHES:
        vl_w = vl_w - {"IMMA"}
    if canon in USYNCS_ARCHES or canon not in _FLEET_ARCHES:
        # an arch outside the fleet is never weaker than SYNCS
        vl_w = vl_w | {"USYNCS"}
    if canon in IMMA_FIXED_ARCHES:
        s3_roots = s3_roots | {"IMMA"}
    if canon not in HMMA_DEMAND_ARCHES:
        # the demand tier is narrower than the S1 list
        vl_w = vl_w - {"HMMA"}
    if canon in HMMA_S1_ARCHES:
        # hmma_wq: the measured same-root cover passes, HMMA<-IMMA does not
        s3_roots = s3_roots - {"HMMA"}
    if canon not in R2UR_S1_ARCHES:
        vl_w = vl_w - {"R2UR"}
    else:
        s3_roots = s3_roots - {"R2UR"}
    if canon not in HFP16_S1_ARCHES:
        vl_w = vl_w - {"HSET2"}
    else:
        s3_roots = s3_roots - HFP16_S1_ROOTS
    s4_unsb = S4_UNSB_ROOTS | (S4_TENSOR_ROOTS
                               if canon in DMMA_SB_ARCHES
                               else S4_TENSOR_ROOTS - {"DMMA"})
    if canon not in IMMA_SB_ARCHES:

        s4_unsb = s4_unsb - {"IMMA"}
    if fp64_war_arch(canon):
        s4_unsb |= S4_FP64_ROOTS
    floors_na = (frozenset(("fp64", "fp64v")) if fp64_war_arch(canon)
                 else frozenset())
    return canon, vl_w, s3_roots, s4_unsb, floors_na
