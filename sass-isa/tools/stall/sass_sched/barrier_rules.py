"""Scoreboard-barrier allocation rules, per-arch gates and generator knobs.

Spec rules S1-S9 (the verifier side is ``verify_barriers.py``): S1 always-wrtdb
results, S2 dest-less ops, S3 fixed latency, S4 WAR readb, S5 buffer-lifetime
tokens, S6 FENCE/LDGDEPBAR completion tokens, S7 set->wait >= 2 (sub-2 sites go
to ``diags`` for the caller's stall pad), S8 a word's wait precedes its own
sets, S9 one wait retires every merged setter. Arch-gated members move in
lockstep with the verifier's IMMA_SB_ARCHES, IMMA_FIXED_ARCHES, FP64_WAR_ARCHES.
"""

from __future__ import annotations

import collections
import dataclasses
import os
import re

import sass_rw
# Two of these keep the note they had here on main:
# TOKEN_WAITERS: completion-token consumers wait FENCE/LDGDEPBAR (law M); the verifier's set
# F64_CONVERT_WAR: fp64-pipe converts hold sources like a D-op on throttled fp64 (the verifier's set)
from barrier_rules import (  # noqa: F401
    ALWAYS_W, ARCH_W, ATOMICS, F64_CONVERT_WAR, FP64_ARCH_W, MODAL, MODS_NEEDED,
    OWSB_GMEM_W, OWSB_SAFE, STORE_R, TOKEN_R, TOKEN_WAITERS, VAR_W, WAR_R)
from rsi_core.sass_text import depbar_drains, depbar_form
# The verifier's gates and laws are read through _vb at each call, never bound here at
# import: a write to verify_barriers (module_parts forwards it to the verifier's parts
# only) must reach the generator too.
import verify_barriers as _vb
from .words import pack_rows


NOBAR = 7
INF = 1 << 60
# the pseudo-register every EXIT touches in the CFG site walk
_EXIT_SITE = "<EXIT>"


def _token_at_bar(root, mods):
    """A completion token the next BAR must also wait: the SYNCS init token and
    FENCE.VIEW.ASYNC.S (law N: NVIDIA's first .S waiter is the BAR in 300/365)."""
    return root in _vb.SYNCS_ROOTS or (root == "FENCE" and bool(mods)
                               and mods[-1] == "S")


def token_site_skip(root, mods, tok_text, texts, roots):
    """For the completion token row (``root``, ``mods``, ``tok_text``) sets: a function
    of a candidate row p that is True when p is no consumer, or None when every
    TOKEN_WAITERS row is one.  An mbarrier token's consumers are the ops that name an
    mbarrier and the BAR (``syncs_init_token_waiter``; S6 checks only the BAR); a
    .S fence's are S6's own, FENCE_S_WAITERS and the BAR."""
    if root in _vb.SYNCS_ROOTS:
        return lambda p: not _vb.syncs_init_token_waiter(tok_text, roots[p], texts[p])
    if root == "FENCE" and _token_at_bar(root, mods):
        return lambda p: roots[p] != "BAR" and roots[p] not in _vb.FENCE_S_WAITERS
    return None


def group_wait_mask(text):
    """The indices the DEPBAR row ``text`` drains outright through its operand, as a mask
    (bit n is SBn), the way the verifier's ``_depbar`` retires them: a full
    ``DEPBAR.LE SBn, 0x0`` (a combined form's list drains nothing) or a bare
    ``DEPBAR {..}``.  0 for a counted ``.LE``, which may leave the newest groups pending,
    and for a guarded DEPBAR, which may not run.  An LDGDEPBAR token's consumer is the
    group wait that drains its index."""
    return sum(1 << b for b in depbar_drains(depbar_form(text)))


def token_index_mask(pin):
    """The indices a token row may take, as a mask: its pin (an index, or the tuple
    ``token_index_pin`` gives), else any."""
    xs = pin if isinstance(pin, tuple) else () if pin is None else (pin,)
    return sum(1 << x for x in set(xs) if 0 <= x <= 5) or 0x3F


# roots _policy handles by name; grp_coverage_audit counts them covered
POLICY_NAMED = frozenset({"LDC", "FENCE", "USETMAXREG", "BMOV",
                          "UTCATOMSWS", "SYNCS", "USYNCS", "MEMBAR",
                          "BAR"})
# GRP roots deliberately left without a barrier, with evidence; the audit fails
# on a root in neither the tables, POLICY_NAMED nor here
DOCUMENTED_EXEMPT = {
    "UTMAPF": "TMA prefetch: in no mineable pool, and no completion anyone waits on; "
              "add it to TOKEN_R on the first NVIDIA readb",
    # fixed latency wherever they exist as a distinct root (pipeorder shape-b baseline)
    "I2FP": "packed int->f32 convert, fixed latency from sm_89 (wrtdb 0 in every pool; "
            "plain I2F before); re-add on any NVIDIA I2FP with wrtdb != 7",
    "F2FP": "packed f32->f16 convert, fixed latency on every arch (wrtdb 0 in every "
            "pool; S3_ROOTS); re-add on any NVIDIA F2FP with wrtdb != 7",
}

# in-order cover queues: XU cross-root, the others same-root (cover_pipe_of splits XU by width)
COVER_PIPE = {"MUFU": "XU", "I2F": "XU", "F2I": "XU", "F2F": "XU",
              "FRND": "XU", "LDS": "LDS", "LDSM": "LDSM",
              "SHFL": "SHFL", "LDTM": "LDTM",
              # FP64 completes in order on FP64_INORDER_ARCHES only (cover_pipe_on);
              # DSET, DMNMX unmeasured
              "DADD": "FP64", "DMUL": "FP64", "DFMA": "FP64",
              "DSETP": "FP64",
              # sm_75 only; HMMA<-IMMA measures ALLOC, so its own queue
              "HMMA": "HMMA"}
# roots elided when covered: always safe; a habit knob (``()`` always allocates)
ELIDE_W = frozenset(COVER_PIPE)

# XU cover is width-gated: over 9,942 cubins a 64-bit-source XU op covers only
# itself (ORDEREDNESS_MAP.md 4b), and verify_barriers would accept the wrong
# cover, so no gate catches it. 64-bit destinations split too (over-allocation).
_FMT_INT = frozenset("S8 S16 S32 S64 U8 U16 U32 U64".split())
_FMT_FLT = frozenset("F16 F32 F64 BF16 TF32".split())
_FMT_WIDE = frozenset(("S64", "U64", "F64"))
# non-format modifiers, closed: an unknown spelling counts as wide on both sides
_XU_BENIGN_MODS = frozenset(
    "RN RZ RM RP FTZ SAT RELU NTZ TRUNC FLOOR CEIL ROUND PACK_AB "
    "RCP RSQ EX2 LG2 SIN COS TANH SQRT RCP64H RSQ64H XORSIGN ABS NEG "
    "H_AND BF16_V2 E4M3 E5M2 E2M1 E3M2 E2M3 UE8M0 UE4M3".split())


def xu_widths(root, mods):
    """(dest_is_64, source_is_64) for one XU op; each side is found by its own
    format alphabet, and anything unplaceable is wide on both."""
    unknown = [m for m in mods if m not in _FMT_INT and m not in _FMT_FLT
               and m not in _XU_BENIGN_MODS]
    if unknown:
        return True, True
    ints = [m for m in mods if m in _FMT_INT]
    flts = [m for m in mods if m in _FMT_FLT]
    if root in ("I2F", "I2FP"):  # int source, float dest
        return (bool(flts) and flts[0] in _FMT_WIDE,
                bool(ints) and ints[-1] in _FMT_WIDE)
    if root in ("F2I", "F2IP"):  # float source, int dest
        return (bool(ints) and ints[0] in _FMT_WIDE,
                bool(flts) and flts[-1] in _FMT_WIDE)
    if root == "F2F":  # both float: order decides
        if len(flts) >= 2:
            return flts[0] in _FMT_WIDE, flts[1] in _FMT_WIDE
        if flts:  # one token: side ambiguous
            w = flts[0] in _FMT_WIDE
            return w, w
        return False, False
    # FRND and other XU roots; MUFU.RCP64H has no 64-bit format token
    w = any(m in _FMT_WIDE for m in mods)
    return w, w


def cover_pipe_of(root, text):
    """In-order cover queue token, None when not coverable; wide XU variants get
    a per-(root, width) token, so they cover only themselves."""
    p = COVER_PIPE.get(root)
    if p != "XU":
        return p
    dw, sw = xu_widths(root, sass_rw.parse_inst(text)[3])
    if not (dw or sw):
        return "XU"
    return "XU64:%s:%d%d" % (root, dw, sw)


def cover_pipe_on(canon, root, text):
    """``cover_pipe_of`` on the canonical arch ``canon``: None for an fp64 D-op where the
    verifier's FP64_INORDER_ARCHES shows no in-order completion (sched-api-05)."""
    if root in _vb.FP64_INORDER_ROOTS and canon not in _vb.FP64_INORDER_ARCHES:
        return None
    return cover_pipe_of(root, text)


def cover_token(arch, root, text):
    """``cover_pipe_of`` as the stall walks see it on ``arch``: None for a
    fixed-latency root there or a pipe without in-order cover."""
    g = arch_gates(arch)
    if root not in COVER_PIPE or w_gated_out(root, text, g):
        return None
    return cover_pipe_on(g.canon, root, text)


def fp64_stall_only(arch, root):
    """A fixed-family fp64 D-op: its write barrier is a value no-op."""
    return root in FP64_ARCH_W and arch_gates(arch).fp64_fixed


def sb_value_noop(arch, root):
    """A write barrier on ``root`` is a value no-op on ``arch`` (fixed fp64
    D-ops, IMMA on IMMA_FIXED_ARCHES, HMMA on HMMA_NOOP_ARCHES): linear walks
    treat it as barrier-free for RAW and WAW; the exact WAW, WAR and
    loop-carried tiers read the word."""
    return fp64_stall_only(arch, root) or (
        root == "IMMA" and not arch_gates(arch).imma_w) or (
        root == "HMMA" and arch_gates(arch).canon in _vb.HMMA_NOOP_ARCHES)


def raw_law_producer(arch, root):
    """A RAW from ``root`` may carry a law its scoreboard does not cover;
    walks floor it with sb_raw_law."""
    return dsetp_value_noop(arch, root) or (
        root in _vb.DOP_RAW_PRODUCERS and _vb.dop_raw_law(arch) is not None) or (
        root in _vb.IMMA_RAW_PRODUCERS and _vb.imma_raw_law(arch) is not None)


def waw_law_producer(arch, root):
    """A WAW law the scoreboard does not cover (sm_100a IMMA's late D write)."""
    import silicon_rules
    return root in silicon_rules.waw_sb_law_roots(arch)


def dsetp_value_noop(arch, root):
    'dsetp value noop.'
    return root == "DSETP" and _vb.dsetp_pred_law(arch) is not None


def sb_noop_roots(arch):
    """Every root ``sb_value_noop`` holds for on ``arch``."""
    return frozenset(r for r in FP64_ARCH_W | {"IMMA", "HMMA"}
                     if sb_value_noop(arch, r))


def read_cover_token(root):
    """The verifier's in-order read-queue token (COVER_R_OK), None for a fixed-latency reader."""
    rq = _vb._rq(_vb.GRP.get(root, root))
    return rq if rq in _vb.COVER_R_OK else None


COVER_SCAN = 96  # miner window (inst)
ROTATE = True  # +1 index rotation inside producer trains (spec 2.2)
MERGE_FNF = True  # deadline-less readb trains share one index (S9)

# Opt-in merge optimizer (BARRIERS_OPT): 'merge' picks the pressure-merge victim
# whose deadline is closest at or after the joiner's first wait (a merge
# over-waits by min(set gap, deadline gap)); 'fnf' is diagnostic.
OPT_TOKENS = frozenset(("merge", "fnf"))
FNF_SPREAD_FREE = 3  # 'fnf' takes fresh indices while this many are free

# imitation merges (CFG engine): 'site' (mined 0.84-0.94), 'siteset' (default),
# 'head:N' / 'anyhead:N' (experimental), 'gap:G', 'off'
MERGE_DEFAULT = "siteset"










POLICY_TOKENS = frozenset(("stale", "rtrain", "mclass", "carry", "syncs",
                           "ltrain", "ltrain2"))
POLICY_RF = "stale,rtrain,mclass,carry,syncs,ltrain,ltrain2"
LTRAIN_MIN = 300
LTRAIN_GAP = 8  # rows: a prologue train of back-to-back LDGs
LTRAIN2_MIN = 40  # cycles: rejects an interleaved load/consume stream
# write roots 'mclass' / 'ltrain' treat as slow (~600 cycles)
_SLOW_W = frozenset("LDG LD LDL LDGSTS LDGMC ATOM ATOMG ATOMCAS RED "
                    "REDG TEX TLD TLD4 TMML TXD TXQ SYNCS USYNCS "
                    "LDGDEPBAR".split())


def default_policy(reference_free=None):
    """SASS_BARGEN_POLICY when set, else ``POLICY_RF`` under the reference-free
    switch and 'off' otherwise, so the default postures' words do not move."""
    env = (os.environ.get("SASS_BARGEN_POLICY") or "").strip()
    if env:
        return env
    if reference_free is None:
        reference_free = (os.environ.get("SASS_SCHED_REFERENCE_FREE")
                          or "").strip() == "1"
    return POLICY_RF if reference_free else "off"


def _parse_policy(s):
    """SASS_BARGEN_POLICY token string -> frozenset of policy tokens."""
    toks = frozenset(t for t in re.split(r"[,+\s]+", (s or "").strip())
                     if t)
    if toks == {"off"}:
        return frozenset()
    if toks - POLICY_TOKENS:
        raise ValueError("unknown barrier policy token(s): %s (known: %s, "
                         "or 'off')" % (",".join(sorted(toks - POLICY_TOKENS)),
                                        ",".join(sorted(POLICY_TOKENS))))
    if "ltrain2" in toks and "ltrain" not in toks:
        raise ValueError("barrier policy 'ltrain2' extends 'ltrain': "
                         "name both")
    return toks


def _parse_merge(s):
    """SASS_BARGEN_MERGE token string -> (site, head, gap, anyhead)."""
    site, head, gap, anyhead = 0, 0, 3, False
    for tok in re.split(r"[,+\s]+", s.strip()) if s and s.strip() else ():
        if tok == "site":
            site = 1
        elif tok == "siteset":
            site = 2  # full per-path site-set equality
        elif tok == "off":
            site, head, anyhead = 0, 0, False
        elif tok.startswith("head:"):
            head = int(tok[5:])
        elif tok.startswith("anyhead:"):
            head = int(tok[8:])
            anyhead = True  # without the root/block/gap/direction filters
        elif tok.startswith("gap:"):
            gap = int(tok[4:])
        else:
            raise ValueError("unknown merge token: %r (known: site, "
                             "siteset, head:N, anyhead:N, gap:N, off)"
                             % tok)
    return site, head, gap, anyhead

DIRECT_BR = {"BRA", "JMP"}


def _indirect_br(root):
    """Any BRX*/JMX* root (== cfg.indirect)."""
    return root.startswith(("BRX", "JMX"))


DRAIN = {"BSSY", "BSYNC", "CALL", "RET"}  # v1 boundary policy
DRAIN_V2 = {"CALL", "RET"}  # v2: S11 only

GMEM_W = OWSB_GMEM_W  # global-class (slow writeback)

_TGT_RE = re.compile(r"\b0x([0-9a-f]+)\s*$", re.I)

# v2 engine bounds: exceeding one is a _Fallback, never a truncated analysis
SEARCH_BUDGET_PER_INST = 64  # site-search block scans per instruction
MAX_FIX_ROUNDS = 8  # conflict-scan / lint fixpoint rounds


class _Fallback(Exception):
    """v2 engine bailed out; the kernel falls back to the v1 plan."""


def _x3_text(texts, i):
    """Row ``i``'s instruction, short, for a fallback reason."""
    if not 0 <= i < len(texts):
        return "?"
    t = texts[i].split(";", 1)[0].strip()
    return t if len(t) <= 40 else t[:37] + "..."


class _StaleGaveUp(Exception):
    """The strict lint gave up on a 'stale'-pruned plan; regenerate without it."""


def _is_r(reg):
    return reg[0] == "R" and reg != "RZ"


def is_dest(reg):
    return reg not in ("RZ", "URZ", "PT", "UPT")


@dataclasses.dataclass
class BarrierPlan:
    """Generated barrier fields for one kernel (parallel to texts)."""
    wrtdb: list  # 0-5 or 7 (none)
    readb: list
    watdb: list  # 6-bit wait mask
    # [(kind, row, barrier, detail)]: setwait_lt2 (S7 pad sites), merge_*,
    # reset_wait / lint_wait, lint_no_elide / lint_no_rtrain, cfg_fallback
    diags: list
    cflow: str = "cfg"  # 'cfg' | 'v1' | 'v1-fallback'
    # (pos, index, planned wait sites) per event, CFG engine only
    events: list = dataclasses.field(default_factory=list)
    # (row, index) wait bits the 'stale' prune dropped
    stale_pruned: list = dataclasses.field(default_factory=list)
    edit_refusal: object = None  # suspended arch
    # (row, kind) -> its dependency sites, for each event foreign_wait names (additive plans only)
    foreign_sites: dict = dataclasses.field(default_factory=dict)

    def packed_his(self, his):
        """New high words with bits 46-57 replaced."""
        from .suspended import refuse_if_changed
        his = list(his)
        out = pack_rows(his, barriers=(self.wrtdb, self.readb, self.watdb))
        refuse_if_changed(self.edit_refusal, his, out, "barrier packed_his")
        return out


# The per-arch write-barrier gates, from one canonical arch label.
_ArchGates = collections.namedtuple(
    "_ArchGates", "canon fp64_fixed war_mech imma_war imma_w hmma_w r2ur_w hfp16_w")


def arch_gates(arch):
    # one canonical arch: a raw 'sm_120' once slipped past an sm_120a rule
    canon = _vb.ARCH_ALIAS.get(arch, arch)
    return _ArchGates(canon=canon,
                      fp64_fixed=canon in _vb.FP64_FIXED_LAT_ARCHES,
                      war_mech=_vb.fp64_war_arch(canon),
                      imma_war=canon in _vb.IMMA_SB_ARCHES,
                      imma_w=canon not in _vb.IMMA_FIXED_ARCHES,
                      hmma_w=canon in _vb.HMMA_S1_ARCHES,
                      r2ur_w=canon in _vb.R2UR_S1_ARCHES,
                      hfp16_w=canon in _vb.HFP16_S1_ARCHES)


def w_gated_out(root, text, g):
    """The arch runs ``root`` fixed-latency, so it takes no write barrier (both
    generators and sets_write_barrier, in lockstep with the verifier)."""
    if root in FP64_ARCH_W and g.fp64_fixed:
        return True
    if root == "HMMA" and not g.hmma_w:
        return True  # sm_75 only
    if root == "IMMA" and not g.imma_w:
        return True  # IMMA_FIXED_ARCHES
    if root == "R2UR" and not g.r2ur_w:
        return True  # sm_75/sm_89 only
    if root in _vb.HFP16_S1_ROOTS and (
            not g.hfp16_w or "F32" in sass_rw.parse_inst(text)[3]):
        return True  # sm_75 packed-dest fp16 only
    if root == "LDS" and _NEVER_LDS_RZ_RE.match(text or ""):
        # the never-run LDGSTS filler: ptxas gives it no scoreboard (7/7)
        return True
    return False


# a guard-false LDS whose destination is RZ (the LDGSTS filler)
_NEVER_LDS_RZ_RE = re.compile(r"^\s*@!PT\s+LDS(?:\.\S+)?\s+RZ\s*,")


def cover_rule_inputs():
    """Immutable format and filler rules used by prepared cover metadata."""
    return (_FMT_INT, _FMT_FLT, _FMT_WIDE,
            (_NEVER_LDS_RZ_RE.pattern, _NEVER_LDS_RZ_RE.flags))


def sets_write_barrier(i, text, meta, arch, first_use=None):
    """Whether this generator puts a wrtdb on row ``i``; ``first_use`` matters
    only for LDC. predict_stall floors such a producer read by the next row
    (``CONS_SETWAIT``)."""
    root = meta[3]
    g = arch_gates(arch)
    if w_gated_out(root, text, g):
        return False
    mods = sass_rw.parse_inst(text)[3] if root in MODS_NEEDED else ()
    w, _tok, _ex, _r = barrier_policy(i, root, meta, mods, first_use,
                               war_mech=g.war_mech, imma_war=g.imma_war)
    return bool(w)


def raw_regs(meta):
    """The registers a row's write barrier guards in generate_barriers: its destinations, whose
    every later toucher (reader or writer) is a site of the write event."""
    return [d for d in meta[1] if is_dest(d)]


def war_regs(root, text, meta):
    """The registers a row's read barrier guards in generate_barriers: the R sources it does not
    also write, and the UR sources a TOKEN_R root or an mbarrier init reads late
    (``ur_war_sources``). Their writers are the sites of the read event; nothing else is (a
    guard predicate's read is not)."""
    regs = [s for s in meta[0] if _is_r(s) and s not in meta[1]]
    regs += [s for s in _vb.ur_war_sources(root, text, meta[0]) if s not in meta[1]]
    return regs


def dependency_regs(texts, metas, arch):
    """Per row ``(w_regs, r_regs)``: the registers generate_barriers' own model covers for that
    row's write or read barrier kind, or None where it covers no register dependency of that
    kind (a completion token, USETMAXREG's next-row wait, a row it gives no read barrier whose
    source reads it does not model). A row the generator plans a barrier for is covered by that
    barrier's waits. A row whose result it runs at fixed latency (no write barrier, or gated out
    on this arch) has that result covered by the stall floors. Its sources are covered only for a
    plain fixed-latency row, one with a register result and neither barrier, which reads them at
    issue: a row with no result (WARPSYNC R4, NANOSLEEP R4) or one gated out on this arch (an
    HMMA's operands on sm_100a) may read late, and the generator models no such read. ``metas``
    are refined (refine_metas), as the generator reads them. A consumer that touches (write) or
    writes (read) one of these registers is a site the generator plans and the verifiers check
    (sass_sched.wait_keep's "explained"); a guard predicate is in neither set, because no barrier
    or floor of the generator's covers an overwrite of it."""
    g = arch_gates(arch)
    out = []
    for i, (text, meta) in enumerate(zip(texts, metas)):
        root = meta[3]
        if w_gated_out(root, text, g):
            # fixed-latency result on this arch: the floors own it, and no source read is modelled
            out.append((frozenset(raw_regs(meta)), None))
            continue
        mods = sass_rw.parse_inst(text)[3] if root in MODS_NEEDED else ()
        # an LDC is planned only when something uses its result; any explained consumer does
        w, wtok, ex, r = barrier_policy(i, root, meta, mods, 0 if root == "LDC" else None,
                                 war_mech=g.war_mech, imma_war=g.imma_war)
        wr = None if wtok or ex else frozenset(raw_regs(meta))
        plain = not w and r is None and bool(raw_regs(meta))
        rr = frozenset(war_regs(root, text, meta)) if r or plain else None
        out.append((wr, rr))
    return out


def barrier_policy(i, root, meta, mods, w_first_use, war_mech=False,
            imma_war=True):
    """-> (want_w, w_token, exempt, want_r), want_r 'always', 'war' (only when
    a reachable overwrite is not sibling-covered) or None. ``war_mech`` adds
    the throttled-fp64 D-ops to WAR_R; ``imma_war`` False drops IMMA where it
    runs fixed-latency (True is safe when the arch is unknown).
    """
    _reads, writes, _sig, _root, _bar = meta
    regdest = any(_is_r(x) or x.startswith("UR") for x in writes)
    want_w = w_token = exempt = False
    want_r = None

    if root in ALWAYS_W:
        want_w = True
        if root == "LDGDEPBAR":
            w_token = True  # S6 completion token
    elif root in VAR_W or root in ARCH_W:
        want_w = True  # ARCH_W pre-filtered by caller
    elif root == "LDC":
        # never pipe-covered; NVIDIA elides only unconsumed results (3.1%)
        want_w = w_first_use is not None
    elif root == "FENCE":
        want_w = w_token = True  # S6
    elif root == "USETMAXREG":
        want_w = exempt = True  # next-inst wait, S7-exempt
    elif root == "BMOV":
        want_w = regdest  # R dest -> wrtdb, B dest -> readb

        if not regdest and any(_is_r(x) for x in _reads):
            want_r = "always"
    elif root == "UTCATOMSWS":
        if "FIND_AND_SET" in mods:  # UP/UR dest form
            want_w = True
        else:
            want_r = "always"  # .AND URZ release form
    elif root in _vb.SYNCS_ROOTS:  # USYNCS too
        m0 = mods[0] if mods else ""
        pdest = any(x[0] == "P" or x.startswith("UP") for x in writes)
        if pdest or regdest or m0 in ("EXCH", "CCTL"):

            want_w = True
            w_token = not (pdest or regdest)
        if m0 in ("EXCH", "ARRIVE"):
            want_r = "always"  # S5 buffer-lifetime token
        else:
            want_r = "war"  # PHASECHK/PHASEBIT operand hold
    elif root == "MEMBAR":
        # scope-split readb: .CTA 0.94-1.00, .GPU/.SYS 0
        if "CTA" in mods:
            want_r = "always"
    elif root in ATOMICS:



        want_w = regdest or "CAST" in mods or "CAS" in mods
        want_r = "always"  # store side (fail-closed)
    if want_r is None:
        # a BAR takes a readb iff it has the register-operand form (BAR.SYNC R4)
        if root in STORE_R or root in TOKEN_R \
                or (root == "BAR" and any(_is_r(x) for x in meta[0])):
            want_r = "always"
        elif (root in WAR_R and (imma_war or root != "IMMA")) \
                or (war_mech and (root in ARCH_W or (
                    root in F64_CONVERT_WAR
                    and _vb.convert_holds_source(mods)))):
            # any uncovered in-flight-source overwrite allocates (sites at 17-148
            # cycles); throttled fp64 holds D-op sources 64+ cycles (a DFMA WAR
            # diverged on sm_120a), while full-rate fp64 refutes it (83k+ WARs)
            want_r = "war"
    return want_w, w_token, exempt, want_r
