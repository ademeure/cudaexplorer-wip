"""The pair floors the walks read, and the earlier-reader WAR caps."""

import re

from analyze_deps import BANK_MOVE_ROOTS
from query_reads import tracked
from stall_laws import (
    bank_read_raise, dmma_dop_floor, dop_raw_floor, dsetp_pred_floor, imma_raw_floor,
    mma_acc_contract, PAIR_CLASS_CAPS, raise_to)

#: pipes that read their operands at dispatch: an earlier reader in one of them binds an
#: overwrite only through a measured war_floors row
EARLY_FIXED_PIPES = frozenset(("pipe_alu", "pipe_fma", "pipe_fmaheavy",
                               "pipe_uniform", "pipe_cbu"))















EARLY_BY_SEQUENCING_PIN = {
    "sm_100a": frozenset(("VIADD",)),
    "sm_90a": frozenset(("VIADD",)),
}


def _opcode(text):
    """A row's opcode with its modifiers, behind its guard predicate if it has one."""
    parts = (text or "").split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0] if parts else ""


_HELD = {}


def _rule_sets(canon):
    """(vl_w, s4) of barrier_rules.arch_rule_sets: the roots whose write barrier the barrier
    check demands, and the roots whose R sources its S4 rule holds until a wait."""
    got = _HELD.get(canon)
    if got is None:
        import barrier_rules
        s = barrier_rules.arch_rule_sets(canon)
        got = _HELD[canon] = (s[1], s[3])
    return got


def _scoreboarded_writer(canon, fs):
    """True when the generator gives the row spelled ``fs`` a write barrier on ``canon``: its
    result lands at a time no stall can count on (sass_sched.barrier_rules ALWAYS_W, VAR_W and
    the fp64 roots, less the arch gates of w_gated_out)."""
    from sass_sched import barrier_rules as gen
    parts = fs.split(".")
    root = parts[0]
    if root not in gen.ALWAYS_W and root not in gen.VAR_W and root not in gen.ARCH_W:
        return False
    g = gen.arch_gates(canon)
    if root in gen.FP64_ARCH_W and g.fp64_fixed:
        return False
    if ((root == "HMMA" and not g.hmma_w) or (root == "IMMA" and not g.imma_w)
            or (root == "R2UR" and not g.r2ur_w)):
        return False
    if root in _hfp16_roots() and (not g.hfp16_w or "F32" in parts[1:]):
        return False
    return True


def _hfp16_roots():
    import barrier_rules
    return barrier_rules.HFP16_S1_ROOTS


def _hfp16_late(canon, fs):
    """sm_75's packed-destination fp16 ops (HFP16_S1_ROOTS but the .F32 forms) complete in order
    behind HMMA there, NVIDIA's elided-chain signature (BARRIER_UNDERSYNC_AUDIT.md), so they
    neither read at dispatch nor write at a known time, and the barrier check demands no wait
    on them."""
    import barrier_rules
    parts = fs.split(".")
    return (canon in barrier_rules.HFP16_S1_ARCHES and parts[0] in barrier_rules.HFP16_S1_ROOTS
            and "F32" not in parts[1:])


def write_held(arch, writer, barrier=True):
    """True when the write of the row spelled ``writer`` is ordered against a later read or
    write without a stall floor's help, so a floor of that writer may fall to NVIDIA's class
    minimum: it is fixed latency in an EARLY_FIXED_PIPES pipe, so it lands at a known time, or
    (``barrier``) the barrier check demands a wait on its write barrier before the later access
    (barrier_rules.arch_rule_sets' vl_w). A RAW asks without ``barrier``: a scoreboarded
    producer's read is ordered by its wait, so its stall floor says nothing and never falls."""
    from silicon_rules import canonical_arch, pipe_of
    canon = canonical_arch(arch)
    if barrier and writer.split(".", 1)[0] in _rule_sets(canon)[0]:
        return True
    return (pipe_of(arch, writer) in EARLY_FIXED_PIPES and not _hfp16_late(canon, writer)
            and not _scoreboarded_writer(canon, writer))


def war_read_held(arch, reader, kinds):
    """True when an overwrite of a register of every kind in ``kinds`` that the row spelled
    ``reader`` reads is ordered without a stall floor's help, so a WAR floor of that reader may
    fall to NVIDIA's class minimum: the reader reads its operands at dispatch (its pipe is in
    EARLY_FIXED_PIPES), or the barrier check holds that kind of its sources until a wait
    (verify_barriers S4: the R sources of barrier_rules.arch_rule_sets' S4 roots, the UR sources
    of barrier_flow.ur_war_sources' roots). A guard predicate is read at issue. sm_75's packed
    fp16 ops read late (_hfp16_late). A load's UR address is not held: whether an LSU op reads
    it at dispatch is unmeasured, so only the stall orders its overwrite."""
    import barrier_flow
    from silicon_rules import canonical_arch, pipe_of
    canon = canonical_arch(arch)
    root = reader.split(".", 1)[0]
    if pipe_of(arch, reader) in EARLY_FIXED_PIPES and not _hfp16_late(canon, reader):
        return True
    s4 = _rule_sets(canon)[1]
    for k in kinds:
        if k in ("P", "UP"):
            continue
        if k == "R" and root in s4:
            continue
        if k == "UR" and root in barrier_flow._ur_war_roots():
            continue
        return False
    return True


def earlier_reader_rows(arch, metas, texts):
    """What each row's reads can bind as an earlier reader: ``(late, bind, grd)``.
    A row reads late on any pipe outside EARLY_FIXED_PIPES; a row with no pipe reads late
    unless EARLY_BY_SEQUENCING_PIN lists its bare opcode on the arch and the row has no
    bracketed operand.  Its own guard predicate is read at issue, so never an earlier
    reader's WAR source."""
    from silicon_rules import canonical_arch, pipe_of, war_evidence_names
    from mine_floors_strict import guard_reg_of
    named = war_evidence_names(arch)
    pinned = EARLY_BY_SEQUENCING_PIN.get(canonical_arch(arch), ())
    late, bind, grd = [], [], []
    for m, t in zip(metas, texts):
        sk = m[2] or ""
        pipe = pipe_of(arch, sk)
        lt = pipe not in EARLY_FIXED_PIPES and not (
            pipe is None and "[" not in (t or "") and _opcode(t) in pinned)
        late.append(lt)
        bind.append(lt or sk in named or sk.split(".", 1)[0] + ".*" in named)
        grd.append(guard_reg_of(t or ""))
    return late, bind, grd


def earlier_war_cap():
    """The cap a late-reading earlier reader takes where no law measures its pair: the
    structural WAR cap, not the mined classcap, which latest-reader windows set."""
    return PAIR_CLASS_CAPS["war"]


def earlier_war_floor(arch, psk, csk, kind, clean, late, cap):
    """The WAR floor an earlier reader is charged at an overwrite: a physical floor
    only, the measured law, else the class cap on a clean window of a late reader.  The
    mined tiers say nothing here: the miner records WAR against the latest reader only."""
    from silicon_rules import dep_law
    law = dep_law("war", arch, psk, csk, kind, covered=not clean)
    if law is not None:
        return law
    return cap if (clean and late) else None


def earlier_horizon(arch, cap):
    """The walks' earlier-reader horizon: the largest floor earlier_war_floor
    can charge on ``arch``.  An earlier reader past it binds nothing; the latest reader
    is never dropped."""
    from silicon_rules import dep_law_max
    law = dep_law_max("war", arch)
    return cap if law is None or law < cap else law


#: the operand that marks a warpgroup MMA: its warpgroup matrix descriptor (the schema's
#: ``gdesc[UR]`` operand kind)
_GDESC = "gdesc["
_NO_ASYNC = frozenset()
_ROLE_RE = re.compile(r"([A-Z?])(-?\d+)h(\d+)$")
_R_TOKEN = re.compile(r"\bR\d+\b")


def async_read_rows(texts, roles=None):
    """Per row, the registers it reads asynchronously (an empty frozenset for most rows).

    A warpgroup MMA, a row with a warpgroup matrix descriptor operand, reads a register A
    after issue, at some time before its own result write.  A is each register operand
    between the destination and the descriptor, with every unit the row reads at that
    operand's position (``roles[i]``, the row's roles_cached).  On every arch's schema only
    sm_90a's warpgroup MMAs carry a register there (tests/test_async_read_war.py).

    The walks order an overwriter of such a register after the reader's own write: its
    WAR floor takes at least the WAW floor the chain gives the same pair (no WAW law,
    which only lowers), because the read lands before that write.  That is the level main
    reached through a phantom write of A, and it holds until A's read time is measured."""
    out = []
    for i, t in enumerate(texts):
        out.append(_NO_ASYNC if not t or _GDESC not in t else _async_units(
            t, None if roles is None else roles[i]))
    return out


def _role_slots(v):
    """{(ctx, slot)} of one read role ("D0h1"); a Units role names every position."""
    us = getattr(v, "units", None) or (() if v is None else (str(v),))
    out = set()
    for u in us:
        m = _ROLE_RE.match(u)
        if m:
            out.add((m.group(1), int(m.group(2))))
    return out


def _async_units(text, roles):
    from sass_rw import parse_inst
    ops = parse_inst(text)[4]
    g = next((k for k, op in enumerate(ops) if op.startswith(_GDESC)), None)
    if g is None or g < 2:
        return _NO_ASYNC
    if roles is None:
        from analyze_deps import roles_cached
        roles = roles_cached(text)
    srcs = roles[1]
    # A's own slot is its named register's first role (a Units role also names the
    # positions of other operands whose units reach it)
    slots = set()
    for op in ops[1:g]:
        for m in _R_TOKEN.finditer(op):
            v = srcs.get(m.group(0))
            slots |= {s for s in _role_slots(None if v is None else str(v)) if s[0] == "D"}
    if not slots:
        return _NO_ASYNC
    return frozenset(r for r, v in srcs.items()
                     if r[:1] == "R" and r[1:].isdigit() and slots & _role_slots(v))

@tracked
def _raw_floor(floors, a, psig, kind, csig, pos=None, pfs=None, cfs=None,
               strict=None):
    """The pooled RAW floor of the no-chain walks and the loop edges: the mined
    pair floor raised by the silicon floor at ``pos``, the producer's full-sig floor
    and the MMA D -> C contract.  ``strict`` (repair only) raises it by the
    full-sig mined floor, so repair stays at or above verify."""
    from silicon_rules import raw_law
    v = floors["raw"].get((a, psig, kind, csig))
    if isinstance(v, tuple):
        v = v[0]
    v = raise_to(raise_to(v, strict), raw_law(a, psig, csig, kind, pos, pfs))
    if kind in ("P", "UP") and csig.split(".", 1)[0] in BANK_MOVE_ROOTS:
        # a bank move reads its whole predicate bank; a "G..." role is its guard
        v = bank_read_raise(v, a, psig, kind, csig,
                            pos is not None and pos[1][:1] == "G")
    if cfs is not None and pfs is not None:
        v = raise_to(v, mma_acc_contract(a, pfs, cfs, kind, pos))
    pf, cf = pfs or psig, cfs or csig
    if kind == "P":
        # a guard role or an unknown position takes the guard value
        kr = "P.D" if pos is not None and pos[1][:1] != "G" else "P.G"
        dp = dsetp_pred_floor(a, pf, kr, cf)
        if dp is not None:
            v = dp
    if kind == "R":
        v = raise_to(v, dop_raw_floor(a, pf, cf, "R"))     # the D-op RAW law
        v = raise_to(v, imma_raw_floor(a, pf, cf, "R", pos[0] if pos else None))   # the IMMA RAW law
        v = raise_to(v, dmma_dop_floor(a, pf, cf, "R"))    # the DMMA D-op law (inferred)
    return v


@tracked
def _dep_floor(floors, cls, a, psig, csig, kind=None, covered=False):
    """Pooled WAW / WAR floor raised by the silicon law, so the law reaches the loop edges
    and the no-chain walk too.  ``covered``: only a bind_covered row binds."""
    from silicon_rules import dep_law
    v = floors[cls].get((a, psig, csig))
    if isinstance(v, tuple):
        v = v[0]
    return raise_to(v, dep_law(cls, a, psig, csig, kind, covered=covered))
