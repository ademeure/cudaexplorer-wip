"""Lookups of the floor tables (Tables, PairFloors, ExactFloors).  Construction
stays in predict_stall, whose source keys the scheduler's fast-load cache."""

import functools
import re
import analyze_deps
from floor_bounds import FloorTable
from query_reads import tracked

import floor_memo

import silicon_rules
import stall_knobs
from stall_floors import war_read_held, write_held
from stall_knobs import NO_PLUS1, V3LAWS
from stall_laws import (
    bank_read_floor, class_pacing, CTRLISH, dmma_dop_floor, dop_raw_floor, DOPS_C,
    dsetp_pred_floor, _fixed_fp64_law, GUARD_WAR_KINDS, guard_law_floor, guard_ruled_floor,
    guard_silicon_floor, is_guard_census_row,
    imma_raw_floor, MIO,
    mma_acc_contract, PAIR_CLASS_CAPS, raise_to, _ur_class_min, waw_law)


def prepare_fixed_raw(arch, position_rules, law, unsafe, *, with_position, repair=False):
    """Bind the fixed RAW question once per kernel. The caller supplies its live floor method
    (which may be the base chain) and the facts already interned by the two walks. Legacy
    verifier chains take no position. Repair passes it positionally, including to custom chains."""
    if repair and not with_position:
        raise ValueError("fixed repair RAW requires the operand position")

    def resolve(raw, pa, kind, ca, clean):
        if repair:   # repair's producer form carries its separate scoreboard question
            psk, _scoreboard, pfs, ppos, half, pdesc, _sb_dest, pun = pa
        else:
            psk, pfs, ppos, half, pdesc, pun = pa
        ck, kr, cfs, cpos, cdesc, cun = ca
        if kr is not None and kr.endswith(".GD"):
            # a predicate read as guard and operand: the guard read's query exactly as a
            # guard-only read asks it (the whole position), raised by the operand read's at
            # its own position (the callback reads only its arguments: test_stallwalk_native)
            base_kd = kr[:-3]
            dpos = position_rules.operand_position(cpos) if with_position else cpos
            checks = ((base_kd + ".G", cpos, False), (base_kd + ".D", dpos, True))
        else:
            checks = ((kr, cpos, False),)

        base_pos = None
        if with_position:
            base_pos = (position_rules.raw_pos(pun[0], cun[0], pun[2], pun[1], cun[1])
                        if unsafe is not None else (ppos, cpos))

        best = None
        for cur_kr, cur_cpos, is_ovr in checks:
            if not with_position:
                val = raw(arch, psk, kind, ck, pfs, cur_kr, cfs, clean, half)
            else:
                pos = (base_pos[0], cur_cpos) if (is_ovr and unsafe is None) else base_pos
                if is_ovr and unsafe is not None:
                    pos = position_rules.with_texts((pos[0], cur_cpos), pun[1], cun[1], pun[2])
                pos = position_rules.with_law(pos, law, pdesc, cdesc, kind)
                if repair:
                    val = raw(arch, psk, kind, ck, pfs, cur_kr, cfs, clean, half, pos)
                else:
                    val = raw(arch, psk, kind, ck, pfs, cur_kr, cfs, clean, half, pos=pos)
            if val is not None and (best is None or val > best):
                best = val
        return best

    return resolve


@functools.cache
def _predict_stall():
    """predict_stall, bound on first use: it imports this module, so importing it at the top
    is a cycle.  A lookup still reads its _call_state at entry, so a patch of it is seen."""
    import predict_stall
    return predict_stall


@functools.cache
def _hardware_timing():
    """hardware_timing, bound on first use (it reads the timing law, which most callers never
    load)."""
    import hardware_timing
    return hardware_timing


def prepare_fixed_write(arch, pooled, pooled_query, position_rules, waw_regs, scoreboard_waw, raise_to):
    """Bind the WAR and WAW floor queries for a single walk.

    An asynchronous reader can still consume an input until its own write completes.
    Its overwriter must meet both the WAR floor and that write's ordering floor.
    The latter uses the ordinary WAW table without a register count, position or
    half. A base-chain query omits the edit's position and diagnostic role. The
    producer's actual signed register role belongs to its form on either chain.
    """
    def order(dep, psk, pfs, kind, ck, cfs, clean):
        if dep is None:
            return pooled_query(pooled, "waw", arch, psk, ck, kind)
        return dep("waw", arch, psk, ck, pfs, cfs, clean, kind=kind)

    def write(dep, cls, pa, kind, ca, clean, *, use_position=False, role=None):
        psk, pfs, half, pwc, scoreboard, async_read, signed_role, producer = pa
        ck, cfs, cwc, consumer = ca
        if scoreboard:
            if cls != "waw" or async_read:
                raise ValueError("a write scoreboard producer must be WAW without an asynchronous read")
            return scoreboard_waw(arch, pfs, cfs, kind)
        # a predicate the reader reads as guard and operand (P.GD / UP.GD): the operand read's
        # WAR with the reader's whole role, so a fall signed for an exclusive operand role never
        # applies (40866fe5cc), raised by the guard read's WAR
        dual = cls == "war" and kind is not None and kind.endswith(".GD")
        if dual:
            kind = kind[:-3]
        if dep is None:
            value = pooled_query(pooled, cls, arch, psk, ck, kind)
        else:
            options = {"regs": (pwc, cwc)} if cls == "waw" and waw_regs else {}
            if use_position and position_rules is not None:
                options["pos"] = position_rules.dep_pos(
                    producer[0], consumer[0], producer[2], producer[1], consumer[1])
            if role:
                options.update(role)
            if cls == "war" and signed_role is not None:
                options["role"] = signed_role
            value = dep(cls, arch, psk, ck, pfs, cfs, clean, half, kind=kind, **options)
            if dual:
                guard = dict(options, role="G-1h0") if signed_role is not None else options
                value = raise_to(value, dep(cls, arch, psk, ck, pfs, cfs, clean, half,
                                            kind=kind + ".G", **guard))
        if async_read:
            value = raise_to(value, order(dep, psk, pfs, kind, ck, cfs, clean))
        return value

    return write, order


def _raise(m, src, v, tag):
    """A raise-only tier: ``(v, tag)`` when ``v`` binds above ``m``, else ``(m, src)``."""
    return (v, tag) if v is not None and (m is None or v > m) else (m, src)


def _lower(m, src, v, tag):
    """A lowering tier over a floor ``m``: ``(v, tag)`` when ``v`` is below it."""
    return (v, tag) if v is not None and v < m else (m, src)


def _toward(m, src, v, tag, cap):
    """A two-way tier over an estimate ``m``: down to ``v`` when below it, up to
    ``v`` when above it but never past ``cap`` (None: no raise)."""
    if v is None or v == m:
        return m, src
    if v < m:
        return v, tag
    return (min(v, cap), tag) if cap is not None and min(v, cap) > m else (m, src)


def base_answers():
    """True while a knob that changes the base chain's answer is away from its default: class
    equivalence off (SASS_SCHED_NO_CLASS_EQUIV=1) or a V3LAWS subset, the knobs the chain's own
    steps read (posture, ceiling, window and the overlays are the bound's own settings). The
    class-lowered tables were checked against the base tables at the defaults only, so then
    every lookup answers as the base tables do (PairFloors.base), asked without the ruled
    guard laws, so they are off there too, though pinned tables loaded alone (no base) still
    take it. It reads the very values the chain reads, so a patched knob is seen. The one place
    that decides it."""
    return not stall_knobs.CLASS_EQUIV or V3LAWS != stall_knobs.V3_ALL


def pooled_key(c, sk):
    """The pooled (full) key a strict key falls under: its full sigs' sig keys, as the miner
    keys them (analyze_deps.sig_key), and for RAW the register kind of its operand role."""
    def sig(fs):
        parts = fs.split(".")
        return analyze_deps.sig_key(None, parts[0], parts[1:])
    if c == "raw":
        a, pfs, kr, cfs = sk
        return (a, sig(pfs), kr.split(".", 1)[0], sig(cfs))
    a, pfs, cfs = sk
    return (a, sig(pfs), sig(cfs))


# Conservative minimum for the distributed scheduler.
_HELD_RAW = {pooled_key("raw", ("sm_80", "ULDC.64", "UR", "LDG.E.64")): 4}
FALL_TAG = "silicon:confirmed-fall"
HELD_TAG = "silicon:held-before-fall"


# Strict rows whose lower floor was measured only at some operand positions.
REFRESHED_READS = (("sm_120a", "MOV.64", "R", "STG.E.ENL2.256"),)


def refreshed_reads(floors_strict):
    """``{strict RAW key: (its earlier floor, the positions measured at the new one)}``. Exact mode
    keeps the earlier floor at every other position. The base tables hold the earlier floor."""
    base, figures = floors_strict.get("base"), floors_strict.get("figures")
    if base is None and figures is None:
        return {}
    now = floors_strict["floors"]["raw"]
    earlier = ((base or {}).get("strict") or {}).get("floors", {}).get("raw", {})
    missing = [key for key in REFRESHED_READS if (key in now) != (key in earlier)]
    if figures is None or missing:
        raise ValueError("floors_strict: a class-lowered table carries no base tables or read figures "
                         "for its refreshed reads %s, so exact mode could not keep their earlier floor"
                         % (missing or list(REFRESHED_READS)))
    figures = figures["raw_pos"]
    return {key: (earlier[key][0], frozenset(p for p, f in (figures.get(key) or {}).items()
                                             if f <= now[key][0]))
            for key in REFRESHED_READS if key in now}


def _held_floor(pooled, fall):
    """Return the conservative bound for this instruction pair."""
    return _HELD_RAW.get(pooled)


def _hold(m, src, pooled, fall):
    """``(m, src)``, a RAW lookup's answer, raised to _held_floor(pooled, fall): the listed read at
    a listed position to its confirmed value (FALL_TAG), and every other read under the entry's
    pooled key to the entry's ``before`` (HELD_TAG). The class-lowered chain takes it after the
    class bound, so it may end above the base answer."""
    return _raise(m, src, _held_floor(pooled, fall), HELD_TAG if fall is None else FALL_TAG)


def _at(pos, positions):
    """Is ``pos``, a RAW lookup's operand position (the producer's destination unit, the
    consumer's operand role, as unsafe_rows.raw_pos gives it), one of ``positions``? A read at
    several roles (analyze_deps.Units) must be at a listed one at each. No position (None), or one
    of another shape, is not."""
    if not isinstance(pos, tuple) or len(pos) != 2:
        return False
    units = getattr(pos[1], "units", None) or (pos[1],)
    return all((str(pos[0]), str(u)) in positions for u in units)


def _bound(m, src, bm, bsrc, fig, fall=None):
    """``(m, src)``, a class-lowered chain's answer, held to ``(bm, bsrc)``, the base tables'
    answer for the same lookup (PairFloors.base: the pinned tables floor_classes lowered, under
    the same code, knobs, window, posture, ceiling and overlays, bar the ruled guard laws,
    which the class-lowered chain takes against the read's own evidence): never above it, never
    below min(it, ``fig``), the read's own figure at this lookup (_figure), where it has one. So no
    lookup ends below NVIDIA's own clean spacing for the read or the base answer, whichever is
    lower, and none rises over the base answer, whatever tier the answer came from and at
    whatever operand position. A read with no figure falls only by evidence that pools it with
    others (its class). Every read under a listed read's pooled key, whatever its figure and at
    every position, gets the base answer as its figure, but the listed read at a listed position
    (PairFloorLookups._fall_held). A read the base gives a floor keeps one. None, no floor, is the
    lowest answer, so a read the base gives none gets none. Under a knob that changes the base
    answer (base_answers) the base answer stands.

    ``fall``: the value an A100 confirmed for this exact read at this operand position, on tables
    whose provenance cites it (PairFloorLookups._fall), None for every other lookup. It takes the
    figure's place, so such a read ends at or above min(the base answer, the value): below
    min(the base answer, its figure) down to the value and no further, whatever its rows say. The
    bound never ends it above the base answer: where the base answer is below the value, the
    chain's answer stands down to the base answer, and where the base gives no floor none stands.

    The chain then raises every read under a listed read's pooled key to the floor the key had
    before the fall, and the listed read at a listed position to its value (_hold), which may end
    a lookup above the base answer."""
    if bm is None:
        return None, bsrc
    if base_answers() or (m is not None and m > bm):
        return bm, bsrc
    if fall is not None:
        lo = min(bm, fall)
        if m is None or m < lo:
            return (bm, bsrc) if lo == bm else (lo, FALL_TAG)
        return m, src
    if m is None:
        lo = bm if fig is None else min(bm, fig)
        return lo, (bsrc if lo == bm else src)
    if fig is not None and m < min(bm, fig):
        return min(bm, fig), src
    return m, src


def consumer_class(cfs):
    """A RAW consumer's class in prod_lat: MMA (the tensor pipe's late reads) or OTHER."""
    cr = cfs.split(".", 1)[0]
    return "MMA" if (cr.endswith("MMA") or cr in ("UTCCP", "UTCBAR")) else "OTHER"


def prod_latency(table, root_table, a, pfs, cc, kr):
    """A producer's result-ready latency for consumer class ``cc``: its own row, its "*"
    row, else its root's (``root_table``); None without evidence."""
    pl = table.get((a, pfs, cc, kr))
    if pl is None:
        pl = table.get((a, pfs, "*", kr))
    if pl is None and root_table is not None:
        proot = pfs.split(".", 1)[0]
        pl = root_table.get((a, proot, cc, kr))
        if pl is None:
            pl = root_table.get((a, proot, "*", kr))
    return pl


def root_minima(prod_lat):
    """prod_lat by producer root, the minimum over its variants, so an unseen variant keeps
    its class latency."""
    out = {}
    for (a, pfs, cc, kr), v in prod_lat.items():
        k = (a, pfs.split(".", 1)[0], cc, kr)
        if k not in out or v < out[k]:
            out[k] = v
    return out


class TableLookups:
    """Tables' lookups: base gaps, issue pacing and the RAW latency of a pair."""

    __slots__ = ()

    @property
    def _plus1(self):
        """Conservative mode's +1 over a mined latency (CONS_NO_PLUS1 drops it)."""
        return 1 if self.conservative and not NO_PLUS1 else 0

    def base_gap(self, sig, root):
        v = self.fixed_stall.get(root)  # structural conventions win
        if v is not None:
            return v
        v = self.min_after.get(sig)
        if v is not None:
            return v
        v = self.min_after_root.get(root)
        return 1 + self._plus1 if v is None else v

    # predicate consumers that read P in the datapath (4-6cy); every other consumer gates
    # at issue (13cy) when the pair is unmined
    P_FAST_CONS = {"SEL", "FSEL", "PLOP3", "UPLOP3", "P2R", "VOTE", "VOTEU",
                   "IMAD", "IADD3", "LEA", "UIMAD", "UIADD3", "ULEA", "VSEL"}

    # Uniform UR -> vector RAW is 6 (successor audit: ~190k no-wait chains, min exactly 6;
    # tables_v6's 4 was wait-crossing pollution).  UMOV producers are exempt (min 2); UR ->
    # R moves floor at 5, detected from the text since sig_key collapses IMAD.U32.
    _U2V_PRODUCERS = {"UIADD3", "ULEA", "ULOP3", "USHF", "USEL", "UISETP",
                      "UPRMT", "UIMAD"}

    def issue_pacing(self, root, nroot):
        "The dep-free issue floor between two adjacent roots, or None when unpaced:\n        predict_kernel's pacing law, for tools that pin their own rows (ktime)."
        if nroot in CTRLISH or root in MIO or root == "ENDCOLLECTIVE":
            return None
        return class_pacing(self.arch, root, nroot, self.issue_pair.get(f"{root}|{nroot}"))

    def raw_latency(self, pj, ck, kind="R", urmove=False, pfs=None,
                    pos=None):
        """``pfs``: the producer's full sig (legacy tier).  ``pos``: the read's
        operand position, which can only lower the silicon floor to a proven word."""
        if kind != "R":
            # mixed-kind cells are polluted by R-operand observations
            v = self.raw_pair.get(f"{pj}|{kind}|{ck}")
            if v is not None:
                return self._u2v(pj, ck, kind, v, urmove, pfs, pos)
            v = self.raw_prod.get(f"{pj}|{kind}")
            if v is not None:
                if kind in ("P", "UP") and \
                        ck.split(".", 1)[0] not in self.P_FAST_CONS:
                    v = max(v, 13)
                return self._u2v(pj, ck, kind, v + self._plus1, urmove, pfs, pos)
        for key in (f"{pj}|{ck}", f"{pj}|R|{ck}"):  # legacy mixed-kind tables
            v = self.raw_pair.get(key)
            if v is not None:
                return self._u2v(pj, ck, kind, v, urmove, pfs, pos)
        # pairs observed < 30 times keep their minimum observed distance
        sv = self.raw_sparse.get(f"{pj}|{kind}|{ck}")
        v = self.raw_prod.get(pj)
        if v is None:
            v = self.raw_prod.get(f"{pj}|R")
        v = (8 if self._plus1 else 4) if v is None else v + self._plus1
        return self._u2v(pj, ck, kind, raise_to(v, sv), urmove, pfs, pos)




    _UMIO_CONSUMERS = {"USTGR", "UREDGR"}

    _UMIO_ADDR_EXTRA = 4

    _UMIO_FEED = 8




    _VMIO_R_CONSUMERS = {"ATOM", "ATOMG", "RED", "REDG"}

    _VMIO_R_FEED = 5

    _VMIO_R_ARCHES = {"sm_100a"}

    def _u2v(self, pj, ck, kind, v, urmove=False, pfs=None, pos=None):
        """The uniform -> vector RAW minimum (audit V2), the uniform MIO address rule
        and the vector-atomic R feed.  A silicon-proven ``pos`` below the pair
        floor lowers the silicon part to its own word; without ``pos`` the
        position-blind MAX once put the slowest unit's word on a whole store-data
        staircase.  The legacy tier keeps that MAX, and the producer's full-sig floor
        raises it there, since no later pass charges it on that tier."""
        arch_ = getattr(self, 'arch', None)
        legacy = getattr(self, "pair_floors", None) is None and \
            getattr(self, "exact_floors", None) is None
        if legacy:
            measured = silicon_rules.raw_floor(arch_, pj, ck, kind)
        else:
            measured = silicon_rules.raw_pair_floor(arch_, pj, ck, kind)
            if pos is not None and measured is not None:
                lo = silicon_rules.raw_floor(arch_, pj, ck, kind, pos)
                if lo is not None and lo < measured:
                    measured = lo
        if measured is not None:
            v = max(v, measured)
        if kind == "UR" and ck.split(".", 1)[0] in self._UMIO_CONSUMERS \
                and pj.split(".", 1)[0] != "UMOV":
            v = max(v + self._UMIO_ADDR_EXTRA, self._UMIO_FEED)
        elif kind == "R" and ck.split(".", 1)[0] in self._VMIO_R_CONSUMERS \
                and arch_ in self._VMIO_R_ARCHES:
            v = max(v, self._VMIO_R_FEED)
        elif kind == "UR" and \
                pj.split(".", 1)[0] in self._U2V_PRODUCERS and \
                not ck.startswith("U") and not ck.startswith("R2UR"):
            v = max(v, 5 if urmove else 6)
        if pfs is not None and legacy:
            v = raise_to(v, silicon_rules.raw_prod_floor(arch_, pfs, kind, ck))
        return v

    def dep_offset(self, pair, prod, pj, ck, default):
        v = pair.get(f"{pj}|{ck}")
        if v is not None:
            return v
        v = prod.get(pj)
        return (default if v is None else v) + self._plus1


class PairFloorLookups:
    """PairFloors' lookups: raw() and dep() walk the tiers its class docstring lists."""

    __slots__ = ()

    def _eligible_war_fall(self, key, sm):
        rows = getattr(self, "war_role_falls", None)
        row = (rows.get(key) if hasattr(rows, "get")
               and getattr(self, "war_role_falls_def", None) == analyze_deps.ROLE_DEF else None)
        if (isinstance(row, tuple) and len(row) == 4 and all(type(v) is int for v in row)
                and sm is not None and sm[0] == row[0] and 0 < row[1] < row[0]
                and row[2] >= 30 and 3 <= row[3] <= row[2]
                and key[3] in ("R", "UR", "P", "UP")
                and type(key[2]) is str and re.fullmatch(r"[ADPX][0-9]+h[0-9]+", key[2])):
            return row[1]
        return None

    def _war_role_keys(self):
        """Index the sparse proofs by reader and exact bank-specific pair after a table write."""
        rows = self.war_role_falls
        revision = rows._version() if type(rows) is FloorTable else None
        cached = getattr(self, "_war_role_index", None)
        if revision is not None and cached is not None and cached[0] == revision:
            return cached[1:]
        readers, pairs = {}, {}
        if hasattr(rows, "get"):
            for key in rows:
                if (not isinstance(key, tuple) or len(key) != 5 or
                        not all(type(item) is str for item in key) or key[3] not in ("P", "UP", "R", "UR")):
                    continue
                arch, reader, _, bank, writer = key
                pairs.setdefault((arch, reader, bank, writer), []).append(key)
                readers.setdefault(arch, set()).add(reader)
        # A caller-supplied plain dictionary can change without a revision.
        if revision is not None:
            self._war_role_index = (revision, readers, pairs)
        return readers, pairs

    def war_read_roles(self, arch, signatures, roles):
        """Register roles of readers named by this architecture's signed WAR evidence."""
        if self.war_role_falls_def != analyze_deps.ROLE_DEF:
            return {}
        readers = self._war_role_keys()[0].get(arch)
        if not readers:
            return {}
        return {(p, reg): analyze_deps.war_role(roles[p], reg) for p, sig in enumerate(signatures)
                if sig in readers for reg in roles[p][1]
                if re.fullmatch(r"(?:UR|UP|R|P)[0-9]+", reg)}

    def war_role_state(self, arch):
        """The effective split rows and their exact guard figures used by cached walks."""
        values = []
        for chain in (self, getattr(self, "base", None)):
            rows = getattr(chain, "war_role_falls", None)
            if not hasattr(rows, "items"):
                continue
            for k, proof in rows.items():
                if (not isinstance(k, tuple) or len(k) != 5 or k[0] != arch
                        or not all(type(item) is str for item in k)):
                    continue
                sm = chain.strict["war"].get((arch, k[1], k[4]))
                if chain._eligible_war_fall(k, sm) is not None:
                    values.append((k, proof, silicon_rules.guard_pair_war(arch, k[1], k[4])))
        return tuple(values)

    def role_floor(self, cls, a, pfs, role, cfs):
        """The role-split strict row (floor, reads, reads at it), or None.  Audit only."""
        rf = getattr(self, "role_floors", None)
        if rf is None or role is None:
            return None
        return rf.get(cls, {}).get((a, pfs, role, cfs))

    def _cap(self, cls, classcap_key, full_key=None):
        """The tier-3 ceiling for a producer class: the mined classcap (per mnemonic first
        when ``full_key``), else the flat PAIR_CLASS_CAPS.  A result-latency percentile,
        trusted directly; prod_lat still floors the pair."""
        if self.classcap is None:
            return PAIR_CLASS_CAPS[cls]
        full_tbl, root_tbl = self.classcap_full, self.classcap
        if stall_knobs.ULTRA and self.classcap_full_ceil is not None \
                and self.classcap_ceil is not None:
            full_tbl, root_tbl = self.classcap_full_ceil, self.classcap_ceil
        cc = full_tbl[cls].get(full_key) if full_key is not None and full_tbl is not None else None
        if cc is None:
            cc = root_tbl[cls].get(classcap_key)
        return PAIR_CLASS_CAPS[cls] if cc is None else cc

    def _estimate(self, cls, cap, root_key, class_key, ultra=None):
        """(floor, tier) of an unknown clean pair: its producer root's widest spacing
        against this consumer root (rootmax), else against any (classmax), clamped to the
        class cap; under CONS_ULTRA the larger of the two."""
        u, tier = self.rootmax[cls].get(root_key), "rootmax"
        if u is None:
            u, tier = self.classmax[cls].get(class_key), "classmax"
        ultra = stall_knobs.ULTRA if ultra is None else ultra
        if u is None or (cap >= u if ultra else u > cap):
            return cap, "cap"
        return u, tier

    # Older chains omit these capabilities. The ledger can request the role
    # even when the artifact contains no signed WAR fall.
    position_aware = True

    waw_regs = True

    dep_role = True

    @tracked
    def raw(self, a, psk, kind, csk, pfs, kr, cfs, clean=True, half=0,
            pos=None):
        """The RAW floor of one read (_raw_answer), or the answer the worker kept for the very
        same query (floor_memo)."""
        return floor_memo.answer(
            self, "raw", a, (a, psk, kind, csk, pfs, kr, cfs, clean, half, pos),
            lambda: self._raw_answer(a, psk, kind, csk, pfs, kr, cfs, clean, half, pos))

    def _raw_answer(self, a, psk, kind, csk, pfs, kr, cfs, clean, half, pos):
        _call_state = _predict_stall()._call_state
        m, src = self._raw_src(a, psk, kind, csk, pfs, kr, cfs, clean, half, pos)
        pooled, fall = (a, psk, kind, csk), self._fall((a, pfs, kr, cfs), pos)
        base = getattr(self, "base", None)
        if base is not None:
            # the chain's last step, after every tier: within the base tables' answer for this
            # very read (_bound)
            saved = base.reference
            try:
                base.reference = self.reference






                bm, bsrc = base._raw_src(a, psk, kind, csk, pfs, kr, cfs, clean, half, pos,
                                         ruled=False)
            finally:
                base.reference = saved



            fig = self._figure("raw", (a, pfs, kr, cfs), pos)
            if fall is None and self._fall_held(pooled):
                fig = bm
            m, src = _bound(m, src, bm, bsrc, fig, fall)








        m, src = _hold(m, src, pooled, fall)
        if _call_state().LAW_CLAMP:
            # After every tier, never below the timing law's value for the read, whose
            # class may lower an inferred answer only down to the exact read's own figure at
            # its position, and only for a read that has one (hardware_timing.class_law_value)
            m, raised = _hardware_timing().law_clamp(a, pfs, kr, cfs, pos, m, clean)
            if raised:
                src = "law:timing"
        if _call_state().REASONS:
            self._last_src = src
        return m

    def _raw_src(self, a, psk, kind, csk, pfs, kr, cfs, clean=True, half=0,
                 pos=None, _rep=False, ruled=True):
        'RAW floor for producer (psk / pfs) -> consumer (csk / cfs).'
        _call_state = _predict_stall()._call_state
        proot, croot = pfs.split(".", 1)[0], cfs.split(".", 1)[0]
        # src: provenance for the reasons ledger only
        mined = self.full["raw"].get((a, psk, kind, csk))
        m, src = _raise(None, None, mined, "mined")
        sm = self.strict["raw"].get((a, pfs, kr, cfs))
        if sm is None and clean and self.filled and not _call_state().NOCAP:
            sm = self.filled["raw"].get((a, pfs, kr, cfs))
        m, src = _raise(m, src, None if sm is None else sm[0], "strict")
        # the producer's result-ready latency for a RAW consumer of cfs's class
        pl = None if self.prod_lat is None else prod_latency(
            self.prod_lat, self.prod_lat_root, a, pfs, consumer_class(cfs), kr)
        if m is None and self.reference is not None:
            # NVIDIA's own clean spacing in the reference kernel (partial-fill only)
            m, src = _raise(m, src, self.reference["raw"].get((a, pfs, kr, cfs, half)), "reference")
        if m is None:
            m, src = _raise(m, src, _fixed_fp64_law(a, pfs, kr, cfs, "raw"), "fp64law")
        if m is None and clean and not _call_state().NOCAP:
            # Unknown clean pair: the producer-class fallback, clamped to the class's
            # cross-pipe result-latency cap.  prod_lat comes later, so an unseen cross-pipe
            # consumer never gets the same-pipe minimum.
            m, src = self._estimate("raw", self._cap("raw", (a, proot, kr), (a, pfs, kr)),
                                    (a, proot, kr, croot), (a, proot, kr))
            extrap = _call_state().PIPE_EXTRAP and not stall_knobs.ULTRA
            lowered = False
            if extrap:
                # its pipes' class (the producer pipe into the consumer pipe, an LSU consumer
                # by address vs data role) replaces the cap. It also lowers rootmax and
                # classmax, the widest spacing of OTHER pairs of its producer root, which code
                # shape or a slower consumer pipe sets, but only for a root the class pools
                # (_pipe_pooled): the class bounds the reads of its members' result paths and
                # says nothing of another root's, so elsewhere it stays as main has it
                crole, pdest = (pos[1], pos[0]) if pos else (None, None)
                cf = silicon_rules.pipe_class_floor(a, psk, csk, kr, crole, pdest)
                if cf is not None and src == "cap":
                    m, src = cf, "pipeclass"
                elif cf is not None and cf < m and self._pipe_pooled(a, psk, pfs, csk, kr):
                    m, src, lowered = cf, "pipeclass", True
                elif src == "cap":
                    # the classes do not speak for this read: they no
                    # longer lower its estimate, and it never drops below the class it took
                    m, src = _raise(m, src, silicon_rules.pipe_class_raise(
                        a, psk, csk, kr, crole, pdest), "pipeclass")
            if extrap and (src in ("cap", "rootmax", "classmax") or lowered):
                # A proven forwarding crossing bounds every class estimate from below
                m, src = _raise(m, src, silicon_rules.pipe_class_bound(
                    a, psk, csk, kr, pos[1] if pos else None, pos[0] if pos else None),
                    "pipeclass")
            m, src = self._class_equiv("raw", a, psk, kind, csk, pfs, kr, cfs,
                                       clean, half, pos, m, src)
        est = self._ESTIMATE
        if (m is None or src in est) and croot in DOPS_C and (m is None or m < 6):



            m, src = 6, "fp64cons"
        # A measured writer's bank-read floor replaces the guess
        bank_read = bank_read_floor(a, proot, kind, croot, kr)
        if bank_read is not None and bank_read[1] and (m is None or src in est):
            m, src = bank_read[0], "law:bankread"
        # calib lowers, so only over the estimate tiers, never over evidence or prod_lat
        if self.calib is not None and m is not None and src in est:
            m, src = _lower(m, src, self.calib["raw"].get((a, pfs, kr, cfs)), "calib")
        # NVIDIA's clean-window ceiling for this exact pair (n >= 30), estimate tiers only
        if m is not None and src in est:
            m, src = _lower(m, src, silicon_rules.pair_ceiling(
                a, pfs, cfs, "raw", kind, _call_state().CEILING), "nvceil")
        if not _rep and src in self._FP64CONS_LOWERED and croot in DOPS_C and m < 6:
            # A covered window once had a higher floor than the same clean one
            m, src = 6, "fp64cons"
        # The reference override-down (partial-fill only): NVIDIA's own schedule for this
        # code proves the spacing legal, so it overrides the observed-minima tiers.
        # prod_lat re-raises: a contradiction means the equivalence class was incomplete.
        if self.reference is not None and m is not None:
            m, src = _lower(m, src, self.reference["raw"].get((a, pfs, kr, cfs, half)),
                            "reference")
        if kr == "P.G" and not stall_knobs.ULTRA:





            gl = guard_law_floor(a, pfs, cfs)
            if gl is not None and is_guard_census_row(a):
                if sm is not None:
                    gl = max(gl, sm[0])
                if m is None or gl < m:
                    m, src = gl, "law:guard"
            elif gl is not None:
                m, src = gl, "law:guard"









            rl = guard_ruled_floor(a, pfs, cfs) if ruled and not _rep else None
            if rl is not None and m is not None and src in est:
                rl = self._guard_bound(rl, a, pfs, kind, kr, cfs, pos, sm, gl)
                if rl < m:
                    m, src = rl, "law:guard-ruled"












        gs = None
        if kr in GUARD_WAR_KINDS and ruled and not _rep and not stall_knobs.ULTRA:
            gs = guard_silicon_floor(a, psk, csk, pfs, cfs)
            if gs is not None:
                gs = self._guard_bound(gs, a, pfs, kind, kr, cfs, pos, sm,
                                       guard_law_floor(a, pfs, cfs) if kr == "P.G" else None)
                if m is not None and src in est and gs < m:
                    m, src = gs, "law:guard-silicon"
        # prod_lat: a hard floor, even in dirty windows
        m, src = _raise(m, src, pl, "prod_lat")
        # silicon / NVIDIA-minimum floors, raise-only over every tier
        measured = silicon_rules.raw_floor(a, psk, csk, kind, pos)
        fuzz_floor = None
        if measured is not None and kind != "R":





            fz = (silicon_rules.raw_evidence(a, psk, csk, kind) or {}).get("fuzz_cycles")
            if fz is not None and measured < fz:
                gl = guard_law_floor(a, pfs, cfs) \
                    if kr == "P.G" and is_guard_census_row(a) else None
                fuzz_floor = fz if gl is None else min(fz, gl)
                measured = max(measured, fuzz_floor)
        silicon_guard = False
        if gs is not None and measured is not None and measured > gs:




            capped = max(gs, mined or 0, fuzz_floor or 0,
                         silicon_rules.class_raw_floor(a, psk, csk, kind) or 0,
                         silicon_rules.position_floor(a, psk, csk, kind, pos) or 0)
            if capped < measured:
                measured, silicon_guard = capped, True
        if measured is not None and (m is None or measured > m):
            m = measured
            evidence = silicon_rules.raw_evidence(a, psk, csk, kind) or {}
            if silicon_guard:
                src = "law:guard-silicon"
            elif measured != (evidence.get('cycles') or 0):
                src = "silicon:position"
            else:
                src = "silicon:MOV-proxy" if evidence.get('proxy_consumer') else "silicon:measured"
        # The producer's full-sig floor over every consumer, raise-only
        m, src = _raise(m, src, silicon_rules.raw_prod_floor(a, pfs, kind, csk), "silicon:prod")


        if kind == "UR" and "urtc" in V3LAWS and a in ("sm_100a", "sm_103a"):
            lw_, tag_ = _ur_class_min(psk.split(".", 1)[0],
                                      csk.split(".", 1)[0], a, (cfs, csk))
            m, src = _raise(m, src, lw_, "law:%s" % tag_)
        # a conflicting class member keeps its own measured flip, raise-only
        m, src = self._class_conflict("raw", a, psk, csk, m, src)
        if bank_read is not None:
            m, src = _raise(m, src, bank_read[0], "law:bankread")  # never below the bank-read floor
        # The same-form MMA D -> C read takes NVIDIA's contract
        m, src = _raise(m, src, mma_acc_contract(a, pfs, cfs, kind, pos), "law:acc_contract")
        dp = dsetp_pred_floor(a, pfs, kr, cfs)
        if dp is not None:
            # the DSETP predicate law: its observed tiers are spacings ptxas chose behind a wait
            m, src = dp, "law:dsetp_pred"
        # the fp64 D-op, IMMA and DMMA RAW laws: raise-only
        m, src = _raise(m, src, dop_raw_floor(a, pfs, cfs, kr), "law:dop_raw")
        m, src = _raise(m, src, imma_raw_floor(a, pfs, cfs, kr, pos[0] if pos else None),
                        "law:imma_raw")
        return _raise(m, src, dmma_dop_floor(a, pfs, cfs, kr), "law:dmma_dop")

    # Class equivalence (silicon_rules class_equivalence): a pair with a proven member
    # takes the same pair's floor with its evidenced representative, never below the
    # member's own clean minimum.  Estimate tiers only.
    _ESTIMATE = ("cap", "rootmax", "classmax", "pipeclass", "depclass")

    # The steps that may lower an estimate after the fp64 consumer law
    _FP64CONS_LOWERED = ("classproven", "calib", "nvceil")

    def _guard_bound(self, v, a, pfs, kind, kr, cfs, pos, sm, gl):
        """A ruled guard law's value ``v`` for a guard read, raised to what NVIDIA emits for
        the exact read: its strict tier ``sm``, its pair's safe clean-window ceiling (the safe one,
        whatever SASS_SCHED_CEILING says, since "off" turns the lowering off, not the evidence),
        its own figure on tables that carry read figures, and ``gl``, the guard law row's answer
        for the pair (on a census row, the pair's figure)."""
        fig = None if self.figures is None else self._figure("raw", (a, pfs, kr, cfs), pos)
        ceiling = silicon_rules.pair_ceiling(a, pfs, cfs, "raw", kind, "safe")
        for lo in (None if sm is None else sm[0], gl, ceiling, fig):
            if lo is not None:
                v = max(v, lo)
        return v

    _EVIDENCE = ("mined", "strict", "reference", "nvceil", "prod_lat", "fp64law",
                 "fp64cons", "silicon:measured", "silicon:position",
                 "silicon:MOV-proxy", "silicon:prod", "silicon:war", "silicon:waw",
                 "silicon:lowered",
                 "brwar")

    def _class_equiv(self, cls, a, psk, kind, csk, pfs, kr, cfs, clean, half, pos,
                     m, src):
        _call_state = _predict_stall()._call_state
        if (not _call_state().PIPE_EXTRAP or not stall_knobs.CLASS_EQUIV or stall_knobs.ULTRA
                or src not in self._ESTIMATE):
            return m, src
        rp = silicon_rules.class_representative(a, psk)
        rc = silicon_rules.class_representative(a, csk)
        if rp is None and rc is None:
            return m, src
        psk2, pfs2 = rp if rp else (psk, pfs)
        csk2, cfs2 = rc if rc else (csk, cfs)
        if cls == "raw":
            m2, src2 = self._raw_src(a, psk2, kind, csk2, pfs2, kr, cfs2, clean, half, pos,
                                     _rep=True)
        else:
            m2, src2 = self._dep_src(cls, a, psk2, csk2, pfs2, cfs2, clean, half)
        if m2 is None or src2 not in self._EVIDENCE:
            return m, src  # the representative has no evidence either
        ce = silicon_rules.pair_ceiling(a, pfs, cfs, cls, kind if cls == "raw" else "R",
                                        _call_state().CEILING)
        return raise_to(m2, ce), "classproven"

    def _class_conflict(self, cls, a, psk, csk, m, src):
        for sig in (psk, csk):
            mf = silicon_rules.class_conflict(a, sig)
            if mf:
                m, src = _raise(m, src, mf.get(cls), "classconflict")
        return m, src

    @tracked
    def dep(self, cls, a, psk, csk, pfs, cfs, clean=True, half=None, kind=None,
            regs=None, role=None):
        """WAW/WAR floor: the raw() chain, then the silicon law (raise-only).  The law
        binds a clean window only, unless its row says 'bind_covered' (a covered window
        proved the access: NVIDIA overwrites a 64-bit I2F's source 3 cycles after its
        write wait).  A WAW then takes the fixed-latency WAW law when lower, never
        under the silicon law.  ``half`` or ``regs`` None takes no law. An exact reader
        role may select its signed strict WAR row. A WAR ``kind`` of 'P.G' / 'UP.G'
        is a guard read (the reader's @P):
        the guard-read class value applies to it (_dep_src's brwar step), and every
        law looks it up as its register kind. Last, after every step, the answer stays within
        the base tables' answer for the same lookup (_bound). The worker may answer it from
        the very same query's kept answer (floor_memo)."""
        return floor_memo.answer(
            self, "dep", a, (cls, a, psk, csk, pfs, cfs, clean, half, kind, regs, role),
            lambda: self._dep_answer(cls, a, psk, csk, pfs, cfs, clean, half, kind, regs, role))

    def _dep_answer(self, cls, a, psk, csk, pfs, cfs, clean, half, kind, regs, role):
        m = self._dep(cls, a, psk, csk, pfs, cfs, clean, half, kind, regs, role)
        base = getattr(self, "base", None)
        if base is not None:
            saved = base.reference
            try:
                base.reference = self.reference
                bm = base._dep(cls, a, psk, csk, pfs, cfs, clean, half, kind, regs, role)
            finally:
                base.reference = saved
            reasons = _predict_stall()._call_state().REASONS
            m, src = _bound(m, self._last_src if reasons else None, bm,
                            base._last_src if reasons else None, self._figure(cls, (a, pfs, cfs)))
            if reasons:
                self._last_src = src
        if clean and cls == "war" and kind in GUARD_WAR_KINDS and role == "G-1h0":
            rows = getattr(self, "war_role_falls", None)
            sm = self.strict[cls].get((a, pfs, cfs))
            if (rows and any(self._eligible_war_fall(k, sm) is not None
                             for k in self._war_role_keys()[1].get((a, pfs, kind[:-2], cfs), ()))):
                bound = silicon_rules.guard_pair_war(a, pfs, cfs)
                if bound is not None and (m is None or bound > m):
                    if _predict_stall()._call_state().REASONS:
                        self._last_src = "guard-pair"
                    return bound
        return m

    def _dep(self, cls, a, psk, csk, pfs, cfs, clean, half, kind, regs, role):
        """dep() of these tables alone, before the bound."""
        _call_state = _predict_stall()._call_state
        guard = kind in GUARD_WAR_KINDS
        if guard:
            kind = kind[:-2]
        m, src = self._dep_src(cls, a, psk, csk, pfs, cfs, clean=clean,
                               half=0 if half is None else half, role=role, guard=guard, bank=kind)
        measured = silicon_rules.dep_law(cls, a, psk, csk, kind, covered=not clean)
        if measured is not None and (m is None or measured > m):
            m = measured
            if _call_state().REASONS:
                self._last_src = "silicon:" + cls
        if m is not None and src != "mined":
            # silicon-proven lowered floor: never over an exact-pair mined floor, never
            # under the silicon law
            lo = silicon_rules.dep_lowered_floor(cls, a, pfs, cfs)
            if lo is not None:
                lo = raise_to(raise_to(lo, self.full[cls].get((a, psk, csk))), measured)
                if lo < m:
                    m = self._lower_to(cls, a, psk, csk, lo, "silicon:lowered")
        if cls == "waw" and m is not None:
            lw = waw_law(a, pfs, cfs, half, kind, regs)
            if lw is not None and measured is not None and lw < measured:
                lw = measured  # the silicon law stays raise-only
            if lw is not None and lw < m:
                m = self._lower_to(cls, a, psk, csk, lw, "wawlaw")
        return m

    def _lower_to(self, cls, a, psk, csk, v, tag):
        """A lowering step to ``v`` (``tag``), which a conflicting class member raises
        again."""
        _call_state = _predict_stall()._call_state
        m, src = self._class_conflict(cls, a, psk, csk, v, tag)
        if _call_state().REASONS:
            self._last_src = src
        return m

    def _dep_src(self, cls, a, psk, csk, pfs, cfs, clean=True, half=0,
                 role=None, guard=False, bank=None):
        """(floor, provenance tag); the tag is published only under REASONS.
        ``guard``: a WAR against the reader's guard read (dep()'s 'P.G' kind)."""
        _call_state = _predict_stall()._call_state
        m, src = _raise(None, None, self.full[cls].get((a, psk, csk)), "mined")
        sm = self.strict[cls].get((a, pfs, cfs))
        source = "strict"
        if (cls == "war" and clean and sm is not None and type(role) is str and not guard
                and bank in ("R", "UR", "P", "UP")):
            operand = self._eligible_war_fall((a, pfs, role, bank, cfs), sm)
            if operand is not None:
                sm = (operand,)
                source = "strict-role"
        filled = False
        if sm is None and clean and self.filled and not _call_state().NOCAP:
            sm = self.filled[cls].get((a, pfs, cfs))
            filled = sm is not None
        m, src = _raise(m, src, None if sm is None else sm[0], source)
        if m is None and self.reference is not None:
            m, src = _raise(m, src, self.reference[cls].get((a, pfs, cfs, half)), "reference")
        if m is None:
            m, src = _raise(m, src, _fixed_fp64_law(a, pfs, None, cfs, cls), "fp64law")
        if m is None:
            if not clean or _call_state().NOCAP:
                return None, None  # covered-window unknown pair: no floor
            proot = pfs.split(".", 1)[0]
            m, src = self._estimate(cls, self._cap(cls, (a, proot)),
                                    (a, proot, cfs.split(".", 1)[0]), (a, proot))
            # An overwriting load writes only when its data comes back, so its own class
            # (NVIDIA's minimum over every first party on this one's pipe) bounds the estimate,
            # which is the widest spacing of the first party's other pairs; it never raises one.
            # Like the pipe classes and class equivalence, it runs with pipe extrapolation on and
            # never under CONS_ULTRA, whose estimates keep their ceilings
            dc = (self._dep_class(cls, a, pfs, cfs)
                  if _call_state().PIPE_EXTRAP and not stall_knobs.ULTRA else None)
            if dc is not None and dc < m:
                m, src = dc, "depclass"
            m, src = self._class_equiv(cls, a, psk, None, csk, pfs, None, cfs,
                                       clean, half, None, m, src)
        # calib, estimate tiers only: dep() has no prod_lat backstop. The load class is an
        # estimate too, so the steps that lower main's estimate lower it as well
        if (self.calib is not None and m is not None
                and src in ("cap", "rootmax", "classmax", "depclass")):
            m, src = _lower(m, src, self.calib[cls].get((a, pfs, cfs)), "calib")
        if m is not None and src in ("cap", "rootmax", "classmax", "depclass"):
            m, src = _lower(m, src, silicon_rules.pair_ceiling(
                a, pfs, cfs, cls, "R", _call_state().CEILING), "nvceil")







        est = ("cap", "rootmax", "classmax", "nvceil")
        if guard:
            # a guard read's class answers wherever main's estimate stood, and for a pair the
            # tables give no row this slice's own estimate tiers stand there: the load class,
            # and a filled row, admitted only where it lowers that estimate. Without them sm_100a
            # FADD -> LDSM.16.M88.4's guard read kept the load class's 2 over the class's 1
            est += ("depclass",) + (("strict",) if filled else ())
        if m is not None and cls == "war" and src in est:
            v = silicon_rules.branch_guard_war(a, pfs, cfs, _call_state().CEILING)
            if v is not None:
                m, src = _toward(m, src, v, "brwar", silicon_rules.branch_guard_war_raise_cap(a))
            elif guard:


                m, src = _lower(m, src, silicon_rules.branch_guard_war(
                    a, pfs, cfs, _call_state().CEILING, guard=True), "brwar")
        if self.reference is not None and m is not None:
            m, src = _lower(m, src, self.reference[cls].get((a, pfs, cfs, half)), "reference")
        m, src = self._class_conflict(cls, a, psk, csk, m, src)
        if _call_state().REASONS:
            self._last_src = src
        return m, src

    def _figure(self, cls, key, pos=None):
        """The read's own figure (PairFloors.figures, floor_classes.read_figures: the smallest
        spacing with min(3, n) of its clean windows at or below it, mine_floors_strict.pair_figure),
        None where NVIDIA's code shows none. A WAR or WAW has its pair's. A RAW read has its own at
        its operand position ``pos`` (dest unit, operand role; the slowest unit of a read at
        several), and at a position it is not known at, or with no ``pos``, the largest of its
        pair's and every position's it is known at: a read whose runtime role is unknown (sm_103a
        BRX reads R133 at "?-1h0") or differs from the census's is held to its slowest known
        position, never to a guess."""
        t = self.figures
        f = t[cls].get(key)
        if cls != "raw" or f is None or pos is None:
            return f
        at = t["raw_pos"].get(key)
        if not at:
            return f
        units = getattr(pos[1], "units", None) or (pos[1],)
        return max(at.get((str(pos[0]), str(u)), f) for u in units)

    def _fall(self, key, pos):
        """The value HARDWARE_FALLS confirms for strict RAW read ``key`` at operand position
        ``pos``, where these tables cite the entry (``hardware_falls``, set where they load) and
        ``pos`` is one it names; None for every other lookup, a lookup with no position included."""
        e = (getattr(self, "hardware_falls", None) or {}).get(key)
        return e["confirmed"] if e is not None and _at(pos, e["positions"]) else None

    @staticmethod
    def _fall_held(pooled):
        """Does a read asked by full key ``pooled`` keep the base answer? Every read does under a
        listed read's pooled key, whose full row may hold the same fall (floors_full_v28's
        ULDC.64 -> LDG.64 at 2): the bound gives a read without a figure no lower edge, and one
        whose figure is below the base answer an edge as low as that figure, so the row would reach
        spellings and positions the probe never ran. Only the listed read itself falls (_fall), at
        the positions the probe ran, as in exact mode (ExactFloorLookups.raw_floor). Where the base
        answer is below the floor the key had before the fall, _hold raises the read to that floor."""
        return pooled in _HELD_RAW

    def _pipe_pooled(self, a, psk, pfs, csk, kr):
        """May the pipe class of this RAW read lower its producer root's widest spacing (rootmax,
        classmax)? Only where the class pools the producer's own result path: the producer's
        write lands at a known time (stall_floors.write_held without the barrier rule: a
        scoreboarded producer is ordered by its wait), and its root reads into the consumer's
        pipe within the class for every candidate pipe pair (PairFloors.pipe_pooled,
        floor_classes.pipe_pooled). sm_90a UPOPC -> IMAD UR, NVIDIA's windows at 13, is not one
        of pipe_uniform>pipe_fmaheavy's 6."""
        t = getattr(self, "pipe_pooled", None)
        if not t or not write_held(a, pfs, barrier=False):
            return False
        p2 = "LOP3" if psk == "LOP3.LUT" else psk
        c2 = "LOP3" if csk == "LOP3.LUT" else csk
        pps, cps = silicon_rules.pipe_candidates(a, p2), silicon_rules.pipe_candidates(a, c2)
        kb, proot = kr.split(".", 1)[0], psk.split(".", 1)[0]
        return bool(pps and cps) and all((a, proot, pp, cp, kb) in t for pp in pps for cp in cps)

    def _dep_class(self, cls, a, pfs, cfs):
        """NVIDIA's pooled clean minimum for a WAR or WAW whose overwriter ``cfs`` is a load, by
        the first party's one pipe and the load's opcode (PairFloors.dep_class, from floors_strict
        dep_classes); None without the table, a single pipe for ``pfs``, a first party the
        hardware does not order before the load (stall_floors.war_read_held, write_held) or a
        class."""
        t = getattr(self, "dep_class", None)
        if not t:
            return None
        ps = silicon_rules.pipe_candidates(a, pfs)
        if len(ps) != 1:
            return None
        # A load writes its destination only when its data comes back, at least its memory
        # latency after issue, which is longer than any early-fixed pipe's latency. So a WAR's
        # first party that reads at dispatch, or a WAW's first writer that lands at a known
        # time, is done before the load writes, and a first party a barrier rule holds is
        # ordered by its wait; any other (an HMMA's sources, sm_75's packed fp16 ops, which
        # complete behind HMMA there) has no class. A load writes R.
        if not (war_read_held(a, pfs, ("R",)) if cls == "war" else write_held(a, pfs)):
            return None
        return t.get((cls, a, ps[0], cfs.split(".", 1)[0]))

    def flatcap_bound(self, cls, a, psk, kind, csk, pfs, kr, cfs):
        """Audit predicate: True iff a clean-window lookup resolves to the cap tier
        (audit_lift_holes)."""
        proot, croot = pfs.split(".", 1)[0], cfs.split(".", 1)[0]
        if cls == "raw":
            full_k, strict_k = (a, psk, kind, csk), (a, pfs, kr, cfs)
            cap_k, keys = ((a, proot, kr), (a, pfs, kr)), ((a, proot, kr, croot), (a, proot, kr))
        else:
            full_k, strict_k = (a, psk, csk), (a, pfs, cfs)
            cap_k, keys = ((a, proot),), ((a, proot, croot), (a, proot))
        if self.full[cls].get(full_k) is not None or self.strict[cls].get(strict_k) is not None:
            return False
        return self._estimate(cls, self._cap(cls, *cap_k), *keys, ultra=False)[1] == "cap"


class ExactFloorLookups:
    """ExactFloors' lookups: the exact tier's evidence floor of one read."""

    __slots__ = ()


    _fall = PairFloorLookups._fall

    def raw_floor(self, a, psk, kind, csk, pfs, kr, cfs, lat, pos=None):
        """max(lat, pooled and strict pair minima, prod_lat, the silicon floor at ``pos``),
        then the laws. A read under a HARDWARE_FALLS entry's pooled key keeps the floor the key
        had before the fall (the entry's ``before``): its rows fell for every spelling at every
        position, and the A100 confirmed the fall only for the listed read at the positions it
        ran, where _fall gives the confirmed value instead. A row a compiler census refreshed
        keeps its earlier floor at a position the census did not measure, or with no position
        (refreshed_reads)."""
        for m in (self.full_raw.get((a, psk, kind, csk)), self.strict_raw.get((a, pfs, kr, cfs))):
            if m is not None:
                lat = raise_to(lat, m[0] if isinstance(m, tuple) else m)
        before, measured = self.refreshed.get((a, pfs, kr, cfs), (None, ()))
        if before is not None and not _at(pos, measured):
            lat = raise_to(lat, before)
        lat = raise_to(lat, _held_floor((a, psk, kind, csk), self._fall((a, pfs, kr, cfs), pos)))
        lat = raise_to(lat, prod_latency(self.prod_lat, self.prod_root, a, pfs,
                                         consumer_class(cfs), kr))
        lat = raise_to(lat, silicon_rules.raw_law(a, psk, csk, kind, pos, pfs))
        br = bank_read_floor(a, pfs.split(".", 1)[0], kind, cfs.split(".", 1)[0], kr)
        if br is not None:
            lat = raise_to(lat, br[0])   # the bank-read floor, as PairFloors
        dp = dsetp_pred_floor(a, pfs, kr, cfs)
        if dp is not None:
            lat = dp    # the DSETP predicate law, as PairFloors
        # the fp64 D-op, IMMA and DMMA RAW laws: raise-only
        for law in (dop_raw_floor(a, pfs, cfs, kr),
                    imma_raw_floor(a, pfs, cfs, kr, pos[0] if pos else None),
                    dmma_dop_floor(a, pfs, cfs, kr)):
            lat = raise_to(lat, law)
        return lat

    def result_lat(self, a, pfs, kr="R", cc="OTHER"):
        """Producer result-ready latency for the block-exit residual, evidence only; None:
        no exit charge."""
        return prod_latency(self.prod_lat, self.prod_root, a, pfs, cc, kr)
