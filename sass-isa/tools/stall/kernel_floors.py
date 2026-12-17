"""predict_kernel's per-kernel floor functions, built once per call over the
kernel's rows (dependency edges, branch targets, MIO occupancy, BSSY / WARPSYNC)."""

import os

import sass_rw
import silicon_rules
import unsafe_rows
from analyze_deps import kind_of, roles_cached, units_cached
from stall_knobs import (
    D120_PROVEN_SPELLINGS, FP64LAWS, _G_MUFU, _G_WAR, _G_WAW, V3LAWS, V3PLACE)
from stall_laws import (
    BARE_R_RE, _bra_dist_bucket, BRANCH_ROOTS, DENSE_MMA, DOPS, DOPS_P, DSETP_P14,
    DSTORES, guard_latency, GUARD_TXT_RE, _HFMA2_SPLAT_RE, _ldg_ov,
    _ldsm4, MIO_SB_P, PRED_RE, sb_law_pdest, sb_raw_law, sb_waw_law, STATIC_RAW_MIN,
    UGUARD_TXT_RE, URMOVE_RE, _v3_ur_min, WAR1_LDCU_READERS, WAR1_R2UR_READERS,
    WAR1_UMOV_WRITERS, WIDE_SRC4, WIDE_SRC5)
from repair_parts import _dep_lowered


def _mnem(t):
    """The consumer's full mnemonic, guard stripped: the proofs measured bare spellings,
    so a consumer with more modifiers keeps the pair floor unless D120_PROVEN_SPELLINGS
    lists it."""
    parts = t.split(None, 1)
    if parts and parts[0].startswith("@"):
        parts = parts[1].split(None, 1) if len(parts) > 1 else []
    return parts[0].rstrip(";") if parts else ""


#: dep_earliest keeps each RAW edge's latency for the engine call, or through share_scope for the
#: kernel's scope (``_edge_memo``); a test sets it False to compare the words with every edge
#: computed
EDGE_MEMO = True
#: the most edges one memo keeps (verify_schedule's scoped floors keep as many): past it an edge is
#: computed and not kept, and a larger kernel still hits on the edges kept first. An edge costs
#: about 160 bytes by estimate, so about 2.6 MB a memo, beyond the two row texts its key holds by
#: reference (the kernel's own strings, kept alive while the memo is) and the objects _edge_key's
#: snapshot holds (the engine's tables, and the process-wide law and silicon rules). A scope keeps
#: one memo per _edge_key and barrier_flow's own key parts (the classifier, the walk rules, the
#: environment, the dependency catalog and the policy's flags), each one of barrier_flow's at most
#: 64 kept entries (_MEMO_MAX), so it holds at most 64 * 16,384 edges, about 168 MB, plus a memo
#: the queue dropped while its call still fills it (2.6 MB more). A conservative engine typically
#: asks five (its tables, the joint tables, each one's exact twin, and the exact tables), about
#: 13 MB full
EDGE_MEMO_MAX = 1 << 14


def _edge_key(arch, tbl, xf, law, gnew6, pb_pairs, fsx):
    """What an edge latency reads besides the edge (dep_earliest's ``kept_latency`` key) that
    can change inside a share scope. barrier_flow.scoped_memo adds the R/W classifier, which
    gives the rows' roles, the environment, the dependency catalog and the predictor policy's
    flags (LAW_BASE, which picks ``law``, among them). The rest:
    - the arch (the Tables' own, which raw_latency reads too) and the kernel's flags the walk
      passes in: gnew6, pb_pairs, and whether the rows' full sigs (fsx) are read;
    - the Tables' conservative flag, and by the very object, held so its id stays its own: the
      Tables, the maps its lookups read (raw_latency's raw_pair, raw_prod and raw_sparse, the
      walk's floors), its pair floor chain and its exact tier (whose presence picks raw_latency's
      tier), the exact tier's four maps, the timing law object and the silicon rules. A Tables is
      built from bundle files read under the sha256 of their bytes (input_identity, through
      rsi_core.identity), and only Tables.__init__ writes those maps (on its own copies; the
      floors and the exact tier's maps are shared parses that nothing writes), so the objects
      name their data, as query_reads.owner_key names a floor chain's. A FloorTable map's
      revision keys an in-place write too; a write in place into a plain map inside a share scope
      is not seen, as barrier_flow's other kept answers do not see one, and
      SASS_SCHED_SHARE_CHECK=1 raises on it;
    - the timing law's inputs as verify_schedule.floor_key holds them: the law and NVIDIA's
      contract (hardware_timing.inputs_id), the WAW law's inputs, which hold the arch's pipe
      catalog that an exact floor's consumer class reads outside an engine
      (barrier_rules._arch_pipe), and what the law clamp's read descriptions read."""
    import barrier_flow
    import floor_bounds
    import hardware_timing
    import stall_laws
    R = stall_laws._timing_resolve()
    maps = (tbl.raw_pair, tbl.raw_prod, tbl.raw_sparse, tbl.floors)
    if xf is not None:
        maps += (xf.full_raw, xf.strict_raw, xf.prod_lat, xf.prod_root)
    return ("kernel_floors.edge_latency", arch, tbl.conservative, gnew6, pb_pairs,
            fsx is not None,
            barrier_flow._Snap((tbl, tbl.pair_floors, xf, law, silicon_rules.data()) + maps),
            tuple(m._version() for m in maps if isinstance(m, floor_bounds.FloorTable)),
            hardware_timing.inputs_id(R), stall_laws._waw_law_inputs(R, arch),
            R.describe_inputs(arch))


def _edge_memo(arch, tbl, xf, hw, law, gnew6, pb_pairs, fsx):
    """The dict dep_earliest keeps edge latencies in for the memo scope (each engine call's, or
    the kernel's share_scope), one per ``_edge_key`` (barrier_flow.scoped_memo), or None to
    compute every edge. None with the switch off; outside a scope, where barrier_flow keeps
    nothing either; in hardware mode, whose lowering hook answers from floors that bind_floors
    moves and keeps its own memo; for tables that are not the stock classes, or a raw_latency
    that is not the stock one (progpatch counts its calls through a wrapper); and when one of
    _edge_key's parts cannot be read. When one of barrier_flow's own parts cannot be read,
    scoped_memo gives a fresh dict that nothing keeps, so the memo lasts only as long as the
    dep_earliest that make_dep_earliest returns. The raw_latency check compares
    Tables.raw_latency with TableLookups.raw_latency, so a wrapper put on
    TableLookups.raw_latency itself passes it, and a wrapper on another lookup
    (ExactFloors.raw_floor, a silicon_rules function) is not seen here; either would see fewer
    calls with the memo on. Nothing that counts calls runs under the memo today."""
    import barrier_flow
    import predict_stall
    from floor_queries import TableLookups
    if not EDGE_MEMO or hw is not None or barrier_flow.MEMO.get() is None:
        return None
    if type(tbl) is not predict_stall.Tables or "raw_latency" in vars(tbl) \
            or predict_stall.Tables.raw_latency is not TableLookups.raw_latency \
            or (xf is not None and type(xf) is not predict_stall.ExactFloors):
        return None
    try:
        key = _edge_key(arch, tbl, xf, law, gnew6, pb_pairs, fsx)
        hash(key)
    except Exception:  # noqa: BLE001 - an unreadable part keys nothing
        return None
    return barrier_flow.scoped_memo(lambda: key)


def make_dep_earliest(arch, bar_set_grd, bar_set_src, bar_set_t, ctrls, fp64_done,
                      fp64_roots, fsx, gnew6, last_r, last_w, lowered_on, metas,
                      mufu_done, n, pb_pairs, roles_x, sb_nosb, tbl, texts, waited_gen, xf):
    from sass_sched.barriers import raw_law_producer
    # hardware mode (hardware_timing.py): the timing law's silicon floor replaces this walk's
    # latency for every fixed-latency read the law answers
    hw = getattr(getattr(tbl, "pair_floors", None), "unsafe", None)
    hw = hw if getattr(hw, "replaces", False) else None
    # exact mode, which has no floor walk: the law's value only raises the latency
    # (predict_stall.LAW_BASE)
    import predict_stall
    law = None
    if hw is None and predict_stall._call_state().LAW_BASE:
        import hardware_timing
        from mine_floors_strict import full_sig
        law = hardware_timing.law_floors(arch)
    memo = _edge_memo(arch, tbl, xf, hw, law, gnew6, pb_pairs, fsx)
    # SASS_SCHED_SHARE_CHECK=1 computes every kept latency again, so a key that misses an input
    # fails loudly, as barrier_flow's kept analyses do
    share_check = memo is not None and os.environ.get("SASS_SCHED_SHARE_CHECK") == "1"

    def wait_cover(cov, wt_, setters):
        # the latest unguarded setter of a waited barrier among ``setters``
        for b_ in range(6):
            if (wt_ >> b_) & 1 and bar_set_src[b_] in setters and not bar_set_grd[b_]:
                cov = max(cov, bar_set_t[b_])
        return cov

    def edge_latency(r, sj, jhi, jpi, sk_, root_, idx, atoms_next, sink=None):
        """The latency of row idx's read of ``r``, which row jpi wrote with sig ``sj`` (``jhi``:
        as a pair's high half). ``sk_`` and ``root_`` are row idx's sig and root, and
        ``atoms_next`` says row idx + 1 is a guarded ATOMS (V3PLACE uatoms). Of rows jpi and idx
        it reads texts, fsx and roles_x, each a function of the row's text (kernel_predict).
        Returns ``(lat, law_tag)``: the named law that set the latency, for the reasons ledger."""
        sjr = sj.split(".", 1)[0]
        gmatch = GUARD_TXT_RE.match(texts[idx])
        gany = gmatch or UGUARD_TXT_RE.match(texts[idx])
        is_wide = root_ == "IMAD" and ("WIDE" in sk_ or "HI" in sk_)
        acc_hi = None
        if is_wide:
            # the accumulator is the last bare-R source; its high half is read at the
            # second pump, 2 cycles later
            _g, _o, _r, _m, ops_ = sass_rw.parse_inst(texts[idx])
            nums_ = [mm.group(1) for mm in (BARE_R_RE.match(op.lstrip("!-~|")) for op in ops_)
                     if mm]
            acc_hi = f"R{int(nums_[-1]) + 1}" if nums_ else None
            # The +1 register is the accumulator's high half only when nothing else names
            # it: in `IMAD.WIDE R4, R5, R3, R4` R5 is the multiplier, read at once.
            if acc_hi in {"R" + x for x in nums_}:
                acc_hi = None
        # inline analyze_deps.kind_of (the hottest loop)
        kind = r[:2] if r[:2] in ("UP", "UR") else ("P" if r[0] == "P" else "R")
        urmove_ = bool(URMOVE_RE.match(texts[idx]))
        pos_b = pw_b = None
        if pb_pairs and (("LOP3" if sj == "LOP3.LUT" else sj),
                         ("LOP3" if sk_ == "LOP3.LUT" else sk_),
                         kind) in pb_pairs and (
                             _mnem(texts[idx]) == sk_
                             or _mnem(texts[idx]) in D120_PROVEN_SPELLINGS.get(
                                 (arch, sj, sk_), ())):
            u_ = units_cached(texts[idx]).get(r)
            if u_ is not None and len(u_) == 1:
                pos_b = (roles_cached(texts[jpi])[0].get(r, "d-1h0"), u_[0])
                pw_b = silicon_rules.raw_floor(arch, sj, sk_, kind, pos_b)
                if pw_b is None or pw_b >= (silicon_rules.raw_pair_floor(
                        arch, sj, sk_, kind) or 0):
                    pos_b = pw_b = None
        lat = tbl.raw_latency(sj, sk_, kind, urmove=urmove_,
                              pfs=None if fsx is None else fsx[jpi],
                              pos=pos_b)
        law_tag = None   # the named law that set this edge's latency, for reasons
        if pw_b is not None and sink is not None:
            law_tag = "silicon-proven position %s (%d) waives the pair floor %d" % (
                pos_b[1], pw_b,
                silicon_rules.raw_pair_floor(arch, sj, sk_, kind))
        if gnew6 and sjr == "MUFU":
            lat = min(lat, _G_MUFU)  # the hw XU interlock bounds the charge
        if FP64LAWS and arch == "sm_100a":
            # FP64 law batch; a law is tagged only when it raises the edge
            if "raw" in FP64LAWS and kind == "R" and sjr in DOPS \
                    and root_ in DOPS_P:
                if sink is not None and lat < 8:
                    law_tag = "FP64 D->D RAW law (>=8)"
                lat = max(lat, 8)
            elif "store" in FP64LAWS and kind == "R" and \
                    sjr in DOPS and root_ in DSTORES:
                if sink is not None and lat < 7:
                    law_tag = "FP64 D->store-data law (>=7)"
                lat = max(lat, 7)
            elif "dsetp" in FP64LAWS and kind == "P" and \
                    sjr == "DSETP":
                dv = 14 if ((gmatch is not None and gmatch.group(1) == r)
                            or root_ in DSETP_P14) else 6
                if sink is not None and lat < dv:
                    law_tag = "FP64 DSETP->P guard law (%d)" % dv
                lat = max(lat, dv)
        if tbl.conservative:
            # every R2UR no-wait consumer key is >= 13
            sm_ = STATIC_RAW_MIN.get((sj, kind, sk_))
            if sm_ is None and sjr == "R2UR":
                sm_ = 13
            if "urtc" in V3LAWS and kind == "UR" and \
                    arch in ("sm_100a", "sm_103a"):
                v3m = _v3_ur_min(sjr, root_, arch)
                if v3m is not None:
                    sm_ = max(sm_ or 0, v3m)
                    if sink is not None and v3m >= lat:
                        law_tag = "V3 UR->tensor min law (%d)" % v3m
            if sm_ is not None:
                lat = max(lat, sm_)
        if tbl.floors:
            fv = tbl.floors.get(f"{sj}|{kind}|{sk_}")
            if fv is not None:
                lat = max(lat, fv)
        if xf is not None:
            kr_ = kind if kind in ("R", "UR") else kind + (
                ".G" if gany is not None and gany.group(1) == r else ".D")
            pos_x = (roles_x[jpi][0].get(r, "d-1h0"),
                     roles_x[idx][1].get(r, "?-1h0"))
            nl_ = xf.raw_floor(arch, sj, kind, sk_, fsx[jpi], kr_,
                               fsx[idx], lat, pos_x)
            if nl_ > lat:
                if sink is not None:
                    law_tag = "exact evidence floor (%d)" % nl_
                lat = nl_
        # V3PLACE 'uatoms': NVIDIA spaces the dist-1 UTCATOMSWS form's UMOV at 5 and
        # back-loads the atoms13 residual onto the UTCATOMSWS slot
        if "uatoms" in V3PLACE and "atoms13" in V3LAWS and \
                arch == "sm_100a" and kind == "UR" and \
                root_ == "UTCATOMSWS" and sjr == "UMOV" and atoms_next:
            lat = min(lat, 5)
            if sink is not None:
                law_tag = "V3PLACE uatoms UMOV back-load (5)"
        if is_wide and r == acc_hi:
            lat = max(1, lat - 2)  # the accumulator's high half is read at the second pump
            if pw_b is not None and lat < pw_b:
                # A proven unit's word already is the second-pump read
                lat = pw_b
            pfl_ = None
            if xf is not None:
                pfl_ = silicon_rules.raw_law(arch, sj, sk_, kind, pos_x, fsx[jpi])
                tag_ = "exact evidence floor (%d)"
            elif fsx is not None:
                # the producer's full-sig floor covers the second-pump read too
                pfl_ = silicon_rules.raw_prod_floor(arch, fsx[jpi], kind, sk_)
                tag_ = "producer floor (%d)"
            if pfl_ is not None and lat < pfl_:
                if sink is not None:
                    law_tag = tag_ % pfl_
                lat = pfl_
        elif kind == "R":
            # mined IMAD.WIDE pair entries are acc-high pollution: the multiplier and
            # acc-low operands need the full producer latency
            if is_wide and "WIDE" in sk_ and not sj.startswith("IMAD.WIDE"):
                if sjr in WIDE_SRC4:
                    lat = max(lat, 4)
                elif sjr in WIDE_SRC5:
                    lat = max(lat, 5)
            if jhi and sj.startswith("IMAD.WIDE"):
                lat = max(lat, 4 if root_ == "IMAD" else 5)
            # IMAD.HI's 2nd-pump delay regresses exact mode by cascade
            if tbl.conservative and sj.startswith("IMAD.HI") and \
                    root_ == "IMAD" and "HI" not in sk_:
                lat = max(lat, 6)
        if hw is not None:
            hv = hw.observed("raw", arch, sj, sk_, kind, unsafe_rows.raw_pos(
                roles_cached(texts[jpi]), roles_cached(texts[idx]), r, texts[jpi], texts[idx]))
            if hv is not None:
                # an AtLeast answer (hardware_timing) only raises the predicted latency
                lat = max(lat, int(hv)) if getattr(hv, "at_least", False) else hv
                law_tag = "hardware: timing law (%d)" % hv
        elif law is not None:
            # the floor walks' law clamp, asked about this read's rows
            kr_ = kind if kind in ("R", "UR") else kind + (
                ".G" if gany is not None and gany.group(1) == r else ".D")
            lat, raised = hardware_timing.law_clamp(
                arch, fsx[jpi] if fsx is not None else full_sig(texts[jpi].rstrip(" ;")), kr_,
                fsx[idx] if fsx is not None else full_sig(texts[idx].rstrip(" ;")),
                unsafe_rows.raw_pos(roles_cached(texts[jpi]), roles_cached(texts[idx]), r,
                                    texts[jpi], texts[idx]), lat, law=law)
            if raised:
                law_tag = "timing law floor (%d)" % lat
        return lat, law_tag

    def kept_latency(r, sj, jhi, jpi, sk_, root_, idx, atoms_next):
        """edge_latency's latency, kept in ``memo`` under the edge's values: the walk's own
        (sj, jhi, sk_, root_), and the two rows' texts, which stand for what edge_latency reads
        of the rows. A failure raises before anything is kept."""
        key = (r, sj, jhi, texts[jpi], sk_, root_, texts[idx], atoms_next)
        lat = memo.get(key)        # a latency is never None
        if lat is None:
            lat = edge_latency(r, sj, jhi, jpi, sk_, root_, idx, atoms_next)[0]
            if len(memo) < EDGE_MEMO_MAX:
                memo[key] = lat
        elif share_check:
            fresh = edge_latency(r, sj, jhi, jpi, sk_, root_, idx, atoms_next)[0]
            if type(fresh) is not type(lat) or fresh != lat:
                import barrier_flow
                raise barrier_flow.KeptAnswerDiffers(
                    "a kept edge latency differs from a fresh one: kernel_floors._edge_key "
                    "misses something the lookup reads")
        return lat

    def dep_earliest(idx, at_least, with_guard=True, sink=None):
        """Earliest issue time for instruction idx from its register deps.  ``sink``
        receives one tuple per edge considered, binding or slack (the reasons ledger)."""
        reads_, writes_, sk_, root_, _b = metas[idx]
        cand_ = at_least
        gmatch = GUARD_TXT_RE.match(texts[idx])
        # audit V1: the UP-guard floors hold on every arch (zero contrary obs)
        gany = gmatch or UGUARD_TXT_RE.match(texts[idx])
        gw = gany if with_guard else None
        lwg = last_w.get(gw.group(1)) if gw else None
        if lwg is not None and lwg[2] == 7:
            gl = guard_latency(arch, lwg[1]) if gmatch else (
                5 if lwg[1].split(".", 1)[0] == "VOTEU" else 11)
            if gl is not None:
                cand_ = max(cand_, lwg[0] + gl)
                if sink is not None:
                    sink.append(("GUARD", gw.group(1), lwg[0], lwg[1], gl, lwg[0] + gl,
                                 "predicate-guard floor law" if gmatch
                                 else "UP-guard floor law (5/11)"))
        # V3PLACE 'uatoms' asks whether the row after this one is a guarded ATOMS
        atoms_next = idx + 1 < n and metas[idx + 1][3] == "ATOMS" and \
            texts[idx + 1].startswith("@")
        lw_get = last_w.get
        for r in reads_:
            lw = lw_get(r)
            if lw is None:
                continue
            tj, sj, jbar, gen, jhi, jpi = lw
            sjr = sj.split(".", 1)[0]
            # The law holds whatever any scoreboard says
            if raw_law_producer(arch, sjr):
                _kd = "UP" if r.startswith("UP") else (
                    "P" if r[0] == "P" else "R")
                _kr = _kd if _kd == "R" else _kd + (
                    ".G" if (gmatch is not None and gmatch.group(1) == r)
                    else ".D")
                _sl = sb_raw_law(arch, sj, sk_, _kr,
                                 sb_law_pdest(texts[jpi], r), jbar == 7)
                if _sl is not None:
                    cand_ = max(cand_, tj + _sl)
            if jbar != 7 and sjr not in sb_nosb:
                # A fixed-family D-op or sm_120a IMMA falls through: its scoreboard is a
                # value no-op.  FP64 RAW chains on sm_100a keep 8 even when covered.
                if arch == "sm_100a" and sjr in DOPS and (
                        root_ in DOPS or
                        ("raw" in FP64LAWS and root_ == "DSETP")):
                    cand_ = max(cand_, tj + 8)
                # D-op -> store data keeps 7 even when covered (mined)
                if "store" in FP64LAWS and arch == "sm_100a" and \
                        sjr in DOPS and root_ in DSTORES:
                    cand_ = max(cand_, tj + 7)
                # DSETP predicates keep their spacing when covered (guard 14, datapath 6)
                if "dsetp" in FP64LAWS and arch == "sm_100a" and \
                        sjr == "DSETP" and r[0] == "P":
                    cand_ = max(cand_, tj + (14 if (
                        (gmatch is not None and gmatch.group(1) == r) or
                        root_ in DSETP_P14) else 6))
                if xf is None or waited_gen[jbar] >= gen or \
                        (ctrls[idx][4] >> jbar) & 1:
                    continue  # scoreboarded; the wait mask is given



            if sjr == "MUFU":
                # XU completes in order: a wait on a later MUFU's barrier covers it
                if tj <= wait_cover(mufu_done[0], ctrls[idx][4], ("MUFU",)):
                    continue
            elif sjr in fp64_roots:

                if tj < wait_cover(fp64_done[0], ctrls[idx][4], fp64_roots):
                    continue
            if memo is None or sink is not None:
                # the reasons ledger wants the law tag, which the memo does not keep
                lat, law_tag = edge_latency(r, sj, jhi, jpi, sk_, root_, idx, atoms_next, sink)
            else:
                lat, law_tag = kept_latency(r, sj, jhi, jpi, sk_, root_, idx, atoms_next), None
            cand_ = max(cand_, tj + lat)
            if sink is not None:
                sink.append(("RAW", r, tj, sj, lat, tj + lat, law_tag))
        for r in writes_:
            lw = lw_get(r)
            if lw is not None:
                _wl = sb_waw_law(arch, fsx[lw[5]] if fsx is not None else lw[1],
                                 fsx[idx] if fsx is not None else sk_, kind_of(r))
                if _wl is not None:
                    cand_ = max(cand_, lw[0] + _wl)
                    if sink is not None:
                        sink.append(("WAW", r, lw[0], lw[1], _wl, lw[0] + _wl,
                                     "law:waw_sb"))
            if lw is not None and lw[2] == 7:
                off = tbl.dep_offset(tbl.waw_pair, tbl.waw_prod, lw[1], sk_, 1)
                if gnew6:
                    off = min(off, _G_WAW)
                law_ = None
                if lowered_on and fsx is not None and len(lw) > 5:
                    # The silicon-proven lowered WAW floor wins when lower
                    lo_ = _dep_lowered("waw", tbl.arch, fsx[lw[5]], fsx[idx])
                    if lo_ is not None and lo_ < off:
                        off, law_ = lo_, "silicon:lowered"
                cand_ = max(cand_, lw[0] + off)
                if sink is not None:
                    sink.append(("WAW", r, lw[0], lw[1], off, lw[0] + off, law_))
            lr = last_r.get(r)
            if lr is not None and lr[2] == 7:  # scoreboarded reads are covered
                off = tbl.dep_offset(tbl.war_pair, tbl.war_prod, lr[1], sk_, 1)
                law_ = None
                if lowered_on and fsx is not None and len(lr) > 3:
                    lo_ = _dep_lowered("war", tbl.arch, fsx[lr[3]], fsx[idx])
                    if lo_ is not None and lo_ < off:
                        off, law_ = lo_, "silicon:lowered"
                if gnew6:


                    off = min(off, _G_WAR)
                if r[0] == "U":
                    rr_ = lr[1].split(".", 1)[0]
                    if rr_ == "UMOV" and (r[1] == "R" and
                                          root_ in WAR1_UMOV_WRITERS or
                                          root_ == "VOTEU"):
                        off = min(off, 1)
                    elif root_ == "R2UR" and rr_ in WAR1_R2UR_READERS:
                        off = min(off, 1)
                    elif root_ == "LDCU" and rr_ in WAR1_LDCU_READERS:
                        off = min(off, 1)
                cand_ = max(cand_, lr[0] + off)
                if sink is not None:
                    sink.append(("WAR", r, lr[0], lr[1], off, lr[0] + off, law_))
        return cand_
    return dep_earliest


def make_path_walks(addr_to_idx, metas, n, texts, tgt_addr):
    """``(first_touch, taken_dead)``: one walk down the taken path from a branch target,
    following unconditional BRAs."""
    def walk(tgt_a, regs, maxinstr):
        """The first event for ``regs``: "read", "waw" (all overwritten), "exit" (an EXIT /
        RET / KILL), "unk" (a CALL, or a transfer the walk cannot follow) or "none" (the
        window, the kernel or a revisit ends the walk)."""
        if tgt_a is None or tgt_a not in addr_to_idx or not regs:
            return "unk"
        rg = set(regs)
        idx = addr_to_idx[tgt_a]
        visited = set()
        for _ in range(maxinstr):
            if not (0 <= idx < n) or idx in visited:
                return "none"
            visited.add(idx)
            rd_, wr_, _sk2, rt, _b2 = metas[idx]
            if rg & rd_:
                return "read"
            rg = rg - wr_
            if not rg:
                return "waw"
            if rt in ("EXIT", "RET", "KILL"):
                return "exit"
            if rt == "CALL":
                return "unk"
            if rt in BRANCH_ROOTS and not texts[idx].startswith("@"):
                if rt == "BRA" and tgt_addr[idx] in addr_to_idx:
                    idx = addr_to_idx[tgt_addr[idx]]
                    continue
                return "unk"
            idx += 1
        return "none"

    def first_touch(tgt_a, regs):
        touch = walk(tgt_a, regs, 24)
        return "none" if touch == "exit" else touch

    def taken_dead(tgt_a, regs):
        return walk(tgt_a, regs, 16) in ("waw", "exit")
    return first_touch, taken_dead


def make_exit_residual(addr_to_idx, arch, fsx, last_w, metas, n, texts, tgt_addr, xf):
    def exit_residual(i, tt, base):
        """Exact-tier block-exit residual (the DFMA->BRA 9->1 class): the linear scan
        cannot see a reader past the taken edge, so an unscoreboarded producer's latency is
        charged at the exit, as ptxas does, unless the taken path provably overwrites or
        leaves it untouched for the window.  A reader at distance c discounts c."""
        for r_, lw_ in last_w.items():
            if lw_[2] != 7 or r_[0] == "P" or r_.startswith("UP") \
                    or r_ in ("RZ", "URZ") or lw_[0] + 15 <= tt:
                continue
            tw_ = lw_[0]
            kr_ = "UR" if r_.startswith("UR") else "R"
            pfs_ = fsx[lw_[5]]
            lo_ = xf.result_lat(arch, pfs_, kr_, "OTHER")
            lm_ = xf.result_lat(arch, pfs_, kr_, "MMA")
            lmax_ = max((v for v in (lo_, lm_) if v is not None),
                        default=None)
            if lmax_ is None or tw_ + lmax_ - tt <= base:
                continue
            need_, disc_ = lmax_, 0
            ti_ = None if metas[i][3] == "RET" else addr_to_idx.get(tgt_addr[i])
            if ti_ is not None:
                need_ = None
                c_ = 0
                k_ = ti_
                while k_ < n and c_ < lmax_:
                    rk_ = metas[k_][3]
                    if rk_ == "EXIT" or rk_ == "KILL":
                        break            # path dies untouched: dead
                    if rk_ in BRANCH_ROOTS or rk_ in (
                            "CALL", "RET", "BREAK", "BSYNC",
                            "WARPSYNC"):
                        need_, disc_ = lmax_, c_
                        break            # transfer: unknown beyond
                    if r_ in metas[k_][0]:
                        cc_ = "MMA" if (rk_.endswith("MMA") or rk_ in
                                        ("UTCCP", "UTCBAR")) \
                            else "OTHER"
                        need_ = xf.result_lat(arch, pfs_, kr_, cc_)
                        if need_ is None:
                            need_ = lmax_
                        disc_ = c_
                        break            # reader found at distance c
                    if r_ in metas[k_][1]:
                        if not texts[k_].startswith("@"):
                            break        # unpredicated overwrite: dead
                        need_, disc_ = lmax_, c_
                        break            # predicated: value may survive
                    c_ += 1
                    k_ += 1
            if need_ is None:
                continue
            v_ = tw_ + need_ - tt - disc_
            base = max(base, v_)
        return base
    return exit_residual


def make_bssy_floor(arch, ctrls, metas, preds, texts):
    def bssy_floor(i):
        if metas[i + 1][3] == "BSSY":
            return 4
        if arch == "sm_90a" and ctrls[i][1] == 1:
            return 4  # yielding BSSY never absorbs (sm_90a)
        txt = texts[i + 1]
        m = GUARD_TXT_RE.match(txt)
        ps = {m.group(1)} if m else set()
        ps.update(PRED_RE.findall(txt.partition(" ")[2]))
        req = 4
        for p in ps:
            gap = 0
            for j in range(i - 1, -1, -1):
                gap += preds[j]
                if gap >= 14:
                    break
                if p in metas[j][1]:
                    jroot = metas[j][3]
                    if (ctrls[j][2] != 7 or ctrls[j][3] != 7) and (
                            jroot in MIO_SB_P or jroot.startswith(("LD", "ST"))
                            or (jroot == "DSETP" and arch == "sm_103a")):
                        break  # scoreboard-covered
                    C = 14 if (jroot == "DSETP" or (
                        arch == "sm_120a" and "64" in metas[j][2])) else 13
                    req = max(req, min(C - gap, 15))
                    break
        return req
    return bssy_floor


def make_wsync_floor(ctrls, metas, preds):
    def wsync_floor(i, self_p=False):
        if self_p and ctrls[i][2] == 7 and ctrls[i][3] == 7 and any(
                PRED_RE.fullmatch(x) for x in metas[i][1]):
            return 13  # the slot itself writes an unscoreboarded vec-P
        gap = 0
        for j in range(i - 1, -1, -1):
            gap += preds[j]
            if gap >= 13:
                break
            if ctrls[j][2] == 7 and ctrls[j][3] == 7 and any(
                    PRED_RE.fullmatch(x) for x in metas[j][1]):
                return 13 - gap
        return 0
    return wsync_floor


def make_mio_occ(arch, ctrls, in_loop, kpace, metas, n, occ_arch, real_from, run_gm, run_id,
                 run_len, texts):
    def mio_occ(i, j):
        if not occ_arch or not in_loop[i]:
            return 4
        if (metas[i][1] & metas[j][0]) or (metas[i][1] & metas[j][1]) or \
                (metas[i][0] & metas[j][1]):
            return 4
        wi, ri = ctrls[i][2], ctrls[i][3]
        watj = ctrls[j][4]
        if watj and ((wi != 7 and (watj >> wi) & 1) or
                     (ri != 7 and (watj >> ri) & 1)):
            return 4
        sig, txt, nsig = metas[i][2], texts[i], metas[j][2]
        if sig == "LDG.128" and "CONSTANT" not in txt:
            if nsig == "LDG.64" or (nsig == "LDG.128" and _ldg_ov(txt, 4)):
                return 8
            return 4
        if sig == "LDG.64" and "CONSTANT" not in txt:
            if nsig == "LDG.128":
                return 6
            if nsig == "LDG.64":
                # >= 3 LDG.64s pace at 4 per link; a pair sharing one write barrier is a
                # batched 128-bit fetch (4); distinct barriers 6
                def _is64(x):
                    return 0 <= x < n and metas[x][2] == "LDG.64" and "CONSTANT" not in texts[x]
                if _is64(real_from(i - 1, -1)) or _is64(real_from(j + 1)) or (
                        wi == ctrls[j][2] and wi != 7):
                    return 4
                return 6
            return 4
        rid = run_id[i]
        gm = rid >= 0 and run_gm[rid]
        if arch == "sm_103a" and (gm or (
                metas[i][3] == "LDSM" and _ldsm4(txt) and rid >= 0 and run_len[rid] == 2
                and metas[j][3] == "LDSM" and _ldsm4(texts[j]))):
            return kpace or 5
        if arch == "sm_120a" and ((gm and sig in ("LDGSTS.128", "STS.128")) or (
                metas[i][3] == "LDSM" and _ldsm4(txt) and (
                    gm or (rid >= 0 and run_len[rid] == 2) or metas[j][3] in ("STG", "SHFL")))):
            return 8
        return 4
    return mio_occ


def make_bra_floor(addr_to_idx, addrs, arch, ctrls, fil, first_touch, gnew6,
                   _inloop_any, kern_has_hmma, metas, n, preds, taken_dead, tbl, texts,
                   tgt_addr):
    def bra_floor(i):
        # i + 1 < n: predict_kernel settles the last row before it asks for a slot floor
        if tgt_addr[i] is not None and tgt_addr[i] == addrs[i]:
            return 0
        backward = tgt_addr[i] is not None and tgt_addr[i] <= addrs[i]
        req = 5
        if arch == "sm_120a":
            # a dense MMA among the 5 nearest rows of the last 8 (fillers, BAR, NOP skipped)
            near = [metas[j][3] for j in range(i - 1, max(-1, i - 9), -1)
                    if not fil[j] and metas[j][3] not in ("BAR", "NOP")]
            if any(r in DENSE_MMA for r in near[:5]):
                req = 11
        gap = 0
        done_p = done_u = done_r = False
        for j in range(i - 1, max(-1, i - 26), -1):
            gap += preds[j]
            if gap >= 13:
                break
            if ctrls[j][2] != 7 or ctrls[j][3] != 7:
                continue
            wr = metas[j][1]
            root_j = metas[j][3]
            if not done_p and any(PRED_RE.fullmatch(x) for x in wr):
                done_p = True
                bump_p = 13 - gap
                if not (bump_p <= 6 and backward and first_touch(
                        tgt_addr[i],
                        {x for x in wr if PRED_RE.fullmatch(x)}) == "read"):
                    req = max(req, bump_p)
            if not done_u and root_j not in ("UMOV", "UPRMT") and not (
                    gnew6 and root_j == "VOTEU"):
                uw = {x for x in wr if x.startswith("U")}
                if uw:
                    done_u = True
                    # audit V6: an R2UR's 15 holds on every arch.  An idiom exemption was
                    # falsified by A/B (NVIDIA drains 15 at some idiom-shaped sites), so those
                    # stay over-charged.
                    c = 15 if root_j == "R2UR" else (
                        11 if any(x.startswith("UP") for x in uw) else 12)
                    req = max(req, min(c - gap, 15))
            if not done_r and not root_j.startswith("U"):
                rw_ = {x for x in wr if x.startswith("R")}
                if rw_:
                    done_r = True
                    nums = sorted(int(x[1:]) for x in rw_ if x[1:].isdigit())
                    pair = any(b == a + 1 for a, b in zip(nums, nums[1:]))
                    lim = 2 if pair and arch != "sm_90a" else 1
                    exempt = root_j == "HFMA2" and \
                        _HFMA2_SPLAT_RE.search(texts[j]) is not None
                    if not exempt and root_j == "MOV" and metas[i + 1][3] == "MUFU":
                        cum5 = 0  # post-CALL return idiom
                        for j5 in range(i - 1, max(-1, i - 13), -1):
                            cum5 += preds[j5]
                            if cum5 > 8:
                                break
                            r5 = metas[j5][3]
                            if r5 == "CALL":
                                exempt = True
                                break
                            if r5 in BRANCH_ROOTS or r5 in (
                                    "BSYNC", "BSSY", "RET", "WARPSYNC",
                                    "BAR", "EXIT", "BREAK"):
                                break
                    if not exempt and root_j == "LOP3" and \
                            texts[j].startswith("@") and \
                            ", 0x3c, !PT" in texts[j] and \
                            texts[i].startswith("@"):
                        pj5 = texts[j].split(" ", 1)[0].lstrip("@!")
                        pi5 = texts[i].split(" ", 1)[0].lstrip("@!")
                        if pj5 != pi5 and \
                                first_touch(tgt_addr[i], rw_) == "none":
                            exempt = True  # predicated XOR-swap
                    if not exempt and arch != "sm_90a" and \
                            not texts[i].startswith("@") and \
                            tgt_addr[i] in addr_to_idx and \
                            metas[addr_to_idx[tgt_addr[i]]][3] == "NOP":
                        if metas[i + 1][3] == "MUFU" or (
                                root_j == "FFMA" and
                                taken_dead(tgt_addr[i], rw_)):
                            exempt = True
                    if gap <= lim and req < 6:
                        ft = first_touch(tgt_addr[i], rw_)
                        dec = None
                        rl_ = (tbl.bra_rules or {}).get(arch)
                        if rl_ and metas[i][3] == "BRA":
                            ti_ = addr_to_idx.get(tgt_addr[i])
                            gi_ = GUARD_TXT_RE.match(texts[i])
                            gj_ = GUARD_TXT_RE.match(texts[j])
                            if not (gi_ and gj_):
                                geq = "bn" if gi_ else ("pn" if gj_ else "nn")
                            elif gi_.group(1) != gj_.group(1):
                                geq = "df"
                            else:
                                geq = "eq" if (texts[i][1] == "!") == (
                                    texts[j][1] == "!") else "inv"
                            rlo_ = nums[0] if nums else -1
                            fx = {
                                "prod": root_j, "psig": metas[j][2],
                                "tl": (metas[ti_][3] if ti_ is not None
                                       else ("NOTGT" if tgt_addr[i] is None
                                             else "OUT")),
                                "ft": ft, "back": int(backward),
                                "bguard": int(texts[i].startswith("@")),
                                "pguard": int(texts[j].startswith("@")),
                                "pair": int(pair),
                                "gap": gap,
                                "nroot": metas[i + 1][3],
                                "preuse": 1 if ctrls[j][5] else 0,
                                "yld": ctrls[i][1],
                                "db": _bra_dist_bucket(
                                    (ti_ - i) if ti_ is not None else None),
                                "joff": min(i - j, 3),
                                "nwr": min(len(rw_), 3),
                                "rzone": ("z" if rlo_ < 0 else
                                          "lo" if rlo_ < 16 else
                                          "mid" if rlo_ < 64 else "hi"),
                                "rpar": (rlo_ & 1) if rlo_ >= 0 else -1,
                                "tdead": int(taken_dead(tgt_addr[i], rw_)),
                                "frd": int(bool(rw_ & metas[i + 1][0])),
                                "exempt": int(exempt),
                                "tsig": (metas[ti_][2] if ti_ is not None
                                         else "OUT"),
                                "tl2": (metas[ti_ + 1][3]
                                        if ti_ is not None and ti_ + 1 < n
                                        else "OUT"),
                                "nsig": metas[i + 1][2],
                                "f2r": metas[i + 2][3] if i + 2 < n
                                       else "END",
                                "geq": geq,
                                "prz": int("RZ" in texts[j]),
                                "pcb": int("c[0x" in texts[j]),
                                "pimm": int(", 0x" in texts[j] or
                                            ", -0x" in texts[j]),
                                "pstall": min(preds[j], 7),
                                "khm": int(kern_has_hmma),
                                "hot": int(_inloop_any(i)),
                            }
                            for rr_ in rl_:
                                if all((fx[f_] == v_) == bool(e_)
                                       for f_, v_, e_ in rr_["conds"]):
                                    dec = rr_["dec"]
                                    break
                        if dec == 6 or (dec is None and not exempt and
                                        not (backward and ft == "waw")):
                            req = 6
            if done_p and done_u and done_r:
                break
        return min(req, 15)
    return bra_floor
