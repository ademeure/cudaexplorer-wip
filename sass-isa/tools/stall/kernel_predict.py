"""predict_kernel: the greedy stall walk over one kernel, and the eval harness."""

import argparse
import collections
import os
from itertools import islice
from multiprocessing import get_context

import artifact_io
import floor_shards
import input_identity
import silicon_rules
from analyze_deps import (classify_cached, decode_ctrl, DEFAULT_PIPES, BRANCH_TGT_RE,
                          refine_metas, roles_cached, war_reads)
from mine_floors_strict import full_sig
from stall_knobs import FP64LAWS, NO_REPAIR, SETWAIT2, V3LAWS
from stall_laws import (
    ALU3SRC, BARDB_NEXT6, BRANCH_ROOTS, class_pacing, CTRLISH, DENSE_MMA, DOPS, DOPS_P,
    drain_class, DRAIN_UNI, DRAIN_VEC, F_CLASS, F_CLASS_90, F_CLASS_120, FMA_CLASS,
    FMA_CLASS_120, guard_latency, GUARD_TXT_RE, is_fp64_pipe, is_train_filler, _ldsm4, LDSM_TRAIN,
    MASKSEL_RE, MASKSEL_TAIL_RE, MIO, mma_fullsig, mma_interval, MUFU_DEST_RE,
    MUFU_DS_RE, MUFU_EX2_RE, mufu_func, NEGP_BRA_RE, _pace_tree, PRED_RE, skip_nops,
    STS_SUBWORD_RE, SYNC_ROOTS, SYNCS_RED_RE, TC_ROOTS, TRYALLOC_L, TRYALLOC_L_MAX,
    UEXEC, V3_CTL_RESET, _V3_UALU, XU_ROOTS)
from repair_parts import (
    _fp64_inorder_roots, _reconcile_stall_ledger, _sb_noop_roots, setwait_slots)
from kernel_floors import (
    make_bra_floor, make_bssy_floor, make_dep_earliest, make_exit_residual, make_mio_occ,
    make_path_walks, make_wsync_floor)
from kernel_laws import (
    call_drain, ledger_slot, mma_train, slot_base, v3_before_laws, v3_laws)
import predict_stall      # read at call time: tests patch its names
from stall_rows import issue_floor_key


def predict_kernel(tbl, addrs, texts, his, _pre=None, _reasons_ok=True,
                   cap_short=None):
    # Only the conservative pass owns the ledger (_reasons_ok).  cap_short collects rows
    # whose need passes the yield-1 cap of 11; they ship short unless the caller clears
    # the yield (D166: on sm_103a a clamped ELECT -> @P2 PLOP3 hung the tma_ring copy).
    n = len(addrs)
    arch = tbl.arch
    _rsn = predict_stall._call_state().REASONS and _reasons_ok
    if _rsn:  # the last stall pass wins; the yield pass's ledger stays
        predict_stall._call_state().REASON_LOG.reset_stall(n)
    # _pre: (metas, ctrls, fil), pure in (texts, his), shared with the exact twin
    if _pre is None:
        metas = [classify_cached(t) for t in texts]
        ctrls = [decode_ctrl(h) for h in his]
        fil = [is_train_filler(t_) for t_ in texts]
    else:
        metas, ctrls, fil = _pre
    # the predicate-bank under-report, closed here so the predictor and the pred-floor
    # miner agree
    metas = refine_metas(texts, metas)
    addr_to_idx = {a: i for i, a in enumerate(addrs)}

    def real_from(k, step=1):
        """The first row from k on, stepping by ``step``, that is not a filler."""
        while 0 <= k < n and fil[k]:
            k += step
        return k

    tgt_addr = [None] * n
    for i, t_ in enumerate(texts):
        if metas[i][3] in BRANCH_ROOTS or metas[i][3] in ("CALL", "BSSY", "BREAK"):
            m = BRANCH_TGT_RE.search(t_)
            if m:
                tgt_addr[i] = int(m.group(1), 16)
    targets = {addr_to_idx[a] for a in tgt_addr if a in addr_to_idx}

    tail = n
    while tail > 0 and metas[tail - 1][3] == "NOP":
        tail -= 1

    fsigs = [mma_fullsig(texts[i]) if metas[i][3] in DENSE_MMA else None
             for i in range(n)]

    sw2 = setwait_slots(texts, metas, ctrls, arch) if SETWAIT2 else None

    # Exact-tier evidence floors read the unit's own position word, never the
    # position-blind MAX.
    xf = getattr(tbl, "exact_floors", None)
    roles_x = None if xf is None else [roles_cached(t) for t in texts]
    # D120: the chain tiers take a read's operand position where silicon proved it below
    # the pair floor; the legacy tier keeps the position-blind MAX.
    pb_pairs = silicon_rules.proven_below_pairs(tbl.arch) if (
        xf is not None or getattr(tbl, "pair_floors", None) is not None) \
        else frozenset()
    lowered_on = silicon_rules.dep_lowered_any(tbl.arch)
    # D86: the legacy tier's base edge charges a producer's full-sig RAW floor
    fsx = [full_sig(t_) for t_ in texts] if (
        xf is not None or lowered_on or silicon_rules.raw_prod_any(tbl.arch)) else None

    knew = False
    if arch == "sm_120a" and n:
        nuni = sum(1 for m in metas if m[3].startswith("U"))
        nyld = sum((h >> 45) & 1 for h in his)
        knew = (nuni / n) >= 0.04 and (nyld / n) >= 0.8

    # gnew5: most MUFU writes unscoreboarded (the hw XU interlock generation); ktc: the
    # kernel touches tcgen05/TMEM
    ktc = any(metas[ii][3].startswith(TC_ROOTS) for ii in range(n))
    mufus = [ii for ii in range(n) if metas[ii][3] == "MUFU" and not fil[ii]]
    nm2_ = len(mufus)
    nosb2_ = sum(1 for ii in mufus if ctrls[ii][2] == 7)
    gnew5 = nm2_ >= 2 and nosb2_ >= 0.15 * nm2_
    gen_g = gnew5 or ktc

    # sm_100a: old ptxas scoreboards every MUFU and encodes the XU cadence (8); new ptxas
    # relies on hw XU backpressure (1)
    mold = arch == "sm_100a" and nm2_ > 0 and nosb2_ < 0.15 * nm2_
    gnew = arch == "sm_100a" and nm2_ > 0 and not mold
    gnew6 = arch == "sm_100a" and gnew5

    kern_has_hmma = any(m[3] == "HMMA" for m in metas)
    _fma_cl = FMA_CLASS_120 if arch == "sm_120a" else FMA_CLASS
    _fcl = F_CLASS_90 if arch == "sm_90a" else F_CLASS_120 if arch == "sm_120a" else F_CLASS

    occ_arch = arch in ("sm_103a", "sm_120a")
    in_loop = [False] * n
    run_id = [-1] * n
    run_gm = []
    run_len = []
    if occ_arch:
        loop_iv = [(tgt_addr[i], addrs[i]) for i in range(n)
                   if metas[i][3] in BRANCH_ROOTS and tgt_addr[i] is not None
                   and tgt_addr[i] < addrs[i]]
        in_loop = [any(lo <= a <= hi for lo, hi in loop_iv) for a in addrs]
        i = 0
        while i < n:
            if metas[i][3] in MIO and not fil[i]:
                cur = [i]
                j = real_from(i + 1)
                while j < n and metas[j][3] in MIO:     # fillers never break a run
                    cur.append(j)
                    j = real_from(j + 1)
                rid = len(run_gm)
                for x in cur:
                    run_id[x] = rid
                run_gm.append(any(metas[x][3] == "LDGSTS" for x in cur) and
                              any(metas[x][3] == "LDSM" and _ldsm4(texts[x]) for x in cur))
                run_len.append(len(cur))
                i = j
            else:
                i += 1

    kpace = None
    if arch == "sm_103a" and any(run_gm):
        gm_starts = [i2 for i2 in range(n)
                     if run_id[i2] >= 0 and run_gm[run_id[i2]]]
        best_iv = min((iv for iv in loop_iv
                       if any(iv[0] <= addrs[x] <= iv[1] for x in gm_starts)),
                      key=lambda iv: iv[1] - iv[0], default=None)
        if best_iv is not None:
            i0 = addr_to_idx.get(best_iv[0], 0)
            i1 = addr_to_idx.get(best_iv[1], n - 1)
            nH = body = nMUFU = nps = nss = nrz = 0
            hrun = maxhrun = 0
            for x in range(i0, min(i1 + 1, n)):
                if fil[x]:
                    continue
                rx = metas[x][3]
                body += 1
                if rx != "HMMA":
                    hrun = 0
                    if rx == "MUFU":
                        nMUFU += 1
                    continue
                nH += 1
                hrun += 1
                maxhrun = max(maxhrun, hrun)
                q2 = None
                spell = []
                for kk in range(x + 1, min(n, x + 9)):
                    if fil[kk]:
                        continue
                    if metas[kk][3] == "HMMA":
                        q2 = kk
                        break
                    spell.append(kk)
                if q2 is None or not spell or \
                        any(metas[s][3] != "LDSM" for s in spell):
                    continue
                if len(spell) == 1:
                    nss += 1
                    p2 = real_from(x - 1, -1)
                    if p2 >= 0 and metas[p2][3] == "LDSM" and \
                            texts[x].rstrip().endswith("RZ") and \
                            texts[q2].rstrip().endswith("RZ"):
                        nrz += 1
                elif len(spell) == 2:
                    nps += 1
            kpace = _pace_tree(nH, body, nMUFU, nps, nss, nrz, maxhrun)

    preds = [1] * n
    t = 0
    times = [0] * n
    _ila = [None]

    def _inloop_any(i_):
        if _ila[0] is None:
            arr = [False] * n
            for x in range(n):
                if metas[x][3] in BRANCH_ROOTS and tgt_addr[x] is not None \
                        and tgt_addr[x] < addrs[x]:
                    ilo = addr_to_idx.get(tgt_addr[x])
                    if ilo is not None:
                        for y in range(ilo, x + 1):
                            arr[y] = True
            _ila[0] = arr
        return _ila[0][i_]

    def _alloc_need(x):
        """law-val D2: the earliest issue of USETMAXREG.TRY_ALLOC behind row x's NOP:
        TRYALLOC_L after every unscoreboarded write back to the last transfer.  An RF
        resize racing an in-flight write is silent corruption, so in every mode a
        writer the table does not list takes TRYALLOC_L_MAX (stall review F3)."""
        need = None
        for j2 in range(x, max(-1, x - 24), -1):
            rj2 = metas[j2][3]
            if metas[j2][4] or rj2 in BRANCH_ROOTS or rj2 in (
                    "CALL", "RET", "BAR", "BSYNC", "WARPSYNC"):
                break
            if ctrls[j2][2] == 7 and metas[j2][1] and rj2 != "USETMAXREG":
                v = times[j2] + TRYALLOC_L.get(rj2, TRYALLOC_L_MAX)
                need = v if need is None or v > need else need
        return need
    last_root_t = {}
    last_w = {}
    last_r = {}
    bar_gen = [0] * 6
    waited_gen = [0] * 6
    bar_set_t = [-100] * 6
    bar_set_src = [None] * 6  # the root that last set each write barrier
    bar_set_grd = [False] * 6  # whether that setter was guarded: then its wait covers
    #                            no other op (B2)
    bar_set_sig = [None] * 6  # the setter's sig
    # XU completes in order: a wait on a later MUFU's barrier retires earlier
    # unscoreboarded MUFU writes
    mufu_done = [-100]

    fp64_roots = _fp64_inorder_roots(arch)
    fp64_done = [-100]
    sb_nosb = _sb_noop_roots(arch)
    wide_busy = -100
    last_fp64_t = -100
    last_dop_t = -100  # the last sm_100a D-op issue (FP64 law batch)
    last_ldc_t = -100        # last LDC, reset at control flow ('ldc8'/'bar8')
    last_s2ur_t = -100       # last S2UR, same reset ('bar8')
    last_ualu_t = -100       # last U-ALU UR writer, any producer ('ubr12')
    last_uprlea_t = -100     # last UPRMT/ULEA UR writer ('ubr12' uncond arm)
    last_r2ur = (-100, "")   # (t, text) of last R2UR ('r2urbra'/'r2sync15')
    last_vsel_t = -100       # last LOP3/SEL/IMAD R-writer ('w7')
    v3_ucga = V3LAWS and any("UCGABAR" in t for t in texts)  # 'ucga2'
    last_mio_t = -100
    last_mufu = None  # (time, func)
    last_xu_t = -100
    last_xu32 = {}  # XU root -> last issue time (32-bit ops only)
    last_bssy_t = -100
    last_mma = {}  # root -> (time, frozenset reads)
    # stall trains: (target_time, q_idx, setter_i, backload, edge_drain)
    pending_tgt = None





    _cs = predict_stall._call_state()
    fp64_throttle = arch in ("sm_103a", "sm_120a") and not (_cs.EXACT_BASE or _cs.NO_FP64_THROTTLE)

    def pipe_ready(q, T):
        """``T`` raised to row q's FP64-throttle and dense-MMA issue intervals at time t."""
        qroot = metas[q][3]
        if fp64_throttle and is_fp64_pipe(metas[q][2], qroot) and last_fp64_t > t - 64:
            T = max(T, last_fp64_t + 64)
        if qroot in DENSE_MMA and qroot in last_mma:
            T = max(T, last_mma[qroot][0] + mma_interval(arch, qroot, fsigs[q]))
        return T

    dep_earliest = make_dep_earliest(arch, bar_set_grd, bar_set_src, bar_set_t, ctrls,
                                     fp64_done, fp64_roots, fsx, gnew6, last_r, last_w,
                                     lowered_on, metas, mufu_done, n, pb_pairs, roles_x,
                                     sb_nosb, tbl, texts, waited_gen, xf)
    first_touch, taken_dead = make_path_walks(addr_to_idx, metas, n, texts, tgt_addr)
    exit_residual = make_exit_residual(addr_to_idx, arch, fsx, last_w, metas, n, texts,
                                       tgt_addr, xf)
    bssy_floor = make_bssy_floor(arch, ctrls, metas, preds, texts)
    wsync_floor = make_wsync_floor(ctrls, metas, preds)
    mio_occ = make_mio_occ(arch, ctrls, in_loop, kpace, metas, n, occ_arch, real_from,
                           run_gm, run_id, run_len, texts)
    bra_floor = make_bra_floor(addr_to_idx, addrs, arch, ctrls, fil, first_touch,
                               gnew6, _inloop_any, kern_has_hmma, metas, n, preds,
                               taken_dead, tbl, texts, tgt_addr)

    _t2ib = {}  # base-timeline issue time -> index (reasons: the exact producer)
    _ifp = silicon_rules.issue_floor_producers(arch)
    _ift = {k: silicon_rules.issue_floors(arch, k) for k in _ifp}
    _act_if = {}
    # D97: the rows that pay every active floor in full
    from verify_schedule import ISSUE_FLOOR_BREAKS as _if_breaks

    for i in range(n):
        times[i] = t
        if _rsn:
            # stall-0 slots share an issue time; the first writer is the producer
            _t2ib.setdefault(t, i)
        reads, writes, sk, root, barrier = metas[i]
        _stall, yld, wrtdb, readb, watdb, _reuse = ctrls[i]

        # post-CALL: the callee's execution absorbs every in-flight latency
        if i > 0 and metas[i - 1][3] == "CALL":
            last_w.clear()
            last_r.clear()
            last_dop_t = last_ldc_t = last_s2ur_t = -100
            last_ualu_t = last_uprlea_t = last_vsel_t = -100
            last_r2ur = (-100, "")

        if watdb:
            for b in range(6):
                if watdb & (1 << b):
                    waited_gen[b] = bar_gen[b]
                    if bar_set_grd[b]:
                        pass  # a guarded setter covers nothing else
                    elif bar_set_src[b] == "MUFU":
                        mufu_done[0] = max(mufu_done[0], bar_set_t[b])
                    elif bar_set_src[b] in fp64_roots:
                        fp64_done[0] = max(fp64_done[0], bar_set_t[b])
        if wrtdb != 7:
            bar_gen[wrtdb] += 1
            if root != "USETMAXREG":
                bar_set_t[wrtdb] = t
                bar_set_src[wrtdb] = root
                bar_set_sig[wrtdb] = sk
                bar_set_grd[wrtdb] = texts[i].lstrip().startswith("@")
        if readb != 7:
            bar_gen[readb] += 1
            if root != "USETMAXREG":
                bar_set_t[readb] = t
                if readb != wrtdb:
                    bar_set_src[readb] = None  # a read barrier: no result cover

        fill_i = fil[i]
        if not fill_i:
            last_root_t[root] = t  # fillers never dispatch
            if root == "MUFU":
                last_mufu = (t, mufu_func(texts[i]))
            elif root == "BSSY":
                last_bssy_t = t
            if root in XU_ROOTS:
                last_xu_t = t
                if "64" not in sk:
                    last_xu32[root] = t  # 64-bit converts are fp64-pipe
        if root in MIO and not fill_i:
            last_mio_t = t
        if V3LAWS and not fill_i:
            if root == "LDC":
                last_ldc_t = t
            elif root == "S2UR":
                last_s2ur_t = t
            elif root in V3_CTL_RESET or root in ("BSSY", "BAR"):
                last_ldc_t = last_s2ur_t = -100
            if root in _V3_UALU and any(
                    x.startswith("UR") and x != "URZ" for x in writes):
                last_ualu_t = t
                if root in ("UPRMT", "ULEA"):
                    last_uprlea_t = t
            if root == "R2UR":
                # raw text: sig_key drops .FILL ('r2sync15')
                last_r2ur = (t, texts[i])
            elif root in ("LOP3", "SEL", "IMAD") and any(
                    x[0] == "R" and x[1:].isdigit() for x in writes):
                last_vsel_t = t
        if arch == "sm_100a" and root in DOPS and not fill_i:
            last_dop_t = t
        if root == "IMAD" and ("WIDE" in sk or "HI" in sk):
            wide_busy = t + 4
        if fp64_throttle and is_fp64_pipe(sk, root):
            last_fp64_t = t
        mma_floor = 1
        if root in DENSE_MMA:
            mma_floor, pending_tgt = mma_train(arch, ctrls, fil, _fma_cl, fsigs, i,
                                                in_loop, last_mma, last_mufu, last_w,
                                                metas, mma_floor, n, pending_tgt,
                                                reads, root, t, tbl, texts, writes)

        wr_nums = {int(x[1:]) for x in writes if x[0] == "R" and x[1:].isdigit()}
        for r in writes:
            # a pair write's high half lands at the second pump
            hi_half = r[0] == "R" and r[1:].isdigit() and \
                (int(r[1:]) - 1) in wr_nums
            last_w[r] = (t, sk, wrtdb,
                         bar_gen[wrtdb] if wrtdb != 7 else 0, hi_half, i)
        for r in war_reads(reads):      # D58: not the bank read
            last_r[r] = (t, sk, readb, i)

        cap = 11 if yld == 1 else 15
        if _ifp:  # this row's issue floor goes live; a flow break pays it at once (D97)
            _pk = issue_floor_key(texts[i], root, _ifp)
            if _pk is not None:
                _act_if[_pk] = (i, t)
        # the exact-tier block-exit residual; never-taken fillers (@!PT) excluded
        exits = xf is not None and not fill_i and (
            root == "RET" or (root in BRANCH_ROOTS and tgt_addr[i] != addrs[i]))

        if i + 1 >= n:
            _pv = 0 if (root == "NOP" and i >= tail) else \
                tbl.base_gap(sk, root)
            if exits and _pv > 0:
                _pv = exit_residual(i, t, _pv)
            # D97: a flow break on the last row pays every active floor, its own too
            if _ifp and root in _if_breaks:
                for _k, (_pi, _pt) in _act_if.items():
                    _pv = max(_pv, _pt + _ift[_k].brk - t)
            if cap_short is not None and yld == 1 and _pv > cap:
                cap_short.add(i)
            preds[i] = min(_pv, cap)
            break

        nreads, nwrites, nsk, nroot, nbarrier = metas[i + 1]
        _ns, _ny, _nw, _nr, nwatdb, _nre = ctrls[i + 1]

        base = slot_base(addr_to_idx, arch, bra_floor, bssy_floor, cap, ctrls, dep_earliest,
                         fil, fp64_throttle, gen_g, i, last_w, metas, mma_floor, n, nroot,
                         pipe_ready, preds, root, sk, t, tail, targets, tbl, texts, tgt_addr,
                         wsync_floor, yld)
        if exits:
            base = exit_residual(i, t, base)
        cand = t + min(base, cap) if root == "NOP" else t + base
        _lp_pre = cand   # reasons: the base / branch convention, before the pre-dep laws

        # sm_103a: a filler between the loop-trailing HMMA and the branch carries the
        # deferred MMA interval
        if arch == "sm_103a" and fill_i and last_root_t.get("HMMA") == t - 1:
            qf2 = real_from(i + 1)
            if qf2 < n and metas[qf2][3] in BRANCH_ROOTS:
                cand = max(cand, t + 8)

        # sm_103a: ptxas parks the HMMA interval slack on an LDSM at HMMA+1 unless the
        # span to the next HMMA is saturated or the LDSM feeds the far double-buffer half
        if arch == "sm_103a" and root == "LDSM" and not fill_i and i > 0 and \
                in_loop[i] and \
                metas[i - 1][3] == "HMMA" and t - times[i - 1] == 1:
            dnh = feed = nh_ = 0
            for j in range(i + 1, min(n, i + 64)):
                if metas[j][3] == "HMMA":
                    nh_ += 1
                    if dnh == 0:
                        dnh = j - i
                    if writes & metas[j][0]:
                        feed = nh_
                        break
                    if nh_ >= 8:
                        break
                elif writes & metas[j][1]:
                    break  # the dest is overwritten before it is consumed
            arm = nroot == "F2FP" or (ctrls[i - 1][5] != 0 and (
                nroot in ("FMUL", "FADD", "FFMA", "FSETP", "PRMT") or
                (0 < dnh < 5 and nroot in ("HSET2", "IADD3", "ISETP"))))
            if arm:
                hb = 0
                a = i - 1
                while a > 0 and hb < 10 and (i - 1) - a < 160:
                    pr = metas[a - 1][3]
                    if pr not in LDSM_TRAIN and not fil[a - 1]:
                        break
                    if pr == "HMMA":
                        hb += 1
                    a -= 1
                suppress = ((dnh == 7 and (feed != 5 or hb < 10)) or
                            (5 <= dnh and feed in (4, 6, 8)) or
                            (dnh >= 8 and feed == 5) or
                            (dnh >= 9 and feed == 7 and wrtdb == 7))
                if not suppress:
                    cand = max(cand, t + 2)

        # pre-BSYNC drain: in-flight unscoreboarded writes retire before reconvergence
        if root not in ("NOP", "BSSY", "ENDCOLLECTIVE") and not fill_i and (nroot == "BSYNC" or (
                nroot == "NOP" and i + 2 < n and metas[i + 2][3] == "BSYNC")):
            drb = drain_class(root, wrtdb, readb)
            fl = 0
            if drb == DRAIN_VEC or (drb == DRAIN_UNI and arch == "sm_90a"):
                if yld == 1:
                    fl = 2
                elif any(PRED_RE.fullmatch(x) for x in writes):
                    fl = 13  # predicate resolution before reconvergence
                else:
                    # sm_90a: the 13-gap to the last unscoreboarded P writer
                    fl = max(drb, wsync_floor(i)) if arch == "sm_90a" else drb
            elif drb == 2:
                if arch == "sm_90a" and yld == 0 and wrtdb == 7 and \
                        readb == 7 and any(PRED_RE.fullmatch(x)
                                           for x in writes):
                    fl = 13  # PLOP3-style pure predicate writers
                elif root == "ST" and arch in ("sm_100a", "sm_103a") and \
                        (wrtdb != 7 or readb != 7):
                    fl = 3 if ("64" in sk or "128" in sk) else 4
                elif root == "STG":
                    for r_ in reads:
                        lw_ = last_w.get(r_)
                        if lw_ and lw_[2] == 7 and \
                                lw_[1].split(".", 1)[0] in ("LEA", "IADD3"):
                            g_ = t - lw_[0]
                            if 5 <= g_ <= 7:
                                fl = max(fl, 9 - g_)
            # 1763/1763 adjacent sites at 11
            if "bsync" in FP64LAWS and arch == "sm_100a" and \
                    t - last_dop_t < 11:
                fl = max(fl, 11 - (t - last_dop_t))
            if fl:
                cand = max(cand, t + min(fl, cap))

        # Throughput constraints are conventions: not for control flow, and none around
        # fillers, which never dispatch.
        fill_n = fil[i + 1]
        ip = tbl.issue_pair.get(f"{root}|{nroot}")
        if gnew5 and arch != "sm_120a" and ip is None and \
                root in UEXEC and nroot in UEXEC:
            # the uniform pipe is half-rate except on sm_120a (audit V12: 702/908 at 1)
            ip = 2
        if gnew5 and root in UEXEC and not fill_i and not fill_n:
            shared = [r for r in (reads & nreads) if r.startswith("UR")]
            if shared and (nroot.startswith("U") or nroot == "SYNCS"):
                cand = max(cand, t + 2)  # the uniform RF read-port hazard
            # UIMAD's UR read port reaches a vector IMAD sharing a UR source (97/97 val2 +
            # 162/162 trainB; not .WIDE or other arches)
            if shared and arch == "sm_100a" and root == "UIMAD" and "WIDE" not in sk \
                    and yld == 1 and nroot == "IMAD":
                cand = max(cand, t + 2)
            # same-UR read port: sm_100a new generation only (audit V13)
            if arch == "sm_100a" and not nroot.startswith("U") and \
                    nroot not in ("R2UR", "S2UR") and any(r not in writes for r in shared):
                cand = max(cand, t + 2)
        if mold and root == "MUFU" and nroot == "MUFU":
            ip = 8  # old-generation scheduler: the XU cadence encoded statically
        if ip is not None and root == "I2F" and nroot == "MUFU" and \
                arch == "sm_103a" and "64" in sk:
            ip = None  # 64-bit converts run on the fp64 pipe, not XU
        if ip is None and ((root == "BREV" and nroot == "FLO" and
                            arch in ("sm_90a", "sm_100a", "sm_103a")) or
                           (root == "FLO" and nroot == "POPC" and
                            arch in ("sm_90a", "sm_100a"))):
            ip = 8
        ip = class_pacing(arch, root, nroot, ip)
        # adjacent independent D-ops >= 2 (audit V4); on 103a/120a the 64cy throttle rules
        if "iss" in FP64LAWS and arch in ("sm_100a", "sm_90a") \
                and root in DOPS_P \
                and nroot in DOPS_P and not fill_i and not fill_n:
            cand = max(cand, t + 2)
        if ip is not None and root not in MIO and root != "ENDCOLLECTIVE" and \
                nroot not in CTRLISH and not fill_i and not fill_n:
            cand = max(cand, t + ip)
        lr_t = last_root_t.get(nroot)
        si = tbl.self_interval.get(nroot)
        if mold and nroot == "MUFU":
            si = 8
        if nroot == "MUFU" and arch == "sm_103a" and si is not None and \
                last_mufu is not None:
            nf = mufu_func(texts[i + 1])
            lf = last_mufu[1]
            if nf == lf and nf in ("EX2", "TANH") and kern_has_hmma and in_loop[i + 1]:
                si = 10
            elif nf == lf == "EX2":
                si = 4
            else:
                si = 8
                if nf == lf == "TANH":
                    a = i + 1
                    while a > 0 and (i + 1) - a < 64 and \
                            metas[a - 1][3] == "MUFU":
                        a -= 1
                    b = i + 1
                    while b + 1 < n and b - (i + 1) < 64 and \
                            metas[b + 1][3] == "MUFU":
                        b += 1
                    for x in range(a, b + 1):
                        dm = MUFU_DEST_RE.search(texts[x])
                        if dm and int(dm.group(1)) >= 128:
                            si = 10
                            break
        if lr_t is not None and si is not None and nroot not in MIO and \
                nroot not in CTRLISH and not fill_i and not fill_n:
            cand = max(cand, lr_t + si)

        # old-generation kernels pace the whole XU class at 8, through math and BSSY
        if mold and nroot in XU_ROOTS and not fill_i and not fill_n and \
                (root not in CTRLISH or root == "BSSY"):
            cand = max(cand, last_xu_t + 8)
        # sm_103a: XU pacing holds through the MUFU.RCP division idiom's math
        if arch == "sm_103a" and not fill_i and not fill_n and \
                root not in CTRLISH:
            if nroot == "MUFU" and root != "MUFU" and "I2F" in last_xu32:
                cand = max(cand, last_xu32["I2F"] + 8)
            if nroot == "F2I" and "64" not in nsk and root != "MUFU" and \
                    "MUFU" in last_xu32:
                cand = max(cand, last_xu32["MUFU"] + 8)
        # sm_100a MUFU.RCP fixup: F2I of a VIADD of the result keeps the XU cadence
        if arch == "sm_100a" and root == "VIADD" and \
                nroot in ("F2I", "F2IP") and (writes & nreads) and \
                last_mufu is not None:
            cand = max(cand, last_mufu[0] + 8)
        if gnew and root == "UIADD3" and not fill_i and not fill_n and (
                nroot == "UTMACCTL" or
                (nroot in ("UTCHMMA", "VOTEU") and yld == 0)):
            cand = max(cand, t + 2)
        # train-B 1200/1200
        if gnew and root == "IMAD" and nroot == "DEPBAR" and not fill_i:
            cand = max(cand, t + 2)

        if root == "R2P" and nroot == "R2UR":
            cand = max(cand, t + (13 if yld == 0 else 2))
        # kernel-prologue idiom (audit V17: ~70-95% mode-7 precision)
        if i < 6 and (
                (root == "S2R" and nroot == "S2UR") or
                (root == "LDCU" and nroot == "LDC")):
            cand = max(cand, t + 7)
        if FP64LAWS and arch in ("sm_100a", "sm_90a") and not fill_i:
            # audit V5: 8/8 on sm_90a
            if "r2ur" in FP64LAWS and root == "R2UR" and \
                    nroot in SYNC_ROOTS:
                cand = max(cand, t + 15)
            if "ucga" in FP64LAWS and root == "UCGABAR_ARV" and \
                    nroot == "UCGABAR_WAIT":
                cand = max(cand, t + 6)
        if FP64LAWS and not fill_i:
            # the CGA cta-id read drains 8 before BAR, through pad NOPs (audit V3: 100%)
            if "s2ur" in FP64LAWS and root == "S2UR" and \
                    "SR_CgaCtaId" in texts[i]:
                qs = skip_nops(metas, i + 1)
                if qs < n and metas[qs][3] == "BAR":
                    cand = max(cand, t + 8)

        if V3LAWS and not fill_i:
            cand = v3_laws(addrs, arch, cand, fil, fill_n, fsigs, i, last_r2ur,
                            last_ualu_t, last_uprlea_t, last_vsel_t, last_w, metas, n,
                            nroot, reads, root, sk, t, texts, times, v3_ucga, writes)

        if V3LAWS and not fill_n and i + 1 < n:
            cand = v3_before_laws(arch, cand, i, last_ldc_t, last_r2ur, last_s2ur_t,
                                   last_w, metas, n, nroot, root, t, texts, times, yld)

        if nroot in MIO and not fill_n:
            cand = max(cand, last_mio_t + 4)
        if root in MIO and not fill_i:
            j = real_from(i + 1)
            if j < n and metas[j][3] in MIO:
                cand = max(cand, t + mio_occ(i, j))
            elif (metas[i + 1][3] in SYNC_ROOTS or
                  (i + 2 < n and metas[i + 2][3] in SYNC_ROOTS)):
                cand = max(cand, t + (4 if (gen_g and root == "LDGSTS")
                                      else 2))

        if nroot == "BRA" and texts[i + 1].startswith("@"):
            cand = max(cand, last_bssy_t + 4)

        # Scoreboard-allocation floor: a yield-less issuer before a barrier-allocating
        # successor stalls >= 3, clamped by NVIDIA's clean minimum (alloc_floors).  Without
        # the clamp the yield model kept y=0: 42% of exact_safe's over-stall.
        _alloc_t = None
        if yld == 0 and (_nw != 7 or _nr != 7) and root not in CTRLISH and \
                root not in MIO:
            _fl3 = 2 if gen_g else 3
            if gnew6 and nroot == "STAS":
                _fl3 = 5
            elif nroot == "LDL" or (nroot == "MUFU" and arch in ("sm_103a", "sm_120a")) or (
                    arch == "sm_120a" and nroot in ("LDSM", "LDCU", "LD")):
                _fl3 = 2  # a MUFU: the XU cadence law owns the slot
            elif arch == "sm_120a" and nroot == "LDG":
                _b3 = _nw if _nw != 7 else _nr
                if waited_gen[_b3] != bar_gen[_b3]:
                    _fl3 = 2  # the allocated index is still outstanding
            else:
                _af = silicon_rules.alloc_floor(arch, root, nroot, predict_stall._call_state().CEILING)
                if _af is not None and _af < _fl3:
                    _fl3 = _af
            _alloc_t = t + _fl3
            cand = max(cand, t + _fl3)

        # tcgen05: the deps of the op after a DEPBAR front-load onto the slot before it
        if gen_g and nroot == "UVIRTCOUNT" and not fill_i:
            cand = max(cand, t + 5)
        if gen_g and nroot == "DEPBAR" and i + 2 < n and \
                root != "NOP" and not fill_i:
            Tq3 = dep_earliest(i + 2, 0, with_guard=False)
            want3 = Tq3 - t - 4
            if want3 > 1:
                cand = max(cand, t + min(want3, cap))

        # barrier set -> wait visibility (2 cycles, universal)
        if nwatdb:
            # D4: I2F -> waiting MUFU >= 8 even though the wait orders them (0/13,149 below)
            d4 = nroot == "MUFU" and not gnew5 and \
                arch in ("sm_100a", "sm_103a", "sm_90a")
            for b in range(6):
                if nwatdb & (1 << b):
                    cand = max(cand, bar_set_t[b] + 2)
                    if d4 and bar_set_src[b] == "I2F" and not (
                            arch == "sm_103a" and "U64" in (bar_set_sig[b] or "")):
                        cand = max(cand, bar_set_t[b] + 8)

        # a NANOSLEEP waiting on a dual-barrier TRYWAIT's predicate sees the set at 3
        # (12104/12119 held-out; audit V11: not sm_90a)
        if arch != "sm_90a" and \
                nwatdb and root in ("SYNCS", "USYNCS") and \
                nroot == "NANOSLEEP" and \
                wrtdb != 7 and (nwatdb >> wrtdb) & 1 and readb != 7 and \
                watdb == 0 and "TRYWAIT" in texts[i]:
            cand = max(cand, t + 3)

        if root == "STS":
            _waited = nwatdb and (
                (wrtdb != 7 and (nwatdb >> wrtdb) & 1) or
                (readb != 7 and (nwatdb >> readb) & 1))
            if (nroot == "CALL" and _waited) or (
                    readb != 7 and STS_SUBWORD_RE.search(texts[i]) and (
                        nroot == "WARPSYNC" or (nroot == "LDC" and _waited))):
                cand = max(cand, t + 3)

        # persistent-kernel epilogue tail (audit V10: sm_100a only)
        if arch == "sm_100a" and \
                root == "SYNCS" and wrtdb == 7 and readb == 7 and \
                watdb == 0 and \
                "ARRIVE" in texts[i] and ".RED" in texts[i]:
            _jp = real_from(i - 1, -1)
            if _jp >= 0 and ctrls[_jp][1] == 0 and (
                    (metas[_jp][3] == "USEL" and preds[_jp] >= 7) or
                    (metas[_jp][3] == "R2UR" and preds[_jp] >= 4)):
                cand = max(cand, t + 5)

        # A double-pumped IMAD blocks the FMA pipe 4 cycles (_fcl: the arch's F_CLASS).
        if nroot in _fcl or (nroot == "IMAD" and ("WIDE" in nsk or "HI" in nsk)):
            cand = max(cand, wide_busy)
        if arch == "sm_120a" and sk == "IADD.64" and nroot in ALU3SRC:
            cand = max(cand, t + 3)

        cand = pipe_ready(i + 1, cand)
        if arch == "sm_120a" and nroot not in DENSE_MMA and _nw == 7 and \
                not nroot.startswith(("LD", "ST")):
            for mroot, (mt, mreads) in last_mma.items():
                if t - mt < 8 and (nwrites & mreads):
                    cand = max(cand, mt + 8)
        if root == "DMMA" and nroot.startswith(("LD", "ST")) and (nwrites & reads):
            cand = max(cand, t + 2)
        if root == "HGMMA" and nroot == "WARPGROUP":
            cand = max(cand, t + 3)

        # guard slack is never charged to convention slots
        conv_slot = root in SYNC_ROOTS or root in (
            "EXIT", "RET", "CALL", "BSSY", "BAR", "BPT")
        _dep_pre = cand  # before register deps (issue / convention)
        _dep_sink = [] if _rsn else None
        cand = dep_earliest(i + 1, cand, with_guard=not conv_slot,
                            sink=_dep_sink)
        if sw2 is not None and sw2[i]:
            cand = max(cand, t + 2)
        _lp_post = cand  # reasons: after register deps, before the post-dep laws

        # front-load through filler runs: the slot before a run takes the guard residual
        # and the dep residual less 1 per filler
        if fill_n and not fill_i and root != "NOP" and pending_tgt is None:
            qf = real_from(i + 1)
            if qf < n:
                Tq0 = dep_earliest(qf, 0, with_guard=False)
                Tq = pipe_ready(qf, Tq0)
                want = Tq - t - (qf - i - 1)
                if Tq > Tq0 and want > cap:  # a pipe interval set Tq (throttled)
                    pending_tgt = (Tq, qf, i, False, False)
                gm2 = GUARD_TXT_RE.match(texts[qf])
                lw2 = last_w.get(gm2.group(1)) if gm2 else None
                if lw2 is not None and lw2[2] == 7:
                    gl2 = guard_latency(arch, lw2[1])
                    if gl2 is not None:
                        want = max(want, lw2[0] + gl2 - t)
                if want > 1:
                    if cap_short is not None and yld == 1 and \
                            want > cap and pending_tgt is None:
                        cap_short.add(i)  # D166: no later slot pays it
                    cand = max(cand, t + min(want, cap))

        cand = call_drain(arch, cand, cap, cap_short, ctrls, fil, gen_g, i, knew,
                           metas, n, nroot, readb, root, t, targets, texts, times,
                           writes, wrtdb, wsync_floor, yld)

        # unscoreboarded writers inside an ENDCOLLECTIVE region drain before the BSYNC
        if root == "ENDCOLLECTIVE" and nroot == "BSYNC":
            tws = next((times[j] for j in range(i - 1, max(-1, i - 40), -1)
                        if metas[j][3] == "WARPSYNC"), None)
            if tws is not None:
                for r_, lw_ in last_w.items():
                    if lw_[2] != 7 or lw_[0] < tws or lw_[0] + 13 <= t:
                        continue
                    cc = 13 if (r_[0] == "P" or r_.startswith("UP")) else (
                        12 if r_[0] == "U" else 7)
                    cand = max(cand, lw_[0] + cc)

        # each train slot keeps its natural stall until the rest can no longer absorb
        # the deficit
        if pending_tgt is not None:
            tgt_time, q_idx, set_i, backload, edge_drain = pending_tgt
            if i + 1 > q_idx or t >= tgt_time:
                pending_tgt = None
            elif edge_drain and root == "BAR":
                pass  # BAR keeps its convention inside edge-drain trains
            elif i == set_i and not fill_n:
                pass  # an anchor followed by a real op keeps its natural stall
            else:
                rem = q_idx - (i + 1)
                # the rest absorb up to 11 each: a back-loaded slot takes what they cannot,
                # a front-loaded one all but 1 per remaining slot
                want = tgt_time - t - (11 * rem if backload else rem)
                if tgt_time - t - 11 * rem > 0 and want > base:
                    cand = max(cand, t + max(1, min(want, cap)))

        # FlashInfer mask-train tail SEL (3729/3729 + 2962/2962, zero below); relaxing
        # either trigger term admits contradictions
        if gnew and root == "SEL" and MASKSEL_TAIL_RE.match(texts[i]):
            grp = sum(1 for j2 in range(max(0, i - 9), i)
                      if MASKSEL_RE.match(texts[j2]))
            if grp >= 7:
                j2 = next((j for j in range(i - 1, max(-1, i - 12), -1) if "P0" in metas[j][1]), None)
                if j2 == i - 7:
                    cand = max(cand, t + 7)


        if root == "BAR" and "DEFER_BLOCKING" in texts[i] and \
                nroot in BARDB_NEXT6:
            cand = max(cand, t + 6)



        if _ifp:
            # D97: this walk is linear, so after a terminator or BSYNC the next executed
            # word is unknown and every active floor is paid here.  A leader's
            # fall-through carries on: every jump to it paid at its jump.
            _bnd = root in _if_breaks
            for _k, (_pi, _pt) in list(_act_if.items()):
                if t - _pt >= _ift[_k].max:
                    del _act_if[_k]
                    continue
                _bf = _ift[_k].floor_for(nroot)
                if _bf and cand < _pt + _bf:
                    cand = _pt + _bf
                if _bnd:
                    if cand < _pt + _ift[_k].brk:
                        cand = _pt + _ift[_k].brk
                    del _act_if[_k]
        # 3,314/3,314 in the 12.9.90 / tcgen05 generation; ptxas 13.3 differs
        if gen_g and root == "STS" and ".U8" in texts[i] and \
                texts[i].startswith("@"):
            cand = max(cand, t + 3)

        if root == "ELECT" and yld == 0 and i > 0 and \
                metas[i - 1][3] == "BRA" and \
                nroot not in ("PLOP3", "ISETP", "SEL"):
            cand = max(cand, t + 13)
        # D2 (99.92% slot-exact over 4,835 windows): every unscoreboarded write in the
        # [X][NOP][ALLOC] window needs issue(ALLOC) - issue(P) >= L(class), charged on X
        if i + 2 < n and metas[i + 2][3] == "USETMAXREG" and \
                "TRY_ALLOC" in texts[i + 2] and nroot in ("NOP", "WARPSYNC"):
            need_ = _alloc_need(i)
            if need_ is not None:
                cand = max(cand, need_ - (9 if nroot == "WARPSYNC" else 8))

        if root in ("NOP", "WARPSYNC") and nroot == "USETMAXREG":
            cand = max(cand, t + (9 if root == "WARPSYNC" else 8))
            if i and "TRY_ALLOC" in texts[i + 1]:
                # what X's stall field could not hold (26 - 8 > 15) the NOP pays
                need_ = _alloc_need(i - 1)
                if need_ is not None:
                    cand = max(cand, need_)

        # 284/284 + 198/198 (audit V9: sm_100a only)
        if arch == "sm_100a" and \
                root == "MUFU" and i >= 2 and ctrls[i][3] != 7 and \
                MUFU_EX2_RE.match(texts[i]) and metas[i - 1][3] == "MUFU" and \
                metas[i - 2][3] == "FFMA" and (metas[i - 2][1] & reads):
            pm_ = MUFU_DS_RE.match(texts[i - 1])
            if pm_ and pm_.group(1) != pm_.group(2):
                cand = max(cand, t + 3)

        _cand_final = cand  # reasons: before the stall override / clamp
        _override = None  # reasons: set when a convention overrides the stall
        stall = int(cand - t)
        if cap_short is not None and yld == 1 and stall > cap:
            cap_short.add(i)
        stall = max(0, min(cap, stall))
        if root == "USETMAXREG":
            stall = 0 if "DEALLOC" in texts[i] else 2
            _override = ("USETMAXREG.DEALLOC convention (stall 0)" if stall == 0
                         else "USETMAXREG.ALLOC convention (stall 2)")
        if gnew6 and root == "MEMBAR" and metas[i + 1][3] == "MEMBAR":
            stall = 0
            _override = "back-to-back MEMBAR convention (stall 0)"
        # 124/124 + 368/370; the next-gate excludes successors that pace at 2
        if gnew and root == "SYNCS" and yld == 1 and wrtdb == 7 and readb == 7 and \
                watdb == 0 and SYNCS_RED_RE.match(texts[i]):
            # the three nearest real roots before the SYNCS
            pv = list(islice((metas[j2][3] for j2 in range(i - 1, -1, -1) if not fil[j2]), 3))
            if pv == ["UPRMT", "USEL", "UISETP"]:
                q2 = real_from(i + 1)
                if q2 < n and metas[q2][3] != "USEL" and not (
                        metas[q2][3] == "BRA" and not texts[q2].startswith("@")):
                    stall = 3
                    _override = "SYNCS.RED uniform-epilogue convention (stall 3)"
        # 28/28 + 10/10.  Conservative only: the 13.3 corpus emits 1/2/5 there and gnew
        # cannot separate the generations.
        if tbl.conservative and gnew and root == "SYNCS" and readb != 7 and wrtdb == 7 and \
                watdb == 0 and i >= 2 and metas[i - 1][3] == "SEL" and \
                metas[i - 2][3] == "PRMT" and SYNCS_RED_RE.match(texts[i]):
            stall = max(stall, 7)
        if tbl.bump:
            stall = min(cap, stall + tbl.bump.get(f"{root}|{stall}", 0))
        if sw2 is not None and sw2[i] and stall < 2:
            stall = 2  # a convention or bump lowered it: keep the floor
        preds[i] = stall
        t = t + stall

        if _rsn:
            ledger_slot(_alloc_t, arch, _cand_final, _dep_pre, _dep_sink,
                         fp64_throttle, i, last_fp64_t, _lp_post, _lp_pre, metas,
                         nroot, _override, root, sk, stall, sw2, _t2ib, targets, tbl,
                         texts, times)

    pe = None
    if tbl.conservative:
        # The exact twin, before the repair pass: the lift policy and the exact-baseline
        # guard read it.
        twin = getattr(tbl, "_exact_twin", None)
        if twin is None:
            twin = predict_stall.Tables(tbl._path, tbl.arch, False,
                          bra_rules=tbl._bra_path,
                          floors_full=tbl._floors_full_path,
                          floors_strict=tbl._floors_strict_path)
            tbl._exact_twin = twin
        pe = predict_kernel(twin, addrs, texts, his,
                            _pre=(metas, ctrls, fil), _reasons_ok=False)
    if tbl.conservative and tbl.floors_full:
        if predict_stall._call_state().EXACT_BASE and pe is not None:
            # exact_safe walks from the exact prediction (the conservative base sits ~4%
            # above NVIDIA); the guard below is then a no-op
            preds = list(pe)
        preds = predict_stall.repair_schedule(tbl, texts, his, preds, metas, ctrls, pe=pe,
                                addrs=addrs, lift=not predict_stall._call_state().EXACT_BASE)
    _xb0 = list(preds) if _rsn else None  # ledger reconciliation snapshots
    if tbl.conservative:
        # Exact-baseline guard: floor lifts shift the timeline, so the greedy walk can
        # emit a stall below exact mode (29% of val2 unders).  Never undercut it.  The
        # slow-path exit branch after PHASECHK with R2UR next pads the exact value by
        # exactly 1 (213/213 + 394/394).
        negp_lowered = False
        pads = {}   # row -> the branch law's padded stall (hardware mode keeps it, _hardware_rows)
        for i2 in range(1, n):
            if metas[i2][3] != "BRA" or metas[i2 - 1][3] != "SYNCS":
                continue
            gm2 = NEGP_BRA_RE.match(texts[i2])
            if not gm2 or gm2.group(1) not in metas[i2 - 1][1]:
                continue
            q2 = real_from(i2 + 1)
            if q2 < n and metas[q2][3] == "R2UR":
                _nv = pe[i2] + 1 if pe[i2] >= 6 else 5
                negp_lowered |= _nv < preds[i2]
                preds[i2] = pads[i2] = _nv
        hw = getattr(getattr(tbl, "pair_floors", None), "unsafe", None)
        own = hw.owns_row if getattr(hw, "replaces", False) else None
        if own is None:
            preds = [max(a, b) for a, b in zip(preds, pe)]
        else:
            # hardware mode (hardware_timing.py): a fixed-latency ALU / FMA / uniform row takes
            # what it needs where that is below its nvidia_safe value; every other row takes
            # the exact prediction raised by the repair walk, as nvidia_safe does (here under
            # hardware mode's floors), and keeps the branch law's pad. One more raise-only pass
            # settles the windows that span both kinds of row, and lifts a row back to any law
            # answer above NVIDIA's spacing. Without the floor tables (a test stub: a real
            # bundle refuses to load without them) the other rows take the greedy walk raised
            # to the exact prediction, as before.
            if tbl.floors_full:
                ns = predict_stall.repair_schedule(tbl, texts, his, list(pe), metas, ctrls, pe=pe,
                                                   addrs=addrs, lift=False)
            else:
                ns = [max(a, b) for a, b in zip(preds, pe)]
            preds = _hardware_rows(texts, preds, ns, own, pads, _alloc_window_rows(texts, metas))
            if tbl.floors_full:
                preds = predict_stall.repair_schedule(tbl, texts, his, preds, metas, ctrls, pe=pe,
                                                      addrs=addrs, lift=False)
        if negp_lowered and tbl.floors_full and not NO_REPAIR:
            # this law undoes a known over-lift, so re-run the raise-only walk, lift off
            preds = predict_stall.repair_schedule(tbl, texts, his, preds, metas, ctrls,
                                    pe=pe, addrs=addrs, lift=False)
    if _rsn:
        _reconcile_stall_ledger(preds, _xb0, list(preds))
    return preds


def _alloc_window_rows(texts, metas):
    """The rows of every ``[X][NOP][USETMAXREG.TRY_ALLOC]`` window: X, the NOP and the up to 23
    rows before X back to the last transfer. The TRY_ALLOC law (D2, ``_alloc_need``) lives
    in the predictor walk, which spaces the window on its own timeline; a row-by-row mix of
    two walks can fall short of it, which tryalloc_drain's check then pads or refuses."""
    keep = set()
    for k, t in enumerate(texts):
        if "USETMAXREG" not in t or "TRY_ALLOC" not in t or k < 2:
            continue
        for j in range(k - 1, max(-1, k - 26), -1):
            keep.add(j)
            r = metas[j][3]
            if j < k - 2 and (metas[j][4] or r in BRANCH_ROOTS or r in (
                    "CALL", "RET", "BAR", "BSYNC", "WARPSYNC")):
                break
    return keep


def _hardware_rows(texts, need, safe, owns, pads, keep=frozenset()):
    """Hardware mode's stalls before its last raise-only pass: a row the mode owns
    (``owns(text)``) takes the smaller of its need and its nvidia_safe value, every other row
    its nvidia_safe value, and a row the branch law padded (``pads``: row -> stall) never goes
    below its pad. The need comes from the conservative walk, so a read the law does not answer
    would otherwise keep conservative's padding; the raise-only pass after this restores every
    floor, a law answer above NVIDIA's spacing included. A row of a TRY_ALLOC window (``keep``)
    keeps its nvidia_safe value, so the window is spaced as nvidia_safe spaces it."""
    out = [min(a, b) if owns(t) and k not in keep else b
           for k, (t, a, b) in enumerate(zip(texts, need, safe))]
    for i, v in pads.items():
        out[i] = max(out[i], v)
    return out


# (tables_path, arch, conservative, bump, the knobs that pick its files) ->
# (Tables, the keys of the files it was built from), per worker
_EVAL_TBL_CACHE = {}


def tables_for(tables_path, arch, conservative, bump=None):
    """Per-worker Tables cached across chunks, for the eval / report harnesses; built again when
    a file it was built from changed (input_identity.recording), its prediction floors included."""
    tkey = (tables_path, arch, conservative, bump, artifact_io.env_knobs(),
            os.environ.get("FLOORS_CALIB"), os.environ.get("FLOORS_STRICT"))
    hit = _EVAL_TBL_CACHE.get(tkey)
    if hit is not None and _still_current(*hit):
        return hit[0]
    with input_identity.recording() as read:
        tbl = predict_stall.Tables(tables_path, arch, conservative)
        if bump:
            tbl.load_bump(bump)
    _EVAL_TBL_CACHE[tkey] = (tbl, read)
    return tbl


def _still_current(tbl, read):
    if not input_identity.current(read):
        return False
    path = getattr(tbl, "_pred_floors_path", None)
    return path is None or floor_shards.floor_stamp(path, tbl.arch) == tbl._pred_floors_stamp


def eval_chunk(job):
    # one version of the silicon rules for the chunk, and one stat of their file
    with silicon_rules.pinned():
        return _eval_chunk(job)


def _eval_chunk(job):
    chunk_path, tables_path, conservative, bump_path = job
    chunk = artifact_io.load_pickle(chunk_path)
    res = collections.Counter()
    miss = collections.Counter()
    for k in chunk:
        arch = k["arch"] or "?"
        tbl = tables_for(tables_path, arch, conservative, bump_path)
        try:
            preds = predict_kernel(tbl, k["addrs"], k["texts"], k["his"])
        except Exception:
            res[(arch, "err")] += 1
            continue
        for i, (text, hi) in enumerate(zip(k["texts"], k["his"])):
            act = (hi >> 41) & 0xF
            pred = preds[i]
            root = classify_cached(text)[3]
            res[(arch, "n")] += 1
            res[(arch, "sum_act")] += act
            res[(arch, "sum_pred")] += pred
            miss[(arch, "P", root, pred, -1)] += 1  # the denominator per cell
            if pred == act:
                res[(arch, "exact")] += 1
            elif pred < act:
                res[(arch, "under")] += 1
                miss[(arch, "U", root, pred, act)] += 1
            else:
                res[(arch, "over")] += 1
                miss[(arch, "O", root, pred, act)] += 1
    return res, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--conservative", action="store_true")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--learned", default=None)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--bump", default=None)
    ap.add_argument("--emit-miss", default=None)
    args = ap.parse_args()

    import sched_pool
    chunks = artifact_io.paths(args.chunk_dir, ".pkl")
    if args.limit:
        chunks = chunks[: args.limit]
    jobs = [(c, args.tables, args.conservative, args.bump) for c in chunks]

    res = collections.Counter()
    miss = collections.Counter()
    with get_context("fork").Pool(args.workers, initializer=sched_pool.worker_init,
              initargs=(args.learned, DEFAULT_PIPES)) as pool:
        for i, (r, m) in enumerate(pool.imap_unordered(eval_chunk, jobs)):
            res.update(r)
            miss.update(m)
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(jobs)}", flush=True)

    archs = sorted({a for (a, _k) in res if _k == "n"})
    print(f"\n{'arch':9s} {'n':>10s} {'exact%':>8s} {'under%':>8s} "
          f"{'over%':>8s} {'cyc_infl':>9s}")
    for a in archs:
        n = res[(a, "n")]
        if not n:
            continue
        print(f"{a:9s} {n:10d} {100*res[(a,'exact')]/n:8.3f} "
              f"{100*res[(a,'under')]/n:8.3f} {100*res[(a,'over')]/n:8.3f} "
              f"{res[(a,'sum_pred')]/max(res[(a,'sum_act')],1):9.4f}")

    if args.emit_miss:
        artifact_io.dump_pickle_atomic(miss, args.emit_miss)

    print("\ntop misses (kind U=under O=over):")
    real = collections.Counter(
        {k: v for k, v in miss.items() if k[1] != "P"})
    for key, c in real.most_common(args.top):
        a, kind, root, pred, act = key
        print(f"  [{c:8d}] {a} {kind} {root:14s} pred={pred:2d} act={act:2d}")
