"""predict_kernel's per-slot law batches: the MMA train, the base gap, the val3
laws, the CALL boundary drain and the reasons ledger."""

import silicon_rules
from analyze_deps import kind_of
import predict_stall
from stall_knobs import V3LAWS
from stall_laws import (
    ALU_CLASS, BRANCH_ROOTS, DENSE_MMA, drain_class, DRAIN_UNI, DRAIN_VEC,
    GUARD_TXT_RE, is_fp64_pipe, MIO, mma_interval, skip_nops, SYNC_ROOTS, V3_BARWL_100,
    V3_BARWL_103, V3_BRA_TGT_RE, V3_ELECTSEL_RE, V3_EXIT_K, V3_EXIT_SCAN_STOP,
    V3_LDCU_IDX_RE, V3_MASKSEL_RE, V3_MMTW_MOV_RE, V3_MMTW_OPS_RE, V3_MMTW_REG_RE,
    V3_MOVIMM_RE, V3_PCHK_DST_RE, V3_SELWRAP_RE, V3_UMOVIMM_RE, V3_UMOVZ_RE,
    V3_URMOVE_RE, V3_USHFHI_RE, V3_USRC, V3_VOTE_R2UR_RE, VEC_ALU)


def ledger_slot(_alloc_t, arch, _cand_final, _dep_pre, _dep_sink, fp64_throttle, i,
                 last_fp64_t, _lp_post, _lp_pre, metas, nroot, _override, root,
                 sk, stall, sw2, _t2ib, targets, tbl, texts, times):
    """The reasons ledger for stall[i]: the snapshots (_lp_pre, _dep_pre, _lp_post,
    _cand_final) attribute each layer of cand.  USETMAXREG / MEMBAR / SYNCS set the
    stall directly."""
    ti = times[i]
    log = predict_stall._call_state().REASON_LOG

    def add(layer, value, note, **cause):
        log.add(i, layer, value, kind="PROPOSE", applied=True, cause=cause, note=note)

    def setwait():
        add("law:setwait", 2, "scoreboard set->wait floor (CONS_SETWAIT): #%d %s waits on a "
            "barrier this word sets" % (i + 1, nroot), root=root, next_root=nroot)
    if _override is not None:
        # repair may still raise a convention's reset: a base lower bound, not a pin
        add("override", stall, _override, root=root)
        if sw2 is not None and sw2[i]:
            setwait()
        return
    base_val = max(0, int(_lp_pre - ti))  # the gap or branch convention
    if root in BRANCH_ROOTS or root in ("EXIT", "RET", "CALL", "BSSY", "BSYNC", "BREAK",
                                        "WARPSYNC", "BAR", "BPT"):
        add("law:branch", base_val, "%s branch / sync convention" % root,
            root=root, next_root=nroot)
        lb_max = base_val
    else:
        pipe = silicon_rules.pipeline(arch, texts[i]) or "unknown"
        lb_max = min(max(0, int(tbl.base_gap(sk, root))), base_val)
        add("issue", lb_max, "%s issue interval after #%d %s" % (pipe.replace("pipe_", ""), i, root),
            pipe=pipe, root=root, next_root=nroot)
    predep = max(0, int(_dep_pre - ti))
    if predep > base_val:
        law, pn = None, "pre-issue pipe-port hazard / convention"
        if fp64_throttle and is_fp64_pipe(metas[i + 1][2], nroot) and \
                predep == last_fp64_t + 64 - ti:
            law, pn = "fp64throttle", "FP64 1/64-rate pipe throttle"
        elif root in DENSE_MMA:
            law, pn = "mma-interval", "%s MMA issue interval" % root
        elif _alloc_t is not None and predep == _alloc_t - ti:
            law, pn = "alloc-floor", ("scoreboard-allocation floor: %s in front of "
                                      "barrier-allocating %s" % (root, nroot))
        add("law:pre-issue", predep, pn, root=root, next_root=nroot, law=law)
        lb_max = max(lb_max, predep)
    for dk, reg, ptime, psig, lat, etime, law in (_dep_sink or ()):
        v = max(0, int(etime - ti))
        lb_max = max(lb_max, v)
        proot = psig.split(".", 1)[0]
        cause = {"dep": dk, "reg": reg, "prod_t": int(ptime), "prod_i": _t2ib.get(int(ptime)),
                 "prod": proot, "lat": int(lat)}
        note = "%s %s <- %s (lat %d)" % (dk, reg, proot, lat)
        if law:
            cause["law"] = law
            note += " [%s]" % law
        add("dep:" + dk.lower(), v, note, **cause)
    if sw2 is not None and sw2[i]:
        setwait()
        lb_max = max(lb_max, 2)
    postdep = max(0, int(_cand_final - ti))
    if postdep > max(0, int(_lp_post - ti)):
        if nroot in ("CALL", "LEPC", "WARPSYNC") or (i + 1) in targets:
            pn = "boundary / region drain before #%d %s" % (i + 1, nroot)
        elif nroot == "BSYNC":
            pn = "pre-BSYNC drain"
        else:
            pn = "structural convention / drain / batch law"
        add("law:post-dep", postdep, pn, root=root, next_root=nroot)
        lb_max = max(lb_max, postdep)
    # the encoding clamp holding a bumped stall below the envelope is flagged by the render
    if stall > lb_max:
        add("convention", stall, "bump table / unitemised convention", root=root)


#: an unscoreboarded uniform write's retire time by producer root (else 12); UP writers
#: retire in 11 on every arch
_UNI_RETIRE = {"UMOV": 5, "ULDC": 5, "R2UR": 13, "UISETP": 11, "UPLOP3": 11, "UPSETP": 11}


def _read_before_kill(metas, regs, lo, hi):
    """Whether a row in [lo, hi) reads one of ``regs`` before every one is overwritten or
    an EXIT / RET / KILL ends the path."""
    regs = set(regs)
    for k in range(lo, hi):
        if regs & metas[k][0]:
            return True
        regs -= metas[k][1]
        if not regs or metas[k][3] in ("EXIT", "RET", "KILL"):
            return False
    return False


def call_drain(arch, cand, cap, cap_short, ctrls, fil, gen_g, i, knew, metas, n,
                nroot, readb, root, t, targets, texts, times, writes, wrtdb,
                wsync_floor, yld):
    """``cand`` raised by the boundary drain before a CALL (or the LEPC feeding one)."""
    if nroot == "CALL" or (nroot == "LEPC" and i + 2 < n
                           and metas[i + 2][3] == "CALL"):
        dr = drain_class(root, wrtdb, readb)
        if gen_g and root == "STS" and (wrtdb != 7 or readb != 7):
            dr = max(dr, 3)
        if nroot == "LEPC" and root in ("STL", "STS", "ST", "STG") and \
                (wrtdb != 7 or readb != 7):
            dr = 6 if arch == "sm_120a" else 4
        elif arch == "sm_90a" and nroot == "LEPC" and root == "LDC" and \
                (wrtdb != 7 or readb != 7):
            dr = 6  # an LDC.64 feeding the CALL target
        elif arch == "sm_120a" and dr == DRAIN_VEC and root == "MOV" and \
                nroot == "LEPC" and knew:
            dr = 1  # new scheduler-generation kernels drain fast
        elif arch in ("sm_100a", "sm_103a") and dr == DRAIN_VEC and nroot == "LEPC":
            # the CALL.ABS sandwich: LEPC carries the 7
            if any(metas[m][3] in ("CS2R", "S2R")
                   for m in range(max(0, i - 5), i)):
                dr = 4
            elif yld == 1:
                dr = 2
            elif arch == "sm_100a" and root == "IMAD":
                rl, j2 = 0, i
                while j2 >= 0 and metas[j2][3] in ("MOV", "IMAD") and \
                        "UR" in texts[j2]:
                    rl += 1
                    j2 -= 1
                dr = 4 if rl <= 2 else 2
            else:
                dr = 3 if arch == "sm_103a" and root == "IMAD" else 2
        elif arch in ("sm_90a", "sm_100a", "sm_103a") and dr == DRAIN_VEC and yld == 1:
            # a yielding vector ALU drains fast before the CALL (audit V8: sm_90a 1,395/1,395)
            # and before an sm_90a LEPC; sm_120a is genuinely 7
            dr = 2
        cand = max(cand, t + dr)
    elif (i + 1) in targets or nroot == "WARPSYNC":
        is_coll = nroot == "WARPSYNC" and "COLLECTIVE" in texts[i + 1]
        if nroot == "WARPSYNC":
            wf = wsync_floor(i, self_p=is_coll)
            if wf > 0:
                if cap_short is not None and yld == 1 and wf > cap:
                    cap_short.add(i)  # D166
                cand = max(cand, t + min(wf, cap))
        dr = drain_class(root, wrtdb, readb)
        if gen_g and root == "STS" and nroot == "WARPSYNC" \
                and (wrtdb != 7 or readb != 7):
            dr = max(dr, 3)
        if arch == "sm_90a" and root == "BSSY":
            dr = 1
        if dr > 2 and (nroot == "BSYNC" or (
                nroot == "NOP" and i + 2 < n and
                metas[i + 2][3] == "BSYNC" and arch in ("sm_100a", "sm_103a"))):
            pass  # the pre-BSYNC law owns it (a NOP-padded BSYNC join on sm_100a / sm_103a too)
        elif dr <= 2 or is_coll or (dr == DRAIN_VEC and yld == 0):
            # a y=0 vector-ALU join drain ignores liveness (both generations)
            cand = max(cand, t + dr)
        elif dr == DRAIN_VEC and nroot == "WARPSYNC":
            pass  # a yielding vector ALU before a plain WARPSYNC never drains
        elif dr == DRAIN_UNI and yld == 0:
            # every in-flight unscoreboarded uniform write retires C - gap before the
            # join (UMOV 5, R2UR 13, else 12)
            req_u = 0
            j2 = i
            while j2 >= 0 and t - times[j2] < 13:
                rj = metas[j2][3]
                if rj != "USETMAXREG" and not fil[j2] \
                        and ctrls[j2][2] == 7 and ctrls[j2][3] == 7 and \
                        (rj.startswith("U") or rj == "R2UR"):
                    req_u = max(req_u, _UNI_RETIRE.get(rj, 12) - (t - times[j2]))
                j2 -= 1
            if req_u > 0:
                cand = max(cand, t + req_u)
        elif _read_before_kill(metas, writes, i + 1, min(n, i + 33)):
            cand = max(cand, t + dr)
    return cand


def v3_before_laws(arch, cand, i, last_ldc_t, last_r2ur, last_s2ur_t, last_w, metas,
                    n, nroot, root, t, texts, times, yld):
    """``cand`` raised by the val3 slot-before laws, which fire even on a filler slot
    (NVIDIA parks the residual on the pad)."""
    v3b = arch in ("sm_100a", "sm_103a")
    # 136/136 + 142/142, back-loaded onto the pad
    if "pad3" in V3LAWS and v3b and nroot == "BRA" and i >= 1 and \
            texts[i].startswith("@!UPT UIADD3 URZ") and \
            metas[i - 1][3] == "R2UR":
        cand = max(cand, t + 3)
    # guard writer -> guarded shared atomic >= 13
    if "atoms13" in V3LAWS and nroot == "ATOMS":
        gm3 = GUARD_TXT_RE.match(texts[i + 1])
        lw3 = last_w.get(gm3.group(1)) if gm3 else None
        if lw3 is not None:
            cand = max(cand, lw3[0] + 13)
    if "ldc8" in V3LAWS and v3b and nroot == "S2UR" and \
            t - last_ldc_t < 8:
        cand = max(cand, last_ldc_t + 8)
    # 4,391/4,391; WARPSYNC keeps the .FILL gate
    if "r2sync15" in V3LAWS and v3b and t - last_r2ur[0] < 15 \
            and (nroot == "BSYNC" or (nroot == "WARPSYNC" and
                                      "FILL" in last_r2ur[1])):
        cand = max(cand, last_r2ur[0] + 15)
    if "bar8" in V3LAWS and v3b and nroot == "BAR":
        cand = max(cand, last_ldc_t + 8, last_s2ur_t + 8)
    if "ldcu12" in V3LAWS and arch == "sm_100a" and \
            nroot == "LDCU" and "c[0x0][UR" in texts[i + 1]:
        m3 = V3_LDCU_IDX_RE.search(texts[i + 1])
        lw3 = last_w.get(m3.group(1)) if m3 else None
        if lw3 is not None:
            cand = max(cand, lw3[0] + 12)
    # round-4 NOP-pad laws: the pad carries the stall
    if root == "NOP" and i >= 1 and arch == "sm_100a":
        p1r3 = metas[i - 1][3]
        if "tmanop" in V3LAWS and p1r3 == "UTMALDG" and i >= 3 \
                and nroot in ("UMOV", "BRA") and \
                metas[i - 3][3] in ("UMOV", "IMAD", "SYNCS"):
            cand = max(cand, times[i - 1] + 3)
        if "tog12" in V3LAWS and p1r3 == "UTCBAR" and i >= 3 and \
                metas[i - 2][3] == "UIADD3" and \
                ", 0x2, URZ" in texts[i - 2] and \
                metas[i - 3][3] == "ULOP3":
            cand = max(cand, times[i - 2] + 12)
        if "ushf4" in V3LAWS and p1r3 == "UTCBAR" and i >= 2 and \
                metas[i - 2][3] == "UMOV" and nroot == "USHF":
            cand = max(cand, t + 4)
        if "nn5" in V3LAWS and p1r3 == "NOP" and \
                nroot == "UIADD3" and i + 2 < n and \
                metas[i + 2][3] in ("UIMAD", "UIADD3"):
            cand = max(cand, t + 5)
        if "nopy0ws3" in V3LAWS and yld == 0 and \
                nroot == "WARPSYNC" and \
                "COLLECTIVE" in texts[i + 1]:
            cand = max(cand, t + 3)
    return cand


def v3_laws(addrs, arch, cand, fil, fill_n, fsigs, i, last_r2ur, last_ualu_t,
             last_uprlea_t, last_vsel_t, last_w, metas, n, nroot, reads, root, sk, t,
             texts, times, v3_ucga, writes):
    """``cand`` raised by the val3 law batch: raise-only, train-mined
    (scratch_val3/reports/)."""
    v3a = arch in ("sm_100a", "sm_103a")
    # the work-queue poll issues at 6 (sm_90a never emits it)
    if "ug6" in V3LAWS and root == "UGETNEXTWORKID" and \
            arch != "sm_90a":
        cand = max(cand, t + 6)
    # the focal carries its full latency into a following @!UPT UIADD3 URZ pad
    if i + 2 < n and texts[i + 1].startswith("@!UPT UIADD3 URZ") and (
            ("elect11" in V3LAWS and root == "ELECT" and
             metas[i + 2][3] == "R2UR") or
            ("r2urpad11" in V3LAWS and v3a and root == "R2UR"
             and metas[i + 2][3] != "BRA")):
        cand = max(cand, t + 11)
    # cluster-coordinate vote idiom (IMAD 10 / IADD3 11; a fresh-source IMAD 7)
    if "vote" in V3LAWS and v3a and root in ("IMAD", "IADD3") \
            and not fill_n and nroot == "PLOP3" and \
            "0xf2, 0x2f" in texts[i + 1] and i + 2 < n and \
            V3_VOTE_R2UR_RE.match(texts[i + 2]):
        if root == "IADD3":
            cand = max(cand, t + 11)
        elif i == 0 or not (metas[i + 2][0] & metas[i - 1][1]):
            cand = max(cand, t + 10)
    if "masksel7" in V3LAWS and arch == "sm_103a" and \
            root == "SEL" and nroot not in ("SEL", "ISETP") and \
            V3_MASKSEL_RE.match(texts[i]):
        cand = max(cand, t + 7)
    # a uniform pair re-reading the same UR source with no RAW: >= 2
    if "unishared2" in V3LAWS and v3a and root in V3_USRC and \
            not fill_n and nroot[0] == "U" and \
            not nroot.startswith(("UTC", "UTMA")):
        shared = {x for x in (metas[i + 1][0] & reads)
                  if x.startswith("UR")} - {"URZ"}
        if shared and not (metas[i + 1][0] & writes):
            cand = max(cand, t + 2)
    # 648/648 >= 2; the text gate excludes ULEA.HI
    if "ulealea2" in V3LAWS and arch == "sm_103a" and \
            root == "ULEA" and not fill_n and nroot == "LEA" and \
            texts[i].startswith("ULEA "):
        shared = {x for x in (metas[i + 1][0] & reads)
                  if x.startswith("UR")} - {"URZ"}
        if shared and not any(
                x.startswith("UR") and x != "URZ"
                for x in (metas[i + 1][0] & writes)):
            cand = max(cand, t + 2)
    # 1,142/1,142 == 8, all four arches
    if "s2urbar" in V3LAWS and root == "S2UR":
        qs = skip_nops(metas, i + 1)
        if qs < n and metas[qs][3] == "BAR":
            cand = max(cand, t + 8)
    if "phasechk2" in V3LAWS and v3a and not fill_n and \
            root == "SYNCS" and "PHASECHK" in texts[i] and \
            "TRYWAIT" in texts[i] and any(
                x[0] == "P" and x[1:].isdigit() and
                x in metas[i + 1][0] for x in writes):
        cand = max(cand, t + 2)
    # BAR before a non-ALU successor >= 6 (every BAR.ARV too)
    if "barwl6" in V3LAWS and root == "BAR" and not fill_n and (
            ".ARV" in sk or nroot in (
                V3_BARWL_100 if arch == "sm_100a" else
                V3_BARWL_103 if arch == "sm_103a" else ())):
        cand = max(cand, t + 6)
    # round-4 E1: every producer in the backscan constrains the post-EXIT issue
    if "exitk2" in V3LAWS and v3a and root == "EXIT" and i >= 1:
        jp, seen3 = i - 1, 0
        while jp >= 0 and seen3 < 12:
            pr3 = metas[jp][3]
            if pr3 in V3_EXIT_SCAN_STOP:
                break
            if not fil[jp]:
                seen3 += 1
                K3 = (14 if arch == "sm_103a" else 11) if pr3 == "UISETP" else V3_EXIT_K.get(pr3)
                if K3 is not None:
                    cand = max(cand, times[jp] + K3)
            jp -= 1
    if root == "BRA":
        v3g = texts[i].startswith("@")
        if "ubr12" in V3LAWS and v3a:
            cand = max(cand, (last_ualu_t if v3g else
                              last_uprlea_t) + 12)
        if "r2urbra" in V3LAWS and v3g and v3a:
            cand = max(cand, last_r2ur[0] + 13)
        if ("r2urbra" in V3LAWS and not v3g and arch == "sm_100a") or (
                "b15" in V3LAWS and v3a and not fill_n and
                nroot in ("R2UR", "BAR", "WARPSYNC")):
            cand = max(cand, last_r2ur[0] + 15)
        if "w7" in V3LAWS and arch == "sm_100a" and \
                not fill_n and nroot == "WARPSYNC":
            cand = max(cand, last_vsel_t + 7)
    # 64/64 == 10, bmm family
    if "ldgb10" in V3LAWS and arch == "sm_100a" and i >= 3 and \
            not fill_n and root == "LDGSTS" and \
            texts[i].startswith("@") and nroot == "BRA" and \
            texts[i + 1].startswith("@"):
        gm4 = GUARD_TXT_RE.match(texts[i])
        gm5 = GUARD_TXT_RE.match(texts[i + 1])
        tm3 = V3_BRA_TGT_RE.search(texts[i + 1])
        if gm4 and gm5 and gm4.group(1) != gm5.group(1) and \
                tm3 and int(tm3.group(1), 16) < addrs[i + 1] and \
                all(texts[i - q3].startswith("@!PT LDS RZ")
                    for q3 in (1, 2, 3)):
            cand = max(cand, t + 10)
    # 629/629 == 9; sm_103a 75/75
    if (("selwrap9" in V3LAWS and arch == "sm_100a") or
            ("selwrap103" in V3LAWS and arch == "sm_103a")) and \
            i >= 1 and root == "SEL" and not fill_n:
        m3 = V3_SELWRAP_RE.match(texts[i])
        if m3 and metas[i - 1][3] == "ISETP" and \
                ".NE" in texts[i - 1] and \
                m3.group(2) in metas[i - 1][1]:
            pk3 = m3.group(2)
            ok3 = nroot in ("UISETP", "S2R", "S2UR", "USHF",
                            "BSYNC")
            if not ok3 and nroot == "SYNCS" and \
                    "PHASECHK" in texts[i + 1]:
                pm3 = V3_PCHK_DST_RE.search(texts[i + 1])
                ok3 = pm3 is not None and pm3.group(1) == pk3
            if ok3:
                for q3 in range(i + 1, min(n, i + 4)):
                    if pk3 in metas[q3][0]:
                        ok3 = False
                        break
                    if pk3 in metas[q3][1]:
                        break
            if ok3:
                cand = max(cand, t + 9)
    # elect-flag idiom ELECT; SEL Rd, RZ, 0x1, !Pk; UISETP/BRA == 9
    if "electsel9" in V3LAWS and arch == "sm_100a" and i >= 1 \
            and root == "SEL" and not fill_n and \
            metas[i - 1][3] == "ELECT" and \
            nroot in ("UISETP", "BRA") and \
            V3_ELECTSEL_RE.match(texts[i]):
        cand = max(cand, t + 9)
    # IMAD.MOV immediate closing an R2UR burst, next ULEA == 14
    if "burst14" in V3LAWS and arch == "sm_100a" and i >= 2 and \
            not fill_n and nroot == "ULEA" and \
            metas[i - 1][3] == "R2UR" and \
            metas[i - 2][3] == "R2UR" and \
            V3_MOVIMM_RE.match(texts[i]):
        cand = max(cand, t + 14)
    if "ffma2rz7" in V3LAWS and arch == "sm_100a" and \
            root == "FFMA2" and not fill_n and \
            ", RZ.F32" in texts[i] and (
                (nroot == "BRA" and
                 texts[i + 1].startswith("BRA.U !UP")) or
                (nroot == "UISETP" and i + 2 < n and
                 metas[i + 2][3] == "BRA")):
        cand = max(cand, t + 7)
    # UMOV URd, URZ in the bmm loop tail == 11
    if "umovz11" in V3LAWS and arch == "sm_100a" and i >= 2 and \
            root == "UMOV" and not fill_n and nroot == "IMAD" and \
            metas[i - 1][3] == "ULEA" and \
            metas[i - 2][3] == "R2UR":
        m3 = V3_UMOVZ_RE.match(texts[i])
        if m3 and m3.group(1) in metas[i - 1][0]:
            cand = max(cand, t + 11)
    # predicated ARRIVE.A1T0 between two BARs in a non-CGA kernel == 2
    if "ucga2" in V3LAWS and arch == "sm_100a" and not v3_ucga \
            and root == "SYNCS" and i >= 1 and not fill_n and \
            texts[i].startswith("@") and \
            "ARRIVE.TRANS64.A1T0" in texts[i] and \
            metas[i - 1][3] == "BAR" and nroot == "BAR":
        cand = max(cand, t + 2)
    if "arrive35" in V3LAWS and arch == "sm_100a" and i >= 3 and \
            not fill_n and root == "SYNCS" and \
            texts[i].startswith("@") and \
            "ARRIVE.TRANS64" in texts[i]:
        w3r = metas[i - 3][3]
        if "RED.A1T0" in texts[i]:
            if metas[i - 1][3] == "BAR" and nroot in ("S2R", "LEA"):
                cand = max(cand, t + 3)
        elif ".A1T0" in texts[i]:
            if metas[i - 1][3] == "BAR":
                if nroot == "LEA" and w3r == "UMOV":
                    cand = max(cand, t + 5)
                elif nroot == "SYNCS" and i + 2 < n and \
                        metas[i + 2][3] == "USHF" and \
                        w3r in ("USEL", "ULOP3"):
                    cand = max(cand, t + 4)
        elif ".RED" not in texts[i]:
            if metas[i - 1][3] == "IMAD" and nroot == "SYNCS" and \
                    i + 2 < n and metas[i + 2][3] == "NANOSLEEP":
                cand = max(cand, t + 3)
    if "phasechk3" in V3LAWS and v3a and i >= 1 and \
            not fill_n and root == "SYNCS" and \
            "PHASECHK" in texts[i] and "TRYWAIT" in texts[i]:
        pm3 = V3_PCHK_DST_RE.search(texts[i])
        if pm3 is not None:
            dst3 = pm3.group(1)
            g3 = texts[i].startswith("@")
            if arch == "sm_100a" and not g3 and \
                    metas[i - 1][3] == "PLOP3" and nroot == "SYNCS":
                cand = max(cand, t + 2)
            if arch == "sm_100a" and g3 and nroot == "ULEA" and \
                    i + 2 < n and metas[i + 2][3] == "BRA" and \
                    texts[i + 2].startswith(
                        ("@" + dst3 + " ", "@!" + dst3 + " ")):
                cand = max(cand, t + 3)
            # an ISETP reading the polled predicate: a predicate-RMW consumer (424 pooled,
            # all >= 3), or one the predicate does not guard, before IMAD / UIADD3
            if not g3 and dst3 != "PT" and nroot == "ISETP" and dst3 in metas[i + 1][0] and (
                    dst3 in metas[i + 1][1] or (
                        not texts[i + 1].startswith(("@" + dst3 + " ", "@!" + dst3 + " "))
                        and i + 2 < n and metas[i + 2][3] in ("IMAD", "UIADD3"))):
                cand = max(cand, t + 3)
            if arch == "sm_100a" and not g3 and dst3 == "PT" and \
                    nroot == "ULEA":
                cand = max(cand, t + (
                    4 if metas[i - 1][3] == "UMOV" else 3))
    if "barwin6" in V3LAWS and arch == "sm_100a" and i >= 3 and \
            not fill_n and root == "BAR" and \
            texts[i].startswith("BAR.SYNC.DEFER_BLOCKING"):
        w1r, w2r, w3r = (metas[i - 1][3], metas[i - 2][3],
                         metas[i - 3][3])
        n2r = metas[i + 2][3] if i + 2 < n else ""
        n3r = metas[i + 3][3] if i + 3 < n else ""
        # one arm per window shape (w2r / w3r tell them apart)
        if (w3r == "BRX" and w2r == "WARPSYNC" and w1r == "NOP"
                and nroot == "ISETP") or (
                w2r == "STS" and w1r == "BSYNC" and (
                    nroot == "ULEA" or
                    (nroot == "UISETP" and i + 2 < n and
                     fsigs[i + 2] in ("IMAD.MOV.U32", "BRA.U",
                                      "R2UR")) or
                    (nroot == "ISETP" and (n2r, n3r) in (
                        ("ISETP", "ISETP"), ("BRA", "SYNCS"),
                        ("R2UR", "BRA"))))) or (
                w2r == "BSYNC" and w1r == "UTMACMDFLUSH" and
                nroot in ("ISETP", "LEA")) or (
                w3r == "STS" and w2r == "WARPSYNC" and w1r == "NOP"
                and nroot == "ISETP" and ", 0x80" in texts[i] and
                n2r in ("IMAD", "LEA", "ISETP", "BSSY")):
            cand = max(cand, t + 6)
    if root == "STG" and i >= 1 and arch == "sm_100a" and \
            not fill_n and nroot in ("BSYNC", "DEPBAR"):
        pt3 = texts[i - 1]
        if pt3.startswith("@") and " " in pt3:
            pt3 = pt3.split(" ", 1)[1]
        if "bsync3" in V3LAWS and nroot == "BSYNC" and \
                ".64]" in texts[i] and pt3.startswith(
                    ("IADD3.X", "IMAD.X", "LEA.HI.X")) and \
                (metas[i - 1][1] & reads):
            cand = max(cand, t + 3)
        if "depbar4" in V3LAWS and nroot == "DEPBAR" and \
                ".U8" in texts[i] and texts[i].startswith("@") \
                and pt3.startswith("LEA.HI.X"):
            cand = max(cand, t + 4)
    # round-5 trainE batch (all n >= 30)
    if "r5" in V3LAWS and not fill_n:
        if arch == "sm_100a" and root == "SYNCS" and i >= 1:
            if texts[i].startswith("@") and "ARRIVE.TRANS64.A1T0" in texts[i] and \
                    metas[i - 1][3] in ("ULOP3", "USEL") and nroot == "SYNCS":
                cand = max(cand, t + 11)
            # RED.A1T0 -> PREEXIT after LOP3 == 3 (110/110)
            if "RED.A1T0" in texts[i] and nroot == "PREEXIT" and metas[i - 1][3] == "LOP3":
                cand = max(cand, t + 3)
        if arch == "sm_100a" and root == "UMOV" and i + 2 < n and \
                nroot == "DEPBAR" and metas[i + 2][3] == "LDTM" \
                and V3_UMOVIMM_RE.match(texts[i]):
            cand = max(cand, t + 6)
        if arch == "sm_103a" and root == "EXIT" and i >= 3 and \
                texts[i].startswith("@P") and nroot == "BRA" and \
                not texts[i + 1].startswith("@"):
            if metas[i - 1][3] == "ULOP3":
                cand = max(cand, t + 11)
            elif metas[i - 1][3] == "LOP3" and \
                    metas[i - 2][3] == "SEL" and \
                    metas[i - 3][3] == "R2UR":
                cand = max(cand, t + 8)
        # EXIT after LOP3 before BRA;ISETP: the completion sum
        if v3a and root == "EXIT" and i >= 1 and \
                metas[i - 1][3] == "LOP3" and nroot == "BRA" and \
                i + 2 < n and metas[i + 2][3] == "ISETP":
            cand = max(cand, times[i - 1] + (
                9 if arch == "sm_103a" else 7))
    if "r103a" in V3LAWS and arch == "sm_103a" and not fill_n:
        if root == "USHF" and nroot == "IADD3":
            m3 = V3_USHFHI_RE.match(texts[i])
            if m3 and m3.group(1) in metas[i + 1][0] and any(
                    x[0] == "P" and x[1:].isdigit()
                    for x in metas[i + 1][1]):
                cand = max(cand, t + 2)
        if root == "USHF" or (root == "UIADD3" and
                              texts[i].endswith(", URZ")):
            m3 = V3_URMOVE_RE.match(texts[i + 1])
            if m3:
                ury3 = m3.group(1)
                if ury3 in reads and ury3 not in writes:
                    lw3 = last_w.get(ury3)
                    if lw3 is not None and \
                            lw3[1].split(".", 1)[0] == "R2UR":
                        cand = max(cand, t + 2)
    # fmha softmax-tail FSETP idiom >= 2
    if "tg2" in V3LAWS and arch == "sm_100a" and \
            sk == "FSETP.NEU.FTZ.AND" and 2 <= i and i + 2 < n \
            and not fill_n and metas[i - 2][3] == "FFMA2" and \
            metas[i - 1][3] == "MUFU" and nroot == "FADD2" and \
            metas[i + 2][3] == "PLOP3":
        cand = max(cand, t + 2)
    # 523/523; the FADD2-at-3 sliding-window shape paces 9
    if "trywait10" in V3LAWS and arch == "sm_100a" and i >= 3 and \
            not fill_n and root == "SYNCS" and nroot == "FMUL2" and \
            "PHASECHK" in texts[i] and "TRYWAIT" in texts[i] and \
            metas[i - 1][3] == "MUFU" and ".EX2" in texts[i - 1] and \
            metas[i - 2][3] == "MUFU" and ".EX2" in texts[i - 2] and \
            metas[i - 3][3] == "PLOP3" and \
            "0x2, 0x20" in texts[i - 3]:
        cand = max(cand, t + 10)
    # MOV;MOV;TRYWAIT poll head: the first MOV carries 7 (246/246 + 219/219)
    if "mmtw7" in V3LAWS and v3a and root == "MOV" and \
            not fill_n and nroot == "MOV" and i + 2 < n and \
            metas[i + 2][3] == "SYNCS" and \
            "PHASECHK" in texts[i + 2] and "TRYWAIT" in texts[i + 2]:
        m3 = V3_MMTW_MOV_RE.match(texts[i])
        m4 = V3_MMTW_MOV_RE.match(texts[i + 1])
        if m3 and m4 and m3.group(2).startswith("R") and \
                m4.group(2).startswith("UR"):
            mo3 = V3_MMTW_OPS_RE.search(texts[i + 2])
            if mo3 and mo3.group(2) in (m3.group(1), m3.group(2)) \
                    and m4.group(1) in V3_MMTW_REG_RE.findall(
                        mo3.group(1)) and not any(
                        m4.group(2) in metas[q3][1]
                        for q3 in range(max(0, i - 6), i)):
                cand = max(cand, t + 7)
    return cand


def slot_base(addr_to_idx, arch, bra_floor, bssy_floor, cap, ctrls, dep_earliest, fil,
               fp64_throttle, gen_g, i, last_w, metas, mma_floor, n, nroot, pipe_ready, preds,
               root, sk, t, tail, targets, tbl, texts, tgt_addr, wsync_floor, yld):
    if root == "NOP":
        base = 0 if i >= tail else 1  # a branch-target landing pad: always 1
        q = skip_nops(metas, i + 1)  # n from the trailing NOP run (i >= tail) on
        if q < n and i not in targets:
            # a delay-chain NOP run front-loads toward the next issue (15, 15, ...)
            T = pipe_ready(q, dep_earliest(q, t + 1))
            if q in targets and metas[q][3] != "BSYNC":
                for r_, lw_ in last_w.items():
                    tw, bj = lw_[0], lw_[2]
                    if bj != 7 or tw + 13 <= t:
                        continue
                    C = 13 if r_[0] == "P" else (
                        11 if r_[:2] == "UP" else 12
                    ) if r_[0] == "U" else 7
                    # a vector predicate drains unconditionally
                    if tw + C > T and (
                            r_[0] == "P" or _read_before_kill(metas, (r_,), q, min(n, q + 25))):
                        T = max(T, tw + C)
            base = max(1, min(T - t - (q - i - 1), cap))
        if i > 0:
            # audit V16: UTMACCTL/UTMASTG on every arch, UTMAPF/UBLKCP as mined
            pr_ = metas[i - 1][3]
            if pr_ in ("UTMACCTL", "UTMASTG") or \
                    (pr_ == "UTMAPF" and arch == "sm_103a") or \
                    (pr_ == "UBLKCP" and arch == "sm_120a"):
                base = max(base, 2)
            if arch in ("sm_103a", "sm_120a") and pr_ in ("UTMALDG", "UTCBAR", "UTCHMMA"):
                nr_ = metas[q][3] if q < n else "?"
                if (pr_ == "UTMALDG" and nr_ in ("BSYNC", "WARPSYNC")) or \
                        (arch == "sm_103a" and (
                            (pr_ == "UTCBAR" and nr_ in ("UIADD3", "LDCU"))
                            or (pr_ == "UTCHMMA" and nr_ == "VOTEU"))):
                    base = max(base, 2)
        if nroot == "USETMAXREG":
            pi = skip_nops(metas, i - 1, -1)
            base = 4 if (pi >= 0 and metas[pi][3] == "WARPSYNC") else 8
    elif root in BRANCH_ROOTS:
        base = bra_floor(i)
        if root == "BRA" and yld == 1 and 5 <= base < 11 and \
                arch in ("sm_100a", "sm_103a", "sm_120a"):
            seen_mma = seen_hi = False
            cnt3 = 0
            for j3 in range(i - 1, -1, -1):
                if preds[j3] >= 8 and (fil[j3] or metas[j3][3] in DENSE_MMA):
                    seen_hi = True  # high stalls through fillers count
                if not fil[j3]:
                    if metas[j3][3] in DENSE_MMA:
                        seen_mma = True
                    cnt3 += 1
                    if cnt3 == 3:
                        break
            if seen_mma and seen_hi:
                q4 = addr_to_idx.get(tgt_addr[i])
                if arch != "sm_100a" or (q4 is not None and any(
                        metas[qq][3] in DENSE_MMA for qq in range(q4, min(n, q4 + 3)))):
                    base = 11
    elif root == "BSSY" and (metas[i + 1][3] == "BSSY" or (
            metas[i + 1][3] in BRANCH_ROOTS and texts[i + 1].startswith("@"))):
        base = bssy_floor(i)
    elif root == "ENDCOLLECTIVE":
        base = 1 if arch == "sm_90a" else 5
        # VOTE.ALL idiom: the 13-gap to the last unscoreboarded P writer, residue >= 6
        w = wsync_floor(i)
        if w >= 6:
            base = max(base, w)
    elif root == "ELECT" and yld == 0 and arch == "sm_90a":
        base = max(tbl.base_gap(sk, root), 13)
    elif root == "PREEXIT" and gen_g:
        base = 8
    elif root == "BREAK":
        base = 5
    elif root == "BAR" and "DEFER_BLOCKING" in texts[i]:
        jb = i + 1
        while jb < n - 1 and fil[jb]:
            jb += 1
        jroot = metas[jb][3]
        jy = ctrls[jb][1]
        if jroot in ("BRA", "BRX", "JMP", "EXIT", "RET"):
            base = 6
        elif jy == 1 and jroot in ("LDC", "BAR", "S2UR"):
            base = 8  # both generations: zero 6-rows for these
        else:
            # 6 unless the yield=1 successor absorbs the release (both generations)
            absorbs = (jroot in VEC_ALU or jroot.startswith("U") or
                       jroot == "R2UR" or jroot in DENSE_MMA)
            base = 6 if (jy == 1 and not absorbs) else 1
    elif root in DENSE_MMA:
        base = mma_floor
    else:
        base = tbl.base_gap(sk, root)
        if fp64_throttle and is_fp64_pipe(sk, root) and nroot == "NOP" \
                and i + 1 < tail:
            q = skip_nops(metas, i + 1)
            if q < n and is_fp64_pipe(metas[q][2], metas[q][3]):
                base = max(base, 15)
    return base


def mma_train(arch, ctrls, fil, _fma_cl, fsigs, i, in_loop, last_mma, last_mufu,
               last_w, metas, mma_floor, n, pending_tgt, reads, root, t, tbl, texts,
               writes):
    """Note dense-MMA slot i in ``last_mma``; returns ``(mma_floor, pending_tgt)``."""
    last_mma[root] = (t, frozenset(reads))
    T = mma_interval(arch, root, fsigs[i])
    if T >= 12:
        q = None
        for k in range(i + 1, min(n, i + 131)):
            rk = metas[k][3]
            if rk == root:
                q = k
                break
            if rk in ("EXIT", "RET", "CALL") or (
                    rk in BRANCH_ROOTS and not texts[k].startswith("@")):
                break
        if q is not None:
            extra = 3 if any(metas[k][3] == "BAR"
                             for k in range(i + 1, q)) else 0
            backload = all(
                metas[k][3] in MIO and not fil[k]
                for k in range(i + 1, q))
            pending_tgt = (t + T + extra, q, i, backload, False)
    elif arch == "sm_120a" and pending_tgt is None:
        # a branch within ~4 slots of a dense MMA absorbs an 18-cycle accumulator
        # drain (back-loaded, cap 11)
        for kk in range(i + 1, min(n, i + 5)):
            rk = metas[kk][3]
            if fil[kk] or rk == "BAR":
                continue
            if rk in BRANCH_ROOTS and kk >= i + 3:
                pending_tgt = (t + 18, kk, i, False, True)
            break
    else:
        q = None
        for kk in range(i + 1, min(n, i + T + 1)):
            rk = metas[kk][3]
            if rk == root:
                q = kk
                break
            if rk in DENSE_MMA or rk in ("EXIT", "RET", "CALL", "BAR",
                                         "BSYNC") or rk in BRANCH_ROOTS:
                break
        if q is not None and q - i - 1 >= 1 and arch == "sm_103a":
            # sm_103a slack placement (mined): fresh-accumulator trains front-load
            # the interval; dep-saturated spans ride the producers
            if metas[i + 1][3] == "LDSM" and ctrls[i][5] != 0 and \
                    texts[i].rstrip().endswith(", RZ"):
                alt = 0
                a2 = i - 1
                while a2 >= 1 and metas[a2][3] == "LDSM" and \
                        metas[a2 - 1][3] == "HMMA":
                    alt += 1
                    a2 -= 2
                if q == i + 2:
                    if alt >= 2:
                        mma_floor = 7
                    elif alt == 1 and in_loop[i]:
                        mma_floor = 7 if ctrls[i + 1][2] != 7 else 3
                elif q == i + 3 and metas[i + 2][3] == "LDSM" and \
                        alt == 0:
                    mma_floor = 5 if in_loop[i] else 3
            ok, natsum = True, 0
            sdep = 0
            wpos = {}
            first_real = None
            nreal = 0
            pure_fma = True
            pre_req = 0
            for kk in range(i + 1, q):
                rk = metas[kk][3]
                if fil[kk]:
                    c = 1
                elif rk == "MUFU" and in_loop[i]:
                    c = tbl.base_gap(metas[kk][2], rk)
                elif rk == "MUFU" or rk in BRANCH_ROOTS or rk in SYNC_ROOTS or rk in (
                        "EXIT", "RET", "CALL", "BAR", "NOP", "BSSY") or (
                        rk in MIO and rk != "LDGDEPBAR"):
                    ok = False
                    break
                elif rk in MIO:
                    c = 2 if kk == i + 1 else 1
                    if kk + 1 < q and metas[kk + 1][3] in MIO:
                        c = max(c, 4)
                else:
                    c = tbl.base_gap(metas[kk][2], rk)
                    if kk + 1 < q:
                        ip2 = tbl.issue_pair.get(
                            f"{rk}|{metas[kk + 1][3]}")
                        if ip2:
                            c = max(c, ip2)
                natsum += c
                if not fil[kk]:
                    if first_real is None:
                        first_real = rk
                    nreal += 1
                    if rk not in _fma_cl:
                        pure_fma = False
                    rsk = metas[kk][2]
                    start = sdep
                    for r2_ in metas[kk][0]:
                        if r2_ in wpos:
                            off2, sj2 = wpos[r2_]
                            lat2 = tbl.raw_latency(sj2, rsk, kind_of(r2_))
                            start = max(start, off2 + lat2)
                        elif r2_ not in writes:
                            lw2 = last_w.get(r2_)
                            if lw2 is not None and lw2[2] == 7:
                                lat2 = tbl.raw_latency(lw2[1], rsk, kind_of(r2_))
                                nd2 = (lw2[0] + lat2 - t) - sdep
                                pre_req = max(pre_req, nd2)
                    sdep = start
                    for r2_ in metas[kk][1]:
                        wpos[r2_] = (sdep, rsk)
                sdep += c
            if ok:
                for r2_ in metas[q][0]:
                    if r2_ in wpos:
                        off2, sj2 = wpos[r2_]
                        lat2 = tbl.raw_latency(sj2, metas[q][2], "R")
                        sdep = max(sdep, off2 + lat2)
            if mma_floor == 1 and ok and ctrls[i][5] != 0 and \
                    metas[i + 1][3] not in MIO:
                F = T - natsum
                Fdep = T - sdep
                free_mufu = first_real == "MUFU" and (
                    last_mufu is None or t - last_mufu[0] >= 8)
                lone_other = nreal == 1 and first_real is not None \
                    and first_real not in _fma_cl and \
                    first_real not in ALU_CLASS and \
                    first_real != "MUFU"
                if F >= 3 and not free_mufu and not lone_other:
                    if Fdep <= 2:
                        mma_floor = 1
                    elif Fdep == 4 and nreal == 4 and pure_fma and \
                            pre_req <= 0:
                        mma_floor = 4
                    elif Fdep == 7 and nreal == 1 and \
                            first_real == "VIADD":
                        mma_floor = 4
                    elif Fdep == 5 and nreal == 3 and pure_fma:
                        mma_floor = 5
                    elif ctrls[i][5] == 1 and ctrls[q][5] == 2:
                        mma_floor = 4  # reuse-slot rotation
                    else:
                        mma_floor = 3
        elif q is not None and q > i + 1:
            ok, natsum = True, 0
            for kk in range(i + 1, q):
                rk = metas[kk][3]
                if rk in MIO or rk in ("MUFU", "F2FP") or \
                        rk in BRANCH_ROOTS or rk in SYNC_ROOTS or \
                        rk in ("EXIT", "RET", "CALL", "BAR", "NOP",
                               "BSSY") or (
                        ctrls[kk][4] and arch != "sm_120a"):
                    ok = False
                    break
                natsum += tbl.base_gap(metas[kk][2], rk)
            ok = ok and not any(metas[a][1] & metas[b][0]
                                for a in range(i + 1, q) for b in range(a + 1, q))
            F = T - natsum
            if ok and 2 <= F <= 4:
                mma_floor = F
            elif ok and F > 4 and ctrls[q - 1][1] == 1:
                mma_floor = 3
    return mma_floor, pending_tgt
