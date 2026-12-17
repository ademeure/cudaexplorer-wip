//! WAW and WAR floor query resolution (`query_waw`, `query_sb_waw`, `query_war`, `query_earlier_war`).

use sass_ir::{AccessFlags, PortId, TypedInst};
use sass_policy::TimingMode;

use crate::bundle::MinedBundle;
use crate::law::{norm_lop3, root_of};
use crate::query_raw::BoundFloor;
use crate::{
    is_valid_single_role, Cycles, DepKind, FloorAnswer, FloorProvenance, FloorQuery,
    TimingDb, TimingQueryOpts, ROLE_DEF, WARP_MMA_ROOTS,
};

/// Whether a clean WAR window may take the mined role fall (`war_role_falls`), a strict floor lowered for one read
/// role. Off in Rust: the fall applies only to a clean window, so a cover the reference keeps and Rust loses would
/// let Rust's floor go below the reference's. With it off, every WAR window keeps the strict floor, covered or not, so
/// a lost cover can only refuse more. It comes back on after the flip, once Rust keeps every cover the reference does
/// (the RET-edge carry, `callee_filters` and the back-edge own-barrier rules).
const TAKE_WAR_ROLE_FALLS: bool = false;

impl TimingDb {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dep_bundle_src(
        &self,
        bundle: &MinedBundle,
        cls: DepKind,
        first_inst: Option<&TypedInst>,
        second_inst: Option<&TypedInst>,
        psk: &str,
        csk: &str,
        pfs: &str,
        cfs: &str,
        clean: bool,
        role: Option<&str>,
        guard: bool,
        bank: &str,
        half: u8,
        opts: TimingQueryOpts,
        is_rep: bool,
    ) -> Option<(Cycles, &'static str, FloorProvenance)> {
        let mode = opts.mode;
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        let proot = root_of(pfs);
        let croot = root_of(cfs);
        let pair_k = format!("{pfs}|{cfs}");
        let sig_k = format!("{pn}|{cn}");
        let is_waw = cls == DepKind::Waw;

        let full_tbl = if is_waw { &bundle.full_waw } else { &bundle.full_war };
        let strict_tbl = if is_waw { &bundle.strict_waw } else { &bundle.strict_war };
        let filled_tbl = if is_waw { &bundle.filled_waw } else { &bundle.filled_war };
        let rootmax_tbl = if is_waw { &bundle.rootmax_waw } else { &bundle.rootmax_war };
        let classmax_tbl = if is_waw { &bundle.classmax_waw } else { &bundle.classmax_war };
        let cap_tbl = if is_waw { &bundle.cap_waw } else { &bundle.cap_war };
        let calib_tbl = if is_waw { &bundle.calib_waw } else { &bundle.calib_war };
        let ref_tbl = if is_waw { &bundle.reference_waw } else { &bundle.reference_war };

        let mut m: Option<Cycles> = None;
        let mut tier: &'static str = "";
        let mut prov = FloorProvenance::MinedContract;

        if let Some(&v) = full_tbl.get(&sig_k) {
            m = Some(v);
            tier = "mined";
        }
        let mut sm = strict_tbl.get(&pair_k).copied();
        let mut sm_src = "strict";
        // T2: war_role_falls requires ROLE_DEF, valid single role tag, and 4-tuple n>=30 / 3<=n_at<=n.
        if TAKE_WAR_ROLE_FALLS
            && !is_waw
            && clean
            && !guard
            && opts.allow_role_fall
            && matches!(bank, "R" | "UR" | "P" | "UP")
            && bundle.war_role_falls_def.as_deref() == Some(ROLE_DEF)
        {
            if let (Some(smv), Some(rl)) = (sm, role) {
                if is_valid_single_role(rl) {
                    let wk = format!("{pfs}|{rl}|{bank}|{cfs}");
                    if let Some(&[exp_sm, op_v, n_obs, n_at]) = bundle.war_role_falls.get(&wk) {
                        if smv as u32 == exp_sm
                            && op_v > 0
                            && op_v < exp_sm
                            && n_obs >= 30
                            && n_at >= 3
                            && n_at <= n_obs
                        {
                            if let Ok(ov) = Cycles::try_from(op_v) {
                                sm = Some(ov);
                                sm_src = "strict-role";
                            }
                        }
                    }
                }
            }
        }
        // Python's _dep_src reads a filled row only where it may estimate (clean, and not NOCAP)
        let use_estimates =
            clean && mode != TimingMode::Exact && !opts.fail_on_unknown_pair && opts.use_estimates;
        let mut used_filled = false;
        if sm.is_none() && use_estimates {
            if let Some(&fv) = filled_tbl.get(&pair_k) {
                sm = Some(fv);
                used_filled = true;
            }
        }
        if let Some(sv) = sm {
            if m.is_none_or(|cur| sv > cur) {
                m = Some(sv);
                tier = sm_src;
            }
        }
        if m.is_none() {
            if let Some(&rv) = ref_tbl.get(&pair_k) {
                m = Some(rv);
                tier = "reference";
            }
        }

        if m.is_none() {
            if let Some(fv) = self.fixed_fp64_law(pfs, bank, cfs, cls) {
                m = Some(fv);
                tier = "fp64law";
                prov = FloorProvenance::SiliconLaw;
            }
        }

        // A pair with no floor and no estimate (a covered window, or exact) takes the silicon law below and nothing
        // else, as Python's _dep_src stops there, before its class-conflict raise, and _dep then applies dep_law.
        let unknown = m.is_none() && !use_estimates;
        if m.is_none() && use_estimates {
            let cap = cap_tbl
                .get(proot)
                .copied()
                .unwrap_or(if is_waw { 15 } else { 8 });
            if let Some(&u) = rootmax_tbl.get(&format!("{proot}|{croot}")) {
                if u <= cap {
                    m = Some(u);
                    tier = "rootmax";
                } else {
                    m = Some(cap);
                    tier = "cap";
                }
            } else if let Some(&u) = classmax_tbl.get(proot) {
                if u <= cap {
                    m = Some(u);
                    tier = "classmax";
                } else {
                    m = Some(cap);
                    tier = "cap";
                }
            } else {
                m = Some(cap);
                tier = "cap";
            }
            prov = FloorProvenance::PipeClassCeiling;

            // T20: load class and class equivalence run only under pipe_extrapolation.
            if opts.pipe_extrapolation && !bundle.dep_class.is_empty() {
                let ps = self.pipe_candidates(pfs);
                if ps.len() == 1 {
                    let held = if is_waw {
                        self.write_held(pfs, first_inst, true)
                    } else {
                        self.war_read_held(pfs, first_inst)
                    };
                    if held {
                        let dcls = if is_waw { "waw" } else { "war" };
                        if let Some(&dc) = bundle.dep_class.get(&format!("{dcls}|{}|{croot}", ps[0])) {
                            if m.is_some_and(|cur| dc < cur) {
                                m = Some(dc);
                                tier = "depclass";
                            }
                        }
                    }
                }
            }

            if opts.pipe_extrapolation && !is_rep && matches!(tier, "cap" | "rootmax" | "classmax" | "depclass") {
                let rp = self.class_eq_members.get(pn);
                let rc = self.class_eq_members.get(cn);
                if rp.is_some() || rc.is_some() {
                    let (psk2, pfs2) = rp.map_or((pn, pfs), |(r, rf)| (r.as_str(), rf.as_str()));
                    let (csk2, cfs2) = rc.map_or((cn, cfs), |(r, rf)| (r.as_str(), rf.as_str()));
                    if let Some((m2, t2, _)) = self.dep_bundle_src(
                        bundle,
                        cls,
                        None,
                        None,
                        psk2,
                        csk2,
                        pfs2,
                        cfs2,
                        clean,
                        // Python's _class_equiv calls _dep_src without role or guard: the representative's own
                        // unguarded read, never the member's guard context.
                        None,
                        false,
                        bank,
                        0,
                        opts,
                        true,
                    ) {
                        // T10: admit only floor_queries' _EVIDENCE tiers, never "strict-role" or "classconflict". The
                        // representative's chain stops where _dep_src does, so it carries no dep_law "silicon".
                        if matches!(
                            t2,
                            "mined" | "strict" | "reference" | "nvceil" | "fp64law" | "brwar"
                        ) {
                            let ce = self.pair_ceiling(cls, pfs, cfs, "R", mode);
                            m = Some(ce.map_or(m2, |c| m2.max(c)));
                            tier = "classproven";
                            prov = FloorProvenance::MinedContract;
                        }
                    }
                }
            }
        }

        if m.is_some() && matches!(tier, "cap" | "rootmax" | "classmax" | "depclass") {
            if let Some(&cv) = calib_tbl.get(&pair_k) {
                if m.is_some_and(|cur| cv < cur) {
                    m = Some(cv);
                    tier = "calib";
                }
            }
            // T19: pair ceiling only lowers estimates, never a calibrated (`calib`) floor.
            if matches!(tier, "cap" | "rootmax" | "classmax" | "depclass") {
                if let Some(cv) = self.pair_ceiling(cls, pfs, cfs, "R", mode) {
                    if m.is_some_and(|cur| cv < cur) {
                        m = Some(cv);
                        tier = "nvceil";
                    }
                }
            }
        }

        let br_est = matches!(tier, "cap" | "rootmax" | "classmax" | "nvceil")
            || (guard && (tier == "depclass" || (tier == "strict" && used_filled)));
        if m.is_some() && !is_waw && br_est {
            if let Some(v) = self.branch_guard_war_floor(pfs, cfs, false) {
                let cur = m.unwrap();
                if v < cur {
                    m = Some(v);
                    tier = "brwar";
                    prov = FloorProvenance::SiliconLaw;
                } else if v > cur {
                    if let Some(rc) = self.branch_guard.raise_cap {
                        let up = v.min(rc);
                        if up > cur {
                            m = Some(up);
                            tier = "brwar";
                            prov = FloorProvenance::SiliconLaw;
                        }
                    }
                }
            } else if guard {
                if let Some(v) = self.branch_guard_war_floor(pfs, cfs, true) {
                    if m.is_some_and(|cur| v < cur) {
                        m = Some(v);
                        tier = "brwar";
                        prov = FloorProvenance::SiliconLaw;
                    }
                }
            }
        }

        for sig in [pn, cn] {
            if let Some(mems) = self.class_eq_conflicts.get(sig).filter(|_| !unknown) {
                let cv = if is_waw { mems.2 } else { mems.1 };
                if let Some(v) = cv {
                    if m.is_none_or(|cur| v > cur) {
                        m = Some(v);
                        tier = "classconflict";
                        prov = FloorProvenance::SiliconLaw;
                    }
                }
            }
        }

        // A class representative's chain ends here, where floor_queries' _dep_src does: the silicon dep_law and the
        // lowered floor below are _dep's, run on the member's answer only.
        if is_rep {
            return m.map(|v| (v, tier, prov));
        }
        // Silicon dep_law + WAW law (D156) + reference override + waw_lowered / war_lowered.
        let measured = self.dep_law(cls, pn, cn, bank, !clean);
        if let Some(mv) = measured {
            if m.is_none_or(|cur| mv > cur) {
                m = Some(mv);
                tier = "silicon";
                prov = FloorProvenance::SiliconLaw;
            }
        }
        if m.is_some() && tier != "mined" {
            let lowered_map = if is_waw { &self.waw_lowered } else { &self.war_lowered };
            if let Some(&lov) = lowered_map.get(&pair_k) {
                let full_v = full_tbl.get(&sig_k).copied();
                let lo = lov
                    .max(full_v.unwrap_or(0))
                    .max(measured.unwrap_or(0));
                if m.is_some_and(|cur| lo < cur) {
                    let (v, conflict_raised) = self.apply_class_eq_conflict(is_waw, pn, cn, lo);
                    m = Some(v);
                    if conflict_raised {
                        tier = "classconflict";
                        prov = FloorProvenance::SiliconLaw;
                    } else {
                        tier = "lowered";
                        prov = FloorProvenance::SiliconLoweredHardware;
                    }
                }
            }
        }
        if is_waw && m.is_some() && !opts.ultraslow && !opts.no_waw_law {
            if let Some(wl) = self.fixed_waw_law_floor(first_inst, second_inst, pfs, cfs, bank, half, true) {
                let floor_m = measured.map_or(wl, |mv| wl.max(mv));
                if m.is_some_and(|cur| floor_m < cur) {
                    let (v, conflict_raised) = self.apply_class_eq_conflict(true, pn, cn, floor_m);
                    m = Some(v);
                    tier = if conflict_raised { "classconflict" } else { "wawlaw" };
                    prov = FloorProvenance::SiliconLaw;
                }
            }
        }
        m.map(|v| (v, tier, prov))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dep_bundle(
        &self,
        bundle: &MinedBundle,
        cls: DepKind,
        first_inst: Option<&TypedInst>,
        second_inst: Option<&TypedInst>,
        psk: &str,
        csk: &str,
        pfs: &str,
        cfs: &str,
        clean: bool,
        role: Option<&str>,
        guard: bool,
        bank: &str,
        half: u8,
        opts: TimingQueryOpts,
    ) -> FloorQuery {
        let m_ans = self
            .dep_bundle_src(bundle, cls, first_inst, second_inst, psk, csk, pfs, cfs, clean, role, guard, bank, half, opts, false)
            .map(|(v, t, p)| BoundFloor {
                cycles: v,
                prov: p,
                rule: if cls == DepKind::Waw { "bundle.waw" } else { "bundle.war" },
                tier: t,
            });

        let mut bounded = if let Some(ref base_b) = bundle.base {
            let bm_ans = self
                .dep_bundle_src(base_b, cls, first_inst, second_inst, psk, csk, pfs, cfs, clean, role, guard, bank, half, opts, false)
                .map(|(v, t, p)| BoundFloor {
                    cycles: v,
                    prov: p,
                    rule: if cls == DepKind::Waw { "bundle.base.waw" } else { "bundle.base.war" },
                    tier: t,
                });
            let fig = match cls {
                DepKind::Waw => bundle.figures_waw.get(&format!("{pfs}|{cfs}")).copied(),
                DepKind::War => bundle.figures_war.get(&format!("{pfs}|{cfs}")).copied(),
                DepKind::Raw => None,
            };
            Self::apply_base_bound_tier(m_ans, bm_ans, fig)
        } else {
            m_ans
        };

        // round a loop the reference walks, never below the pair's pooled mined floor (`walked_loop`)
        if cls != DepKind::Raw && opts.walked_loop {
            let full = if cls == DepKind::Waw { &bundle.full_waw } else { &bundle.full_war };
            if let Some(&mined) = full.get(&format!("{}|{}", norm_lop3(psk), norm_lop3(csk))) {
                if bounded.is_none_or(|b| mined > b.cycles) {
                    bounded = Some(BoundFloor {
                        cycles: mined,
                        prov: FloorProvenance::MinedContract,
                        rule: if cls == DepKind::Waw { "bundle.loop_waw" } else { "bundle.loop_war" },
                        tier: "mined",
                    });
                }
            }
        }

        if clean
            && cls == DepKind::War
            && guard
            && role == Some("G-1h0")
            && opts.allow_role_fall
            && bundle.war_role_falls_def.as_deref() == Some(ROLE_DEF)
        {
            let pair_k = format!("{pfs}|{cfs}");
            if let Some(&smv) = bundle.strict_war.get(&pair_k) {
                let elig = bundle.war_role_falls.iter().any(|(wk, &[exp, op_v, n_obs, n_at])| {
                    let parts: Vec<&str> = wk.split('|').collect();
                    parts.len() == 4
                        && parts[0] == pfs
                        && is_valid_single_role(parts[1])
                        && parts[2] == bank
                        && parts[3] == cfs
                        && smv as u32 == exp
                        && op_v > 0
                        && op_v < exp
                        && n_obs >= 30
                        && n_at >= 3
                        && n_at <= n_obs
                });
                if elig {
                    let ps = self.pipe_candidates(pfs);
                    if ps.len() == 1 {
                        if let Some(rec) = self.branch_guard.guard_readers.get(&ps[0]) {
                            if rec.readers.contains(root_of(pfs)) && rec.sigs.contains_key(pfs) {
                                if let Some(&gv) = rec.pairs.get(&pair_k) {
                                    if gv > 0 && bounded.is_none_or(|b| gv > b.cycles) {
                                        bounded = Some(BoundFloor {
                                            cycles: gv,
                                            prov: FloorProvenance::SiliconLaw,
                                            rule: "guard_pair",
                                            tier: "guard_pair",
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        match bounded {
            Some(b) => FloorQuery::Floor(FloorAnswer {
                cycles: b.cycles,
                provenance: b.prov,
                rule_id: Some(b.rule),
            }),
            None if (opts.fail_on_unknown_pair || opts.mode == TimingMode::StrictFailClosed) && clean => {
                FloorQuery::UnknownRefused
            }
            None => FloorQuery::None,
        }
    }

    /// Fixed-latency WAW floor query.
    pub fn query_waw(
        &self,
        prod: &TypedInst,
        def1: &sass_ir::Access,
        cons: &TypedInst,
        def2: &sass_ir::Access,
        clean: bool,
        mode: TimingMode,
    ) -> FloorQuery {
        self.query_waw_with_opts(prod, def1, cons, def2, clean, TimingQueryOpts::from_mode(mode))
    }

    /// Policy-option-aware fixed-latency WAW floor query (`T13`, `T15`). A clean window a barrier can cover is never
    /// answered below its covered one (`FloorQuery::never_below_covered`).
    pub fn query_waw_with_opts(
        &self,
        prod: &TypedInst,
        def1: &sass_ir::Access,
        cons: &TypedInst,
        def2: &sass_ir::Access,
        clean: bool,
        opts: TimingQueryOpts,
    ) -> FloorQuery {
        let ans = self.waw_floor(prod, def1, cons, def2, clean, opts);
        if clean && opts.coverable {
            ans.never_below_covered(self.waw_floor(prod, def1, cons, def2, false, opts))
        } else {
            ans
        }
    }

    fn waw_floor(
        &self,
        prod: &TypedInst,
        def1: &sass_ir::Access,
        cons: &TypedInst,
        _def2: &sass_ir::Access,
        clean: bool,
        opts: TimingQueryOpts,
    ) -> FloorQuery {
        let bank = def1.cell.kind().as_str();
        let half = match def1.port {
            PortId::Dst { word, .. } if word > 0 => 1,
            _ => 0,
        };
        if let Some(ref bundle) = self.bundle {
            return self.dep_bundle(
                bundle,
                DepKind::Waw,
                Some(prod),
                Some(cons),
                &prod.sig_key,
                &cons.sig_key,
                &prod.full_sig,
                &cons.full_sig,
                clean,
                None,
                false,
                bank,
                half,
                opts,
            );
        }

        let pn = norm_lop3(&prod.sig_key);
        let cn = norm_lop3(&cons.sig_key);
        if !clean {
            if let Some(v) = self.dep_law(DepKind::Waw, pn, cn, bank, true) {
                return FloorQuery::Floor(FloorAnswer {
                    cycles: v,
                    provenance: FloorProvenance::SiliconLaw,
                    rule_id: Some("silicon.waw_floors"),
                });
            }
            return FloorQuery::None;
        }
        let mut best: Option<FloorAnswer> = None;
        if let Some(v) = self.dep_law(DepKind::Waw, pn, cn, bank, false) {
            best = Self::raise(best, v, FloorProvenance::SiliconLaw, Some("silicon.waw_floors"));
        }
        if let Some(&lov) = self.waw_lowered.get(&format!("{}|{}", prod.full_sig, cons.full_sig)) {
            let meas = best.map_or(0, |b| b.cycles);
            let lo = lov.max(meas);
            if best.is_some_and(|b| lo < b.cycles) {
                let (v, conflict_raised) = self.apply_class_eq_conflict(true, pn, cn, lo);
                best = Some(FloorAnswer {
                    cycles: v,
                    provenance: if conflict_raised {
                        FloorProvenance::SiliconLaw
                    } else {
                        FloorProvenance::SiliconLoweredHardware
                    },
                    rule_id: Some(if conflict_raised {
                        "silicon.class_equivalence"
                    } else {
                        "silicon.waw_lowered"
                    }),
                });
            }
        }
        if let Some(a) = best {
            return FloorQuery::Floor(a);
        }
        if opts.fail_on_unknown_pair || opts.mode == TimingMode::StrictFailClosed {
            return FloorQuery::UnknownRefused;
        }
        if opts.mode == TimingMode::Exact || !opts.use_estimates {
            return FloorQuery::None;
        }
        let pd = self.domain_measured_of(&prod.full_sig);
        let cd = self.domain_measured_of(&cons.full_sig);
        let lat = if pd != 0 && pd == cd { 2 } else { 4 };
        FloorQuery::Floor(FloorAnswer {
            cycles: lat,
            provenance: FloorProvenance::ConservativeFallback,
            rule_id: Some("fallback.waw"),
        })
    }

    /// Scoreboarded producer fixed WAW law (`IMMA` `bind_scoreboarded`).
    pub fn query_sb_waw(&self, prod: &TypedInst, cons: &TypedInst) -> Option<FloorAnswer> {
        let pn = norm_lop3(&prod.sig_key);
        let cn = norm_lop3(&cons.sig_key);
        // as dep_law and Python's waw_evidence: an MMA overwriter takes a wildcard row only if it says mma_overwriters
        let mma = WARP_MMA_ROOTS.contains(&cons.mnemonic.as_str());
        let e = self
            .dep_row(DepKind::Waw, pn, cn, "R", !mma)
            .or_else(|| self.dep_row(DepKind::Waw, pn, cn, "R", true).filter(|r| mma && r.mma_overwriters))?;
        if e.bind_scoreboarded {
            return Some(FloorAnswer {
                cycles: e.cycles,
                provenance: FloorProvenance::ScoreboardLaw,
                rule_id: Some("silicon.sb_waw"),
            });
        }
        None
    }

    /// Per-port fixed-latency WAR floor query.
    pub fn query_war(
        &self,
        reader: &TypedInst,
        use_: &sass_ir::Access,
        writer: &TypedInst,
        def: &sass_ir::Access,
        clean: bool,
        mode: TimingMode,
    ) -> FloorQuery {
        self.query_war_with_role_fall(reader, use_, writer, def, clean, mode, true)
    }

    /// Per-port fixed-latency WAR floor query with explicit control over exclusive-role WAR falls.
    #[allow(clippy::too_many_arguments)]
    pub fn query_war_with_role_fall(
        &self,
        reader: &TypedInst,
        use_: &sass_ir::Access,
        writer: &TypedInst,
        def: &sass_ir::Access,
        clean: bool,
        mode: TimingMode,
        allow_role_fall: bool,
    ) -> FloorQuery {
        let mut opts = TimingQueryOpts::from_mode(mode);
        opts.allow_role_fall = allow_role_fall;
        self.query_war_with_opts(reader, use_, writer, def, clean, opts)
    }

    /// Policy-option-aware per-port fixed-latency WAR floor query (`T2`, `T13`, `T15`). A clean window a barrier can
    /// cover is never answered below its covered one (`FloorQuery::never_below_covered`).
    pub fn query_war_with_opts(
        &self,
        reader: &TypedInst,
        use_: &sass_ir::Access,
        writer: &TypedInst,
        def: &sass_ir::Access,
        clean: bool,
        opts: TimingQueryOpts,
    ) -> FloorQuery {
        // a guard read in a loop the reference's loop walk takes is also asked as a data read (`walked_loop`)
        let as_data_too = opts.walked_loop && use_.port.is_guard();
        let floor = |window_clean: bool| {
            let ans = self.war_floor(reader, use_, writer, window_clean, opts, false);
            if as_data_too { ans.at_least(self.war_floor(reader, use_, writer, window_clean, opts, true)) } else { ans }
        };
        let ans = floor(clean);
        if clean && opts.coverable {
            ans.never_below_covered(floor(false))
        } else {
            ans
        }
    }

    /// The WAR floor of `reader`'s read `use_` against `writer`. With `as_data` a guard read is asked as the
    /// reference's loop walk asks it: as a data read of its register, with no role.
    fn war_floor(
        &self,
        reader: &TypedInst,
        use_: &sass_ir::Access,
        writer: &TypedInst,
        clean: bool,
        opts: TimingQueryOpts,
        as_data: bool,
    ) -> FloorQuery {
        // R2P D58 whole-bank read happens at issue, so it carries no WAR order.
        if use_.flags.contains(AccessFlags::WHOLE_BANK_READ) {
            return FloorQuery::None;
        }
        let bank = use_.cell.kind().as_str();
        let guard = use_.port.is_guard() && !as_data;
        let role = use_.role_tag();
        // the loop walk asks a data read with no role, so no role fall lowers it there; a guard read's role only
        // raises (guard_pair), and the guard read is asked as a data read beside it
        let ask_role = opts.allow_role_fall && !as_data && (guard || !opts.walked_loop);

        if let Some(ref bundle) = self.bundle {
            return self.dep_bundle(
                bundle,
                DepKind::War,
                Some(reader),
                Some(writer),
                &reader.sig_key,
                &writer.sig_key,
                &reader.full_sig,
                &writer.full_sig,
                clean,
                if ask_role { Some(&role) } else { None },
                guard,
                bank,
                0,
                opts,
            );
        }

        let rn = norm_lop3(&reader.sig_key);
        let wn = norm_lop3(&writer.sig_key);
        if !clean {
            if let Some(v) = self.dep_law(DepKind::War, rn, wn, bank, true) {
                return FloorQuery::Floor(FloorAnswer {
                    cycles: v,
                    provenance: FloorProvenance::SiliconLaw,
                    rule_id: Some("silicon.war_floors"),
                });
            }
            return FloorQuery::None;
        }
        let mut best: Option<FloorAnswer> = None;
        if let Some(v) = self.dep_law(DepKind::War, rn, wn, bank, false) {
            best = Self::raise(best, v, FloorProvenance::SiliconLaw, Some("silicon.war_floors"));
        }
        if let Some(bgw) = self.branch_guard_war_floor(&reader.full_sig, &writer.full_sig, guard) {
            best = Self::raise(
                best,
                bgw,
                FloorProvenance::SiliconLaw,
                Some("silicon.branch_guard_war"),
            );
        }
        if let Some(&lov) = self.war_lowered.get(&format!("{}|{}", reader.full_sig, writer.full_sig)) {
            let meas = best.map_or(0, |b| b.cycles);
            let lo = lov.max(meas);
            if best.is_some_and(|b| lo < b.cycles) {
                let (v, conflict_raised) = self.apply_class_eq_conflict(false, rn, wn, lo);
                best = Some(FloorAnswer {
                    cycles: v,
                    provenance: if conflict_raised {
                        FloorProvenance::SiliconLaw
                    } else {
                        FloorProvenance::SiliconLoweredHardware
                    },
                    rule_id: Some(if conflict_raised {
                        "silicon.class_equivalence"
                    } else {
                        "silicon.war_lowered"
                    }),
                });
            }
        }
        if let Some(a) = best {
            return FloorQuery::Floor(a);
        }
        if opts.fail_on_unknown_pair || opts.mode == TimingMode::StrictFailClosed {
            return FloorQuery::UnknownRefused;
        }
        if opts.mode == TimingMode::Exact || !opts.use_estimates {
            return FloorQuery::None;
        }
        FloorQuery::Floor(FloorAnswer {
            cycles: if guard { 2 } else { 1 },
            provenance: FloorProvenance::ConservativeFallback,
            rule_id: Some("fallback.war"),
        })
    }

    /// True if `reader` may bind as an earlier-reader WAR source (`queue_read` `e_bind`).
    pub fn reader_binds_earlier_war(&self, reader: &TypedInst) -> bool {
        !self.is_early_fixed_reader(reader) || self.war_reader_named(reader)
    }



    /// Earlier-reader WAR floor (`stall_floors.earlier_war_floor`, D95): physical `war_floors` law,
    /// else structural WAR cap (8) only when clean AND reader is late (`!is_early_fixed_reader`). A clean window a
    /// barrier can cover (`coverable`, as `TimingQueryOpts::coverable`) is never answered below its covered one
    /// (`FloorQuery::never_below_covered`).
    pub fn query_earlier_war(
        &self,
        reader: &TypedInst,
        use_: &sass_ir::Access,
        writer: &TypedInst,
        clean: bool,
        coverable: bool,
    ) -> Option<FloorAnswer> {
        let as_query = |a: Option<FloorAnswer>| a.map_or(FloorQuery::None, FloorQuery::Floor);
        let ans = self.earlier_war_floor(reader, use_, writer, clean);
        if !clean || !coverable {
            return ans;
        }
        match as_query(ans).never_below_covered(as_query(self.earlier_war_floor(reader, use_, writer, false))) {
            FloorQuery::Floor(a) => Some(a),
            FloorQuery::None | FloorQuery::UnknownRefused => None,
        }
    }

    fn earlier_war_floor(
        &self,
        reader: &TypedInst,
        use_: &sass_ir::Access,
        writer: &TypedInst,
        clean: bool,
    ) -> Option<FloorAnswer> {
        if use_.flags.contains(AccessFlags::WHOLE_BANK_READ) {
            return None;
        }
        let bank = use_.cell.kind().as_str();
        let kind = if use_.port.is_guard() && matches!(bank, "P" | "UP") {
            match bank {
                "P" => "P.G",
                _ => "UP.G",
            }
        } else {
            bank
        };
        if let Some(v) = self.dep_law(DepKind::War, &reader.sig_key, &writer.sig_key, kind, !clean) {
            return Some(FloorAnswer {
                cycles: v,
                provenance: FloorProvenance::SiliconLaw,
                rule_id: Some("silicon.war_floors"),
            });
        }
        let late = !self.is_early_fixed_reader(reader);
        if clean && late {
            return Some(FloorAnswer {
                cycles: 8,
                provenance: FloorProvenance::PipeClassCeiling,
                rule_id: Some("earlier_war.cap"),
            });
        }
        None
    }


}
