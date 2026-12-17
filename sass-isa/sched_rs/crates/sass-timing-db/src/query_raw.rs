//! RAW floor query resolution (`query_raw`, `query_sb_raw`, and bundle RAW evaluation).

use sass_ir::{Arch, LatencyClass, PortId, RegKind, TypedInst};
use sass_policy::TimingMode;

use crate::bundle::MinedBundle;
use crate::law::{later_register, norm_lop3, root_of, HwLawAnswer};
use crate::{
    Cycles, DepKind, FloorAnswer, FloorProvenance, FloorQuery, GuardWalk, TimingDb, TimingQueryOpts,
    CANONICAL_PRED_GUARD_READERS, DOPS_C, DOP_RAW_PRODUCERS, P_FAST_CONS, U2V_PRODUCERS,
    UMIO_CONSUMERS,
};

/// The pooled RAW keys (arch, producer sig key, register kind, consumer sig key, as `full_raw` keys a row) of
/// `floor_queries.HARDWARE_FALLS`, each with its entry's `before`, the floor the key had before the
/// fall, mirrored by hand (sass-isa/sched_rs/bridge_checks.py asks this scheduler for a read under each entry's
/// pooled key and fails on one it lets fall). Python lets the listed read `(sm_80, ULDC.64, UR, LDG.E.64)` fall to
/// its A100-confirmed 2 only at the hidden descriptor read's operand positions, on tables whose provenance cites the
/// entry, and holds every other read under the pooled key to the base answer (`_fall_held`), because
/// floors_full_v28's row `ULDC.64 -> LDG.64` holds the same fall, and in every path never below `before` (`_hold`).
/// This scheduler has neither the citation check nor the positions, so it fails closed: it gives no read under these
/// keys any fall, and holds each one to the base answer and never below `before`.
const HARDWARE_FALL_POOLED_RAW: &[(Arch, &str, &str, &str, Cycles)] = &[(Arch::Sm80, "ULDC.64", "UR", "LDG.64", 4)];

#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundFloor {
    pub cycles: Cycles,
    pub prov: FloorProvenance,
    pub rule: &'static str,
    #[allow(dead_code)]
    pub tier: &'static str,
}

impl TimingDb {
    pub(crate) fn figure_raw(&self, bundle: &MinedBundle, pfs: &str, kr: &str, cfs: &str, drole: &str, crole: &str) -> Option<Cycles> {
        let fk = format!("{pfs}|{kr}|{cfs}");
        let f = bundle.figures_raw.get(&fk).copied()?;
        let at_max = bundle.figures_raw_pos_max.get(&fk).copied();
        if at_max.is_some() {
            let specific = bundle.figures_raw_pos.get(&format!("{fk}|{drole}|{crole}")).copied();
            Some(specific.unwrap_or_else(|| at_max.unwrap().max(f)))
        } else {
            Some(f)
        }
    }

    /// The floor before the fall of the HARDWARE_FALL_POOLED_RAW key that is this RAW read's pooled key
    /// `psk|kind|csk`, None for a read under no listed key.
    fn hardware_fall_before(&self, psk: &str, kind: &str, csk: &str) -> Option<Cycles> {
        HARDWARE_FALL_POOLED_RAW
            .iter()
            .find(|&&(a, p, k, c, _)| a == self.arch && p == psk && k == kind && c == csk)
            .map(|&(.., before)| before)
    }

    pub(crate) fn apply_base_bound_tier(
        m: Option<BoundFloor>,
        bm: Option<BoundFloor>,
        fig: Option<Cycles>,
    ) -> Option<BoundFloor> {
        // L4: if the base bundle lacks the pair, keep the bundle's own measured answer `m`!
        let Some(b) = bm else {
            return m;
        };
        let Some(mv) = m else {
            let lo = fig.map_or(b.cycles, |f| b.cycles.min(f));
            return Some(if lo == b.cycles {
                b
            } else {
                BoundFloor {
                    cycles: lo,
                    prov: FloorProvenance::MinedContract,
                    rule: "figure",
                    tier: "figure",
                }
            });
        };
        if mv.cycles > b.cycles {
            return Some(b);
        }
        if mv.cycles == b.cycles
            && mv.prov == FloorProvenance::PipeClassCeiling
            && b.prov != FloorProvenance::PipeClassCeiling
        {
            return Some(b);
        }
        if let Some(f) = fig {
            let lo = b.cycles.min(f);
            if mv.cycles < lo {
                return Some(BoundFloor {
                    cycles: lo,
                    prov: mv.prov,
                    rule: mv.rule,
                    tier: "figure",
                });
            }
            if mv.cycles == f && f <= b.cycles && mv.prov == FloorProvenance::PipeClassCeiling {
                return Some(BoundFloor {
                    cycles: mv.cycles,
                    prov: FloorProvenance::MinedContract,
                    rule: "figure",
                    tier: "figure",
                });
            }
        }
        Some(mv)
    }

    #[cfg(test)]
    pub(crate) fn apply_base_bound(
        m: Option<(Cycles, FloorProvenance, &'static str)>,
        bm: Option<(Cycles, FloorProvenance, &'static str)>,
        fig: Option<Cycles>,
    ) -> Option<(Cycles, FloorProvenance, &'static str)> {
        let wrap = |x: (Cycles, FloorProvenance, &'static str)| BoundFloor {
            cycles: x.0,
            prov: x.1,
            rule: x.2,
            tier: "",
        };
        Self::apply_base_bound_tier(m.map(wrap), bm.map(wrap), fig)
            .map(|out| (out.cycles, out.prov, out.rule))
    }

    /// Inferred, raise-only: fixed-latency D-op result into DMMA on `sm_100a` (T4).
    pub(crate) fn dmma_dop_floor(&self, pfs: &str, cfs: &str, kr: &str) -> Option<Cycles> {
        if self.arch == Arch::Sm100a
            && kr == "R"
            && root_of(cfs) == "DMMA"
            && DOP_RAW_PRODUCERS.contains(&root_of(pfs))
        {
            Some(11)
        } else {
            None
        }
    }

    /// Raw floor backed by `MinedBundle` (exact `PairFloors::raw` semantics).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn raw_bundle_src(
        &self,
        bundle: &MinedBundle,
        prod: Option<&TypedInst>,
        psk: &str,
        kind: &str,
        csk: &str,
        pfs: &str,
        kr: &str,
        cfs: &str,
        drole: &str,
        crole: &str,
        clean: bool,
        opts: TimingQueryOpts,
        is_rep: bool,
    ) -> Option<(Cycles, &'static str, FloorProvenance)> {
        let mode = opts.mode;
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        let proot = root_of(pfs);
        let croot = root_of(cfs);
        let cc = if croot.ends_with("MMA") || matches!(croot, "UTCCP" | "UTCBAR") {
            "MMA"
        } else {
            "OTHER"
        };

        // Tag strings match PairFloors tiers:
        // "mined", "strict", "prod_lat", "fp64law", "cap", "rootmax", "classmax", "pipeclass",
        // "classproven", "fp64cons", "bankread", "calib", "nvceil", "guard", "guard_ruled",
        // "guard_silicon", "silicon"
        let mut m: Option<Cycles> = None;
        let mut tier: &'static str = "";
        let mut prov = FloorProvenance::MinedContract;

        let raise_t = |m: &mut Option<Cycles>,
                       tier: &mut &'static str,
                       prov: &mut FloorProvenance,
                       val: Option<Cycles>,
                       t: &'static str,
                       p: FloorProvenance| {
            if let Some(v) = val {
                if m.is_none_or(|cur| v > cur) {
                    *m = Some(v);
                    *tier = t;
                    *prov = p;
                }
            }
        };
        let lower_t = |m: &mut Option<Cycles>,
                       tier: &mut &'static str,
                       prov: &mut FloorProvenance,
                       val: Option<Cycles>,
                       t: &'static str,
                       p: FloorProvenance| {
            if let (Some(v), Some(cur)) = (val, *m) {
                if v < cur {
                    *m = Some(v);
                    *tier = t;
                    *prov = p;
                }
            }
        };

        raise_t(
            &mut m,
            &mut tier,
            &mut prov,
            bundle.full_raw.get(&format!("{pn}|{kind}|{cn}")).copied(),
            "mined",
            FloorProvenance::MinedContract,
        );
        // Python's _raw_src takes a filled row as its strict one where it may estimate (clean, and not NOCAP), as on
        // WAW and WAR, and every later step reads it so: the raise, the census guard law and both guard bounds.
        let use_estimates =
            clean && mode != TimingMode::Exact && !opts.fail_on_unknown_pair && opts.use_estimates;
        let sm = bundle.strict_raw.get(&format!("{pfs}|{kr}|{cfs}")).copied().or_else(|| {
            if use_estimates {
                bundle.filled_raw.get(&format!("{pfs}|{kr}|{cfs}")).copied()
            } else {
                None
            }
        });
        raise_t(
            &mut m,
            &mut tier,
            &mut prov,
            sm,
            "strict",
            FloorProvenance::MinedContract,
        );

        let pl = bundle
            .prod_lat
            .get(&format!("{pfs}|{cc}|{kr}"))
            .or_else(|| bundle.prod_lat.get(&format!("{pfs}|*|{kr}")))
            .or_else(|| bundle.prod_lat_root.get(&format!("{proot}|{cc}|{kr}")))
            .or_else(|| bundle.prod_lat_root.get(&format!("{proot}|*|{kr}")))
            .copied();

        let half = Cycles::from(later_register(drole));
        let ref_val = bundle
            .reference_raw
            .get(&format!("{pfs}|{kr}|{cfs}|{half}"))
            .or_else(|| bundle.reference_raw.get(&format!("{pfs}|{kr}|{cfs}")))
            .copied();
        if m.is_none() {
            raise_t(
                &mut m,
                &mut tier,
                &mut prov,
                ref_val,
                "reference",
                FloorProvenance::MinedContract,
            );
        }
        if m.is_none() {
            raise_t(
                &mut m,
                &mut tier,
                &mut prov,
                self.fixed_fp64_law(pfs, kr, cfs, DepKind::Raw),
                "fp64law",
                FloorProvenance::SiliconLaw,
            );
        }

        if m.is_none() && use_estimates {
            let cap = bundle
                .classcap_full_raw
                .get(&format!("{pfs}|{kr}"))
                .or_else(|| bundle.cap_raw.get(&format!("{proot}|{kr}")))
                .copied()
                .unwrap_or(16);
            if let Some(&u) = bundle.rootmax_raw.get(&format!("{proot}|{kr}|{croot}")) {
                if u <= cap {
                    m = Some(u);
                    tier = "rootmax";
                } else {
                    m = Some(cap);
                    tier = "cap";
                }
            } else if let Some(&u) = bundle.classmax_raw.get(&format!("{proot}|{kr}")) {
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

            let mut lowered = false;
            if opts.pipe_extrapolation {
                let cf = self.pipe_class_floor(pn, cn, kr, drole, crole);
                if let Some(cfv) = cf {
                    if tier == "cap" {
                        m = Some(cfv);
                        tier = "pipeclass";
                    } else if m.is_some_and(|cur| cfv < cur)
                        && self.pipe_pooled(bundle, pn, pfs, cn, kr, prod)
                    {
                        m = Some(cfv);
                        tier = "pipeclass";
                        lowered = true;
                    }
                } else if tier == "cap" {
                    raise_t(
                        &mut m,
                        &mut tier,
                        &mut prov,
                        self.pipe_class_raise(pn, cn, kr, crole),
                        "pipeclass",
                        FloorProvenance::PipeClassCeiling,
                    );
                }
                if matches!(tier, "cap" | "rootmax" | "classmax") || lowered {
                    raise_t(
                        &mut m,
                        &mut tier,
                        &mut prov,
                        self.pipe_class_bound(pn, cn, kr, drole, crole),
                        "pipeclass",
                        FloorProvenance::PipeClassCeiling,
                    );
                }
            }

            // T20: class equivalence runs only when pipe_extrapolation is enabled.
            if opts.pipe_extrapolation && !is_rep && matches!(tier, "cap" | "rootmax" | "classmax" | "pipeclass") {
                let rp = self.class_eq_members.get(pn);
                let rc = self.class_eq_members.get(cn);
                if rp.is_some() || rc.is_some() {
                    let (psk2, pfs2) = rp.map_or((pn, pfs), |(r, rf)| (r.as_str(), rf.as_str()));
                    let (csk2, cfs2) = rc.map_or((cn, cfs), |(r, rf)| (r.as_str(), rf.as_str()));
                    if let Some((m2, t2, _)) = self.raw_bundle_src(
                        bundle,
                        None,
                        psk2,
                        kind,
                        csk2,
                        pfs2,
                        kr,
                        cfs2,
                        drole,
                        crole,
                        clean,
                        opts,
                        true,
                    ) {
                        // T10: admit only floor_queries' _EVIDENCE tiers, never a law raise ("law", "guard_silicon",
                        // "bankread", "classconflict"). "silicon" is a measured or producer silicon floor here.
                        if matches!(
                            t2,
                            "mined" | "strict" | "reference" | "nvceil" | "prod_lat" | "fp64law" | "fp64cons" | "silicon"
                        ) {
                            let ce = self.pair_ceiling(DepKind::Raw, pfs, cfs, kind, mode);
                            m = Some(ce.map_or(m2, |c| m2.max(c)));
                            tier = "classproven";
                            prov = FloorProvenance::MinedContract;
                        }
                    }
                }
            }
        }

        let is_est = |t: &str| matches!(t, "cap" | "rootmax" | "classmax" | "pipeclass");
        if (m.is_none() || is_est(tier)) && DOPS_C.contains(&croot) && m.is_none_or(|x| x < 6) {
            m = Some(6);
            tier = "fp64cons";
            prov = FloorProvenance::SiliconLaw;
        }
        let br = self.bank_read_floor(proot, kind, croot, kr);
        if let Some((bv, true)) = br {
            if m.is_none() || is_est(tier) {
                m = Some(bv);
                tier = "bankread";
                prov = FloorProvenance::SiliconLaw;
            }
        }
        if m.is_some() && is_est(tier) {
            lower_t(
                &mut m,
                &mut tier,
                &mut prov,
                bundle.calib_raw.get(&format!("{pfs}|{kr}|{cfs}")).copied(),
                "calib",
                FloorProvenance::MinedContract,
            );
        }
        if m.is_some() && is_est(tier) {
            lower_t(
                &mut m,
                &mut tier,
                &mut prov,
                self.pair_ceiling(DepKind::Raw, pfs, cfs, kind, mode),
                "nvceil",
                FloorProvenance::MinedContract,
            );
        }
        if !is_rep && matches!(tier, "classproven" | "calib" | "nvceil") && DOPS_C.contains(&croot) {
            if m.is_some_and(|x| x < 6) {
                m = Some(6);
                tier = "fp64cons";
                prov = FloorProvenance::SiliconLaw;
            }
        }

        let (gl_raw, is_gl_census) = if kr == "P.G" && mode != TimingMode::Exact && !opts.ultraslow {
            self.guard_law_floor(pfs, cfs)
        } else {
            (None, false)
        };
        if kr == "P.G" && mode != TimingMode::Exact && !opts.ultraslow {
            if let Some(mut gl) = gl_raw {
                if is_gl_census {
                    if let Some(smv) = sm {
                        gl = gl.max(smv);
                    }
                    if m.is_none_or(|cur| gl < cur) {
                        m = Some(gl);
                        tier = "guard";
                        prov = FloorProvenance::SiliconLaw;
                    }
                } else {
                    m = Some(gl);
                    tier = "guard";
                    prov = FloorProvenance::SiliconLaw;
                }
            }
            if !is_rep && bundle.base.is_some() {
                if let Some(mut rl) = self.guard_ruled_floor(pfs, cfs) {
                    if m.is_some() && is_est(tier) {
                        rl = self.guard_bound(bundle, rl, pfs, kind, kr, cfs, drole, crole, sm, gl_raw);
                        if m.is_some_and(|cur| rl < cur) {
                            m = Some(rl);
                            tier = "guard_ruled";
                            prov = FloorProvenance::SiliconLaw;
                        }
                    }
                }
            }
        }

        let mut gs_bound: Option<Cycles> = None;
        if matches!(kr, "P.G" | "UP.G") && !is_rep && mode != TimingMode::Exact && bundle.base.is_some() {
            if let Some(gs_raw) = self.guard_silicon_floor(pn, cn, pfs, cfs) {
                let gl_arg = if kr == "P.G" { gl_raw } else { None };
                let gs = self.guard_bound(bundle, gs_raw, pfs, kind, kr, cfs, drole, crole, sm, gl_arg);
                gs_bound = Some(gs);
                if m.is_some() && is_est(tier) && m.is_some_and(|cur| gs < cur) {
                    m = Some(gs);
                    tier = "guard_silicon";
                    prov = FloorProvenance::SiliconLaw;
                }
            }
        }

        raise_t(&mut m, &mut tier, &mut prov, pl, "prod_lat", FloorProvenance::MinedContract);

        // Silicon / NVIDIA-minimum raise-only floors.
        let (base_meas, fuzz_v, _) = self.raw_pair_floor(pn, cn, kind);
        let pos_v = self.position_floor(pn, cn, kind, Some(drole), Some(crole));
        let mut measured = match (base_meas, pos_v) {
            (Some(b), Some(pf)) => {
                if pf < b && self.position_proven(pn, cn, kind, drole, crole) {
                    Some(pf)
                } else {
                    Some(b.max(pf))
                }
            }
            (Some(b), None) => Some(b),
            (None, Some(pf)) => Some(pf),
            (None, None) => None,
        };
        let mut fuzz_floor: Option<Cycles> = None;
        if let Some(mv) = measured {
            if kind != "R" {
                if let Some(fz) = fuzz_v {
                    if mv < fz {
                        let ff = if kr == "P.G" && is_gl_census {
                            gl_raw.map_or(fz, |g| fz.min(g))
                        } else {
                            fz
                        };
                        fuzz_floor = Some(ff);
                        measured = Some(mv.max(ff));
                    }
                }
            }
        }
        let mut used_sil_guard = false;
        if let (Some(gs), Some(mv)) = (gs_bound, measured) {
            if mv > gs {
                let mined_v = bundle.full_raw.get(&format!("{pn}|{kind}|{cn}")).copied().unwrap_or(0);
                let cls_v = self.class_raw_floor(pn, cn, kind).unwrap_or(0);
                let pf_v = pos_v.unwrap_or(0);
                let capped = gs.max(mined_v).max(fuzz_floor.unwrap_or(0)).max(cls_v).max(pf_v);
                if capped < mv {
                    measured = Some(capped);
                    used_sil_guard = true;
                }
            }
        }
        if let Some(mv) = measured {
            if m.is_none_or(|cur| mv > cur) {
                m = Some(mv);
                tier = if used_sil_guard { "guard_silicon" } else { "silicon" };
                prov = if used_sil_guard {
                    FloorProvenance::SiliconLaw
                } else if pos_v.is_some_and(|pv| pv == mv) {
                    FloorProvenance::SiliconPositionFloor
                } else {
                    FloorProvenance::SiliconLaw
                };
            }
        }

        raise_t(
            &mut m,
            &mut tier,
            &mut prov,
            self.raw_prod_floor(pfs, kind, cn),
            "silicon",
            FloorProvenance::SiliconProdFloor,
        );
        if kind == "UR" {
            if let Some((urv, _)) = self.ur_class_min(pn, cn) {
                raise_t(&mut m, &mut tier, &mut prov, Some(urv), "law", FloorProvenance::SiliconLaw);
            }
        }
        for sig in [pn, cn] {
            if let Some((Some(cv), _, _)) = self.class_eq_conflicts.get(sig) {
                raise_t(&mut m, &mut tier, &mut prov, Some(*cv), "classconflict", FloorProvenance::SiliconLaw);
            }
        }
        if let Some((bv, _)) = br {
            raise_t(&mut m, &mut tier, &mut prov, Some(bv), "bankread", FloorProvenance::SiliconLaw);
        }
        if self.arch == Arch::Sm120a && kind == "R" && pfs == cfs && drole.starts_with("d0h") {
            if let Some(av) = Self::mma_acc_contract(pfs) {
                if let Some(dh) = drole.strip_prefix("d0h") {
                    if crole == format!("D2h{dh}") {
                        raise_t(&mut m, &mut tier, &mut prov, Some(av), "law", FloorProvenance::SiliconLaw);
                    }
                }
            }
        }
        // In floor_queries' raw chain's order: the DSETP law takes the floor's place, the D-op and
        // IMMA laws only raise it (T3), and then the D-op into DMMA law does (T4).
        if let Some(c) = self.chain_sb_raw(pfs, kind, kr, cfs, drole) {
            if proot == "DSETP" {
                m = Some(c);
                tier = "law";
                prov = FloorProvenance::ScoreboardLaw;
            } else {
                raise_t(&mut m, &mut tier, &mut prov, Some(c), "law", FloorProvenance::ScoreboardLaw);
            }
        }
        if let Some(dv) = self.dmma_dop_floor(pfs, cfs, kr) {
            raise_t(&mut m, &mut tier, &mut prov, Some(dv), "law", FloorProvenance::SiliconLaw);
        }

        m.map(|v| (v, tier, prov))
    }

    /// Layer-1 + Layer-2 + Layer-3 per-port fixed RAW floor query.
    pub fn query_raw(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
        clean: bool,
        mode: TimingMode,
    ) -> FloorQuery {
        self.query_raw_with_opts(prod, def, cons, use_, clean, TimingQueryOpts::from_mode(mode))
    }

    /// Policy-option-aware per-port fixed RAW floor query (`T1`, `T8`, `T9`, `T13`, `T14`). A clean window a barrier
    /// can cover is never answered below its covered one (`FloorQuery::never_below_covered`).
    pub fn query_raw_with_opts(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
        clean: bool,
        opts: TimingQueryOpts,
    ) -> FloorQuery {
        let ans = self.raw_floor(prod, def, cons, use_, clean, opts);
        if clean && opts.coverable {
            ans.never_below_covered(self.raw_floor(prod, def, cons, use_, false, opts))
        } else {
            ans
        }
    }

    fn raw_floor(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
        clean: bool,
        opts: TimingQueryOpts,
    ) -> FloorQuery {
        let mode = opts.mode;
        let rk = use_.cell.kind();
        let kr = match (rk, use_.port.is_guard()) {
            (RegKind::P, true) => "P.G",
            (RegKind::P, false) => "P.D",
            (RegKind::UP, true) => "UP.G",
            (RegKind::UP, false) => "UP.D",
            (RegKind::UR, _) => "UR",
            _ => "R",
        };
        let drole = def.role_tag();
        let crole = use_.role_tag();

        if let Some(ref bundle) = self.bundle {
            let psk = norm_lop3(&prod.sig_key);
            let csk = norm_lop3(&cons.sig_key);
            let m_ans = self
                .raw_bundle_src(
                    bundle,
                    Some(prod),
                    psk,
                    rk.as_str(),
                    csk,
                    &prod.full_sig,
                    kr,
                    &cons.full_sig,
                    &drole,
                    &crole,
                    clean,
                    opts,
                    false,
                )
                .map(|(v, t, p)| BoundFloor {
                    cycles: v,
                    prov: p,
                    rule: "bundle.raw",
                    tier: t,
                });
            let bm_ans = bundle.base.as_ref().and_then(|base_b| {
                self.raw_bundle_src(
                    base_b,
                    Some(prod),
                    psk,
                    rk.as_str(),
                    csk,
                    &prod.full_sig,
                    kr,
                    &cons.full_sig,
                    &drole,
                    &crole,
                    clean,
                    opts,
                    false,
                )
                .map(|(v, t, p)| BoundFloor {
                    cycles: v,
                    prov: p,
                    rule: "bundle.base.raw",
                    tier: t,
                })
            });
            let held_before = self.hardware_fall_before(psk, rk.as_str(), csk);
            let bounded = match bm_ans {
                Some(b) => {
                    // Fail-closed: a read under a HARDWARE_FALLS pooled key takes the base answer as
                    // its figure, so the bound ends it at the base answer and never below
                    let fig = match held_before {
                        Some(_) => Some(b.cycles),
                        None => self.figure_raw(bundle, &prod.full_sig, kr, &cons.full_sig, &drole, &crole),
                    };
                    Self::apply_base_bound_tier(m_ans, bm_ans, fig)
                }
                // no base answer to hold to (tables floor_classes never lowered, FLOORS_STRICT's A/B lever, or a base
                // without the pair): the bound keeps `m`
                None => m_ans,
            };
            // After the bound: a read under a HARDWARE_FALLS pooled key never ends below the floor its key
            // had before the fall, even where there is no base answer or the base's own pooled row fell
            // (floor_queries._hold)
            let mut bounded = match held_before {
                Some(before) if bounded.is_none_or(|v| v.cycles < before) => Some(BoundFloor {
                    cycles: before,
                    prov: FloorProvenance::MinedContract,
                    rule: "bundle.raw.held_before",
                    tier: "held-before-fall",
                }),
                _ => bounded,
            };

            if clean && bounded.is_none() && (opts.fail_on_unknown_pair || mode == TimingMode::StrictFailClosed) {
                return FloorQuery::UnknownRefused;
            }

            // T1: LAW_CLAMP (with pooled class_law_value) on all non-Exact modes when floor known or clean.
            if mode != TimingMode::Exact && (bounded.is_some() || clean) {
                if let Some(lc_v) = self.query_law_clamp_raw(prod, def, cons, use_, opts.dual_use) {
                    if bounded.is_none_or(|b| lc_v > b.cycles) {
                        bounded = Some(BoundFloor {
                            cycles: lc_v,
                            prov: FloorProvenance::SiliconLaw,
                            rule: "law:timing",
                            tier: "law:timing",
                        });
                    }
                }
            }

            let mut hw_exempt_contract = false;
            if mode == TimingMode::Hardware {
                let hw_decision: Option<(Cycles, bool)> =
                    if opts.dual_use && matches!(rk, RegKind::P | RegKind::UP) {
                        let a0 = self.query_hardware_law_raw_guard(prod, def, cons, use_, Some(false));
                        let a1 = self.query_hardware_law_raw_guard(prod, def, cons, use_, Some(true));
                        match (a0, a1) {
                            (Some(d0), Some(d1)) => {
                                let (v0, m0) = match d0 {
                                    HwLawAnswer::Measured(v) => (v, true),
                                    HwLawAnswer::RaiseOnly(v) => (v, false),
                                };
                                let (v1, m1) = match d1 {
                                    HwLawAnswer::Measured(v) => (v, true),
                                    HwLawAnswer::RaiseOnly(v) => (v, false),
                                };
                                let (kr0, kr1) = if rk == RegKind::P {
                                    ("P.D", "P.G")
                                } else {
                                    ("UP.D", "UP.G")
                                };
                                let sampled = self.pair_is_nvidia_sampled(prod, cons, rk.as_str(), kr0)
                                    && self.pair_is_nvidia_sampled(prod, cons, rk.as_str(), kr1);
                                Some((v0.max(v1), m0 && m1 && sampled))
                            }
                            _ => None,
                        }
                    } else {
                        self.query_hardware_law_raw_guard(prod, def, cons, use_, None)
                            .map(|hw_ans| {
                                let sampled = self.pair_is_nvidia_sampled(prod, cons, rk.as_str(), kr);
                                match hw_ans {
                                    HwLawAnswer::Measured(v) => (v, sampled),
                                    HwLawAnswer::RaiseOnly(v) => (v, false),
                                }
                            })
                    };

                if let Some((raw_tgt, allow_lower)) = hw_decision {
                    let sil_min = self.silicon_measured_raw_floor(prod, def, cons, use_);
                    let tgt = sil_min.map_or(raw_tgt, |s| raw_tgt.max(s));
                    bounded = match bounded {
                        Some(b) => {
                            if allow_lower && tgt < b.cycles {
                                hw_exempt_contract = true;
                                Some(BoundFloor {
                                    cycles: tgt,
                                    prov: FloorProvenance::SiliconLoweredHardware,
                                    rule: "silicon.hardware_law",
                                    tier: "silicon.hardware_law",
                                })
                            } else if tgt > b.cycles {
                                Some(BoundFloor {
                                    cycles: tgt,
                                    prov: FloorProvenance::SiliconLaw,
                                    rule: if allow_lower {
                                        "silicon.hardware_law"
                                    } else {
                                        "silicon.hardware_law_bound"
                                    },
                                    tier: "silicon.hardware_law",
                                })
                            } else {
                                Some(b)
                            }
                        }
                        None => None,
                    };
                }
            }
            let active_contract = if mode != TimingMode::Exact && !hw_exempt_contract {
                self.query_contract_raw(prod, def, cons, use_)
            } else {
                None
            };
            if let Some(cf) = active_contract {
                if bounded.is_none_or(|b| cf > b.cycles) {
                    bounded = Some(BoundFloor {
                        cycles: cf,
                        prov: FloorProvenance::SiliconLaw,
                        rule: "contract_positions",
                        tier: "contract_positions",
                    });
                }
            }
            if opts.guard_walk == GuardWalk::Raise && (clean || bounded.is_some() || prod.ctrl.write_bar == 7) {
                if let Some(gwl) = self.guard_walk_latency(prod, cons, use_) {
                    if bounded.is_none_or(|b| gwl > b.cycles) {
                        bounded = Some(BoundFloor {
                            cycles: gwl,
                            prov: FloorProvenance::SiliconLaw,
                            rule: crate::GUARD_WALK_RULE,
                            tier: "guard_walk",
                        });
                    }
                }
            }
            return match bounded {
                Some(b) => FloorQuery::Floor(FloorAnswer {
                    cycles: b.cycles,
                    provenance: b.prov,
                    rule_id: Some(b.rule),
                }),
                None => FloorQuery::None,
            };
        }

        // Standalone Layer-1 + ContractPositions + Layer-3 fallback when no MinedBundle is present.
        let mut best: Option<FloorAnswer> = None;
        // A fixed override's route that may not answer alone: it raises whatever answer the query gives.
        let mut held_route: Option<FloorAnswer> = None;
        match rk {
            RegKind::P if prod.mnemonic == "DSETP" => {}
            RegKind::P => {
                let is_guard_read = use_.port.is_guard()
                    || self.law.pred_guard_readers.contains(&cons.mnemonic)
                    || CANONICAL_PRED_GUARD_READERS.contains(&cons.mnemonic.as_str());
                if is_guard_read {
                    let (gl, _) = if mode != TimingMode::Exact && !opts.ultraslow {
                        self.guard_law_floor(&prod.full_sig, &cons.full_sig)
                    } else {
                        (None, false)
                    };
                    let prod_64 = prod
                        .sig_key
                        .split('.')
                        .any(|m| matches!(m, "64" | "S64" | "U64"));
                    let fallback = if prod_64 {
                        self.law.pred_guard64.unwrap_or(self.law.pred_guard)
                    } else {
                        self.law.pred_guard
                    };
                    best = Self::raise(
                        best,
                        gl.unwrap_or(fallback),
                        FloorProvenance::SiliconLaw,
                        Some("law.predicate.guard"),
                    );
                } else {
                    let base = if P_FAST_CONS.contains(&cons.mnemonic.as_str()) {
                        self.law.pred_data
                    } else {
                        13
                    };
                    best = Self::raise(
                        best,
                        base,
                        FloorProvenance::SiliconLaw,
                        Some("law.predicate.data"),
                    );
                }
            }
            RegKind::UP => {
                if cons.mnemonic == "BRA" && use_.port.is_guard() {
                    best = Self::raise(
                        best,
                        self.law.upred_bra,
                        FloorProvenance::SiliconLaw,
                        Some("law.upredicate.bra"),
                    );
                } else if use_.port.is_guard() {
                    best = Self::raise(
                        best,
                        self.law.upred_guard,
                        FloorProvenance::SiliconLaw,
                        Some("law.upredicate.guard"),
                    );
                } else {
                    best = Self::raise(
                        best,
                        self.law.upred_data,
                        FloorProvenance::SiliconLaw,
                        Some("law.upredicate.data"),
                    );
                }
            }
            RegKind::UR => {
                if prod.mnemonic == "UMOV" && cons.mnemonic.starts_with('U') {
                    best = Self::raise(best, 2, FloorProvenance::SiliconLaw, Some("law.umov_u2u"));
                } else if cons.mnemonic.starts_with('U') && prod.mnemonic.starts_with('U') {
                    best = Self::raise(best, 4, FloorProvenance::SiliconLaw, Some("law.u2u"));
                } else if U2V_PRODUCERS.contains(&prod.mnemonic.as_str())
                    && !cons.mnemonic.starts_with('U')
                    && cons.mnemonic != "R2UR"
                {
                    let min_u2v = if prod.mnemonic == "UMOV" { 2 } else { 6 };
                    best = Self::raise(best, min_u2v, FloorProvenance::SiliconLaw, Some("law.u2v"));
                }
                if UMIO_CONSUMERS.contains(&cons.mnemonic.as_str()) && prod.mnemonic != "UMOV" {
                    best = Self::raise(best, 8, FloorProvenance::SiliconLaw, Some("law.umio"));
                }
                if let Some((urv, tag)) = self.ur_class_min(&prod.sig_key, &cons.sig_key) {
                    best = Self::raise(best, urv, FloorProvenance::SiliconLaw, Some(tag));
                }
            }
            RegKind::R => {
                if prod.mnemonic == "R2UR" && cons.mnemonic.starts_with('U') {
                    best = Self::raise(
                        best,
                        self.law.r2ur_lat,
                        FloorProvenance::PerPortOverride,
                        Some("law.r2ur"),
                    );
                } else if self
                    .law
                    .lookup_fixed_override(
                        &prod.full_sig,
                        Self::first_dest_kind(prod).or(Some(def.cell.kind())),
                    )
                    .is_some()
                {
                    // Per-port pair tables win first, then the producer's fixed_override route
                    // (`resolve.py` lines 1185, 1204, 3067). In Exact the answer stands, measured or not and
                    // whatever the pipe extrapolation, because Python's exact Scheduler raises its prediction
                    // to every answer the law gives (`LAW_BASE`: `hardware_timing.law_clamp` under
                    // `LAW_FLOOR_PROFILE`). In the other modes an unmeasured answer stands alone only as a bound
                    // into a reader on fixed units, as an earlier version did. Otherwise Python still runs its estimate
                    // tier for the unknown pair and the law only raises that estimate, so here the unmeasured
                    // answer only raises the answer the query ends with. A far route (`latf`) only raises too,
                    // measured or not: that earlier version read none, so it never answered alone. When not on fixed units,
                    // pipe-pair extrapolation can raise above the route or wide bound, never undercut it.
                    if let Some((v, meas, tag)) =
                        self.standalone_fixed_override_raw(prod, def, cons, use_)
                    {
                        let answers_alone = (meas && tag != "raw_far")
                            || mode == TimingMode::Exact
                            || (self.cons_on_fixed(cons)
                                && matches!(tag, "class_b_bound" | "wide_bound" | "wide_producer"));
                        if answers_alone {
                            best = Self::raise(best, v, FloorProvenance::PerPortOverride, Some(tag));
                        } else {
                            held_route = Self::raise(None, v, FloorProvenance::PerPortOverride, Some(tag));
                        }
                    }
                    if !self.cons_on_fixed(cons) && opts.pipe_extrapolation {
                        let pp = self.effective_pipe(prod);
                        let cp = self.effective_pipe(cons);
                        if let Some(&cy) = self
                            .pipe_pair_floors
                            .get(&(pp, cp, kr.to_string()))
                            .or_else(|| self.pipe_pair_floors.get(&(pp, cp, rk.as_str().to_string())))
                        {
                            best = Self::raise(
                                best,
                                cy,
                                FloorProvenance::PipeClassCeiling,
                                Some("silicon.pipe_class_floors"),
                            );
                        }
                    }
                } else {
                    // this floor stands alone where nothing else answers, so it may not rest on inferred units
                    let pd = self.standalone_raw_domain_of(&prod.full_sig);
                    let cd = self.standalone_raw_domain_of(&cons.full_sig);
                    if pd != 0 && cd != 0 {
                        let mut lat = if pd == 3 || cd == 3 {
                            self.law.class_b_bound
                        } else if pd == cd {
                            self.law.same_domain
                        } else {
                            self.law.cross_domain
                        };
                        if cons.sig_key.contains("IMAD.WIDE")
                            && matches!(use_.port, PortId::Src { op: 2, .. })
                            && self.arch.is_blackwell()
                        {
                            lat = lat.saturating_sub(1).max(3);
                        }
                        // a wide or high-half producer takes the larger of the two spacings unless a
                        // confirmed per-port pair already timed the exact operands.
                        if prod.full_sig.split('.').any(|m| matches!(m, "WIDE" | "HI")) {
                            if let Some((pv, true, rule)) =
                                self.query_hardware_law_detail(prod, def, cons, use_, Some(false), false)
                            {
                                if rule.starts_with("pair:") {
                                    lat = lat.max(pv);
                                } else {
                                    lat = lat.max(self.law.same_domain).max(self.law.cross_domain);
                                }
                            } else {
                                lat = lat.max(self.law.same_domain).max(self.law.cross_domain);
                            }
                        }
                        best = Self::raise(
                            best,
                            lat,
                            FloorProvenance::PerPortOverride,
                            Some("law.forward_domain"),
                        );
                    } else if pd != 0 && cd == 0 && opts.pipe_extrapolation {
                        let pp = self.effective_pipe(prod);
                        let cp = self.effective_pipe(cons);
                        if let Some(&cy) = self
                            .pipe_pair_floors
                            .get(&(pp, cp, kr.to_string()))
                            .or_else(|| self.pipe_pair_floors.get(&(pp, cp, rk.as_str().to_string())))
                        {
                            best = Self::raise(
                                best,
                                cy,
                                FloorProvenance::PipeClassCeiling,
                                Some("silicon.pipe_class_floors"),
                            );
                        } else {
                            best = Self::raise(
                                best,
                                self.law.cross_domain,
                                FloorProvenance::SiliconLaw,
                                Some("law.forward_cross"),
                            );
                        }
                    }
                }
            }
            RegKind::B | RegKind::Virtual => {}
        }

        let pn = norm_lop3(&prod.sig_key);
        let cn = norm_lop3(&cons.sig_key);
        let (base_meas, _, _) = self.raw_pair_floor(pn, cn, rk.as_str());
        if let Some(bm) = base_meas {
            best = Self::raise(best, bm, FloorProvenance::SiliconLaw, Some("silicon.raw_floors"));
        }
        if let Some(pf) = self.raw_prod_floor(&prod.full_sig, rk.as_str(), cn) {
            best = Self::raise(best, pf, FloorProvenance::SiliconProdFloor, Some("silicon.raw_prod_floors"));
        }
        if let Some(pos_v) = self.position_floor(pn, cn, rk.as_str(), Some(&drole), Some(&crole)) {
            if self.position_proven(pn, cn, rk.as_str(), &drole, &crole) {
                best = Some(FloorAnswer {
                    cycles: pos_v,
                    provenance: FloorProvenance::SiliconPositionFloor,
                    rule_id: Some("silicon.position_floors"),
                });
            } else {
                best = Self::raise(
                    best,
                    pos_v,
                    FloorProvenance::SiliconPositionFloor,
                    Some("silicon.position_floors"),
                );
            }
        }
        if clean {
            if let Some(ref cp_tbl) = self.contract_positions {
                let exact_k = format!("{}|{}|{}|{}|{}", prod.full_sig, rk.as_str(), cons.full_sig, drole, crole);
                let pool_k = format!("{}|{}|{}", prod.mnemonic, rk.as_str(), cons.mnemonic);
                let any_k = format!("{}|{}|*", prod.mnemonic, rk.as_str());
                if let Some(&cy) = cp_tbl
                    .exact_pos
                    .get(&exact_k)
                    .or_else(|| cp_tbl.pooled.get(&pool_k))
                    .or_else(|| cp_tbl.pooled.get(&any_k))
                {
                    best = Self::raise(best, cy, FloorProvenance::MinedContract, Some("contract_positions"));
                }
            }
        }
        if let Some((br, _)) = self.bank_read_floor(&prod.mnemonic, rk.as_str(), &cons.mnemonic, kr) {
            best = Self::raise(best, br, FloorProvenance::SiliconLaw, Some("law.bankread"));
        }
        // As floor_queries' raw chain: the DSETP law takes the floor's place, the others only raise it.
        if let Some(sbv) = self.chain_sb_raw(&prod.full_sig, rk.as_str(), kr, &cons.full_sig, &drole) {
            best = if root_of(&prod.full_sig) == "DSETP" {
                Some(FloorAnswer {
                    cycles: sbv,
                    provenance: FloorProvenance::ScoreboardLaw,
                    rule_id: Some("silicon.sb_raw_floors"),
                })
            } else {
                Self::raise(best, sbv, FloorProvenance::ScoreboardLaw, Some("silicon.sb_raw_floors"))
            };
        }
        if let Some(dv) = self.dmma_dop_floor(&prod.full_sig, &cons.full_sig, kr) {
            best = Self::raise(best, dv, FloorProvenance::ScoreboardLaw, Some("law.dmma_dop"));
        }

        if best.is_some()
            && mode != TimingMode::Exact
            && rk == RegKind::R
            && prod.latency_class == LatencyClass::Fixed
            && self
                .law
                .lookup_fixed_override(
                    &prod.full_sig,
                    Self::first_dest_kind(prod).or(Some(def.cell.kind())),
                )
                .is_none()
        {
            if let Some(lc_v) = self.query_law_clamp_raw(prod, def, cons, use_, opts.dual_use) {
                best = Self::raise(best, lc_v, FloorProvenance::SiliconLaw, Some("law:timing"));
            } else {
                let pd = self.domain_of(&prod.full_sig);
                let cd = self.domain_of(&cons.full_sig);
                if pd != 0 && pd < 4 && cd != 0 && cd < 4 {
                    let lat = if pd == 3 || cd == 3 {
                        self.law.class_b_bound
                    } else if pd == cd && !self.is_raw_bound_form(&prod.full_sig) {
                        self.law.same_domain
                    } else {
                        self.law.cross_domain.max(self.law.same_domain)
                    };
                    best = Self::raise(best, lat, FloorProvenance::SiliconLaw, Some("law.inferred_domain_raise"));
                }
            }
        }
        if opts.guard_walk != GuardWalk::Unreached && (clean || best.is_some() || prod.ctrl.write_bar == 7) {
            if let Some(gwl) = self.guard_walk_latency(prod, cons, use_) {
                if opts.guard_walk == GuardWalk::Raise {
                    best = Self::raise(best, gwl, FloorProvenance::SiliconLaw, Some(crate::GUARD_WALK_RULE));
                } else if best.is_none() {
                    // The law answers the pair, and the caller checks it on its own clock, so no refusal or
                    // estimate below stands in for it: what is left is the route the law would have raised.
                    return held_route.map_or(FloorQuery::None, FloorQuery::Floor);
                }
            }
        }

        let with_route = |ans: FloorAnswer| held_route.filter(|r| r.cycles > ans.cycles).unwrap_or(ans);
        if !clean && best.is_none() {
            return FloorQuery::None;
        }
        if let Some(ans) = best {
            return FloorQuery::Floor(with_route(ans));
        }

        if opts.fail_on_unknown_pair || mode == TimingMode::StrictFailClosed {
            return FloorQuery::UnknownRefused;
        }
        if mode == TimingMode::Exact || !opts.use_estimates {
            // with no estimate tier, Python's law clamp raises the empty answer of a clean read to the law's value
            return held_route.map_or(FloorQuery::None, FloorQuery::Floor);
        }
        if opts.pipe_extrapolation {
            let pp = self.effective_pipe(prod);
            let cp = self.effective_pipe(cons);
            if let Some(&cy) = self
                .pipe_pair_floors
                .get(&(pp, cp, kr.to_string()))
                .or_else(|| self.pipe_pair_floors.get(&(pp, cp, rk.as_str().to_string())))
            {
                return FloorQuery::Floor(with_route(FloorAnswer {
                    cycles: cy,
                    provenance: FloorProvenance::PipeClassCeiling,
                    rule_id: Some("silicon.pipe_class_floors"),
                }));
            }
        }
        FloorQuery::Floor(with_route(FloorAnswer {
            cycles: self.pipe_cap.min(8),
            provenance: FloorProvenance::ConservativeFallback,
            rule_id: Some("fallback.conservative"),
        }))
    }

    /// Scoreboarded producer fixed RAW law (`DSETP`, `DOP`, `IMMA` even with a barrier).
    pub fn query_sb_raw(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<FloorAnswer> {
        let rk = use_.cell.kind();
        let kr = match (rk, use_.port.is_guard()) {
            (RegKind::P, true) => "P.G",
            (RegKind::P, false) => "P.D",
            (RegKind::UP, true) => "UP.G",
            (RegKind::UP, false) => "UP.D",
            (RegKind::UR, _) => "UR",
            _ => "R",
        };
        // The verifier asks this only of a producer that waits on a write barrier, and holds it to this answer at its
        // destination alone, as predict_stall._raw_from does. A barrier-free producer takes the fixed RAW chain,
        // whose laws are chain_sb_raw's and the D-op into DMMA law (T4).
        let cy = self.query_sb_raw_check(
            &prod.full_sig,
            rk.as_str(),
            kr,
            &cons.full_sig,
            &def.role_tag(),
            false,
        );
        cy.map(|cycles| FloorAnswer {
            cycles,
            provenance: FloorProvenance::ScoreboardLaw,
            rule_id: Some("silicon.sb_raw_floors"),
        })
    }


    /// Strong NVIDIA RAW contract floor for `compiled_own` protection (V6).
    pub fn query_contract_raw(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<Cycles> {
        let rk = use_.cell.kind();
        let drole = def.role_tag();
        let crole = use_.role_tag();
        let mut best = if self.arch == Arch::Sm120a
            && rk == RegKind::R
            && prod.full_sig == cons.full_sig
            && drole.starts_with("d0h")
            && crole.strip_prefix("D2h").is_some_and(|s| drole.ends_with(s))
        {
            Self::mma_acc_contract(&prod.full_sig)
        } else {
            None
        };
        if let Some(ref cp_tbl) = self.contract_positions {
            let kr = match (rk, use_.port.is_guard()) {
                (RegKind::P, true) => "P.G",
                (RegKind::P, false) => "P.D",
                (RegKind::UP, true) => "UP.G",
                (RegKind::UP, false) => "UP.D",
                (RegKind::UR, _) => "UR",
                _ => "R",
            };
            let psig = Self::contract_sig(&prod.full_sig);
            let pool_k = format!("{psig}|{kr}|{}", cons.mnemonic);
            let any_k = format!("{psig}|{kr}|*");
            if let Some(&cy) = cp_tbl
                .strong_pools
                .get(&pool_k)
                .or_else(|| cp_tbl.strong_pools.get(&any_k))
            {
                best = Some(best.map_or(cy, |b| b.max(cy)));
            }
        }
        best
    }

}
