//! Scheduling policy presets, timing modes, pinning specifications, and pristine attribution.

use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeSet;

/// Top-level scheduler/verifier preset mirroring `sass_sched` postures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyPreset {
    #[default]
    NvidiaMimicry,
    NvidiaCompact,
    NvidiaMimicryNocap,
    Conservative,
    ConservativeEdits,
    Hardware,
    Exact,
    Ultraslow,
    StrictFailClosed,
}

impl<'de> Deserialize<'de> for PolicyPreset {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

impl PolicyPreset {
    /// Parse preset string name (accepting Python `sched_presets.py` names and legacy aliases).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nvidia_mimicry" | "mimicry" | "nvidia_safe" | "exact_safe" => Ok(Self::NvidiaMimicry),
            "nvidia_compact" | "nvidia_mimicry_compact" | "mimicry_tight" => Ok(Self::NvidiaCompact),
            "nvidia_mimicry_nocap" | "exact_safe_nocap" => Ok(Self::NvidiaMimicryNocap),
            "conservative" => Ok(Self::Conservative),
            "conservative_edits" => Ok(Self::ConservativeEdits),
            "hardware" => Ok(Self::Hardware),
            "exact" => Ok(Self::Exact),
            "ultraslow" | "ultra" => Ok(Self::Ultraslow),
            "strict_fail_closed" => Ok(Self::StrictFailClosed),
            other => Err(format!("unknown policy preset: {other}")),
        }
    }

    /// True iff this preset allows setting aside findings on untouched ptxas windows (`own_windows`).
    #[inline]
    pub const fn allows_compiled_own(self) -> bool {
        matches!(
            self,
            Self::NvidiaMimicry
                | Self::NvidiaCompact
                | Self::ConservativeEdits
                | Self::Hardware
                | Self::Exact
        )
    }
}

/// Monotonicity mode used by `sass-timing-db`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingMode {
    /// Unpadded NVIDIA mimicry tables (default since release K).
    #[default]
    NvidiaMimicry,
    /// Strict raise-only conservative timing (quantile-lifted floors). FP64 pacing is keyed on the preset, not on
    /// this mode (sass-sched's `paces_fp64`), so the exact preset paces too.
    Conservative,
    /// Permit silicon-proven lowered pairs (`waw_lowered` / `war_lowered` / `hardware` law).
    Hardware,
    /// Mined/evidence-backed exact timing without extra conservative caps.
    Exact,
    /// Fail-closed: unknown pair returns `FloorQuery::UnknownRefused` rather than a heuristic cap.
    StrictFailClosed,
}

impl TimingMode {
    /// Parse timing mode string name (matching serialized snake_case names).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nvidia_mimicry" => Ok(Self::NvidiaMimicry),
            "conservative" => Ok(Self::Conservative),
            "hardware" => Ok(Self::Hardware),
            "exact" => Ok(Self::Exact),
            "strict_fail_closed" => Ok(Self::StrictFailClosed),
            other => Err(format!("unknown timing mode: {other}")),
        }
    }
}

/// Full configuration controlling verification and synthesis behavior.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PolicyConfig {
    pub preset: PolicyPreset,
    pub timing_mode: TimingMode,
    /// Optional override for final / unpinned verification timing mode (allows e.g. synthesizing
    /// under `NvidiaMimicry` and verifying under `Hardware`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_timing_mode: Option<TimingMode>,
    /// Optional timing mode used to verify windows whose entire stall path is pinned (`pins.at(pc).stall`),
    /// allowing pre-scheduled (`ptxas` or hand-scheduled user) instructions to pass `Hardware` checks
    /// while unpinned instructions are scheduled under `timing_mode`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_verify_timing_mode: Option<TimingMode>,
    /// Bypass the `sm_120a` `STS -> @!PT LDS RZ, [RZ] -> LDGSTS` erratum gate.
    pub allow_unfilled_ldgsts: bool,
    /// Insert a legal `NOP` carrier when a path is saturated at max stall 15; if false, return `PathCapacitySaturated`.
    pub allow_nop_carrier: bool,
    /// Allow synthesizer to set `.reuse` flags on yield-1 rows when provably safe (disabled by default across all presets).
    pub enable_reuse_synthesis: bool,
    /// Require an authenticated ELF for non-uniform `RET` / `BRX` indirect targets (refuse when words-only).
    pub require_authenticated_elf_for_indirect: bool,
    /// Attribute hazards solely on untouched ptxas windows when `compiled_own` + reference words hold.
    pub compiled_own: bool,
    /// Also waive untouched routed branch windows under `compiled_own` (verification only; scheduling keeps routed hazards standing).
    pub compiled_own_routes: bool,
    /// Refuse immediately on any unknown pair even on fixed-latency fallback.
    pub fail_on_unknown_pair: bool,
    /// Enable conservative class-equivalence / pipe extrapolation.
    pub pipe_extrapolation: bool,
    /// Apply estimate floors for pairs lacking mined observations (false in `nvidia_mimicry_nocap` and `exact`).
    pub use_estimates: bool,
    /// Opt-in research escape hatch (`SASS_RW_ALLOW_GUESS=1`): skip `find_unattested_rw` refusal.
    #[serde(default)]
    pub allow_guessed_rw: bool,
    /// Allow `TRY_ALLOC` drain hazards on untouched reference windows to be vouched by `PristineCheck`.
    pub vouch_tryalloc: bool,
}

#[derive(Deserialize)]
struct PolicyConfigRaw {
    #[serde(default)]
    preset: Option<PolicyPreset>,
    #[serde(default)]
    timing_mode: Option<TimingMode>,
    #[serde(default)]
    allow_unfilled_ldgsts: Option<bool>,
    #[serde(default)]
    allow_nop_carrier: Option<bool>,
    #[serde(default)]
    enable_reuse_synthesis: Option<bool>,
    #[serde(default)]
    require_authenticated_elf_for_indirect: Option<bool>,
    #[serde(default)]
    compiled_own: Option<bool>,
    #[serde(default)]
    compiled_own_routes: Option<bool>,
    #[serde(default)]
    fail_on_unknown_pair: Option<bool>,
    #[serde(default)]
    pipe_extrapolation: Option<bool>,
    #[serde(default)]
    use_estimates: Option<bool>,
    #[serde(default)]
    allow_guessed_rw: Option<bool>,
    #[serde(default)]
    vouch_tryalloc: Option<bool>,
    #[serde(default)]
    verify_timing_mode: Option<TimingMode>,
    #[serde(default)]
    pinned_verify_timing_mode: Option<TimingMode>,
}

impl<'de> Deserialize<'de> for PolicyConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = PolicyConfigRaw::deserialize(deserializer)?;
        let preset = raw.preset.unwrap_or_default();
        let mut cfg = Self::from_preset(preset);
        if let Some(v) = raw.timing_mode {
            cfg.timing_mode = v;
        }
        // Exact skips the timing law's clamp and the contract floors, so a verify under it passes a window with no
        // proof, and the scheduler would then drop its own unmet-floor records: it is no verify mode.
        for (field, mode) in [
            ("verify_timing_mode", raw.verify_timing_mode),
            ("pinned_verify_timing_mode", raw.pinned_verify_timing_mode),
        ] {
            if mode == Some(TimingMode::Exact) {
                return Err(serde::de::Error::custom(format!(
                    "{field} \"exact\" is refused: the exact timing mode skips the law clamp and the contract floors, so it cannot verify"
                )));
            }
        }
        if let Some(v) = raw.verify_timing_mode {
            cfg.verify_timing_mode = Some(v);
        }
        if let Some(v) = raw.pinned_verify_timing_mode {
            cfg.pinned_verify_timing_mode = Some(v);
        }
        if let Some(v) = raw.allow_unfilled_ldgsts {
            cfg.allow_unfilled_ldgsts = v;
        }
        if let Some(v) = raw.allow_nop_carrier {
            cfg.allow_nop_carrier = v;
        }
        if let Some(v) = raw.enable_reuse_synthesis {
            cfg.enable_reuse_synthesis = v;
        }
        if let Some(v) = raw.require_authenticated_elf_for_indirect {
            cfg.require_authenticated_elf_for_indirect = v;
        }
        if let Some(v) = raw.compiled_own {
            cfg.compiled_own = v;
        }
        if let Some(v) = raw.compiled_own_routes {
            cfg.compiled_own_routes = v;
        }
        if let Some(v) = raw.fail_on_unknown_pair {
            cfg.fail_on_unknown_pair = v;
        }
        if let Some(v) = raw.pipe_extrapolation {
            cfg.pipe_extrapolation = v;
        }
        if let Some(v) = raw.use_estimates {
            cfg.use_estimates = v;
        }
        if let Some(v) = raw.allow_guessed_rw {
            cfg.allow_guessed_rw = v;
        }
        if let Some(v) = raw.vouch_tryalloc {
            cfg.vouch_tryalloc = v;
        }
        Ok(cfg)
    }
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self::from_preset(PolicyPreset::NvidiaMimicry)
    }
}

impl PolicyConfig {
    /// Construct the canonical `PolicyConfig` for a given preset.
    pub fn from_preset(preset: PolicyPreset) -> Self {
        match preset {
            PolicyPreset::NvidiaMimicry | PolicyPreset::NvidiaCompact => Self {
                preset,
                timing_mode: TimingMode::NvidiaMimicry,
                verify_timing_mode: None,
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: true,
                compiled_own_routes: true,
                fail_on_unknown_pair: false,
                pipe_extrapolation: true,
                use_estimates: true,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
            PolicyPreset::NvidiaMimicryNocap => Self {
                preset,
                timing_mode: TimingMode::NvidiaMimicry,
                verify_timing_mode: None,
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: false,
                compiled_own_routes: true,
                fail_on_unknown_pair: false,
                pipe_extrapolation: true,
                use_estimates: false,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
            PolicyPreset::Conservative => Self {
                preset,
                timing_mode: TimingMode::Conservative,
                verify_timing_mode: None,
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: false,
                compiled_own_routes: true,
                fail_on_unknown_pair: false,
                pipe_extrapolation: true,
                use_estimates: true,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
            PolicyPreset::ConservativeEdits => Self {
                preset,
                timing_mode: TimingMode::Conservative,
                verify_timing_mode: None,
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: true,
                compiled_own_routes: true,
                fail_on_unknown_pair: false,
                pipe_extrapolation: true,
                use_estimates: true,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
            PolicyPreset::Hardware => Self {
                preset,
                timing_mode: TimingMode::Hardware,
                verify_timing_mode: None,
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: true,
                compiled_own_routes: true,
                fail_on_unknown_pair: false,
                pipe_extrapolation: true,
                use_estimates: true,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
            PolicyPreset::Exact => Self {
                preset,
                timing_mode: TimingMode::Exact,
                verify_timing_mode: Some(TimingMode::Conservative),
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: true,
                compiled_own_routes: true,
                fail_on_unknown_pair: false,
                pipe_extrapolation: true,
                // Synthesis runs in TimingMode::Exact (where TimingQueryOpts masks use_estimates to false),
                // while Conservative verification needs estimates enabled to match Python's _verify_chain.
                use_estimates: true,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
            PolicyPreset::Ultraslow => Self {
                preset,
                timing_mode: TimingMode::Conservative,
                verify_timing_mode: None,
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: false,
                compiled_own_routes: true,
                fail_on_unknown_pair: false,
                pipe_extrapolation: true,
                use_estimates: true,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
            PolicyPreset::StrictFailClosed => Self {
                preset,
                timing_mode: TimingMode::StrictFailClosed,
                verify_timing_mode: None,
                pinned_verify_timing_mode: None,
                allow_unfilled_ldgsts: false,
                allow_nop_carrier: false,
                enable_reuse_synthesis: false,
                require_authenticated_elf_for_indirect: true,
                compiled_own: false,
                compiled_own_routes: true,
                fail_on_unknown_pair: true,
                pipe_extrapolation: false,
                use_estimates: false,
                allow_guessed_rw: false,
                vouch_tryalloc: true,
            },
        }
    }
}

/// Per-instruction pinning flags used during partial/incremental rescheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct InstPin {
    pub stall: bool,
    pub yield_bit: bool,
    pub write_bar: bool,
    pub read_bar: bool,
    pub wait_mask: bool,
    pub reuse_mask: bool,
    #[serde(default)]
    pub allow_stall_raise: bool,
}

impl InstPin {
    /// Pin all six control word fields on an untouched instruction.
    pub const fn all() -> Self {
        Self {
            stall: true,
            yield_bit: true,
            write_bar: true,
            read_bar: true,
            wait_mask: true,
            reuse_mask: true,
            allow_stall_raise: false,
        }
    }
}

/// Pinning constraints over an entire kernel instruction stream.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PinSpec {
    /// Per-instruction pins indexed by `pc`. Entries beyond `len()` default to unpinned.
    #[serde(default)]
    pub per_inst: Vec<InstPin>,
    /// Wait bits from input words to preserve even when no local checked dependency explains them.
    #[serde(default)]
    pub preserve_wait_keep: bool,
    /// Opt-in: allow ORing additional scoreboard wait bits onto `pin.wait_mask == true` rows only when
    /// no unpinned wait-legal slot exists to cover a live scoreboard hazard (preserving input waits).
    #[serde(default)]
    pub allow_pinned_wait_add: bool,
    /// Opt-in: allow monotonically raising `stall` (and relaxing `yield_bit: true -> false` only if
    /// needed past the `yield=1` legality cap) on `pin.stall == true` rows when unpinned slots alone
    /// cannot absorb a timing or `S7` fast-wait deficit.
    #[serde(default)]
    pub allow_pinned_stall_raise: bool,
    /// Opt-in: retain input waits that no concrete register dependency explains, along with their
    /// reaching producer scoreboard indices (`keep_unexplained_waits`).
    #[serde(default)]
    pub keep_unexplained_waits: bool,
    /// Optional set of pristine original instruction indices (used with `compiled_own`).
    #[serde(default)]
    pub pristine_rows: BTreeSet<u32>,
}

impl PinSpec {
    /// Fetch pin flags for instruction `idx` (defaults to unpinned if out of range).
    #[inline]
    pub fn at(&self, idx: usize) -> InstPin {
        self.per_inst.get(idx).copied().unwrap_or_default()
    }

    /// Construct a seam-reconciling `PinSpec` that keeps existing pinned stalls/waits as floors while
    /// permitting additive wait bits and monotonic stall raises on pinned neighbors when unpinned slots
    /// alone cannot reconcile an edit seam. Unpinned rows drop stale input waits when scoreboards are
    /// renumbered so `preserve_wait_keep` defaults to `false`.
    pub fn seam_reconcile(per_inst: Vec<InstPin>) -> Self {
        Self {
            per_inst,
            preserve_wait_keep: false,
            allow_pinned_wait_add: true,
            allow_pinned_stall_raise: true,
            keep_unexplained_waits: false,
            pristine_rows: BTreeSet::new(),
        }
    }
}

/// Attribution filter checking whether two instruction streams match bit-for-bit (including
/// all 128 bits and consecutive original row mapping) so `compiled_own` only suppresses hazards
/// on genuinely untouched, unshifted straight-line windows.
///
/// Fields are private and bound to `candidate_digest` so a `PristineCheck` built for one
/// stream cannot be forged or reused against another stream's instructions.
#[derive(Debug, Clone, Default)]
pub struct PristineCheck {
    pristine_rows: BTreeSet<u32>,
    non_ctrl_match_rows: BTreeSet<u32>,
    origin_of: Vec<Option<u32>>,
    /// Python's own-window clause 1 (compiled_own._same_program): no row map, and the candidate is the reference
    /// word for word, as many rows as it.
    same_program: bool,
    same_program_non_ctrl: bool,
    ref_len: usize,
    candidate_digest: [u8; 32],
}

impl PristineCheck {
    /// Mask selecting non-control bits (`[0..105)` and `[126..128)`).
    pub const NON_CTRL_MASK: u128 = ((1u128 << 105) - 1) | (0b11u128 << 126);

    /// Domain-separated cryptographic digest over a sequence of 128-bit instruction words.
    pub fn digest_words(words: &[u128]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"PristineCheck:v1\0");
        h.update(&(words.len() as u64).to_le_bytes());
        for &w in words {
            h.update(&w.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Domain-separated digest over the effective packed words of `insts` (reflecting mutated `ctrl`).
    pub fn digest_insts(insts: &[sass_ir::TypedInst]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"PristineCheck:v1\0");
        h.update(&(insts.len() as u64).to_le_bytes());
        for inst in insts {
            let eff = inst
                .ctrl
                .pack_into_u128(inst.raw, inst.flags.contains(sass_ir::InstFlags::IS_DEPBAR));
            h.update(&eff.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Build a `PristineCheck` from `candidate` words and original `ptxas` `reference` words.
    ///
    /// Every row marked pristine must match its explicit `reference` row across all 128 bits (`candidate[i] == reference[q]`);
    /// caller-supplied `pin.pristine_rows` is never trusted without reference byte comparison (Boundary V4 / G2 P2).
    pub fn from_reference(
        candidate: &[u128],
        reference: &[u128],
        origin: Option<&[Option<u32>]>,
        _pin: &PinSpec,
    ) -> Self {
        let mut pristine_rows = BTreeSet::new();
        let mut non_ctrl_match_rows = BTreeSet::new();
        let origin_of: Vec<Option<u32>> = match origin {
            Some(orig) => {
                for (i, &c) in candidate.iter().enumerate() {
                    if let Some(Some(q)) = orig.get(i).copied() {
                        if let Some(&r) = reference.get(q as usize) {
                            if (c & Self::NON_CTRL_MASK) == (r & Self::NON_CTRL_MASK) {
                                non_ctrl_match_rows.insert(i as u32);
                            }
                            if c == r {
                                pristine_rows.insert(i as u32);
                            }
                        }
                    }
                }
                orig.to_vec()
            }
            None if candidate.len() == reference.len() => {
                for (i, (&c, &r)) in candidate.iter().zip(reference.iter()).enumerate() {
                    if (c & Self::NON_CTRL_MASK) == (r & Self::NON_CTRL_MASK) {
                        non_ctrl_match_rows.insert(i as u32);
                    }
                    if c == r {
                        pristine_rows.insert(i as u32);
                    }
                }
                (0..candidate.len() as u32).map(Some).collect()
            }
            None => Vec::new(),
        };
        let identity_origin = !candidate.is_empty()
            && candidate.len() == reference.len()
            && origin.is_none_or(|orig| {
                orig.len() == candidate.len()
                    && orig.iter().enumerate().all(|(i, &q)| q == Some(i as u32))
            });
        let same_program_non_ctrl =
            identity_origin && non_ctrl_match_rows.len() == candidate.len();
        Self {
            pristine_rows,
            non_ctrl_match_rows,
            origin_of,
            same_program: origin.is_none() && !candidate.is_empty() && candidate == reference,
            same_program_non_ctrl,
            ref_len: reference.len(),
            candidate_digest: Self::digest_words(candidate),
        }
    }

    /// True if every row matches its in-place reference row on non-control bits (`NON_CTRL_MASK`)
    /// and `self` matches `insts`.
    pub fn same_program_non_ctrl(&self, insts: &[sass_ir::TypedInst]) -> bool {
        self.same_program_non_ctrl
            && self.origin_of.len() == insts.len()
            && self.matches_insts(insts)
    }

    /// True if every row in `0..=hi` is pristine in place (`origin == Some(pc)`), `hi < ref_len`,
    /// and `self` matches `insts`.
    pub fn closed_prefix_pristine(&self, hi: u32, insts: &[sass_ir::TypedInst]) -> bool {
        if !self.matches_insts(insts) || (hi as usize) >= self.ref_len || (hi as usize) >= insts.len() {
            return false;
        }
        (0..=hi).all(|k| {
            self.pristine_rows.contains(&k)
                && self.origin_of.get(k as usize).copied().flatten() == Some(k)
        })
    }

    /// True if `pc` matches its in-place reference row on non-control bits (`origin == Some(pc)`).
    pub fn non_ctrl_matches_in_place(&self, pc: u32) -> bool {
        self.non_ctrl_match_rows.contains(&pc)
            && self.origin_of.get(pc as usize).copied().flatten() == Some(pc)
    }

    /// True if `self` is bound to `insts`'s exact effective words.
    pub fn matches_insts(&self, insts: &[sass_ir::TypedInst]) -> bool {
        Self::digest_insts(insts) == self.candidate_digest
    }

    /// True if `self` is bound to `words` bit-for-bit.
    pub fn matches_words(&self, words: &[u128]) -> bool {
        Self::digest_words(words) == self.candidate_digest
    }

    /// True if `pc` matched the reference word at its origin.
    pub fn contains_row(&self, pc: u32) -> bool {
        self.pristine_rows.contains(&pc)
    }

    /// Number of pristine rows recorded.
    pub fn pristine_row_count(&self) -> usize {
        self.pristine_rows.len()
    }

    /// True if `prod_pc < cons_pc`, every row in `[prod_pc..=cons_pc]` matches the original
    /// bit-for-bit, the rows are strictly consecutive in the original program, and `self` matches `words`.
    pub fn window_is_pristine_words(&self, prod_pc: u32, cons_pc: u32, words: &[u128]) -> bool {
        self.matches_words(words) && self.window_is_pristine_inner(prod_pc, cons_pc)
    }

    /// True if `prod_pc < cons_pc`, every row in `[prod_pc..=cons_pc]` matches the original
    /// bit-for-bit, the rows are strictly consecutive in the original program, and `self` matches `insts`.
    pub fn window_is_pristine(
        &self,
        prod_pc: u32,
        cons_pc: u32,
        insts: &[sass_ir::TypedInst],
    ) -> bool {
        self.matches_insts(insts) && self.window_is_pristine_inner(prod_pc, cons_pc)
    }

    fn window_is_pristine_inner(&self, prod_pc: u32, cons_pc: u32) -> bool {
        if self.pristine_rows.is_empty() || prod_pc >= cons_pc {
            return false;
        }
        if !self.origin_of.is_empty() {
            let Some(q0) = self.origin_of.get(prod_pc as usize).copied().flatten() else {
                return false;
            };
            for pc in prod_pc..=cons_pc {
                if !self.pristine_rows.contains(&pc) {
                    return false;
                }
                let Some(want_q) = q0.checked_add(pc - prod_pc) else {
                    return false;
                };
                if self.origin_of.get(pc as usize).copied().flatten() != Some(want_q) {
                    return false;
                }
            }
            true
        } else {
            (prod_pc..=cons_pc).all(|pc| self.pristine_rows.contains(&pc))
        }
    }

    /// True if the reference holds every row of `insts` in place: each row's origin is its own pc, and `self`
    /// matches `insts`. Then the reference's row count m is at least the program's n, so its `_pristine_region`
    /// (vouch.py:297-362, None when m >= n) finds no region whose own rules would decide a window first.
    pub fn reference_is_whole_program(&self, insts: &[sass_ir::TypedInst]) -> bool {
        self.origin_of.len() == insts.len()
            && self.origin_of.iter().enumerate().all(|(i, &q)| q == Some(i as u32))
            && self.matches_insts(insts)
    }

    /// Python's own-window clause 1: the `insts` verified are the reference's whole program, word for word,
    /// with no row map and matching `self`'s bound candidate digest.
    pub fn whole_program_pristine(&self, insts: &[sass_ir::TypedInst]) -> bool {
        self.same_program && self.origin_of.len() == insts.len() && self.matches_insts(insts)
    }

    /// Word-slice counterpart of `whole_program_pristine`.
    pub fn whole_program_pristine_words(&self, words: &[u128]) -> bool {
        self.same_program && self.origin_of.len() == words.len() && self.matches_words(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Python scheduler, which is the reference, never sets a `.reuse` flag that the input lacks, and no
    /// silicon run has shown the synthesized flags safe. So no preset may synthesize them.
    #[test]
    fn no_preset_synthesizes_reuse_flags() {
        for preset in [
            PolicyPreset::NvidiaMimicry,
            PolicyPreset::NvidiaCompact,
            PolicyPreset::NvidiaMimicryNocap,
            PolicyPreset::Conservative,
            PolicyPreset::ConservativeEdits,
            PolicyPreset::Hardware,
            PolicyPreset::Exact,
            PolicyPreset::Ultraslow,
            PolicyPreset::StrictFailClosed,
        ] {
            // No wildcard arm, so a new preset fails to compile here until it joins the list above.
            match preset {
                PolicyPreset::NvidiaMimicry
                | PolicyPreset::NvidiaCompact
                | PolicyPreset::NvidiaMimicryNocap
                | PolicyPreset::Conservative
                | PolicyPreset::ConservativeEdits
                | PolicyPreset::Hardware
                | PolicyPreset::Exact
                | PolicyPreset::Ultraslow
                | PolicyPreset::StrictFailClosed => {}
            }
            assert!(
                !PolicyConfig::from_preset(preset).enable_reuse_synthesis,
                "{preset:?} synthesizes reuse flags"
            );
        }
    }
}
