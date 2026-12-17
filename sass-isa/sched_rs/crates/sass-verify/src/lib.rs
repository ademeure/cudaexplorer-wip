//! Unified single-engine RPO CFG abstract-interpretation verifier across all 12 hazard classes.

use ahash::{AHashMap, AHashSet};
use sass_cfg::{build_cfg, build_cfg_with_elf_mode, BasicBlock, Cfg, CfgProvenance, EdgeKind, UniformPredAnalysis};
use sass_ir::{
    AccessFlags, AccessKind, Arch, CellId, CoverPipe, FlowKind, Guard, InstFlags, LatencyClass,
    PortId, ReadCoverQueue, TypedInst, MAX_DENSE_CELLS,
};
use sass_policy::{PolicyConfig, PristineCheck};
use sass_schema_bin::compiler::CompiledSchema;
use sass_timing_db::bundle::MinedBundle;
use sass_timing_db::{Cycles, FloorMemo, FloorProvenance, FloorQuery, TimingDb, WindowHorizons};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The dense ids of the predicate cells, P0.. then UP0..: sass_ir lays them out together right before the barrier
/// cells, which the assertion below checks at compile time.
const PREDICATE_CELLS: std::ops::Range<usize> = CellId::Pred(0).dense_id()..CellId::Bar(0).dense_id();
const _: () = assert!(
    CellId::Pred(0).dense_id() < CellId::UPred(0).dense_id() && CellId::UPred(0).dense_id() < CellId::Bar(0).dense_id()
);

/// The roots that never take a write barrier, Python's `barrier_rules.S2_ROOTS` (no NVIDIA write barrier in 5.6M
/// instances, plus the probe-only ones). A write barrier on one is an S2 alloc-destless refusal.
pub const S2_DESTLESS_ROOTS: [&str; 34] = [
    "STG", "STS", "STL", "ST", "STSM", "STTM", "STAS", "REDG", "LDGSTS", "USTGR", "UREDGR", "UTMALDG", "UTMASTG",
    "UTMACCTL", "UTMACMDFLUSH", "UTMAREDG", "UBLKCP", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCIMMA", "UTCBAR", "UTCCP",
    "UGETNEXTWORKID", "MEMBAR", "BAR", "SUST", "SURED", "REDAS", "UBLKRED", "UMEMSETS", "RED", "UBLKPF", "UBLKL2CCTL",
];

/// S3 fixed-latency roots from `tools/stall/barrier_rules.py:S3_ROOTS` (`CCTL` deliberately absent).
pub const S3_FIXED_ROOTS: &[&str] = &[
    "IMAD", "UIADD3", "UMOV", "BRA", "ISETP", "FFMA", "LOP3", "FMUL", "IADD3", "MOV", "F2FP", "SHF", "LEA", "NOP",
    "R2UR", "FADD", "VIADD", "ULEA", "FSEL", "FMUL2", "HADD2", "UISETP", "SEL", "USHF", "PRMT", "FMNMX3", "FSETP",
    "USEL", "BSSY", "BSYNC", "HMMA", "FFMA2", "ULOP3", "NANOSLEEP", "FMNMX", "IADD", "UIMAD", "FADD2", "HFMA2",
    "PLOP3", "CALL", "CS2R", "IABS", "WARPSYNC", "ELECT", "EXIT", "HMNMX2", "ENDCOLLECTIVE", "I2FP", "LEPC", "ULDC",
    "BPT", "VIMNMX", "VOTEU", "UPRMT", "VIADDMNMX", "R2P", "P2R", "DEPBAR", "QMUL4", "ACQBULK", "RET", "VOTE", "UPLOP3",
    "FSET", "HMUL2", "IDP", "ARRIVES", "BREAK", "YIELD", "CGAERRBAR", "ERRBAR", "SGXT", "UFLO", "PREEXIT", "HSET2",
    "UVIRTCOUNT", "UP2UR", "F2IP", "BRX", "UCGABAR_WAIT", "WARPGROUP", "UCGABAR_ARV", "VIMNMX3", "VHMNMX", "QMMA",
    "HSETP2", "HGMMA", "OMMA", "KILL", "JMP", "JMX", "BRXU", "TRAP",
];

/// Per-arch S3 fixed-latency root gate matching `tools/stall/barrier_rules.py:arch_rule_sets`.
pub fn is_s3_fixed_root(arch: Arch, mnemonic: &str) -> bool {
    match mnemonic {
        "IMMA" if arch == Arch::Sm120a => true,
        "HMMA" if matches!(arch, Arch::Sm75 | Arch::Sm80) => false,
        "R2UR" if matches!(arch, Arch::Sm75 | Arch::Sm80 | Arch::Sm89) => false,
        "HSET2" | "HSETP2" | "HFMA2" | "HMUL2" | "HADD2" if arch == Arch::Sm75 => false,
        _ => S3_FIXED_ROOTS.contains(&mnemonic),
    }
}

/// How long the cell at dense id `di` keeps a fixed-latency def, or its latest read, in its window: a predicate's
/// guard read is charged census figures, past every other floor (`TimingDb::window_horizons`).
fn cell_horizon(horizons: WindowHorizons, di: usize) -> Cycles {
    if PREDICATE_CELLS.contains(&di) {
        horizons.predicate
    } else {
        horizons.general
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HazardKind {
    FixedRaw,
    FixedWaw,
    FixedWar,
    EarlierLateReaderWar,
    ScoreboardRaw,
    ScoreboardWaw,
    ScoreboardWar,
    ScoreboardReuseBeforeDrain,
    ScoreboardFixedLawRaw,
    ScoreboardFixedLawWaw,
    ExitLiveScoreboard,
    ReuseCacheStaleWrite,
    IssueFloor,
    FlowBreak,
    TryAllocUndrained,
    Sm120aLdgstsUnfilled,
    ControlLegality,
    OpaqueIndirectBranch,
    UnknownPairRefused,
    VerificationUnconverged,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Hazard {
    pub kind: HazardKind,
    pub prod_pc: Option<u32>,
    pub cons_pc: u32,
    pub cons_addr: u64,
    pub prod_sig: String,
    pub cons_sig: String,
    pub cell: String,
    pub prod_port: String,
    pub cons_port: String,
    pub observed: u16,
    pub required: u16,
    pub provenance: String,
    pub loop_carried: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub arch: Arch,
    pub provenance: CfgProvenance,
    pub inst_count: usize,
    pub hazards: Vec<Hazard>,
    pub own_accepted: Vec<Hazard>,
    /// Parallel to `own_accepted`: whether each waived pair timed over a CFG branch hop (`Spacing.route`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub own_accepted_routed: Vec<bool>,
    /// Parallel to `own_accepted`: ordered branch hops `[(src_pc, dst_pc), ...]` forming `Spacing.route`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub own_accepted_routes: Vec<Vec<(u32, u32)>>,
    /// Unique `full_sig` names scheduled/verified under `allow_guessed_rw` (empty unless `SASS_RW_ALLOW_GUESS=1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guessed_rw: Vec<String>,
    /// Records about the program that no control word changes and the reference does not check, kept for the reader
    /// and never a refusal: a tcgen05 MMA accumulator read or overwritten with no UTCBAR + mbarrier poll this verifier
    /// can prove (`tmem.T1_unsynced`). Python's reads and writes have no TMEM cell (`tmem[URx]` reads only URx), and
    /// the scheduler moves no instruction, so the program's own commit-and-wait protocol stands in every schedule.
    #[serde(default)]
    pub program_notes: Vec<Hazard>,
    pub blocks: usize,
    pub back_edges: usize,
    pub rpo_passes: usize,
    #[serde(default)]
    pub loaded_layers: sass_timing_db::LoadedLayers,
}

/// A row that reads another lane's register or a lane its guard does not pick (`CROSS_LANE_READERS` and the
/// per-lane-into-uniform rows, verify_schedule.py:513-540): a shuffle, vote, match or reduction, or a row that writes
/// a uniform register from a per-lane one.
fn reads_other_lanes(inst: &TypedInst) -> bool {
    matches!(inst.mnemonic.as_str(), "SHFL" | "R2UR" | "REDUX" | "MATCH" | "VOTE" | "VOTEU")
        || (inst.defs().any(|a| matches!(a.cell, CellId::UReg(_) | CellId::UPred(_)))
            && inst.uses().any(|a| matches!(a.cell, CellId::Reg(_) | CellId::Pred(_))))
}

/// Whether a record is one of `VerifyReport::program_notes`, not a hazard.
fn is_program_note(h: &Hazard) -> bool {
    h.provenance == "tmem.T1_unsynced"
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LiveDef {
    prod_pc: u32,
    dst_port: PortId,
    elapsed: Cycles,
    eff_elapsed: Cycles,
    latency_class: LatencyClass,
    cover_pipe: CoverPipe,
    cover_until: u32,
    sb_write_mask: u8,
    cover_only_mask: u8,
    unguarded_cover_mask: u8,
    /// The producer set a write barrier of its own (one whose scoreboard value is a no-op aside, Python's `nosb`).
    /// A later same-queue barrier that covers the def never sets it, because Python keeps the producer's own
    /// `wrtdb` in the window (verify_schedule's `last_w`) and still charges the fixed chain's dirty floor under a
    /// cover.
    had_sb_write: bool,
    never_barriered: bool,
    /// A scoreboard producer the law times (`sb_raw_law`) set no write barrier: the reference holds its write as an
    /// unscoreboarded event (`pend[6]`, `verify_barriers._cfg_sim_block`) until a row that reads or overwrites one of
    /// its registers or the retirement of a same-queue cover ends it, past every window, and its X3 rules refuse it
    /// (`push_x3_pending`).
    unsb_write: bool,
    /// The later same-queue write barriers that cover `unsb_write`, as `(barrier, row)`, guarded setters included.
    /// Their retirement ends it (`_cfg_retire`): a wait or full drain of the barrier, whatever else reuses it,
    /// or a counted drain that retires the setter when the setter completes after this write.
    unsb_covers: Vec<(u8, u32)>,
    needs_wgmma_wait: bool,
    needs_tmem_sync: bool,
    tmem_bar_addrs: Vec<sass_ir::MbarAddr>,
    tmem_trywait_pred: Option<(CellId, u32)>,
    wgmma_groups_after: u8,
    sb_raw_law: bool,
    sb_waw_law: bool,
    guard: Guard,
    up_ver: Option<(u8, u32, bool)>,
    pred_rewritten: bool,
    via_back_edge: bool,
    own_route_ok: bool,
    own_route_all_st15: bool,
    own_route_has_hop: bool,
    own_route_hops: Vec<(u32, u32)>,
    pinned_route_ok: bool,
    same_bb: bool,
    /// The guards of later writes of this cell, in this block, that left this window open because they may not run
    /// (the reference's `GuardMasks`, verify_schedule.py:519-622). A row under one of these guards ran that write, so this
    /// window is dead to its fixed and law floors. It holds only while `same_bb` does, and a write of the guard's
    /// predicate or an issue-floor break (`FLOW_BREAK`) ends it.
    shadow_guards: Vec<Guard>,
}

impl LiveDef {
    /// The window leaves the block it was written in: a later write's guard says nothing here any more.
    fn leave_block(&mut self) {
        self.same_bb = false;
        self.shadow_guards.clear();
    }

    /// Whether row `inst` ran a later same-guard write that ended this window (the reference's `GuardMasks.dead`). A row that
    /// reads another lane, or a lane its guard does not pick, never takes the rule.
    fn dead_to(&self, inst: &TypedInst) -> bool {
        self.shadow_guards.contains(&inst.guard) && !reads_other_lanes(inst)
    }

    /// Python picks a RAW or WAW window's path by the producer's own write barrier, not its latency class
    /// (predict_stall._raw_from's `e[2] != 7`, verify_schedule._w_check's `lw[3] != 7`): a producer with none
    /// takes the fixed chain, a scoreboard-class one included once a later same-queue barrier covers it (its
    /// dirty floor, `clean = !covered`), and one that sets its own barrier takes the scoreboard law alone. A
    /// scoreboard producer never barriered on some path is refused by S1/S2 instead, and a barrier-only row
    /// times no result.
    fn takes_fixed_chain(&self) -> bool {
        self.latency_class != LatencyClass::BarrierOnly && !self.had_sb_write && !self.never_barriered
    }

    /// Whether a cover holds at row `pc`; see `LiveRead::covered_at`.
    fn covered_at(&self, pc: u32) -> bool {
        pc < self.cover_until
    }

    /// Whether waiting or fully draining the barriers in `mask` retires a cover of `unsb_write`.
    fn unsb_cover_waited(&self, mask: u8) -> bool {
        self.unsb_write && self.unsb_covers.iter().any(|&(sb, _)| (mask >> sb) & 1 != 0)
    }

    /// The write event the reference queues for this producer, which a counted drain asks a cover to complete after.
    fn unsb_event(&self, insts: &[TypedInst]) -> SbQueueEv {
        SbQueueEv {
            pc: self.prod_pc,
            is_read: false,
            root: insts[self.prod_pc as usize].mnemonic.clone(),
            is_ldgdepbar: false,
            is_flush: false,
            cover_pipe: self.cover_pipe,
            is_never: false,
            may_skip: self.guard.may_skip(),
        }
    }

    fn retire_unsb(&mut self) {
        self.unsb_write = false;
        self.unsb_covers.clear();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LiveRead {
    reader_pc: u32,
    src_port: PortId,
    elapsed: Cycles,
    sb_age: Cycles,
    cover_pipe: CoverPipe,
    read_cover_queue: ReadCoverQueue,
    xu_rcover_reader: bool,
    cover_until: u32,
    sb_read_mask: u8,
    xu_bit_only_mask: u8,
    unguarded_rcover_mask: u8,
    /// The reader's write-barrier bit for the mined WAR floor. This mask is independent of scoreboard retirement.
    own_write_mask: u8,
    /// The reader set a read barrier of its own on this read. A later same-queue barrier that covers the read never
    /// sets it, because Python's WAR check skips only a reader whose own `readb` is set (verify_schedule's
    /// `lr[3] != 7`) and charges a covered one the dirty floor.
    had_sb_read: bool,
    never_read_barriered: bool,
    is_async: bool,
    sts_synced: bool,
    guard: Guard,
    up_ver: Option<(u8, u32, bool)>,
    pred_rewritten: bool,
    via_back_edge: bool,
    latest_for_cell: bool,
    own_route_ok: bool,
    own_route_all_st15: bool,
    own_route_has_hop: bool,
    own_route_hops: Vec<(u32, u32)>,
    pinned_route_ok: bool,
}

#[inline]
fn effective_timing_mode(policy: &PolicyConfig, pinned_route_ok: bool) -> sass_policy::TimingMode {
    if pinned_route_ok {
        policy
            .pinned_verify_timing_mode
            .or(policy.verify_timing_mode)
            .unwrap_or(policy.timing_mode)
    } else {
        policy.verify_timing_mode.unwrap_or(policy.timing_mode)
    }
}

impl LiveRead {
    /// Whether a cover holds at row `pc`. A wait at row x covers a window only before the first row a path from its
    /// row reaches without x (`Reach::until`), so its cover is that row number, 0 for none (the reference's cover slot).
    fn covered_at(&self, pc: u32) -> bool {
        pc < self.cover_until
    }

    #[inline]
    fn has_active_sb(&self) -> bool {
        self.sb_read_mask != 0 || self.xu_bit_only_mask != 0 || self.never_read_barriered
    }

    #[inline]
    fn total_sb_mask(&self) -> u8 {
        self.sb_read_mask | self.xu_bit_only_mask
    }

    /// Joins `or`, the same window arriving by another edge, into this one: the shorter spacing with its route, and
    /// every fact `join_facts` merges. Returns whether anything changed.
    fn join_window(&mut self, or: &LiveRead, is_back_edge: bool, split_pinned_mode: bool) -> bool {
        let mut changed = false;
        if or.elapsed < self.elapsed {
            self.elapsed = or.elapsed;
            self.own_route_ok = or.own_route_ok;
            self.own_route_all_st15 = or.own_route_all_st15;
            self.own_route_has_hop = or.own_route_has_hop;
            self.own_route_hops = or.own_route_hops.clone();
            changed = true;
        } else if or.elapsed == self.elapsed {
            let new_ok = self.own_route_ok && or.own_route_ok;
            let new_s15 = self.own_route_all_st15 || or.own_route_all_st15;
            let new_hop = self.own_route_has_hop && or.own_route_has_hop;
            let new_hops = if new_ok && new_hop && !self.own_route_hops.is_empty() && !or.own_route_hops.is_empty() {
                self.own_route_hops.clone().min(or.own_route_hops.clone())
            } else {
                Vec::new()
            };
            if (new_ok, new_s15, new_hop) != (self.own_route_ok, self.own_route_all_st15, self.own_route_has_hop)
                || new_hops != self.own_route_hops
            {
                (self.own_route_ok, self.own_route_all_st15, self.own_route_has_hop) = (new_ok, new_s15, new_hop);
                self.own_route_hops = new_hops;
                changed = true;
            }
        }
        changed |= self.join_facts(or, is_back_edge, split_pinned_mode);
        if or.latest_for_cell && !self.latest_for_cell {
            self.latest_for_cell = true;
            changed = true;
        }
        if is_back_edge && !self.via_back_edge {
            self.via_back_edge = true;
            changed = true;
        }
        if is_back_edge && (self.own_route_ok || !self.own_route_hops.is_empty()) {
            self.own_route_ok = false;
            self.own_route_hops.clear();
            changed = true;
        }
        changed
    }

    /// Joins the cover and scoreboard facts of `or`, another window of the same read, into this one: the younger
    /// scoreboard age, a cover or pin only where both hold it, and the scoreboard masks the base join has always used.
    fn join_facts(&mut self, or: &LiveRead, is_back_edge: bool, split_pinned_mode: bool) -> bool {
        let before = (
            self.sb_age,
            self.pinned_route_ok,
            self.cover_until,
            self.xu_rcover_reader,
            self.never_read_barriered,
            self.sb_read_mask,
            self.xu_bit_only_mask,
            self.unguarded_rcover_mask,
            self.had_sb_read,
            self.sts_synced,
            self.pred_rewritten,
        );
        self.sb_age = self.sb_age.min(or.sb_age);
        if !split_pinned_mode {
            self.pinned_route_ok &= or.pinned_route_ok;
        }
        // the smaller cover, none round a back edge (`join_windows`)
        self.cover_until = if is_back_edge { 0 } else { self.cover_until.min(or.cover_until) };
        self.xu_rcover_reader &= or.xu_rcover_reader;
        self.never_read_barriered |= or.never_read_barriered;
        let (cur_tot, or_tot) = (self.total_sb_mask(), or.total_sb_mask());
        if self.never_read_barriered {
            (self.sb_read_mask, self.xu_bit_only_mask) = (0, 0);
        } else if cur_tot != 0 && or_tot != 0 {
            let inter_tot = cur_tot & or_tot;
            self.never_read_barriered = inter_tot == 0;
            let sb_inter = self.sb_read_mask & or.sb_read_mask;
            (self.sb_read_mask, self.xu_bit_only_mask) = (sb_inter, inter_tot & !sb_inter);
        } else if cur_tot == 0 && or_tot != 0 {
            (self.sb_read_mask, self.xu_bit_only_mask) = (or.sb_read_mask, or.xu_bit_only_mask);
        }
        self.unguarded_rcover_mask &= or.unguarded_rcover_mask;
        self.had_sb_read &= or.had_sb_read;
        self.sts_synced &= or.sts_synced;
        self.pred_rewritten |= or.pred_rewritten;
        before
            != (
                self.sb_age,
                self.pinned_route_ok,
                self.cover_until,
                self.xu_rcover_reader,
                self.never_read_barriered,
                self.sb_read_mask,
                self.xu_bit_only_mask,
                self.unguarded_rcover_mask,
                self.had_sb_read,
                self.sts_synced,
                self.pred_rewritten,
            )
    }
}

/// Merge one cell's live reads. The verifier lends each join the same empty buckets,
/// one per instruction. Each bucket keeps the windows in encounter order. A read can
/// have several ports and a join can change its latest or pinned status, so check
/// those facts when selecting a window.
fn join_reads(
    reads: &mut Vec<LiveRead>,
    incoming: &[LiveRead],
    is_back_edge: bool,
    split_pinned_mode: bool,
    by_reader: &mut [Vec<usize>],
) -> bool {
    let mut changed = false;
    for (i, read) in reads.iter().enumerate() {
        by_reader[read.reader_pc as usize].push(i);
    }
    for read in incoming {
        let positions = &mut by_reader[read.reader_pc as usize];
        if let Some(&i) = positions.iter().find(|&&i| {
            let cur = &reads[i];
            // A latest reader and an earlier one have different floors. A reader
            // with its own read barrier has just one scoreboard fact.
            cur.src_port == read.src_port
                && (cur.latest_for_cell == read.latest_for_cell || cur.had_sb_read)
                && (!split_pinned_mode || cur.pinned_route_ok == read.pinned_route_ok)
        }) {
            changed |= reads[i].join_window(read, is_back_edge, split_pinned_mode);
        } else {
            let mut entry = read.clone();
            if is_back_edge {
                entry.via_back_edge = true;
                entry.cover_until = 0;
                entry.own_route_ok = false;
                entry.own_route_hops.clear();
            }
            positions.push(reads.len());
            reads.push(entry);
            changed = true;
        }
    }

    // A cover holds only where every path from this reader passes the wait.
    // Share cover and scoreboard facts between windows of the same read and port.
    for i in 0..reads.len() {
        for &j in &by_reader[reads[i].reader_pc as usize] {
            if i != j && reads[i].src_port == reads[j].src_port {
                let other = reads[j].clone();
                changed |= reads[i].join_facts(&other, false, split_pinned_mode);
            }
        }
    }
    for read in reads {
        by_reader[read.reader_pc as usize].clear();
    }
    changed
}

const SB_QUEUE_MAX: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SbQueueEv {
    pc: u32,
    is_read: bool,
    root: String,
    is_ldgdepbar: bool,
    is_flush: bool,
    cover_pipe: CoverPipe,
    is_never: bool,
    may_skip: bool,
}

impl SbQueueEv {
    fn completes_after(&self, older: &Self, arch: Arch) -> bool {
        // `self` is newer than `older` (`_completes_after` in `verify_barriers.py:239`).
        if self.is_never {
            return false;
        }
        if !older.is_read {
            if self.is_read {
                return false;
            }
            if older.is_ldgdepbar && self.is_ldgdepbar {
                return true;
            }
            let same_pipe_ok = older.cover_pipe.same_queue(&older.root, self.cover_pipe, &self.root)
                && match older.cover_pipe {
                    CoverPipe::Fp64 => matches!(arch, Arch::Sm103a | Arch::Sm120a),
                    CoverPipe::Xu { .. } => arch == Arch::Sm120a,
                    _ => false,
                };
            if same_pipe_ok {
                return true;
            }
            if older.root == "DMMA"
                && self.root == "DMMA"
                && matches!(
                    arch,
                    Arch::Sm100a | Arch::Sm103a | Arch::Sm120a
                )
            {
                return true;
            }
            return matches!(
                arch,
                Arch::Sm90a | Arch::Sm100a | Arch::Sm103a | Arch::Sm120a
            ) && older.root == "LDS"
                && self.root == "LDS";
        }
        if older.is_flush {
            return self.is_read && self.is_flush && !self.may_skip && !older.may_skip;
        }
        false
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct SbState {
    may_be_active: bool,
    tainted: bool,
    events: Vec<SbQueueEv>,
}

impl SbState {
    fn push_ev(&mut self, ev: SbQueueEv) {
        self.may_be_active = true;
        if self
            .events
            .iter()
            .any(|e| e.pc == ev.pc && e.is_read == ev.is_read)
        {
            // Dynamic re-execution (loop without wait) puts multiple instances in flight.
            self.tainted = true;
            return;
        }
        if self.events.len() < SB_QUEUE_MAX {
            self.events.push(ev);
        } else {
            self.tainted = true;
        }
    }

    fn counted_drain(&mut self, cnt: u8, arch: Arch) -> Vec<(u32, bool)> {
        if cnt == 0 {
            let drained = self.events.iter().map(|e| (e.pc, e.is_read)).collect();
            self.drain_all();
            return drained;
        }
        if self.tainted {
            return Vec::new();
        }
        let c = cnt as usize;
        let mut keep = Vec::with_capacity(self.events.len());
        let mut drained = Vec::new();
        for (k, e) in self.events.iter().enumerate() {
            let mut n_after = 0usize;
            for f in &self.events[(k + 1)..] {
                if f.completes_after(e, arch) {
                    n_after += 1;
                    if n_after >= c {
                        break;
                    }
                }
            }
            if n_after >= c {
                drained.push((e.pc, e.is_read));
            } else {
                keep.push(e.clone());
            }
        }
        // Item 27c: retiring an instruction's write event (with no remaining write event for that PC)
        // also retires any sibling read event from the same PC (`ev.sib.sibw = True`).
        let drained_write_pcs: Vec<u32> = drained
            .iter()
            .filter(|&&(_, is_r)| !is_r)
            .map(|&(dpc, _)| dpc)
            .filter(|&dpc| !keep.iter().any(|e| !e.is_read && e.pc == dpc))
            .collect();
        if !drained_write_pcs.is_empty() {
            let mut next_keep = Vec::with_capacity(keep.len());
            for e in keep {
                if e.is_read && drained_write_pcs.contains(&e.pc) {
                    drained.push((e.pc, true));
                } else {
                    next_keep.push(e);
                }
            }
            keep = next_keep;
        }
        self.events = keep;
        self.may_be_active = !self.events.is_empty();
        drained
    }

    fn join_with(&mut self, other: &Self, is_back_edge: bool) -> bool {
        let mut changed = false;
        if other.may_be_active && !self.may_be_active {
            self.may_be_active = true;
            changed = true;
        }
        if other.tainted && !self.tainted {
            self.tainted = true;
            changed = true;
        }
        if !other.events.is_empty() {
            if self.events.is_empty() {
                self.events = other.events.clone();
                if self.tainted {
                    // Preserve taint if path was previously active & drained inconsistently.
                } else if is_back_edge && self.may_be_active {
                    self.tainted = true;
                }
                changed = true;
            } else if self.events != other.events {
                if !self.tainted {
                    self.tainted = true;
                    changed = true;
                }
                for ev in &other.events {
                    if !self
                        .events
                        .iter()
                        .any(|e| e.pc == ev.pc && e.is_read == ev.is_read)
                    {
                        if self.events.len() < SB_QUEUE_MAX {
                            self.events.push(ev.clone());
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    }

    fn drain_all(&mut self) {
        self.may_be_active = false;
        self.tainted = false;
        self.events.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TokenKind {
    FenceS,
    FenceT,
    SyncsDestless,
    Ldgdepbar,
}

impl TokenKind {
    const fn label(self) -> &'static str {
        match self {
            Self::FenceS => "FENCE.VIEW.ASYNC.S",
            Self::FenceT => "FENCE.VIEW.ASYNC.T",
            Self::SyncsDestless => "SYNCS",
            Self::Ldgdepbar => "LDGDEPBAR",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PendingToken {
    kind: TokenKind,
    sb: u8,
    prod_pc: u32,
    guard: Guard,
    pred_rewritten: bool,
    init_addr: Option<(Option<u8>, i32)>,
    counted_depbar_seen: bool,
}

#[inline]
fn sb_value_noop(arch: Arch, mnemonic: &str) -> bool {
    (matches!(
        mnemonic,
        "DADD" | "DMUL" | "DFMA" | "DSETP" | "DSET" | "DMNMX"
    ) && matches!(arch, Arch::Sm90a | Arch::Sm100a))
        || (mnemonic == "IMMA" && arch == Arch::Sm120a)
        || (mnemonic == "HMMA" && arch == Arch::Sm80)
}

#[inline]
pub fn is_token_waiter(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "SYNCS"
            | "USYNCS"
            | "UTMALDG"
            | "UTMASTG"
            | "UTMACCTL"
            | "UTMACMDFLUSH"
            | "UTMAREDG"
            | "UBLKCP"
            | "UBLKRED"
            | "STAS"
            | "UTCHMMA"
            | "UTCQMMA"
            | "UTCOMMA"
            | "UTCIMMA"
            | "UTCBAR"
            | "UTCCP"
            | "UTCATOMSWS"
            | "LDTM"
            | "STTM"
            | "REDAS"
            | "ARRIVES"
            | "UGETNEXTWORKID"
    )
}

#[inline]
pub fn is_fence_s_waiter(mnemonic: &str) -> bool {
    is_token_waiter(mnemonic)
        && !matches!(
            mnemonic,
            "LDTM" | "STTM" | "UTMACMDFLUSH" | "ARRIVES" | "UGETNEXTWORKID"
        )
}

#[inline]
fn cell_name_from_dense_id(di: usize) -> String {
    if di < sass_ir::DENSE_UREG_START {
        format!("R{di}")
    } else if di < sass_ir::DENSE_PRED_START {
        format!("UR{}", di - sass_ir::DENSE_UREG_START)
    } else if di < sass_ir::DENSE_UPRED_START {
        format!("P{}", di - sass_ir::DENSE_PRED_START)
    } else if di < sass_ir::DENSE_BAR_START {
        format!("UP{}", di - sass_ir::DENSE_UPRED_START)
    } else if di < sass_ir::DENSE_VIRTUAL_START {
        format!("B{}", di - sass_ir::DENSE_BAR_START)
    } else {
        format!("cell_{di}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ReuseEntry {
    cell: CellId,
    setter_pc: u32,
    stale: bool,
    stale_writer_pc: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveIssue {
    prod_pc: u32,
    elapsed: Cycles,
    max_floor: Cycles,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum LdgstsState {
    #[default]
    Idle,
    AfterSts {
        sts_pc: u32,
    },
    Filled,
}

/// The reference's path test, ported as it is (verify_schedule.py: `reenter_row`, `_reach`, `Reach`,
/// `reach_rules`). `reenter(p, x)` is the lowest row past row `x` that a path from row `p` reaches without running
/// `x`, or None when every such path runs `x`. Like the reference, it walks rows as one interval from the lowest to
/// the highest row reached, over the jump edges and the opaque rows (`pe.je`), and it starts at the first jump row
/// at or past `p`.
struct Reach {
    /// `(source row, target row)` of each jump from a row with known destinations.
    jumps: Vec<(u32, u32)>,
    /// The returns of callees that may return from anywhere (`returns_from_dark_callees`): every row of `dark_rets`
    /// jumps to every row of `dark_conts`. Both are sorted and kept apart, because their product can be billions of
    /// edges.
    dark_rets: Vec<u32>,
    dark_conts: Vec<u32>,
    /// Rows whose transfer may land on any row.
    opaque: Vec<u32>,
    /// The sources of `jumps` and the opaque rows, sorted and unique.
    jump_rows: Vec<u32>,
    /// `jump_rows` and the targets of `jumps`, sorted and unique: the rows where an answer can change.
    points: Vec<u32>,
    memo: std::cell::RefCell<AHashMap<(u32, usize, bool), (Option<u32>, bool)>>,
    /// Each row's barrier setters as the reference's walk holds them there (`row_setters`).
    setters: Vec<[u32; 6]>,
}

impl Reach {
    /// The edge set is `stall_paths.jump_edges`' as Rust's CFG gives it. Its opaque rows are every row the walk
    /// reads as a transfer it does not follow: those the CFG could not resolve, every live indirect branch (the
    /// reference has no jump-table landings, though this CFG may take them from the ELF), every CALL whose callee is
    /// not in these rows bar a `.ABS` one, and every RET that returns to no CALL here or that lands anywhere.
    fn new(insts: &[TypedInst], cfg: &Cfg) -> Self {
        let mut opaque: Vec<u32> = [
            &cfg.opaque_indirect_pcs,
            &cfg.unresolved_branch_pcs,
            &cfg.unresolved_collective_pcs,
            &cfg.unresolved_bsync_pcs,
            &cfg.landing_ret_pcs,
        ]
        .into_iter()
        .flatten()
        .copied()
        .collect();
        for blk in &cfg.blocks {
            for pc in blk.start_pc..blk.end_pc {
                let inst = &insts[pc as usize];
                let live = !inst.guard.is_never() && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
                if (live && matches!(inst.flow, FlowKind::IndirectBranch))
                    || (unresolved_call_row(inst, blk) && !inst.full_sig.contains(".ABS"))
                    || unresolved_ret_row(inst, blk)
                {
                    opaque.push(pc);
                }
            }
        }
        opaque.sort_unstable();
        opaque.dedup();
        let mut jumps = Vec::new();
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            // Reaching an opaque row already permits every destination. Listing its targets
            // again can make every cover query scan all pairs of BSYNCs and BSSY labels.
            if blk.end_pc <= blk.start_pc || opaque.binary_search(&(blk.end_pc - 1)).is_ok() {
                continue;
            }
            for (succ, kind) in cfg.timing_succs(bi) {
                if kind != EdgeKind::Fallthrough {
                    jumps.push((blk.end_pc - 1, cfg.blocks[succ as usize].start_pc));
                }
            }
        }
        let (dark_rets, dark_conts) = returns_from_dark_callees(insts, cfg, &opaque);
        jumps.sort_unstable();
        jumps.dedup();
        let mut jump_rows: Vec<u32> =
            jumps.iter().map(|&(s, _)| s).chain(dark_rets.iter().copied()).chain(opaque.iter().copied()).collect();
        jump_rows.sort_unstable();
        jump_rows.dedup();
        let mut points: Vec<u32> = jump_rows
            .iter()
            .copied()
            .chain(jumps.iter().map(|&(_, d)| d))
            .chain(dark_conts.iter().copied())
            .collect();
        points.sort_unstable();
        points.dedup();
        Self {
            jumps,
            dark_rets,
            dark_conts,
            opaque,
            jump_rows,
            points,
            memo: Default::default(),
            setters: row_setters(insts),
        }
    }

    fn reenter(&self, p: u32, x: u32) -> Option<u32> {
        let j = self.jump_rows.partition_point(|&r| r < p);
        if j == self.jump_rows.len() || self.jump_rows[j] >= x {
            return None;
        }
        let from = self.jump_rows[j];
        let xi = self.points.partition_point(|&r| r < x);
        let key = (from, xi, xi < self.points.len() && self.points[xi] == x);
        let (hi, dark) = *self.memo.borrow_mut().entry(key).or_insert_with(|| self.walk(from, x));
        if dark {
            Some(x + 1)
        } else {
            hi
        }
    }

    /// The row a cover that a wait at row `x` gives row `p`'s window holds before (`until`); `u32::MAX` for always.
    fn until(&self, p: u32, x: u32) -> u32 {
        self.reenter(p, x).unwrap_or(u32::MAX)
    }

    /// Whether every path from row `p` runs row `x` before row `c` (`runs`).
    fn runs(&self, p: u32, x: u32, c: u32) -> bool {
        self.reenter(p, x).is_none_or(|e| e > c)
    }

    /// `_reach`: the lowest row past `x` reached from `p` without running `x`, and whether an opaque row is reached.
    fn walk(&self, p: u32, x: u32) -> (Option<u32>, bool) {
        let (mut lo, mut hi) = (p, None::<u32>);
        let mut grew = true;
        while grew {
            grew = false;
            for &(s, d) in &self.jumps {
                if lo <= s && s < x {
                    if d < lo {
                        (lo, grew) = (d, true);
                    } else if d > x && hi.is_none_or(|h| d < h) {
                        (hi, grew) = (Some(d), true);
                    }
                } else if let Some(h) = hi.filter(|&h| s >= h) {
                    if x < d && d < h {
                        (hi, grew) = (Some(d), true);
                    } else if d < lo {
                        (lo, grew) = (d, true);
                    }
                }
            }
            // The dark returns, all at once: a reached RET (in [lo, x) or at or past hi) jumps to every continuation,
            // which moves lo to the lowest of them and hi to the lowest past x, as each pair on its own would.
            let k = self.dark_rets.partition_point(|&r| r < lo);
            let ret_reached = (k < self.dark_rets.len() && self.dark_rets[k] < x)
                || hi.is_some_and(|h| self.dark_rets.last().is_some_and(|&r| r >= h));
            if ret_reached {
                if let Some(&d) = self.dark_conts.first().filter(|&&d| d < lo) {
                    (lo, grew) = (d, true);
                }
                let past_x = self.dark_conts.partition_point(|&d| d <= x);
                if let Some(&d) = self.dark_conts.get(past_x).filter(|&&d| hi.is_none_or(|h| d < h)) {
                    (hi, grew) = (Some(d), true);
                }
            }
        }
        let dark = self.opaque.iter().any(|&o| (lo <= o && o < x) || hi.is_some_and(|h| o >= h));
        if dark {
            (None, true)
        } else {
            (hi, false)
        }
    }
}

/// The reference's `call_edges` (stall_paths.py:136-143): a callee whose body reaches an opaque row may return from
/// anywhere, so every live RET in the program also returns to the row after its CALL. Rust's own return edges come
/// from each callee's own RETs only. The walk here follows every CFG edge but a return, nested callees included, so it
/// reaches at least the rows the reference's walk over jumps and fall-throughs does: it can only add edges, and so
/// only shorten a cover or order fewer readers. It gives the edges as `(rets, conts)`, sorted: every row of `rets`
/// returns to every row of `conts`, and both are empty when there is no such edge.
fn returns_from_dark_callees(insts: &[TypedInst], cfg: &Cfg, opaque: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let live = |i: &TypedInst| !i.guard.is_never() && !i.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
    let rets: Vec<u32> = (0..insts.len() as u32).filter(|&pc| insts[pc as usize].flow == FlowKind::Ret && live(&insts[pc as usize])).collect();
    let mut conts = Vec::new();
    if rets.is_empty() || opaque.is_empty() {
        return (Vec::new(), conts);
    }
    let holds_opaque = |b: usize| {
        let blk = &cfg.blocks[b];
        let k = opaque.partition_point(|&o| o < blk.start_pc);
        k < opaque.len() && opaque[k] < blk.end_pc
    };
    let mut dark: Vec<Option<bool>> = vec![None; cfg.blocks.len()];
    for blk in &cfg.blocks {
        let call_pc = blk.end_pc - 1;
        let call = &insts[call_pc as usize];
        if call.flow != FlowKind::Call || !live(call) || call_pc as usize + 1 >= insts.len() {
            continue;
        }
        for &(callee, kind) in &blk.succs {
            if kind != EdgeKind::BranchTaken {
                continue;
            }
            let callee = callee as usize;
            let is_dark = *dark[callee].get_or_insert_with(|| {
                let mut seen = vec![false; cfg.blocks.len()];
                let mut stack = vec![callee];
                while let Some(b) = stack.pop() {
                    if std::mem::replace(&mut seen[b], true) {
                        continue;
                    }
                    if holds_opaque(b) {
                        return true;
                    }
                    stack.extend(cfg.timing_succs(b).into_iter().filter(|&(_, k)| k != EdgeKind::CallReturn).map(|(s, _)| s as usize));
                }
                false
            });
            if is_dark {
                conts.push(call_pc + 1);
            }
        }
    }
    conts.sort_unstable();
    conts.dedup();
    if conts.is_empty() {
        return (Vec::new(), conts);
    }
    (rets, conts)
}

/// Per row, per barrier, the nearest row above it that sets the barrier as a write or a read barrier, or
/// `NO_SETTER`. The reference's `last_set`: its walk sets it at every row in row order (`set_barriers`), and neither
/// a join nor a path end changes it, so it names the row above whatever path reaches the wait.
fn row_setters(insts: &[TypedInst]) -> Vec<[u32; 6]> {
    let mut last = [NO_SETTER; 6];
    let mut out = Vec::with_capacity(insts.len());
    for (pc, inst) in insts.iter().enumerate() {
        out.push(last);
        for b in [inst.ctrl.write_bar, inst.ctrl.read_bar] {
            if b < 6 {
                last[b as usize] = pc as u32;
            }
        }
    }
    out
}

/// A live CALL in a block with no taken edge: its callee is not in these rows.
fn unresolved_call_row(inst: &TypedInst, blk: &BasicBlock) -> bool {
    matches!(inst.flow, FlowKind::Call)
        && !inst.guard.is_never()
        && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
        && blk.succs.iter().all(|&(_, k)| k != EdgeKind::BranchTaken)
}

/// A live RET in a block with no return edge: it returns to no CALL in these rows.
fn unresolved_ret_row(inst: &TypedInst, blk: &BasicBlock) -> bool {
    matches!(inst.flow, FlowKind::Ret)
        && !inst.guard.is_never()
        && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
        && blk.succs.iter().all(|&(_, k)| k != EdgeKind::CallReturn)
}

/// `row_setters` where no row above sets the barrier.
const NO_SETTER: u32 = u32::MAX;

/// Whether row `x`'s barrier `b` covers def window `d` (`cover_rules.covered`: a later, unguarded row of the producer's
/// own in-order queue, `x > p` and `last_set_q[b] == cq[p]`), as the row that marks a def's cover bits tests it. Only a
/// write barrier carries a result token: `set_barriers` sets `last_set_q[rb]` to None when `rb != wb`.
fn def_cover_setter(insts: &[TypedInst], d: &LiveDef, x: u32, b: u8) -> bool {
    let s = &insts[x as usize];
    x > d.prod_pc
        && s.ctrl.write_bar == b
        && !s.guard.is_never()
        && !s.guard.may_skip()
        && s.cover_pipe != CoverPipe::None
        && d.cover_pipe.same_queue(&insts[d.prod_pc as usize].mnemonic, s.cover_pipe, &s.mnemonic)
}

/// Whether row `x`'s barrier `b` covers read window `r` (`cover_rules.war_cover`): the reader's own write barrier, or a
/// later unguarded row of the reader's own read queue (an XU one only where `XU_RCOVER` admits it), as the row that
/// marks a read's cover bits tests it. A MIO or TMEM read cover is the read-queue clause, whose token (`last_set_rq`)
/// either barrier sets. An FP64 or XU read cover is the write-queue clause (`covered` on `last_set_q`), which only a
/// write barrier sets (`set_barriers`: `last_set_q[rb]` is None when `rb != wb`).
fn read_cover_setter(insts: &[TypedInst], r: &LiveRead, queue_bits: u8, x: u32, b: u8) -> bool {
    let s = &insts[x as usize];
    if x == r.reader_pc {
        return s.ctrl.write_bar == b;
    }
    // A later setter can reuse the reader's barrier number. Only the queue rule can credit it.
    queue_bits & (1 << b) != 0
        && x > r.reader_pc
        && !s.guard.is_never()
        && !s.guard.may_skip()
        && s.read_cover_queue == r.read_cover_queue
        && match s.read_cover_queue {
            ReadCoverQueue::None => false,
            ReadCoverQueue::NarrowXu => {
                s.ctrl.write_bar == b && s.flags.contains(InstFlags::XU_RCOVER_COVERER) && r.xu_rcover_reader
            }
            ReadCoverQueue::Fp64 => s.ctrl.write_bar == b,
            ReadCoverQueue::Mioq | ReadCoverQueue::Tmemq => true,
        }
}

/// The cover a wait at row `pc` leaves row `p`'s window, which held `cover_until` before. The reference's
/// `extend_covers` with `cover_rules`: a waited barrier among `bits` whose setter x (`last_set`, the nearest row above
/// `pc` that sets it) is one `setter_covers(x, b)` accepts for this window, comes after `p` and runs on every path from
/// `p` before `pc` covers the window up to the first row a path from `p` reaches without the wait. The bits say some
/// row covering this window set the barrier on every path; the reference asks it of x itself (`tab[b] == q`), which in
/// a loop or a call can be another row. A setter at `p` asks no path test (`war_cover`'s `last_set[b] == p`).
fn granted_cover(
    cover_until: u32,
    p: u32,
    bits: u8,
    reach: &Reach,
    pc: u32,
    setter_covers: impl Fn(u32, u8) -> bool,
) -> u32 {
    let setters = &reach.setters[pc as usize];
    let setter_runs = (0..6u8).any(|b| {
        let x = setters[b as usize];
        (bits >> b) & 1 != 0 && x != NO_SETTER && setter_covers(x, b) && (x == p || (x > p && reach.runs(p, x, pc)))
    });
    if setter_runs {
        cover_until.max(reach.until(p, pc))
    } else {
        cover_until
    }
}

/// Whether the row above `pc` is one no path falls through, an unconditional EXIT, KILL, RET or jump (the reference's
/// `ends`, stall_paths.py). The reference's walk clears its state after such a row (verify_schedule.py:1698-1700),
/// and a join only narrows its write-ordered set (`sup`), so a block that starts there joins into an empty one: every
/// reader is free again. That is an artefact of the cleared state, not a path fact, and the condition that Rust
/// holds every floor the reference holds keeps it until a ruling says otherwise. NOP rows between the end and `pc` are
/// stepped over: the reference walks them with the cleared state and falls through into `pc`, where Rust's CFG never
/// visits a block of NOPs that nothing reaches. Where such a NOP is also a jump target, the clear only frees more
/// readers to be asked their floors.
fn follows_a_path_end(insts: &[TypedInst], pc: u32) -> bool {
    let mut k = pc as usize;
    while k > 0 && insts[k - 1].flags.contains(InstFlags::IS_NOP) {
        k -= 1;
    }
    let Some(prev) = k.checked_sub(1).and_then(|k| insts.get(k)) else { return false };
    matches!(prev.mnemonic.as_str(), "EXIT" | "KILL" | "RET" | "JMXU" | "BRA" | "BRX" | "BRXU" | "JMP" | "JMX")
        && !sass_cfg::terminator_may_fall_through(prev)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SparseCells<T: Clone>(Vec<(u16, Arc<Vec<T>>)>);

impl<T: Clone> Default for SparseCells<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T: Clone> SparseCells<T> {
    fn get(&self, di: usize) -> &[T] {
        let key = di as u16;
        match self.0.binary_search_by_key(&key, |x| x.0) {
            Ok(idx) => self.0[idx].1.as_slice(),
            Err(_) => &[],
        }
    }

    fn iter(&self) -> impl Iterator<Item = (usize, &[T])> {
        self.0.iter().map(|(di, arc)| (*di as usize, arc.as_slice()))
    }

    fn push(&mut self, di: usize, val: T) {
        let key = di as u16;
        match self.0.binary_search_by_key(&key, |x| x.0) {
            Ok(idx) => Arc::make_mut(&mut self.0[idx].1).push(val),
            Err(idx) => self.0.insert(idx, (key, Arc::new(vec![val]))),
        }
    }

    fn clear_cell(&mut self, di: usize) {
        let key = di as u16;
        if let Ok(idx) = self.0.binary_search_by_key(&key, |x| x.0) {
            self.0.remove(idx);
        }
    }

    fn retain_cell(&mut self, di: usize, mut keep: impl FnMut(&mut T) -> bool) {
        let key = di as u16;
        if let Ok(idx) = self.0.binary_search_by_key(&key, |x| x.0) {
            let v = Arc::make_mut(&mut self.0[idx].1);
            v.retain_mut(&mut keep);
            if v.is_empty() {
                self.0.remove(idx);
            }
        }
    }

    fn mutate_cell_where(&mut self, di: usize, mut need: impl FnMut(&T) -> bool, mut f: impl FnMut(&mut T)) {
        let key = di as u16;
        if let Ok(idx) = self.0.binary_search_by_key(&key, |x| x.0) {
            if self.0[idx].1.iter().any(&mut need) {
                for item in Arc::make_mut(&mut self.0[idx].1) {
                    f(item);
                }
            }
        }
    }

    fn mutate_where(&mut self, mut need: impl FnMut(&T) -> bool, mut f: impl FnMut(&mut T)) {
        for &mut (_, ref mut arc) in &mut self.0 {
            if arc.iter().any(&mut need) {
                for item in Arc::make_mut(arc) {
                    f(item);
                }
            }
        }
    }

    fn retain_all_by_cell(&mut self, mut keep: impl FnMut(usize, &mut T) -> bool) {
        self.0.retain_mut(|(di, arc)| {
            let v = Arc::make_mut(arc);
            v.retain_mut(|item| keep(*di as usize, item));
            !v.is_empty()
        });
    }

    fn retain_all(&mut self, mut keep: impl FnMut(&T) -> bool) {
        self.0.retain_mut(|(_, arc)| {
            if arc.iter().all(&mut keep) {
                return true;
            }
            let v = Arc::make_mut(arc);
            v.retain(|item| keep(item));
            !v.is_empty()
        });
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BlockState {
    live_defs: SparseCells<LiveDef>,
    live_reads: SparseCells<LiveRead>,
    /// Per cell, the rows that were its latest readers when an unguarded write of it ran (the reference's `sup`,
    /// `drop_readers`). The cell's next read drops those readers instead of keeping them as earlier ones. A join keeps
    /// a row here only where both sides hold it, so a path that never ran the reader, or ran it again, frees it.
    write_ordered: SparseCells<u32>,
    scoreboards: [SbState; 6],
    sb_set_age: [u8; 6],
    sb_set_exempt: [bool; 6],
    reuse_slots: [Vec<ReuseEntry>; 4],
    active_issues: Vec<ActiveIssue>,
    pending_tokens: Vec<PendingToken>,
    /// `(alloc_pc, write_bar)` for an active `USETMAXREG.TRY_ALLOC` awaiting drain.
    try_alloc_pending: Option<(u32, u8)>,
    ldgsts: LdgstsState,
    /// Active uniform register affine relations `(dst_ur, (base_ur, imm))`.
    ur_affine: Vec<(u8, (u8, i32))>,
}

impl Default for BlockState {
    fn default() -> Self {
        Self {
            live_defs: SparseCells::default(),
            live_reads: SparseCells::default(),
            write_ordered: SparseCells::default(),
            scoreboards: Default::default(),
            sb_set_age: [255; 6],
            sb_set_exempt: [false; 6],
            reuse_slots: Default::default(),
            active_issues: Vec::new(),
            pending_tokens: Vec::new(),
            try_alloc_pending: None,
            ldgsts: LdgstsState::Idle,
            ur_affine: Vec::new(),
        }
    }
}

impl BlockState {
    fn join_with(
        &mut self,
        other: &Self,
        is_back_edge: bool,
        split_pinned_mode: bool,
        by_reader: &mut [Vec<usize>],
    ) -> bool {
        let mut changed = false;

        // 1. Sorted merge for sparse `live_defs`.
        let mut extra_defs: Vec<(u16, Arc<Vec<LiveDef>>)> = Vec::new();
        let mut si = 0usize;
        for (o_key, od_arc) in &other.live_defs.0 {
            while si < self.live_defs.0.len() && self.live_defs.0[si].0 < *o_key {
                si += 1;
            }
            if si < self.live_defs.0.len() && self.live_defs.0[si].0 == *o_key {
                let cur_arc = &mut self.live_defs.0[si].1;
                if Arc::ptr_eq(cur_arc, od_arc)
                    && !is_back_edge
                    && !cur_arc.iter().any(|d| d.same_bb)
                {
                    si += 1;
                    continue;
                }
                let cur_vec = Arc::make_mut(cur_arc);
                for od in od_arc.iter() {
                    if let Some(cur) = cur_vec.iter_mut().find(|x| {
                        x.prod_pc == od.prod_pc
                            && x.dst_port == od.dst_port
                            && (!split_pinned_mode || x.pinned_route_ok == od.pinned_route_ok)
                    }) {
                        if od.elapsed < cur.elapsed {
                            cur.elapsed = od.elapsed;
                            cur.own_route_ok = od.own_route_ok;
                            cur.own_route_all_st15 = od.own_route_all_st15;
                            cur.own_route_has_hop = od.own_route_has_hop;
                            cur.own_route_hops = od.own_route_hops.clone();
                            changed = true;
                        } else if od.elapsed == cur.elapsed {
                            let new_ok = cur.own_route_ok && od.own_route_ok;
                            if new_ok != cur.own_route_ok {
                                cur.own_route_ok = new_ok;
                                changed = true;
                            }
                            let new_s15 = cur.own_route_all_st15 || od.own_route_all_st15;
                            if new_s15 != cur.own_route_all_st15 {
                                cur.own_route_all_st15 = new_s15;
                                changed = true;
                            }
                            let new_hop = cur.own_route_has_hop && od.own_route_has_hop;
                            if new_hop != cur.own_route_has_hop {
                                cur.own_route_has_hop = new_hop;
                                changed = true;
                            }
                            let new_hops = if new_ok && new_hop {
                                if cur.own_route_hops.is_empty() || od.own_route_hops.is_empty() {
                                    Vec::new()
                                } else {
                                    cur.own_route_hops.clone().min(od.own_route_hops.clone())
                                }
                            } else {
                                Vec::new()
                            };
                            if new_hops != cur.own_route_hops {
                                cur.own_route_hops = new_hops;
                                changed = true;
                            }
                        }
                        if !split_pinned_mode {
                            let new_pin = cur.pinned_route_ok && od.pinned_route_ok;
                            if new_pin != cur.pinned_route_ok {
                                cur.pinned_route_ok = new_pin;
                                changed = true;
                            }
                        }
                        if od.eff_elapsed < cur.eff_elapsed {
                            cur.eff_elapsed = od.eff_elapsed;
                            changed = true;
                        }
                        let merged_cov = if is_back_edge { 0 } else { cur.cover_until.min(od.cover_until) };
                        if merged_cov != cur.cover_until {
                            cur.cover_until = merged_cov;
                            changed = true;
                        }
                        if od.never_barriered && !cur.never_barriered {
                            cur.never_barriered = true;
                            changed = true;
                        }
                        // A path that retired the write keeps the other's covers; two pending ones keep the covers
                        // both hold.
                        let merged_covers: Vec<(u8, u32)> = match (cur.unsb_write, od.unsb_write) {
                            (true, true) => {
                                cur.unsb_covers.iter().copied().filter(|c| od.unsb_covers.contains(c)).collect()
                            }
                            (false, true) => od.unsb_covers.clone(),
                            _ => cur.unsb_covers.clone(),
                        };
                        if merged_covers != cur.unsb_covers {
                            cur.unsb_covers = merged_covers;
                            changed = true;
                        }
                        if od.unsb_write && !cur.unsb_write {
                            cur.unsb_write = true;
                            changed = true;
                        }
                        if od.needs_wgmma_wait && !cur.needs_wgmma_wait {
                            cur.needs_wgmma_wait = true;
                            changed = true;
                        }
                        if od.needs_tmem_sync && !cur.needs_tmem_sync {
                            cur.needs_tmem_sync = true;
                            changed = true;
                        }
                        let merged_wgmma_groups = cur.wgmma_groups_after.min(od.wgmma_groups_after);
                        if merged_wgmma_groups != cur.wgmma_groups_after {
                            cur.wgmma_groups_after = merged_wgmma_groups;
                            changed = true;
                        }
                        let old_tmem_len = cur.tmem_bar_addrs.len();
                        cur.tmem_bar_addrs.retain(|a| od.tmem_bar_addrs.contains(a));
                        if cur.tmem_bar_addrs.len() != old_tmem_len {
                            changed = true;
                        }
                        let merged_trywait_pred = if cur.tmem_trywait_pred == od.tmem_trywait_pred
                            && !cur.tmem_bar_addrs.is_empty()
                        {
                            cur.tmem_trywait_pred
                        } else {
                            None
                        };
                        if merged_trywait_pred != cur.tmem_trywait_pred {
                            cur.tmem_trywait_pred = merged_trywait_pred;
                            changed = true;
                        }
                        let merged_mask = if cur.never_barriered {
                            0
                        } else if cur.sb_write_mask != 0 && od.sb_write_mask != 0 {
                            let inter = cur.sb_write_mask & od.sb_write_mask;
                            if inter == 0 {
                                cur.never_barriered = true;
                                changed = true;
                            }
                            inter
                        } else if cur.sb_write_mask == 0 && od.sb_write_mask != 0 {
                            od.sb_write_mask
                        } else {
                            cur.sb_write_mask
                        };
                        if merged_mask != cur.sb_write_mask {
                            cur.sb_write_mask = merged_mask;
                            changed = true;
                        }
                        let merged_com = cur.cover_only_mask & od.cover_only_mask;
                        if merged_com != cur.cover_only_mask {
                            cur.cover_only_mask = merged_com;
                            changed = true;
                        }
                        let merged_ug_cov = cur.unguarded_cover_mask & od.unguarded_cover_mask;
                        if merged_ug_cov != cur.unguarded_cover_mask {
                            cur.unguarded_cover_mask = merged_ug_cov;
                            changed = true;
                        }
                        if !od.had_sb_write && cur.had_sb_write {
                            cur.had_sb_write = false;
                            changed = true;
                        }
                        if od.pred_rewritten && !cur.pred_rewritten {
                            cur.pred_rewritten = true;
                            changed = true;
                        }
                        if is_back_edge && !cur.via_back_edge {
                            cur.via_back_edge = true;
                            changed = true;
                        }
                        if is_back_edge && (cur.own_route_ok || !cur.own_route_hops.is_empty()) {
                            cur.own_route_ok = false;
                            cur.own_route_hops.clear();
                            changed = true;
                        }
                        if cur.same_bb {
                            cur.leave_block();
                            changed = true;
                        }
                    } else {
                        let mut entry = od.clone();
                        entry.leave_block();
                        if is_back_edge {
                            entry.via_back_edge = true;
                            entry.cover_until = 0;
                            entry.own_route_ok = false;
                            entry.own_route_hops.clear();
                        }
                        cur_vec.push(entry);
                        changed = true;
                    }
                }
                si += 1;
            } else {
                let arc = if !is_back_edge && !od_arc.iter().any(|d| d.same_bb) {
                    Arc::clone(od_arc)
                } else {
                    let mut v: Vec<LiveDef> = od_arc.as_ref().clone();
                    for entry in &mut v {
                        entry.leave_block();
                        if is_back_edge {
                            entry.via_back_edge = true;
                            entry.cover_until = 0;
                            entry.own_route_ok = false;
                            entry.own_route_hops.clear();
                        }
                    }
                    Arc::new(v)
                };
                extra_defs.push((*o_key, arc));
                changed = true;
            }
        }
        if !extra_defs.is_empty() {
            let old = std::mem::take(&mut self.live_defs.0);
            let mut merged = Vec::with_capacity(old.len() + extra_defs.len());
            let (mut i, mut j) = (0usize, 0usize);
            while i < old.len() && j < extra_defs.len() {
                if old[i].0 < extra_defs[j].0 {
                    merged.push(old[i].clone());
                    i += 1;
                } else {
                    merged.push(extra_defs[j].clone());
                    j += 1;
                }
            }
            merged.extend_from_slice(&old[i..]);
            merged.extend_from_slice(&extra_defs[j..]);
            self.live_defs.0 = merged;
        }

        // 2. Sorted merge for sparse `live_reads`, after the write-ordered readers, which stay only where both sides
        // hold them (`join_state`: `sup[r] & sp.get(r)`).
        let ordered_before: usize = self.write_ordered.iter().map(|(_, rows)| rows.len()).sum();
        self.write_ordered.retain_all_by_cell(|di, row| other.write_ordered.get(di).contains(row));
        changed |= self.write_ordered.iter().map(|(_, rows)| rows.len()).sum::<usize>() != ordered_before;
        let mut extra_reads: Vec<(u16, Arc<Vec<LiveRead>>)> = Vec::new();
        let mut ri = 0usize;
        for (o_key, or_arc) in &other.live_reads.0 {
            while ri < self.live_reads.0.len() && self.live_reads.0[ri].0 < *o_key {
                ri += 1;
            }
            if ri < self.live_reads.0.len() && self.live_reads.0[ri].0 == *o_key {
                let cur_arc = &mut self.live_reads.0[ri].1;
                if Arc::ptr_eq(cur_arc, or_arc) && !is_back_edge {
                    ri += 1;
                    continue;
                }
                let cur_vec = Arc::make_mut(cur_arc);
                changed |= join_reads(cur_vec, or_arc, is_back_edge, split_pinned_mode, by_reader);
                ri += 1;
            } else {
                let arc = if !is_back_edge {
                    Arc::clone(or_arc)
                } else {
                    let mut v: Vec<LiveRead> = or_arc.as_ref().clone();
                    for entry in &mut v {
                        entry.via_back_edge = true;
                        entry.cover_until = 0;
                        entry.own_route_ok = false;
                        entry.own_route_hops.clear();
                    }
                    Arc::new(v)
                };
                extra_reads.push((*o_key, arc));
                changed = true;
            }
        }
        if !extra_reads.is_empty() {
            let old = std::mem::take(&mut self.live_reads.0);
            let mut merged = Vec::with_capacity(old.len() + extra_reads.len());
            let (mut i, mut j) = (0usize, 0usize);
            while i < old.len() && j < extra_reads.len() {
                if old[i].0 < extra_reads[j].0 {
                    merged.push(old[i].clone());
                    i += 1;
                } else {
                    merged.push(extra_reads[j].clone());
                    j += 1;
                }
            }
            merged.extend_from_slice(&old[i..]);
            merged.extend_from_slice(&extra_reads[j..]);
            self.live_reads.0 = merged;
        }
        for ot in &other.pending_tokens {
            if let Some(cur) = self
                .pending_tokens
                .iter_mut()
                .find(|t| t.kind == ot.kind && t.sb == ot.sb && t.prod_pc == ot.prod_pc)
            {
                if ot.pred_rewritten && !cur.pred_rewritten {
                    cur.pred_rewritten = true;
                    changed = true;
                }
                if !ot.counted_depbar_seen && cur.counted_depbar_seen {
                    cur.counted_depbar_seen = false;
                    changed = true;
                }
            } else {
                self.pending_tokens.push(*ot);
                changed = true;
            }
        }
        for sb in 0..6 {
            if self.scoreboards[sb].join_with(&other.scoreboards[sb], is_back_edge) {
                changed = true;
            }
            // A path whose set is already 2 cycles old (or that never set the index) can never break S7 later, since
            // ages only grow until the next set, so it counts as exempt here: a branch that skips a USETMAXREG to the
            // row waiting on it must not take away the USETMAXREG path's exemption. The flag is compared and set by
            // what it means together with the age, so a join that adds nothing reports no change.
            let s7_safe = |exempt: bool, age: u8| exempt || age >= 2;
            let merged_safe = s7_safe(self.sb_set_exempt[sb], self.sb_set_age[sb])
                && s7_safe(other.sb_set_exempt[sb], other.sb_set_age[sb]);
            if other.sb_set_age[sb] < self.sb_set_age[sb] {
                self.sb_set_age[sb] = other.sb_set_age[sb];
                changed = true;
            }
            if merged_safe != s7_safe(self.sb_set_exempt[sb], self.sb_set_age[sb]) {
                self.sb_set_exempt[sb] = merged_safe;
                changed = true;
            }
        }
        for s in 0..4 {
            for oe in &other.reuse_slots[s] {
                if let Some(cur) = self.reuse_slots[s]
                    .iter_mut()
                    .find(|x| x.cell == oe.cell && x.setter_pc == oe.setter_pc)
                {
                    if oe.stale && !cur.stale {
                        cur.stale = true;
                        cur.stale_writer_pc = oe.stale_writer_pc;
                        changed = true;
                    }
                } else {
                    self.reuse_slots[s].push(oe.clone());
                    changed = true;
                }
            }
        }
        for oif in &other.active_issues {
            if let Some(cur) = self
                .active_issues
                .iter_mut()
                .find(|x| x.prod_pc == oif.prod_pc)
            {
                if oif.elapsed < cur.elapsed {
                    cur.elapsed = oif.elapsed;
                    changed = true;
                }
            } else {
                self.active_issues.push(oif.clone());
                changed = true;
            }
        }
        match (self.try_alloc_pending, other.try_alloc_pending) {
            (None, Some(_)) => {
                self.try_alloc_pending = other.try_alloc_pending;
                changed = true;
            }
            (Some((_, w1)), Some((_, w2))) if w1 != w2 && w1 < 6 => {
                if let Some((_, ref mut swb)) = self.try_alloc_pending {
                    *swb = 7;
                    changed = true;
                }
            }
            _ => {}
        }
        let merged_ldg = match (self.ldgsts, other.ldgsts) {
            (LdgstsState::AfterSts { sts_pc }, _) | (_, LdgstsState::AfterSts { sts_pc }) => {
                LdgstsState::AfterSts { sts_pc }
            }
            (LdgstsState::Filled, _) | (_, LdgstsState::Filled) => LdgstsState::Filled,
            _ => LdgstsState::Idle,
        };
        if merged_ldg != self.ldgsts {
            self.ldgsts = merged_ldg;
            changed = true;
        }
        let old_aff_len = self.ur_affine.len();
        self.ur_affine.retain(|kv| other.ur_affine.contains(kv));
        if self.ur_affine.len() != old_aff_len {
            changed = true;
        }
        changed
    }

    /// Ages every event by `step` cycles. A fixed-latency def or read leaves its window once it is as old as its
    /// cell's horizon, past every floor that could charge it, and a barriered one stays, held at that horizon.
    fn advance_cycles(&mut self, step: u8, eff_step: u8, horizons: WindowHorizons) {
        if step == 0 && eff_step == 0 {
            return;
        }
        let delta = Cycles::from(step);
        let eff_delta = Cycles::from(eff_step);
        self.live_defs.retain_all_by_cell(|di, d| {
            let h = cell_horizon(horizons, di);
            d.elapsed = d.elapsed.saturating_add(delta);
            d.eff_elapsed = d.eff_elapsed.saturating_add(eff_delta);
            if d.sb_write_mask != 0 || d.never_barriered || d.unsb_write || d.needs_wgmma_wait || d.needs_tmem_sync {
                d.elapsed = d.elapsed.min(h);
                d.eff_elapsed = d.eff_elapsed.min(h);
                true
            } else {
                d.elapsed < h
            }
        });
        self.live_reads.retain_all_by_cell(|di, r| {
            // Only the latest read of a cell is charged a census figure (a guard reader's WAR). An earlier one is
            // charged at most a table floor, so it takes the general horizon, as Python drops an earlier reader
            // past the largest floor it can charge and never the latest (stall_floors.earlier_horizon).
            let h = if r.latest_for_cell { cell_horizon(horizons, di) } else { horizons.general };
            r.elapsed = r.elapsed.saturating_add(delta);
            r.sb_age = r.sb_age.saturating_add(delta);
            if r.has_active_sb() {
                r.elapsed = r.elapsed.min(h);
                r.sb_age = r.sb_age.min(h);
                true
            } else {
                r.elapsed < h
            }
        });
        for sb in 0..6 {
            self.sb_set_age[sb] = self.sb_set_age[sb].saturating_add(step);
        }
        self.active_issues.retain_mut(|a| {
            let next = a.elapsed.saturating_add(delta);
            a.elapsed = next;
            next < a.max_floor.max(1)
        });
    }

    /// Credit return-edge cycles (`ret_rel`) ONLY to scoreboard/WAR-elision ages, leaving
    /// fixed-latency RAW/WAW/WAR, issue-floor, and TRY_ALLOC ages untouched.
    fn advance_sb_only(&mut self, credit: u8, horizons: WindowHorizons) {
        if credit == 0 {
            return;
        }
        let delta = Cycles::from(credit);
        for sb in 0..6 {
            self.sb_set_age[sb] = self.sb_set_age[sb].saturating_add(credit);
        }
        self.live_reads.mutate_where(
            |_| true,
            |r| {
                r.sb_age = r.sb_age.saturating_add(delta).min(horizons.predicate.max(horizons.general));
            },
        );
    }

    fn note_route_row(
        &mut self,
        inst: &TypedInst,
        never_exec: bool,
        cfg: &Cfg,
        pc: u32,
        pinned_stalls: Option<&[bool]>,
    ) {
        let row_all_st15 = inst.ctrl.stall >= 15;
        let row_breaks = !never_exec && unmodeled_or_no_target_own(inst, cfg, pc);
        let row_pinned = pinned_stalls.is_some_and(|ps| ps.get(pc as usize).copied().unwrap_or(false));
        if !row_all_st15 || row_breaks || !row_pinned {
            self.live_defs.mutate_where(
                |d| (!row_all_st15 && d.own_route_all_st15) || (row_breaks && d.own_route_ok) || (!row_pinned && d.pinned_route_ok),
                |d| {
                    d.own_route_all_st15 &= row_all_st15;
                    if row_breaks {
                        d.own_route_ok = false;
                    }
                    if !row_pinned {
                        d.pinned_route_ok = false;
                    }
                },
            );
            self.live_reads.mutate_where(
                |r| (!row_all_st15 && r.own_route_all_st15) || (row_breaks && r.own_route_ok) || (!row_pinned && r.pinned_route_ok),
                |r| {
                    r.own_route_all_st15 &= row_all_st15;
                    if row_breaks {
                        r.own_route_ok = false;
                    }
                    if !row_pinned {
                        r.pinned_route_ok = false;
                    }
                },
            );
        }
    }
}

/// Whether the overwriter at `cons` and the earlier writer or reader at `prod`, at or below it, lie in one loop that
/// the reference's loop walk takes (`stall_loops.iter_loop_bodies`): a branch back over at most 400 rows, none of them
/// another branch, call, return, exit, barrier or sync. The straight-line walks time every other loop's wrapped pairs.
/// A write or read live at such a pair's overwriter came round the loop, whether or not the CFG calls the latch its
/// back edge: it does not where a jump enters the loop below its head.
fn in_one_walked_loop(insts: &[TypedInst], cfg: &Cfg, cons: u32, prod: u32) -> bool {
    if prod < cons {
        return false;
    }
    let ends_body = |pc: u32| {
        matches!(
            insts[pc as usize].mnemonic.as_str(),
            "BRA" | "BRX" | "BRXU" | "JMP" | "JMX" | "CALL" | "RET" | "EXIT" | "BAR" | "BSYNC" | "WARPSYNC"
        )
    };
    // the only row of the body that may end it is its latch
    let Some(latch) = (cons..insts.len() as u32).take(401).find(|&pc| ends_body(pc)) else { return false };
    if latch < prod || !matches!(insts[latch as usize].mnemonic.as_str(), "BRA" | "JMP") {
        return false;
    }
    let Some(&latch_block) = cfg.block_of_pc.get(latch as usize) else { return false };
    cfg.blocks[latch_block as usize].succs.iter().any(|&(block, kind)| {
        let head = cfg.blocks[block as usize].start_pc;
        kind == EdgeKind::BranchTaken
            && head <= cons
            && head < latch
            && latch - head <= 400
            && !(head..cons).any(ends_body)
    })
}

fn unmodeled_or_no_target_own(inst: &TypedInst, cfg: &Cfg, pc: u32) -> bool {
    own_window_unmodeled_consumer(inst) || cfg.unresolved_branch_pcs.contains(&pc)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn guards_disjoint(
    upred: &UniformPredAnalysis,
    prod_pc: u32,
    prod_guard: Guard,
    prod_up_ver: Option<(u8, u32, bool)>,
    prod_pred_rewritten: bool,
    cons_pc: u32,
    cons_guard: Guard,
    cell: CellId,
) -> bool {
    // A consumer whose guard is false on every path never runs. Otherwise a rewritten guard proves nothing, and
    // that comes before the version test: a loop that reruns a definition gives both rows one static version.
    if upred.guard_always_false(cons_pc, cons_guard) {
        return true;
    }
    if prod_pred_rewritten {
        return false;
    }
    if upred.are_mutually_exclusive(prod_pc, prod_guard, prod_up_ver, cons_pc, cons_guard) {
        return true;
    }
    match (prod_guard, cons_guard) {
        (
            Guard::Pred {
                cell: p1,
                negated: n1,
                uniform: u1,
            },
            Guard::Pred {
                cell: p2,
                negated: n2,
                uniform: _,
            },
        ) if p1 == p2 && n1 != n2 => {
            // Uniform guards are disjoint for all cells; per-lane guards only for per-lane R/P cells.
            u1 || matches!(cell, CellId::Reg(_) | CellId::Pred(_))
        }
        _ => false,
    }
}

fn prov_tag(p: FloorProvenance) -> String {
    format!("{p:?}")
}

/// Verify raw `u128` words from scratch (decoding via `schema`, then checking CFG + timing).
pub fn verify_words(
    schema: &CompiledSchema,
    timing: &TimingDb,
    words: &[u128],
    addrs: Option<&[u64]>,
    elf_bytes: Option<&[u8]>,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
) -> VerifyReport {
    verify_words_with_elf_mode(schema, timing, words, addrs, elf_bytes, true, policy, pristine)
}

/// Verify raw `u128` words from scratch, optionally authenticating non-control bits against `elf_bytes`
/// (`allow_ctrl_edits = true`, used after control-word synthesis).
#[allow(clippy::too_many_arguments)]
pub fn verify_words_with_elf_mode(
    schema: &CompiledSchema,
    timing: &TimingDb,
    words: &[u128],
    addrs: Option<&[u64]>,
    elf_bytes: Option<&[u8]>,
    allow_ctrl_edits: bool,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
) -> VerifyReport {
    verify_words_with_elf_mode_and_pins(
        schema,
        timing,
        words,
        addrs,
        elf_bytes,
        allow_ctrl_edits,
        policy,
        pristine,
        None,
    )
}

/// Verify raw `u128` words from scratch, optionally carrying `pinned_stalls` so windows
/// along pinned instructions can verify under `policy.pinned_verify_timing_mode`.
#[allow(clippy::too_many_arguments)]
pub fn verify_words_with_elf_mode_and_pins(
    schema: &CompiledSchema,
    timing: &TimingDb,
    words: &[u128],
    addrs: Option<&[u64]>,
    elf_bytes: Option<&[u8]>,
    allow_ctrl_edits: bool,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
    pinned_stalls: Option<&[bool]>,
) -> VerifyReport {
    let n = words.len();
    // The words decode under the schema's arch, so a timing database of another arch would check them under the
    // wrong rules and report the wrong arch.
    if schema.arch != timing.arch {
        return VerifyReport {
            arch: schema.arch,
            provenance: CfgProvenance::WordsOnly,
            inst_count: n,
            hazards: vec![Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: 0,
                cons_addr: 0,
                prod_sig: String::new(),
                cons_sig: String::new(),
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 0,
                provenance: "arch.mismatch".into(),
                loop_carried: false,
                detail: format!("the schema is {} but the timing database is {}", schema.arch, timing.arch),
            }],
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            program_notes: Vec::new(),
            blocks: 0,
            back_edges: 0,
            rpo_passes: 0,
            loaded_layers: timing.loaded_layers.clone(),
        };
    }
    if let Some(a) = addrs {
        if a.len() != n {
            return VerifyReport {
                arch: schema.arch,
                provenance: CfgProvenance::WordsOnly,
                inst_count: n,
                hazards: vec![Hazard {
                    kind: HazardKind::ControlLegality,
                    prod_pc: None,
                    cons_pc: 0,
                    cons_addr: 0,
                    prod_sig: String::new(),
                    cons_sig: String::new(),
                    cell: String::new(),
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: a.len().min(u16::MAX as usize) as u16,
                    required: n.min(u16::MAX as usize) as u16,
                    provenance: "decode.address_count".into(),
                    loop_carried: false,
                    detail: format!(
                        "address slice length {} does not match instruction word count {n}",
                        a.len()
                    ),
                }],
                own_accepted: Vec::new(),
                own_accepted_routed: Vec::new(),
                own_accepted_routes: Vec::new(),
                guessed_rw: Vec::new(),
                program_notes: Vec::new(),
                blocks: 0,
                back_edges: 0,
                rpo_passes: 0,
                loaded_layers: timing.loaded_layers.clone(),
            };
        }
    }
    let mut insts = Vec::with_capacity(n);
    let mut pre_hazards = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        let addr = addrs.and_then(|a| a.get(i).copied()).unwrap_or((i as u64) * 16);
        match sass_schema_bin::decode_inst(schema, i as u32, addr, w, true) {
            Ok(inst) => insts.push(inst),
            Err(sass_schema_bin::DecodeError::IllegalControlWord {
                idx,
                variant_key,
                violation,
            }) => {
                pre_hazards.push(Hazard {
                    kind: HazardKind::ControlLegality,
                    prod_pc: None,
                    cons_pc: idx,
                    cons_addr: addr,
                    prod_sig: String::new(),
                    cons_sig: variant_key,
                    cell: String::new(),
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: 0,
                    required: 1,
                    provenance: violation.rule,
                    loop_carried: false,
                    detail: violation.detail,
                });
                // Decode again ignoring control legality so the remaining verifier checks run completely.
                if let Ok(inst) = sass_schema_bin::decode_inst(schema, i as u32, addr, w, false) {
                    insts.push(inst);
                }
            }
            Err(e) => {
                pre_hazards.push(Hazard {
                    kind: HazardKind::ControlLegality,
                    prod_pc: None,
                    cons_pc: i as u32,
                    cons_addr: addr,
                    prod_sig: String::new(),
                    cons_sig: format!("UNROUTED(0x{w:032x})"),
                    cell: String::new(),
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: 0,
                    required: 1,
                    provenance: "decode".into(),
                    loop_carried: false,
                    detail: e.to_string(),
                });
                return VerifyReport {
                    arch: schema.arch,
                    provenance: CfgProvenance::WordsOnly,
                    inst_count: n,
                    hazards: pre_hazards,
                    own_accepted: Vec::new(),
                    own_accepted_routed: Vec::new(),
                    own_accepted_routes: Vec::new(),
                    guessed_rw: Vec::new(),
                    program_notes: Vec::new(),
                    blocks: 0,
                    back_edges: 0,
                    rpo_passes: 0,
                    loaded_layers: timing.loaded_layers.clone(),
                };
            }
        }
    }

    let mut guessed_rw = Vec::new();
    if let Some(ins) = find_unattested_rw(schema, timing, &insts) {
        if policy.allow_guessed_rw {
            guessed_rw = unattested_rw_sigs(schema, timing, &insts);
        } else {
            pre_hazards.push(Hazard {
                kind: HazardKind::UnknownPairRefused,
                prod_pc: None,
                cons_pc: ins.idx,
                cons_addr: ins.addr,
                prod_sig: String::new(),
                cons_sig: ins.full_sig.clone(),
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 1,
                provenance: "rw_unattested".into(),
                loop_carried: false,
                detail: format!(
                    "no corpus row, attested form or analytic rule backs the register read-write set of {} ({}), so it \
                     is a guess",
                    ins.full_sig, ins.variant_key
                ),
            });
        }
    }

    let cfg = build_cfg_with_elf_mode(&insts, elf_bytes, allow_ctrl_edits);
    let mut report = verify_with_cfg_horizons_and_pins(
        timing,
        &insts,
        &cfg,
        policy,
        pristine,
        timing.window_horizons(),
        pinned_stalls,
    );
    if !pre_hazards.is_empty() {
        let mut all = pre_hazards;
        all.extend(report.hazards);
        report.hazards = all;
    }
    report.guessed_rw = guessed_rw;
    report
}

/// Whether a live row's register read-write set has no backing: its rule's guess (`RW_RULE_GUESSED`) that neither
/// tier answers before the rule (`rw_rule_forms`), or a variant with no corpus rows (`RW_UNATTESTED`) whose
/// root has no rule, unless the oracle probed its form (`rw_synth_opcodes`).
fn is_unattested_inst(schema: &CompiledSchema, bundle: Option<&MinedBundle>, ins: &TypedInst) -> bool {
    let Some(v) = schema.variants.get(ins.variant_id as usize) else {
        return false;
    };
    let form = || sass_schema_bin::rw_synth_form_for_inst(schema, ins);
    let oracle_probed = v.rw.states.is_empty()
        && !v.rw.operands.is_empty()
        && bundle
            .and_then(|b| b.rw_synth_opcodes.as_ref())
            .and_then(|by_variant| by_variant.get(&ins.variant_key))
            .is_some_and(|probed| form().is_some_and(|f| probed.contains(&f)));
    // a bare CONST operand may print what its `O` does not say (`has_bare_const_operand`), so its form excuses no guess
    let tier_answers_rule_root = || {
        !sass_schema_bin::has_bare_const_operand(schema, ins)
            && bundle
                .and_then(|b| b.rw_rule_forms.as_ref())
                .is_some_and(|forms| form().is_some_and(|f| forms.contains(&f)))
    };
    let rule_roots = bundle.and_then(|b| b.rw_rule_roots.as_ref());
    !oracle_probed
        && ((ins.flags.contains(InstFlags::RW_RULE_GUESSED) && !tier_answers_rule_root())
            || (ins.flags.contains(InstFlags::RW_UNATTESTED)
                && bundle.is_some()
                && rule_roots.is_none_or(|roots| !roots.contains(&ins.mnemonic))))
}

/// Collect sorted unique `full_sig` names for instructions with unattested R/W sets.
pub fn unattested_rw_sigs(
    schema: &CompiledSchema,
    timing: &TimingDb,
    insts: &[TypedInst],
) -> Vec<String> {
    let mut out: Vec<String> = insts
        .iter()
        .filter(|i| !i.guard.is_never() && is_unattested_inst(schema, timing.bundle.as_ref(), i))
        .map(|i| i.full_sig.clone())
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Return the first live instruction whose register read-write set has no corpus, oracle-probed, or
/// analytic-rule backing (`RW_RULE_GUESSED`, or `RW_UNATTESTED` outside `timing.bundle.rw_rule_roots`).
pub fn find_unattested_rw<'a>(
    schema: &CompiledSchema,
    timing: &TimingDb,
    insts: &'a [TypedInst],
) -> Option<&'a TypedInst> {
    insts
        .iter()
        .find(|i| !i.guard.is_never() && is_unattested_inst(schema, timing.bundle.as_ref(), i))
}

/// Verify already-decoded instructions over CFG and `timing`.
pub fn verify_insts(
    timing: &TimingDb,
    insts: &[TypedInst],
    elf_bytes: Option<&[u8]>,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
) -> VerifyReport {
    let cfg = build_cfg(insts, elf_bytes);
    verify_with_cfg(timing, insts, &cfg, policy, pristine)
}

/// An own-window row's opcode root as its text names it, so a transfer that never transfers still counts.
fn own_window_root(inst: &TypedInst) -> &str {
    inst.mnemonic.split('.').next().unwrap_or("")
}

/// A root compiled_own's _MNEMONIC (`[A-Z][A-Z0-9_]*`) cannot read, `__` (no mnemonic) among them.
fn own_window_unreadable(root: &str) -> bool {
    !root.starts_with(|c: char| c.is_ascii_uppercase())
        || !root.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

/// Python's own-window clause 4 on a window row (compiled_own._moves_control): vouch's transfer and window control
/// roots, cfg.flow_row's control and flow roots, an unreadable root, or a row that names a target. A row the decoder
/// gives any flow but Fallthrough counts too.
fn own_window_moves_control(inst: &TypedInst) -> bool {
    const ROOTS: [&str; 17] = [
        "BSYNC", "BSSY", "BREAK", "WARPSYNC", "YIELD", "NANOSLEEP", "TRAP", "ACQBULK", "BMOV", "RTT", "PRET",
        "LEPC", "ULEPC", "RPCMOV", "R2B", "B2R", "LONGJMP",
    ];
    const PREFIXES: [&str; 11] = [
        "BRA", "JMP", "EXIT", "RET", "KILL", "CALL", "BRX", "JMX", "JCAL", "BPT", "ENDCOLLECTIVE",
    ];
    let root = own_window_root(inst);
    own_window_unreadable(root)
        || ROOTS.contains(&root)
        || PREFIXES.iter().any(|p| root.starts_with(p))
        || inst.branch_target.is_some()
        || inst.jump_abs_target.is_some()
        || !matches!(inst.flow, FlowKind::Fallthrough)
}

/// Python's own-window clause 4 on the consumer (compiled_own._unmodeled, _no_row_target): a transfer the CFG does
/// not model, an unreadable root, or a jump that names no row.
fn own_window_unmodeled_consumer(inst: &TypedInst) -> bool {
    let root = own_window_root(inst);
    own_window_unreadable(root)
        || matches!(root, "CALL" | "CALLU" | "CALLA" | "RET" | "RETU" | "LONGJMP")
        || ["BRX", "JMX", "JCAL"].iter().any(|p| root.starts_with(p))
        || (matches!(root, "BRA" | "JMP") && inst.branch_target.is_none() && inst.jump_abs_target.is_none())
}

struct LdgFullDrainInfo {
    reach_all: [Vec<bool>; 6],
    reach_some: [Vec<bool>; 6],
    ends: Vec<bool>,
    ends_some: Vec<bool>,
    has_waitable_call_drain: [Vec<bool>; 6],
}

impl LdgFullDrainInfo {
    #[inline]
    fn is_waitable_call_drain(inst: &TypedInst, cfg: &Cfg, pc: u32, sb: u8) -> bool {
        if sb >= 6 || ((inst.ctrl.wait_mask >> sb) & 1) == 0 {
            return false;
        }
        let live = !inst.guard.is_never() && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
        matches!(inst.flow, FlowKind::Call | FlowKind::Ret) && live
            || cfg.unresolved_branch_pcs.contains(&pc)
            || cfg.opaque_indirect_pcs.contains(&pc)
            || cfg.unresolved_bsync_pcs.contains(&pc)
            || cfg.unresolved_collective_pcs.contains(&pc)
    }

    fn build(insts: &[TypedInst], cfg: &Cfg) -> Self {
        let nb = cfg.blocks.len();
        let mut ends = vec![false; nb];
        let mut ends_some = vec![false; nb];
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            if blk.succs.is_empty() {
                ends[bi] = true;
                ends_some[bi] = true;
                continue;
            }
            if blk.end_pc > blk.start_pc {
                let lpc = blk.end_pc - 1;
                let last = &insts[lpc as usize];
                let live = !last.guard.is_never()
                    && !last.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
                if live
                    && (matches!(last.flow, FlowKind::Exit | FlowKind::Trap | FlowKind::Ret)
                        || cfg.unresolved_branch_pcs.contains(&lpc)
                        || cfg.opaque_indirect_pcs.contains(&lpc)
                        || cfg.unresolved_bsync_pcs.contains(&lpc)
                        || cfg.unresolved_collective_pcs.contains(&lpc)
                        || cfg.deep_call_pcs.contains(&lpc)
                        || (matches!(last.flow, FlowKind::Call)
                            && blk.succs.iter().all(|&(_, k)| k != EdgeKind::BranchTaken)))
                {
                    ends[bi] = true;
                    if !last.guard.may_skip()
                        || matches!(last.flow, FlowKind::Call | FlowKind::Ret)
                        || cfg.unresolved_branch_pcs.contains(&lpc)
                        || cfg.opaque_indirect_pcs.contains(&lpc)
                        || cfg.unresolved_bsync_pcs.contains(&lpc)
                        || cfg.unresolved_collective_pcs.contains(&lpc)
                        || cfg.deep_call_pcs.contains(&lpc)
                    {
                        ends_some[bi] = true;
                    }
                }
            }
        }

        let empty_vec = vec![false; nb];
        let mut reach_all: [Vec<bool>; 6] = [
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
        ];
        let mut reach_some_all: [Vec<bool>; 6] = [
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
        ];
        let mut has_waitable_call_drain: [Vec<bool>; 6] = [
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec.clone(),
            empty_vec,
        ];
        for sb in 0..6u8 {
            let mut has_full_drain = vec![false; nb];
            let mut any_full_depbar = false;
            let mut q = std::collections::VecDeque::new();
            let mut reach_some = vec![false; nb];
            let mut q_dep = std::collections::VecDeque::new();
            let mut reach_some_depbar = vec![false; nb];
            for (bi, blk) in cfg.blocks.iter().enumerate() {
                if (blk.start_pc..blk.end_pc)
                    .any(|pc| ((sass_cfg::depbar_drains_mask(&insts[pc as usize]) >> sb) & 1) != 0)
                {
                    any_full_depbar = true;
                    has_full_drain[bi] = true;
                    reach_some[bi] = true;
                    q.push_back(bi);
                    reach_some_depbar[bi] = true;
                    q_dep.push_back(bi);
                }
            }
            while let Some(b) = q_dep.pop_front() {
                for &(p, kind) in &cfg.blocks[b].preds {
                    let pu = p as usize;
                    if pu < nb
                        && !reach_some_depbar[pu]
                        && !ends_some[pu]
                        && !matches!(kind, EdgeKind::CallReturn | EdgeKind::CallStraightLine)
                    {
                        reach_some_depbar[pu] = true;
                        q_dep.push_back(pu);
                    }
                }
            }
            if any_full_depbar {
                for (bi, blk) in cfg.blocks.iter().enumerate() {
                    if !has_full_drain[bi]
                        && (blk.start_pc..blk.end_pc).any(|pc| {
                            Self::is_waitable_call_drain(&insts[pc as usize], cfg, pc, sb)
                        })
                    {
                        has_waitable_call_drain[sb as usize][bi] = true;
                        has_full_drain[bi] = true;
                        reach_some[bi] = true;
                        q.push_back(bi);
                    }
                }
            }
            while let Some(b) = q.pop_front() {
                for &(p, _) in &cfg.blocks[b].preds {
                    let pu = p as usize;
                    if pu < nb && !reach_some[pu] {
                        reach_some[pu] = true;
                        q.push_back(pu);
                    }
                }
            }
            let mut ra = reach_some.clone();
            loop {
                let mut changed = false;
                for (bi, blk) in cfg.blocks.iter().enumerate() {
                    let next = has_full_drain[bi]
                        || (reach_some[bi]
                            && !ends[bi]
                            && !blk.succs.is_empty()
                            && blk.succs.iter().all(|&(s, _)| ra[s as usize]));
                    if ra[bi] != next {
                        ra[bi] = next;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            reach_all[sb as usize] = ra;
            reach_some_all[sb as usize] = reach_some_depbar;
        }
        Self {
            reach_all,
            reach_some: reach_some_all,
            ends,
            ends_some,
            has_waitable_call_drain,
        }
    }

    fn all_paths_full_drain_after(&self, pc: u32, sb: u8, insts: &[TypedInst], cfg: &Cfg) -> bool {
        if sb >= 6 {
            return false;
        }
        let Some(&b_u32) = cfg.block_of_pc.get(pc as usize) else {
            return false;
        };
        let b = b_u32 as usize;
        let Some(blk) = cfg.blocks.get(b) else {
            return false;
        };
        let has_call_drain_in_kernel = self.has_waitable_call_drain[sb as usize].iter().any(|&v| v);
        if ((pc + 1)..blk.end_pc).any(|j| {
            ((sass_cfg::depbar_drains_mask(&insts[j as usize]) >> sb) & 1) != 0
                || (has_call_drain_in_kernel
                    && Self::is_waitable_call_drain(&insts[j as usize], cfg, j, sb))
        }) {
            return true;
        }
        !self.ends[b]
            && !blk.succs.is_empty()
            && blk
                .succs
                .iter()
                .all(|&(s, _)| self.reach_all[sb as usize].get(s as usize).copied().unwrap_or(false))
    }

    fn some_path_full_drain_after(&self, pc: u32, sb: u8, insts: &[TypedInst], cfg: &Cfg) -> bool {
        if sb >= 6 {
            return false;
        }
        let Some(&b_u32) = cfg.block_of_pc.get(pc as usize) else {
            return false;
        };
        let b = b_u32 as usize;
        let Some(blk) = cfg.blocks.get(b) else {
            return false;
        };
        if ((pc + 1)..blk.end_pc)
            .any(|j| ((sass_cfg::depbar_drains_mask(&insts[j as usize]) >> sb) & 1) != 0)
        {
            return true;
        }
        !self.ends_some[b]
            && blk
                .succs
                .iter()
                .filter(|&&(_, kind)| !matches!(kind, EdgeKind::CallReturn | EdgeKind::CallStraightLine))
                .any(|&(s, _)| self.reach_some[sb as usize].get(s as usize).copied().unwrap_or(false))
    }
}

/// Verify decoded instructions using a prebuilt `Cfg`.
pub fn verify_with_cfg(
    timing: &TimingDb,
    insts: &[TypedInst],
    cfg: &Cfg,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
) -> VerifyReport {
    verify_with_cfg_horizons(timing, insts, cfg, policy, pristine, timing.window_horizons())
}

/// `verify_with_cfg` with the window horizons worked out by the caller, which must be `timing.window_horizons()`:
/// a scheduler that verifies one kernel many times works them out once.
pub fn verify_with_cfg_horizons(
    timing: &TimingDb,
    insts: &[TypedInst],
    cfg: &Cfg,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
    horizons: WindowHorizons,
) -> VerifyReport {
    verify_with_cfg_horizons_and_pins(timing, insts, cfg, policy, pristine, horizons, None)
}

/// `verify_with_cfg_horizons` with an optional per-PC `pinned_stalls` mask for
/// `pinned_verify_timing_mode`.
pub fn verify_with_cfg_horizons_and_pins(
    timing: &TimingDb,
    insts: &[TypedInst],
    cfg: &Cfg,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
    horizons: WindowHorizons,
    pinned_stalls: Option<&[bool]>,
) -> VerifyReport {
    verify_with_floors(insts, cfg, policy, pristine, horizons, pinned_stalls, &FloorMemo::new(timing))
}

/// `verify_with_cfg_horizons_and_pins` with the floor answers kept by the caller, who may hand the same memo to
/// every verify of these rows while only their control words change.
#[allow(clippy::too_many_arguments)]
pub fn verify_with_floors(
    insts: &[TypedInst],
    cfg: &Cfg,
    policy: &PolicyConfig,
    pristine: Option<&PristineCheck>,
    horizons: WindowHorizons,
    pinned_stalls: Option<&[bool]>,
    floors: &FloorMemo,
) -> VerifyReport {
    let timing = floors.db();
    let pristine = pristine.filter(|p| p.matches_insts(insts));
    if insts.is_empty() {
        // zero words with an ELF or malformed CFG metadata: nothing can be trusted -> refuse.
        let mut hazards: Vec<Hazard> = cfg
            .elf_error
            .iter()
            .map(|err_msg| Hazard {
                kind: HazardKind::OpaqueIndirectBranch,
                prod_pc: None,
                cons_pc: 0,
                cons_addr: 0,
                prod_sig: String::new(),
                cons_sig: String::new(),
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 1,
                provenance: "cfg.elf_auth".into(),
                loop_carried: false,
                detail: format!("ELF parse/authentication failed: {err_msg}"),
            })
            .collect();
        let mut push_empty_cfg_err = |cons_pc: u32, prov: &str, detail: &str| {
            hazards.push(Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc,
                cons_addr: 0,
                prod_sig: String::new(),
                cons_sig: String::new(),
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 1,
                provenance: prov.into(),
                loop_carried: false,
                detail: detail.into(),
            });
        };
        for &pc in &cfg.unresolved_collective_pcs {
            push_empty_cfg_err(pc, "cfg.out_of_range_pc", "unresolved collective PC on empty stream");
        }
        for &pc in &cfg.unresolved_branch_pcs {
            push_empty_cfg_err(pc, "cfg.out_of_range_pc", "unresolved branch PC on empty stream");
        }
        for &pc in &cfg.opaque_indirect_pcs {
            push_empty_cfg_err(pc, "cfg.out_of_range_pc", "opaque indirect PC on empty stream");
        }
        for &pc in &cfg.unresolved_bsync_pcs {
            push_empty_cfg_err(pc, "cfg.out_of_range_pc", "unresolved BSYNC PC on empty stream");
        }
        for &pc in &cfg.deep_call_pcs {
            push_empty_cfg_err(pc, "cfg.out_of_range_pc", "deep call PC on empty stream");
        }
        if policy.require_authenticated_elf_for_indirect {
            for &pc in &cfg.unauth_ret_pcs {
                push_empty_cfg_err(pc, "cfg.out_of_range_pc", "unauthenticated RET PC on empty stream");
            }
        }
        if !cfg.blocks.is_empty()
            || !cfg.entries.is_empty()
            || !cfg.rpo.is_empty()
            || !cfg.block_of_pc.is_empty()
            || !cfg.back_edges.is_empty()
        {
            push_empty_cfg_err(0, "cfg.malformed", "non-empty CFG topology for empty instruction stream");
        }
        return VerifyReport {
            arch: timing.arch,
            provenance: cfg.provenance.clone(),
            inst_count: 0,
            hazards,
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            program_notes: Vec::new(),
            blocks: cfg.blocks.len(),
            back_edges: cfg.back_edges.len(),
            rpo_passes: 0,
            loaded_layers: timing.loaded_layers.clone(),
        };
    }
    if cfg.blocks.is_empty() {
        return VerifyReport {
            arch: timing.arch,
            provenance: cfg.provenance.clone(),
            inst_count: insts.len(),
            hazards: vec![Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: 0,
                cons_addr: insts[0].addr,
                prod_sig: String::new(),
                cons_sig: insts[0].full_sig.clone(),
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 1,
                provenance: "cfg.empty".into(),
                loop_carried: false,
                detail: "empty CFG for non-empty instruction stream".into(),
            }],
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            program_notes: Vec::new(),
            blocks: 0,
            back_edges: cfg.back_edges.len(),
            rpo_passes: 0,
            loaded_layers: timing.loaded_layers.clone(),
        };
    }
    let bad_bounds = cfg.blocks.iter().any(|b| {
        b.start_pc > b.end_pc
            || (b.end_pc as usize) > insts.len()
            || b.succs.iter().any(|&(s, _)| (s as usize) >= cfg.blocks.len())
    }) || cfg.rpo.iter().any(|&bi| (bi as usize) >= cfg.blocks.len())
        || cfg.entries.iter().any(|&eb| (eb as usize) >= cfg.blocks.len());
    if bad_bounds {
        return VerifyReport {
            arch: timing.arch,
            provenance: cfg.provenance.clone(),
            inst_count: insts.len(),
            hazards: vec![Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: 0,
                cons_addr: insts[0].addr,
                prod_sig: String::new(),
                cons_sig: insts[0].full_sig.clone(),
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 1,
                provenance: "cfg.malformed".into(),
                loop_carried: false,
                detail: "malformed CFG block bounds or block index out of range".into(),
            }],
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            program_notes: Vec::new(),
            blocks: cfg.blocks.len(),
            back_edges: cfg.back_edges.len(),
            rpo_passes: 0,
            loaded_layers: timing.loaded_layers.clone(),
        };
    }

    let mut all_token_rows: Vec<(u32, u8, bool)> = Vec::new();
    for &bi in &cfg.rpo {
        let blk = &cfg.blocks[bi as usize];
        for pc in blk.start_pc..blk.end_pc {
            let inst = &insts[pc as usize];
            if !inst.guard.is_never() {
                if inst.mnemonic == "LDGDEPBAR" {
                    all_token_rows.push((pc, inst.ctrl.write_bar, true));
                } else if inst.mnemonic == "UTMACMDFLUSH" {
                    all_token_rows.push((pc, inst.ctrl.read_bar, false));
                }
            }
        }
    }
    let ldg_full_drain = LdgFullDrainInfo::build(insts, cfg);

    let upred = UniformPredAnalysis::analyze(insts, cfg);
    let reach = Reach::new(insts, cfg);
    let split_pinned_mode = policy.pinned_verify_timing_mode.is_some()
        && policy.pinned_verify_timing_mode != Some(policy.verify_timing_mode.unwrap_or(policy.timing_mode));
    let nb = cfg.blocks.len();
    let mut in_states: Vec<Option<BlockState>> = vec![None; nb];
    let mut by_reader = vec![Vec::new(); insts.len()];
    let mut dirty: Vec<bool> = vec![false; nb];
    if !cfg.entries.is_empty() {
        for &eb in &cfg.entries {
            if let Some(slot) = in_states.get_mut(eb as usize) {
                *slot = Some(BlockState::default());
                dirty[eb as usize] = true;
            }
        }
    } else {
        in_states[0] = Some(BlockState::default());
        dirty[0] = true;
    }

    let empty_unmet = BsyncUnmetInfo {
        cfg_is_closed: false,
        has_exit: false,
        cell_has_reader: Vec::new(),
        cell_sole_writer: Vec::new(),
    };

    // A proven trap's fall-through, which only the timing walk takes and the CFG's `back_edges` never saw, closes a
    // cycle when the row below the trap reaches the trap's block again: the trap blocks whose fall-through does.
    let trap_fall_back: AHashSet<usize> = cfg
        .noreturn_trap_pcs
        .iter()
        .filter_map(|&t| {
            let tb = *cfg.block_of_pc.get(t as usize)? as usize;
            let mut stack = vec![*cfg.block_of_pc.get(t as usize + 1)? as usize];
            let mut seen = vec![false; cfg.blocks.len()];
            while let Some(b) = stack.pop() {
                if b == tb {
                    return Some(tb);
                }
                if !std::mem::replace(&mut seen[b], true) {
                    stack.extend(cfg.timing_succs(b).into_iter().map(|(s, _)| s as usize));
                }
            }
            None
        })
        .collect();
    let mut passes = 0usize;
    let mut changed = true;
    while changed && passes < 64 {
        passes += 1;
        for &bi in &cfg.rpo {
            let bu = bi as usize;
            if !dirty[bu] {
                continue;
            }
            dirty[bu] = false;
            let Some(mut st) = in_states[bu].clone() else {
                continue;
            };
            let blk = &cfg.blocks[bu];
            for pc in blk.start_pc..blk.end_pc {
                let is_unres_call = unresolved_call_row(&insts[pc as usize], blk);
                let is_unres_br = cfg.unresolved_branch_pcs.contains(&pc);
                let is_unres_bsync = cfg.unresolved_bsync_pcs.contains(&pc);
                let is_unres_coll = cfg.unresolved_collective_pcs.contains(&pc);
                step_inst(
                    pc as usize,
                    insts,
                    timing,
                    &upred,
                    policy,
                    pinned_stalls,
                    cfg,
                    &reach,
                    &ldg_full_drain,
                    is_unres_call,
                    is_unres_br,
                    is_unres_bsync,
                    false,
                    is_unres_coll,
                    None,
                    &empty_unmet,
                    &mut st,
                    horizons,
                    floors,
                    None,
                    None,
                );
            }
            // Clear intra-BB `same_bb` once at BB exit so outgoing edges can Arc::clone in O(1).
            st.live_defs.mutate_where(|d| d.same_bb, LiveDef::leave_block);
            let br_pc = blk.end_pc.saturating_sub(1);
            let br_inst = &insts[br_pc as usize];
            let is_branch_flow = matches!(br_inst.flow, FlowKind::Branch { .. });
            let is_div_or_conv = is_branch_flow
                && br_inst.full_sig.split('.').any(|m| matches!(m, "DIV" | "CONV"));
            // a poll's edge says its guard's value only when the branch condition is a single predicate
            // whose modifier semantics prove the polled condition on that outgoing edge (item 31c/31e).
            let trywait_br_info = if is_branch_flow
                && !is_div_or_conv
                && !cfg.unresolved_branch_pcs.contains(&br_pc)
                && !br_inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
                && !br_inst
                    .uses()
                    .any(|u| matches!(u.cell, CellId::Reg(_) | CellId::UReg(_)))
            {
                let mut has_any = false;
                let mut has_all = false;
                let mut has_u = false;
                let mut mods_ok = true;
                for m in br_inst.full_sig.split('.').skip(1) {
                    match m {
                        "ANY" => has_any = true,
                        "ALL" => has_all = true,
                        "U" => has_u = true,
                        // anything else is refused, `.INC` and `.DEC` included: they are counting branches whose
                        // edge semantics nothing here models, and no shipped BRA carries them
                        _ => {
                            mods_ok = false;
                            break;
                        }
                    }
                }
                if mods_ok && !(has_any && has_all) {
                    let non_guard_preds: Vec<_> = br_inst
                        .uses()
                        .filter(|u| !u.port.is_guard() && matches!(u.cell, CellId::Pred(_) | CellId::UPred(_)))
                        .collect();
                    let pred_cond = match br_inst.guard {
                        Guard::Pred { cell, negated, .. } if non_guard_preds.is_empty() => {
                            Some((cell, negated))
                        }
                        Guard::Always if non_guard_preds.len() == 1 => Some((
                            non_guard_preds[0].cell,
                            non_guard_preds[0].flags.contains(AccessFlags::PRED_NEGATED),
                        )),
                        _ => None,
                    };
                    pred_cond.map(|(cell, negated)| (cell, negated, has_any, has_all, has_u))
                } else {
                    None
                }
            } else {
                None
            };
            if is_div_or_conv {
                st.live_defs.mutate_where(
                    |d| d.tmem_trywait_pred.is_some(),
                    |d| d.tmem_trywait_pred = None,
                );
            }
            for (succ, edge_kind) in cfg.timing_succs(bu) {
                let su = succ as usize;
                let trap_fall = !blk.succs.contains(&(succ, edge_kind));
                let succ_start_pc = cfg.blocks[su].start_pc;
                // The reference joins every carried edge whose target row is at or above its source as a back edge
                // (stall_paths `_path_edges`, `join_windows`' `back`). The CFG's DFS can take such a jump as a tree
                // edge: an out-of-line retry block's jump back to its continuation, a RET to a CALL above its callee,
                // or a loop entered below its head. A cover then survived the jump. Taking either test only adds back
                // edges.
                let jumps_up = edge_kind != EdgeKind::Fallthrough && succ_start_pc <= br_pc;
                let is_back =
                    cfg.back_edges.contains(&(bi, succ)) || (trap_fall && trap_fall_back.contains(&bu)) || jumps_up;
                let forward_branch_hop = !is_back
                    && edge_kind == EdgeKind::BranchTaken
                    && br_pc < succ_start_pc
                    && matches!(insts[br_pc as usize].flow, FlowKind::Branch { .. })
                    && !cfg.unresolved_branch_pcs.contains(&br_pc)
                    && !unmodeled_or_no_target_own(&insts[br_pc as usize], cfg, br_pc);
                let keep_route = forward_branch_hop
                    || (!is_back
                        && edge_kind == EdgeKind::Fallthrough
                        && !unmodeled_or_no_target_own(&insts[br_pc as usize], cfg, br_pc));
                // Every other edge, a CALL's straight-line fall-through included, carries every pending event with no
                // credit, as verify_barriers' walk does (a CALL's fall-through charge is not ported, so it is 0 here).
                let mut edge_st = match edge_kind {
                    EdgeKind::BranchTaken if !is_back => {
                        // `edge_snapshot` (`verify_schedule.py:683-700, 1658`): drop fixed WAR reads
                        // originating at the block-ending transfer on forward taken branch/sync edges,
                        // keeping them on fall-through and loop-closing back-edges (`stall_loops.py`).
                        let has_branch_read = st.live_reads.iter().any(|(_, rs)| {
                            rs.iter().any(|r| {
                                r.reader_pc == br_pc
                                    && !r.is_async
                                    && !r.has_active_sb()
                            })
                        });
                        if has_branch_read {
                            let mut s = st.clone();
                            s.live_reads.retain_all(|r| {
                                r.reader_pc != br_pc
                                    || r.is_async
                                    || r.has_active_sb()
                            });
                            Some(s)
                        } else {
                            None
                        }
                    }
                    EdgeKind::CallReturn => {
                        // Return-edge `ret_rel` credits scoreboard/WAR-elision ages only, NEVER fixed-latency windows.
                        let ret_stall = insts[(blk.end_pc - 1) as usize].ctrl.stall;
                        let mut s = st.clone();
                        // `edge_snapshot` (`verify_schedule.py:683-700, 1688-1695`) drops a row's own WAR reads on every
                        // edge carried from it: the return read its target register before it transferred, so that
                        // read opens no window at the row it lands on. An async or scoreboarded read stays.
                        s.live_reads.retain_all(|r| r.reader_pc != br_pc || r.is_async || r.has_active_sb());
                        let credit = timing.ret_edge_credit(ret_stall);
                        s.advance_sb_only(credit, horizons);
                        Some(s)
                    }
                    _ => None,
                };
                if let Some((pred_cell, negated, has_any, has_all, has_u)) = trywait_br_info {
                    let pred_is_true_edge = match pred_cell {
                        CellId::UPred(_) => (edge_kind == EdgeKind::Fallthrough && negated)
                            || (edge_kind == EdgeKind::BranchTaken && !negated),
                        CellId::Pred(_) => {
                            if has_any {
                                negated && edge_kind == EdgeKind::Fallthrough
                            } else if has_all {
                                !negated && edge_kind == EdgeKind::BranchTaken
                            } else if has_u {
                                false
                            } else {
                                (edge_kind == EdgeKind::Fallthrough && negated)
                                    || (edge_kind == EdgeKind::BranchTaken && !negated)
                            }
                        }
                        _ => false,
                    };
                    if pred_is_true_edge
                        && st.live_defs.iter().any(|(_, ds)| {
                            ds.iter().any(|d| {
                                d.needs_tmem_sync
                                    && d.tmem_trywait_pred.is_some_and(|(p, _)| p == pred_cell)
                            })
                        })
                    {
                        let s = edge_st.get_or_insert_with(|| st.clone());
                        s.live_defs.mutate_where(
                            |d| {
                                d.needs_tmem_sync
                                    && d.tmem_trywait_pred.is_some_and(|(p, _)| p == pred_cell)
                            },
                            |d| {
                                if d.needs_tmem_sync
                                    && d.tmem_trywait_pred.is_some_and(|(p, _)| p == pred_cell)
                                {
                                    d.needs_tmem_sync = false;
                                    d.tmem_bar_addrs.clear();
                                    d.tmem_trywait_pred = None;
                                }
                            },
                        );
                    }
                }
                if forward_branch_hop {
                    let s = edge_st.get_or_insert_with(|| st.clone());
                    let hop = (br_pc, succ_start_pc);
                    s.live_defs.mutate_where(
                        |d| d.own_route_ok && (!d.own_route_has_hop || d.own_route_hops.last() != Some(&hop)),
                        |d| {
                            d.own_route_has_hop = true;
                            if d.own_route_hops.last() != Some(&hop) {
                                d.own_route_hops.push(hop);
                            }
                        },
                    );
                    s.live_reads.mutate_where(
                        |r| r.own_route_ok && (!r.own_route_has_hop || r.own_route_hops.last() != Some(&hop)),
                        |r| {
                            r.own_route_has_hop = true;
                            if r.own_route_hops.last() != Some(&hop) {
                                r.own_route_hops.push(hop);
                            }
                        },
                    );
                } else if !keep_route {
                    let s = edge_st.get_or_insert_with(|| st.clone());
                    s.live_defs.mutate_where(
                        |d| d.own_route_ok || !d.own_route_hops.is_empty(),
                        |d| {
                            d.own_route_ok = false;
                            d.own_route_hops.clear();
                        },
                    );
                    s.live_reads.mutate_where(
                        |r| r.own_route_ok || !r.own_route_hops.is_empty(),
                        |r| {
                            r.own_route_ok = false;
                            r.own_route_hops.clear();
                        },
                    );
                }
                let src_st = edge_st.as_ref().unwrap_or(&st);
                match &mut in_states[su] {
                    None => {
                        let mut cloned = src_st.clone();
                        if follows_a_path_end(insts, cfg.blocks[su].start_pc) {
                            cloned.write_ordered = SparseCells::default();
                        }
                        if is_back {
                            cloned.live_defs.mutate_where(
                                |d| !d.via_back_edge || d.cover_until != 0 || d.own_route_ok || !d.own_route_hops.is_empty(),
                                |d| {
                                    d.via_back_edge = true;
                                    d.cover_until = 0;
                                    d.own_route_ok = false;
                                    d.own_route_hops.clear();
                                },
                            );
                            cloned.live_reads.mutate_where(
                                |r| !r.via_back_edge || r.cover_until != 0 || r.own_route_ok || !r.own_route_hops.is_empty(),
                                |r| {
                                    r.via_back_edge = true;
                                    r.cover_until = 0;
                                    r.own_route_ok = false;
                                    r.own_route_hops.clear();
                                },
                            );
                        }
                        in_states[su] = Some(cloned);
                        dirty[su] = true;
                    }
                    Some(prev) => {
                        if prev.join_with(src_st, is_back, split_pinned_mode, &mut by_reader) {
                            dirty[su] = true;
                        }
                    }
                }
            }
        }
        changed = dirty.iter().any(|&d| d);
    }

    // Final deterministic hazard collection pass over converged block input states.
    // Build strict BSYNC `unmet` metadata: write-only, single-writer, zero readers, closed CFG.
    let mut cell_has_reader: Vec<bool> = vec![false; MAX_DENSE_CELLS];
    let mut cell_sole_writer: Vec<Option<u32>> = vec![None; MAX_DENSE_CELLS];
    let mut cell_multi_writer: Vec<bool> = vec![false; MAX_DENSE_CELLS];
    let mut has_exit = false;
    for (pc_i, inst) in insts.iter().enumerate() {
        let pc_u = pc_i as u32;
        if matches!(inst.flow, FlowKind::Exit)
            && !inst.guard.is_never()
            && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
        {
            has_exit = true;
        }
        for acc in &inst.accesses {
            let di = acc.cell.dense_id();
            if di >= MAX_DENSE_CELLS {
                continue;
            }
            match acc.kind {
                AccessKind::Use => {
                    cell_has_reader[di] = true;
                }
                AccessKind::Def => {
                    if cell_multi_writer[di] {
                        continue;
                    }
                    match cell_sole_writer[di] {
                        None => cell_sole_writer[di] = Some(pc_u),
                        Some(prev) if prev != pc_u => {
                            cell_sole_writer[di] = None;
                            cell_multi_writer[di] = true;
                        }
                        Some(_) => {}
                    }
                }
            }
        }
    }

    let has_unres_ret = cfg.blocks.iter().enumerate().any(|(bu, blk)| {
        in_states[bu].is_some()
            && blk.end_pc > blk.start_pc
            && matches!(insts[(blk.end_pc - 1) as usize].flow, FlowKind::Ret)
            && !upred.guard_always_false(blk.end_pc - 1, insts[(blk.end_pc - 1) as usize].guard)
            && !insts[(blk.end_pc - 1) as usize]
                .flags
                .contains(InstFlags::COND_OP_ALWAYS_FALSE)
            && blk.succs.iter().all(|&(_, k)| k != EdgeKind::CallReturn)
    });
    let has_unres_call = cfg.blocks.iter().enumerate().any(|(bu, blk)| {
        in_states[bu].is_some()
            && blk.end_pc > blk.start_pc
            && matches!(insts[(blk.end_pc - 1) as usize].flow, FlowKind::Call)
            && !upred.guard_always_false(blk.end_pc - 1, insts[(blk.end_pc - 1) as usize].guard)
            && !insts[(blk.end_pc - 1) as usize]
                .flags
                .contains(InstFlags::COND_OP_ALWAYS_FALSE)
            && blk.succs.iter().all(|&(_, k)| k != EdgeKind::BranchTaken)
    });
    let has_live_indirect = insts.iter().any(|i| {
        i.flow == FlowKind::IndirectBranch && !i.guard.is_never() && !i.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
    });
    // The reference's `Unknown.closed` is false once a transfer no walk follows lies in a callee (`callee_xfer`,
    // sass_sched/cfg.py:1088 and 1112), an indirect branch tabled or not or an unresolved BSYNC among them (`rows`
    // holds `bsync`, 1008-1012); with no callee map here, any live CALL beside one counts.
    let has_live_call = insts.iter().any(|i| i.flow == FlowKind::Call && !i.guard.is_never());
    let cfg_is_closed = cfg.opaque_indirect_pcs.is_empty()
        && cfg.unresolved_branch_pcs.is_empty()
        && cfg.unauth_ret_pcs.is_empty()
        && cfg.unresolved_collective_pcs.is_empty()
        && cfg.landing_ret_pcs.is_empty()
        && !(has_live_call && (has_live_indirect || !cfg.unresolved_bsync_pcs.is_empty()))
        && !has_unres_call
        && !has_unres_ret;
    let bsync_unmet = BsyncUnmetInfo {
        cfg_is_closed,
        has_exit,
        cell_has_reader,
        cell_sole_writer,
    };

    let opq_targets = (has_unres_ret
        || has_unres_call
        || has_live_indirect
        || !cfg.landing_ret_pcs.is_empty()
        || !cfg.unresolved_bsync_pcs.is_empty()
        || !cfg.unresolved_collective_pcs.is_empty())
    .then(|| OpaqueRetTargets::build(insts, &upred));

    let mut raw_hazards = Vec::new();
    let mut own_routes: OwnRouteMap = AHashMap::new();
    let mut unconverged = |provenance: &str, visits: usize, detail: String| {
        raw_hazards.push(Hazard {
            kind: HazardKind::VerificationUnconverged,
            prod_pc: None,
            cons_pc: 0,
            cons_addr: insts[0].addr,
            prod_sig: String::new(),
            cons_sig: String::new(),
            cell: String::new(),
            prod_port: String::new(),
            cons_port: String::new(),
            observed: visits.min(u16::MAX as usize) as u16,
            required: 1,
            provenance: provenance.into(),
            loop_carried: true,
            detail,
        });
    };
    if changed {
        unconverged(
            "cfg.fixpoint_cap",
            passes,
            format!("CFG dataflow walk did not converge within {passes} passes"),
        );
    }
    if let Some(cap) = cfg.bsync_pairing_cap {
        unconverged(
            "cfg.bsync_pairing_cap",
            cap,
            format!("BSYNC pairing did not converge within {cap} block visits"),
        );
    }
    for &bi in &cfg.rpo {
        let bu = bi as usize;
        let Some(mut st) = in_states[bu].clone() else {
            continue;
        };
        let blk = &cfg.blocks[bu];
        for pc in blk.start_pc..blk.end_pc {
            let is_unres_call = unresolved_call_row(&insts[pc as usize], blk);
            let is_unres_br = cfg.unresolved_branch_pcs.contains(&pc);
            let is_unres_bsync = cfg.unresolved_bsync_pcs.contains(&pc);
            let is_unres_ret = unresolved_ret_row(&insts[pc as usize], blk);
            let is_unres_coll = cfg.unresolved_collective_pcs.contains(&pc);
            step_inst(
                pc as usize,
                insts,
                timing,
                &upred,
                policy,
                pinned_stalls,
                cfg,
                &reach,
                &ldg_full_drain,
                is_unres_call,
                is_unres_br,
                is_unres_bsync,
                is_unres_ret,
                is_unres_coll,
                opq_targets.as_ref(),
                &bsync_unmet,
                &mut st,
                horizons,
                floors,
                Some(&mut raw_hazards),
                Some(&mut own_routes),
            );
        }
    }

    // Pre-TRY_ALLOC backward Dijkstra drain check (handles overwritten slower writers,
    // unresolved transfers landing on TRY_ALLOC, and value-noop UnknownDrain refusals cleanly).
    check_tryalloc_pre_drain(timing, insts, &upred, cfg, &mut raw_hazards);
    // opaque CALL/RET/BPT/indirect/unresolved transfer law windows (`law_windows._law_opaque_records`).
    check_opaque_law_windows(timing, insts, cfg, &mut raw_hazards);

    // Reserved SB6 write_bar/read_bar check even on decoded/synthetic TypedInsts.
    for (pc, inst) in insts.iter().enumerate() {
        if inst.ctrl.write_bar == 6 {
            raw_hazards.push(Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: pc as u32,
                cons_addr: inst.addr,
                prod_sig: String::new(),
                cons_sig: inst.full_sig.clone(),
                cell: "SB6".into(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 6,
                required: 7,
                provenance: "WBAR".into(),
                loop_carried: false,
                detail: format!("reserved write barrier SB6 refused on {}", inst.variant_key),
            });
        }
        if inst.ctrl.read_bar == 6 {
            raw_hazards.push(Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: pc as u32,
                cons_addr: inst.addr,
                prod_sig: String::new(),
                cons_sig: inst.full_sig.clone(),
                cell: "SB6".into(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 6,
                required: 7,
                provenance: "RBAR".into(),
                loop_carried: false,
                detail: format!("reserved read barrier SB6 refused on {}", inst.variant_key),
            });
        }
        // S2 alloc-destless, as Python's barrier scan: a write barrier on a root that never takes one.
        if inst.ctrl.write_bar < 6 && S2_DESTLESS_ROOTS.contains(&inst.mnemonic.as_str()) {
            raw_hazards.push(Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: pc as u32,
                cons_addr: inst.addr,
                prod_sig: String::new(),
                cons_sig: inst.full_sig.clone(),
                cell: format!("SB{}", inst.ctrl.write_bar),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: inst.ctrl.write_bar as u16,
                required: 7,
                provenance: "barrier.S2_alloc_destless".into(),
                loop_carried: false,
                detail: format!("S2 alloc-destless: {} never sets a write barrier", inst.mnemonic),
            });
        }
        // S3 alloc-fixedlat, as Python's barrier scan: any barrier on a fixed-latency root.
        if (inst.ctrl.write_bar < 6 || inst.ctrl.read_bar < 6)
            && is_s3_fixed_root(timing.arch, &inst.mnemonic)
        {
            let sb = if inst.ctrl.write_bar < 6 {
                inst.ctrl.write_bar
            } else {
                inst.ctrl.read_bar
            };
            raw_hazards.push(Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: pc as u32,
                cons_addr: inst.addr,
                prod_sig: String::new(),
                cons_sig: inst.full_sig.clone(),
                cell: format!("SB{sb}"),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: sb as u16,
                required: 7,
                provenance: "barrier.S3_alloc_fixedlat".into(),
                loop_carried: false,
                detail: format!("S3 alloc-fixedlat: {} never allocates a barrier", inst.mnemonic),
            });
        }
        // S3 alloc-uc-readb, as Python's barrier scan: readb on BMOV that reads no R register.
        if inst.ctrl.read_bar < 6
            && inst.mnemonic == "BMOV"
            && !inst.accesses
                .iter()
                .any(|a| a.kind == sass_ir::AccessKind::Use && matches!(a.cell, CellId::Reg(_)))
        {
            raw_hazards.push(Hazard {
                kind: HazardKind::ControlLegality,
                prod_pc: None,
                cons_pc: pc as u32,
                cons_addr: inst.addr,
                prod_sig: String::new(),
                cons_sig: inst.full_sig.clone(),
                cell: format!("SB{}", inst.ctrl.read_bar),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: inst.ctrl.read_bar as u16,
                required: 7,
                provenance: "barrier.S3_alloc_uc_readb".into(),
                loop_carried: false,
                detail: format!(
                    "S3 alloc-uc-readb: {} reads no R: a readb is an illegal encoding",
                    inst.mnemonic
                ),
            });
        }
    }

    // S6 guarded-depbar, as Python's barrier scan, on every row, reachable or not: a false guard skips a
    // DEPBAR, so a guarded one drains nothing (step_inst) and is refused outright. No compiler emits one.
    for (pc, inst) in insts.iter().enumerate() {
        if inst.flags.contains(InstFlags::IS_DEPBAR) && inst.guard.may_skip() {
            raw_hazards.push(Hazard {
                kind: HazardKind::ScoreboardRaw,
                prod_pc: None,
                cons_pc: pc as u32,
                cons_addr: inst.addr,
                prod_sig: String::new(),
                cons_sig: inst.full_sig.clone(),
                cell: "DEPBAR".into(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 0,
                provenance: "barrier.S6".into(),
                loop_carried: false,
                detail: "S6 guarded-depbar: a guarded DEPBAR drains nothing".into(),
            });
        }
    }

    // S6: `LDGDEPBAR` (`write_bar`) and `UTMACMDFLUSH` (`read_bar`) completion tokens must
    // set a valid scoreboard `0..=5` (`missing-wrtdb`) and pass CFG-path `token_index_allowed`
    // (`_token_index_by_sets` + `_le_conflict`), unless drained inline under a full group wait (`token_inline_exempt`).
    for &bi in &cfg.rpo {
        if in_states[bi as usize].is_none() {
            continue;
        }
        let blk = &cfg.blocks[bi as usize];
        for pc in blk.start_pc..blk.end_pc {
            let inst = &insts[pc as usize];
            if inst.guard.is_never() {
                continue;
            }
            let (is_ldg, sb) = if inst.mnemonic == "LDGDEPBAR" {
                (true, inst.ctrl.write_bar)
            } else if inst.mnemonic == "UTMACMDFLUSH" {
                (false, inst.ctrl.read_bar)
            } else {
                continue;
            };
            // Law Z3: the bulk group wait drains a FLUSH's readb by index 7, so a FLUSH with no read
            // barrier needs none, as in Python's barrier_scan (which checks only LDGDEPBAR's write_bar 7)
            if !is_ldg && sb == 7 {
                continue;
            }
            let label = if is_ldg { "LDGDEPBAR" } else { "UTMACMDFLUSH" };
            let missing_sb = sb >= 6;
            let mut others_mask = 0u8;
            for &(opc, osb, _) in &all_token_rows {
                if opc != pc && osb < 6 {
                    others_mask |= 1u8 << osb;
                }
            }
            let (allowed, why) =
                sass_cfg::token_index_allowed(insts, cfg, pc as usize, Some(others_mask));
            let inline_ok = !missing_sb && sass_cfg::token_inline_exempt(insts, cfg, pc as usize, sb);
            let mismatch = !missing_sb && ((allowed >> sb) & 1) == 0 && !inline_ok;
            if missing_sb || mismatch {
                let detail = if missing_sb {
                    format!("S6 missing-wrtdb: {label} sets no completion token scoreboard")
                } else {
                    format!(
                        "S6 token-index: {label} SB{sb} invalid ({})",
                        why.unwrap_or_else(|| format!("allowed mask 0x{allowed:02x}"))
                    )
                };
                raw_hazards.push(Hazard {
                    kind: HazardKind::ScoreboardRaw,
                    prod_pc: None,
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: String::new(),
                    cons_sig: inst.full_sig.clone(),
                    cell: if sb < 6 { format!("SB{sb}") } else { label.into() },
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: sb as u16,
                    required: allowed as u16,
                    provenance: "barrier.S6".into(),
                    loop_carried: false,
                    detail,
                });
            }
        }
    }

    let inst_addr_sig = |pc: u32| -> (u64, String) {
        insts
            .get(pc as usize)
            .map_or((0, String::new()), |ins| (ins.addr, ins.full_sig.clone()))
    };
    for &pc in &cfg.unresolved_collective_pcs {
        match (insts.get(pc as usize), cfg.block_of_pc.get(pc as usize).copied()) {
            (Some(inst), Some(bi)) => {
                if in_states.get(bi as usize).and_then(|s| s.as_ref()).is_some() {
                    raw_hazards.push(Hazard {
                        kind: HazardKind::OpaqueIndirectBranch,
                        prod_pc: None,
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: String::new(),
                        cons_sig: inst.full_sig.clone(),
                        cell: String::new(),
                        prod_port: String::new(),
                        cons_port: String::new(),
                        observed: 0,
                        required: 1,
                        provenance: "barrier.X3.transfer-unresolved".into(),
                        loop_carried: false,
                        detail: "unpaired ENDCOLLECTIVE or backward WARPSYNC.COLLECTIVE region".into(),
                    });
                }
            }
            _ => {
                raw_hazards.push(Hazard {
                    kind: HazardKind::ControlLegality,
                    prod_pc: None,
                    cons_pc: pc,
                    cons_addr: 0,
                    prod_sig: String::new(),
                    cons_sig: String::new(),
                    cell: String::new(),
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: 0,
                    required: 1,
                    provenance: "cfg.out_of_range_pc".into(),
                    loop_carried: false,
                    detail: format!(
                        "unresolved_collective_pcs entry {pc} out of range for {} insts",
                        insts.len()
                    ),
                });
            }
        }
    }

    // Opaque indirect branch / unresolved branch / ELF authentication errors.
    if let Some(ref err_msg) = cfg.elf_error {
        raw_hazards.push(Hazard {
            kind: HazardKind::OpaqueIndirectBranch,
            prod_pc: None,
            cons_pc: 0,
            cons_addr: insts.first().map_or(0, |i| i.addr),
            prod_sig: String::new(),
            cons_sig: String::new(),
            cell: String::new(),
            prod_port: String::new(),
            cons_port: String::new(),
            observed: 0,
            required: 1,
            provenance: "cfg.elf_auth".into(),
            loop_carried: false,
            detail: format!("ELF parse/authentication failed: {err_msg}"),
        });
    }
    for &pc in &cfg.unresolved_branch_pcs {
        let (cons_addr, cons_sig) = inst_addr_sig(pc);
        raw_hazards.push(Hazard {
            kind: HazardKind::OpaqueIndirectBranch,
            prod_pc: None,
            cons_pc: pc,
            cons_addr,
            prod_sig: String::new(),
            cons_sig,
            cell: String::new(),
            prod_port: String::new(),
            cons_port: String::new(),
            observed: 0,
            required: 1,
            provenance: "cfg.unresolved_branch".into(),
            loop_carried: false,
            detail: "unresolved direct branch target".into(),
        });
    }
    for &pc in &cfg.opaque_indirect_pcs {
        let (cons_addr, cons_sig) = inst_addr_sig(pc);
        raw_hazards.push(Hazard {
            kind: HazardKind::OpaqueIndirectBranch,
            prod_pc: None,
            cons_pc: pc,
            cons_addr,
            prod_sig: String::new(),
            cons_sig,
            cell: String::new(),
            prod_port: String::new(),
            cons_port: String::new(),
            observed: 0,
            required: 1,
            provenance: "cfg.opaque_indirect".into(),
            loop_carried: false,
            detail: "unresolved indirect branch without authenticated ELF jump table".into(),
        });
    }
    if policy.require_authenticated_elf_for_indirect {
        for &pc in &cfg.unauth_ret_pcs {
            let (cons_addr, cons_sig) = inst_addr_sig(pc);
            raw_hazards.push(Hazard {
                kind: HazardKind::OpaqueIndirectBranch,
                prod_pc: None,
                cons_pc: pc,
                cons_addr,
                prod_sig: String::new(),
                cons_sig,
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: 0,
                required: 1,
                provenance: "cfg.unauthenticated_ret".into(),
                loop_carried: false,
                detail: "RET without authenticated ELF (words-only cannot certify callee/exit barriers)"
                    .into(),
            });
        }
    }
    // A call nested deeper than 8 calls (`Cfg::deep_call_pcs`) refuses only the register events pending at it, as
    // Python's X3 call-depth does, in `step_inst`.

    // Deduplicate deterministically preserving PC/kind ordering.
    raw_hazards.sort();
    raw_hazards.dedup();

    let allow_own_rule = policy.preset.allows_compiled_own()
        && policy.compiled_own
        && pristine.is_some_and(|p| p.whole_program_pristine(insts));
    let all_block_leaders: AHashSet<u32> = if allow_own_rule || pristine.is_some() {
        cfg.blocks.iter().map(|b| b.start_pc).collect()
    } else {
        AHashSet::new()
    };
    let mut drain_preds: Option<Vec<Vec<usize>>> = None;
    // the own and loose vouch reaches, found on first need
    let mut entry_reachable: Option<(Vec<bool>, Vec<bool>)> = None;

    let mut hazards = Vec::new();
    let mut own_accepted = Vec::new();
    let mut own_accepted_routed = Vec::new();
    let mut own_accepted_routes = Vec::new();
    let mut program_notes = Vec::new();
    for h in raw_hazards {
        if is_program_note(&h) {
            program_notes.push(h);
            continue;
        }
        if policy.vouch_tryalloc {
            if let Some(p) = pristine {
                if is_tryalloc_vouched(
                    &h,
                    insts,
                    cfg,
                    &upred,
                    p,
                    &all_block_leaders,
                    &mut drain_preds,
                    &mut entry_reachable,
                ) {
                    continue;
                }
            }
        }
        let is_contract_violation = h.provenance == "contract_positions"
            || h.detail.contains("contract_positions")
            || (h.kind == HazardKind::FixedRaw
                && h.prod_pc.is_some_and(|prod_pc| {
                    let p_inst = &insts[prod_pc as usize];
                    let c_inst = &insts[h.cons_pc as usize];
                    p_inst.defs().any(|d| {
                        d.cell.to_string() == h.cell
                            && d.role_tag() == h.prod_port
                            && c_inst.uses().any(|u| {
                                u.cell == d.cell
                                    && u.role_tag() == h.cons_port
                                    && timing
                                        .query_contract_raw(p_inst, d, c_inst, u)
                                        .is_some_and(|cf| h.observed < cf)
                            })
                    })
                }));
        let own_match = if allow_own_rule
            && !h.loop_carried
            && !is_contract_violation
            && matches!(
                h.kind,
                HazardKind::FixedRaw | HazardKind::FixedWaw | HazardKind::FixedWar
            ) {
            h.prod_pc.and_then(|prod_pc| {
                let is_straight_own = prod_pc < h.cons_pc
                    && (h.cons_pc as usize) < insts.len()
                    && {
                        let straight_sum: u32 = (prod_pc..h.cons_pc)
                            .map(|k| insts[k as usize].ctrl.stall as u32)
                            .sum();
                        straight_sum == h.observed as u32
                    }
                    && insts[prod_pc as usize].ctrl.write_bar >= 6
                    && !(prod_pc..h.cons_pc).any(|k| own_window_moves_control(&insts[k as usize]))
                    && !own_window_unmodeled_consumer(&insts[h.cons_pc as usize])
                    && ((prod_pc + 1)..=h.cons_pc).all(|k| !all_block_leaders.contains(&k))
                    && !matches!(
                        insts[h.cons_pc as usize].flow,
                        FlowKind::IndirectBranch | FlowKind::Trap | FlowKind::Call
                    )
                    && !cfg.unresolved_branch_pcs.contains(&h.cons_pc)
                    && !(prod_pc..h.cons_pc).all(|k| insts[k as usize].ctrl.stall >= 15);
                let route_entry = own_routes.get(&(h.kind, prod_pc, h.cons_pc));
                let is_route_own = policy.compiled_own_routes
                    && matches!(route_entry, Some((true, false, true, hops)) if !hops.is_empty())
                    && prod_pc < h.cons_pc
                    && (h.cons_pc as usize) < insts.len()
                    && insts[prod_pc as usize].ctrl.write_bar >= 6
                    && !unmodeled_or_no_target_own(&insts[h.cons_pc as usize], cfg, h.cons_pc);
                if is_straight_own {
                    Some(Vec::new())
                } else if is_route_own {
                    Some(route_entry.map(|e| e.3.clone()).unwrap_or_default())
                } else {
                    None
                }
            })
        } else {
            None
        };
        if let Some(hops) = own_match {
            own_accepted_routed.push(!hops.is_empty());
            own_accepted_routes.push(hops);
            own_accepted.push(h);
        } else {
            hazards.push(h);
        }
    }

    VerifyReport {
        arch: timing.arch,
        provenance: cfg.provenance.clone(),
        inst_count: insts.len(),
        hazards,
        own_accepted,
        own_accepted_routed,
        own_accepted_routes,
        guessed_rw: Vec::new(),
        program_notes,
        blocks: cfg.blocks.len(),
        back_edges: cfg.back_edges.len(),
        rpo_passes: passes,
        loaded_layers: timing.loaded_layers.clone(),
    }
}

type OwnRouteMap = AHashMap<(HazardKind, u32, u32), (bool, bool, bool, Vec<(u32, u32)>)>;

/// The rows the reference's own rows hold (`vouch.own_rows`): the default `cfg.reachable_rows`, with no LEPC
/// spelling, so no CALL is a proven system call (sass_sched/cfg.py:322-377). It goes on below a CALL only when the
/// CALL's guard may skip it, and ends at an unguarded trap. A straight try-alloc record is dropped on these rows.
fn reachable_from_entry(insts: &[TypedInst], cfg: &Cfg) -> Vec<bool> {
    vouch_reach(insts, cfg, false)
}

/// The rows `vouch._loose_rows` reads for `drop_vouched`'s `reach_kept` rule: `cfg.reachable_rows` with
/// `calls_return` and `traps_resume`, the looser of its two walks. It also goes on below a CALL whose callee may
/// return (`_callee_may_return`) and past every unguarded trap the CFG leaves a fall-through. A record is dropped
/// on these rows only with `_reach_only`'s further tests.
fn loose_reach_from_entry(insts: &[TypedInst], cfg: &Cfg) -> Vec<bool> {
    vouch_reach(insts, cfg, true)
}

/// The walk behind both vouch reaches. Neither follows a jump table, nor does `call_may_return`: the reference's reach
/// adds only the landings its context files (sass_sched/cfg.py:348 and 374; with none a BRX has no edge, 1325-1330),
/// and the verifier's callers file none (as `tryalloc_drain_preds` assumes), though Rust's CFG follows the ELF's
/// table for timing. Were landings filed, the reference's reach would only widen. Neither follows a RET's return,
/// nor a BSYNC's resume past the next row.
fn vouch_reach(insts: &[TypedInst], cfg: &Cfg, loose: bool) -> Vec<bool> {
    let n = insts.len();
    let mut reach = vec![false; n];
    if cfg.blocks.is_empty() || n == 0 {
        return reach;
    }
    let mut may_return: AHashMap<usize, Option<bool>> = AHashMap::new();
    let mut seen_blk = vec![false; cfg.blocks.len()];
    let mut stack = vec![0usize];
    seen_blk[0] = true;
    'blocks: while let Some(bi) = stack.pop() {
        let blk = &cfg.blocks[bi];
        let s = (blk.start_pc as usize).min(n);
        let e = (blk.end_pc as usize).min(n);
        for pc in s..e {
            reach[pc] = true;
            // an unguarded trap ends the launch, unless the walk lets every trap resume (cfg.py:363-365)
            if !loose && insts[pc].flow == FlowKind::Trap && !insts[pc].guard.may_skip() {
                continue 'blocks;
            }
        }
        let guarded_call = e > s && insts[e - 1].guard.may_skip();
        let ends_in_bsync = e > s && insts[e - 1].flow == FlowKind::Sync;
        for &(succ, kind) in &blk.succs {
            let si = succ as usize;
            // The row below a CALL is reached when the CALL's guard may skip it (cfg.py:370-372), and with
            // `calls_return` also when its callee may return (`_callee_may_return`, 380-403). A RET's own return
            // edge would also reach the row below a CALL no path reaches.
            let below_call = matches!(kind, EdgeKind::CallStraightLine | EdgeKind::CallSkip);
            if kind == EdgeKind::CallReturn
                || kind == EdgeKind::IndirectJump
                || (below_call && !guarded_call && !(loose && call_may_return(insts, cfg, bi, &mut may_return)))
            {
                continue;
            }
            // they follow a BSYNC's resume only to the row below it (sass_sched/cfg.py:373)
            if kind == EdgeKind::ConvSync
                && ends_in_bsync
                && cfg.blocks.get(si).is_some_and(|b| b.start_pc != blk.end_pc)
            {
                continue;
            }
            if si < cfg.blocks.len() && !seen_blk[si] {
                seen_blk[si] = true;
                stack.push(si);
            }
        }
    }
    reach
}

/// Whether the CALL ending block `call_bi` may return, as the reference's `_callee_may_return` reads it
/// (sass_sched/cfg.py:380-403): a CALL with no callee in this function may, and one into a callee may when a path
/// from the callee's entry reaches a RET. The path follows the CFG's edges as proven traps leave them, enters no
/// nested callee, and passes a nested CALL only when that CALL may return by this same test, where the reference
/// passes it unless its proof ends it. It follows a resume (ConvSync) edge only to the row below, an ENDCOLLECTIVE's
/// too, follows no jump table (the verifier's callers file no landings), and counts only a RET that may run. A CALL
/// to its own row, which the CFG gives no callee edge, is read as never returning. These make it no wider than the
/// reference's. `memo` holds each callee block's answer, `None` while its walk runs.
///
/// A nested CALL's answer is a nested walk. The walks wait on an explicit stack, each holding only the blocks it has
/// seen, so a deep chain of local calls costs neither native stack nor a block-sized vector per level, and every
/// answer is the one the recursive form gave.
fn call_may_return(insts: &[TypedInst], cfg: &Cfg, call_bi: usize, memo: &mut AHashMap<usize, Option<bool>>) -> bool {
    /// One callee's walk: the blocks it saw, the blocks still to visit, and the block whose edges it was following
    /// with the index of the next edge, when a nested walk interrupted it.
    struct Walk {
        callee: usize,
        seen: AHashSet<usize>,
        stack: Vec<usize>,
        resume: Option<(usize, usize)>,
    }
    /// The answer a CALL block has without a new walk, or the callee a new walk must answer for.
    fn known_or_callee(
        insts: &[TypedInst],
        cfg: &Cfg,
        call_bi: usize,
        memo: &AHashMap<usize, Option<bool>>,
    ) -> Result<usize, bool> {
        let Some(callee) = cfg.blocks[call_bi]
            .succs
            .iter()
            .find(|&&(_, k)| k == EdgeKind::BranchTaken)
            .map(|&(s, _)| s as usize)
        else {
            let call = &insts[(cfg.blocks[call_bi].end_pc - 1) as usize];
            return Err(!(call.branch_target == Some(0) && !call.full_sig.contains(".ABS")));
        };
        match memo.get(&callee) {
            Some(Some(known)) => Err(*known),
            Some(None) => Err(false),
            None => Ok(callee),
        }
    }
    let start = |callee: usize, memo: &mut AHashMap<usize, Option<bool>>| {
        memo.insert(callee, None);
        Walk { callee, seen: AHashSet::from_iter([callee]), stack: vec![callee], resume: None }
    };

    let callee = match known_or_callee(insts, cfg, call_bi, memo) {
        Ok(callee) => callee,
        Err(known) => return known,
    };
    let mut walks = vec![start(callee, memo)];
    'walks: while let Some(walk) = walks.last_mut() {
        loop {
            let (bi, first_edge) = match walk.resume.take() {
                Some(at) => at,
                None => {
                    let Some(bi) = walk.stack.pop() else { break };
                    let last = &insts[(cfg.blocks[bi].end_pc - 1) as usize];
                    // a never-run RET is a NOP to the reference (`dead_transfer`), and its block falls through
                    if last.flow == FlowKind::Ret
                        && !last.guard.is_never()
                        && !last.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
                    {
                        memo.insert(walk.callee, Some(true));
                        walks.pop();
                        continue 'walks;
                    }
                    (bi, 0)
                }
            };
            let blk = &cfg.blocks[bi];
            let ends_in_call = insts[(blk.end_pc - 1) as usize].flow == FlowKind::Call;
            for (edge, &(succ, kind)) in blk.succs.iter().enumerate().skip(first_edge) {
                let si = succ as usize;
                let follow = match kind {
                    EdgeKind::CallReturn => false,
                    EdgeKind::BranchTaken if ends_in_call => false,
                    EdgeKind::CallStraightLine => match known_or_callee(insts, cfg, bi, memo) {
                        Err(known) => known,
                        Ok(nested) => {
                            // answer the nested CALL first, then come back to this edge
                            walk.resume = Some((bi, edge));
                            let nested = start(nested, memo);
                            walks.push(nested);
                            continue 'walks;
                        }
                    },
                    EdgeKind::ConvSync => cfg.blocks.get(si).is_some_and(|b| b.start_pc == blk.end_pc),
                    EdgeKind::IndirectJump => false,
                    _ => true,
                };
                if follow && si < cfg.blocks.len() && walk.seen.insert(si) {
                    walk.stack.push(si);
                }
            }
        }
        memo.insert(walk.callee, Some(false));
        walks.pop();
    }
    memo.get(&callee).copied().flatten().unwrap_or(false)
}

/// Whether a row on a routed window's loose route may decide where the route goes, which `_route_kept` refuses
/// (vouch.py:1914-1915): a guarded or conditional row, as `stall_rows.conditional_row` reads one, a transfer with a
/// predicate operand among them. Rust also counts every EXIT, trap, RET, CALL and indirect branch, since a route can
/// only pass one that may fall through.
fn route_row_decides(inst: &TypedInst) -> bool {
    is_conditional_row(inst)
        || inst.flags.contains(InstFlags::BRANCH_CONDITIONAL)
        || matches!(
            inst.flow,
            FlowKind::Exit | FlowKind::Trap | FlowKind::Ret | FlowKind::Call | FlowKind::IndirectBranch
        )
}

fn is_conditional_row(inst: &TypedInst) -> bool {
    inst.guard.may_skip()
        || matches!(inst.flow, FlowKind::Branch { conditional: true })
        || (matches!(
            inst.flow,
            FlowKind::Branch { .. } | FlowKind::IndirectBranch | FlowKind::Call | FlowKind::Ret | FlowKind::Exit
        ) && inst.flow.may_fallthrough(inst.guard.may_skip()))
}

/// Whether the reference refuses every closed prefix of this program (`_prefix_back_edges`, vouch.py:58-76): it
/// holds, anywhere, a transfer the CFG does not model (CALL, CALLU, CALLA, RET, RETU, LONGJMP, or a BRX, JMX or JCAL
/// form; with no LEPC spelling no CALL is a proven system call), a WARPSYNC.COLLECTIVE, a branch whose target names
/// no row, or a BSSY whose target names no row.
fn prefix_cfg_refused(insts: &[TypedInst], cfg: &Cfg) -> bool {
    let rows: AHashSet<u64> = insts.iter().map(|inst| inst.addr).collect();
    let unmodeled = |inst: &TypedInst| {
        let mn = inst.mnemonic.as_str();
        matches!(mn, "CALL" | "CALLU" | "CALLA" | "RET" | "RETU" | "LONGJMP")
            || ["BRX", "JMX", "JCAL"].iter().any(|p| mn.starts_with(p))
            || matches!(inst.flow, FlowKind::Call | FlowKind::Ret | FlowKind::IndirectBranch)
    };
    let bssy_unresolved = |inst: &TypedInst| {
        inst.flow == FlowKind::SetSync
            && inst.branch_target.is_none_or(|off| {
                let tgt = (inst.addr as i128) + (off as i128);
                tgt < 0 || !rows.contains(&(tgt as u64))
            })
    };
    // an unresolved BSYNC, an unpaired ENDCOLLECTIVE or an opaque indirect branch anywhere refuses it too, stricter
    // than the reference's `bssy_unresolved` and `term_indirect` counts where they differ
    !cfg.unresolved_branch_pcs.is_empty()
        || !cfg.unresolved_bsync_pcs.is_empty()
        || !cfg.unresolved_collective_pcs.is_empty()
        || !cfg.opaque_indirect_pcs.is_empty()
        || insts.iter().any(|inst| {
            unmodeled(inst)
                || ((inst.mnemonic == "WARPSYNC" || inst.flow == FlowKind::CollectiveStart)
                    && inst.full_sig.contains(".COLLECTIVE"))
                || bssy_unresolved(inst)
        })
}

fn closed_prefix_end(hi: u32, insts: &[TypedInst], cfg: &Cfg) -> Option<u32> {
    let n = insts.len();
    let mut w = hi as usize;
    if w >= n || prefix_cfg_refused(insts, cfg) {
        return None;
    }
    loop {
        let mut expanded = false;
        for blk in &cfg.blocks {
            if blk.end_pc <= blk.start_pc {
                continue;
            }
            let last = (blk.end_pc as usize).min(n) - 1;
            if last <= w {
                continue;
            }
            let reenters = blk.succs.iter().any(|&(succ, _)| {
                cfg.blocks
                    .get(succ as usize)
                    .is_some_and(|sb| (sb.start_pc as usize) <= w)
            });
            if reenters {
                w = last;
                expanded = true;
            }
        }
        if !expanded {
            break;
        }
    }
    for k in (w + 1)..n {
        let ku = k as u32;
        if cfg.unresolved_branch_pcs.contains(&ku)
            || cfg.opaque_indirect_pcs.contains(&ku)
            || cfg.unauth_ret_pcs.contains(&ku)
            || cfg.unresolved_bsync_pcs.contains(&ku)
            || cfg.unresolved_collective_pcs.contains(&ku)
            || cfg.landing_ret_pcs.contains(&ku)
            || own_window_unmodeled_consumer(&insts[k])
        {
            return None;
        }
        let missing_resolved = match insts[k].flow {
            FlowKind::Call => cfg
                .block_of_pc
                .get(k)
                .and_then(|&bi| cfg.blocks.get(bi as usize))
                .is_none_or(|b| b.succs.iter().all(|&(_, ek)| ek != EdgeKind::BranchTaken)),
            FlowKind::Ret => cfg
                .block_of_pc
                .get(k)
                .and_then(|&bi| cfg.blocks.get(bi as usize))
                .is_none_or(|b| b.succs.iter().all(|&(_, ek)| ek != EdgeKind::CallReturn)),
            FlowKind::IndirectBranch => cfg
                .block_of_pc
                .get(k)
                .and_then(|&bi| cfg.blocks.get(bi as usize))
                .is_none_or(|b| b.succs.iter().all(|&(_, ek)| ek != EdgeKind::IndirectJump)),
            _ => false,
        };
        if missing_resolved {
            return None;
        }
    }
    Some(w as u32)
}

fn closed_prefix_vouches(hi: u32, insts: &[TypedInst], cfg: &Cfg, pristine: &PristineCheck) -> bool {
    let Some(w) = closed_prefix_end(hi, insts, cfg) else {
        return false;
    };
    if !pristine.closed_prefix_pristine(w, insts) {
        return false;
    }
    let w_us = w as usize;
    let mut shared_reads: AHashSet<CellId> = AHashSet::new();
    let mut has_bsync = false;
    for inst in &insts[..=w_us] {
        for u in inst.uses() {
            if matches!(u.cell, CellId::UReg(_) | CellId::UPred(_) | CellId::Bar(_)) {
                shared_reads.insert(u.cell);
            }
        }
        if inst.mnemonic == "BSYNC" {
            has_bsync = true;
        }
    }
    // A BSSY past the prefix is the reference's own only when it is its own reference row word for word and both it and
    // its target are on the own rows (`_own_target`, vouch.py:1487-1493); any other may move where a prefix BSYNC
    // resumes (`_outside_bssy_rearms`), as may a BMOV or BREAK past it. Rust refuses every such row when the prefix
    // holds a BSYNC, without asking whether it does move one. The own rows are the reference's, so the exception holds
    // only when the program is the reference's apart from control bits, where this program's reach is the same.
    let same_program = has_bsync && same_program_text(insts, pristine);
    let own = if same_program { reachable_from_entry(insts, cfg) } else { Vec::new() };
    let pc_of_addr: AHashMap<u64, usize> = if same_program {
        insts.iter().enumerate().map(|(k, inst)| (inst.addr, k)).collect()
    } else {
        AHashMap::new()
    };
    let own_target = |k: usize| {
        let inst = &insts[k];
        inst.branch_target
            .and_then(|off| u64::try_from((inst.addr as i128) + (off as i128)).ok())
            .and_then(|addr| pc_of_addr.get(&addr))
            .is_some_and(|&t| own[t])
    };
    for k in (w_us + 1)..insts.len() {
        let word_for_word = pristine.non_ctrl_matches_in_place(k as u32) && pristine.contains_row(k as u32);
        let inst = &insts[k];
        if has_bsync && matches!(inst.mnemonic.as_str(), "BSSY" | "BMOV" | "BREAK") {
            let bssy_own = same_program && inst.mnemonic == "BSSY" && word_for_word && own[k] && own_target(k);
            if !bssy_own {
                return false;
            }
        }
        // only a row that is its own reference row word for word, control bits included, is skipped otherwise: a
        // `.reuse` edit changes the text `_new_rows_write_shared` compares
        if word_for_word {
            continue;
        }
        if matches!(inst.flow, FlowKind::Call) || inst.mnemonic == "CALL" {
            return false;
        }
        if inst.defs().any(|d| shared_reads.contains(&d.cell)) {
            return false;
        }
    }
    true
}

/// Whether the program is the reference's in place, row for row, apart from control bits: the reference's
/// `_routes_own` and `_flow_change` compare each row's text. `same_program_non_ctrl` masks bits [105..126) on every
/// row, but on a DEPBAR bits [122..126) are instruction fields the text prints, so every DEPBAR must also be its
/// reference word for word.
fn same_program_text(insts: &[TypedInst], pristine: &PristineCheck) -> bool {
    pristine.same_program_non_ctrl(insts)
        && (0..insts.len()).all(|k| !insts[k].flags.contains(InstFlags::IS_DEPBAR) || pristine.contains_row(k as u32))
}

#[allow(clippy::too_many_arguments)]
fn is_tryalloc_vouched(
    h: &Hazard,
    insts: &[TypedInst],
    cfg: &Cfg,
    upred: &UniformPredAnalysis,
    pristine: &PristineCheck,
    all_block_leaders: &AHashSet<u32>,
    drain_preds: &mut Option<Vec<Vec<usize>>>,
    entry_reachable: &mut Option<(Vec<bool>, Vec<bool>)>,
) -> bool {
    if h.kind != HazardKind::TryAllocUndrained || h.provenance != "try_alloc_drain" {
        return false;
    }
    let Some(w) = h.prod_pc else {
        return false;
    };
    let a = h.cons_pc;
    if (w as usize) >= insts.len()
        || (a as usize) >= insts.len()
        || !insts[a as usize].flags.contains(InstFlags::IS_TRY_ALLOC)
    {
        return false;
    }
    let straight = if w < a {
        let straight_sum: u32 = (w..a)
            .map(|k| u32::from(tryalloc_issue_gap(insts[k as usize].ctrl)))
            .sum();
        straight_sum == u32::from(h.observed)
            && !(w..a).any(|k| own_window_moves_control(&insts[k as usize]))
            && ((w + 1)..=a).all(|k| !all_block_leaders.contains(&k))
    } else {
        false
    };
    if straight {
        if (w..a).all(|k| insts[k as usize].ctrl.stall >= 15) || !pristine.window_is_pristine(w, a, insts) {
            return false;
        }
        if (w..=a).any(|k| is_conditional_row(&insts[k as usize])) {
            // The reference asks `_pristine_region` first: for a window inside a region of a shorter reference it
            // returns `_flow_kept` (vouch.py:1856-1857), which refuses when an edit can turn a branch reaching the
            // window, before the guarded rule below. Rust has no region rule, so it vouches a guarded window only
            // when the reference is the whole program, where the reference has no region either.
            if !pristine.reference_is_whole_program(insts) {
                return false;
            }
            return pristine.whole_program_pristine(insts) || closed_prefix_vouches(a, insts, cfg, pristine);
        }
        // An unguarded window: the reference drops it when its rows are its own reference rows on the own rows
        // (`_own_window`) and no branch reads otherwise (`_flow_kept`), or, through `_reach_only`, on the loose rows
        // when the window's own stalls are the spacing the walk timed (vouch.py:1877, 1951) and the control flow is
        // unchanged (`_flow_change`). Rust asks the same program apart from control bits for both, which keeps every
        // branch and the flow as they were.
        if !same_program_text(insts, pristine) {
            return false;
        }
        let (own, loose) = entry_reachable
            .get_or_insert_with(|| (reachable_from_entry(insts, cfg), loose_reach_from_entry(insts, cfg)));
        let window = || (w..=a).map(|k| k as usize);
        if window().all(|k| own[k]) {
            return true;
        }
        let stall_sum: u32 = (w..a).map(|k| u32::from(insts[k as usize].ctrl.stall)).sum();
        return window().all(|k| loose[k]) && stall_sum == u32::from(h.observed);
    }
    if !same_program_text(insts, pristine) {
        return false;
    }
    let has_unmodeled = !cfg.unresolved_branch_pcs.is_empty()
        || !cfg.opaque_indirect_pcs.is_empty()
        || !cfg.unauth_ret_pcs.is_empty()
        || !cfg.unresolved_collective_pcs.is_empty()
        || !cfg.unresolved_bsync_pcs.is_empty()
        || !cfg.landing_ret_pcs.is_empty()
        || insts.iter().any(own_window_unmodeled_consumer);
    if has_unmodeled {
        return false;
    }
    let preds = drain_preds.get_or_insert_with(|| {
        tryalloc_drain_preds(insts, cfg, &[a as usize], |pc| {
            upred.guard_always_false(pc as u32, insts[pc].guard)
        })
    });
    let Some(rows) = tryalloc_window_rows(preds, |pc| tryalloc_issue_gap(insts[pc].ctrl), w as usize, a as usize)
    else {
        return false;
    };
    if rows.iter().all(|&k| insts[k].ctrl.stall >= 15) {
        return false;
    }
    // A routed window: the reference drops it when every row the route runs is its own reference row on the own
    // rows (`_grandfathered`, vouch.py:1838-1839), or, through `_route_kept`, on the loose rows with every row
    // unguarded and no conditional transfer (1914-1920). Both also need `_routes_own`, which the checks above give.
    let (own, loose) = entry_reachable
        .get_or_insert_with(|| (reachable_from_entry(insts, cfg), loose_reach_from_entry(insts, cfg)));
    let route = || rows.iter().copied().chain(std::iter::once(a as usize));
    if !route().all(|k| k < insts.len() && pristine.contains_row(k as u32)) {
        return false;
    }
    if !(route().all(|k| own[k]) || route().all(|k| loose[k] && !route_row_decides(&insts[k]))) {
        return false;
    }
    let Some(max_row) = rows.iter().copied().chain(std::iter::once(a as usize)).max() else {
        return false;
    };
    pristine.whole_program_pristine(insts) || closed_prefix_vouches(max_row as u32, insts, cfg, pristine)
}

#[allow(clippy::too_many_arguments)]
fn record_route_info(
    own_routes: &mut Option<&mut OwnRouteMap>,
    kind: HazardKind,
    prod_pc: u32,
    cons_pc: u32,
    ok: bool,
    all_st15: bool,
    has_hop: bool,
    hops: &[(u32, u32)],
) {
    if let Some(ref mut map) = own_routes {
        map.entry((kind, prod_pc, cons_pc))
            .and_modify(|e| {
                e.0 &= ok;
                e.1 &= all_st15;
                e.2 &= has_hop;
                if e.0 && e.2 {
                    if e.3.is_empty() || hops.is_empty() {
                        e.3.clear();
                    } else if hops < e.3.as_slice() {
                        e.3.clear();
                        e.3.extend_from_slice(hops);
                    }
                } else {
                    e.3.clear();
                }
            })
            .or_insert_with(|| {
                let stored = if ok && has_hop { hops.to_vec() } else { Vec::new() };
                (ok, all_st15, has_hop, stored)
            });
    }
}

struct OpaqueRetTargets {
    writers: Vec<Vec<(u32, sass_ir::Access)>>,
    readers: Vec<Vec<(u32, sass_ir::Access)>>,
}

impl OpaqueRetTargets {
    fn build(insts: &[TypedInst], upred: &UniformPredAnalysis) -> Self {
        let mut writers = vec![Vec::new(); MAX_DENSE_CELLS];
        let mut readers = vec![Vec::new(); MAX_DENSE_CELLS];
        let mut seen_w: Vec<AHashSet<(String, PortId)>> = vec![AHashSet::new(); MAX_DENSE_CELLS];
        let mut seen_r: Vec<AHashSet<(String, PortId)>> = vec![AHashSet::new(); MAX_DENSE_CELLS];
        for (pc_i, inst) in insts.iter().enumerate() {
            let pc = pc_i as u32;
            if upred.guard_always_false(pc, inst.guard) {
                continue;
            }
            for acc in &inst.accesses {
                if acc.flags.contains(AccessFlags::WHOLE_BANK_READ) {
                    continue;
                }
                let di = acc.cell.dense_id();
                if di >= MAX_DENSE_CELLS {
                    continue;
                }
                let key = (inst.full_sig.clone(), acc.port);
                match acc.kind {
                    AccessKind::Def => {
                        if seen_w[di].insert(key) {
                            writers[di].push((pc, *acc));
                        }
                    }
                    AccessKind::Use => {
                        if seen_r[di].insert(key) {
                            readers[di].push((pc, *acc));
                        }
                    }
                }
            }
        }
        Self { writers, readers }
    }
}

struct BsyncUnmetInfo {
    cfg_is_closed: bool,
    has_exit: bool,
    cell_has_reader: Vec<bool>,
    cell_sole_writer: Vec<Option<u32>>,
}

impl BsyncUnmetInfo {
    fn write_is_unmet(&self, arch: Arch, di: usize, prod_pc: u32) -> bool {
        if !self.cfg_is_closed || di >= self.cell_has_reader.len() {
            return false;
        }
        let is_ureg = di >= sass_ir::DENSE_UREG_START && di < sass_ir::DENSE_PRED_START;
        let is_upred = di >= sass_ir::DENSE_UPRED_START && di < sass_ir::DENSE_BAR_START;
        if is_ureg && matches!(arch, Arch::Sm80 | Arch::Sm89) {
            return false;
        }
        let uniform_exit_arch = matches!(
            arch,
            Arch::Sm100a | Arch::Sm103a | Arch::Sm120a
        );
        if uniform_exit_arch && (is_ureg || is_upred) && self.has_exit {
            return false;
        }
        !self.cell_has_reader[di] && self.cell_sole_writer[di] == Some(prod_pc)
    }
}

/// The provenance of an X3 `transfer-unresolved` refusal (`push_x3_pending`).
const X3_TRANSFER: &str = "barrier.X3.transfer-unresolved";

/// An X3 rule's refusal of every register event still pending at row `pc` (`verify_barriers._cfg_walk`): a write in
/// flight, and a read whose scoreboard has not released, the unscoreboarded ones the reference holds in `pend[6]`
/// included (a write with no barrier, `unsb_write`, and a late source read with none, `never_read_barriered`), as
/// its `any(ev.regs for lst in pend ...)` counts every list. `transfer-unresolved` (`dropx`) refuses them where control
/// leaves for code the walk does not follow, and `call-depth` where a call nests deeper than the walk's return stack.
/// `unmet`, when given, spares a write no landing can meet, the exemption the reference grants at an unresolved BSYNC
/// and at an indirect branch, never at a RET. `provenance` names the rule and `at` the row in the detail.
#[allow(clippy::too_many_arguments)]
fn push_x3_pending(
    st: &BlockState,
    insts: &[TypedInst],
    pc: u32,
    arch: Arch,
    unmet: Option<&BsyncUnmetInfo>,
    provenance: &str,
    at: &str,
    out: &mut Vec<Hazard>,
) {
    let inst = &insts[pc as usize];
    for (di, defs) in st.live_defs.iter() {
        for ld in defs {
            let spared = unmet.is_some_and(|u| u.write_is_unmet(arch, di, ld.prod_pc));
            if (ld.sb_write_mask != 0 || ld.never_barriered || ld.unsb_write) && !spared {
                out.push(Hazard {
                    kind: HazardKind::ExitLiveScoreboard,
                    prod_pc: Some(ld.prod_pc),
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: insts[ld.prod_pc as usize].full_sig.clone(),
                    cons_sig: inst.full_sig.clone(),
                    cell: cell_name_from_dense_id(di),
                    prod_port: ld.dst_port.dst_role_tag(),
                    cons_port: String::new(),
                    observed: ld.elapsed,
                    required: 1,
                    provenance: provenance.into(),
                    loop_carried: ld.via_back_edge,
                    detail: format!("live scoreboard write at {at}"),
                });
            }
        }
    }
    for (di, reads) in st.live_reads.iter() {
        for lr in reads {
            if !lr.src_port.is_guard() && lr.has_active_sb() {
                out.push(Hazard {
                    kind: HazardKind::ExitLiveScoreboard,
                    prod_pc: Some(lr.reader_pc),
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: insts[lr.reader_pc as usize].full_sig.clone(),
                    cons_sig: inst.full_sig.clone(),
                    cell: cell_name_from_dense_id(di),
                    prod_port: lr.src_port.role_tag_for_kind(if PREDICATE_CELLS.contains(&di) {
                        sass_ir::RegKind::P
                    } else {
                        sass_ir::RegKind::R
                    }),
                    cons_port: String::new(),
                    observed: lr.elapsed,
                    required: 1,
                    provenance: provenance.into(),
                    loop_carried: lr.via_back_edge,
                    detail: format!("live scoreboard read at {at}"),
                });
            }
        }
    }
}

/// A row's issue gap in a TRY_ALLOC drain window, in cycles (`analyze_deps.effective_issue_gap`). The guard law
/// counts the same gap (`LiveDef::eff_elapsed`).
pub fn tryalloc_issue_gap(ctrl: sass_ir::CtrlWord) -> Cycles {
    Cycles::from(if ctrl.yield_bit { ctrl.stall.max(1) } else { ctrl.stall.max(2) })
}

/// Whether `h` measures its window in issue cycles (`tryalloc_issue_gap`), as a TRY_ALLOC drain and the guard law
/// do, rather than in encoded stalls.
pub fn on_issue_clock(h: &Hazard) -> bool {
    h.kind == HazardKind::TryAllocUndrained
        || (h.kind == HazardKind::FixedRaw && h.detail == sass_timing_db::GUARD_WALK_RULE)
}

/// Each row's predecessors in a TRY_ALLOC drain window (`stall_paths.running_preds`): the row before it in its block,
/// the last row of every block with an edge into it, and, for each TRY_ALLOC of `allocs`, every transfer whose
/// landing the reference does not follow, which may land on the TRY_ALLOC itself. Those are the unresolved ones, a
/// CALL or RET with no edge to follow, every live indirect branch (the reference's callers file no jump-table
/// landings) and every RET of `Cfg::landing_ret_pcs`. `dead(pc)` says a row never runs.
pub fn tryalloc_drain_preds(
    insts: &[TypedInst],
    cfg: &Cfg,
    allocs: &[usize],
    dead: impl Fn(usize) -> bool,
) -> Vec<Vec<usize>> {
    let n = insts.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut opaque: Vec<usize> = Vec::new();
    for (bi, blk) in cfg.blocks.iter().enumerate() {
        let (start, end) = (blk.start_pc as usize, (blk.end_pc as usize).min(n));
        if end <= start {
            continue;
        }
        for pc in (start + 1)..end {
            preds[pc].push(pc - 1);
        }
        let last = end - 1;
        // a proven trap's fall-through too: the reference's drain reads the stall walk's predecessors
        // (stall_paths.py `running_preds`, 177-179), which never read the trap proof
        for (succ, _) in cfg.timing_succs(bi) {
            if let Some(sblk) = cfg.blocks.get(succ as usize) {
                let spc = sblk.start_pc as usize;
                if spc < n {
                    preds[spc].push(last);
                }
            }
        }
        let last_u = last as u32;
        let linst = &insts[last];
        let lands_anywhere = !dead(last)
            && !linst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
            && (blk.has_opaque_indirect
                || matches!(linst.flow, FlowKind::IndirectBranch)
                || cfg.unresolved_branch_pcs.contains(&last_u)
                || cfg.unresolved_bsync_pcs.contains(&last_u)
                || cfg.unresolved_collective_pcs.contains(&last_u)
                || cfg.landing_ret_pcs.contains(&last_u)
                || (matches!(linst.flow, FlowKind::Call)
                    && blk.succs.iter().all(|&(_, k)| k != EdgeKind::BranchTaken))
                || (matches!(linst.flow, FlowKind::Ret)
                    && blk.succs.iter().all(|&(_, k)| k != EdgeKind::CallReturn)));
        if lands_anywhere {
            opaque.push(last);
        }
    }
    for &a in allocs {
        preds[a].extend_from_slice(&opaque);
    }
    preds
}

/// The rows of the shortest drain window from `writer` to the TRY_ALLOC at `alloc` over `preds`
/// (`tryalloc_drain_preds`), the writer first and the TRY_ALLOC left out, with `gap(row)` its issue gap; None when
/// no path joins them. The solver pads these rows, the ones the check measured, as `DrainRecord.path` names them.
pub fn tryalloc_window_rows(
    preds: &[Vec<usize>],
    gap: impl Fn(usize) -> Cycles,
    writer: usize,
    alloc: usize,
) -> Option<Vec<usize>> {
    tryalloc_window_rows_with_pins(preds, gap, |_| false, writer, alloc)
}

/// Pin-aware variant of `tryalloc_window_rows`: breaks equal-distance ties in favor of paths containing at least
/// one unpinned row.
pub fn tryalloc_window_rows_with_pins(
    preds: &[Vec<usize>],
    gap: impl Fn(usize) -> Cycles,
    is_pinned: impl Fn(usize) -> bool,
    writer: usize,
    alloc: usize,
) -> Option<Vec<usize>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let n = preds.len();
    if writer >= n || alloc >= n {
        return None;
    }
    // 2-state backward Dijkstra: state = `(v << 1) | usize::from(saw_unpin)`.
    // Ordering by `(d, !saw_unpin)` guarantees the first pop at `writer` has minimum distance and prefers an
    // unpinned path over an all-pinned equal-distance path.
    let mut best = vec![u32::MAX; 2 * n];
    let mut next = vec![usize::MAX; 2 * n];
    let start_s = alloc << 1;
    best[start_s] = 0;
    let mut heap = BinaryHeap::from([Reverse((0u32, 1u8, start_s))]);
    while let Some(Reverse((d, _, state))) = heap.pop() {
        let v = state >> 1;
        let saw_unpin = (state & 1) != 0;
        if d != best[state] {
            continue;
        }
        if v == writer && v != alloc {
            let mut rows = vec![writer];
            let mut s = next[state];
            while s != start_s && (s >> 1) != alloc {
                rows.push(s >> 1);
                s = next[s];
            }
            return Some(rows);
        }
        for &q in &preds[v] {
            let nd = d.saturating_add(u32::from(gap(q)));
            let q_unpin = saw_unpin || !is_pinned(q);
            let ns = (q << 1) | usize::from(q_unpin);
            if nd < best[ns] {
                best[ns] = nd;
                next[ns] = state;
                heap.push(Reverse((nd, u8::from(!q_unpin), ns)));
            }
        }
    }
    None
}

/// Backward Dijkstra pre-drain check for `USETMAXREG.TRY_ALLOC` (`tryalloc_drain.py`).
fn check_tryalloc_pre_drain(
    timing: &TimingDb,
    insts: &[TypedInst],
    upred: &UniformPredAnalysis,
    cfg: &Cfg,
    out: &mut Vec<Hazard>,
) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let allocs: Vec<usize> = insts
        .iter()
        .enumerate()
        .filter(|&(pc, inst)| {
            inst.flags.contains(InstFlags::IS_TRY_ALLOC)
                && !upred.guard_always_false(pc as u32, inst.guard)
        })
        .map(|(pc, _)| pc)
        .collect();
    if allocs.is_empty() || cfg.blocks.is_empty() {
        return;
    }

    let n = insts.len();
    let mut floors: Vec<Option<Cycles>> = vec![None; n];
    let mut unknown = vec![false; n];
    let mut max_floor: Cycles = 0;
    for (w, inst) in insts.iter().enumerate() {
        if inst.mnemonic == "USETMAXREG"
            || inst.defs().next().is_none()
            || upred.guard_always_false(w as u32, inst.guard)
        {
            continue;
        }
        let noop = sb_value_noop(timing.arch, &inst.mnemonic);
        if inst.ctrl.write_bar < 6 && !noop {
            continue;
        }
        let fl = match TimingDb::tryalloc_drain_floor_opt(&inst.mnemonic) {
            Some(v) => v,
            None if noop => {
                let lands = timing.query_tryalloc_landing(inst);
                if lands.is_none() && !timing.is_fp64_stall_only(&inst.mnemonic) {
                    unknown[w] = true;
                    continue;
                }
                26u16.max(lands.unwrap_or(0))
            }
            None => 26u16.max(timing.query_tryalloc_landing(inst).unwrap_or(0)),
        };
        floors[w] = Some(fl);
        max_floor = max_floor.max(fl);
    }

    let preds = tryalloc_drain_preds(insts, cfg, &allocs, |pc| upred.guard_always_false(pc as u32, insts[pc].guard));
    let any_unknown = unknown.iter().any(|&u| u);
    for &a in &allocs {
        if any_unknown {
            let mut seen = vec![false; n];
            let mut stack = vec![a];
            seen[a] = true;
            let mut bad_sites = Vec::new();
            while let Some(v) = stack.pop() {
                for &q in &preds[v] {
                    if !seen[q] {
                        seen[q] = true;
                        if unknown[q] {
                            bad_sites.push(q);
                        }
                        stack.push(q);
                    }
                }
            }
            bad_sites.sort_unstable();
            for w in bad_sites {
                out.push(Hazard {
                    kind: HazardKind::TryAllocUndrained,
                    prod_pc: Some(w as u32),
                    cons_pc: a as u32,
                    cons_addr: insts[a].addr,
                    prod_sig: insts[w].full_sig.clone(),
                    cons_sig: insts[a].full_sig.clone(),
                    cell: "RegAlloc".into(),
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: 0,
                    required: 26,
                    provenance: "try_alloc_drain_unknown".into(),
                    loop_carried: w >= a,
                    detail: format!(
                        "value-noop writer {} has unknown landing before USETMAXREG.TRY_ALLOC",
                        insts[w].mnemonic
                    ),
                });
            }
        }
        if max_floor == 0 {
            continue;
        }
        let mut best: Vec<Cycles> = vec![max_floor; n];
        best[a] = 0;
        let mut heap: BinaryHeap<Reverse<(Cycles, usize)>> = BinaryHeap::new();
        heap.push(Reverse((0, a)));
        let mut violations: Vec<(usize, Cycles, Cycles)> = Vec::new();
        while let Some(Reverse((d, v))) = heap.pop() {
            if d != best[v] {
                continue;
            }
            if v != a {
                if let Some(fl) = floors[v] {
                    if d < fl {
                        violations.push((v, d, fl));
                    }
                }
            }
            for &q in &preds[v] {
                let nd = d.saturating_add(tryalloc_issue_gap(insts[q].ctrl));
                if nd < max_floor && nd < best[q] {
                    best[q] = nd;
                    heap.push(Reverse((nd, q)));
                }
            }
        }
        violations.sort_by_key(|&(w, _, _)| w);
        for (w, d, fl) in violations {
            let cell = insts[w]
                .defs()
                .next()
                .map(|acc| acc.cell.to_string())
                .unwrap_or_default();
            let pport = insts[w]
                .defs()
                .next()
                .map(|acc| acc.port.dst_role_tag())
                .unwrap_or_default();
            out.push(Hazard {
                kind: HazardKind::TryAllocUndrained,
                prod_pc: Some(w as u32),
                cons_pc: a as u32,
                cons_addr: insts[a].addr,
                prod_sig: insts[w].full_sig.clone(),
                cons_sig: insts[a].full_sig.clone(),
                cell,
                prod_port: pport,
                cons_port: String::new(),
                observed: d,
                required: fl,
                provenance: "try_alloc_drain".into(),
                loop_carried: w >= a,
                detail: "unscoreboarded write still in flight before USETMAXREG.TRY_ALLOC".into(),
            });
        }
    }
}

/// Forward bounded Dijkstra check from every live law-window producer to every reachable live opaque transfer row
/// (`CALL`, `RET`, `BPT`, `BRX`, `BRXU`, `JMX`, `JMXU`, or unresolved transfer), mirroring
/// `law_windows.py::_law_opaque_records`. Like Python's `_never_runs`, it skips only a row whose guard is `@!PT` or
/// `@!UPT`: a uniform guard the predicate analysis proves false still runs in Python's walk.
fn check_opaque_law_windows(
    timing: &TimingDb,
    insts: &[TypedInst],
    cfg: &Cfg,
    out: &mut Vec<Hazard>,
) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let n = insts.len();
    if n == 0 || cfg.blocks.is_empty() {
        return;
    }

    let is_opaque: Vec<bool> = (0..n)
        .map(|i| {
            let inst = &insts[i];
            if inst.guard.is_never() {
                return false;
            }
            let pc = i as u32;
            matches!(
                inst.mnemonic.as_str(),
                "CALL" | "RET" | "BPT" | "BRX" | "BRXU" | "JMX" | "JMXU"
            ) || cfg.unresolved_bsync_pcs.contains(&pc)
                || cfg.unresolved_collective_pcs.contains(&pc)
                || cfg.unresolved_branch_pcs.contains(&pc)
                || cfg.opaque_indirect_pcs.contains(&pc)
        })
        .collect();
    if !is_opaque.iter().any(|&x| x) {
        return;
    }

    let mut row_succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b_idx, blk) in cfg.blocks.iter().enumerate() {
        let s = blk.start_pc as usize;
        let e = (blk.end_pc as usize).min(n);
        if e <= s {
            continue;
        }
        for i in s..(e - 1) {
            row_succ[i].push(i + 1);
        }
        let last = e - 1;
        let is_call = matches!(insts[last].flow, FlowKind::Call);
        for &(succ_b, kind) in &cfg.blocks[b_idx].succs {
            if matches!(kind, EdgeKind::CallReturn | EdgeKind::IndirectJump)
                || (is_call && kind == EdgeKind::BranchTaken)
            {
                continue;
            }
            if let Some(sb) = cfg.blocks.get(succ_b as usize) {
                let spc = sb.start_pc as usize;
                if spc < n && !row_succ[last].contains(&spc) {
                    row_succ[last].push(spc);
                }
            }
        }
    }

    let mut dist: Vec<u32> = vec![0; n];
    let mut violations: Vec<(u32, Cycles, Cycles)> = Vec::new();
    for (p, p_inst) in insts.iter().enumerate() {
        if p_inst.guard.is_never() || !timing.is_law_window_producer(p_inst) {
            continue;
        }
        let Some(bound) = timing.opaque_law_bound(p_inst) else {
            continue;
        };
        let bound_u32 = u32::from(bound);
        dist.fill(bound_u32);
        let p_stall = u32::from(p_inst.ctrl.stall);
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
        for &q in &row_succ[p] {
            if p_stall < bound_u32 {
                heap.push(Reverse((p_stall, q)));
            }
        }
        violations.clear();
        while let Some(Reverse((d, i))) = heap.pop() {
            if d >= bound_u32 || dist[i] <= d {
                continue;
            }
            dist[i] = d;
            let i_stall = u32::from(insts[i].ctrl.stall);
            let nxt = d.saturating_add(i_stall);
            if is_opaque[i] && nxt < bound_u32 {
                violations.push((i as u32, nxt as Cycles, bound));
            }
            if nxt < bound_u32 {
                for &q in &row_succ[i] {
                    if nxt < dist[q] {
                        heap.push(Reverse((nxt, q)));
                    }
                }
            }
        }
        violations.sort_by_key(|&(pc, _, _)| pc);
        for &(cons_pc, obs, req) in &violations {
            let c_inst = &insts[cons_pc as usize];
            out.push(Hazard {
                kind: HazardKind::ScoreboardFixedLawRaw,
                prod_pc: Some(p as u32),
                cons_pc,
                cons_addr: c_inst.addr,
                prod_sig: p_inst.full_sig.clone(),
                cons_sig: c_inst.full_sig.clone(),
                cell: String::new(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: obs,
                required: req,
                provenance: "opaque_law".into(),
                loop_carried: false,
                detail: format!(
                    "law window from {} still open at opaque {}",
                    p_inst.full_sig, c_inst.full_sig
                ),
            });
        }
    }
}

fn resolve_mbar_addr(
    addr: sass_ir::MbarAddr,
    ur_affine: &[(u8, (u8, i32))],
) -> sass_ir::MbarAddr {
    if addr.r.is_none() {
        if let Some(u) = addr.ur {
            if let Some(&(_, (base, off))) = ur_affine.iter().find(|&&(dst, _)| dst == u) {
                return sass_ir::MbarAddr {
                    r: None,
                    ur: Some(base),
                    imm: addr.imm.wrapping_add(off),
                };
            }
        }
    }
    addr
}

fn push_tmem_addr(v: &mut Vec<sass_ir::MbarAddr>, addr: sass_ir::MbarAddr) {
    if !v.contains(&addr) {
        if v.len() >= 4 {
            v.remove(0);
        }
        v.push(addr);
    }
}

/// A SYNCS or USYNCS PHASECHK that may run and names an mbarrier address.
fn is_mbar_phasechk(inst: &TypedInst) -> bool {
    !inst.guard.is_never()
        && matches!(inst.mnemonic.as_str(), "SYNCS" | "USYNCS")
        && inst.full_sig.split('.').any(|m| m == "PHASECHK")
        && inst.mbar_addr.is_some()
}

/// The predicate a trusted PHASECHK, TRYWAIT or plain test_wait, tests its mbarrier's phase into: a SYNCS or USYNCS
/// PHASECHK with an mbarrier address, carrying only {PHASECHK, TRANS64, TRYWAIT}, with exactly one predicate def
/// (item 31b/31d). Any other PHASECHK proves nothing.
fn trusted_phasechk_pred(inst: &TypedInst) -> Option<CellId> {
    let trusted_mods = inst
        .full_sig
        .split('.')
        .skip(1)
        .all(|m| matches!(m, "PHASECHK" | "TRANS64" | "TRYWAIT"));
    if !is_mbar_phasechk(inst) || !trusted_mods {
        return None;
    }
    let mut pred_defs = inst
        .defs()
        .filter(|d| matches!(d.cell, CellId::Pred(_) | CellId::UPred(_)))
        .map(|d| d.cell);
    match (pred_defs.next(), pred_defs.next()) {
        (Some(dest_p), None) => Some(dest_p),
        _ => None,
    }
}

/// True when the retry re-check at `pc` repeats the trusted test that armed at `armed_pc` earlier in its own block, and
/// that test repeats the poll every way into the block made last (item 31b). A test is its mbarrier address and
/// its register sources in their operands, and it must read a phase register: a check whose phase operand did not
/// decode never matches another. Nothing in the block rewrites a source, so its own back edge carries them unchanged,
/// and every other predecessor is a branch or fall-through whose last write of the predicate is an unguarded trusted
/// check of that same test, with no source rewritten after it. So the retry loop tests the phase register value the
/// main-path poll tested. A retry block that tests another phase register, or one rewritten since, can pass on an older
/// phase and proves nothing. The block's in-state cannot answer this, because the join at the retry header drops the
/// main-path arming, whose PC differs from the one the loop's own TRYWAIT arms.
fn repeats_armed_test(insts: &[TypedInst], cfg: &Cfg, armed_pc: u32, pc: u32) -> bool {
    let (armed_i, pc_i) = (armed_pc as usize, pc as usize);
    let Some(&b) = cfg.block_of_pc.get(armed_i) else {
        return false;
    };
    if armed_i >= pc_i || pc_i >= insts.len() || cfg.block_of_pc.get(pc_i) != Some(&b) {
        return false;
    }
    let Some(blk) = cfg.blocks.get(b as usize) else {
        return false;
    };
    let armed = &insts[armed_i];
    let Some(armed_p) = trusted_phasechk_pred(armed) else {
        return false;
    };
    let sources = |i: &TypedInst| -> Vec<(CellId, PortId)> {
        i.uses()
            .filter(|a| !a.port.is_guard())
            .map(|a| (a.cell, a.port))
            .collect()
    };
    let armed_sources = sources(armed);
    let reads_phase = armed_sources.iter().any(|&(c, port)| {
        matches!(port, PortId::Src { .. }) && matches!(c, CellId::Reg(_) | CellId::UReg(_))
    });
    let same_test = |i: &TypedInst| i.mbar_addr == armed.mbar_addr && sources(i) == armed_sources;
    let writes_source = |j: u32| {
        insts[j as usize]
            .defs()
            .any(|d| armed_sources.iter().any(|&(c, _)| c == d.cell))
    };
    let entry_repeats_test = |&(p, kind): &(u32, EdgeKind)| {
        if p == b {
            return true;
        }
        let Some(pb) = cfg.blocks.get(p as usize) else {
            return false;
        };
        let last_p_def = (pb.start_pc..pb.end_pc)
            .rev()
            .find(|&j| insts[j as usize].defs().any(|d| d.cell == armed_p));
        matches!(kind, EdgeKind::Fallthrough | EdgeKind::BranchTaken)
            && last_p_def.is_some_and(|j| {
                let chk = &insts[j as usize];
                !chk.guard.may_skip()
                    && trusted_phasechk_pred(chk) == Some(armed_p)
                    && same_test(chk)
                    && !((j + 1)..pb.end_pc).any(&writes_source)
            })
    };
    reads_phase
        && same_test(&insts[pc_i])
        && !(blk.start_pc..blk.end_pc).any(&writes_source)
        && blk.preds.iter().all(entry_repeats_test)
}

#[inline]
fn has_stall_walk_cover(pipe: CoverPipe) -> bool {
    !matches!(pipe, CoverPipe::None | CoverPipe::S2ur)
}

/// Whether the reference may give `inst` a result-queue token (`cover_tokens`' `cq`, from `cover_token`). It gives one
/// only to a row of a `COVER_PIPE` root the arch runs in a queue: `w_gated_out` drops the roots the arch runs at a fixed
/// latency, `cover_pipe_on` drops the fp64 D-ops outside `FP64_INORDER_ARCHES`, and the XU roots always keep theirs.
/// So a row on one of Rust's stall-walk cover queues counts, and so does every row Rust's decoder runs as
/// variable-latency. The second takes in a token Rust's decoder does not give, such as HMMA's on sm_80 (item 4),
/// which counts only because the decoder's `is_arch_sb` makes sm_80 HMMA scoreboarded.
fn may_have_result_queue(inst: &TypedInst) -> bool {
    has_stall_walk_cover(inst.cover_pipe) || inst.latency_class != LatencyClass::Fixed
}

/// Whether any barrier can cover a def window of `prod`: the reference covers one only through the producer's own
/// result queue (`cover_rules.covered`, which never covers a producer whose `cq` is None). `TimingQueryOpts::coverable`.
fn def_coverable(prod: &TypedInst) -> bool {
    may_have_result_queue(prod)
}

/// Whether any barrier can cover a read window of `reader`: the reference covers one through the reader's own read
/// queue, its own write barrier or its result queue (`cover_rules.war_cover` with its `cwr` clause, and
/// `_war_covered`'s same-queue overwriter). `TimingQueryOpts::coverable`. The reference's `xu_ordered` also orders a
/// read with no barrier on sm_120a, and every reader it names (`XU_ORDER_PAIRS`) is an XU root, which has a result
/// queue here.
fn read_coverable(reader: &TypedInst) -> bool {
    reader.read_cover_queue != ReadCoverQueue::None || reader.ctrl.write_bar < 6 || may_have_result_queue(reader)
}

#[allow(clippy::too_many_arguments)]
fn step_inst(
    pc_idx: usize,
    insts: &[TypedInst],
    timing: &TimingDb,
    upred: &UniformPredAnalysis,
    policy: &PolicyConfig,
    pinned_stalls: Option<&[bool]>,
    cfg: &Cfg,
    reach: &Reach,
    ldg_full_drain: &LdgFullDrainInfo,
    unresolved_call: bool,
    unresolved_branch: bool,
    unresolved_bsync: bool,
    unresolved_ret: bool,
    unresolved_collective: bool,
    opq_targets: Option<&OpaqueRetTargets>,
    bsync_unmet: &BsyncUnmetInfo,
    st: &mut BlockState,
    horizons: WindowHorizons,
    floors: &FloorMemo,
    mut out: Option<&mut Vec<Hazard>>,
    mut own_routes: Option<&mut OwnRouteMap>,
) {
    let pc = pc_idx as u32;
    let inst = &insts[pc_idx];
    let row_pinned = pinned_stalls.is_some_and(|ps| ps.get(pc_idx).copied().unwrap_or(false));

    // Special sm_120a erratum rule runs even on @!PT LDS RZ, [RZ] filler.
    if timing.arch.has_ldgsts_erratum() && !policy.allow_unfilled_ldgsts {
        if inst.flags.contains(InstFlags::IS_STS) && !inst.guard.is_never() {
            st.ldgsts = LdgstsState::AfterSts { sts_pc: pc };
        } else if inst.flags.contains(InstFlags::IS_LDS_RZ_RZ) {
            if matches!(st.ldgsts, LdgstsState::AfterSts { .. }) {
                st.ldgsts = LdgstsState::Filled;
            }
        } else if inst.flags.contains(InstFlags::IS_LDGSTS) && !inst.guard.is_never() {
            if let LdgstsState::AfterSts { sts_pc } = st.ldgsts {
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::Sm120aLdgstsUnfilled,
                        prod_pc: Some(sts_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: insts[sts_pc as usize].full_sig.clone(),
                        cons_sig: inst.full_sig.clone(),
                        cell: String::new(),
                        prod_port: String::new(),
                        cons_port: String::new(),
                        observed: 0,
                        required: 1,
                        provenance: "sm120a.ldgsts_fill".into(),
                        loop_carried: false,
                        detail: "STS followed by LDGSTS on sm_120a without intervening @!PT LDS RZ, [RZ]"
                            .into(),
                    });
                }
            }
            st.ldgsts = LdgstsState::Idle;
        }
    }

    // Check provably false guard (`@!PT` or provably false `@!UPk`): executes no memory/register
    // effects, yet still checks issue floors, flow breaks, S7 wait rules, and DEPBAR drains (V12).
    let never_exec = upred.guard_always_false(pc, inst.guard);
    let cur_up_ver = upred.guard_up_version(pc, inst.guard);

    // 1. Check issue floors BEFORE registering self or checking flow breaks (`verify_schedule.py:1615-1635`).
    let flow_break = inst.flags.contains(InstFlags::FLOW_BREAK);
    let is_depbar = inst.flags.contains(InstFlags::IS_DEPBAR);
    for aif in &st.active_issues {
        let p_inst = &insts[aif.prod_pc as usize];
        if is_depbar && p_inst.flags.contains(InstFlags::IS_DEPBAR) {
            continue;
        }
        if let Some((req, _)) = timing.query_issue_floor(p_inst, inst, false) {
            if aif.elapsed < req {
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::IssueFloor,
                        prod_pc: Some(aif.prod_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: p_inst.full_sig.clone(),
                        cons_sig: inst.full_sig.clone(),
                        cell: String::new(),
                        prod_port: String::new(),
                        cons_port: String::new(),
                        observed: aif.elapsed,
                        required: req,
                        provenance: "silicon.issue_floors".into(),
                        loop_carried: false,
                        detail: String::new(),
                    });
                }
            }
        }
    }
    st.active_issues.retain(|a| a.elapsed < a.max_floor);
    if let Some(max_floor) = timing.issue_floor_spec_max(inst) {
        if let Some(prev) = st.active_issues.iter_mut().find(|x| {
            x.prod_pc == pc
                || (is_depbar && insts[x.prod_pc as usize].flags.contains(InstFlags::IS_DEPBAR))
        }) {
            prev.prod_pc = pc;
            prev.elapsed = 0;
            prev.max_floor = max_floor;
        } else {
            st.active_issues.push(ActiveIssue {
                prod_pc: pc,
                elapsed: 0,
                max_floor,
            });
        }
    }
    if flow_break {
        for aif in &st.active_issues {
            let p_inst = &insts[aif.prod_pc as usize];
            if is_depbar && p_inst.flags.contains(InstFlags::IS_DEPBAR) {
                continue;
            }
            if let Some((req, _)) = timing.query_issue_floor(p_inst, inst, true) {
                let obs = aif.elapsed.saturating_add(Cycles::from(inst.ctrl.stall));
                if obs < req {
                    if let Some(ref mut h) = out {
                        h.push(Hazard {
                            kind: HazardKind::FlowBreak,
                            prod_pc: Some(aif.prod_pc),
                            cons_pc: pc,
                            cons_addr: inst.addr,
                            prod_sig: p_inst.full_sig.clone(),
                            cons_sig: inst.full_sig.clone(),
                            cell: String::new(),
                            prod_port: String::new(),
                            cons_port: String::new(),
                            observed: obs,
                            required: req,
                            provenance: "silicon.issue_floors".into(),
                            loop_carried: false,
                            detail: String::new(),
                        });
                    }
                }
            }
        }
        st.active_issues.clear();
    }

    // 2. Check Rule S7 (wait >= 2 cycles after scoreboard set unless USETMAXREG exempt)
    // and apply `wait_mask`, `DEPBAR.LE`, and `BAR.SYNC` drains BEFORE checking dependent uses/defs.
    let wait_mask = inst.ctrl.wait_mask;
    if wait_mask != 0 {
        for sb in 0..6u8 {
            if (wait_mask >> sb) & 1 != 0
                && st.sb_set_age[sb as usize] < 2
                && !st.sb_set_exempt[sb as usize]
            {
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::ScoreboardRaw,
                        prod_pc: None,
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: String::new(),
                        cons_sig: inst.full_sig.clone(),
                        cell: format!("SB{sb}"),
                        prod_port: String::new(),
                        cons_port: String::new(),
                        observed: st.sb_set_age[sb as usize] as u16,
                        required: 2,
                        provenance: "barrier.S7".into(),
                        loop_carried: false,
                        detail: "S7: wait < 2 cycles after scoreboard set".into(),
                    });
                }
            }
        }
        for sb in 0..6u8 {
            if (wait_mask >> sb) & 1 != 0 {
                st.scoreboards[sb as usize].drain_all();
            }
        }
        st.pending_tokens
            .retain(|tok| tok.sb >= 6 || ((wait_mask >> tok.sb) & 1) == 0);
        if let Some((_, alloc_wb)) = st.try_alloc_pending {
            if alloc_wb < 6 && ((wait_mask >> alloc_wb) & 1) != 0 {
                st.try_alloc_pending = None;
            }
        }
        st.live_defs.mutate_where(
            |d| {
                (d.sb_write_mask & wait_mask) != 0
                    || (d.cover_only_mask & wait_mask) != 0
                    || (d.unguarded_cover_mask & wait_mask) != 0
                    || d.unsb_cover_waited(wait_mask)
            },
            |d| {
                // Wait retires the barriered arm(s), but L17: NEVER erase `never_barriered` from an unbarriered merge
                // arm! Only unguarded cover setters grant a cover, and a DEPBAR drain before this wait
                // left their bits for it, as the reference's last_set outlives the drain.
                let ug = d.unguarded_cover_mask & wait_mask;
                let retires = ((d.sb_write_mask | d.cover_only_mask) & wait_mask) != 0;
                if (d.sb_write_mask & wait_mask) != 0 {
                    d.sb_write_mask = 0;
                }
                if (d.cover_only_mask & wait_mask) != 0 {
                    d.cover_only_mask = 0;
                }
                if retires || ug != 0 {
                    d.unguarded_cover_mask = 0;
                }
                if ug != 0 && !d.never_barriered && has_stall_walk_cover(d.cover_pipe) && d.elapsed >= 2 {
                    d.cover_until = granted_cover(d.cover_until, d.prod_pc, ug, reach, pc, |x, b| def_cover_setter(insts, d, x, b));
                }
                if d.unsb_cover_waited(wait_mask) {
                    d.retire_unsb();
                }
            },
        );
        st.live_reads.mutate_where(
            |r| ((r.total_sb_mask() | r.unguarded_rcover_mask | r.own_write_mask) & wait_mask) != 0,
            |r| {
                // L17: a wait never erases `never_read_barriered`.
                if (r.total_sb_mask() & wait_mask) != 0 {
                    r.sb_read_mask = 0;
                    r.xu_bit_only_mask = 0;
                }
                let ug = r.unguarded_rcover_mask & wait_mask;
                if ug != 0 {
                    r.unguarded_rcover_mask = 0;
                }
                // Python's war_cover and extend_covers count the wait here, even before the overwriter.
                // The reader's own release is independent of its queue. Keep the back-edge restriction.
                let queue_bits = if r.never_read_barriered || r.read_cover_queue == ReadCoverQueue::None {
                    0
                } else {
                    ug
                };
                let own = if r.via_back_edge {
                    0
                } else {
                    r.own_write_mask & wait_mask
                };
                let bits = queue_bits | own;
                if bits != 0 && r.elapsed >= 2 && r.cover_until != u32::MAX {
                    r.cover_until = granted_cover(r.cover_until, r.reader_pc, bits, reach, pc, |x, b| {
                        read_cover_setter(insts, r, queue_bits, x, b)
                    });
                }
            },
        );
    }
    // A guarded DEPBAR drains nothing: its guard may be false (S6 guarded-depbar refuses it above).
    if inst.flags.contains(InstFlags::IS_DEPBAR) && !inst.guard.may_skip() {
        let mut apply_full_sb_drain = |sb: u8| {
            let bit = 1u8 << sb;
            st.scoreboards[sb as usize].drain_all();
            st.pending_tokens.retain(|tok| tok.sb != sb);
            if let Some((_, alloc_wb)) = st.try_alloc_pending {
                if alloc_wb == sb {
                    st.try_alloc_pending = None;
                }
            }
            // A drain retires the barrier but grants no cover: the reference grants covers only through the control
            // word's wait mask (`extend_covers` on `watdb`, verify_schedule.py:1666-1668). Its `last_set` outlives the
            // drain, so a later wait still covers, and the unguarded cover bits stay for that wait. A clean window is
            // not always the stricter one (a WAR role fall applies only to a clean window), so no cover may be lost.
            st.live_defs.mutate_where(
                |d| (d.sb_write_mask & bit) != 0 || (d.cover_only_mask & bit) != 0 || d.unsb_cover_waited(bit),
                |d| {
                    if (d.sb_write_mask & bit) != 0 {
                        d.sb_write_mask = 0;
                    }
                    if (d.cover_only_mask & bit) != 0 {
                        d.cover_only_mask = 0;
                    }
                    if d.unsb_cover_waited(bit) {
                        d.retire_unsb();
                    }
                },
            );
            // A bare list drains SB `sb` without covering narrow-XU reads: strip `bit` from `xu_bit_only_mask`
            // so a subsequent idle `wait_mask` on `sb` cannot accept a stale XU coverer.
            st.live_reads.mutate_where(
                |r| (r.sb_read_mask & bit) != 0 || (r.xu_bit_only_mask & bit) != 0,
                |r| {
                    if (r.sb_read_mask & bit) != 0 {
                        r.sb_read_mask = 0;
                        r.xu_bit_only_mask = 0;
                    } else if (r.xu_bit_only_mask & bit) != 0 {
                        r.xu_bit_only_mask &= !bit;
                        r.unguarded_rcover_mask &= !bit;
                        if r.total_sb_mask() == 0 {
                            r.never_read_barriered = true;
                        }
                    }
                },
            );
        };
        if inst.depbar_sb.is_none() && (inst.depbar_set_mask & 0x3F) != 0 {
            let dmask = inst.depbar_set_mask & 0x3F;
            for sb in 0..6u8 {
                if ((dmask >> sb) & 1) != 0 {
                    apply_full_sb_drain(sb);
                }
            }
        } else if let (Some(sb), th_opt) = (inst.depbar_sb, inst.depbar_threshold) {
            if sb < 6 {
                if let Some(th) = th_opt {
                    let sbs = &mut st.scoreboards[sb as usize];
                    let queued = sbs.events.clone();
                    let drained = sbs.counted_drain(th, timing.arch);
                    let xu_coverer_left_on_sb = sbs.tainted
                        || sbs.events.iter().any(|e| {
                            !e.is_read
                                && insts.get(e.pc as usize).is_some_and(|ins| {
                                    ins.read_cover_queue == ReadCoverQueue::NarrowXu
                                        && ins.flags.contains(InstFlags::XU_RCOVER_COVERER)
                                })
                        });
                    if th == 0 {
                        st.pending_tokens.retain(|tok| tok.sb != sb);
                        if let Some((_, alloc_wb)) = st.try_alloc_pending {
                            if alloc_wb == sb {
                                st.try_alloc_pending = None;
                            }
                        }
                    } else {
                        st.pending_tokens.retain(|tok| {
                            tok.sb != sb
                                || !drained
                                    .iter()
                                    .any(|&(dpc, is_r)| !is_r && dpc == tok.prod_pc)
                        });
                        for tok in &mut st.pending_tokens {
                            if tok.kind == TokenKind::Ldgdepbar && tok.sb == sb {
                                tok.counted_depbar_seen = true;
                            }
                        }
                    }
                    let bit = 1u8 << sb;
                    let drains_def = |d: &LiveDef| {
                        ((d.sb_write_mask & bit) != 0 || (d.cover_only_mask & bit) != 0)
                            && (th == 0 || drained.iter().any(|&(dpc, is_r)| !is_r && dpc == d.prod_pc))
                    };
                    // retired without a cover, its cover bits kept for a later wait, as at a full drain
                    st.live_defs.mutate_where(drains_def, |d| {
                        if drains_def(d) {
                            if (d.sb_write_mask & bit) != 0 {
                                d.sb_write_mask = 0;
                            }
                            if (d.cover_only_mask & bit) != 0 {
                                d.cover_only_mask = 0;
                            }
                        }
                    });
                    // `_cfg_retire`'s counted arm: a drained cover setter retires the unbarriered write only when it
                    // completes after it. A drained setter that does not leaves no cover, whatever reuses the barrier.
                    let drained_w = |cpc: u32| th == 0 || drained.contains(&(cpc, false));
                    let unsb_retired = |d: &LiveDef| {
                        let unsb_ev = d.unsb_event(insts);
                        d.unsb_covers.iter().any(|&(csb, cpc)| {
                            csb == sb
                                && drained_w(cpc)
                                && (th == 0
                                    || queued
                                        .iter()
                                        .any(|e| e.pc == cpc && !e.is_read && e.completes_after(&unsb_ev, timing.arch)))
                        })
                    };
                    st.live_defs.mutate_where(
                        |d| d.unsb_write && d.unsb_covers.iter().any(|&(csb, cpc)| csb == sb && drained_w(cpc)),
                        |d| {
                            if unsb_retired(&*d) {
                                d.retire_unsb();
                            } else {
                                d.unsb_covers.retain(|&(csb, cpc)| csb != sb || !drained_w(cpc));
                            }
                        },
                    );
                    let depbar_le_covers_xu = timing.arch == Arch::Sm120a && th == 0;
                    let drains_read = |r: &LiveRead| {
                        ((r.sb_read_mask & bit) != 0
                            && (th == 0
                                || drained.iter().any(|&(dpc, is_r)| {
                                    dpc == r.reader_pc
                                        && (!is_r
                                            || !sbs.events.iter().any(|e| e.is_read && e.pc == r.reader_pc))
                                })))
                            || (depbar_le_covers_xu && (r.xu_bit_only_mask & bit) != 0)
                    };
                    let strips_xu = |r: &LiveRead| {
                        !depbar_le_covers_xu
                            && !xu_coverer_left_on_sb
                            && (r.xu_bit_only_mask & bit) != 0
                    };
                    st.live_reads.mutate_where(
                        |r| drains_read(r) || strips_xu(r),
                        |r| {
                            if drains_read(r) {
                                r.sb_read_mask = 0;
                                r.xu_bit_only_mask = 0;
                            } else if strips_xu(r) {
                                r.xu_bit_only_mask &= !bit;
                                r.unguarded_rcover_mask &= !bit;
                                if r.total_sb_mask() == 0 {
                                    r.never_read_barriered = true;
                                }
                            }
                        },
                    );
                } else {
                    // Register-count `DEPBAR.LE SBk, URn` (`DEPBAR_1D1A`) cannot prove a full drain (`th > 0` or `0` worst case):
                    // taint the queue and strip `xu_bit_only_mask` / `unguarded_rcover_mask`.
                    let bit = 1u8 << sb;
                    let sbs = &mut st.scoreboards[sb as usize];
                    sbs.events.clear();
                    sbs.tainted = true;
                    // An unknown count may retire a cover setter without proving it completed after the write.
                    st.live_defs.mutate_where(
                        |d| d.unsb_covers.iter().any(|&(csb, _)| csb == sb),
                        |d| d.unsb_covers.retain(|&(csb, _)| csb != sb),
                    );
                    st.live_reads.mutate_where(
                        |r| (r.xu_bit_only_mask & bit) != 0,
                        |r| {
                            if (r.xu_bit_only_mask & bit) != 0 {
                                r.xu_bit_only_mask &= !bit;
                                r.unguarded_rcover_mask &= !bit;
                                if r.total_sb_mask() == 0 {
                                    r.never_read_barriered = true;
                                }
                            }
                        },
                    );
                }
            }
        }
    }
    if never_exec {
        if inst.flags.contains(InstFlags::FLOW_BREAK) {
            // The reference cuts its same-guard rules after a break that never runs too (verify_schedule.py:1680).
            st.live_defs.mutate_where(|d| !d.shadow_guards.is_empty(), |d| d.shadow_guards.clear());
        }
        st.note_route_row(inst, true, cfg, pc, pinned_stalls);
        let eff_step = if inst.ctrl.yield_bit {
            inst.ctrl.stall.max(1)
        } else {
            inst.ctrl.stall.max(2)
        };
        st.advance_cycles(inst.ctrl.stall, eff_step, horizons);
        return;
    }

    // S5: buffer-lifetime read barrier required on TMA / tcgen05 / SYNCS.EXCH.
    if inst.flags.contains(InstFlags::S5_READB_REQUIRED)
        && !inst.guard.is_never()
        && inst.ctrl.read_bar >= 6
    {
        if let Some(ref mut h) = out {
            h.push(Hazard {
                kind: HazardKind::ScoreboardWar,
                prod_pc: None,
                cons_pc: pc,
                cons_addr: inst.addr,
                prod_sig: String::new(),
                cons_sig: inst.full_sig.clone(),
                cell: "readb".into(),
                prod_port: String::new(),
                cons_port: String::new(),
                observed: inst.ctrl.read_bar as u16,
                required: 1,
                provenance: "barrier.S5".into(),
                loop_carried: false,
                detail: format!("S5 missing-readb: {} requires read_bar < 6", inst.mnemonic),
            });
        }
    }

    // Clear `needs_wgmma_wait` on unguarded WARPGROUP sync. A TMEM sync is not cleared here: a
    // PHASECHK only tests the phase into a predicate (a plain one is test_wait and never blocks, sass_sched/foreign_wait.py),
    // so the sync clears only on the true edge of a poll on that predicate (`tmem_trywait_pred`).
    if !inst.guard.may_skip() {
        if inst.flags.contains(InstFlags::IS_WARPGROUP_WAIT) {
            if inst.full_sig.split('.').any(|m| m == "WAIT") {
                st.live_defs.mutate_where(|d| d.needs_wgmma_wait, |d| d.needs_wgmma_wait = false);
            } else if let Some(th) = inst.warpgroup_depbar_threshold {
                st.live_defs.mutate_where(
                    |d| d.needs_wgmma_wait && d.wgmma_groups_after > th,
                    |d| {
                        if d.needs_wgmma_wait && d.wgmma_groups_after > th {
                            d.needs_wgmma_wait = false;
                        }
                    },
                );
            }
        }
    }
    if !inst.guard.is_never() && inst.mnemonic == "UTCBAR" && inst.mbar_addr.is_some() {
        let raw_addr = inst.mbar_addr.unwrap();
        let norm_addr = resolve_mbar_addr(raw_addr, &st.ur_affine);
        let same_ug = !inst.guard.may_skip();
        st.live_defs.mutate_where(
            |d| {
                if !d.needs_tmem_sync {
                    return false;
                }
                let guard_match = same_ug
                    || (!d.pred_rewritten
                        && d.guard == inst.guard
                        && matches!(inst.guard.cell(), Some(CellId::UPred(_))));
                let has_addr = d.tmem_trywait_pred.is_some()
                    && (d.tmem_bar_addrs.contains(&norm_addr) || d.tmem_bar_addrs.contains(&raw_addr));
                guard_match || has_addr
            },
            |d| {
                let matching = same_ug
                    || (!d.pred_rewritten
                        && d.guard == inst.guard
                        && matches!(inst.guard.cell(), Some(CellId::UPred(_))));
                if d.needs_tmem_sync && matching {
                    push_tmem_addr(&mut d.tmem_bar_addrs, norm_addr);
                    if raw_addr != norm_addr {
                        push_tmem_addr(&mut d.tmem_bar_addrs, raw_addr);
                    }
                    d.tmem_trywait_pred = None;
                } else if d.needs_tmem_sync
                    && d.tmem_trywait_pred.is_some()
                    && (d.tmem_bar_addrs.contains(&norm_addr) || d.tmem_bar_addrs.contains(&raw_addr))
                {
                    d.tmem_trywait_pred = None;
                }
            },
        );
    }

    // S6: path-sensitive token waiters (`FENCE.VIEW.ASYNC.S/.T`, dest-less `SYNCS.EXCH/CCTL`, `LDGDEPBAR`).
    if !st.pending_tokens.is_empty() {
        let m = inst.mnemonic.as_str();
        let is_bar = m == "BAR";
        let is_tw = is_token_waiter(m);
        let is_mbar = sass_cfg::is_mbar_root(m);
        let is_fsw = is_fence_s_waiter(m);
        let is_exit = matches!(inst.flow, FlowKind::Exit);
        // Python's scheduler drains an LDGDEPBAR token at every indirect branch (`drain_pos`): the token's walk stops
        // there and waits it whatever the landings hold. So a counted token that the BAR waiver let pass is waited at
        // a resolved one even where every landing reaches a full drain; an unresolved one is refused outright.
        let is_ind = matches!(inst.flow, FlowKind::IndirectBranch)
            && !inst.guard.is_never()
            && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
        if is_bar || is_tw || is_mbar || is_exit || is_ind {
            let mut consumed_idx = Vec::new();
            for (ti, tok) in st.pending_tokens.iter().enumerate() {
                let ldg_needs_wait = tok.sb >= 6
                    || !ldg_full_drain.all_paths_full_drain_after(pc, tok.sb, insts, cfg);
                let waits_tok = match tok.kind {
                    TokenKind::FenceS => is_fsw || is_bar,
                    TokenKind::FenceT => is_tw && !matches!(m, "ARRIVES" | "UGETNEXTWORKID"),
                    TokenKind::SyncsDestless => sass_cfg::syncs_init_token_waiter(tok.init_addr, inst),
                    TokenKind::Ldgdepbar => {
                        let bar_waived = is_bar
                            && tok.sb < 6
                            && tok.counted_depbar_seen
                            && ldg_full_drain.some_path_full_drain_after(pc, tok.sb, insts, cfg);
                        (ldg_needs_wait
                            && ((is_bar && !bar_waived)
                                || (is_tw && !matches!(m, "ARRIVES" | "UGETNEXTWORKID"))
                                || is_exit))
                            || (is_ind && tok.counted_depbar_seen)
                    }
                };
                if !waits_tok {
                    continue;
                }
                let tdj = !is_bar
                    && !tok.pred_rewritten
                    && guards_disjoint(
                        upred,
                        tok.prod_pc,
                        tok.guard,
                        None,
                        tok.pred_rewritten,
                        pc,
                        inst.guard,
                        CellId::Virtual(sass_ir::VToken::BarSet),
                    );
                if tdj {
                    continue;
                }
                if let Some(ref mut h) = out {
                    let p_sig = insts[tok.prod_pc as usize].full_sig.clone();
                    let kind_tag = if tok.sb >= 6 {
                        "missing-wrtdb"
                    } else if is_bar {
                        "token-past-bar"
                    } else {
                        "token-not-waited"
                    };
                    h.push(Hazard {
                        kind: HazardKind::ScoreboardRaw,
                        prod_pc: Some(tok.prod_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: p_sig,
                        cons_sig: inst.full_sig.clone(),
                        cell: if tok.sb < 6 {
                            format!("SB{}", tok.sb)
                        } else {
                            tok.kind.label().into()
                        },
                        prod_port: String::new(),
                        cons_port: String::new(),
                        observed: tok.sb as u16,
                        required: 1,
                        provenance: "barrier.S6".into(),
                        loop_carried: false,
                        detail: format!(
                            "S6 {kind_tag}: {} token outstanding at {m}",
                            tok.kind.label()
                        ),
                    });
                }
                consumed_idx.push(ti);
            }
            for &idx in consumed_idx.iter().rev() {
                st.pending_tokens.remove(idx);
            }
        }
    }
    if !inst.guard.may_skip() && inst.mnemonic == "BAR" {
        if inst.full_sig == "BAR.SYNC"
            && matches!(timing.arch, Arch::Sm80 | Arch::Sm89)
            && inst.ctrl.stall >= 6
        {
            let is_sts_sb = |r: &LiveRead| {
                insts[r.reader_pc as usize].flags.contains(InstFlags::IS_STS) && r.has_active_sb()
            };
            st.live_reads.mutate_where(is_sts_sb, |r| {
                if insts[r.reader_pc as usize].flags.contains(InstFlags::IS_STS) {
                    r.sb_read_mask = 0;
                    r.xu_bit_only_mask = 0;
                    r.never_read_barriered = false;
                }
            });
        } else if matches!(
            inst.full_sig.as_str(),
            "BAR.SYNC" | "BAR.SYNC.DEFER_BLOCKING"
        ) {
            let needs_sync = |r: &LiveRead| {
                !r.sts_synced && insts[r.reader_pc as usize].flags.contains(InstFlags::IS_STS)
            };
            st.live_reads.mutate_where(needs_sync, |r| {
                if insts[r.reader_pc as usize].flags.contains(InstFlags::IS_STS) {
                    r.sts_synced = true;
                }
            });
        }
    }

    // Post-`USETMAXREG.TRY_ALLOC` drain check.
    // Pending state is drained above by any `wait_mask` bit (even guarded) or unguarded full DEPBAR drain of
    // `alloc_wb`. Any non-NOP instruction, reallocation, termination (`EXIT`/`RET`/`KILL`), or unresolved control
    // transfer while `try_alloc_pending` remains set is refused.
    if let Some((alloc_pc, _alloc_wb)) = st.try_alloc_pending {
        let is_nop = inst.flags.contains(InstFlags::IS_NOP);
        let term_or_realloc = matches!(inst.flow, FlowKind::Exit | FlowKind::Ret | FlowKind::Trap)
            || inst.flags.contains(InstFlags::IS_TRY_ALLOC)
            || unresolved_call
            || unresolved_branch
            || unresolved_bsync
            || unresolved_ret
            || unresolved_collective;
        if !is_nop || term_or_realloc {
            if let Some(ref mut h) = out {
                h.push(Hazard {
                    kind: HazardKind::TryAllocUndrained,
                    prod_pc: Some(alloc_pc),
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: insts[alloc_pc as usize].full_sig.clone(),
                    cons_sig: inst.full_sig.clone(),
                    cell: "RegAlloc".into(),
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: 0,
                    required: 1,
                    provenance: "try_alloc_drain".into(),
                    loop_carried: false,
                    detail: "USETMAXREG.TRY_ALLOC reaches instruction/transfer/EXIT without waiting its write barrier".into(),
                });
            }
        }
    }
    if inst.flags.contains(InstFlags::IS_TRY_ALLOC) {
        st.try_alloc_pending = Some((pc, inst.ctrl.write_bar));
    }

    // 3. Check reuse-cache stale-write hazards on EVERY read slot (B300 trap!).
    for acc in inst.uses() {
        if let Some(slot) = acc.reuse_slot {
            if (slot as usize) < 4 {
                for re in &st.reuse_slots[slot as usize] {
                    if re.cell == acc.cell && re.stale {
                        if let Some(ref mut h) = out {
                            h.push(Hazard {
                                kind: HazardKind::ReuseCacheStaleWrite,
                                prod_pc: re.stale_writer_pc.or(Some(re.setter_pc)),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: re
                                    .stale_writer_pc
                                    .map(|p| insts[p as usize].full_sig.clone())
                                    .unwrap_or_default(),
                                cons_sig: inst.full_sig.clone(),
                                cell: acc.cell.to_string(),
                                prod_port: format!("slot{slot}"),
                                cons_port: acc.role_tag(),
                                observed: 0,
                                required: 1,
                                provenance: "reuse_cache_automaton".into(),
                                loop_carried: false,
                                detail: format!(
                                    "reuse cache slot {slot} holds stale entry for {} written after PC {}",
                                    acc.cell, re.setter_pc
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    // 4. RAW checks — EVERY Use access checked independently on its exact CellId + PortId!
    for use_ in inst.uses() {
        let di = use_.cell.dense_id();
        if di >= MAX_DENSE_CELLS {
            if let Some(ref mut h) = out {
                h.push(Hazard {
                    kind: HazardKind::ControlLegality,
                    prod_pc: None,
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: String::new(),
                    cons_sig: inst.full_sig.clone(),
                    cell: use_.cell.to_string(),
                    prod_port: String::new(),
                    cons_port: use_.role_tag(),
                    observed: di.min(u16::MAX as usize) as u16,
                    required: MAX_DENSE_CELLS as u16,
                    provenance: "cell.bounds".into(),
                    loop_carried: false,
                    detail: "dense cell id exceeds MAX_DENSE_CELLS".into(),
                });
            }
            continue;
        }
        for ld in st.live_defs.get(di) {
            let p_inst = &insts[ld.prod_pc as usize];
            let sb_disjoint = guards_disjoint(
                upred,
                ld.prod_pc,
                ld.guard,
                ld.up_ver,
                ld.pred_rewritten,
                pc,
                inst.guard,
                use_.cell,
            );
            if !sb_disjoint && (ld.sb_write_mask != 0 || ld.never_barriered || ld.unsb_write) {
                // Scoreboard barrier not yet waited (S1) or missing write barrier on variable-latency op.
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::ScoreboardRaw,
                        prod_pc: Some(ld.prod_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: p_inst.full_sig.clone(),
                        cons_sig: inst.full_sig.clone(),
                        cell: use_.cell.to_string(),
                        prod_port: ld.dst_port.dst_role_tag(),
                        cons_port: use_.role_tag(),
                        observed: ld.elapsed,
                        required: 1,
                        provenance: if ld.never_barriered || ld.unsb_write {
                            "scoreboard.S1_unbarriered"
                        } else {
                            "scoreboard.S1"
                        }
                        .into(),
                        loop_carried: ld.via_back_edge,
                        detail: String::new(),
                    });
                }
            }
            let is_wgmma_cons = matches!(
                inst.mnemonic.as_str(),
                "HGMMA" | "QGMMA" | "BGMMA" | "IGMMA" | "WGMMA"
            );
            let is_tmem_cons = matches!(
                inst.mnemonic.as_str(),
                "UTCHMMA" | "UTCQMMA" | "UTCIMMA" | "UTCOMMA" | "UTCMMA"
            );
            let wgmma_acc_exempt = is_wgmma_cons
                && !use_.flags.contains(AccessFlags::WGMMA_ASYNC_READ);
            if !sb_disjoint
                && ((ld.needs_wgmma_wait && !wgmma_acc_exempt)
                    || (ld.needs_tmem_sync && !is_tmem_cons))
            {
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::ScoreboardRaw,
                        prod_pc: Some(ld.prod_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: p_inst.full_sig.clone(),
                        cons_sig: inst.full_sig.clone(),
                        cell: use_.cell.to_string(),
                        prod_port: ld.dst_port.dst_role_tag(),
                        cons_port: use_.role_tag(),
                        observed: ld.elapsed,
                        required: 1,
                        provenance: if ld.needs_wgmma_wait {
                            "warpgroup.W1_unwaited"
                        } else {
                            "tmem.T1_unsynced"
                        }
                        .into(),
                        loop_carried: ld.via_back_edge,
                        detail: if ld.needs_wgmma_wait {
                            "warpgroup MMA accumulator read without WARPGROUP.DEPBAR.LE gsb, 0 / WAIT".into()
                        } else {
                            "tcgen05 TMEM MMA accumulator read without UTCBAR + mbarrier sync".into()
                        },
                    });
                }
            }
            // A same-guard write after this producer ran whenever this read runs: its window asks none of the
            // floors `_w_check` asks, while the scoreboard checks above and the guard walk below still hold, as
            // neither the barrier gate nor guard_law's walk takes the rule.
            let dead = ld.dead_to(inst);
            let def_acc = p_inst
                .defs()
                .find(|a| a.cell == use_.cell && a.port == ld.dst_port)
                .copied()
                .unwrap_or(sass_ir::Access {
                    cell: use_.cell,
                    port: ld.dst_port,
                    kind: AccessKind::Def,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                });

            if matches!(use_.cell, CellId::Virtual(_)) {
                continue;
            }
            // The fixed RAW chain raises its mined floors by the scoreboard laws and the D-op into DMMA law, as
            // floor_queries' raw chain does; a producer that waits on a write barrier takes the law's answer alone.
            let fixed_chain = ld.takes_fixed_chain();
            if ld.sb_raw_law && !fixed_chain && !dead {
                if let Some(ans) = timing.query_sb_raw(p_inst, &def_acc, inst, use_) {
                    if ld.elapsed < ans.cycles {
                        if let Some(ref mut h) = out {
                            h.push(Hazard {
                                kind: HazardKind::ScoreboardFixedLawRaw,
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: use_.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: use_.role_tag(),
                                observed: ld.elapsed,
                                required: ans.cycles,
                                provenance: prov_tag(ans.provenance),
                                loop_carried: ld.via_back_edge,
                                detail: ans.rule_id.unwrap_or("").into(),
                            });
                        }
                    }
                    continue;
                }
            }

            if fixed_chain {
                let dual_use = inst
                    .uses()
                    .filter(|a| a.cell == use_.cell && !a.flags.contains(AccessFlags::WHOLE_BANK_READ))
                    .any(|a| a.port.is_guard() != use_.port.is_guard());
                // The guard law counts its window in issue cycles (guard_law.guard_spacing_records, with each row's
                // `effective_issue_gap`), and every other RAW floor in encoded stalls, so each is checked on its own
                // clock: the floor without the law against `elapsed`, then the law against `eff_elapsed`.
                let q_opts = sass_timing_db::TimingQueryOpts {
                    guard_walk: sass_timing_db::GuardWalk::OwnClock,
                    coverable: def_coverable(p_inst),
                    ..sass_timing_db::TimingQueryOpts::from_policy_with_mode(
                        policy,
                        effective_timing_mode(policy, ld.pinned_route_ok),
                        true,
                        dual_use,
                    )
                };
                let floor = if dead {
                    FloorQuery::None
                } else {
                    floors.raw((ld.prod_pc, p_inst), &def_acc, (pc, inst), use_, !ld.covered_at(pc), q_opts)
                };
                if floor == FloorQuery::UnknownRefused {
                    if let Some(ref mut h) = out {
                        h.push(Hazard {
                            kind: HazardKind::UnknownPairRefused,
                            prod_pc: Some(ld.prod_pc),
                            cons_pc: pc,
                            cons_addr: inst.addr,
                            prod_sig: p_inst.full_sig.clone(),
                            cons_sig: inst.full_sig.clone(),
                            cell: use_.cell.to_string(),
                            prod_port: ld.dst_port.dst_role_tag(),
                            cons_port: use_.role_tag(),
                            observed: ld.elapsed,
                            required: cell_horizon(horizons, use_.cell.dense_id()),
                            provenance: "StrictFailClosed".into(),
                            loop_carried: ld.via_back_edge,
                            detail: "unknown pair refused under StrictFailClosed".into(),
                        });
                    }
                    continue;
                }
                // (observed, required, provenance, rule) of each floor this read falls short of
                let mut short: Vec<(Cycles, Cycles, String, &str)> = Vec::new();
                if let FloorQuery::Floor(ans) = floor {
                    if ld.elapsed < ans.cycles {
                        short.push((ld.elapsed, ans.cycles, prov_tag(ans.provenance), ans.rule_id.unwrap_or("")));
                    }
                }
                if let Some(need) = timing.guard_walk_latency(p_inst, inst, use_) {
                    if ld.eff_elapsed < need {
                        let law = prov_tag(FloorProvenance::SiliconLaw);
                        short.push((ld.eff_elapsed, need, law, sass_timing_db::GUARD_WALK_RULE));
                    }
                }
                if !short.is_empty() && !timing.sat_interlocked(p_inst, inst) {
                    for (observed, required, provenance, rule) in short {
                        record_route_info(
                            &mut own_routes,
                            HazardKind::FixedRaw,
                            ld.prod_pc,
                            pc,
                            ld.own_route_ok,
                            ld.own_route_all_st15,
                            ld.own_route_has_hop,
                            &ld.own_route_hops,
                        );
                        if let Some(ref mut h) = out {
                            h.push(Hazard {
                                kind: HazardKind::FixedRaw,
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: use_.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: use_.role_tag(),
                                observed,
                                required,
                                provenance,
                                loop_carried: ld.via_back_edge,
                                detail: rule.into(),
                            });
                        }
                    }
                }
            }
        }
    }

    // A row that reads a register of an unbarriered write ends that write, whether its guard may be false or not,
    // and with it every register the write names: the reference drops the touched event from `pend[6]`
    // (verify_barriers.py:1329-1332, `_touch_unsb` 812-876). A uniform destination may stay pending there past a
    // disjoint toucher, so a producer that writes one stays pending here.
    if !inst.guard.is_never() && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE) {
        let touched: Vec<u32> = inst
            .uses()
            .filter(|u| matches!(u.cell, CellId::Reg(_)))
            .flat_map(|u| st.live_defs.get(u.cell.dense_id()).iter().filter(|d| d.unsb_write).map(|d| d.prod_pc))
            .filter(|&p| !insts[p as usize].defs().any(|a| matches!(a.cell, CellId::UReg(_))))
            .collect();
        if !touched.is_empty() {
            st.live_defs.mutate_where(
                |d| d.unsb_write && touched.contains(&d.prod_pc),
                |d| {
                    if d.unsb_write && touched.contains(&d.prod_pc) {
                        d.retire_unsb();
                    }
                },
            );
        }
    }

    // Reads whose pending read barrier this row's write touches (the S3 condition below), by cell, reader row and
    // port. A strong write retires them at the cell's update below, as the barrier gate drops a pending read event
    // at its first toucher (verify_barriers.py:945-946, `_touch`). The touch is this row's own S3, which already
    // refuses the schedule, so a later overwrite the pending read could see as well needs no record of its own
    // (no rule vouches a ScoreboardWar). Only a caller that subtracts an input's own records could miss it, as in
    // the reference.
    let mut sb_touched_reads: Vec<(usize, u32, PortId)> = Vec::new();
    // 5. WAW and WAR checks — EVERY Def access checked against BOTH live_defs and ALL live_reads!
    for def in inst.defs() {
        let di = def.cell.dense_id();
        if di >= MAX_DENSE_CELLS {
            if let Some(ref mut h) = out {
                h.push(Hazard {
                    kind: HazardKind::ControlLegality,
                    prod_pc: None,
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: String::new(),
                    cons_sig: inst.full_sig.clone(),
                    cell: def.cell.to_string(),
                    prod_port: String::new(),
                    cons_port: def.port.role_tag(),
                    observed: di.min(u16::MAX as usize) as u16,
                    required: MAX_DENSE_CELLS as u16,
                    provenance: "cell.bounds".into(),
                    loop_carried: false,
                    detail: "dense cell id exceeds MAX_DENSE_CELLS".into(),
                });
            }
            continue;
        }
        // WAW
        for ld in st.live_defs.get(di) {
            let p_inst = &insts[ld.prod_pc as usize];
            let sb_disjoint = guards_disjoint(
                upred,
                ld.prod_pc,
                ld.guard,
                ld.up_ver,
                ld.pred_rewritten,
                pc,
                inst.guard,
                def.cell,
            );
            let same_pipe_fifo = ld.cover_pipe != CoverPipe::None
                && ld.cover_pipe.same_queue(&p_inst.mnemonic, inst.cover_pipe, &inst.mnemonic);
            if !sb_disjoint && !same_pipe_fifo && (ld.sb_write_mask != 0 || ld.never_barriered || ld.unsb_write) {
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::ScoreboardWaw,
                        prod_pc: Some(ld.prod_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: p_inst.full_sig.clone(),
                        cons_sig: inst.full_sig.clone(),
                        cell: def.cell.to_string(),
                        prod_port: ld.dst_port.dst_role_tag(),
                        cons_port: def.port.role_tag(),
                        observed: ld.elapsed,
                        required: 1,
                        provenance: if ld.never_barriered || ld.unsb_write {
                            "scoreboard.S2_unbarriered"
                        } else {
                            "scoreboard.S2"
                        }
                        .into(),
                        loop_carried: ld.via_back_edge,
                        detail: String::new(),
                    });
                }
            }
            let is_wgmma_cons = matches!(
                inst.mnemonic.as_str(),
                "HGMMA" | "QGMMA" | "BGMMA" | "IGMMA" | "WGMMA"
            );
            let is_tmem_cons = matches!(
                inst.mnemonic.as_str(),
                "UTCHMMA" | "UTCQMMA" | "UTCIMMA" | "UTCOMMA" | "UTCMMA"
            );
            if !sb_disjoint
                && ((ld.needs_wgmma_wait && !is_wgmma_cons)
                    || (ld.needs_tmem_sync && !is_tmem_cons))
            {
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::ScoreboardWaw,
                        prod_pc: Some(ld.prod_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: p_inst.full_sig.clone(),
                        cons_sig: inst.full_sig.clone(),
                        cell: def.cell.to_string(),
                        prod_port: ld.dst_port.dst_role_tag(),
                        cons_port: def.port.role_tag(),
                        observed: ld.elapsed,
                        required: 1,
                        provenance: if ld.needs_wgmma_wait {
                            "warpgroup.W1_unwaited"
                        } else {
                            "tmem.T1_unsynced"
                        }
                        .into(),
                        loop_carried: ld.via_back_edge,
                        detail: "asynchronous MMA accumulator overwritten before completion sync".into(),
                    });
                }
            }
            if matches!(def.cell, CellId::Virtual(_)) || ld.dead_to(inst) {
                continue;
            }
            // As for RAW: a barrier-free producer takes the fixed WAW chain (verify_schedule._w_check's _dep_fl),
            // and one that waits on a write barrier the WAW law alone.
            let fixed_chain = ld.takes_fixed_chain();
            if ld.sb_waw_law && !fixed_chain {
                if let Some(ans) = timing.query_sb_waw(p_inst, inst) {
                    if ld.elapsed < ans.cycles {
                        if let Some(ref mut h) = out {
                            h.push(Hazard {
                                kind: HazardKind::ScoreboardFixedLawWaw,
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: def.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: def.port.role_tag(),
                                observed: ld.elapsed,
                                required: ans.cycles,
                                provenance: prov_tag(ans.provenance),
                                loop_carried: ld.via_back_edge,
                                detail: ans.rule_id.unwrap_or("").into(),
                            });
                        }
                    }
                    continue;
                }
            }
            if fixed_chain {
                let def1_acc = p_inst
                    .defs()
                    .find(|a| a.cell == def.cell && a.port == ld.dst_port)
                    .copied()
                    .unwrap_or(*def);
                let waw_opts = sass_timing_db::TimingQueryOpts::from_policy_with_mode(
                    policy,
                    effective_timing_mode(policy, ld.pinned_route_ok),
                    true,
                    false,
                );
                let waw_opts = sass_timing_db::TimingQueryOpts {
                    walked_loop: in_one_walked_loop(insts, cfg, pc, ld.prod_pc),
                    coverable: def_coverable(p_inst),
                    ..waw_opts
                };
                match floors.waw((ld.prod_pc, p_inst), &def1_acc, (pc, inst), def, !ld.covered_at(pc), waw_opts) {
                    FloorQuery::UnknownRefused => {
                        if let Some(ref mut h) = out {
                            h.push(Hazard {
                                kind: HazardKind::UnknownPairRefused,
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: def.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: def.port.role_tag(),
                                observed: ld.elapsed,
                                required: cell_horizon(horizons, def.cell.dense_id()),
                                provenance: "StrictFailClosed".into(),
                                loop_carried: ld.via_back_edge,
                                detail: String::new(),
                            });
                        }
                    }
                    FloorQuery::Floor(ans) => {
                        if ld.elapsed < ans.cycles {
                            record_route_info(
                                &mut own_routes,
                                HazardKind::FixedWaw,
                                ld.prod_pc,
                                pc,
                                ld.own_route_ok,
                                ld.own_route_all_st15,
                                ld.own_route_has_hop,
                                &ld.own_route_hops,
                            );
                            if let Some(ref mut h) = out {
                                h.push(Hazard {
                                    kind: HazardKind::FixedWaw,
                                    prod_pc: Some(ld.prod_pc),
                                    cons_pc: pc,
                                    cons_addr: inst.addr,
                                    prod_sig: p_inst.full_sig.clone(),
                                    cons_sig: inst.full_sig.clone(),
                                    cell: def.cell.to_string(),
                                    prod_port: ld.dst_port.dst_role_tag(),
                                    cons_port: def.port.role_tag(),
                                    observed: ld.elapsed,
                                    required: ans.cycles,
                                    provenance: prov_tag(ans.provenance),
                                    loop_carried: ld.via_back_edge,
                                    detail: ans.rule_id.unwrap_or("").into(),
                                });
                            }
                        }
                    }
                    FloorQuery::None => {}
                }
            }
        }

        // WAR (against BOTH latest AND all live earlier readers!)
        for lr in st.live_reads.get(di) {
            let r_inst = &insts[lr.reader_pc as usize];
            let sb_disjoint = guards_disjoint(
                upred,
                lr.reader_pc,
                lr.guard,
                lr.up_ver,
                lr.pred_rewritten,
                pc,
                inst.guard,
                def.cell,
            );
            let same_fp64_war_ok =
                lr.cover_pipe == CoverPipe::Fp64 && inst.cover_pipe == CoverPipe::Fp64;
            let lds_sync_exempt =
                !inst.guard.may_skip() && inst.flags.contains(InstFlags::IS_LDS) && lr.sts_synced;
            let active_sb_read = !lds_sync_exempt && lr.has_active_sb();
            if active_sb_read
                && !same_fp64_war_ok
                && !sb_disjoint
                && timing.query_war_elision(r_inst, inst).is_none_or(|d| lr.sb_age < d)
            {
                sb_touched_reads.push((di, lr.reader_pc, lr.src_port));
                if let Some(ref mut h) = out {
                    h.push(Hazard {
                        kind: HazardKind::ScoreboardWar,
                        prod_pc: Some(lr.reader_pc),
                        cons_pc: pc,
                        cons_addr: inst.addr,
                        prod_sig: r_inst.full_sig.clone(),
                        cons_sig: inst.full_sig.clone(),
                        cell: def.cell.to_string(),
                        prod_port: lr.src_port.role_tag_for_kind(def.cell.kind()),
                        cons_port: def.port.role_tag(),
                        observed: lr.sb_age,
                        required: 1,
                        provenance: if lr.never_read_barriered {
                            "scoreboard.S3_unbarriered"
                        } else {
                            "scoreboard.S3"
                        }
                        .into(),
                        loop_carried: lr.via_back_edge,
                        detail: String::new(),
                    });
                }
            } else if !lr.had_sb_read && !matches!(def.cell, CellId::Virtual(_)) {
                // Whatever exempts a reader from S3 exempts it from no floor: the reference asks one of every reader
                // that set no read barrier (verify_schedule.py:1641-1663).
                let use_acc = r_inst
                    .uses()
                    .find(|a| a.cell == def.cell && a.port == lr.src_port)
                    .copied()
                    .unwrap_or(sass_ir::Access {
                        cell: def.cell,
                        port: lr.src_port,
                        kind: AccessKind::Use,
                        flags: AccessFlags::empty(),
                        reuse_slot: None,
                        reuse_flagged: false,
                    });
                let multi_slot_read = r_inst
                    .uses()
                    .filter(|a| a.cell == def.cell && !a.flags.contains(AccessFlags::WHOLE_BANK_READ))
                    .count()
                    > 1;
                // Python's WAR check reads every window clean when it has no floor chain (`chain is None`,
                // verify_schedule.py:1650), so these covers apply only with a mined bundle. An overwriter in the
                // reader's own in-order result queue writes after the reader collected (`_war_covered`, 1284-1288).
                let same_queue = timing.bundle.is_some()
                    && has_stall_walk_cover(lr.cover_pipe)
                    && lr
                        .cover_pipe
                        .same_queue(&r_inst.mnemonic, inst.cover_pipe, &inst.mnemonic);
                let clean = !lr.covered_at(pc) && !same_queue;
                if use_acc.flags.contains(AccessFlags::WGMMA_ASYNC_READ)
                    && r_inst.defs().next().is_some()
                {
                    // Warpgroup MMA register-A async reader also enforces writer order >= reader writeback order (no waw_law).
                    let mut ord_opts = sass_timing_db::TimingQueryOpts::from_policy_with_mode(
                        policy,
                        effective_timing_mode(policy, lr.pinned_route_ok),
                        true,
                        false,
                    );
                    ord_opts.no_waw_law = true;
                    // the loop walk raises this order to the pooled WAW row too (stall_loops.loop_edges' `_order`)
                    ord_opts.walked_loop = in_one_walked_loop(insts, cfg, pc, lr.reader_pc);
                    ord_opts.coverable = read_coverable(r_inst);
                    let ord_q = floors.waw((lr.reader_pc, r_inst), &use_acc, (pc, inst), def, clean, ord_opts);
                    if let FloorQuery::Floor(ans) = ord_q {
                        if lr.elapsed < ans.cycles {
                            let hkind = if lr.latest_for_cell {
                                HazardKind::FixedWar
                            } else {
                                HazardKind::EarlierLateReaderWar
                            };
                            record_route_info(
                                &mut own_routes,
                                hkind,
                                lr.reader_pc,
                                pc,
                                lr.own_route_ok,
                                lr.own_route_all_st15,
                                lr.own_route_has_hop,
                                &lr.own_route_hops,
                            );
                            if let Some(ref mut h) = out {
                                h.push(Hazard {
                                    kind: hkind,
                                    prod_pc: Some(lr.reader_pc),
                                    cons_pc: pc,
                                    cons_addr: inst.addr,
                                    prod_sig: r_inst.full_sig.clone(),
                                    cons_sig: inst.full_sig.clone(),
                                    cell: def.cell.to_string(),
                                    prod_port: lr.src_port.role_tag_for_kind(def.cell.kind()),
                                    cons_port: def.port.role_tag(),
                                    observed: lr.elapsed,
                                    required: ans.cycles,
                                    provenance: "war.async_write_order".into(),
                                    loop_carried: lr.via_back_edge,
                                    detail: String::new(),
                                });
                            }
                        }
                    }
                }
                if lr.latest_for_cell {
                    // V1: a guard read keeps allow_role_fall=true even on a multi-slot reader.
                    let war_opts = sass_timing_db::TimingQueryOpts::from_policy_with_mode(
                        policy,
                        effective_timing_mode(policy, lr.pinned_route_ok),
                        use_acc.port.is_guard() || !multi_slot_read,
                        false,
                    );
                    let war_opts = sass_timing_db::TimingQueryOpts {
                        walked_loop: in_one_walked_loop(insts, cfg, pc, lr.reader_pc),
                        coverable: read_coverable(r_inst),
                        ..war_opts
                    };
                    match floors.war(
                        (lr.reader_pc, r_inst),
                        &use_acc,
                        (pc, inst),
                        def,
                        clean,
                        war_opts,
                    ) {
                        FloorQuery::UnknownRefused => {
                            if let Some(ref mut h) = out {
                                h.push(Hazard {
                                    kind: HazardKind::UnknownPairRefused,
                                    prod_pc: Some(lr.reader_pc),
                                    cons_pc: pc,
                                    cons_addr: inst.addr,
                                    prod_sig: r_inst.full_sig.clone(),
                                    cons_sig: inst.full_sig.clone(),
                                    cell: def.cell.to_string(),
                                    prod_port: lr.src_port.role_tag_for_kind(def.cell.kind()),
                                    cons_port: def.port.role_tag(),
                                    observed: lr.elapsed,
                                    required: cell_horizon(horizons, def.cell.dense_id()),
                                    provenance: "StrictFailClosed".into(),
                                    loop_carried: lr.via_back_edge,
                                    detail: String::new(),
                                });
                            }
                        }
                        FloorQuery::Floor(ans) => {
                            if lr.elapsed < ans.cycles {
                                record_route_info(
                                    &mut own_routes,
                                    HazardKind::FixedWar,
                                    lr.reader_pc,
                                    pc,
                                    lr.own_route_ok,
                                    lr.own_route_all_st15,
                                    lr.own_route_has_hop,
                                    &lr.own_route_hops,
                                );
                                if let Some(ref mut h) = out {
                                    h.push(Hazard {
                                        kind: HazardKind::FixedWar,
                                        prod_pc: Some(lr.reader_pc),
                                        cons_pc: pc,
                                        cons_addr: inst.addr,
                                        prod_sig: r_inst.full_sig.clone(),
                                        cons_sig: inst.full_sig.clone(),
                                        cell: def.cell.to_string(),
                                        prod_port: lr.src_port.role_tag_for_kind(def.cell.kind()),
                                        cons_port: def.port.role_tag(),
                                        observed: lr.elapsed,
                                        required: ans.cycles,
                                        provenance: prov_tag(ans.provenance),
                                        loop_carried: lr.via_back_edge,
                                        detail: ans.rule_id.unwrap_or("").into(),
                                    });
                                }
                            }
                        }
                        FloorQuery::None => {}
                    }
                } else if !lr.src_port.is_guard() && timing.reader_binds_earlier_war(r_inst) {
                    if let Some(ans) = timing.query_earlier_war(r_inst, &use_acc, inst, clean, read_coverable(r_inst)) {
                        if lr.elapsed < ans.cycles {
                            if let Some(ref mut h) = out {
                                h.push(Hazard {
                                    kind: HazardKind::EarlierLateReaderWar,
                                    prod_pc: Some(lr.reader_pc),
                                    cons_pc: pc,
                                    cons_addr: inst.addr,
                                    prod_sig: r_inst.full_sig.clone(),
                                    cons_sig: inst.full_sig.clone(),
                                    cell: def.cell.to_string(),
                                    prod_port: lr.src_port.role_tag_for_kind(def.cell.kind()),
                                    cons_port: def.port.role_tag(),
                                    observed: lr.elapsed,
                                    required: ans.cycles,
                                    provenance: prov_tag(ans.provenance),
                                    loop_carried: lr.via_back_edge,
                                    detail: ans.rule_id.unwrap_or("").into(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. `EXIT` live uniform-register barrier check (no false S4/S5 re-arm check: SB0..5 merge).
    let uniform_exit_arch = matches!(
        timing.arch,
        Arch::Sm100a | Arch::Sm103a | Arch::Sm120a
    );
    if uniform_exit_arch && matches!(inst.flow, FlowKind::Exit) {
        let ur_ranges = (sass_ir::DENSE_UREG_START..sass_ir::DENSE_PRED_START)
            .chain(sass_ir::DENSE_UPRED_START..sass_ir::DENSE_BAR_START);
        for di in ur_ranges {
            for ld in st.live_defs.get(di) {
                if ld.sb_write_mask != 0 || ld.never_barriered || ld.unsb_write {
                    if let Some(ref mut h) = out {
                        let p_inst = &insts[ld.prod_pc as usize];
                        let cell_name = if di < sass_ir::DENSE_PRED_START {
                            format!("UR{}", di - sass_ir::DENSE_UREG_START)
                        } else {
                            format!("UP{}", di - sass_ir::DENSE_UPRED_START)
                        };
                        h.push(Hazard {
                            kind: HazardKind::ExitLiveScoreboard,
                            prod_pc: Some(ld.prod_pc),
                            cons_pc: pc,
                            cons_addr: inst.addr,
                            prod_sig: p_inst.full_sig.clone(),
                            cons_sig: inst.full_sig.clone(),
                            cell: cell_name,
                            prod_port: ld.dst_port.dst_role_tag(),
                            cons_port: String::new(),
                            observed: ld.elapsed,
                            required: 1,
                            provenance: "scoreboard.D135_exit_uniform".into(),
                            loop_carried: ld.via_back_edge,
                            detail: "EXIT reached with uniform scoreboard write still live".into(),
                        });
                    }
                }
            }
        }
    }

    if unresolved_call {
        for (di, defs) in st.live_defs.iter() {
            for ld in defs {
                if ld.sb_write_mask != 0 || ld.never_barriered || ld.unsb_write {
                    if let Some(ref mut h) = out {
                        let p_inst = &insts[ld.prod_pc as usize];
                        h.push(Hazard {
                            kind: HazardKind::ExitLiveScoreboard,
                            prod_pc: Some(ld.prod_pc),
                            cons_pc: pc,
                            cons_addr: inst.addr,
                            prod_sig: p_inst.full_sig.clone(),
                            cons_sig: inst.full_sig.clone(),
                            cell: cell_name_from_dense_id(di),
                            prod_port: ld.dst_port.dst_role_tag(),
                            cons_port: String::new(),
                            observed: ld.elapsed,
                            required: 1,
                            provenance: "barrier.X3.call".into(),
                            loop_carried: ld.via_back_edge,
                            detail: "live scoreboard write across unresolved CALL".into(),
                        });
                    }
                }
            }
        }
        // V11 / S6: live read barriers & pending completion tokens across unresolved CALL.
        for (di, reads) in st.live_reads.iter() {
            for lr in reads {
                if !lr.src_port.is_guard() && lr.has_active_sb() {
                    if let Some(ref mut h) = out {
                        let r_inst = &insts[lr.reader_pc as usize];
                        h.push(Hazard {
                            kind: HazardKind::ExitLiveScoreboard,
                            prod_pc: Some(lr.reader_pc),
                            cons_pc: pc,
                            cons_addr: inst.addr,
                            prod_sig: r_inst.full_sig.clone(),
                            cons_sig: inst.full_sig.clone(),
                            cell: cell_name_from_dense_id(di),
                            prod_port: lr.src_port.role_tag_for_kind(if PREDICATE_CELLS.contains(&di) {
                                sass_ir::RegKind::P
                            } else {
                                sass_ir::RegKind::R
                            }),
                            cons_port: String::new(),
                            observed: lr.elapsed,
                            required: 1,
                            provenance: "barrier.X3.call".into(),
                            loop_carried: lr.via_back_edge,
                            detail: "live scoreboard read across unresolved CALL".into(),
                        });
                    }
                }
            }
        }
        for tok in &st.pending_tokens {
            if let Some(ref mut h) = out {
                let p_inst = &insts[tok.prod_pc as usize];
                h.push(Hazard {
                    kind: HazardKind::ExitLiveScoreboard,
                    prod_pc: Some(tok.prod_pc),
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: p_inst.full_sig.clone(),
                    cons_sig: inst.full_sig.clone(),
                    cell: if tok.sb < 6 {
                        format!("SB{}", tok.sb)
                    } else {
                        tok.kind.label().into()
                    },
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: tok.sb as u16,
                    required: 1,
                    provenance: "barrier.S6".into(),
                    loop_carried: false,
                    detail: if tok.sb >= 6 {
                        format!(
                            "S6 missing-wrtdb: {} token missing before unresolved CALL",
                            tok.kind.label()
                        )
                    } else {
                        format!(
                            "S6 token-unresolved: {} token SB{} pending at unresolved CALL",
                            tok.kind.label(),
                            tok.sb
                        )
                    },
                });
            }
        }
    }

    // An event pending at an unresolved BSYNC refuses unless the CFG is closed
    // and the event is an unread single-writer def (`BsyncUnmetInfo::write_is_unmet`).
    if unresolved_bsync && !inst.guard.is_never() {
        if let Some(ref mut h) = out {
            push_x3_pending(st, insts, pc, timing.arch, Some(bsync_unmet), X3_TRANSFER, "unresolved BSYNC", h);
        }
    }

    // the reference reads every live indirect branch as a transfer its walk does not follow, because the
    // scheduler's callers file no jump-table landings (`unknown_transfers`' `rows`), so an event pending at one this
    // CFG resolved from the ELF refuses as well, with the BSYNC's exemption (`dropx` at a BRX/JMX). An unresolved one
    // is refused outright as OpaqueIndirectBranch.
    let unfollowed_indirect = matches!(inst.flow, FlowKind::IndirectBranch)
        && !inst.guard.is_never()
        && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
        && !cfg.opaque_indirect_pcs.contains(&pc);
    if unfollowed_indirect {
        if let Some(ref mut h) = out {
            push_x3_pending(st, insts, pc, timing.arch, Some(bsync_unmet), X3_TRANSFER, "an indirect branch", h);
        }
    }

    // Unresolved RET (kernel without local CALL caller): mirror X3 + `verify_schedule.py:1712` (`opq_at`).
    // Every pending event refuses, whether or not another row here touches its register: the caller is outside
    // these rows and may read a returned register or overwrite an argument (verify_barriers' `dropx`; the
    // "no other row touches it" exemption is the BSYNC's alone). A RET the reference reads as landing anywhere
    // (`Cfg::landing_ret_pcs`) refuses its register events too, though this CFG returns it to a caller.
    let landing_ret = matches!(inst.flow, FlowKind::Ret) && cfg.landing_ret_pcs.contains(&pc);
    if (unresolved_ret || landing_ret) && !never_exec {
        if let Some(ref mut h) = out {
            push_x3_pending(st, insts, pc, timing.arch, None, X3_TRANSFER, "unresolved RET", h);
        }
    } else if cfg.call_depth_check_at(insts, pc) && !never_exec {
        // X3 call-depth (`verify_barriers._cfg_walk`): a register event pending at a CALL that pushes a ninth return
        // frame, or at a RET that may pop the frames the walk folded away, refuses, after the row's own waits. The
        // call itself does not, and the scheduler drains there.
        if let Some(ref mut h) = out {
            let at = "a call nested deeper than 8 calls";
            push_x3_pending(st, insts, pc, timing.arch, None, "barrier.X3.call-depth", at, h);
        }
    }
    if unresolved_ret && !never_exec {
        for tok in &st.pending_tokens {
            if let Some(ref mut h) = out {
                let p_inst = &insts[tok.prod_pc as usize];
                h.push(Hazard {
                    kind: HazardKind::ExitLiveScoreboard,
                    prod_pc: Some(tok.prod_pc),
                    cons_pc: pc,
                    cons_addr: inst.addr,
                    prod_sig: p_inst.full_sig.clone(),
                    cons_sig: inst.full_sig.clone(),
                    cell: if tok.sb < 6 {
                        format!("SB{}", tok.sb)
                    } else {
                        tok.kind.label().into()
                    },
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: tok.sb as u16,
                    required: 1,
                    provenance: "barrier.S6".into(),
                    loop_carried: false,
                    detail: if tok.sb >= 6 {
                        format!(
                            "S6 missing-wrtdb: {} token missing before unresolved RET",
                            tok.kind.label()
                        )
                    } else {
                        format!(
                            "S6 token-unresolved: {} token SB{} pending at unresolved RET",
                            tok.kind.label(),
                            tok.sb
                        )
                    },
                });
            }
        }
    }
    let is_opaque_call = unresolved_call && !inst.full_sig.contains(".ABS");
    // The reference's stall walk reads every live indirect branch and every RET it reads as landing anywhere as an
    // opaque edge (`stall_paths.jump_edges`: the scheduler's callers file no jump-table landings, and
    // `unknown_transfers`' `rets`), so a fixed-latency window open there meets every reader and writer of its register
    // (verify_schedule.py:1708-1712, `opq_at`), although this CFG follows the ELF's landings or returns the RET to a
    // caller (sm_103a 2467's BRX).
    let opaque_ret = unresolved_ret || landing_ret;
    if (opaque_ret || unresolved_bsync || is_opaque_call || unfollowed_indirect) && !inst.guard.is_never() {
        let (opq_prov, opq_lbl) = if opaque_ret {
            ("opaque_ret", "RET")
        } else if is_opaque_call {
            ("opaque_call", "CALL")
        } else if unfollowed_indirect {
            ("opaque_indirect", "indirect branch")
        } else {
            ("opaque_bsync", "BSYNC")
        };
        if let (Some(targets), Some(ref mut h)) = (opq_targets, &mut out) {
            let ret_stall = Cycles::from(inst.ctrl.stall);
            for (di, defs) in st.live_defs.iter() {
                for ld in defs {
                    let sp = ld.elapsed.saturating_add(ret_stall);
                    let p_inst = &insts[ld.prod_pc as usize];
                    let def_acc = p_inst
                        .defs()
                        .find(|a| a.cell.dense_id() == di && a.port == ld.dst_port)
                        .copied();
                    let Some(def_acc) = def_acc else { continue };
                    if matches!(def_acc.cell, CellId::Virtual(_)) {
                        continue;
                    }
                    let fixed_chain = ld.takes_fixed_chain();
                    if fixed_chain || ld.sb_raw_law {
                        let mut best_raw: Option<(Cycles, sass_ir::Access)> = None;
                        // A pair the timing database refuses to answer for (StrictFailClosed) is a refusal
                        // here too, as it is on a resolved path: no answer is not "no floor".
                        let mut refused_raw: Option<sass_ir::Access> = None;
                        for &(r_pc, ref use_acc) in targets.readers.get(di).into_iter().flatten() {
                            let c_inst = &insts[r_pc as usize];
                            let req_opt = if fixed_chain {
                                // The reference's opaque check asks the ordinary RAW floor (verify_schedule's `opq_at`):
                                // its guard law walks apart, in issue cycles, and follows no unconditional BRX
                                // (guard_law.py), so the window here leaves the law out rather than read it on the
                                // encoded clock (F4), and the other tiers answer as if the law named nothing,
                                // refusal and estimates included. A resolved landing's reader still meets the law on
                                // its own clock.
                                let q_opts = sass_timing_db::TimingQueryOpts {
                                    guard_walk: sass_timing_db::GuardWalk::Unreached,
                                    coverable: def_coverable(p_inst),
                                    ..sass_timing_db::TimingQueryOpts::from_policy_with_mode(
                                        policy,
                                        effective_timing_mode(policy, ld.pinned_route_ok && row_pinned),
                                        true,
                                        false,
                                    )
                                };
                                match floors.raw((ld.prod_pc, p_inst), &def_acc, (r_pc, c_inst), use_acc, !ld.covered_at(pc), q_opts) {
                                    FloorQuery::Floor(ans) => Some(ans.cycles),
                                    FloorQuery::UnknownRefused => {
                                        refused_raw.get_or_insert(*use_acc);
                                        None
                                    }
                                    FloorQuery::None => None,
                                }
                            } else {
                                timing.query_sb_raw(p_inst, &def_acc, c_inst, use_acc).map(|a| a.cycles)
                            };
                            if let Some(req) = req_opt {
                                if sp < req && best_raw.as_ref().is_none_or(|(b, _)| req > *b) {
                                    best_raw = Some((req, *use_acc));
                                }
                            }
                        }
                        if let Some((req, use_acc)) = best_raw {
                            h.push(Hazard {
                                kind: if fixed_chain {
                                    HazardKind::FixedRaw
                                } else {
                                    HazardKind::ScoreboardFixedLawRaw
                                },
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: def_acc.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: use_acc.role_tag(),
                                observed: sp,
                                required: req,
                                provenance: opq_prov.into(),
                                loop_carried: ld.via_back_edge,
                                detail: format!("fixed RAW window open at unresolved {opq_lbl}"),
                            });
                        }
                        if let Some(use_acc) = refused_raw {
                            h.push(Hazard {
                                kind: HazardKind::UnknownPairRefused,
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: def_acc.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: use_acc.role_tag(),
                                observed: sp,
                                required: cell_horizon(horizons, def_acc.cell.dense_id()),
                                provenance: opq_prov.into(),
                                loop_carried: ld.via_back_edge,
                                detail: format!("unknown RAW pair refused at unresolved {opq_lbl}"),
                            });
                        }
                    }
                    if fixed_chain || ld.sb_waw_law {
                        let mut best_waw: Option<(Cycles, sass_ir::Access)> = None;
                        let mut refused_waw: Option<sass_ir::Access> = None;
                        for &(w_pc, ref dst2) in targets.writers.get(di).into_iter().flatten() {
                            let c_inst = &insts[w_pc as usize];
                            let req_opt = if fixed_chain {
                                let waw_opts = sass_timing_db::TimingQueryOpts {
                                    coverable: def_coverable(p_inst),
                                    ..sass_timing_db::TimingQueryOpts::from_policy_with_mode(
                                        policy,
                                        effective_timing_mode(policy, ld.pinned_route_ok && row_pinned),
                                        true,
                                        false,
                                    )
                                };
                                match floors.waw((ld.prod_pc, p_inst), &def_acc, (w_pc, c_inst), dst2, !ld.covered_at(pc), waw_opts) {
                                    FloorQuery::Floor(ans) => Some(ans.cycles),
                                    FloorQuery::UnknownRefused => {
                                        refused_waw.get_or_insert(*dst2);
                                        None
                                    }
                                    FloorQuery::None => None,
                                }
                            } else {
                                timing.query_sb_waw(p_inst, c_inst).map(|a| a.cycles)
                            };
                            if let Some(req) = req_opt {
                                if sp < req && best_waw.as_ref().is_none_or(|(b, _)| req > *b) {
                                    best_waw = Some((req, *dst2));
                                }
                            }
                        }
                        if let Some((req, dst2)) = best_waw {
                            h.push(Hazard {
                                kind: if fixed_chain {
                                    HazardKind::FixedWaw
                                } else {
                                    HazardKind::ScoreboardFixedLawWaw
                                },
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: def_acc.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: dst2.role_tag(),
                                observed: sp,
                                required: req,
                                provenance: opq_prov.into(),
                                loop_carried: ld.via_back_edge,
                                detail: format!("fixed WAW window open at unresolved {opq_lbl}"),
                            });
                        }
                        if let Some(dst2) = refused_waw {
                            h.push(Hazard {
                                kind: HazardKind::UnknownPairRefused,
                                prod_pc: Some(ld.prod_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: p_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: def_acc.cell.to_string(),
                                prod_port: ld.dst_port.dst_role_tag(),
                                cons_port: dst2.role_tag(),
                                observed: sp,
                                required: cell_horizon(horizons, def_acc.cell.dense_id()),
                                provenance: opq_prov.into(),
                                loop_carried: ld.via_back_edge,
                                detail: format!("unknown WAW pair refused at unresolved {opq_lbl}"),
                            });
                        }
                    }
                }
            }
            for (di, reads) in st.live_reads.iter() {
                for lr in reads {
                    if lr.has_active_sb() || lr.had_sb_read {
                        continue;
                    }
                    let sp = lr.elapsed.saturating_add(ret_stall);
                    let r_inst = &insts[lr.reader_pc as usize];
                    let Some(use_acc) = r_inst
                        .uses()
                        .find(|a| a.cell.dense_id() == di && a.port == lr.src_port)
                        .copied()
                    else {
                        continue;
                    };
                    let multi_slot_read = r_inst
                        .uses()
                        .filter(|a| {
                            a.cell == use_acc.cell
                                && !a.flags.contains(AccessFlags::WHOLE_BANK_READ)
                        })
                        .count()
                        > 1;
                    let prod_port_tag = lr.src_port.role_tag_for_kind(use_acc.cell.kind());
                    if lr.latest_for_cell {
                        let mut best_war: Option<(Cycles, sass_ir::Access)> = None;
                        let mut refused_war: Option<sass_ir::Access> = None;
                        for &(w_pc, ref dst2) in targets.writers.get(di).into_iter().flatten() {
                            let c_inst = &insts[w_pc as usize];
                            let war_opts = sass_timing_db::TimingQueryOpts {
                                coverable: read_coverable(r_inst),
                                ..sass_timing_db::TimingQueryOpts::from_policy_with_mode(
                                    policy,
                                    effective_timing_mode(policy, lr.pinned_route_ok && row_pinned),
                                    use_acc.port.is_guard() || !multi_slot_read,
                                    false,
                                )
                            };
                            match floors.war(
                                (lr.reader_pc, r_inst),
                                &use_acc,
                                (w_pc, c_inst),
                                dst2,
                                !lr.covered_at(pc),
                                war_opts,
                            ) {
                                FloorQuery::Floor(ans) => {
                                    if sp < ans.cycles
                                        && best_war.as_ref().is_none_or(|(b, _)| ans.cycles > *b)
                                    {
                                        best_war = Some((ans.cycles, *dst2));
                                    }
                                }
                                FloorQuery::UnknownRefused => {
                                    refused_war.get_or_insert(*dst2);
                                }
                                FloorQuery::None => {}
                            }
                        }
                        if let Some(dst2) = refused_war {
                            h.push(Hazard {
                                kind: HazardKind::UnknownPairRefused,
                                prod_pc: Some(lr.reader_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: r_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: use_acc.cell.to_string(),
                                prod_port: prod_port_tag.clone(),
                                cons_port: dst2.role_tag(),
                                observed: sp,
                                required: cell_horizon(horizons, use_acc.cell.dense_id()),
                                provenance: opq_prov.into(),
                                loop_carried: lr.via_back_edge,
                                detail: format!("unknown WAR pair refused at unresolved {opq_lbl}"),
                            });
                        }
                        if let Some((req, dst2)) = best_war {
                            h.push(Hazard {
                                kind: HazardKind::FixedWar,
                                prod_pc: Some(lr.reader_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: r_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: use_acc.cell.to_string(),
                                prod_port: prod_port_tag,
                                cons_port: dst2.role_tag(),
                                observed: sp,
                                required: req,
                                provenance: opq_prov.into(),
                                loop_carried: lr.via_back_edge,
                                detail: format!("fixed WAR window open at unresolved {opq_lbl}"),
                            });
                        }
                    } else if !lr.src_port.is_guard() && timing.reader_binds_earlier_war(r_inst) {
                        let mut best_earlier: Option<(Cycles, sass_ir::Access)> = None;
                        for &(w_pc, ref dst2) in targets.writers.get(di).into_iter().flatten() {
                            let c_inst = &insts[w_pc as usize];
                            if let Some(ans) =
                                timing.query_earlier_war(r_inst, &use_acc, c_inst, !lr.covered_at(pc), read_coverable(r_inst))
                            {
                                if sp < ans.cycles
                                    && best_earlier.as_ref().is_none_or(|(b, _)| ans.cycles > *b)
                                {
                                    best_earlier = Some((ans.cycles, *dst2));
                                }
                            }
                        }
                        if let Some((req, dst2)) = best_earlier {
                            h.push(Hazard {
                                kind: HazardKind::EarlierLateReaderWar,
                                prod_pc: Some(lr.reader_pc),
                                cons_pc: pc,
                                cons_addr: inst.addr,
                                prod_sig: r_inst.full_sig.clone(),
                                cons_sig: inst.full_sig.clone(),
                                cell: use_acc.cell.to_string(),
                                prod_port: prod_port_tag,
                                cons_port: dst2.role_tag(),
                                observed: sp,
                                required: req,
                                provenance: opq_prov.into(),
                                loop_carried: lr.via_back_edge,
                                detail: format!(
                                    "earlier late-reader WAR window open at unresolved {opq_lbl}"
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    // 7. Update state: set barriers (including CoverPipe / ReadCoverQueue bitmask propagation),
    // record defs & reads, update reuse cache, advance elapsed.
    let mut wb_ev: Option<(u8, SbQueueEv)> = None;
    if inst.ctrl.write_bar < 6 {
        let wb = inst.ctrl.write_bar;
        let bit = 1u8 << wb;
        st.sb_set_age[wb as usize] = 0;
        st.sb_set_exempt[wb as usize] = inst.mnemonic == "USETMAXREG";
        wb_ev = Some((
            wb,
            SbQueueEv {
                pc,
                is_read: false,
                root: inst.mnemonic.clone(),
                is_ldgdepbar: inst.mnemonic == "LDGDEPBAR",
                is_flush: false,
                cover_pipe: inst.cover_pipe,
                is_never: inst.guard.is_never(),
                may_skip: inst.guard.may_skip(),
            },
        ));

        let grants_write_cov = inst.cover_pipe != CoverPipe::None
            && !inst.guard.is_never()
            && !inst.guard.may_skip();
        st.live_defs.mutate_where(
            |d| {
                ((d.unguarded_cover_mask | d.cover_only_mask) & bit) != 0
                    && (!grants_write_cov
                        || !d.cover_pipe.same_queue(
                            &insts[d.prod_pc as usize].mnemonic,
                            inst.cover_pipe,
                            &inst.mnemonic,
                        ))
            },
            |d| {
                let still_covers = grants_write_cov
                    && d.cover_pipe.same_queue(
                        &insts[d.prod_pc as usize].mnemonic,
                        inst.cover_pipe,
                        &inst.mnemonic,
                    );
                if !still_covers {
                    d.unguarded_cover_mask &= !bit;
                    d.cover_only_mask &= !bit;
                }
            },
        );
        let grants_ug_rcov_on_wb = !inst.guard.is_never()
            && !inst.guard.may_skip()
            && matches!(
                inst.read_cover_queue,
                ReadCoverQueue::Fp64 | ReadCoverQueue::Mioq | ReadCoverQueue::Tmemq
            );
        st.live_reads.mutate_where(
            |r| {
                (r.unguarded_rcover_mask & bit) != 0
                    && !(grants_ug_rcov_on_wb
                        && r.read_cover_queue == inst.read_cover_queue
                        && r.has_active_sb())
            },
            |r| {
                if !(grants_ug_rcov_on_wb
                    && r.read_cover_queue == inst.read_cover_queue
                    && r.has_active_sb())
                {
                    r.unguarded_rcover_mask &= !bit;
                }
            },
        );

        if inst.cover_pipe != CoverPipe::None && !inst.guard.is_never() {
            // one in-order queue: a wide XU form covers only its own opcode root (CoverPipe::same_queue)
            let same_q = |d: &LiveDef| {
                d.cover_pipe.same_queue(&insts[d.prod_pc as usize].mnemonic, inst.cover_pipe, &inst.mnemonic)
            };
            let needs_cov = |d: &LiveDef| {
                same_q(d)
                    && (d.sb_write_mask != 0
                        || d.never_barriered
                        || (d.sb_raw_law && !d.had_sb_write))
            };
            st.live_defs.mutate_where(needs_cov, |d| {
                if same_q(&*d) {
                    if d.sb_write_mask == 0 && !d.never_barriered && d.sb_raw_law && !d.had_sb_write {
                        if !inst.guard.may_skip() {
                            d.cover_only_mask |= 1u8 << wb;
                        }
                    } else if d.sb_write_mask != 0 || d.never_barriered {
                        d.sb_write_mask |= 1u8 << wb;
                        d.never_barriered = false;
                    }
                    if !inst.guard.may_skip() {
                        d.unguarded_cover_mask |= 1u8 << wb;
                    }
                    // A guarded setter covers the unbarriered write as an unguarded one does.
                    if d.unsb_write && !d.unsb_covers.contains(&(wb, pc)) {
                        d.unsb_covers.push((wb, pc));
                    }
                }
            });
        }
        if !inst.guard.is_never()
            && match inst.read_cover_queue {
                ReadCoverQueue::Fp64 => !inst.guard.may_skip(),
                ReadCoverQueue::NarrowXu => inst.flags.contains(InstFlags::XU_RCOVER_COVERER),
                ReadCoverQueue::Mioq | ReadCoverQueue::Tmemq => !inst.guard.may_skip(),
                ReadCoverQueue::None => false,
            }
        {
            let is_narrow_xu = inst.read_cover_queue == ReadCoverQueue::NarrowXu;
            let xu_bit_only = is_narrow_xu
                && matches!(
                    timing.arch,
                    Arch::Sm90a | Arch::Sm100a | Arch::Sm120a
                );
            let needs_rcov = |r: &LiveRead| {
                r.read_cover_queue == inst.read_cover_queue
                    && (!is_narrow_xu || r.xu_rcover_reader)
                    && r.has_active_sb()
            };
            st.live_reads.mutate_where(needs_rcov, |r| {
                if r.read_cover_queue == inst.read_cover_queue
                    && (!is_narrow_xu || r.xu_rcover_reader)
                    && r.has_active_sb()
                {
                    if xu_bit_only {
                        r.xu_bit_only_mask |= 1u8 << wb;
                    } else {
                        r.sb_read_mask |= 1u8 << wb;
                        if !inst.guard.may_skip() {
                            r.unguarded_rcover_mask |= 1u8 << wb;
                        }
                    }
                    r.never_read_barriered = false;
                }
            });
        }
    }
    let mut rb_ev: Option<(u8, SbQueueEv)> = None;
    if inst.ctrl.read_bar < 6 {
        let rb = inst.ctrl.read_bar;
        let rbit = 1u8 << rb;
        st.sb_set_age[rb as usize] = 0;
        st.sb_set_exempt[rb as usize] = false;
        rb_ev = Some((
            rb,
            SbQueueEv {
                pc,
                is_read: true,
                root: inst.mnemonic.clone(),
                is_ldgdepbar: false,
                is_flush: inst.mnemonic == "UTMACMDFLUSH",
                cover_pipe: inst.cover_pipe,
                is_never: inst.guard.is_never(),
                may_skip: inst.guard.may_skip(),
            },
        ));

        if rb != inst.ctrl.write_bar {
            st.live_defs.mutate_where(
                |d| ((d.unguarded_cover_mask | d.cover_only_mask) & rbit) != 0,
                |d| {
                    d.unguarded_cover_mask &= !rbit;
                    d.cover_only_mask &= !rbit;
                },
            );
        }
        let grants_ug_rcov_on_rb = !inst.guard.may_skip()
            && (matches!(
                inst.read_cover_queue,
                ReadCoverQueue::Mioq | ReadCoverQueue::Tmemq
            ) || (rb == inst.ctrl.write_bar && inst.read_cover_queue == ReadCoverQueue::Fp64));
        st.live_reads.mutate_where(
            |r| {
                (r.unguarded_rcover_mask & rbit) != 0
                    && !(grants_ug_rcov_on_rb
                        && r.read_cover_queue == inst.read_cover_queue
                        && r.has_active_sb())
            },
            |r| {
                if !(grants_ug_rcov_on_rb
                    && r.read_cover_queue == inst.read_cover_queue
                    && r.has_active_sb())
                {
                    r.unguarded_rcover_mask &= !rbit;
                }
            },
        );

        if matches!(
            inst.read_cover_queue,
            ReadCoverQueue::Mioq | ReadCoverQueue::Tmemq
        ) && !inst.guard.may_skip()
        {
            let needs_rcov = |r: &LiveRead| {
                r.read_cover_queue == inst.read_cover_queue && r.has_active_sb()
            };
            st.live_reads.mutate_where(needs_rcov, |r| {
                if r.read_cover_queue == inst.read_cover_queue && r.has_active_sb() {
                    r.sb_read_mask |= 1u8 << rb;
                    if !inst.guard.may_skip() {
                        r.unguarded_rcover_mask |= 1u8 << rb;
                    }
                    r.never_read_barriered = false;
                }
            });
        }
    }
    // Queue reads BEFORE writes when `read_bar == write_bar` (`_push_read` in `verify_barriers.py`).
    if let (Some((rb, rev)), Some((wb, wev))) = (rb_ev.clone(), wb_ev.clone()) {
        if rb == wb {
            st.scoreboards[rb as usize].push_ev(rev);
            st.scoreboards[wb as usize].push_ev(wev);
        } else {
            st.scoreboards[wb as usize].push_ev(wev);
            st.scoreboards[rb as usize].push_ev(rev);
        }
    } else {
        if let Some((wb, wev)) = wb_ev {
            st.scoreboards[wb as usize].push_ev(wev);
        }
        if let Some((rb, rev)) = rb_ev {
            st.scoreboards[rb as usize].push_ev(rev);
        }
    }

    let strong_write = !inst.guard.may_skip();
    let written_cells: AHashSet<CellId> = inst.defs().map(|d| d.cell).collect();
    let self_rewrites_guard = inst
        .guard
        .cell()
        .is_some_and(|gc| written_cells.contains(&gc));

    if strong_write {
        let is_barriered_lds = inst.flags.contains(InstFlags::IS_LDS) && inst.ctrl.write_bar < 6;
        for &c in &written_cells {
            let di = c.dense_id();
            if di >= MAX_DENSE_CELLS {
                continue;
            }
            st.live_defs.clear_cell(di);
            // A strong write orders a reader of the cell where every path from the reader runs it (the reference's
            // `drop_readers`: `reenter(p, i) is None`). The latest readers it orders become write-ordered, so the next
            // read drops them, and they stay till then for this row's later writes; the earlier readers it orders go
            // now, bar scoreboarded ones.
            let ordered = |lr: &LiveRead| reach.reenter(lr.reader_pc, pc).is_none();
            let mut latest: Vec<u32> = st
                .live_reads
                .get(di)
                .iter()
                .filter(|lr| lr.latest_for_cell && ordered(lr))
                .map(|lr| lr.reader_pc)
                .collect();
            if !latest.is_empty() {
                latest.sort_unstable();
                latest.dedup();
                st.write_ordered.clear_cell(di);
                for row in latest {
                    st.write_ordered.push(di, row);
                }
            }
            st.live_reads.retain_cell(di, |lr| {
                if (is_barriered_lds && lr.sts_synced) || sb_touched_reads.contains(&(di, lr.reader_pc, lr.src_port)) {
                    lr.sb_read_mask = 0;
                    lr.xu_bit_only_mask = 0;
                    lr.never_read_barriered = false;
                }
                lr.has_active_sb() || lr.latest_for_cell || !ordered(lr)
            });
        }
    } else if !inst.guard.is_never() {
        for &c in &written_cells {
            let di = c.dense_id();
            if di >= MAX_DENSE_CELLS {
                continue;
            }
            let guard_valid_for_cell = !matches!(c, CellId::UReg(_) | CellId::UPred(_))
                || matches!(inst.guard.cell(), Some(CellId::UPred(_)));
            if guard_valid_for_cell {
                st.live_defs.retain_cell(di, |d| {
                    let kept = d.pred_rewritten
                        || !d.same_bb
                        || d.guard != inst.guard
                        || d.sb_write_mask != 0
                        || d.never_barriered
                        || d.unsb_write
                        || d.needs_wgmma_wait
                        || d.needs_tmem_sync;
                    // The window this write may leave open is dead to a later row under the same guard.
                    if kept && d.same_bb && !d.shadow_guards.contains(&inst.guard) {
                        d.shadow_guards.push(inst.guard);
                    }
                    kept
                });
            }
        }
    }

    // If this instruction writes any predicate/uniform predicate (regardless of guard),
    // earlier live defs/reads/tokens guarded by that predicate can no longer assume guard disjointness.
    if matches!(inst.flow, FlowKind::Call) {
        for tok in &mut st.pending_tokens {
            tok.pred_rewritten = true;
        }
    }
    let new_affine = if !inst.guard.may_skip() {
        inst.ur_affine.and_then(|(dst, base, imm)| {
            let (eb, ei) = st
                .ur_affine
                .iter()
                .find(|&&(u, _)| u == base)
                .map(|&(_, (b0, o0))| (b0, o0.wrapping_add(imm)))
                .unwrap_or((base, imm));
            (dst != eb).then_some((dst, (eb, ei)))
        })
    } else {
        None
    };
    // ptxas's mbarrier retry block re-checks a failed poll with `@!P PHASECHK P, [A]`; the PHASECHK block below
    // decides the arming on that P, so the predicate-write clear here leaves it alone.
    let phasechk_pred = trusted_phasechk_pred(inst);
    let retry_recheck_pred = match inst.guard {
        Guard::Pred { cell, negated: true, .. } if phasechk_pred == Some(cell) => Some(cell),
        _ => None,
    };
    if unresolved_call {
        st.ur_affine.clear();
        st.live_defs.mutate_where(
            |d| !d.tmem_bar_addrs.is_empty() || d.tmem_trywait_pred.is_some(),
            |d| {
                d.tmem_bar_addrs.clear();
                d.tmem_trywait_pred = None;
            },
        );
    }
    for &c in &written_cells {
        if let CellId::UReg(u) = c {
            st.ur_affine
                .retain(|&(dst, (base, _))| dst != u && base != u);
        }
        if matches!(c, CellId::Reg(_) | CellId::UReg(_)) {
            let matches_addr = |a: &sass_ir::MbarAddr| {
                matches!(c, CellId::Reg(r) if a.r == Some(r))
                    || matches!(c, CellId::UReg(u) if a.ur == Some(u))
            };
            st.live_defs.mutate_where(
                |d| d.tmem_bar_addrs.iter().any(&matches_addr),
                |d| {
                    d.tmem_bar_addrs.retain(|a| !matches_addr(a));
                },
            );
        }
        if matches!(c, CellId::Pred(_) | CellId::UPred(_)) {
            let clears_arming = retry_recheck_pred != Some(c);
            st.live_defs.mutate_where(
                |d| {
                    (clears_arming && d.tmem_trywait_pred.is_some_and(|(p, _)| p == c))
                        || (!d.pred_rewritten && d.guard.cell() == Some(c))
                },
                |d| {
                    if clears_arming && d.tmem_trywait_pred.is_some_and(|(p, _)| p == c) {
                        d.tmem_trywait_pred = None;
                    }
                    if d.guard.cell() == Some(c) {
                        d.pred_rewritten = true;
                    }
                },
            );
            // A rewritten predicate voids every same-guard rule on it (`GuardMasks.preds`).
            st.live_defs.mutate_where(
                |d| d.shadow_guards.iter().any(|g| g.cell() == Some(c)),
                |d| d.shadow_guards.retain(|g| g.cell() != Some(c)),
            );
            st.live_reads.mutate_where(
                |r| !r.pred_rewritten && r.guard.cell() == Some(c),
                |r| {
                    if r.guard.cell() == Some(c) {
                        r.pred_rewritten = true;
                    }
                },
            );
            for tok in &mut st.pending_tokens {
                if tok.guard.cell() == Some(c) {
                    tok.pred_rewritten = true;
                }
            }
        }
    }
    if let Some((dst, val)) = new_affine {
        if let Some(entry) = st.ur_affine.iter_mut().find(|(u, _)| *u == dst) {
            entry.1 = val;
        } else {
            if st.ur_affine.len() >= 16 {
                st.ur_affine.remove(0);
            }
            st.ur_affine.push((dst, val));
        }
    }
    // A PHASECHK, TRYWAIT or plain test_wait, sets its predicate true only once the phase completed, so a poll on that
    // predicate proves the sync. Only an unguarded trusted form (`trusted_phasechk_pred`) arms; any other PHASECHK
    // clears prior poll arming on matching mbarrier addresses (item 31b/31d). The one exception is ptxas's retry
    // re-check `@!P PHASECHK P, [A], Rphase` of a trusted form, which keeps an arming on P where A matches the sync and
    // the re-check repeats the arming test, itself the poll every way into the retry block made last
    // (`repeats_armed_test`): lanes where P is true skip it and keep their proof, and the rest recompute P from the
    // same phase test of the same mbarrier. Every other arming on that P clears here, because the predicate-write
    // clear above left it to this block.
    if is_mbar_phasechk(inst) {
        let chk_raw = inst.mbar_addr.unwrap();
        let chk_norm = resolve_mbar_addr(chk_raw, &st.ur_affine);
        let arm_pred = if !inst.guard.may_skip() {
            phasechk_pred.map(|dest_p| (dest_p, pc))
        } else {
            None
        };
        let new_arming = |d: &LiveDef| {
            let armed_on_retry = retry_recheck_pred.is_some()
                && d.tmem_trywait_pred.map(|(p, _)| p) == retry_recheck_pred;
            if d.needs_tmem_sync
                && (d.tmem_bar_addrs.contains(&chk_raw) || d.tmem_bar_addrs.contains(&chk_norm))
            {
                if armed_on_retry {
                    d.tmem_trywait_pred
                        .filter(|&(_, armed_pc)| repeats_armed_test(insts, cfg, armed_pc, pc))
                } else {
                    arm_pred
                }
            } else if armed_on_retry {
                None
            } else {
                d.tmem_trywait_pred
            }
        };
        st.live_defs.mutate_where(
            |d| new_arming(d) != d.tmem_trywait_pred,
            |d| d.tmem_trywait_pred = new_arming(&*d),
        );
    }

    // S6 token producer tracking (`FENCE.VIEW.ASYNC.S/.T`, dest-less `SYNCS.EXCH/CCTL`, `LDGDEPBAR`).
    if inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER) && !inst.guard.is_never() {
        let tok_kind = if inst.mnemonic == "LDGDEPBAR" {
            Some(TokenKind::Ldgdepbar)
        } else if inst.mnemonic == "FENCE" && inst.full_sig.contains(".S") {
            Some(TokenKind::FenceS)
        } else if inst.mnemonic == "FENCE" && inst.full_sig.contains(".T") {
            Some(TokenKind::FenceT)
        } else if inst.flags.contains(InstFlags::DESTLESS_SYNCS_TOKEN) {
            Some(TokenKind::SyncsDestless)
        } else {
            None
        };
        if let Some(kind) = tok_kind {
            let tok_sb = inst.ctrl.write_bar.min(7);
            if !st
                .pending_tokens
                .iter()
                .any(|t| t.kind == kind && t.sb == tok_sb && t.prod_pc == pc)
            {
                st.pending_tokens.push(PendingToken {
                    kind,
                    sb: tok_sb,
                    prod_pc: pc,
                    guard: inst.guard,
                    pred_rewritten: self_rewrites_guard,
                    init_addr: (kind == TokenKind::SyncsDestless)
                        .then_some(inst.syncs_init_addr)
                        .flatten(),
                    counted_depbar_seen: false,
                });
            }
        }
    }

    let is_sb_prod = matches!(
        inst.latency_class,
        LatencyClass::Scoreboard | LatencyClass::AsyncScoreboard
    );
    let is_wgmma_prod = matches!(
        inst.mnemonic.as_str(),
        "HGMMA" | "QGMMA" | "BGMMA" | "IGMMA" | "WGMMA"
    );
    let is_tmem_prod = matches!(
        inst.mnemonic.as_str(),
        "UTCHMMA" | "UTCQMMA" | "UTCIMMA" | "UTCOMMA" | "UTCMMA"
    );
    let uses_gsb_or_tmem = is_wgmma_prod || is_tmem_prod;
    let is_noop_sb = sb_value_noop(timing.arch, &inst.mnemonic);
    let commits_wgmma_group = is_wgmma_prod
        && !inst.guard.may_skip()
        && inst.flags.contains(InstFlags::WGMMA_COMMITS_GROUP);
    if commits_wgmma_group {
        st.live_defs.mutate_where(
            |d| d.needs_wgmma_wait && d.wgmma_groups_after < 8,
            |d| {
                if d.needs_wgmma_wait && d.wgmma_groups_after < 8 {
                    d.wgmma_groups_after = d.wgmma_groups_after.saturating_add(1).min(8);
                }
            },
        );
    }
    for def in inst.defs() {
        let di = def.cell.dense_id();
        if di >= MAX_DENSE_CELLS {
            continue;
        }
        let sb_w = if inst.ctrl.write_bar < 6 {
            Some(inst.ctrl.write_bar)
        } else {
            None
        };
        let mut wmask = 0u8;
        if let Some(wb) = sb_w {
            wmask = 1u8 << wb;
        }
        // A scoreboard producer with no write barrier: S1/S2 refuse its reader unless the law times it.
        let unbarriered = is_sb_prod && !uses_gsb_or_tmem && !is_noop_sb && sb_w.is_none();
        st.live_defs.push(di, LiveDef {
            prod_pc: pc,
            dst_port: def.port,
            elapsed: 0,
            eff_elapsed: 0,
            latency_class: inst.latency_class,
            cover_pipe: inst.cover_pipe,
            cover_until: 0,
            sb_write_mask: wmask,
            cover_only_mask: 0,
            unguarded_cover_mask: if !inst.guard.may_skip() { wmask } else { 0 },
            had_sb_write: sb_w.is_some() && !is_noop_sb,
            never_barriered: unbarriered && !inst.flags.contains(InstFlags::SB_RAW_LAW),
            unsb_write: unbarriered && inst.flags.contains(InstFlags::SB_RAW_LAW),
            unsb_covers: Vec::new(),
            needs_wgmma_wait: is_wgmma_prod && !inst.guard.is_never(),
            needs_tmem_sync: is_tmem_prod && !inst.guard.is_never(),
            tmem_bar_addrs: Vec::new(),
            tmem_trywait_pred: None,
            wgmma_groups_after: if commits_wgmma_group { 1 } else { 0 },
            sb_raw_law: inst.flags.contains(InstFlags::SB_RAW_LAW),
            sb_waw_law: inst.flags.contains(InstFlags::SB_WAW_LAW),
            guard: inst.guard,
            up_ver: cur_up_ver,
            pred_rewritten: self_rewrites_guard,
            via_back_edge: false,
            own_route_ok: true,
            own_route_all_st15: true,
            own_route_has_hop: false,
            own_route_hops: Vec::new(),
            pinned_route_ok: row_pinned,
            same_bb: true,
            shadow_guards: Vec::new(),
        });
    }
    if matches!(
        inst.flow,
        FlowKind::Branch { .. }
            | FlowKind::Call
            | FlowKind::Ret
            | FlowKind::IndirectBranch
            | FlowKind::Trap
            | FlowKind::Sync
            | FlowKind::CollectiveEnd
    ) {
        st.live_defs.mutate_where(|d| d.same_bb, LiveDef::leave_block);
    } else if inst.flags.contains(InstFlags::FLOW_BREAK) {
        // The reference cuts its same-guard rules after every `ISSUE_FLOOR_BREAKS` row (verify_schedule.py:1680).
        st.live_defs.mutate_where(|d| !d.shadow_guards.is_empty(), |d| d.shadow_guards.clear());
    }

    // Update reuse cache from reads on slots 0..3 BEFORE marking writes stale,
    // so self-overwriting reads (e.g. `IMAD.WIDE R8, ..., R8.reuse`) leave `slot` stale!
    if !inst.ctrl.yield_bit && !inst.flags.contains(InstFlags::IS_DEPBAR) {
        for s in 0..4 {
            st.reuse_slots[s].clear();
        }
    } else if inst.ctrl.yield_bit && !inst.flags.contains(InstFlags::IS_DEPBAR) {
        let mut slot_reads: [Vec<(CellId, bool)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for use_ in inst.uses() {
            if let Some(slot) = use_.reuse_slot {
                let si = slot as usize;
                if si < 4 {
                    let flagged = ((inst.ctrl.reuse_mask >> slot) & 1) != 0;
                    if let Some(existing) = slot_reads[si].iter_mut().find(|(c, _)| *c == use_.cell) {
                        existing.1 |= flagged;
                    } else {
                        slot_reads[si].push((use_.cell, flagged));
                    }
                }
            }
        }
        let can_evict_flagged = !inst.guard.may_skip();
        let can_evict_unflagged = !inst.guard.may_skip() || timing.arch == Arch::Sm103a;
        for si in 0..4 {
            let entries = &slot_reads[si];
            if entries.is_empty() {
                continue;
            }
            for par in 0..=1u8 {
                let par_entries: Vec<(CellId, bool)> = entries
                    .iter()
                    .copied()
                    .filter(|&(c, _)| c.parity() == par)
                    .collect();
                if par_entries.is_empty() {
                    continue;
                }
                let any_flagged = par_entries.iter().any(|&(_, f)| f);
                if any_flagged {
                    let flagged_cells: Vec<CellId> = par_entries
                        .iter()
                        .filter(|&&(_, f)| f)
                        .map(|&(c, _)| c)
                        .collect();
                    if can_evict_flagged {
                        st.reuse_slots[si]
                            .retain(|e| e.cell.parity() != par || flagged_cells.contains(&e.cell));
                        for cell in flagged_cells {
                            if let Some(re) = st.reuse_slots[si].iter_mut().find(|e| e.cell == cell) {
                                re.setter_pc = pc;
                                re.stale = false;
                                re.stale_writer_pc = None;
                            } else {
                                st.reuse_slots[si].push(ReuseEntry {
                                    cell,
                                    setter_pc: pc,
                                    stale: false,
                                    stale_writer_pc: None,
                                });
                            }
                        }
                    } else {
                        for cell in flagged_cells {
                            if !st.reuse_slots[si]
                                .iter()
                                .any(|e| e.cell == cell && e.setter_pc == pc)
                            {
                                st.reuse_slots[si].push(ReuseEntry {
                                    cell,
                                    setter_pc: pc,
                                    stale: false,
                                    stale_writer_pc: None,
                                });
                            }
                        }
                    }
                } else if can_evict_unflagged {
                    // Unflagged read clears only its (slot, register parity) entry; on sm_103a, under a guard too.
                    st.reuse_slots[si].retain(|e| e.cell.parity() != par);
                }
            }
        }
    }

    // Mark reuse entries stale if this instruction writes the cached register!
    for &c in &written_cells {
        for s in 0..4 {
            for re in &mut st.reuse_slots[s] {
                if re.cell == c {
                    re.stale = true;
                    re.stale_writer_pc = Some(pc);
                }
            }
        }
    }

    // Queue reads into `live_reads`.
    let write_bit = if inst.ctrl.write_bar < 6 {
        1u8 << inst.ctrl.write_bar
    } else {
        0
    };
    for use_ in inst.uses() {
        if use_.flags.contains(AccessFlags::WHOLE_BANK_READ) {
            continue; // The read executes at issue.
        }
        let di = use_.cell.dense_id();
        if di >= MAX_DENSE_CELLS {
            continue;
        }
        // `queue_read`: this row is no longer write-ordered, and the latest readers that are leave for good.
        st.write_ordered.retain_cell(di, |row| *row != pc);
        let ordered = st.write_ordered.get(di).to_vec();
        st.live_reads.retain_cell(di, |lr| {
            lr.reader_pc == pc
                || lr.has_active_sb()
                || !(lr.latest_for_cell && ordered.contains(&lr.reader_pc))
        });
        st.live_reads.mutate_cell_where(
            di,
            |r| r.latest_for_cell && r.reader_pc != pc,
            |r| {
                if r.reader_pc != pc {
                    r.latest_for_cell = false;
                }
            },
        );
        let is_async_r = !use_.port.is_guard() && use_.flags.contains(AccessFlags::ASYNC_READ);
        let tracks_read_bar =
            !use_.port.is_guard() && (matches!(use_.cell, CellId::Reg(_)) || is_async_r);
        let mut rmask = if tracks_read_bar && inst.ctrl.read_bar < 6 { 1u8 << inst.ctrl.read_bar } else { 0 };
        if is_async_r || rmask != 0 {
            rmask |= write_bit;
        }
        let mut ug_rcov = rmask;
        if !inst.guard.may_skip() && inst.read_cover_queue != ReadCoverQueue::None {
            ug_rcov |= write_bit;
        }
        st.live_reads.push(di, LiveRead {
            reader_pc: pc,
            src_port: use_.port,
            elapsed: 0,
            sb_age: 0,
            cover_pipe: inst.cover_pipe,
            read_cover_queue: inst.read_cover_queue,
            xu_rcover_reader: inst.flags.contains(InstFlags::XU_RCOVER_READER),
            cover_until: 0,
            sb_read_mask: rmask,
            xu_bit_only_mask: 0,
            unguarded_rcover_mask: ug_rcov,
            // Async operands (including FP64 sources) qualify. Guard predicates keep the stricter rule.
            own_write_mask: if timing.bundle.is_some() && !use_.port.is_guard() { write_bit } else { 0 },
            // Every read, the guard included, skips fixed WAR when its own row sets a legal read barrier, as Python's
            // verify_schedule does (`lr[3] != 7`, which asks the row's barrier, not the operand's). The guard has no
            // scoreboard check of its own either. The hardware evidence is for LSU rows: NVIDIA's cubins overwrite an
            // LSU row's guard predicate one cycle on, under that row's still-set read barrier, in 11,218 to 44,183
            // kernels on each of the eight arches, so it is read at issue. The skip covers every row with a
            // read barrier, as Python's does (no guard-reader class of Rust's own).
            had_sb_read: inst.ctrl.read_bar < 6,
            never_read_barriered: is_async_r && rmask == 0,
            is_async: is_async_r,
            sts_synced: false,
            guard: inst.guard,
            up_ver: cur_up_ver,
            pred_rewritten: self_rewrites_guard,
            via_back_edge: false,
            latest_for_cell: true,
            own_route_ok: true,
            own_route_all_st15: true,
            own_route_has_hop: false,
            own_route_hops: Vec::new(),
            pinned_route_ok: row_pinned,
        });
    }

    st.note_route_row(inst, false, cfg, pc, pinned_stalls);
    // Advance cycles by encoded stall; `eff_step` matches `effective_issue_gap` (`>=2` at `yield == 0`).
    let eff_step = if inst.ctrl.yield_bit {
        inst.ctrl.stall.max(1)
    } else {
        inst.ctrl.stall.max(2)
    };
    st.advance_cycles(inst.ctrl.stall, eff_step, horizons);
}

#[cfg(test)]
mod tests {
    use super::*;
    use sass_ir::{CtrlWord, PipeClass};
    use sass_policy::{PolicyPreset, TimingMode};
    use sass_timing_db::bundle::MinedBundle;

    fn mk_inst(
        idx: u32,
        mn: &str,
        fsig: &str,
        pipe: PipeClass,
        lc: LatencyClass,
        guard: Guard,
        ctrl: CtrlWord,
        flow: FlowKind,
        flags: InstFlags,
        accesses: Vec<sass_ir::Access>,
    ) -> TypedInst {
        TypedInst {
            idx,
            addr: (idx as u64) * 16,
            raw: 0,
            variant_id: 0,
            variant_key: fsig.to_string(),
            mnemonic: mn.to_string(),
            sig_key: fsig.to_string(),
            full_sig: fsig.to_string(),
            pipe,
            latency_class: lc,
            cover_pipe: CoverPipe::None,
            read_cover_queue: ReadCoverQueue::None,
            ctrl,
            guard,
            flow,
            flags,
            accesses,
            rendered_ops_mask: 0,
            branch_target: None,
            jump_abs_target: None,
            conv_bar: None,
            depbar_sb: None,
            depbar_threshold: None,
            depbar_set_mask: 0,
            warpgroup_depbar_threshold: None,
            syncs_init_addr: None,
            mbar_addr: None,
            ur_affine: None,
            mov_literal: None,
            carrier_move: None,
        }
    }

    fn ctrl_s(stall: u8) -> CtrlWord {
        CtrlWord {
            stall,
            yield_bit: true,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        }
    }

    #[test]
    fn commit3_v1_v2_v3_v5_v8_v11_v12_v15_l16_to_l23() {
        let mut db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);

        // V1: dual-use predicate WAR keeps latest_for_cell on BOTH reads and blocks exclusive-role fall.
        let mut bundle_v1 = MinedBundle {
            arch: "sm_100a".into(),
            ..Default::default()
        };
        bundle_v1.strict_war.insert("SEL|ISETP".into(), 7);
        bundle_v1.war_role_falls_def = Some(sass_timing_db::ROLE_DEF.into());
        bundle_v1.war_role_falls.insert("SEL|A1h0|P|ISETP".into(), [7, 2, 30, 10]);
        db.bundle = Some(bundle_v1);
        let p0 = CellId::Pred(0);
        let sel_dual = mk_inst(
            0,
            "SEL",
            "SEL",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Pred { cell: p0, negated: false, uniform: false },
            ctrl_s(2),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![
                sass_ir::Access { cell: p0, port: PortId::Guard, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                sass_ir::Access { cell: p0, port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
            ],
        );
        let isetp_over = mk_inst(
            1,
            "ISETP",
            "ISETP",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![sass_ir::Access { cell: p0, port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let rep_v1 = verify_insts(&db, &[sel_dual, isetp_over], None, &pol, None);
        assert!(
            rep_v1.hazards.iter().any(|h| h.kind == HazardKind::FixedWar && h.required == 7),
            "V1 dual-use WAR must require full strict 7 (no exclusive-role fall): {:?}",
            rep_v1.hazards
        );
        db.bundle = None;

        // V2 self-rewrite: @P0 ISETP P0, ... followed by @!P0 LDG R4 then @P0 IADD3 R5, R4 must NOT skip S1.
        let self_rew = mk_inst(
            0,
            "ISETP",
            "ISETP",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Pred { cell: p0, negated: false, uniform: false },
            ctrl_s(13),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![
                sass_ir::Access { cell: p0, port: PortId::Guard, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                sass_ir::Access { cell: p0, port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
            ],
        );
        let ldg_p0 = mk_inst(
            1,
            "LDG",
            "LDG.E",
            PipeClass::Lsu,
            LatencyClass::Scoreboard,
            Guard::Pred { cell: p0, negated: false, uniform: false },
            CtrlWord { stall: 1, yield_bit: true, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![
                sass_ir::Access { cell: p0, port: PortId::Guard, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                sass_ir::Access { cell: CellId::Reg(4), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
            ],
        );
        // Self-rewrite sets pred_rewritten on self_rew's own def; if another self-rewriting op is LDG:
        let mut ldg_self = ldg_p0;
        ldg_self.accesses.push(sass_ir::Access {
            cell: p0,
            port: PortId::Dst { op: 1, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        });
        let cons_neg = mk_inst(
            2,
            "IADD3",
            "IADD3",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Pred { cell: p0, negated: true, uniform: false },
            ctrl_s(1),
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![sass_ir::Access { cell: CellId::Reg(4), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let rep_v2_self = verify_insts(&db, &[self_rew, ldg_self, cons_neg], None, &pol, None);
        assert!(
            rep_v2_self.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardRaw && h.cell == "R4"),
            "V2 self-rewriting @P0 producer rewrites P0 so @!P0 consumer must see S1: {:?}",
            rep_v2_self.hazards
        );

        // V3: DEPBAR.LE SB0, 1 does NOT retire out-of-order LDGs.
        let ldg0 = mk_inst(
            0,
            "LDG",
            "LDG.E",
            PipeClass::Lsu,
            LatencyClass::Scoreboard,
            Guard::Always,
            CtrlWord { stall: 2, yield_bit: true, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![sass_ir::Access { cell: CellId::Reg(10), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let ldg1 = mk_inst(
            1,
            "LDG",
            "LDG.E",
            PipeClass::Lsu,
            LatencyClass::Scoreboard,
            Guard::Always,
            CtrlWord { stall: 2, yield_bit: true, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![sass_ir::Access { cell: CellId::Reg(11), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let mut dep1 = mk_inst(
            2,
            "DEPBAR",
            "DEPBAR.LE",
            PipeClass::Adu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Barrier,
            InstFlags::IS_DEPBAR,
            vec![],
        );
        dep1.depbar_sb = Some(0);
        dep1.depbar_threshold = Some(1);
        let use_r10 = mk_inst(
            3,
            "IADD3",
            "IADD3",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![sass_ir::Access { cell: CellId::Reg(10), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let rep_v3 = verify_insts(&db, &[ldg0, ldg1, dep1, use_r10], None, &pol, None);
        assert!(
            rep_v3.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardRaw && h.cell == "R10"),
            "V3 DEPBAR.LE SB0, 1 must NOT retire LDG: {:?}",
            rep_v3.hazards
        );

        // V8 / S5 & S6: S5 missing readb + FENCE.VIEW.ASYNC.S past BAR without wait.
        let s5_op = mk_inst(
            0,
            "UTMALDG",
            "UTMALDG.2D",
            PipeClass::Lsu,
            LatencyClass::AsyncScoreboard,
            Guard::Always,
            ctrl_s(2),
            FlowKind::Fallthrough,
            InstFlags::S5_READB_REQUIRED,
            vec![],
        );
        let fence_s = mk_inst(
            1,
            "FENCE",
            "FENCE.VIEW.ASYNC.S",
            PipeClass::Lsu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            CtrlWord { stall: 2, yield_bit: true, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::S6_TOKEN_PRODUCER,
            vec![],
        );
        let bar = mk_inst(
            2,
            "BAR",
            "BAR.SYNC",
            PipeClass::Cbu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![],
        );
        let rep_v8 = verify_insts(&db, &[s5_op, fence_s, bar], None, &pol, None);
        assert!(
            rep_v8.hazards.iter().any(|h| h.provenance == "barrier.S5"),
            "V8 S5 missing-readb must be flagged: {:?}",
            rep_v8.hazards
        );
        assert!(
            rep_v8.hazards.iter().any(|h| h.provenance == "barrier.S6" && h.detail.contains("token-past-bar")),
            "V8 S6 token-past-bar must be flagged: {:?}",
            rep_v8.hazards
        );

        // L16: an unbarriered LDG survives past its cell's window horizon, held there.
        let unbar_ldg = mk_inst(
            0,
            "LDG",
            "LDG.E",
            PipeClass::Lsu,
            LatencyClass::Scoreboard,
            Guard::Always,
            ctrl_s(15),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![sass_ir::Access { cell: CellId::Reg(14), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let mut long_stream = vec![unbar_ldg];
        for k in 1..=6u32 {
            long_stream.push(mk_inst(k, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(15), FlowKind::Fallthrough, InstFlags::empty(), vec![]));
        }
        long_stream.push(mk_inst(
            7,
            "IADD3",
            "IADD3",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![sass_ir::Access { cell: CellId::Reg(14), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        ));
        let rep_l16 = verify_insts(&db, &long_stream, None, &pol, None);
        assert!(
            rep_l16.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardRaw && h.cell == "R14"),
            "L16 unbarriered LDG must survive past its window horizon: {:?}",
            rep_l16.hazards
        );

        // L17: join of unbarriered LDG on arm A and SB0-covered LDS on arm B + WAIT SB0 must keep S1.
        let mut st_a = BlockState::default();
        let mut st_b = BlockState::default();
        let di = CellId::Reg(15).dense_id();
        st_a.live_defs.push(di, LiveDef {
            prod_pc: 0,
            dst_port: PortId::Dst { op: 0, word: 0 },
            elapsed: 1,
            eff_elapsed: 1,
            latency_class: LatencyClass::Scoreboard,
            cover_pipe: CoverPipe::None,
            cover_until: 0,
            sb_write_mask: 0,
            cover_only_mask: 0,
            unguarded_cover_mask: 0,
            had_sb_write: false,
            never_barriered: true,
            unsb_write: false,
            unsb_covers: Vec::new(),
            needs_wgmma_wait: false,
            needs_tmem_sync: false,
            tmem_bar_addrs: Vec::new(),
            tmem_trywait_pred: None,
            wgmma_groups_after: 0,
            sb_raw_law: false,
            sb_waw_law: false,
            guard: Guard::Always,
            up_ver: None,
            pred_rewritten: false,
            via_back_edge: false,
            own_route_ok: true,
            own_route_all_st15: true,
            own_route_has_hop: false,
            own_route_hops: Vec::new(),
            pinned_route_ok: false,
            same_bb: false,
            shadow_guards: Vec::new(),
        });
        st_b.live_defs.push(di, LiveDef {
            prod_pc: 0,
            dst_port: PortId::Dst { op: 0, word: 0 },
            elapsed: 1,
            eff_elapsed: 1,
            latency_class: LatencyClass::Scoreboard,
            cover_pipe: CoverPipe::None,
            cover_until: 0,
            sb_write_mask: 1,
            cover_only_mask: 0,
            unguarded_cover_mask: 0,
            had_sb_write: true,
            never_barriered: false,
            unsb_write: false,
            unsb_covers: Vec::new(),
            needs_wgmma_wait: false,
            needs_tmem_sync: false,
            tmem_bar_addrs: Vec::new(),
            tmem_trywait_pred: None,
            wgmma_groups_after: 0,
            sb_raw_law: false,
            sb_waw_law: false,
            guard: Guard::Always,
            up_ver: None,
            pred_rewritten: false,
            via_back_edge: false,
            own_route_ok: true,
            own_route_all_st15: true,
            own_route_has_hop: false,
            own_route_hops: Vec::new(),
            pinned_route_ok: false,
            same_bb: false,
            shadow_guards: Vec::new(),
        });
        st_a.join_with(&st_b, false, false, &mut []);
        assert!(st_a.live_defs.get(di)[0].never_barriered);
        let dummy_inst = mk_inst(
            1,
            "IADD3",
            "IADD3",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            CtrlWord { stall: 1, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 1, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![sass_ir::Access { cell: CellId::Reg(15), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let dummy_prod = mk_inst(0, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        let dummy_stream = [dummy_prod, dummy_inst];
        let dummy_cfg = Cfg {
            provenance: CfgProvenance::WordsOnly,
            elf_error: None,
            blocks: vec![],
            entries: vec![],
            reachable_from_entry0: vec![],
            block_of_pc: vec![0, 0],
            rpo: vec![],
            back_edges: Default::default(),
            unresolved_branch_pcs: vec![],
            opaque_indirect_pcs: vec![],
            unauth_ret_pcs: vec![],
            deep_call_pcs: vec![],
            landing_ret_pcs: vec![],
            noreturn_trap_pcs: vec![],
            unresolved_bsync_pcs: vec![],
            bsync_pairing_cap: None,
            unresolved_collective_pcs: vec![],
        };
        // L20: empty CFG with non-empty insts refuses cleanly.
        let rep_l20 = verify_with_cfg(&db, &dummy_stream, &dummy_cfg, &pol, None);
        assert!(rep_l20.hazards.iter().any(|h| h.kind == HazardKind::ControlLegality));

        // L17 wait preserves never_barriered:
        let upred = UniformPredAnalysis::analyze(&dummy_stream, &dummy_cfg);
        let mut haz_l17 = Vec::new();
        let ldg_full_drain = LdgFullDrainInfo::build(&dummy_stream, &dummy_cfg);
        let bsync_unmet = BsyncUnmetInfo {
            cfg_is_closed: false,
            has_exit: false,
            cell_has_reader: Vec::new(),
            cell_sole_writer: Vec::new(),
        };
        step_inst(1, &dummy_stream, &db, &upred, &pol, None, &dummy_cfg, &Reach::new(&dummy_stream, &dummy_cfg), &ldg_full_drain, false, false, false, false, false, None, &bsync_unmet, &mut st_a, db.window_horizons(), &FloorMemo::new(&db), Some(&mut haz_l17), None);
        assert!(
            haz_l17.iter().any(|h| h.kind == HazardKind::ScoreboardRaw && h.provenance == "scoreboard.S1_unbarriered"),
            "L17 wait on SB0 must NOT clear never_barriered from unbarriered arm: {:?}",
            haz_l17
        );

        // V12: @!PT consumer with wait_mask=0x1 right after LDG setting SB0 still catches S7 wait<2!
        let ldg_sb0 = mk_inst(
            0,
            "LDG",
            "LDG.E",
            PipeClass::Lsu,
            LatencyClass::Scoreboard,
            Guard::Always,
            CtrlWord { stall: 1, yield_bit: true, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![],
        );
        let never_wait = mk_inst(
            1,
            "NOP",
            "NOP",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Never,
            CtrlWord { stall: 1, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 1, reuse_mask: 0 },
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![],
        );
        let rep_v12 = verify_insts(&db, &[ldg_sb0, never_wait], None, &pol, None);
        assert!(
            rep_v12.hazards.iter().any(|h| h.provenance == "barrier.S7"),
            "V12 @!PT wait must still check S7: {:?}",
            rep_v12.hazards
        );

        // V15: MUFU guard read skipped from EarlierLateReaderWar.
        let mufu_g = mk_inst(
            0,
            "MUFU",
            "MUFU.RCP",
            PipeClass::Xu,
            LatencyClass::Fixed,
            Guard::Pred { cell: p0, negated: false, uniform: false },
            ctrl_s(1),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![sass_ir::Access { cell: p0, port: PortId::Guard, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let iadd_r = mk_inst(
            1,
            "IADD3",
            "IADD3",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![sass_ir::Access { cell: p0, port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let over_p0_late = mk_inst(
            2,
            "ISETP",
            "ISETP",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![sass_ir::Access { cell: p0, port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let rep_v15 = verify_insts(&db, &[mufu_g, iadd_r, over_p0_late], None, &pol, None);
        assert!(
            !rep_v15.hazards.iter().any(|h| h.kind == HazardKind::EarlierLateReaderWar),
            "V15 MUFU guard read must NOT trigger EarlierLateReaderWar: {:?}",
            rep_v15.hazards
        );

        let _ = TimingMode::Conservative;
    }

    // V16: a predicate's defs and its latest read keep the predicate horizon (here 409, past a census figure
    // of 408), but its earlier reads keep the general one (64), as only the latest read is charged a census figure.
    // So 2,000 guard reads of P0 at stall 1 never hold more than 64 reads, and the verifier converges over them.
    #[test]
    fn earlier_predicate_reads_keep_the_general_horizon() {
        // sass-verify has no JSON dependency, so the tables go through a file.
        let sr = std::env::temp_dir().join(format!("sass_verify_census_{}.json", std::process::id()));
        std::fs::write(
            &sr,
            r#"{"branch_guard_war": {"sm_103a": {"guard_law": {"guard": 13, "producers": ["LOP3"], "pairs": {"LOP3.LUT|LDG.E.EF.128": 408}}}}}"#,
        )
        .unwrap();
        let db = TimingDb::load(Arch::Sm103a, None, Some(&sr));
        std::fs::remove_file(&sr).unwrap();
        let db = db.unwrap();
        let horizons = db.window_horizons();
        assert_eq!((horizons.general, horizons.predicate), (64, 409));
        let p0_read = sass_ir::Access {
            cell: CellId::Pred(0),
            port: PortId::Guard,
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let reads: Vec<TypedInst> = (0..2000)
            .map(|i| mk_inst(i, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_read]))
            .collect();
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let cfg = build_cfg(&reads, None);
        let upred = UniformPredAnalysis::analyze(&reads, &cfg);
        let reach = Reach::new(&reads, &cfg);
        let mut st = BlockState::default();
        let p0 = CellId::Pred(0).dense_id();
        let ldg_full_drain = LdgFullDrainInfo::build(&reads, &cfg);
        let bsync_unmet = BsyncUnmetInfo {
            cfg_is_closed: false,
            has_exit: false,
            cell_has_reader: Vec::new(),
            cell_sole_writer: Vec::new(),
        };
        for pc in 0..reads.len() {
            step_inst(pc, &reads, &db, &upred, &pol, None, &cfg, &reach, &ldg_full_drain, false, false, false, false, false, None, &bsync_unmet, &mut st, horizons, &FloorMemo::new(&db), None, None);
            assert!(st.live_reads.get(p0).len() <= 64, "{pc}: {} reads of P0", st.live_reads.get(p0).len());
        }
        assert_eq!(st.live_reads.get(p0).iter().filter(|r| r.latest_for_cell).count(), 1);
        let rep = verify_insts(&db, &reads, None, &pol, None);
        assert!(!rep.hazards.iter().any(|h| h.kind == HazardKind::VerificationUnconverged), "{:?}", rep.hazards);
    }

    #[test]
    fn sb_state_join_at_queue_cap_is_idempotent() {
        let mk_ev = |pc| SbQueueEv {
            pc,
            is_read: false,
            root: "LDG".into(),
            is_ldgdepbar: false,
            is_flush: false,
            cover_pipe: CoverPipe::None,
            is_never: false,
            may_skip: false,
        };
        let mut a = SbState {
            may_be_active: true,
            tainted: false,
            events: (0..SB_QUEUE_MAX as u32).map(mk_ev).collect(),
        };
        let b = SbState {
            may_be_active: true,
            tainted: false,
            events: vec![mk_ev(9999)],
        };
        assert!(a.join_with(&b, false));
        assert!(a.tainted);
        assert_eq!(a.events.len(), SB_QUEUE_MAX);
        assert!(!a.join_with(&b, false));
    }

    #[test]
    fn join_never_barriered_lattice_is_monotonic_and_sound() {
        let di = CellId::Reg(15).dense_id();
        let mk_state = |sb_write_mask: u8, never_barriered: bool| {
            let mut st = BlockState::default();
            st.live_defs.push(
                di,
                LiveDef {
                    prod_pc: 0,
                    dst_port: PortId::Dst { op: 0, word: 0 },
                    elapsed: 1,
                    eff_elapsed: 1,
                    latency_class: LatencyClass::Scoreboard,
                    cover_pipe: CoverPipe::None,
                    cover_until: 0,
                    sb_write_mask,
                    cover_only_mask: 0,
                    unguarded_cover_mask: 0,
                    had_sb_write: sb_write_mask != 0,
                    never_barriered,
                    unsb_write: false,
                    unsb_covers: Vec::new(),
                    needs_wgmma_wait: false,
                    needs_tmem_sync: false,
                    tmem_bar_addrs: Vec::new(),
                    tmem_trywait_pred: None,
                    wgmma_groups_after: 0,
                    sb_raw_law: false,
                    sb_waw_law: false,
                    guard: Guard::Always,
                    up_ver: None,
                    pred_rewritten: false,
                    via_back_edge: false,
                    own_route_ok: true,
                    own_route_all_st15: true,
                    own_route_has_hop: false,
                    own_route_hops: Vec::new(),
                    pinned_route_ok: false,
                    same_bb: false,
                    shadow_guards: Vec::new(),
                },
            );
            st
        };
        let sb0 = mk_state(0b01, false);
        let sb1 = mk_state(0b10, false);
        let unbar = mk_state(0, true);

        let mut joined = sb0.clone();
        assert!(joined.join_with(&sb1, false, false, &mut []));
        let d = &joined.live_defs.get(di)[0];
        assert!(d.never_barriered);
        assert_eq!(d.sb_write_mask, 0);
        // Joining SB0 again must be idempotent (no 3-way oscillation 0b01 -> 0 -> 0b01).
        assert!(!joined.join_with(&sb0, false, false, &mut []));

        // Unbarriered + SB0 must also clear sb_write_mask so a later cover-pipe SB2 sets 0b100 only.
        let mut unbar_first = unbar;
        assert!(!unbar_first.join_with(&sb0, false, false, &mut []));
        let d2 = &unbar_first.live_defs.get(di)[0];
        assert!(d2.never_barriered);
        assert_eq!(d2.sb_write_mask, 0);
    }

    /// A def reaches a join over a fully pinned route of 4 cycles and over a route of 5 cycles with an unpinned
    /// row. The merged def keeps the shortest elapsed and is unpinned, in either join order, so the unpinned
    /// verify mode's floor (7 under mimicry, say) still judges it. The shorter route's flag once won, and the
    /// pinned mode's lower floor (4 under hardware) then accepted the 5-cycle route.
    #[test]
    fn join_of_a_pinned_and_an_unpinned_route_is_unpinned() {
        let di = CellId::Reg(15).dense_id();
        let mk_state = |elapsed: Cycles, pinned_route_ok: bool| {
            let mut st = BlockState::default();
            st.live_defs.push(
                di,
                LiveDef {
                    prod_pc: 0,
                    dst_port: PortId::Dst { op: 0, word: 0 },
                    elapsed,
                    eff_elapsed: elapsed,
                    latency_class: LatencyClass::Fixed,
                    cover_pipe: CoverPipe::None,
                    cover_until: 0,
                    sb_write_mask: 0,
                    cover_only_mask: 0,
                    unguarded_cover_mask: 0,
                    had_sb_write: false,
                    never_barriered: false,
                    unsb_write: false,
                    unsb_covers: Vec::new(),
                    needs_wgmma_wait: false,
                    needs_tmem_sync: false,
                    tmem_bar_addrs: Vec::new(),
                    tmem_trywait_pred: None,
                    wgmma_groups_after: 0,
                    sb_raw_law: false,
                    sb_waw_law: false,
                    guard: Guard::Always,
                    up_ver: None,
                    pred_rewritten: false,
                    via_back_edge: false,
                    own_route_ok: false,
                    own_route_all_st15: false,
                    own_route_has_hop: false,
                    own_route_hops: Vec::new(),
                    pinned_route_ok,
                    same_bb: false,
                    shadow_guards: Vec::new(),
                },
            );
            st
        };
        let (pinned_short, unpinned_long) = (mk_state(4, true), mk_state(5, false));

        let mut joined = pinned_short.clone();
        assert!(joined.join_with(&unpinned_long, false, false, &mut []), "the flag changed, so the fixed point must run again");
        let d = &joined.live_defs.get(di)[0];
        assert_eq!((d.elapsed, d.pinned_route_ok), (4, false));
        assert!(!joined.join_with(&unpinned_long, false, false, &mut []));

        let mut joined = unpinned_long.clone();
        assert!(joined.join_with(&pinned_short, false, false, &mut []));
        let d = &joined.live_defs.get(di)[0];
        assert_eq!((d.elapsed, d.pinned_route_ok), (4, false));

        // two pinned routes stay pinned
        let mut joined = pinned_short.clone();
        joined.join_with(&mk_state(5, true), false, false, &mut []);
        assert!(joined.live_defs.get(di)[0].pinned_route_ok);
    }

    /// Rows for the live-read join tests: `DFMA` reads R3 late, so as an earlier reader it binds the 8-cycle cap
    /// (`earlier_war_floor`); `IADD3` reads or writes R3.
    fn r3_access(kind: AccessKind) -> sass_ir::Access {
        let port = match kind {
            AccessKind::Use => PortId::Src { op: 0, word: 0 },
            AccessKind::Def => PortId::Dst { op: 0, word: 0 },
        };
        sass_ir::Access { cell: CellId::Reg(3), port, kind, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }
    }

    fn r3_late_read(pc: u32, stall: u8) -> TypedInst {
        mk_inst(pc, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, ctrl_s(stall), FlowKind::Fallthrough,
                InstFlags::empty(), vec![r3_access(AccessKind::Use)])
    }

    fn r3_iadd(pc: u32, kind: AccessKind, stall: u8) -> TypedInst {
        mk_inst(pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(stall), FlowKind::Fallthrough,
                InstFlags::empty(), vec![r3_access(kind)])
    }

    fn bra_to(pc: u32, target: u32, conditional: bool) -> TypedInst {
        let (guard, flags) = if conditional {
            (Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK)
        } else {
            (Guard::Always, InstFlags::FLOW_BREAK)
        };
        let mut bra = mk_inst(pc, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_s(1),
                              FlowKind::Branch { conditional }, flags, vec![]);
        bra.branch_target = Some((i64::from(target) - i64::from(pc)) * 16);
        bra
    }

    fn exit_row(pc: u32) -> TypedInst {
        mk_inst(pc, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit,
                InstFlags::FLOW_BREAK, vec![])
    }

    #[test]
    fn a_dealloc_wait_at_a_join_keeps_its_s7_exemption() {
        // The row after a USETMAXREG.DEALLOC waits on its write barrier one cycle later, which S7 exempts. A branch
        // that skips the DEALLOC to that row never set the index, so its path must not take the exemption away.
        let db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let mut dealloc = mk_inst(1, "USETMAXREG", "USETMAXREG.DEALLOC.CTAPOOL", PipeClass::Udp, LatencyClass::BarrierOnly,
                                  Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        dealloc.ctrl.write_bar = 0;
        let mut join = r3_iadd(2, AccessKind::Use, 1);
        join.ctrl.wait_mask = 1;
        let prog = [bra_to(0, 2, true), dealloc, join, exit_row(3)];
        let report = verify_insts(&db, &prog, None, &pol, None);
        let s7: Vec<_> = report.hazards.iter().filter(|h| h.provenance == "barrier.S7").collect();
        assert!(s7.is_empty(), "{s7:?}");
    }

    /// The spacing of every earlier-reader record from row `reader` to row `writer` on R3.
    fn r3_earlier_war(prog: &[TypedInst], reader: u32, writer: u32) -> Vec<(u16, u16)> {
        let db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        r3_earlier_war_in(&db, prog, reader, writer)
    }

    fn r3_earlier_war_in(db: &TimingDb, prog: &[TypedInst], reader: u32, writer: u32) -> Vec<(u16, u16)> {
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        verify_insts(db, prog, None, &pol, None)
            .hazards
            .iter()
            .filter(|h| h.kind == HazardKind::EarlierLateReaderWar && h.prod_pc == Some(reader) && h.cons_pc == writer)
            .map(|h| (h.observed, h.required))
            .collect()
    }

    #[test]
    fn a_join_keeps_both_ports_of_a_reader_and_starts_fresh_for_the_next_cell() {
        // Row 0 reads R3 twice and R4 once. On one arm, row 2 reads both again.
        let mut prog = vec![
            r3_late_read(0, 1), bra_to(1, 3, true), r3_iadd(2, AccessKind::Use, 1),
            r3_iadd(3, AccessKind::Def, 1), exit_row(4),
        ];
        let src = |reg, op| sass_ir::Access {
            cell: CellId::Reg(reg),
            port: PortId::Src { op, word: 0 },
            ..r3_access(AccessKind::Use)
        };
        prog[0].accesses.extend([src(3, 1), src(4, 2)]);
        prog[2].accesses.push(src(4, 1));
        prog[3].accesses.push(sass_ir::Access {
            cell: CellId::Reg(4),
            port: PortId::Dst { op: 1, word: 0 },
            ..r3_access(AccessKind::Def)
        });

        let db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let report = verify_insts(&db, &prog, None, &pol, None);
        let mut ports: Vec<_> = report.hazards.iter()
            .filter(|h| h.kind == HazardKind::EarlierLateReaderWar && h.prod_pc == Some(0) && h.cons_pc == 3)
            .map(|h| (h.cell.as_str(), h.prod_port.as_str(), h.observed, h.required))
            .collect();
        ports.sort_unstable();
        assert_eq!(ports, [("R3", "D0h0", 3, 8), ("R3", "D1h0", 3, 8), ("R4", "D2h0", 3, 8)]);
    }

    /// DFMA 0 is R3's latest reader where the branch is taken and an earlier one where IADD3 2 reads R3 after it. The
    /// reference keeps the two apart (`last_r`, `prior_r`) and asks both floors at row 3, so the earlier one's 3 cycles
    /// are short of its 8. One merged read once kept only the latest reader's floor.
    #[test]
    fn a_reader_latest_on_one_path_and_earlier_on_another_asks_both_floors() {
        let prog = |pad: u8| vec![
            r3_late_read(0, 1), bra_to(1, 3, true), r3_iadd(2, AccessKind::Use, pad), r3_iadd(3, AccessKind::Def, 1), exit_row(4),
        ];
        assert_eq!(r3_earlier_war(&prog(1), 0, 3), vec![(3, 8)]);
        // the earlier path's own spacing is judged, not the taken path's 2 cycles
        assert!(r3_earlier_war(&prog(6), 0, 3).is_empty());
    }

    /// A write orders the late read on one path into a join, and on the other a read makes it an earlier reader, 12
    /// cycles before row 6. The reference suppresses it after the join only where both sides do, so the first path's 5
    /// cycles count.
    #[test]
    fn a_reader_suppressed_on_one_path_and_earlier_on_another_keeps_the_nearer_window() {
        let prog = vec![
            r3_late_read(0, 1), bra_to(1, 4, true), r3_iadd(2, AccessKind::Def, 1), bra_to(3, 5, false),
            r3_iadd(4, AccessKind::Use, 9), r3_iadd(5, AccessKind::Use, 1), r3_iadd(6, AccessKind::Def, 1), exit_row(7),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 6).iter().map(|x| x.0).min(), Some(5));
    }

    /// Every path from the late read runs row 1's write, so the reference no longer asks it a floor. One path into the
    /// join has since read R3 and holds the read no more, but the read stays write-ordered there.
    #[test]
    fn a_reader_suppressed_on_every_path_is_no_earlier_reader_after_the_join() {
        let branch = vec![
            r3_late_read(0, 1), r3_iadd(1, AccessKind::Def, 1), bra_to(2, 4, true), r3_iadd(3, AccessKind::Use, 1),
            r3_iadd(4, AccessKind::Use, 1), r3_iadd(5, AccessKind::Def, 1), exit_row(6),
        ];
        assert!(r3_earlier_war(&branch, 0, 5).is_empty());
    }

    /// Row 2's write orders the late read only on the fall-through path; the taken path never ran it. The reference
    /// keeps a reader write-ordered after a join only where both sides do, so row 3's read makes row 1 an earlier
    /// reader, 3 cycles before row 4 against 8.
    #[test]
    fn a_reader_one_path_never_ran_is_not_write_ordered_after_the_join() {
        let prog = vec![
            bra_to(0, 3, true), r3_late_read(1, 1), r3_iadd(2, AccessKind::Def, 1), r3_iadd(3, AccessKind::Use, 1),
            r3_iadd(4, AccessKind::Def, 1), exit_row(5),
        ];
        assert_eq!(r3_earlier_war(&prog, 1, 4), vec![(3, 8)]);
    }

    /// Row 4 is reached only by row 2's jump. The reference's walk clears its state after the unconditional BRA, so
    /// row 4 starts with nothing write-ordered, and its read makes row 0 an earlier reader, 4 cycles before row 5. A NOP
    /// that nothing reaches between the EXIT and the target changes nothing: the reference walks it with the cleared
    /// state and falls through, though Rust's CFG never visits it.
    #[test]
    fn a_row_reached_only_by_jumps_starts_with_nothing_write_ordered() {
        let prog = vec![
            r3_late_read(0, 1), r3_iadd(1, AccessKind::Def, 1), bra_to(2, 4, false), exit_row(3),
            r3_iadd(4, AccessKind::Use, 1), r3_iadd(5, AccessKind::Def, 1), exit_row(6),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 5), vec![(4, 8)]);
        let nop = mk_inst(4, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                          InstFlags::IS_NOP, vec![]);
        let prog = vec![
            r3_late_read(0, 1), r3_iadd(1, AccessKind::Def, 1), bra_to(2, 5, false), exit_row(3), nop,
            r3_iadd(5, AccessKind::Use, 1), r3_iadd(6, AccessKind::Def, 1), exit_row(7),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 6), vec![(4, 8)]);
    }

    /// LDG 0 reads R3, and a wait on its write barrier covers the read on the taken path only. The fall-through path
    /// reads R3 again, so row 0 reaches the join as a covered latest reader and an uncovered earlier one. The reference
    /// ends the cover at row 5, where a path skips the wait, so row 6 is 5 cycles from the read against 8.
    #[test]
    fn a_cover_on_one_path_does_not_outlive_the_join() {
        let mut ldg = r3_late_read(0, 2);
        (ldg.mnemonic, ldg.sig_key, ldg.full_sig, ldg.pipe) = ("LDG".into(), "LDG".into(), "LDG".into(), PipeClass::Lsu);
        (ldg.ctrl.write_bar, ldg.read_cover_queue) = (0, ReadCoverQueue::Mioq);
        let mut wait = mk_inst(4, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                               InstFlags::IS_NOP, vec![]);
        wait.ctrl.wait_mask = 1;
        let prog = vec![
            ldg, bra_to(1, 4, true), r3_iadd(2, AccessKind::Use, 5), bra_to(3, 5, false), wait, r3_iadd(5, AccessKind::Use, 1),
            r3_iadd(6, AccessKind::Def, 1), exit_row(7),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 6), vec![(5, 8)]);
    }

    /// LDG 0 reads R3, and the wait at row 5 covers the read on the taken path only. Row 3's write does not order row 0,
    /// because the taken path from row 0 skips it (`reenter(0, 3)` is 5), so row 0 reaches row 6 uncovered on the
    /// fall-through path and covered on the taken one, and the join keeps the smaller cover. Row 7's write is asked the
    /// floor. Before the path test, row 3 dropped row 0 and the taken path's cover held for ever.
    #[test]
    fn a_cover_ends_where_a_path_skips_its_wait() {
        let mut ldg = r3_late_read(0, 2);
        (ldg.mnemonic, ldg.sig_key, ldg.full_sig, ldg.pipe) = ("LDG".into(), "LDG".into(), "LDG".into(), PipeClass::Lsu);
        (ldg.ctrl.write_bar, ldg.read_cover_queue) = (0, ReadCoverQueue::Mioq);
        let mut wait = mk_inst(5, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                               InstFlags::IS_NOP, vec![]);
        wait.ctrl.wait_mask = 1;
        let prog = vec![
            ldg, bra_to(1, 5, true), r3_iadd(2, AccessKind::Use, 5), r3_iadd(3, AccessKind::Def, 1), bra_to(4, 6, false), wait,
            r3_iadd(6, AccessKind::Use, 1), r3_iadd(7, AccessKind::Def, 1), exit_row(8),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 7), vec![(5, 8)]);
    }

    /// An out-of-line retry block, as around an mbarrier wait: row 3 branches down to rows 6-7, which jump back up to
    /// the continuation at row 4. The CFG's DFS finds no back edge here, so the cover the wait at row 1 gives LDG 0's
    /// read reached row 4 on both paths. The reference joins every jump to a row at or above its source as a back
    /// edge, which leaves no cover, so row 4's write asks row 0 its earlier-reader floor (row 2 read R3 again).
    #[test]
    fn a_jump_up_to_a_continuation_is_a_back_edge() {
        let mut ldg = r3_late_read(0, 2);
        (ldg.mnemonic, ldg.sig_key, ldg.full_sig, ldg.pipe) = ("LDG".into(), "LDG".into(), "LDG".into(), PipeClass::Lsu);
        (ldg.ctrl.write_bar, ldg.read_cover_queue) = (0, ReadCoverQueue::Mioq);
        let nop = |pc: u32, wait_mask: u8| {
            let mut row = mk_inst(pc, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                                  InstFlags::IS_NOP, vec![]);
            row.ctrl.wait_mask = wait_mask;
            row
        };
        let prog = vec![
            ldg, nop(1, 1), r3_iadd(2, AccessKind::Use, 1), bra_to(3, 6, true), r3_iadd(4, AccessKind::Def, 1), exit_row(5),
            nop(6, 0), bra_to(7, 4, false),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 4), vec![(5, 8)]);
    }

    /// LDG 1 sets SB0 on every path, but row 3, on the fall-through path to the EXIT, sets it again, and the reference
    /// reads the setter in row order: the nearest row above the wait (`last_set`), whatever path reaches it. A path from
    /// row 0 skips row 3, so the wait at row 5 covers nothing, and row 7's write asks row 0 its floor.
    #[test]
    fn a_cover_reads_the_setter_nearest_the_wait_in_row_order() {
        let ldg = |pc: u32, reg: u8, write_bar: u8| {
            let mut row = mk_inst(pc, "LDG", "LDG", PipeClass::Lsu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                                  InstFlags::empty(), vec![sass_ir::Access { cell: CellId::Reg(reg), ..r3_access(AccessKind::Use) }]);
            row.read_cover_queue = ReadCoverQueue::Mioq;
            async_row(row, write_bar)
        };
        let mut reader = ldg(0, 3, 7);
        reader.ctrl = ctrl_s(2);
        let nop = |pc: u32, write_bar: u8, wait_mask: u8| {
            let mut row = mk_inst(pc, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                                  InstFlags::IS_NOP, vec![]);
            (row.ctrl.write_bar, row.ctrl.wait_mask) = (write_bar, wait_mask);
            row
        };
        let prog = vec![
            reader, ldg(1, 5, 0), bra_to(2, 5, true), nop(3, 0, 0), exit_row(4), nop(5, 7, 1), r3_iadd(6, AccessKind::Use, 1),
            r3_iadd(7, AccessKind::Def, 1), exit_row(8),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 7), vec![(6, 8)]);
    }

    /// LDG 0 reads R3 asynchronously and sets SB0, and DEPBAR 1 drains SB0 through its operand, with no wait in its
    /// control word. The reference grants covers only through the control word's wait mask (`extend_covers` on
    /// `watdb`), so the drain leaves row 0's read uncovered, and the next write asks it its earlier-reader floor (the
    /// row before it read R3 again). A wait on SB0 after the drain still covers the read, as the reference's `last_set`
    /// outlives the drain.
    #[test]
    fn a_depbar_drain_retires_a_barrier_without_a_cover() {
        let mut ldg = r3_late_read(0, 2);
        (ldg.mnemonic, ldg.sig_key, ldg.full_sig, ldg.pipe) = ("LDG".into(), "LDG".into(), "LDG".into(), PipeClass::Lsu);
        ldg.read_cover_queue = ReadCoverQueue::Mioq;
        let ldg = async_row(ldg, 0);
        let mut depbar = mk_inst(1, "DEPBAR", "DEPBAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1),
                                 FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        (depbar.depbar_sb, depbar.depbar_set_mask) = (None, 1);
        let mut wait = mk_inst(2, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                               InstFlags::IS_NOP, vec![]);
        wait.ctrl.wait_mask = 1;
        let drain_only = vec![ldg.clone(), depbar.clone(), r3_iadd(2, AccessKind::Use, 1), r3_iadd(3, AccessKind::Def, 1), exit_row(4)];
        assert_eq!(r3_earlier_war(&drain_only, 0, 3), vec![(4, 8)]);
        let drain_then_wait = vec![ldg, depbar, wait, r3_iadd(3, AccessKind::Use, 1), r3_iadd(4, AccessKind::Def, 1), exit_row(5)];
        assert_eq!(r3_earlier_war(&drain_then_wait, 0, 4), vec![]);
    }

    /// A loop: LDG 2 reads R3, NOP 3 sets SB1, and the jump at row 4 goes back to LDG 0, which sets SB1 on the reader's
    /// own queue and marks its window. The wait at row 5 reads the setter as the reference does, the nearest row above
    /// it (row 3), and a NOP is on no read queue (`last_set_rq[b] == crq[p]` fails), so nothing covers the read and
    /// row 7's write asks row 2 its floor, though the row that marked the window was on the reader's queue.
    #[test]
    fn a_cover_needs_the_setter_on_the_windows_own_queue() {
        let ldg = |pc: u32, reg: u8, write_bar: u8| {
            let mut row = mk_inst(pc, "LDG", "LDG", PipeClass::Lsu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                                  InstFlags::empty(), vec![sass_ir::Access { cell: CellId::Reg(reg), ..r3_access(AccessKind::Use) }]);
            row.read_cover_queue = ReadCoverQueue::Mioq;
            async_row(row, write_bar)
        };
        let nop = |pc: u32, write_bar: u8, wait_mask: u8| {
            let mut row = mk_inst(pc, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                                  InstFlags::IS_NOP, vec![]);
            (row.ctrl.write_bar, row.ctrl.wait_mask) = (write_bar, wait_mask);
            row
        };
        let prog = vec![
            ldg(0, 5, 1), bra_to(1, 5, true), ldg(2, 3, 7), nop(3, 1, 0), bra_to(4, 0, false), nop(5, 7, 2),
            r3_iadd(6, AccessKind::Use, 1), r3_iadd(7, AccessKind::Def, 1), exit_row(8),
        ];
        assert_eq!(r3_earlier_war(&prog, 2, 7), vec![(7, 8)]);
    }

    /// A loop: DFMA 2 reads R3, DFMA 3 sets SB1 as its read barrier only, and the jump at row 4 goes back to DFMA 0,
    /// which sets SB1 as its write barrier and marks the read's window. The wait at row 5 reads the setter as the
    /// reference does, the nearest row above it (row 3). An FP64 read is covered through the write-queue clause
    /// (`covered` on `last_set_q`), and a read barrier sets no token there (`set_barriers`), so nothing covers the read
    /// and row 7's write asks row 2 its floor, though row 3 is on the reader's own queue.
    #[test]
    fn a_cover_needs_a_write_queue_setter_to_set_the_barrier_as_a_write_barrier() {
        let dfma = |pc: u32, reg: u8, write_bar: u8, read_bar: u8| {
            let mut row = mk_inst(pc, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                                  InstFlags::empty(), vec![sass_ir::Access { cell: CellId::Reg(reg), ..r3_access(AccessKind::Use) }]);
            row.read_cover_queue = ReadCoverQueue::Fp64;
            row.ctrl.read_bar = read_bar;
            async_row(row, write_bar)
        };
        let mut wait = mk_inst(5, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                               InstFlags::IS_NOP, vec![]);
        wait.ctrl.wait_mask = 2;
        let prog = vec![
            dfma(0, 5, 1, 7), bra_to(1, 5, true), dfma(2, 3, 0, 7), dfma(3, 6, 2, 1), bra_to(4, 0, false), wait,
            r3_iadd(6, AccessKind::Use, 1), r3_iadd(7, AccessKind::Def, 1), exit_row(8),
        ];
        assert_eq!(r3_earlier_war(&prog, 2, 7), vec![(7, 8)]);
    }

    /// f2 (rows 1-2) returns through R20, which row 4 bakes, so ReturnProof proves its RET; f1 (rows 10-11) returns
    /// through no register, so its RET lands anywhere and is opaque. A callee that reaches an opaque row may return from
    /// anywhere, so the reference also returns every live RET, row 2's included, to the row after CALL f1
    /// (`call_edges`). The path from row 3 through CALL f2 can then leave by row 2 to row 14 without running row 6,
    /// so row 6's write does not order row 3's read (`reenter(3, 6)` is 14), row 7 makes it an earlier reader, and row
    /// 8's write asks it its floor. With only the CFG's own return edges, row 6 ordered the read and no floor was asked.
    #[test]
    fn a_callee_that_reaches_an_opaque_row_returns_every_ret_after_its_call() {
        let brk = InstFlags::FLOW_BREAK;
        let cbu = |pc: u32, mn: &str, fsig: &str, flow: FlowKind, accesses: Vec<sass_ir::Access>| {
            mk_inst(pc, mn, fsig, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, brk, accesses)
        };
        let r20 = |kind: AccessKind, port: sass_ir::PortId, reg: u8| sass_ir::Access { cell: CellId::Reg(reg), port, kind, ..r3_access(kind) };
        let src = |word: u8| sass_ir::PortId::Src { op: 0, word };
        let call = |pc: u32, target: u32| {
            let mut row = cbu(pc, "CALL", "CALL.REL.NOINC", FlowKind::Call, vec![]);
            row.branch_target = Some((i64::from(target) - i64::from(pc)) * 16);
            row
        };
        let nop = |pc: u32| {
            mk_inst(pc, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![])
        };
        let mut bake = mk_inst(4, "MOV", "MOV", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                               InstFlags::empty(), vec![r20(AccessKind::Def, sass_ir::PortId::Dst { op: 0, word: 0 }, 20)]);
        bake.mov_literal = Some((20, 6 * 16));
        let prog = vec![
            bra_to(0, 3, false), nop(1),
            cbu(2, "RET", "RET.REL.NODEC", FlowKind::Ret, vec![r20(AccessKind::Use, src(0), 20), r20(AccessKind::Use, src(1), 21)]),
            r3_late_read(3, 1), bake, call(5, 1), r3_iadd(6, AccessKind::Def, 1), r3_iadd(7, AccessKind::Use, 1),
            r3_iadd(8, AccessKind::Def, 1), exit_row(9), nop(10), cbu(11, "RET", "RET.REL.NODEC", FlowKind::Ret, vec![]), nop(12),
            call(13, 10), exit_row(14),
        ];
        assert_eq!(build_cfg(&prog, None).landing_ret_pcs, vec![11], "control: only f1's RET is opaque");
        assert!(!r3_earlier_war(&prog, 3, 8).is_empty());
    }

    /// LDG 2 sets the barrier that row 5 waits on, but the taken branch at row 1 leaves row 0 by a path that skips it
    /// (to the EXIT at row 4). The reference covers a window only through a setter every path from its row runs before
    /// the wait (`runs(p, x, i)`), so row 0's read stays uncovered and row 7's write asks it the floor, although every
    /// path into the wait ran the setter.
    #[test]
    fn a_cover_needs_a_setter_on_every_path_from_the_reader() {
        let ldg = |pc: u32, reg: u8, write_bar: u8| {
            let mut row = mk_inst(pc, "LDG", "LDG", PipeClass::Lsu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                                  InstFlags::empty(), vec![sass_ir::Access { cell: CellId::Reg(reg), ..r3_access(AccessKind::Use) }]);
            row.read_cover_queue = ReadCoverQueue::Mioq;
            async_row(row, write_bar)
        };
        let mut reader = ldg(0, 3, 7);
        reader.ctrl = ctrl_s(2);
        let mut wait = mk_inst(5, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough,
                               InstFlags::IS_NOP, vec![]);
        wait.ctrl.wait_mask = 1;
        let prog = vec![
            reader, bra_to(1, 4, true), ldg(2, 5, 0), bra_to(3, 5, false), exit_row(4), wait, r3_iadd(6, AccessKind::Use, 1),
            r3_iadd(7, AccessKind::Def, 1), exit_row(8),
        ];
        assert_eq!(r3_earlier_war(&prog, 0, 7), vec![(7, 8)]);
    }

    /// `row` as a scoreboarded reader of R3: its read is asynchronous, and it sets write barrier `write_bar` (7: none)
    /// and no read barrier.
    fn async_row(mut row: TypedInst, write_bar: u8) -> TypedInst {
        row.ctrl.write_bar = write_bar;
        for a in &mut row.accesses {
            if a.kind == AccessKind::Use {
                a.flags |= AccessFlags::ASYNC_READ;
            }
        }
        row
    }

    fn fp64_row(pc: u32, kind: AccessKind, write_bar: u8) -> TypedInst {
        let mut row = r3_late_read(pc, 1);
        row.accesses = vec![r3_access(kind)];
        row.cover_pipe = CoverPipe::Fp64;
        async_row(row, write_bar)
    }

    /// Each reader here has its scoreboard live at the write, and S3 exempts the pair: both rows on the FP64 queue, an
    /// LDS after an STS that a BAR.SYNC ordered, and complementary uniform guards. Row 1 or 2 reads R3 again, so each
    /// is an earlier reader, which the reference asks 8 cycles whatever S3 says. With a mined bundle its window to a
    /// writer in the reader's own in-order queue is covered, which asks that earlier reader nothing.
    #[test]
    fn a_reader_exempt_from_s3_is_still_asked_its_war_floor() {
        let s3 = |prog: &[TypedInst]| {
            let db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
            let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
            verify_insts(&db, prog, None, &pol, None).hazards.iter().filter(|h| h.kind == HazardKind::ScoreboardWar).count()
        };

        let fp64 = vec![fp64_row(0, AccessKind::Use, 0), r3_iadd(1, AccessKind::Use, 1), fp64_row(2, AccessKind::Def, 1), exit_row(3)];
        assert_eq!((s3(&fp64), r3_earlier_war(&fp64, 0, 2)), (0, vec![(2, 8)]));

        let mut sts = async_row(r3_late_read(0, 1), 7);
        (sts.mnemonic, sts.sig_key, sts.full_sig) = ("STS".into(), "STS".into(), "STS".into());
        (sts.pipe, sts.flags) = (PipeClass::Lsu, InstFlags::IS_STS);
        let bar = mk_inst(1, "BAR", "BAR.SYNC.DEFER_BLOCKING", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1),
                          FlowKind::Barrier, InstFlags::empty(), vec![]);
        let mut lds = r3_iadd(3, AccessKind::Def, 1);
        (lds.mnemonic, lds.sig_key, lds.full_sig) = ("LDS".into(), "LDS".into(), "LDS".into());
        (lds.pipe, lds.flags, lds.ctrl.write_bar) = (PipeClass::Lsu, InstFlags::IS_LDS, 0);
        let synced = vec![sts, bar, r3_iadd(2, AccessKind::Use, 1), lds, exit_row(4)];
        assert_eq!((s3(&synced), r3_earlier_war(&synced, 0, 3)), (0, vec![(3, 8)]));

        let guard = |negated| Guard::Pred { cell: CellId::UPred(0), negated, uniform: true };
        let mut ldg = async_row(r3_late_read(0, 1), 0);
        (ldg.mnemonic, ldg.sig_key, ldg.full_sig) = ("LDG".into(), "LDG".into(), "LDG".into());
        (ldg.pipe, ldg.guard) = (PipeClass::Lsu, guard(false));
        let mut write = r3_iadd(2, AccessKind::Def, 1);
        write.guard = guard(true);
        let disjoint = vec![ldg, r3_iadd(1, AccessKind::Use, 1), write, exit_row(3)];
        assert_eq!((s3(&disjoint), r3_earlier_war(&disjoint, 0, 2)), (0, vec![(2, 8)]));

        let mut mined = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        mined.bundle = Some(MinedBundle { arch: "sm_100a".into(), ..Default::default() });
        assert!(r3_earlier_war_in(&mined, &fp64, 0, 2).is_empty());
        assert_eq!(r3_earlier_war_in(&mined, &disjoint, 0, 2), vec![(2, 8)]);
    }

    /// A strong write over a register with a pending read retires that read, as the barrier gate drops a pending read
    /// event at its first toucher (verify_barriers.py:945-946). The first overwriter is the S3, and a later writer,
    /// which its own WAW check orders after the first, is not asked again. NVIDIA's block_sum_racy overwrites an STS
    /// source with LDC.64 and then with IMAD.WIDE. A guard-disjoint overwriter touches nothing, so the read stays.
    #[test]
    fn a_pending_read_is_retired_at_its_first_overwriter() {
        let db = TimingDb::load(Arch::Sm120a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let s3_rows = |prog: &[TypedInst]| -> Vec<u32> {
            let rep = verify_insts(&db, prog, None, &pol, None);
            let mut rows: Vec<u32> =
                rep.hazards.iter().filter(|h| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(0)).map(|h| h.cons_pc).collect();
            rows.sort_unstable();
            rows.dedup();
            rows
        };
        let sts = |guard| {
            let mut sts = async_row(r3_late_read(0, 1), 7);
            (sts.mnemonic, sts.sig_key, sts.full_sig) = ("STS".into(), "STS".into(), "STS".into());
            (sts.pipe, sts.flags, sts.guard) = (PipeClass::Lsu, InstFlags::IS_STS, guard);
            sts
        };
        let write = |pc, guard| {
            let mut w = r3_iadd(pc, AccessKind::Def, 1);
            w.guard = guard;
            w
        };
        let up = |negated| Guard::Pred { cell: CellId::UPred(0), negated, uniform: true };

        let strong = [sts(Guard::Always), write(1, Guard::Always), write(2, Guard::Always), exit_row(3)];
        assert_eq!(s3_rows(&strong), vec![1]);
        let disjoint = [sts(up(false)), write(1, up(true)), write(2, Guard::Always), exit_row(3)];
        assert_eq!(s3_rows(&disjoint), vec![2]);

        // The same with a read barrier the STS sets and no writer waits.
        let sts_rb0 = || {
            let mut s = sts(Guard::Always);
            s.ctrl.read_bar = 0;
            s
        };
        assert_eq!(s3_rows(&[sts_rb0(), write(1, Guard::Always), write(2, Guard::Always), exit_row(3)]), vec![1]);
        // A path that skips the first overwriter still carries the read to the second.
        let bypass = [sts_rb0(), bra_to(1, 3, true), write(2, Guard::Always), write(3, Guard::Always), exit_row(4)];
        assert_eq!(s3_rows(&bypass), vec![2, 3]);
    }

    #[test]
    fn decoupled_verify_and_pinned_verify_timing_modes_respect_pins_and_barriers() {
        let dir = std::env::temp_dir().join(format!("sass_verify_pinmode_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let law_p = dir.join("law.json");
        std::fs::write(
            &law_p,
            r#"{"archs":{"sm_120a":{"domains":{"alu":["IADD3"]},"forward":{"same":4,"cross":5,"_prov":{"status":"CONFIRMED"}}}}}"#,
        )
        .unwrap();
        let mut timing = TimingDb::load(Arch::Sm120a, Some(&law_p), None).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut bm = MinedBundle::default();
        bm.arch = "sm_120a".into();
        // Mined mimicry floor is 7 cycles, whereas Hardware silicon forward.same is 4 cycles.
        bm.full_raw.insert("IADD3|R|IADD3".into(), 7);
        bm.full_raw_sampled = Some(["IADD3|R|IADD3".into()].into_iter().collect());
        bm.strict_raw_sampled = Some(Default::default());
        timing.bundle = Some(bm);

        let r0_def = sass_ir::Access {
            cell: CellId::Reg(0),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let r0_use = sass_ir::Access {
            cell: CellId::Reg(0),
            port: PortId::Src { op: 0, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let i0 = mk_inst(
            0,
            "IADD3",
            "IADD3",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            CtrlWord { stall: 4, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![r0_def],
        );
        let i1 = mk_inst(
            1,
            "IADD3",
            "IADD3",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Exit,
            InstFlags::empty(),
            vec![r0_use],
        );
        let prog = [i0, i1];
        let cfg = build_cfg(&prog, None);
        let horizons = timing.window_horizons();

        // Pure NvidiaMimicry refuses stall=4 (requires 7).
        let mim = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let rep_mim = verify_with_cfg_horizons(&timing, &prog, &cfg, &mim, None, horizons);
        assert!(rep_mim.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.required == 7));

        // NvidiaMimicry + pinned_verify_timing_mode=Hardware accepts when row 0 is pinned, refuses when unpinned!
        let mut mix = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        mix.pinned_verify_timing_mode = Some(TimingMode::Hardware);
        let rep_pinned = verify_with_cfg_horizons_and_pins(&timing, &prog, &cfg, &mix, None, horizons, Some(&[true, false]));
        assert!(rep_pinned.hazards.is_empty(), "valid pinned hardware window must pass: {:?}", rep_pinned.hazards);
        let rep_unpinned = verify_with_cfg_horizons_and_pins(&timing, &prog, &cfg, &mix, None, horizons, Some(&[false, true]));
        assert!(rep_unpinned.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.required == 7));

        // Under-stalled pinned window (stall=3 < hardware 4) must STILL be refused!
        let mut bad_prog = prog.clone();
        bad_prog[0].ctrl.stall = 3;
        let rep_bad = verify_with_cfg_horizons_and_pins(&timing, &bad_prog, &cfg, &mix, None, horizons, Some(&[true, false]));
        assert!(rep_bad.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.required == 4));

        // Whole-kernel verify_timing_mode=Hardware also accepts stall=4!
        let mut v_hw = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        v_hw.verify_timing_mode = Some(TimingMode::Hardware);
        let rep_vhw = verify_with_cfg_horizons(&timing, &prog, &cfg, &v_hw, None, horizons);
        assert!(rep_vhw.hazards.is_empty(), "verify_timing_mode=Hardware must accept: {:?}", rep_vhw.hazards);
    }

    #[test]
    fn issue_6071_verifier_items_1_2_3_5_6_8_10_26b_27a_27c() {
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let r0_def = sass_ir::Access {
            cell: CellId::Reg(0),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let r0_use = sass_ir::Access {
            cell: CellId::Reg(0),
            port: PortId::Src { op: 0, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let r0_wgmma_async = sass_ir::Access {
            cell: CellId::Reg(0),
            port: PortId::Src { op: 1, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::WGMMA_ASYNC_READ,
            reuse_slot: None,
            reuse_flagged: false,
        };

        // --- Item 1: WGMMA / TMEM horizon immunity, WGMMA_ASYNC_READ vs acc, and UTCBAR+PHASECHK ---
        let db90 = TimingDb::load(Arch::Sm90a, None, None).unwrap();
        let mut hgmma_prog = vec![mk_inst(
            0,
            "HGMMA",
            "HGMMA.64x64x16.F16",
            PipeClass::Tensor,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_s(15),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![r0_use, r0_def],
        )];
        for pc in 1..25u32 {
            hgmma_prog.push(mk_inst(
                pc,
                "NOP",
                "NOP",
                PipeClass::Unknown,
                LatencyClass::Fixed,
                Guard::Always,
                ctrl_s(15),
                FlowKind::Fallthrough,
                InstFlags::IS_NOP,
                vec![],
            ));
        }
        hgmma_prog.push(mk_inst(
            25,
            "FADD",
            "FADD",
            PipeClass::Fma,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Exit,
            InstFlags::empty(),
            vec![r0_use],
        ));
        let rep_1a = verify_insts(&db90, &hgmma_prog, None, &pol, None);
        assert!(
            rep_1a.hazards.iter().any(|h| h.provenance == "warpgroup.W1_unwaited"),
            "HGMMA accumulator must NOT expire at horizon: {:?}",
            rep_1a.hazards
        );

        let hgmma_to_hgmma_acc = vec![
            hgmma_prog[0].clone(),
            mk_inst(1, "HGMMA", "HGMMA.64x64x16.F16", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_use, r0_def]),
        ];
        let rep_1b_acc = verify_insts(&db90, &hgmma_to_hgmma_acc, None, &pol, None);
        assert!(
            !rep_1b_acc.hazards.iter().any(|h| h.provenance == "warpgroup.W1_unwaited"),
            "HGMMA accumulator chaining must be exempt: {:?}",
            rep_1b_acc.hazards
        );

        let hgmma_to_hgmma_async = vec![
            hgmma_prog[0].clone(),
            mk_inst(1, "HGMMA", "HGMMA.64x64x16.F16", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_wgmma_async]),
        ];
        let rep_1b_async = verify_insts(&db90, &hgmma_to_hgmma_async, None, &pol, None);
        assert!(
            rep_1b_async.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardRaw && h.provenance == "warpgroup.W1_unwaited"),
            "HGMMA WGMMA_ASYNC_READ operand A must require wait: {:?}",
            rep_1b_async.hazards
        );

        let db100 = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let utchmma = mk_inst(0, "UTCHMMA", "UTCHMMA", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![r0_def]);
        let mbar_ur4 = sass_ir::MbarAddr { r: None, ur: Some(4), imm: 0 };
        let mut phasechk = mk_inst(1, "SYNCS", "SYNCS.PHASECHK", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        phasechk.mbar_addr = Some(mbar_ur4);
        let fadd_exit = mk_inst(2, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_use]);
        let rep_1c_bad = verify_insts(&db100, &[utchmma.clone(), phasechk.clone(), fadd_exit.clone()], None, &pol, None);
        assert!(
            rep_1c_bad.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"),
            "SYNCS.PHASECHK without UTCBAR must NOT clear TMEM sync: {:?}",
            rep_1c_bad.program_notes
        );
        // the reference has no TMEM cell and no control word changes the program's commit-and-wait protocol,
        // so an unproven sync is a note about the program, never a hazard, and the scheduler does not refuse on it.
        assert!(
            !rep_1c_bad.hazards.iter().any(|h| h.provenance == "tmem.T1_unsynced"),
            "an unproven TMEM sync must not be a hazard: {:?}",
            rep_1c_bad.hazards
        );
        let mut utcbar = mk_inst(1, "UTCBAR", "UTCBAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        utcbar.mbar_addr = Some(mbar_ur4);
        // item 31: `SYNCS.PHASECHK.TRANS64 P0, [UR4]` is test_wait, which only tests the phase into P0, so with
        // no poll on P0 it clears nothing.
        let p0_def = sass_ir::Access { cell: CellId::Pred(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let mut testwait = mk_inst(2, "SYNCS", "SYNCS.PHASECHK.TRANS64", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_def]);
        testwait.mbar_addr = Some(mbar_ur4);
        let mut fadd_exit3 = fadd_exit.clone();
        fadd_exit3.idx = 3;
        fadd_exit3.addr = 48;
        let rep_1c_testwait = verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), testwait.clone(), fadd_exit3], None, &pol, None);
        assert!(
            rep_1c_testwait.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"),
            "UTCBAR + a one-shot SYNCS.PHASECHK must NOT clear TMEM sync: {:?}",
            rep_1c_testwait.hazards
        );
        // A test_wait spin loop (`@!P0 BRA` back to the PHASECHK) does clear it, as TRYWAIT's does, but not a
        // `BRA.DIV`, whose second condition lets it fall through with P0 false.
        let mut spin = mk_inst(3, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: true, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        spin.branch_target = Some(-16);
        let mut spin_div = spin.clone();
        spin_div.full_sig = "BRA.DIV".into();
        let mut fadd_exit4 = fadd_exit.clone();
        fadd_exit4.idx = 4;
        fadd_exit4.addr = 64;
        let rep_1c_spin_div = verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), testwait.clone(), spin_div, fadd_exit4.clone()], None, &pol, None);
        assert!(
            rep_1c_spin_div.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"),
            "a BRA.DIV poll must NOT clear TMEM sync: {:?}",
            rep_1c_spin_div.hazards
        );
        let rep_1c_spin = verify_insts(&db100, &[utchmma, utcbar, testwait, spin, fadd_exit4], None, &pol, None);
        assert!(
            !rep_1c_spin.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"),
            "UTCBAR + a SYNCS.PHASECHK spin loop must clear TMEM sync: {:?}",
            rep_1c_spin.hazards
        );

        // --- Item 2: LDGDEPBAR requires a CFG-reachable DEPBAR, not an unrelated block's DEPBAR ---
        let mut ldgdep = mk_inst(1, "LDGDEPBAR", "LDGDEPBAR", PipeClass::Lsu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::S6_TOKEN_PRODUCER, vec![]);
        ldgdep.ctrl.write_bar = 0;
        let mut dep0 = mk_inst(4, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::IS_DEPBAR, vec![]);
        dep0.depbar_sb = Some(0);
        dep0.depbar_threshold = Some(0);
        let mut bra_to_3 = mk_inst(0, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        bra_to_3.branch_target = Some(4 * 16);
        let bar = mk_inst(2, "BAR", "BAR.SYNC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Barrier, InstFlags::empty(), vec![]);
        let ex3 = mk_inst(3, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
        let rep_2 = verify_insts(&db100, &[bra_to_3, ldgdep, bar, ex3.clone(), dep0], None, &pol, None);
        assert!(
            rep_2.hazards.iter().any(|h| h.provenance == "barrier.S6" && h.cell == "SB0"),
            "LDGDEPBAR must not borrow unreachable sibling DEPBAR: {:?}",
            rep_2.hazards
        );

        // --- Item 3: opaque CALL.REL enforces fixed-latency floor before call ---
        let mut db_fixed = db100.clone();
        let mut bm = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bm.full_raw.insert("IADD3|R|FADD".into(), 6);
        bm.full_raw.insert("DFMA|R|FADD".into(), 6);
        bm.full_war.insert("DFMA|R|IADD3".into(), 6);
        bm.full_war.insert("MUFU|R|IADD3".into(), 8);
        db_fixed.bundle = Some(bm);
        let iadd_r0 = mk_inst(0, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![r0_def]);
        let call_rel = mk_inst(1, "CALL", "CALL.REL", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, InstFlags::FLOW_BREAK, vec![]);
        let fadd_after = mk_inst(2, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_use]);
        let rep_3_rel = verify_insts(&db_fixed, &[iadd_r0.clone(), call_rel, fadd_after.clone()], None, &pol, None);
        assert!(
            rep_3_rel.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.prod_pc == Some(0) && h.cons_pc == 1),
            "opaque CALL.REL must check fixed raw floor before call: {:?}",
            rep_3_rel.hazards
        );
        let call_abs = mk_inst(1, "CALL", "CALL.ABS", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, InstFlags::FLOW_BREAK, vec![]);
        let rep_3_abs = verify_insts(&db_fixed, &[iadd_r0, call_abs, fadd_after], None, &pol, None);
        assert!(
            !rep_3_abs.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.cons_pc == 1),
            "CALL.ABS must stay ABI-exempt from opaque raw check: {:?}",
            rep_3_abs.hazards
        );

        // --- Item 26b: out-of-range PC in Cfg vectors refuses safely without panicking ---
        let simple = vec![
            mk_inst(0, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            mk_inst(1, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]),
        ];
        let mut bad_cfg = build_cfg(&simple, None);
        bad_cfg.unresolved_collective_pcs.push(999);
        let rep_26b = verify_with_cfg(&db100, &simple, &bad_cfg, &pol, None);
        assert!(
            rep_26b.hazards.iter().any(|h| h.kind == HazardKind::ControlLegality && h.provenance == "cfg.out_of_range_pc"),
            "out-of-range cfg pc must emit cfg.out_of_range_pc instead of panicking: {:?}",
            rep_26b.hazards
        );

        // --- Item 5: guarded cover setter / guarded Fp64 reader do not grant `.covered` ---
        let law_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../timing/law.json");
        let db120_fp64 = TimingDb::load(Arch::Sm120a, Some(&law_path), None).unwrap();
        let db103_fp64 = TimingDb::load(Arch::Sm103a, Some(&law_path), None).unwrap();
        let r1_def_5 = sass_ir::Access { cell: CellId::Reg(1), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let mut dfma_free = mk_inst(0, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::SB_RAW_LAW, vec![r0_def]);
        dfma_free.cover_pipe = CoverPipe::Fp64;
        let mut dfma_cov_g = mk_inst(1, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Scoreboard, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![r1_def_5]);
        dfma_cov_g.ctrl.write_bar = 0;
        dfma_cov_g.cover_pipe = CoverPipe::Fp64;
        let mut nop_wait = mk_inst(2, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        nop_wait.ctrl.wait_mask = 1;
        let mut dfma_cons = mk_inst(3, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_use]);
        dfma_cons.idx = 3;
        let rep_5_raw_g = verify_insts(&db120_fp64, &[dfma_free.clone(), dfma_cov_g.clone(), nop_wait.clone(), dfma_cons.clone()], None, &pol, None);
        assert!(
            rep_5_raw_g.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.prod_pc == Some(0)),
            "guarded setter must NOT cover FixedRaw: {:?}",
            rep_5_raw_g.hazards
        );
        let mut dfma_cov_ug = dfma_cov_g;
        dfma_cov_ug.guard = Guard::Always;
        let rep_5_raw_ug = verify_insts(&db120_fp64, &[dfma_free, dfma_cov_ug, nop_wait.clone(), dfma_cons], None, &pol, None);
        assert!(
            rep_5_raw_ug.hazards.is_empty(),
            "unguarded setter must cover FixedRaw: {:?}",
            rep_5_raw_ug.hazards
        );

        let mut dfma_rd_0 = mk_inst(0, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r0_use]);
        dfma_rd_0.ctrl.read_bar = 0;
        dfma_rd_0.read_cover_queue = ReadCoverQueue::Fp64;
        let mut dfma_rd_cov_g = mk_inst(1, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Scoreboard, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r1_def_5]);
        dfma_rd_cov_g.ctrl.write_bar = 1;
        dfma_rd_cov_g.read_cover_queue = ReadCoverQueue::Fp64;
        let mut nop_w1 = mk_inst(2, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        nop_w1.ctrl.wait_mask = 1 << 1;
        let mut iadd_exit_r0 = mk_inst(3, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_def]);
        iadd_exit_r0.idx = 3;
        let rep_5_war_g = verify_insts(&db103_fp64, &[dfma_rd_0.clone(), dfma_rd_cov_g.clone(), nop_w1.clone(), iadd_exit_r0.clone()], None, &pol, None);
        assert!(
            rep_5_war_g.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(0)),
            "guarded Fp64 reader must NOT cover older active-SB read: {:?}",
            rep_5_war_g.hazards
        );
        let mut dfma_rd_cov_ug = dfma_rd_cov_g;
        dfma_rd_cov_ug.guard = Guard::Always;
        let rep_5_war_ug = verify_insts(&db103_fp64, &[dfma_rd_0, dfma_rd_cov_ug, nop_w1, iadd_exit_r0], None, &pol, None);
        assert!(
            !rep_5_war_ug.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(0)),
            "unguarded Fp64 reader must cover older active-SB read: {:?}",
            rep_5_war_ug.hazards
        );
        nop_wait.idx = 1;
        nop_wait.addr = 16;

        // --- Items 6 & 27a: TRY_ALLOC syncs/KILL refusal, @!PT NOP drain, join mismatch ---
        let mut try_alloc = mk_inst(0, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![]);
        try_alloc.ctrl.write_bar = 0;
        let syncs_nowait = mk_inst(1, "SYNCS", "SYNCS.BAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Sync, InstFlags::empty(), vec![]);
        let rep_6a = verify_insts(&db100, &[try_alloc.clone(), syncs_nowait, ex3.clone()], None, &pol, None);
        assert!(
            rep_6a.hazards.iter().any(|h| h.kind == HazardKind::TryAllocUndrained && h.cons_pc == 1),
            "SYNCS without wait_mask must NOT drain TRY_ALLOC: {:?}",
            rep_6a.hazards
        );
        let kill = mk_inst(1, "KILL", "KILL", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Trap, InstFlags::FLOW_BREAK, vec![]);
        let rep_6_kill = verify_insts(&db100, &[try_alloc.clone(), kill, ex3.clone()], None, &pol, None);
        assert!(
            rep_6_kill.hazards.iter().any(|h| h.kind == HazardKind::TryAllocUndrained && h.cons_pc == 1),
            "KILL without drain must flag TryAllocUndrained: {:?}",
            rep_6_kill.hazards
        );
        let mut never_nop_wait = mk_inst(1, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Never, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        never_nop_wait.ctrl.wait_mask = 1;
        let rep_27a = verify_insts(&db100, &[try_alloc.clone(), never_nop_wait, mk_inst(2, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![])], None, &pol, None);
        assert!(
            rep_27a.hazards.is_empty(),
            "@!PT NOP &req={{0}} must drain TRY_ALLOC (item 27a): {:?}",
            rep_27a.hazards
        );

        let mut ta_bra = mk_inst(0, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        ta_bra.branch_target = Some(3 * 16);
        let mut ta0 = try_alloc.clone();
        ta0.idx = 1;
        ta0.addr = 16;
        let mut ta_jump = mk_inst(2, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, vec![]);
        ta_jump.branch_target = Some(2 * 16);
        let mut ta1 = try_alloc.clone();
        ta1.idx = 3;
        ta1.addr = 48;
        ta1.ctrl.write_bar = 1;
        let mut wait0 = mk_inst(4, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        wait0.ctrl.wait_mask = 1;
        let exit5 = mk_inst(5, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
        let rep_6_join = verify_insts(&db100, &[ta_bra.clone(), ta0.clone(), ta_jump.clone(), ta1.clone(), wait0.clone(), exit5.clone()], None, &pol, None);
        assert!(
            !rep_6_join.hazards.iter().any(|h| h.provenance == "cfg.unresolved_branch"),
            "fixed ta_jump target must not emit cfg.unresolved_branch: {:?}",
            rep_6_join.hazards
        );
        assert!(
            rep_6_join.hazards.iter().any(|h| h.kind == HazardKind::TryAllocUndrained && h.cons_pc == 5),
            "joining different TRY_ALLOC barriers must fail at EXIT PC 5: {:?}",
            rep_6_join.hazards
        );
        let mut ta1_same = ta1.clone();
        ta1_same.ctrl.write_bar = 0;
        let rep_6_join_ok = verify_insts(&db100, &[ta_bra, ta0, ta_jump, ta1_same, wait0, exit5], None, &pol, None);
        assert!(
            !rep_6_join_ok.hazards.iter().any(|h| h.kind == HazardKind::TryAllocUndrained && h.cons_pc == 5),
            "joining matching TRY_ALLOC barriers drained by wait0 must pass: {:?}",
            rep_6_join_ok.hazards
        );

        // --- Item 8: guarded non-.reuse read does NOT evict stale reuse slot ---
        let r2_use_reuse = sass_ir::Access { cell: CellId::Reg(2), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: true };
        let r2_def = sass_ir::Access { cell: CellId::Reg(2), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r4_use_slot0 = sass_ir::Access { cell: CellId::Reg(4), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: false };
        let r2_use_slot0 = sass_ir::Access { cell: CellId::Reg(2), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: false };
        let mut fadd_reuse0 = mk_inst(0, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_use_reuse]);
        fadd_reuse0.ctrl.reuse_mask = 1;
        let reuse_prog = vec![
            fadd_reuse0,
            mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_def]),
            mk_inst(2, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r4_use_slot0]),
            mk_inst(3, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r2_use_slot0]),
        ];
        let rep_8 = verify_insts(&db100, &reuse_prog, None, &pol, None);
        assert!(
            rep_8.hazards.iter().any(|h| h.kind == HazardKind::ReuseCacheStaleWrite),
            "guarded non-reuse read must NOT evict stale reuse slot: {:?}",
            rep_8.hazards
        );

        // --- Items 10 & 27c: bare DEPBAR / DEPBAR.LE strips stale XU coverer ---
        let r0_async_use = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false };
        let mut xu_reader = mk_inst(0, "MUFU", "MUFU.RCP", PipeClass::Xu, LatencyClass::AsyncScoreboard, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::XU_RCOVER_READER, vec![r0_async_use]);
        xu_reader.read_cover_queue = ReadCoverQueue::NarrowXu;
        let mut xu_cov = mk_inst(1, "MUFU", "MUFU.RCP", PipeClass::Xu, LatencyClass::Scoreboard, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::XU_RCOVER_COVERER, vec![]);
        xu_cov.ctrl.write_bar = 0;
        xu_cov.read_cover_queue = ReadCoverQueue::NarrowXu;
        let mut nop_wait2 = nop_wait.clone();
        nop_wait2.idx = 2;
        nop_wait2.addr = 32;
        let mut iadd_exit3 = mk_inst(3, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_def]);
        iadd_exit3.idx = 3;
        iadd_exit3.addr = 48;
        let rep_10_ok = verify_insts(&db100, &[xu_reader.clone(), xu_cov.clone(), nop_wait2.clone(), iadd_exit3], None, &pol, None);
        assert!(
            !rep_10_ok.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar),
            "idle wait after XU_RCOVER_COVERER without intervening DEPBAR must cover XU read: {:?}",
            rep_10_ok.hazards
        );

        let mut bare_dep = mk_inst(2, "DEPBAR", "DEPBAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        bare_dep.depbar_set_mask = 1;
        let mut nop_wait3 = nop_wait.clone();
        nop_wait3.idx = 3;
        nop_wait3.addr = 48;
        let mut iadd_exit4 = mk_inst(4, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_def]);
        iadd_exit4.idx = 4;
        iadd_exit4.addr = 64;
        let rep_10_bare = verify_insts(&db100, &[xu_reader.clone(), xu_cov.clone(), bare_dep, nop_wait3.clone(), iadd_exit4.clone()], None, &pol, None);
        assert!(
            rep_10_bare.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(0)),
            "bare DEPBAR must strip xu_bit_only_mask so idle wait cannot cover XU: {:?}",
            rep_10_bare.hazards
        );
        let mut dep_le = mk_inst(2, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        dep_le.depbar_sb = Some(0);
        dep_le.depbar_threshold = Some(0);
        let rep_10_le = verify_insts(&db100, &[xu_reader, xu_cov, dep_le, nop_wait3, iadd_exit4], None, &pol, None);
        assert!(
            rep_10_le.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(0)),
            "DEPBAR.LE SB0, 0 on sm_100a must strip xu_bit_only_mask: {:?}",
            rep_10_le.hazards
        );

        // --- Item 27c: DEPBAR.LE SB0, 1 drains first LDS {W0} read while preserving second LDS {W0} read ---
        let r1_def = sass_ir::Access { cell: CellId::Reg(1), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r1_use = sass_ir::Access { cell: CellId::Reg(1), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false };
        let mut lds0 = mk_inst(0, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_LDS, vec![r0_async_use]);
        lds0.ctrl.write_bar = 0;
        let mut lds1 = mk_inst(1, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_LDS, vec![r1_use]);
        lds1.ctrl.write_bar = 0;
        let mut dep_le1 = mk_inst(2, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        dep_le1.depbar_sb = Some(0);
        dep_le1.depbar_threshold = Some(1);
        let ov_r0 = mk_inst(3, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_def]);
        let rep_27c_ok = verify_insts(&db100, &[lds0.clone(), lds1.clone(), dep_le1.clone(), ov_r0], None, &pol, None);
        assert!(
            !rep_27c_ok.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar),
            "DEPBAR.LE SB0, 1 must drain first LDS read of R0: {:?}",
            rep_27c_ok.hazards
        );
        let ov_r1 = mk_inst(3, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r1_def]);
        let rep_27c_keep = verify_insts(&db100, &[lds0, lds1, dep_le1, ov_r1], None, &pol, None);
        assert!(
            rep_27c_keep.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.cell == "R1"),
            "DEPBAR.LE SB0, 1 must keep second LDS read of R1 pending: {:?}",
            rep_27c_keep.hazards
        );
    }

    #[test]
    fn commit5_area5_verifier_fixes() {
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let db100 = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let law_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../timing/law.json");
        let db120 = TimingDb::load(Arch::Sm120a, Some(&law_path), None).unwrap();
        let db103 = TimingDb::load(Arch::Sm103a, Some(&law_path), None).unwrap();
        let db90 = TimingDb::load(Arch::Sm90a, None, None).unwrap();

        let r0_def = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r0_use = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let p0_def = sass_ir::Access { cell: CellId::Pred(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let ur4_def = sass_ir::Access { cell: CellId::UReg(4), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let mbar_ur4 = sass_ir::MbarAddr { r: None, ur: Some(4), imm: 0 };
        let mbar_ur8 = sass_ir::MbarAddr { r: None, ur: Some(8), imm: 0 };

        // --- Item 1a: TMEM barrier address matching, register clobber, .TRYWAIT poll branch, and @UP guard ---
        let utch = mk_inst(0, "UTCHMMA", "UTCHMMA", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![r0_def]);
        let mut bar_ur4 = mk_inst(1, "UTCBAR", "UTCBAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        bar_ur4.mbar_addr = Some(mbar_ur4);
        let mut tryw_ur4 = mk_inst(2, "SYNCS", "SYNCS.PHASECHK.TRANS64.TRYWAIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_def]);
        tryw_ur4.mbar_addr = Some(mbar_ur4);
        let mut tryw_ur8 = tryw_ur4.clone();
        tryw_ur8.mbar_addr = Some(mbar_ur8);
        let mut bra_poll_ok = mk_inst(3, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: true, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        bra_poll_ok.branch_target = Some(-16);
        let ldtm4 = mk_inst(4, "LDTM", "LDTM", PipeClass::Lsu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_use]);

        // Mismatched address refuses.
        let mut bra_poll_ur8 = bra_poll_ok.clone();
        let rep_1a_mismatch = verify_insts(&db100, &[utch.clone(), bar_ur4.clone(), tryw_ur8, bra_poll_ur8.clone(), ldtm4.clone()], None, &pol, None);
        assert!(rep_1a_mismatch.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        // Clobbered UR4 between UTCBAR and TRYWAIT refuses.
        let umov_ur4 = mk_inst(2, "UMOV", "UMOV", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![ur4_def]);
        let mut tryw_ur4_3 = tryw_ur4.clone();
        tryw_ur4_3.idx = 3;
        tryw_ur4_3.addr = 48;
        let mut bra_4 = bra_poll_ok.clone();
        bra_4.idx = 4;
        bra_4.addr = 64;
        bra_4.branch_target = Some(-16);
        let mut ldtm5 = ldtm4.clone();
        ldtm5.idx = 5;
        ldtm5.addr = 80;
        let rep_1a_clobber = verify_insts(&db100, &[utch.clone(), bar_ur4.clone(), umov_ur4, tryw_ur4_3, bra_4, ldtm5], None, &pol, None);
        assert!(rep_1a_clobber.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        // Straight-line TRYWAIT without @P0 BRA poll refuses.
        let mut ldtm3 = ldtm4.clone();
        ldtm3.idx = 3;
        ldtm3.addr = 48;
        let rep_1a_straight = verify_insts(&db100, &[utch.clone(), bar_ur4.clone(), tryw_ur4.clone(), ldtm3], None, &pol, None);
        assert!(rep_1a_straight.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        // Wrong polarity @P0 BRA poll (falls through when P0==false!) refuses.
        bra_poll_ur8.guard = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let rep_1a_wrong_pol = verify_insts(&db100, &[utch.clone(), bar_ur4.clone(), tryw_ur4.clone(), bra_poll_ur8, ldtm4.clone()], None, &pol, None);
        assert!(rep_1a_wrong_pol.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        // Correct poll loop @!P0 BRA L_trywait passes.
        let rep_1a_ok = verify_insts(&db100, &[utch.clone(), bar_ur4.clone(), tryw_ur4.clone(), bra_poll_ok.clone(), ldtm4.clone()], None, &pol, None);
        assert!(!rep_1a_ok.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"), "{:?}", rep_1a_ok.hazards);

        // Matching @UP0 elect-one guard on UTCHMMA and UTCBAR passes.
        let up0_guard = Guard::Pred { cell: CellId::UPred(0), negated: false, uniform: true };
        let mut utch_up = utch;
        utch_up.guard = up0_guard;
        let mut bar_up = bar_ur4;
        bar_up.guard = up0_guard;
        let rep_1a_up = verify_insts(&db100, &[utch_up, bar_up, tryw_ur4, bra_poll_ok, ldtm4], None, &pol, None);
        assert!(!rep_1a_up.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"), "{:?}", rep_1a_up.hazards);

        // --- Item 1c: WARPGROUP.DEPBAR.LE gsb0, N age tracking ---
        let r24_def = sass_ir::Access { cell: CellId::Reg(24), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r24_use = sass_ir::Access { cell: CellId::Reg(24), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r100_def = sass_ir::Access { cell: CellId::Reg(100), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r100_use = sass_ir::Access { cell: CellId::Reg(100), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let hg0 = mk_inst(0, "HGMMA", "HGMMA.64x64x16.F16", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::WGMMA_COMMITS_GROUP, vec![r24_def]);
        let hg1 = mk_inst(1, "HGMMA", "HGMMA.64x64x16.F16", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::WGMMA_COMMITS_GROUP, vec![r100_def]);
        let mut wg_le1 = mk_inst(2, "WARPGROUP", "WARPGROUP.DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_WARPGROUP_WAIT, vec![]);
        wg_le1.warpgroup_depbar_threshold = Some(1);
        let fadd24 = mk_inst(3, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r24_use]);
        let rep_1c_g0 = verify_insts(&db90, &[hg0.clone(), hg1.clone(), wg_le1.clone(), fadd24], None, &pol, None);
        assert!(!rep_1c_g0.hazards.iter().any(|h| h.provenance == "warpgroup.W1_unwaited"), "{:?}", rep_1c_g0.hazards);
        let fadd100 = mk_inst(3, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r100_use]);
        let rep_1c_g1 = verify_insts(&db90, &[hg0.clone(), hg1, wg_le1.clone(), fadd100], None, &pol, None);
        assert!(rep_1c_g1.hazards.iter().any(|h| h.provenance == "warpgroup.W1_unwaited"));
        let mut wg_le1_single = wg_le1;
        wg_le1_single.idx = 1;
        wg_le1_single.addr = 16;
        let fadd24_single = mk_inst(2, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r24_use]);
        let rep_1c_single = verify_insts(&db90, &[hg0, wg_le1_single, fadd24_single], None, &pol, None);
        assert!(rep_1c_single.hazards.iter().any(|h| h.provenance == "warpgroup.W1_unwaited"));

        // --- Item 2: All-paths full drain for LDGDEPBAR ---
        let mut ldg = mk_inst(0, "LDGDEPBAR", "LDGDEPBAR", PipeClass::Lsu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::S6_TOKEN_PRODUCER, vec![]);
        ldg.ctrl.write_bar = 0;
        let mut dep_le1 = mk_inst(1, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        dep_le1.depbar_sb = Some(0);
        dep_le1.depbar_threshold = Some(1);
        let bar2 = mk_inst(2, "BAR", "BAR.SYNC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Barrier, InstFlags::empty(), vec![]);
        let mut bra_loop = mk_inst(3, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        bra_loop.branch_target = Some(-48);
        let mut dep_le0 = mk_inst(4, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::IS_DEPBAR, vec![]);
        dep_le0.depbar_sb = Some(0);
        dep_le0.depbar_threshold = Some(0);
        let mut dep_ep_le1 = dep_le0.clone();
        dep_ep_le1.depbar_threshold = Some(1);
        let mut dep_ep_guarded = dep_le0.clone();
        dep_ep_guarded.guard = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        assert!(!verify_insts(&db100, &[ldg.clone(), dep_le1.clone(), bar2.clone(), bra_loop.clone(), dep_le0.clone()], None, &pol, None).hazards.iter().any(|h| h.provenance == "barrier.S6"));
        assert!(verify_insts(&db100, &[ldg.clone(), dep_le1.clone(), bar2.clone(), bra_loop.clone(), dep_ep_le1], None, &pol, None).hazards.iter().any(|h| h.provenance == "barrier.S6"));
        assert!(verify_insts(&db100, &[ldg.clone(), dep_le1.clone(), bar2.clone(), bra_loop.clone(), dep_ep_guarded], None, &pol, None).hazards.iter().any(|h| h.provenance == "barrier.S6"));

        // Infinite loop arm without DEPBAR alongside a draining arm after LDGDEPBAR (`reach_some == true`, `reach_all == false`) must refuse.
        let mut ldg_fork = ldg;
        let mut fork_to_drain = mk_inst(1, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        fork_to_drain.branch_target = Some(3 * 16);
        let mut bar_i = bar2.clone();
        bar_i.idx = 2;
        bar_i.addr = 32;
        let mut inf_b = mk_inst(3, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, vec![]);
        inf_b.branch_target = Some(-16);
        let mut ldg_d = dep_le0.clone();
        ldg_d.idx = 4;
        ldg_d.addr = 64;
        assert!(verify_insts(&db100, &[ldg_fork.clone(), fork_to_drain, bar_i, inf_b, ldg_d], None, &pol, None).hazards.iter().any(|h| h.provenance == "barrier.S6"));
        ldg_fork.idx = 0;
        let mut fork1 = mk_inst(1, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        fork1.branch_target = Some(3 * 16);
        let mut dep4 = dep_le0.clone();
        dep4.idx = 4;
        dep4.addr = 64;
        let rep_sib = verify_insts(&db100, &[ldg_fork, fork1, bar2, mk_inst(3, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]), dep4], None, &pol, None);
        assert!(rep_sib.hazards.iter().any(|h| h.provenance == "barrier.S6"));

        // --- Item 3: Guard WAR at opaque CALL.REL ---
        let mut db_war = db100.clone();
        let mut bm = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bm.full_war.insert("IADD3|P.G|ISETP".into(), 6);
        db_war.bundle = Some(bm);
        let isetp_p0 = mk_inst(0, "ISETP", "ISETP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_def]);
        let p0_g = sass_ir::Access { cell: CellId::Pred(0), port: PortId::Guard, kind: AccessKind::Use, flags: AccessFlags::PRED_DATA, reuse_slot: None, reuse_flagged: false };
        let iadd_gp0 = mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_g]);
        let call_r = mk_inst(2, "CALL", "CALL.REL", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, InstFlags::FLOW_BREAK, vec![]);
        let rep_3_g = verify_insts(&db_war, &[isetp_p0, iadd_gp0, call_r, mk_inst(3, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![])], None, &pol, None);
        assert!(
            rep_3_g.hazards.iter().any(|h| h.kind == HazardKind::FixedWar && h.provenance == "opaque_call" && h.cell == "P0" && h.prod_port == "G-1h0"),
            "opaque CALL.REL must check guard WAR: {:?}",
            rep_3_g.hazards
        );

        // --- Item 5: Guarded or unrelated SB reuse revokes earlier cover bit ---
        let mut db_fp64 = db120.clone();
        let mut bm5 = db_fp64.bundle.take().unwrap_or_default();
        bm5.full_raw.insert("DFMA|R|DFMA".into(), 8);
        bm5.cap_raw.insert("DFMA|R|DFMA".into(), 6);
        db_fp64.bundle = Some(bm5);
        let r8_def = sass_ir::Access { cell: CellId::Reg(8), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r16_def = sass_ir::Access { cell: CellId::Reg(16), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let mut df0 = mk_inst(0, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::SB_RAW_LAW, vec![r0_def]);
        df0.cover_pipe = CoverPipe::Fp64;
        let mut df1 = mk_inst(1, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Scoreboard, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![r8_def]);
        df1.ctrl.write_bar = 0;
        df1.cover_pipe = CoverPipe::Fp64;
        let mut df2_g = mk_inst(2, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Scoreboard, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![r16_def]);
        df2_g.ctrl.write_bar = 0;
        df2_g.cover_pipe = CoverPipe::Fp64;
        let mut nw3 = mk_inst(3, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        nw3.ctrl.wait_mask = 1;
        let df4 = mk_inst(4, "DFMA", "DFMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_use]);
        let rep_5_rev = verify_insts(&db_fp64, &[df0, df1, df2_g, nw3, df4], None, &pol, None);
        assert!(
            rep_5_rev.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.prod_pc == Some(0)),
            "guarded SB0 reuse must revoke earlier SB0 cover bit: {:?}",
            rep_5_rev.hazards
        );

        // --- Item 6a: OMMA.SF pre-drain window requires 32 cycles on sm_120a ---
        let r3_def = sass_ir::Access { cell: CellId::Reg(3), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let omma = mk_inst(0, "OMMA", "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(15), FlowKind::Fallthrough, InstFlags::empty(), vec![r3_def]);
        let nop13 = mk_inst(1, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(13), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        let mut ta = mk_inst(2, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![]);
        ta.ctrl.write_bar = 0;
        let mut nw3_ta = mk_inst(3, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::IS_NOP, vec![]);
        nw3_ta.ctrl.wait_mask = 1;
        let rep_6a_28 = verify_insts(&db120, &[omma.clone(), nop13, ta.clone(), nw3_ta.clone()], None, &pol, None);
        assert!(
            rep_6a_28.hazards.iter().any(|h| h.kind == HazardKind::TryAllocUndrained && h.required == 32),
            "OMMA.SF pre-drain window at 28 cycles must require 32: {:?}",
            rep_6a_28.hazards
        );
        let nop17 = mk_inst(1, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(15), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        let mut nop2 = nop17.clone();
        nop2.idx = 2;
        nop2.addr = 32;
        nop2.ctrl.stall = 2;
        let mut ta3 = ta;
        ta3.idx = 3;
        ta3.addr = 48;
        let mut nw4 = nw3_ta;
        nw4.idx = 4;
        nw4.addr = 64;
        let rep_6a_32 = verify_insts(&db120, &[omma, nop17, nop2, ta3, nw4], None, &pol, None);
        assert!(!rep_6a_32.hazards.iter().any(|h| h.kind == HazardKind::TryAllocUndrained), "{:?}", rep_6a_32.hazards);

        // --- Reuse parity keying + sm_103a guarded eviction ---
        let r7_def = sass_ir::Access { cell: CellId::Reg(7), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r6_reuse = sass_ir::Access { cell: CellId::Reg(6), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: true };
        let r7_reuse = sass_ir::Access { cell: CellId::Reg(7), port: PortId::Src { op: 0, word: 1 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: true };
        let r8_slot0 = sass_ir::Access { cell: CellId::Reg(8), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: false };
        let r7_slot0 = sass_ir::Access { cell: CellId::Reg(7), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: false };
        let mut wide0 = mk_inst(0, "IMAD", "IMAD.WIDE", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r6_reuse, r7_reuse]);
        wide0.ctrl.reuse_mask = 1;
        let rep_8_par = verify_insts(&db100, &[
            wide0,
            mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r7_def]),
            mk_inst(2, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r8_slot0]),
            mk_inst(3, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r7_slot0]),
        ], None, &pol, None);
        assert!(rep_8_par.hazards.iter().any(|h| h.kind == HazardKind::ReuseCacheStaleWrite && h.cell == "R7"));

        let r2_def = sass_ir::Access { cell: CellId::Reg(2), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r2_ru = sass_ir::Access { cell: CellId::Reg(2), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: true };
        let r2_s0 = sass_ir::Access { cell: CellId::Reg(2), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: false };
        let r10_s0 = sass_ir::Access { cell: CellId::Reg(10), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: false };
        let r11_s0 = sass_ir::Access { cell: CellId::Reg(11), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: Some(0), reuse_flagged: false };
        let mut ffma0 = mk_inst(0, "FFMA", "FFMA", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_ru]);
        ffma0.ctrl.reuse_mask = 1;
        let rep_103_even = verify_insts(&db103, &[
            ffma0.clone(),
            mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_def]),
            mk_inst(2, "FFMA", "FFMA", PipeClass::Fma, LatencyClass::Fixed, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r10_s0]),
            mk_inst(3, "FFMA", "FFMA", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r2_s0]),
        ], None, &pol, None);
        assert!(!rep_103_even.hazards.iter().any(|h| h.kind == HazardKind::ReuseCacheStaleWrite), "{:?}", rep_103_even.hazards);
        let rep_103_odd = verify_insts(&db103, &[
            ffma0,
            mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_def]),
            mk_inst(2, "FFMA", "FFMA", PipeClass::Fma, LatencyClass::Fixed, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(4), FlowKind::Fallthrough, InstFlags::empty(), vec![r11_s0]),
            mk_inst(3, "FFMA", "FFMA", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r2_s0]),
        ], None, &pol, None);
        assert!(rep_103_odd.hazards.iter().any(|h| h.kind == HazardKind::ReuseCacheStaleWrite));

        // --- Item 10: DEPBAR.LE SB0, UR2 strips xu_bit_only_mask on both sm_100a and sm_120a ---
        let r0_async_use = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false };
        let mut xu_rd = mk_inst(0, "MUFU", "MUFU.RCP", PipeClass::Xu, LatencyClass::AsyncScoreboard, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::XU_RCOVER_READER, vec![r0_async_use]);
        xu_rd.read_cover_queue = ReadCoverQueue::NarrowXu;
        let mut xu_cov = mk_inst(1, "MUFU", "MUFU.EX2", PipeClass::Xu, LatencyClass::Scoreboard, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::XU_RCOVER_COVERER, vec![]);
        xu_cov.ctrl.write_bar = 0;
        xu_cov.read_cover_queue = ReadCoverQueue::NarrowXu;
        let mut dep_ur = mk_inst(2, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        dep_ur.depbar_sb = Some(0);
        dep_ur.depbar_threshold = None;
        let mut nw3_u = mk_inst(3, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::IS_NOP, vec![]);
        nw3_u.ctrl.wait_mask = 1;
        let ov4 = mk_inst(4, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_def]);
        assert!(verify_insts(&db100, &[xu_rd.clone(), xu_cov.clone(), dep_ur.clone(), nw3_u.clone(), ov4.clone()], None, &pol, None).hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(0)));
        assert!(verify_insts(&db120, &[xu_rd, xu_cov, dep_ur, nw3_u, ov4], None, &pol, None).hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(0)));

        // --- Item 26b: empty stream + malformed Cfg refuses ---
        let empty_cfg = sass_cfg::build_cfg(&[], None);
        let mut empty_bad_cfg = empty_cfg.clone();
        empty_bad_cfg.unresolved_collective_pcs.push(0);
        let rep_26_empty = verify_with_cfg(&db100, &[], &empty_bad_cfg, &pol, None);
        assert!(rep_26_empty.hazards.iter().any(|h| h.kind == HazardKind::ControlLegality && h.provenance == "cfg.out_of_range_pc"));
        assert!(verify_with_cfg(&db100, &[], &empty_cfg, &pol, None).hazards.is_empty());

        // --- Item 27c: sm_120a MUFU.RCP [R0, W0] -> MUFU.EX2 [W0] -> DEPBAR.LE SB0, 1 retires sibling read ---
        let mut mufu0 = mk_inst(0, "MUFU", "MUFU.RCP", PipeClass::Xu, LatencyClass::AsyncScoreboard, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![r0_async_use]);
        mufu0.ctrl.read_bar = 0;
        mufu0.ctrl.write_bar = 0;
        mufu0.cover_pipe = CoverPipe::Xu { dst64: false, src64: false };
        let r6_use = sass_ir::Access { cell: CellId::Reg(6), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false };
        let r6_def = sass_ir::Access { cell: CellId::Reg(6), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let mut mufu1 = mk_inst(1, "MUFU", "MUFU.EX2", PipeClass::Xu, LatencyClass::AsyncScoreboard, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![r6_use]);
        mufu1.ctrl.read_bar = 0;
        mufu1.ctrl.write_bar = 0;
        mufu1.cover_pipe = CoverPipe::Xu { dst64: false, src64: false };
        let mut dep1_sb0 = mk_inst(2, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        dep1_sb0.depbar_sb = Some(0);
        dep1_sb0.depbar_threshold = Some(1);
        let mov_r4 = mk_inst(3, "MOV", "MOV", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r0_def]);
        let rep_27_sib = verify_insts(&db120, &[mufu0.clone(), mufu1.clone(), dep1_sb0.clone(), mov_r4.clone()], None, &pol, None);
        assert!(!rep_27_sib.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar), "{:?}", rep_27_sib.hazards);
        let mov_r6 = mk_inst(3, "MOV", "MOV", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![r6_def]);
        assert!(verify_insts(&db120, &[mufu0.clone(), mufu1, dep1_sb0.clone(), mov_r6], None, &pol, None).hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.cell == "R6"));
        let mut dep_only = dep1_sb0;
        dep_only.idx = 1;
        dep_only.addr = 16;
        let mut mov_r4_2 = mov_r4;
        mov_r4_2.idx = 2;
        mov_r4_2.addr = 32;
        assert!(verify_insts(&db120, &[mufu0, dep_only, mov_r4_2], None, &pol, None).hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar && h.cell == "R0"));

        // --- Commit 6: Virtual Tmem skips fixed chains; UIADD3 ur_affine matches UTCBAR [UR23] -> PHASECHK [UR16+0x4000] ---
        let tmem_def = sass_ir::Access { cell: CellId::Virtual(sass_ir::VToken::Tmem), port: PortId::Implicit(1), kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let tmem_use = sass_ir::Access { cell: CellId::Virtual(sass_ir::VToken::Tmem), port: PortId::Implicit(1), kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let utcomma0 = mk_inst(0, "UTCOMMA", "UTCOMMA", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![tmem_use, tmem_def]);
        let utcomma1 = mk_inst(1, "UTCOMMA", "UTCOMMA", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![tmem_use, tmem_def]);
        let rep_v_fixed = verify_insts(&db100, &[utcomma0, utcomma1], None, &pol, None);
        assert!(
            !rep_v_fixed.hazards.iter().any(|h| matches!(h.kind, HazardKind::FixedRaw | HazardKind::FixedWaw | HazardKind::FixedWar)),
            "CellId::Virtual must not fire fixed-latency chains: {:?}",
            rep_v_fixed.hazards
        );

        let mut uiadd_23 = mk_inst(0, "UIADD3", "UIADD3", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![sass_ir::Access { cell: CellId::UReg(23), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }]);
        uiadd_23.ur_affine = Some((23, 16, 0x4000));
        let utcomma_tmem = mk_inst(1, "UTCOMMA", "UTCOMMA", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![tmem_use, tmem_def]);
        let mut bar_ur23 = mk_inst(2, "UTCBAR", "UTCBAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        bar_ur23.mbar_addr = Some(sass_ir::MbarAddr { r: None, ur: Some(23), imm: 0 });
        let mut tryw_ur16 = mk_inst(3, "SYNCS", "SYNCS.PHASECHK.TRANS64.TRYWAIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_def]);
        tryw_ur16.mbar_addr = Some(sass_ir::MbarAddr { r: None, ur: Some(16), imm: 0x4000 });
        let mut bra_tryw = mk_inst(4, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: true, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        bra_tryw.branch_target = Some(-16);
        let ldtm_tmem = mk_inst(5, "LDTM", "LDTM.x128", PipeClass::Lsu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::empty(), vec![tmem_use]);

        let rep_aff_ok = verify_insts(&db100, &[uiadd_23.clone(), utcomma_tmem.clone(), bar_ur23.clone(), tryw_ur16.clone(), bra_tryw.clone(), ldtm_tmem.clone()], None, &pol, None);
        assert!(
            !rep_aff_ok.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"),
            "UIADD3 affine relation must match UTCBAR [UR23] with PHASECHK [UR16+0x4000]: {:?}",
            rep_aff_ok.hazards
        );

        let mut tryw_bad_off = tryw_ur16.clone();
        tryw_bad_off.mbar_addr = Some(sass_ir::MbarAddr { r: None, ur: Some(16), imm: 0x4008 });
        let rep_aff_bad_off = verify_insts(&db100, &[uiadd_23.clone(), utcomma_tmem.clone(), bar_ur23.clone(), tryw_bad_off, bra_tryw.clone(), ldtm_tmem.clone()], None, &pol, None);
        assert!(rep_aff_bad_off.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        let clob_ur16 = mk_inst(3, "UIADD3", "UIADD3", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![sass_ir::Access { cell: CellId::UReg(16), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }]);
        let mut tryw_4 = tryw_ur16;
        tryw_4.idx = 4;
        tryw_4.addr = 64;
        let mut bra_5 = bra_tryw;
        bra_5.idx = 5;
        bra_5.addr = 80;
        let mut ldtm_6 = ldtm_tmem;
        ldtm_6.idx = 6;
        ldtm_6.addr = 96;
        let rep_aff_clob = verify_insts(&db100, &[uiadd_23, utcomma_tmem, bar_ur23, clob_ur16, tryw_4, bra_5, ldtm_6], None, &pol, None);
        assert!(rep_aff_clob.program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        // --- Verifier support: CALL drain stop & counted DEPBAR before BAR ---
        let mut ldg0 = mk_inst(0, "LDGDEPBAR", "LDGDEPBAR", PipeClass::Lsu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::S6_TOKEN_PRODUCER, vec![]);
        ldg0.ctrl.write_bar = 0;
        let ldtm1 = mk_inst(1, "LDTM", "LDTM.x32", PipeClass::Lsu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        let mut call2 = mk_inst(2, "CALL", "CALL.REL", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, InstFlags::FLOW_BREAK, vec![]);
        call2.ctrl.wait_mask = 1;
        let mut dep3 = mk_inst(3, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::IS_DEPBAR, vec![]);
        dep3.depbar_sb = Some(0);
        dep3.depbar_threshold = Some(0);
        let rep_call_drain = verify_insts(&db100, &[ldg0.clone(), ldtm1, call2, dep3], None, &pol, None);
        assert!(
            !rep_call_drain.hazards.iter().any(|h| h.provenance == "barrier.S6"),
            "CALL carrying SB0 wait before DEPBAR.LE SB0,0 must drain LDTM stop cleanly: {:?}",
            rep_call_drain.hazards
        );

        let mut dep1_c = mk_inst(1, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![]);
        dep1_c.depbar_sb = Some(0);
        dep1_c.depbar_threshold = Some(1);
        let bar2_c = mk_inst(2, "BAR", "BAR.SYNC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Barrier, InstFlags::empty(), vec![]);
        let mut ex3_c = mk_inst(3, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
        ex3_c.ctrl.wait_mask = 1;
        let mut dep4_c = mk_inst(4, "DEPBAR", "DEPBAR.LE", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::IS_DEPBAR, vec![]);
        dep4_c.depbar_sb = Some(0);
        dep4_c.depbar_threshold = Some(0);
        let rep_bar_c = verify_insts(&db100, &[ldg0, dep1_c, bar2_c, ex3_c, dep4_c], None, &pol, None);
        assert!(
            !rep_bar_c.hazards.iter().any(|h| h.provenance == "barrier.S6"),
            "counted DEPBAR.LE SB0,1 before BAR + draining fall-through must not flag BAR: {:?}",
            rep_bar_c.hazards
        );
    }

    #[test]
    fn issue_6095_commit3_verifier_fixes() {
        let db100 = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let r0_def = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r0_use = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let p0_def = sass_ir::Access { cell: CellId::Pred(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let up0_def = sass_ir::Access { cell: CellId::UPred(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let mbar_ur4 = sass_ir::MbarAddr { r: None, ur: Some(4), imm: 0 };

        let utchmma = mk_inst(0, "UTCHMMA", "UTCHMMA", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![r0_def]);
        let mut utcbar = mk_inst(1, "UTCBAR", "UTCBAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        utcbar.mbar_addr = Some(mbar_ur4);
        let mut tryw = mk_inst(2, "SYNCS", "SYNCS.PHASECHK.TRANS64.TRYWAIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_def]);
        tryw.mbar_addr = Some(mbar_ur4);
        let fadd_exit = |idx: u32| mk_inst(idx, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![r0_use]);

        // 1. Item 31b + 31d: .PRIMARY or .CONDITIONAL clears prior arming; guarded mismatched UTCBAR clears prior arming.
        let mut primary = tryw.clone();
        primary.idx = 3;
        primary.addr = 48;
        primary.full_sig = "SYNCS.PHASECHK.PRIMARY".into();
        let mut spin4 = mk_inst(4, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: true, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        spin4.branch_target = Some(-16);
        assert!(verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), tryw.clone(), primary, spin4.clone(), fadd_exit(5)], None, &pol, None)
            .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        let mut cond = tryw.clone();
        cond.full_sig = "SYNCS.PHASECHK.TRANS64.CONDITIONAL".into();
        let mut spin3 = spin4.clone();
        spin3.idx = 3;
        spin3.addr = 48;
        assert!(verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), cond, spin3.clone(), fadd_exit(4)], None, &pol, None)
            .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        let mut mismatch_utcb = utcbar.clone();
        mismatch_utcb.idx = 3;
        mismatch_utcb.addr = 48;
        mismatch_utcb.guard = Guard::Pred { cell: CellId::UPred(1), negated: false, uniform: true };
        assert!(verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), tryw.clone(), mismatch_utcb, spin4.clone(), fadd_exit(5)], None, &pol, None)
            .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        // Diamond with two distinct PHASECHK PCs both defining P0 must not keep tmem_trywait_pred across merge.
        let mut br_split = mk_inst(2, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![]);
        br_split.branch_target = Some((5 - 2) * 16);
        let mut chk_a = tryw.clone();
        chk_a.idx = 3;
        chk_a.addr = 48;
        let mut jmp_join = mk_inst(4, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, vec![]);
        jmp_join.branch_target = Some((6 - 4) * 16);
        let mut chk_b = tryw.clone();
        chk_b.idx = 5;
        chk_b.addr = 80;
        let mut spin6 = spin4.clone();
        spin6.idx = 6;
        spin6.addr = 96;
        spin6.branch_target = Some((8 - 6) * 16);
        spin6.guard = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let ex7 = mk_inst(7, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
        assert!(verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), br_split, chk_a, jmp_join, chk_b, spin6, ex7, fadd_exit(8)], None, &pol, None)
            .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced"));

        // 2. Item 31c: lane-quantifier rules on P branches.
        let has_tmem = |br: TypedInst, fallthrough_exits: bool| -> bool {
            let mut b = br;
            b.idx = 3;
            b.addr = 48;
            b.branch_target = Some((5 - 3) * 16);
            let insts = if fallthrough_exits {
                let ex4 = fadd_exit(4);
                let ex5 = mk_inst(5, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
                vec![utchmma.clone(), utcbar.clone(), tryw.clone(), b, ex4, ex5]
            } else {
                let ex4 = mk_inst(4, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
                let ex5 = fadd_exit(5);
                vec![utchmma.clone(), utcbar.clone(), tryw.clone(), b, ex4, ex5]
            };
            verify_insts(&db100, &insts, None, &pol, None)
                .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced")
        };
        let mk_p_br = |sig: &str, neg: bool| {
            mk_inst(3, "BRA", sig, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Pred { cell: CellId::Pred(0), negated: neg, uniform: false }, ctrl_s(1), FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![])
        };
        assert!(has_tmem(mk_p_br("BRA.ANY", false), false), "@P0 BRA.ANY taken is unsound");
        assert!(has_tmem(mk_p_br("BRA.U.ANY", false), false), "@P0 BRA.U.ANY taken is unsound");
        assert!(!has_tmem(mk_p_br("BRA.ANY", true), true), "@!P0 BRA.ANY fall-through proves all lanes true");
        assert!(has_tmem(mk_p_br("BRA.ALL", true), true), "@!P0 BRA.ALL fall-through is unsound");
        assert!(!has_tmem(mk_p_br("BRA.ALL", false), false), "@P0 BRA.ALL taken proves all lanes true");
        assert!(has_tmem(mk_p_br("BRA.U", true), true), "bare @!P0 BRA.U on per-lane P is refused");
        assert!(has_tmem(mk_p_br("BRA.NOT_TID0", true), true), "unknown modifier BRA.NOT_TID0 is refused");
        assert!(has_tmem(mk_p_br("BRA.DEC", true), true), "counting branch @!P0 BRA.DEC is refused");

        // 3. Item 31e: `BRA.U !UP0` (Guard::Always + single negated UPred operand) proves poll; flipped polarity or 2 preds refuses.
        let mut tryw_up0 = tryw.clone();
        tryw_up0.accesses = vec![up0_def];
        let mut bra_up0_neg = mk_inst(
            3, "BRA", "BRA.U", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1),
            FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK,
            vec![sass_ir::Access { cell: CellId::UPred(0), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::PRED_DATA | AccessFlags::PRED_NEGATED, reuse_slot: None, reuse_flagged: false }],
        );
        bra_up0_neg.branch_target = Some(-16);
        assert!(
            !verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), tryw_up0.clone(), bra_up0_neg.clone(), fadd_exit(4)], None, &pol, None)
                .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced")
        );
        let mut bra_up0_pos = bra_up0_neg.clone();
        bra_up0_pos.accesses[0].flags.remove(AccessFlags::PRED_NEGATED);
        assert!(
            verify_insts(&db100, &[utchmma.clone(), utcbar.clone(), tryw_up0.clone(), bra_up0_pos, fadd_exit(4)], None, &pol, None)
                .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced")
        );
        let mut bra_2preds = bra_up0_neg;
        bra_2preds.guard = Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false };
        assert!(
            verify_insts(&db100, &[utchmma, utcbar, tryw_up0, bra_2preds, fadd_exit(4)], None, &pol, None)
                .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced")
        );
    }

    #[test]
    fn issue_6095_ptxas_retry_block_clears_tmem_sync() {
        // ptxas emits each mbarrier try_wait as a main-path poll plus a retry block whose guarded re-check
        // `@!P0 PHASECHK P0, [A], R9` rewrites P0 (retaddr_k30_te_sm_100a.sass:387-388 and 1456-1460):
        //   0 UTCHMMA  1 UTCBAR [UR4]  2 TRYWAIT P0, [UR4], R9  3 @!P0 BRA 5  4 FADD R0 (exit)
        //   5 TRYWAIT P0, [UR4], R9  6 @!P0 NANOSLEEP  7 @!P0 PHASECHK P0, [UR4], R9  8 @!P0 BRA 5  9 BRA 4
        // The re-check keeps the retry TRYWAIT's arming, so the retry loop's exit clears the sync as the main path does.
        // Every check reads its phase register R9 at Src op 2.
        let db100 = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let r0_def = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let r0_use = sass_ir::Access { cell: CellId::Reg(0), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let p0_def = sass_ir::Access { cell: CellId::Pred(0), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let mbar_ur4 = sass_ir::MbarAddr { r: None, ur: Some(4), imm: 0 };
        let not_p0 = Guard::Pred { cell: CellId::Pred(0), negated: true, uniform: false };
        let cond_flags = InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK;
        let phase = |r: u8| sass_ir::Access { cell: CellId::Reg(r), port: PortId::Src { op: 2, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };

        let utchmma = mk_inst(0, "UTCHMMA", "UTCHMMA", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![r0_def]);
        let mut utcbar = mk_inst(1, "UTCBAR", "UTCBAR", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        utcbar.mbar_addr = Some(mbar_ur4);
        let mut tryw2 = mk_inst(2, "SYNCS", "SYNCS.PHASECHK.TRANS64.TRYWAIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_def, phase(9)]);
        tryw2.mbar_addr = Some(mbar_ur4);
        let mut poll3 = mk_inst(3, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, not_p0, ctrl_s(1), FlowKind::Branch { conditional: true }, cond_flags, vec![]);
        poll3.branch_target = Some((5 - 3) * 16);
        let read4 = mk_inst(4, "FADD", "FADD", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![r0_use]);
        let mut tryw5 = tryw2.clone();
        tryw5.idx = 5;
        tryw5.addr = 80;
        let sleep6 = mk_inst(6, "NANOSLEEP", "NANOSLEEP.SYNCS", PipeClass::Cbu, LatencyClass::BarrierOnly, not_p0, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        let mut recheck7 = mk_inst(7, "SYNCS", "SYNCS.PHASECHK.TRANS64", PipeClass::Cbu, LatencyClass::BarrierOnly, not_p0, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![p0_def, phase(9)]);
        recheck7.mbar_addr = Some(mbar_ur4);
        let mut poll8 = mk_inst(8, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, not_p0, ctrl_s(1), FlowKind::Branch { conditional: true }, cond_flags, vec![]);
        poll8.branch_target = Some((5 - 8) * 16);
        let mut back9 = mk_inst(9, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, vec![]);
        back9.branch_target = Some((4 - 9) * 16);
        let unsynced_with = |main_wait: &TypedInst, retry_wait: &TypedInst, between: &TypedInst, recheck: TypedInst| {
            let insts = [utchmma.clone(), utcbar.clone(), main_wait.clone(), poll3.clone(), read4.clone(), retry_wait.clone(), between.clone(), recheck, poll8.clone(), back9.clone()];
            verify_insts(&db100, &insts, None, &pol, None)
                .program_notes.iter().any(|h| h.provenance == "tmem.T1_unsynced")
        };
        let unsynced = |recheck: TypedInst| unsynced_with(&tryw2, &tryw5, &sleep6, recheck);
        assert!(!unsynced(recheck7.clone()), "the retry block's guarded re-check keeps the poll's proof");

        // The re-check proves the poll only when the retry block repeats the main-path poll's phase test, R9 rewritten
        // nowhere in between. A re-check of R10 (an already-completed parity), a retry block testing R10 on both
        // checks, or R9 rewritten between the two checks, can pass on an older phase, so the arming clears as it did
        // before the retry rule.
        let with_phase = |inst: &TypedInst, r: u8| {
            let mut i = inst.clone();
            i.accesses[1] = phase(r);
            i
        };
        let r9_def = sass_ir::Access { cell: CellId::Reg(9), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let flip6 = mk_inst(6, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![r9_def]);
        assert!(unsynced(with_phase(&recheck7, 10)), "a re-check of another phase register must clear the arming on P0");
        assert!(unsynced_with(&tryw2, &tryw5, &flip6, recheck7.clone()), "a re-check of a phase register rewritten after the TRYWAIT must clear the arming on P0");
        assert!(
            unsynced_with(&tryw2, &with_phase(&tryw5, 10), &sleep6, with_phase(&recheck7, 10)),
            "a retry block testing another phase register than the main-path poll must clear the arming on P0"
        );
        // A check whose phase operand did not decode never matches another one, even another that lost it too.
        let no_phase = |inst: &TypedInst| {
            let mut i = inst.clone();
            i.accesses.truncate(1);
            i
        };
        assert!(
            unsynced_with(&no_phase(&tryw2), &no_phase(&tryw5), &sleep6, no_phase(&recheck7)),
            "checks with no phase source must clear the arming on P0"
        );

        // A re-check guarded by another predicate, or testing another mbarrier, proves nothing about P0.
        let mut recheck_p1 = recheck7.clone();
        recheck_p1.guard = Guard::Pred { cell: CellId::Pred(1), negated: true, uniform: false };
        assert!(unsynced(recheck_p1), "a re-check guarded by !P1 must clear the arming on P0");
        let mut recheck_ur8 = recheck7;
        recheck_ur8.mbar_addr = Some(sass_ir::MbarAddr { r: None, ur: Some(8), imm: 0 });
        assert!(unsynced(recheck_ur8), "a re-check of another mbarrier must clear the arming on P0");
    }

    /// sb-raw and sb-war (sm_103a/hardware 3939, sm_90a 2199): an ENDCOLLECTIVE goes back to its
    /// WARPSYNC.COLLECTIVE, and the events the region left pending travel with it. The back edge used to enter the
    /// block that ends with the W, so a wait on a row before the W, in straight line, retired them. Python's walk
    /// enters at the W row (sass_sched/cfg.py build_cfg makes it a leader), so the region's first rows see them.
    ///   0 IADD3 R9 (waits B0 and B1)  1 WARPSYNC.COLLECTIVE -> 6  2 IADD3 R7, R4  3 LDG R4 (W B0)
    ///   4 STG [R2], R7 (R B1)  5 ENDCOLLECTIVE  6 EXIT
    #[test]
    fn issue_6095_collective_back_edge_skips_the_rows_before_the_warpsync() {
        let db100 = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let acc = |r: u8, kind: AccessKind, op: u8| sass_ir::Access {
            cell: CellId::Reg(r),
            port: if kind == AccessKind::Def { PortId::Dst { op, word: 0 } } else { PortId::Src { op, word: 0 } },
            kind,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let ctrl = |wait_mask: u8, write_bar: u8, read_bar: u8| CtrlWord { stall: 2, yield_bit: true, write_bar, read_bar, wait_mask, reuse_mask: 0 };
        let program = |wait_before_w: u8, wait_on_w: u8| {
            let pre = mk_inst(0, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl(wait_before_w, 7, 7), FlowKind::Fallthrough, InstFlags::empty(), vec![acc(9, AccessKind::Def, 0)]);
            let mut ws = mk_inst(1, "WARPSYNC", "WARPSYNC.COLLECTIVE", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, ctrl(wait_on_w, 7, 7), FlowKind::CollectiveStart, InstFlags::empty(), vec![]);
            ws.branch_target = Some((6 - 1) * 16);
            let cons = mk_inst(2, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl(0, 7, 7), FlowKind::Fallthrough, InstFlags::empty(), vec![acc(4, AccessKind::Use, 1), acc(7, AccessKind::Def, 0)]);
            let ldg = mk_inst(3, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl(0, 0, 7), FlowKind::Fallthrough, InstFlags::empty(), vec![acc(4, AccessKind::Def, 0)]);
            let stg = mk_inst(4, "STG", "STG.E", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl(0, 7, 1), FlowKind::Fallthrough, InstFlags::empty(), vec![acc(7, AccessKind::Use, 1)]);
            let end = mk_inst(5, "ENDCOLLECTIVE", "ENDCOLLECTIVE", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, ctrl(0, 7, 7), FlowKind::CollectiveEnd, InstFlags::empty(), vec![]);
            let exit = mk_inst(6, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, ctrl(0b11, 7, 7), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
            verify_insts(&db100, &[pre, ws, cons, ldg, stg, end, exit], None, &pol, None).hazards
        };
        let raw = |h: &Hazard| h.kind == HazardKind::ScoreboardRaw && h.prod_pc == Some(3) && h.cons_pc == 2 && h.cell == "R4";
        let war = |h: &Hazard| h.kind == HazardKind::ScoreboardWar && h.prod_pc == Some(4) && h.cons_pc == 2 && h.cell == "R7";

        let haz = program(0b11, 0);
        assert!(haz.iter().any(raw), "a wait before the W must not retire the LDG's write the back edge carries: {haz:?}");
        assert!(haz.iter().any(war), "a wait before the W must not retire the STG's read the back edge carries: {haz:?}");
        // The W row is on the back edge's path, so a wait there covers both.
        let haz_w = program(0, 0b11);
        assert!(!haz_w.iter().any(|h| raw(h) || war(h)), "a wait on the W row covers the loop: {haz_w:?}");
    }

    /// S2 alloc-destless (nvidia_mimicry): Python refuses a write barrier on a root that never takes
    /// one (barrier_rules.S2_ROOTS), and Rust had no such check, so it accepted the row.
    #[test]
    fn issue_6095_write_barrier_on_a_destless_root_is_refused() {
        let db100 = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let r2_addr = sass_ir::Access { cell: CellId::Reg(2), port: PortId::Addr { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false };
        let s2 = |mn: &str, write_bar: u8| {
            let row = mk_inst(0, mn, mn, PipeClass::Lsu, LatencyClass::Fixed, Guard::Always, CtrlWord { write_bar, ..ctrl_s(2) }, FlowKind::Fallthrough, InstFlags::empty(), vec![r2_addr]);
            let exit = mk_inst(1, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, CtrlWord { wait_mask: 0b11_1111, ..ctrl_s(1) }, FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
            verify_insts(&db100, &[row, exit], None, &pol, None)
                .hazards
                .iter()
                .any(|h| h.kind == HazardKind::ControlLegality && h.provenance == "barrier.S2_alloc_destless" && h.cons_pc == 0)
        };
        assert!(s2("STG", 0), "a write barrier on STG must refuse");
        assert!(s2("MEMBAR", 3), "a write barrier on MEMBAR must refuse");
        assert!(!s2("STG", 7), "STG without a write barrier is fine");
        assert!(!s2("LDG", 0), "LDG takes write barriers");
    }

    fn reg_access(r: u8, kind: AccessKind, flags: AccessFlags) -> sass_ir::Access {
        let port = if kind == AccessKind::Def { PortId::Dst { op: 0, word: 0 } } else { PortId::Src { op: 0, word: 0 } };
        sass_ir::Access { cell: CellId::Reg(r), port, kind, flags, reuse_slot: None, reuse_flagged: false }
    }

    fn ctrl_bars(stall: u8, write_bar: u8, read_bar: u8, wait_mask: u8) -> CtrlWord {
        CtrlWord { stall, yield_bit: true, write_bar, read_bar, wait_mask, reuse_mask: 0 }
    }

    /// Python takes the fixed chain for every window whose producer set no write barrier of its own
    /// (verify_schedule._w_check's `lw[3] == 7`), and a later same-queue barrier that covers the window only makes
    /// its floor the dirty one. So `SHFL.IDX R8` with no barrier, then `SHFL.IDX R9` setting SB0, then a reader or an
    /// overwriter of R8 that waits on SB0 three cycles on still owes R8's fixed floor (cugraph's
    /// extract_transform_if WAW, 14 cycles against 15, in a parity run).
    #[test]
    fn issue_6095_covered_unbarriered_producer_keeps_its_fixed_chain() {
        let mut db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let mut bundle = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bundle.full_raw.insert("SHFL.IDX|R|IADD3".into(), 15);
        bundle.strict_waw.insert("SHFL.IDX|IMAD.WIDE.U32".into(), 15);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let shfl = |idx: u32, r: u8, ctrl: CtrlWord| {
            let def = reg_access(r, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE);
            let mut i = mk_inst(idx, "SHFL", "SHFL.IDX", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl, FlowKind::Fallthrough, InstFlags::empty(), vec![def]);
            i.cover_pipe = CoverPipe::Shfl;
            i
        };
        let reader = |wait_mask: u8| {
            let use_r8 = reg_access(8, AccessKind::Use, AccessFlags::empty());
            mk_inst(2, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 7, 7, wait_mask), FlowKind::Fallthrough, InstFlags::empty(), vec![use_r8])
        };
        let overwriter = {
            let def_r8 = reg_access(8, AccessKind::Def, AccessFlags::empty());
            mk_inst(2, "IMAD", "IMAD.WIDE.U32", PipeClass::FmaHeavy, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 7, 7, 1), FlowKind::Fallthrough, InstFlags::empty(), vec![def_r8])
        };
        let unbarriered = shfl(0, 8, ctrl_bars(1, 7, 7, 0));
        let cover = shfl(1, 9, ctrl_bars(2, 0, 7, 0));

        let raw = verify_insts(&db, &[unbarriered.clone(), cover.clone(), reader(1)], None, &pol, None);
        assert!(
            raw.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.prod_pc == Some(0) && h.cons_pc == 2 && h.observed == 3),
            "a covered SHFL with no barrier of its own still owes its reader the fixed RAW floor: {:?}",
            raw.hazards
        );
        assert!(!raw.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardRaw), "the wait on SB0 orders the cover: {:?}", raw.hazards);
        let waw = verify_insts(&db, &[unbarriered, cover.clone(), overwriter], None, &pol, None);
        assert!(
            waw.hazards.iter().any(|h| h.kind == HazardKind::FixedWaw && h.prod_pc == Some(0) && h.cons_pc == 2),
            "a covered SHFL with no barrier of its own still owes its overwriter the fixed WAW floor: {:?}",
            waw.hazards
        );

        // A producer that sets its own barrier takes the scoreboard alone (`lw[3] != 7`): the wait orders it.
        let barriered = shfl(0, 8, ctrl_bars(1, 1, 7, 0));
        let own = verify_insts(&db, &[barriered, cover, reader(0b11)], None, &pol, None);
        assert!(!own.hazards.iter().any(|h| h.prod_pc == Some(0)), "{:?}", own.hazards);
    }

    /// Python's loop walk keeps a wrapped pair's mined WAW floor where the WAW law lowers the straight-line pair's
    /// (stall_loops.loop_edges' `_dep`), and it takes only a loop with no branch inside. Here `FMUL R0` at a loop's
    /// end and `IADD3 R0` at its head sit three cycles apart: the law allows two, and the mined floor is seven.
    #[test]
    fn a_loop_keeps_the_mined_waw_floor_the_law_lowers() {
        let dir = std::env::temp_dir().join(format!("sass_verify_loop_waw_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let law_p = dir.join("law.json");
        // the pipe rules of sass-timing-db's the_waw_law_keeps_a_mined_floor_for_a_form_no_pipe_rule_names
        std::fs::write(
            &law_p,
            r#"{"archs": {"sm_89": {
                "forward": {"same": 4, "cross": 5, "_prov": {"status": "CONFIRMED"}},
                "domains": {"alu": ["IADD3"], "fma": ["FMUL"]},
                "pipe_map": {"rules": [
                    {"forms": ["FMUL"], "units": ["fma"], "status": "measured"},
                    {"forms": ["IADD3"], "units": ["alu"], "status": "measured"}
                ]}
            }}}"#,
        )
        .unwrap();
        let mut db = TimingDb::load(Arch::Sm89, Some(&law_p), None).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut bundle = MinedBundle { arch: "sm_89".into(), ..Default::default() };
        bundle.full_waw.insert("FMUL|IADD3".into(), 7);
        bundle.waw_law_own_forms = Some(["FMUL", "IADD3"].into_iter().map(String::from).collect());
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);

        let write_r0 = |idx: u32, mn: &str, pipe: PipeClass, stall: u8| {
            let def = reg_access(0, AccessKind::Def, AccessFlags::empty());
            mk_inst(idx, mn, mn, pipe, LatencyClass::Fixed, Guard::Always, ctrl_s(stall), FlowKind::Fallthrough, InstFlags::empty(), vec![def])
        };
        let branch = |idx: u32, target: i64| {
            let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
            let flags = InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK;
            let mut i = mk_inst(idx, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, p0, ctrl_s(1), FlowKind::Branch { conditional: true }, flags, vec![]);
            i.branch_target = Some((target - i64::from(idx)) * 16);
            i
        };
        let exit = |idx: u32| mk_inst(idx, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]);
        let waw = |prog: &[TypedInst], prod: u32, cons: u32| {
            let report = verify_insts(&db, prog, None, &pol, None);
            report
                .hazards
                .iter()
                .find(|h| h.kind == HazardKind::FixedWaw && h.prod_pc == Some(prod) && h.cons_pc == cons)
                .map(|h| (h.observed, h.required))
        };
        let fmul = |idx: u32, stall: u8| write_r0(idx, "FMUL", PipeClass::Fma, stall);
        let iadd3 = |idx: u32| write_r0(idx, "IADD3", PipeClass::Alu, 15);

        assert_eq!(waw(&[fmul(0, 1), iadd3(1), exit(2)], 0, 1), Some((1, 2)), "the law's 2 in a straight line");
        assert_eq!(waw(&[fmul(0, 3), iadd3(1), exit(2)], 0, 1), None, "the law's 2 in a straight line");
        assert_eq!(waw(&[iadd3(0), fmul(1, 2), branch(2, 0), exit(3)], 1, 0), Some((3, 7)), "the mined 7 round a loop");
        // a jump from outside enters the loop below its head, so the CFG does not call the latch a back edge
        let mut entry = branch(0, 2);
        entry.guard = Guard::Always;
        entry.flow = FlowKind::Branch { conditional: false };
        entry.flags = InstFlags::FLOW_BREAK;
        let side_entry = [entry, iadd3(1), fmul(2, 2), branch(3, 1), exit(4)];
        assert_eq!(waw(&side_entry, 2, 1), Some((3, 7)), "the mined 7 round a loop entered past its head");
        let inner = [iadd3(0), branch(1, 2), fmul(2, 2), branch(3, 0), exit(4)];
        assert_eq!(waw(&inner, 2, 0), None, "the loop walk takes no loop with a branch inside");
    }

    /// Python's loop walk asks a guard read's WAR as a data read (stall_loops.loop_edges' `_dep` asks the kind
    /// without ".G"), so round a loop it walks, the guard read keeps the data read's floor. Here `@UP6 ULDC` reads UP6
    /// as its guard only and `UISETP` at the loop's head overwrites it, three cycles later round the loop. The guard
    /// read's estimate falls to the guard-reader law's 1 (sm_90a 2261's rows 247 and 92 on the real tables), while the
    /// data read keeps the WAR cap of 8.
    #[test]
    fn a_loop_keeps_a_guard_reads_war_floor_as_a_data_read() {
        let dir = std::env::temp_dir().join(format!("sass_verify_loop_guard_war_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rules = dir.join("silicon_rules.json");
        std::fs::write(
            &rules,
            r#"{"pipe_class_floors": {"sm_90a": {"pipe_of": {"ULDC": "pipe_uniform", "UISETP": "pipe_uniform"}}},
                "branch_guard_war": {"sm_90a": {"roots": ["BRA"], "guard_readers": {"pipe_uniform": {
                    "readers": ["ULDC"], "sigs": {"ULDC": {"cycles": 1}},
                    "writer_pipes": {"pipe_uniform": {"cycles": 1}}}}}}}"#,
        )
        .unwrap();
        let mut db = TimingDb::load(Arch::Sm90a, None, Some(&rules)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        db.bundle = Some(MinedBundle { arch: "sm_90a".into(), ..Default::default() });
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);

        let up6 = CellId::UPred(6);
        let access = |port: PortId, kind: AccessKind| sass_ir::Access {
            cell: up6, port, kind, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false,
        };
        let uisetp = |idx: u32| {
            mk_inst(idx, "UISETP", "UISETP.EQ.AND", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(2),
                    FlowKind::Fallthrough, InstFlags::empty(), vec![access(PortId::Dst { op: 0, word: 0 }, AccessKind::Def)])
        };
        let uldc = |idx: u32| {
            mk_inst(idx, "ULDC", "ULDC", PipeClass::Udp, LatencyClass::Fixed,
                    Guard::Pred { cell: up6, negated: false, uniform: true }, ctrl_s(2), FlowKind::Fallthrough,
                    InstFlags::empty(), vec![access(PortId::Guard, AccessKind::Use)])
        };
        let war = |prog: &[TypedInst], reader: u32, writer: u32| {
            verify_insts(&db, prog, None, &pol, None)
                .hazards
                .iter()
                .filter(|h| h.kind == HazardKind::FixedWar && h.prod_pc == Some(reader) && h.cons_pc == writer)
                .map(|h| (h.observed, h.required))
                .max_by_key(|&(_, required)| required)
        };

        let looped = [uisetp(0), uldc(1), bra_to(2, 0, true), exit_row(3)];
        assert_eq!(war(&looped, 1, 0), Some((3, 8)), "the data read's cap of 8 round the loop");
        // a straight line asks the guard read as the straight walks do: the guard-reader law's 1, met at once
        let straight = [uldc(0), uisetp(1), exit_row(2)];
        assert_eq!(war(&straight, 0, 1), None, "the guard read's 1 in a straight line");
    }

    /// Python's loop walk keeps a wrapped WAR pair's pooled mined floor (stall_loops.loop_edges' `_dep` raises the
    /// chain's answer to `chain.full`), where the straight walks bound a mined row by the base bundle's answer. Here
    /// `FMUL` reads R0 just before a loop's latch and `IADD3 R0` at its head overwrites it three cycles later round
    /// the loop: the mined floor is seven, and the base bundle's is two.
    #[test]
    fn a_loop_keeps_the_mined_war_floor_the_base_bundle_lowers() {
        let mut db = TimingDb::load(Arch::Sm89, None, None).unwrap();
        let mut base = MinedBundle { arch: "sm_89".into(), ..Default::default() };
        base.full_war.insert("FMUL|IADD3".into(), 2);
        let mut bundle = MinedBundle { arch: "sm_89".into(), base: Some(Box::new(base)), ..Default::default() };
        bundle.full_war.insert("FMUL|IADD3".into(), 7);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);

        let r0 = |kind: AccessKind| {
            let port = match kind {
                AccessKind::Use => PortId::Src { op: 0, word: 0 },
                AccessKind::Def => PortId::Dst { op: 0, word: 0 },
            };
            sass_ir::Access { cell: CellId::Reg(0), port, kind, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }
        };
        let iadd3 = |idx: u32| {
            mk_inst(idx, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough,
                    InstFlags::empty(), vec![r0(AccessKind::Def)])
        };
        let fmul = |idx: u32, stall: u8| {
            mk_inst(idx, "FMUL", "FMUL", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(stall), FlowKind::Fallthrough,
                    InstFlags::empty(), vec![r0(AccessKind::Use)])
        };
        let war = |prog: &[TypedInst], reader: u32, writer: u32| {
            verify_insts(&db, prog, None, &pol, None)
                .hazards
                .iter()
                .filter(|h| h.kind == HazardKind::FixedWar && h.prod_pc == Some(reader) && h.cons_pc == writer)
                .map(|h| (h.observed, h.required))
                .max_by_key(|&(_, required)| required)
        };

        let looped = [iadd3(0), fmul(1, 2), bra_to(2, 0, true), exit_row(3)];
        assert_eq!(war(&looped, 1, 0), Some((3, 7)), "the mined 7 round the loop");
        // a straight line takes the base bundle's 2, met at once
        let straight = [fmul(0, 3), iadd3(1), exit_row(2)];
        assert_eq!(war(&straight, 0, 1), None, "the base bundle's 2 in a straight line");
    }

    /// a clean window is raised to the same window covered (`never_below_covered`) only where a barrier can
    /// cover it, because only there can Rust hold clean a window the reference holds covered. FMUL's read of R0 is on no
    /// read queue, sets no write barrier and has a fixed latency, so no barrier covers it on either side, and it takes
    /// the clean answer: the calibrated estimate 3, below the base bundle's strict 7 that a covered window takes. The
    /// same read held clean but with any way to a cover (a read queue, its own write barrier, a result queue, or a
    /// variable-latency reader the reference may give a result queue Rust's decoder does not) keeps the covered 7.
    /// FMUL's write of R0 that IADD3 reads goes the same way: the clean 3 when FMUL is
    /// on no result queue, and the covered 7 when it is on one.
    #[test]
    fn a_window_no_barrier_can_cover_takes_the_clean_answer() {
        let mut db = TimingDb::load(Arch::Sm89, None, None).unwrap();
        let mut base = MinedBundle { arch: "sm_89".into(), ..Default::default() };
        base.strict_war.insert("FMUL|IADD3".into(), 7);
        base.strict_raw.insert("FMUL|R|IADD3".into(), 7);
        let mut bundle = MinedBundle { arch: "sm_89".into(), base: Some(Box::new(base)), ..Default::default() };
        bundle.calib_war.insert("FMUL|IADD3".into(), 3);
        bundle.calib_raw.insert("FMUL|R|IADD3".into(), 3);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let iadd3 = mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(2),
                            FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(0, AccessKind::Def, AccessFlags::empty())]);
        let fmul = |write_bar: u8| {
            mk_inst(0, "FMUL", "FMUL", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_bars(2, write_bar, 7, 0),
                    FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(0, AccessKind::Use, AccessFlags::empty())])
        };
        let war = |reader: TypedInst| {
            verify_insts(&db, &[reader, iadd3.clone(), exit_row(2)], None, &pol, None)
                .hazards
                .iter()
                .filter(|h| h.kind == HazardKind::FixedWar && h.prod_pc == Some(0) && h.cons_pc == 1)
                .map(|h| (h.observed, h.required))
                .max_by_key(|&(_, required)| required)
        };
        assert_eq!(war(fmul(7)), Some((2, 3)), "no barrier can cover the read: the clean 3");
        let mut read_queue = fmul(7);
        read_queue.read_cover_queue = ReadCoverQueue::Mioq;
        let mut result_queue = fmul(7);
        result_queue.cover_pipe = CoverPipe::Lds;
        let mut variable = fmul(7);
        variable.latency_class = LatencyClass::Scoreboard;
        for (why, reader) in [("a read queue", read_queue), ("its own write barrier", fmul(0)),
                              ("a result queue", result_queue), ("a variable latency", variable)] {
            assert_eq!(war(reader), Some((2, 7)), "{why} could cover the read: the covered 7");
        }

        let iadd3_reads = mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(2),
                                  FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(0, AccessKind::Use, AccessFlags::empty())]);
        let fmul_writes = |cover_pipe: CoverPipe| {
            let mut fmul = mk_inst(0, "FMUL", "FMUL", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, ctrl_s(2),
                                   FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(0, AccessKind::Def, AccessFlags::empty())]);
            fmul.cover_pipe = cover_pipe;
            fmul
        };
        let raw = |producer: TypedInst| {
            verify_insts(&db, &[producer, iadd3_reads.clone(), exit_row(2)], None, &pol, None)
                .hazards
                .iter()
                .filter(|h| h.kind == HazardKind::FixedRaw && h.prod_pc == Some(0) && h.cons_pc == 1)
                .map(|h| (h.observed, h.required))
                .max_by_key(|&(_, required)| required)
        };
        assert_eq!(raw(fmul_writes(CoverPipe::None)), Some((2, 3)), "no barrier can cover the write: the clean 3");
        assert_eq!(raw(fmul_writes(CoverPipe::Lds)), Some((2, 7)), "a result queue could cover the write: the covered 7");
    }

    /// Python skips a WAR window only when the reader set a read barrier of its own (verify_schedule's
    /// `lr[3] != 7`); a later same-queue barrier that covers an async read makes its floor the dirty one and
    /// orders nothing alone. So `STS` reading R4 with no barrier, `LDS` setting SB0 on the same MIO queue, then an
    /// overwriter of R4 that waits on SB0 three cycles on still owes the fixed WAR floor.
    #[test]
    fn issue_6095_covered_async_reader_keeps_its_fixed_war() {
        let mut db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let mut bundle = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bundle.strict_war.insert("STS|IMAD".into(), 10);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let sts = |ctrl: CtrlWord| {
            let use_r4 = reg_access(4, AccessKind::Use, AccessFlags::ASYNC_READ);
            let mut i = mk_inst(0, "STS", "STS", PipeClass::Lsu, LatencyClass::BarrierOnly, Guard::Always, ctrl, FlowKind::Fallthrough, InstFlags::empty(), vec![use_r4]);
            i.read_cover_queue = ReadCoverQueue::Mioq;
            i
        };
        let mut lds = mk_inst(
            1, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(2, 0, 7, 0),
            FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(9, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE)],
        );
        lds.cover_pipe = CoverPipe::Lds;
        lds.read_cover_queue = ReadCoverQueue::Mioq;
        let writer = |wait_mask: u8| {
            let def_r4 = reg_access(4, AccessKind::Def, AccessFlags::empty());
            mk_inst(2, "IMAD", "IMAD", PipeClass::FmaHeavy, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 7, 7, wait_mask), FlowKind::Fallthrough, InstFlags::empty(), vec![def_r4])
        };

        let war = verify_insts(&db, &[sts(ctrl_bars(1, 7, 7, 0)), lds.clone(), writer(1)], None, &pol, None);
        assert!(
            war.hazards.iter().any(|h| h.kind == HazardKind::FixedWar && h.prod_pc == Some(0) && h.cons_pc == 2 && h.observed == 3),
            "a covered async read with no read barrier of its own still owes the fixed WAR floor: {:?}",
            war.hazards
        );
        assert!(!war.hazards.iter().any(|h| h.kind == HazardKind::ScoreboardWar), "the wait on SB0 orders the cover: {:?}", war.hazards);

        // A reader that sets its own read barrier is skipped (`lr[3] != 7`) once the writer waits on it.
        let own = verify_insts(&db, &[sts(ctrl_bars(1, 7, 1, 0)), lds, writer(0b11)], None, &pol, None);
        assert!(!own.hazards.iter().any(|h| h.prod_pc == Some(0)), "{:?}", own.hazards);
    }

    /// The reference's stall walk never reads the trap proof (stall_paths.py:177-179, 285-287): a proven
    /// `BPT.TRAP` still falls into the row below it for timing, so the try-alloc drain's predecessors keep it,
    /// although the CFG drops that edge for the pairing and the scoreboard walk.
    #[test]
    fn a_proven_trap_keeps_its_fall_through_for_timing() {
        let cbu = |pc: u32, mn: &str, guard: Guard, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let pred = |p| Guard::Pred { cell: CellId::Pred(p), negated: false, uniform: false };
        let to = |mut i: TypedInst, row: i64| {
            i.branch_target = Some((row - i.idx as i64) * 16);
            i
        };
        let bar = |mut i: TypedInst| {
            i.conv_bar = Some(0);
            i
        };
        let alu = |pc: u32, mn: &str| {
            mk_inst(pc, mn, mn, PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![])
        };
        // 0: IMAD;  1: @P1 BRA 7;  2: BSSY B0 -> 6;  3: @P0 BRA 8;  4: IADD3;  5: BSYNC B0;  6: EXIT;
        // 7: BPT.TRAP;  8: FADD;  9: BRA 5
        let prog = vec![
            alu(0, "IMAD"),
            to(cbu(1, "BRA", pred(1), FlowKind::Branch { conditional: true }, cond), 7),
            bar(to(cbu(2, "BSSY", Guard::Always, FlowKind::SetSync, InstFlags::empty()), 6)),
            to(cbu(3, "BRA", pred(0), FlowKind::Branch { conditional: true }, cond), 8),
            alu(4, "IADD3"),
            bar(cbu(5, "BSYNC", Guard::Always, FlowKind::Sync, brk)),
            cbu(6, "EXIT", Guard::Always, FlowKind::Exit, brk),
            mk_inst(7, "BPT", "BPT.TRAP", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Trap, brk, vec![]),
            alu(8, "FADD"),
            to(cbu(9, "BRA", Guard::Always, FlowKind::Branch { conditional: false }, brk), 5),
        ];
        let cfg = build_cfg(&prog, None);
        let trap_b = cfg.block_of_pc[7] as usize;
        assert!(
            !cfg.blocks[trap_b].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the CFG proves trap 7 never resumes: {:?}",
            cfg.blocks[trap_b].succs
        );
        let preds = tryalloc_drain_preds(&prog, &cfg, &[8], |_| false);
        assert!(preds[8].contains(&7), "row 8's timing predecessors keep the trap: {:?}", preds[8]);
    }

    /// The uniform-predicate analysis reads a proven trap's fall-through too: `@UP0 BRA 7` reaches row 8 through the
    /// trap with UP0 true, so `@UP0 FADD` at row 8 may run, and the timing walk must check it there.
    #[test]
    fn a_row_below_a_proven_trap_runs_under_the_guard_the_trap_path_holds() {
        let cbu = |pc: u32, mn: &str, guard: Guard, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let cond = InstFlags::BRANCH_CONDITIONAL | brk;
        let up0 = |negated| Guard::Pred { cell: CellId::UPred(0), negated, uniform: true };
        let to = |mut i: TypedInst, row: i64| {
            i.branch_target = Some((row - i.idx as i64) * 16);
            i
        };
        let bar = |mut i: TypedInst| {
            i.conv_bar = Some(0);
            i
        };
        let alu = |pc: u32, mn: &str, guard: Guard| {
            mk_inst(pc, mn, mn, PipeClass::Alu, LatencyClass::Fixed, guard, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![])
        };
        // 0: IMAD;  1: @UP0 BRA 7;  2: BSSY B0 -> 6;  3: @!UP0 BRA 8;  4: IADD3;  5: BSYNC B0;  6: EXIT;
        // 7: BPT.TRAP;  8: @UP0 FADD;  9: BRA 5
        let prog = vec![
            alu(0, "IMAD", Guard::Always),
            to(cbu(1, "BRA", up0(false), FlowKind::Branch { conditional: true }, cond), 7),
            bar(to(cbu(2, "BSSY", Guard::Always, FlowKind::SetSync, InstFlags::empty()), 6)),
            to(cbu(3, "BRA", up0(true), FlowKind::Branch { conditional: true }, cond), 8),
            alu(4, "IADD3", Guard::Always),
            bar(cbu(5, "BSYNC", Guard::Always, FlowKind::Sync, brk)),
            cbu(6, "EXIT", Guard::Always, FlowKind::Exit, brk),
            mk_inst(7, "BPT", "BPT.TRAP", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Trap, brk, vec![]),
            alu(8, "FADD", up0(false)),
            to(cbu(9, "BRA", Guard::Always, FlowKind::Branch { conditional: false }, brk), 5),
        ];
        let cfg = build_cfg(&prog, None);
        let trap_b = cfg.block_of_pc[7] as usize;
        assert!(
            !cfg.blocks[trap_b].succs.iter().any(|&(_, k)| k == EdgeKind::Fallthrough),
            "the CFG proves trap 7 never resumes: {:?}",
            cfg.blocks[trap_b].succs
        );
        let upred = UniformPredAnalysis::analyze(&prog, &cfg);
        assert!(!upred.guard_always_false(8, prog[8].guard), "row 8 runs on the trap path");
    }

    /// The vouch's reach follows no RET's return: it reaches the row below a CALL only when that CALL is reached
    /// (sass_sched/cfg.py:329). Row 2's CALL never runs, so row 3 below it is never reached.
    #[test]
    fn the_vouch_reach_reaches_below_a_call_only_from_that_call() {
        let cbu = |pc: u32, mn: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let call = |pc: u32, to: i64| {
            let mut c = mk_inst(pc, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, brk, vec![]);
            c.branch_target = Some((to - pc as i64) * 16);
            c
        };
        // 0: CALL.REL -> 6;  1: EXIT;  2: CALL.REL -> 6 (never runs);  3: IMAD;  4: NOP;  5: EXIT;  callee 6: NOP;  7: RET
        let prog = vec![
            call(0, 6),
            cbu(1, "EXIT", FlowKind::Exit, brk),
            call(2, 6),
            mk_inst(3, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(4, "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP),
            cbu(5, "EXIT", FlowKind::Exit, brk),
            cbu(6, "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP),
            cbu(7, "RET", FlowKind::Ret, brk),
        ];
        let cfg = build_cfg(&prog, None);
        let reach = loose_reach_from_entry(&prog, &cfg);
        assert!(reach[1] && reach[6] && !reach[3], "only CALL 2's return would reach row 3: {reach:?}");
    }

    /// A callee returns to the vouch's reach only when a path from its entry reaches a RET, passing a nested CALL
    /// only when that CALL's own callee may return (`_callee_may_return`, sass_sched/cfg.py:380-403). f's only RET
    /// lies below its CALL of g, which only exits, so rows 1 to 3 below CALL f are never reached.
    #[test]
    fn the_vouch_reach_passes_no_call_whose_callee_returns_only_past_a_call_that_never_returns() {
        let cbu = |pc: u32, mn: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let call = |pc: u32, to: i64| {
            let mut c = mk_inst(pc, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, brk, vec![]);
            c.branch_target = Some((to - pc as i64) * 16);
            c
        };
        // 0: CALL f (6);  1: IMAD;  2: NOP;  3: EXIT;  4: CALL g (8, a second caller of g);  5: EXIT;
        // f 6: CALL g (8);  7: RET;  g 8: EXIT
        let prog = vec![
            call(0, 6),
            mk_inst(1, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(2, "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP),
            cbu(3, "EXIT", FlowKind::Exit, brk),
            call(4, 8),
            cbu(5, "EXIT", FlowKind::Exit, brk),
            call(6, 8),
            cbu(7, "RET", FlowKind::Ret, brk),
            cbu(8, "EXIT", FlowKind::Exit, brk),
        ];
        let cfg = build_cfg(&prog, None);
        let reach = loose_reach_from_entry(&prog, &cfg);
        assert!(reach[0] && reach[6] && reach[8], "the entry reaches f and g: {reach:?}");
        assert!(!reach[1] && !reach[2] && !reach[3], "g never returns, so neither does f: {reach:?}");
    }

    /// A never-run RET is a NOP to the reference (`dead_transfer`, sass_sched/cfg.py:152), so `_callee_may_return`
    /// walks past it: f's only RET is `@!PT`, f never returns, and rows 1 and 2 below its CALL are never reached.
    #[test]
    fn the_vouch_reach_counts_no_never_run_ret_as_a_return() {
        let cbu = |pc: u32, mn: &str, flow: FlowKind, flags: InstFlags, guard: Guard| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let mut call = mk_inst(0, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, brk, vec![]);
        call.branch_target = Some(3 * 16);
        // 0: CALL f (3);  1: IMAD;  2: EXIT;  f 3: @!PT RET;  4: EXIT
        let prog = vec![
            call,
            mk_inst(1, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(2, "EXIT", FlowKind::Exit, brk, Guard::Always),
            cbu(3, "RET", FlowKind::Ret, brk, Guard::Never),
            cbu(4, "EXIT", FlowKind::Exit, brk, Guard::Always),
        ];
        let cfg = build_cfg(&prog, None);
        let reach = loose_reach_from_entry(&prog, &cfg);
        assert!(reach[0] && reach[3] && reach[4], "the entry reaches f: {reach:?}");
        assert!(!reach[1] && !reach[2], "f's only RET never runs: {reach:?}");
    }

    /// The try-alloc vouch's reach is the reference's own rows (`cfg.reachable_rows`), which follow a BSYNC's resume
    /// only to the row below it (sass_sched/cfg.py:373): row 4, which only BSYNC 1's resume reaches, is not reached.
    #[test]
    fn the_vouch_reach_follows_no_bsync_resume_past_the_next_row() {
        let cbu = |pc: u32, mn: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let mut bssy = cbu(0, "BSSY", FlowKind::SetSync, InstFlags::empty());
        bssy.branch_target = Some(4 * 16);
        bssy.conv_bar = Some(0);
        let mut bsync = cbu(1, "BSYNC", FlowKind::Sync, brk);
        bsync.conv_bar = Some(0);
        // 0: BSSY B0 -> 4;  1: BSYNC B0;  2: EXIT;  3: EXIT;  4: IMAD.MOV.U32;  5: NOP;  6: EXIT
        let prog = vec![
            bssy,
            bsync,
            cbu(2, "EXIT", FlowKind::Exit, brk),
            cbu(3, "EXIT", FlowKind::Exit, brk),
            mk_inst(4, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(5, "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP),
            cbu(6, "EXIT", FlowKind::Exit, brk),
        ];
        let cfg = build_cfg(&prog, None);
        let b1 = cfg.block_of_pc[1] as usize;
        assert!(
            cfg.blocks[b1].succs.contains(&(cfg.block_of_pc[4], EdgeKind::ConvSync)),
            "BSYNC 1 resumes at row 4: {:?}",
            cfg.blocks[b1].succs
        );
        let reach = reachable_from_entry(&prog, &cfg);
        assert!(reach[1] && !reach[4], "only BSYNC 1's resume reaches row 4: {reach:?}");
    }

    /// The reference drops a straight try-alloc record on its own rows (`vouch.own_rows`), the default
    /// `cfg.reachable_rows`, which goes on below no unguarded CALL it does not prove a system call
    /// (sass_sched/cfg.py:370-372), even when its callee returns.
    #[test]
    fn the_own_reach_stops_below_an_unguarded_call() {
        let cbu = |pc: u32, mn: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let mut call = mk_inst(0, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, brk, vec![]);
        call.branch_target = Some(3 * 16);
        // 0: CALL f (3);  1: IMAD;  2: EXIT;  f 3: NOP;  4: RET
        let prog = vec![
            call,
            mk_inst(1, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(2, "EXIT", FlowKind::Exit, brk),
            cbu(3, "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP),
            cbu(4, "RET", FlowKind::Ret, brk),
        ];
        let cfg = build_cfg(&prog, None);
        let reach = reachable_from_entry(&prog, &cfg);
        assert!(reach[0] && reach[3] && reach[4], "the entry reaches f: {reach:?}");
        assert!(!reach[1] && !reach[2], "the own rows stop below the unguarded CALL: {reach:?}");
        let loose = loose_reach_from_entry(&prog, &cfg);
        assert!(loose[1] && loose[2], "the loose rows go on below a CALL whose callee returns: {loose:?}");
    }

    /// The reference's own rows end at an unguarded `BPT.TRAP` (sass_sched/cfg.py:363-365), whether or not the CFG
    /// proves the trap ends its path, so row 4 below the trap is not among them.
    #[test]
    fn the_own_reach_stops_at_an_unguarded_trap() {
        let cbu = |pc: u32, mn: &str, fsig: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, fsig, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let mut bra = mk_inst(0, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, p0, ctrl_s(1),
                              FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | brk, vec![]);
        bra.branch_target = Some(3 * 16);
        // 0: @P0 BRA 3;  1: NOP;  2: EXIT;  3: BPT.TRAP 0x1;  4: IMAD;  5: EXIT
        let prog = vec![
            bra,
            cbu(1, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP),
            cbu(2, "EXIT", "EXIT", FlowKind::Exit, brk),
            cbu(3, "BPT", "BPT.TRAP", FlowKind::Trap, brk),
            mk_inst(4, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(5, "EXIT", "EXIT", FlowKind::Exit, brk),
        ];
        let cfg = build_cfg(&prog, None);
        let reach = reachable_from_entry(&prog, &cfg);
        assert!(reach[1] && reach[3], "the entry reaches the trap: {reach:?}");
        assert!(!reach[4], "the own rows end at the unguarded trap: {reach:?}");
        let loose = loose_reach_from_entry(&prog, &cfg);
        assert!(loose[4], "the loose rows pass a trap the CFG does not prove ends its path: {loose:?}");
    }

    /// With no landings filed by its context, the reference's reach gives a BRX no edge (sass_sched/cfg.py:1325-1330,
    /// and `reachable_rows` adds only the context's landings), so a row only the jump table reaches is in neither
    /// vouch reach, though Rust's CFG follows the table for timing.
    #[test]
    fn the_vouch_reach_follows_no_jump_table() {
        let cbu = |pc: u32, mn: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        // 0: BRX R2 (its table names row 2);  1: EXIT;  2: IMAD;  3: EXIT
        let prog = vec![
            cbu(0, "BRX", FlowKind::IndirectBranch, brk),
            cbu(1, "EXIT", FlowKind::Exit, brk),
            mk_inst(2, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(3, "EXIT", FlowKind::Exit, brk),
        ];
        let mut landings = AHashMap::new();
        landings.insert(0u32, vec![2u32]);
        let cfg = sass_cfg::build_cfg_with_options(&prog, None, false, Some(&landings));
        let b0 = cfg.block_of_pc[0] as usize;
        assert!(cfg.blocks[b0].succs.iter().any(|&(_, k)| k == EdgeKind::IndirectJump), "the CFG follows the table");
        let reach = reachable_from_entry(&prog, &cfg);
        assert!(reach[0] && !reach[2], "the vouch's reach follows no jump table: {reach:?}");
        let loose = loose_reach_from_entry(&prog, &cfg);
        assert!(!loose[2], "the loose reach follows no jump table either: {loose:?}");
    }

    /// `_callee_may_return` gives a BRX no edge when no landings are filed, so f, whose RET only its jump table
    /// reaches, never returns, and the loose rows stop below CALL f.
    #[test]
    fn the_loose_reach_counts_no_return_through_a_jump_table() {
        let cbu = |pc: u32, mn: &str, fsig: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, fsig, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let mut call = cbu(0, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk);
        call.branch_target = Some(4 * 16);
        // 0: CALL f (4);  1: IMAD;  2: NOP;  3: EXIT;  f 4: BRX R8 (its table names row 6);  5: EXIT;  6: RET
        let prog = vec![
            call,
            mk_inst(1, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(2, "NOP", "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP),
            cbu(3, "EXIT", "EXIT", FlowKind::Exit, brk),
            cbu(4, "BRX", "BRX", FlowKind::IndirectBranch, brk),
            cbu(5, "EXIT", "EXIT", FlowKind::Exit, brk),
            cbu(6, "RET", "RET.REL.NODEC", FlowKind::Ret, brk),
        ];
        let mut landings = AHashMap::new();
        landings.insert(4u32, vec![6u32]);
        let cfg = sass_cfg::build_cfg_with_options(&prog, None, false, Some(&landings));
        let loose = loose_reach_from_entry(&prog, &cfg);
        assert!(loose[0] && loose[4] && !loose[6], "the entry reaches f, not its tabled RET: {loose:?}");
        assert!(!loose[1] && !loose[2], "f never returns: {loose:?}");

        // A CALL to its own row reaches no RET either (`call_target` resolves it to itself).
        let mut selfcall = cbu(0, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk);
        selfcall.branch_target = Some(0);
        let prog = vec![
            selfcall,
            mk_inst(1, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            cbu(2, "EXIT", "EXIT", FlowKind::Exit, brk),
        ];
        let cfg = build_cfg(&prog, None);
        let loose = loose_reach_from_entry(&prog, &cfg);
        assert!(!loose[1], "a CALL to its own row never returns: {loose:?}");
    }

    /// A deep chain of local calls, each callee calling the next before its RET, is answered without native recursion,
    /// which overflowed the thread's stack and ended the process. The walk runs
    /// on a thread with a small stack, which one native frame per call level overran at this depth. The last callee
    /// returns, so every callee does, and the loose rows go on below the first CALL.
    #[test]
    fn a_deep_chain_of_local_calls_is_answered_without_recursion() {
        let brk = InstFlags::FLOW_BREAK;
        let row = |pc: u32, mn: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, mn, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        // only a CALL.REL enters a local callee (sass-cfg's `resolve_call_target`)
        let call_next = |pc: u32| {
            let mut call = row(pc, "CALL", FlowKind::Call, brk);
            call.full_sig = "CALL.REL.NOINC".into();
            call.branch_target = Some(2 * 16);
            call
        };
        // 0: CALL f1;  1: EXIT;  f_k at 2k: CALL f_k+1;  2k+1: RET;  the last callee is a NOP and a RET
        let depth: u32 = 8_000;
        let mut prog = vec![call_next(0), row(1, "EXIT", FlowKind::Exit, brk)];
        for k in 1..=depth {
            prog.push(if k < depth { call_next(2 * k) } else { row(2 * k, "NOP", FlowKind::Fallthrough, InstFlags::IS_NOP) });
            prog.push(row(2 * k + 1, "RET", FlowKind::Ret, brk));
        }
        let cfg = build_cfg(&prog, None);
        let loose = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || loose_reach_from_entry(&prog, &cfg))
            .unwrap()
            .join()
            .unwrap();
        assert!(loose[1], "every callee of the chain returns, so the row below the first CALL is reached");
    }

    /// A BSSY past the closed prefix is the reference's own only when it and its target are on the own rows
    /// (`_own_target`, vouch.py:1487-1493). BSSY 7 sits behind an unguarded trap, off the own rows, and re-arms B0 for
    /// BSYNC 2 on the 0 -> 1 -> 6 -> 7 path, so the reference refuses the prefix (`_outside_bssy_rearms`) though row 7
    /// matches its reference word for word.
    #[test]
    fn a_closed_prefix_is_refused_for_a_bssy_past_it_off_the_own_rows() {
        let brk = InstFlags::FLOW_BREAK;
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let p1 = Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false };
        let cbu = |pc: u32, mn: &str, fsig: &str, guard: Guard, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, fsig, PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_s(1), flow, flags, vec![])
        };
        let bssy = |pc: u32, to: i64| {
            let mut b = cbu(pc, "BSSY", "BSSY", Guard::Always, FlowKind::SetSync, InstFlags::empty());
            b.branch_target = Some((to - pc as i64) * 16);
            b.conv_bar = Some(0);
            b
        };
        let mut bra = cbu(1, "BRA", "BRA", p1, FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | brk);
        bra.branch_target = Some(5 * 16);
        let mut bsync = cbu(2, "BSYNC", "BSYNC", Guard::Always, FlowKind::Sync, brk);
        bsync.conv_bar = Some(0);
        // 0: BSSY B0 -> 3;  1: @P1 BRA 6;  2: BSYNC B0;  3: @P0 IMAD;  4: TRY_ALLOC;  5: EXIT;  6: BPT.TRAP;
        // 7: BSSY B0 -> 8;  8: EXIT;  9: EXIT (only its stall differs from the reference)
        let mut prog = vec![
            bssy(0, 3), bra, bsync,
            mk_inst(3, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, p0, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            mk_inst(4, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1),
                    FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![]),
            cbu(5, "EXIT", "EXIT", Guard::Always, FlowKind::Exit, brk),
            cbu(6, "BPT", "BPT.TRAP", Guard::Always, FlowKind::Trap, brk),
            bssy(7, 8),
            cbu(8, "EXIT", "EXIT", Guard::Always, FlowKind::Exit, brk),
            cbu(9, "EXIT", "EXIT", Guard::Always, FlowKind::Exit, brk),
        ];
        for (k, inst) in prog.iter_mut().enumerate() {
            inst.raw = 0x1000 + k as u128;
        }
        let words = |prog: &[TypedInst]| -> Vec<u128> { prog.iter().map(|i| i.ctrl.pack_into_u128(i.raw, false)).collect() };
        let reference = words(&prog);
        prog[9].ctrl = ctrl_s(3);
        let candidate = words(&prog);
        let pristine = PristineCheck::from_reference(&candidate, &reference, None, &sass_policy::PinSpec::default());
        let cfg = build_cfg(&prog, None);
        let own = reachable_from_entry(&prog, &cfg);
        assert!(own[6] && !own[7], "BSSY 7 lies behind the unguarded trap: {own:?}");
        assert_eq!(closed_prefix_end(4, &prog, &cfg), Some(4), "the prefix itself is closed");
        assert!(!closed_prefix_vouches(4, &prog, &cfg, &pristine), "BSSY 7 off the own rows refuses the prefix");

        // The own rows are the reference's: with the trap edited to a NOP, this program reaches BSSY 7, but the
        // reference's own rows still stop at its trap, so BSSY 7 still refuses the prefix.
        let mut edited = prog.clone();
        edited[6] = cbu(6, "NOP", "NOP", Guard::Always, FlowKind::Fallthrough, InstFlags::IS_NOP);
        edited[6].raw = 0x2000;
        let candidate = words(&edited);
        let pristine = PristineCheck::from_reference(&candidate, &reference, None, &sass_policy::PinSpec::default());
        let cfg = build_cfg(&edited, None);
        let reach = reachable_from_entry(&edited, &cfg);
        assert!(reach[7] && reach[8], "the edit puts BSSY 7 and its target on this program's reach: {reach:?}");
        assert!(!closed_prefix_vouches(4, &edited, &cfg, &pristine), "BSSY 7 is off the reference's own rows");
    }

    /// A guarded window in a reference whose row map leaves rows out lies inside the reference's `_pristine_region`,
    /// where `_flow_kept` refuses because an edit outside the window can turn a branch reaching it
    /// (vouch.py:1856-1857), before the guarded rule's closed prefix. In the reference's example, dead row 8, left
    /// out of KernelBox's row map, is rewritten to MOV R5, R10, and R5 feeds the ISETP that drives @P0 BRA into the
    /// window, so the reference keeps the record. (These rows carry no operands; the vouch reads none.) With the
    /// map's "original" the reference words are the whole 9-row original, so only row 8's missing origin refuses.
    #[test]
    fn a_guarded_window_is_not_vouched_against_a_partial_reference() {
        let brk = InstFlags::FLOW_BREAK;
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let alu = |pc: u32, mn: &str, fsig: &str, guard: Guard, stall: u8| {
            mk_inst(pc, mn, fsig, PipeClass::Alu, LatencyClass::Fixed, guard, ctrl_s(stall), FlowKind::Fallthrough, InstFlags::empty(), vec![])
        };
        let cbu = |pc: u32, mn: &str, fsig: &str, guard: Guard, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, fsig, PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_s(1), flow, flags, vec![])
        };
        let mut bra = cbu(1, "BRA", "BRA", p0, FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | brk);
        bra.branch_target = Some(2 * 16);
        let mut self_loop = cbu(7, "BRA", "BRA", Guard::Always, FlowKind::Branch { conditional: false }, brk);
        self_loop.branch_target = Some(0);
        // 0: ISETP P0, R5;  1: @P0 BRA 3;  2: IADD3;  3: @P0 FFMA (writer);  4: IADD3;  5: TRY_ALLOC;  6: EXIT;
        // 7: BRA 7 (dead self-loop);  8: MOV R5, R10 (dead, edited; the reference holds rows 0-7 only)
        let mut prog = vec![
            alu(0, "ISETP", "ISETP.GT.AND", Guard::Always, 1),
            bra,
            alu(2, "IADD3", "IADD3", Guard::Always, 1),
            alu(3, "FFMA", "FFMA", p0, 2),
            alu(4, "IADD3", "IADD3", Guard::Always, 2),
            mk_inst(5, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1),
                    FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![]),
            cbu(6, "EXIT", "EXIT", Guard::Always, FlowKind::Exit, brk),
            self_loop,
            alu(8, "MOV", "MOV", Guard::Always, 1),
        ];
        for (k, inst) in prog.iter_mut().enumerate() {
            inst.raw = 0x1000 + k as u128;
        }
        let words: Vec<u128> = prog.iter().map(|i| i.ctrl.pack_into_u128(i.raw, false)).collect();
        let mut reference = words.clone();
        reference[8] = prog[8].ctrl.pack_into_u128(0x2000, false); // the original NOP
        let origin: Vec<Option<u32>> = (0..8).map(Some).chain([None]).collect();
        let pristine = PristineCheck::from_reference(&words, &reference, Some(&origin), &sass_policy::PinSpec::default());
        let cfg = build_cfg(&prog, None);
        let observed: u32 = (3..5).map(|k| u32::from(tryalloc_issue_gap(prog[k].ctrl))).sum();
        let h = Hazard {
            kind: HazardKind::TryAllocUndrained,
            prod_pc: Some(3),
            cons_pc: 5,
            cons_addr: 5 * 16,
            prod_sig: "FFMA".into(),
            cons_sig: "USETMAXREG.TRY_ALLOC".into(),
            cell: String::new(),
            prod_port: String::new(),
            cons_port: String::new(),
            observed: observed as u16,
            required: 26,
            provenance: "try_alloc_drain".into(),
            loop_carried: false,
            detail: String::new(),
        };
        assert!(closed_prefix_vouches(5, &prog, &cfg, &pristine), "the closed prefix alone would vouch the window");
        let upred = UniformPredAnalysis::analyze(&prog, &cfg);
        let leaders: AHashSet<u32> = cfg.blocks.iter().map(|b| b.start_pc).collect();
        let vouched = is_tryalloc_vouched(&h, &prog, &cfg, &upred, &pristine, &leaders, &mut None, &mut None);
        assert!(!vouched, "a guarded window against a partial reference is the reference's _flow_kept to decide");

        // Control: the same window against a reference that holds every row in place still vouches.
        let whole = PristineCheck::from_reference(&words, &words, None, &sass_policy::PinSpec::default());
        assert!(is_tryalloc_vouched(&h, &prog, &cfg, &upred, &whole, &leaders, &mut None, &mut None));
    }

    /// A RET whose predicate operand is always false is a NOP to the reference (`dead_transfer`), so f, whose only RET
    /// it is, never returns and the loose rows stop below CALL f.
    #[test]
    fn the_loose_reach_counts_no_ret_with_an_always_false_operand() {
        let brk = InstFlags::FLOW_BREAK;
        let mut call = mk_inst(0, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Call, brk, vec![]);
        call.branch_target = Some(3 * 16);
        // 0: CALL f (3);  1: IMAD;  2: EXIT;  f 3: RET !PT;  4: EXIT
        let prog = vec![
            call,
            mk_inst(1, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            mk_inst(2, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, brk, vec![]),
            mk_inst(3, "RET", "RET.REL.NODEC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Ret,
                    brk | InstFlags::COND_OP_ALWAYS_FALSE, vec![]),
            mk_inst(4, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, brk, vec![]),
        ];
        let cfg = build_cfg(&prog, None);
        let loose = loose_reach_from_entry(&prog, &cfg);
        assert!(loose[3] && !loose[1], "f's only RET never runs: {loose:?}");
    }

    #[test]
    fn an_opaque_sync_needs_no_list_of_possible_jumps() {
        let mut bsync = mk_inst(0, "BSYNC", "BSYNC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
                                ctrl_s(1), FlowKind::Sync, InstFlags::FLOW_BREAK, vec![]);
        bsync.conv_bar = Some(0);
        let set = |pc: u32, target: u32| {
            let mut bssy = mk_inst(pc, "BSSY", "BSSY", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
                                   ctrl_s(1), FlowKind::SetSync, InstFlags::empty(), vec![]);
            bssy.conv_bar = Some(0);
            bssy.branch_target = Some(i64::from(target - pc) * 16);
            bssy
        };
        // Nothing arms row 0. The CFG gives it both later BSSY targets on the same barrier.
        let prog = vec![bsync, set(1, 4), set(2, 5), bra_to(3, 5, false), exit_row(4), exit_row(5)];
        let cfg = build_cfg(&prog, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&0));
        let succs = &cfg.blocks[cfg.block_of_pc[0] as usize].succs;
        for pc in [4, 5] {
            assert!(succs.contains(&(cfg.block_of_pc[pc], EdgeKind::ConvSync)));
        }
        let reach = Reach::new(&prog, &cfg);
        assert_eq!(reach.reenter(0, 2), Some(3), "the unknown transfer can land just past the wait");
        assert_eq!(reach.reenter(1, 2), None, "the transfer is behind this reader");
        assert_eq!(reach.reenter(1, 4), Some(5), "the known branch still skips the wait");
        assert!(!reach.jumps.iter().any(|&(src, _)| src == 0));
    }

    #[test]
    fn a_pairing_visit_cap_is_distinct_from_an_unpaired_bsync() {
        let mut bsync = mk_inst(
            0,
            "BSYNC",
            "BSYNC",
            PipeClass::Cbu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            ctrl_s(1),
            FlowKind::Sync,
            InstFlags::FLOW_BREAK,
            vec![],
        );
        bsync.conv_bar = Some(0);
        let prog = vec![bsync];
        let mut cfg = build_cfg(&prog, None);
        assert_eq!(cfg.unresolved_bsync_pcs, vec![0]);
        let db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let policy = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let normal = verify_with_cfg(&db, &prog, &cfg, &policy, None);
        assert!(!normal
            .hazards
            .iter()
            .any(|h| h.kind == HazardKind::VerificationUnconverged));
        cfg.bsync_pairing_cap = Some(1024);
        let stopped = verify_with_cfg(&db, &prog, &cfg, &policy, None);
        assert!(
            stopped
                .hazards
                .iter()
                .any(|h| h.kind == HazardKind::VerificationUnconverged
                    && h.provenance == "cfg.bsync_pairing_cap"
                    && h.detail.contains("1024")),
            "{:?}",
            stopped.hazards
        );
    }

    /// The reference's closed prefix is refused for an unresolved BSSY or an indirect terminator anywhere
    /// (`_prefix_back_edges`, vouch.py:70); Rust also refuses it for an unresolved BSYNC anywhere, the prefix's own rows
    /// included.
    #[test]
    fn a_closed_prefix_is_refused_for_an_unresolved_bsync_inside_it() {
        let brk = InstFlags::FLOW_BREAK;
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let mut bsync = mk_inst(0, "BSYNC", "BSYNC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Sync, brk, vec![]);
        bsync.conv_bar = Some(0);
        // 0: BSYNC B0 (nothing arms it);  1: @P0 IMAD;  2: TRY_ALLOC;  3: IADD3;  4: EXIT
        let prog = vec![
            bsync,
            mk_inst(1, "IMAD", "IMAD.MOV.U32", PipeClass::Alu, LatencyClass::Fixed, p0, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            mk_inst(2, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1),
                    FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![]),
            mk_inst(3, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_s(1), FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            mk_inst(4, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), FlowKind::Exit, brk, vec![]),
        ];
        let cfg = build_cfg(&prog, None);
        assert!(cfg.unresolved_bsync_pcs.contains(&0), "BSYNC 0 is unresolved: {:?}", cfg.unresolved_bsync_pcs);
        assert_eq!(closed_prefix_end(2, &prog, &cfg), None, "an unresolved BSYNC in the prefix refuses it");
    }

    /// The reference's closed prefix is refused when the program holds a transfer its CFG does not model, a CALL or a
    /// RET among them, anywhere (`_prefix_back_edges`, vouch.py:58-76), not only past the prefix. Here the window's
    /// prefix 0..=7 holds both.
    #[test]
    fn a_closed_prefix_is_refused_for_a_call_or_ret_anywhere() {
        let cbu = |pc: u32, mn: &str, fsig: &str, flow: FlowKind, flags: InstFlags| {
            mk_inst(pc, mn, fsig, PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_s(1), flow, flags, vec![])
        };
        let alu = |pc: u32, guard: Guard| {
            mk_inst(pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, guard, ctrl_s(2), FlowKind::Fallthrough, InstFlags::empty(), vec![])
        };
        let brk = InstFlags::FLOW_BREAK;
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let mut bra = cbu(0, "BRA", "BRA", FlowKind::Branch { conditional: false }, brk);
        bra.branch_target = Some(3 * 16);
        let mut call = cbu(5, "CALL", "CALL.REL.NOINC", FlowKind::Call, brk);
        call.branch_target = Some(-4 * 16);
        // 0: BRA 3;  1: IADD3 (sub);  2: RET;  3: MOV;  4: MOV;  5: CALL 1;  6: @P0 IADD3;  7: TRY_ALLOC;  8: IADD3;
        // 9: EXIT
        let prog = vec![
            bra, alu(1, Guard::Always), cbu(2, "RET", "RET.REL.NODEC", FlowKind::Ret, brk),
            alu(3, Guard::Always), alu(4, Guard::Always), call, alu(6, p0),
            mk_inst(7, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1),
                    FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![]),
            alu(8, Guard::Always), cbu(9, "EXIT", "EXIT", FlowKind::Exit, brk),
        ];
        let cfg = build_cfg(&prog, None);
        assert_eq!(closed_prefix_end(7, &prog, &cfg), None, "a CALL or RET anywhere refuses the closed prefix");

        // A WARPSYNC.COLLECTIVE anywhere refuses it too (vouch.py:65-67).
        let mut w = cbu(1, "WARPSYNC", "WARPSYNC.COLLECTIVE", FlowKind::CollectiveStart, InstFlags::empty());
        w.branch_target = Some(2 * 16);
        let prog = vec![
            alu(0, Guard::Always), w, cbu(2, "ENDCOLLECTIVE", "ENDCOLLECTIVE", FlowKind::CollectiveEnd, InstFlags::empty()),
            alu(3, Guard::Always), alu(4, p0),
            mk_inst(5, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_s(1),
                    FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![]),
            alu(6, Guard::Always), cbu(7, "EXIT", "EXIT", FlowKind::Exit, brk),
        ];
        let cfg = build_cfg(&prog, None);
        assert_eq!(closed_prefix_end(5, &prog, &cfg), None, "a WARPSYNC.COLLECTIVE anywhere refuses the closed prefix");
    }

    /// Python's `war_cover` (verify_schedule.py:856-865) counts a wait on the reader's own write barrier 2+ cycles
    /// after the read as covering the read whatever the reader's queue, because the barrier releases after the
    /// operands were read; a DADD on sm_120a has no read-cover queue. So `DADD R8, R4, R6` setting SB0, then 2 cycles
    /// on `FSEL R4` waiting on SB0, owes no clean WAR floor (6 here); without the wait, after 1 cycle, or once a later
    /// row has set SB0 again, it still does (CAUSES.md section D of lane RS-CYCLES-GB). The floor is an estimate
    /// (`filled_war`), which only a clean window reads; a strict floor binds a covered window too.
    #[test]
    fn a_wait_on_the_readers_own_write_barrier_covers_its_read() {
        let mut db = TimingDb::load(Arch::Sm120a, None, None).unwrap();
        let mut bundle = MinedBundle { arch: "sm_120a".into(), ..Default::default() };
        bundle.filled_war.insert("DADD|FSEL".into(), 6);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let fsel = |pc: u32, wait_mask: u8| {
            mk_inst(pc, "FSEL", "FSEL", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 7, 7, wait_mask),
                    FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(4, AccessKind::Def, AccessFlags::empty())])
        };
        let war_on_r4 = |insts: &[TypedInst]| {
            verify_insts(&db, insts, None, &pol, None)
                .hazards
                .into_iter()
                .filter(|h| h.prod_pc == Some(0) && matches!(h.kind, HazardKind::FixedWar | HazardKind::ScoreboardWar))
                .collect::<Vec<_>>()
        };
        // The decoder marks a DADD's sources async on sm_120a (an FP64 scoreboard producer), with no read barrier, so
        // with no wait the window is a scoreboard WAR; a plain read is checked too.
        for read in [AccessFlags::ASYNC_READ, AccessFlags::empty()] {
            let dadd = |stall: u8| {
                mk_inst(0, "DADD", "DADD", PipeClass::Fp64, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(stall, 0, 7, 0),
                        FlowKind::Fallthrough, InstFlags::empty(), vec![
                            reg_access(8, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE),
                            reg_access(4, AccessKind::Use, read),
                        ])
            };
            assert!(war_on_r4(&[dadd(2), fsel(1, 0b1)]).is_empty(), "{read:?}: {:?}", war_on_r4(&[dadd(2), fsel(1, 0b1)]));
            assert!(!war_on_r4(&[dadd(2), fsel(1, 0)]).is_empty(), "{read:?}: no wait, no cover");
            assert!(!war_on_r4(&[dadd(1), fsel(1, 0b1)]).is_empty(), "{read:?}: 1 cycle is too soon for the release");
            // A later row sets SB0 again before the wait, so the wait no longer sees the reader's own barrier.
            let iadd = mk_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 0, 7, 0),
                               FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(20, AccessKind::Def, AccessFlags::empty())]);
            assert!(!war_on_r4(&[dadd(1), iadd, fsel(2, 0b1)]).is_empty(), "{read:?}: a later setter of SB0 ends the cover");
        }
    }

    /// Python's own-barrier cover reads `last_set`, which follows its walk in row order, and a cover granted at an
    /// earlier wait holds only up to `until` (verify_schedule.py:869-900). So the cover fails, and the clean WAR floor
    /// (6 here) still binds, when a never-run row or a row on a skipped path sets SB0 between the read and the wait,
    /// when the reader comes round a back edge, or when only an earlier row on one path waits.
    #[test]
    fn the_readers_own_write_barrier_cover_follows_row_order_and_paths_through_the_wait() {
        let mut db = TimingDb::load(Arch::Sm120a, None, None).unwrap();
        let mut bundle = MinedBundle { arch: "sm_120a".into(), ..Default::default() };
        bundle.filled_war.insert("DADD|FSEL".into(), 6);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let p0 = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let dadd = |pc: u32| {
            mk_inst(pc, "DADD", "DADD", PipeClass::Fp64, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(1, 0, 7, 0),
                    FlowKind::Fallthrough, InstFlags::empty(), vec![
                        reg_access(8, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE),
                        reg_access(4, AccessKind::Use, AccessFlags::empty()),
                    ])
        };
        let fsel = |pc: u32, wait_mask: u8| {
            mk_inst(pc, "FSEL", "FSEL", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 7, 7, wait_mask),
                    FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(4, AccessKind::Def, AccessFlags::empty())])
        };
        let set_sb0 = |pc: u32, guard: Guard, stall: u8| {
            mk_inst(pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, guard, ctrl_bars(stall, 0, 7, 0),
                    FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(20, AccessKind::Def, AccessFlags::empty())])
        };
        let bra = |pc: u32, to: u32, guard: Guard| {
            let flags = if guard == Guard::Always { InstFlags::FLOW_BREAK } else { InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK };
            let mut b = mk_inst(pc, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_bars(1, 7, 7, 0),
                                FlowKind::Branch { conditional: guard != Guard::Always }, flags, vec![]);
            b.branch_target = Some((to as i64 - pc as i64) * 16);
            b
        };
        let exit = |pc: u32| {
            mk_inst(pc, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_bars(1, 7, 7, 0),
                    FlowKind::Exit, InstFlags::FLOW_BREAK, vec![])
        };
        let nop_wait = |pc: u32| {
            mk_inst(pc, "NOP", "NOP", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_bars(1, 7, 7, 0b1),
                    FlowKind::Fallthrough, InstFlags::empty(), vec![])
        };
        let war = |insts: &[TypedInst], reader: u32, writer: u32| {
            verify_insts(&db, insts, None, &pol, None)
                .hazards
                .into_iter()
                .any(|h| h.prod_pc == Some(reader) && h.cons_pc == writer && h.kind == HazardKind::FixedWar)
        };
        // the plain case still covers: DADD, a NOP that sets no barrier, then FSEL waiting on SB0 2 cycles after the read
        let nop = mk_inst(1, "NOP", "NOP", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_bars(1, 7, 7, 0),
                          FlowKind::Fallthrough, InstFlags::empty(), vec![]);
        assert!(!war(&[dadd(0), nop.clone(), fsel(2, 0b1)], 0, 2), "the overwriter's own wait covers the read");
        // The wait can precede the overwrite. Measure the two cycles to the wait, not to the overwriter.
        let mut reader = dadd(0);
        reader.ctrl.stall = 2;
        assert!(
            war(&[reader.clone(), nop, fsel(2, 0)], 0, 2),
            "without the wait the floor binds"
        );
        assert!(
            war(&[dadd(0), nop_wait(1), fsel(2, 0)], 0, 2),
            "a wait after one cycle is too soon"
        );
        assert!(
            !war(&[reader, nop_wait(1), fsel(2, 0)], 0, 2),
            "a wait after two cycles covers the read"
        );
        assert!(
            war(&[dadd(0), bra(1, 3, p0), nop_wait(2), fsel(3, 0)], 0, 3),
            "the branch can skip the wait and rejoin at the overwriter"
        );
        assert!(
            war(&[dadd(0), set_sb0(1, Guard::Always, 2), nop_wait(2), fsel(3, 0)], 0, 3),
            "the earlier wait sees a different setter"
        );
        // 0: DADD (SB0);  1: @!PT IADD3 (SB0, 2 cycles);  2: FSEL waiting on SB0
        assert!(war(&[dadd(0), set_sb0(1, Guard::Never, 2), fsel(2, 0b1)], 0, 2), "a never-run setter ends the cover");
        // 0: DADD (SB0);  1: IADD3 setting SB0 as its read barrier (2 cycles);  2: FSEL waiting on SB0
        let mut read_setter = set_sb0(1, Guard::Always, 2);
        read_setter.ctrl.write_bar = 7;
        read_setter.ctrl.read_bar = 0;
        assert!(war(&[dadd(0), read_setter, fsel(2, 0b1)], 0, 2), "a read-barrier setter ends the cover too");
        // 0: DADD;  1: @P0 BRA 4;  2: IADD3 (SB0);  3: EXIT;  4: FSEL waiting on SB0, reached 2 cycles on by 0, 1, 4
        assert!(
            war(&[dadd(0), bra(1, 4, p0), set_sb0(2, Guard::Always, 2), exit(3), fsel(4, 0b1)], 0, 4),
            "a setter in row order on a path the overwriter skips ends the cover"
        );
        // 0: FSEL waiting on SB0;  1: DADD;  2: @P1 BRA 4;  3: @P0 BRA 0;  4: EXIT: the DADD comes round the back edge
        let p1 = Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false };
        assert!(war(&[fsel(0, 0b1), dadd(1), bra(2, 4, p1), bra(3, 0, p0), exit(4)], 1, 0), "a read round a back edge is not covered");
        // 0: DADD;  1: @P0 BRA 4;  2: NOP waiting on SB0;  3: BRA 5;  4: EXIT;  5: FSEL: only one path waited, at row 2
        assert!(
            war(&[dadd(0), bra(1, 4, p0), nop_wait(2), bra(3, 5, Guard::Always), exit(4), fsel(5, 0)], 0, 5),
            "a wait at an earlier row on one path does not cover the overwriter"
        );
    }

    #[test]
    fn an_early_wait_on_the_readers_own_write_barrier_covers_warpgroup_writer_order() {
        let mut db = TimingDb::load(Arch::Sm90a, None, None).unwrap();
        let mut bundle = MinedBundle {
            arch: "sm_90a".into(),
            ..Default::default()
        };
        // The register-A read also asks the writer-order floor. Isolate that query from ordinary WAR.
        bundle.filled_waw.insert("HGMMA.64x64x16.F16|IADD3".into(), 8);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let mut a = reg_access(3, AccessKind::Use, AccessFlags::WGMMA_ASYNC_READ);
        a.port = PortId::Src { op: 1, word: 0 };
        let reader = mk_inst(
            0,
            "HGMMA",
            "HGMMA.64x64x16.F16",
            PipeClass::Tensor,
            LatencyClass::Fixed,
            Guard::Always,
            ctrl_bars(2, 2, 7, 0),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![a, reg_access(8, AccessKind::Def, AccessFlags::empty())],
        );
        let order = |wait| {
            let gap = mk_inst(
                1,
                "NOP",
                "NOP",
                PipeClass::Alu,
                LatencyClass::Fixed,
                Guard::Always,
                ctrl_bars(1, 7, 7, wait),
                FlowKind::Fallthrough,
                InstFlags::IS_NOP,
                vec![],
            );
            let prog = [reader.clone(), gap, r3_iadd(2, AccessKind::Def, 1)];
            verify_insts(&db, &prog, None, &pol, None)
                .hazards
                .into_iter()
                .find(|h| h.provenance == "war.async_write_order")
                .map(|h| (h.observed, h.required))
        };
        assert_eq!(order(0), Some((3, 8)));
        assert_eq!(order(1 << 2), None);
    }

    #[test]
    fn strong_write_retains_suppressed_async_reader_s2ur_has_no_stall_cover_and_none_rcover_keeps_war() {
        let mut db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let mut bundle = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bundle.strict_war.insert("LDG.E|PRMT".into(), 6);
        let syncs_pair = "SYNCS.PHASECHK.TRANS64|LDTM";
        bundle.filled_war.insert(syncs_pair.into(), 8);
        bundle.strict_raw.insert("S2UR|UR|UIMAD".into(), 16);
        bundle.strict_waw.insert("S2UR|UIMAD".into(), 15);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);

        // 1) Unbarriered async reader LDG -> LDC.U8 (strong write, waits SB0) -> PRMT (overwrites):
        // LDG stays as suppressed latest reader across LDC.U8, so PRMT still sees FixedWar (LDG -> PRMT).
        let ldg = mk_inst(
            0, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(1, 0, 7, 0),
            FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(4, AccessKind::Use, AccessFlags::ASYNC_READ)],
        );
        let mut ldc = mk_inst(
            1, "LDC", "LDC.U8", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(1, 7, 7, 1),
            FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(4, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE)],
        );
        ldc.latency_class = LatencyClass::Fixed;
        let prmt = mk_inst(
            2, "PRMT", "PRMT", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 7, 7, 0),
            FlowKind::Fallthrough, InstFlags::empty(), vec![reg_access(4, AccessKind::Def, AccessFlags::empty())],
        );
        let war_rep = verify_insts(&db, &[ldg, ldc, prmt], None, &pol, None);
        assert!(
            war_rep.hazards.iter().any(|h| {
                h.kind == HazardKind::FixedWar && h.prod_pc == Some(0) && h.cons_pc == 2 && h.required == 6
            }),
            "suppressed async reader must retain FixedWar across strong write: {:?}",
            war_rep.hazards
        );

        // 2) S2UR is excluded from stall-walk COVER_PIPE: waiting its cover barrier does not grant `covered = true`.
        let mut s2ur0 = mk_inst(
            0, "S2UR", "S2UR", PipeClass::Udp, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(1, 7, 7, 0),
            FlowKind::Fallthrough, InstFlags::empty(), vec![sass_ir::Access {
                cell: CellId::UReg(5),
                port: PortId::Dst { op: 0, word: 0 },
                kind: AccessKind::Def,
                flags: AccessFlags::SCOREBOARD_COVERABLE,
                reuse_slot: None,
                reuse_flagged: false,
            }],
        );
        s2ur0.cover_pipe = CoverPipe::S2ur;
        let mut s2ur1 = mk_inst(
            1, "S2UR", "S2UR", PipeClass::Udp, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(2, 1, 7, 0),
            FlowKind::Fallthrough, InstFlags::empty(), vec![sass_ir::Access {
                cell: CellId::UReg(6),
                port: PortId::Dst { op: 0, word: 0 },
                kind: AccessKind::Def,
                flags: AccessFlags::SCOREBOARD_COVERABLE,
                reuse_slot: None,
                reuse_flagged: false,
            }],
        );
        s2ur1.cover_pipe = CoverPipe::S2ur;
        let uimad = mk_inst(
            2, "UIMAD", "UIMAD", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, ctrl_bars(1, 7, 7, 2),
            FlowKind::Fallthrough, InstFlags::empty(), vec![
                sass_ir::Access {
                    cell: CellId::UReg(5),
                    port: PortId::Dst { op: 0, word: 0 },
                    kind: AccessKind::Def,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                },
                sass_ir::Access {
                    cell: CellId::UReg(5),
                    port: PortId::Src { op: 0, word: 0 },
                    kind: AccessKind::Use,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                },
            ],
        );
        let s2ur_rep = verify_insts(&db, &[s2ur0, s2ur1, uimad], None, &pol, None);
        assert!(
            s2ur_rep.hazards.iter().any(|h| h.kind == HazardKind::FixedRaw && h.prod_pc == Some(0) && h.cons_pc == 2)
                && s2ur_rep.hazards.iter().any(|h| h.kind == HazardKind::FixedWaw && h.prod_pc == Some(0) && h.cons_pc == 2),
            "S2UR must not get stall-walk cover from another S2UR: {:?}",
            s2ur_rep.hazards
        );

        // 3) Only a clean window owes the filled floor. After two cycles the reader's own SB0
        // covers it, but a later setter of SB0 cannot cover a reader with no read queue.
        let syncs_at = |stall: u8| mk_inst(
            0, "SYNCS", "SYNCS.PHASECHK.TRANS64", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always,
            ctrl_bars(stall, 0, 7, 0), FlowKind::Fallthrough, InstFlags::empty(), vec![sass_ir::Access {
                cell: CellId::UReg(10),
                port: PortId::Src { op: 0, word: 0 },
                kind: AccessKind::Use,
                flags: AccessFlags::ASYNC_READ,
                reuse_slot: None,
                reuse_flagged: false,
            }],
        );
        let ldtm_at = |pc| mk_inst(
            pc, "LDTM", "LDTM", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, ctrl_bars(1, 7, 7, 1),
            FlowKind::Fallthrough, InstFlags::empty(), vec![sass_ir::Access {
                cell: CellId::UReg(10),
                port: PortId::Dst { op: 0, word: 0 },
                kind: AccessKind::Def,
                flags: AccessFlags::empty(),
                reuse_slot: None,
                reuse_flagged: false,
            }],
        );
        let keeps_war = |db: &TimingDb, prog: &[TypedInst]| {
            verify_insts(db, prog, None, &pol, None).hazards.iter().any(|h| {
                h.kind == HazardKind::FixedWar && h.prod_pc == Some(0) && h.cons_sig == "LDTM" && h.required == 8
            })
        };
        assert!(keeps_war(&db, &[syncs_at(1), ldtm_at(1)]));
        assert!(!keeps_war(&db, &[syncs_at(2), ldtm_at(1)]));
        let setter = mk_inst(
            1, "SYNCS", "SYNCS.PHASECHK.TRANS64", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always,
            ctrl_bars(1, 0, 7, 0), FlowKind::Fallthrough, InstFlags::empty(), vec![],
        );
        assert!(keeps_war(&db, &[syncs_at(1), setter, ldtm_at(2)]), "ReadCoverQueue::None granted a queue cover");

        db.bundle.as_mut().unwrap().strict_war.insert(syncs_pair.into(), 8);
        for stall in [1, 2] {
            assert!(keeps_war(&db, &[syncs_at(stall), ldtm_at(1)]), "strict floor lost after {stall} cycles");
        }
    }

    #[test]
    fn issue_6095_opaque_law_windows_catch_dadd_call_rel_hmma_call_abs_and_hmma_bpt() {
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let law_p = isa.join("timing/law.json");
        let sr_p = isa.join("tools/stall/silicon_rules.json");
        let db80 = TimingDb::load(Arch::Sm80, Some(&law_p), Some(&sr_p)).unwrap();
        let db120 = TimingDb::load(Arch::Sm120a, Some(&law_p), Some(&sr_p)).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let r2_def = reg_access(2, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE);

        // 1) DADD -> CALL.REL (sm_80, SB_RAW_LAW): must emit `opaque_law` even when the callee is in the stream.
        let mut dadd = mk_inst(
            0, "DADD", "DADD", PipeClass::Fp64, LatencyClass::Scoreboard, Guard::Always,
            ctrl_bars(1, 0, 7, 0), FlowKind::Fallthrough, InstFlags::SB_RAW_LAW, vec![r2_def],
        );
        dadd.pipe = PipeClass::Fp64;
        let mut call_rel = mk_inst(
            1, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Call, InstFlags::FLOW_BREAK, vec![],
        );
        call_rel.branch_target = Some(16 * 2); // callee at pc=3
        let exit = mk_inst(
            2, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
        );
        let ret = mk_inst(
            3, "RET", "RET.REL.NODEC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Ret, InstFlags::FLOW_BREAK, vec![],
        );
        let rep_dadd = verify_insts(&db80, &[dadd.clone(), call_rel.clone(), exit.clone(), ret], None, &pol, None);
        let dadd_bound = db80.opaque_law_bound(&dadd).expect("sm_80 DADD law bound");
        assert!(
            rep_dadd.hazards.iter().any(|h| {
                h.kind == HazardKind::ScoreboardFixedLawRaw
                    && h.provenance == "opaque_law"
                    && h.prod_pc == Some(0)
                    && h.cons_pc == 1
                    && h.observed == 2
                    && h.required == dadd_bound
            }),
            "DADD -> CALL.REL must emit opaque_law hazard bound={dadd_bound}: {:?}",
            rep_dadd.hazards
        );

        // 2) HMMA -> CALL.ABS (sm_120a, unheld warp-MMA).
        let hmma = mk_inst(
            0, "HMMA", "HMMA.16816.F16", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always,
            ctrl_bars(2, 7, 7, 0), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_def],
        );
        let call_abs = mk_inst(
            1, "CALL", "CALL.ABS.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Call, InstFlags::FLOW_BREAK, vec![],
        );
        let rep_abs = verify_insts(&db120, &[hmma, call_abs, exit.clone()], None, &pol, None);
        let hmma_bound = db120.opaque_law_bound(&mk_inst(
            0, "HMMA", "HMMA.16816.F16", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always,
            ctrl_bars(2, 7, 7, 0), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_def],
        )).expect("sm_120a HMMA law bound");
        assert!(
            rep_abs.hazards.iter().any(|h| {
                h.kind == HazardKind::ScoreboardFixedLawRaw
                    && h.provenance == "opaque_law"
                    && h.prod_pc == Some(0)
                    && h.cons_pc == 1
                    && h.observed == 3
                    && h.required == hmma_bound
            }),
            "HMMA -> CALL.ABS must emit opaque_law hazard bound={hmma_bound}: {:?}",
            rep_abs.hazards
        );

        // 3) HMMA.SP -> BPT (sm_120a).
        let hmma_sp = mk_inst(
            0, "HMMA", "HMMA.16832.F16.SP", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Fallthrough, InstFlags::empty(), vec![r2_def],
        );
        let bpt = mk_inst(
            1, "BPT", "BPT.DRAIN", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Trap, InstFlags::empty(), vec![],
        );
        let rep_bpt = verify_insts(&db120, &[hmma_sp.clone(), bpt, exit], None, &pol, None);
        let sp_bound = db120.opaque_law_bound(&hmma_sp).expect("sm_120a HMMA.SP law bound");
        assert!(
            rep_bpt.hazards.iter().any(|h| {
                h.kind == HazardKind::ScoreboardFixedLawRaw
                    && h.provenance == "opaque_law"
                    && h.prod_pc == Some(0)
                    && h.cons_pc == 1
                    && h.observed == 2
                    && h.required == sp_bound
            }),
            "HMMA.SP -> BPT must emit opaque_law hazard bound={sp_bound}: {:?}",
            rep_bpt.hazards
        );
    }

    /// Python's law producers take every root in `stall_rows.unheld_mma_roots`, OMMA included
    /// (`law_windows.law_producer_rows`), so an OMMA writing R4 at stall 1, then `CALL.REL.NOINC` at stall 1, is a
    /// raw-law record at OMMA's arch-wide law (sm_120a's `OMMA.F16|*|R|d0h0|*` position family floor, 28 cycles).
    #[test]
    fn issue_6095_omma_opens_an_opaque_law_window() {
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let law_p = isa.join("timing/law.json");
        let sr_p = isa.join("tools/stall/silicon_rules.json");
        let db120 = TimingDb::load(Arch::Sm120a, Some(&law_p), Some(&sr_p)).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let omma = mk_inst(
            0, "OMMA", "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", PipeClass::Tensor, LatencyClass::Fixed, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Fallthrough, InstFlags::empty(),
            vec![reg_access(4, AccessKind::Def, AccessFlags::empty())],
        );
        assert!(db120.is_law_window_producer(&omma), "OMMA must open a law window on sm_120a");
        let bound = db120.opaque_law_bound(&omma).expect("sm_120a OMMA law bound");
        assert!(bound >= 28, "OMMA's bound must cover its 28-cycle position family floor, got {bound}");
        let mut call_rel = mk_inst(
            1, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Call, InstFlags::FLOW_BREAK, vec![],
        );
        call_rel.branch_target = Some(16 * 2);
        let exit = mk_inst(
            2, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
        );
        let ret = mk_inst(
            3, "RET", "RET.REL.NODEC", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
            ctrl_bars(1, 7, 7, 0), FlowKind::Ret, InstFlags::FLOW_BREAK, vec![],
        );
        let rep = verify_insts(&db120, &[omma, call_rel, exit, ret], None, &pol, None);
        assert!(
            rep.hazards.iter().any(|h| {
                h.kind == HazardKind::ScoreboardFixedLawRaw
                    && h.provenance == "opaque_law"
                    && h.prod_pc == Some(0)
                    && h.cons_pc == 1
                    && h.observed == 2
                    && h.required == bound
            }),
            "OMMA -> CALL.REL must emit opaque_law hazard bound={bound}: {:?}",
            rep.hazards
        );
    }

    /// Python's opaque law walk skips a producer or an opaque row only when its text never runs (`@!PT`;
    /// `law_windows.law_producer_rows` and `_law_opaque_records`), so a row under `@UP0` on the fall-through side of
    /// `@UP0 BRA`, which the uniform predicate analysis proves false, still opens or ends a window there.
    #[test]
    fn issue_6095_opaque_law_windows_skip_only_rows_that_never_run() {
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let law_p = isa.join("timing/law.json");
        let sr_p = isa.join("tools/stall/silicon_rules.json");
        let db80 = TimingDb::load(Arch::Sm80, Some(&law_p), Some(&sr_p)).unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let up0 = Guard::Pred { cell: CellId::UPred(0), negated: false, uniform: true };
        let dadd = |idx: u32, guard: Guard| {
            mk_inst(
                idx, "DADD", "DADD", PipeClass::Fp64, LatencyClass::Scoreboard, guard, ctrl_bars(1, 0, 7, 0),
                FlowKind::Fallthrough, InstFlags::SB_RAW_LAW,
                vec![reg_access(2, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE)],
            )
        };
        // `@UP0 BRA` from row `idx` to row 4: its fall-through edge proves UP0 false.
        let bra_up0 = |idx: u32| {
            let mut bra = mk_inst(
                idx, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, up0, ctrl_bars(1, 7, 7, 0),
                FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![],
            );
            bra.branch_target = Some(i64::from(4 - idx) * 16);
            bra
        };
        let call_abs = |idx: u32, guard: Guard| {
            mk_inst(
                idx, "CALL", "CALL.ABS.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly, guard, ctrl_bars(1, 7, 7, 0),
                FlowKind::Call, InstFlags::FLOW_BREAK, vec![],
            )
        };
        let exit = |idx: u32| {
            mk_inst(
                idx, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl_bars(1, 7, 7, 0),
                FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
            )
        };
        let bound = db80.opaque_law_bound(&dadd(0, Guard::Always)).expect("sm_80 DADD law bound");
        let has_window = |hazards: &[Hazard], prod_pc: u32, cons_pc: u32, observed: Cycles| {
            hazards.iter().any(|h| {
                h.kind == HazardKind::ScoreboardFixedLawRaw
                    && h.provenance == "opaque_law"
                    && h.prod_pc == Some(prod_pc)
                    && h.cons_pc == cons_pc
                    && h.observed == observed
                    && h.required == bound
            })
        };

        // The producer is the row under @UP0: `@UP0 BRA`, `@UP0 DADD R2`, `CALL.ABS`, EXIT, EXIT.
        let rep_prod = verify_insts(
            &db80,
            &[bra_up0(0), dadd(1, up0), call_abs(2, Guard::Always), exit(3), exit(4)],
            None,
            &pol,
            None,
        );
        assert!(
            has_window(&rep_prod.hazards, 1, 2, 2),
            "@UP0 DADD -> CALL.ABS must emit opaque_law hazard bound={bound}: {:?}",
            rep_prod.hazards
        );

        // The opaque row is the row under @UP0: `DADD R2`, `@UP0 BRA`, `@UP0 CALL.ABS`, EXIT, EXIT.
        let rep_opaque = verify_insts(
            &db80,
            &[dadd(0, Guard::Always), bra_up0(1), call_abs(2, up0), exit(3), exit(4)],
            None,
            &pol,
            None,
        );
        assert!(
            has_window(&rep_opaque.hazards, 0, 2, 3),
            "DADD -> @UP0 CALL.ABS must emit opaque_law hazard bound={bound}: {:?}",
            rep_opaque.hazards
        );
    }

    #[test]
    fn k2646_read_barrier_skips_fixed_war_on_ureg_addr_operand() {
        let mut db = TimingDb::load(Arch::Sm103a, None, None).unwrap();
        let mut bundle = MinedBundle {
            arch: "sm_103a".into(),
            ..Default::default()
        };
        bundle.pipe_pooled.insert("SYNCS|Adu|Udp|UR".into());
        bundle.classmax_war.insert("Adu|UR".into(), 2);
        db.bundle = Some(bundle);
        let pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        let syncs_with_rb = |rb: u8| {
            mk_inst(
                0,
                "SYNCS",
                "SYNCS.PHASECHK.TRANS64.TRYWAIT",
                PipeClass::Adu,
                LatencyClass::Scoreboard,
                Guard::Always,
                ctrl_bars(1, 4, rb, 0),
                FlowKind::Fallthrough,
                InstFlags::empty(),
                vec![sass_ir::Access {
                    cell: CellId::UReg(4),
                    port: PortId::Addr { op: 0, word: 0 },
                    kind: AccessKind::Use,
                    flags: AccessFlags::ADDRESS,
                    reuse_slot: None,
                    reuse_flagged: false,
                }],
            )
        };
        let ldcu = mk_inst(
            1,
            "LDCU",
            "LDCU.128",
            PipeClass::Udp,
            LatencyClass::Scoreboard,
            Guard::Always,
            ctrl_bars(2, 3, 7, 0),
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![sass_ir::Access {
                cell: CellId::UReg(4),
                port: PortId::Dst { op: 0, word: 0 },
                kind: AccessKind::Def,
                flags: AccessFlags::SCOREBOARD_COVERABLE | AccessFlags::WIDE_LO,
                reuse_slot: None,
                reuse_flagged: false,
            }],
        );
        let exit = mk_inst(
            2,
            "EXIT",
            "EXIT",
            PipeClass::Cbu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            ctrl_bars(1, 7, 7, 0),
            FlowKind::Exit,
            InstFlags::FLOW_BREAK,
            vec![],
        );

        let rep_rb3 = verify_insts(&db, &[syncs_with_rb(3), ldcu.clone(), exit.clone()], None, &pol, None);
        assert!(
            !rep_rb3.hazards.iter().any(|h| h.kind == HazardKind::FixedWar && h.cell == "UR4"),
            "read_bar=3 on UR4 reader must skip FixedWar: {:?}",
            rep_rb3.hazards
        );

        let rep_rb7 = verify_insts(&db, &[syncs_with_rb(7), ldcu, exit], None, &pol, None);
        assert!(
            rep_rb7.hazards.iter().any(|h| h.kind == HazardKind::FixedWar && h.cell == "UR4" && h.required >= 2),
            "read_bar=7 on UR4 reader must report FixedWar >=2: {:?}",
            rep_rb7.hazards
        );
    }

    #[test]
    fn verify_words_refuses_unattested_rw_row() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema = sass_schema_bin::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        let text = std::fs::read_to_string(root.join("schemas/sm_100a/samples.json")).unwrap();
        let pick = |prefix: &str| -> u128 {
            let start = text.find(&format!("\"{prefix}")).expect("variant prefix");
            let ih = text[start..].find("\"ic_hex\"").expect("ic_hex") + start;
            let q1 = text[ih..].find("\"0x").expect("0x quote") + ih + 3;
            let q2 = text[q1..].find('"').expect("closing quote") + q1;
            u128::from_str_radix(&text[q1..q2], 16).unwrap()
        };
        let lepc_bad = pick("LEPC_034E");
        let exit_word = pick("EXIT_");
        let mut db = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        db.bundle = Some(sass_timing_db::bundle::MinedBundle {
            arch: "sm_100a".into(),
            rw_rule_roots: Some(["LEPC", "EXIT"].into_iter().map(String::from).collect()),
            ..Default::default()
        });
        let pol = PolicyConfig::from_preset(sass_policy::PolicyPreset::Conservative);
        let rep = verify_words(&schema, &db, &[lepc_bad, exit_word], None, None, &pol, None);
        assert!(
            rep.hazards.iter().any(|h| h.kind == HazardKind::UnknownPairRefused && h.provenance == "rw_unattested"),
            "verify_words must report UnknownPairRefused/rw_unattested: {:?}",
            rep.hazards
        );

        let mut db_no_roots = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        db_no_roots.bundle = Some(sass_timing_db::bundle::MinedBundle {
            arch: "sm_100a".into(),
            rw_rule_roots: None,
            ..Default::default()
        });
        let rep_no_roots = verify_words(&schema, &db_no_roots, &[lepc_bad, exit_word], None, None, &pol, None);
        assert!(
            rep_no_roots.hazards.iter().any(|h| h.kind == HazardKind::UnknownPairRefused && h.provenance == "rw_unattested"),
            "standalone bundle missing rw_rule_roots must fail closed on RW_UNATTESTED: {:?}",
            rep_no_roots.hazards
        );

        let pol_allow = PolicyConfig {
            allow_guessed_rw: true,
            ..pol
        };
        let rep_allow = verify_words(&schema, &db, &[lepc_bad, exit_word], None, None, &pol_allow, None);
        assert!(
            !rep_allow.hazards.iter().any(|h| h.provenance == "rw_unattested"),
            "allow_guessed_rw=true must suppress rw_unattested refusal: {:?}",
            rep_allow.hazards
        );
        assert!(!rep_allow.guessed_rw.is_empty(), "allow_guessed_rw=true must record guessed_rw");
    }

    /// a rule root's form its rule does not cover is a guess, unless the reference's synth or learned tier
    /// answers it before the rule runs (`rw_rule_forms`), as its learned tier does `QSPC.E.L Pn, RZ, [Rn]`.
    #[test]
    fn a_rule_guess_the_tiers_answer_is_attested() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema = sass_schema_bin::load_or_compile_schema(Arch::Sm120a, &root.join("schemas/sm_120a"), None).unwrap();
        // QSPC.E.L P0, RZ, [R24.64+UR6+0x18], which `_qspc` does not cover
        let qspc = sass_schema_bin::decode_inst(&schema, 0, 0, 0x000000000c0003000000180618ff79aau128, false).unwrap();
        assert!(qspc.flags.contains(InstFlags::RW_RULE_GUESSED), "{}", qspc.full_sig);
        let form = sass_schema_bin::rw_synth_form_for_inst(&schema, &qspc).expect("the row's form");
        let refused = |rule_forms: Option<Vec<&str>>| {
            let mut db = TimingDb::load(Arch::Sm120a, None, None).unwrap();
            db.bundle = Some(MinedBundle {
                arch: "sm_120a".into(),
                rw_rule_roots: Some(["QSPC", "EXIT"].into_iter().map(String::from).collect()),
                rw_rule_forms: rule_forms.map(|f| f.into_iter().map(String::from).collect()),
                ..Default::default()
            });
            find_unattested_rw(&schema, &db, std::slice::from_ref(&qspc)).is_some()
        };
        assert!(refused(None), "no forms from the bridge: the guess is refused");
        let other = format!("{form},9.0");
        assert!(refused(Some(vec![other.as_str()])), "another form does not answer {form}");
        assert!(!refused(Some(vec![form.as_str()])), "a form the tiers answer is attested: {form}");
    }

    #[test]
    fn unbarriered_sb_raw_law_producer_fires_s1_except_fixed_lat_arch() {
        let db103 = TimingDb::load(Arch::Sm103a, None, None).unwrap();
        let db100 = TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(sass_policy::PolicyPreset::Conservative);

        let dadd = |pc: u32, dst_reg: u8, wb: u8, lc: LatencyClass| {
            let mut ins = mk_inst(
                pc,
                "DADD",
                "DADD",
                PipeClass::Fp64,
                lc,
                Guard::Always,
                CtrlWord {
                    stall: 1,
                    yield_bit: false,
                    write_bar: wb,
                    read_bar: 7,
                    wait_mask: 0,
                    reuse_mask: 0,
                },
                FlowKind::Fallthrough,
                InstFlags::SB_RAW_LAW,
                vec![
                    sass_ir::Access {
                        cell: CellId::Reg(dst_reg),
                        port: PortId::Dst { op: 0, word: 0 },
                        kind: AccessKind::Def,
                        flags: AccessFlags::empty(),
                        reuse_slot: None,
                        reuse_flagged: false,
                    },
                    sass_ir::Access {
                        cell: CellId::Reg(dst_reg + 1),
                        port: PortId::Dst { op: 0, word: 1 },
                        kind: AccessKind::Def,
                        flags: AccessFlags::empty(),
                        reuse_slot: None,
                        reuse_flagged: false,
                    },
                ],
            );
            ins.cover_pipe = CoverPipe::Fp64;
            ins.read_cover_queue = ReadCoverQueue::Fp64;
            ins
        };
        let fadd = |pc: u32, src_reg: u8, wait_mask: u8| {
            mk_inst(
                pc,
                "FADD",
                "FADD",
                PipeClass::Fma,
                LatencyClass::Fixed,
                Guard::Always,
                CtrlWord {
                    stall: 1,
                    yield_bit: false,
                    write_bar: 7,
                    read_bar: 7,
                    wait_mask,
                    reuse_mask: 0,
                },
                FlowKind::Fallthrough,
                InstFlags::empty(),
                vec![sass_ir::Access {
                    cell: CellId::Reg(src_reg),
                    port: PortId::Src { op: 1, word: 0 },
                    kind: AccessKind::Use,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                }],
            )
        };
        let nop = |pc: u32| {
            mk_inst(
                pc,
                "NOP",
                "NOP",
                PipeClass::Alu,
                LatencyClass::Fixed,
                Guard::Always,
                ctrl_s(1),
                FlowKind::Fallthrough,
                InstFlags::IS_NOP,
                Vec::new(),
            )
        };
        let exit = |pc: u32| {
            mk_inst(
                pc,
                "EXIT",
                "EXIT",
                PipeClass::Cbu,
                LatencyClass::Fixed,
                Guard::Always,
                ctrl_s(5),
                FlowKind::Exit,
                InstFlags::FLOW_BREAK,
                Vec::new(),
            )
        };

        let ir103_bad = vec![dadd(0, 32, 7, LatencyClass::Scoreboard), nop(1), nop(2), fadd(3, 32, 0), exit(4)];
        let rep103_bad = verify_insts(&db103, &ir103_bad, None, &pol, None);
        assert!(
            rep103_bad
                .hazards
                .iter()
                .any(|h| h.provenance == "scoreboard.S1_unbarriered" && h.cell == "R32"),
            "sm_103a unbarriered DADD->FADD must report scoreboard.S1_unbarriered: {:?}",
            rep103_bad.hazards
        );

        let ir103_cov = vec![
            dadd(0, 32, 7, LatencyClass::Scoreboard),
            dadd(1, 40, 0, LatencyClass::Scoreboard),
            nop(2),
            fadd(3, 32, 1),
            exit(4),
        ];
        let rep103_cov = verify_insts(&db103, &ir103_cov, None, &pol, None);
        assert!(
            !rep103_cov.hazards.iter().any(|h| h.provenance == "scoreboard.S1_unbarriered"),
            "covered sm_103a DADD->FADD must not report scoreboard.S1_unbarriered: {:?}",
            rep103_cov.hazards
        );

        let ir100 = vec![dadd(0, 32, 7, LatencyClass::Fixed), nop(1), nop(2), fadd(3, 32, 0), exit(4)];
        let rep100 = verify_insts(&db100, &ir100, None, &pol, None);
        assert!(
            !rep100.hazards.iter().any(|h| h.provenance == "scoreboard.S1_unbarriered"),
            "sm_100a fixed-latency DADD must not report S1_unbarriered: {:?}",
            rep100.hazards
        );
    }
}
