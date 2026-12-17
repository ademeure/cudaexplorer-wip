//! The machine model: every tunable SM parameter, per arch. The simulator
//! hardcodes no machine number.
//!
//! Each field's doc tags its source: `MEASURED` (microbenchmark, silicon or
//! nvdisasm), `DERIVED` (computed from a measured quantity) or `GUESS` (awaiting
//! calibration). Recalibration changes only this struct or `configs/<arch>.json`.
//! Each GUESS carries a note saying what would measure it, or why nothing here
//! can (L2 and DRAM are out of scope).
//!
//! Two cautions bind the tags: `MEASURED` does not always mean measured on
//! silicon here (some values cite a vendor forum or an architect's judgement),
//! and some fields name a quantity the silicon does not have (`result_latency`
//! is per-pipe here, but ALU latency measures as a producer→consumer pair
//! property), so no calibration makes them right.
//!
//! Defaults are a modern-Blackwell start; load a real arch with [`Config::from_json`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A warp is 32 lanes; a pipe with fewer lanes takes several cycles per warp.
pub const WARP_LANES: u64 = 32;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrontEnd {
    /// MEASURED: instructions issued per scheduler per cycle (1 on modern NV).
    pub dispatch_width: u32,
    /// MEASURED: warp schedulers per SM.
    pub schedulers_per_sm: u32,
    /// MEASURED: resident warp slots per scheduler (64/SM ÷ 4 = 16).
    pub warps_per_scheduler: u32,
    /// GUESS: decode/dispatch occupancy (cy); unmeasured and non-binding.
    /// Not identifiable: microbenchmarks measure issue cadence, a different
    /// quantity, so do not calibrate against it.
    pub decode_cycles: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipeCfg {
    /// MEASURED/GUESS: SIMD lanes (FMA 16 -> 2 cy/warp, 32 -> 1 cy/warp).
    /// The observable is the issue floor, not the lane count: microbenchmarks
    /// measure the floor, and a floor-2 pipe behaves as a half-rate shared SMSP
    /// resource; an unmeasured floor makes this a GUESS. Prefer `issue_interval`.
    pub lanes: u64,
    /// Busy-span cycles per warp-instruction (what the timeline draws); `None`
    /// derives it from `lanes`. Set only where lanes cannot express it (consumer
    /// FP64 64 cy, `uniform` 1). Not the mined `pipe_interval`: that is `issue_interval`.
    #[serde(default)]
    pub op_cycles: Option<u64>,
    /// Issue throughput: cycles before the pipe accepts the next instruction (the
    /// mined `pipe_interval`). It can be below the busy span when an op spans
    /// physical pipes (FFMA over lite+heavy: busy 2, interval 1); `None` = `op_cycles`.
    #[serde(default)]
    pub issue_interval: Option<u64>,
    /// GUESS where set: result latency (cy) when the stall pair tables lack it;
    /// `None` uses the schedule's per-instruction `latency`.
    /// Mis-specified: ALU latency measures as a pair property (4 cy same-class,
    /// 5 cross-class); the scheduler's pair tables have that shape, but they are
    /// mined from compiled code, not measured on silicon.
    #[serde(default)]
    pub result_latency: Option<u64>,
    /// Load/store/MIO pipes whose occupancy is data-dependent (owned by the MIO model).
    #[serde(default)]
    pub variable: bool,
    /// MIO/async pipes (LSU, TEX, MUFU/XU) read and write registers in spare bank
    /// cycles; math pipes take the banks first and never RF-stall (MIO versus
    /// non-MIO is the key difference).
    #[serde(default)]
    pub mio: bool,
    /// false takes the pipe off the timeline (ADU, CBU, misc): they bind only under
    /// dynamic contention, so their instructions pass with no pipe span.
    #[serde(default = "yes")]
    pub first_class: bool,
}

fn yes() -> bool {
    true
}

fn half() -> f64 {
    0.5
}

fn shared_lat() -> u64 {
    30
}

impl PipeCfg {
    pub fn new(lanes: u64) -> Self {
        PipeCfg { lanes, op_cycles: None, issue_interval: None,
                  result_latency: None, variable: false, mio: false, first_class: true }
    }
    fn minor(lanes: u64) -> Self {
        PipeCfg { lanes, op_cycles: None, issue_interval: None,
                  result_latency: None, variable: false, mio: false, first_class: false }
    }
    /// The mined `pipe_interval`; falls back to the busy span when unset.
    pub fn issue_interval(&self) -> u64 {
        self.issue_interval.unwrap_or_else(|| self.op_cycles())
    }
    /// The explicit `op_cycles`, else lanes vs the 32-wide warp.
    pub fn op_cycles(&self) -> u64 {
        self.op_cycles.unwrap_or_else(|| WARP_LANES.div_ceil(self.lanes.max(1)).max(1))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegFile {
    /// MEASURED: register banks per scheduler, bank = index mod 2, one
    /// 32-lane read or write per cycle each (not Volta's "2 ports per bank").
    pub banks: u32,
    /// DERIVED: reads spread over a 2-cycle window, so 4 land before a same-bank
    /// conflict serialises.
    pub read_window_cycles: u32,
    /// Assumed: a buffer of >= 1 entry prefetches the next reads into
    /// spare bank slots.
    pub prefetch_buffer_entries: u32,
    /// GUESS: extra cycles when reads exceed the bank budget, charged only to async
    /// pipes; `reuse` operands skip the banks, write conflicts are not modelled.
    /// Superseded and not wired: on sm_120a and sm_89 the measured issue floor is
    /// max(pipe_floor, even reads, odd reads), which binds on plain math ops too.
    pub bank_conflict_cost: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Memory {
    /// GUESS: MIO queue entries before a new MIO op stalls the scheduler.
    /// The depth is unmeasured: microbenchmarks give the saturated drain rate
    /// (STS = max(2 + 2·ndw, 2·degree)), not the depth; sm_120a's 24 is a fit.
    pub mio_queue_depth: u32,
    /// GUESS: MIO ops the LSU starts per cycle.
    /// Taken from a forum post. LDG.E issue measures 4.00 cy/op flat; the LSU's
    /// own start rate is unmeasured.
    pub lsu_drain_per_cy: u32,
    /// GUESS: LSU transactions per cycle, distinct from DRAM bandwidth.
    /// Unmeasured and unmeasurable here (L2 and DRAM are out of scope), so a
    /// candidate for removal.
    pub lsu_throughput: f64,
    /// MEASURED/GUESS: shared-memory (LDS/LDSM) load-use latency, fixed (no hierarchy roll).
    /// Measurable with a dependent-load ladder; sm_120a's 34 is measured, the
    /// default 30 is a guess.
    #[serde(default = "shared_lat")]
    pub shared_latency: u64,
    /// GUESS: L1 global hit latency (cy).
    /// Measurable with a dependent-load ladder over an L1-resident buffer; the
    /// most valuable memory measurement not yet taken.
    pub l1_latency: u64,
    /// GUESS: L2 hit latency (cy).
    /// Out of scope; better an Option whose None refuses.
    pub l2_latency: u64,
    /// GUESS: DRAM latency range (cy), sampled uniformly without a trace.
    /// Out of scope, and an invented distribution; a candidate for removal.
    pub dram_latency: (u64, u64),
    /// GUESS: fraction of loads hitting L1.
    /// A workload property, not a machine constant: better taken from a trace,
    /// or refused.
    #[serde(default = "half")]
    pub l1_hit_rate: f64,
    /// GUESS: fraction of L1 misses served by L2.
    /// Not a machine constant, and out of scope; a candidate for removal.
    pub l2_hit_rate: f64,
    /// GUESS: DRAM bandwidth per SM share (bytes/cycle).
    /// Out of scope; a datasheet figure, not a measurement, and a candidate for removal.
    pub dram_bw_bytes_per_cy: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchedPolicy {
    /// "gto" | "rr" | "lrr", informational only: the engine arbitrates oldest-first.
    /// The policy is measured and the configs say "gto"; wire it or delete it.
    pub issue_policy: String,
    /// GUESS: per-branch P(taken) without a silicon trace.
    /// A workload parameter. The taken-branch redirect cost measures 10.0 cy;
    /// remove this unless a trace supplies it.
    pub branch_taken_rate: f64,
    /// Seed for reproducible randomness.
    pub rng_seed: u64,
    /// Per-warp issue cap against runaway loops; 0 = the engine default (2M).
    #[serde(default)]
    pub max_warp_issues: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub arch: String,
    pub front: FrontEnd,
    /// Per-pipe config by short name ("fma", "fp64", "lsu", …).
    pub pipes: BTreeMap<String, PipeCfg>,
    pub rf: RegFile,
    pub mem: Memory,
    pub sched: SchedPolicy,
}

impl Config {
    pub fn from_json(s: &str) -> anyhow::Result<Self> {
        Ok(serde_json::from_str(s)?)
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }

    /// Busy cycles for a pipe name; 1 for an unknown pipe.
    pub fn op_cycles(&self, pipe: &str) -> u64 {
        self.pipes.get(pipe).map(PipeCfg::op_cycles).unwrap_or(1)
    }
}

impl Default for Config {
    /// A modern-NV start; GUESS fields are directional until calibrated.
    fn default() -> Self {
        let mut pipes = BTreeMap::new();
        // Per-scheduler pipes. A 16-wide math pipe is busy 2 cy per warp; the mined
        // `issue_interval` can be smaller when an op spans two physical pipes.
        // FP32 is a lite + heavy pair (SM86+): `fma` (FFMA/FADD/FMUL) uses either, so
        // 1/cy; `fmaheavy` (IMAD) is heavy-only, 1 per 2 cy. `alu` is the simple-integer
        // datapath. Consumer parts do not unify INT32 and FP32.
        let mut fma = PipeCfg::new(16);
        fma.issue_interval = Some(1);
        pipes.insert("fma".into(), fma);
        for p in ["fmaheavy", "alu"] {
            pipes.insert(p.to_string(), PipeCfg::new(16));
        }
        // Uniform is per-warp scalar, 1 cy.
        let mut uni = PipeCfg::new(32);
        uni.op_cycles = Some(1);
        pipes.insert("uniform".into(), uni);
        // FP64: 16 lanes on datacenter parts; consumer parts set 64 cy per arch.
        pipes.insert("fp64".into(), PipeCfg::new(16));
        pipes.insert("tensor".into(), PipeCfg::new(8)); // GUESS (MMA is latency-based)
        let mut xu = PipeCfg::new(4); // SFU/MUFU ~4-wide → 8 cy/warp (busy span)
        xu.mio = true;
        pipes.insert("xu".into(), xu);
        // ADU / CBU / misc are not first-class on the timeline; see `first_class`.
        for p in ["adu", "cbu", "misc"] {
            pipes.insert(p.to_string(), PipeCfg::minor(32));
        }
        // LSU/TEX: MIO pipes with variable occupancy and async RF access.
        let mut lsu = PipeCfg::new(32);
        lsu.variable = true;
        lsu.mio = true;
        pipes.insert("lsu".into(), lsu);
        let mut tex = PipeCfg::new(32);
        tex.variable = true;
        tex.mio = true;
        pipes.insert("tex".into(), tex);

        Config {
            arch: "sm_100a".into(),
            front: FrontEnd {
                dispatch_width: 1,
                schedulers_per_sm: 4,
                warps_per_scheduler: 16,
                decode_cycles: 1, // GUESS
            },
            pipes,
            rf: RegFile {
                banks: 2,
                read_window_cycles: 2,      // DERIVED (16-wide ALU / 32-wide warp)
                prefetch_buffer_entries: 1, // assumed (≥1)
                bank_conflict_cost: 1,      // GUESS (MIO-only; never stalls math)
            },
            mem: Memory {
                mio_queue_depth: 8,     // GUESS
                lsu_drain_per_cy: 1,    // MEASURED (NVIDIA forum: 1 inst/cy SM-wide)
                lsu_throughput: 16.0,   // GUESS (16 threads/cy; 32 on datacenter)
                shared_latency: 30,     // GUESS (LDS on-chip; sm_120a silicon = 34)

                // Round, conservative values, rounded up for sm_100a; per-arch ones
                // come from the generator.
                l1_latency: 35,         // GUESS
                l2_latency: 350,        // GUESS
                dram_latency: (500, 900), // GUESS
                l1_hit_rate: 0.5,       // GUESS (workload-dependent)
                l2_hit_rate: 0.5,       // GUESS
                dram_bw_bytes_per_cy: 29.0, // DERIVED (per-SM share)
            },
            sched: SchedPolicy {
                issue_policy: "gto".into(),
                branch_taken_rate: 0.5, // GUESS
                rng_seed: 0x5eed,
                max_warp_issues: 0, // 0 ⇒ engine default (2M)
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fma_pipe_is_two_cycles_per_warp() {
        let c = Config::default();
        assert_eq!(c.op_cycles("fma"), 2); // 32-wide warp / 16-lane FMA pipe
        assert_eq!(c.op_cycles("adu"), 1); // 32-lane → 1 cy
        assert_eq!(c.op_cycles("fp64"), 2); // 16-lane datacenter FP64 → 2 cy
        assert_eq!(c.op_cycles("uniform"), 1); // per-warp scalar
        // FFMA is busy 2 cy but issues 1/cy, so FFMAs one cycle apart are legal.
        let fma = c.pipes.get("fma").unwrap();
        assert_eq!(fma.op_cycles(), 2);
        assert_eq!(fma.issue_interval(), 1);
    }

    #[test]
    fn sm_120a_is_silicon_grounded() {
        // configs/sm_120a.json carries values measured on sm_120a silicon;
        // this fails if a regen drops the override in tools/stall/gen_sm_config.py.
        let c = Config::from_json(include_str!("../configs/sm_120a.json")).unwrap();
        let xu = c.pipes.get("xu").expect("xu pipe");
        assert_eq!(xu.issue_interval, Some(8), "XU throughput = measured 8 cy/op");
        assert_eq!(xu.result_latency, Some(18), "XU (MUFU) latency = measured 18 cy");
        assert_eq!(c.mem.shared_latency, 34, "LDS = measured 34 cy");
        assert_eq!(c.mem.l1_latency, 38, "L1 = measured 38 cy");
        assert_eq!(c.mem.l2_latency, 348, "L2 = measured 348 cy");
        assert_eq!(c.mem.dram_latency, (508, 907), "DRAM = measured 256MB..1GB span");
        assert_eq!(c.mem.mio_queue_depth, 24, "MIO depth = measured LDG knee");
    }

    #[test]
    fn config_round_trips_through_json() {
        let c = Config::default();
        let j = c.to_json();
        let back = Config::from_json(&j).unwrap();
        assert_eq!(back.arch, c.arch);
        assert_eq!(back.op_cycles("fma"), 2);
    }
}
