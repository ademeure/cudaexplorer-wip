//! Phase 3: the multi-warp, event-driven SM engine.
//!
//! With one warp and no contention it reproduces `single_warp::run`
//! cycle-for-cycle (the differential gate). Each warp replays its own static
//! schedule; the engine adds inter-warp physics: execution-pipe contention
//! (lite+heavy FP32, IMAD heavy-only, packed ops on both), one dispatch slot per
//! scheduler, per-warp scoreboards with memory latency, and one SM-wide MIO
//! queue draining `lsu_drain_per_cy` ops per cycle. Not yet modelled: a true GTO
//! arbiter (the policy is oldest-first) and the RF MIO-spare-cycle delay.
//!
//! A min-heap of `(cycle, warp)` wake-ups keeps the work O(issues + blocks),
//! never O(cycles).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, BTreeMap};

use crate::config::{Config, PipeCfg};
use crate::program::{Inst, Program};
use crate::single_warp::{is_terminator, occupancy, result_latency};
use crate::trace::{Trace, TrackKind};
use crate::{Metrics, TraceMode};

/// Packed FP32 ops that occupy both the lite and heavy pipe; extend per evidence.
const PACKED_BOTH_PIPES: &[&str] = &["FFMA2", "HMUL2"];

/// A physical pipe to book and the cycles until it accepts the next
/// instruction. Borrowed: `plan()` runs per issue on the hot path.
type Booking<'a> = (&'a str, u64);
/// At most two physical pipes are ever booked (the packed FFMA2/HMUL2 case).
type Bookings<'a> = [Option<Booking<'a>>; 2];

/// What an instruction needs from the pipes this cycle.
enum Plan<'a> {
    /// Book these pipes (empty = ungated: NOP, variable LSU/TEX, demoted ops).
    Ready(Bookings<'a>),
    /// The pipe(s) are busy; retry at this cycle.
    Blocked(u64),
}

/// Resolve an instruction's pipe demand: FFMA (`fma`) prefers lite and
/// overflows to heavy, IMAD (`fmaheavy`) is heavy-only, FFMA2/HMUL2 take both.
fn plan<'a>(inst: &'a Inst, cfg: &Config, free_at: &BTreeMap<String, u64>, clock: u64) -> Plan<'a> {
    let pc = cfg.pipes.get(&inst.pipe);
    // Ungated: no pipe span, or variable MIO occupancy owned by the MIO model.
    if occupancy(cfg, inst) == 0 || pc.is_some_and(|p| p.variable) {
        return Plan::Ready([None, None]);
    }
    let free = |p: &str| free_at.get(p).copied().unwrap_or(0);
    let span = |p: &str| cfg.pipes.get(p).map_or(2, PipeCfg::op_cycles); // lite/heavy busy span

    match inst.pipe.as_str() {
        "fma" if PACKED_BOTH_PIPES.contains(&inst.root.as_str()) => {
            // Packed: retry when the later of lite and heavy frees.
            let (l, h) = (free("fmalite"), free("fmaheavy"));
            if l <= clock && h <= clock {
                Plan::Ready([Some(("fmalite", span("fma"))),
                             Some(("fmaheavy", span("fma")))])
            } else {
                Plan::Blocked(l.max(h))
            }
        }
        "fma" => {
            // FFMA/FADD/FMUL: prefer lite, overflow to heavy (either pipe).
            if free("fmalite") <= clock {
                Plan::Ready([Some(("fmalite", span("fma"))), None])
            } else if free("fmaheavy") <= clock {
                Plan::Ready([Some(("fmaheavy", span("fma"))), None])
            } else {
                Plan::Blocked(free("fmalite").min(free("fmaheavy")))
            }
        }
        "fmaheavy" => {
            // IMAD: heavy only.
            let h = free("fmaheavy");
            if h <= clock {
                Plan::Ready([Some(("fmaheavy", span("fmaheavy"))), None])
            } else {
                Plan::Blocked(h)
            }
        }
        // One logical pipe: gate by the mined issue_interval, which already folds in
        // its physical copies.
        other => {
            let iv = pc.map(PipeCfg::issue_interval).unwrap_or(1).max(1);
            let f = free(other);
            if f <= clock {
                Plan::Ready([Some((other, iv)), None])
            } else {
                Plan::Blocked(f)
            }
        }
    }
}

/// Per-warp replay state.
struct Warp<'a> {
    insts: &'a [Inst],
    pc: usize,
    done: bool,
    end_cy: u64,      // cycle this warp finishes (after its terminator's stall)
    eligible_at: u64,
    /// Last issue cycle; the arbiter prefers the warp idle longest.
    last_issue: u64,
    issued_count: u64, // instructions this warp has issued — bounds runaway loops.
}

/// Default per-warp issue cap, so a loop that never exits still terminates.
/// Override with `SchedPolicy.max_warp_issues`; lower it for a full trace of a
/// looping kernel (`TraceMode::All` makes one span per issue).
const DEFAULT_MAX_WARP_ISSUES: u64 = 2_000_000;

/// A seeded branch coin (`branch_taken_rate`): each crossing, at a distinct issue
/// count, gets a fresh reproducible outcome.
fn branch_taken(cfg: &Config, warp: usize, n: u64) -> bool {
    let h = splitmix64(cfg.sched.rng_seed ^ 0xB5B5_0000 ^ ((warp as u64) << 40) ^ n);
    let u = (h >> 11) as f64 / (1u64 << 53) as f64;
    u < cfg.sched.branch_taken_rate
}

/// splitmix64, for reproducible per-load randomness.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Per-load latency from the L1/L2/DRAM hierarchy, seeded by `rng_seed ^ warp ^
/// pc ^ issued_count`, as (latency, level).
fn mem_latency(cfg: &Config, warp: usize, pc: usize, issued: u64, is_shared: bool) -> (u64, &'static str) {
    let m = &cfg.mem;
    // Shared memory is on-chip SRAM: fixed latency.
    if is_shared {
        return (m.shared_latency, "shared");
    }
    let h = splitmix64(cfg.sched.rng_seed
        ^ ((warp as u64) << 32)
        ^ (pc as u64).wrapping_mul(0x0100_0000_01B3)
        ^ issued.wrapping_mul(0x9E37_79B9));
    let u = (h >> 11) as f64 / (1u64 << 53) as f64; // [0,1)
    if u < m.l1_hit_rate {
        (m.l1_latency, "L1")
    } else if u < m.l1_hit_rate + (1.0 - m.l1_hit_rate) * m.l2_hit_rate {
        (m.l2_latency, "L2")
    } else {
        let (lo, hi) = m.dram_latency;
        let span = hi.saturating_sub(lo).max(1);
        let u2 = (splitmix64(h) >> 11) as f64 / (1u64 << 53) as f64;
        (lo + (u2 * span as f64) as u64, "DRAM")
    }
}

/// A warp finished: decrement the scheduler and SM in-flight counts (emission only).
fn dec_inflight<F: Fn(u64, u64) -> bool>(tr: &mut Trace, sch: &mut Sched, clock: u64,
        in_win: &F, sm_active: &mut u32, sm_active_ctr: u32) {
    sch.inflight = sch.inflight.saturating_sub(1);
    *sm_active = sm_active.saturating_sub(1);
    if in_win(clock, clock + 1) {
        tr.counter(sch.inflight_ctr, clock, sch.inflight as f64);
        tr.counter(sm_active_ctr, clock, *sm_active as f64);
    }
}

/// One warp scheduler: its warps, physical pipes, dispatch slot and trace rows.
/// The SM is `schedulers_per_sm` of these plus a shared MIO queue and memory.
struct Sched {
    free_at: BTreeMap<String, u64>, // physical pipe → next-free cycle
    cur_cycle: u64,                 // dispatch slot: the cycle `cur_issues` counts
    cur_issues: u32,
    issued: u64,
    group: String,                  // trace process group ("scheduler N")
    warp_tracks: BTreeMap<usize, u32>,
    pipe_tracks: BTreeMap<String, u32>, // physical pipe → track (lazy)
    ipc_ctr: u32,
    inflight: u32,    // warps started-but-not-done (the latency-hiding headroom)
    inflight_ctr: u32,
    decode_track: u32, // per-scheduler instruction decode (every issue, NOPs incl.)
    rf_track: u32,     // per-scheduler register-file read ports (operand collector)
}

/// Metrics only, no trace: the fast path for large sweeps.
pub fn metrics(programs: &[&Program], cfg: &Config) -> Metrics {
    run_opts(programs, cfg, TraceMode::None).1
}

/// The full trace plus metrics.
pub fn run(programs: &[&Program], cfg: &Config) -> (Trace, Metrics) {
    run_opts(programs, cfg, TraceMode::All)
}

/// Run one program per warp. Metrics are always exact; the trace follows `mode`
/// (`None` for sweeps, `Window` for a cycle slice). Per scheduler it has warp
/// and pipe lanes, plus an "SM shared" group (MIO, memory, queue depth), with
/// flow arrows from each instruction to the pipe or MIO slot it used.
pub fn run_opts(programs: &[&Program], cfg: &Config, mode: TraceMode) -> (Trace, Metrics) {
    let mut tr = Trace::new();
    let emitting = !matches!(mode, TraceMode::None);
    let in_win = |t0: u64, t1: u64| match mode {
        TraceMode::None => false,
        TraceMode::All => true,
        TraceMode::Window(a, b) => t0 < b && t1 > a,
    };
    let mut warps: Vec<Warp> = programs
        .iter()
        .map(|p| {
            // The full program: control flow decides where it stops.
            Warp { insts: &p.insts[..], pc: 0, done: false, end_cy: 0, eligible_at: 0,
                   last_issue: 0, issued_count: 0 }
        })
        .collect();

    let n_sched = (cfg.front.schedulers_per_sm.max(1)) as usize;
    let dispatch_width = cfg.front.dispatch_width.max(1);
    let sched_of = |w: usize| w % n_sched;

    // One process group per scheduler; tracks only when emitting.
    let mut scheds: Vec<Sched> = Vec::with_capacity(n_sched);
    for s in 0..n_sched {
        let group = format!("scheduler {s}");
        let (ipc_ctr, inflight_ctr, decode_track, rf_track, warp_tracks) = if emitting {
            // Top to bottom: decode, warps, RF read ports, pipes (lazy), counters.
            let dec = tr.track_in(&group, "decode", TrackKind::Thread, None);
            let mut wt = BTreeMap::new();
            for (w, _) in warps.iter().enumerate().filter(|(w, _)| sched_of(*w) == s) {
                wt.insert(w, tr.track_in(&group, format!("warp {w}"), TrackKind::Thread, None));
            }
            let rf = tr.track_in(&group, "RF read ports (2 banks)", TrackKind::Thread, None);
            let ipc = tr.track_in(&group, "IPC (issued/cy)", TrackKind::Counter, None);
            let inf = tr.track_in(&group, "warps in flight", TrackKind::Counter, None);
            (ipc, inf, dec, rf, wt)
        } else {
            (0, 0, 0, 0, BTreeMap::new())
        };
        scheds.push(Sched { free_at: BTreeMap::new(), cur_cycle: u64::MAX, cur_issues: 0,
            issued: 0, group, warp_tracks, pipe_tracks: BTreeMap::new(), ipc_ctr,
            inflight: 0, inflight_ctr, decode_track, rf_track });
    }
    let decode_cycles = cfg.front.decode_cycles.max(1);
    // Operand reads spread over `read_window_cycles`; bank = register index mod
    // `banks`. Reuse-cached reads skip it.
    let rf_window = cfg.rf.read_window_cycles.max(1) as u64;
    let rf_banks = cfg.rf.banks.max(1) as usize;
    // The per-SM layer: MIO queue and LSU drain, memory in flight, queue depth,
    // SM-wide IPC and active warps.
    let (mio_lane, mem_lane, mioq_ctr, sm_ipc_ctr, sm_active_ctr) = if emitting {
        (tr.track_in("SM shared", "MIO queue (enqueue→drain)", TrackKind::Thread, None),
         tr.track_in("SM shared", "memory in-flight (L1/L2/DRAM)", TrackKind::Async, None),
         tr.track_in("SM shared", "MIO queue depth", TrackKind::Counter, None),
         tr.track_in("SM shared", "SM IPC (all schedulers)", TrackKind::Counter, None),
         tr.track_in("SM shared", "SM warps in flight", TrackKind::Counter, None))
    } else {
        (0, 0, 0, 0, 0)
    };
    let mut sm_active: u32 = 0;

    let mut pipe_busy: BTreeMap<String, u64> = BTreeMap::new();
    // Scoreboard release cycle per (warp, barrier). wrtdb releases at completion +
    // latency, readb once operands are consumed; `watdb` waiters wait for it.
    let mut bar_release: BTreeMap<(usize, u8), u64> = BTreeMap::new();
    let mut issued: usize = 0;
    // Emission only: last writer of each register per warp, for RAW arrows and the
    // tooltip's "R5←#12".
    let mut last_writer: Vec<BTreeMap<String, (usize, usize)>> =
        if emitting { vec![BTreeMap::new(); warps.len()] } else { Vec::new() };

    // The SM-wide MIO queue as drain slots, `n` per cycle (slot s drains on cycle
    // s/n). A memory op takes the next free slot at or after issue, its result lands
    // after that drain cycle, and `mio_queue_depth` ops ahead throttle the warp.
    let mio_ops_per_cy = cfg.mem.lsu_drain_per_cy.max(1) as u64;
    let mio_queue_depth = cfg.mem.mio_queue_depth.max(1) as u64;
    let mut mio_slot: u64 = 0;
    let max_issues = if cfg.sched.max_warp_issues > 0 { cfg.sched.max_warp_issues }
                     else { DEFAULT_MAX_WARP_ISSUES };

    // Keyed (cycle, last_issue, warp): at a tie the warp idle longest wins, then
    // warp id. With stall >= 1 a warp never issues twice in a row, so GTO's greedy
    // part never applies.
    let mut heap: BinaryHeap<Reverse<(u64, u64, usize)>> = BinaryHeap::new();
    for (w, warp) in warps.iter().enumerate() {
        if !warp.insts.is_empty() {
            heap.push(Reverse((0, 0, w)));
        }
    }

    while let Some(Reverse((clock, _age, w))) = heap.pop() {
        // Done, or ran off a program with no terminator (as single_warp does).
        if warps[w].done || warps[w].pc >= warps[w].insts.len() {
            continue;
        }
        let s = sched_of(w);
        // Bind through the 'a slice so `inst` and Plan's borrowed pipe names outlive
        // the warp mutations.
        let insts = warps[w].insts;
        let inst = &insts[warps[w].pc];
        // Scoreboard wait: re-push at the release cycle, no per-cycle poll.
        if inst.watdb != 0 {
            let mut until = clock;
            for b in 0..6u8 {
                if (inst.watdb >> b) & 1 == 1 {
                    if let Some(&rel) = bar_release.get(&(w, b)) {
                        until = until.max(rel);
                    }
                }
            }
            if until > clock {
                heap.push(Reverse((until, warps[w].last_issue, w)));
                continue;
            }
        }
        match plan(inst, cfg, &scheds[s].free_at, clock) {
            Plan::Blocked(when) => {
                // Pipe busy: retry when it frees; each block strictly advances `clock`.
                heap.push(Reverse((when.max(clock + 1), warps[w].last_issue, w)));
                continue;
            }
            Plan::Ready(bookings) => {
                // MIO throttle: defer if `mio_queue_depth` ops are already ahead.
                let is_mio = cfg.pipes.get(&inst.pipe).is_some_and(|p| p.variable);
                let base_slot = clock.saturating_mul(mio_ops_per_cy); // first slot at `clock`
                let slot = if is_mio { mio_slot.max(base_slot) } else { 0 };
                let drain_at = if is_mio { slot / mio_ops_per_cy } else { clock };
                let queued = slot.saturating_sub(base_slot); // ops already ahead in the queue
                if is_mio && queued >= mio_queue_depth {
                    let free_cy = (slot - mio_queue_depth) / mio_ops_per_cy + 1;
                    heap.push(Reverse((free_cy.max(clock + 1), warps[w].last_issue, w)));
                    continue;
                }
                // Dispatch width reached at `clock`: defer one cycle.
                if clock == scheds[s].cur_cycle && scheds[s].cur_issues >= dispatch_width {
                    heap.push(Reverse((clock + 1, warps[w].last_issue, w)));
                    continue;
                }
                if clock != scheds[s].cur_cycle {
                    scheds[s].cur_cycle = clock;
                    scheds[s].cur_issues = 0;
                }
                // A stall-0 instruction shares its successor's issue group (the replay lands
                // stall-0 clusters on one cycle); counting it would break the differential.
                if inst.stall > 0 {
                    scheds[s].cur_issues += 1;
                }
                if is_mio {
                    mio_slot = slot + 1;
                }
                // Issue at `clock`.
                issued += 1;
                warps[w].last_issue = clock;
                let busy = occupancy(cfg, inst);
                if busy > 0 {
                    // No per-issue String clone.
                    if let Some(v) = pipe_busy.get_mut(&inst.pipe) {
                        *v += busy;
                    } else {
                        pipe_busy.insert(inst.pipe.clone(), busy);
                    }
                }
                for (p, accept) in bookings.iter().flatten() {
                    let t = clock + (*accept).max(1);
                    if let Some(v) = scheds[s].free_at.get_mut(*p) {
                        *v = t;
                    } else {
                        scheds[s].free_at.insert((*p).to_string(), t);
                    }
                }
                // A load's result lands the hierarchy latency after it drains; anything else
                // after issue.
                let is_load = is_mio && inst.wrtdb != 7;
                let (lat, mem_level) = if is_load {
                    // A silicon trace pins the latency; else model the hierarchy.
                    match inst.mem_latency {
                        Some(ml) => (ml, Some("trace")),
                        None => {
                            // LDS/LDSM hit on-chip shared SRAM (fixed), not the hierarchy.
                            let is_shared = inst.root.starts_with("LDS");
                            let (l, lvl) = mem_latency(cfg, w, warps[w].pc,
                                                       warps[w].issued_count, is_shared);
                            (l, Some(lvl))
                        }
                    }
                } else {
                    (result_latency(cfg, inst), None)
                };
                // Scoreboards are counters: a waiter waits for all pending signals, so take the
                // max. A plain insert let a fast L1 hit mask a pending DRAM load.
                let rel = drain_at + lat;
                if inst.wrtdb != 7 {
                    let e = bar_release.entry((w, inst.wrtdb)).or_insert(0);
                    *e = (*e).max(rel);
                }
                if inst.readb != 7 {
                    // The read barrier releases when the operands are consumed (about the drain;
                    // the +1 cy is a guess), not when memory returns: that over-stalled WAR waits
                    // by a whole round-trip.
                    let e = bar_release.entry((w, inst.readb)).or_insert(0);
                    *e = (*e).max(drain_at + 1);
                }

                // Trace emission: `Window` keeps spans in the window, and a flow only when both
                // ends are kept.
                if emitting {
                    // The warp lane shows the 1-cy issue; the pipe lane carries the busy span.
                    let phys: String = bookings.iter().flatten().map(|(p, _)| *p)
                        .collect::<Vec<_>>().join("+");
                    let wt = scheds[s].warp_tracks[&w];
                    // Contention or scoreboard wait: from issuable to issued.
                    let elig = warps[w].eligible_at;
                    if clock > elig && in_win(elig, clock) {
                        let mut wa = vec![("waited_cy".to_string(), (clock - elig).to_string())];
                        if inst.watdb != 0 {
                            wa.push(("on_barriers".into(), format!("{:06b}", inst.watdb)));
                        }
                        tr.span(wt, "· wait".to_string(), elig, clock, wa);
                    }
                    let wspan = if in_win(clock, clock + 1) {
                        let mut wargs = vec![
                            ("pipe".to_string(), inst.pipe.clone()),
                            ("phys_pipe".to_string(), phys),
                            ("busy_cy".to_string(), busy.to_string()),
                            ("stall".to_string(), inst.stall.to_string()),
                            ("latency".to_string(), result_latency(cfg, inst).to_string()),
                            ("issue_cy".to_string(), clock.to_string()),
                        ];
                        if !inst.text.is_empty() { wargs.push(("text".into(), inst.text.clone())); }
                        if !inst.reason.is_empty() { wargs.push(("why".into(), inst.reason.clone())); }
                        if inst.watdb != 0 { wargs.push(("waits".into(), format!("{:06b}", inst.watdb))); }
                        if inst.wrtdb != 7 { wargs.push(("sets_wrtdb".into(), inst.wrtdb.to_string())); }
                        // The "why": which source depends on which producer.
                        let deps: Vec<String> = inst.reads.iter().filter_map(|r|
                            last_writer[w].get(r).map(|(pc, _)| format!("{r}←#{pc}"))).collect();
                        if !deps.is_empty() { wargs.push(("raw_deps".into(), deps.join(" "))); }
                        Some(tr.span(wt, inst.root.clone(), clock, clock + 1, wargs))
                    } else {
                        None
                    };
                    // Decode lane: every issue, NOPs included, busy `decode_cycles`.
                    if in_win(clock, clock + decode_cycles) {
                        tr.span(scheds[s].decode_track, inst.root.clone(),
                                clock, clock + decode_cycles,
                                vec![("warp".into(), w.to_string())]);
                    }
                    // RF read ports: occupancy only (math pipes are never RF-stalled).
                    let nr = inst.read_ports();
                    if nr > 0 && in_win(clock, clock + rf_window) {
                        let mut bank = vec![0u32; rf_banks];
                        for r in inst.reads.iter().filter(|r| !inst.reuse.contains(r)) {
                            if let Ok(n) = r.trim_start_matches(['U', 'R']).parse::<usize>() {
                                bank[n % rf_banks] += 1;
                            }
                        }
                        let banks = bank.iter().enumerate()
                            .map(|(b, c)| format!("b{b}:{c}")).collect::<Vec<_>>().join(" ");
                        tr.span(scheds[s].rf_track, format!("{nr} read"), clock, clock + rf_window,
                                vec![("regs".into(), inst.reads.join(",")), ("banks".into(), banks),
                                     ("warp".into(), w.to_string())]);
                    }
                    // RAW arrows from each source's last writer.
                    if let Some(ws) = wspan {
                        for r in &inst.reads {
                            if let Some(&(_pc, pw)) = last_writer[w].get(r) {
                                tr.flow(pw, ws);
                            }
                        }
                        let cur_pc = warps[w].pc;
                        for wr in &inst.writes {
                            last_writer[w].insert(wr.clone(), (cur_pc, ws));
                        }
                    }
                    // physical pipe lane(s) under THIS scheduler, linked to the warp.
                    if busy > 0 && in_win(clock, clock + busy) {
                        for (p, _) in bookings.iter().flatten() {
                            let g = scheds[s].group.clone();
                            let pt = *scheds[s].pipe_tracks.entry((*p).to_string()).or_insert_with(||
                                tr.track_in(g, format!("pipe {p}"), TrackKind::Thread, None));
                            let ps = tr.span(pt, format!("w{w} {}", inst.root), clock, clock + busy,
                                vec![("warp".into(), w.to_string())]);
                            if let Some(ws) = wspan { tr.flow(ws, ps); }
                        }
                    }
                    // Shared MIO and memory lanes.
                    if is_mio {
                        let qs = if in_win(clock, drain_at.max(clock + 1)) {
                            let q = tr.span(mio_lane, format!("w{w} {}", inst.root),
                                clock, drain_at.max(clock + 1),
                                vec![("queued_ahead".into(), queued.to_string()),
                                     ("drains_cy".into(), drain_at.to_string())]);
                            if let Some(ws) = wspan { tr.flow(ws, q); }
                            Some(q)
                        } else {
                            None
                        };
                        if in_win(drain_at, rel.max(drain_at + 1)) {
                            let mut ma = vec![("latency".to_string(), lat.to_string())];
                            if let Some(lvl) = mem_level { ma.push(("hit".into(), lvl.to_string())); }
                            let ms = tr.span(mem_lane,
                                format!("w{w} {}{}", inst.root,
                                        mem_level.map(|l| format!(" [{l}]")).unwrap_or_default()),
                                drain_at, rel.max(drain_at + 1), ma);
                            if let Some(q) = qs { tr.flow(q, ms); }
                        }
                        // Depth after enqueue.
                        if in_win(clock, clock + 1) {
                            tr.counter(mioq_ctr, clock, (queued + 1) as f64);
                        }
                    }
                    scheds[s].issued += 1;
                    if in_win(clock, clock + 1) {
                        // Cumulative IPC per scheduler (over clock+1) and SM-wide.
                        tr.counter(scheds[s].ipc_ctr, clock,
                                   scheds[s].issued as f64 / (clock + 1) as f64);
                        tr.counter(sm_ipc_ctr, clock, issued as f64 / (clock + 1) as f64);
                    }
                    // A warp enters "in flight" on its first issue; pc==0 would recount every loop.
                    if warps[w].issued_count == 0 {
                        scheds[s].inflight += 1;
                        sm_active += 1;
                        if in_win(clock, clock + 1) {
                            tr.counter(scheds[s].inflight_ctr, clock, scheds[s].inflight as f64);
                            tr.counter(sm_active_ctr, clock, sm_active as f64);
                        }
                    }
                }

                if is_terminator(inst) {
                    warps[w].done = true;
                    warps[w].end_cy = clock + inst.stall;
                    if emitting { dec_inflight(&mut tr, &mut scheds[s], clock, &in_win, &mut sm_active, sm_active_ctr); }
                    continue;
                }
                warps[w].issued_count += 1;
                let ready = clock + inst.stall;
                warps[w].end_cy = ready;
                warps[w].eligible_at = ready; // next inst is issuable after the stall
                // Take the branch (seeded coin) or fall through.
                warps[w].pc = match inst.branch_target {
                    Some(t) if inst.branch_uncond || branch_taken(cfg, w, warps[w].issued_count) => t,
                    _ => warps[w].pc + 1,
                };
                // Stop at the end of the program or the issue cap.
                if warps[w].pc >= warps[w].insts.len() || warps[w].issued_count >= max_issues {
                    warps[w].done = true;
                    if emitting { dec_inflight(&mut tr, &mut scheds[s], clock, &in_win, &mut sm_active, sm_active_ctr); }
                    continue;
                }
                heap.push(Reverse((ready, warps[w].last_issue, w)));
            }
        }
    }

    // Duration is when the last warp finished.
    let total = warps.iter().map(|w| w.end_cy).max().unwrap_or(0);
    let m = Metrics {
        instructions: issued,
        total_cycles: total,
        ipc: if total == 0 { 0.0 } else { issued as f64 / total as f64 },
        pipe_busy,
    };
    (tr, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prog(json: &str) -> Program {
        Program::from_json(json).unwrap()
    }

    // With a legal schedule one warp must reproduce the single-warp replay exactly.
    const CHAIN: &str = r#"{"insts":[
      {"root":"FFMA","pipe":"fma","latency":4,"stall":2,"reads":["R0","R1","R2"],"writes":["R3"]},
      {"root":"IMAD","pipe":"fmaheavy","latency":4,"stall":2,"reads":["R3","R4"],"writes":["R5"]},
      {"root":"FFMA","pipe":"fma","latency":4,"stall":2,"reads":["R5","R6","R7"],"writes":["R8"]},
      {"root":"DFMA","pipe":"fp64","latency":8,"stall":8,"reads":["R8","R9"],"writes":["R10","R11"]},
      {"root":"STG","pipe":"lsu","latency":300,"stall":1,"reads":["R10","R11"],"writes":[],"readb":0},
      {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}
    ]}"#;

    #[test]
    fn differential_one_warp_equals_single_warp() {
        let p = prog(CHAIN);
        let cfg = Config::default();
        let (_t, sw) = crate::run(&p, &cfg);
        let (_t2, en) = run(&[&p], &cfg);
        assert_eq!(en.total_cycles, sw.total_cycles, "total cycles must match replay");
        assert_eq!(en.instructions, sw.instructions, "instruction count must match");
        assert_eq!(en.pipe_busy, sw.pipe_busy, "per-pipe busy must match");
    }

    #[test]
    fn metrics_only_matches_full_and_window_is_a_subset() {
        let cfg = Config::default();
        let warps: Vec<_> = (0..8).map(|_| loop_prog("FFMA", "fma", 6)).collect();
        let refs: Vec<&Program> = warps.iter().collect();
        let (tr_all, full) = run_opts(&refs, &cfg, TraceMode::All);
        let m = metrics(&refs, &cfg);
        assert_eq!(m.total_cycles, full.total_cycles, "metrics must be exact regardless of trace");
        assert_eq!(m.pipe_busy, full.pipe_busy);
        assert_eq!(m.instructions, full.instructions);
        // Metric-only allocates nothing.
        let (tr_none, _) = run_opts(&refs, &cfg, TraceMode::None);
        assert!(tr_none.spans.is_empty() && tr_none.tracks.is_empty());
        // A cycle window keeps fewer spans than the full trace.
        let (tr_win, _) = run_opts(&refs, &cfg, TraceMode::Window(0, 4));
        assert!(tr_win.spans.len() < tr_all.spans.len(), "window must be a subset");
    }

    #[test]
    fn no_terminator_program_does_not_panic_and_matches_replay() {
        // No terminator: stop at the end like single_warp, never index past it.
        let p = prog(r#"{"insts":[
          {"root":"FFMA","pipe":"fma","latency":4,"stall":2,"reads":["R0","R1","R2"],"writes":["R3"]},
          {"root":"FADD","pipe":"fma","latency":4,"stall":3,"reads":["R3","R4"],"writes":["R5"]}
        ]}"#);
        let cfg = Config::default();
        let (_a, sw) = crate::run(&p, &cfg);
        let (_b, en) = run(&[&p], &cfg);
        assert_eq!(en.total_cycles, sw.total_cycles, "no-terminator total must match replay");
        assert_eq!(en.instructions, sw.instructions);
        assert_eq!(en.pipe_busy, sw.pipe_busy);
    }

    #[test]
    fn stall_zero_cluster_keeps_the_one_warp_differential() {
        // Stall-0 NOP padding stays on one cycle.
        let p = prog(r#"{"insts":[
          {"root":"NOP","pipe":"misc","latency":1,"stall":0},
          {"root":"NOP","pipe":"misc","latency":1,"stall":0},
          {"root":"FADD","pipe":"fma","latency":4,"stall":2,"reads":["R0"],"writes":["R3"]},
          {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}]}"#);
        let cfg = Config::default();
        let (_a, sw) = crate::run(&p, &cfg);
        let (_b, en) = run(&[&p], &cfg);
        assert_eq!(en.total_cycles, sw.total_cycles);
        assert_eq!(en.instructions, sw.instructions);
        assert_eq!(en.pipe_busy, sw.pipe_busy);
    }

    #[test]
    fn two_pending_producers_on_one_barrier_wait_for_the_slower() {
        // Two pending producers on one index: wait for the slower.
        let mut cfg = Config::default();
        cfg.mem.l1_hit_rate = 0.0;
        cfg.mem.l2_hit_rate = 0.0; // first load -> DRAM band
        let p = prog(r#"{"insts":[
          {"root":"LDG","pipe":"lsu","latency":300,"stall":1,"reads":["R0"],"writes":["R2"],"wrtdb":0},
          {"root":"LDG","pipe":"lsu","latency":300,"stall":1,"reads":["R1"],"writes":["R4"],"wrtdb":0,"mem_latency":10},
          {"root":"FADD","pipe":"fma","latency":4,"stall":4,"reads":["R2","R4"],"writes":["R6"],"watdb":1},
          {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}]}"#);
        let (_t, m) = run(&[&p], &cfg);
        assert!(m.total_cycles >= cfg.mem.dram_latency.0,
                "waiter must wait the slower pending producer (got {})", m.total_cycles);
    }

    #[test]
    fn read_barrier_releases_at_operand_consumption_not_memory_completion() {
        // A store's readb costs about the drain, not the memory round-trip.
        let mut cfg = Config::default();
        cfg.mem.l1_hit_rate = 0.0;
        cfg.mem.l2_hit_rate = 0.0;
        let p = prog(r#"{"insts":[
          {"root":"STG","pipe":"lsu","latency":300,"stall":1,"reads":["R2","R3"],"writes":[],"readb":0},
          {"root":"FADD","pipe":"fma","latency":4,"stall":4,"reads":["R8"],"writes":["R2"],"watdb":1},
          {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}]}"#);
        let (_t, m) = run(&[&p], &cfg);
        assert!(m.total_cycles < 50,
                "WAR wait on a store's read barrier must not eat the memory latency (got {})",
                m.total_cycles);
    }

    #[test]
    fn lsu_drain_per_cy_is_ops_per_cycle() {
        // Ops per cycle: draining 2/cy takes about half the cycles of 1/cy (the old code
        // read it as cycles per op and got slower).
        let warps: Vec<_> = (0..64).map(|_| loop_prog("LDG", "lsu", 8)).collect();
        let refs: Vec<&Program> = warps.iter().collect();
        let drain = |n| { let mut c = Config::default(); c.mem.lsu_drain_per_cy = n; run(&refs, &c).1.total_cycles };
        let (one, two) = (drain(1), drain(2));
        assert!((two as f64) < 0.7 * one as f64,
                "drain=2 ({two}) must be much faster than drain=1 ({one})");
    }

    #[test]
    fn two_warps_take_at_least_as_long_and_issue_double() {
        // Two warps issue twice the work and never finish sooner (shared pipes).
        let p = prog(CHAIN);
        let cfg = Config::default();
        let (_t1, one) = run(&[&p], &cfg);
        let (_t2, two) = run(&[&p, &p], &cfg);
        assert_eq!(two.instructions, 2 * one.instructions);
        assert!(two.total_cycles >= one.total_cycles, "more warps never speed up");
        // Busy accounting is per issue.
        assert_eq!(two.pipe_busy.get("fma"), Some(&(2 * one.pipe_busy["fma"])));
    }

    /// A warp running `k` back-to-back ops of one root/pipe, then exiting.
    fn loop_prog(root: &str, pipe: &str, k: usize) -> Program {
        let mut s = String::from("{\"insts\":[");
        for _ in 0..k {
            s += &format!("{{\"root\":\"{root}\",\"pipe\":\"{pipe}\",\"latency\":4,\
                \"stall\":1,\"reads\":[\"R0\",\"R1\",\"R2\"],\"writes\":[\"R3\"]}},");
        }
        s += "{\"root\":\"EXIT\",\"pipe\":\"cbu\",\"latency\":1,\"stall\":1}]}";
        prog(&s)
    }

    #[test]
    fn heavy_only_throughput_is_half_of_lite_heavy() {
        // Saturate one scheduler: FFMA spreads over lite+heavy (1/cy), IMAD is
        // heavy-only (1 per 2 cy), so about 2x the cycles; small runs are dispatch-bound.
        let cfg = Config::default();
        let mk = |root, pipe| (0..8).map(|_| loop_prog(root, pipe, 8))
            .collect::<Vec<_>>();
        let (ffma, imad) = (mk("FFMA", "fma"), mk("IMAD", "fmaheavy"));
        let fr: Vec<&Program> = ffma.iter().collect();
        let ir: Vec<&Program> = imad.iter().collect();
        let (_a, fm) = run(&fr, &cfg);
        let (_b, im) = run(&ir, &cfg);
        assert!(im.total_cycles as f64 >= 1.7 * fm.total_cycles as f64,
                "heavy-only IMAD must be ~2× the lite+heavy FFMA cost ({} vs {})",
                im.total_cycles, fm.total_cycles);
    }

    #[test]
    fn scoreboard_gates_load_use_and_many_warps_hide_it() {
        // A load and a dependent consumer: one warp eats the forced ~300-cy DRAM
        // latency single_warp ignores; many warps hide it.
        let mut cfg = Config::default();
        cfg.mem.l1_hit_rate = 0.0;
        cfg.mem.l2_hit_rate = 0.0; // ⇒ DRAM band
        let ld = prog(r#"{"insts":[
          {"root":"LDG","pipe":"lsu","latency":300,"stall":2,"reads":["R0","R1"],"writes":["R2"],"wrtdb":0},
          {"root":"FADD","pipe":"fma","latency":4,"stall":4,"reads":["R2"],"writes":["R3"],"watdb":1},
          {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}]}"#);
        let (_a, one) = run(&[&ld], &cfg);
        assert!(one.total_cycles >= cfg.mem.dram_latency.0,
                "1 warp must wait the DRAM load ({}+), got {}", cfg.mem.dram_latency.0, one.total_cycles);
        let refs: Vec<&Program> = (0..32).map(|_| &ld).collect();
        let (_b, many) = run(&refs, &cfg);
        assert!(many.total_cycles < 2 * one.total_cycles,
                "32 warps must HIDE the load latency, not serialise it ({} vs {})",
                many.total_cycles, one.total_cycles);
        assert_eq!(many.instructions, 32 * one.instructions);
    }

    #[test]
    fn memory_hierarchy_l1_far_faster_than_dram() {
        // Always-L1 finishes far sooner than always-DRAM.
        let ld = prog(r#"{"insts":[
          {"root":"LDG","pipe":"lsu","latency":300,"stall":2,"reads":["R0"],"writes":["R2"],"wrtdb":0},
          {"root":"FADD","pipe":"fma","latency":4,"stall":4,"reads":["R2"],"writes":["R3"],"watdb":1},
          {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}]}"#);
        let lat = |l1: f64, l2: f64| {
            let mut c = Config::default();
            c.mem.l1_hit_rate = l1;
            c.mem.l2_hit_rate = l2;
            run(&[&ld], &c).1.total_cycles
        };
        let (l1, dram) = (lat(1.0, 0.0), lat(0.0, 0.0));
        assert!(dram > 5 * l1, "DRAM load ({dram}) must dwarf an L1 hit ({l1})");
    }

    #[test]
    fn branch_loop_iterates_per_taken_rate() {
        // A loop body: rate 0 is one pass, a high rate loops many times.
        let p = prog(r#"{"insts":[
          {"root":"FADD","pipe":"fma","latency":4,"stall":2,"reads":["R0"],"writes":["R0"]},
          {"root":"BRA","pipe":"cbu","latency":1,"stall":1,"branch_target":0},
          {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}]}"#);
        let count = |rate: f64, cap: u64| {
            let mut c = Config::default();
            c.sched.branch_taken_rate = rate;
            c.sched.max_warp_issues = cap;
            metrics(&[&p], &c).instructions
        };
        // Rate 0 never takes; rate 1.0 always takes, up to the cap.
        assert_eq!(count(0.0, 0), 3, "taken_rate 0 runs the body once (FADD,BRA,EXIT)");
        let looped = count(1.0, 1000);
        assert!((1000..=1002).contains(&looped), "rate 1.0 loops to the cap (got {looped})");
    }

    #[test]
    fn inflight_counter_does_not_leak_under_loops() {
        // A loop back to instruction 0 must not recount the warp as in flight.
        let p = prog(r#"{"insts":[
          {"root":"FADD","pipe":"fma","latency":4,"stall":2,"reads":["R0"],"writes":["R0"]},
          {"root":"BRA","pipe":"cbu","latency":1,"stall":1,"branch_target":0},
          {"root":"EXIT","pipe":"cbu","latency":1,"stall":1}]}"#);
        let mut cfg = Config::default();
        cfg.sched.branch_taken_rate = 1.0; // always loop
        cfg.sched.max_warp_issues = 200;   // bounded
        let (tr, _) = run(&[&p, &p], &cfg);
        let peak = tr.counters.iter()
            .filter(|c| tr.tracks[c.track as usize].name == "warps in flight")
            .map(|c| c.value).fold(0.0_f64, f64::max);
        assert!(peak <= 2.0, "in-flight counter leaked under a loop (peak {peak})");
    }

    #[test]
    fn traced_mem_latency_overrides_the_hierarchy() {
        // A captured silicon latency (40 cy) replaces the modelled DRAM latency.
        let mk = |extra: &str| prog(&format!(r#"{{"insts":[
          {{"root":"LDG","pipe":"lsu","latency":300,"stall":2,"reads":["R0"],"writes":["R2"],"wrtdb":0{extra}}},
          {{"root":"FADD","pipe":"fma","latency":4,"stall":4,"reads":["R2"],"writes":["R3"],"watdb":1}},
          {{"root":"EXIT","pipe":"cbu","latency":1,"stall":1}}]}}"#));
        let mut cfg = Config::default();
        cfg.mem.l1_hit_rate = 0.0;
        cfg.mem.l2_hit_rate = 0.0; // the model would pick a slow DRAM latency
        let modeled = run(&[&mk("")], &cfg).1.total_cycles;
        let traced = run(&[&mk(r#","mem_latency":40"#)], &cfg).1.total_cycles;
        assert!(traced < modeled,
                "a 40-cy traced latency ({traced}) must beat modelled DRAM ({modeled})");
    }

    #[test]
    fn dispatch_width_caps_ipc_at_schedulers_per_sm() {
        // SM-wide IPC caps at schedulers_per_sm x dispatch_width (4).
        let cfg = Config::default();
        let cap = (cfg.front.schedulers_per_sm * cfg.front.dispatch_width) as f64;
        let warps: Vec<_> = (0..64).map(|_| loop_prog("FFMA", "fma", 8)).collect();
        let refs: Vec<&Program> = warps.iter().collect();
        let (_t, m) = run(&refs, &cfg);
        assert!(m.ipc <= cap + 1e-9, "IPC {} exceeds the SM cap {}", m.ipc, cap);
        assert!(m.ipc > 0.9 * cap, "64 warps should nearly saturate the SM (IPC {})", m.ipc);
    }

    #[test]
    fn mio_queue_throttles_memory_to_the_sm_drain_rate() {
        // Four schedulers issue 4 compute ops/cy, but the LSU drains 1 memory op/cy.
        let cfg = Config::default();
        let n = 64usize;
        let mem: Vec<_> = (0..n).map(|_| loop_prog("LDG", "lsu", 8)).collect();
        let cmp: Vec<_> = (0..n).map(|_| loop_prog("FFMA", "fma", 8)).collect();
        let (mr, cr): (Vec<&Program>, Vec<&Program>) =
            (mem.iter().collect(), cmp.iter().collect());
        let (_a, m) = run(&mr, &cfg);
        let (_b, c) = run(&cr, &cfg);
        let n_loads = (n * 8) as u64;
        let drain = cfg.mem.lsu_drain_per_cy as u64;
        // About n_loads/drain cycles to issue, minus what the queue absorbs.
        let floor = n_loads / drain - cfg.mem.mio_queue_depth as u64;
        assert!(m.total_cycles >= floor,
                "MIO must throttle {} loads to ≳ {} cy, got {}",
                n_loads, floor, m.total_cycles);
        // So the memory kernel is much slower than the same-size compute.
        assert!(m.total_cycles > 2 * c.total_cycles,
                "memory-bound ({}) must be far slower than compute-bound ({})",
                m.total_cycles, c.total_cycles);
    }
}
