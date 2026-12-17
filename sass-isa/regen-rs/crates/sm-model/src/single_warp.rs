//! Phase 2: replay one warp's static schedule (branches not taken) and mark what
//! each resource does every cycle. The stall field is the inter-issue gap, so
//! issue timing is a replay of the stall model; latencies place writeback,
//! memory and result spans; reuse-cached operands use no RF port.

use std::collections::BTreeMap;

use crate::config::{Config, PipeCfg};
use crate::program::{Inst, Program};
use crate::trace::{Trace, TrackKind};

/// An unpredicated terminator; a predicated `@P EXIT` falls through. Trailing
/// NOP padding after it is dropped.
pub(crate) fn is_terminator(inst: &Inst) -> bool {
    matches!(inst.root.as_str(), "EXIT" | "RET" | "KILL")
        && !inst.text.trim_start().starts_with('@')
}

/// Busy cycles charged to `pipe_busy`, shared with the Phase-3 engine (the
/// differential). NOP and non-first-class pipes 0, variable pipes the
/// schedule's throughput, else `op_cycles`.
pub(crate) fn occupancy(cfg: &Config, inst: &Inst) -> u64 {
    // Fillers decode but use no pipe, which also avoids false overbooks from
    // stall-0 NOP padding.
    if inst.root == "NOP" {
        return 0;
    }
    match cfg.pipes.get(&inst.pipe) {
        Some(p) if !p.first_class => 0, // ADU/CBU/misc: decode-only, no exec lane
        Some(p) if p.variable => inst.throughput.max(1),
        Some(p) => p.op_cycles(),
        None => inst.throughput.max(1),
    }
}

/// Resource-occupancy summary for the modelled warp.
#[derive(Clone, Debug)]
pub struct Metrics {
    pub instructions: usize,
    pub total_cycles: u64,
    /// Achieved IPC of this one warp (far below peak).
    pub ipc: f64,
    /// Cycles each pipe was busy (by pipe name).
    pub pipe_busy: BTreeMap<String, u64>,
}

fn label(i: usize, inst: &Inst) -> String {
    if inst.text.is_empty() {
        format!("#{} {}", i, inst.root)
    } else {
        format!("#{} {}", i, inst.text.trim_end_matches(';').trim())
    }
}

fn args(inst: &Inst, issue_cy: u64) -> Vec<(String, String)> {
    let mut a = vec![
        ("pipe".into(), inst.pipe.clone()),
        ("issue_cy".into(), issue_cy.to_string()),
        ("latency".into(), inst.latency.to_string()),
        ("stall".into(), inst.stall.to_string()),
        ("yield".into(), inst.yield_bit.to_string()),
        ("read_ports".into(), inst.read_ports().to_string()),
    ];
    if inst.wrtdb != 7 {
        a.push(("sets_wrtdb".into(), inst.wrtdb.to_string()));
    }
    if inst.readb != 7 {
        a.push(("sets_readb".into(), inst.readb.to_string()));
    }
    if inst.watdb != 0 {
        a.push(("waits".into(), format!("{:06b}", inst.watdb)));
    }
    a
}

/// How much trace to materialise; metrics are always computed, and `None`
/// allocates no spans.
#[derive(Clone, Copy, Debug)]
pub enum TraceMode {
    /// Metrics only.
    None,
    /// The whole trace.
    All,
    /// Spans intersecting `[c0, c1)`.
    Window(u64, u64),
}

/// Result latency: the config's per-pipe value, else the schedule's `latency`.
/// Shared with Phase 3.
pub(crate) fn result_latency(cfg: &Config, inst: &Inst) -> u64 {
    cfg.pipes
        .get(&inst.pipe)
        .and_then(|p| p.result_latency)
        .unwrap_or(inst.latency)
}

/// Metrics only, no trace.
pub fn metrics(prog: &Program, cfg: &Config) -> Metrics {
    run_opts(prog, cfg, TraceMode::None).1
}

/// The whole trace plus metrics.
pub fn run(prog: &Program, cfg: &Config) -> (Trace, Metrics) {
    run_opts(prog, cfg, TraceMode::All)
}

/// Run the model; metrics are exact, the trace follows `mode`.
pub fn run_opts(prog: &Program, cfg: &Config, mode: TraceMode) -> (Trace, Metrics) {
    let mut tr = Trace::new();
    let emitting = !matches!(mode, TraceMode::None);
    let in_win = |t0: u64, t1: u64| match mode {
        TraceMode::None => false,
        TraceMode::All => true,
        TraceMode::Window(a, b) => t0 < b && t1 > a,
    };

    // Run to the first terminator; drop the rest.
    let n_exec = prog.insts.iter().position(is_terminator)
        .map(|p| p + 1)
        .unwrap_or(prog.insts.len());
    let insts = &prog.insts[..n_exec];

    // Tracks only when emitting.
    let mut pipes: BTreeMap<String, u32> = BTreeMap::new();
    let (decoder, rf_rd, rf_wr, mem, sb, ipc_ctr);
    if emitting {
        decoder = tr.track("instruction decode", TrackKind::Thread, None);
        // One lane per first-class pipe.
        for inst in insts {
            let fc = cfg.pipes.get(&inst.pipe).is_none_or(|p| p.first_class);
            if fc && inst.root != "NOP" {
                pipes.entry(inst.pipe.clone()).or_insert_with(|| {
                    tr.track(format!("pipe: {}", inst.pipe), TrackKind::Thread, None)
                });
            }
        }
        rf_rd = tr.track("RF read ports", TrackKind::Thread, None);
        rf_wr = tr.track("RF write ports", TrackKind::Thread, None);
        mem = tr.track("memory in-flight", TrackKind::Async, None);
        sb = tr.track("scoreboard waits", TrackKind::Thread, None);
        ipc_ctr = tr.track("IPC (window=32)", TrackKind::Counter, None);
    } else {
        decoder = 0; rf_rd = 0; rf_wr = 0; mem = 0; sb = 0; ipc_ctr = 0;
    }

    let mut pipe_busy: BTreeMap<String, u64> = BTreeMap::new();
    let mut t: u64 = 0;
    let mut issue_cycles: Vec<u64> = Vec::new();
    let decode_cy = cfg.front.decode_cycles.max(1);

    for (i, inst) in insts.iter().enumerate() {
        let issue_cy = t;
        if emitting {
            issue_cycles.push(issue_cy);
        }
        let dur = occupancy(cfg, inst); // pipe-occupancy cycles (metrics, always)
        if dur > 0 {
            *pipe_busy.entry(inst.pipe.clone()).or_default() += dur;
        }

        // Spans only inside the window.
        if in_win(issue_cy, issue_cy + result_latency(cfg, inst).max(decode_cy)) {
            let a = args(inst, issue_cy);
            let isp = tr.span(decoder, label(i, inst), issue_cy,
                              issue_cy + decode_cy, a.clone());
            if dur > 0 {
                tr.span(pipes[&inst.pipe], inst.root.clone(), issue_cy,
                        issue_cy + dur, a.clone());
            }
            let rp = inst.read_ports();
            if rp > 0 {
                tr.span(rf_rd, format!("{rp} read"), issue_cy, issue_cy + 1,
                        vec![("regs".into(), inst.reads.join(","))]);
            }
            if !inst.writes.is_empty() {
                let wb = issue_cy + result_latency(cfg, inst);
                let wsp = tr.span(rf_wr, inst.writes.join(","), wb, wb + 1,
                                  vec![("regs".into(), inst.writes.join(","))]);
                tr.flow(isp, wsp);
            }
            if inst.is_load() {
                tr.span(mem, label(i, inst), issue_cy,
                        issue_cy + result_latency(cfg, inst).max(1), a);
            }
            if inst.watdb != 0 {
                tr.span(sb, format!("wait {:06b}", inst.watdb), issue_cy,
                        issue_cy + 1, vec![("mask".into(),
                                            format!("{:06b}", inst.watdb))]);
            }
        }
        t += inst.stall;
    }

    // IPC sampled at issue events, O(n).
    if emitting {
        let win = 32u64;
        for (j, &cy) in issue_cycles.iter().enumerate() {
            let lo = issue_cycles.partition_point(|&c| c + win <= cy);
            tr.counter(ipc_ctr, cy, (j + 1 - lo) as f64 / win as f64);
        }
    }

    // total_cycles == Σ stalls exactly (0 for an empty stream); guard the divisor.
    let m = Metrics {
        instructions: insts.len(),
        total_cycles: t,
        ipc: if t == 0 { 0.0 } else { insts.len() as f64 / t as f64 },
        pipe_busy,
    };
    (tr, m)
}

/// Sanity checks: the issue schedule must reproduce the stall field and no
/// serial resource may be double-booked. Returns warnings.
pub fn check(prog: &Program, cfg: &Config) -> Vec<String> {
    let mut w = Vec::new();
    let mut t = 0u64;
    let mut last_pipe_free: BTreeMap<&str, u64> = BTreeMap::new();
    let mut cur_cycle = u64::MAX;
    let mut cur_issues = 0u32;
    let n_exec = prog.insts.iter().position(is_terminator)
        .map(|p| p + 1)
        .unwrap_or(prog.insts.len());
    for (i, inst) in prog.insts[..n_exec].iter().enumerate() {
        let issue_cy = t;
        // A 1-wide scheduler issues one per cycle; a stall-0 cluster lands several at
        // once, so flag it.
        if issue_cy == cur_cycle {
            cur_issues += 1;
        } else {
            cur_cycle = issue_cy;
            cur_issues = 1;
        }
        if cur_issues > cfg.front.dispatch_width {
            w.push(format!(
                "#{} issues at cy {} — {} instructions issue there but dispatch_width={}",
                i, issue_cy, cur_issues, cfg.front.dispatch_width));
        }
        let dur = occupancy(cfg, inst);
        if dur > 0 {
            // Gate the overbook on the mined issue interval, not the busy span: FFMA over
            // lite+heavy is busy 2 but interval 1.
            let iv = cfg.pipes.get(inst.pipe.as_str())
                .map(PipeCfg::issue_interval).unwrap_or(1).max(1);
            if let Some(&free) = last_pipe_free.get(inst.pipe.as_str()) {
                if issue_cy < free {
                    w.push(format!(
                        "#{} issues at cy {} but pipe '{}' free only at {} (overbooked)",
                        i, issue_cy, inst.pipe, free));
                }
            }
            last_pipe_free.insert(inst.pipe.as_str(), issue_cy + iv);
        }
        t += inst.stall;
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prog(json: &str) -> Program {
        Program::from_json(json).unwrap()
    }

    // A DFMA chain, each waiting 8 cy for the prior result.
    const FMA_CHAIN: &str = r#"{"insts":[
      {"root":"DFMA","pipe":"fp64","latency":8,"stall":8,"reads":["R6","R7"],"writes":["R2","R3"],"wrtdb":7},
      {"root":"DFMA","pipe":"fp64","latency":8,"stall":8,"reads":["R2","R3"],"writes":["R4","R5"],"wrtdb":7},
      {"root":"STG", "pipe":"lsu", "latency":1,"stall":1,"reads":["R4","R5"],"writes":[],"readb":0}
    ]}"#;

    #[test]
    fn tie_back_total_cycles_is_sum_of_stalls() {
        let p = prog(FMA_CHAIN);
        let cfg = Config::default();
        let (_tr, m) = run(&p, &cfg);
        assert_eq!(m.total_cycles, 8 + 8 + 1);
        assert_eq!(m.instructions, 3);
        assert!(check(&p, &cfg).is_empty(), "single-warp schedule must be clean");
        // Two DFMA on the 8-lane fp64 pipe.
        assert_eq!(*m.pipe_busy.get("fp64").unwrap(), 2 * cfg.op_cycles("fp64"));
    }

    #[test]
    fn zero_stall_stream_is_zero_cycles() {
        // total_cycles == Σ stalls exactly.
        let p = prog(r#"{"insts":[
          {"root":"NOP","pipe":"misc","latency":1,"stall":0},
          {"root":"NOP","pipe":"misc","latency":1,"stall":0}]}"#);
        let m = metrics(&p, &Config::default());
        assert_eq!(m.total_cycles, 0);
        assert_eq!(m.ipc, 0.0);
    }

    #[test]
    fn metrics_only_matches_full_and_allocs_no_spans() {
        let p = prog(FMA_CHAIN);
        let cfg = Config::default();
        let (tr_full, full) = run(&p, &cfg);
        let mm = metrics(&p, &cfg);
        assert_eq!(mm.total_cycles, full.total_cycles);
        assert_eq!(mm.pipe_busy, full.pipe_busy);
        assert_eq!(mm.instructions, full.instructions);
        let (tr_none, _) = run_opts(&p, &cfg, TraceMode::None);
        assert!(tr_none.spans.is_empty(), "metrics-only must build no spans");
        // A window emits only intersecting spans.
        let (tr_win, _) = run_opts(&p, &cfg, TraceMode::Window(0, 1));
        assert!(tr_win.spans.len() < tr_full.spans.len());
    }

    #[test]
    fn reuse_operands_skip_read_ports() {
        let p = prog(r#"{"insts":[
          {"root":"FFMA","pipe":"fma","latency":4,"stall":2,
           "reads":["R4","R5","R6"],"reuse":["R4","R5"],"writes":["R8"]}
        ]}"#);
        // 3 sources, 2 reuse-cached: one RF port.
        assert_eq!(p.insts[0].read_ports(), 1);
        let (tr, _m) = run(&p, &Config::default());
        let rd = tr.spans.iter().find(|s| s.name == "1 read");
        assert!(rd.is_some(), "expected a single read-port span");
    }

    #[test]
    fn lite_heavy_spacing_ffma_legal_imad_pair_overbooks() {
        // FFMA may use either FP32 pipe (interval 1), so a 1-cy gap is legal; IMAD is
        // heavy-only (interval 2), so it overbooks.
        let cfg = Config::default();
        let two = |root: &str, pipe: &str| format!(
            r#"{{"insts":[
              {{"root":"{root}","pipe":"{pipe}","latency":4,"stall":1,
                "reads":["R0","R1","R2"],"writes":["R3"]}},
              {{"root":"{root}","pipe":"{pipe}","latency":4,"stall":1,
                "reads":["R4","R5","R6"],"writes":["R7"]}},
              {{"root":"EXIT","pipe":"cbu","latency":1,"stall":1}}
            ]}}"#);
        let ffma = prog(&two("FFMA", "fma"));
        assert!(check(&ffma, &cfg).is_empty(),
                "back-to-back FFMA 1 cy apart is legal (lite+heavy, interval 1)");
        let imad = prog(&two("IMAD", "fmaheavy"));
        assert!(check(&imad, &cfg).iter().any(|m| m.contains("overbooked")),
                "IMAD pair 1 cy apart must overbook the heavy pipe (interval 2)");
    }

    #[test]
    fn chrome_json_has_events_and_unit() {
        // A global load produces the async memory lane,
        let p = prog(r#"{"insts":[
          {"root":"LDG","pipe":"lsu","latency":300,"stall":2,"reads":["R2","R3"],
           "writes":["R4"],"wrtdb":0},
          {"root":"FADD","pipe":"fma","latency":4,"stall":4,"reads":["R4"],
           "writes":["R6"],"watdb":1}
        ]}"#);
        let (tr, _m) = run(&p, &Config::default());
        let j = tr.to_chrome_json();
        assert_eq!(j["meta"]["time_unit"], "cycles");
        let evs = j["traceEvents"].as_array().unwrap();
        assert!(evs.len() > 3);
        // as a b/e pair.
        assert!(evs.iter().any(|e| e["ph"] == "b"));
        assert!(evs.iter().any(|e| e["ph"] == "e"));
    }
}
