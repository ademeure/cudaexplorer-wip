//! CLI: read a scheduled-program JSON (file or stdin), run the model, print a
//! report and write a Chrome/Perfetto trace (`sm-model prog.json -o trace.json`).

use std::io::Read;

/// Arch string to config stem (the stall subsystem's ARCH_ALIAS: sm_NNN -> sm_NNNa).
fn normalize_arch(a: &str) -> String {
    match a {
        "sm_100" | "sm_100f" => "sm_100a".into(),
        "sm_103" => "sm_103a".into(),
        "sm_120" => "sm_120a".into(),
        "sm_90" => "sm_90a".into(),
        other => other.to_string(),
    }
}

/// IPC, per-pipe utilisation, bottleneck, bound assessment and, if given, the
/// model-vs-measured error.
fn report(m: &sm_model::Metrics, cfg: &sm_model::Config, warps: Option<usize>, measured: Option<u64>) {
    eprintln!("instructions={} total_cycles={} ipc={:.3}", m.instructions, m.total_cycles, m.ipc);
    let tot = m.total_cycles.max(1) as f64;
    // Utilisation = busy / (cycles x copies in the SM): execution pipes have one per
    // scheduler, LSU/TEX one per SM.
    let nsched = cfg.front.schedulers_per_sm.max(1) as f64;
    let copies = |pipe: &str| if cfg.pipes.get(pipe).is_some_and(|p| p.variable) { 1.0 } else { nsched };
    let mut by_util: Vec<_> = m.pipe_busy.iter()
        .map(|(p, b)| (p, *b, 100.0 * *b as f64 / (tot * copies(p)))).collect();
    by_util.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    for (pipe, busy, util) in &by_util {
        eprintln!("  pipe {:>8}  busy {:>8} cy  ({:.1}% util)", pipe, busy, util);
    }
    if let Some((pipe, _busy, busy_pct)) = by_util.first() {
        let note = match warps {
            Some(n) => format!("{n} warps — IPC saturates as the busiest pipe fills"),
            None => "single warp — Phase 3's many warps fill the gaps".into(),
        };
        eprintln!("bottleneck: {pipe} pipe at {:.1}% utilisation ({note})", busy_pct);
        let peak_ipc = (cfg.front.schedulers_per_sm * cfg.front.dispatch_width) as f64;
        let busy_frac = busy_pct / 100.0;
        let n = warps.unwrap_or(1);
        let assess = if n < 16 {
            format!("under-occupied at {n} warp(s) — add warps (toward {} resident) \
                     before judging the bound", cfg.front.schedulers_per_sm * cfg.front.warps_per_scheduler)
        } else if busy_frac >= 0.80 {
            format!("COMPUTE-bound on the {pipe} pipe ({:.0}% busy) — needs fewer \
                     {pipe} ops or a wider pipe", busy_frac * 100.0)
        } else if m.ipc >= 0.85 * peak_ipc {
            format!("DISPATCH/ISSUE-bound (IPC {:.2} near the {:.0}-issue/cy peak)", m.ipc, peak_ipc)
        } else {
            format!("LATENCY-bound (IPC {:.2}, busiest pipe only {:.0}%) — warps can't \
                     hide it; shorten dependency chains or cut memory latency", m.ipc, busy_frac * 100.0)
        };
        eprintln!("assessment: {assess}");
    }
    if let Some(meas) = measured {
        let err = 100.0 * (m.total_cycles as f64 - meas as f64) / meas.max(1) as f64;
        eprintln!("validation: model {} vs measured {meas} cy → {err:+.1}% ({})",
                  m.total_cycles,
                  if err.abs() < 10.0 { "within 10%" }
                  else if err > 0.0 { "model OVER-predicts (too-high latencies/intervals?)" }
                  else { "model UNDER-predicts (missing a stall/contention source?)" });
    }
}

fn main() -> anyhow::Result<()> {
    let argv: Vec<String> = std::env::args().collect();

    // `--dump-config`: the default model; per-arch files are configs/<arch>.json.
    if argv.iter().any(|a| a == "--dump-config") {
        println!("{}", sm_model::Config::default().to_json());
        return Ok(());
    }

    let flag = |name: &str| {
        argv.iter().position(|a| a == name).and_then(|i| argv.get(i + 1)).cloned()
    };
    let cfg_path = flag("-c");
    let out_path = flag("-o");
    // --warps N: the Phase-3 engine with N copies (N=1 must match the replay).
    let warps: Option<usize> = flag("--warps").and_then(|s| s.parse().ok());
    // --metrics: no trace.
    let metrics_only = argv.iter().any(|a| a == "--metrics");
    // --window a:b: only spans in [a,b).
    let window: Option<(u64, u64)> = flag("--window").and_then(|s| {
        let (a, b) = s.split_once([':', '-'])?;
        Some((a.parse().ok()?, b.parse().ok()?))
    });
    let trace_mode = |emit: bool| match (emit, window) {
        (false, _) => sm_model::TraceMode::None,
        (true, Some((a, b))) => sm_model::TraceMode::Window(a, b),
        (true, None) => sm_model::TraceMode::All,
    };
    // --sweep: 1..64 warps, the latency-hiding curve.
    let sweep = argv.iter().any(|a| a == "--sweep");
    // --sensitivity: perturb each parameter at full occupancy to find the
    // dominant bottleneck.
    let sensitivity = argv.iter().any(|a| a == "--sensitivity");
    // --measured <cy>: silicon cycles for this SM's warps (M8 validation).
    let measured: Option<u64> = flag("--measured").and_then(|s| s.parse().ok());
    // --calibrate <param>: grid-search a GUESS knob against --measured.
    let calibrate: Option<String> = flag("--calibrate");
    // The one positional argument is the input file.
    let warps_str = warps.map(|n| n.to_string());
    let measured_str = measured.map(|n| n.to_string());
    let window_str = flag("--window");
    let flag_vals: Vec<&String> = [&cfg_path, &out_path, &warps_str, &measured_str, &calibrate, &window_str]
        .iter().filter_map(|x| x.as_ref()).collect();
    let in_path = argv.iter().skip(1).find(|a| {
        !a.starts_with('-') && a.as_str() != "-" && !flag_vals.contains(a)
    });

    let input = match in_path {
        Some(p) => std::fs::read_to_string(p)?,
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        }
    };

    // -c file, else configs/<arch>.json for the kernel's arch, else the default; a
    // wrong arch's config is a real error (sm_100a under sm_103a's 64-cy FP64).
    let select_cfg = |arch: &str| -> anyhow::Result<sm_model::Config> {
        Ok(match &cfg_path {
            Some(p) => sm_model::Config::from_json(&std::fs::read_to_string(p)?)?,
            None => {
                let a = normalize_arch(arch);
                // SM_MODEL_CONFIGS overrides the compile-time CARGO_MANIFEST_DIR.
                let dir = std::env::var("SM_MODEL_CONFIGS")
                    .unwrap_or_else(|_| format!("{}/configs", env!("CARGO_MANIFEST_DIR")));
                let p = format!("{dir}/{a}.json");
                match std::fs::read_to_string(&p) {
                    Ok(s) => { eprintln!("using machine model {a} ({p})");
                               sm_model::Config::from_json(&s)? }
                    Err(_) => { eprintln!("no config for arch '{arch}' — using default");
                                sm_model::Config::default() }
                }
            }
        })
    };

    // `{"warps":[…]}` replays distinct per-warp streams (M8); `{"insts":[…]}` is one
    // kernel replayed N times.
    if let Some(warp_progs) = sm_model::Program::warps_from_json(&input) {
        let cfg = select_cfg(warp_progs.first().map(|p| p.arch.as_str()).unwrap_or(""))?;
        let refs: Vec<&sm_model::Program> = warp_progs.iter().collect();
        eprintln!("captured trace: replaying {} distinct warps", refs.len());
        let (tr, m) = sm_model::engine::run_opts(&refs, &cfg, trace_mode(!metrics_only));
        report(&m, &cfg, Some(refs.len()), measured);
        if !metrics_only {
            let json = serde_json::to_string(&tr.to_chrome_json())?;
            match &out_path {
                Some(p) => { std::fs::write(p, &json)?; eprintln!("wrote {} trace spans to {p}", tr.spans.len()); }
                None => println!("{json}"),
            }
        }
        return Ok(());
    }

    let prog = sm_model::Program::from_json(&input)?;
    let cfg = select_cfg(&prog.arch)?;
    for w in sm_model::check(&prog, &cfg) {
        eprintln!("warning: {w}");
    }

    if sweep {
        // IPC as warps hide latency, up to the SM cap.
        let nsched = cfg.front.schedulers_per_sm.max(1) as f64;
        let resident = cfg.front.schedulers_per_sm * cfg.front.warps_per_scheduler;
        eprintln!("occupancy sweep ({} schedulers, {resident} resident warps max):",
                  cfg.front.schedulers_per_sm);
        eprintln!("  warps   total_cy      IPC   busiest-pipe");
        for &n in &[1usize, 2, 4, 8, 16, 32, 48, 64] {
            if (n as u32) > resident { break; } // don't sweep past resident slots
            let refs: Vec<&sm_model::Program> = std::iter::repeat_n(&prog, n).collect();
            let m = sm_model::engine::metrics(&refs, &cfg);
            let tot = m.total_cycles.max(1) as f64;
            let top = m.pipe_busy.iter()
                .map(|(p, b)| {
                    let copies = if cfg.pipes.get(p).is_some_and(|x| x.variable) { 1.0 } else { nsched };
                    (p.as_str(), 100.0 * *b as f64 / (tot * copies))
                })
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(("-", 0.0));
            eprintln!("  {:>5}  {:>9}  {:>7.3}  {} {:.0}%", n, m.total_cycles, m.ipc, top.0, top.1);
        }
        return Ok(());
    }

    if sensitivity {
        // Re-run a full-occupancy load with each parameter improved; the biggest ΔIPC
        // is the dominant bottleneck.
        let n = warps.unwrap_or(64);
        let refs: Vec<&sm_model::Program> = std::iter::repeat_n(&prog, n).collect();
        let ipc = |c: &sm_model::Config| sm_model::engine::metrics(&refs, c).ipc;
        let base = ipc(&cfg);
        eprintln!("sensitivity at {n} warps (baseline IPC {base:.3}); ΔIPC if we…");
        let mut rows: Vec<(String, f64)> = Vec::new();
        let mut probe = |label: &str, mut c: sm_model::Config, edit: &dyn Fn(&mut sm_model::Config)| {
            edit(&mut c);
            rows.push((label.to_string(), ipc(&c) - base));
        };
        // "2x faster" scales op_cycles and issue_interval (configs set the latter, e.g.
        // consumer fp64 64/64, so op_cycles alone may do nothing).
        fn twice(c: &mut sm_model::Config, pipe: &str) {
            if let Some(p) = c.pipes.get_mut(pipe) {
                let (oc, iv) = (p.op_cycles(), p.issue_interval());
                p.op_cycles = Some((oc / 2).max(1));
                p.issue_interval = Some((iv / 2).max(1));
            }
        }
        probe("make fp64 2× faster", cfg.clone(), &|c| twice(c, "fp64"));
        probe("make fma 2× faster", cfg.clone(), &|c| twice(c, "fma"));
        probe("double LSU drain rate", cfg.clone(), &|c| c.mem.lsu_drain_per_cy *= 2);
        probe("all loads hit L1", cfg.clone(), &|c| c.mem.l1_hit_rate = 1.0);
        probe("double MIO queue depth", cfg.clone(), &|c| c.mem.mio_queue_depth *= 2);
        drop(probe);
        // The warp count comes from the program refs: re-run with twice the warps.
        {
            let refs2: Vec<&sm_model::Program> = std::iter::repeat_n(&prog, n * 2).collect();
            rows.push(("double resident warps".to_string(),
                       sm_model::engine::metrics(&refs2, &cfg).ipc - base));
        }
        rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (label, d) in &rows {
            eprintln!("  {:+.3}  {}", d, label);
        }
        return Ok(());
    }

    if let Some(param) = &calibrate {
        // Grid-search a GUESS knob for the best match to --measured.
        let meas = measured.expect("--calibrate needs --measured <cy>") as f64;
        let n = warps.unwrap_or(32);
        let refs: Vec<&sm_model::Program> = std::iter::repeat_n(&prog, n).collect();
        // (label, setter, candidates) per knob.
        let cycles = |set: &dyn Fn(&mut sm_model::Config)| {
            let mut c = cfg.clone(); set(&mut c);
            sm_model::engine::metrics(&refs, &c).total_cycles as f64
        };
        let cands: Vec<f64> = match param.as_str() {
            "l1_hit_rate" | "l2_hit_rate" => (0..=20).map(|i| i as f64 / 20.0).collect(),
            // sm_120 measured an LDG in-flight knee at 24; reach past it.
            "mio_queue_depth" => (1..=64).map(|i| i as f64).collect(),
            "lsu_drain_per_cy" => (1..=4).map(|i| i as f64).collect(),
            other => { eprintln!("unknown --calibrate param '{other}' (try l1_hit_rate/\
                l2_hit_rate/mio_queue_depth/lsu_drain_per_cy)"); return Ok(()); }
        };
        let mut best = (f64::INFINITY, 0.0, 0.0);
        for v in cands {
            let cy = cycles(&|c| match param.as_str() {
                "l1_hit_rate" => c.mem.l1_hit_rate = v,
                "l2_hit_rate" => c.mem.l2_hit_rate = v,
                "mio_queue_depth" => c.mem.mio_queue_depth = v as u32,
                "lsu_drain_per_cy" => c.mem.lsu_drain_per_cy = v as u32,
                _ => {}
            });
            let err = (cy - meas).abs();
            if err < best.0 { best = (err, v, cy); }
        }
        eprintln!("calibrated {param} = {:.3} → model {:.0} cy vs measured {meas:.0} \
                   ({:+.1}%) at {n} warps", best.1, best.2, 100.0 * (best.2 - meas) / meas);
        return Ok(());
    }

    let (tr, m) = match warps {
        Some(n) => {
            let refs: Vec<&sm_model::Program> = std::iter::repeat_n(&prog, n).collect();
            let s = cfg.front.schedulers_per_sm;
            let tag = if metrics_only { " (metrics only)" } else { "" };
            eprintln!("Phase-3 engine: {n} warp(s) across {s} schedulers{tag}");
            sm_model::engine::run_opts(&refs, &cfg, trace_mode(!metrics_only))
        }
        None => sm_model::run(&prog, &cfg),
    };

    report(&m, &cfg, warps, measured);

    if metrics_only {
        return Ok(()); // report already printed; no trace built
    }
    let json = serde_json::to_string(&tr.to_chrome_json())?;
    match &out_path {
        Some(p) => {
            std::fs::write(p, &json)?;
            eprintln!("wrote {} trace spans to {p}", tr.spans.len());
        }
        None => println!("{json}"),
    }
    Ok(())
}
