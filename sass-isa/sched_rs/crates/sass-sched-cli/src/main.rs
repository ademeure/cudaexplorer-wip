//! Standalone CLI and benchmark runner for `sass-sched-rs`.

use clap::{Parser, Subcommand};
use flate2::read::GzDecoder;
use sass_ir::Arch;
use sass_policy::{PinSpec, PolicyConfig, PolicyPreset};
use sass_sched::{schedule_words, ScheduleStatus};
use sass_schema_bin::{decode_stream, load_or_compile_schema};
use sass_timing_db::TimingDb;
use sass_verify::verify_words;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "sass-sched-rs", about = "Pure-Rust NVIDIA SASS verifier and scheduler")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    CompileSchema {
        #[arg(long)]
        arch: String,
        #[arg(long)]
        schemas_dir: PathBuf,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
    Decode {
        #[arg(long)]
        arch: String,
        #[arg(long)]
        schemas_dir: PathBuf,
        #[arg(long)]
        words_json: PathBuf,
        #[arg(long)]
        check_legality: bool,
    },
    Verify {
        #[arg(long)]
        arch: String,
        #[arg(long)]
        schemas_dir: PathBuf,
        #[arg(long)]
        law_json: PathBuf,
        #[arg(long)]
        silicon_rules: PathBuf,
        #[arg(long)]
        contract_positions: PathBuf,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        words_json: PathBuf,
        #[arg(long)]
        elf: Option<PathBuf>,
        #[arg(long, default_value = "nvidia_mimicry")]
        preset: String,
    },
    Schedule {
        #[arg(long)]
        arch: String,
        #[arg(long)]
        schemas_dir: PathBuf,
        #[arg(long)]
        law_json: PathBuf,
        #[arg(long)]
        silicon_rules: PathBuf,
        #[arg(long)]
        contract_positions: PathBuf,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        words_json: PathBuf,
        #[arg(long)]
        elf: Option<PathBuf>,
        #[arg(long, default_value = "nvidia_mimicry")]
        preset: String,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    Bench {
        #[arg(long)]
        schemas_dir: PathBuf,
        #[arg(long)]
        law_json: Option<PathBuf>,
        #[arg(long)]
        silicon_rules: Option<PathBuf>,
        #[arg(long)]
        contract_positions: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        words_json: Option<PathBuf>,
        #[arg(long)]
        smoke_gz: Option<PathBuf>,
    },
}

fn load_complete_timing_db(
    a: Arch,
    law_json: &Path,
    silicon_rules: &Path,
    contract_positions: &Path,
    bundle: &Path,
) -> Result<TimingDb, Box<dyn std::error::Error>> {
    for (lbl, p) in [
        ("--law-json", law_json),
        ("--silicon-rules", silicon_rules),
        ("--contract-positions", contract_positions),
        ("--bundle", bundle),
    ] {
        if p.as_os_str().is_empty() {
            return Err(format!("{lbl} must name a non-empty timing file").into());
        }
    }
    let db = TimingDb::load_with_extras(
        a,
        Some(law_json),
        Some(silicon_rules),
        Some(contract_positions),
        Some(bundle),
    )?;
    if !(db.loaded_layers.law
        && db.loaded_layers.silicon_rules
        && db.loaded_layers.contract_positions
        && db.loaded_layers.mined_bundle)
    {
        return Err("all four timing layers (law, silicon_rules, contract_positions, bundle) must be loaded".into());
    }
    Ok(db)
}

fn parse_u128_vec(path: &Path) -> Result<Vec<u128>, Box<dyn std::error::Error>> {
    let txt = fs::read_to_string(path)?;
    let vals: Vec<serde_json::Value> = serde_json::from_str(&txt)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        if let Some(s) = v.as_str() {
            let clean = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
            out.push(u128::from_str_radix(clean, 16)?);
        } else if let Some(u) = v.as_u64() {
            out.push(u as u128);
        } else {
            return Err("expected hex string or integer in words_json".into());
        }
    }
    Ok(out)
}

fn read_vm_hwm_kb() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb);
        }
    }
    None
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::CompileSchema {
            arch,
            schemas_dir,
            cache_dir,
        } => {
            let a = Arch::parse(&arch)?;
            let t0 = Instant::now();
            let cs = load_or_compile_schema(a, &schemas_dir.join(a.as_str()), cache_dir.as_deref())?;
            println!(
                "compiled {}: {} variants in {:.2} ms (digest {})",
                a,
                cs.variants.len(),
                t0.elapsed().as_secs_f64() * 1e3,
                &cs.digest_hex[..16]
            );
        }
        Cmd::Decode {
            arch,
            schemas_dir,
            words_json,
            check_legality,
        } => {
            let a = Arch::parse(&arch)?;
            let cs = load_or_compile_schema(a, &schemas_dir.join(a.as_str()), None)?;
            let words = parse_u128_vec(&words_json)?;
            let decoded = decode_stream(&cs, &words, None, check_legality)?;
            println!("{}", serde_json::to_string_pretty(&decoded)?);
        }
        Cmd::Verify {
            arch,
            schemas_dir,
            law_json,
            silicon_rules,
            contract_positions,
            bundle,
            words_json,
            elf,
            preset,
        } => {
            let a = Arch::parse(&arch)?;
            let cs = load_or_compile_schema(a, &schemas_dir.join(a.as_str()), None)?;
            let db = load_complete_timing_db(
                a,
                &law_json,
                &silicon_rules,
                &contract_positions,
                &bundle,
            )?;
            let words = parse_u128_vec(&words_json)?;
            let elf_bytes = elf.map(fs::read).transpose()?;
            let pol = PolicyConfig::from_preset(PolicyPreset::parse(&preset)?);
            let rep = verify_words(&cs, &db, &words, None, elf_bytes.as_deref(), &pol, None);
            println!("{}", serde_json::to_string_pretty(&rep)?);
            if !rep.hazards.is_empty() {
                std::process::exit(1); // the report is printed; a script that checks only $? must not read it as clean
            }
        }
        Cmd::Schedule {
            arch,
            schemas_dir,
            law_json,
            silicon_rules,
            contract_positions,
            bundle,
            words_json,
            elf,
            preset,
            out_json,
        } => {
            let a = Arch::parse(&arch)?;
            let cs = load_or_compile_schema(a, &schemas_dir.join(a.as_str()), None)?;
            let db = load_complete_timing_db(
                a,
                &law_json,
                &silicon_rules,
                &contract_positions,
                &bundle,
            )?;
            let words = parse_u128_vec(&words_json)?;
            let elf_bytes = elf.map(fs::read).transpose()?;
            let pol = PolicyConfig::from_preset(PolicyPreset::parse(&preset)?);
            let mut sr = schedule_words(
                &cs,
                &db,
                &words,
                None,
                elf_bytes.as_deref(),
                &pol,
                &PinSpec::default(),
            );
            let changed = words.len() != sr.words.len()
                || words
                    .iter()
                    .zip(&sr.words)
                    .any(|(&w0, &w1)| ((w0 >> 105) & 0x1f_ffff) != ((w1 >> 105) & 0x1f_ffff));
            if a.is_edit_suspended() && changed {
                return Err("sm_75 schedule edits are suspended: they still need hardware validation on this architecture".into());
            }
            if sr.status != ScheduleStatus::Accepted {
                sr.words.clear();
                let js = serde_json::to_string_pretty(&sr)?;
                if out_json.is_some() {
                    eprintln!("{js}");
                } else {
                    println!("{js}");
                }
                std::process::exit(1);
            }
            let js = serde_json::to_string_pretty(&sr)?;
            if let Some(p) = out_json {
                fs::write(p, &js)?;
            } else {
                println!("{js}");
            }
        }
        Cmd::Bench {
            schemas_dir,
            law_json,
            silicon_rules,
            contract_positions,
            bundle,
            words_json,
            smoke_gz,
        } => {
            for (lbl, opt) in [
                ("--law-json", &law_json),
                ("--silicon-rules", &silicon_rules),
                ("--contract-positions", &contract_positions),
                ("--bundle", &bundle),
            ] {
                if opt.as_ref().is_some_and(|p| p.as_os_str().is_empty()) {
                    return Err(format!("{lbl} must name a non-empty timing file").into());
                }
            }
            if words_json.is_some() {
                for (lbl, opt) in [
                    ("--law-json", &law_json),
                    ("--silicon-rules", &silicon_rules),
                    ("--contract-positions", &contract_positions),
                    ("--bundle", &bundle),
                ] {
                    if opt.is_none() {
                        return Err(format!(
                            "bench with --words-json requires {lbl} (all four timing layers must be loaded)"
                        )
                        .into());
                    }
                }
            }
            // A bundle holds one arch, so the per-arch load timing below takes it for that arch only; a kernel of
            // another arch is refused by name when the kernels run (ArchMismatch).
            let bundle_arch = match bundle.as_deref() {
                Some(p) => Some(Arch::parse(&sass_timing_db::bundle::MinedBundle::load(p)?.arch)?),
                None => None,
            };
            for &a in &Arch::all() {
                let t0 = Instant::now();
                let cs = load_or_compile_schema(a, &schemas_dir.join(a.as_str()), None)?;
                let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let _cs_hit = load_or_compile_schema(a, &schemas_dir.join(a.as_str()), None)?;
                let warm_ms = t1.elapsed().as_secs_f64() * 1e3;
                let t2 = Instant::now();
                let _db = TimingDb::load_with_extras(
                    a,
                    law_json.as_deref(),
                    silicon_rules.as_deref(),
                    contract_positions.as_deref(),
                    bundle.as_deref().filter(|_| bundle_arch == Some(a)),
                )?;
                let timing_ms = t2.elapsed().as_secs_f64() * 1e3;
                println!(
                    "arch={:<8} variants={:<4} schema_load={:>6.2}ms (.sisa hit={:>5.2}ms) timing_load={:>6.2}ms",
                    a.as_str(),
                    cs.variants.len(),
                    cold_ms,
                    warm_ms,
                    timing_ms
                );
            }
            if let Some(wp) = words_json {
                let txt = fs::read_to_string(wp)?;
                let parsed: serde_json::Value = serde_json::from_str(&txt)?;
                if let Some(arr) = parsed.as_array() {
                    for item in arr {
                        let a = Arch::parse(item["arch"].as_str().unwrap_or("sm_100a"))?;
                        let name = item["name"].as_str().unwrap_or("kernel");
                        let raw_words = item["words"]
                            .as_array()
                            .ok_or_else(|| format!("kernel {name}: missing words array"))?;
                        let mut words = Vec::with_capacity(raw_words.len());
                        for x in raw_words {
                            let s = x.as_str().ok_or_else(|| format!("kernel {name}: non-string word"))?;
                            let c = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
                            words.push(u128::from_str_radix(c, 16)?);
                        }
                        let cs = load_or_compile_schema(a, &schemas_dir.join(a.as_str()), None)?;
                        let db = load_complete_timing_db(
                            a,
                            law_json.as_deref().unwrap(),
                            silicon_rules.as_deref().unwrap(),
                            contract_positions.as_deref().unwrap(),
                            bundle.as_deref().unwrap(),
                        )?;
                        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
                        let td = Instant::now();
                        let dec = decode_stream(&cs, &words, None, true)?;
                        let dec_ms = td.elapsed().as_secs_f64() * 1e3;
                        let tv = Instant::now();
                        let vrep = verify_words(&cs, &db, &words, None, None, &pol, None);
                        let ver_ms = tv.elapsed().as_secs_f64() * 1e3;
                        let ts = Instant::now();
                        let srep = schedule_words(&cs, &db, &words, None, None, &pol, &PinSpec::default());
                        let sch_ms = ts.elapsed().as_secs_f64() * 1e3;
                        println!(
                            "kernel={:<28} arch={:<8} n={:<4} decode={:.2}ms verify={:.2}ms(haz={}) refill={:.2}ms({:?},haz={})",
                            name, a, dec.len(), dec_ms, ver_ms, vrep.hazards.len(), sch_ms, srep.status, srep.hazards.len()
                        );
                    }
                }
            }
            if let Some(sgz) = smoke_gz {
                let f = fs::File::open(sgz)?;
                let mut dec = GzDecoder::new(f);
                let mut raw = String::new();
                dec.read_to_string(&mut raw)?;
                let v: serde_json::Value = serde_json::from_str(&raw)?;
                if let Some(ks) = v.get("kernels").and_then(|x| x.as_array()) {
                    println!("smoke metadata kernels: {} entries", ks.len());
                    for k in ks {
                        println!(
                            "  {} arch={} rows={}",
                            k["name"].as_str().unwrap_or("?"),
                            k["arch"].as_str().unwrap_or("?"),
                            k["texts"].as_array().map_or(0, |a| a.len())
                        );
                    }
                }
            }
            if let Some(hwm) = read_vm_hwm_kb() {
                println!("VmHWM peak RSS: {:.2} MiB", hwm as f64 / 1024.0);
            }
        }
    }
    Ok(())
}
