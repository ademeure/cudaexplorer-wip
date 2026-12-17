mod accept;
mod config;
mod crypto;
mod html;
mod http1;
mod relay;
mod router;
mod state;
mod tls;
mod upstream;

use std::path::PathBuf;
use std::process::ExitCode;

use crate::accept::{bind_listener, run_server};
use crate::config::{apply_test_limits, load_config};
use crate::state::GatewayState;
use crate::tls::load_tls_acceptor;

const USAGE: &str =
    "usage: kg-edge gateway --dir DIR [--check] [--plaintext [--count-loopback] [--test-limits NAME=VALUE,...]]";

struct CliArgs {
    dir: PathBuf,
    plaintext: bool,
    count_loopback: bool,
    test_limits: Option<String>,
    check: bool,
}

/// `kg-edge gateway --dir DIR [--check]` is what proxy.py execs (unless GW_EDGE=0): DIR holds gateway.env, cert.pem and
/// key.pem. `--plaintext` (no TLS) and `--count-loopback` (count 127.0.0.1 as any client, as proxy.py's tests do by
/// setting FRONT_PEER and BIND) and `--test-limits` (shorter timeouts and limits, config.rs apply_test_limits) are for
/// tests only, need `--plaintext`, and refuse any bind but a loopback one.
fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1).peekable();
    if matches!(args.peek().map(|s| s.as_str()), Some("gateway")) {
        args.next();
    }
    let mut dir: Option<PathBuf> = None;
    let mut plaintext = false;
    let mut count_loopback = false;
    let mut test_limits = None;
    let mut check = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dir" => dir = Some(PathBuf::from(args.next().ok_or_else(|| USAGE.to_string())?)),
            "--plaintext" => plaintext = true,
            "--count-loopback" => count_loopback = true,
            "--test-limits" => test_limits = Some(args.next().ok_or_else(|| USAGE.to_string())?),
            "--check" => check = true,
            _ => return Err(USAGE.to_string()),
        }
    }
    if (count_loopback || test_limits.is_some()) && !plaintext {
        return Err(format!("--count-loopback and --test-limits are for tests and need --plaintext; {USAGE}"));
    }

    let resolved_dir = match dir {
        Some(d) => d,
        None => std::env::current_dir().map_err(|e| format!("cannot determine cwd: {e}"))?,
    };
    Ok(CliArgs {
        dir: resolved_dir,
        plaintext,
        count_loopback,
        test_limits,
        check,
    })
}

/// A gateway holds two sockets per connection (the client's and the backend's) and an epoll descriptor per request
/// in flight, so 256 connections need about 800 descriptors, near the soft limit of 1024 a systemd service starts
/// with. Raise the soft limit to the hard one, as far as 65536, so the cap in GW_MAX_CONNECTIONS is what limits.
fn raise_open_files_limit() {
    let mut lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) } != 0 {
        return;
    }
    let want = lim.rlim_max.min(65536);
    if lim.rlim_cur < want {
        lim.rlim_cur = want;
        unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &lim) };
    }
}

fn run() -> Result<(), String> {
    let cli = parse_args()?;
    let mut cfg = load_config(&cli.dir, cli.plaintext, cli.count_loopback)?;
    if cli.plaintext && !is_loopback_bind(&cfg.bind) {
        return Err(format!(
            "--plaintext and the flags that need it are for tests on a loopback bind, and GW_BIND is {}",
            cfg.bind
        ));
    }
    if let Some(spec) = &cli.test_limits {
        apply_test_limits(&mut cfg, spec)?;
    }
    let tls_acc = if cli.plaintext {
        None
    } else {
        Some(load_tls_acceptor(&cli.dir)?)
    };

    if cli.check {
        println!(
            "configuration OK: bind={} port={} apps={}",
            cfg.bind,
            cfg.port,
            cfg.app_names_csv()
        );
        return Ok(());
    }

    raise_open_files_limit();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to build tokio runtime: {e}"))?;

    let listener = rt.block_on(async { bind_listener(&cfg) })?;
    let where_host = if cfg.bind == "127.0.0.1" {
        "127.0.0.1"
    } else {
        cfg.public_ip.as_str()
    };
    let scheme = if cfg.plaintext { "http" } else { "https" };
    // Never print PREFIX in logs: the prefix is part of the secret address.
    eprintln!(
        "gateway up on {}://{}:{}/ (bind {})",
        scheme, where_host, cfg.port, cfg.bind
    );
    for line in cfg.caps_lines() {
        eprintln!("{line}");
    }
    if let Some(warn) = cfg.seats_warning() {
        eprintln!("{warn}");
    }

    let state = GatewayState::new(cfg);
    rt.block_on(run_server(listener, state, tls_acc));
    Ok(())
}

fn is_loopback_bind(bind: &str) -> bool {
    bind.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::from(1)
        }
    }
}
