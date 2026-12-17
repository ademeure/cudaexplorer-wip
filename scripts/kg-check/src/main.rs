//! kg-check: the repository's secret judge. scripts/secret_lint.py runs it; README.md says how.
//!
//! `kg-check source` prints the source identity `make kg-check` built it with (KG_CHECK_SOURCE),
//! which scripts/kg_check.py compares with the identity of the crate's sources now.
//!
//! `kg-check secrets ...` is the secret judge itself (src/secrets.rs lists its subcommands).

mod secrets;

use std::os::unix::ffi::OsStringExt;
use std::process::ExitCode;

/// The source identity: empty for a build that did not go through `make kg-check`, which
/// scripts/kg_check.py refuses as unstamped.
const SOURCE: &str = match option_env!("KG_CHECK_SOURCE") {
    Some(s) => s,
    None => "",
};

const USAGE: &str = "usage: kg-check source | kg-check secrets ...";

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<Vec<u8>> = std::env::args_os().skip(1).map(|a| a.into_vec()).collect();
    match args.first().map(|a| a.as_slice()) {
        Some(b"source") if args.len() == 1 => {
            println!("{}", SOURCE);
            ExitCode::SUCCESS
        }
        Some(b"secrets") => secrets::main(&args[1..]),
        _ => usage(),
    }
}
