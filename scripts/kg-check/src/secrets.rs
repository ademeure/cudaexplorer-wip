//! `kg-check secrets`: the repo's one secret judge. scripts/secret_lint.py is its caller and holds no judge
//! of its own, and a tool can scrub a text through it (secret_lint.redact). It is a port of an earlier,
//! pure-Python scripts/secret_lint.py, function by function, with git as the reader as there.
//!
//! ```text
//! kg-check secrets tree ROOT [--git EXE] [--file-cap BYTES]                 the tree scan's lines
//! kg-check secrets history ROOT [--git EXE] [--file-cap BYTES] [--piece BYTES]   the history scan's lines
//! kg-check secrets findings [--fragment] < TEXT      LINE<tab>NAME per finding (main's findings)
//! kg-check secrets redact < TEXT                     START END per redacted span, in characters (main's redact)
//! kg-check secrets safe-path < PATH                  the path, redacted (main's safe_path)
//! kg-check secrets history-text < PATH\0COMMIT\0BYTES   COMMIT: NAME per finding (main's _history_findings)
//! kg-check secrets unnamed-token < VALUE             1 or 0 (main's _unnamed_token)
//! kg-check secrets grep-lines < GIT_GREP_OUTPUT      the tree scan's lines for `git grep -o -n -z` output
//!                                                    of grep-pattern (the shadow run's commits)
//! kg-check secrets names                             the vendor shapes' names, in the table's order
//! kg-check secrets grep-pattern                      the PCRE pattern git grep runs (main's _GREP)
//! ```
//!
//! Every answer is framed so that the caller can tell a whole answer from a cut or empty one: each record ends in
//! a NUL (a path may hold a newline or any of str.splitlines' separators, never a NUL), and the answer's last
//! line, written only after every record, is `end N`, where N is the number of records; for redact it is
//! `end N CHARS` and for safe-path `end CHARS`, CHARS being the length in characters of the text judged or
//! answered, so a cut text cannot pass either. Every text arrives on stdin, never in argv, which any user can
//! read.
//!
//! Exit 0 when it judged (findings or not), 2 for a usage error, and for a refusal the status of its kind in
//! scan::REFUSED (3 a git command failed, 4 a shallow or grafted clone, 5 a file it could not read), with main's
//! own words on stderr for a person who runs it by hand; the caller reads the status alone and drops stderr, so it
//! relays nothing this binary writes on any failure. --git, --file-cap and --piece are the selftest's:
//! main's selftest set the same three (_GIT[0], _FILE_CAP, _PIECE) to plant a failing git and to reach the caps
//! with small files.
//!
//! Nothing this binary writes holds a matched value: a finding is a path, a line and a pattern's name, or a
//! commit and a name; a path is printed through safe_path; git's error text is never kept; redact answers
//! positions, not text; and a panic prints only where in this source it happened, never its message, which could
//! carry text.

mod judge;
mod pytext;
mod scan;
mod table;

use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: kg-check secrets tree|history ROOT [--git EXE] [--file-cap BYTES] [--piece BYTES] \
                     | findings [--fragment] | redact | safe-path | history-text | unnamed-token \
                     | names | grep-pattern | grep-lines";

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(2)
}

fn stdin_bytes() -> Option<Vec<u8>> {
    let mut input = Vec::new();
    io::stdin().lock().read_to_end(&mut input).ok()?;
    Some(input)
}

fn emit(out: &[u8]) -> ExitCode {
    let mut stdout = io::stdout().lock();
    if stdout.write_all(out).and_then(|_| stdout.flush()).is_err() {
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

/// An answer: each record ended by a NUL, then the end mark `end <counts...>`.
fn framed(records: impl IntoIterator<Item = String>, more: &[usize]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut n = 0usize;
    for record in records {
        out.extend_from_slice(record.as_bytes());
        out.push(0);
        n += 1;
    }
    let counts: Vec<String> = std::iter::once(n).chain(more.iter().copied()).map(|c| c.to_string()).collect();
    out.extend_from_slice(format!("end {}\n", counts.join(" ")).as_bytes());
    out
}

/// The tree or history scan: ROOT, then the selftest's options.
fn scan_command(history: bool, args: &[Vec<u8>]) -> ExitCode {
    let Some((root, rest)) = args.split_first() else { return usage() };
    let mut git = scan::Git {
        exe: OsString::from("git"),
        root: PathBuf::from(OsString::from_vec(root.clone())),
        file_cap: scan::FILE_CAP,
        piece: scan::PIECE,
    };
    let number = |v: &Vec<u8>| std::str::from_utf8(v).ok().and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0);
    let mut i = 0;
    while i < rest.len() {
        let value = rest.get(i + 1);
        match (rest[i].as_slice(), value) {
            (b"--git", Some(v)) => git.exe = OsString::from_vec(v.clone()),
            (b"--file-cap", Some(v)) => match number(v) {
                Some(n) => git.file_cap = n,
                None => return usage(),
            },
            (b"--piece", Some(v)) if history => match number(v) {
                Some(n) => git.piece = n,
                None => return usage(),
            },
            _ => return usage(),
        }
        i += 2;
    }
    match if history { scan::scan_history(&git) } else { scan::scan(&git) } {
        Ok(found) => emit(&framed(found, &[])),
        Err(scan::Refusal(status, message)) => {
            eprintln!("{message}"); // for a person who runs it by hand: the caller reads the status alone
            ExitCode::from(status)
        }
    }
}

/// The character offset of each byte offset in `spans`, which are in order and on character boundaries.
fn char_spans(text: &str, spans: &[(usize, usize)]) -> Vec<String> {
    let mut out = Vec::with_capacity(spans.len());
    let (mut byte, mut chars) = (0usize, 0usize);
    let mut to = |at: usize| {
        chars += text[byte..at].chars().count();
        byte = at;
        chars
    };
    for &(s, e) in spans {
        let start = to(s);
        let end = to(e);
        out.push(format!("{start} {end}"));
    }
    out
}

pub fn main(args: &[Vec<u8>]) -> ExitCode {
    std::panic::set_hook(Box::new(|info| {
        let at = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        eprintln!("kg-check secrets: internal error at {at}");
    }));
    let Some((command, rest)) = args.split_first() else { return usage() };
    match (command.as_slice(), rest) {
        (b"tree", _) => scan_command(false, rest),
        (b"history", _) => scan_command(true, rest),
        (b"names", []) => emit(&framed(table::VENDORS.iter().map(|v| v.name.to_string()), &[])),
        (b"grep-lines", []) => {
            let Some(raw) = stdin_bytes() else { return usage() };
            emit(&framed(scan::grep_lines(&raw, ""), &[]))
        }
        (b"grep-pattern", []) => emit(&framed([table::grep_pattern().to_string()], &[])),
        (b"history-text", []) => {
            // PATH, a NUL, COMMIT, a NUL, then the bytes
            let Some(raw) = stdin_bytes() else { return usage() };
            let mut parts = raw.splitn(3, |&b| b == 0);
            let (Some(path), Some(commit), Some(body)) = (parts.next(), parts.next(), parts.next()) else {
                return usage();
            };
            let (path, commit) = (pytext::utf8(path), pytext::utf8(commit));
            emit(&framed(scan::history_findings(body, &path, &commit), &[]))
        }
        (b"findings" | b"redact" | b"safe-path" | b"unnamed-token", _) => {
            let fragment = match rest {
                [] => false,
                [flag] if flag.as_slice() == b"--fragment" && command.as_slice() == b"findings" => true,
                _ => return usage(),
            };
            let Some(raw) = stdin_bytes() else { return usage() };
            let text = pytext::utf8(&raw);
            match command.as_slice() {
                b"findings" => emit(&framed(
                    judge::findings(&text, fragment).into_iter().map(|(n, name)| format!("{n}\t{name}")),
                    &[],
                )),
                b"redact" => {
                    let spans = judge::redact_spans(&text);
                    emit(&framed(char_spans(&text, &spans), &[text.chars().count()]))
                }
                b"safe-path" => {
                    let safe = judge::safe_path(&text);
                    let chars = safe.chars().count();
                    let mut out = safe.into_bytes();
                    out.push(0);
                    out.extend_from_slice(format!("end {chars}\n").as_bytes());
                    emit(&out)
                }
                _ => emit(&framed([(if judge::unnamed_token(&text) { "1" } else { "0" }).to_string()], &[])),
            }
        }
        _ => usage(),
    }
}
