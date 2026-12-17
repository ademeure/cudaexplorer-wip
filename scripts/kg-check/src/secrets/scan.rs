//! The readers: main's tree scan (scan, _grep, _staged, _read_blobs, _batch) and history scan (scan_history,
//! _history_findings, _cat_file, _blob_findings, _tree_findings) of the Python secret lint. git does all the
//! reading, with the same commands and the same pinned settings as main's _GIT, and this binary reads no tracked
//! file by a route main does not use: the one direct read is the tree scan's loop over `git ls-files`, which
//! opens each listed working-tree file as main's does.
//!
//! A refusal is a `Refusal`: its kind's exit status, which is all the caller reads, and main's own message for a
//! person who runs the binary by hand. git's own error text is never kept or printed, because it can quote a config
//! value or a path that holds a secret.
//!
//! On Linux every git child is started with PR_SET_PDEATHSIG set to SIGKILL, so it dies with the thread that started
//! it. Each is started from the main thread, which lives as long as the binary (the cat-file feeder and the stderr
//! drain threads only write and read its pipes), so no git outlives a binary that is killed.

use super::judge::{self, ASSIGNMENT_NAME, UNREAD};
use super::pytext::{splitlines, splitlines_keep, utf8};
use super::table;
use std::collections::{BTreeSet, HashSet};
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::ffi::OsStringExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, ExitStatus, Stdio};
use std::thread;

/// Each kind of refusal and its exit status, the binary's only word to its caller about a refusal (the caller reads
/// and drops stderr). scripts/secret_lint.py's REFUSED is the same table, and extra-tests/dev/test_secret_lint.py checks that the
/// two agree. The statuses are distinct and none is 0 (judged), 1, 2 (usage) or 101 (a panic).
pub const REFUSED: [(&str, u8); 3] = [("git", 3), ("shallow", 4), ("unreadable", 5)];

/// A refusal: its kind's exit status (REFUSED) and main's message, which the binary prints on stderr.
pub struct Refusal(pub u8, pub String);

impl Refusal {
    fn of(kind: &str, message: String) -> Refusal {
        let status = REFUSED.iter().find(|(k, _)| *k == kind).expect("a kind of REFUSED").1;
        Refusal(status, message)
    }
}

#[cfg(target_os = "linux")]
extern "C" {
    fn prctl(option: i32, ...) -> i32;
}

/// prctl's PR_SET_PDEATHSIG and the signal it sends (linux/prctl.h, signal.h)
#[cfg(target_os = "linux")]
const PR_SET_PDEATHSIG: i32 = 1;
#[cfg(target_os = "linux")]
const SIGKILL: std::ffi::c_ulong = 9;

/// Run in a git child between fork and exec: the child is sent SIGKILL when the thread that started it ends.
/// Linux alone has this; elsewhere a git child can outlive a killed binary, as any child process can.
#[cfg(target_os = "linux")]
fn die_with_parent() -> io::Result<()> {
    // SAFETY: prctl(PR_SET_PDEATHSIG, signal) reads its two arguments and nothing else
    if unsafe { prctl(PR_SET_PDEATHSIG, SIGKILL) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn die_with_parent() -> io::Result<()> {
    Ok(())
}

type Result<T> = std::result::Result<T, Refusal>;

/// git's own settings that could hide or reshape what the scans read, pinned on the command line (main's _GIT).
const PINS: [&str; 15] = [
    "--no-replace-objects", "-c", "log.showRoot=true", "-c", "grep.column=false", "-c", "core.quotePath=false",
    "-c", "i18n.logOutputEncoding=UTF-8", "-c", "color.ui=never",
    // no line-ending conversion, whose warnings on stderr would refuse a clean tree
    "-c", "core.autocrlf=false", "-c", "core.safecrlf=false",
];

/// the largest UTF-16 file or tagged blob the scans read whole (main's _FILE_CAP); a larger one is a finding
pub const FILE_CAP: usize = 64 << 20;
/// the history scan's pieces and the carry between them (main's _PIECE and _CARRY)
pub const PIECE: usize = 1 << 20;
const CARRY: usize = 512;
/// the strings at least one of which every finding's text holds, apart from a bare token (main's _KEYS)
const KEYS: [&str; 36] = [
    "token", "secret", "pass", "cred", "actor_key", "signing_key", "apikey", "api_key", "access_key", "actor-key",
    "signing-key", "api-key", "access-key", "private", "gw_prefix", "owner", "bearer", "basic", "-u", "--user",
    "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "sk-", "kgs-", "ak-", "as-", "xox", "xapp-",
    "hooks.slack.com", "kbox/bundle/", "kbox/script/", "://",
];

/// The git the scans run and the limits the selftest lowers.
pub struct Git {
    pub exe: OsString,
    pub root: PathBuf,
    pub file_cap: usize,
    pub piece: usize,
}

/// main's returncode: the exit code, or minus the signal that killed the process.
fn code(status: ExitStatus) -> i32 {
    status.code().unwrap_or_else(|| -status.signal().unwrap_or(0))
}

/// main's _git_failed.
fn git_failed(what: &str, rc: i32) -> Refusal {
    let how = if rc != 0 && rc != 1 { format!("exited {rc}") } else { "reported an error".to_string() };
    Refusal::of("git", format!("secret_lint: {what} {how}; rerun it by hand to see why"))
}

fn not_started(what: &str) -> Refusal {
    Refusal::of("git", format!("secret_lint: {what} could not be started; rerun it by hand to see why"))
}

impl Git {
    fn cmd(&self) -> Command {
        let mut c = Command::new(&self.exe);
        c.args(PINS).arg("-C").arg(&self.root);
        // SAFETY: between fork and exec, die_with_parent calls prctl alone, which is async-signal-safe and touches
        // no memory of this process
        unsafe {
            c.pre_exec(die_with_parent);
        }
        c
    }

    /// One git run read whole, as main's subprocess.run(capture_output=True).
    fn run(&self, what: &str, args: &[OsString]) -> Result<(i32, Vec<u8>, Vec<u8>)> {
        let out = self.cmd().args(args).stdin(Stdio::null()).output().map_err(|_| not_started(what))?;
        Ok((code(out.status), out.stdout, out.stderr))
    }

    /// A run that must exit 0 with nothing on its error stream.
    fn clean(&self, what: &str, args: &[&str]) -> Result<Vec<u8>> {
        let args: Vec<OsString> = args.iter().map(OsString::from).collect();
        let (rc, out, err) = self.run(what, &args)?;
        if rc != 0 || !err.is_empty() {
            return Err(git_failed(what, rc));
        }
        Ok(out)
    }
}

// ---- the tree scan ---------------------------------------------------------------------------------------------

/// `path<tag>:line: pattern name` for each finding in git grep's matches of the grep pattern, over the working
/// tree, or over what `where_` names (--cached and paths) (main's _grep).
fn grep(git: &Git, where_: &[OsString], tag: &str) -> Result<Vec<String>> {
    // --no-color too, because a color.grep of always would colour even a pipe
    let mut args: Vec<OsString> =
        ["grep", "--no-color", "-a", "-o", "-n", "-z", "-P", "-e", table::grep_pattern()].iter().map(OsString::from).collect();
    args.extend(where_.iter().cloned());
    let (rc, out, err) = git.run("git grep", &args)?;
    if (rc != 0 && rc != 1) || !err.is_empty() {
        return Err(git_failed("git grep", rc)); // 1: no match
    }
    Ok(grep_lines(&out, tag))
}

/// The lines for git grep's `-o -n -z` output: each record `path NUL line NUL fragment`, the fragment judged
/// as one (main's _grep, lines 570-577).
pub fn grep_lines(out: &[u8], tag: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for rec in out.split(|&b| b == b'\n') {
        let parts: Vec<&[u8]> = rec.splitn(3, |&b| b == 0).collect();
        if parts.len() == 3 {
            let path = judge::safe_path(&utf8(parts[0]));
            let line = utf8(parts[1]);
            for (_, name) in judge::findings(&utf8(parts[2]), true) {
                lines.push(format!("{path}{tag}:{line}: {name}"));
            }
        }
    }
    lines
}

/// `path (staged):line: pattern name` for each finding in the staged copy of each file whose working copy
/// differs (main's _staged).
fn staged(git: &Git) -> Result<Vec<String>> {
    let changed = git.clean("git diff", &["diff", "--name-only", "-z", "--no-renames"])?;
    let paths: BTreeSet<&[u8]> = changed.split(|&b| b == 0).filter(|p| !p.is_empty()).collect();
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let specs: Vec<OsString> =
        paths.iter().map(|p| OsString::from_vec([b":(literal)".as_slice(), p].concat())).collect();
    let mut out = Vec::new();
    for chunk in specs.chunks(500) {
        // a few hundred paths per call stay far under ARG_MAX
        let mut where_: Vec<OsString> = vec!["--cached".into(), "--".into()];
        where_.extend(chunk.iter().cloned());
        out.extend(grep(git, &where_, " (staged)")?);
    }
    let index = git.clean("git ls-files", &["ls-files", "-s", "-z"])?;
    let mut wanted: Vec<(Vec<u8>, Vec<u8>, bool)> = Vec::new(); // (sha, path, is a symlink)
    for entry in index.split(|&b| b == 0) {
        let (meta, path) = match entry.iter().position(|&b| b == b'\t') {
            Some(i) => (&entry[..i], &entry[i + 1..]),
            None => (entry, &b""[..]),
        };
        if paths.contains(path) && !meta.is_empty() && !meta.starts_with(b"160000") {
            let sha = meta.split(|&b| b == b' ').filter(|f| !f.is_empty()).nth(1).unwrap_or(b"").to_vec();
            wanted.push((sha, path.to_vec(), meta.starts_with(b"120000")));
        }
    }
    for (path, body) in read_blobs(git, &wanted)? {
        let text = utf8(&path);
        let name = format!("{} (staged)", judge::safe_path(&text));
        for (n, what) in blob_findings(body.as_deref(), &text) {
            out.push(format!("{name}:{n}: {what}"));
        }
    }
    Ok(out)
}

/// Kills the child unless it was waited for, so no git is left behind on any way out.
struct Reaped(Option<Child>);

impl Drop for Reaped {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Up to n bytes, fewer only at the end of the stream, as Python's BufferedReader.read(n).
fn read_up_to(r: &mut impl Read, n: usize) -> io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(n.min(1 << 20));
    r.take(n as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

/// (path, bytes or None when too large) for each (sha, path, is a symlink) in wanted whose blob git grep cannot
/// read: a symlink's target, one named for a secret or a token, or UTF-16 text. One cat-file --batch streams
/// them all, and every other blob passes by in pieces without being kept (main's _read_blobs and _batch).
fn read_blobs(git: &Git, wanted: &[(Vec<u8>, Vec<u8>, bool)]) -> Result<Vec<(Vec<u8>, Option<Vec<u8>>)>> {
    let fail = |rc: i32| git_failed("git cat-file", rc);
    let mut child = git
        .cmd()
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| not_started("git cat-file"))?;
    let mut stdin = child.stdin.take().expect("stdin is piped");
    let stdout = child.stdout.take().expect("stdout is piped");
    let mut stderr = child.stderr.take().expect("stderr is piped");
    let mut reaped = Reaped(Some(child));
    let feed: Vec<u8> = wanted.iter().flat_map(|(sha, _, _)| sha.iter().copied().chain([b'\n'])).collect();
    // the shas go in on their own thread, closed on any way out, so git never waits on us nor we on git; git's
    // error stream is drained on another, and only whether it said anything is kept
    let feeder = thread::spawn(move || {
        let _ = stdin.write_all(&feed);
    });
    let drain = thread::spawn(move || {
        let mut any = false;
        let mut buf = [0u8; 4096];
        while let Ok(n) = stderr.read(&mut buf) {
            if n == 0 {
                break;
            }
            any = true;
        }
        any
    });
    let mut r = BufReader::new(stdout);
    let mut out = Vec::new();
    for (_, path, link) in wanted {
        let mut header = Vec::new();
        if r.read_until(b'\n', &mut header).is_err() {
            header.clear();
        }
        let fields: Vec<&[u8]> = header.split(|b| b.is_ascii_whitespace()).filter(|f| !f.is_empty()).collect();
        let size = match (fields.len(), fields.get(2).and_then(|f| std::str::from_utf8(f).ok()?.parse::<usize>().ok())) {
            (3, Some(size)) => size,
            _ => {
                // "<sha> missing", or git died
                let child = reaped.0.as_mut().expect("the child is held");
                let _ = child.kill();
                let rc = child.wait().map(code).unwrap_or(1);
                reaped.0 = None;
                return Err(fail(if rc == 0 { 1 } else { rc }));
            }
        };
        let head = read_up_to(&mut r, size.min(64)).map_err(|_| fail(1))?;
        let text = utf8(path);
        let named = *link || judge::secret_file(&text).is_some() || judge::token_in_name(&text);
        let codec = judge::utf16_codec(&head);
        // a blob of 4 MiB or less is kept, to test it whole for UTF-16 by the history scan's NUL counts; a larger
        // one only by its head
        let keep = size <= git.file_cap && (named || codec.is_some() || size <= 4 << 20);
        let mut body = head.clone();
        let mut left = size - head.len();
        while left > 0 {
            let piece = read_up_to(&mut r, left.min(1 << 20)).map_err(|_| fail(1))?;
            if piece.is_empty() {
                break;
            }
            left -= piece.len();
            if keep {
                body.extend_from_slice(&piece);
            }
        }
        let _ = read_up_to(&mut r, 1); // the newline after each object
        let blob = if keep { Some(body) } else { None };
        let wide = codec.is_some() && (blob.is_some() || judge::wide_text(&head));
        let utf16_inside = blob.as_ref().is_some_and(|b| b.contains(&0) && !judge::utf16_texts(b).is_empty());
        if named || wide || utf16_inside {
            out.push((path.clone(), blob));
        }
    }
    let _ = feeder.join();
    // git exits once its input is closed and every object is out
    let mut child = reaped.0.take().expect("the child is held");
    let status = child.wait().map_err(|_| fail(1))?;
    drop(r);
    let said = drain.join().unwrap_or(true);
    if code(status) != 0 || said {
        return Err(fail(code(status)));
    }
    Ok(out)
}

/// `path:line: pattern name` for each finding in the files git's index holds, read as text, binary ones too,
/// and in the staged copy of each file whose working copy differs (main's scan; its docstring says why).
pub fn scan(git: &Git) -> Result<Vec<String>> {
    let mut out: BTreeSet<String> = BTreeSet::new();
    out.extend(grep(git, &[], "")?);
    out.extend(staged(git)?);
    let files = git.clean("git ls-files", &["ls-files", "-z"])?;
    for rel in utf8(&files).split('\0') {
        let full = git.root.join(rel);
        if rel.is_empty() || !full.is_file() {
            continue;
        }
        if judge::token_in_name(rel) {
            out.insert(format!("{}:0: {}", judge::safe_path(rel), ASSIGNMENT_NAME));
        }
        let secret_file = judge::secret_file(rel).is_some();
        let unreadable = || Refusal::of("unreadable", format!("secret_lint: could not read {}; a file it cannot \
                                                               read is not clean", judge::safe_path(rel)));
        let mut fh = File::open(&full).map_err(|_| unreadable())?;
        let codec = judge::utf16_codec(&read_up_to(&mut fh, 64).map_err(|_| unreadable())?);
        if codec.is_none() && !secret_file {
            continue;
        }
        fh.seek(SeekFrom::Start(0)).map_err(|_| unreadable())?;
        let raw = read_up_to(&mut fh, git.file_cap + 1).map_err(|_| unreadable())?;
        let shown = judge::safe_path(rel);
        if raw.len() > git.file_cap {
            if secret_file || judge::wide_text(&raw[..raw.len().min(64)]) {
                out.insert(format!("{shown}:0: {UNREAD}")); // else a raw array of numbers, which git grep reads
            }
            continue;
        }
        let text = match codec {
            Some(c) => judge::decode(&raw, c),
            None => utf8(&raw),
        };
        if codec.is_some() {
            for (n, name) in judge::findings(&text, false) {
                out.insert(format!("{shown}:{n}: {name}"));
            }
        }
        if secret_file {
            for (n, line) in splitlines_keep(&text).into_iter().enumerate() {
                if judge::lone_secret(rel, line) {
                    out.insert(format!("{shown}:{}: {ASSIGNMENT_NAME}", n + 1));
                }
            }
        }
    }
    Ok(out.into_iter().collect())
}

// ---- the history scan ------------------------------------------------------------------------------------------

/// The history scan's findings in one added piece or message line, as `<commit>: pattern name` (main's
/// _history_findings).
pub fn history_findings(raw: &[u8], path: &str, commit: &str) -> BTreeSet<String> {
    // main's _may_hold_secret: one of KEYS in the bytes lowered in ASCII, which is an ASCII case-insensitive
    // search for the keys, all lower case; one regex of the keys finds any of them in one pass
    static KEYED: std::sync::OnceLock<regex::bytes::Regex> = std::sync::OnceLock::new();
    let keyed = KEYED.get_or_init(|| {
        let alts: Vec<String> = KEYS.iter().map(|k| regex::escape(k)).collect();
        regex::bytes::Regex::new(&format!("(?i-u:{})", alts.join("|"))).expect("the keys compile")
    });
    let mut out = BTreeSet::new();
    let forms = judge::forms(raw);
    for text in &forms {
        if keyed.is_match(text.as_bytes()) || judge::run43(text.as_bytes()) {
            out.extend(judge::findings(text, false).into_iter().map(|(_, name)| format!("{commit}: {name}")));
        }
    }
    if !path.is_empty() && forms.iter().any(|text| judge::lone_secret(path, text)) {
        out.insert(format!("{commit}: {ASSIGNMENT_NAME}"));
    }
    out
}

/// One line of git log, or its next piece of at most `limit` bytes, as Python's readline(limit).
fn read_piece(r: &mut BufReader<ChildStdout>, limit: usize, out: &mut Vec<u8>) -> io::Result<()> {
    out.clear();
    while out.len() < limit {
        let buf = match r.fill_buf() {
            Ok(buf) => buf,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if buf.is_empty() {
            break;
        }
        let take = &buf[..buf.len().min(limit - out.len())];
        if let Some(i) = take.iter().position(|&b| b == b'\n') {
            out.extend_from_slice(&take[..=i]);
            r.consume(i + 1);
            break;
        }
        let n = take.len();
        out.extend_from_slice(take);
        r.consume(n);
    }
    Ok(())
}

/// `<commit sha12>: pattern name` for each credential-shaped string that some commit added, over every ref, and
/// `tag <sha12>: pattern name` and the like for an annotated tag's message, a tagged blob and a tree a ref names
/// (main's scan_history; its docstring says how the log is read).
pub fn scan_history(git: &Git) -> Result<Vec<String>> {
    let shallow = git.clean("git rev-parse", &["rev-parse", "--is-shallow-repository", "--git-path", "info/grafts"])?;
    let shallow = utf8(&shallow);
    let lines: Vec<&str> = shallow.split('\n').collect();
    if lines.len() < 2 {
        return Err(git_failed("git rev-parse", 0));
    }
    if lines[0] == "true" || git.root.join(lines[1]).exists() {
        return Err(Refusal::of("shallow", "secret_lint: this clone is shallow or grafted, so its history is cut \
                                           short; scan a full clone (git fetch --unshallow, or remove info/grafts)"
                                           .to_string()));
    }
    let child = git
        .cmd()
        .args(["log", "--all", "-p", "--text", "--cc", "--no-color", "--no-ext-diff", "--no-textconv",
               "--no-renames", "--encoding=UTF-8", "--src-prefix=a/", "--dst-prefix=b/",
               "--format=commit %H%n%w(0,4,4)%B"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| not_started("git log"))?;
    let mut reaped = Reaped(Some(child));
    let stdout = reaped.0.as_mut().expect("the child is held").stdout.take().expect("stdout is piped");
    let mut r = BufReader::with_capacity(1 << 16, stdout);
    let mut out: BTreeSet<String> = BTreeSet::new();
    let (mut commit, mut path) = (String::from("?"), String::new());
    let (mut parents, mut message, mut read, mut at_start) = (0usize, false, false, true);
    let mut carry: Vec<u8> = Vec::new();
    let mut piece = Vec::new();
    loop {
        read_piece(&mut r, git.piece, &mut piece).map_err(|_| git_failed("git log", 1))?;
        if piece.is_empty() {
            break;
        }
        if at_start {
            carry.clear();
            if piece.starts_with(b"commit ") {
                let sha = piece.split(|b| b.is_ascii_whitespace()).filter(|f| !f.is_empty()).nth(1).unwrap_or(b"");
                commit = utf8(&sha[..sha.len().min(12)]);
                (path, parents, message) = (String::new(), 0, true);
            } else if piece.starts_with(b"diff ") {
                (path, parents, message) = (String::new(), 0, false); // a file's header, until its first hunk
            } else if parents == 0 && piece.starts_with(b"+++ ") {
                let mut p = &piece[4..];
                while let [rest @ .., b'\r' | b'\n'] = p {
                    p = rest;
                }
                let p = utf8(p);
                path = p.strip_prefix("b/").unwrap_or(&p).to_string();
                if judge::token_in_name(&path) {
                    out.insert(format!("{commit}: {ASSIGNMENT_NAME}"));
                }
            } else if piece.starts_with(b"@@") {
                parents = piece.iter().take_while(|&&b| b == b'@').count() - 1;
            }
            read = (message && piece.starts_with(b"    "))
                || (parents > 0 && piece.len() >= parents && piece[..parents].iter().all(|&b| b == b'+'));
        }
        if read {
            // a line's own prefix (+, ++ or the message's indent) is dropped, so a lone value is alone
            let body: &[u8] = if at_start { &piece[(if message { 4 } else { parents }).min(piece.len())..] } else { &piece };
            let mut joined = std::mem::take(&mut carry);
            joined.extend_from_slice(body);
            out.extend(history_findings(&joined, &path, &commit));
            // a carry that starts inside a word keeps a word character before it, so a check before a match
            // there still sees the word it is in ('0', not '_', which could spell a name such as _pass)
            let tail = &joined[joined.len().saturating_sub(CARRY + 1)..];
            if tail.len() > CARRY && (tail[0].is_ascii_alphanumeric() || tail[0] == b'_') {
                carry.push(b'0');
            }
            carry.extend_from_slice(&tail[tail.len().saturating_sub(CARRY)..]);
        }
        at_start = piece.ends_with(b"\n");
    }
    drop(r);
    let mut child = reaped.0.take().expect("the child is held");
    let rc = child.wait().map(code).map_err(|_| git_failed("git log", 1))?;
    if rc != 0 {
        return Err(git_failed("git log", rc));
    }
    let refs = git.clean("git for-each-ref", &["for-each-ref", "--format=%(objecttype) %(objectname)"])?;
    let mut seen: HashSet<String> = HashSet::new();
    let mut seen_blobs: HashSet<(String, Vec<u8>)> = HashSet::new();
    for line in splitlines(&utf8(&refs)) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let (mut kind, mut sha) = match fields.as_slice() {
            [k, s] => (k.to_string(), s.to_string()),
            _ => continue,
        };
        // a tag of a tag is read to its end
        while matches!(kind.as_str(), "tag" | "blob" | "tree") && !seen.contains(&sha) {
            seen.insert(sha.clone());
            if kind == "tree" {
                // a ref or a tag that points at a tree, which no commit may reach
                out.extend(tree_findings(git, &sha, &mut seen_blobs)?);
                break;
            }
            let body = cat_file(git, &kind, &sha)?;
            out.extend(object_findings(&format!("{kind} {}", short(&sha)), body.as_deref(), ""));
            let Some(body) = body.filter(|_| kind != "blob") else { break };
            let head = match body.windows(2).position(|w| w == b"\n\n") {
                Some(i) => &body[..i],
                None => &body[..],
            };
            let (mut next_kind, mut next_sha) = (String::new(), String::new());
            for l in splitlines(&utf8(head)) {
                if let Some((k, v)) = l.split_once(' ') {
                    match k {
                        "type" => next_kind = v.to_string(),
                        "object" => next_sha = v.to_string(),
                        _ => {}
                    }
                }
            }
            (kind, sha) = (next_kind, next_sha);
        }
    }
    Ok(out.into_iter().collect())
}

/// The object's bytes, or None when it is larger than the cap, which is then never read into memory (main's
/// _cat_file).
fn cat_file(git: &Git, kind: &str, sha: &str) -> Result<Option<Vec<u8>>> {
    let size = git.clean("git cat-file", &["cat-file", "-s", sha])?;
    let size: usize = utf8(&size).trim().parse().map_err(|_| git_failed("git cat-file", 0))?;
    if size > git.file_cap {
        return Ok(None);
    }
    let args: Vec<OsString> = ["cat-file", kind, sha].iter().map(OsString::from).collect();
    let (rc, body, _) = git.run("git cat-file", &args)?;
    if rc != 0 {
        return Err(git_failed("git cat-file", rc));
    }
    Ok(Some(body))
}

/// [(line number, pattern name)] in one object read whole (None: too large to read, line 0): its text and its
/// UTF-16 text, the lone values of a file named for a secret, and a token in its name (main's _blob_findings).
pub fn blob_findings(body: Option<&[u8]>, path: &str) -> Vec<(usize, &'static str)> {
    let Some(body) = body else { return vec![(0, UNREAD)] };
    let mut out: BTreeSet<(usize, &'static str)> = BTreeSet::new();
    for text in judge::forms(body) {
        out.extend(judge::findings(&text, false));
        if !path.is_empty() {
            for (n, line) in splitlines_keep(&text).into_iter().enumerate() {
                if judge::lone_secret(path, line) {
                    out.insert((n + 1, ASSIGNMENT_NAME));
                }
            }
        }
    }
    if !path.is_empty() && judge::token_in_name(path) {
        out.insert((0, ASSIGNMENT_NAME));
    }
    out.into_iter().collect()
}

/// main's `sha[:12]` of a str: the first 12 characters, so a crafted tag's non-hex object line cannot cut one.
fn short(sha: &str) -> String {
    sha.chars().take(12).collect()
}

/// `<key>: pattern name` for each finding in one object read whole (main's _object_findings).
fn object_findings(key: &str, body: Option<&[u8]>, path: &str) -> BTreeSet<String> {
    blob_findings(body, path).into_iter().map(|(_, name)| format!("{key}: {name}")).collect()
}

/// The findings in each blob of the tree sha, which a ref names directly, as `tree <sha12>: pattern name`
/// (main's _tree_findings). A blob is read once per name, because a lone value counts only under a secret's
/// file name.
fn tree_findings(git: &Git, sha: &str, seen: &mut HashSet<(String, Vec<u8>)>) -> Result<BTreeSet<String>> {
    let ls = git.clean("git ls-tree", &["ls-tree", "-r", "-z", "--full-tree", sha])?;
    let mut out = BTreeSet::new();
    for entry in ls.split(|&b| b == 0).filter(|e| !e.is_empty()) {
        let Some(tab) = entry.iter().position(|&b| b == b'\t') else { continue };
        let (meta, path) = (utf8(&entry[..tab]), entry[tab + 1..].to_vec());
        let fields: Vec<&str> = meta.split_whitespace().collect();
        let [_, kind, blob] = fields.as_slice() else { continue };
        if *kind == "blob" && seen.insert((blob.to_string(), path.clone())) {
            let body = cat_file(git, "blob", blob)?;
            out.extend(object_findings(&format!("tree {}", short(sha)), body.as_deref(), &utf8(&path)));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_kind_of_refusal_has_a_status_of_its_own() {
        let statuses: HashSet<u8> = REFUSED.iter().map(|&(_, s)| s).collect();
        assert_eq!(statuses.len(), REFUSED.len(), "one status per kind");
        assert!(statuses.iter().all(|s| ![0, 1, 2, 101].contains(s)), "none is judged, usage or a panic");
    }

    #[test]
    fn a_git_child_dies_with_the_thread_that_started_it() {
        // a stand-in for git, started as Git::cmd starts git, from a thread that then ends; spawn returns once the
        // child has exec'd, so its prctl ran before the thread ends
        let mut child = thread::spawn(|| {
            let mut c = Command::new("sleep");
            c.arg("5");
            // SAFETY: as in Git::cmd
            unsafe {
                c.pre_exec(die_with_parent);
            }
            c.spawn().expect("sleep starts")
        })
        .join()
        .expect("the thread ends");
        let status = child.wait().expect("the child is reaped");
        assert_eq!(status.signal(), Some(9), "killed when its thread ended, not after its 5 s");
    }
}
