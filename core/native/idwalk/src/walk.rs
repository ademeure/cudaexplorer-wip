//! The verifier identity's tree walk and a batch of verified SHA-256 file hashes: the native twins of
//! `rsi_core.identity._walk_tree_py` and `_hash_files_py` (core/rsi_core/identity.py). Each must give
//! exactly what its Python twin gives, entry order and errors included, so a change to one is a change to
//! both. A call refuses (and its caller raises) only on a NUL in a path, which Python refuses too, or
//! when the code fails. Paths resolve as Python 3.12's `os.path.realpath` resolves them (`realpath`
//! below is a port of it), and names sort in the order the file system encoding (UTF-8 or ASCII, each
//! with surrogateescape) gives their `str`.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{self, File, Metadata};
use std::io::{self, Read};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::abi::{
    push_i32, push_i64, push_u32, push_u64, ANSWER, HASH_CHANGING, HASH_ERRNO, HASH_ERRNO_BARE,
    HASH_NOT_REGULAR, HASH_OK, KIND_LINK, KIND_OTHER, KIND_REG, KIND_SAME, RAISED, RECURSED,
};
use crate::sha256::Sha256;

/// Why the native code does not answer a call; rsi_core._idwalk raises it.
pub type Refusal = String;

/// A time as stat gives it, seconds and nanoseconds (0 to 999,999,999), which Python turns into
/// `st_*_ns = seconds * 10**9 + nanoseconds` exactly, at any size. Ordered as those nanoseconds are.
type Time = (i64, i64);

/// `rsi_core.identity.stat_sig`: `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct StatSig {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: Time,
    ctime: Time,
}

impl StatSig {
    fn of(m: &Metadata) -> Self {
        Self {
            dev: m.dev(),
            ino: m.ino(),
            size: m.size(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        }
    }

    fn push(&self, out: &mut Vec<u8>) {
        push_u64(out, self.dev);
        push_u64(out, self.ino);
        push_u64(out, self.size);
        push_time(out, self.mtime);
        push_time(out, self.ctime);
    }
}

fn push_time(out: &mut Vec<u8>, t: Time) {
    push_i64(out, t.0);
    push_i64(out, t.1);
}

/// Twin of `rsi_core.identity.walk_skip_dir`.
pub fn skip_dir(name: &[u8]) -> bool {
    matches!(
        name,
        b"__pycache__" | b".pytest_cache" | b".git" | b".mypy_cache" | b"tests" | b"test"
    ) || name.ends_with(b".egg-info")
}

/// Twin of `rsi_core.io.temp_target`:
/// `re.compile(r"\.(.*)\.[0-9a-f]{12}\.tmp(?:\.[^/]*)?", re.S).fullmatch(name)`, whose greedy
/// `(.*)` takes the rightmost `.<12 hex>.tmp` that the rest of the name can follow.
pub fn temp_target(name: &[u8]) -> Option<&[u8]> {
    if name.len() < 18 || name[0] != b'.' {
        return None;
    }
    let mut i = name.len() - 4;
    while i >= 14 {
        if &name[i..i + 4] == b".tmp" {
            let suffix = &name[i + 4..];
            let suffix_ok =
                suffix.is_empty() || (suffix[0] == b'.' && !suffix[1..].contains(&b'/'));
            if suffix_ok
                && name[i - 13] == b'.'
                && name[i - 12..i]
                    .iter()
                    .all(|&b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                return Some(&name[1..i - 13]);
            }
        }
        i -= 1;
    }
    None
}

/// Twin of `rsi_core.identity.walk_skip_file`. Each recursion is on a shorter name, so a name of at
/// most 255 bytes recurses at most 51 times.
pub fn skip_file(name: &[u8], real_dir: &[u8], registry: Option<&[u8]>) -> bool {
    if name.ends_with(b".pyc")
        || name.ends_with(b".pyo")
        || name.ends_with(b".md")
        || name.ends_with(b".swp")
        || name.ends_with(b".swo")
        || name.ends_with(b".swx")
        || name.ends_with(b"~")
        || name == b"conftest.py"
        || name == b"4913"
        || name.starts_with(b".#")
        // Python counts characters, but a name that starts and ends with '#' and is at most two
        // characters long is "#" or "##", the same length in bytes
        || (name.len() > 2 && name[0] == b'#' && name[name.len() - 1] == b'#')
    {
        return true;
    }
    if name.ends_with(b".py") && (name.starts_with(b"test_") || name.ends_with(b"_test.py")) {
        return true;
    }
    if name == b"env.tsv" {
        return registry.is_some_and(|reg| reg == join_path(real_dir, name).as_slice());
    }
    let mut targets: Vec<&[u8]> = Vec::new();
    if let Some(pos) = name.windows(5).position(|w| w == b".tmp.") {
        targets.push(&name[..pos]);
    }
    if let Some(t) = temp_target(name) {
        targets.push(t);
    }
    if name.ends_with(b"___jb_tmp___") || name.ends_with(b"___jb_old___") {
        targets.push(&name[..name.len() - 12]);
    }
    targets
        .into_iter()
        .any(|t| !t.is_empty() && skip_file(t, real_dir, registry))
}

/// `os.path.join(a, b)`.
fn join_path(a: &[u8], b: &[u8]) -> Vec<u8> {
    if b.starts_with(b"/") {
        return b.to_vec();
    }
    let mut out = Vec::with_capacity(a.len() + 1 + b.len());
    out.extend_from_slice(a);
    if !a.is_empty() && !a.ends_with(b"/") {
        out.push(b'/');
    }
    out.extend_from_slice(b);
    out
}

/// The walk's relative name of `name` in the directory walked at `rel_dir` ("." for the root).
fn join_rel(rel_dir: &[u8], name: &[u8]) -> Vec<u8> {
    if rel_dir == b"." {
        name.to_vec()
    } else {
        join_path(rel_dir, name)
    }
}

/// The code points Python orders a file name by: its UTF-8 decoding, with each byte that does not
/// decode as U+DC80..U+DCFF (os.fsdecode's surrogateescape). Byte order differs from it, for example
/// for an undecodable byte beside a name with an accented letter. With an ASCII file system encoding
/// (`ascii`: the C locale without UTF-8 mode), a byte below 0x80 is itself and any other is escaped.
fn py_order(name: &[u8], ascii: bool) -> Vec<u32> {
    if ascii {
        return name.iter().map(|&b| if b < 0x80 { b as u32 } else { 0xDC00 + b as u32 }).collect();
    }
    let mut out = Vec::with_capacity(name.len());
    let mut rest = name;
    while !rest.is_empty() {
        let (good, bad) = match std::str::from_utf8(rest) {
            Ok(_) => (rest.len(), 0),
            Err(e) => (
                e.valid_up_to(),
                e.error_len().unwrap_or(rest.len() - e.valid_up_to()),
            ),
        };
        if let Ok(s) = std::str::from_utf8(&rest[..good]) {
            out.extend(s.chars().map(|c| c as u32));
        }
        out.extend(rest[good..good + bad].iter().map(|&b| 0xDC00 + b as u32));
        rest = &rest[good + bad..];
    }
    out
}

/// `os.path.islink`.
fn is_link(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink())
}

/// What `os.path.realpath` raises.
pub enum Raised {
    /// an OSError from `os.readlink` (naming the link) or `os.getcwd` (naming nothing)
    Os(io::Error, Option<Vec<u8>>),
    /// a chain of more than MAX_LINK_DEPTH links resolved one inside another, which the glue hands to
    /// Python's own realpath: Python 3.12's recurses once per such link, so whether it answers or
    /// raises RecursionError depends on the interpreter's recursion limit and the caller's depth,
    /// which only Python knows. LEGACY: without the Python twin this becomes a refusal.
    TooDeep,
}

/// The most links `realpath` resolves one inside another itself (Linux follows at most 40 in one
/// lookup). Each is one recursion of `join_realpath`, so the native stack stays a few KiB deep,
/// inside the smallest thread stack Python allows (32 KiB; a test resolves the deepest chain in a
/// thread of that size, where glibc also keeps the thread's TLS). A documented limit: up to this depth the answer is the library's whatever
/// recursion budget the Python caller has left, where Python would raise RecursionError for a
/// caller within about 35 frames of its limit.
const MAX_LINK_DEPTH: usize = 32;

/// `os.path.split(p)`.
fn split_path(p: &[u8]) -> (&[u8], &[u8]) {
    let i = p.iter().rposition(|&c| c == b'/').map_or(0, |i| i + 1);
    let (mut head, tail) = p.split_at(i);
    if head.iter().any(|&c| c != b'/') {
        while let [rest @ .., b'/'] = head {
            head = rest;
        }
    }
    (head, tail)
}

/// `os.path.normpath(p)`.
fn normpath(p: &[u8]) -> Vec<u8> {
    if p.is_empty() {
        return b".".to_vec();
    }
    // POSIX keeps exactly two leading slashes, and folds three or more into one
    let root: &[u8] = match p.iter().take_while(|&&c| c == b'/').count() {
        0 => b"",
        2 => b"//",
        _ => b"/",
    };
    let mut comps: Vec<&[u8]> = Vec::new();
    for comp in p.split(|&c| c == b'/') {
        if comp.is_empty() || comp == b"." {
            continue;
        }
        if comp != b".." || (root.is_empty() && comps.is_empty()) || comps.last() == Some(&&b".."[..]) {
            comps.push(comp);
        } else {
            comps.pop();
        }
    }
    let mut out = root.to_vec();
    out.extend(comps.join(&b'/'));
    if out.is_empty() {
        out.push(b'.');
    }
    out
}

/// `os.path.realpath(p)` (strict=False) as Python 3.12's posixpath gives it: each component lstatted
/// and each link followed with readlink, an lstat that fails read as "not a link" (the component is
/// kept as spelled and the rest resolved past it), a link loop left unresolved from the loop on, and a
/// relative answer made absolute against the working directory.
pub fn realpath(p: &[u8]) -> Result<Vec<u8>, Raised> {
    let (path, _resolved) = join_realpath(Vec::new(), p, &mut HashMap::new(), 0)?;
    if path.starts_with(b"/") {
        return Ok(normpath(&path));
    }
    let cwd = getcwd()?;
    Ok(normpath(&join_path(&cwd, &path)))
}

/// `os.getcwd()`.
fn getcwd() -> Result<Vec<u8>, Raised> {
    std::env::current_dir()
        .map(|d| d.into_os_string().into_vec())
        .map_err(|e| Raised::Os(e, None))
}

/// posixpath's `_joinrealpath(path, rest, strict=False, seen)`: `path` (resolved already) joined with
/// `rest`, each link in `rest` resolved, and whether every link was (false past a loop). `seen` maps a
/// link to what it resolved to, None while it is being resolved. `depth` counts the links being
/// resolved around this call, each a recursion in Python's.
fn join_realpath(
    mut path: Vec<u8>,
    mut rest: &[u8],
    seen: &mut HashMap<Vec<u8>, Option<Vec<u8>>>,
    depth: usize,
) -> Result<(Vec<u8>, bool), Raised> {
    if let [b'/', tail @ ..] = rest {
        rest = tail;
        path = b"/".to_vec();
    }
    while !rest.is_empty() {
        let (name, tail) = match rest.iter().position(|&c| c == b'/') {
            Some(i) => (&rest[..i], &rest[i + 1..]),
            None => (rest, &b""[..]),
        };
        rest = tail;
        if name.is_empty() || name == b"." {
            continue;
        }
        if name == b".." {
            path = if path.is_empty() {
                b"..".to_vec()
            } else {
                match split_path(&path) {
                    (head, b"..") => join_path(&join_path(head, b".."), b".."),
                    (head, _) => head.to_vec(),
                }
            };
            continue;
        }
        let newpath = join_path(&path, name);
        if !is_link(Path::new(OsStr::from_bytes(&newpath))) {
            path = newpath;
            continue;
        }
        match seen.get(&newpath) {
            Some(Some(resolved)) => {
                path = resolved.clone();
                continue;
            }
            Some(None) => return Ok((join_path(&newpath, rest), false)), // a loop
            None => {}
        }
        if depth == MAX_LINK_DEPTH {
            return Err(Raised::TooDeep);
        }
        seen.insert(newpath.clone(), None);
        let target = fs::read_link(OsStr::from_bytes(&newpath))
            .map_err(|e| Raised::Os(e, Some(newpath.clone())))?;
        let (resolved, ok) = join_realpath(path, target.as_os_str().as_bytes(), seen, depth + 1)?;
        if !ok {
            return Ok((join_path(&resolved, rest), false));
        }
        seen.insert(newpath, Some(resolved.clone()));
        path = resolved;
    }
    Ok((path, true))
}

/// The answer of a call that raises `e`, as `rsi_core._idwalk` decodes it: RAISED, the errno, and the
/// file name the error names (empty: none); or RECURSED alone, for Python to answer.
pub fn raised(e: Raised) -> Result<Vec<u8>, Refusal> {
    let (e, name) = match e {
        Raised::Os(e, name) => (e, name),
        Raised::TooDeep => return Ok(vec![RECURSED]),
    };
    let errno = e.raw_os_error().ok_or_else(|| format!("an error with no errno: {e}"))?;
    let name = name.unwrap_or_default();
    let mut out = vec![RAISED];
    push_i32(&mut out, errno);
    push_u32(&mut out, name.len() as u32);
    out.extend_from_slice(&name);
    Ok(out)
}

/// What `os.scandir` lists in `dir`, each name with whether `os.walk` counts it a directory
/// (`DirEntry.is_dir()`: a symlink is followed, and an error reads as "not a directory"). None when
/// the listing fails at its start or anywhere in it, as `os.walk` then drops the whole directory.
fn list(dir: &Path) -> Option<Vec<(Vec<u8>, bool)>> {
    let mut out = Vec::new();
    for item in fs::read_dir(dir).ok()? {
        let e = item.ok()?;
        let is_dir = match e.file_type() {
            Ok(t) if t.is_dir() => true,
            Ok(t) if !t.is_symlink() => false,
            _ => fs::metadata(e.path()).is_ok_and(|m| m.is_dir()),
        };
        out.push((e.file_name().into_vec(), is_dir));
    }
    Some(out)
}

/// One entry of a walk, as `_walk_tree_py` gives it.
enum Entry {
    /// a regular file and its signature
    Reg(Vec<u8>, StatSig),
    /// any other file, or one that cannot be statted
    Other(Vec<u8>),
    /// a directory symlink (`rel/`) and its realpath
    Link(Vec<u8>, Vec<u8>),
    /// a directory walked already (`rel/=`) and the rel it was walked at
    Same(Vec<u8>, Vec<u8>),
}

/// `_walk_tree_py(root, registry)`: every file under `root` that the skip rules keep, symlinked
/// directories followed and each real directory walked once, encoded for `rsi_core._idwalk.walk`, or
/// the OSError a realpath raises (`raised`). `ascii`: the file system encoding is ASCII (py_order).
pub fn walk(root: &[u8], registry: Option<&[u8]>, ascii: bool) -> Result<Vec<u8>, Refusal> {
    if root.contains(&0) {
        return Err("a NUL in the root, which os.walk refuses with ValueError".into());
    }
    let mut entries: Vec<Entry> = Vec::new();
    let mut newest: Time = (0, 0);
    let mut seen: HashMap<Vec<u8>, Vec<u8>> = HashMap::new();
    // (path as os.walk spells it, rel, realpath when known without asking the file system)
    let mut stack: Vec<(PathBuf, Vec<u8>, Option<Vec<u8>>)> =
        vec![(PathBuf::from(OsStr::from_bytes(root)), b".".to_vec(), None)];
    while let Some((dir, rel_dir, known_real)) = stack.pop() {
        let Some(listing) = list(&dir) else { continue };
        // Python's `os.path.relpath(root, root)` asks os.getcwd for a relative root, which raises once
        // the working directory is gone, even when the realpath below never needs it
        if rel_dir == b"." && !root.starts_with(b"/") {
            if let Err(e) = getcwd() {
                return raised(e);
            }
        }
        let real = match known_real {
            Some(r) if !is_link(&dir) => r,
            _ => match realpath(dir.as_os_str().as_bytes()) {
                Ok(r) => r,
                Err(e) => return raised(e),
            },
        };
        if let Some(first) = seen.get(&real) {
            entries.push(Entry::Same(join_path(&rel_dir, b"="), first.clone()));
            continue;
        }
        seen.insert(real.clone(), rel_dir.clone());
        let (mut dirs, mut files) = (Vec::new(), Vec::new());
        for (name, is_dir) in listing {
            if !is_dir {
                files.push(name);
            } else if !skip_dir(&name) {
                dirs.push(name);
            }
        }
        dirs.sort_by_cached_key(|n| py_order(n, ascii));
        let mut children = Vec::with_capacity(dirs.len());
        for x in dirs {
            let q = dir.join(OsStr::from_bytes(&x));
            let rel_q = join_rel(&rel_dir, &x);
            if is_link(&q) {
                let target = match realpath(q.as_os_str().as_bytes()) {
                    Ok(r) => r,
                    Err(e) => return raised(e),
                };
                entries.push(Entry::Link(join_path(&rel_q, b""), target));
                children.push((q, rel_q, None));
            } else {
                children.push((q, rel_q, Some(join_path(&real, &x))));
            }
        }
        for name in files {
            if skip_file(&name, &real, registry) {
                continue;
            }
            let p = dir.join(OsStr::from_bytes(&name));
            let rel = join_rel(&rel_dir, &name);
            match fs::metadata(&p) {
                Ok(m) => {
                    let sig = StatSig::of(&m);
                    newest = newest.max(sig.ctime);
                    entries.push(if m.is_file() { Entry::Reg(rel, sig) } else { Entry::Other(rel) });
                }
                Err(_) => entries.push(Entry::Other(rel)),
            }
        }
        stack.extend(children.into_iter().rev());
    }

    let mut out = Vec::with_capacity(17 + entries.len() * 64);
    out.push(ANSWER);
    push_u32(&mut out, entries.len() as u32);
    push_time(&mut out, newest);
    for e in &entries {
        let (kind, rel) = match e {
            Entry::Reg(rel, _) => (KIND_REG, rel),
            Entry::Other(rel) => (KIND_OTHER, rel),
            Entry::Link(rel, _) => (KIND_LINK, rel),
            Entry::Same(rel, _) => (KIND_SAME, rel),
        };
        out.push(kind);
        push_u32(&mut out, rel.len() as u32);
        out.extend_from_slice(rel);
        match e {
            Entry::Reg(_, sig) => sig.push(&mut out),
            Entry::Other(_) => {}
            Entry::Link(_, val) | Entry::Same(_, val) => {
                push_u32(&mut out, val.len() as u32);
                out.extend_from_slice(val);
            }
        }
    }
    Ok(out)
}

/// How one file's hash ended: `_hash`'s answer, or the error it raises.
enum Hashed {
    Ok(StatSig, [u8; 32]),
    /// an OSError with this errno: from `os.stat` or `open`, which name the path (`named`), or from
    /// `os.fstat` or a read, which do not
    Errno(i32, bool),
    /// IsADirectoryError: the path names no regular file
    NotRegular,
    /// Changing: the file kept changing through three tries
    Changing,
}

/// EISDIR, the same number on Linux and macOS (std names no errno).
const EISDIR: i32 = 21;

/// `rsi_core.identity._hash`: the (sig, sha256) of the file at `path`, read through the opened file
/// and kept only when the path named that file before and after; three tries, else Changing. Every
/// step and comparison is Python's, in Python's order, so the same error comes out.
fn hash(path: &Path, buf: &mut [u8]) -> Result<Hashed, Refusal> {
    let errno = |e: io::Error, named: bool| match e.raw_os_error() {
        Some(n) => Ok(Hashed::Errno(n, named)),
        None => Err(format!("an error with no errno at {}: {e}", path.display())),
    };
    for _ in 0..3 {
        let st = match fs::metadata(path) {
            Ok(m) => m,
            Err(e) => return errno(e, true),
        };
        if !st.is_file() {
            return Ok(Hashed::NotRegular);
        }
        let sig = StatSig::of(&st);
        let mut f = match File::open(path) {
            Ok(f) => f,
            Err(e) => return errno(e, true),
        };
        let opened = match f.metadata() {
            // a directory swapped in since the stat: Python's open(path, "rb") refuses it with
            // IsADirectoryError naming the path, where File::open opens it
            Ok(m) if m.is_dir() => return Ok(Hashed::Errno(EISDIR, true)),
            Ok(m) => StatSig::of(&m),
            Err(e) => return errno(e, false),
        };
        let mut h = Sha256::new();
        loop {
            match f.read(buf) {
                Ok(0) => break,
                Ok(n) => h.update(&buf[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return errno(e, false),
            }
        }
        let read = match f.metadata() {
            Ok(m) => StatSig::of(&m),
            Err(e) => return errno(e, false),
        };
        // Python's `opened == sig == read and stat_sig(os.stat(path)) == sig`: the last stat only
        // when the others agree
        if opened == sig && sig == read {
            let after = match fs::metadata(path) {
                Ok(m) => StatSig::of(&m),
                Err(e) => return errno(e, true),
            };
            if after == sig {
                return Ok(Hashed::Ok(sig, h.finalize()));
            }
        }
    }
    Ok(Hashed::Changing)
}

/// `_hash_files_py(paths)`: `hash` of each path, on up to 16 threads, encoded for
/// `rsi_core._idwalk.hash_files`. The calling thread hashes too, so a thread that cannot start only
/// slows the batch; a thread that panics refuses it.
pub fn hash_files(paths: &[&[u8]]) -> Result<Vec<u8>, Refusal> {
    if paths.iter().any(|p| p.contains(&0)) {
        return Err("a NUL in a path, which os.stat refuses with ValueError".into());
    }
    let n = paths.len();
    let threads = if n < 4 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |c| c.get())
            .clamp(1, 16)
            .min(n)
    };
    let next = AtomicUsize::new(0);
    let work = || {
        let mut buf = vec![0u8; 1 << 18];
        let mut done = Vec::new();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                return done;
            }
            done.push((k, hash(Path::new(OsStr::from_bytes(paths[k])), &mut buf)));
        }
    };
    let batches = std::thread::scope(|s| {
        let helpers: Vec<_> = (1..threads)
            .filter_map(|_| std::thread::Builder::new().spawn_scoped(s, &work).ok())
            .collect();
        let mut batches = vec![work()];
        for h in helpers {
            batches.push(h.join().map_err(|_| "a hashing thread panicked".to_string())?);
        }
        Ok::<_, Refusal>(batches)
    })?;
    let mut results: Vec<Option<Hashed>> = (0..n).map(|_| None).collect();
    for (k, got) in batches.into_iter().flatten() {
        results[k] = Some(got?);
    }

    let mut out = Vec::with_capacity(4 + n * 48);
    push_u32(&mut out, n as u32);
    for got in results {
        match got.ok_or_else(|| "a path was left unhashed".to_string())? {
            Hashed::Ok(sig, sha) => {
                out.push(HASH_OK);
                sig.push(&mut out);
                out.extend_from_slice(&sha);
            }
            Hashed::Errno(e, named) => {
                out.push(if named { HASH_ERRNO } else { HASH_ERRNO_BARE });
                push_i32(&mut out, e);
            }
            Hashed::NotRegular => out.push(HASH_NOT_REGULAR),
            Hashed::Changing => out.push(HASH_CHANGING),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_target_matches_python_rules() {
        assert_eq!(temp_target(b".AGENTS.md.0123456789ab.tmp"), Some(&b"AGENTS.md"[..]));
        assert_eq!(temp_target(b".AGENTS.md.0123456789ab.tmp.staged"), Some(&b"AGENTS.md"[..]));
        assert_eq!(
            temp_target(b".a.0123456789ab.tmp.1234567890ab.tmp"),
            Some(&b"a.0123456789ab.tmp"[..])
        );
        assert_eq!(temp_target(b"..0123456789ab.tmp"), Some(&b""[..]));
        assert_eq!(temp_target(b"AGENTS.md.0123456789ab.tmp"), None);
        assert_eq!(temp_target(b".AGENTS.md.0123456789a.tmp"), None);
        assert_eq!(temp_target(b".AGENTS.md.0123456789AZ.tmp"), None);
        assert_eq!(temp_target(b".AGENTS.md.0123456789ab.tmpx"), None);
    }

    #[test]
    fn skip_file_matches_python_rules() {
        let reg = Some(&b"/repo/core/env.tsv"[..]);
        let skipped: [&[u8]; 13] = [
            b"AGENTS.md.tmp.808044.b5d1191991bf",
            b".AGENTS.md.0123456789ab.tmp",
            b".AGENTS.md.0123456789ab.tmp.staged",
            b"4913",
            b".solver.py.swp",
            b"solver.py~",
            b"test_x.py.tmp.1.ab",
            b".AGENTS.md.swo",
            b".solver.py.swx",
            b"#AGENTS.md#",
            b".#solver.py",
            b"AGENTS.md___jb_tmp___",
            b"AGENTS.md___jb_old___",
        ];
        for name in skipped {
            assert!(skip_file(name, b"/any", reg));
        }
        let kept: [&[u8]; 6] = [
            b"solver.py.tmp.1.ab",
            b".solver.py.0123456789ab.tmp",
            b"solver_table.json",
            b"solver.py___jb_tmp___",
            b"#",
            b"##",
        ];
        for name in kept {
            assert!(!skip_file(name, b"/any", reg));
        }
        assert!(skip_file(b"env.tsv", b"/repo/core", reg));
        assert!(skip_file(b".env.tsv.0123456789ab.tmp", b"/repo/core", reg));
        assert!(!skip_file(b"env.tsv", b"/repo/elsewhere", reg));
        assert!(skip_file(b"env.tsv", b"/", Some(&b"/env.tsv"[..])));
    }

    #[test]
    fn python_orders_an_undecodable_byte_after_an_accented_letter() {
        let mut names = vec![b"\x80".to_vec(), "é".as_bytes().to_vec(), "\u{10000}".as_bytes().to_vec()];
        names.sort_by_cached_key(|n| py_order(n, false));
        assert_eq!(names, vec!["é".as_bytes().to_vec(), b"\x80".to_vec(), "\u{10000}".as_bytes().to_vec()]);
        assert_eq!(py_order(b"a\xe2\x82b", false), vec![0x61, 0xDCE2, 0xDC82, 0x62]);
        assert_eq!(py_order("aé".as_bytes(), true), vec![0x61, 0xDCC3, 0xDCA9]);
    }

    #[test]
    fn normpath_and_split_match_posixpath() {
        for (p, want) in [
            (&b""[..], &b"."[..]),
            (b"/", b"/"),
            (b"//", b"//"),
            (b"///a//b/", b"/a/b"),
            (b"//a/../..", b"//"),
            (b"a/./b/../../..", b".."),
            (b"../a/..", b".."),
            (b"/../a", b"/a"),
        ] {
            assert_eq!(normpath(p), want, "{}", String::from_utf8_lossy(p));
        }
        assert_eq!(split_path(b"/a/b//c"), (&b"/a/b"[..], &b"c"[..]));
        assert_eq!(split_path(b"//c"), (&b"//"[..], &b"c"[..]));
        assert_eq!(split_path(b"c"), (&b""[..], &b"c"[..]));
        assert_eq!(join_path(b"/a", b"/b"), b"/b");
    }

    #[test]
    fn the_deepest_chain_resolves_in_a_32_kib_thread_and_one_more_link_goes_to_python() {
        // links 0 -> 1 -> ... -> MAX_LINK_DEPTH, the last to the directory itself: "1" starts a chain
        // of MAX_LINK_DEPTH links, "0" one of a link more
        let dir = std::env::temp_dir().join(format!("idwalk-chain-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        for i in 0..=MAX_LINK_DEPTH {
            let target = if i == MAX_LINK_DEPTH { ".".to_string() } else { (i + 1).to_string() };
            std::os::unix::fs::symlink(target, dir.join(i.to_string())).unwrap();
        }
        let d = dir.clone();
        let (deepest, one_more) = std::thread::Builder::new()
            .stack_size(32 * 1024)
            .spawn(move || {
                let at = |i: usize| d.join(i.to_string()).into_os_string().into_vec();
                (realpath(&at(1)).ok(), matches!(realpath(&at(0)), Err(Raised::TooDeep)))
            })
            .unwrap()
            .join()
            .unwrap();
        let want = fs::canonicalize(&dir).unwrap().into_os_string().into_vec();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(deepest, Some(want));
        assert!(one_more);
    }

    #[test]
    fn a_directory_swapped_in_before_the_open_is_python_s_is_a_directory_error() {
        // "p" flips between a file and a directory while it is hashed; whenever the open meets the
        // directory, the answer is open()'s EISDIR naming the path, never a read's bare one. The
        // hashing goes on until the open has met the directory 3 times, for at most 10 s.
        struct StopOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed); // even when a panic unwinds: no hang
            }
        }
        let dir = std::env::temp_dir().join(format!("idwalk-swap-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("f"), b"x").unwrap();
        fs::create_dir(dir.join("d")).unwrap();
        std::os::unix::fs::symlink("f", dir.join("p")).unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let (named, bare, hashes) = std::thread::scope(|s| {
            s.spawn(|| {
                for target in ["d", "f"].iter().cycle() {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = fs::remove_file(dir.join("q"));
                    std::os::unix::fs::symlink(target, dir.join("q")).unwrap();
                    fs::rename(dir.join("q"), dir.join("p")).unwrap();
                }
            });
            let _stop = StopOnDrop(&stop);
            let mut buf = vec![0u8; 64];
            let (mut named, mut bare, mut hashes) = (0, 0, 0);
            let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while named < 3 && std::time::Instant::now() < end {
                hashes += 1;
                match hash(&dir.join("p"), &mut buf) {
                    Ok(Hashed::Errno(EISDIR, false)) => bare += 1,
                    Ok(Hashed::Errno(EISDIR, true)) => named += 1,
                    _ => {}
                }
            }
            (named, bare, hashes)
        });
        fs::remove_dir_all(&dir).unwrap();
        eprintln!("open met the directory {named} times in {hashes} hashes");
        assert_eq!(bare, 0, "a read's bare EISDIR in {hashes} hashes");
        assert!(named > 0, "the open never met the directory in {hashes} hashes");
    }
}
