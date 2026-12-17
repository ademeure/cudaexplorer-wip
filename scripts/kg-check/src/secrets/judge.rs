//! main's judging functions (the Python secret lint this was ported from, scripts/secret_lint.py), one Rust
//! function for each Python one, under the same name without its leading underscore. Every text here is a
//! String made by `pytext`, so a byte offset is a character boundary; a length, a count of distinct characters
//! and an entropy count characters, as Python's do.
//!
//! The helper regexes that main compiled without re.ASCII run in Unicode mode here, as Python's did, on text
//! folded by `pytext::fold_i` where they are case-insensitive. Python's `$` (the end, or before a last '\n') is
//! written `\n?\z`, which holds at the same places; these regexes are only asked yes or no, or for a group whose
//! parse the greedy priority fixes the same way in both engines.

use super::pytext::{chars_ahead, chars_back, fold_i, is_alpha};
use super::table::{self, Matcher, KEY_NAMES, VENDORS};
use regex::bytes::Captures;
use regex::Regex;
use std::collections::HashMap;
use std::sync::OnceLock;

pub const ASSIGNMENT_NAME: &str = "secret assignment";
pub const UNREAD: &str = "too large to read whole";
/// the generic names under which a bare token is not a named value (main's _GENERIC_NAMES)
const GENERIC_NAMES: [&str; 4] = ["value", "val", "data", "auth"];

struct Rx {
    not_a_secret: Regex,
    always_secret: Regex,
    env_token: Regex,
    placeholder: Regex,
    placeholder_any: Regex,
    placeholder_run: Regex,
    password_name: Regex,
    camel: Regex,
    pass_name: Regex,
    typed_with_number: Regex,
    named_before: Regex,
    secret_file: Regex,
    lone_value: Regex,
    vendor_prefix: Regex,
    assignment: Matcher,
    auth_header: Matcher,
    url_userinfo: Matcher,
    cli_userinfo: Matcher,
    path: Matcher,
}

fn rx() -> &'static Rx {
    static RX: OnceLock<Rx> = OnceLock::new();
    RX.get_or_init(|| {
        let re = |p: &str| Regex::new(p).expect("a helper regex compiles");
        Rx {
            // names that hold a digest, an id, a count, a place, a version or a rule, never the secret itself
            not_a_secret: re(r"(?i)(?:sha\d*|hash|digest|fingerprint|_id|ids|count|len|file|path|dir|env|name|url|kind|type|cls|class|label|rev|commit|version|policy|rule|pattern|regex|format|hint|prompt|field)\n?\z"),
            // names that only ever hold a secret, so a hex value counts
            always_secret: re(&format!(r"(?i)(?:secret|passw(?:or)?d|(?:^|_)pass\n?\z|^gw_pass\n?\z|{KEY_NAMES}|credential|(?:^|_)creds?\n?\z|gw_prefix|^basic\n?\z)")),
            // an environment variable's TOKEN name, and the KernelBox bundle token in any case (fullmatch)
            env_token: re(r"\A(?:[A-Z0-9_]*TOKEN[A-Z0-9_]*|(?i:[a-z0-9_]*bundle_token))\z"),
            // a placeholder starts with one of these (match)
            placeholder: re(r"\A(?i:(?:example|placeholder|xxxx|deadbeef|changeme|redact|dummy|fake|sample|test|your|abcdef|0123456789|secret|token)|[a-z]{3,}[_-](?:token|secret|key|here|value))"),
            placeholder_any: re(r"(?i)example|placeholder|changeme|redacted"),
            placeholder_run: re(r"(?i)0123456789|abcdef"),
            password_name: re(r"(?i)(?:^|_)pass(?:word|wd)?\n?\z"),
            camel: re(r"\A(?:[a-z]*(?:[A-Z]+[a-z]{3,})+)\z"),
            pass_name: re(r"(?i)(?:^|_)pass\n?\z"),
            typed_with_number: re(r"\A(?:[A-Z][a-z]*[0-9]{2,}(?:[A-Z][a-z]+)+)\z"),
            named_before: re(r#"(?P<name>[A-Za-z0-9_]+)\\?["']?[ \t]{0,16}[:=][ \t]{0,16}\\?["']?\n?\z"#),
            // a file whose name says it holds a token or a secret, with no extension or a plain one
            secret_file: re(r"(?i)(?:^|/)(?P<stem>[^/]*(?:token|secret|passw|credential|api_?key)[^/.]*)(?:\.(?:txt|token|key|secret|env))?\n?\z"),
            lone_value: re(r"\A[ \t]*(?P<value>[A-Za-z0-9_+/=-]{16,})[ \t]*\r?\n?\z"),
            vendor_prefix: re(r"\A(?:[a-z]+_pat_|[a-z]+_|[a-z]+-(?:ant-|kbox-|proj-)?)"),
            assignment: Matcher::shape(&table::ASSIGNMENT),
            auth_header: Matcher::shape(&table::AUTH_HEADER),
            url_userinfo: Matcher::shape(&table::URL_USERINFO),
            cli_userinfo: Matcher::shape(&table::CLI_USERINFO),
            path: Matcher::shape(&table::PATH),
        }
    })
}

fn group<'t>(text: &'t str, caps: &Captures, name: &str) -> Option<&'t str> {
    caps.name(name).map(|m| &text[m.start()..m.end()])
}

fn span(caps: &Captures, name: &str) -> (usize, usize) {
    let m = caps.name(name).expect("the pattern has this group");
    (m.start(), m.end())
}

fn has_digit(s: &str) -> bool {
    s.bytes().any(|b| b.is_ascii_digit())
}

/// Shannon entropy of s in bits per character, summed in the order of each character's first appearance, as
/// main's Counter keeps it, and summed as the builtin sum() of floats sums from Python 3.12 on (Neumaier's
/// compensated sum, CPython's bltinmodule.c), which is the interpreter of the gates and the release loops (3.12
/// and 3.14), so the result is Python's to the last bit there. On Python 3.11, which sums plainly, main itself
/// can answer the other way for an entropy within a rounding error of 3.5 (a named limit).
pub fn entropy(s: &str) -> f64 {
    let mut order: Vec<char> = Vec::new();
    let mut counts: HashMap<char, usize> = HashMap::new();
    let mut n = 0usize;
    for c in s.chars() {
        n += 1;
        let k = counts.entry(c).or_insert(0);
        if *k == 0 {
            order.push(c);
        }
        *k += 1;
    }
    let terms = order.iter().map(|c| {
        let p = counts[c] as f64 / n as f64;
        p * p.log2()
    });
    -python_sum(terms)
}

/// CPython 3.12's sum() of floats, step for step: the first float is the start (0 + x is x), each later one is
/// added with Neumaier's compensation, and the compensation is added once at the end when it is finite and not
/// zero. An empty sum is 0.
fn python_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut c) = (0.0f64, 0.0f64);
    for (i, x) in terms.enumerate() {
        if i == 0 {
            sum = 0.0 + x;
            continue;
        }
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    if c != 0.0 && c.is_finite() {
        sum += c;
    }
    sum
}

/// Whether s is one chunk of at most 8 characters over and over (abab..., 0123012301...). As in main, a value
/// of at most 8 characters is its own chunk and so always repeats.
pub fn repeats(s: &str) -> bool {
    let c: Vec<char> = s.chars().collect();
    (1..=8).any(|k| (0..c.len()).all(|i| c[i] == c[i % k]))
}

/// Whether s reads as a CamelCase identifier: its runs of lower-case letters are long.
pub fn camel_words(s: &str) -> bool {
    let runs: Vec<usize> = s.split(|c: char| !c.is_ascii_lowercase()).filter(|r| !r.is_empty()).map(str::len).collect();
    let mean = if runs.is_empty() { 0.0 } else { runs.iter().sum::<usize>() as f64 / runs.len() as f64 };
    (runs.len() >= 3 && mean >= 5.0) || (runs.len() >= 4 && mean >= 4.5)
}

/// Whether s reads as words joined by _ or -: two or more parts of 4 to 12 letters all in one case.
pub fn joined_words(s: &str) -> bool {
    let word = |p: &str| {
        (4..=12).contains(&p.len())
            && (p.bytes().all(|b| b.is_ascii_uppercase()) || p.bytes().all(|b| b.is_ascii_lowercase()))
    };
    s.split(|c| c == '_' || c == '-').filter(|p| word(p)).count() >= 2
}

pub fn wordy(s: &str) -> bool {
    camel_words(s) || joined_words(s)
}

fn distinct(s: &str) -> usize {
    let mut seen: Vec<char> = s.chars().collect();
    seen.sort_unstable();
    seen.dedup();
    seen.len()
}

/// main's _URLSAFE_32: token_urlsafe(32)'s exact shape.
fn urlsafe_32(s: &str) -> bool {
    s.len() == 43 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// main's _SETUP_PASSWORD: the password setup.sh makes.
fn setup_password(s: &str) -> bool {
    (16..=22).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// How many of lower case, upper case and digits s holds (main's `sum(bool(re.search(c, value)) ...)`).
fn classes(s: &str) -> usize {
    let tests: [fn(&u8) -> bool; 3] = [u8::is_ascii_lowercase, u8::is_ascii_uppercase, u8::is_ascii_digit];
    tests.iter().filter(|test| s.bytes().any(|b| test(&b))).count()
}

/// Whether value, under a secret's name, looks generated rather than a placeholder, a digest, an identifier or
/// a word (main's random_secret; its docstring gives the rules).
pub fn random_secret(name: &str, value: &str) -> bool {
    let r = rx();
    let (fname, fvalue) = (fold_i(name), fold_i(value));
    if r.not_a_secret.is_match(&fname) || r.placeholder.is_match(&fvalue) || r.placeholder_any.is_match(&fvalue)
        || repeats(value)
    {
        return false;
    }
    let n = value.chars().count();
    let hexy = !value.is_empty() && value.bytes().all(|b| b.is_ascii_hexdigit());
    if !hexy && r.placeholder_run.is_match(&fvalue) {
        return false;
    }
    if hexy && n == 40 {
        return false;
    }
    if urlsafe_32(value) {
        let lower = value.bytes().filter(u8::is_ascii_lowercase).count();
        let upper = value.bytes().filter(u8::is_ascii_uppercase).count();
        return distinct(value) >= 16 && lower >= 4 && upper >= 4;
    }
    let always = r.always_secret.is_match(&fname);
    let lname = name.to_lowercase();
    if hexy {
        if (always && n >= 24) || (r.env_token.is_match(&fname) && n >= 32) || (lname == "bearer" && n >= 32) {
            return distinct(value) >= 6;
        }
        return false;
    }
    let classes = classes(value);
    if r.password_name.is_match(&fname) && setup_password(value) {
        // under a pass's name, not the gateway's, a CamelCase value is a compiler pass (LoopVectorizePass)
        if r.pass_name.is_match(&fname) && !lname.ends_with("gw_pass") && r.camel.is_match(value) {
            return false;
        }
        return classes >= 2 && distinct(value) >= 8;
    }
    if distinct(value) < 10 || wordy(value) || entropy(value) < 3.5 || classes < 2 {
        return false;
    }
    if r.camel.is_match(value) {
        return false;
    }
    if always {
        return true;
    }
    n >= if lname == "bearer" || lname == "basic" { 20 } else { 32 }
}

/// Whether a token_urlsafe(32)-shaped value with no secret's name beside it is a token.
pub fn unnamed_token(value: &str) -> bool {
    let mangled = value.starts_with("_Z") && value.as_bytes().get(2).is_some_and(u8::is_ascii_digit);
    random_secret("token", value)
        && has_digit(value)
        && !wordy(value)
        && !mangled
        && value.bytes().filter(|&b| b == b'_' || b == b'-').count() < 7
}

/// The pieces of an ASSIGNMENT match that assignment_context reads, as byte spans of the text.
struct Assignment {
    start: usize,
    name: (usize, usize),
    value: (usize, usize),
    quoted: bool,
    sep: String,
    bare_sep: bool,
}

fn assignments(text: &str) -> Vec<Assignment> {
    rx().assignment
        .all(text.as_bytes())
        .map(|c| {
            let g = |n: &str| group(text, &c, n).unwrap_or("");
            Assignment {
                start: c.get(0).expect("group 0 is the match").start(),
                name: span(&c, "name"),
                value: span(&c, "value"),
                quoted: c.name("q").is_some(),
                sep: g("sep").to_string(),
                // env_style's `not (pre or post or ann or close)`
                bare_sep: g("pre").is_empty() && g("post").is_empty() && g("ann").is_empty() && g("close").is_empty(),
            }
        })
        .collect()
}

/// Whether an ASSIGNMENT match's separator and quoting make it a stored value rather than code or prose
/// (main's _assignment_context; its docstring gives the rules).
fn assignment_context(a: &Assignment, text: &str, fragment: bool) -> bool {
    let value = &text[a.value.0..a.value.1];
    if (a.sep == " " || a.sep == "\t") && &text[chars_back(text, a.name.0, 2)..a.name.0] != "--" {
        return false;
    }
    if a.sep == "," && !a.quoted {
        return false;
    }
    if a.quoted {
        return true;
    }
    let after = chars_ahead(text, a.value.1, 2);
    let mut after_chars = after.chars();
    let (first, second) = (after_chars.next(), after_chars.next());
    // In git grep's fragment that the assignment starts (after a leading --), the grep took a . only before a
    // letter, so a . that ends it is code; anywhere else a . that ends the text ends a sentence.
    let ends_code = fragment && after.chars().count() == 1 && text[..a.start].chars().count() <= 2;
    if matches!(first, Some('(' | '[' | ')')) || (first == Some('.') && (second.is_some_and(is_alpha) || ends_code)) {
        return false;
    }
    if a.sep == "=" && a.bare_sep {
        return true; // env_style
    }
    let r = rx();
    if r.typed_with_number.is_match(value) {
        return false;
    }
    let name = &text[a.name.0..a.name.1];
    let setup = r.password_name.is_match(&fold_i(name)) && setup_password(value) && !r.camel.is_match(value) && !wordy(value);
    setup || has_digit(value) || (urlsafe_32(value) && !wordy(value))
}

/// Whether the value starting at `start` is a named value ("x": "<value>") under a name other than a generic
/// one (main's _named_value): its name is read within the 80 characters before it.
fn named_value(text: &str, start: usize) -> bool {
    let from = chars_back(text, start, 80);
    let Some(c) = rx().named_before.captures(&text[from..start]) else { return false };
    let m_start = from + c.get(0).expect("group 0 is the match").start();
    if &text[chars_back(text, m_start, 2)..m_start] == "//" {
        return false; // a URL's user part (https://user:<value>@)
    }
    let name = c.name("name").expect("the pattern has this group").as_str().to_lowercase();
    !GENERIC_NAMES.contains(&name.as_str())
}

/// Whether a Basic credential decodes to a documentation example (username:password). The value is padded
/// to a whole number of quads as main pads it, and it decodes only as Python's base64.b64decode(validate=True)
/// decodes it: base64 characters, '=' only at the end and exactly as many as the quad needs, and no quad of a
/// single character.
fn basic_placeholder(value: &str) -> bool {
    let padded = format!("{}{}", value, "=".repeat((4 - value.chars().count() % 4) % 4));
    let data = padded.trim_end_matches('=');
    let pads = padded.len() - data.len();
    let sixes: Option<Vec<u8>> = data
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        })
        .collect();
    let Some(sixes) = sixes else { return false };
    if sixes.len() % 4 == 1 || pads != (4 - sixes.len() % 4) % 4 {
        return false;
    }
    let mut plain = Vec::with_capacity(sixes.len() * 3 / 4);
    for quad in sixes.chunks(4) {
        let bits = quad.iter().fold(0u32, |acc, &s| (acc << 6) | s as u32) << (6 * (4 - quad.len()));
        let bytes = [(bits >> 16) as u8, (bits >> 8) as u8, bits as u8];
        plain.extend_from_slice(&bytes[..quad.len() - 1]);
    }
    let plain = String::from_utf8_lossy(&plain).to_lowercase();
    ["username", "password", "example", "user:pass"].iter().any(|w| plain.contains(w))
}

/// main's _SEGMENT matched at `at`: 43 token characters, then none of [A-Za-z0-9_.~%+=-] (or the end).
fn segment(text: &[u8], at: usize) -> Option<(usize, usize)> {
    let end = at + 43;
    let token = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-';
    if end > text.len() || !text[at..end].iter().all(token) {
        return None;
    }
    // (?![A-Za-z0-9_.~%+=-]): a fixed count of 43, so this check on the one parse is the whole answer
    match text.get(end) {
        Some(b) if token(b) || matches!(*b, b'.' | b'~' | b'%' | b'+' | b'=') => None,
        _ => Some((at, end)),
    }
}

/// The segments of 43 token characters in the path span (main's _path_tokens).
fn path_tokens(text: &str, path: (usize, usize)) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let (mut out, mut pos) = (Vec::new(), path.0);
    while pos < path.1 {
        if let Some(seg) = segment(b, pos + 1) {
            out.push(seg); // pos is a segment's /; the check after it sees past the path
        }
        pos = match text[pos + 1..path.1].find('/') {
            Some(i) => pos + 1 + i,
            None => path.1,
        };
    }
    out
}

/// BARE_TOKEN's matches: each maximal run of [A-Za-z0-9_-] exactly 43 characters long with no '+', '/' or '='
/// on either side (table::BARE_TOKEN says why that is its lookarounds' answer), in order.
pub fn bare_tokens(text: &[u8]) -> Vec<(usize, usize)> {
    let token = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    let base64 = |b: u8| b == b'+' || b == b'/' || b == b'=';
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if !token(text[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < text.len() && token(text[i]) {
            i += 1;
        }
        let before_ok = start == 0 || !base64(text[start - 1]);
        let after_ok = i == text.len() || !base64(text[i]);
        if i - start == 43 && before_ok && after_ok {
            out.push((start, i));
        }
    }
    out
}

/// main's _RUN43.search: a maximal run of [A-Za-z0-9_-] exactly 43 long, both lookarounds turning down that
/// same class.
pub fn run43(text: &[u8]) -> bool {
    let mut run = 0usize;
    for &b in text.iter().chain(std::iter::once(&b' ')) {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            run += 1;
        } else {
            if run == 43 {
                return true;
            }
            run = 0;
        }
    }
    false
}

/// The value spans of the ASSIGNMENT, AUTH_HEADER, URL_USERINFO, CLI_USERINFO, path-token and BARE_TOKEN
/// matches in text whose value random_secret keeps, in order of their values, without overlaps (main's
/// _kept_values).
fn kept_values(text: &str, fragment: bool) -> Vec<(usize, usize)> {
    let r = rx();
    let b = text.as_bytes();
    let assigns = assignments(text);
    let value = |s: (usize, usize)| &text[s.0..s.1];
    let mut found: Vec<(usize, usize)> = Vec::new();
    for a in &assigns {
        if assignment_context(a, text, fragment) && random_secret(value(a.name), value(a.value)) {
            found.push(a.value);
        }
    }
    for c in r.auth_header.all(b) {
        let (name, v) = (group(text, &c, "name").unwrap_or(""), span(&c, "value"));
        if random_secret(name, value(v)) && !(name.to_lowercase() == "basic" && basic_placeholder(value(v))) {
            found.push(v);
        }
    }
    for m in [&r.url_userinfo, &r.cli_userinfo] {
        for c in m.all(b) {
            let v = span(&c, "value");
            if random_secret("password", value(v)) {
                found.push(v);
            }
        }
    }
    for c in r.path.all(b) {
        for seg in path_tokens(text, span(&c, "path")) {
            if unnamed_token(value(seg)) {
                found.push(seg);
            }
        }
    }
    // a token-shaped value under a digest's or an id's name (token_sha256 = ...) is that, not a token
    let named: Vec<(usize, usize)> =
        assigns.iter().filter(|a| r.not_a_secret.is_match(&fold_i(value(a.name)))).map(|a| a.value).collect();
    let under_a_digest_name = |pos: usize| {
        let i = named.partition_point(|&(s, _)| s <= pos);
        i > 0 && pos < named[i - 1].1
    };
    for t in bare_tokens(b) {
        if unnamed_token(value(t)) && !under_a_digest_name(t.0) && !named_value(text, t.0) {
            found.push(t);
        }
    }
    found.sort_by_key(|s| s.0); // stable, as Python's sort is
    let (mut out, mut end) = (Vec::new(), 0usize);
    for s in found {
        if out.is_empty() || s.0 >= end {
            out.push(s);
            end = s.1;
        }
    }
    out
}

/// Whether a vendor token's body reads as words: three or more parts between - _ and . that are words, and no
/// part of 8 or more mixing letters and digits (main's _slug).
pub fn slug(body: &str) -> bool {
    let parts: Vec<&str> = body.split(|c| c == '-' || c == '_' || c == '.').collect();
    let word = |p: &str| {
        let b = p.as_bytes();
        let all = |f: fn(&u8) -> bool, s: &[u8]| s.iter().all(f);
        ((3..=12).contains(&b.len()) && (all(u8::is_ascii_lowercase, b) || all(u8::is_ascii_uppercase, b)))
            || ((3..=12).contains(&b.len()) && b[0].is_ascii_uppercase() && all(u8::is_ascii_lowercase, &b[1..]))
    };
    let mixed = |p: &str| p.len() >= 8 && p.bytes().any(|b| b.is_ascii_alphabetic()) && has_digit(p);
    parts.iter().filter(|p| word(p)).count() >= 3 && !parts.iter().any(|p| mixed(p))
}

/// The COMBINED matches that name a credential, without a random-bodied vendor shape whose body is a slug, as
/// (start, name) (main's _vendor_hits).
fn vendor_hits(text: &str) -> Vec<(usize, &'static str)> {
    let mut out = Vec::new();
    for (s, e, i) in table::combined(text.as_bytes()) {
        let v = &VENDORS[i];
        let whole = &text[s..e];
        let body = match rx().vendor_prefix.find(whole) {
            Some(m) => &whole[m.end()..],
            None => whole,
        };
        if v.random_body && slug(body) {
            continue;
        }
        out.push((s, v.name));
    }
    out
}

/// [(line number, pattern name)] for each credential-shaped string in text, which is one of git grep's matched
/// fragments when `fragment` is set (main's findings), sorted, a name once per hit.
pub fn findings(text: &str, fragment: bool) -> Vec<(usize, &'static str)> {
    let mut hits = vendor_hits(text);
    for (s, e) in kept_values(text, fragment) {
        if !table::combined_search(text[s..e].as_bytes()) {
            hits.push((s, ASSIGNMENT_NAME));
        }
    }
    if hits.is_empty() {
        return Vec::new();
    }
    let newlines: Vec<usize> = text.bytes().enumerate().filter(|(_, b)| *b == b'\n').map(|(i, _)| i).collect();
    let mut out: Vec<(usize, &'static str)> =
        hits.into_iter().map(|(pos, name)| (newlines.partition_point(|&n| n < pos) + 1, name)).collect();
    out.sort();
    out
}

/// The byte spans redact replaces, in order and without overlaps: the vendor matches and the kept values merged
/// into one set (main's redact).
pub fn redact_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = table::combined(text.as_bytes()).into_iter().map(|(s, e, _)| (s, e)).collect();
    spans.extend(kept_values(text, false));
    spans.sort();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in spans {
        match merged.last_mut() {
            Some(last) if s < last.1 => last.1 = last.1.max(e), // overlaps the span before: widen it
            _ => merged.push((s, e)),
        }
    }
    merged
}

/// text with each credential-shaped string replaced by <redacted> (main's redact), built in one forward pass over
/// the ordered spans, so its cost is linear in the text however many spans it holds.
pub fn redact(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (s, e) in redact_spans(text) {
        out.push_str(&text[at..s]);
        out.push_str("<redacted>");
        at = e;
    }
    out.push_str(&text[at..]);
    out
}

/// Whether a file's name or folder holds a token: a 43-character window of a run of token characters that
/// unnamed_token keeps (main's _token_in_name).
pub fn token_in_name(path: &str) -> bool {
    let b = path.as_bytes();
    let token = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c == b'-';
    let mut i = 0;
    while i < b.len() {
        if !token(b[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && token(b[i]) {
            i += 1;
        }
        if i - start >= 43 && (start..=i - 43).any(|w| unnamed_token(&path[w..w + 43])) {
            return true;
        }
    }
    false
}

/// Whether one part of a path could hold a generated value (main's _generated_part).
fn generated_part(part: &str) -> bool {
    if token_in_name(part) {
        return true;
    }
    part.split(|c: char| !c.is_ascii_alphanumeric()).any(|run| run.len() >= 12 && classes(run) >= 2)
}

/// path redacted, with each part that could hold a generated value replaced whole, judged as written and again
/// once redacted (main's safe_path).
pub fn safe_path(path: &str) -> String {
    let parts = |p: &str| -> String {
        p.split('/').map(|part| if generated_part(part) { "<redacted>" } else { part }).collect::<Vec<_>>().join("/")
    };
    parts(&redact(&parts(path)))
}

/// main's _SECRET_FILE.search(path): the stem of a file named for a secret, or None.
pub fn secret_file(path: &str) -> Option<String> {
    let folded = fold_i(path);
    rx().secret_file.captures(&folded).map(|c| c.name("stem").expect("the pattern has this group").as_str().to_string())
}

/// Whether line, from a file at path, is a lone generated value in a file named for a secret (main's
/// _lone_secret).
pub fn lone_secret(path: &str, line: &str) -> bool {
    let Some(stem) = secret_file(path) else { return false };
    let Some(m) = rx().lone_value.captures(line) else { return false };
    !rx().not_a_secret.is_match(&stem) && random_secret("secret", m.name("value").expect("the pattern has this group").as_str())
}

/// The UTF-16 codec of bytes that start UTF-16 text, which git grep cannot read, or None (main's _utf16).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Codec {
    /// a byte-order mark says the order
    Bom,
    Le,
    Be,
}

fn head_even(head: &[u8]) -> &[u8] {
    &head[..head.len().min(if head.len() % 2 == 0 { 64 } else { 63 })]
}

pub fn utf16_codec(head: &[u8]) -> Option<Codec> {
    if head.starts_with(b"\xff\xfe") || head.starts_with(b"\xfe\xff") {
        return Some(Codec::Bom);
    }
    if head.len() < 16 {
        return None;
    }
    let head = head_even(head);
    let even: Vec<u8> = head.iter().step_by(2).copied().collect();
    let odd: Vec<u8> = head.iter().skip(1).step_by(2).copied().collect();
    let share = |side: &[u8]| side.iter().filter(|&&b| b == 0).count() as f64 / side.len() as f64;
    let (nul_even, nul_odd) = (share(&even), share(&odd));
    if nul_even >= 0.5 && nul_odd <= 0.1 {
        return Some(Codec::Be);
    }
    if nul_odd >= 0.5 && nul_even <= 0.1 {
        return Some(Codec::Le);
    }
    None
}

/// Whether bytes utf16_codec reads as UTF-16 look like text, not a raw array of numbers (main's _wide_text).
pub fn wide_text(head: &[u8]) -> bool {
    let codec = match utf16_codec(head) {
        None => return false,
        Some(Codec::Bom) => return true,
        Some(c) => c,
    };
    let head = head_even(head);
    let side: Vec<u8> = if codec == Codec::Be {
        head.iter().skip(1).step_by(2).copied().collect()
    } else {
        head.iter().step_by(2).copied().collect()
    };
    let printable = side.iter().filter(|&&b| (32..127).contains(&b) || b >= 160 || matches!(b, 9 | 10 | 13)).count();
    printable as f64 >= 0.9 * side.len() as f64
}

/// raw decoded the way codec says, as main's `raw.decode(codec, "replace")`.
pub fn decode(raw: &[u8], codec: Codec) -> String {
    match codec {
        Codec::Bom => super::pytext::utf16_bom(raw).unwrap_or_default(),
        Codec::Le => super::pytext::utf16(raw, true),
        Codec::Be => super::pytext::utf16(raw, false),
    }
}

/// raw decoded as UTF-16 when it could be that, by the measure of the history scan's pieces (main's
/// _utf16_texts).
pub fn utf16_texts(raw: &[u8]) -> Vec<String> {
    if let Some(text) = super::pytext::utf16_bom(raw) {
        return vec![text];
    }
    let nul_even = raw.iter().step_by(2).filter(|&&b| b == 0).count();
    let nul_odd = raw.iter().skip(1).step_by(2).filter(|&&b| b == 0).count();
    let rest = raw.get(1..).unwrap_or(&[]);
    if nul_odd >= 16 && nul_odd >= 4 * nul_even {
        return vec![super::pytext::utf16(raw, true), super::pytext::utf16(rest, false)];
    }
    if nul_even >= 16 && nul_even >= 4 * nul_odd {
        return vec![super::pytext::utf16(raw, false), super::pytext::utf16(rest, true)];
    }
    Vec::new()
}

/// raw as text, and also as UTF-16 text when it is that (main's _forms).
pub fn forms(raw: &[u8]) -> Vec<String> {
    let mut out = vec![super::pytext::utf8(raw)];
    if raw.contains(&0) {
        out.extend(utf16_texts(raw));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropy_and_words_count_characters() {
        assert_eq!(entropy("abab"), 1.0);
        assert_eq!(entropy("\u{e9}\u{e8}"), 1.0); // two characters, four bytes
        assert!(repeats("abcabcab") && repeats("short") && !repeats("abcdefghij"));
        assert!(camel_words("LLVMNVPTXInstructionOperandKindID") && joined_words("KBOX_JAIL_SECRET_7f3a"));
        assert_eq!(distinct("\u{e9}\u{e9}a"), 2);
        // Python 3.12's sum([0.1] * 10) is 1.0, where a plain sum gives 0.9999999999999999
        assert_eq!(python_sum(std::iter::repeat(0.1).take(10)), 1.0);
        assert_eq!(python_sum(std::iter::empty()), 0.0);
    }

    #[test]
    fn base64_decodes_only_as_pythons_validate_does() {
        let enc = |s: &str| {
            // standard base64 with padding, written here so the test needs no crate
            let t = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for c in s.as_bytes().chunks(3) {
                let n = c.iter().fold(0u32, |a, &b| (a << 8) | b as u32) << (8 * (3 - c.len()));
                for k in 0..4 {
                    out.push(if k <= c.len() { t[((n >> (18 - 6 * k)) & 63) as usize] as char } else { '=' });
                }
            }
            out
        };
        assert!(basic_placeholder(&enc("username:hunter22x")));
        assert!(basic_placeholder(enc("user:password1").trim_end_matches('=')));
        assert!(!basic_placeholder(&format!("{}====", enc("username:abc"))));
        assert!(!basic_placeholder(&format!("{}_", enc("username:abcd"))));
        let mid = enc("username:abcdef");
        assert!(!basic_placeholder(&format!("{}={}", &mid[..4], &mid[4..])));
        assert!(!basic_placeholder(&enc("alice:wonderland")));
    }

    #[test]
    fn bare_tokens_are_whole_runs_of_43() {
        let t = "a".repeat(43);
        assert_eq!(bare_tokens(t.as_bytes()), vec![(0, 43)]);
        assert!(bare_tokens(format!("+{t}").as_bytes()).is_empty());
        assert!(bare_tokens(format!("{t}=").as_bytes()).is_empty());
        assert!(bare_tokens(format!("{t}a").as_bytes()).is_empty());
        assert_eq!(bare_tokens(format!(".{t}.").as_bytes()), vec![(1, 44)]);
        assert!(run43(format!("{t}.").as_bytes()) && !run43(format!("{t}a").as_bytes()) && run43(format!("+{t}").as_bytes()));
    }

    #[test]
    fn the_utf16_rules_read_heads_as_main_does() {
        let le: Vec<u8> = "x = 1, y = 2, z = 3".encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        assert_eq!(utf16_codec(&le), Some(Codec::Le));
        assert!(wide_text(&le));
        let numbers: Vec<u8> = (0..64u32).flat_map(|i| [((i * 37) % 256) as u8, 0]).collect();
        assert_eq!(utf16_codec(&numbers), Some(Codec::Le));
        assert!(!wide_text(&numbers));
        assert_eq!(utf16_codec(b"short"), None);
        assert_eq!(utf16_texts(&le).len(), 2);
    }
}
