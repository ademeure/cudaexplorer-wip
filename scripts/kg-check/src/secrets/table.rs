//! The secret lint's patterns: ONE table. Each entry holds main's own text of a pattern ("main" here and below is
//! the Python secret lint this judge was ported from, scripts/secret_lint.py), with each lookaround that stands at its
//! edge pulled out as an edge check. The table renders two things from that text:
//!
//! - `grep_pattern()`, the PCRE pattern handed to `git grep -P`, byte for byte main's `_GREP` (a test pins it);
//! - the Rust matchers the judge runs, which use the `regex` crate, whose engine has no lookaround. The twelve
//!   vendor shapes run as one alternation, as main's COMBINED does (`combined`), with each trailing lookahead
//!   written as a consumed character. Each other shape is a `Matcher`: each edge check is applied to a match the
//!   regex found, and a match that fails it is dropped and the search starts again one character after the
//!   match's start, as Python's engine moves on to the next start.
//!
//! Why each edge check gives Python's answer is said once per pattern, beside its entry. Two spellings differ
//! between the engines and are rewritten by `rust_syntax`, the same way for every entry: `\s` inside a class
//! (Python's re.ASCII whitespace) becomes the POSIX class `[:space:]`, which is the same six characters, and
//! `(?i:` becomes `(?i-u:`, so that a case-insensitive part folds ASCII only, as under re.ASCII. Every other
//! class names ASCII characters only, and a negated class is matched in Unicode mode, so `{1,253}` and the like
//! count characters, as Python's do.

use regex::bytes::{Captures, Regex, RegexBuilder};
use std::sync::OnceLock;

/// The class of word characters a leading `(?<![A-Za-z0-9_])` turns down.
const WORD_CLASS: &str = "[A-Za-z0-9_]";

/// A vendor or prefixed shape: main's PATTERNS, in main's order, which is the order its one alternation
/// (COMBINED) tries them at each position.
pub struct Vendor {
    pub name: &'static str,
    /// main's _RANDOM_BODY: the body is random, so a body that reads as words is a slug (judge::slug)
    pub random_body: bool,
    /// the class a leading `(?<!...)` turns down, or ""
    pub before: &'static str,
    /// text every branch starts with (only the gateway's has one)
    pub host: &'static str,
    /// main's alternatives after the host, in main's order
    pub branches: &'static [Branch],
}

pub struct Branch {
    pub core: &'static str,
    /// the class a trailing `(?!...)` turns down, or ""
    pub after: &'static str,
}

/// One branch, with or without a trailing lookahead.
macro_rules! single {
    ($core:expr) => {
        &[Branch { core: $core, after: "" }]
    };
    ($core:expr, $after:expr) => {
        &[Branch { core: $core, after: $after }]
    };
}

// Why the vendor shapes give Python's answer. The judge runs them as ONE alternation in this order, as main's
// COMBINED does (`vendor_regex`), so the regex crate's leftmost-first priority, which is a backtracking engine's
// order, picks the shape at each start and the match's end as Python does, in one pass over the text:
// - A leading (?<![A-Za-z0-9_]) stands before a pattern whose first character is always a word character, so it
//   holds exactly where an ASCII word boundary does, and the Rust regex carries it as `(?-u:\b)`.
// - A trailing (?!class) is the last thing in its alternative, so it is written as one consumed character outside
//   the class, or the end, `(?:[^class]|\z)`: a parse succeeds exactly where Python's does, in the same priority
//   order, and an empty group before it marks where Python's match ends, which is where the search resumes. This
//   covers the Modal token, the KernelBox bundle path and both gateway branches.
// - gateway secret path: main's one pattern, a greedy host then the port branch or the path branch, is written
//   the same way here (its two branches are two entries of `branches`), so the crate tries the longest host first
//   and at each host the port branch before the path branch, exactly as Python backtracks.
pub static VENDORS: [Vendor; 12] = [
    Vendor { name: "GitHub token", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("gh[pousr]_[A-Za-z0-9_.-]{36,}") },
    Vendor { name: "GitHub fine-grained token", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("github_pat_[A-Za-z0-9_]{60,}") },
    Vendor { name: "Anthropic key", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("sk-ant-[A-Za-z0-9_-]{40,}") },
    // before the OpenAI key, whose shape it also has, so that it is named for what it is
    Vendor { name: "KernelBox owner token", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("sk-kbox-[A-Za-z0-9_-]{40,}") },
    Vendor { name: "OpenAI key", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("sk-(?:proj-)?[A-Za-z0-9_-]{40,}") },
    Vendor { name: "studio token", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("kgs-[A-Za-z0-9_-]{40,}") },
    Vendor { name: "Modal token", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("a[ks]-[A-Za-z0-9]{22,}", "[A-Za-z0-9_]") },
    Vendor { name: "Slack token", random_body: true, before: WORD_CLASS, host: "",
             branches: single!("(?:xox[abprs]|xapp)-[A-Za-z0-9-]{20,}") },
    Vendor { name: "Slack webhook", random_body: false, before: "", host: "",
             branches: single!(r"hooks\.slack\.com/services/T[A-Za-z0-9_]+/B[A-Za-z0-9_]+/[A-Za-z0-9_]{12,}") },
    Vendor { name: "private key", random_body: false, before: "", host: "",
             branches: single!("-----BEGIN (?:[A-Z]+ )?PRIVATE KEY(?: BLOCK)?-----") },
    Vendor { name: "KernelBox bundle path", random_body: false, before: WORD_CLASS, host: "",
             branches: single!("kbox/(?:bundle|script)/[0-9a-f]{64}", "[0-9a-f]") },
    // with a port, or behind a proxy on 443 with one of the gateway's apps after it (studio/gateway/setup.sh's
    // GW_APPS), because a public URL's object id is 24 hex characters too (MongoDB's)
    Vendor { name: "gateway secret path", random_body: false, before: "", host: r#"https?://[^/\s\"'<>]+"#,
             branches: &[Branch { core: ":[0-9]{2,5}/[0-9a-f]{24}", after: "[0-9A-Za-z]" },
                         Branch { core: "/[0-9a-f]{24}/(?:lineinfo|viewer)", after: "[A-Za-z0-9_-]" }] },
];

/// What may stand after a shape's match.
pub enum After {
    Nothing,
    /// `(?!class)`
    Not(&'static str),
    /// `(?=class|$)`
    IsOrEnd(&'static str),
}

/// A judged shape other than a vendor's: main's text between its edge lookarounds, named groups kept.
pub struct Shape {
    /// the class a leading `(?<!...)` turns down, or ""
    pub before: &'static str,
    pub core: &'static str,
    /// the class a `(?!...)` at the start of the `value` group turns down, or ""
    pub value_first_not: &'static str,
    pub after: After,
}

macro_rules! word { () => { "[A-Za-z0-9_]{0,40}" }; }
macro_rules! key_names { () => { "actor[_-]key|signing[_-]key|api[_-]?key|access[_-]key|private[_-]key" }; }
/// a secret-named variable or key, plus the self-host's "owner", a bare pass and creds (main's _SECRET_NAME)
macro_rules! secret_name {
    () => {
        concat!("(?i:", word!(), "(?:token|secret|passw(?:or)?d|_pass|", key_names!(), "|credential)", word!(),
                "|gw_prefix|gw_pass|owner|pass|", word!(), "_creds?|creds?)")
    };
}
/// what may stand between a name and its value (main's _SEP); judge::assignment_context reads its groups
macro_rules! sep {
    () => {
        concat!(r#"(?P<close>(?:\\?[\"'`]|\])*)(?P<pre>[ \t]{0,16})(?P<ann>:[ \t]{0,16}(?:str|bytes)[ \t]{0,16})?"#,
                r#"(?P<sep>:=|=>|[:=,]|[ \t])(?P<post>[ \t]{0,16})(?P<q>\\?[\"'`]|[rbuf]{1,2}[\"'])?"#)
    };
}
macro_rules! userinfo_chars { () => { "[A-Za-z0-9._~%!$&*+,;=-]" }; }

/// main's _KEY_NAMES, which judge's _ALWAYS_SECRET reads too
pub const KEY_NAMES: &str = key_names!();

// ASSIGNMENT. Before: every alternative of the name starts with a word character, so the lookbehind is an ASCII
// word boundary (`(?-u:\b)`). After: the value's run [A-Za-z0-9_+/-]{16,}={0,2} ends where the run's class and
// up to two '=' end, and the lookahead turns down that class and '='. A shorter value is followed by a value
// character or an '=', which the lookahead turns down too. No other parse can end the value elsewhere: the name
// must take its whole word run (no separator is a word character), and every separator and quote between the
// name and the value is a character the value cannot hold, except the letters of `: str`, `: bytes` and a
// `b'`/`r"` prefix, after which a value starting on such a letter ends at the next blank or quote, well short of
// 16 characters. So every parse that reaches the value ends it at the same place, and the check is exact.
pub static ASSIGNMENT: Shape = Shape {
    before: WORD_CLASS,
    core: concat!("(?P<name>", secret_name!(), ")", sep!(), "(?P<value>[A-Za-z0-9_+/-]{16,}={0,2})"),
    value_first_not: "",
    after: After::Not("[A-Za-z0-9_+/=-]"),
};

// AUTH_HEADER. Before: bearer and basic start with a letter, so the lookbehind is an ASCII word boundary.
// After: the lookahead's class is the value's own class, so the greedy value always ends before a character
// outside it and the check always holds; the blanks before the value have one parse, since a blank cannot
// start the value.
pub static AUTH_HEADER: Shape = Shape {
    before: WORD_CLASS,
    core: r"(?P<name>(?i:bearer|basic))[ \t]+(?P<value>[A-Za-z0-9_+/=.~-]{20,})",
    value_first_not: "",
    after: After::Not("[A-Za-z0-9_+/=.~-]"),
};

/// Only in git grep's pattern: main's judge reads a URL's or a home folder's path through PATH below.
pub static PATH_TOKEN: Shape = Shape {
    before: "",
    core: r#"(?:://[^\s/\"'`<>]{1,253}|~|\$HOME)(?:/[A-Za-z0-9_.~%-]{1,64}){0,8}/(?P<value>[A-Za-z0-9_-]{43})"#,
    value_first_not: "",
    after: After::Not("[A-Za-z0-9_+=-]"),
};

/// A password written with its user in a URL (https://user:<pw>@host). No lookaround.
pub static URL_USERINFO: Shape = Shape {
    before: "",
    core: concat!("://(?P<user>", userinfo_chars!(), "{1,64}):(?P<value>", userinfo_chars!(), "{8,128})@"),
    value_first_not: "",
    after: After::Nothing,
};

// CLI_USERINFO, curl's -u or --user. Before: the pattern starts with '-', so the lookbehind [A-Za-z0-9_-] is an
// edge check at the match's start; when it fails, Python moves to the next start, as the retry does. There is
// one parse at a start: -u and --user differ in their second character, the blanks and the optional quote
// cannot start the user part, and the user part cannot hold ':', so it ends at the first ':'. So the value
// starts at one place, and the `(?![$%{(<\[])` at its start is an edge check on that one character. After: the
// lookahead asks for a blank, a quote or the end (Python's `$` also stands before a last '\n', which is a
// blank), which is exactly a character outside the value's class [^\s"'`]; a value cut short by {8,128} is
// followed by a value character, and so is every shorter one, so the check on the greedy value is the answer.
pub static CLI_USERINFO: Shape = Shape {
    before: "[A-Za-z0-9_-]",
    core: r#"(?:-u|--user)(?:[ \t]+|=)[\"']?(?P<user>[^\s:\"'`]{1,64}):(?P<value>[^\s\"'`]{8,128})"#,
    value_first_not: r"[$%{(<\[]",
    after: After::IsOrEnd(r#"[\s\"'`]"#),
};

// BARE_TOKEN, a token_urlsafe(32)-shaped string with no name beside it. Its 43 characters are a fixed count of
// the class [A-Za-z0-9_-], and both lookarounds turn down that class, so a match is exactly a maximal run of
// that class that is 43 characters long, with no '+', '/' or '=' on either side. The judge reads it so
// (judge::bare_tokens); this entry renders git grep's pattern.
pub static BARE_TOKEN: Shape = Shape {
    before: "[A-Za-z0-9_+/=-]",
    core: "(?P<value>[A-Za-z0-9_-]{43})",
    value_first_not: "",
    after: After::Not("[A-Za-z0-9_+/=-]"),
};

/// main's _PATH: the whole path after a URL's host or a home folder, whose every segment of 43 is judged. No
/// lookaround.
pub static PATH: Shape = Shape {
    before: "",
    core: r#"(?:://[^\s/\"'`<>]{1,253}|~|\$HOME)(?P<path>(?:/[A-Za-z0-9_.~%-]{1,64}){1,9})"#,
    value_first_not: "",
    after: After::Nothing,
};

// ---- git grep's pattern ---------------------------------------------------------------------------------------

/// main's _VALUE_AFTER: a vendor shape takes an assignment's value after it too, because git grep resumes after
/// its match.
const VALUE_AFTER: &str = concat!(
    r#"(?:\\?[\"']?[ \t]{0,16}[:=][ \t]{0,16}\\?[\"']?[A-Za-z0-9_+/-]{16,}={0,2}(?![A-Za-z0-9_+/=-])"#,
    r#"(?:[(\[)]|\.(?=[A-Za-z]|[^\x00-\x7f]))?)?"#
);
/// what follows an assignment in git grep's match: the ( [ ) or .name that makes it code
const CODE_AFTER: &str = r#"(?:[(\[)]|\.(?=[A-Za-z]|[^\x00-\x7f]))?"#;
/// the name, if any, that git grep's match of a bare token carries before it, with a URL's //
const BARE_NAME: &str =
    r#"(?:(?://)?(?<![A-Za-z0-9_])[A-Za-z0-9_]{1,40}\\?[\"']?[ \t]{0,16}[:=][ \t]{0,16}\\?[\"']?)?"#;

fn not_ahead(class: &str) -> String {
    if class.is_empty() { String::new() } else { format!("(?!{class})") }
}

fn not_behind(class: &str) -> String {
    if class.is_empty() { String::new() } else { format!("(?<!{class})") }
}

/// A vendor shape as main's PATTERNS writes it.
pub fn vendor_pcre(v: &Vendor) -> String {
    let parts: Vec<String> = v.branches.iter().map(|b| format!("{}{}", b.core, not_ahead(b.after))).collect();
    let body = if parts.len() == 1 { parts[0].clone() } else { format!("(?:{})", parts.join("|")) };
    format!("{}{}{}", not_behind(v.before), v.host, body)
}

/// A shape as main writes it, named groups kept.
pub fn shape_pcre(s: &Shape) -> String {
    let core = if s.value_first_not.is_empty() {
        s.core.to_string()
    } else {
        s.core.replacen("(?P<value>", &format!("(?P<value>(?!{})", s.value_first_not), 1)
    };
    let after = match s.after {
        After::Nothing => String::new(),
        After::Not(c) => format!("(?!{c})"),
        After::IsOrEnd(c) => format!("(?={c}|$)"),
    };
    format!("{}{}{}", not_behind(s.before), core, after)
}

/// main's _ungrouped: each named group made plain, so several patterns can share one PCRE alternation.
fn ungrouped(p: &str) -> String {
    let mut out = String::with_capacity(p.len());
    let mut rest = p;
    while let Some(i) = rest.find("(?P<") {
        let after = &rest[i + 4..];
        let name_len = after.bytes().take_while(|b| b.is_ascii_alphanumeric() || *b == b'_').count();
        if name_len > 0 && after.as_bytes().get(name_len) == Some(&b'>') {
            out.push_str(&rest[..i]);
            out.push_str("(?:");
            rest = &after[name_len + 1..];
        } else {
            out.push_str(&rest[..i + 4]);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// The PCRE pattern the tree scan hands to `git grep -P`: main's _GREP.
pub fn grep_pattern() -> &'static str {
    static GREP: OnceLock<String> = OnceLock::new();
    GREP.get_or_init(|| {
        let mut alts: Vec<String> = VENDORS.iter().map(|v| vendor_pcre(v) + VALUE_AFTER).collect();
        alts.push(format!("(?:--)?{}{}", ungrouped(&shape_pcre(&ASSIGNMENT)), CODE_AFTER));
        for s in [&AUTH_HEADER, &PATH_TOKEN, &URL_USERINFO, &CLI_USERINFO] {
            alts.push(ungrouped(&shape_pcre(s)));
        }
        alts.push(format!("{}{}", BARE_NAME, ungrouped(&shape_pcre(&BARE_TOKEN))));
        alts.join("|")
    })
}

// ---- the Rust matchers ----------------------------------------------------------------------------------------

/// main's text in the regex crate's syntax (the module comment says why each rewrite keeps its meaning).
pub fn rust_syntax(core: &str) -> String {
    core.replace(r"\s", "[:space:]").replace("(?i:", "(?i-u:").replace(r#"\""#, "\"")
}

/// Which ASCII bytes a class of main's names; a byte past ASCII is in none of the edge classes, as a character
/// past ASCII is in none of Python's.
fn ascii_set(class: &str) -> [bool; 256] {
    let re = Regex::new(&format!(r"(?-u)\A{}\z", rust_syntax(class))).expect("an edge class compiles");
    let mut set = [false; 256];
    for b in 0..128u8 {
        set[b as usize] = re.is_match(&[b]);
    }
    set
}

enum Edge {
    None,
    /// the character before the match is not in the set (the start of the text passes)
    NotBefore([bool; 256]),
}

enum Ahead {
    None,
    /// the character after the match is not in the set (the end passes)
    Not([bool; 256]),
    /// the character after the match is in the set, or the match ends the text
    IsOrEnd([bool; 256]),
}

/// One pattern's regex and its edge checks.
pub struct Matcher {
    re: Regex,
    before: Edge,
    value_first_not: Option<[bool; 256]>,
    after: Ahead,
}

fn compile(before: &str, core: &str) -> Regex {
    // a leading (?<![A-Za-z0-9_]) before a word character is an ASCII word boundary (the table's comments)
    let boundary = if before == WORD_CLASS { r"(?-u:\b)" } else { "" };
    RegexBuilder::new(&format!("{}{}", boundary, rust_syntax(core)))
        .size_limit(1 << 26)
        .build()
        .expect("a pattern of the table compiles")
}

fn edge(before: &str) -> Edge {
    if before.is_empty() || before == WORD_CLASS { Edge::None } else { Edge::NotBefore(ascii_set(before)) }
}

impl Matcher {
    pub fn shape(s: &Shape) -> Matcher {
        Matcher {
            re: compile(s.before, s.core),
            before: edge(s.before),
            value_first_not: (!s.value_first_not.is_empty()).then(|| ascii_set(s.value_first_not)),
            after: match s.after {
                After::Nothing => Ahead::None,
                After::Not(c) => Ahead::Not(ascii_set(c)),
                After::IsOrEnd(c) => Ahead::IsOrEnd(ascii_set(c)),
            },
        }
    }

    fn holds(&self, text: &[u8], caps: &Captures) -> bool {
        let m = caps.get(0).expect("group 0 is the match");
        if let Edge::NotBefore(set) = &self.before {
            if m.start() > 0 && set[text[m.start() - 1] as usize] {
                return false;
            }
        }
        if let (Some(set), Some(v)) = (&self.value_first_not, caps.name("value")) {
            if set[text[v.start()] as usize] {
                return false;
            }
        }
        let next = text.get(m.end()).copied();
        match &self.after {
            Ahead::None => true,
            Ahead::Not(set) => next.map_or(true, |b| !set[b as usize]),
            Ahead::IsOrEnd(set) => next.map_or(true, |b| set[b as usize]),
        }
    }

    /// The first match at or after `from` whose edge checks hold: Python's next match of the whole pattern.
    pub fn next<'t>(&self, text: &'t [u8], mut from: usize) -> Option<Captures<'t>> {
        loop {
            let caps = self.re.captures_at(text, from)?;
            if self.holds(text, &caps) {
                return Some(caps);
            }
            from = next_start(text, caps.get(0).expect("group 0 is the match").start());
        }
    }

    /// Every match, each search resuming at the end of the one before, as Python's finditer does. An iterator, so
    /// that a caller keeps only what it reads of each match.
    pub fn all<'a>(&'a self, text: &'a [u8]) -> impl Iterator<Item = Captures<'a>> + 'a {
        let mut from = 0;
        std::iter::from_fn(move || {
            if from > text.len() {
                return None;
            }
            let caps = self.next(text, from)?;
            let m = caps.get(0).expect("group 0 is the match");
            // no pattern here matches the empty string, so a match always moves the search on
            from = if m.end() > m.start() { m.end() } else { next_start(text, m.start()) };
            Some(caps)
        })
    }
}

/// The byte offset of the character after the one at `at`.
fn next_start(text: &[u8], at: usize) -> usize {
    let mut i = at + 1;
    while i < text.len() && (text[i] & 0xC0) == 0x80 {
        i += 1;
    }
    i
}

/// main's COMBINED as one regex: each vendor shape an alternative in VENDORS' order, a trailing lookahead written
/// as a consumed character (the comment above VENDORS says why that is exact), and an empty group `e<i>_<j>`
/// after each branch's own text marking where Python's match ends.
struct Combined {
    re: Regex,
    /// (index in VENDORS, capture index of an end-marking group), for every branch
    ends: Vec<(usize, usize)>,
}

/// The alternative of one vendor shape, as `vendor_regex` joins them.
fn vendor_alternative(i: usize, v: &Vendor) -> String {
    let branches: Vec<String> = v
        .branches
        .iter()
        .enumerate()
        .map(|(j, b)| {
            let after = if b.after.is_empty() {
                String::new()
            } else {
                // "[class]" turned down: one character outside it, or the end
                format!(r"(?:[^{}]|\z)", &b.after[1..b.after.len() - 1])
            };
            format!("{}(?P<e{i}_{j}>){after}", b.core)
        })
        .collect();
    let body = if branches.len() == 1 { branches[0].clone() } else { format!("(?:{})", branches.join("|")) };
    let boundary = if v.before == WORD_CLASS { r"(?-u:\b)" } else { "" };
    format!("{boundary}{}", rust_syntax(&format!("{}{}", v.host, body)))
}

fn vendor_regex() -> &'static Combined {
    static C: OnceLock<Combined> = OnceLock::new();
    C.get_or_init(|| {
        assert!(VENDORS.iter().all(|v| v.before.is_empty() || v.before == WORD_CLASS), "a vendor's lookbehind is \\b");
        let alternatives: Vec<String> = VENDORS.iter().enumerate().map(|(i, v)| vendor_alternative(i, v)).collect();
        let re = RegexBuilder::new(&alternatives.join("|"))
            .size_limit(1 << 26)
            .build()
            .expect("the vendor alternation compiles");
        let mut ends = Vec::new();
        for (i, v) in VENDORS.iter().enumerate() {
            for j in 0..v.branches.len() {
                let name = format!("e{i}_{j}");
                let at = re.capture_names().position(|n| n == Some(name.as_str())).expect("every branch has its end group");
                ends.push((i, at));
            }
        }
        Combined { re, ends }
    })
}

/// main's COMBINED.finditer: (start, end, index in VENDORS) of each match of the twelve shapes as one
/// alternation, each search resuming where Python's match ended. One pass of the regex over the text: a shape
/// that starts later, inside another's match, is never searched to its own end.
pub fn combined(text: &[u8]) -> Vec<(usize, usize, usize)> {
    let c = vendor_regex();
    let mut locs = c.re.capture_locations();
    let mut out = Vec::new();
    let mut from = 0;
    while from <= text.len() {
        let Some(m) = c.re.captures_read_at(&mut locs, text, from) else { break };
        let (i, end) = c
            .ends
            .iter()
            .find_map(|&(i, g)| locs.get(g).map(|(_, e)| (i, e)))
            .expect("a match took one branch");
        out.push((m.start(), end, i));
        // every shape takes at least its prefix, so a match always moves the search on
        from = if end > m.start() { end } else { next_start(text, m.start()) };
    }
    out
}

/// main's `COMBINED.search(text)`: whether any of the twelve shapes matches anywhere.
pub fn combined_search(text: &[u8]) -> bool {
    vendor_regex().re.is_match(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// main's _GREP, as main's secret_lint.py builds it, written out whole here. It is cut into short pieces so
    /// that this file's own text never holds a credential's shape for the tree scan to find.
    fn mains_grep() -> String {
        let value_after = concat!(r#"(?:\\?[\"']?[ \t]{0,16}"#, r#"[:=][ \t]{0,16}\\?[\"']?"#,
                                  r#"[A-Za-z0-9_+/-]{16,}={0,2}"#, r#"(?![A-Za-z0-9_+/=-])"#,
                                  r#"(?:[(\[)]|\.(?=[A-Za-z]|"#, r#"[^\x00-\x7f]))?)?"#);
        let vendors = [
            concat!("(?<![A-Za-z0-9_])", "gh[pousr]_", "[A-Za-z0-9_.-]{36,}"),
            concat!("(?<![A-Za-z0-9_])", "github", "_pat_", "[A-Za-z0-9_]{60,}"),
            concat!("(?<![A-Za-z0-9_])", "sk-", "ant-", "[A-Za-z0-9_-]{40,}"),
            concat!("(?<![A-Za-z0-9_])", "sk-", "kbox-", "[A-Za-z0-9_-]{40,}"),
            concat!("(?<![A-Za-z0-9_])", "sk-", "(?:proj-)?", "[A-Za-z0-9_-]{40,}"),
            concat!("(?<![A-Za-z0-9_])", "kgs-", "[A-Za-z0-9_-]{40,}"),
            concat!("(?<![A-Za-z0-9_])", "a[ks]-", "[A-Za-z0-9]{22,}", "(?![A-Za-z0-9_])"),
            concat!("(?<![A-Za-z0-9_])", "(?:xox[abprs]|xapp)-", "[A-Za-z0-9-]{20,}"),
            concat!(r"hooks\.slack\.com/", "services/T[A-Za-z0-9_]+", "/B[A-Za-z0-9_]+", "/[A-Za-z0-9_]{12,}"),
            concat!("-----BEGIN ", "(?:[A-Z]+ )?", "PRIVATE ", "KEY(?: BLOCK)?", "-----"),
            concat!("(?<![A-Za-z0-9_])", "kbox/(?:bundle|script)/", "[0-9a-f]{64}", "(?![0-9a-f])"),
            concat!(r#"https?://[^/\s\"'<>]+"#, "(?::[0-9]{2,5}/", "[0-9a-f]{24}", "(?![0-9A-Za-z])",
                    "|/[0-9a-f]{24}/", "(?:lineinfo|viewer)", "(?![A-Za-z0-9_-]))"),
        ];
        let mut alts: Vec<String> = vendors.iter().map(|v| format!("{v}{value_after}")).collect();
        alts.push(concat!(
            "(?:--)?", "(?<![A-Za-z0-9_])", "(?:(?i:", "[A-Za-z0-9_]{0,40}", "(?:token", "|secret", "|passw(?:or)?d",
            "|_pass", "|actor[_-]key", "|signing[_-]key", "|api[_-]?key", "|access[_-]key", "|private[_-]key",
            "|credential)", "[A-Za-z0-9_]{0,40}", "|gw_prefix", "|gw_pass", "|owner", "|pass|",
            "[A-Za-z0-9_]{0,40}", "_creds?", "|creds?))", r#"(?:(?:\\?[\"'`]|\])*)"#, r"(?:[ \t]{0,16})",
            r"(?::[ \t]{0,16}", "(?:str|bytes)", r"[ \t]{0,16})?", r"(?::=|=>|[:=,]|[ \t])", r"(?:[ \t]{0,16})",
            r#"(?:\\?[\"'`]|"#, r#"[rbuf]{1,2}[\"'])?"#, "(?:[A-Za-z0-9_+/-]{16,}", "={0,2})",
            "(?![A-Za-z0-9_+/=-])", r"(?:[(\[)]|\.(?=[A-Za-z]|", r"[^\x00-\x7f]))?").to_string());
        alts.push(concat!("(?<![A-Za-z0-9_])", "(?:(?i:bearer|basic))", r"[ \t]+", "(?:[A-Za-z0-9_+/=.~-]{20,})",
                          "(?![A-Za-z0-9_+/=.~-])").to_string());
        alts.push(concat!(r#"(?:://[^\s/\"'`<>]{1,253}"#, r"|~|\$HOME)", "(?:/[A-Za-z0-9_.~%-]{1,64}){0,8}/",
                          "(?:[A-Za-z0-9_-]{43})", "(?![A-Za-z0-9_+=-])").to_string());
        alts.push(concat!("://(?:[A-Za-z0-9._~%!$&*+,;=-]{1,64})", ":(?:[A-Za-z0-9._~%!$&*+,;=-]{8,128})",
                          "@").to_string());
        alts.push(concat!("(?<![A-Za-z0-9_-])", "(?:-u|--user)", r"(?:[ \t]+|=)", r#"[\"']?"#,
                          r#"(?:[^\s:\"'`]{1,64}):"#, r"(?:(?![$%{(<\[])", r#"[^\s\"'`]{8,128})"#,
                          r#"(?=[\s\"'`]|$)"#).to_string());
        alts.push(concat!("(?:(?://)?", "(?<![A-Za-z0-9_])", "[A-Za-z0-9_]{1,40}", r#"\\?[\"']?"#,
                          r"[ \t]{0,16}[:=][ \t]{0,16}", r#"\\?[\"']?)?"#, "(?<![A-Za-z0-9_+/=-])",
                          "(?:[A-Za-z0-9_-]{43})", "(?![A-Za-z0-9_+/=-])").to_string());
        alts.join("|")
    }

    #[test]
    fn the_grep_pattern_is_mains_byte_for_byte() {
        let want = mains_grep();
        let got = grep_pattern();
        if got != want {
            // name the first differing byte's offset only: the pattern holds no value, but keep failures short
            let at = got.bytes().zip(want.bytes()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            panic!("the rendered grep pattern differs from main's at byte {at} (lengths {} and {})", got.len(),
                   want.len());
        }
    }

    #[test]
    fn every_rust_form_compiles_and_holds_no_lookaround() {
        for v in &VENDORS {
            for b in v.branches {
                let s = rust_syntax(&format!("{}{}", v.host, b.core));
                assert!(!s.contains("(?<") && !s.contains("(?=") && !s.contains("(?!") && !s.contains(r"\s"), "{}", v.name);
            }
        }
        for s in [&ASSIGNMENT, &AUTH_HEADER, &URL_USERINFO, &CLI_USERINFO, &PATH] {
            let r = rust_syntax(s.core);
            assert!(!r.contains("(?<") && !r.contains("(?=") && !r.contains("(?!") && !r.contains(r"\s"));
            let _ = Matcher::shape(s);
        }
        let _ = vendor_regex();
    }

    #[test]
    fn the_edge_checks_act_as_pythons_lookarounds() {
        // every input is built here, so that this file's text holds no credential's shape
        // a Modal shape whose greedy run is followed by '_' is no match there; a later clean one is found
        let t = format!("{}{}_ x {}{}.", "a", "k-".to_owned() + &"A".repeat(24), "a", "k-".to_owned() + &"B".repeat(24));
        let got = combined(t.as_bytes());
        // the failure messages name the case only: its text is credential-shaped
        assert!(got.len() == 1 && t[got[0].0..].starts_with("ak-B"), "the Modal case");
        // a word character before a vendor shape turns it down, and the search moves on
        assert!(combined(format!("x{}{}", "kg", "s-".to_owned() + &"0123456789".repeat(4)).as_bytes()).is_empty());
        // the gateway: with a port and an app after the path, Python's backtracking ends the match after the app
        let g = concat!("https://", "h:4444/", "0123456789abcdef01234567", "/lineinfo x");
        let got = combined(g.as_bytes());
        assert!(got.len() == 1 && got[0].0 == 0 && got[0].1 == g.len() - 2, "the gateway case with an app");
        // with a port and a hex path that runs on, only the port branch's lookahead fails, and nothing matches
        let g = concat!("https://", "h:4444/", "0123456789abcdef01234567", "8");
        assert!(combined(g.as_bytes()).is_empty(), "the gateway case that runs on");
        // with a port and no app, the port branch alone matches
        let g = concat!("https://", "h:4444/", "0123456789abcdef01234567", "/x");
        assert!(combined(g.as_bytes()).iter().map(|m| m.1).eq([g.len() - 2]), "the gateway case with a port");
        // many port-form paths and no proxy form: one match each, ending before the newline
        let unit = concat!("https://", "h:4444/", "0123456789abcdef01234567", "\n");
        let got = combined(unit.repeat(3).as_bytes());
        assert!(got.len() == 3 && got.iter().all(|m| m.2 == 11 && m.1 % unit.len() == unit.len() - 1),
                "the repeated gateway case");
        // a Slack token whose run holds the start of an OpenAI key: Python takes the Slack token, which ends at
        // the "_" its class lacks, and resumes there, so the OpenAI key is never a match
        let unit = format!("{}{}{}{}", "xo", "xb-", "a".repeat(20), "-s".to_owned() + "k-aaaa_-");
        let got = combined(unit.repeat(3).as_bytes());
        assert!(got.len() == 3 && got.iter().all(|m| m.2 == 7 && m.1 - m.0 == unit.len() - 2), "the Slack case");
        // CLI_USERINFO: a value starting with $ is turned down, and a value with no blank after its 128th
        // character too
        let cli = Matcher::shape(&CLI_USERINFO);
        let user = |before: &str, value: &str, after: &str| format!("{before}-u user:{value}{after}");
        assert!(cli.next(user("curl ", "$env:SOMETHING", " x").as_bytes(), 0).is_none());
        assert!(cli.next(user("curl ", &"q".repeat(129), " x").as_bytes(), 0).is_none());
        assert!(cli.next(user("curl ", &"q".repeat(128), " x").as_bytes(), 0).is_some());
        assert!(cli.next(user("x", "qwertyui", "").as_bytes(), 0).is_none()); // a word character before -u
        // ")" is a value character, so the value runs to the end of the text, as main's selftest plants it
        assert!(cli.next(user("(", "qwertyui", ")").as_bytes(), 0).is_some());
        // the value's class and the lookahead's are each other's complement, so any character ends it well
        assert!(cli.next(user("( ", "qwertyui", "\u{0}").as_bytes(), 0).is_some()); // NUL is a value character
        assert!(cli.next(user("( ", "qwertyui", "\"").as_bytes(), 0).is_some()); // a quote after it
        assert!(cli.next(user("( ", "qwertyui", "").as_bytes(), 0).is_some());
        assert!(cli.next(user("( ", "qwertyu\u{e9}", "").as_bytes(), 0).is_some()); // 8 characters, 9 bytes
        assert!(cli.next(user("( ", "qwerty\u{e9}", "").as_bytes(), 0).is_none()); // 7 characters, 8 bytes
    }
}
