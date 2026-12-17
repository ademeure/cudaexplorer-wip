//! Text as main's scripts/secret_lint.py read it in Python: bytes decoded with errors replaced, lines split
//! where str.splitlines splits, lengths and positions counted in characters. Every judging function works on
//! a Rust String made by these helpers, so a byte offset in it is always a character boundary.

/// Bytes decoded as UTF-8 with each invalid sequence replaced by U+FFFD, as Python's
/// `bytes.decode("utf-8", "replace")`: both replace each maximal invalid subpart by one U+FFFD.
pub fn utf8(raw: &[u8]) -> String {
    String::from_utf8_lossy(raw).into_owned()
}

/// Bytes decoded as UTF-16 the way Python's "utf-16-le" (`le`) or "utf-16-be" codec does with errors replaced,
/// with no byte-order mark taken off: a lone low surrogate is one U+FFFD; a high surrogate followed by a unit
/// that is not a low one is one U+FFFD and the unit is read again; a high surrogate with less than one whole
/// unit after it is one U+FFFD for the rest of the bytes; and an odd byte at the end is one U+FFFD.
pub fn utf16(raw: &[u8], le: bool) -> String {
    let unit = |i: usize| -> u16 {
        if le {
            u16::from_le_bytes([raw[i], raw[i + 1]])
        } else {
            u16::from_be_bytes([raw[i], raw[i + 1]])
        }
    };
    let n = raw.len();
    let mut out = String::with_capacity(n / 2);
    let mut i = 0;
    while n - i >= 2 {
        let u = unit(i);
        i += 2;
        if !(0xD800..0xE000).contains(&u) {
            out.push(char::from_u32(u as u32).unwrap_or('\u{FFFD}'));
            continue;
        }
        if u >= 0xDC00 {
            out.push('\u{FFFD}'); // a low surrogate with no high one before it
            continue;
        }
        if n - i < 2 {
            out.push('\u{FFFD}'); // CPython's "unexpected end of data": one replacement for the rest
            return out;
        }
        let low = unit(i);
        if (0xDC00..0xE000).contains(&low) {
            i += 2;
            let c = 0x10000 + (((u as u32) - 0xD800) << 10) + ((low as u32) - 0xDC00);
            out.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
        } else {
            out.push('\u{FFFD}'); // the high surrogate alone; the next unit is read on its own
        }
    }
    if i < n {
        out.push('\u{FFFD}'); // CPython's "truncated data"
    }
    out
}

/// Bytes that start with a UTF-16 byte-order mark, decoded as Python's "utf-16" codec does: the mark says the
/// byte order and is taken off. None when there is no mark.
pub fn utf16_bom(raw: &[u8]) -> Option<String> {
    match raw.get(..2) {
        Some([0xff, 0xfe]) => Some(utf16(&raw[2..], true)),
        Some([0xfe, 0xff]) => Some(utf16(&raw[2..], false)),
        _ => None,
    }
}

/// Whether c ends a line for Python's str.splitlines.
fn line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// Python's `s.splitlines(True)`: each line with its own ending, a CR LF pair being one ending.
pub fn splitlines_keep(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !line_break(c) {
            continue;
        }
        let mut end = i + c.len_utf8();
        if c == '\r' && matches!(chars.peek(), Some((_, '\n'))) {
            chars.next();
            end += 1;
        }
        out.push(&s[start..end]);
        start = end;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Python's `s.splitlines()`: the lines without their endings.
pub fn splitlines(s: &str) -> Vec<&str> {
    splitlines_keep(s)
        .into_iter()
        .map(|line| {
            let line = line.strip_suffix("\r\n").unwrap_or(line);
            match line.chars().last() {
                Some(c) if line_break(c) => &line[..line.len() - c.len_utf8()],
                _ => line,
            }
        })
        .collect()
}

/// The byte offset `n` characters before `pos` in s, or 0: Python's `max(0, pos - n)` on character indices.
pub fn chars_back(s: &str, pos: usize, n: usize) -> usize {
    let mut at = pos;
    for _ in 0..n {
        match s[..at].chars().next_back() {
            Some(c) => at -= c.len_utf8(),
            None => break,
        }
    }
    at
}

/// The first `n` characters of s from byte offset `pos`: Python's `s[pos:pos + n]` on character indices.
pub fn chars_ahead(s: &str, pos: usize, n: usize) -> &str {
    let mut end = pos;
    for c in s[pos..].chars().take(n) {
        end += c.len_utf8();
    }
    &s[pos..end]
}

/// Python's `str.isalpha()` for one character: its general category is a letter (Lu, Ll, Lt, Lm or Lo), which
/// is `\p{L}`. Rust's char::is_alphabetic also takes marks and letter numbers, so it is not used.
pub fn is_alpha(c: char) -> bool {
    use std::sync::OnceLock;
    static LETTER: OnceLock<regex::Regex> = OnceLock::new();
    let re = LETTER.get_or_init(|| regex::Regex::new(r"\A\p{L}\z").expect("the letter class compiles"));
    let mut buf = [0u8; 4];
    re.is_match(c.encode_utf8(&mut buf))
}

/// s with each dotless i (U+0131) and dotted capital I (U+0130) read as an ASCII i. Python's case-insensitive
/// match takes both for an i (its _sre equivalence table and its one-character lowercase mapping), and Rust's
/// simple case folding takes neither; every other character Python's (?i) folds onto an ASCII letter (the
/// Kelvin sign onto k, the long s onto s) Rust folds the same way. Only a yes-or-no match is asked of the folded
/// text, so the change in its byte length never moves a reported position.
pub fn fold_i(s: &str) -> std::borrow::Cow<'_, str> {
    let dotted = |c: char| c == '\u{130}' || c == '\u{131}';
    if s.contains(dotted) {
        std::borrow::Cow::Owned(s.replace(dotted, "i"))
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitlines_splits_where_python_does() {
        let s = "a\nb\r\nc\rd\x0be\x0cf\x1cg\x1dh\x1ei\u{85}j\u{2028}k\u{2029}l";
        let lines = splitlines_keep(s);
        assert_eq!(lines.len(), 12);
        assert_eq!(lines.concat(), s);
        assert_eq!(lines[1], "b\r\n");
        assert_eq!(splitlines(s)[11], "l");
        assert_eq!(splitlines("x\r\n"), vec!["x"]);
        assert!(splitlines_keep("").is_empty());
        assert_eq!(splitlines_keep("\n\n"), vec!["\n", "\n"]);
    }

    #[test]
    fn utf16_replaces_as_python_does() {
        assert_eq!(utf16(b"a\x00b\x00", true), "ab");
        assert_eq!(utf16(b"a\x00b", true), "a\u{FFFD}"); // an odd byte at the end
        assert_eq!(utf16(b"\x00\xdc\x41\x00", true), "\u{FFFD}A"); // a lone low surrogate
        assert_eq!(utf16(b"\x00\xd8\x41\x00", true), "\u{FFFD}A"); // a high one before a plain unit
        assert_eq!(utf16(b"\x00\xd8\x41", true), "\u{FFFD}"); // a high one, then one byte: one replacement
        assert_eq!(utf16(b"\x3d\xd8\x00\xde", true), "\u{1F600}");
        assert_eq!(utf16_bom(b"\xfe\xff\x00a").as_deref(), Some("a"));
        assert_eq!(utf16_bom(b"a\x00"), None);
    }

    #[test]
    fn character_counting_helpers() {
        let s = "\u{e9}\u{e9}ab";
        assert_eq!(chars_back(s, s.len(), 3), 2);
        assert_eq!(chars_back(s, 2, 5), 0);
        assert_eq!(chars_ahead(s, 0, 1), "\u{e9}");
        assert!(is_alpha('\u{e9}') && is_alpha('\u{6f22}') && !is_alpha('\u{93e}') && !is_alpha('\u{2160}'));
        assert_eq!(fold_i("f\u{131}le"), "file");
    }
}
