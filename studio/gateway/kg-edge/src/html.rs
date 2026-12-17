use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read, Write};
use std::sync::OnceLock;

use flate2::bufread::GzDecoder;
use flate2::{Compression, GzBuilder};

use crate::config::{mount_name, BackendEntry};
use crate::crypto::sha256_hex;

pub const MAX_DECODED_HTML: usize = 8 * 1024 * 1024;
const PAGE_REWRITE: u32 = 3;

const COMPRESSIBLE_TYPES: &[&str] = &[
    "text/",
    "application/javascript",
    "application/x-javascript",
    "application/json",
    "application/xml",
    "image/svg+xml",
];

pub fn shim(base: &str) -> Vec<u8> {
    let base_json = serde_json::to_string(base).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        "<script>(function(){{var B={base_json};\
function fix(u){{return (typeof u==='string'&&u.charAt(0)==='/'\
&&u.substr(0,2)!=='//'&&u.indexOf(B+'/')!==0)?B+u:u;}}\
var of=window.fetch;window.fetch=function(u,o){{return of.call(window,fix(u),o);}};\
var ox=XMLHttpRequest.prototype.open;\
XMLHttpRequest.prototype.open=function(m,u){{var a=[].slice.call(arguments);\
a[1]=fix(u);return ox.apply(this,a);}};}})();</script>"
    )
    .into_bytes()
}

pub fn page_etag_mark() -> &'static str {
    static MARK: OnceLock<String> = OnceLock::new();
    MARK.get_or_init(|| {
        let mut msg = format!("{PAGE_REWRITE}\0").into_bytes();
        msg.extend_from_slice(&shim(""));
        let h = sha256_hex(&msg);
        format!("-gw{}", &h[..10])
    })
}

pub fn page_etag(etag: &str) -> String {
    let s = etag.trim();
    let (weak, rest) = if let Some(r) = s.strip_prefix("W/") {
        (true, r)
    } else {
        (false, s)
    };
    if let Some(inner) = rest.strip_prefix('"').and_then(|r| r.strip_suffix('"')) {
        if !inner.contains('"') {
            let mark = page_etag_mark();
            let opaque = inner.strip_suffix(mark).unwrap_or(inner);
            let _ = weak;
            return format!("W/\"{opaque}{mark}\"");
        }
    }
    etag.to_string()
}

struct EntityTagSpan {
    start: usize,
    end: usize,
    weak: bool,
    opaque: String,
}

fn find_entity_tags(input: &str) -> Vec<EntityTagSpan> {
    let bytes = input.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let weak = if bytes[i..].starts_with(b"W/\"") {
            i += 2;
            true
        } else {
            false
        };
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let q_start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'"' {
                let opaque = input[q_start..i].to_string();
                i += 1;
                out.push(EntityTagSpan {
                    start,
                    end: i,
                    weak,
                    opaque,
                });
                continue;
            }
        }
        i = start + 1;
    }
    out
}

pub fn backend_validators(headers: &mut Vec<(String, String)>, fetch_mode: &str) -> bool {
    let mark = page_etag_mark();
    if let Some(pos) = headers
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case("if-none-match"))
    {
        let val = headers[pos].1.clone();
        let tags = find_entity_tags(&val);
        if tags.iter().any(|t| t.opaque.ends_with(mark)) {
            let mut rebuilt = String::with_capacity(val.len());
            let mut cursor = 0;
            for t in &tags {
                rebuilt.push_str(&val[cursor..t.start]);
                if t.weak {
                    rebuilt.push_str("W/");
                }
                rebuilt.push('"');
                let stripped = t.opaque.strip_suffix(mark).unwrap_or(&t.opaque);
                rebuilt.push_str(stripped);
                rebuilt.push('"');
                cursor = t.end;
            }
            rebuilt.push_str(&val[cursor..]);
            headers[pos].1 = rebuilt;
            return true;
        }
        if !tags.is_empty() && fetch_mode.trim().eq_ignore_ascii_case("navigate") {
            headers.retain(|(k, _)| {
                !k.eq_ignore_ascii_case("if-none-match")
                    && !k.eq_ignore_ascii_case("if-modified-since")
            });
        }
    }
    false
}

pub fn header_tokens(values: &[&str]) -> HashSet<String> {
    let mut out = HashSet::new();
    for &value in values {
        let mut stripped = String::with_capacity(value.len());
        let bytes = value.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                stripped.push_str("\"\"");
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            } else {
                // `value` is valid Rust `&str` (ASCII or latin1-decoded UTF-8); push char.
                let ch = value[i..].chars().next().unwrap_or('\0');
                stripped.push(ch);
                i += ch.len_utf8();
            }
        }
        for item in stripped.split(',') {
            let tok = item
                .split_once('=')
                .map(|(a, _)| a)
                .unwrap_or(item)
                .trim()
                .to_ascii_lowercase();
            out.insert(tok);
        }
    }
    out
}

fn is_csp_inline_off(tok: &str) -> bool {
    if tok == "'strict-dynamic'" {
        return true;
    }
    let Some(inner) = tok.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) else {
        return false;
    };
    let rest = if let Some(r) = inner.strip_prefix("nonce-") {
        r
    } else if let Some(r) = inner.strip_prefix("sha256-") {
        r
    } else if let Some(r) = inner.strip_prefix("sha384-") {
        r
    } else if let Some(r) = inner.strip_prefix("sha512-") {
        r
    } else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let trimmed = if let Some(r) = rest.strip_suffix("==") {
        r
    } else if let Some(r) = rest.strip_suffix('=') {
        r
    } else {
        rest
    };
    !trimmed.is_empty()
        && trimmed
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' | b'_' | b'-'))
}

pub fn csp_forbids_inline_scripts(values: &[&str]) -> bool {
    for &value in values {
        for policy in value.split(',') {
            let mut directives: HashMap<String, Vec<String>> = HashMap::new();
            for part in policy.split(';') {
                let lower = part.to_ascii_lowercase();
                let mut tokens = lower.split_whitespace();
                let Some(first) = tokens.next() else {
                    continue;
                };
                directives
                    .entry(first.to_string())
                    .or_insert_with(|| tokens.map(|s| s.to_string()).collect());
            }
            for name in ["script-src-elem", "script-src", "default-src"] {
                if let Some(sources) = directives.get(name) {
                    if !sources.iter().any(|s| s == "'unsafe-inline'")
                        || sources.iter().any(|s| is_csp_inline_off(s))
                    {
                        return true;
                    }
                    break;
                }
            }
        }
    }
    false
}

pub fn is_compressible(content_type: &str) -> bool {
    let media_type = content_type
        .split_once(';')
        .map(|(a, _)| a)
        .unwrap_or(content_type)
        .trim()
        .to_ascii_lowercase();
    COMPRESSIBLE_TYPES
        .iter()
        .any(|prefix| media_type.starts_with(prefix))
}

pub fn accepts_gzip(accept_encoding: Option<&str>) -> bool {
    let Some(hdr) = accept_encoding else {
        return false;
    };
    let mut wildcard: Option<bool> = None;
    for item in hdr.split(',') {
        let mut bits = item.split(';').map(|s| s.trim());
        let coding = bits.next().unwrap_or("").to_ascii_lowercase();
        let mut quality: f64 = 1.0;
        for param in bits {
            if let Some((k, v)) = param.split_once('=') {
                if k.trim().eq_ignore_ascii_case("q") {
                    quality = v.trim().parse::<f64>().unwrap_or(0.0);
                }
            }
        }
        if coding == "gzip" {
            return quality > 0.0;
        }
        if coding == "*" {
            wildcard = Some(quality > 0.0);
        }
    }
    wildcard == Some(true)
}

/// A gzip page decoded, or None when it is not one gzip member or decodes to more than ``most`` bytes
/// (MAX_DECODED_HTML, but for a test's --test-limits).
pub fn gunzip_page(data: &[u8], most: usize) -> Option<Vec<u8>> {
    let mut dec = GzDecoder::new(Cursor::new(data));
    let mut out = Vec::new();
    let mut chunk = [0u8; 32 * 1024];
    loop {
        let n = dec.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        if out.len() + n > most {
            return None;
        }
        out.extend_from_slice(&chunk[..n]);
    }
    let cursor = dec.into_inner();
    if cursor.position() != data.len() as u64 {
        return None;
    }
    Some(out)
}

pub fn gzip_page(data: &[u8]) -> Vec<u8> {
    let mut enc = GzBuilder::new()
        .mtime(0)
        .write(Vec::with_capacity(data.len() / 2 + 32), Compression::new(6));
    let _ = enc.write_all(data);
    enc.finish().unwrap_or_default()
}

pub fn inject_shim(data: &[u8], base: &str) -> Vec<u8> {
    let s = shim(base);
    // Find ASCII case-insensitive `<head>` or leading BOM + whitespace + `<!doctype...>`.
    if let Some(pos) = find_ascii_ci(data, b"<head>") {
        let mut out = Vec::with_capacity(data.len() + s.len());
        out.extend_from_slice(&data[..pos + 6]);
        out.extend_from_slice(&s);
        out.extend_from_slice(&data[pos + 6..]);
        return out;
    }
    let at = leading_doctype_end(data);
    let mut out = Vec::with_capacity(data.len() + s.len());
    out.extend_from_slice(&data[..at]);
    out.extend_from_slice(&s);
    out.extend_from_slice(&data[at..]);
    out
}

fn find_ascii_ci(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w.eq_ignore_ascii_case(needle))
}

fn leading_doctype_end(data: &[u8]) -> usize {
    let mut i = 0;
    if data.starts_with(b"\xef\xbb\xbf") {
        i = 3;
    }
    while i < data.len() && data[i].is_ascii_whitespace() {
        i += 1;
    }
    if data.len() >= i + 9 && data[i..i + 9].eq_ignore_ascii_case(b"<!doctype") {
        if let Some(rel) = data[i + 9..].iter().position(|&b| b == b'>') {
            return i + 9 + rel + 1;
        }
    }
    0
}

pub fn mount_location(base: &str, location: &str) -> String {
    if !location.starts_with('/') || location.starts_with("//") {
        return location.to_string();
    }
    if location == base
        || location.starts_with(&format!("{base}/"))
        || location.starts_with(&format!("{base}?"))
        || location.starts_with(&format!("{base}#"))
    {
        return location.to_string();
    }
    format!("{base}{location}")
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn landing_html(backends: &[BackendEntry]) -> Vec<u8> {
    let mut cards = String::new();
    for entry in backends {
        let name = entry.name.as_str();
        let (mark, title, detail) = match name {
            "viewer" => (
                "ISA".to_string(),
                "SASS ISA Viewer".to_string(),
                "Browse, decode, assemble and search instruction schemas, variants, bit fields and PTX↔SASS evidence.".to_string(),
            ),
            "lineinfo" => (
                "CE".to_string(),
                "CUDA Explorer".to_string(),
                "Navigate source↔SASS attribution, live edits, lane waveforms, cross-version differences and correlation maps.".to_string(),
            ),
            _ => (
                name.chars().take(3).collect::<String>().to_uppercase(),
                name.to_string(),
                "Open the authenticated workspace.".to_string(),
            ),
        };
        let href = format!("{}/", html_escape(mount_name(name)));
        cards.push_str(&format!(
            "<article class=card><a href='{href}' aria-label='Open {t_esc}'>\
<span class=mark>{m_esc}</span>\
<span class=copy><strong>{t_esc}</strong>\
<small>{d_esc}</small>\
<span class=launch>Open workspace <b>→</b></span></span>\
</a></article>",
            t_esc = html_escape(&title),
            m_esc = html_escape(&mark),
            d_esc = html_escape(&detail),
        ));
    }
    format!(
        "<!doctype html><html lang=en><meta charset=utf-8>\
<meta name=viewport content='width=device-width,initial-scale=1'>\
<title>GPU inspection tools</title><style>\
:root{{color-scheme:dark;--bg:#080c12;--panel:#101722;--line:#253249;\
--fg:#dce8f7;--muted:#8499b5;--blue:#58a6ff;--green:#56d364}}\
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;background:\
radial-gradient(circle at 72% 0,#12315a55,transparent 42%),var(--bg);\
color:var(--fg);font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,\
Consolas,monospace}}main{{width:min(980px,calc(100% - 36px));margin:auto;\
padding:clamp(54px,10vh,110px) 0}}.status{{display:inline-flex;\
align-items:center;gap:8px;color:#9db0c8;font-size:11px;text-transform:\
uppercase;letter-spacing:.1em}}.status i{{width:8px;height:8px;border-radius:\
50%;background:var(--green);box-shadow:0 0 14px #56d364}}.hero{{max-width:\
720px;margin-bottom:38px}}h1{{margin:14px 0 5px;font:800 clamp(42px,7vw,\
72px)/1 system-ui,sans-serif;letter-spacing:-.05em}}p{{margin:0;color:\
var(--muted);font:16px/1.6 system-ui,sans-serif}}.grid{{display:grid;\
grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));\
gap:16px}}.card{{border:1px solid var(--line);border-radius:14px;\
background:linear-gradient(145deg,#141c29dd,#0d131ddd);overflow:hidden;\
box-shadow:0 18px 55px #0006;transition:.18s transform,.18s border-color}}\
.card:hover{{transform:translateY(-3px);border-color:#4d6f9c}}.card a{{\
display:grid;grid-template-columns:58px 1fr;gap:17px;padding:24px;\
color:inherit;text-decoration:none}}.mark{{display:grid;place-items:center;\
height:58px;border:1px solid #36577f;border-radius:12px;background:\
#102947;color:#8bc6ff;font-weight:900;letter-spacing:.08em}}.copy{{display:\
grid;gap:8px}}.copy strong{{font:700 20px system-ui,sans-serif}}.copy small{{\
min-height:66px;color:var(--muted);font:13px/1.55 system-ui,sans-serif}}\
.launch{{color:var(--blue);font-size:11px;text-transform:uppercase;\
letter-spacing:.07em}}.launch b{{font-size:16px}}footer{{margin-top:28px;\
padding-top:18px;border-top:1px solid #1b2637;color:#63758d;font-size:\
10px}}@media(max-width:520px){{.card a{{grid-template-columns:1fr}}.mark{{\
width:58px}}.copy small{{min-height:0}}}}</style><body><main>\
<header class=hero><span class=status><i></i>gateway online · \
authenticated TLS</span><h1>tools</h1><p>Low-level GPU inspection, \
live kernel analysis and cross-version debugging from one workspace.\
</p></header><section class=grid aria-label='Available tools'>{cards}</section>\
<footer>Loopback backends remain isolated behind this \
authenticated gateway.</footer></main></body></html>"
    )
    .into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gunzip_single_member_only() {
        let page = b"<!doctype html><head></head>hello";
        let gz1 = gzip_page(page);
        assert_eq!(gunzip_page(&gz1, MAX_DECODED_HTML).as_deref(), Some(page.as_slice()));

        let mut two = gz1.clone();
        two.extend_from_slice(&gz1);
        assert_eq!(gunzip_page(&two, MAX_DECODED_HTML), None);

        let mut trailing = gz1.clone();
        trailing.push(0);
        assert_eq!(gunzip_page(&trailing, MAX_DECODED_HTML), None);
    }

    #[test]
    fn test_csp3() {
        assert!(!csp_forbids_inline_scripts(&[]));
        assert!(csp_forbids_inline_scripts(&["default-src 'self'"]));
        assert!(!csp_forbids_inline_scripts(&[
            "default-src 'self'; script-src 'unsafe-inline'"
        ]));
        assert!(csp_forbids_inline_scripts(&[
            "script-src 'unsafe-inline' 'nonce-abc123'"
        ]));
        assert!(!csp_forbids_inline_scripts(&[
            "script-src 'unsafe-inline' 'nonce-bad!'"
        ]));
        assert!(csp_forbids_inline_scripts(&[
            "script-src 'unsafe-inline' 'strict-dynamic'"
        ]));
    }
}
