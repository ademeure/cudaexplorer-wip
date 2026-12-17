use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use percent_encoding::{percent_decode_str, utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};

use crate::config::{
    is_old_mount_name, mount_name, unmount_name, Config, ACCEPT_WAIT, CHALLENGE_PATH, CLIENT_IP_HEADER,
    GATE_TTL, JOIN_FAIL_LIMIT, JOIN_MAX_BODY, JOIN_PATH, LOGIN_PATH, LOGOUT_PATH, MAX_REQUEST_BODY,
    PERSON_BODY_BYTES_PER_S, TEMPORARY_PATH, VISITOR_BUILD_MAX_BODY, VISITOR_MAX_BODY,
    VISITOR_PACKED_MAX_BODY, VISITOR_PASS_WAIT,
};
use crate::crypto::{basic_credentials, const_time_eq, sha256_hex};
use crate::html::landing_html;
use crate::http1::{length_value, BodyReadErr, HttpConn, ParsedRequest};
use crate::state::{AccountGuard, AccountTurn, Basic, GatewayState};
use crate::upstream::{ask_gate, proxy_request, ProxyOutcome};

const MAX_DECODES: usize = 4;
const LINE_PATH: &str = "/lineinfo/_kg/line";
const VISITOR_BASES: [&str; 3] = ["/lineinfo/", "/isa/", "/viewer/"];
const VISITOR_BUILD_PATHS: [&str; 3] = [
    "/lineinfo/api/guest_build",
    "/lineinfo/api/sass_pane",
    "/lineinfo/api/sass_pipes",
];
// the two of them whose body may come gzipped, up to VISITOR_PACKED_MAX_BODY (proxy.py _VISITOR_PACKED_PATHS)
const VISITOR_PACKED_PATHS: [&str; 2] = ["/lineinfo/api/guest_build", "/lineinfo/api/sass_pane"];

// Matches Python's `urllib.parse.quote(s, safe='/')`: unreserved chars + '/'.
const QUOTE_SAFE_SLASH: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~')
    .remove(b'/');

fn is_known_method(m: &str) -> bool {
    matches!(
        m,
        "GET" | "POST" | "HEAD" | "OPTIONS" | "PUT" | "PATCH" | "DELETE"
    )
}

fn is_printable_ascii(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, 0x21..=0x7e))
}

/// Replicates `urllib.parse.urlsplit(raw)` for request targets, returning `(path, query)`.
pub fn split_target(raw: &str) -> (&str, &str) {
    let before_frag = raw.split('#').next().unwrap_or(raw);
    let (before_query, query) = match before_frag.split_once('?') {
        Some((a, q)) => (a, q),
        None => (before_frag, ""),
    };
    let path = if let Some(rest) = before_query.strip_prefix("//") {
        match rest.find('/') {
            Some(idx) => &rest[idx..],
            None => "",
        }
    } else if let Some(scheme_end) = find_scheme_prefix(before_query) {
        let after_slashes = &before_query[scheme_end + 3..];
        match after_slashes.find('/') {
            Some(idx) => &after_slashes[idx..],
            None => "",
        }
    } else {
        before_query
    };
    (path, query)
}

fn find_scheme_prefix(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return None;
    }
    let mut i = 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b':' {
            if s[i..].starts_with("://") {
                return Some(i);
            }
            return None;
        }
        if !matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'-' | b'.') {
            return None;
        }
        i += 1;
    }
    None
}

fn prefix_ok(cfg: &Config, path: &str) -> bool {
    if cfg.prefix.is_empty() || !path.starts_with('/') {
        return false;
    }
    let seg = path.split('?').next().unwrap_or(path);
    let first = seg[1..].split('/').next().unwrap_or("");
    const_time_eq(first.as_bytes(), cfg.prefix.as_bytes())
}

fn authed(state: &Arc<GatewayState>, conn: &mut HttpConn, req: &ParsedRequest) -> bool {
    basic(state, conn, req) == Basic::Right
}

/// What the request's Basic login comes to, decided once per request, because deciding counts the try
/// (GatewayState::basic_try), for a client address the gateway counts (client_address): a loopback forwarder gives
/// all its clients its own address, so their tries are compared and never counted, and the forwarder is where they
/// are limited, unless GW_TRUSTED_PROXY names it, and then each try counts at the visitor's address it names. The hold
/// is decided from the username's hash, the address and the counts, before the password is compared and whatever it
/// is, and a held try is never compared, so the 429 it gets (basic_held) says nothing about the password. A wrong
/// password that repeats the one its address last got wrong on the name counts once (BasicTries::decide). proxy.py's
/// Handler._basic is the same, but proxy.py refuses to start with GW_TRUSTED_PROXY set.
fn basic(state: &Arc<GatewayState>, conn: &mut HttpConn, req: &ParsedRequest) -> Basic {
    if let Some(said) = conn.basic {
        return said;
    }
    let said = decide_basic(state, &conn.client_ip, conn.client_counted, req);
    conn.basic = Some(said);
    said
}

fn decide_basic(state: &Arc<GatewayState>, addr: &str, counted: bool, req: &ParsedRequest) -> Basic {
    let Some((user, pass)) = req.header_first("Authorization").and_then(basic_credentials) else {
        return Basic::None;
    };
    let right_login = || {
        let user_ok = const_time_eq(user.as_bytes(), state.cfg.user.as_bytes());
        let pass_ok = const_time_eq(pass.as_bytes(), state.cfg.pass.as_bytes());
        user_ok && pass_ok
    };
    if !counted {
        return if right_login() { Basic::Right } else { Basic::Wrong };
    }
    let name_hash = sha256_hex(user.as_bytes());
    let name = &name_hash[..32]; // so no table holds what was typed as a username
    let said = state.basic_try(name, addr, &pass, right_login);
    match said {
        Basic::Held(_) => state.log_basic(true),
        Basic::Wrong => state.log_basic(false),
        Basic::Right | Basic::None => {}
    }
    said
}

/// The 429 for a held Basic login (basic), in place of the 401 or the sign-in redirect that a request with no login
/// gets, and whether it was sent. It carries no challenge, so no browser prompt loops on it (proxy.py
/// Handler._basic_held).
async fn basic_held(conn: &mut HttpConn, method: &str) -> bool {
    let Some(Basic::Held(seconds)) = conn.basic else {
        return false;
    };
    conn.close_connection = true;
    let body = format!(
        "Too many wrong logins from here. Try again in {seconds} second{}.\n",
        if seconds == 1 { "" } else { "s" }
    );
    let hdrs = [
        ("Content-Type".to_string(), "text/plain; charset=utf-8".to_string()),
        ("Retry-After".to_string(), seconds.to_string()),
        ("Cache-Control".to_string(), "no-store".to_string()),
    ];
    let _ = conn.send_response(429, method, &hdrs, body.as_bytes(), None).await;
    true
}

/// The KernelBox bundle path's shape (proxy.py's _PUBLIC_BUNDLE), whatever the token: `/lineinfo` then, with or
/// without a second `/lineinfo` (a door's), `/kbox/bundle/<64 hex>/<64 hex>.tar.gz` or
/// `/kbox/script/<64 hex>/<64 hex>/kbox_install.py`. Returns the path after the first `/lineinfo`, whether it has
/// the door's segment, and the token.
fn bundle_shape(rest: &str) -> Option<(&str, bool, &str)> {
    let after_lineinfo = rest.strip_prefix("/lineinfo")?;
    let (has_door_seg, after_kbox) = if let Some(s) = after_lineinfo.strip_prefix("/lineinfo/kbox/") {
        (true, s)
    } else if let Some(s) = after_lineinfo.strip_prefix("/kbox/") {
        (false, s)
    } else {
        return None;
    };
    let tok = if let Some(b) = after_kbox.strip_prefix("bundle/") {
        let (tok, rest2) = b.split_once('/')?;
        let sha = rest2.strip_suffix(".tar.gz")?;
        if !is_hex64(tok) || !is_hex64(sha) {
            return None;
        }
        tok
    } else if let Some(s) = after_kbox.strip_prefix("script/") {
        let (tok, rest2) = s.split_once('/')?;
        let (sha, tail) = rest2.split_once('/')?;
        if tail != "kbox_install.py" || !is_hex64(tok) || !is_hex64(sha) {
            return None;
        }
        tok
    } else {
        return None;
    };
    Some((after_lineinfo, has_door_seg, tok))
}

/// The lineinfo backend path of a bundle or install script request with the right token, for this gateway's kind
/// of lineinfo app, else None. Without a token file no path passes.
fn public_bundle<'a>(cfg: &Config, rest: &'a str) -> Option<&'a str> {
    let (after_lineinfo, has_door_seg, tok) = bundle_shape(rest)?;
    if cfg.bundle_token.is_empty() || has_door_seg != cfg.lineinfo_door {
        return None;
    }
    const_time_eq(tok.as_bytes(), cfg.bundle_token.as_bytes()).then_some(after_lineinfo)
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn canonical_path(raw: &str) -> Option<String> {
    let mut p = raw
        .split('#')
        .next()
        .unwrap_or(raw)
        .split('?')
        .next()
        .unwrap_or(raw)
        .to_string();
    let mut converged = false;
    for _ in 0..MAX_DECODES {
        let decoded = percent_decode_str(&p).decode_utf8().ok()?.into_owned();
        if decoded == p {
            converged = true;
            break;
        }
        p = decoded;
    }
    if !converged {
        return None;
    }
    Some(posix_normpath(p.trim_start_matches('/')))
}

fn posix_normpath(stripped: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    for seg in stripped.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            s => stack.push(s),
        }
    }
    if stack.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", stack.join("/"))
    }
}

fn mcp_blocked(cfg: &Config, app: &str, backend_path: &str) -> bool {
    if app != "lineinfo" || !(cfg.lineinfo_door || cfg.lineinfo_public) {
        return false;
    }
    let Some(path) = canonical_path(backend_path) else {
        return true;
    };
    if cfg.lineinfo_door {
        path == "/mcp" || path == "/lineinfo/mcp"
    } else {
        path == "/mcp"
    }
}

fn door_path(rest: &str, query: &str, visitor: bool) -> Option<String> {
    let mut path = if rest == "/lineinfo" || rest == "/lineinfo/" {
        "/".to_string()
    } else if let Some(sub) = rest.strip_prefix("/lineinfo") {
        if !sub.starts_with('/') {
            return None;
        }
        if sub.contains("//")
            || sub.split('/').any(|seg| seg == "." || seg == "..")
            || contains_encoded_dot_or_slash(sub)
            || (visitor
                && (!VISITOR_BASES.iter().any(|b| sub.starts_with(b))
                    || sub.starts_with("/lineinfo/kbox/")))
        {
            return None;
        }
        sub.to_string()
    } else {
        return None;
    };
    if !query.is_empty() {
        path.push('?');
        path.push_str(query);
    }
    if is_printable_ascii(&path) {
        Some(path)
    } else {
        None
    }
}

fn contains_encoded_dot_or_slash(s: &str) -> bool {
    let b = s.as_bytes();
    for i in 0..b.len().saturating_sub(2) {
        if b[i] == b'%' {
            let pair = [b[i + 1].to_ascii_lowercase(), b[i + 2].to_ascii_lowercase()];
            if matches!(&pair, b"2e" | b"2f" | b"5c") {
                return true;
            }
        }
    }
    false
}

fn has_kg_session_cookie(cookie_hdr: &str) -> bool {
    cookie_hdr
        .split(';')
        .any(|part| part.trim_start().starts_with("kg_session="))
}

/// The value of cookie `name` in one Cookie header, found as proxy.py's _cookie_value and the door find it: the first
/// part of that name, and "" when that part is the bare name with no `=`.
fn cookie_value<'a>(header: &'a str, name: &str) -> Option<&'a str> {
    header.split(';').map(str::trim).find_map(|part| {
        let (k, v) = part.split_once('=').unwrap_or((part, ""));
        (k == name).then_some(v)
    })
}

fn is_valid_gate_account(named: &str) -> bool {
    if named == "owner" {
        return true;
    }
    let Some(rest) = named.strip_prefix("guest-p") else {
        return false;
    };
    rest.len() == 12
        && rest
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'2'..=b'7'))
}

async fn blank(conn: &mut HttpConn, method: &str, code: u16) {
    let hdrs = [("Cache-Control".to_string(), "no-store".to_string())];
    if conn.send_response(code, method, &hdrs, b"", None).await.is_err() {
        conn.close_connection = true;
    }
}

async fn reject(conn: &mut HttpConn, method: &str, code: u16) {
    conn.close_connection = true;
    blank(conn, method, code).await;
}

fn answer_without_body(conn: &mut HttpConn, req: &ParsedRequest) {
    if req.has_unread_body() {
        conn.close_connection = true;
    }
}

async fn need_auth(conn: &mut HttpConn, method: &str) {
    if basic_held(conn, method).await {
        return;
    }
    conn.close_connection = true;
    let hdrs = [
        (
            "WWW-Authenticate".to_string(),
            "Basic realm=\"tools\"".to_string(),
        ),
        ("Cache-Control".to_string(), "no-store".to_string()),
    ];
    if conn.send_response(401, method, &hdrs, b"", None).await.is_err() {
        conn.close_connection = true;
    }
}

// As in proxy.py _guest_fallback, the queue's page, poll and press are the only exceptions under /_kg/.
fn guest_fallback(rest: &str, page: bool) -> bool {
    if rest == LINE_PATH {
        return true;
    }
    if !page {
        return false;
    }
    let Some(path) = canonical_path(rest.strip_prefix("/lineinfo").unwrap_or(rest)) else {
        return false;
    };
    let mut parts = path.trim_start_matches('/').split('/');
    let first = match parts.next() {
        Some("lineinfo" | "isa") => parts.next(),
        part => part,
    };
    !matches!(
        first,
        Some("_kg" | "account" | "owner" | "admin" | "console" | "api" | "data" | "mcp" | "kbox")
    )
}

/// The mounted sign-in page with the door's own path and query as the way back.
pub(crate) fn login_location(prefix: &str, back: &str) -> String {
    let encoded_next = utf8_percent_encode(back, QUOTE_SAFE_SLASH);
    format!("/{prefix}{LOGIN_PATH}?next={encoded_next}")
}

async fn no_login(
    conn: &mut HttpConn,
    state: &GatewayState,
    req: &ParsedRequest,
    rest: &str,
    query: &str,
    check_preview: bool,
) {
    if basic_held(conn, &req.method).await {
        return;
    }
    let cfg = &state.cfg;
    let in_door_scope = cfg.lineinfo_door
        && cfg.has_backend("lineinfo")
        && (rest.is_empty()
            || rest == "/"
            || rest.trim_start_matches('/').split('/').next() == Some("lineinfo"));
    if !in_door_scope {
        need_auth(conn, &req.method).await;
        return;
    }
    conn.close_connection = true;
    let accept = req.header_first("Accept").unwrap_or("");
    let page = (req.method == "GET" || req.method == "HEAD") && accept.contains("text/html");
    // Only a visitor refused before the preview gate needs a check. A public door admits the empty cookie.
    let host = req.header_first("Host").unwrap_or("");
    let guest = check_preview
        && guest_fallback(rest, page)
        && preview_admits(state, "", host, &conn.client_ip, conn.client_counted).await;
    if page {
        let loc = if guest {
            format!("/{}/lineinfo/", cfg.prefix)
        } else {
            let mut back = rest.strip_prefix("/lineinfo").filter(|s| !s.is_empty()).unwrap_or("/").to_owned();
            if !query.is_empty() {
                back.push('?');
                back.push_str(query);
            }
            login_location(&cfg.prefix, &back)
        };
        let hdrs = [
            ("Location".to_string(), loc),
            ("Cache-Control".to_string(), "no-store".to_string()),
        ];
        if conn
            .send_response(302, &req.method, &hdrs, b"", None)
            .await
            .is_err()
        {
            conn.close_connection = true;
        }
        return;
    }
    if guest {
        // An expired queue poll or press gets the same mark as the door's own 401.
        let hdrs = [
            ("X-KG-Preview".to_string(), "1".to_string()),
            ("Cache-Control".to_string(), "no-store".to_string()),
        ];
        let _ = conn.send_response(401, &req.method, &hdrs, b"", None).await;
    } else {
        blank(conn, &req.method, 401).await;
    }
}

async fn gate_unanswered(conn: &mut HttpConn, req: &ParsedRequest) {
    try_again_soon(conn, req, b"The studio did not answer in time. Try again in a moment.\n").await;
}

/// A 503 that says to come back in two seconds, with `body` in plain text. Whether the web UI asks again depends on the
/// operation: a build reports the server unreachable (livebuild.js), and a linked GPU's answer part is sent once more
/// (kboxlink.js), as README.md says (proxy.py Handler._try_again_soon).
async fn try_again_soon(conn: &mut HttpConn, req: &ParsedRequest, body: &[u8]) {
    answer_without_body(conn, req);
    let hdrs = [
        (
            "Content-Type".to_string(),
            "text/plain; charset=utf-8".to_string(),
        ),
        ("Retry-After".to_string(), "2".to_string()),
        ("Cache-Control".to_string(), "no-store".to_string()),
    ];
    if conn
        .send_response(503, &req.method, &hdrs, body, None)
        .await
        .is_err()
    {
        conn.close_connection = true;
    }
}

/// One of `account`'s places for a person's request (GatewayState::account_turn). When its requests hold them all,
/// the request waits up to ACCEPT_WAIT for one to come back, as a new connection past an address's cap waits
/// (accept.rs admit), and gets None if none does in time, or at once when account_waiters_max of them wait already.
async fn account_place(state: &Arc<GatewayState>, account: &str) -> Option<AccountGuard> {
    let deadline = tokio::time::Instant::now() + ACCEPT_WAIT;
    let mut waiter = match state.account_turn(account, deadline) {
        AccountTurn::Place(place) => return Some(place),
        AccountTurn::Wait(waiter) => waiter,
        AccountTurn::Full => return None,
    };
    loop {
        // made before the try, so a place given back after it still wakes this wait
        let freed = state.account_freed.notified();
        // the take reads the clock under the account lock, so a place given back after the deadline is never taken
        if let Some(place) = waiter.try_take() {
            return Some(place);
        }
        // the take says None for a full account and for a passed deadline alike, and timeout_at answers a wake that is
        // ready at once even after the deadline, so the loop ends here once the deadline has passed
        if tokio::time::Instant::now() >= deadline {
            return None;
        }
        if tokio::time::timeout_at(deadline, freed).await.is_err() {
            return None;
        }
    }
}

async fn visit_counted(state: &GatewayState, conn: &mut HttpConn, method: &str) -> bool {
    if conn.client_counted && state.take_visit(&conn.client_ip).is_none() {
        visits_spent(conn, method).await;
        return false;
    }
    true
}

/// The 429 for an address that has made all its visitor requests in this window.
async fn visits_spent(conn: &mut HttpConn, method: &str) {
    conn.close_connection = true;
    let hdrs = [
        ("Retry-After".to_string(), "60".to_string()),
        ("Cache-Control".to_string(), "no-store".to_string()),
    ];
    let _ = conn.send_response(429, method, &hdrs, b"", None).await;
}

/// The count a gate call about a session was paid with, for the address and in the window that started then: one
/// of its gate calls, or past those one of its visitor requests. It is given back when the call confirms a
/// person or finds the door down.
#[derive(Clone, Copy)]
enum PaidWith<'a> {
    GateCall(&'a str, Instant),
    Visit(&'a str, Instant),
}

fn give_back(state: &GatewayState, paid: Option<PaidWith>) {
    match paid {
        Some(PaidWith::GateCall(addr, window)) => state.give_back_gate_ask(addr, window),
        Some(PaidWith::Visit(addr, window)) => state.give_back_visit(addr, window),
        None => {}
    }
}

async fn person_session(
    state: &GatewayState,
    cookie: &str,
    host_header: &str,
    paid: Option<PaidWith<'_>>,
) -> Option<String> {
    if let Some(account) = state.gate_cached(cookie) {
        give_back(state, paid);
        return Some(account);
    }
    let Some(entry) = state.cfg.backend("lineinfo") else {
        return None;
    };
    // at most gate_asking_max calls wait on the door at once (README.md); past them the request gets the 503 of a door
    // that did not answer, and its address gets back the call it did not make
    let Ok(_asking) = state.gate_asking.try_acquire() else {
        give_back(state, paid);
        return None;
    };
    let asked = Instant::now();
    let (status, _, refused, named) = ask_gate(&entry.host, entry.port, cookie, host_header).await;
    if status == Some(204) || refused {
        give_back(state, paid);
    }
    let code = status?;
    if code >= 500 {
        return None;
    }
    if code != 204 {
        return Some(String::new());
    }
    let session = cookie_value(cookie, "kg_session").unwrap_or("");
    let account = if is_valid_gate_account(&named) {
        named
    } else {
        format!("cookie:{}", sha256_hex(session.as_bytes()))
    };
    state.gate_store(cookie, asked + GATE_TTL, account.clone());
    Some(account)
}

/// How long the body of a request let in by a person's cookie may take to arrive, in all: the visitor's allowance and
/// one second for each PERSON_BODY_BYTES_PER_S it declares, about 4 and a half minutes at the 8 MiB most (README.md),
/// so one account cannot hold connections by sending bodies slowly. Each read still waits at most IDLE_TIMEOUT
/// (http1.rs read_exact_body). A Basic request's body has no such deadline, only ACTIVE_TIMEOUT for each read.
fn person_body_time(cfg: &Config, len: usize) -> Duration {
    cfg.limits.visitor_body + Duration::from_secs_f64(len as f64 / PERSON_BODY_BYTES_PER_S as f64)
}

async fn preview_admits(
    state: &GatewayState,
    value: &str,
    host_header: &str,
    addr: &str,
    counted: bool,
) -> bool {
    let (fresh, lately) = state.preview_lookup(value);
    if let Some(ok) = fresh {
        return ok;
    }
    let Ok(_permit) = state.preview_asking.try_acquire() else {
        return lately;
    };
    let charged = if counted {
        let Some(window) = state.take_preview_ask(addr) else {
            return false;
        };
        Some(window)
    } else {
        None
    };
    let Some(entry) = state.cfg.backend("lineinfo") else {
        return false;
    };
    let asked = Instant::now();
    let cookie = if value.is_empty() {
        String::new()
    } else {
        format!("{}={value}", crate::config::PREVIEW_COOKIE)
    };
    let (status, said, _, _) = ask_gate(&entry.host, entry.port, &cookie, host_header).await;
    if status.is_none() {
        return false;
    }
    let ok = said == "1";
    if let (true, Some(window)) = (ok, charged) {
        state.give_back_preview_ask(addr, window);
    }
    state.preview_store(value, asked, ok);
    ok
}

/// The address a request counts at, and whether it is counted. For a peer that GW_TRUSTED_PROXY names, it is the
/// visitor's address in the request's one X-KG-Client-IP field, canonical (::ffff:a.b.c.d is a.b.c.d) and always
/// counted, a loopback one too, because that proxy is the forwarder; no such field, two of them, or a value that is
/// not one address gives None, a 400. For any other peer it is the peer's own address, counted unless the peer is a
/// loopback forwarder (Config::counted_addr). Decided for each request, since a proxy sends several visitors'
/// requests on one connection; the connection caps at accept stay on the peer (accept.rs).
fn client_address(cfg: &Config, peer: IpAddr, req: &ParsedRequest) -> Option<(String, bool)> {
    if !cfg.trusted_proxies.contains(&peer) {
        let ip = peer.to_string();
        let counted = cfg.counted_addr(&ip);
        return Some((ip, counted));
    }
    let named = req.headers_all(CLIENT_IP_HEADER);
    let [value] = named.as_slice() else {
        return None;
    };
    let visitor: IpAddr = value.trim_matches(|c: char| c == ' ' || c == '\t').parse().ok()?;
    Some((visitor.to_canonical().to_string(), true))
}

pub async fn route_request(state: &Arc<GatewayState>, conn: &mut HttpConn, req: &ParsedRequest) {
    // the seat this connection kept for a visitor goes back before anything else, the 400 below included
    conn.seated_since = None;
    if let Some(seat) = conn.seat.take() {
        if seat.since().elapsed() >= state.cfg.limits.visitor_seat_age {
            conn.close_connection = true;
        }
        conn.seated_since = Some(seat.since());
        drop(seat);
    }
    // who the request counts as, decided afresh for each request (client_address); a trusted proxy's request that
    // names no single visitor is refused before anything is counted
    let Some((client_ip, client_counted)) = client_address(&state.cfg, conn.peer, req) else {
        reject(conn, &req.method, 400).await;
        return;
    };
    conn.client_ip = client_ip;
    conn.client_counted = client_counted;

    let (path, query) = split_target(&req.target);

    if !is_known_method(&req.method) {
        conn.close_connection = true;
        if !prefix_ok(&state.cfg, path) {
            blank(conn, &req.method, 404).await;
            return;
        }
        if !authed(state, conn, req) {
            need_auth(conn, &req.method).await;
            return;
        }
        let body = format!("Unsupported method ('{}')\n", req.method).into_bytes();
        let hdrs = [("Content-Type".to_string(), "text/plain; charset=utf-8".to_string())];
        let _ = conn.send_response(501, &req.method, &hdrs, &body, None).await;
        return;
    }

    if path == "/" || path.is_empty() {
        if req.method == "GET" || req.method == "HEAD" {
            answer_without_body(conn, req);
            blank(conn, &req.method, 200).await;
        } else {
            reject(conn, &req.method, 404).await;
        }
        return;
    }

    if !prefix_ok(&state.cfg, path) {
        reject(conn, &req.method, 404).await;
        return;
    }

    let rest = &path[1 + state.cfg.prefix.len()..];

    if let Some(public_path) = public_bundle(&state.cfg, rest) {
        if req.method == "GET"
            && query.is_empty()
            && !req.target.contains('?')
            && !req.target.contains('#')
            && state.cfg.has_backend("lineinfo")
            && req.header_first("Content-Length").is_none()
            && req.header_first("Transfer-Encoding").is_none()
            && !authed(state, conn, req)
        {
            let base = format!("/{}/{}", state.cfg.prefix, mount_name("lineinfo"));
            if matches!(
                proxy_request(
                    &state.cfg,
                    conn,
                    req,
                    &req.method,
                    "lineinfo",
                    public_path,
                    &base,
                    false,
                    true,
                    None,
                )
                .await,
                ProxyOutcome::BundleDenied
            ) {
                no_login(conn, state, req, rest, query, false).await;
            }
            return;
        }
    }

    let door = state.cfg.lineinfo_door && state.cfg.has_backend("lineinfo");
    let game_script = rest == CHALLENGE_PATH && matches!(req.method.as_str(), "GET" | "HEAD");
    if door && (rest == JOIN_PATH || rest == LOGIN_PATH || game_script) {
        handle_join(state, conn, req, rest, query, &rest["/lineinfo".len()..]).await;
        return;
    }
    if door
        && req.method == "POST"
        && (rest == LOGOUT_PATH
            || rest == CHALLENGE_PATH
            || (rest == TEMPORARY_PATH && state.cfg.lineinfo_preview))
    {
        handle_ungated_post(state, conn, req, query, &rest["/lineinfo".len()..]).await;
        return;
    }

    let mut person: Option<String> = None; // the account the gate confirmed a person's cookie as
    let mut counted = false; // already counted with its address's visitor requests
    if !authed(state, conn, req) {
        let cookies = req.headers_all("Cookie");
        let in_scope = rest.is_empty()
            || rest == "/"
            || rest.trim_start_matches('/').split('/').next() == Some("lineinfo");
        let visitor = door && in_scope && state.cfg.lineinfo_preview;

        let mut sess_account: Option<String> = Some(String::new());
        if door && in_scope && cookies.len() == 1 && has_kg_session_cookie(cookies[0]) {
            let host = req.header_first("Host").unwrap_or("");
            let addr = conn.client_ip.clone();
            if !visitor {
                sess_account = person_session(state, cookies[0], host, None).await;
            } else if let Some(acc) = state.gate_cached(cookies[0]) {
                sess_account = Some(acc);
            } else if !conn.client_counted {
                sess_account = person_session(state, cookies[0], host, None).await;
            } else if let Some(window) = state.take_gate_ask(&addr) {
                sess_account =
                    person_session(state, cookies[0], host, Some(PaidWith::GateCall(&addr, window))).await;
            } else if let Some(window) = state.take_visit(&addr) {
                // past its gate calls an address pays for each with one of its visitor requests: a made-up
                // cookie costs what a visitor's request costs and goes the visitor's way, and a real person is
                // still asked about, confirmed and given it back
                sess_account = person_session(state, cookies[0], host, Some(PaidWith::Visit(&addr, window))).await;
                counted = true;
            } else {
                visits_spent(conn, &req.method).await; // its visitor requests are spent too
                return;
            }
        }

        let Some(acc) = sess_account else {
            gate_unanswered(conn, req).await;
            return;
        };
        if acc.is_empty() {
            if visitor {
                handle_visitor(state, conn, req, rest, query, counted).await;
            } else {
                no_login(conn, state, req, rest, query, false).await;
            }
            return;
        }
        person = Some(acc);
    }

    // From here a request without Basic is a person's, and its cookie stands in for Basic.
    let by_cookie = person.is_some();
    // A person's request holds one of its account's places until it is handled, waiting up to ACCEPT_WAIT for one
    // unless too many wait already (account_place). One that gets none gets a 503 to come back shortly, with its body
    // unread.
    let _account_place = match &person {
        Some(account) => match account_place(state, account).await {
            Some(place) => Some(place),
            None => {
                try_again_soon(conn, req, b"This account has too many requests in progress. Try again in a moment.\n")
                    .await;
                return;
            }
        },
        None => None,
    };

    if rest.is_empty() || rest == "/" {
        if req.method != "GET" && req.method != "HEAD" {
            reject(conn, &req.method, 405).await;
            return;
        }
        answer_without_body(conn, req);
        if by_cookie {
            let hdrs = [
                ("Location".to_string(), format!("/{}/lineinfo/", state.cfg.prefix)),
                ("Cache-Control".to_string(), "no-store".to_string()),
            ];
            if conn
                .send_response(302, &req.method, &hdrs, b"", None)
                .await
                .is_err()
            {
                conn.close_connection = true;
            }
            return;
        }
        let data = landing_html(&state.cfg.backends);
        let hdrs = [
            ("Content-Type".to_string(), "text/html; charset=utf-8".to_string()),
            ("Cache-Control".to_string(), "no-store".to_string()),
        ];
        if conn
            .send_response(200, &req.method, &hdrs, &data, None)
            .await
            .is_err()
        {
            conn.close_connection = true;
        }
        return;
    }

    let trimmed = rest.trim_start_matches('/');
    let (seg0, seg_tail) = match trimmed.split_once('/') {
        Some((a, b)) => (a, Some(b)),
        None => (trimmed, None),
    };

    if is_old_mount_name(seg0) && state.cfg.has_backend(seg0) {
        handle_moved(state, conn, req, seg0, seg_tail, query).await;
        return;
    }

    let app = unmount_name(seg0);
    if !state.cfg.has_backend(app) {
        reject(conn, &req.method, 404).await;
        return;
    }

    if seg_tail.is_none() && !rest.ends_with('/') {
        answer_without_body(conn, req);
        let mut loc = format!("{path}/");
        if !query.is_empty() {
            loc.push('?');
            loc.push_str(query);
        }
        let hdrs = [("Location".to_string(), loc)];
        if conn
            .send_response(301, &req.method, &hdrs, b"", None)
            .await
            .is_err()
        {
            conn.close_connection = true;
        }
        return;
    }

    let mut backend_path = format!("/{}", seg_tail.unwrap_or(""));
    if !query.is_empty() {
        backend_path.push('?');
        backend_path.push_str(query);
    }

    if mcp_blocked(&state.cfg, app, &backend_path) {
        reject(conn, &req.method, 403).await;
        return;
    }
    if app == "lineinfo" && state.cfg.lineinfo_door {
        let canon = canonical_path(&backend_path);
        let raw_bpath = backend_path.split('?').next().unwrap_or(&backend_path).to_ascii_lowercase();
        let rest_low = rest.to_ascii_lowercase();
        if canon.as_deref().is_none_or(|c| {
            (c == "/_kg" || c.starts_with("/_kg/"))
                && (rest.contains("//")
                    || raw_bpath.contains("//")
                    || raw_bpath.contains("%2f")
                    || rest_low.contains("%2f"))
        }) {
            reject(conn, &req.method, 403).await;
            return;
        }
    }

    let Some(len) = req.plain_length() else {
        reject(conn, &req.method, 400).await;
        return;
    };
    if len > MAX_REQUEST_BODY {
        reject(conn, &req.method, 413).await;
        return;
    }
    let _budget_guard = if len > 0 {
        let client: IpAddr = conn
            .client_ip
            .parse()
            .unwrap_or(IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
        match state.try_take_body_budget(client, conn.client_counted, len) {
            Some(g) => Some(g),
            None => {
                conn.close_connection = true;
                let hdrs = [
                    ("Content-Type".to_string(), "text/plain".to_string()),
                    ("Retry-After".to_string(), "5".to_string()),
                ];
                let _ = conn
                    .send_response(503, &req.method, &hdrs, b"gateway request-body budget reached; retry", None)
                    .await;
                return;
            }
        }
    } else {
        None
    };
    let body = if len > 0 {
        // a person's body must arrive within person_body_time in all, and past it the connection closes with nothing
        // sent on; a Basic request's has ACTIVE_TIMEOUT for each read
        let deadline = by_cookie.then(|| Instant::now() + person_body_time(&state.cfg, len));
        match conn.read_exact_body(len, deadline).await {
            Ok(b) => Some(b),
            Err(BodyReadErr::Truncated) => {
                reject(conn, &req.method, 400).await;
                return;
            }
            Err(BodyReadErr::Timeout) => {
                conn.close_connection = true;
                return;
            }
        }
    } else {
        None
    };

    let base = format!("/{}/{}", state.cfg.prefix, mount_name(app));
    let _ = proxy_request(
        &state.cfg,
        conn,
        req,
        &req.method,
        app,
        &backend_path,
        &base,
        !by_cookie,
        false,
        body.as_deref(),
    )
    .await;
    drop(body);
    drop(_budget_guard);
}

async fn handle_moved(
    state: &GatewayState,
    conn: &mut HttpConn,
    req: &ParsedRequest,
    old_name: &str,
    seg_tail: Option<&str>,
    query: &str,
) {
    let mut rest_tail = seg_tail.unwrap_or("").to_string();
    if !query.is_empty() {
        rest_tail.push('?');
        rest_tail.push_str(query);
    }
    if !is_printable_ascii(&rest_tail) {
        reject(conn, &req.method, 404).await;
        return;
    }
    match req.plain_length() {
        None => answer_without_body(conn, req),
        Some(len) if len > MAX_REQUEST_BODY => answer_without_body(conn, req),
        Some(0) => {}
        Some(len) => match conn.read_exact_body(len, None).await {
            Ok(_) => {}
            Err(BodyReadErr::Truncated) => {
                reject(conn, &req.method, 400).await;
                return;
            }
            Err(BodyReadErr::Timeout) => {
                conn.close_connection = true;
                return;
            }
        },
    }
    let loc = format!("/{}/{}/{rest_tail}", state.cfg.prefix, mount_name(old_name));
    let hdrs = [
        ("Location".to_string(), loc),
        ("Cache-Control".to_string(), "no-store".to_string()),
    ];
    if conn
        .send_response(308, &req.method, &hdrs, b"", None)
        .await
        .is_err()
    {
        conn.close_connection = true;
    }
}

async fn handle_join(
    state: &GatewayState,
    conn: &mut HttpConn,
    req: &ParsedRequest,
    rest: &str,
    query: &str,
    sub_path: &str,
) {
    let get_query = sub_path == "/_kg/login"
        && (req.method == "GET" || req.method == "HEAD")
        && !req.target.contains('#')
        && is_printable_ascii(query);
    if !matches!(req.method.as_str(), "GET" | "HEAD" | "POST")
        || (!get_query && (!query.is_empty() || req.target.contains('?') || req.target.contains('#')))
    {
        reject(conn, &req.method, 404).await;
        return;
    }
    let base = format!("/{}/{}", state.cfg.prefix, mount_name("lineinfo"));
    if req.method != "POST" {
        if req.has_unread_body() {
            reject(conn, &req.method, 400).await;
            return;
        }
        let mut backend_path = sub_path.to_string();
        if !query.is_empty() {
            backend_path.push('?');
            backend_path.push_str(query);
        }
        let _ = proxy_request(
            &state.cfg,
            conn,
            req,
            &req.method,
            "lineinfo",
            &backend_path,
            &base,
            false,
            false,
            None,
        )
        .await;
        return;
    }

    let len = match small_post_length(req) {
        Ok(len) => len,
        Err(code) => {
            reject(conn, &req.method, code).await;
            return;
        }
    };
    let addr = conn.client_ip.clone();
    let counted = conn.client_counted;
    if counted && !state.join_failed(&addr, Some(JOIN_FAIL_LIMIT)) {
        reject(conn, &req.method, 429).await;
        return;
    }
    let body = if len > 0 {
        // this POST passes without Basic, so its body has a visitor's deadline, in all (README.md)
        match conn.read_exact_body(len, Some(Instant::now() + state.cfg.limits.visitor_body)).await {
            Ok(b) => Some(b),
            Err(BodyReadErr::Truncated) => {
                reject(conn, &req.method, 400).await;
                return;
            }
            Err(BodyReadErr::Timeout) => {
                conn.close_connection = true;
                return;
            }
        }
    } else {
        None
    };

    let _ = rest;
    let outcome = proxy_request(
        &state.cfg,
        conn,
        req,
        &req.method,
        "lineinfo",
        sub_path,
        &base,
        false,
        false,
        body.as_deref(),
    )
    .await;
    let refund = match outcome {
        ProxyOutcome::Answered { status, backend_unreached } => (status > 0 && status < 400) || backend_unreached,
        ProxyOutcome::ChallengeRequired => true,
        _ => false,
    };
    if counted && refund {
        state.join_refund(&addr);
    }
}

/// The body length of a POST to the door's join, sign-in, game, sign-out or temporary account, which passes without Basic:
/// exactly one Content-Length of plain digits, no Transfer-Encoding and at most one Cookie field, else Err(400); a
/// length over JOIN_MAX_BODY is Err(413).
fn small_post_length(req: &ParsedRequest) -> Result<usize, u16> {
    let lengths = req.headers_all("Content-Length");
    let raw = if lengths.len() == 1 { lengths[0].trim() } else { "" };
    if req.header_first("Transfer-Encoding").is_some()
        || req.headers_all("Cookie").len() > 1
        || raw.is_empty()
        || !raw.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(400);
    }
    match length_value(raw) {
        len if len <= JOIN_MAX_BODY => Ok(len),
        _ => Err(413),
    }
}

/// The door's game, sign-out, or temporary account where visitors see the preview, without Basic and without the gate:
/// a POST of exactly that path, with no query or fragment and a body small_post_length takes, goes to the same door
/// path (`door_path`) and nowhere else, unsigned. The door refuses another site's sign-out, ends only the session its
/// cookie names and always answers with that cookie expired. It makes a temporary account only for its own page, on
/// a door whose preview is public, within the sign-ups the visitor's network has left. A game issues no session.
async fn handle_ungated_post(
    state: &GatewayState,
    conn: &mut HttpConn,
    req: &ParsedRequest,
    query: &str,
    door_path: &str,
) {
    if !query.is_empty() || req.target.contains('?') || req.target.contains('#') {
        reject(conn, &req.method, 404).await;
        return;
    }
    let len = match small_post_length(req) {
        Ok(len) => len,
        Err(code) => {
            reject(conn, &req.method, code).await;
            return;
        }
    };
    let body = if len > 0 {
        // this POST passes without Basic, so its body has a visitor's deadline, in all (README.md)
        match conn.read_exact_body(len, Some(Instant::now() + state.cfg.limits.visitor_body)).await {
            Ok(b) => Some(b),
            Err(BodyReadErr::Truncated) => {
                reject(conn, &req.method, 400).await;
                return;
            }
            Err(BodyReadErr::Timeout) => {
                conn.close_connection = true;
                return;
            }
        }
    } else {
        None
    };

    let base = format!("/{}/{}", state.cfg.prefix, mount_name("lineinfo"));
    let _ = proxy_request(
        &state.cfg,
        conn,
        req,
        "POST",
        "lineinfo",
        door_path,
        &base,
        false,
        false,
        body.as_deref(),
    )
    .await;
}

async fn handle_visitor(
    state: &Arc<GatewayState>,
    conn: &mut HttpConn,
    req: &ParsedRequest,
    rest: &str,
    query: &str,
    counted: bool, // counted already, for the gate call it paid for
) {
    if !counted && !visit_counted(state, conn, &req.method).await {
        return;
    }
    let dp = door_path(rest, query, true);
    let mut post_len: usize = 0;
    let allowed = if req.method == "GET" || req.method == "HEAD" {
        !req.has_unread_body()
    } else if req.method == "POST" {
        let lengths = req.headers_all("Content-Length");
        let len_str = if lengths.len() == 1 {
            lengths[0].trim()
        } else {
            ""
        };
        let packed = dp
            .as_deref()
            .is_some_and(|p| VISITOR_PACKED_PATHS.contains(&p))
            && req.headers_all("Content-Encoding") == ["gzip"];
        let most = if packed {
            VISITOR_PACKED_MAX_BODY
        } else if dp
            .as_deref()
            .is_some_and(|p| VISITOR_BUILD_PATHS.contains(&p))
        {
            VISITOR_BUILD_MAX_BODY
        } else {
            VISITOR_MAX_BODY
        };
        if req.header_first("Transfer-Encoding").is_none()
            && !len_str.is_empty()
            && len_str.bytes().all(|b| b.is_ascii_digit())
        {
            post_len = length_value(len_str);
            post_len <= most
        } else {
            false
        }
    } else {
        false
    };

    let root = rest.is_empty() || rest == "/";
    if !allowed
        || req.target.contains('#')
        || req.headers_all("Cookie").len() > 1
        || !(root || dp.is_some())
        || (root && req.method == "POST")
    {
        no_login(conn, state, req, rest, query, true).await;
        return;
    }

    if root {
        conn.close_connection = true;
        let hdrs = [
            ("Location".to_string(), format!("/{}/lineinfo/", state.cfg.prefix)),
            ("Cache-Control".to_string(), "no-store".to_string()),
        ];
        let _ = conn.send_response(302, &req.method, &hdrs, b"", None).await;
        return;
    }

    let Some(target_door_path) = dp else {
        no_login(conn, state, req, rest, query, false).await;
        return;
    };

    let host = req.header_first("Host").unwrap_or("");
    let preview_cookie = req
        .header_first("Cookie")
        .and_then(|c| cookie_value(c, crate::config::PREVIEW_COOKIE));
    let (addr, addr_counted) = (conn.client_ip.clone(), conn.client_counted);
    let admitted = preview_admits(state, "", host, &addr, addr_counted).await
        || match preview_cookie {
            Some(v) => preview_admits(state, v, host, &addr, addr_counted).await,
            None => false,
        };
    if !admitted {
        no_login(conn, state, req, rest, query, false).await;
        return;
    }

    if mcp_blocked(&state.cfg, "lineinfo", &target_door_path) {
        reject(conn, &req.method, 403).await;
        return;
    }

    let mut held_seat = state.try_take_seat(&addr, addr_counted, conn.seated_since);
    let mut held_pass = None;
    if held_seat.is_none() {
        if let Ok(p) = state.visitor_passes.clone().try_acquire_owned() {
            held_pass = Some(p);
        } else if let Ok(_w) = state.visitor_waits.clone().try_acquire_owned() {
            if let Ok(Ok(p)) = tokio::time::timeout(
                VISITOR_PASS_WAIT,
                state.visitor_passes.clone().acquire_owned(),
            )
            .await
            {
                held_pass = Some(p);
            }
        }
        if held_pass.is_none() {
            conn.close_connection = true;
            let hdrs = [
                ("Retry-After".to_string(), "2".to_string()),
                ("Cache-Control".to_string(), "no-store".to_string()),
            ];
            let _ = conn.send_response(503, &req.method, &hdrs, b"", None).await;
            return;
        }
        conn.close_connection = true;
    }

    conn.visitor_reply = Some(state.cfg.limits.visitor_reply);
    visitor_exchange(&state.cfg, conn, req, post_len, &target_door_path).await;
    conn.visitor_reply = None;
    conn.reply_deadline = None;
    drop(held_pass);
    if !conn.close_connection {
        conn.seat = held_seat.take();
    } else {
        drop(held_seat);
    }
}

/// A visitor's request on its seat or passing place: its body must arrive within cfg.limits.visitor_body, and the
/// door's answer, or a refusal, goes out within cfg.limits.visitor_reply of its first byte (conn.visitor_reply). A
/// visitor past either deadline gets its connection closed.
async fn visitor_exchange(cfg: &Config, conn: &mut HttpConn, req: &ParsedRequest, post_len: usize, door_path: &str) {
    let body = if req.method == "POST" && post_len > 0 {
        match conn.read_exact_body(post_len, Some(Instant::now() + cfg.limits.visitor_body)).await {
            Ok(b) => Some(b),
            Err(BodyReadErr::Truncated) => return reject(conn, &req.method, 400).await,
            Err(BodyReadErr::Timeout) => {
                conn.close_connection = true;
                return;
            }
        }
    } else {
        None
    };
    let base = format!("/{}/{}", cfg.prefix, mount_name("lineinfo"));
    let _ = proxy_request(cfg, conn, req, &req.method, "lineinfo", door_path, &base, false, false, body.as_deref())
        .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_queue_login_keeps_the_mount_out_of_next_and_quotes_the_query() {
        assert_eq!(
            login_location("prefix", "/_kg/line?from=a%20b"),
            "/prefix/lineinfo/_kg/login?next=/_kg/line%3Ffrom%3Da%2520b"
        );
    }

    #[test]
    fn test_a_length_is_the_number_its_digits_spell_and_a_long_one_is_too_long() {
        assert_eq!(length_value("0"), 0);
        assert_eq!(length_value(" 19 "), 19);
        assert_eq!(length_value(&format!("{}19", "0".repeat(5000))), 19);
        assert_eq!(length_value(&"0".repeat(40)), 0);
        assert_eq!(length_value(&"9".repeat(18)), 999_999_999_999_999_999);
        assert_eq!(length_value(&"9".repeat(5000)), 1_000_000_000_000_000_000);
    }

    #[test]
    fn test_canonical_path_rounds() {
        assert_eq!(canonical_path("/mcp").as_deref(), Some("/mcp"));
        assert_eq!(canonical_path("/mcp/").as_deref(), Some("/mcp"));
        assert_eq!(canonical_path("//mcp").as_deref(), Some("/mcp"));
        assert_eq!(canonical_path("/x/../mcp").as_deref(), Some("/mcp"));
        assert_eq!(canonical_path("/%6dcp").as_deref(), Some("/mcp"));
        assert_eq!(canonical_path("/%256dcp").as_deref(), Some("/mcp"));
        assert_eq!(canonical_path("/%ff"), None);
        assert_eq!(canonical_path("/%2525252525256dcp"), None);
    }

    #[test]
    fn test_a_cookie_is_found_as_proxy_py_finds_it() {
        assert_eq!(cookie_value("a=1; kg_session=s; kg_session=t", "kg_session"), Some("s"));
        assert_eq!(cookie_value(" kg_session ; kg_session=t", "kg_session"), Some(""), "a bare name is its first part");
        assert_eq!(cookie_value("kg_sessionx=1; kg_session =2", "kg_session"), None);
    }

    #[test]
    fn test_split_target() {
        assert_eq!(split_target("/secretprefix/viewer/x?a=1#frag"), ("/secretprefix/viewer/x", "a=1"));
        assert_eq!(split_target("//secretprefix/viewer/x"), ("/viewer/x", ""));
        assert_eq!(split_target("http://evil.example/secretprefix/viewer/x"), ("/secretprefix/viewer/x", ""));
    }

    #[tokio::test]
    async fn test_only_a_public_door_returns_an_unprotected_page_to_the_guest_ide() {
        use tokio::io::AsyncReadExt;

        let mut cfg = crate::state::tests::test_config();
        cfg.lineinfo_preview = true;
        cfg.backends.push(crate::config::BackendEntry {
            name: "lineinfo".into(),
            host: "127.0.0.1".into(),
            port: 0,
        });
        let state = GatewayState::new(cfg);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        for (public, path, target) in [
            (true, "/missing?next=//elsewhere.example/", "/p/lineinfo/"),
            (true, "/_kg/line", "/p/lineinfo/"),
            (true, "/_kg/console", "/p/lineinfo/_kg/login?next=/_kg/console"),
            (true, "/_kg/account", "/p/lineinfo/_kg/login?next=/_kg/account"),
            (false, "/_kg/line", "/p/lineinfo/_kg/login?next=/_kg/line"),
        ] {
            state.preview_store("", Instant::now(), public);
            let mut client = tokio::net::TcpStream::connect(listener.local_addr().unwrap()).await.unwrap();
            let (stream, peer) = listener.accept().await.unwrap();
            let mut conn = HttpConn::new(crate::http1::ConnStream::Plain(stream), peer.ip());
            let req = ParsedRequest {
                method: "GET".into(),
                target: format!("/p/lineinfo{path}"),
                version_minor: 1,
                headers: vec![
                    ("Accept".into(), "text/html".into()),
                    ("Referer".into(), "https://elsewhere.example/".into()),
                ],
            };
            route_request(&state, &mut conn, &req).await;
            drop(conn);
            let mut reply = String::new();
            client.read_to_string(&mut reply).await.unwrap();
            assert!(reply.starts_with("HTTP/1.1 302 "), "{reply}");
            assert!(reply.contains(&format!("\r\nLocation: {target}\r\n")), "{reply}");
            assert!(!reply.contains("Set-Cookie:"), "{reply}");
        }
    }

    /// A connection keeps a visitor's seat between their requests, and its next request gives the seat back before
    /// it is handled (README.md, "Visitors hold only a few of the gateway's connections"). So does the 400 for a
    /// trusted proxy's request that names no visitor, which must not hold the last visitor's seat until the
    /// connection ends.
    #[tokio::test]
    async fn test_a_400_for_a_request_that_names_no_visitor_gives_the_seat_back_first() {
        let proxy: IpAddr = "127.0.0.2".parse().unwrap();
        let mut cfg = crate::state::tests::test_config();
        cfg.trusted_proxies = vec![proxy];
        let state = GatewayState::new(cfg);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _client = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (stream, _) = listener.accept().await.unwrap();
        let mut conn = HttpConn::new(crate::http1::ConnStream::Plain(stream), proxy);
        let free = state.visitor_seats.available_permits();
        conn.seat = state.try_take_seat("203.0.113.9", true, None);
        assert!(conn.seat.is_some() && state.visitor_seats.available_permits() == free - 1);
        let req = ParsedRequest {
            method: "GET".to_string(),
            target: "/p/app/x".to_string(),
            version_minor: 1,
            headers: vec![("Host".to_string(), "x".to_string())],
        };
        route_request(&state, &mut conn, &req).await;
        assert!(conn.close_connection, "a request that names no visitor was not refused");
        assert!(
            conn.seat.is_none() && state.visitor_seats.available_permits() == free,
            "the 400 kept the last visitor's seat"
        );
    }
}
