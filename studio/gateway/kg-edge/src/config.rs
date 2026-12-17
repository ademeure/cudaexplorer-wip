use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::fs;
use std::io::Read;
use std::net::IpAddr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::Duration;

pub const MAX_REQUEST_BODY: usize = 8 * 1024 * 1024;
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(60);
pub const ACTIVE_TIMEOUT: Duration = Duration::from_secs(300);
pub const HEADER_DEADLINE: Duration = Duration::from_secs(20);
pub const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
pub const CLOSED_LOG_WINDOW: Duration = Duration::from_secs(60);
/// A new connection past a cap waits this long for a place before it is closed at accept, and looks this often for an
/// idle connection come of age to evict for it (accept.rs admit; proxy.py _ACCEPT_WAIT_S).
pub const ACCEPT_WAIT: Duration = Duration::from_secs(2);
pub const ACCEPT_POLL: Duration = Duration::from_millis(100);
/// The longest reply the gateway holds whole, to give a page its shim or to compress it; a longer one goes on as it
/// arrives (upstream.rs proxy_request; proxy.py _STREAM_BODY_THRESHOLD).
pub const STREAM_BODY_THRESHOLD: usize = 1024 * 1024;

pub const KTIME_TIMEOUT_MAX_DEFAULT_S: f64 = 1800.0;
pub const KTIME_REPLY_GRACE_S: f64 = 10.0;
pub const UPSTREAM_MARGIN_S: f64 = 120.0;

pub const JOIN_PATH: &str = "/lineinfo/_kg/join";
pub const LOGIN_PATH: &str = "/lineinfo/_kg/login";
pub const CHALLENGE_PATH: &str = "/lineinfo/_kg/challenge";
pub const LOGOUT_PATH: &str = "/lineinfo/_kg/logout";
/// The door's temporary account, which passes as the sign-out does, but only where visitors see the preview
/// (router.rs handle_ungated_post).
pub const TEMPORARY_PATH: &str = "/lineinfo/_kg/temporary";
pub const JOIN_MAX_BODY: usize = 4096;
pub const JOIN_FAIL_LIMIT: usize = 10;
pub const JOIN_FAIL_WINDOW: Duration = Duration::from_secs(600);
pub const JOIN_FAIL_MAX_ADDRS: usize = 4096;
/// Wrong Basic logins (router.rs basic, state.rs BasicTries), counted as studio/cloud's door_logins.NameTries counts
/// wrong passwords, by username and by the client address a try comes from, for the addresses the gateway counts
/// (counted_addr); a loopback forwarder's clients are limited by the forwarder. Per address and username the first
/// BASIC_FREE wrong tries are free, then each doubles the wait before that address's next try on the name, from 1 s
/// up to BASIC_WAIT_MAX, and a right password or BASIC_FORGET with no wrong try starts it over. Per address over all
/// usernames, JOIN_FAIL_LIMIT in JOIN_FAIL_WINDOW. Per username, BASIC_NAME_FAILS in that window from addresses that
/// failed on it in the last BASIC_FORGET. An IPv6 client is one address by its /48, as the door counts it. Each of the
/// two tables keeps BASIC_MAX_KEYS keys. proxy.py's _BASIC_* are the same.
pub const BASIC_FREE: u32 = 3;
pub const BASIC_WAIT_MAX: Duration = Duration::from_secs(600);
pub const BASIC_FORGET: Duration = Duration::from_secs(3600);
pub const BASIC_NAME_FAILS: usize = 30;
pub const BASIC_MAX_KEYS: usize = 4096;

pub const GATE_TTL: Duration = Duration::from_secs(30);
pub const GATE_TIMEOUT: Duration = Duration::from_secs(5);
pub const GATE_CACHE_MAX: usize = 1024;

pub const PREVIEW_COOKIE: &str = "kg_preview";
pub const PREVIEW_TTL: Duration = Duration::from_secs(30);
pub const PREVIEW_GRACE: Duration = Duration::from_secs(5);
pub const PREVIEW_ASK_LIMIT: usize = 300;
pub const PREVIEW_ASKING_MAX: usize = 4;

pub const VISITOR_LIMIT: usize = 3000;
pub const GATE_ASK_LIMIT: usize = 300;
pub const VISITOR_WINDOW: Duration = Duration::from_secs(600);
pub const VISITOR_MAX_ADDRS: usize = 4096;

pub const VISITOR_MAX_BODY: usize = 16 * 1024;
pub const VISITOR_BUILD_MAX_BODY: usize = 96 * 1024;
/// A visitor's build or pane read that comes gzipped (exactly one `Content-Encoding: gzip`) on guest_build or
/// sass_pane may be this long, the most the door reads of one (door_preview.MAX_PACKED_BODY; proxy.py
/// _VISITOR_PACKED_MAX_BODY), so a visitor can build every link the store keeps.
pub const VISITOR_PACKED_MAX_BODY: usize = 960 * 1024;
pub const VISITOR_SEATS_DEFAULT: usize = 16;
pub const VISITOR_IDLE_TIMEOUT: Duration = Duration::from_secs(5);
pub const VISITOR_SEAT_AGE: Duration = Duration::from_secs(30);
pub const VISITOR_SEATS_PER_ADDRESS: usize = 6;
pub const VISITOR_BODY_TIMEOUT: Duration = Duration::from_secs(10);
/// A person's request body has the visitor's allowance (Limits::visitor_body) and one second more for each this many
/// bytes it declares, in all (router.rs person_body_time; proxy.py _PERSON_BODY_BYTES_PER_S). It is the slowest link
/// the web UI plans for: kboxlink.js gives a 4 MiB answer part 120 s, about 0.3 Mbit/s, and such a body gets 138 s.
pub const PERSON_BODY_BYTES_PER_S: usize = 32 * 1024;
/// The most requests one account may have in flight at once (account_requests_max), whatever GW_MAX_PER_ADDRESS
/// says: three tabs' long polls (up to 9) and a linked-GPU operation with its answer parts (about 3) leave 20 places
/// for a page load's burst.
pub const ACCOUNT_REQUESTS_MOST: usize = 32;
pub const VISITOR_REPLY_TIMEOUT: Duration = Duration::from_secs(30);
pub const VISITOR_PASS_WAIT: Duration = Duration::from_secs(1);

/// The people a self-host door seats by default (studio/cloud frontdoor.py SEATS), as proxy.py's
/// _DOOR_SEATS: the start line's seats_warning wants 2 x PAGE_CONNECTIONS x these connections.
pub const DOOR_SEATS: usize = 20;
pub const PAGE_CONNECTIONS: usize = 6;

pub const FRONT_PEER: &str = "127.0.0.1";
pub const MAX_CONNECTIONS_DEFAULT: usize = 64;

/// The request header in which a proxy that GW_TRUSTED_PROXY names gives the visitor's address (router.rs
/// client_address). relay.rs never sends it to a backend.
pub const CLIENT_IP_HEADER: &str = "X-KG-Client-IP";

#[derive(Clone, Debug)]
pub struct BackendEntry {
    pub name: String,
    pub host: String,
    pub port: u16,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub port: u16,
    pub prefix: String,
    pub user: String,
    pub pass: String,
    pub actor_key: String,
    pub bind: String,
    pub public_ip: String,
    pub backends: Vec<BackendEntry>,
    pub lineinfo_door: bool,
    pub lineinfo_public: bool,
    pub lineinfo_preview: bool,
    pub bundle_token: String,
    pub max_connections: usize,
    pub max_per_address: usize,
    pub visitor_seats: usize,
    pub visitor_passes: usize,
    pub visitor_waits: usize,
    pub upstream_timeout: Duration,
    pub plaintext: bool,
    /// Tests only (`--count-loopback`, with `--plaintext` on a loopback bind): count every client address, 127.0.0.1
    /// included, in the counts by address (gate calls, preview asks, visitors, seats, failed joins, the body budget),
    /// as proxy.py's tests do by setting its FRONT_PEER to "" and its BIND to 0.0.0.0. No 127.x client meets the
    /// per-address connection cap either way (accept.rs is_counted_accept_ip).
    pub count_loopback: bool,
    /// GW_TRUSTED_PROXY: the socket peers whose X-KG-Client-IP names the visitor of each of their requests
    /// (router.rs client_address), canonical, so ::ffff:127.0.0.2 is 127.0.0.2. Empty when unset.
    pub trusted_proxies: Vec<IpAddr>,
    pub limits: Limits,
}

/// The timeouts and limits a test may shorten (`--test-limits`, apply_test_limits); everywhere else they are the
/// constants above.
#[derive(Clone, Debug)]
pub struct Limits {
    pub visitor_reply: Duration,
    pub visitor_body: Duration,
    pub visitor_seat_age: Duration,
    pub visitor_limit: usize,
    pub gate_ask_limit: usize,
    pub max_decoded_html: usize,
    /// gate calls for session cookies in flight at once (gate_asking_max)
    pub gate_asking_max: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            visitor_reply: VISITOR_REPLY_TIMEOUT,
            visitor_body: VISITOR_BODY_TIMEOUT,
            visitor_seat_age: VISITOR_SEAT_AGE,
            visitor_limit: VISITOR_LIMIT,
            gate_ask_limit: GATE_ASK_LIMIT,
            max_decoded_html: crate::html::MAX_DECODED_HTML,
            gate_asking_max: gate_asking_max(MAX_CONNECTIONS_DEFAULT),
        }
    }
}

/// How many gate calls for session cookies may be in flight at once: half of the connection cap, so a door that
/// answers slowly holds at most half of the gateway's connections in them (router.rs person_session; proxy.py
/// _GATE_ASKING_MAX).
pub fn gate_asking_max(max_connections: usize) -> usize {
    (max_connections / 2).max(1)
}

/// How many of one account's requests may be handled at once: ACCOUNT_REQUESTS_MOST, or half of a smaller connection
/// cap, and at least one (state.rs account_turn; proxy.py _ACCOUNT_REQUESTS_MAX).
pub fn account_requests_max(max_connections: usize) -> usize {
    ACCOUNT_REQUESTS_MOST.min(max_connections / 2).max(1)
}

/// How many more of one account's requests may wait up to ACCEPT_WAIT for one of its places: the connection cap less
/// a quarter of it rounded down, less account_requests_max, and at least one (state.rs account_turn; proxy.py
/// _ACCOUNT_WAITERS_MAX). That is 160 at a cap of 256, 16 at the default 64 and 4 at 16, so a cold page load's
/// burst of well over a hundred requests waits rather than failing. A request past them gets the 503 at once, so a
/// quarter of the cap, rounded down, stays clear of any one account's requests being handled or waiting. What is
/// bounded is those requests, not the account's connections: one idle between requests, or one whose request is
/// still arriving or still being confirmed, counts only against GW_MAX_CONNECTIONS and GW_MAX_PER_ADDRESS.
pub fn account_waiters_max(max_connections: usize) -> usize {
    (max_connections - max_connections / 4)
        .saturating_sub(account_requests_max(max_connections))
        .max(1)
}

/// `--test-limits NAME=VALUE,...`, for tests only (with `--plaintext`, on a loopback bind): each NAME is the name
/// proxy.py gives the same timeout (in seconds) or limit, so test_kg_edge_parity.py can give kg-edge what a test of
/// test_proxy.py gives proxy.py with monkeypatch.setattr(proxy, NAME, VALUE).
pub fn apply_test_limits(cfg: &mut Config, spec: &str) -> Result<(), String> {
    for pair in spec.split(',').filter(|p| !p.is_empty()) {
        let (name, value) = pair
            .split_once('=')
            .ok_or_else(|| format!("--test-limits: {pair} is not NAME=VALUE"))?;
        let secs = || {
            value
                .parse::<f64>()
                .ok()
                .filter(|s| *s > 0.0 && *s <= 86_400.0) // a day at most, so no Instant overflows
                .map(Duration::from_secs_f64)
                .ok_or_else(|| format!("--test-limits: {name} needs 0 < seconds <= 86400, not {value}"))
        };
        let count = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("--test-limits: {name} needs a count, not {value}"))
        };
        match name {
            "_VISITOR_REPLY_S" => cfg.limits.visitor_reply = secs()?,
            "_VISITOR_BODY_S" => cfg.limits.visitor_body = secs()?,
            "_VISITOR_SEAT_S" => cfg.limits.visitor_seat_age = secs()?,
            "_UPSTREAM_TIMEOUT_S" => cfg.upstream_timeout = secs()?,
            "_VISITOR_LIMIT" => cfg.limits.visitor_limit = count()?,
            "_GATE_ASK_LIMIT" => cfg.limits.gate_ask_limit = count()?,
            "_MAX_DECODED_HTML" => cfg.limits.max_decoded_html = count()?,
            "_GATE_ASKING_MAX" => cfg.limits.gate_asking_max = count()?,
            _ => return Err(format!("--test-limits: kg-edge has no limit called {name}")),
        }
    }
    Ok(())
}

impl Config {
    pub fn backend(&self, name: &str) -> Option<&BackendEntry> {
        self.backends.iter().find(|b| b.name == name)
    }

    pub fn has_backend(&self, name: &str) -> bool {
        self.backend(name).is_some()
    }

    pub fn app_names_csv(&self) -> String {
        self.backends
            .iter()
            .map(|b| b.name.as_str())
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Whether address-based rate limits & visitor seat caps apply to `addr` (proxy.py _counted). A loopback peer,
    /// 127.0.0.1 or ::1, is a forwarder on this box that gives all its clients its own address, so it is never counted,
    /// and nor is any 127.x peer of a 127.x bind. This is the rule for socket peers only: router.rs client_address
    /// always counts the visitor's address that a proxy named in GW_TRUSTED_PROXY gives.
    pub fn counted_addr(&self, addr: &str) -> bool {
        if self.count_loopback {
            return true;
        }
        if addr == FRONT_PEER || addr == "::1" {
            return false;
        }
        !(self.bind.starts_with("127.") && addr.starts_with("127."))
    }

    pub fn caps_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "gateway: caps: {} connections in all (GW_MAX_CONNECTIONS) and {} from one client address (GW_MAX_PER_ADDRESS), bind {} (GW_BIND); a 127.x or ::1 client, as behind Funnel, has no per-address cap, so all accounts there share the cap in all",
            self.max_connections, self.max_per_address, self.bind
        )];
        if self.max_connections < 8 {
            lines.push(format!(
                "gateway: WARNING: GW_MAX_CONNECTIONS is {}, under 8, and behind Funnel all accounts share it: while {} connections are busy, the gateway closes each new connection after a wait of up to 2 s, before TLS and with no HTTP answer, so a request that needs a new connection gets no answer from the gateway at all",
                self.max_connections, self.max_connections
            ));
        }
        if !self.trusted_proxies.is_empty() {
            let n = self.trusted_proxies.len();
            lines.push(format!(
                "gateway: behind {n} trusted proxy address{} (GW_TRUSTED_PROXY): each request from one counts at the visitor's address it names in X-KG-Client-IP, and a request from one that names no single address gets a 400",
                if n == 1 { "" } else { "es" }
            ));
        }
        lines
    }

    pub fn seats_warning(&self) -> Option<String> {
        let want = 2 * PAGE_CONNECTIONS * DOOR_SEATS;
        if !self.lineinfo_door || self.max_connections >= want {
            return None;
        }
        Some(format!(
            "gateway: WARNING: GW_MAX_CONNECTIONS is {}, under {} (2 x {} connections x the door's {} seats by default): when the seated people load their pages beside the visitors' half, a new connection past the cap is closed with no answer",
            self.max_connections, want, PAGE_CONNECTIONS, DOOR_SEATS
        ))
    }
}

pub fn mount_name(app: &str) -> &str {
    match app {
        "viewer" => "isa",
        other => other,
    }
}

pub fn unmount_name(segment: &str) -> &str {
    match segment {
        "isa" => "viewer",
        other => other,
    }
}

pub fn is_old_mount_name(segment: &str) -> bool {
    segment == "viewer"
}

pub fn upstream_timeout_s() -> f64 {
    let raw = std::env::var("KSCOPE_KTIME_TIMEOUT_MAX_S").unwrap_or_default();
    let trimmed = raw.trim();
    let mut ktime_max_s = if trimmed.is_empty() {
        KTIME_TIMEOUT_MAX_DEFAULT_S
    } else {
        trimmed.parse::<f64>().unwrap_or(KTIME_TIMEOUT_MAX_DEFAULT_S)
    };
    if !ktime_max_s.is_finite() || ktime_max_s <= 0.0 {
        ktime_max_s = KTIME_TIMEOUT_MAX_DEFAULT_S;
    }
    (ktime_max_s + KTIME_REPLY_GRACE_S + UPSTREAM_MARGIN_S).max(1800.0)
}

fn valid_env_key(k: &str) -> bool {
    let mut chars = k.bytes();
    match chars.next() {
        Some(b'A'..=b'Z') => {}
        _ => return false,
    }
    chars.all(|b| matches!(b, b'A'..=b'Z' | b'0'..=b'9' | b'_'))
}

fn valid_app_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}

fn valid_prefix(prefix: &str) -> bool {
    (8..=128).contains(&prefix.len())
        && prefix
            .bytes()
            .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}

pub fn load_env(path: &Path) -> Result<HashMap<String, String>, String> {
    let text = String::from_utf8(read_secret_file(path)?)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gateway.env");
    let mut env = HashMap::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!("bad {fname}:{lineno}: expected KEY=value"));
        };
        let key = k.trim();
        if !valid_env_key(key) {
            return Err(format!("bad {fname}:{lineno}: invalid key '{key}'"));
        }
        env.insert(key.to_string(), v.trim().to_string());
    }
    Ok(env)
}

pub fn parse_backends(spec: &str) -> Result<Vec<BackendEntry>, String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw_item in spec.split(',') {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        let bits: Vec<&str> = item.split(':').collect();
        let (name_raw, host_raw, port_raw) = match bits.as_slice() {
            [name, port] => (*name, "127.0.0.1", *port),
            [name, host, port] => (*name, *host, *port),
            _ => {
                return Err(format!(
                    "bad GW_APPS entry: '{item}' (want name[:host]:port)"
                ))
            }
        };
        let name = name_raw.trim();
        let host = host_raw.trim();
        if !valid_app_name(name) {
            return Err(format!(
                "bad GW_APPS app name '{name}': use letters, digits, '_' or '-'"
            ));
        }
        if name == "isa" {
            return Err(format!(
                "bad GW_APPS app name '{name}': the gateway serves the app 'viewer' at /<prefix>/{name}/"
            ));
        }
        if !seen.insert(name.to_string()) {
            return Err(format!("duplicate GW_APPS app name '{name}'"));
        }
        if host.is_empty() {
            return Err(format!("bad GW_APPS entry '{item}': host is empty"));
        }
        let port_i: i64 = port_raw
            .trim()
            .parse()
            .map_err(|_| format!("bad GW_APPS entry '{item}': port is not an int"))?;
        if !(1..=65535).contains(&port_i) {
            return Err(format!(
                "bad GW_APPS entry '{item}': port must be 1..65535"
            ));
        }
        out.push(BackendEntry {
            name: name.to_string(),
            host: host.to_string(),
            port: port_i as u16,
        });
    }
    if out.is_empty() {
        return Err("GW_APPS is empty — nothing to serve".to_string());
    }
    Ok(out)
}

fn parse_switch(cfg: &HashMap<String, String>, key: &str) -> Result<bool, String> {
    let val = cfg.get(key).map(|s| s.as_str()).unwrap_or("");
    match val {
        "" | "0" => Ok(false),
        "1" => Ok(true),
        other => Err(format!("{key} must be 0 or 1, not '{other}'")),
    }
}

/// GW_TRUSTED_PROXY's addresses: one or more exact IP addresses, comma-separated, each made canonical as accept.rs
/// makes a peer, so ::ffff:127.0.0.2 is 127.0.0.2. Unset or empty is none. A hostname, a network, a port, a zone id
/// or an empty item refuses to start, naming the setting.
fn parse_trusted_proxies(cfg: &HashMap<String, String>) -> Result<Vec<IpAddr>, String> {
    let value = cfg.get("GW_TRUSTED_PROXY").map(|s| s.as_str()).unwrap_or("");
    if value.is_empty() {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .map(|item| item.trim().parse::<IpAddr>().map(|ip| ip.to_canonical()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            format!(
                "GW_TRUSTED_PROXY must be one or more IP addresses, comma-separated, with no hostname, network, port \
                 or empty item, not '{value}'"
            )
        })
}

fn parse_env_cap(name: &str, default: usize) -> Result<usize, String> {
    let raw = std::env::var(name).unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(default);
    }
    let val: usize = trimmed
        .parse()
        .map_err(|_| format!("{name} must be a positive integer"))?;
    if val == 0 {
        Ok(default)
    } else {
        Ok(val)
    }
}

fn configure_visitor_seats(
    max_connections: usize,
    value: &str,
) -> Result<(usize, usize, usize), String> {
    let room = max_connections / 2;
    let most = (0..=room)
        .filter(|&s| s + 2 * (s / 2) <= room)
        .max()
        .unwrap_or(0);
    let rule = format!(
        "visitor seats, their passing places and the visitors waiting for one, half as many each, may hold at most half of the gateway's {max_connections} connections (GW_MAX_CONNECTIONS)"
    );
    if most < 1 {
        return Err(format!(
            "GW_LINEINFO_PREVIEW=1 needs a larger GW_MAX_CONNECTIONS: {rule}"
        ));
    }
    let seats = if !value.is_empty() {
        let all_digits = value.bytes().all(|b| b.is_ascii_digit());
        let parsed = value.parse::<usize>().ok();
        match parsed {
            Some(v) if all_digits && value.len() <= 6 && (1..=most).contains(&v) => v,
            _ => {
                return Err(format!(
                    "GW_VISITOR_CONNECTIONS must be a whole number from 1 to {most}: {rule}"
                ));
            }
        }
    } else {
        VISITOR_SEATS_DEFAULT.min(most)
    };
    Ok((seats, seats / 2, seats / 2))
}

/// `path` opened with `flags`, and what fstat says of the file it opened (so the check and the read are of one file).
fn open_stat(path: &Path, flags: libc::c_int) -> std::io::Result<(OwnedFd, libc::stat)> {
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    let fd_raw = unsafe { libc::open(c_path.as_ptr(), flags) };
    if fd_raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let fd = unsafe { OwnedFd::from_raw_fd(fd_raw) };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((fd, st))
}

/// gateway.env's and key.pem's rule: a regular file that is this user's alone (mode 600 or less, as setup.sh writes
/// it), or root's that its group may at most read (mode 640 or less, as a service install keeps it for a gateway that
/// runs in that group). proxy.py _private_holder is the same rule.
pub fn secret_file_ok(mode: u32, owner: u32, euid: u32) -> bool {
    (mode & libc::S_IFMT) == libc::S_IFREG
        && ((owner == euid && mode & 0o077 == 0) || (owner == 0 && mode & 0o037 == 0))
}

/// What gateway.env and key.pem should be, said when one is not; proxy.py _not_private says the same.
fn not_private(path: &Path) -> String {
    format!(
        "{} should be a regular file, not a link, that only its owner may read (chmod 600), or root's file that only \
         the gateway's group may also read (chown root:<that group>, chmod 640); the gateway reads it anyway, and \
         setup.sh refuses it",
        path.display()
    )
}

/// gateway.env's or key.pem's bytes. One that is a link, or that other users could read or change (secret_file_ok),
/// is still read, with one WARNING line naming the fix, so a running gateway keeps serving after an update; setup.sh
/// refuses such a file (README.md, "Use it").
pub fn read_secret_file(path: &Path) -> Result<Vec<u8>, String> {
    let link = fs::symlink_metadata(path).map(|m| m.file_type().is_symlink()).unwrap_or(false);
    let (fd, st) = open_stat(path, libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            format!("missing {}; run ./setup.sh first", path.display())
        } else {
            format!("cannot read {}: {e}", path.display())
        }
    })?;
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Err(format!("{} is not a regular file", path.display()));
    }
    if link || !secret_file_ok(st.st_mode, st.st_uid, unsafe { libc::geteuid() }) {
        eprintln!("WARNING: {}", not_private(path));
    }
    let mut bytes = Vec::new();
    fs::File::from(fd)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(bytes)
}

pub fn read_bundle_token(path: &Path) -> Result<String, String> {
    let (fd, st) = open_stat(path, libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .map_err(|err| format!("GW_KBOX_BUNDLE_TOKEN_FILE cannot be read ({err})"))?;
    let euid = unsafe { libc::geteuid() };
    let is_reg = (st.st_mode & libc::S_IFMT) == libc::S_IFREG;
    if !is_reg || st.st_uid != euid || (st.st_mode & 0o077) != 0 {
        return Err(
            "GW_KBOX_BUNDLE_TOKEN_FILE must be a regular file only this user may read (mode 600)"
                .to_string(),
        );
    }
    let mut buf = [0u8; 129];
    let mut total = 0usize;
    while total < buf.len() {
        let n = unsafe {
            libc::read(
                fd.as_raw_fd(),
                buf[total..].as_mut_ptr() as *mut libc::c_void,
                buf.len() - total,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!(
                "GW_KBOX_BUNDLE_TOKEN_FILE cannot be read ({err})"
            ));
        }
        if n == 0 {
            break;
        }
        total += n as usize;
    }
    let text = String::from_utf8_lossy(&buf[..total]).trim().to_string();
    if text.len() != 64 || !text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(
            "GW_KBOX_BUNDLE_TOKEN_FILE must hold 64 lowercase hex digits".to_string(),
        );
    }
    Ok(text)
}

pub fn load_config(dir: &Path, plaintext: bool, count_loopback: bool) -> Result<Config, String> {
    let cfg = load_env(&dir.join("gateway.env"))?;
    let required = ["GW_PORT", "GW_PREFIX", "GW_USER", "GW_PASS"];
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|k| cfg.get(*k).map(|v| v.is_empty()).unwrap_or(true))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "gateway.env is missing required values: {}",
            missing.join(", ")
        ));
    }

    let port_i: i64 = cfg["GW_PORT"]
        .parse()
        .map_err(|_| "GW_PORT must be an integer".to_string())?;
    if !(1..=65535).contains(&port_i) {
        return Err("GW_PORT must be in 1..65535".to_string());
    }

    let prefix = cfg["GW_PREFIX"].trim_matches('/').to_string();
    if !valid_prefix(&prefix) {
        return Err("GW_PREFIX must be 8..128 letters, digits, '_' or '-'".to_string());
    }

    // the Basic login's name and the X-KScope-Actor the gateway signs, which kg-edge writes as UTF-8 and proxy.py as
    // Latin-1, so only ASCII is the same name on every path (proxy.py refuses the same)
    let user = cfg["GW_USER"].clone();
    if user.contains(':') || !user.bytes().all(|b| b == b' ' || b.is_ascii_graphic()) {
        return Err("GW_USER must be printable ASCII without ':', because it is both the Basic login's name and \
                    the name the gateway signs for the serve"
            .to_string());
    }
    let pass = cfg["GW_PASS"].clone();
    let actor_key = cfg.get("GW_ACTOR_KEY").cloned().unwrap_or_default();

    let bind = match std::env::var("GW_BIND") {
        Ok(v) if !v.is_empty() => v,
        _ => cfg
            .get("GW_BIND")
            .cloned()
            .unwrap_or_else(|| "0.0.0.0".to_string()),
    };
    let public_ip = cfg
        .get("GW_PUBLIC_IP")
        .cloned()
        .unwrap_or_else(|| "0.0.0.0".to_string());
    let trusted_proxies = parse_trusted_proxies(&cfg)?;

    let apps_spec = match std::env::var("GW_APPS") {
        Ok(v) if !v.is_empty() => v,
        _ => cfg
            .get("GW_APPS")
            .cloned()
            .unwrap_or_else(|| "viewer:8765,lineinfo:8321".to_string()),
    };
    let backends = parse_backends(&apps_spec)?;

    let lineinfo_door = parse_switch(&cfg, "GW_LINEINFO_DOOR")?;
    let lineinfo_public = parse_switch(&cfg, "GW_LINEINFO_PUBLIC")?;
    let lineinfo_preview = parse_switch(&cfg, "GW_LINEINFO_PREVIEW")?;
    if lineinfo_preview && !lineinfo_door {
        return Err(
            "GW_LINEINFO_PREVIEW=1 needs GW_LINEINFO_DOOR=1: only a door shows visitors a preview"
                .to_string(),
        );
    }

    let max_connections = parse_env_cap("GW_MAX_CONNECTIONS", MAX_CONNECTIONS_DEFAULT)?;
    let default_per_addr = 16usize.min((max_connections / 2).max(1));
    let max_per_address = parse_env_cap("GW_MAX_PER_ADDRESS", default_per_addr)?;

    let (visitor_seats, visitor_passes, visitor_waits) = if lineinfo_preview {
        let raw_vis = std::env::var("GW_VISITOR_CONNECTIONS").unwrap_or_default();
        configure_visitor_seats(max_connections, raw_vis.trim())?
    } else {
        (VISITOR_SEATS_DEFAULT, VISITOR_SEATS_DEFAULT / 2, VISITOR_SEATS_DEFAULT / 2)
    };

    let token_file = cfg
        .get("GW_KBOX_BUNDLE_TOKEN_FILE")
        .map(|s| s.trim())
        .unwrap_or("");
    let mut bundle_token = String::new();
    if !token_file.is_empty() {
        // a relative name is the gateway directory's, as proxy.py and start.sh read it
        let token_path = dir.join(token_file);
        match read_bundle_token(&token_path) {
            Ok(tok) => bundle_token = tok,
            Err(e) => {
                eprintln!("{e}; the KernelBox bundle path stays closed");
            }
        }
    }

    let upstream_timeout = Duration::from_secs_f64(upstream_timeout_s());

    Ok(Config {
        port: port_i as u16,
        prefix,
        user,
        pass,
        actor_key,
        bind,
        public_ip,
        backends,
        lineinfo_door,
        lineinfo_public,
        lineinfo_preview,
        bundle_token,
        max_connections,
        max_per_address,
        visitor_seats,
        visitor_passes,
        visitor_waits,
        upstream_timeout,
        plaintext,
        count_loopback,
        trusted_proxies,
        limits: Limits { gate_asking_max: gate_asking_max(max_connections), ..Limits::default() },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_backends_rejects_isa() {
        assert!(parse_backends("isa:1234").unwrap_err().contains("'isa'"));
        let ok = parse_backends("viewer:8765,lineinfo:localhost:8321").unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!(ok[0].name, "viewer");
        assert_eq!(ok[0].host, "127.0.0.1");
        assert_eq!(ok[1].host, "localhost");
    }

    #[test]
    fn test_an_accounts_waiting_requests_leave_a_quarter_of_the_connections() {
        // 160 at 256, which covers the 118 that a cold page load of 150 requests needs; test_proxy.py's caps
        // test checks proxy.py's _ACCOUNT_WAITERS_MAX at the same caps
        for (connections, handled, waiting) in [(256, 32, 160), (64, 32, 16), (8, 4, 2), (1, 1, 1)] {
            let got = (account_requests_max(connections), account_waiters_max(connections));
            assert_eq!(got, (handled, waiting), "at {connections} connections");
        }
    }

    #[test]
    fn test_visitor_seat_budget() {
        assert_eq!(configure_visitor_seats(64, "").unwrap(), (16, 8, 8));
        assert_eq!(configure_visitor_seats(64, "16").unwrap(), (16, 8, 8));
        assert!(configure_visitor_seats(64, "17").is_err());
        assert!(configure_visitor_seats(1, "").is_err());
    }

    #[test]
    fn test_a_secret_file_is_its_owners_alone_or_roots_for_its_group() {
        let file = libc::S_IFREG;
        for (mode, owner, euid) in [(0o600, 1000, 1000), (0o400, 1000, 1000), (0o640, 0, 1000), (0o640, 0, 0)] {
            assert!(secret_file_ok(file | mode, owner, euid), "{mode:o} of {owner} for {euid}");
        }
        for (mode, owner, euid) in
            [(0o640, 1000, 1000), (0o604, 1000, 1000), (0o660, 0, 1000), (0o644, 0, 1000), (0o600, 1001, 1000)]
        {
            assert!(!secret_file_ok(file | mode, owner, euid), "{mode:o} of {owner} for {euid}");
        }
        assert!(!secret_file_ok(libc::S_IFIFO | 0o600, 1000, 1000), "a FIFO");
    }

    #[test]
    fn test_a_secret_file_others_could_read_or_a_link_is_read_all_the_same() {
        // the WARNING goes to stderr; here the bytes come back whatever the mode, and a missing file is still an error
        let dir = std::env::temp_dir().join(format!("kg-edge-secret-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("gateway.env");
        fs::write(&file, b"GW_PORT=4444\n").unwrap();
        for mode in [0o600, 0o644, 0o660] {
            fs::set_permissions(&file, std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
            assert_eq!(read_secret_file(&file).unwrap(), b"GW_PORT=4444\n", "mode {mode:o}");
        }
        let link = dir.join("linked.env");
        let _ = fs::remove_file(&link);
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert_eq!(read_secret_file(&link).unwrap(), b"GW_PORT=4444\n");
        assert!(read_secret_file(&dir.join("absent.env")).unwrap_err().contains("run ./setup.sh first"));
        assert!(read_secret_file(&dir).unwrap_err().contains("not a regular file"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
