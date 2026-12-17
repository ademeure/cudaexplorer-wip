use std::collections::HashSet;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::config::{Config, STREAM_BODY_THRESHOLD};
use crate::crypto::hmac_sha256_hex;
use crate::html::{
    accepts_gzip, backend_validators, csp_forbids_inline_scripts, gunzip_page, gzip_page,
    header_tokens, inject_shim, is_compressible, mount_location, page_etag, shim,
};
use crate::http1::{push_header_lines, ParsedRequest};

pub const DOOR_CLOSE_HEADER: &str = "X-KG-Close";

pub fn is_hop_by_hop(name_lower: &str) -> bool {
    matches!(
        name_lower,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "proxy-connection"
            | "te"
            | "trailer"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
            | "content-length"
    )
}

pub fn is_own_response_header(name_lower: &str) -> bool {
    matches!(
        name_lower,
        "x-content-type-options"
            | "referrer-policy"
            | "x-frame-options"
            | "x-gw-connect-ms"
            | "x-gw-upstream-ms"
            | "x-gw-headers-ms"
            | "x-gw-body-ms"
            | "x-gw-prepare-ms"
            | "x-gw-gzip-ms"
            | "x-gw-backend-status"
            | "x-kg-close"
            | "x-kg-account"
    )
}

pub fn is_byte_bound_header(name_lower: &str) -> bool {
    matches!(
        name_lower,
        "content-digest" | "repr-digest" | "digest" | "content-md5" | "accept-ranges"
    )
}

pub fn host_only_cookie(set_cookie: &str) -> bool {
    set_cookie
        .trim_start()
        .to_ascii_lowercase()
        .starts_with("__host-")
}

pub fn claim_cookie(set_cookie: &str) -> bool {
    set_cookie
        .split_once('=')
        .map(|(n, _)| n)
        .unwrap_or(set_cookie)
        .trim()
        .eq_ignore_ascii_case("__host-kg_signup")
}

pub fn scope_cookie(prefix: &str, value: &str) -> String {
    if host_only_cookie(value) {
        return value.to_string();
    }
    let mut parts: Vec<String> = value.split(';').map(|s| s.to_string()).collect();
    for part in parts.iter_mut().skip(1) {
        if let Some((name, path)) = part.split_once('=') {
            if name.trim().eq_ignore_ascii_case("path") && path.trim() == "/" {
                *part = format!(" Path=/{prefix}/");
            }
        }
    }
    parts.join(";")
}

pub fn is_streamed_content_type(ct: &str) -> bool {
    let base = ct.split_once(';').map(|(a, _)| a).unwrap_or(ct).trim();
    base.eq_ignore_ascii_case("application/x-ndjson")
        || base.eq_ignore_ascii_case("text/event-stream")
}

pub fn build_upstream_request_bytes(
    cfg: &Config,
    req: &ParsedRequest,
    method: &str,
    backend_host: &str,
    backend_port: u16,
    backend_path: &str,
    base: &str,
    client_ip: &str,
    door: bool,
    sign: bool,
    body_len: Option<usize>,
) -> (Vec<u8>, bool) {
    let req_conn_tokens: HashSet<String> = req.connection_tokens().into_iter().collect();

    let mut headers: Vec<(String, String)> = Vec::with_capacity(req.headers.len() + 8);
    let mut has_accept_encoding = false;
    let mut client_host: Option<String> = None;

    for (k, v) in &req.headers {
        let kl = k.to_ascii_lowercase();
        if kl == "host" {
            client_host = Some(v.clone());
        }
        // a door gets the browser's Cookie and Host whatever Connection lists, as proxy.py has it
        let door_keeps = door && (kl == "cookie" || kl == "host");
        if is_hop_by_hop(&kl) || (req_conn_tokens.contains(&kl) && !door_keeps) {
            continue;
        }
        // every forwarding header (Forwarded, X-Forwarded-*, X-Real-IP) is the gateway's to set, never the client's,
        // and X-KG-Client-IP, the visitor a trusted proxy names (router.rs client_address), is for kg-edge alone
        if kl.starts_with("x-forwarded-") || kl == "forwarded" || kl == "x-real-ip" || kl == "x-kg-client-ip" {
            continue;
        }
        if matches!(
            kl.as_str(),
            "host"
                | "authorization"
                | "cookie"
                | "expect"
                | "x-kscope-actor"
                | "x-kscope-actor-sig"
                | "x-kscope-actor-ts"
                | "x-kg-account"
                | "x-kg-close"
                | "x-kg-edge-relay"
        ) {
            if !(door && (kl == "cookie" || kl == "host")) {
                continue;
            }
        }
        if kl == "accept-encoding" {
            has_accept_encoding = true;
        }
        // Match Python dict deduplication when same header name repeats (except Cookie already checked).
        if let Some(pos) = headers.iter().position(|(ek, _)| ek == k) {
            headers[pos].1 = v.clone();
        } else {
            headers.push((k.clone(), v.clone()));
        }
    }

    let fetch_mode = req.header_first("Sec-Fetch-Mode").unwrap_or("");
    let revalidates_page = backend_validators(&mut headers, fetch_mode);

    if !(door && client_host.as_deref().is_some_and(|h| !h.is_empty())) {
        headers.retain(|(k, _)| !k.eq_ignore_ascii_case("host"));
        headers.push(("Host".to_string(), format!("{backend_host}:{backend_port}")));
    }
    if !has_accept_encoding {
        headers.push(("Accept-Encoding".to_string(), "identity".to_string()));
    }
    if let Some(n) = body_len {
        headers.push(("Content-Length".to_string(), n.to_string()));
    } else if matches!(method, "POST" | "PUT" | "PATCH") {
        headers.push(("Content-Length".to_string(), "0".to_string()));
    }

    headers.push(("X-Forwarded-Prefix".to_string(), base.to_string()));
    headers.push(("X-Forwarded-Proto".to_string(), "https".to_string()));
    headers.push(("X-Forwarded-For".to_string(), client_ip.to_string()));
    if method == "GET" && accepts_gzip(req.header_first("Accept-Encoding")) {
        headers.push(("X-KG-Edge-Relay".to_string(), "1".to_string()));
    }
    headers.push(("Connection".to_string(), "close".to_string()));

    if sign {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
            .to_string();
        let key = if cfg.actor_key.is_empty() {
            cfg.pass.as_bytes()
        } else {
            cfg.actor_key.as_bytes()
        };
        let msg = format!("{ts}\n{}", cfg.user);
        let sig = hmac_sha256_hex(key, msg.as_bytes());
        headers.push(("X-KScope-Actor".to_string(), cfg.user.clone()));
        headers.push(("X-KScope-Actor-Ts".to_string(), ts));
        headers.push(("X-KScope-Actor-Sig".to_string(), sig));
    }

    // backend_path is printable ASCII (proxy_request refuses any other), and the header lines go out as the bytes
    // they came in as
    let mut out = Vec::with_capacity(1024);
    out.extend_from_slice(format!("{method} {backend_path} HTTP/1.1\r\n").as_bytes());
    push_header_lines(&mut out, &headers);
    out.extend_from_slice(b"\r\n");
    (out, revalidates_page)
}

pub fn hop_headers(t_gw0: Instant, connect_ms: i64) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(2);
    if connect_ms >= 0 {
        out.push(("X-Gw-Connect-Ms".to_string(), connect_ms.to_string()));
    }
    let upstream_ms = t_gw0.elapsed().as_millis();
    out.push(("X-Gw-Upstream-Ms".to_string(), upstream_ms.to_string()));
    out
}

pub fn response_connection_tokens(resp_headers: &[(String, String)]) -> HashSet<String> {
    let mut out = HashSet::new();
    for (k, v) in resp_headers {
        if k.eq_ignore_ascii_case("connection") {
            for tok in v.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    out.push_token_or_ignore(&t);
                }
            }
        }
    }
    out
}

trait InsertStr {
    fn push_token_or_ignore(&mut self, s: &str);
}
impl InsertStr for HashSet<String> {
    fn push_token_or_ignore(&mut self, s: &str) {
        self.insert(s.to_string());
    }
}

pub struct PreparedResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub content_length_override: Option<isize>,
    pub door_close: bool,
}

pub fn prepare_buffered_response(
    prefix: &str,
    method: &str,
    req_accept_encoding: Option<&str>,
    base: &str,
    door: bool,
    sign: bool,
    revalidates_page: bool,
    resp_status: u16,
    resp_headers: &[(String, String)],
    mut data: Vec<u8>,
    headers_ms: f64,
    body_ms: f64,
    max_decoded_html: usize,
) -> PreparedResponse {
    let t_prepare = Instant::now();
    let ctype = resp_headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.as_str())
        .unwrap_or("");
    let mut encoding = resp_headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-encoding"))
        .map(|(_, v)| v.as_str());

    let cc_vals: Vec<&str> = resp_headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("cache-control"))
        .map(|(_, v)| v.as_str())
        .collect();
    // a HEAD's backend length, which describes the GET: a GET longer than STREAM_BODY_THRESHOLD goes on as it is
    // (upstream.rs proxy_request), so neither it nor its HEAD is rewritten
    let head_len = if method == "HEAD" {
        resp_headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, v)| v.trim().parse::<isize>().ok())
            .filter(|&n| n >= 0)
            .unwrap_or(0)
    } else {
        0
    };
    let rewritable = resp_status != 206
        && head_len <= STREAM_BODY_THRESHOLD as isize
        && !header_tokens(&cc_vals).contains("no-transform");

    let csp_vals: Vec<&str> = resp_headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("content-security-policy"))
        .map(|(_, v)| v.as_str())
        .collect();
    let shim_page =
        rewritable && ctype.contains("text/html") && !csp_forbids_inline_scripts(&csp_vals);

    let mut decoded = false;
    if shim_page
        && !data.is_empty()
        && encoding.is_some_and(|e| e.trim().eq_ignore_ascii_case("gzip"))
    {
        if let Some(page) = gunzip_page(&data, max_decoded_html) {
            data = page;
            encoding = None;
            decoded = true;
        }
    }

    let inject_html = shim_page && encoding.is_none();
    if inject_html && !data.is_empty() {
        data = inject_shim(&data, base);
    }

    let client_accepts_gzip = accepts_gzip(req_accept_encoding);
    let gzip_response = method == "GET"
        && rewritable
        && (data.len() >= 1024 || decoded)
        && encoding.is_none()
        && is_compressible(ctype)
        && client_accepts_gzip;

    let t_gzip = Instant::now();
    if gzip_response {
        data = gzip_page(&data);
    }
    let gzip_ms = t_gzip.elapsed().as_secs_f64() * 1000.0;
    let prepare_ms = t_prepare.elapsed().as_secs_f64() * 1000.0;

    let mut headers = vec![
        ("X-Gw-Headers-Ms".to_string(), format!("{headers_ms:.3}")),
        ("X-Gw-Body-Ms".to_string(), format!("{body_ms:.3}")),
        ("X-Gw-Prepare-Ms".to_string(), format!("{prepare_ms:.3}")),
        ("X-Gw-Gzip-Ms".to_string(), format!("{gzip_ms:.3}")),
    ];

    let mut response_length: isize = data.len() as isize;
    let bodiless = method == "HEAD" || resp_status == 304;
    let gzip_page_meta = shim_page
        && bodiless
        && encoding.is_some_and(|e| e.trim().eq_ignore_ascii_case("gzip"));
    let page_rewritten = shim_page && (decoded || inject_html || gzip_page_meta);
    let rewritten = page_rewritten || gzip_response;
    let drop_encoding = decoded || (gzip_page_meta && !client_accepts_gzip);

    if method == "HEAD" {
        if inject_html && head_len > 0 {
            response_length = head_len + shim(base).len() as isize;
        } else if gzip_page_meta && head_len > 0 {
            response_length = -1;
        } else {
            response_length = head_len;
        }
    }

    let response_hop = response_connection_tokens(resp_headers);
    let status = if resp_status == 401 && sign {
        403
    } else {
        resp_status
    };

    let mut vary_encoding = false;
    let mut door_close = false;
    let mut seen_sts = false;
    let mut seen_acao = false;
    for (k, v) in resp_headers {
        let kl = k.to_ascii_lowercase();
        if door && kl.eq_ignore_ascii_case(DOOR_CLOSE_HEADER) && v == "1" {
            door_close = true;
        }
        if is_hop_by_hop(&kl) || response_hop.contains(&kl) || is_own_response_header(&kl) {
            continue;
        }
        if kl == "strict-transport-security" {
            if seen_sts {
                continue;
            }
            seen_sts = true;
        } else if kl == "access-control-allow-origin" {
            if seen_acao {
                continue;
            }
            seen_acao = true;
        }
        if status != resp_status && kl == "www-authenticate" {
            continue;
        }
        if drop_encoding && kl == "content-encoding" {
            continue;
        }
        if rewritten && is_byte_bound_header(&kl) {
            continue;
        }
        let mut val = v.clone();
        if kl == "etag" && (if resp_status == 304 { revalidates_page } else { page_rewritten }) {
            val = page_etag(&val);
        }
        if kl == "location" {
            val = mount_location(base, &val);
        }
        if kl == "set-cookie" && !door && claim_cookie(&val) {
            continue;
        }
        if kl == "set-cookie" && door {
            val = scope_cookie(prefix, &val);
        }
        if kl == "vary" && header_tokens(&[&val]).contains("accept-encoding") {
            vary_encoding = true;
        }
        headers.push((k.clone(), val));
    }

    if gzip_response {
        headers.push(("Content-Encoding".to_string(), "gzip".to_string()));
    }
    if (gzip_response || decoded || gzip_page_meta) && !vary_encoding {
        headers.push(("Vary".to_string(), "Accept-Encoding".to_string()));
    }
    if status != resp_status {
        headers.push(("X-Gw-Backend-Status".to_string(), resp_status.to_string()));
    }

    PreparedResponse {
        status,
        headers,
        body: data,
        content_length_override: Some(response_length),
        door_close,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Limits;
    use std::time::Duration;

    fn test_cfg() -> Config {
        Config {
            port: 8443,
            prefix: "pfx".to_string(),
            user: "u".to_string(),
            pass: "p".to_string(),
            actor_key: "k".to_string(),
            bind: "127.0.0.1".to_string(),
            public_ip: "127.0.0.1".to_string(),
            backends: vec![],
            lineinfo_door: true,
            lineinfo_public: false,
            lineinfo_preview: false,
            bundle_token: String::new(),
            max_connections: 64,
            max_per_address: 16,
            visitor_seats: 8,
            visitor_passes: 4,
            visitor_waits: 4,
            upstream_timeout: Duration::from_secs(30),
            plaintext: true,
            count_loopback: false,
            trusted_proxies: Vec::new(),
            limits: Limits::default(),
        }
    }

    #[test]
    fn test_edge_relay_header_stripped_and_set() {
        let cfg = test_cfg();
        let req_gz = ParsedRequest {
            method: "GET".to_string(),
            target: "/pfx/lineinfo/".to_string(),
            version_minor: 1,
            headers: vec![
                ("Host".to_string(), "example.com".to_string()),
                ("Accept-Encoding".to_string(), "gzip, br".to_string()),
                ("x-kg-edge-relay".to_string(), "0".to_string()),
            ],
        };
        let (raw_gz, _) = build_upstream_request_bytes(
            &cfg,
            &req_gz,
            "GET",
            "127.0.0.1",
            8321,
            "/",
            "/pfx/lineinfo",
            "1.2.3.4",
            true,
            false,
            None,
        );
        let text_gz = String::from_utf8_lossy(&raw_gz);
        assert!(text_gz.contains("X-KG-Edge-Relay: 1\r\n"));
        assert!(!text_gz.contains("x-kg-edge-relay: 0"));

        let req_plain = ParsedRequest {
            method: "POST".to_string(),
            target: "/pfx/lineinfo/api".to_string(),
            version_minor: 1,
            headers: vec![
                ("Accept-Encoding".to_string(), "gzip".to_string()),
                ("X-KG-Edge-Relay".to_string(), "1".to_string()),
            ],
        };
        let (raw_post, _) = build_upstream_request_bytes(
            &cfg,
            &req_plain,
            "POST",
            "127.0.0.1",
            8321,
            "/api",
            "/pfx/lineinfo",
            "1.2.3.4",
            true,
            false,
            Some(2),
        );
        let text_post = String::from_utf8_lossy(&raw_post);
        assert!(!text_post.to_ascii_lowercase().contains("x-kg-edge-relay"));

        let req_no_gz = ParsedRequest {
            method: "GET".to_string(),
            target: "/pfx/lineinfo/".to_string(),
            version_minor: 1,
            headers: vec![("X-KG-Edge-Relay".to_string(), "1".to_string())],
        };
        let (raw_no_gz, _) = build_upstream_request_bytes(
            &cfg,
            &req_no_gz,
            "GET",
            "127.0.0.1",
            8321,
            "/",
            "/pfx/lineinfo",
            "1.2.3.4",
            true,
            false,
            None,
        );
        let text_no_gz = String::from_utf8_lossy(&raw_no_gz);
        assert!(!text_no_gz.to_ascii_lowercase().contains("x-kg-edge-relay"));
    }
}
