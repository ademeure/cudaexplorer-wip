use std::io::ErrorKind;
use std::net::IpAddr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::BytesMut;
use tokio::io::unix::AsyncFd;
use tokio::io::{AsyncReadExt, AsyncWriteExt, Interest};
use tokio::net::TcpStream;

use crate::config::{Config, GATE_TIMEOUT, JOIN_MAX_BODY, STREAM_BODY_THRESHOLD};
use crate::html::{is_compressible, mount_location};
use crate::http1::{find_head_end, latin1_to_string, push_header_lines, HttpConn, ParsedRequest};
use crate::relay::{
    build_upstream_request_bytes, claim_cookie, hop_headers, is_hop_by_hop,
    is_own_response_header, is_streamed_content_type, prepare_buffered_response,
    response_connection_tokens, scope_cookie, DOOR_CLOSE_HEADER,
};

pub struct ClientCloseWatcher {
    afd: Option<AsyncFd<OwnedFd>>,
    client_fd: RawFd,
}

impl ClientCloseWatcher {
    pub fn new(client_fd: RawFd) -> Self {
        let epfd_raw = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if epfd_raw < 0 {
            return Self {
                afd: None,
                client_fd,
            };
        }
        let epfd = unsafe { OwnedFd::from_raw_fd(epfd_raw) };
        let mut ev = libc::epoll_event {
            events: (libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32,
            u64: 0,
        };
        if unsafe {
            libc::epoll_ctl(
                epfd.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                client_fd,
                &mut ev as *mut libc::epoll_event,
            )
        } != 0
        {
            return Self {
                afd: None,
                client_fd,
            };
        }
        let afd = AsyncFd::with_interest(epfd, Interest::READABLE).ok();
        Self { afd, client_fd }
    }

    pub async fn wait_closed(&self) {
        let Some(ref afd) = self.afd else {
            std::future::pending::<()>().await;
            return;
        };
        loop {
            let Ok(mut guard) = afd.readable().await else {
                std::future::pending::<()>().await;
                return;
            };
            let mut pfd = libc::pollfd {
                fd: self.client_fd,
                events: libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd as *mut libc::pollfd, 1, 0) };
            if rc > 0 && (pfd.revents & (libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR)) != 0 {
                return;
            }
            guard.clear_ready();
        }
    }
}

pub enum ProxyOutcome {
    Answered { status: u16, backend_unreached: bool },
    ChallengeRequired,
    ClientGone,
    BundleDenied,
}

#[derive(Clone, Copy)]
enum UpstreamBodyFraming {
    None,
    Chunked,
    ContentLength(usize),
    UntilEof,
}

/// What the gateway answers for a backend whose connection does not end on this machine.
const NOT_LOCAL: &str = "it is not on this machine, so nothing was sent";
static NOT_LOCAL_SAID: AtomicBool = AtomicBool::new(false);

/// Whether a backend connection's far end `peer` is this machine: a loopback address, or `local`, the address the
/// connection leaves from, which a connection to one of the machine's own addresses has at both ends. The hop is plain
/// HTTP and carries sign-in bodies, cookies and the operator's signed identity, so nothing else is sent a byte
/// (README.md, "Configure which apps are exposed"; proxy.py _is_local_peer).
pub fn is_local_peer(peer: IpAddr, local: IpAddr) -> bool {
    let (peer, local) = (peer.to_canonical(), local.to_canonical());
    peer.is_loopback() || peer == local
}

/// Whether `stream`, just connected to the backend at `host`:`port`, ends on this machine (is_local_peer). The first
/// time one does not, one line says so, since a gate call refused this way shows the browser only a 503.
fn backend_is_local(stream: &TcpStream, host: &str, port: u16) -> bool {
    let local = match (stream.peer_addr(), stream.local_addr()) {
        (Ok(peer), Ok(own)) => is_local_peer(peer.ip(), own.ip()),
        _ => false,
    };
    if !local && !NOT_LOCAL_SAID.swap(true, Ordering::Relaxed) {
        eprintln!(
            "gateway: the backend at {host}:{port} is not on this machine, so the gateway sends it nothing \
             (README.md, \"Configure which apps are exposed\")"
        );
    }
    local
}

pub async fn proxy_request(
    cfg: &Config,
    client: &mut HttpConn,
    req: &ParsedRequest,
    method: &str,
    app: &str,
    backend_path: &str,
    base: &str,
    sign: bool,
    bundle: bool,
    body: Option<&[u8]>,
) -> ProxyOutcome {
    let Some(entry) = cfg.backend(app) else {
        return ProxyOutcome::Answered {
            status: 502,
            backend_unreached: true,
        };
    };
    // Every request to a backend passes here, so a path of anything but printable ASCII never goes out, whatever
    // made it: the request-line parser refuses such a target already (http1.rs parse_head_bytes says why), and this
    // keeps the rule where a request leaves. proxy.py's http.client refuses the same paths.
    if !backend_path.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        if bundle {
            return ProxyOutcome::BundleDenied;
        }
        client.close_connection = true;
        let hdrs = [("Cache-Control".to_string(), "no-store".to_string())];
        let _ = client.send_response(400, method, &hdrs, b"", None).await;
        return ProxyOutcome::Answered {
            status: 400,
            backend_unreached: true,
        };
    }
    let door = app == "lineinfo" && cfg.lineinfo_door;
    let watcher = ClientCloseWatcher::new(client.raw_fd());
    let t_gw0 = Instant::now();
    let mut connect_ms: i64 = -1;
    let timeout = cfg.upstream_timeout;

    let connect_res = tokio::select! {
        biased;
        _ = watcher.wait_closed() => {
            client.close_connection = true;
            return ProxyOutcome::ClientGone;
        }
        res = tokio::time::timeout(timeout, TcpStream::connect((entry.host.as_str(), entry.port))) => res,
    };

    let mut upstream = match connect_res {
        Ok(Ok(s)) if !backend_is_local(&s, &entry.host, entry.port) => {
            // connect_ms stays -1, so this counts as a backend never reached (a join's try is given back)
            return handle_upstream_error(client, method, app, bundle, connect_ms, t_gw0, NOT_LOCAL).await;
        }
        Ok(Ok(s)) => {
            let _ = s.set_nodelay(true);
            connect_ms = t_gw0.elapsed().as_millis() as i64;
            s
        }
        Ok(Err(e)) => {
            return handle_upstream_error(
                client,
                method,
                app,
                bundle,
                connect_ms,
                t_gw0,
                &e.to_string(),
            )
            .await;
        }
        Err(_) => {
            return handle_upstream_error(
                client,
                method,
                app,
                bundle,
                connect_ms,
                t_gw0,
                "timed out",
            )
            .await;
        }
    };

    let (req_bytes, revalidates_page) = build_upstream_request_bytes(
        cfg,
        req,
        method,
        &entry.host,
        entry.port,
        backend_path,
        base,
        &client.client_ip,
        door,
        // only the lineinfo app, the serve that checks it, gets the operator's signed identity; `sign` keeps meaning
        // "a Basic client" below, for the marked 403 that any app's 401 becomes
        sign && app == "lineinfo",
        body.map(<[u8]>::len),
    );

    // the head and then the body, which goes out from the client's buffer rather than a second copy of it
    let send = async {
        upstream.write_all(&req_bytes).await?;
        upstream.write_all(body.unwrap_or_default()).await
    };
    let write_res = tokio::select! {
        biased;
        _ = watcher.wait_closed() => {
            client.close_connection = true;
            return ProxyOutcome::ClientGone;
        }
        res = tokio::time::timeout(timeout, send) => res,
    };
    if let Err(msg) = match write_res {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(e.to_string()),
        Err(_) => Err("timed out".to_string()),
    } {
        return handle_upstream_error(client, method, app, bundle, connect_ms, t_gw0, &msg).await;
    }

    let t_headers = Instant::now();
    let mut up_buf = BytesMut::with_capacity(16 * 1024);
    let (resp_status, mut resp_headers) = match read_upstream_head(
        &mut upstream,
        &mut up_buf,
        timeout,
        &watcher,
    )
    .await
    {
        Ok(v) => v,
        Err(ReadHeadErr::ClientGone) => {
            client.close_connection = true;
            return ProxyOutcome::ClientGone;
        }
        Err(ReadHeadErr::Failure(msg)) => {
            return handle_upstream_error(client, method, app, bundle, connect_ms, t_gw0, &msg)
                .await;
        }
    };
    let headers_ms = t_headers.elapsed().as_secs_f64() * 1000.0;
    // With the preview disabled here, an expired tab cannot reach the door's guest IDE.
    if door && !cfg.lineinfo_preview {
        resp_headers.retain(|(name, _)| !name.eq_ignore_ascii_case("X-KG-Preview"));
        // The queue page sends a redirect instead of the poll's marked 401.
        if resp_status == 302
            && method == "GET"
            && backend_path.split('?').next() == Some("/_kg/line")
            && req.header_first("Accept").unwrap_or("").contains("text/html")
        {
            if let Some((_, location)) = resp_headers
                .iter_mut()
                .find(|(k, _)| k.eq_ignore_ascii_case("Location"))
            {
                if location.as_str() == "/" {
                    *location = crate::router::login_location(&cfg.prefix, backend_path);
                }
            }
        }
    }

    if bundle && resp_status != 200 {
        return ProxyOutcome::BundleDenied;
    }

    if resp_status < 200 {
        let msg = format!(
            "backend '{app}' sent an interim {resp_status} response the proxy cannot follow"
        )
        .into_bytes();
        client.close_connection = true;
        let mut hdrs = hop_headers(t_gw0, connect_ms);
        hdrs.push(("Content-Type".to_string(), "text/plain".to_string()));
        let _ = client.send_response(502, method, &hdrs, &msg, None).await;
        return ProxyOutcome::Answered {
            status: 502,
            backend_unreached: false,
        };
    }

    let ctype = resp_headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.as_str())
        .unwrap_or("");

    let framing = determine_framing(method, resp_status, &resp_headers);
    let t_body = Instant::now();

    // As proxy.py's _small_body decides: an answer of a streamed type, or one whose length is over
    // STREAM_BODY_THRESHOLD, is never held whole, whatever its status and type, so no download or export can make the
    // gateway hold it. One with no length is read up to that bound, which is all a page needs for its shim or its
    // compression, unless nothing here would rewrite or compress it (an encoded answer, or a type that does not
    // compress, that is no page), and that one goes on at once.
    let has_encoding = resp_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-encoding"));
    let streams_at_once = match framing {
        UpstreamBodyFraming::None => false,
        _ if is_streamed_content_type(ctype) => true,
        UpstreamBodyFraming::ContentLength(n) => n > STREAM_BODY_THRESHOLD,
        UpstreamBodyFraming::Chunked | UpstreamBodyFraming::UntilEof => {
            !ctype.contains("text/html") && (has_encoding || !is_compressible(ctype))
        }
    };
    // the bytes read so far and where a chunked answer's decoding stands, when the answer goes on as it arrives
    let mut streamed: Option<(Vec<u8>, Option<ChunkParseState>)> = streams_at_once.then_some((Vec::new(), None));
    let mut pre_data: Option<Vec<u8>> = None;
    if !streams_at_once && matches!(framing, UpstreamBodyFraming::Chunked | UpstreamBodyFraming::UntilEof) {
        match read_upstream_prefix(&mut upstream, &mut up_buf, framing, timeout, &watcher, STREAM_BODY_THRESHOLD)
            .await
        {
            Ok(PrefixRead::Complete(b)) => pre_data = Some(b),
            Ok(PrefixRead::Exceeded { prefix, chunk_state }) => streamed = Some((prefix, chunk_state)),
            Err(ReadHeadErr::ClientGone) => {
                client.close_connection = true;
                return ProxyOutcome::ClientGone;
            }
            Err(ReadHeadErr::Failure(msg)) => {
                return handle_upstream_error(client, method, app, bundle, connect_ms, t_gw0, &msg).await;
            }
        }
    }
    if let Some((prefix, chunk_state)) = streamed {
        return stream_response(
            client,
            req,
            &mut upstream,
            &mut up_buf,
            framing,
            resp_status,
            &resp_headers,
            t_gw0,
            connect_ms,
            base,
            &cfg.prefix,
            door,
            sign,
            timeout,
            &watcher,
            &prefix,
            chunk_state,
        )
        .await;
    }

    let data = match pre_data {
        Some(b) => b,
        None => {
            match read_upstream_body(&mut upstream, &mut up_buf, framing, timeout, &watcher).await {
                Ok(b) => b,
                Err(ReadHeadErr::ClientGone) => {
                    client.close_connection = true;
                    return ProxyOutcome::ClientGone;
                }
                Err(ReadHeadErr::Failure(msg)) => {
                    return handle_upstream_error(
                        client, method, app, bundle, connect_ms, t_gw0, &msg,
                    )
                    .await;
                }
            }
        }
    };
    let body_ms = t_body.elapsed().as_secs_f64() * 1000.0;
    drop(watcher);
    drop(upstream);

    // The door asked for a game before checking the password. Read its code before compression.
    let challenge_required = door && method == "POST" && backend_path == "/_kg/login"
        && resp_status == 403 && data.len() <= JOIN_MAX_BODY
        && serde_json::from_slice::<serde_json::Value>(&data)
            .is_ok_and(|reply| reply["code"] == "challenge_required");

    // gunzip, the shim and gzip can take tens of ms on a large page, so they run off the async workers
    let prepared = tokio::task::block_in_place(|| {
        prepare_buffered_response(
            &cfg.prefix,
            method,
            req.header_first("Accept-Encoding"),
            base,
            door,
            sign,
            revalidates_page,
            resp_status,
            &resp_headers,
            data,
            headers_ms,
            body_ms,
            cfg.limits.max_decoded_html,
        )
    });
    if prepared.door_close {
        client.close_connection = true;
    }

    let mut all_hdrs = hop_headers(t_gw0, connect_ms);
    all_hdrs.extend(prepared.headers);
    if client
        .send_response(
            prepared.status,
            method,
            &all_hdrs,
            &prepared.body,
            prepared.content_length_override,
        )
        .await
        .is_err()
    {
        client.close_connection = true;
    }
    if challenge_required {
        return ProxyOutcome::ChallengeRequired;
    }
    ProxyOutcome::Answered {
        status: prepared.status,
        backend_unreached: false,
    }
}

async fn handle_upstream_error(
    client: &mut HttpConn,
    method: &str,
    app: &str,
    bundle: bool,
    connect_ms: i64,
    t_gw0: Instant,
    err_msg: &str,
) -> ProxyOutcome {
    if bundle {
        return ProxyOutcome::BundleDenied;
    }
    let backend_unreached = connect_ms < 0;
    let msg = format!("backend '{app}' unavailable: {err_msg}").into_bytes();
    let mut hdrs = hop_headers(t_gw0, connect_ms);
    hdrs.push(("Content-Type".to_string(), "text/plain".to_string()));
    if client
        .send_response(502, method, &hdrs, &msg, None)
        .await
        .is_err()
    {
        client.close_connection = true;
    }
    ProxyOutcome::Answered {
        status: 502,
        backend_unreached,
    }
}

enum ReadHeadErr {
    ClientGone,
    Failure(String),
}

async fn read_upstream_head(
    upstream: &mut TcpStream,
    buf: &mut BytesMut,
    timeout: Duration,
    watcher: &ClientCloseWatcher,
) -> Result<(u16, Vec<(String, String)>), ReadHeadErr> {
    loop {
        if let Some((head_end, sep_len)) = find_head_end(buf) {
            let raw = buf.split_to(head_end + sep_len);
            let mut parse_buf = Vec::with_capacity(head_end + 4);
            parse_buf.extend_from_slice(&raw[..head_end]);
            parse_buf.extend_from_slice(b"\r\n\r\n");
            let mut hdrs = [httparse::EMPTY_HEADER; 128];
            let mut resp = httparse::Response::new(&mut hdrs);
            match resp.parse(&parse_buf) {
                Ok(httparse::Status::Complete(_)) => {
                    let status = resp.code.ok_or_else(|| {
                        ReadHeadErr::Failure("missing response status".to_string())
                    })?;
                    let out = resp
                        .headers
                        .iter()
                        .map(|h| (h.name.to_string(), latin1_to_string(h.value)))
                        .collect();
                    return Ok((status, out));
                }
                _ => {
                    return Err(ReadHeadErr::Failure(
                        "malformed upstream response headers".to_string(),
                    ));
                }
            }
        }
        if buf.len() >= 128 * 1024 {
            return Err(ReadHeadErr::Failure(
                "upstream response headers too large".to_string(),
            ));
        }
        let mut tmp = [0u8; 8192];
        let res = tokio::select! {
            biased;
            _ = watcher.wait_closed() => return Err(ReadHeadErr::ClientGone),
            r = tokio::time::timeout(timeout, upstream.read(&mut tmp)) => r,
        };
        match res {
            Ok(Ok(0)) => return Err(ReadHeadErr::Failure("upstream closed before headers".to_string())),
            Ok(Ok(n)) => buf.extend_from_slice(&tmp[..n]),
            Ok(Err(e)) => return Err(ReadHeadErr::Failure(e.to_string())),
            Err(_) => return Err(ReadHeadErr::Failure("timed out".to_string())),
        }
    }
}

fn determine_framing(
    method: &str,
    status: u16,
    headers: &[(String, String)],
) -> UpstreamBodyFraming {
    if method.eq_ignore_ascii_case("HEAD") || status == 204 || status == 304 || status < 200 {
        return UpstreamBodyFraming::None;
    }
    if headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding")
            && v.to_ascii_lowercase().contains("chunked")
    }) {
        return UpstreamBodyFraming::Chunked;
    }
    if let Some((_, len_str)) = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
    {
        if let Ok(n) = len_str.trim().parse::<usize>() {
            return UpstreamBodyFraming::ContentLength(n);
        }
    }
    UpstreamBodyFraming::UntilEof
}

/// Read what the backend sends next into `buf`, waiting at most `timeout`, or fail at once when that is zero (a
/// visitor's reply deadline has passed: piece_wait), even with bytes waiting.
async fn read_more_upstream(
    upstream: &mut TcpStream,
    buf: &mut BytesMut,
    timeout: Duration,
    watcher: &ClientCloseWatcher,
) -> Result<usize, ReadHeadErr> {
    if timeout.is_zero() {
        return Err(ReadHeadErr::Failure("the reply's deadline passed".to_string()));
    }
    let mut tmp = [0u8; 64 * 1024];
    let res = tokio::select! {
        biased;
        _ = watcher.wait_closed() => return Err(ReadHeadErr::ClientGone),
        r = tokio::time::timeout(timeout, upstream.read(&mut tmp)) => r,
    };
    match res {
        Ok(Ok(n)) => {
            if n > 0 {
                buf.extend_from_slice(&tmp[..n]);
            }
            Ok(n)
        }
        Ok(Err(e)) => Err(ReadHeadErr::Failure(e.to_string())),
        Err(_) => Err(ReadHeadErr::Failure("timed out".to_string())),
    }
}

enum ChunkStep {
    NeedMore,
    Data(Vec<u8>),
    Eof,
}

fn step_chunked_decoder(buf: &mut BytesMut, state: &mut ChunkParseState) -> Result<ChunkStep, String> {
    match *state {
        ChunkParseState::SizeLine => {
            let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') else {
                return Ok(ChunkStep::NeedMore);
            };
            let line = buf.split_to(nl_pos + 1);
            let line_str = std::str::from_utf8(&line)
                .map_err(|_| "invalid chunk size line".to_string())?
                .trim();
            let hex_part = line_str.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(hex_part, 16)
                .map_err(|_| "invalid chunk size".to_string())?;
            if size == 0 {
                *state = ChunkParseState::Trailers;
                return step_chunked_decoder(buf, state);
            }
            *state = ChunkParseState::Data(size);
            step_chunked_decoder(buf, state)
        }
        ChunkParseState::Data(remaining) => {
            if buf.is_empty() {
                return Ok(ChunkStep::NeedMore);
            }
            let take = remaining.min(buf.len());
            let data = buf.split_to(take).to_vec();
            let left = remaining - take;
            *state = if left == 0 {
                ChunkParseState::DataCrLf
            } else {
                ChunkParseState::Data(left)
            };
            Ok(ChunkStep::Data(data))
        }
        ChunkParseState::DataCrLf => {
            if buf.starts_with(b"\r\n") {
                let _ = buf.split_to(2);
                *state = ChunkParseState::SizeLine;
                step_chunked_decoder(buf, state)
            } else if buf.starts_with(b"\n") {
                let _ = buf.split_to(1);
                *state = ChunkParseState::SizeLine;
                step_chunked_decoder(buf, state)
            } else if buf.len() >= 2 {
                Err("invalid chunk terminator".to_string())
            } else {
                Ok(ChunkStep::NeedMore)
            }
        }
        ChunkParseState::Trailers => {
            loop {
                let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') else {
                    return Ok(ChunkStep::NeedMore);
                };
                let line = buf.split_to(nl_pos + 1);
                if line.as_ref() == b"\r\n" || line.as_ref() == b"\n" {
                    return Ok(ChunkStep::Eof);
                }
            }
        }
    }
}

enum ChunkParseState {
    SizeLine,
    Data(usize),
    DataCrLf,
    Trailers,
}

enum PrefixRead {
    Complete(Vec<u8>),
    Exceeded {
        prefix: Vec<u8>,
        chunk_state: Option<ChunkParseState>,
    },
}

async fn read_upstream_prefix(
    upstream: &mut TcpStream,
    buf: &mut BytesMut,
    framing: UpstreamBodyFraming,
    timeout: Duration,
    watcher: &ClientCloseWatcher,
    limit: usize,
) -> Result<PrefixRead, ReadHeadErr> {
    match framing {
        UpstreamBodyFraming::UntilEof => {
            let mut out = buf.split().to_vec();
            if out.len() > limit {
                return Ok(PrefixRead::Exceeded {
                    prefix: out,
                    chunk_state: None,
                });
            }
            loop {
                let n = read_more_upstream(upstream, buf, timeout, watcher).await?;
                if n == 0 {
                    return Ok(PrefixRead::Complete(out));
                }
                out.extend_from_slice(&buf.split());
                if out.len() > limit {
                    return Ok(PrefixRead::Exceeded {
                        prefix: out,
                        chunk_state: None,
                    });
                }
            }
        }
        UpstreamBodyFraming::Chunked => {
            let mut out = Vec::new();
            let mut st = ChunkParseState::SizeLine;
            loop {
                match step_chunked_decoder(buf, &mut st) {
                    Ok(ChunkStep::Data(chunk)) => {
                        out.extend_from_slice(&chunk);
                        if out.len() > limit {
                            return Ok(PrefixRead::Exceeded {
                                prefix: out,
                                chunk_state: Some(st),
                            });
                        }
                    }
                    Ok(ChunkStep::Eof) => return Ok(PrefixRead::Complete(out)),
                    Ok(ChunkStep::NeedMore) => {
                        let n = read_more_upstream(upstream, buf, timeout, watcher).await?;
                        if n == 0 {
                            return Err(ReadHeadErr::Failure(
                                "incomplete chunked body".to_string(),
                            ));
                        }
                    }
                    Err(e) => return Err(ReadHeadErr::Failure(e)),
                }
            }
        }
        _ => Ok(PrefixRead::Complete(
            read_upstream_body(upstream, buf, framing, timeout, watcher).await?,
        )),
    }
}

async fn read_upstream_body(
    upstream: &mut TcpStream,
    buf: &mut BytesMut,
    framing: UpstreamBodyFraming,
    timeout: Duration,
    watcher: &ClientCloseWatcher,
) -> Result<Vec<u8>, ReadHeadErr> {
    match framing {
        UpstreamBodyFraming::None => Ok(Vec::new()),
        UpstreamBodyFraming::ContentLength(total) => {
            let mut out = Vec::with_capacity(total.min(64 * 1024));
            if !buf.is_empty() {
                let take = total.min(buf.len());
                out.extend_from_slice(&buf.split_to(take));
            }
            while out.len() < total {
                let n = read_more_upstream(upstream, buf, timeout, watcher).await?;
                if n == 0 {
                    return Err(ReadHeadErr::Failure("incomplete response body".to_string()));
                }
                let take = (total - out.len()).min(buf.len());
                out.extend_from_slice(&buf.split_to(take));
            }
            Ok(out)
        }
        UpstreamBodyFraming::UntilEof => {
            let mut out = buf.split().to_vec();
            loop {
                let n = read_more_upstream(upstream, buf, timeout, watcher).await?;
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&buf.split());
            }
            Ok(out)
        }
        UpstreamBodyFraming::Chunked => {
            let mut out = Vec::new();
            let mut st = ChunkParseState::SizeLine;
            loop {
                match step_chunked_decoder(buf, &mut st) {
                    Ok(ChunkStep::Data(chunk)) => out.extend_from_slice(&chunk),
                    Ok(ChunkStep::Eof) => return Ok(out),
                    Ok(ChunkStep::NeedMore) => {
                        let n = read_more_upstream(upstream, buf, timeout, watcher).await?;
                        if n == 0 {
                            return Err(ReadHeadErr::Failure("incomplete chunked body".to_string()));
                        }
                    }
                    Err(e) => return Err(ReadHeadErr::Failure(e)),
                }
            }
        }
    }
}

async fn send_stream_piece(
    client: &mut HttpConn,
    piece: &[u8],
    chunked_to_client: bool,
) -> std::io::Result<()> {
    if chunked_to_client {
        let hdr = format!("{:x}\r\n", piece.len());
        client.write_all_timed(hdr.as_bytes()).await?;
        client.write_all_timed(piece).await?;
        client.write_all_timed(b"\r\n").await?;
    } else {
        client.write_all_timed(piece).await?;
    }
    client.flush_timed().await
}

#[allow(clippy::too_many_arguments)]
async fn stream_response(
    client: &mut HttpConn,
    req: &ParsedRequest,
    upstream: &mut TcpStream,
    up_buf: &mut BytesMut,
    framing: UpstreamBodyFraming,
    backend_status: u16,
    resp_headers: &[(String, String)],
    t_gw0: Instant,
    connect_ms: i64,
    base: &str,
    prefix: &str,
    door: bool,
    sign: bool,
    timeout: Duration,
    watcher: &ClientCloseWatcher,
    pre_bytes: &[u8],
    init_chunk_state: Option<ChunkParseState>,
) -> ProxyOutcome {
    let chunked_to_client = req.version_minor >= 1;
    let response_hop = response_connection_tokens(resp_headers);
    let mut hdrs = hop_headers(t_gw0, connect_ms);
    let mut declared_len: Option<String> = None;
    // the status the client gets, as with a buffered answer (relay.rs prepare_buffered_response): a backend's 401 to a
    // request that passed Basic is a marked 403; and as there, the door's close closes the connection after the answer
    let resp_status = if backend_status == 401 && sign { 403 } else { backend_status };

    let mut seen_sts = false;
    let mut seen_acao = false;
    for (k, v) in resp_headers {
        let kl = k.to_ascii_lowercase();
        if kl == "content-length" {
            declared_len = Some(v.clone());
        }
        if door && kl.eq_ignore_ascii_case(DOOR_CLOSE_HEADER) && v == "1" {
            client.close_connection = true;
        }
        if is_hop_by_hop(&kl) || response_hop.contains(&kl) || is_own_response_header(&kl) {
            continue;
        }
        if resp_status != backend_status && kl == "www-authenticate" {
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
        if kl == "set-cookie" && !door && claim_cookie(v) {
            continue;
        }
        let val = if door && kl == "set-cookie" {
            scope_cookie(prefix, v)
        } else if kl == "location" {
            mount_location(base, v)
        } else {
            v.clone()
        };
        hdrs.push((k.clone(), val));
    }
    if resp_status != backend_status {
        hdrs.push(("X-Gw-Backend-Status".to_string(), backend_status.to_string()));
    }

    if chunked_to_client {
        hdrs.push(("Transfer-Encoding".to_string(), "chunked".to_string()));
    } else {
        if let Some(len_s) = declared_len {
            hdrs.push(("Content-Length".to_string(), len_s));
        }
        client.close_connection = true;
    }

    if client.send_response_head(resp_status, &hdrs).await.is_err() {
        client.close_connection = true;
        return ProxyOutcome::Answered {
            status: resp_status,
            backend_unreached: false,
        };
    }

    if !pre_bytes.is_empty() && send_stream_piece(client, pre_bytes, chunked_to_client).await.is_err() {
        client.close_connection = true;
        return ProxyOutcome::Answered {
            status: resp_status,
            backend_unreached: false,
        };
    }

    let complete = match framing {
        UpstreamBodyFraming::None => true,
        UpstreamBodyFraming::ContentLength(mut remaining) => {
            if !up_buf.is_empty() {
                let take = remaining.min(up_buf.len());
                let piece = up_buf.split_to(take);
                remaining -= take;
                if send_stream_piece(client, &piece, chunked_to_client).await.is_err() {
                    client.close_connection = true;
                    return ProxyOutcome::Answered {
                        status: resp_status,
                        backend_unreached: false,
                    };
                }
            }
            let mut ok = true;
            while remaining > 0 {
                match read_more_upstream(upstream, up_buf, piece_wait(client, timeout), watcher).await {
                    Ok(0) => {
                        ok = false;
                        break;
                    }
                    Ok(_) => {
                        let take = remaining.min(up_buf.len());
                        let piece = up_buf.split_to(take);
                        remaining -= take;
                        if send_stream_piece(client, &piece, chunked_to_client).await.is_err() {
                            client.close_connection = true;
                            return ProxyOutcome::Answered {
                                status: resp_status,
                                backend_unreached: false,
                            };
                        }
                    }
                    Err(ReadHeadErr::ClientGone) => {
                        client.close_connection = true;
                        return ProxyOutcome::ClientGone;
                    }
                    Err(ReadHeadErr::Failure(_)) => {
                        ok = false;
                        break;
                    }
                }
            }
            ok
        }
        UpstreamBodyFraming::UntilEof => {
            if !up_buf.is_empty() {
                let piece = up_buf.split();
                if send_stream_piece(client, &piece, chunked_to_client).await.is_err() {
                    client.close_connection = true;
                    return ProxyOutcome::Answered {
                        status: resp_status,
                        backend_unreached: false,
                    };
                }
            }
            loop {
                match read_more_upstream(upstream, up_buf, piece_wait(client, timeout), watcher).await {
                    Ok(0) => break true,
                    Ok(_) => {
                        let piece = up_buf.split();
                        if send_stream_piece(client, &piece, chunked_to_client).await.is_err() {
                            client.close_connection = true;
                            return ProxyOutcome::Answered {
                                status: resp_status,
                                backend_unreached: false,
                            };
                        }
                    }
                    Err(ReadHeadErr::ClientGone) => {
                        client.close_connection = true;
                        return ProxyOutcome::ClientGone;
                    }
                    Err(ReadHeadErr::Failure(_)) => break false,
                }
            }
        }
        UpstreamBodyFraming::Chunked => {
            let mut st = init_chunk_state.unwrap_or(ChunkParseState::SizeLine);
            loop {
                match step_chunked_decoder(up_buf, &mut st) {
                    Ok(ChunkStep::Data(piece)) => {
                        if send_stream_piece(client, &piece, chunked_to_client).await.is_err() {
                            client.close_connection = true;
                            return ProxyOutcome::Answered {
                                status: resp_status,
                                backend_unreached: false,
                            };
                        }
                    }
                    Ok(ChunkStep::Eof) => break true,
                    Ok(ChunkStep::NeedMore) => {
                        match read_more_upstream(upstream, up_buf, piece_wait(client, timeout), watcher).await {
                            Ok(0) => break false,
                            Ok(_) => {}
                            Err(ReadHeadErr::ClientGone) => {
                                client.close_connection = true;
                                return ProxyOutcome::ClientGone;
                            }
                            Err(ReadHeadErr::Failure(_)) => break false,
                        }
                    }
                    Err(_) => break false,
                }
            }
        }
    };

    if complete {
        if chunked_to_client {
            if client.write_all_timed(b"0\r\n\r\n").await.is_err()
                || client.flush_timed().await.is_err()
            {
                client.close_connection = true;
            }
        }
    } else {
        client.close_connection = true;
    }

    ProxyOutcome::Answered {
        status: resp_status,
        backend_unreached: false,
    }
}

pub async fn ask_gate(
    host: &str,
    port: u16,
    cookie: &str,
    host_header: &str,
) -> (Option<u16>, String, bool, String) {
    let deadline = Instant::now() + GATE_TIMEOUT;
    let Ok(conn_res) =
        tokio::time::timeout(GATE_TIMEOUT, TcpStream::connect((host, port))).await
    else {
        return (None, String::new(), false, String::new());
    };
    let mut stream = match conn_res {
        // nothing was sent, so the call cost the door nothing, as when nothing listens on its port
        Ok(s) if !backend_is_local(&s, host, port) => return (None, String::new(), true, String::new()),
        Ok(s) => s,
        Err(e) => {
            let refused = e.kind() == ErrorKind::ConnectionRefused;
            return (None, String::new(), refused, String::new());
        }
    };
    let _ = stream.set_nodelay(true);

    let effective_host = if host_header.is_empty() {
        format!("{host}:{port}")
    } else {
        host_header.to_string()
    };
    let mut lines = vec![("Host".to_string(), effective_host)];
    if !cookie.is_empty() {
        lines.push(("Cookie".to_string(), cookie.to_string()));
    }
    lines.push(("Connection".to_string(), "close".to_string()));
    let mut req = b"GET /_kg/gate HTTP/1.1\r\n".to_vec();
    push_header_lines(&mut req, &lines);
    req.extend_from_slice(b"\r\n");

    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
        return (None, String::new(), false, String::new());
    };
    if !matches!(
        tokio::time::timeout(rem, stream.write_all(&req)).await,
        Ok(Ok(()))
    ) {
        return (None, String::new(), false, String::new());
    }

    let mut buf = BytesMut::with_capacity(4096);
    let (status, headers) = loop {
        if let Some((head_end, sep_len)) = find_head_end(&buf) {
            let raw = buf.split_to(head_end + sep_len);
            let mut parse_buf = Vec::with_capacity(head_end + 4);
            parse_buf.extend_from_slice(&raw[..head_end]);
            parse_buf.extend_from_slice(b"\r\n\r\n");
            let mut hdrs = [httparse::EMPTY_HEADER; 64];
            let mut resp = httparse::Response::new(&mut hdrs);
            if let Ok(httparse::Status::Complete(_)) = resp.parse(&parse_buf) {
                let Some(code) = resp.code else {
                    return (None, String::new(), false, String::new());
                };
                let vec: Vec<(String, String)> = resp
                    .headers
                    .iter()
                    .map(|h| (h.name.to_string(), latin1_to_string(h.value)))
                    .collect();
                break (code, vec);
            }
            return (None, String::new(), false, String::new());
        }
        if buf.len() >= 64 * 1024 {
            return (None, String::new(), false, String::new());
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return (None, String::new(), false, String::new());
        };
        let mut tmp = [0u8; 4096];
        match tokio::time::timeout(rem, stream.read(&mut tmp)).await {
            Ok(Ok(n)) if n > 0 => buf.extend_from_slice(&tmp[..n]),
            _ => return (None, String::new(), false, String::new()),
        }
    };

    // The answer's head is all the gate says, and the request said Connection: close, so a body is never read and
    // the connection closes when `stream` drops, as proxy.py's _ask_gate does: a gate slow with its body cannot turn
    // a known answer into a 503.
    let preview = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("x-kg-preview"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    let account = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("x-kg-account"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    (Some(status), preview, false, account)
}

/// How long a stream waits for the backend's next piece: the hop's timeout, cut short by a visitor's reply deadline,
/// so a backend that pauses, or sends its chunk framing a byte at a time, cannot hold a visitor's seat past it. Past
/// the deadline it is zero, and read_more_upstream fails at once.
fn piece_wait(client: &HttpConn, timeout: Duration) -> Duration {
    client
        .reply_deadline
        .map_or(timeout, |dl| timeout.min(dl.saturating_duration_since(Instant::now())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_only_this_machine_is_a_local_peer() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        // 192.0.2.7 stands for one of the machine's own addresses, as funnel.sh's tailnet address was
        for (peer, local) in [
            ("127.0.0.1", "127.0.0.1"),
            ("127.0.0.2", "127.0.0.1"),
            ("::1", "::1"),
            ("::ffff:127.0.0.1", "::ffff:127.0.0.1"),
            ("192.0.2.7", "192.0.2.7"),
            ("::ffff:192.0.2.7", "192.0.2.7"),
        ] {
            assert!(is_local_peer(ip(peer), ip(local)), "{peer} from {local}");
        }
        for (peer, local) in [("192.0.2.8", "192.0.2.7"), ("2001:db8::2", "2001:db8::1"), ("192.0.2.8", "127.0.0.1")] {
            assert!(!is_local_peer(ip(peer), ip(local)), "{peer} from {local}");
        }
    }
}
