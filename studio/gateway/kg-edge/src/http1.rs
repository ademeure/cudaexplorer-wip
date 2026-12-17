use std::net::IpAddr;
use std::os::fd::{AsRawFd, RawFd};
use std::time::{Duration, Instant};

use bytes::{Buf, BytesMut};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio_rustls::server::TlsStream;

use crate::config::{ACTIVE_TIMEOUT, HEADER_DEADLINE, IDLE_TIMEOUT, VISITOR_IDLE_TIMEOUT};
use crate::state::{Basic, IdleGuard, SeatGuard};

/// A request's line and headers together, and the most header fields, as proxy.py's http.server takes them (its
/// lines of at most 64 KiB each, and http.client's 100 fields); past either the answer is a 431.
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADERS: usize = 100;
const VISITOR_WRITE_CHUNK: usize = 16 * 1024;
const WRITE_PIECE: usize = 64 * 1024;

pub enum ConnStream {
    Plain(TcpStream),
    Tls(Box<TlsStream<TcpStream>>),
}

impl ConnStream {
    pub fn raw_fd(&self) -> RawFd {
        match self {
            ConnStream::Plain(s) => s.as_raw_fd(),
            ConnStream::Tls(s) => s.get_ref().0.as_raw_fd(),
        }
    }
}

impl AsyncRead for ConnStream {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            ConnStream::Plain(s) => std::pin::Pin::new(s).poll_read(cx, buf),
            ConnStream::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for ConnStream {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        match self.get_mut() {
            ConnStream::Plain(s) => std::pin::Pin::new(s).poll_write(cx, buf),
            ConnStream::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            ConnStream::Plain(s) => std::pin::Pin::new(s).poll_flush(cx),
            ConnStream::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            ConnStream::Plain(s) => std::pin::Pin::new(s).poll_shutdown(cx),
            ConnStream::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_shutdown(cx),
        }
    }
}

/// A Content-Length already known to be ASCII digits, as a number, read as proxy.py's _length_value reads it:
/// leading zeros aside, past 18 digits it is more than any limit here, so it counts as 10^18 and gets the answer
/// any body too long gets.
pub fn length_value(digits: &str) -> usize {
    let digits = digits.trim().trim_start_matches('0');
    if digits.len() > 18 {
        return 1_000_000_000_000_000_000;
    }
    digits.parse().unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct ParsedRequest {
    pub method: String,
    pub target: String,
    pub version_minor: u8,
    pub headers: Vec<(String, String)>,
}

impl ParsedRequest {
    pub fn header_first(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn headers_all(&self, name: &str) -> Vec<&str> {
        self.headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }

    pub fn has_unread_body(&self) -> bool {
        if self.header_first("Transfer-Encoding").is_some() {
            return true;
        }
        for v in self.headers_all("Content-Length") {
            let trimmed = v.trim();
            if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
            if length_value(trimmed) > 0 {
                return true;
            }
        }
        false
    }

    pub fn plain_length(&self) -> Option<usize> {
        if self.header_first("Transfer-Encoding").is_some() {
            return None;
        }
        let lengths = self.headers_all("Content-Length");
        if lengths.len() > 1 {
            return None;
        }
        if let Some(raw) = lengths.first() {
            let trimmed = raw.trim();
            if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            return Some(length_value(trimmed));
        }
        Some(0)
    }

    pub fn connection_tokens(&self) -> Vec<String> {
        let mut out = Vec::new();
        for val in self.headers_all("Connection") {
            for tok in val.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    out.push(t);
                }
            }
        }
        out
    }
}

pub enum ReadHead {
    Request(ParsedRequest),
    BadRequest(u16),
    Close,
}

pub enum BodyReadErr {
    Truncated,
    Timeout,
}

pub struct HttpConn {
    pub stream: ConnStream,
    pub read_buf: BytesMut,
    pub close_connection: bool,
    pub seat: Option<SeatGuard>,
    pub seated_since: Option<Instant>,
    /// The socket peer, canonical (accept.rs), which the connection caps count.
    pub peer: IpAddr,
    /// The address the request being handled counts at, and whether it is counted, both decided for each request
    /// (router.rs client_address): the peer's, or the visitor's address that a proxy named in GW_TRUSTED_PROXY gives.
    pub client_ip: String,
    pub client_counted: bool,
    /// A visitor's reply is being written (router.rs handle_visitor): the whole reply must go out within this
    /// long of its first byte (VISITOR_REPLY_TIMEOUT), as proxy.py's _DeadlineWriter has it, so a client that reads slowly
    /// cannot hold its connection. reply_deadline is set at that first byte.
    pub visitor_reply: Option<Duration>,
    pub reply_deadline: Option<Instant>,
    /// The request being handled is HTTP/1.1 with `Expect: 100-continue`, and no `100 Continue` has gone out for it
    /// yet: read_exact_body sends one before it waits for the body, so a client such as curl, which waits a second
    /// for it before sending a large body, does not wait. A request refused before its body is read never gets one.
    pub expect_continue: bool,
    /// What the request's Basic login came to (router.rs basic), once decided: deciding counts the try, so it is
    /// decided once per request.
    pub basic: Option<Basic>,
}

impl HttpConn {
    pub fn new(stream: ConnStream, peer: IpAddr) -> Self {
        Self {
            stream,
            read_buf: BytesMut::with_capacity(8192),
            close_connection: false,
            seat: None,
            seated_since: None,
            peer,
            // router.rs route_request sets both for each request before anything reads them
            client_ip: peer.to_string(),
            client_counted: true, // fail closed: counted, should anything read it first
            visitor_reply: None,
            reply_deadline: None,
            expect_continue: false,
            basic: None,
        }
    }

    pub fn raw_fd(&self) -> RawFd {
        self.stream.raw_fd()
    }

    /// Read the next request's head. `evictable` is the connection's entry among those waiting for their client
    /// (GatewayState::register_idle): until the request's first bytes come it may be evicted, which closes the
    /// connection, and from then on it is idle no more, so the entry goes, as proxy.py's handle_one_request has it.
    pub async fn read_head(
        &mut self,
        evictable: Option<(IdleGuard, oneshot::Receiver<()>)>,
    ) -> ReadHead {
        self.basic = None; // each request's Basic login is decided afresh
        let idle = if self.seat.is_some() {
            VISITOR_IDLE_TIMEOUT
        } else {
            IDLE_TIMEOUT
        };

        if self.read_buf.is_empty() {
            let mut tmp = [0u8; 4096];
            let read_fut = tokio::time::timeout(idle, self.stream.read(&mut tmp));
            // the entry goes as soon as the first bytes came, at the end of the select's block
            let res = if let Some((_entry, evicted)) = evictable {
                tokio::select! {
                    _ = evicted => return ReadHead::Close,
                    r = read_fut => r,
                }
            } else {
                read_fut.await
            };
            match res {
                Ok(Ok(n)) if n > 0 => self.read_buf.extend_from_slice(&tmp[..n]),
                _ => return ReadHead::Close,
            }
        } else {
            drop(evictable); // bytes waiting already are the request's first
        }

        let deadline = Instant::now() + HEADER_DEADLINE;
        loop {
            if let Some((head_end, sep_len)) = find_head_end(&self.read_buf) {
                // the cap holds for a head whose end came in the read that crossed it, too
                if head_end + sep_len > MAX_HEADER_BYTES {
                    self.close_connection = true;
                    return ReadHead::BadRequest(431);
                }
                let raw_head = self.read_buf.split_to(head_end + sep_len);
                let head_bytes = &raw_head[..head_end];
                let parsed = parse_head_bytes(head_bytes, &mut self.close_connection);
                self.expect_continue = matches!(&parsed, ReadHead::Request(req) if req.version_minor >= 1
                    && req.header_first("Expect").is_some_and(|v| v.trim().eq_ignore_ascii_case("100-continue")));
                return parsed;
            }
            if self.read_buf.len() >= MAX_HEADER_BYTES {
                self.close_connection = true;
                return ReadHead::BadRequest(431);
            }
            let now = Instant::now();
            if now >= deadline {
                return ReadHead::Close;
            }
            let wait = (deadline - now).min(IDLE_TIMEOUT);
            let mut tmp = [0u8; 4096];
            match tokio::time::timeout(wait, self.stream.read(&mut tmp)).await {
                Ok(Ok(n)) if n > 0 => self.read_buf.extend_from_slice(&tmp[..n]),
                _ => return ReadHead::Close,
            }
        }
    }

    pub async fn read_exact_body(
        &mut self,
        len: usize,
        body_deadline: Option<Instant>,
    ) -> Result<Vec<u8>, BodyReadErr> {
        let mut out = Vec::with_capacity(len.min(64 * 1024));
        if self.expect_continue && len > 0 && self.read_buf.is_empty() {
            self.expect_continue = false;
            // written directly, not by write_all_timed: an interim answer must not start a visitor's reply clock. It
            // has the body's time, so a visitor who reads nothing cannot hold a seat on it past the body's deadline.
            let wait = body_deadline.map_or(ACTIVE_TIMEOUT, |dl| dl.saturating_duration_since(Instant::now()));
            let interim = async {
                self.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
                self.stream.flush().await
            };
            if !matches!(tokio::time::timeout(wait, interim).await, Ok(Ok(()))) {
                return Err(BodyReadErr::Timeout);
            }
        }
        if !self.read_buf.is_empty() {
            let take = len.min(self.read_buf.len());
            out.extend_from_slice(&self.read_buf[..take]);
            self.read_buf.advance(take);
        }
        while out.len() < len {
            let wait = if let Some(dl) = body_deadline {
                let now = Instant::now();
                if now >= dl {
                    return Err(BodyReadErr::Timeout);
                }
                (dl - now).min(IDLE_TIMEOUT)
            } else {
                ACTIVE_TIMEOUT
            };
            let need = (len - out.len()).min(65536);
            let mut tmp = vec![0u8; need];
            match tokio::time::timeout(wait, self.stream.read(&mut tmp)).await {
                Ok(Ok(0)) => return Err(BodyReadErr::Truncated),
                Ok(Ok(n)) => out.extend_from_slice(&tmp[..n]),
                Ok(Err(_)) => return Err(BodyReadErr::Truncated),
                Err(_) => return Err(BodyReadErr::Timeout),
            }
        }
        Ok(out)
    }

    pub async fn write_all_timed(&mut self, mut data: &[u8]) -> std::io::Result<()> {
        if let (Some(seconds), None) = (self.visitor_reply, self.reply_deadline) {
            self.reply_deadline = Some(Instant::now() + seconds);
        }
        while !data.is_empty() {
            let (chunk, wait) = if let Some(dl) = self.reply_deadline {
                let now = Instant::now();
                if now >= dl {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "the reply exceeded its deadline",
                    ));
                }
                let take = data.len().min(VISITOR_WRITE_CHUNK);
                (&data[..take], dl - now)
            } else {
                // an inactivity bound, as proxy.py's socket timeout is: each piece gets ACTIVE_TIMEOUT, so a large
                // reply to a slow client (a 50 MB bundle at 1 Mbit/s) is never cut off at a total time
                (&data[..data.len().min(WRITE_PIECE)], ACTIVE_TIMEOUT)
            };
            match tokio::time::timeout(wait, self.stream.write_all(chunk)).await {
                Ok(Ok(())) => data = &data[chunk.len()..],
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "write timed out",
                    ))
                }
            }
        }
        Ok(())
    }

    pub async fn flush_timed(&mut self) -> std::io::Result<()> {
        let wait = if let Some(dl) = self.reply_deadline {
            let now = Instant::now();
            if now >= dl {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "the reply exceeded its deadline",
                ));
            }
            dl - now
        } else {
            ACTIVE_TIMEOUT
        };
        match tokio::time::timeout(wait, self.stream.flush()).await {
            Ok(res) => res,
            Err(_) => Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "flush timed out",
            )),
        }
    }

    pub async fn send_response(
        &mut self,
        code: u16,
        method: &str,
        headers: &[(String, String)],
        body: &[u8],
        content_length_override: Option<isize>,
    ) -> std::io::Result<()> {
        let mut head = Vec::with_capacity(512);
        write_status_and_headers(&mut head, code, headers, self.close_connection, body.len(), content_length_override);
        self.write_all_timed(&head).await?;
        if !method.eq_ignore_ascii_case("HEAD") && code != 204 && code != 304 && !body.is_empty() {
            self.write_all_timed(body).await?;
        }
        self.flush_timed().await
    }

    pub async fn send_response_head(
        &mut self,
        code: u16,
        headers: &[(String, String)],
    ) -> std::io::Result<()> {
        let mut head = Vec::with_capacity(512);
        let reason = reason_phrase(code);
        head.extend_from_slice(format!("HTTP/1.1 {code} {reason}\r\n").as_bytes());
        head.extend_from_slice(b"Server: gw\r\n");
        push_header_lines(&mut head, headers);
        head.extend_from_slice(b"X-Content-Type-Options: nosniff\r\n");
        head.extend_from_slice(b"Referrer-Policy: no-referrer\r\n");
        head.extend_from_slice(b"X-Frame-Options: SAMEORIGIN\r\n");
        if self.close_connection {
            head.extend_from_slice(b"Connection: close\r\n");
        }
        head.extend_from_slice(b"\r\n");
        self.write_all_timed(&head).await?;
        self.flush_timed().await
    }
}

pub fn write_status_and_headers(
    out: &mut Vec<u8>,
    code: u16,
    headers: &[(String, String)],
    close_connection: bool,
    body_len: usize,
    content_length_override: Option<isize>,
) {
    let reason = reason_phrase(code);
    out.extend_from_slice(format!("HTTP/1.1 {code} {reason}\r\n").as_bytes());
    out.extend_from_slice(b"Server: gw\r\n");
    push_header_lines(out, headers);
    if code != 204 && code != 304 {
        match content_length_override {
            None => {
                out.extend_from_slice(format!("Content-Length: {body_len}\r\n").as_bytes());
            }
            Some(n) if n >= 0 => {
                out.extend_from_slice(format!("Content-Length: {n}\r\n").as_bytes());
            }
            Some(_) => {}
        }
    }
    out.extend_from_slice(b"X-Content-Type-Options: nosniff\r\n");
    out.extend_from_slice(b"Referrer-Policy: no-referrer\r\n");
    out.extend_from_slice(b"X-Frame-Options: SAMEORIGIN\r\n");
    if close_connection {
        out.extend_from_slice(b"Connection: close\r\n");
    }
    out.extend_from_slice(b"\r\n");
}

pub fn reason_phrase(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        301 => "Moved Permanently",
        302 => "Found",
        304 => "Not Modified",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Content Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        100 => "Continue",
        203 => "Non-Authoritative Information",
        205 => "Reset Content",
        207 => "Multi-Status",
        300 => "Multiple Choices",
        303 => "See Other",
        406 => "Not Acceptable",
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        411 => "Length Required",
        412 => "Precondition Failed",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        416 => "Range Not Satisfiable",
        417 => "Expectation Failed",
        421 => "Misdirected Request",
        422 => "Unprocessable Content",
        423 => "Locked",
        424 => "Failed Dependency",
        425 => "Too Early",
        426 => "Upgrade Required",
        428 => "Precondition Required",
        451 => "Unavailable For Legal Reasons",
        505 => "HTTP Version Not Supported",
        507 => "Insufficient Storage",
        208 => "Already Reported",
        226 => "IM Used",
        305 => "Use Proxy",
        402 => "Payment Required",
        407 => "Proxy Authentication Required",
        418 => "I'm a Teapot",
        506 => "Variant Also Negotiates",
        508 => "Loop Detected",
        510 => "Not Extended",
        511 => "Network Authentication Required",
        // a code outside http.server's table goes out with no reason phrase, as http.server sends it
        _ => "",
    }
}

/// A header field or request target as text, one char per byte, as proxy.py's http.server reads it (latin-1), so
/// that every byte, those above 0x7f included, survives the trip through a String.
pub fn latin1_to_string(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| b as char).collect()
}

/// Append ``s`` as latin-1 bytes, the inverse of latin1_to_string. Writing such a String as UTF-8 would turn each
/// byte above 0x7f a client or a backend sent (a UTF-8 file name in Content-Disposition, say) into two. Every String
/// written to a socket here came from latin1_to_string or is ASCII, so no char is above U+00FF.
pub fn push_latin1(out: &mut Vec<u8>, s: &str) {
    out.extend(s.chars().map(|c| c as u32 as u8));
}

/// Append each (name, value) as a `name: value` line, as latin-1.
pub fn push_header_lines(out: &mut Vec<u8>, headers: &[(String, String)]) {
    for (k, v) in headers {
        push_latin1(out, k);
        out.extend_from_slice(b": ");
        push_latin1(out, v);
        out.extend_from_slice(b"\r\n");
    }
}

pub fn find_head_end(buf: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i < buf.len() {
        if buf[i] == b'\r' && i + 3 < buf.len() && &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, 4));
        }
        if buf[i] == b'\n' && i + 1 < buf.len() && buf[i + 1] == b'\n' {
            return Some((i, 2));
        }
        i += 1;
    }
    None
}

fn is_token_byte(b: u8) -> bool {
    matches!(
        b,
        b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b'!'
            | b'#'
            | b'$'
            | b'%'
            | b'&'
            | b'\''
            | b'*'
            | b'+'
            | b'-'
            | b'.'
            | b'^'
            | b'_'
            | b'`'
            | b'|'
            | b'~'
    )
}

fn parse_head_bytes(head: &[u8], close_connection: &mut bool) -> ReadHead {
    let line_end = head.iter().position(|&b| b == b'\n').unwrap_or(head.len());
    let mut req_line = &head[..line_end];
    if req_line.ends_with(b"\r") {
        req_line = &req_line[..req_line.len() - 1];
    }
    if req_line.iter().any(|&b| b == b'\r' || b == 0) {
        *close_connection = true;
        return ReadHead::BadRequest(400);
    }

    let words: Vec<&[u8]> = req_line
        .split(|&b| b == b' ' || b == b'\t')
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() == 2 {
        // HTTP/0.9 or malformed line split by embedded LF: close cleanly without framing.
        *close_connection = true;
        return ReadHead::Close;
    }
    if words.len() != 3 {
        *close_connection = true;
        return ReadHead::BadRequest(400);
    }
    let method_b = words[0];
    let target_b = words[1];
    let ver_b = words[2];
    // The line is split on spaces and tabs only, so a byte such as \x0b stays in the target, where a Python backend's
    // str.split() would take it for whitespace ("/mcp\x0b" is "/mcp" there). So a target of anything but printable
    // ASCII is refused here, before any check, 100 Continue or body read (proxy_request keeps the same rule).
    if !target_b.iter().all(|b| (0x21..=0x7e).contains(b)) {
        *close_connection = true;
        return ReadHead::BadRequest(400);
    }
    if method_b.is_empty() || !method_b.iter().all(|&b| is_token_byte(b)) {
        *close_connection = true;
        return ReadHead::BadRequest(400);
    }
    // The version is HTTP/1.x written as RFC 9112 writes it, one digit each; anything else gets a 400. proxy.py's
    // http.server takes up to 10 digits each but compares versions as strings, so "HTTP/1.01" is below "HTTP/1.1"
    // there; with one digit the two readings agree (README, "kg-edge, the Rust gateway").
    let min = match ver_b.strip_prefix(b"HTTP/1.") {
        Some(&[d]) if d.is_ascii_digit() => d - b'0',
        _ => {
            *close_connection = true;
            return ReadHead::BadRequest(400);
        }
    };

    let mut headers_vec = Vec::new();
    if line_end < head.len() {
        let mut hdr_slice = Vec::with_capacity(head.len() - line_end + 4);
        hdr_slice.extend_from_slice(&head[line_end + 1..]);
        hdr_slice.extend_from_slice(b"\r\n\r\n");
        let mut raw_hdrs = [httparse::EMPTY_HEADER; MAX_HEADERS];
        match httparse::parse_headers(&hdr_slice, &mut raw_hdrs) {
            Ok(httparse::Status::Complete((_, parsed))) => {
                for h in parsed {
                    headers_vec.push((h.name.to_string(), latin1_to_string(h.value)));
                }
            }
            Err(httparse::Error::TooManyHeaders) => {
                *close_connection = true;
                return ReadHead::BadRequest(431);
            }
            _ => {
                *close_connection = true;
                return ReadHead::BadRequest(400);
            }
        }
    }

    let method = latin1_to_string(method_b);
    let target = latin1_to_string(target_b);
    let req = ParsedRequest {
        method,
        target,
        version_minor: min,
        headers: headers_vec,
    };

    let conn_tokens = req.connection_tokens();
    if min == 0 {
        *close_connection = !conn_tokens.iter().any(|t| t == "keep-alive");
    } else {
        *close_connection = conn_tokens.iter().any(|t| t == "close");
    }

    ReadHead::Request(req)
}
