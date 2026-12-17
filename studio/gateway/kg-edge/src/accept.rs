use std::net::{IpAddr, Shutdown, SocketAddr, ToSocketAddrs};
use std::sync::Arc;

use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::Instant;
use tokio_rustls::TlsAcceptor;

use crate::config::{Config, ACCEPT_POLL, ACCEPT_WAIT, TLS_HANDSHAKE_TIMEOUT};
use crate::http1::{ConnStream, HttpConn, ReadHead};
use crate::router::route_request;
use crate::state::{GatewayState, PerAddrGuard};

fn is_counted_accept_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.octets()[0] != 127,
        IpAddr::V6(v6) => !v6.is_loopback(),
    }
}

pub fn bind_listener(cfg: &Config) -> Result<TcpListener, String> {
    let addr: SocketAddr = (cfg.bind.as_str(), cfg.port)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve bind '{}:{}': {e}", cfg.bind, cfg.port))?
        .next()
        .ok_or_else(|| format!("cannot resolve bind '{}:{}'", cfg.bind, cfg.port))?;

    let domain = Domain::for_address(addr);
    let sock = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))
        .map_err(|e| format!("socket() failed: {e}"))?;
    sock.set_reuse_address(true)
        .map_err(|e| format!("SO_REUSEADDR failed: {e}"))?;
    sock.set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking failed: {e}"))?;
    sock.bind(&addr.into())
        .map_err(|e| format!("bind({}:{}) failed: {e}", cfg.bind, cfg.port))?;
    sock.listen(cfg.max_connections.max(128) as i32)
        .map_err(|e| format!("listen() failed: {e}"))?;

    let std_listener: std::net::TcpListener = sock.into();
    TcpListener::from_std(std_listener)
        .map_err(|e| format!("TcpListener::from_std failed: {e}"))
}

fn close_rejected_stream(stream: TcpStream) {
    if let Ok(std_sock) = stream.into_std() {
        let _ = std_sock.shutdown(Shutdown::Both);
    }
}

/// Take a place for a new connection from `peer_ip` (GatewayState::try_admit), or count it as closed at accept and
/// say None, as proxy.py's GatewayServer._admit does. Past either cap the connection waits up to ACCEPT_WAIT
/// for a place: a connection that ends frees one, and once an idle one may be evicted for it (evict_idle), one is. At
/// most as many connections wait as there are slots, and one past them is refused at once.
async fn admit(
    state: &Arc<GatewayState>,
    peer_ip: IpAddr,
    counted: bool,
) -> Option<(PerAddrGuard, OwnedSemaphorePermit)> {
    let deadline = Instant::now() + ACCEPT_WAIT;
    let mut waiting = None;
    let mut evicted = false;
    loop {
        // made before the try, so a connection that ends after it still wakes this wait
        let freed = state.slot_notify.notified();
        let by_total = match state.try_admit(peer_ip, counted) {
            Ok(admitted) => return Some(admitted),
            Err(by_total) => by_total,
        };
        if waiting.is_none() {
            waiting = state.try_wait();
        }
        if waiting.is_none() || Instant::now() >= deadline {
            state.record_closed_at_accept(by_total);
            return None;
        }
        evicted = evicted || state.evict_idle(peer_ip, !by_total);
        // woken when a connection ends, and at least every ACCEPT_POLL, as an idle one may come of age
        let _ = tokio::time::timeout_at(deadline.min(Instant::now() + ACCEPT_POLL), freed).await;
    }
}

pub async fn run_server(
    listener: TcpListener,
    state: Arc<GatewayState>,
    tls: Option<TlsAcceptor>,
) {
    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();

    loop {
        let accepted = if let Some(ref mut term) = sigterm {
            tokio::select! {
                res = listener.accept() => res,
                _ = term.recv() => break,
                _ = tokio::signal::ctrl_c() => break,
            }
        } else {
            tokio::select! {
                res = listener.accept() => res,
                _ = tokio::signal::ctrl_c() => break,
            }
        };

        let (stream, peer) = match accepted {
            Ok(pair) => pair,
            // out of descriptors or memory: the same error comes back at once, so wait rather than spin on it
            Err(_) => {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                continue;
            }
        };

        // an IPv4 client on a dual-stack bind (::ffff:a.b.c.d) as its IPv4 address
        let peer_ip = peer.ip().to_canonical();
        let counted = is_counted_accept_ip(peer_ip);
        let st = Arc::clone(&state);
        let tls_acc = tls.clone();
        // the connection's own task admits it, so its wait for a place never holds up the accept loop
        tokio::spawn(async move {
            let Some((_addr_guard, _slot_permit)) = admit(&st, peer_ip, counted).await else {
                close_rejected_stream(stream);
                return;
            };
            let _ = stream.set_nodelay(true);
            let conn_stream = if let Some(acceptor) = tls_acc {
                // the handshake waits on the client, so meanwhile the connection may be evicted, as one that has
                // served no request yet
                let (_entry, evicted) = st.register_idle(peer_ip, false);
                let handshake = tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(stream));
                tokio::select! {
                    _ = evicted => return,
                    shaken = handshake => match shaken {
                        Ok(Ok(tls_s)) => ConnStream::Tls(Box::new(tls_s)),
                        _ => return,
                    },
                }
            } else {
                ConnStream::Plain(stream)
            };

            let mut conn = HttpConn::new(conn_stream, peer_ip);
            let mut served: usize = 0;
            loop {
                // until its next request's first bytes come, the connection may be evicted when the gateway is full
                let evictable = conn
                    .read_buf
                    .is_empty()
                    .then(|| st.register_idle(peer_ip, served >= 1));
                match conn.read_head(evictable).await {
                    ReadHead::Request(req) => {
                        route_request(&st, &mut conn, &req).await;
                        if conn.close_connection {
                            break;
                        }
                        served += 1;
                    }
                    ReadHead::BadRequest(code) => {
                        conn.close_connection = true;
                        let _ = conn.send_response(code, "GET", &[], b"", None).await;
                        break;
                    }
                    ReadHead::Close => break,
                }
            }
        });
    }

    drop(listener);
    state.flush_logs_on_shutdown();
}
