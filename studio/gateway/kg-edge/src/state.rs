use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, Ipv6Addr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use ring::hmac;
use tokio::sync::{oneshot, Notify, OwnedSemaphorePermit, Semaphore};

const IDLE_BEFORE_EVICT: Duration = Duration::from_secs(1);
const BODY_BUDGET_BYTES: usize = 512 * 1024 * 1024;
const BODY_BUDGET_PER_ADDR_BYTES: usize = 64 * 1024 * 1024;

use crate::config::{
    account_requests_max, account_waiters_max, Config, BASIC_FORGET, BASIC_FREE, BASIC_MAX_KEYS,
    BASIC_NAME_FAILS, BASIC_WAIT_MAX, CLOSED_LOG_WINDOW, GATE_CACHE_MAX, JOIN_FAIL_LIMIT,
    JOIN_FAIL_MAX_ADDRS, JOIN_FAIL_WINDOW, PREVIEW_ASKING_MAX, PREVIEW_GRACE, PREVIEW_TTL,
    VISITOR_MAX_ADDRS, VISITOR_SEATS_PER_ADDRESS, VISITOR_WINDOW,
};
use crate::crypto::sha256_hex;

/// An insertion-ordered bounded map matching Python 3.7+ `dict` pop-and-reinsert LRU eviction.
struct BoundedOrderMap<V> {
    map: HashMap<String, (u64, V)>,
    order: VecDeque<(u64, String)>,
    seq: u64,
    cap: usize,
}

impl<V> BoundedOrderMap<V> {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            seq: 0,
            cap,
        }
    }

    fn get(&self, key: &str) -> Option<&V> {
        self.map.get(key).map(|(_, v)| v)
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.map.get_mut(key).map(|(_, v)| v)
    }

    fn pop(&mut self, key: &str) -> Option<V> {
        self.map.remove(key).map(|(_, v)| v)
    }

    fn insert_at_end(&mut self, key: String, val: V) {
        self.seq = self.seq.wrapping_add(1);
        let s = self.seq;
        self.map.insert(key.clone(), (s, val));
        self.order.push_back((s, key));
        while self.map.len() > self.cap {
            let Some((old_seq, old_key)) = self.order.pop_front() else {
                break;
            };
            if let Some(&(cur_seq, _)) = self.map.get(&old_key) {
                if cur_seq == old_seq {
                    self.map.remove(&old_key);
                }
            }
        }
        // A key popped and put back leaves its old place in `order` behind, which the cap above never counts, so one
        // busy address (a visitor's every request re-inserts its count) would grow `order` without end. Drop the
        // stale places once they outnumber the live ones.
        if self.order.len() > 2 * self.map.len() + 64 {
            let map = &self.map;
            self.order
                .retain(|(seq, key)| map.get(key).is_some_and(|(cur, _)| cur == seq));
        }
    }

    /// Drop the keys put in longest ago while `old` says so of their values, up to the first that it does not.
    fn drop_oldest_while(&mut self, old: impl Fn(&V) -> bool) {
        while let Some((seq, key)) = self.order.front() {
            if let Some((_, val)) = self.map.get(key).filter(|(cur, _)| cur == seq) {
                if !old(val) {
                    return;
                }
                self.map.remove(key);
            }
            self.order.pop_front(); // its key's, or a place its key left behind
        }
    }
}

struct WindowRow {
    start: Instant,
    count: usize,
}

struct CountsState {
    visits: BoundedOrderMap<WindowRow>,
    gate_asks: BoundedOrderMap<WindowRow>,
    preview_asks: BoundedOrderMap<WindowRow>,
}

impl CountsState {
    fn new() -> Self {
        Self {
            visits: BoundedOrderMap::new(VISITOR_MAX_ADDRS),
            gate_asks: BoundedOrderMap::new(VISITOR_MAX_ADDRS),
            preview_asks: BoundedOrderMap::new(VISITOR_MAX_ADDRS),
        }
    }
}

/// Count one request from `addr` in `table` and say which window it was counted in (when it started), which a
/// refund names; or None when that window already holds `limit`.
fn take_from(table: &mut BoundedOrderMap<WindowRow>, addr: &str, limit: usize) -> Option<Instant> {
    let now = Instant::now();
    let mut row = match table.pop(addr) {
        Some(r) if now.duration_since(r.start) < VISITOR_WINDOW => r,
        _ => WindowRow {
            start: now,
            count: 0,
        },
    };
    let counted = (row.count < limit).then(|| {
        row.count += 1;
        row.start
    });
    table.insert_at_end(addr.to_string(), row);
    counted
}

/// Give back one count to the window that started at `window`, while it is still the address's: a refund that comes
/// after that window ended never takes a count from the next one.
fn give_back_to(table: &mut BoundedOrderMap<WindowRow>, addr: &str, window: Instant) {
    if let Some(row) = table.get_mut(addr) {
        if row.start == window && row.count > 0 {
            row.count -= 1;
        }
    }
}

/// The address a client is counted under in every per-address limit: an IPv4 address as it is, and an IPv6 address by
/// its /64 network, the least one home or mobile line is given, so the addresses of one line share one count, as the
/// clients behind one IPv4 address do. Every GatewayState method that keys a per-address table applies it, so no
/// caller can miss it. X-Forwarded-For keeps the whole address (relay.rs), and proxy.py listens on IPv4 only.
fn count_ip(ip: IpAddr) -> IpAddr {
    // an IPv4 client on a dual-stack bind is ::ffff:a.b.c.d, counted as its IPv4 address
    match ip.to_canonical() {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => IpAddr::V6(Ipv6Addr::from(u128::from(v6) & (u128::MAX << 64))),
    }
}

/// count_ip for an address the router holds as text (HttpConn.client_ip, always an address).
fn count_key(addr: &str) -> String {
    addr.parse::<IpAddr>().map_or_else(|_| addr.to_string(), |ip| count_ip(ip).to_string())
}

/// The address a client's wrong Basic logins are counted under: count_key's, but an IPv6 address by its /48, as the
/// door counts wrong passwords (door_logins.wide_network_of), because a home line is often given a /56 and a site a
/// /48, each of them hundreds of /64s, and these counts must not be walked around.
fn basic_count_key(addr: &str) -> String {
    match addr.parse::<IpAddr>().map(|ip| ip.to_canonical()) {
        Ok(IpAddr::V6(v6)) => Ipv6Addr::from(u128::from(v6) & (u128::MAX << 80)).to_string(),
        _ => count_key(addr),
    }
}

/// What a request's Basic login came to (router.rs basic), decided once per request, because deciding counts the try.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Basic {
    /// no Basic header, or one that does not decode
    None,
    Right,
    Wrong,
    /// held before its password was compared: the seconds to wait, as basic_retry_after rounds them (to whole
    /// milliseconds, half up, then up to whole seconds, at least 1)
    Held(u64),
}

/// A gateway's counts of wrong Basic logins, by the rules at config.rs BASIC_FREE, in studio/cloud's
/// door_logins.NameTries' shape: the waits of each address on each username, and the counts in the window of each
/// address and of each username, with the tag of each address's last wrong password on each username beside them. Each try is decided whole under GatewayState's lock on it (decide), its compare
/// included, so tries sent at the same moment are held exactly as tries sent one after another. Each table keeps at
/// most BASIC_MAX_KEYS keys, dropping the one used longest ago, and the counts live in memory, so a restart forgets
/// them. proxy.py _BasicTries is the same. It also keeps the log line's counts and throttle (GatewayState::log_basic).
struct BasicTries {
    /// "<name> <address>" -> (wrong tries in a row on the name from the address, when the last came)
    waits: BoundedOrderMap<(u32, Instant)>,
    /// "address <address>" or "name <name>" -> the times of its wrong tries in the window, oldest first
    counts: BoundedOrderMap<Vec<Instant>>,
    /// "<name> <address>" -> (the basic_wrong_tag of its last counted wrong password, when that try came), oldest
    /// first: a tag is set only by a counted wrong try and never moved, so decide drops the old ones from the front
    tags: BoundedOrderMap<(WrongTag, Instant)>,
    /// basic_wrong_tag's key, made when the gateway starts and kept in memory only
    tag_key: hmac::Key,
    wrong: u64,
    held: u64,
    quiet_until: Option<Instant>,
    timer_armed: bool,
    closing: bool,
}

impl BasicTries {
    /// Tables of at most `max_keys` keys each: BASIC_MAX_KEYS, or fewer in a test.
    fn new(max_keys: usize) -> Self {
        let random = ring::rand::SystemRandom::new();
        Self {
            waits: BoundedOrderMap::new(max_keys),
            counts: BoundedOrderMap::new(max_keys),
            tags: BoundedOrderMap::new(max_keys),
            tag_key: hmac::Key::generate(hmac::HMAC_SHA256, &random).expect("the system's random source failed"),
            wrong: 0,
            held: 0,
            quiet_until: None,
            timer_armed: false,
            closing: false,
        }
    }

    /// The times of `key` still in the window, kept as its count and made the most recent key.
    fn window(&mut self, key: &str, now: Instant) -> Vec<Instant> {
        let times: Vec<Instant> = self
            .counts
            .pop(key)
            .unwrap_or_default()
            .into_iter()
            .filter(|&t| now.duration_since(t) < JOIN_FAIL_WINDOW)
            .collect();
        if !times.is_empty() {
            self.counts.insert_at_end(key.to_string(), times.clone());
        }
        times
    }

    /// Decide one Basic try of the username whose hash is `name`, with the password `pass`, from the client address
    /// `addr`, at `now`: Held, with the longest of the holds on the address, without calling `right_login`; else Right
    /// or Wrong, from `right_login()`, the constant-time compare. A wrong try is counted in its address's window, and
    /// in the username's when the address had already failed on it, and grows its address's run on the name, unless
    /// its password is the one the address last got wrong on the name in the last BASIC_FORGET, right logins in
    /// between included: such a repeat is Wrong and counted nowhere, so a tab that keeps sending a password from
    /// before a change counts once. A right login starts its address over on the name and is never tagged. The
    /// address is counted by basic_count_key, so an IPv6 client by its /48.
    fn decide(
        &mut self,
        name: &str,
        addr: &str,
        now: Instant,
        pass: &str,
        right_login: impl FnOnce() -> bool,
    ) -> Basic {
        // a tag goes when its wrong try is forgotten, as its address's run on the name is
        self.tags.drop_oldest_while(|&(_, at)| now.duration_since(at) >= BASIC_FORGET);
        let address = basic_count_key(addr);
        let mut hold = Duration::ZERO;
        let wait_key = format!("{name} {address}");
        let wait = self.waits.pop(&wait_key).filter(|&(_, last)| now.duration_since(last) < BASIC_FORGET);
        if let Some((wrong, last)) = wait {
            self.waits.insert_at_end(wait_key.clone(), (wrong, last)); // and it is the most recent key again
            hold = (last + basic_wait_after(wrong)).saturating_duration_since(now);
        }
        // each rule: its key, its limit, and when it stops applying to this address at the latest
        let mut rules = vec![(format!("address {address}"), JOIN_FAIL_LIMIT, None)];
        if let Some((_, last)) = wait {
            // an address that failed on the name before, until that is forgotten
            rules.push((format!("name {name}"), BASIC_NAME_FAILS, Some(last + BASIC_FORGET)));
        }
        let mut windows = Vec::new();
        for (key, limit, until) in &rules {
            let times = self.window(key, now);
            if times.len() >= *limit {
                let end = times[0] + JOIN_FAIL_WINDOW;
                let end = until.map_or(end, |forgotten| end.min(forgotten));
                hold = hold.max(end.saturating_duration_since(now));
            }
            windows.push(times);
        }
        if !hold.is_zero() {
            return Basic::Held(basic_retry_after(hold));
        }
        if right_login() {
            self.waits.pop(&wait_key);
            return Basic::Right;
        }
        let tag = basic_wrong_tag(&self.tag_key, pass);
        if self.tags.get(&wait_key).is_some_and(|&(last_tag, _)| last_tag == tag) {
            return Basic::Wrong; // the same wrong password again: counted once
        }
        for ((key, _, _), mut times) in rules.into_iter().zip(windows) {
            times.push(now);
            self.counts.insert_at_end(key, times);
        }
        self.waits.insert_at_end(wait_key.clone(), (wait.map_or(0, |(wrong, _)| wrong) + 1, now));
        self.tags.pop(&wait_key);
        self.tags.insert_at_end(wait_key, (tag, now));
        Basic::Wrong
    }

    /// The log line for the tries counted since the last one, or None when there were none; the next may follow
    /// CLOSED_LOG_WINDOW after it. It never names an address or a username.
    fn take_line(&mut self, now: Instant) -> Option<String> {
        if self.wrong == 0 && self.held == 0 {
            return None;
        }
        let line = format!(
            "gateway: wrong Basic logins since the last such line: {} wrong, {} held",
            self.wrong, self.held
        );
        self.wrong = 0;
        self.held = 0;
        self.quiet_until = Some(now + CLOSED_LOG_WINDOW);
        Some(line)
    }
}

/// The tag of a wrong Basic password, which tells a repeat of the last wrong one from a new one (BasicTries::decide).
type WrongTag = [u8; 16];

/// A wrong login's password tag: the first 128 bits of its HMAC-SHA256 under BasicTries' key, which is made when the gateway
/// starts and kept in memory only, so no table holds a password, or a hash that a guess could be checked against away
/// from this process. It is never logged (proxy.py _BasicTries._wrong_tag).
fn basic_wrong_tag(key: &hmac::Key, pass: &str) -> WrongTag {
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&hmac::sign(key, pass.as_bytes()).as_ref()[..16]);
    tag
}

/// The time between an address's `wrong`-th wrong try in a row on a username and its next try (proxy.py
/// _BasicTries.wait_after).
fn basic_wait_after(wrong: u32) -> Duration {
    if wrong <= BASIC_FREE {
        return Duration::ZERO;
    }
    Duration::from_secs(1u64 << (wrong - BASIC_FREE - 1).min(10)).min(BASIC_WAIT_MAX)
}

/// The Retry-After of a hold: rounded to whole milliseconds, half up, then up to whole seconds, at least 1 (proxy.py
/// _BasicTries.retry_after, which takes the hold in integer nanoseconds and rounds it the same way).
fn basic_retry_after(hold: Duration) -> u64 {
    let ms = (hold.as_nanos() + 500_000) / 1_000_000;
    (((ms + 999) / 1000) as u64).max(1)
}

struct GateState {
    gate_cache: BoundedOrderMap<(Instant, String)>,
    /// Preserves insertion order for `_preview_push_out` (max 1024 entries).
    preview_gate: Vec<(String, Instant, bool)>,
    no_preview_cookie: String,
}

impl GateState {
    fn new() -> Self {
        Self {
            gate_cache: BoundedOrderMap::new(GATE_CACHE_MAX),
            preview_gate: Vec::new(),
            no_preview_cookie: sha256_hex(b""),
        }
    }

    fn preview_push_out_idx(&self, kept: &str, kept_ok: bool, now: Instant) -> usize {
        let mut oldest_yes: Option<usize> = None;
        let mut kept_idx: Option<usize> = None;
        for (idx, (key, fresh_until, ok)) in self.preview_gate.iter().enumerate() {
            if key == kept {
                kept_idx = Some(idx);
                continue;
            }
            if key == &self.no_preview_cookie {
                continue;
            }
            if !*ok || (*fresh_until + PREVIEW_GRACE) <= now {
                return idx;
            }
            if oldest_yes.is_none() {
                oldest_yes = Some(idx);
            }
        }
        if oldest_yes.is_none() || (!kept_ok && kept != self.no_preview_cookie) {
            kept_idx.unwrap_or(self.preview_gate.len().saturating_sub(1))
        } else {
            oldest_yes.unwrap_or(0)
        }
    }
}

pub struct SeatGuard {
    state: Arc<GatewayState>,
    addr: Option<String>,
    since: Instant,
    _permit: OwnedSemaphorePermit,
}

impl SeatGuard {
    pub fn since(&self) -> Instant {
        self.since
    }
}

impl Drop for SeatGuard {
    fn drop(&mut self) {
        if let Some(addr) = self.addr.take() {
            let mut seated = self.state.seated_by_addr.lock();
            if let Some(c) = seated.get_mut(&addr) {
                *c = c.saturating_sub(1);
                if *c == 0 {
                    seated.remove(&addr);
                }
            }
        }
    }
}

pub struct PerAddrGuard {
    state: Arc<GatewayState>,
    addr: IpAddr,
    counted: bool,
    released: bool,
}

impl Drop for PerAddrGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            let mut inner = self.state.accept_state.lock();
            if self.counted {
                if let Some(c) = inner.per_addr.get_mut(&self.addr) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        inner.per_addr.remove(&self.addr);
                    }
                }
            }
            if let Some(c) = inner.conn_counts.get_mut(&self.addr) {
                *c = c.saturating_sub(1);
                if *c == 0 {
                    inner.conn_counts.remove(&self.addr);
                }
            }
            drop(inner);
            self.state.slot_notify.notify_waiters();
        }
    }
}

/// One account's requests: how many hold one of its places, and how many wait for one.
#[derive(Default)]
struct AccountRequests {
    held: usize,
    waiting: usize,
}

/// What a person's request gets when it asks for one of its account's places (GatewayState::account_turn).
pub enum AccountTurn {
    /// a place, held while the request is handled
    Place(AccountGuard),
    /// a turn to wait for a place until the deadline
    Wait(AccountWaiter),
    /// neither: every place is held and account_waiters_max of the account's requests wait already, or the deadline
    /// has passed
    Full,
}

/// One of an account's places, which a request let in by that person's cookie holds while it is handled
/// (account_turn), given back when dropped, which wakes the requests waiting for one (account_freed).
pub struct AccountGuard {
    state: Arc<GatewayState>,
    account: String,
}

impl Drop for AccountGuard {
    fn drop(&mut self) {
        self.state.count_account(&self.account, |requests| requests.held -= 1);
        self.state.account_freed.notify_waiters();
    }
}

/// A request's turn to wait for one of its account's places until `deadline` (account_turn). It is counted among the
/// account's waiters until it takes a place (try_take) or is dropped.
pub struct AccountWaiter {
    state: Arc<GatewayState>,
    account: String,
    deadline: tokio::time::Instant,
    waiting: bool,
}

impl AccountWaiter {
    /// A place one of the account's requests gave back, or None while every place is held, and always once the
    /// deadline has passed. The clock is read, the place taken and the waiter's turn given back in one step under the
    /// account lock, as proxy.py's Handler._take_account_place does under its condition: so a place given back after
    /// the deadline is never taken, and a request arriving meanwhile never counts this request among the waiters
    /// after it holds a place.
    pub fn try_take(&mut self) -> Option<AccountGuard> {
        let state = &self.state;
        let mut by_account = state.by_account.lock();
        if !self.waiting || tokio::time::Instant::now() >= self.deadline {
            return None;
        }
        let requests = by_account.get_mut(&self.account)?;
        if requests.held >= account_requests_max(state.cfg.max_connections) {
            return None;
        }
        requests.held += 1;
        requests.waiting -= 1;
        self.waiting = false;
        Some(AccountGuard {
            state: Arc::clone(state),
            account: self.account.clone(),
        })
    }
}

impl Drop for AccountWaiter {
    fn drop(&mut self) {
        if self.waiting {
            self.state.count_account(&self.account, |requests| requests.waiting -= 1);
        }
    }
}

pub struct IdleGuard {
    state: Arc<GatewayState>,
    id: u64,
}

impl Drop for IdleGuard {
    fn drop(&mut self) {
        self.state.accept_state.lock().idle.remove(&self.id);
    }
}

pub struct BodyBudgetGuard {
    state: Arc<GatewayState>,
    addr: Option<IpAddr>,
    bytes: usize,
}

impl Drop for BodyBudgetGuard {
    fn drop(&mut self) {
        let mut inner = self.state.accept_state.lock();
        inner.body_bytes = inner.body_bytes.saturating_sub(self.bytes);
        if let Some(addr) = self.addr {
            if let Some(c) = inner.body_per_addr.get_mut(&addr) {
                *c = c.saturating_sub(self.bytes);
                if *c == 0 {
                    inner.body_per_addr.remove(&addr);
                }
            }
        }
    }
}

/// One of the connections waiting for its client, in its TLS handshake or for a request (register_idle).
pub struct IdleEntry {
    pub since: Instant,
    pub addr: IpAddr,
    /// whether it has answered a request already
    pub served: bool,
    pub evict_tx: oneshot::Sender<()>,
}

/// A new connection's place among those waiting for a place (try_wait), given back when dropped.
pub struct WaitPlace {
    state: Arc<GatewayState>,
}

impl Drop for WaitPlace {
    fn drop(&mut self) {
        self.state.accept_state.lock().waiting -= 1;
    }
}

pub struct AcceptInner {
    pub per_addr: HashMap<IpAddr, usize>,
    /// the admitted connections by address, loopback's included
    pub conn_counts: HashMap<IpAddr, usize>,
    pub idle: HashMap<u64, IdleEntry>,
    pub next_idle_id: u64,
    /// the new connections waiting for a place (accept.rs admit)
    pub waiting: usize,
    pub body_bytes: usize,
    pub body_per_addr: HashMap<IpAddr, usize>,
    pub closed_total: u64,
    pub closed_address: u64,
    pub quiet_until: Option<Instant>,
    pub timer_armed: bool,
    pub closing: bool,
}

pub struct GatewayState {
    pub cfg: Config,
    pub slots: Arc<Semaphore>,
    pub accept_state: Mutex<AcceptInner>,
    pub slot_notify: Notify,
    pub shutdown_notify: Notify,
    join_fails: Mutex<BoundedOrderMap<Vec<Instant>>>,
    basic: Mutex<BasicTries>,
    gate: Mutex<GateState>,
    counts: Mutex<CountsState>,
    pub preview_asking: Semaphore,
    /// gate calls for session cookies in flight (config.rs gate_asking_max)
    pub gate_asking: Semaphore,
    pub visitor_seats: Arc<Semaphore>,
    pub visitor_passes: Arc<Semaphore>,
    pub visitor_waits: Arc<Semaphore>,
    seated_by_addr: Mutex<HashMap<String, usize>>,
    /// the requests holding and waiting for a place of each account a person's cookie was confirmed as (account_turn)
    by_account: Mutex<HashMap<String, AccountRequests>>,
    /// notified when a request gives its account's place back (router.rs account_place waits on it)
    pub account_freed: Notify,
}

impl GatewayState {
    pub fn new(cfg: Config) -> Arc<Self> {
        let slots = Arc::new(Semaphore::new(cfg.max_connections));
        let visitor_seats = Arc::new(Semaphore::new(cfg.visitor_seats));
        let visitor_passes = Arc::new(Semaphore::new(cfg.visitor_passes));
        let visitor_waits = Arc::new(Semaphore::new(cfg.visitor_waits));
        let gate_asking = Semaphore::new(cfg.limits.gate_asking_max);
        Arc::new(Self {
            cfg,
            slots,
            accept_state: Mutex::new(AcceptInner {
                per_addr: HashMap::new(),
                conn_counts: HashMap::new(),
                idle: HashMap::new(),
                next_idle_id: 0,
                waiting: 0,
                body_bytes: 0,
                body_per_addr: HashMap::new(),
                closed_total: 0,
                closed_address: 0,
                quiet_until: None,
                timer_armed: false,
                closing: false,
            }),
            slot_notify: Notify::new(),
            shutdown_notify: Notify::new(),
            join_fails: Mutex::new(BoundedOrderMap::new(JOIN_FAIL_MAX_ADDRS)),
            basic: Mutex::new(BasicTries::new(BASIC_MAX_KEYS)),
            gate: Mutex::new(GateState::new()),
            counts: Mutex::new(CountsState::new()),
            preview_asking: Semaphore::new(PREVIEW_ASKING_MAX),
            gate_asking,
            visitor_seats,
            visitor_passes,
            visitor_waits,
            seated_by_addr: Mutex::new(HashMap::new()),
            by_account: Mutex::new(HashMap::new()),
            account_freed: Notify::new(),
        })
    }

    /// A place for one more request of `account`, the account the door's gate confirmed a person's cookie as, held
    /// while the request is handled; when its requests hold account_requests_max places already, a turn to wait for
    /// one until `deadline`; and when account_waiters_max of them wait already too, or `deadline` has passed, neither.
    /// Every address counts, loopback's too: behind Funnel every client is 127.0.0.1, but an account is one person's.
    /// The clock is read under the account lock before the place is taken, as in every later try (AccountWaiter's
    /// try_take) and in proxy.py's Handler._take_account_place. The waiters' bound keeps a quarter of the connection
    /// cap, rounded down, clear of any one account's requests being handled or waiting, though not of its other
    /// connections (README.md; config.rs account_waiters_max).
    pub fn account_turn(
        self: &Arc<Self>,
        account: &str,
        deadline: tokio::time::Instant,
    ) -> AccountTurn {
        let mut by_account = self.by_account.lock();
        if tokio::time::Instant::now() >= deadline {
            return AccountTurn::Full;
        }
        let requests = by_account.entry(account.to_string()).or_default();
        if requests.held < account_requests_max(self.cfg.max_connections) {
            requests.held += 1;
            return AccountTurn::Place(AccountGuard {
                state: Arc::clone(self),
                account: account.to_string(),
            });
        }
        if requests.waiting >= account_waiters_max(self.cfg.max_connections) {
            return AccountTurn::Full;
        }
        requests.waiting += 1;
        AccountTurn::Wait(AccountWaiter {
            state: Arc::clone(self),
            account: account.to_string(),
            deadline,
            waiting: true,
        })
    }

    /// Change `account`'s counts, and forget the account once none of its requests holds or waits for a place.
    fn count_account(&self, account: &str, change: impl FnOnce(&mut AccountRequests)) {
        let mut by_account = self.by_account.lock();
        if let Some(requests) = by_account.get_mut(account) {
            change(requests);
            if requests.held == 0 && requests.waiting == 0 {
                by_account.remove(account);
            }
        }
    }

    /// A place for a new connection from `addr`: one of its address's max_per_address when it is `counted`, and a
    /// slot, both or neither, as proxy.py's GatewayServer._admit takes them. Err says which cap is full: true for the
    /// slots, false for the address's.
    pub fn try_admit(
        self: &Arc<Self>,
        addr: IpAddr,
        counted: bool,
    ) -> Result<(PerAddrGuard, OwnedSemaphorePermit), bool> {
        let addr = count_ip(addr);
        let mut inner = self.accept_state.lock();
        if counted && inner.per_addr.get(&addr).copied().unwrap_or(0) >= self.cfg.max_per_address {
            return Err(false);
        }
        let permit = Arc::clone(&self.slots).try_acquire_owned().map_err(|_| true)?;
        if counted {
            *inner.per_addr.entry(addr).or_insert(0) += 1;
        }
        *inner.conn_counts.entry(addr).or_insert(0) += 1;
        let guard = PerAddrGuard {
            state: Arc::clone(self),
            addr,
            counted,
            released: false,
        };
        Ok((guard, permit))
    }

    /// A place among the new connections that wait for a place, or None when as many wait as there are slots, so a
    /// flood of them holds no more than the admitted ones do.
    pub fn try_wait(self: &Arc<Self>) -> Option<WaitPlace> {
        let mut inner = self.accept_state.lock();
        if inner.waiting >= self.cfg.max_connections {
            return None;
        }
        inner.waiting += 1;
        Some(WaitPlace {
            state: Arc::clone(self),
        })
    }

    /// Mark a connection from `addr` as waiting for its client, in its TLS handshake or for a request, so that it may
    /// be evicted (evict_idle) until the guard is dropped, which the receiver then hears; `served` says it has answered
    /// a request already.
    pub fn register_idle(
        self: &Arc<Self>,
        addr: IpAddr,
        served: bool,
    ) -> (IdleGuard, oneshot::Receiver<()>) {
        let (tx, rx) = oneshot::channel();
        let mut inner = self.accept_state.lock();
        inner.next_idle_id = inner.next_idle_id.wrapping_add(1);
        let id = inner.next_idle_id;
        inner.idle.insert(
            id,
            IdleEntry {
                since: Instant::now(),
                addr: count_ip(addr),
                served,
                evict_tx: tx,
            },
        );
        (
            IdleGuard {
                state: Arc::clone(self),
                id,
            },
            rx,
        )
    }

    /// Close a connection that has waited IDLE_BEFORE_EVICT or more for its client, to make room for a new one from
    /// `new_addr`, and say whether one was closed, as proxy.py's GatewayServer._evict_idle does. With `same_addr_only`
    /// it is one of that address's own. Otherwise it is its own or one of an address holding at least two more
    /// connections than it would, the one holding the most, or its own when it would hold about as many. Among those
    /// a connection that has served no request yet goes first, since its client has shown nothing and loses only a
    /// reconnect, then the one idle longest.
    pub fn evict_idle(&self, new_addr: IpAddr, same_addr_only: bool) -> bool {
        let new_addr = count_ip(new_addr);
        let mut inner = self.accept_state.lock();
        let now = Instant::now();
        let victim = {
            let count = |a: IpAddr| inner.conn_counts.get(&a).copied().unwrap_or(0);
            let new_cnt = count(new_addr) + 1; // with the new connection
            let mut allowed: Vec<(u64, &IdleEntry)> = inner
                .idle
                .iter()
                .filter(|(_, e)| {
                    now.duration_since(e.since) >= IDLE_BEFORE_EVICT
                        && (e.addr == new_addr || (!same_addr_only && count(e.addr) >= new_cnt + 2))
                })
                .map(|(&id, e)| (id, e))
                .collect();
            if allowed.iter().any(|(_, e)| !e.served) {
                allowed.retain(|(_, e)| !e.served);
            }
            if !same_addr_only {
                let most = allowed.iter().map(|(_, e)| count(e.addr)).max().unwrap_or(0);
                if allowed.iter().any(|(_, e)| e.addr == new_addr) && new_cnt + 2 > most {
                    allowed.retain(|(_, e)| e.addr == new_addr);
                } else {
                    allowed.retain(|(_, e)| count(e.addr) == most);
                }
            }
            allowed.iter().min_by_key(|(_, e)| e.since).map(|&(id, _)| id)
        };
        let Some(entry) = victim.and_then(|id| inner.idle.remove(&id)) else {
            return false;
        };
        drop(inner);
        // fails when its client's bytes came just now: the connection dropped its receiver and is no longer idle
        entry.evict_tx.send(()).is_ok()
    }

    pub fn try_take_body_budget(
        self: &Arc<Self>,
        addr: IpAddr,
        counted: bool,
        bytes: usize,
    ) -> Option<BodyBudgetGuard> {
        let addr = count_ip(addr);
        let mut inner = self.accept_state.lock();
        if inner.body_bytes.saturating_add(bytes) > BODY_BUDGET_BYTES {
            return None;
        }
        if counted {
            let cur = inner.body_per_addr.get(&addr).copied().unwrap_or(0);
            if cur.saturating_add(bytes) > BODY_BUDGET_PER_ADDR_BYTES {
                return None;
            }
            inner.body_per_addr.insert(addr, cur + bytes);
        }
        inner.body_bytes += bytes;
        Some(BodyBudgetGuard {
            state: Arc::clone(self),
            addr: if counted { Some(addr) } else { None },
            bytes,
        })
    }

    pub fn record_closed_at_accept(self: &Arc<Self>, by_total: bool) {
        let mut line: Option<String> = None;
        let mut spawn_wait: Option<Duration> = None;
        {
            let mut inner = self.accept_state.lock();
            if by_total {
                inner.closed_total += 1;
            } else {
                inner.closed_address += 1;
            }
            if !inner.timer_armed {
                let now = Instant::now();
                let wait = inner
                    .quiet_until
                    .and_then(|q| q.checked_duration_since(now));
                if let Some(w) = wait.filter(|w| !w.is_zero() && !inner.closing) {
                    inner.timer_armed = true;
                    spawn_wait = Some(w);
                } else {
                    line = self.take_closed_line_locked(&mut inner, now);
                }
            }
        }
        if let Some(l) = line {
            eprintln!("{l}");
        } else if let Some(w) = spawn_wait {
            let me = Arc::clone(self);
            tokio::spawn(async move {
                tokio::select! {
                    _ = tokio::time::sleep(w) => {}
                    _ = me.shutdown_notify.notified() => {}
                }
                let line = {
                    let mut inner = me.accept_state.lock();
                    inner.timer_armed = false;
                    me.take_closed_line_locked(&mut inner, Instant::now())
                };
                if let Some(l) = line {
                    eprintln!("{l}");
                }
            });
        }
    }

    /// At shutdown, write the closes at accept and the wrong Basic logins not logged yet.
    pub fn flush_logs_on_shutdown(&self) {
        let line = {
            let mut inner = self.accept_state.lock();
            inner.closing = true;
            inner.timer_armed = false;
            self.take_closed_line_locked(&mut inner, Instant::now())
        };
        let basic_line = {
            let mut tries = self.basic.lock();
            tries.closing = true;
            tries.timer_armed = false;
            tries.take_line(Instant::now())
        };
        self.shutdown_notify.notify_waiters();
        for l in [line, basic_line].into_iter().flatten() {
            eprintln!("{l}");
        }
    }

    fn take_closed_line_locked(&self, inner: &mut AcceptInner, now: Instant) -> Option<String> {
        let total = inner.closed_total;
        let addr = inner.closed_address;
        if total == 0 && addr == 0 {
            return None;
        }
        inner.closed_total = 0;
        inner.closed_address = 0;
        inner.quiet_until = Some(now + CLOSED_LOG_WINDOW);
        Some(format!(
            "gateway: new connections closed at accept since the last such line: {} at the cap of {} in all (GW_MAX_CONNECTIONS) and {} at the cap of {} from one address (GW_MAX_PER_ADDRESS)",
            total, self.cfg.max_connections, addr, self.cfg.max_per_address
        ))
    }

    pub fn join_failed(&self, addr: &str, limit: Option<usize>) -> bool {
        let addr = count_key(addr);
        let now = Instant::now();
        let mut table = self.join_fails.lock();
        let mut times: Vec<Instant> = table
            .pop(&addr)
            .unwrap_or_default()
            .into_iter()
            .filter(|&t| now.duration_since(t) < JOIN_FAIL_WINDOW)
            .collect();
        let counted = limit.map(|l| times.len() < l).unwrap_or(true);
        if counted {
            times.push(now);
        }
        if !times.is_empty() {
            if times.len() > JOIN_FAIL_LIMIT {
                let start = times.len() - JOIN_FAIL_LIMIT;
                times = times.split_off(start);
            }
            table.insert_at_end(addr, times);
        }
        counted
    }

    pub fn join_refund(&self, addr: &str) {
        let addr = count_key(addr);
        let mut table = self.join_fails.lock();
        if let Some(mut times) = table.pop(&addr) {
            times.pop();
            if !times.is_empty() {
                table.insert_at_end(addr, times);
            }
        }
    }

    /// Decide one Basic try of the username whose hash is `name`, with the password `pass`, from the client address
    /// `addr` (BasicTries::decide, by the rules at config.rs BASIC_FREE). The lock is held for the whole decision, its
    /// constant-time compare `right_login` included, and the clock is read under it, so tries sent at the same moment
    /// are held exactly as tries sent one after another. Nothing in it awaits.
    pub fn basic_try(&self, name: &str, addr: &str, pass: &str, right_login: impl FnOnce() -> bool) -> Basic {
        self.basic_try_at(name, addr, Instant::now, pass, right_login)
    }

    /// basic_try with the clock it reads under the lock: Instant::now, or a fixed time in a test.
    fn basic_try_at(
        &self,
        name: &str,
        addr: &str,
        clock: impl FnOnce() -> Instant,
        pass: &str,
        right_login: impl FnOnce() -> bool,
    ) -> Basic {
        let mut tries = self.basic.lock();
        tries.decide(name, addr, clock(), pass, right_login)
    }

    /// Count a wrong Basic try, or with `held` a held one, for the log line, which says how many since the last such
    /// line. It keeps the accept cap's terms (record_closed_at_accept): at once after a quiet CLOSED_LOG_WINDOW, then at
    /// most once a window while tries go on, written by a timer, and the last counts at shutdown.
    pub fn log_basic(self: &Arc<Self>, held: bool) {
        let mut line: Option<String> = None;
        let mut spawn_wait: Option<Duration> = None;
        {
            let mut tries = self.basic.lock();
            if held {
                tries.held += 1;
            } else {
                tries.wrong += 1;
            }
            if !tries.timer_armed {
                let now = Instant::now();
                let wait = tries.quiet_until.and_then(|q| q.checked_duration_since(now));
                if let Some(w) = wait.filter(|w| !w.is_zero() && !tries.closing) {
                    tries.timer_armed = true;
                    spawn_wait = Some(w);
                } else {
                    line = tries.take_line(now);
                }
            }
        }
        if let Some(l) = line {
            eprintln!("{l}");
        } else if let Some(w) = spawn_wait {
            let me = Arc::clone(self);
            tokio::spawn(async move {
                tokio::select! {
                    _ = tokio::time::sleep(w) => {}
                    _ = me.shutdown_notify.notified() => {}
                }
                let line = {
                    let mut tries = me.basic.lock();
                    tries.timer_armed = false;
                    tries.take_line(Instant::now())
                };
                if let Some(l) = line {
                    eprintln!("{l}");
                }
            });
        }
    }

    pub fn gate_cached(&self, cookie: &str) -> Option<String> {
        let key = sha256_hex(cookie.as_bytes());
        let now = Instant::now();
        let mut g = self.gate.lock();
        if let Some((expiry, account)) = g.gate_cache.get(&key) {
            if *expiry > now {
                return Some(account.clone());
            }
        }
        g.gate_cache.pop(&key);
        None
    }

    pub fn gate_store(&self, cookie: &str, expiry: Instant, account: String) {
        let key = sha256_hex(cookie.as_bytes());
        let mut g = self.gate.lock();
        g.gate_cache.pop(&key);
        g.gate_cache.insert_at_end(key, (expiry, account));
    }

    pub fn preview_lookup(&self, value: &str) -> (Option<bool>, bool) {
        let key = sha256_hex(value.as_bytes());
        let now = Instant::now();
        let g = self.gate.lock();
        if let Some((_, fresh_until, ok)) = g.preview_gate.iter().find(|(k, _, _)| k == &key) {
            if *fresh_until > now {
                return (Some(*ok), *ok);
            }
            let lately = *ok && (*fresh_until + PREVIEW_GRACE) > now;
            return (None, lately);
        }
        (None, false)
    }

    pub fn preview_store(&self, value: &str, asked: Instant, ok: bool) {
        let key = sha256_hex(value.as_bytes());
        let now = Instant::now();
        let fresh_until = asked + PREVIEW_TTL - PREVIEW_GRACE;
        let mut g = self.gate.lock();
        if let Some(pos) = g.preview_gate.iter().position(|(k, _, _)| k == &key) {
            g.preview_gate.remove(pos);
        }
        g.preview_gate.push((key.clone(), fresh_until, ok));
        while g.preview_gate.len() > GATE_CACHE_MAX {
            let out_idx = g.preview_push_out_idx(&key, ok, now);
            let removed = g.preview_gate.remove(out_idx);
            if removed.0 == key {
                break;
            }
        }
    }

    pub fn take_visit(&self, addr: &str) -> Option<Instant> {
        let mut c = self.counts.lock();
        take_from(&mut c.visits, &count_key(addr), self.cfg.limits.visitor_limit)
    }

    pub fn give_back_visit(&self, addr: &str, window: Instant) {
        let mut c = self.counts.lock();
        give_back_to(&mut c.visits, &count_key(addr), window);
    }

    pub fn take_gate_ask(&self, addr: &str) -> Option<Instant> {
        let mut c = self.counts.lock();
        take_from(&mut c.gate_asks, &count_key(addr), self.cfg.limits.gate_ask_limit)
    }

    pub fn give_back_gate_ask(&self, addr: &str, window: Instant) {
        let mut c = self.counts.lock();
        give_back_to(&mut c.gate_asks, &count_key(addr), window);
    }

    pub fn take_preview_ask(&self, addr: &str) -> Option<Instant> {
        let mut c = self.counts.lock();
        take_from(&mut c.preview_asks, &count_key(addr), crate::config::PREVIEW_ASK_LIMIT)
    }

    pub fn give_back_preview_ask(&self, addr: &str, window: Instant) {
        let mut c = self.counts.lock();
        give_back_to(&mut c.preview_asks, &count_key(addr), window);
    }

    pub fn try_take_seat(
        self: &Arc<Self>,
        addr_raw: &str,
        counted: bool,
        since: Option<Instant>,
    ) -> Option<SeatGuard> {
        let addr = counted.then(|| count_key(addr_raw));
        let mut seated = self.seated_by_addr.lock();
        if let Some(ref a) = addr {
            if seated.get(a).copied().unwrap_or(0) >= VISITOR_SEATS_PER_ADDRESS {
                return None;
            }
        }
        let Ok(permit) = self.visitor_seats.clone().try_acquire_owned() else {
            return None;
        };
        if let Some(ref a) = addr {
            *seated.entry(a.clone()).or_insert(0) += 1;
        }
        Some(SeatGuard {
            state: Arc::clone(self),
            addr,
            since: since.unwrap_or_else(Instant::now),
            _permit: permit,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn test_reinserting_one_key_keeps_the_order_bounded() {
        let mut m: BoundedOrderMap<usize> = BoundedOrderMap::new(4096);
        for i in 0..100_000 {
            let v = m.pop("one").unwrap_or(0);
            m.insert_at_end("one".to_string(), v + i);
        }
        assert_eq!(m.map.len(), 1);
        assert!(m.order.len() <= 2 + 64, "{} places kept for one key", m.order.len());
    }

    #[test]
    fn test_the_cap_still_drops_the_key_put_back_longest_ago() {
        let mut m: BoundedOrderMap<usize> = BoundedOrderMap::new(2);
        m.insert_at_end("a".to_string(), 1);
        m.insert_at_end("b".to_string(), 2);
        let a = m.pop("a").unwrap();
        m.insert_at_end("a".to_string(), a);
        m.insert_at_end("c".to_string(), 3);
        assert!(m.get("b").is_none() && m.get("a").is_some() && m.get("c").is_some());
    }

    #[test]
    fn test_a_refund_goes_only_to_the_window_that_paid() {
        let mut t: BoundedOrderMap<WindowRow> = BoundedOrderMap::new(16);
        let paid = take_from(&mut t, "a", 2).unwrap();
        assert!(take_from(&mut t, "a", 2).is_some() && take_from(&mut t, "a", 2).is_none());
        give_back_to(&mut t, "a", paid);
        assert_eq!(t.get("a").unwrap().count, 1);
        // the next window, as take_from starts it once the last one has ended
        let late = paid;
        let next = paid + Duration::from_secs(1);
        t.insert_at_end("a".to_string(), WindowRow { start: next, count: 1 });
        give_back_to(&mut t, "a", late);
        assert_eq!(t.get("a").unwrap().count, 1, "a refund from an ended window took a count from the next");
        give_back_to(&mut t, "a", next);
        give_back_to(&mut t, "a", next);
        assert_eq!(t.get("a").unwrap().count, 0, "never below nothing");
    }

    /// A gateway's configuration for these tests and router.rs's: 64 connections in all and 16 from one address.
    pub(crate) fn test_config() -> Config {
        Config {
            port: 8443,
            prefix: "p".to_string(),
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
            limits: crate::config::Limits::default(),
        }
    }

    #[test]
    fn test_a_loopback_peer_is_never_counted() {
        // ::1 is a forwarder on this box as 127.0.0.1 is, on any bind, so its clients share no count (counted_addr)
        let mut cfg = test_config();
        cfg.bind = "0.0.0.0".to_string();
        assert!(!cfg.counted_addr("127.0.0.1") && !cfg.counted_addr("::1"));
        assert!(cfg.counted_addr("127.0.0.2") && cfg.counted_addr("2001:db8::1") && cfg.counted_addr("203.0.113.9"));
        cfg.bind = "::".to_string();
        assert!(!cfg.counted_addr("::1") && cfg.counted_addr("::2"));
    }

    /// The compare of a try that must be held, which must never run.
    fn not_compared() -> bool {
        panic!("a held try was compared")
    }

    /// One Basic try that is not held and whose password is wrong (router.rs decide_basic), with a password of its
    /// own, so it is never the repeat that counts once.
    fn wrong_try(tries: &mut BasicTries, name: &str, addr: &str, now: Instant) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static TRIES: AtomicU32 = AtomicU32::new(0);
        let pass = format!("wrong {}", TRIES.fetch_add(1, Ordering::Relaxed));
        assert_eq!(tries.decide(name, addr, now, &pass, || false), Basic::Wrong, "{name} {addr}");
    }

    #[test]
    fn test_a_wait_doubles_from_one_second_to_ten_minutes_and_an_hour_forgets_it() {
        let (mut tries, t0, s) = (BasicTries::new(BASIC_MAX_KEYS), Instant::now(), Duration::from_secs);
        for _ in 0..4 {
            wrong_try(&mut tries, "n", "203.0.113.1", t0); // three wrong tries are free, so the fourth waits not
        }
        assert_eq!(tries.decide("n", "203.0.113.1", t0, "", not_compared), Basic::Held(1), "after the fourth, 1 s");
        wrong_try(&mut tries, "n", "203.0.113.1", t0 + s(1)); // the fifth, after its wait
        assert_eq!(tries.decide("n", "203.0.113.1", t0 + s(1), "", not_compared), Basic::Held(2), "then 2 s");
        let tie = t0 + s(1) + Duration::from_nanos(999_500_000); // 1.0005 s left: a half millisecond rounds up
        assert_eq!(tries.decide("n", "203.0.113.1", tie, "", not_compared), Basic::Held(2), "as proxy.py rounds it");
        wrong_try(&mut tries, "n", "203.0.113.2", t0 + s(1)); // another address is not held
        let waits: Vec<u64> = (3..=15).map(|wrong| basic_wait_after(wrong).as_secs()).collect();
        assert_eq!(waits, [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 600, 600]);
        // Retry-After: the hold rounded to whole milliseconds, then up to whole seconds, as proxy.py rounds it
        let nanos = [100_000, 1_000_000_001, 1_000_400_000, 1_000_500_000, 1_000_600_000, 599_999_900_000];
        assert_eq!(nanos.map(|n| basic_retry_after(Duration::from_nanos(n))), [1, 1, 1, 2, 2, 600]);
        wrong_try(&mut tries, "n", "203.0.113.1", t0 + s(3601)); // an hour with no wrong try forgets it
        wrong_try(&mut tries, "n", "203.0.113.1", t0 + s(3601)); // so its next try is the second of three free
    }

    #[test]
    fn test_basic_tries_count_one_ipv6_48_as_one_address() {
        let (mut tries, t0) = (BasicTries::new(BASIC_MAX_KEYS), Instant::now());
        for i in 1..=JOIN_FAIL_LIMIT {
            let addr = format!("2001:db8:0:{i:x}::1"); // ten /64s of one /48
            wrong_try(&mut tries, &format!("name{i}"), &addr, t0);
        }
        let held = tries.decide("other", "2001:db8:0:ff::1", t0, "", not_compared);
        assert_eq!(held, Basic::Held(JOIN_FAIL_WINDOW.as_secs()), "one more from the same /48");
        wrong_try(&mut tries, "other", "2001:db8:1::1", t0); // another /48 keeps its own count
        assert_eq!(basic_count_key("2001:db8:0:ff:aaaa:bbbb:cccc:dddd"), "2001:db8::");
        assert_eq!(basic_count_key("::ffff:203.0.113.9"), "203.0.113.9");
    }

    #[test]
    fn test_basic_tries_stay_bounded_and_drop_the_key_used_longest_ago() {
        let (mut tries, t0) = (BasicTries::new(3), Instant::now());
        for addr in ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1", "10.0.0.4"] {
            wrong_try(&mut tries, "n", addr, t0);
        }
        // 10.0.0.1 was used again before 10.0.0.4 came, so 10.0.0.2's keys went first, then 10.0.0.3's count
        assert_eq!((tries.waits.map.len(), tries.counts.map.len(), tries.tags.map.len()), (3, 3, 3));
        assert!(tries.waits.get("n 10.0.0.2").is_none() && tries.tags.get("n 10.0.0.2").is_none());
        assert!(["n 10.0.0.3", "n 10.0.0.1", "n 10.0.0.4"].iter().all(|k| tries.waits.get(k).is_some()));
        assert!(["n 10.0.0.3", "n 10.0.0.1", "n 10.0.0.4"].iter().all(|k| tries.tags.get(k).is_some()));
        assert!(tries.counts.get("address 10.0.0.2").is_none() && tries.counts.get("address 10.0.0.3").is_none());
        assert!(["address 10.0.0.1", "name n", "address 10.0.0.4"].iter().all(|k| tries.counts.get(k).is_some()));
    }

    #[test]
    fn test_a_usernames_count_holds_only_the_addresses_that_failed_on_it() {
        // thirty wrong tries on "owner" from addresses that failed on it before: each address's first try is its first
        // on the name, and its next three count
        let (mut tries, t0, s) = (BasicTries::new(BASIC_MAX_KEYS), Instant::now(), Duration::from_secs);
        wrong_try(&mut tries, "owner", "198.51.100.9", t0); // ten seconds less than an hour before the others
        let t1 = t0 + s(3590);
        for i in 0..10 {
            for _ in 0..4 {
                wrong_try(&mut tries, "owner", &format!("203.0.113.{i}"), t1);
            }
        }
        wrong_try(&mut tries, "owner", "198.51.100.1", t1); // an address new to the name
        let held = tries.decide("owner", "198.51.100.1", t1, "", not_compared);
        assert_eq!(held, Basic::Held(JOIN_FAIL_WINDOW.as_secs()), "which has failed on it now");
        let right = tries.decide("owner", "198.51.100.2", t1, "", || true);
        assert_eq!(right, Basic::Right, "an address with no wrong try");
        // a right password counts nothing and starts its address over on the name
        assert_eq!(tries.decide("owner", "198.51.100.3", t1, "", || true), Basic::Right);
        assert!(tries.counts.get("address 198.51.100.3").is_none());
        wrong_try(&mut tries, "owner", "198.51.100.3", t1); // still new to the name
        let held = tries.decide("owner", "198.51.100.3", t1, "", not_compared);
        assert!(matches!(held, Basic::Held(_)), "and now it has failed on it");
        // the count holds 198.51.100.9 only until its own wrong try is forgotten, an hour after it
        assert_eq!(tries.decide("owner", "198.51.100.9", t1 + s(9), "", not_compared), Basic::Held(1));
        assert_eq!(tries.decide("owner", "198.51.100.9", t1 + s(10), "", || true), Basic::Right);
    }

    /// `n` tries of "owner" from `addr` started at once through basic_try's lock, on a clock fixed at `now`, each with
    /// a password of its own and a slow compare that says `right`.
    fn at_once(st: &GatewayState, addr: &str, now: Instant, n: usize, right: bool) -> Vec<Basic> {
        let compare = move || {
            std::thread::sleep(Duration::from_millis(5));
            right
        };
        let start = &std::sync::Barrier::new(n);
        std::thread::scope(|sc| {
            let mut burst = Vec::new();
            for i in 0..n {
                burst.push(sc.spawn(move || {
                    start.wait();
                    st.basic_try_at("owner", addr, move || now, &format!("try {i}"), compare)
                }));
            }
            burst.into_iter().map(|t| t.join().unwrap()).collect()
        })
    }

    #[test]
    fn test_a_clean_addresss_right_logins_are_never_held_by_others() {
        // four addresses fill the username's count: each one's second wrong try on it onward counts there, after the
        // wait its tries before set
        let (st, t0) = (GatewayState::new(test_config()), Instant::now());
        let mut tries = st.basic.lock();
        let mut now = t0;
        for wrong in 1..=8 {
            for i in 0..4 {
                wrong_try(&mut tries, "owner", &format!("198.51.100.{i}"), now);
            }
            now += basic_wait_after(wrong);
        }
        wrong_try(&mut tries, "owner", "198.51.100.0", now);
        wrong_try(&mut tries, "owner", "198.51.100.1", now); // 4 x 7 + 2 = 30
        let held = tries.decide("owner", "198.51.100.2", now, "", not_compared);
        assert!(matches!(held, Basic::Held(_)), "the count holds an address that failed on it");
        drop(tries);
        // two right logins sent at once from an address with no wrong try, which the lock decides one after the
        // other; this passes whether or not the two compares would have overlapped
        let said = at_once(&st, "203.0.113.5", now, 2, true);
        assert_eq!(said, [Basic::Right, Basic::Right], "a clean address was held by other addresses' tries");
        // its first wrong try is compared too, and only then does the username's count apply to it
        let mut tries = st.basic.lock();
        wrong_try(&mut tries, "owner", "203.0.113.5", now);
        assert!(matches!(tries.decide("owner", "203.0.113.5", now, "", not_compared), Basic::Held(_)));
    }

    #[test]
    fn test_a_burst_of_wrong_tries_from_one_address_is_held_as_a_sequence() {
        // ten wrong tries sent at once from one address, each compare slow: basic_try holds the lock across the
        // compare, so each try sees the outcome of the one before it, as ten in a row would
        let (st, t0) = (GatewayState::new(test_config()), Instant::now());
        let said = at_once(&st, "198.51.100.7", t0, 10, false);
        let wrong = said.iter().filter(|&&s| s == Basic::Wrong).count();
        let held = said.iter().filter(|&&s| s == Basic::Held(1)).count();
        assert_eq!((wrong, held), (4, 6), "{said:?}");
        let tries = st.basic.lock();
        assert_eq!(tries.counts.get("name owner").map(Vec::len), Some(3), "every wrong try after the first");
        assert_eq!(tries.waits.get("owner 198.51.100.7").map(|&(run, _)| run), Some(4));
    }

    #[test]
    fn test_a_repeated_wrong_password_counts_once_until_its_wrong_try_is_forgotten() {
        // a tab still sending the password from before a change: its first try counts and its repeats count nowhere,
        // even beside a tab whose right logins start its address over, so they never hold the owner's new password
        let (mut tries, t0, s) = (BasicTries::new(BASIC_MAX_KEYS), Instant::now(), Duration::from_secs);
        let (addr, run) = ("203.0.113.1", |tries: &BasicTries| tries.waits.get("owner 203.0.113.1").map(|w| w.0));
        let address_count = |tries: &BasicTries| tries.counts.get("address 203.0.113.1").map(Vec::len);
        for _ in 0..20 {
            assert_eq!(tries.decide("owner", addr, t0, "old", || false), Basic::Wrong);
        }
        assert_eq!((run(&tries), address_count(&tries)), (Some(1), Some(1)));
        for _ in 0..3 {
            // the other tab's right logins, each followed by a repeat
            assert_eq!(tries.decide("owner", addr, t0, "new", || true), Basic::Right);
            assert_eq!(tries.decide("owner", addr, t0, "old", || false), Basic::Wrong);
        }
        assert_eq!((run(&tries), address_count(&tries)), (None, Some(1)));
        // only a repeat of the last wrong password is free: another one in between makes it count again
        for pass in ["typo", "old", "typo", "old"] {
            assert_eq!(tries.decide("owner", addr, t0, pass, || false), Basic::Wrong);
        }
        assert_eq!(run(&tries), Some(4));
        // a repeat is held like any try while its address waits, and never compared
        assert_eq!(tries.decide("owner", addr, t0, "old", not_compared), Basic::Held(1));
        assert_eq!(tries.decide("owner", addr, t0 + s(1), "old", || false), Basic::Wrong);
        assert_eq!(run(&tries), Some(4));
        // and its tag goes an hour after the wrong try that set it, at the first try from any address
        assert_eq!(tries.decide("owner", "198.51.100.9", t0 + s(3600), "other", || false), Basic::Wrong);
        assert!(tries.tags.get("owner 203.0.113.1").is_none());
        assert_eq!(tries.decide("owner", addr, t0 + s(3600), "old", || false), Basic::Wrong);
        assert_eq!(run(&tries), Some(1));
    }

    #[test]
    fn test_count_key_keeps_ipv4_and_takes_an_ipv6_addresses_64() {
        assert_eq!(count_key("203.0.113.10"), "203.0.113.10");
        assert_eq!(count_key("2001:db8:0:1:aaaa:bbbb:cccc:dddd"), "2001:db8:0:1::");
        assert_eq!(count_key("::1"), "::");
        // without the canonical form every IPv4 client on a dual-stack bind would share the one key "::"
        assert_eq!(count_key("::ffff:203.0.113.10"), "203.0.113.10");
    }

    #[test]
    fn test_one_ipv6_network_is_counted_as_one_address() {
        let st = GatewayState::new(test_config());
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        let mut held = Vec::new();
        for i in 1..=16 {
            held.push(st.try_admit(ip(&format!("2001:db8:0:1::{i:x}")), true).expect("within the address's 16"));
        }
        assert!(matches!(st.try_admit(ip("2001:db8:0:1::ff"), true), Err(false)), "a 17th address of one /64");
        assert!(st.try_admit(ip("2001:db8:0:2::1"), true).is_ok(), "another /64 keeps its own count");
        drop(held);
        assert!(st.try_admit(ip("2001:db8:0:1::ff"), true).is_ok(), "the count is given back");
    }

    #[test]
    fn test_failed_joins_from_one_ipv6_network_share_one_limit() {
        let st = GatewayState::new(test_config());
        for i in 1..=JOIN_FAIL_LIMIT {
            assert!(st.join_failed(&format!("2001:db8:0:1::{i:x}"), Some(JOIN_FAIL_LIMIT)), "{i}");
        }
        assert!(!st.join_failed("2001:db8:0:1::ff", Some(JOIN_FAIL_LIMIT)), "one more from the same /64");
        assert!(st.join_failed("2001:db8:0:2::1", Some(JOIN_FAIL_LIMIT)), "another /64 keeps its own");
        st.join_refund("2001:db8:0:1::5");
        assert!(st.join_failed("2001:db8:0:1::ff", Some(JOIN_FAIL_LIMIT)), "a refund from the same /64 frees one");
    }

    #[test]
    fn test_body_budget_limits_and_releases_on_drop() {
        let st = GatewayState::new(test_config());
        let remote: IpAddr = "203.0.113.10".parse().unwrap();
        let loopback: IpAddr = "127.0.0.1".parse().unwrap();

        // Remote IP hits per-address 64 MiB limit (8 * 8 MiB) while gateway-wide limit allows more.
        let mut guards = Vec::new();
        for _ in 0..8 {
            guards.push(
                st.try_take_body_budget(remote, true, 8 * 1024 * 1024)
                    .expect("within 64 MiB per-address budget"),
            );
        }
        assert!(st.try_take_body_budget(remote, true, 1).is_none());
        // Dropping one releases both per-address and total budgets.
        guards.pop();
        let extra = st.try_take_body_budget(remote, true, 8 * 1024 * 1024);
        assert!(extra.is_some());
        drop(extra);
        drop(guards);

        // Loopback is exempt from per-address limit, capped only by 512 MiB gateway-wide limit.
        let mut lb_guards = Vec::new();
        for _ in 0..64 {
            lb_guards.push(
                st.try_take_body_budget(loopback, false, 8 * 1024 * 1024)
                    .expect("within 512 MiB gateway budget"),
            );
        }
        assert!(st.try_take_body_budget(loopback, false, 1).is_none());
        lb_guards.clear();
        assert!(st.try_take_body_budget(loopback, false, 8 * 1024 * 1024).is_some());
    }
}
