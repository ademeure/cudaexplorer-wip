//! The renderer-agnostic trace every phase emits, shaped like Perfetto/Chrome
//! trace events: [`Track`] (a row: pipe, port, warp, scheduler), [`Span`] (an
//! occupancy slice `[t0, t1)`), [`Counter`] (a sampled scalar) and [`Flow`] (a
//! dependency arrow). Time is cycles, emitted as Chrome's microseconds and
//! labelled as cycles.

use serde_json::{json, Value};

/// What kind of row a track is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    /// A serial resource: one span at a time per depth.
    Thread,
    /// In-flight work overlapping issue (memory, long latency).
    Async,
    /// A sampled scalar series.
    Counter,
}

/// One row in the trace.
#[derive(Clone, Debug)]
pub struct Track {
    pub id: u32,
    pub name: String,
    pub parent: Option<u32>,
    pub kind: TrackKind,
    /// The process group the row renders under in Perfetto ("scheduler 0", "SM
    /// shared"); empty = default.
    pub group: String,
}

/// One occupancy slice `[t0, t1)` on a track, in cycles.
#[derive(Clone, Debug)]
pub struct Span {
    pub track: u32,
    pub name: String,
    pub t0: u64,
    pub t1: u64,
    /// Stack depth for overlapping spans on an Async track.
    pub depth: u32,
    /// Tooltip key/values (e.g. the reason ledger).
    pub args: Vec<(String, String)>,
}

/// One counter sample at a cycle.
#[derive(Clone, Debug)]
pub struct Counter {
    pub track: u32,
    pub t: u64,
    pub value: f64,
}

/// A dependency arrow between two spans (indices into [`Trace::spans`]).
#[derive(Clone, Copy, Debug)]
pub struct Flow {
    pub from: usize,
    pub to: usize,
}

/// The whole trace, append-only.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub tracks: Vec<Track>,
    pub spans: Vec<Span>,
    pub counters: Vec<Counter>,
    pub flows: Vec<Flow>,
}

impl Trace {
    pub fn new() -> Self {
        Trace::default()
    }

    /// Register a track in the default group.
    pub fn track(&mut self, name: impl Into<String>, kind: TrackKind, parent: Option<u32>) -> u32 {
        self.track_in("SM", name, kind, parent)
    }

    /// Register a track under a named group.
    pub fn track_in(&mut self, group: impl Into<String>, name: impl Into<String>,
                    kind: TrackKind, parent: Option<u32>) -> u32 {
        let id = self.tracks.len() as u32;
        self.tracks.push(Track { id, name: name.into(), parent, kind, group: group.into() });
        id
    }

    /// Add a span; its index can be a [`Flow`] endpoint.
    pub fn span(
        &mut self,
        track: u32,
        name: impl Into<String>,
        t0: u64,
        t1: u64,
        args: Vec<(String, String)>,
    ) -> usize {
        let idx = self.spans.len();
        self.spans.push(Span { track, name: name.into(), t0, t1, depth: 0, args });
        idx
    }

    pub fn counter(&mut self, track: u32, t: u64, value: f64) {
        self.counters.push(Counter { track, t, value });
    }

    pub fn flow(&mut self, from: usize, to: usize) {
        self.flows.push(Flow { from, to });
    }

    /// Chrome trace-event JSON (loads in `ui.perfetto.dev`): each group is a pid,
    /// `tid = track.id`, and [`Flow`]s become flow arrows.
    pub fn to_chrome_json(&self) -> Value {
        let mut events: Vec<Value> = Vec::new();

        // A stable pid per group, in first-appearance order.
        let mut groups: Vec<&str> = Vec::new();
        for tr in &self.tracks {
            let g = if tr.group.is_empty() { "SM" } else { tr.group.as_str() };
            if !groups.contains(&g) {
                groups.push(g);
            }
        }
        let pid_of = |g: &str| (groups.iter().position(|x| *x == g).unwrap_or(0) + 1) as u32;
        let track_pid = |tid: u32| {
            self.tracks.get(tid as usize)
                .map(|t| pid_of(if t.group.is_empty() { "SM" } else { &t.group }))
                .unwrap_or(1)
        };

        for (i, g) in groups.iter().enumerate() {
            events.push(json!({
                "ph": "M", "pid": (i + 1) as u32, "tid": 0, "name": "process_name",
                "args": {"name": g}
            }));
            events.push(json!({
                "ph": "M", "pid": (i + 1) as u32, "tid": 0, "name": "process_sort_index",
                "args": {"sort_index": i as i64}
            }));
        }
        for tr in &self.tracks {
            let pid = track_pid(tr.id);
            events.push(json!({
                "ph": "M", "pid": pid, "tid": tr.id, "name": "thread_name",
                "args": {"name": tr.name}
            }));
            events.push(json!({
                "ph": "M", "pid": pid, "tid": tr.id, "name": "thread_sort_index",
                "args": {"sort_index": tr.id}
            }));
        }

        for (idx, s) in self.spans.iter().enumerate() {
            let kind = self.tracks.get(s.track as usize).map(|t| t.kind);
            let pid = track_pid(s.track);
            let args: Value = s.args.iter()
                .map(|(k, v)| (k.clone(), Value::from(v.clone())))
                .collect::<serde_json::Map<String, Value>>()
                .into();
            if kind == Some(TrackKind::Async) {
                events.push(json!({
                    "ph": "b", "pid": pid, "tid": s.track, "id": idx,
                    "cat": "mem", "name": s.name, "ts": s.t0, "args": args
                }));
                events.push(json!({
                    "ph": "e", "pid": pid, "tid": s.track, "id": idx,
                    "cat": "mem", "name": s.name, "ts": s.t1
                }));
            } else {
                events.push(json!({
                    "ph": "X", "pid": pid, "tid": s.track, "name": s.name,
                    "ts": s.t0, "dur": s.t1.saturating_sub(s.t0).max(1), "args": args
                }));
            }
        }

        for c in &self.counters {
            let name = self.tracks.get(c.track as usize).map(|t| t.name.clone())
                .unwrap_or_default();
            events.push(json!({
                "ph": "C", "pid": track_pid(c.track), "tid": c.track, "name": name,
                "ts": c.t, "args": {"v": c.value}
            }));
        }

        // A flow id binds a start at the producer to a finish bound to the consumer
        // (`bp:"e"`).
        for (fid, f) in self.flows.iter().enumerate() {
            if let (Some(a), Some(b)) = (self.spans.get(f.from), self.spans.get(f.to)) {
                events.push(json!({
                    "ph": "s", "id": fid, "cat": "link", "name": "dep",
                    "pid": track_pid(a.track), "tid": a.track, "ts": a.t0
                }));
                events.push(json!({
                    "ph": "f", "bp": "e", "id": fid, "cat": "link", "name": "dep",
                    "pid": track_pid(b.track), "tid": b.track, "ts": b.t0.max(a.t0)
                }));
            }
        }

        json!({
            "displayTimeUnit": "ns",
            "traceEvents": events,
            "meta": {"time_unit": "cycles"}
        })
    }
}
