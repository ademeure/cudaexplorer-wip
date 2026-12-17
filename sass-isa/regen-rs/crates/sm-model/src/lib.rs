//! `sm-model`: a cycle-level NVIDIA SM performance model.
//!
//! Phase 2 ([`single_warp`]) replays one warp's static schedule, branches not
//! taken, into a Perfetto-shaped [`trace::Trace`] and cheap
//! [`single_warp::Metrics`]; issue follows the stall field, so it is a replay of
//! the stall model. Phase 3 ([`engine`]) adds warps across schedulers, a shared
//! MIO/LSU queue, the seeded L1/L2/DRAM hierarchy and branches, and reproduces
//! Phase 2 with one warp (`engine::tests`).
//!
//! It must scale to ~64 warps over millions of cycles: event-driven work
//! (O(events), no per-cycle loops or allocation), metrics always, traces only on
//! demand or windowed.

pub mod config;
pub mod engine;
pub mod program;
pub mod single_warp;
pub mod trace;

pub use config::Config;
pub use program::{Inst, Program};
pub use single_warp::{check, metrics, run, run_opts, Metrics, TraceMode};
pub use trace::{Counter, Flow, Span, Trace, Track, TrackKind};
