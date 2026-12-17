//! The C entry points that the Rust scheduler's cutover adds for checking and verify callers (lane 1 of the
//! cutover split: verify, the CFG and the callers that pass instruction words). Empty until that lane's first
//! row. A new `#[no_mangle] extern "C"` function here needs no ABI bump, because the bridge refuses a library
//! whose build stamp does not match the workspace; a change to an existing C struct or call does, and goes
//! through lib.rs.
