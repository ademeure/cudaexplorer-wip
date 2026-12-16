//! The editor proposes orders before it requests a schedule. Only reuse needs
//! a schema context, so ordinary graph search also works in an offline build.
use super::*;
use sass_sched::optimize::{cleanup, local, reuse_masks, ReuseSynthesis, Run};

#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Request {
    Order(Run),
    Cleanup(Vec<cleanup::Fact>),
    Local(Vec<local::Row>),
    Loads(Vec<local::Load>),
    /// Reuse masks for the next read through each slot.
    Reuse,
    /// Reuse masks that also look past reads of the other register bank.
    ReuseBanks,
}

#[no_mangle]
pub unsafe extern "C" fn sass_rs_optimize(
    ctx: *const SassRsCtx,
    words: *const u64,
    count: usize,
    request: *const c_char,
    out: *mut *mut u8,
    len: *mut usize,
) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        let json = cstr_opt(request, "optimizer")?.ok_or("missing optimizer request")?;
        match serde_json::from_str(json).map_err(|e| e.to_string())? {
            Request::Order(run) => serde_json::to_vec(&run.search()?),
            Request::Cleanup(rows) => serde_json::to_vec(&cleanup::analyze(&rows)?),
            Request::Local(rows) => serde_json::to_vec(&local::propose(&rows)),
            Request::Loads(rows) => serde_json::to_vec(&local::groups(&rows)),
            request @ (Request::Reuse | Request::ReuseBanks) => {
                let synthesis = match request {
                    Request::ReuseBanks => ReuseSynthesis::NextInBank,
                    _ => ReuseSynthesis::NextInSlot,
                };
                let ctx = ctx.as_ref().ok_or("reuse needs a schema")?;
                let words = read_u128_words(words, count, "words")?;
                serde_json::to_vec(&reuse_masks(&ctx.schema, &words, synthesis)?)
            }
        }
        .map_err(|e| e.to_string())
    }));
    match result {
        Ok(Ok(bytes)) => {
            alloc_bytes(&bytes, out, len);
            0
        }
        Ok(Err(e)) => {
            set_err(&e, out, len);
            -1
        }
        Err(_) => {
            set_err("panic in sass_rs_optimize", out, len);
            -2
        }
    }
}
