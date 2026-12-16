share_identical_cubins — let batch items reuse one loaded cubin

Applies to run_cubin_batch under posture:"trusted" only (that is
the posture whose items share a session when their execution state matches:
same env/defines/scratch/timeout/per_step_dispatch/arch/exec_side). By default a group REFUSES an item whose cubin
bytes are already loaded in that group — identical bytes mean one
CUDA module, so __device__ globals would carry over from the
earlier item — and starts a NEW session (new worker, new arena,
new physical pages) instead.

Set "share_identical_cubins": true on an item and a byte-identical
cubin (same func_name) REUSES the loaded entry. The item then runs
in the same session as the earlier item: same module, same device
globals, and the same VMM arena, so its output buffers sit on the
same physical pages the earlier item used. That is what a page-
mapping or L2-placement measurement needs across items. Outputs
are still zero-filled (or seeded) per item, so bytes never carry
over — only the placement and the module state do.

What it does NOT do:
  * a hash-equal cubin with DIFFERENT bytes (a real collision)
    still splits the group, flag or no flag;
  * it never joins items whose group key differs;
  * it has no effect on the untrusted posture, where every item
    gets a fresh session anyway.

Read the echo: result.group = {mode:"grouped", group, size,
entry_base, entries:[slot per cubin], shared_entries:N}; N > 0 says
the item reused N entries, and timings.layout_profile.path ==
"reuse_refresh" says the arena was kept (no new pages). A page
identity claim must cite both.
