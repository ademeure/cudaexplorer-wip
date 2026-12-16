Known footguns (each cost a session once):

  * Modal's spawned-return cap is ~8 KiB per batch: the worker spills
    the largest result strings to the task-store volume (returns/
    blob-<sha>.bin) and you page them with fetch_blob(path). Ask for
    outputs[].return = {mode: 'none'} when you only need pass/fail,
    {mode: 'inline', max_bytes: n} for a prefix, 'volume' for a big
    tensor. 'head' returns the first head_bytes (default 64) inline AND
    writes the bytes up to max_bytes (default 16 MiB) to the volume for
    fetch_blob, only when the bytes kept after max_bytes are longer than
    head_bytes (so max_bytes <= head_bytes writes no blob); pick it only
    when you may fetch the rest. With NO return, an
    output over 64 KiB comes back capped: head + sha256 + nbytes,
    encoding 'capped', no `data` (the envelope's `capped` notice counts
    them); {mode: 'full'} returns all of it inline (up to 16 MiB) and
    {mode: 'volume'} up to 256 MiB (past that, name max_bytes or it is
    refused). A prefix is never silent: an output whose returned bytes
    are fewer than nbytes says truncated: true (full_sha256 = the whole
    buffer's digest; a volume entry's sha256 names its blob).
    To read past the first window, add return.offset (bytes, a multiple
    of the element size): the entry then holds the slice from that byte,
    and return_offset / return_end say which bytes. Step the offset by
    max_bytes to page through a big buffer. Never read such `data` as
    the buffer's start. A slice says truncated: true only when it stopped
    short of what you asked (no max_bytes, and the default cap cut it).
    An output of at most 128 elements that came back whole also
    carries `values`: its elements as JSON numbers in the declared
    type (a uint32 output reads unsigned; NaN/Inf as the strings
    "nan"/"inf"/"-inf"), so you need not decode `data`. Values plus
    data must fit 3 KiB: any 4-byte or narrower type does at 128
    elements; a long float64/int64 output may come back without
    `values`.
  * Big integers are STRINGS: in every reply, an integer past
    2**53 - 1 (a u64 %globaltimer, an int64 near -2**63) is its exact
    decimal string ("1791234567890123456"), never a JSON number a
    JavaScript client would round; smaller ones stay numbers. Such a
    reply carries big_ints {encoding: "decimal-string", above, count,
    at: [JSON pointers]}. Parse those strings as integers (BigInt).
  * compact=true on run_cubin / run_cubin_batch folds
    each result's timings, security and gpu clock sample into one
    `meta` line (~1.5 KB less per item); every echo stays, identity
    echoes whole (kernels[].cubin_sha256, gpu.uuid). batch_result's
    compact=true is one line per item instead (compact=false returns the
    stored result whole); given to submit_cubin_batch, it is the job's
    default for batch_result. A whole result with coredumps, sanitizer
    reports, numscope or compiled SASS can pass 100 KB, more than a
    client keeps, so take what compact leaves out by item and field:
    batch_result {submission_id, item: 3, fields: ["coredump"]} stays
    under max_bytes (40000 by default), and a value too big for one
    reply comes back in pages.
  * Seeds: outputs[].seed = {fill: 'zeros'} (PLURAL) or {pattern:
    'zero'|'randn'|...} (the singular 'zero' is a pattern name;
    capabilities.run_cubin_seed_patterns lists them). The wrong
    spelling is refused before the GPU.
  * gpu_type omitted = the server's default GPU (gpu_catalog's
    default_gpu_type), whatever arch you built for: a cubin for
    another arch fails to load, and kernel_source quietly runs on the
    default. To run elsewhere, name a gpu_type that gpu_catalog()
    marks selectable. A standard token is refused any gpu_type that
    is not selectable, and that holds for the default's own name too:
    when the default is not selectable at your tier, omit gpu_type.
    A result's gpu.device_name says which GPU ran.
  * Arch acceptance is asymmetric: a cubin built for sm_100a loads on
    a B200 but not on a B300 (sm_103a), and a sm_103a cubin loads on
    neither B200 nor RTX PRO 6000 (sm_120a). Build for the gpu_type
    you name; gpu_catalog() gives each GPU's arch.
  * eval_timeout_s is the per-launch watchdog: an item that sets
    none gets the worker's default, 0.75 s (KBOX_KERNEL_TIMEOUT_S on
    the GPU host), so a kernel that runs longer than that needs it
    set; at most 60 s (sanitizer=true raises the default to 30 s, coredump=true to 15 s). A background-class (llm) token on a server
    with the priority scheduler is clamped to 2 s by default.
    A kernel that hangs is killed and the item reports it; the batch
    goes on.
  * Two batches that share nothing still serialise on ONE GPU: put
    related items in one run_cubin_batch (one dispatch, one queue
    wait) rather than N run_cubin calls.
  * priority='background' (aliases llm, low, defer) is honoured;
    any other value is refused.
    A human's KernelScope run preempts a background item mid-batch;
    the item is re-run, so a background batch may take longer than
    its GPU time says.
  * whole_step=true (run_cubin, run_cubin_batch, submit_cubin_batch):
    set it ONLY if this call's results are by themselves enough for
    you to resume your work (one run, one A/B, one ktime capture).
    A background call so declared, with at most
    capabilities.short_lane_items items, goes ahead of queued campaign
    batches, and a running batch hands it the GPU at its next item.
    Never split a larger step into several whole_step calls: send one
    batch with every arm, with whole_step omitted.
