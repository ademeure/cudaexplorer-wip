# KernelBox MCP tools

This page lists every tool the KernelBox MCP server registers (39 tools), grouped by the module
that defines it under `python/kernelbox/mcp/tools/`. Each description is the first paragraph of the
tool's docstring, which is what `tools/list` advertises. A tool that starts a billed GPU job also gets
the prefix "GPU job (costs money on Modal)" in `tools/list` (`registry.GPU_JOBS`). The order of
`tools/list` is `registry.ORDER`, and new tools are appended to its end so that older ones keep their
position. The long form of any tool is `kbox_help("<tool>")` on the server, and `kbox_help()` lists
every topic. The server, its tiers and its deployments are described in
[MCP_ARCHITECTURE.md](MCP_ARCHITECTURE.md).

The tables were produced from the docstrings, so when a docstring changes, regenerate the table row
from `registry.description(fn)` rather than editing the prose here by hand.

**Integers in replies.** A reply sends every integer whose magnitude is above 2**53 - 1
(JavaScript's `Number.MAX_SAFE_INTEGER`, for example a u64 `%globaltimer` value or an int64 near
-2**63) as its exact decimal string, never as a JSON number, because a JavaScript client would round
it to the nearest double (to a multiple of 256 near 1.8e18). Smaller integers stay JSON numbers and
floats are untouched. A reply with any such string carries a top-level `big_ints` block:
`{encoding: "decimal-string", above: 9007199254740991, count, at: [JSON pointers of the first 16]}`.
`server_status.capabilities.big_ints` says that the server follows this rule, which
`scripts/rsi_core/exact_ints.py` implements.

## build (`mcp/tools/build.py`)

| Tool | Description |
|---|---|
| `precompile_kernels` | Admin: warm the shared cubin cache by NVRTC-compiling arbitrary sources on Modal CPU workers. Optional return_cubins/ptx/sass. Needs the Modal backend: a local-GPU server refuses it. See kbox_help('precompile_kernels'). |
| `disassemble_kernel` | Compile a CUDA kernel via NVRTC + return PTX (NVRTC IR) and SASS (post-ptxas via nvdisasm). Verify codegen — mma.sync/wgmma/ldmatrix/cp.async/tcgen05/local-mem spills. Pass include_sass=False to skip nvdisasm when PTX is enough. Pass ``baseline_source`` to compile two kernels and emit a structured marker-count delta — proves e.g. "this refactor dropped one BAR.SYNC". ``hints`` always carries per-marker COUNTS plus the boolean ``*_markers`` flags. No GPU run. Admin only on the Modal backend; any tier on a local-GPU server, unless it is a network one whose include jail is off (capabilities.disassemble_kernel). See kbox_help('disassemble_kernel') for the full result schema and kbox_help('disasm') for the shared marker taxonomy. |

## meta (`mcp/tools/meta.py`)

| Tool | Description |
|---|---|
| `kbox_orient` | ONE call to plan a session: every tool with whether it is available at YOUR tier, the selectable GPUs, the limits and vocabularies you can plan around (batch caps, byte caps, timeouts, seed patterns, priority classes), your tier, and the recipes — which tools in which order — for the common jobs. Read it before the first GPU call; kbox_help(<tool>) is the long form of any tool. before_you_run says which GPU an omitted gpu_type means, whether you can profile, and what a cold GPU costs in time and money. Reply: {ok, your, tools, gpus, limits, before_you_run, vocabularies, recipes, next}. |
| `kbox_help` | Return the long-form doc of a tool or a concept topic. Tool descriptions stay short; read the full doc here when you need it. Pass one topic, a comma-separated string or a list to fetch several in one call, or no topic to list them all. Start with 'overview,run_cubin,plan,errors,traps' in one call, and read 'sass' before you write or edit SASS. 'run_cubin' is the item schema's short form and lists its sections ('run_cubin.outputs', 'run_cubin.benchmark', ...; together they are the whole schema); every tool name is a topic too (a tool without a long form returns its description). A reply with several topics holds what fits in about 40 KB (the first topic comes back whole unless the rest of the reply leaves no room); the rest are named in more, to ask for in another call. One call takes at most 96 topics and lists at most 10 unknown names. Reply: one topic -> {ok, topic, doc}; several -> {ok, docs: [{topic, doc}], more?, note?, unknown?, unknown_count?, available_topics?}; none -> {topics, hint}; an unknown topic or too many -> {ok: false, error, topics}. |
| `server_status` | Report this server's state for your token: uptime, code version, config, tier and capabilities. Branch on ``capabilities`` before an admin-gated or optional call. ``sass_fastload`` says whether the SASS tools started warm ("hit", "loaded") or "built" cold: cold is only slower on the first SASS call and never changes an answer. kbox_help("server_status") explains every field and state. |

## gpu (`mcp/tools/gpu.py`)

| Tool | Description |
|---|---|
| `gpu_catalog` | The GPU a run without gpu_type lands on (omitted_gpu_type_runs_on, null when no GPU is known here; on a local box whose board is not its catalog entry's, the board's own name) and the catalog: labels, SM arches, which types you may select (gpu_type on run_cubin and the other GPU verbs). default_gpu_type is the gpu_type label it maps to, kept for older readers. $/hour is served on the Modal backend only; the local backend runs on one real GPU, so only that GPU's arch is selectable. "H100" is always an H100 board and "H200" an H200 (same sm_90a and 132 SMs, more memory and bandwidth): a result's gpu.device_name says which ran, and gpu.note says when it is not the entry's facts.device_name. See kbox_help('run_cubin'). |
| `gpu_warm` | Manage a trusted Modal GPU pool. action='status' wakes no GPU. 'boot' starts or renews a billed worker. 'set' changes billed idle time with keep_warm_s (0..600), 'reset' restores the default and 'stop' ends idle workers. A busy pool normally refuses a stop. Single-use pools return supported=false. See kbox_help('gpu_warm'). |
| `gpu_queue` | See which GPU jobs are running, waiting for a slot or waiting for Modal to place them. Check waiting_ms and running_ms separately. Rows marked mine use the same token and may not be yours if it is shared. X-Kbox-Client narrows mine where sub-clients are enabled. Check cancellable before gpu_queue_cancel. See kbox_help('gpu_queue'). |
| `gpu_queue_cancel` | Cancel one of your own GPU requests by its gpu_queue() row id, waiting or running. Reply: {cancelled: true, id, state_was, freed} (and note while freed is false), or {cancelled: false, id, code, error} with code unknown_id, not_cancellable, not_stoppable or no_subclient. |
| `gpu_lease_prefetch` | Ask the co-tenant trainer (if any) to get off the GPU now, ahead of a run you are about to submit (while you compile, say), so the run starts on a quiet GPU with no drain latency. Held for ``seconds`` (max 10) unless a run takes over. No-op when the server has no co-tenant lease (KBOX_GPU_LEASE unset), or takes its GPU turns from a broker (KBOX_GPU_BROKER), which never holds the GPU ahead of a run: the reply says enabled=false. |
| `session_end` | This server keeps no session apart, so there is nothing to end (supported=false). A serve still calls it for a session an older release of it recorded. |

## run (`mcp/tools/run.py`)

| Tool | Description |
|---|---|
| `run_cubin` | Run pre-built cubins or CUDA source on a GPU under a declarative launch plan and get the outputs back, with optional seeded inputs, an expected-value check, benchmark, repeat, numscope, compute-sanitizer and return_compiled (each argument says what it does). An output with no 'return' comes back inline up to 64 KiB (with 'values', its numbers, up to 128 elements within 3 KiB), else as head + sha256 + nbytes. Reply: the ONE item's result (run_cubin_result@1) with submission_id, duration_s, queue_wait_s, agent and handler_duration_s on it, plus the batch envelope's notices when present (next, capped, eval_timeout_cap_s, yields, preempts); prefer run_cubin_batch for more than one item. kbox_help('run_cubin') is the item schema (a first item, then its sections), kbox_help('ab') a worked A/B, kbox_help('traps') the footguns. A long run may answer {pending: true, submission_id} (wait_s); batch_result collects it. |
| `run_cubin_batch` | Batch form of run_cubin: N independent run_cubin items in ONE GPU dispatch (serial on one worker; suite runs, A/B pairs). Each item takes the run_cubin item keys, up to 64 items per call; a tool-level numscope is the default for items that name none, and an item's repeat.reference may name an earlier item. Reply: {ok, results: [one per item], count, submission_id, duration_s, queue_wait_s, agent} and the server's time split; with keep_warm_s, the keep-warm state under 'gpu_warm'. A whole output of at most 128 elements within 3 KiB also carries 'values', its numbers. A long run may answer {pending: true, submission_id}; batch_result collects it. Minutes-long runs, or a cold GPU (its wait is not charged to the run): submit_cubin_batch. See kbox_help('run_cubin'). |
| `run_harness` | Run your own Python test file (init()/init_once() + run() or kernel_mode(), plus optional files) in a fresh single-use Modal GPU container: it checks your kernel against a PyTorch reference and times it. Modal backend only. The result's passed is the check's verdict (null: some output was not compared) and its console holds what the file printed. The file's contract, an example and what the benchmark times: kbox_help('harness'). A long run may answer {pending: true, submission_id} (wait_s); batch_result collects it. |

## batch (`mcp/tools/batch.py`)

| Tool | Description |
|---|---|
| `submit_cubin_batch` | Submit up to 64 run_cubin items as one background GPU job. It returns a submission_id for batch_status and batch_result (wait_s up to 30). On Modal a cold GPU's placement wait is not charged to the run timeout. Collect promptly. A restart loses jobs and results expire after at most 600 s by default. See kbox_help('submit_cubin_batch'). |
| `batch_status` | Check a submission_id for progress, placement delays and outcome. Set wait_s (0..30) to wait for the end or add until='change' to return at the next state change. A finished job can have failed items. Read items_failed and all_failed before collecting batch_result. See kbox_help('batch_status'). |
| `batch_result` | Collect by submission_id without another GPU run. If pending=true, repeat this call with wait_s up to 30. Collect before expiry or restart. compact=true summarizes items under 40 KB. For details set compact=false or select item and fields, paging with max_bytes and offset. See kbox_help('batch_result'). |
| `batch_cancel` | Cancel a submit_cubin_batch job that has not finished: stops the driver and cancels the in-flight Modal call best-effort. Returns {cancelled, status, freed}, plus note while freed is false. A finished job is left as it is (cancelled=false). |

## profile (`mcp/tools/profile.py`)

| Tool | Description |
|---|---|
| `profile_cubin` | Nsight-Compute-profile ONE pre-built cubin (b64) on a chosen gpu_type; any tier, not on every deployment (capabilities.profile_cubin; its profile_unavailable says why). Without it: run_cubin's benchmark, KernelScope's ktime and sass_trace, or (unless profile_unavailable is set) its profile tool. A compact SpeedOfLight metric set by default or raw ncu metric names via 'metrics'. Returns the raw metrics (null where NCU gave none, named in absent_metrics), the friendly summary and a summary_header stating the frame: SM clock (clock_control 'base' default; measure_clock, default true, measures its GHz), cache_control ('all' default: flushed before every replay pass; 'none') and replay_mode ('kernel'). Slow (NCU replay): it may answer {pending: true, submission_id}; batch_result collects it. kbox_help('profile_cubin'): sets, setup launches, raw reports, what NCU cannot see. |
| `profile_cubin_batch` | Batch form of profile_cubin (Nsight Compute); any tier, not on every deployment (capabilities.profile_cubin_batch; kbox_help('profile_cubin')): N profile_cubin-shaped items (cubins/func_names/buffers/args/grid/block/smem/metrics/launch_count/timeout_s/setup/clock_control/measure_clock/cache_control/l2_start/replay_mode) in ONE GPU dispatch (serial on one worker; at most 8 items, because NCU replay is slow). Whole-batch reject on any invalid item; a per-item NCU failure returns that item's error result without aborting the rest. Ordered per-item results, same shape as profile_cubin's. An item's return_report=True stores THAT item's raw .ncu-rep as its own artifact (store_artifact=False keeps it inline instead). See kbox_help('profile_cubin'). A long run may answer {pending: true, submission_id} (wait_s); batch_result collects it. |

## sass (`mcp/tools/sass.py`)

| Tool | Description |
|---|---|
| `sass_lookup` | Pipe / throughput-stall / latency-safe-stall data for one SASS opcode (no cubin needed), NVIDIA's contract first. `timing` (kbox-timing@1) is the timing law's record: per dependency row, `spacing` is NVIDIA's contract (the answer; `contract` names its law path and read count), `observed` the silicon value, which below the contract is a lower bound for an opt-in unsafe mode only, and `floor` their max. safe_stall_source says whose number safe_stall is (contract, law, law+tables, tables); `fallback` marks an answer from kbox's older measured tables, used where the law has no contract. safe_stall is null when no stall is safe: safe_stall_basis 'scoreboard' (a variable-latency producer: wait on its write scoreboard), 'no-data', 'contract-unknown' (observed, no NVIDIA contract: no safety claim) or 'fixed-over-15' (a sm_120a warp MMA: mma_result_cycles, e.g. HMMA F32 28/28, chain 29). See kbox_help('sass_edit'). |
| `sass_analyze` | Disassemble a cubin (base64) WITH each row's control span ({S13 Y W- R- B1}: Y = the warp may yield), latency-safe stalls, unsafe-dependency hazards from the scheduler of record's verify (the check the edit gate runs) and, on sm_120, the LDGSTS fill rule (each with its fix `line`; null plus hazards_error when it cannot run here), and predicate-channel advisories. table_hazards are hints against contract-first floors (NVIDIA's contract, never a silicon value below it). Read-only. Needs nvdisasm on the server — branch on server_status.capabilities.sass_analyze. See kbox_help('sass_edit'). |
| `sass_reschedule` | Rename+reschedule a cubin's straight-line runs (base64 in → patched base64 out) with silicon-measured latency tables. Honest no-op (applied=false) when ptxas is already optimal. Register renaming needs the assembler backend — branch on server_status.capabilities.sass_reschedule_rename. ALWAYS A/B-validate the returned cubin bit-exact on hardware. See kbox_help('sass_edit'). |
| `sass_resize` | Length-changing SASS edit on a cubin (base64 in → patched base64 out): insert SASS line(s) before instruction index insert_at, or delete instruction delete_at. Branches are auto-retargeted, the kernel reassembled whole, and inserted rows get control words from the sass_sched scheduler-of-record (a control span, e.g. span='{S4 W1}', pins them instead; the scheduler then checks the pinned words and refuses a hazard unless allow_hazard). `verdict` is the verdict store's word on the returned bytes (keyed by their sha256): this call records them `verified` only when the apply's oracle gate and redump passed and nvidia_mimicry's fill judged the edit from verified words; an unverified reply says `why`. Deletes and pinned inserts branch on server_status.capabilities.sass_resize; default flagless inserts also need .sass_resize_sched. See kbox_help('sass_edit'). |
| `sass_textedit` | Whole-function SASS text edit of a cubin (base64 in, patched base64 out): dump_only gives the editable text, then send it back edited with its '# base_sha256:' line. Virtual registers (V0, D0, Q0, UV0, VP0, .vreg names, .repeat) get physical registers first, as KernelScope's sass_textedit assigns them; new and changed rows get control words from the sass_sched scheduler of record, branches are retargeted, and the result passes the nvdisasm oracle gate or the call refuses. With force_words, checks are advisory and controls stay as written. Every reply has ok. A refusal of the edit answers {ok: false, stage ('vsass', 'check', 'apply' or 'oracle'), error}, with `line` for a vsass one and `vsass` (the registers chosen) after one; a bad request (no stamp, a stale stamp, a bad option) is a tool error. On apply, `verdict` is the verdict store's word on the returned bytes. Branch on server_status.capabilities.sass_textedit. See kbox_help('sass_edit'). |

## artifacts (`mcp/tools/artifacts.py`)

| Tool | Description |
|---|---|
| `artifact_list` | List MCP-owned debug artifacts you can read, newest first. limit is 1 to 200 (default 50); kind keeps one kind; include_all=True (admin only) lists every owner's. See kbox_help('artifact_list'). |
| `artifact_read` | Read one artifact by its 24-hex id (from artifact_list or the tool that stored it). Page its raw JSON with offset/max_bytes: max_bytes defaults to 256 KiB, at most 4 MiB per call. decode_json=True (default) also returns the parsed body as json when one page holds all of it. See kbox_help('artifact_read'). |
| `artifact_delete` | Delete one artifact by id; only its owner or an admin may. Returns {deleted, artifact_id}. See kbox_help('artifact_delete'). |

## blobs (`mcp/tools/blobs.py`)

| Tool | Description |
|---|---|
| `stage_blob_status` | Check whether a blob with this sha256 is staged on the task-store volume, and how much of a partial upload arrived (resume stage_blob at offset partial_bytes). Returns {enabled, staged, path?, bytes?, partial_bytes, chunk_max_b64, max_bytes}; enabled=false means this server has no staging. A hit refreshes the blob's age in the cache. Name a staged blob in run_cubin outputs[].seed {'file': path, 'sha256': sha}. See kbox_help('stage_blob'). |
| `stage_blob` | Upload one chunk of a blob to the task-store volume (content-addressed: the final name is staging/blob-<sha256>.bin). A blob is at most 256 MiB; each data_b64 chunk at most 1,700,000 base64 chars. Chunks go in order at byte 'offset'; the LAST chunk (offset + chunk bytes == total_bytes) verifies the sha256 and publishes the file. Returns {staged, path?, received_bytes, total_bytes, committed?}. Idempotent: an already staged sha returns staged=True without writing. To resume, stage_blob_status gives the next offset. See kbox_help('stage_blob'). |
| `fetch_blob` | Page a blob home from the task-store volume: a run_cubin return.mode='volume' output (returns/blob-<sha>.bin) or a staged blob. Returns {path, data_b64 (zlib+b64), encoding, offset, chunk_bytes, total_bytes, eof}, plus sha256 on the eof page; max_bytes is up to 4 MiB raw per call (default and cap), loop on offset until eof. The blob is the output's returned_bytes: an output entry with truncated=true is a prefix of its nbytes (raise its return.max_bytes to get all of it), or, when it has return_offset, the slice from that byte (blob byte k is buffer byte return_offset + k). delete_after=True removes a returns/ blob once its last chunk is read. wait_s (returns/ only, seconds, 0 to 60; default KBOX_FETCH_RETURN_WAIT_S, 20 unless set) waits for a blob the GPU container has not committed yet. See kbox_help('stage_blob'). |
| `share_blob` | Copy a blob this client staged to a path anyone it is given to can run on or fetch: how one client hands a staged blob to another. The name is unguessable but stable, an HMAC of the store's secret, this client's key and the sha256, so sharing again gives the same path and it cannot be revoked while you keep sharing it. Returns {file: 'staging/share-<nonce>/blob-<sha256>.bin', sha256, bytes, committed}. See kbox_help('stage_blob'). |
| `promote_blob` | Copy a run's returns/ blob to staging/ on the server (no download), so a later run can name it as expected, a seed or an input. Returns {file: 'staging/blob-<sha256>.bin', sha256, bytes, committed}. See kbox_help('stage_blob'). |

## compileiq (`mcp/tools/compileiq.py`)

| Tool | Description |
|---|---|
| `compileiq_capabilities` | CompileIQ availability on THIS MCP server and supported objectives; no GPU work. available=false carries a reason and a setup hint (the engine is an optional operator install). |
| `compileiq_start` | Start a bounded CompileIQ PTXAS search with real GPU timing on the selected backend (including Modal); check compileiq_capabilities first. request: ptx, arch, cases[{item:run_cubin@1,compare_outputs:[indices]}], budget?, search_space?, bandwidth?. All selected output buffers must match the baseline byte-for-byte. GPU work queues at background priority. One campaign runs per client (the token, or its X-Kbox-Client session), 4 per server; a start past that returns status queued with queue_position and starts by itself. To validate a retained candidate after interruption, pass validate_campaign_id and request containing only optional budget overrides; inputs, candidate bytes, compiler and GPU type stay pinned. Poll compileiq_status; only fresh A/B validated winners are exported. |
| `compileiq_status` | Campaign progress and bounded trial history. after is a zero-based trial cursor. Poll about once per second. |
| `compileiq_result` | Full campaign evidence; includes ACF and cubin bytes only for a validated improvement. Owner/admin only. trials ('all', 'top:K' or '3,7'; capabilities.compileiq_result_trials) adds those trials' ACF and cubin bytes (trial_artifacts). |
| `compileiq_cancel` | Stop the campaign, drain compiler/search subprocesses and cancel in-flight GPU dispatch; a queued campaign leaves the queue. |
| `compileiq_list` | Recent campaigns visible to this owner (or admin), including campaigns from a previous server process; a queued one has its queue_position. |

