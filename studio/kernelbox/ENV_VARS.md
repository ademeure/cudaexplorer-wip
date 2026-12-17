# KernelBox environment variables

Two kinds of variable tune KernelBox.

- **MCP server settings** are the rows of `FIELDS` in `python/kernelbox/mcp/settings.py`. The server reads
  them once, at start-up, and `kbox mcp` derives its command-line flags from the same rows. A flag beats the
  environment, which beats the table's default, and the Mode C preset (`kbox mcp --mode-c`) yields to both.
  The table below was generated from those rows, and `kbox mcp --help` prints the flags of the code you
  run. Bearer tokens are the one exception: `mcp/auth.py` reads them, and no `Settings` object ever holds
  one.
- **Library and deploy variables** are read by other kernelbox modules, some once per process or at Modal
  deploy, and some on every call. Each table below says where its rows are read.

A Modal container does not inherit the deploying shell's environment. Only the names in
`settings.MODAL_IMAGE_ENV` are baked into the MCP image, and tokens never are, because the `kbox-mcp-tokens`
Secret is their only source. So a server setting outside that list keeps its default on Modal. A setting
that fails to parse (`inf`, `nan`, a non-number, a value out of range) stops the server at start-up with a
message that names the variable. The scheduler's lenient settings warn and keep their default instead, and
so do the router's GPU-result settings (`KBOX_HARNESS_RESULT_MAX_BYTES`, `KBOX_HARNESS_RESULTS_MAX_BYTES`,
`KBOX_HARNESS_SPILL_READERS` and `KBOX_RESULT_SPILL_WAIT_S`), which `kernelbox._gpu_client` and
`kernelbox.result_spill` read at import. A spilled run_harness result over its byte cap is refused from
volume metadata, before any download.

## MCP server settings

| Variable | Default | Flag | What |
|---|---|---|---|
| `KBOX_MCP_STORELESS` | off | `--storeless` | storeless mode, local GPU only: no task, artifact or persistence store, no staging and no CompileIQ |
| `KBOX_MCP_URL` | unset |  | the MCP endpoint --selftest probes |
| `KBOX_MCP_TOKEN_FILE` | unset |  | the token JSON --selftest probes with |
| `KBOX_MCP_RPM` | 30; Modal: 60; Mode C: 60 | `--rate-limit` | GPU requests/min per agent |
| `KBOX_MCP_BURST` | 5; Modal: 10; Mode C: 10 | `--burst` | rate-limit burst |
| `KBOX_MCP_STORAGE_RPM` | 600; Mode C: 1200 | `--storage-rate-limit` | blob-tool requests/min per agent |
| `KBOX_MCP_STORAGE_BURST` | 100; Mode C: 200 | `--storage-burst` | blob-tool burst |
| `KBOX_MCP_GPU_CONCURRENCY` | unset; Modal: 4; Mode C: 4 | `--gpu-concurrency` | concurrent GPU evaluations (unset: 1 on the local backend, 4 on Modal, where each call bills its own GPU container; 1 serialises) |
| `KBOX_MCP_MAX_QUEUE` | 20; Mode C: 32 | `--max-queue` | GPU queue depth |
| `KBOX_MCP_GPU_PER_AGENT_CAP` (fallback `KBOX_GPU_QUEUE_PER_AGENT_CAP`) | 4; Mode C: 4 | `--gpu-per-agent-cap` | active+queued GPU requests per non-admin agent |
| `KBOX_MCP_TIMEOUT` | 120 | `--timeout` | submission wall-clock timeout (s) |
| `KBOX_MCP_GPU_TASK_TIMEOUT_S` | 120 | `--gpu-task-timeout` | default per-GPU-task timeout (s) |
| `KBOX_MCP_GPU_EVAL_TIMEOUT_S` | 10 | `--gpu-eval-timeout` | in-container validation timeout (s) |
| `KBOX_MCP_PLACEMENT_S` | 300 | `--placement-s` | extra wait for a Modal GPU container to start (s) |
| `KBOX_MCP_ASYNC_PLACEMENT_S` | 300 | `--async-placement-s` | wait for a Modal GPU container to start, for a submit_cubin_batch job (s) |
| `KBOX_MCP_GPU_BACKEND` | local; Modal: modal | `--gpu-backend` | where cubins execute |
| `KBOX_MCP_MODAL_GPU` (fallback `KBOX_VALIDATE_GPU`, `KBOX_MODAL_GPU`) | H100 | `--modal-gpu` | Modal GPU type |
| `KBOX_MCP_LOCAL_STATE_DIR` | unset | `--local-state-dir` | base directory of Mode C state |
| `KBOX_MCP_PERSISTENCE_STORE` | unset | `--persistence-store` | SQLite file for coordinator state |
| `KBOX_MCP_LOG_LEVEL` | INFO | `--log-level` | log level |
| `KBOX_MCP_LOG_JSON` | off | `--log-json` | JSON log lines |
| `KBOX_MCP_SUBCLIENT_MAX` | 64 |  | live sub-clients per token, a table that only feeds a log line: at the cap a new id takes the place of the one seen least recently, and is never refused or folded |
| `KBOX_MCP_MAX_REQUEST_MIB` | 64 |  | streamable-HTTP POST body cap (MiB) |
| `KBOX_MCP_VIEWER_BASE_URL` | empty |  | KernelScope viewer base URL for deep links (empty = no link) |
| `KBOX_TRUSTED_POSTURE_AGENTS` | none |  | agent ids allowed posture='trusted' |
| `KBOX_MCP_STUDIO_AGENTS` | none |  | agent ids of a studio's own token (one KernelScope serve for many users): capped at KBOX_MCP_STUDIO_GPU_CAP at any tier |
| `KBOX_MCP_STUDIO_GPU_CAP` | 8 |  | active+queued GPU requests per studio agent, all its users together |
| `KBOX_MCP_PERSON_GPU_CAP` | 3 |  | GPU jobs running or waiting per person (a person-tier token's sub-client), inside the token's own caps; one more is refused, not queued. A personal install's KernelBox runs one GPU job at a time, so 3 is one running and two waiting |
| `KBOX_MCP_PERSON_UNDATED_CREDENTIALS` | off |  | 1 = take a person's own credential that has no date, as a front older than dated credentials makes it, and which never ends; any other value, or unset, refuses it with 401. Set it only while such a front runs against this KernelBox |
| `KBOX_PAGE_ORIGINS` | none |  | comma-separated page origins (https://host, no path) that may link a browser key and call /page/v1/*; empty = no page routes |
| `KBOX_PAGE_ONLY` | off |  | 1 = serve only the page routes: no /mcp and no bearer tokens (needs KBOX_PAGE_ORIGINS) |
| `KBOX_PAGE_POOL_ADMIN` | off |  | 1 = allow /page/v1/gpu on a mixed-owner server (serving both /mcp and /page/v1/*) to change shared pool windows, daily limits, or force-stop pools; implied by KBOX_PAGE_ONLY=1 |
| `KBOX_GPU_USD_PER_DAY` | unset |  | daily GPU spend cap in USD at the catalog's prices, reset at 00:00 UTC; a GPU call that may pass it is refused with code budget (unset = no cap) |
| `KBOX_GPU_USD_PER_AGENT_DAY` | unset |  | each token's share in USD of the daily GPU spend cap, all its sub-clients together (admin tokens have none), reset at 00:00 UTC; a GPU call that may pass it is refused with code budget (needs KBOX_GPU_USD_PER_DAY; unset = no share, 0 = only admin tokens run GPU calls) |
| `KBOX_GPU_USD_CEILING` | unset |  | the highest daily GPU spend cap in USD a page may set through /page/v1/gpu (its limit action); KBOX_GPU_USD_PER_DAY is the cap at the start and must not be above it (unset = KBOX_GPU_USD_PER_DAY, so a page may lower the cap but never raise it) |
| `KBOX_BUNDLE_SHA256` | unset |  | the sha256 of the KernelBox bundle this deployment came from, which /page/v1/status reports (unset = none) |
| `KBOX_PROFILING_UNAVAILABLE` | empty |  | a deployment without GPU perf counters (no NCU): the reason, in words. profile_cubin[_batch] refuse with it before any GPU starts, and server_status reports capabilities.profile_unavailable (empty = profiling on) |
| `KBOX_MCP_HARNESS` | on |  | who may call run_harness: on (every tier, the default), admin, or off. The operator's lockdown, baked into the Modal MCP image; a refused caller sees capabilities.run_harness false |
| `KBOX_PACKAGE` | empty |  | the release package this deployment is: fast (no run_harness, no ncu, five arches) or full; empty = unset. Set at deploy time and baked into the Modal MCP image; run_harness refuses in fast and server_status says so |
| `KBOX_MCP_DEFAULT_CLASS` | human |  | actor class of a token that names none |
| `KBOX_MCP_HUMAN_RATE_LIMIT_EXEMPT` | off |  | human-class callers skip the rate limiters |
| `KBOX_MCP_QUEUE_VISIBILITY` | all |  | what gpu_queue shows of other callers' work |
| `KBOX_MCP_CPU_PRECOMPILE_CPU` | 0.5 |  | CPU per precompile worker |
| `KBOX_MCP_CPU_PRECOMPILE_MEMORY_MB` | 1024 |  | memory per precompile worker (MiB) |
| `KBOX_MCP_BATCH_PER_AGENT_CAP` | 8 |  | unfinished submit_cubin_batch jobs per agent |
| `KBOX_MCP_BATCH_RESULT_TTL_S` | 600 |  | how long a finished batch result is kept (s) |
| `KBOX_MCP_BATCH_MAX_JOBS` | 64 |  | batch jobs kept in total |
| `KBOX_MCP_BATCH_RESULT_MAX_BYTES` | 0; Modal: 536870912 |  | bytes of finished batch results kept in total; past it a result a caller has collected goes first, then one larger than the whole budget, then the oldest, and a caller whose uncollected results hold more than a quarter of it loses its own first, and from a quarter on is refused new batch submissions until it collects one (0 = no budget) |
| `KBOX_MCP_BATCH_CALL_GRAPH` | off |  | read the Modal call graph for batch placement |
| `KBOX_MCP_SYNC_PENDING_S` | 45 |  | a blocking GPU call (run_cubin[_batch], run_harness, profile_cubin[_batch]) still running after this many seconds answers pending and runs on as a batch job (a call's wait_s sets its own); 0 = off: every call waits to its end |
| `KBOX_NCU_MAX_TOTAL_BUFFER_BYTES` | 8 GiB |  | profile_cubin buffer bytes per item |
| `KBOX_NCU_REPORT_DIR` | /var/kbox-task-store/ncu_reports |  | where volume-staged .ncu-rep files land |
| `KBOX_ONE_OFF_FILE_ROOT` | unset |  | the worker's file root (unset: /var/kbox-task-store); the server reads staged .ncu-rep files from its ncu_reports/ |
| `KBOX_NCU_REPORT_WAIT_S` | 20 |  | how long to wait for a volume-staged report's commit (s) |
| `KBOX_NCU_REPORT_TTL_S` | 3600 |  | age at which an unclaimed staged report is swept (s) |
| `KBOX_STAGING_MAX_BYTES` | 2 GiB |  | staged-blob bytes in all; past it the store's least recently used go first, whichever client's |
| `KBOX_STAGING_OWNER_MAX_BYTES` | 1 GiB |  | staged artifact bytes one client keeps; past it its least recently used artifacts go first, each whole |
| `KBOX_STAGING_TTL_S` | 604800 |  | staged-blob age cap (s) |
| `KBOX_STAGING_ARTIFACT_TTL_S` | 259200 |  | a staged artifact's age cap: seconds after its last use, a run that binds it included (s) |
| `KBOX_RETURNS_TTL_S` | 300 |  | age at which a returns/ blob is swept (s) |
| `KBOX_FETCH_RETURN_WAIT_S` | 20 |  | fetch_blob's default wait for an uncommitted returns/ blob (s) |
| `KBOX_HARNESS_RESULT_MAX_BYTES` | 16777216 |  | router cap on one run_harness result (bytes; at most the 64 MiB of any GPU result) |
| `KBOX_HARNESS_RESULTS_MAX_BYTES` | 33554432 |  | router cap on all results of one run_harness dispatch (bytes; at most 128 MiB) |
| `KBOX_HARNESS_SPILL_READERS` | 4 |  | run_harness spill readers at once in the router; when all are busy a spilled result fails at once with 'router busy, retry' |
| `KBOX_RESULT_SPILL_WAIT_S` | 30 |  | how long the router waits for a spilled GPU result the container has not committed yet (s, 1 to 3600: the commit can land after the result); for run_harness it bounds the whole read. A result small enough to come back inline is never held to it |
| `KBOX_HARNESS_EXT_CACHE` | off |  | the run_harness build cache for torch extensions (load_inline / load): on = a build of the same inputs is stored per workspace (the caller's token, or its sub-client) in <task store>/ext_cache and loaded instead of rebuilt; off (the default) = every run builds, exactly as before. Needs a task store |
| `KBOX_HARNESS_EXT_CACHE_MAX_BYTES` | 536870912 |  | build cache: bytes one token may keep, its sub-clients together (and so one workspace); past it the least recently used entries, then workspaces, go |
| `KBOX_HARNESS_EXT_CACHE_TOTAL_BYTES` | 4 GiB |  | build cache: bytes the whole store may keep, every tenant together; past it the least recently used tokens' caches go |
| `KBOX_HARNESS_EXT_CACHE_ENTRY_MAX_BYTES` | 67108864 |  | build cache: the largest .so it stores |
| `KBOX_HARNESS_EXT_CACHE_SHIP_BYTES` | 67108864 |  | build cache: bytes of a workspace's most recently used entries copied into one run (at most 16 entries); an entry left out is rebuilt |
| `KBOX_HARNESS_EXT_CACHE_TTL_S` | 604800 |  | build cache: an entry unused this long is deleted (s) |
| `KBOX_POWER_SAMPLES` | on |  | sample the GPU's power during every timed run_cubin item (its benchmark.power, kernelbox.power_sampler); 0 = an item that does not say gets benchmark.power false (an item's own true still samples) |
| `KBOX_PHASED_DEV_CAPS` | off |  | lift benchmark.phased's bounds for a dev deploy's measurements (idle_ms to 10 s, measure_ms to 60 s, all phases to 90 s) and take benchmark.phased_dev; set on the router and the GPU app alike; kernelbox.deploy refuses it for --env main |
| `KBOX_PHASED_MAX_PHASE_MS` | unset |  | cap each phase of a benchmark.phased item at this many ms, 50 to 10000, which makes Power a quick estimate of the measured phase alone: pre_ms and post_ms are 0 (no settle wait, no cool-down), the other keys' max and default drop to the cap, over phased_dev_caps' lift too, no idle baseline is taken, and the warm-ups stop after the cap's time. The capability exports the lower numbers and the cap as limits.max_phase_ms, so KernelScope runs a phased Compare in 2 rounds. Unset, the bounds and defaults are the schema's own. A self-host page-only GPU studio sets 200 unless its operator sets a value |
| `KBOX_MCP_PERSIST_THREADS` | 4 |  | write-through persistence threads (at least 2) |
| `KBOX_MCP_PERSIST_PENDING_MAX` | 256 |  | queued write-through writes before new ones are dropped (at least 8) |
| `KBOX_GPU_LEASE` | unset |  | co-tenant lease path (<path>.want / <path>.busy) |
| `KBOX_GPU_LEASE_DRAIN_MAX_S` | 10 |  | how long a run waits for the co-tenant to drain, or for its turn from the broker (s) |
| `KBOX_GPU_BROKER` | unset |  | cuda-queue broker socket this server takes turns on its local GPU from, instead of KBOX_GPU_LEASE |
| `KBOX_GPU_BROKER_SDK` | unset |  | cuda-queue checkout whose gpuqueue client holds the broker lease (with KBOX_GPU_BROKER) |
| `KBOX_GPU_LEASE_PROGRESS_S` | 300 |  | maximum time a local co-tenant lease can run without a completed item or chunk (seconds, up to 300) |
| `KBOX_MCP_PRIORITY_SCHED` | off |  | the priority (human-first) GPU scheduler |
| `KBOX_MCP_SCHED_SLOTS` | unset |  | scheduler slots (default: the GPU concurrency; ceiling: the backend's execution ceiling) |
| `KBOX_MCP_LLM_MIN_SHARE` | 0 |  | guaranteed llm share of the slots |
| `KBOX_MCP_LLM_MIN_SLOTS` | 0 |  | guaranteed llm slots |
| `KBOX_MCP_HUMAN_HEADROOM` | 1 |  | slots held back for humans |
| `KBOX_MCP_SCHED_WINDOW_S` | 30 |  | fair-share window (s) |
| `KBOX_MCP_SCHED_RESERVE_IDLE` | off |  | keep the human headroom even when no human waits |
| `KBOX_MCP_SCHED_BG_CHUNK_ITEMS` | 1 |  | items in one chunk of a background batch, which checks the slot between backend calls (0 = never yield) |
| `KBOX_MCP_SCHED_BG_CHUNK_S` | 0.25 |  | target seconds of one background backend call of a session batch: its cheap chunks merge into one call up to it (0 = one chunk per call) |
| `KBOX_MCP_SCHED_BG_PREEMPT_MAX` | 3 |  | kills of one background chunk before it is protected |
| `KBOX_MCP_SCHED_BG_PROTECT_S` | 0.5 |  | protection window of a chunk past its kill budget (s) |
| `KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S` | unset |  | ceiling on a background item's eval_timeout_s (unset or 0 = no cap) |
| `KBOX_MCP_EVAL_TIMEOUT_MAX_S` | 60 |  | most seconds a run_cubin item's eval_timeout_s may be for a caller above the person tier: 60 unless an operator raises it, at most 120. A person-tier caller keeps 60 and the two KBOX_MCP_PERSON_ limits below. The submission and task timeouts still bound the whole call, so a launch that needs all of a raised watchdog may need those raised too. server_status names a raised value as capabilities.eval_timeout_max_s |
| `KBOX_MCP_MAX_OUTPUT_BYTES` | unset |  | most bytes the outputs of one run_cubin item may request in all for a caller above the person tier, when that is above the process's own cap (KBOX_ONE_OFF_MAX_OUTPUT_BYTES, 8 GiB). Unset, or for a person-tier caller, the process's cap holds. The item carries the raised cap to the worker, which checks the resolved sizes against it. server_status names a raised value as capabilities.max_output_bytes |
| `KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S` | 10 |  | most seconds one worker wait of a person-tier caller's launch may take: a longer eval_timeout_s, or a higher worker default (KBOX_KERNEL_TIMEOUT_S), is clamped down to it and each result's person_limit says so. An item with a benchmark waits for a whole chained sample under one watchdog, which the worker cannot set apart from the item's standalone first launch, warmups or one-launch samples, so that whole item's limit is KBOX_MCP_PERSON_GPU_CALL_MAX_S instead: a hung launch in it holds the GPU up to that ceiling. The worker never lets a sanitizer item's watchdog below 30 s or a coredump item's below 15 s, so a person's is held to that floor |
| `KBOX_MCP_PERSON_GPU_CALL_MAX_S` | 60 |  | most seconds one GPU call of a person-tier caller (a run, a batch or a profile, single or batch) may hold the GPU slot on the local backend: its dispatch deadline, at which the worker is killed, counting killed attempts of a yielding batch but not time in the queue or a profile's wait for the profiler, and a profile's timeout_s, the 180 s default of a section set included. A kernel_source compile counts too: its include jail's child is killed at the ceiling, and with the jail off a person's kernel_source is refused. A person's disassemble_kernel compile, which holds no GPU, is held to the same number. Not applied on Modal, where a call's one deadline also covers import, queue and placement |
| `KBOX_MCP_SCHED_SHORT_ITEMS` | 8 |  | background runs declared whole_step with at most this many items take the short lane (0 = off) |
| `KBOX_MCP_SCHED_SHORT_STARVE_S` | 5 |  | longest wait of bulk background work behind the short lane (s) |
| `KBOX_MCP_TASK_STORE_DIR` | unset |  | Modal: the task-store volume mount (default: the volume's mount path; empty = no task store) |
| `KBOX_MCP_ALLOW_STREAM_GET` | off |  | Modal: let long-lived streamable-http GETs through |
| `KBOX_MCP_SCALEDOWN_S` | 60 |  | Modal: mcp_server scaledown window (s) |
| `KBOX_MCP_TIMEOUT_S` | 300 |  | Modal: per-request timeout (s) |
| `KBOX_MODAL_GPU_TIMEOUT` | 300 |  | Modal: the GPU Function timeout (s); a GPU call cannot outlive it |
| `KBOX_MCP_MIN_CONTAINERS` | 1 |  | Modal: always-on router containers (0 = scale to zero) |
| `KBOX_MCP_NONPREEMPTIBLE` | off |  | Modal: run the router on non-preemptible capacity (3x its CPU and memory price). A preempted router restarts empty: blocking calls in flight and every batch id are lost; 1 = non-preemptible |
| `KBOX_ROUTER_LABEL_SUFFIX` | unset |  | Modal, at deploy only: the router's address ends in kernelbox-mcp-server-<suffix> (10 lowercase hex digits, drawn once by studio/cloud/bootstrap.py); unset, Modal's own label |
| `KBOX_MCP_COMPILEIQ` | off |  | Modal: build the coordinator with the optional CompileIQ engine (exactly '1' is on) |
| `KG_SCHED_DEFAULT` | unset | `--sched-default` | the sass_* tools' scheduling preset when a call names none (sass_reschedule, sass_resize): nvidia_mimicry (unset), conservative, conservative_edits or exact; old names work. A lowering (hardware, nvidia_mimicry+rows) is refused here: only one call's sched may name it |

Notes on the rows above:

- **Three rate-limit buckets.** The GPU bucket (`KBOX_MCP_RPM` /
  `KBOX_MCP_BURST`) is drawn by every GPU-touching tool and by a compile on
  the server's host (`disassemble_kernel`); its denial reads
  `Rate limit exceeded … Limit: N GPU requests/min per agent, burst B. …`
  (`per client` for an X-Kbox-Client sub-client). The SASS bucket is drawn
  only by `sass_analyze`, `sass_reschedule`, `sass_resize` and
  `sass_textedit`, once per call (`sass_lookup` draws none). It takes the GPU
  bucket's rate and burst and its keys, but it is a bucket of its own, so a
  burst of SASS calls never spends an agent's GPU runs, as blob calls never
  do; its denial reads `… Limit: N SASS tool calls/min …`. It is kept in
  memory only, so a restart gives every caller a fresh burst of it, which
  costs only CPU. The storage bucket
  (`KBOX_MCP_STORAGE_RPM` / `KBOX_MCP_STORAGE_BURST`) is drawn only by
  the blob tools `stage_blob`, `fetch_blob`, `promote_blob` and `share_blob`: a
  `stage_blob` upload is charged once, on its first chunk (`offset=0`),
  every `promote_blob` and `share_blob` call once, and every `fetch_blob` call, so a
  reader keeps `max_bytes` at its default (4 MiB, the cap);
  `stage_blob_status` draws neither.
  They are separate because a blob call costs disk and bandwidth, never GPU
  seconds: when both drew one bucket, staging one 64 MiB pack group (about 40
  chunked calls) spent an agent's GPU quota and denied its real runs. The
  storage bucket only bounds a denial-of-service. Every denial message rounds
  the printed wait up, so sleeping that long always suffices. The GPU and
  storage buckets write through to the persistence store under separate key
  namespaces (`rate_limiter`, `storage_rate_limiter`).
  `KBOX_MCP_HUMAN_RATE_LIMIT_EXEMPT` exempts the `human` actor class from all
  three.
- **The priority scheduler** (`KBOX_MCP_PRIORITY_SCHED` and the
  `KBOX_MCP_SCHED_*`, `KBOX_MCP_LLM_MIN_*`, `KBOX_MCP_HUMAN_HEADROOM` rows) is
  off by default, and then the plain FIFO queue runs unchanged. On, `human`
  tokens dispatch before `llm` tokens, each line with its own depth budget;
  a token that names no class is `KBOX_MCP_DEFAULT_CLASS`.
  `KBOX_MCP_SCHED_SLOTS` defaults to the GPU concurrency and is clamped, with a
  warning, to the backend's real execution ceiling (the Modal account's GPU cap
  of 10, or `--gpu-concurrency` locally),
  because phantom slots would run background work beside a human's on one
  GPU. The background chunking and mid-item kill rows
  (`KBOX_MCP_SCHED_BG_*`) apply on the local backend only.
  `KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S` only
  lowers a background item's watchdog, never raises it. Guides:
  [docs/KBOX_SHARED_GPU_UX_OPERATOR_GUIDE.md](docs/KBOX_SHARED_GPU_UX_OPERATOR_GUIDE.md)
  and [docs/KBOX_PREEMPTION.md](docs/KBOX_PREEMPTION.md).
- **`KBOX_GPU_LEASE`** is a cooperative lease with a co-tenant trainer on the
  local backend (`<path>.want`, `<path>.busy`); a path that cannot be opened
  stops the server at start-up. Past `KBOX_GPU_LEASE_DRAIN_MAX_S` a run starts
  anyway, the server logs it, and the result carries `lease_undrained`.
  Protocol: [docs/MCP_OPERATOR_REFERENCE.md](docs/MCP_OPERATOR_REFERENCE.md).
- **`KBOX_GPU_BROKER`** and **`KBOX_GPU_BROKER_SDK`** take the local GPU in
  turns from a cuda-queue broker instead of `KBOX_GPU_LEASE`, handing over
  only between two items. They go together, and exclude `KBOX_GPU_LEASE`.
  The broker's policy sets the turns:
  [docs/MCP_OPERATOR_REFERENCE.md](docs/MCP_OPERATOR_REFERENCE.md) §5.5.
- **`KBOX_MCP_MAX_REQUEST_MIB`** exists because the mcp library's default
  body cap is 4 MiB and its client does not surface a 413; the server
  advertises the cap as `capabilities.max_request_body_bytes`.
- **`KBOX_MCP_VIEWER_BASE_URL`**, when set, adds a `viewer_url`
  (`<base>#kernel=<source_sha16>`) to `disassemble_kernel` entries, the hash
  the KernelScope viewer resolves. Unset, the field is omitted, never a
  placeholder.
- **`KBOX_TRUSTED_POSTURE_AGENTS`** is the server-side allowlist for
  `posture: "trusted"` on `run_cubin_batch`: listed agents get the warm
  `TrustedGpu` lane instead of the single-use sandbox (about 8 s cold start per
  call), and get it when they name no posture (`posture: "untrusted"` opts
  one call out), unless they are also on `KBOX_MCP_STUDIO_AGENTS` (a studio's
  token, which never gets that lane: [MCP_AUTH.md](MCP_AUTH.md)); everyone
  else is downgraded, and the envelope says so
  ([docs/KBOX_MODAL_TOPOLOGY.md](docs/KBOX_MODAL_TOPOLOGY.md)). The client
  half is `KBOX_MCP_POSTURE=trusted` in the KernelScope serve env.
- **`KBOX_MCP_TIMEOUT_S`** is Modal's per-request cap on the MCP container,
  distinct from `KBOX_MCP_TIMEOUT` (one submission's wall clock).
  `KBOX_MCP_MIN_CONTAINERS=1` keeps the router warm: at scale-to-zero each idle
  gap cold-started it (12-27 s) and dropped all in-memory state, including
  the GPU session manager.

## MCP tokens (`mcp/auth.py`)

| Env var | Default | Format | Effect |
|---|---|---|---|
| `KBOX_MCP_TOKEN` | unset | single bearer token string | Two meanings, by process. **Server** (`kbox mcp`, `mcp/auth.py`): a single-admin-token convenience, read only when no `--tokens-file`, `--token`, `KBOX_MCP_TOKENS_JSON` or `KBOX_MCP_TOKENS` applies; that token is then the deploy's only admin. Set-but-empty/whitespace aborts startup (exit 1). **Client** (`kbox run`, `kbox sass ab --remote`, KernelScope, scripts: anything that calls through `rsi_core.mcp`): the bearer token this client sends; see the client-side table below. A shell that exports it for a local server also makes every client in that shell call as that admin. |
| `KBOX_MCP_TOKENS` | unset | comma-separated `token:agent_id` pairs | Multiple standard-tier tokens. A non-blank value whose pairs are all invalid aborts startup (exit 1). |
| `KBOX_MCP_TOKENS_JSON` | unset | JSON blob (simple or `agents`-keyed full format) | Multi-agent tokens with mixed tiers. See `MCP_AUTH.md` for full schema. Wrong-shape JSON or zero valid entries aborts startup (exit 1); only `{}`/`{"agents": {}}` count as unconfigured. |
| `KBOX_MCP_EXTRA_TOKENS_JSON` | unset | JSON blob (same schema as `KBOX_MCP_TOKENS_JSON`) | Extra env-loaded tokens merged after the primary source, useful for local direct-validator tokens without rewriting the primary Modal Secret value. |

Token agent ids must match `^[A-Za-z0-9_.@-]{1,64}$`; anything else (a
newline, colon, slash, whitespace) is rejected at parse time with a warning,
which prevents log injection and cache-key pollution. Schema and rotation:
[MCP_AUTH.md](MCP_AUTH.md).

## MCP policy read outside Settings

| Env var | Default | Range | What it does |
|---|---|---|---|
| `KBOX_MCP_OPEN_GPU_TYPES` | unset | comma-separated GPU labels | Which `gpu_type` labels a standard-tier caller may select (`studio/kerneltools/python/kerneltools/gpu_catalog.py`). **FAIL-CLOSED when unset**: with no value, standard-tier callers get no choice at all and are told to ask the operator, rather than silently falling back to an expensive default. The deploy sets it from the GPU catalog. |

## Modal deploy and containers (read at deploy or container start)

| Env var | Default | Range | When to tune |
|---|---|---|---|
| `KBOX_MODAL_GPU` | `"B200"` | Modal GPU name (`B200`, `H100`, `L4`, ...) | The GPU type the Modal GPU classes are declared with when the app is deployed. `modal_sandbox.DEFAULT_GPU` reads `KBOX_MODAL_GPU`, then `KBOX_VALIDATE_GPU`, then `KBOX_MCP_MODAL_GPU`, and falls back to B200. A run that names no GPU type goes to the server's `modal_gpu` setting instead (`KBOX_MCP_MODAL_GPU` in the table above), which is H100 by default. |
| `KBOX_MODAL_REGION` | `auto` | `auto` / region string | Legacy placement policy for worker functions. Automatic omits the constraint. GPU-specific policy overrides this; MCP is independent. |
| `KBOX_MODAL_GPU_REGION` | `auto` (inherits explicit legacy worker setting) | `auto` / region string | Placement of all GPU execution classes and GPU-backed DSL workers. `us-east` pins GPUs; `auto` overrides a legacy pin. CPU-only workers are unaffected. |
| `KBOX_MCP_REGION` | `auto` | `auto` / region string | Independent MCP server container placement. Set `us-east` to pin only MCP, or set both knobs to pin GPUs and MCP. This does not change Modal input routing. |
| `KBOX_MODAL_GPU_TIMEOUT` | `300` | int seconds, `> 0` | The GPU classes' Function timeout: no GPU call outlives it. Raise for long benchmarks; drop to fail fast in CI. The MCP deploy refuses a `KBOX_MCP_GPU_TASK_TIMEOUT_S` or `KBOX_MCP_TIMEOUT` above it, and a profile batch's budget stops at it. |
| `KBOX_GPU_TORCH_STUBS` | `0` | `0` / `1` (anything else refuses the deploy) | Deploy-time; a base switch (`modal_shared.BASE_SWITCHES`), so a release record says which GPU image it holds and a pull with a different value builds. `1`: `OneOffGpuEvaluator` and `TrustedGpu` (run_cubin, profile, ktime) get a GPU image whose torch has generated stub cuBLAS/cuBLASLt/cuDNN/cuFFT/cuFile/cuRAND/cuSPARSE/cuSPARSELt/NCCL/NVSHMEM libraries (and no cuSOLVER or Triton): about 2 GB less to pull. `HarnessGpuEvaluator` (run_harness, posted torch code) keeps the full image. The image build fails, never the container, when a stub misses a symbol torch imports (`kernelbox/_torch_stubs.py`: readelf coverage check + an `LD_BIND_NOW` import). A torch call into a stubbed library aborts the process with `kernelbox torch stub: <lib>: <symbol> was called, ...`; `torch.linalg` on CUDA raises at the lazy load of cuSOLVER. `0` builds one image, as before. With `1` the full image `run_harness` needs is not in a release record, so it always builds. |
| `KBOX_GPU_TORCH_STUBS_KEEP_TRITON` | `0` | `0` / `1` | Deploy-time base switch, like `KBOX_GPU_TORCH_STUBS`; with `KBOX_GPU_TORCH_STUBS=1`: keep Triton in the stubbed image (about 0.2 GB compressed). Without it, `fast` pattern seeds take the CPU-expanded path (`_seed_device.py` falls back when `import triton` fails). |
| `KBOX_CUDA_TOOLKIT_VERSION` | `13.5.37` | wheel version | The CUDA toolkit the slim GPU and CPU-NVRTC images install from NVIDIA's wheels (`modal_shared._add_cuda_toolkit_slim`). **This is the one that decides the compilers** (nvcc, ptxas, NVRTC, cudart). The devel images run their base's own toolkit (`modal_shared.CUDA_BASE`, CUDA 13.5.0), and their build fails unless it is this version. nvdisasm is the ISA oracle and installs at `rsi_core.toolkit.ORACLE_VERSION` (13.5.37 too), the build the schemas, corpus and evidence were earned with, here and on the MCP image (`_add_nvdisasm`). Verified on a build host against the local 13.5.37 install (ptxas sha256 and the NVRTC sm_120a codegen fingerprint). |
| `KBOX_GPU_BASE` | `slim` | `slim` or `devel` | Base of the Modal GPU image at deploy time. `slim` = `python:3.12.14-slim-trixie` + build-essential + the pinned toolkit wheels (+ profiler API, compute-sanitizer, a link-time libcuda stub) instead of the CUDA devel image: no multi-GB devel tree to pull (fast install). Proven byte-identical (24/24 cubin hashes); `devel` stays the default until a deploy smoke passes. |
| `KBOX_CODE_COMMIT` | set by the image build | 40 lower-case hex | The commit a KernelBox Modal image was built from, baked as each image's last `.env()` layer by `kernelbox._modal_prebuilt` when the tree has no tracked change but a release record (an installer tree: its `INSTALLER.json` commit). The images have no `.git`, so `server_status` `code_version` reads this first (`mcp/settings.py:code_commit`, with `dirty` false) and asks git only without it; a malformed value is ignored. A pulled release image keeps its own build's commit. Never set it by hand. |
| `KBOX_GPU_APP_BUILD` | set by the deploy | any id | The router's deploy id (`kernelbox.gpu_app_state`). KernelBox is two Modal apps: `kernelbox` (the router, the CPU compilers, the sweep) and `kernelbox-gpu` (the GPU classes), deployed side by side by `python -m kernelbox.deploy deploy` (the GPU app in its child `deploy-gpu`) so the router is up while the GPU image still imports. The deploy writes `{build, state}` into the Modal Dict `kbox-gpu-app` (`importing`, then `ready` or `failed`) and hands the router this id as a Secret; a GPU dispatch on a router with an id waits while the record says ITS build is `importing` ("GPU image still importing (N s)", batch status `gpu_importing`), refuses on `failed`, and goes on another build's record (an older router during an update). Set it in the deploy shell only to name the deploy yourself; the child gets the parent's. |
| `KBOX_GPU_APP_WAIT_S` | `1800` | seconds > 0 | How long a GPU dispatch waits for KernelBox's GPU app (`kernelbox.gpu_app_state`), counted from the deploy record's `started_at`; past it the dispatch is refused as a deploy that never finished. A FULL gpu image imports in 81-123 s cold; images built at deploy time take minutes. Read in the router container (bake it with the router's env). |
| `KBOX_REFUSE_REAL_DEPLOY` | unset | a reason | Test net (the test suite sets it): `kernelbox.deploy` starts no GPU-app child process and `deploy-gpu` refuses, so a test whose fake missed cannot deploy from a child the in-process patch of `modal.App.deploy` does not reach. Never set it on a real deploy. |
| `KBOX_CPU_NVRTC_BASE` | `slim` | `slim` or `devel` | Same switch for the CPU-NVRTC image: the pinned toolkit wheels on `python:3.12.14-slim-trixie` instead of the CUDA devel image. Same wheels and NVRTC pin, so the cubin bytes are the same. |
| `KBOX_SWEEP_SCHEDULE` | `auto` | `auto` / `on` / `off` (anything else refuses at import) | Deploy-time. Whether `cubin_cache_sweep` (the daily cubin-cache eviction) carries Modal's `schedule=Period(days=1)`. Modal allows 5 scheduled functions per WORKSPACE, across all apps and environments, so a deploy into a workspace with no free slot fails. `auto` = `on` in a git checkout, `off` in an installer tree (no `.git`, `INSTALLER.json`; a third-party install). `off` deploys the sweep unscheduled: the cubin cache is then never evicted (entries are keyed by toolkit version, so stale ones are harmless, just unreclaimed). If Modal still refuses, `kernelbox.deploy` exits 7 and says so. |
| `KBOX_PACKAGE` | unset (no preset) | `fast` / `full` / unset (anything else refuses) | Deploy-time. The release package, a PRESET of the base switches (`release_package.PACKAGES`, applied by `modal_shared.switch_value`). `fast` = `KBOX_GPU_BASE=slim` (no Nsight Compute) + `KBOX_GPU_TORCH_STUBS=1` + `KBOX_CPU_NVRTC_BASE=slim`, and NO `HarnessGpuEvaluator`: `run_harness` is not deployed (router refuses with a readable text, `server_status` shows `capabilities.run_harness_unavailable`), no `gpu-full` image, and profiling is reported unavailable. `full` = `KBOX_GPU_BASE=devel` (ncu) + stubs off + the harness + `KBOX_CPU_NVRTC_BASE=slim`. A base switch set explicitly to a value the package contradicts refuses at import (it names both). Recorded per image in the release record's `bases.switches`, so a pull for the other package builds. Baked into the MCP image env. |
| `KBOX_CUDA_CCCL_VERSION` | `13.3.5.0.6` | wheel version | CCCL (libcu++: `<nv/target>`, `<cuda/std/*>`) for the slim images' toolkit, the one CUDA 13.5.0's redist manifest ships, and the one the devel images' CUDA 13.5.0 base holds (they refuse another). Versioned independently of the toolkit and required, or nvcc cannot compile `cuda_fp16.h`/`cuda_fp8.h`. |
| `KBOX_MODAL_BINS_DIR` | `studio/kernelbox/build/modal-bins` | directory | Where a deploy's fetch (`python -m kernelbox.release_bins fetch`) or `make modal-bins` (`python -m kernelbox.modal_bins fetch`) copies `sass` and `cuda-edit`, with their `manifest.json`, and where the image adders and the deploy preflight read them. Both fetches write the same manifest; the images ship its sha256s. |
| `KBOX_MODAL_BINS_OVERRIDE` | unset | a reason | `kernelbox.deploy` ships the fetched `sass` and `cuda-edit` binaries without checking that they are this commit's release's, prints `OVERRIDDEN`, and records the deploy as overridden. The installer image, which has no `.git`, sets it in `studio/cloud/bootstrap.py`, and an operator may set it for a deploy to a Modal environment other than `main`, such as a branch's dev router. A checkout's deploy to `main` refuses to start while it is set. The fetch a KernelBox deploy runs first (`kernelbox.release_bins`) has no override. |
| `KBOX_PREBUILT_IMAGES` | unset (every image builds) | `1` | Deploy the release's Modal images instead of building them (`kernelbox._modal_prebuilt`): the images that the tracked release record `studio/kernelbox/release/kbox-images.json` names, pulled by their `@sha256` digest (a tag is refused) with the Modal Secret it names (default `cudaexplorer-registry`, and `null` pulls a public image). It is refused unless the record carries the release runner's evidence for every image, its binaries' sha256s equal the ones this deploy fetched, its bundle pins this tree's (`bundle_pins.json`), and this tree is the release's: a clean git checkout whose tree equals the record's commit but for the record, or an installer image. A knob that changes an image (`KBOX_MCP_COMPILEIQ=1`, `KBOX_SASS_ASSEMBLER_DIR`, `KBOX_CPU_NVRTC_BASE` other than `devel`, or any of `KBOX_CUDA_TOOLKIT_VERSION`, `KBOX_CUDA_CCCL_VERSION` and `KBOX_CUDA_WHEEL_INDEX`) still builds that image. With every image pulled, the deploy preflight skips its native-tool, overlay and scheduler-bundle checks, because the release ran them, and logs the record. |
| `KBOX_CPU_NVRTC_BASE` | `slim` | `slim`, `devel` | The CPU-NVRTC image's base (`modal_sandbox._cpu_nvrtc_base`): `devel` the CUDA devel image, `slim` python:3.12.14-slim-trixie with the pinned toolkit wheels (the same NVRTC, a much smaller image). Anything but `devel` makes the deploy build cpu-nvrtc under `KBOX_PREBUILT_IMAGES=1`, and the release runner refuses to record such an image (trial runs with `--no-record` only). |
| `KBOX_MODAL_MAX_CONTAINERS` | `8` | int `>= 1` (clamped to the account cap) | Default Modal container ceiling (`modal_shared.py`); `KBOX_MODAL_CPU_MAX_CONTAINERS` inherits from it. Lower to hard-cap spend. |
| `KBOX_MODAL_GPU_MAX_CONTAINERS` | `1` | int `1..10` (clamped to the account's GPU cap) | How many Modal GPUs of one type KernelBox runs at once (`modal_shared.GPU_MAX_CONTAINERS`): each GPU class's `max_containers`, and the router queue's per-type limit (`mcp/gpu_queue`, `per_type`), which passes over a call whose type is busy, so it holds none of the `KBOX_MCP_GPU_CONCURRENCY` slots while it waits. At 1 a B200 call and an H100 call run side by side, but a second B200 call waits for the first to end: its `gpu_queue` row says it waits for "the B200 GPU", and the wait counts in its `queue_wait_s` and against a blocking call's deadline. Set it in `ops/mcp/kernelbox.deploy.env` and deploy; the router image bakes it. |
| `KBOX_PTXAS` | unset (then `ptxas` on `PATH`) | path to a CUDA 13.5 `ptxas` | The compiler a CompileIQ campaign drives on the MCP coordinator (`kernelbox.compileiq.ptxas_path`); the Modal opt-in image sets it. Its version must match the search space's. |
| `KBOX_TRUSTED_GPU_IDLE_S` | `5` | int seconds `2..1200` | Modal scaledown window for regular trusted GPU workers and session hosts after their serve loop returns. It is long enough for one client's back-to-back requests, and `gpu_warm set` or `keep_warm_s` keep a pool longer. Modal alone keeps an idle container far longer (about 37 s at a 2 s or 5 s window), so each `TrustedGpu` container stops itself once no input has run for the window, and the stop lands when its wait of about 12 s for the next input ends. At the 5 s default a container therefore stays up, billed, about 13 s after its last run, and up to about 15 s past a longer window. At 1200 s the container leaves its stop to Modal. This adds to the session idle timer, and the GPU stays billable until scale-down. |
| `KBOX_GPU_MEMORY_SNAPSHOT` | unset (off) | `1` or `0` | Deploy-time: `1` starts `TrustedGpu` containers from a Modal memory snapshot taken after the imports and NVRTC load and before any CUDA context exists, with the CUDA driver chosen after each restore (`kernelbox._gpu_snapshot`). Any other value refuses. The GPU image carries it, so a container's re-import marks the same phases. `OneOffGpuEvaluator` (untrusted runs and NCU profiles) takes its own snapshot the same way, and `HarnessGpuEvaluator` none. The studio installer sets it unless `bootstrap.py install --no-gpu-snapshots` turns it off. |
| `KBOX_CPU_COMPILER_SCALEDOWN_S` | `5` | int seconds, `2 <= x <= 1200` | Native idle retention for the CPU NVRTC compiler workers (the decorator and per-call `with_options`). Letting the worker itself linger costs less than a floored pool or a sleeping release container per family. |
| `KBOX_GPU_CLS_MEMO_TTL_S` | `45` | float seconds, `<= 0` disables | The router's memo of Modal class handles for every GPU dispatch of `TrustedGpu` and `OneOffGpuEvaluator` (`_posture_cls`, keyed by posture, GPU type and, for the single-use class, its execution cap), so a spawn is one control-plane round trip and not four (class lookup, function, bound options, the call). A handle lives this long, which keeps a redeploy of the GPU app picked up within one TTL, inside the ~60 s drain; the router's replacement on a redeploy empties the memo anyway. A call after a longer idle spell pays the four round trips once. The harness route binds a volume of its own per call and never uses the memo. `0` = resolve fresh every call. |
| `KBOX_RESULT_SPILL_BYTES` | `7600` | int bytes | Inline budget for ALL result strings of one GPU batch together (`kernelbox.result_spill`): Modal's 8 KiB cap on a spawned-call return applies to the whole serialized return, and no GPU container can take the blob fallback (the hardened classes get 401, and the warm `TrustedGpu`'s `block_network` stops the upload's own connection), so the largest strings are written to the kbox-task-store volume (run_harness: a per-call ephemeral volume) and returned as references until the rest fits (plus 16 bytes of framing per entry). Every GPU class spills, `TrustedGpu` included. A call's own `budget` cannot raise it past 8 KiB. |

`KBOX_MODAL_GPU_STALL_RETRY_S` and `KBOX_MODAL_GPU_STALL_RETRIES` (read by
`_gpu_client.py`) retry a Modal GPU call that stalls before placement; they are
baked into the MCP image.

## GPU workers and the run path (library-side)

| Env var | Default | Range | What it does |
|---|---|---|---|
| `KBOX_TRUSTED_WORKER_RESERVE` | `1` | int `0..4` | Prewarmed clean-worker reserve on the warm `TrustedGpu` container . A call checks out a pre-spawned worker instead of paying spawn + CUDA init + arena map (~0.45 s) on its critical path; workers stay single-use. `0` disables. In a `GPU:N` container each reserve worker comes ready on all N devices (a context and a replica of each arena on every device) and serves only N-GPU items. Deploy-time; reaches the container via the GPU image env bake (`_gpu_image_env`). |
| `KBOX_WORKER_CHECKOUT_WAIT_S` | `1.0` | float `0..30` | How long `KernelWorkerPool.checkout` waits on an in-flight refill before giving up and spawning synchronously (gate B1: the unbounded wait could hang a call to Modal's 300 s method timeout). An N-GPU pool waits N times as long, up to 30 s, and so does its `KBOX_WORKER_PREALLOC_WAIT_S` grace, because its refill makes a context on every device. Deploy-time, baked with the reserve. |
| `KBOX_LOCAL_WORKER_RESERVE` | `6` | int `0..8` | Clean workers prepared in the background for LocalGPU `run_cubin` calls. Workers remain single-use. Up to two exact child-environment configurations get a reserve; other configurations use synchronous spawning. No output buffers or arenas are retained. `0` disables. Sanitized/profiled runs use their own workers. The default is 6 because a ktime batch is six launches, and every launch past the reserve would spawn a daemon (0.22 to 0.31 s of CUDA context) on the critical path of a 1 ms kernel. The reserve refills after the batch returns. One clean worker holds ~0.6 GB of device memory. |
| `KBOX_LOCAL_WORKER_IDLE_S` | `300` | int `20..3600` | Seconds a LocalGPU reserve worker waits unused before it exits and gives its CUDA context and device memory back. The GPU may be shared, and six idle workers hold about 3.3 GB. Five minutes covers an edit loop's run, think and run again; the first run after a longer pause spawns its worker (0.2-0.3 s). The pool stops and reaps a reserve worker 10 s before its idle exit and never hands one out in that window, so none lingers as a zombie under the server. One that dies early is reaped within 60 s. A value outside the range uses the default. |
| `KBOX_LOCAL_BATCH_SESSION` | `0` | `0` / `1` | LocalGPU `run_cubin_batch` default for the grouped session executor (`one_off_run.evaluate_run_payloads_json(batch_session=True)`: one worker, one CUDA context and one arena map per run of state-equivalent items). A request's own `session` argument overrides it either way; ktime asks for it explicitly (`KTIME_SESSION_LANE`). |
| `KBOX_SEED_CACHE_BYTES` | `1073741824` | int bytes, `0` disables | Process-wide LRU of verified pattern-seed bytes (`outputs[].seed` recipes carrying a `sha256`), keyed by recipe and byte count, shared across `run_cubin_batch` calls. The expansion is a pure function of the recipe and the digest is checked before an entry is stored, so a rerun of the same kernel skips it (0.66 s for 600 MB of seeds on the first launch of every ktime run before this). The per-batch memo still covers repeats inside one call. |
| `KBOX_SEEDMIX` | `1` (on) | `0`/`off`/`false`/`no` to disable | The `"fast": "mix"` seed fill uses its C loop (`build/lib/libkbox_seedmix.so`, `make seedmix`; checked byte-for-byte against the numpy reference when it loads). `0` forces the numpy reference: same bytes, slower. Read once per process (`studio/kerneltools/python/kerneltools/seed_mix.py`). |
| `KBOX_SEEDMIX_LIB` | unset (`build/lib/libkbox_seedmix.so` beside the package) | path to the library | Where the mix fill's C loop is loaded from; a library that fails the load self-check is not used (numpy instead). |
| `KBOX_BENCH_REFRESH_MAX_MIB` | `4096` | MiB, > 0 | `benchmark.refresh_inputs` (`run_cubin_bench_refresh`): the most seeded bytes a worker keeps as the pristine device copy (every seeded buffer, inputs and outputs) each warmup launch and timed sample starts from (`one_off_run._bench_start_reset`). Past it, or when the copy does not fit beside 256 MiB of device headroom, the item refuses in words: never a slower or partial reset. |
| `KBOX_SEED_DEVICE_CACHE_BYTES` | `4294967296` (4 GiB) | int bytes, `0` disables | Cap on the device copies one dispatch keeps of seeded output buffers (`one_off_run._DeviceSeedCache`). A dispatch is one backend call (one Modal call, or a local batch that runs whole), or every chunk of a background batch on the local GPU (`mcp.sched._run_batch_with_gpu_yielding` opens one `gpu_session` seed scope for them all). A pattern seed (`outputs[].seed` with a `pattern`, sha256 or not) that the dispatch writes at least twice (two items, or one item with `bench`, `repeat` or `l2_start`) into a buffer of 1 MiB or more is kept as a device copy after its first write; a later write of the same recipe into a buffer of the same dtype, shape and device is a device-to-device copy instead of a CPU expansion (s4: 7.7 s per item for a 512 MB `randn`). The copies also stay under a quarter of the device memory that would be free without them, the least recently used goes first, and an out-of-memory copy keeps nothing. A copy is dropped when the last item that names its recipe ends; all are dropped when a background batch hands the GPU to another run and when the dispatch ends. |
| `KBOX_SIDE_HASH_CACHE` | `~/.cache/kernelbox/side_hash` | dir path; `0` / `off` / empty = process only | Where the per-chip `side_hash` record lives (kernelbox.pageside, keyed by the GPU UUID). A new measurement that differs from the record refuses the run and drops the record; the record is a cross-check, never a reason to fail a run on its own (docs/PAGE_SIDE.md). |
| `KBOX_LOCAL_PREWARM` | `1` (on) | bool-ish | LocalGPU MCP server: start the clean-worker reserve at boot (`backends.kick_local_prewarm`), so the first run does not pay the CUDA context, then torch's modules a benchmarked Run loads (`_torch_warm`). With it off, the server process touches the GPU's driver only to read the GPU's facts (cuInit and device queries; no CUDA context and no torch), off the event loop and never at boot, at the first call that needs them: one that names a gpu_type, places a buffer or seeds one page_side, kbox_orient, gpu_catalog, a sass_lookup without an arch, or a disassemble_kernel without target_arch, which reads the arch before it takes the one compile slot. One such probe runs at a time, and a call waits for it at most 20 s (`gpu_arch.LOCAL_PROBE_WAIT_S`), then answers that the GPU's driver is not answering; server_status and a page's GPU actions never make it. |
| `KBOX_ONE_OFF_FILE_ROOT` | `/var/kbox-task-store` | Absolute dir path | Root for one-off/`run_cubin` `distribution:"file"` inputs (`one_off_eval._resolve_file_input_path`, read per call); files must live under `<root>/staging/` and match dtype×shape bytes exactly (fail-closed: no pad/truncate, realpath containment). On Modal the default IS the `kbox-task-store` Volume mount on `OneOffGpuEvaluator` — don't set it there. Point it elsewhere only for local GPU backends/tests (needs a `staging/` subdir). Upload side: `modal volume put kbox-task-store <local> staging/<name>`. |
| `KBOX_RETURNS_MAX_BYTES` | `2147483648` (2 GiB) | int bytes, `>= 0` | Bound on the bytes `returns/` holds in this process's view (`returns_store.py`). At the limit the session holding the most gives up its oldest returns; only one return larger than this refuses. |
| `KBOX_ONE_OFF_MAX_OUTPUT_BYTES` | `8589934592` (8 GiB) | int bytes, `1 MiB <= x <= 1 TiB` | Aggregate ceiling on ONE `run_cubin` item's resolved output buffers, the arena the worker must allocate (`one_off_run._max_total_output_bytes`, read per call; both the isolated path and the grouped-batch path use it). Raise it only on a GPU with the memory — a KernelScope run packs many kernel params into one buffer, so a single output can be multi-GiB. Fail-closed: a value that does not parse, or one outside the range, keeps the 8 GiB default. Per-buffer element counts have their own rail (`_spec_bytes._MAX_N_VALUE`, `1 << 33` elements, not tunable). The MCP router refuses an item whose literal output counts total more than it at submit, in the worker's words (`mcp/validate.py`, `_run_buffers.total_output_refusal`), so no GPU container starts for it. The router reads its own environment, so a router outside the deploy (Mode C, `--gpu-backend modal` on a laptop) needs the deploy's value set too, or it refuses items between 8 GiB and that value. The Modal deploy passes it to the GPU containers and the router (`GPU_ENV_KNOBS`, `MODAL_IMAGE_ENV`) and sets 10 GiB (`ops/mcp/kernelbox.deploy.env`). |
| `KBOX_TIME_SPLIT` | `1` (on) | `0` turns it off; any other value, or unset, keeps it on | The call's time split ([docs/BATCH_ENVELOPE_TIMING.md](docs/BATCH_ENVELOPE_TIMING.md)), read once per process (`kernelbox._kernel_time.TIME_SPLIT_ON`). At `0` no session sets `WORKER_FLAG_KERNEL_TIME`, so the worker records no per-launch event pairs and sends no report bytes, and the envelopes, the items and the Modal results carry none of the split's fields (`total_s`, `gpu_active_s`, `modal_queue_s`, `kbox_queue_s`, `setup_s`, `bench_overhead_s`, `time_warning`, `modal_dispatch_id`): the replies are as before the split. The worker protocol stays at version 20 either way. The router and the GPU containers each read their own environment, so set it on both: the Modal deploy passes it to both (`GPU_ENV_KNOBS`, `MODAL_IMAGE_ENV`). |
| `KBOX_INPUT_SHA256_MAX_MIB` | `256` | int MiB, `0 <= x <= 1048576`; `0` hashes none | The largest payload input whose bytes a `run_cubin` worker hashes for the result's `input_sha256` (`one_off_run._input_sha256_max_bytes`, read per item): hashing costs about 0.6 s per GiB, on every item. A larger input is `null` there and `input_sha256_note` names this cap; its cost is `timings.input_sha256_s`. Fail-closed: a value that does not parse, or one outside the range, keeps 256. |

No env knob shapes a seed recipe. `outputs[].seed` recipes expand on the
worker with `studio/kerneltools/python/kerneltools/seed_patterns.py` (`kernelbox/seed-pattern@1`).
The module docstring is the vocabulary: the six legacy patterns plus the
quantized random fills (`e4m3_randn`, `e2m1_randn`, `q2_randn`,
their `*_scales` twins, the uniform forms, `ue8m0`, `e5m2`). Their layout
params (`std`, `lo`, `hi`, `cols`, `block`, `group`, `pair`, `signed`) ride
the recipe itself. The `seeds` echo's sha256 is the drift guard; a recipe
that expands to other bytes refuses the run in words. The server advertises
the names in `capabilities.run_cubin_seed_patterns` (always
`seed_patterns.PATTERNS`, never a hand copy).

## Client side (KernelScope and scripts)

| Env var | Default | Range | What it does |
|---|---|---|---|
| `KBOX_CUBIN_STAGE_MIN_BYTES` | `4096` | int bytes | CLIENT-side (KernelScope mcp_exec.cubin_wire): cubins at or above this size go over the wire as a staged-file reference ({"file": "staging/blob-<sha>.bin", "sha256"}) when the server advertises `run_cubin_cubin_file` + `stage_blob`, else inline base64. One upload per content-sha per process; every warm re-dispatch of the same cubin then skips the ~0.9 s Modal spawn-arg blob upload. Worker resolves refs fail-closed (one_off_run.resolve_cubin_refs). |
| `KBOX_SEED_STAGE_MIN_BYTES` | `4096` | int bytes | CLIENT-side (KernelScope mcp_exec.SeedEncoder): real-data seeds and expected arrays at or above this size ride as staged-file references when the server advertises `run_cubin_seed_file` / `run_cubin_expected_file` + `stage_blob`, else inline zlib+b64. An inline 16 KB h5 seed pushed a run item to ~21 KB — over Modal's spawn-arg inline limit and onto its blob path (w:modal_spawn 729-994 ms vs 120-180 ms for lean items). Same memo/eviction machinery as cubin refs. `KBOX_STAGE_MIN_BYTES` (1 MiB) stays as the transport-ceiling promotion floor in `fit()`. |
| `KBOX_MCP_PRIORITY` | unset | `background` | Client-side (`lineinfo_split/kbox_client.py`, `kbox doctor` and the analysis scripts): `background` marks this process's GPU calls as background work, so on a priority-scheduling server a person's work dispatches first. Every agent or script that calls the boundary exports it, and a KernelScope serve sets the line per request itself. |
| `KBOX_MCP_TOKEN` | unset | raw bearer token | Client-side (`rsi_core.mcp`, so `kbox run`, `kbox sass ab --remote`, `kbox climb`, KernelScope and the scripts): the token a call sends when no named boundary is selected. It wins over `KBOX_MCP_TOKEN_FILE`, which wins over the config dir's `tokens.json` (`KBOX_MCP_CONFIG_DIR`, default `~/.config/kernelbox-mcp`; `KBOX_MCP_AGENT` picks an agent there). A named boundary (`KBOX_MCP_BOUNDARY`, `--boundary`) ignores it: it uses the `token` or `token_file` its `boundaries.json` entry gives, and with neither, the `KBOX_MCP_TOKEN_FILE` file below, else the config dir's `tokens.json` (the entry's `agent` picks an agent there, not `KBOX_MCP_AGENT`). The server-side meaning is in the MCP tokens table above. |
| `KBOX_MCP_TOKEN_FILE` | unset (the config dir's `tokens.json`) | file path | Client-side (`rsi_core.mcp`): a file holding a raw token or kernelbox's `tokens.json` (`{"agents": {name: {token, tier}}}`; with several agents `KBOX_MCP_AGENT` picks one, else the sole standard-tier agent), read when `KBOX_MCP_TOKEN` is unset and no named boundary is selected, and also for a selected named boundary whose `boundaries.json` entry gives neither `token` nor `token_file` (`rsi_core.mcp.resolve_agent`). Keeps the secret out of shell history and env dumps. `kbox mcp --selftest` probes with it. The server's token loading never reads it. |
| `KBOX_MCP_URL` | the deployed server URL | URL | Client-side scripts (`scripts/kbox_status.py`, `scripts/_kbox_mcp.py`, `python/kernelbox/mcp/selftest.py`): which MCP endpoint to talk to. Not read by the server itself. |
| `KSCOPE_ALLOWED_HOSTS` | unset (loopback only) | comma list of host names | Read by KernelScope's serve (`serve/principal.py`) and the ISA viewer (`sass-isa/viewer/server/config.py`) at start: the names each answers besides loopback (the viewer also answers any IP address and, in tailnet mode, its full tailnet name; both answer a listed name with or without one trailing dot, but loopback only as spelled, so `localhost.` gets 421; a short or LAN name of the machine is not answered unless listed), and whose pages may read their replies and frame the viewer's atlas. Any other name gets 421. To reach the viewer by a DNS name of your own, or through a reverse proxy that passes on the browser's Host, add that name to KSCOPE_ALLOWED_HOSTS in the environment the viewer is started with. |
| `KBOX_READBACK_TOTAL_BYTES` | `8388608` (8 MiB) | int bytes > 0 | CLIENT-side (`kbox run`, `kbox sass ab --remote`, `kernelbox.remote_run.Remote.run_batch`): the inline readback one `run_cubin_batch` call may ask for, over every item (the boundary's measured result-leg budget, KernelScope's `KSCOPE_READBACK_TOTAL_BYTES`). A call over it is refused before dispatch; `remote_run.split_batches` cuts a list of items into calls within it and the server's item cap. A bad value keeps the default. |

## SASS workflow pool (library-side)

| Env var | Default | Range | What it does |
|---|---|---|---|
| `KBOX_WORKFLOW_WARM_WORKERS` | `2` | int `>= 0` | `sass_workflow` resident worker pool (`kerneltools.workflow_pool`): the long-idle tier, slots `w0..`, scanned first. A serve spawns them at startup (`python -m kernelbox.workflow_pool prewarm`). |
| `KBOX_WORKFLOW_WARM_IDLE_S` | `7200` | float seconds, `>= 5` | Idle exit of a warm-tier worker (one is ~0.7 GB resident). |
| `KBOX_WORKFLOW_WORKERS` | `8` | int `>= 0` | The short-idle tier's slot count, after the warm tier: a wider fan-out (more shards, a second user) spills here. |
| `KBOX_WORKFLOW_LIVE_WAIT_S` | `8` | float seconds, `>= 0` | How long a batch whose own process's other batches (its build's siblings) hold every live worker waits for one to free before it starts a cold worker on a free slot (or, with every slot busy, answers None and the caller runs a process); it never waits into the last 15 s of its budget (a hello timeout). About one cold start: a spawn loads for 8-10 s while a small function's shard batch frees its worker in about a second, so a 4-batch ktime build on the 2 warm workers runs in two rounds, not behind a cold start. A batch takes a free slot whose worker is up first; a worker another process's batch holds (it may for minutes) is not waited for, nor is a spawn still warming up; then it spawns at once. `0`: never wait. |
| `KBOX_WORKFLOW_IDLE_S` | `120` | float seconds, `>= 5` | Idle exit of a short-tier worker. |
| `KBOX_WORKFLOW_SLOT_GB` | `4` | float GiB, `>= 0`; `0` = off | The container rule. Under a cgroup memory limit below physical RAM (a container; a systemd unit with `MemoryMax`/`MemoryHigh`; the tightest v2 `memory.max`/`memory.high` or v1 `memory.limit_in_bytes` over the process, or a request, the v2 `memory.low` on the root of its cgroup tree, `rsi_core.proc`), both tiers together get at most one slot per this many GiB of the limit, at least one; the short tier shrinks first (32 GiB: 2 warm + 6 short; 16 GiB: 2 + 2; 8 GiB: 2 + 0). Under such a limit an idle worker also leaves early while the cgroup's free room (limit less working set) is under limit/8: a short-tier worker at its next idle tick (5 s), a warm one after 60 s of it. A plain box (no cgroup limit below RAM) keeps the counts above; `0` turns both rules off. Why: each worker may reach 3 GB (`--rss-mb`) plus its `sass serve` children, so 2 + 8 could hold ~30 GB of a 32 GiB container. THE REQUEST: when the cgroup sets a memory request below the limit, the request is the limit for both rules (`rsi_core.proc.container_memory_bound`). A Modal function's `memory=(request, limit)` puts the request in cgroup v2 `memory.low` and the limit in `memory.max`; memory above the request is lent, and Modal may kill a container past its request well under the limit. A 4/32 GiB studio gets 1 slot (1 warm + 0 short; was 8), 16/32 GiB 4 (2 + 2); the free room is measured against the request too. `memory.low` of `0`/`max`/garbage, at or above the limit, or cgroup v1 is no request. A changed request is read at the next spawn, with no knob. |
| `KBOX_WORKFLOW_WARM_ARCH` | unset | arch (`sm_103a`) | The arch every spawned pool worker warms up for BEFORE it binds its socket (`sass_workflow.warm_up`: schema loads, the dependency report, the assembler server and oracle probe, the scheduler engine, then the floor and rule tables its first fill reads — ~2.7-5 s a cold worker otherwise paid inside its first `edit`, and about 1.3 s more in its first `apply-project`). Unset: the plan's own cubin decides. |
| `KBOX_WORKFLOW_POOL` | `1` (on) | `0`/`off`/`no`/`false` disables | The `sass_workflow` resident worker pool; off, every batch runs in its own process. |
| `KBOX_BUILD_STAMP` | unset | any string naming an immutable image (e.g. its deploy sha) | The worker-pool identity (which keys KernelScope's ktime and sass_trace build memos) keys each covered tool file by its path, size and content sha256, hashed once per file identity; a file past 16 MiB by size, mtime and sampled blocks. With this set it keys each file by path, size, mtime and the stamp and reads no bytes, so a new container's first key costs stats only. Set it only where the files cannot change under the stamp. |
| `KBOX_IDENTITY_BAKED` | unset | file path | The verifier identity's baked digests (`python -m kernelbox.sassedit.identity_bake OUT`, run at image build): the file digests and module env scans a fresh-cache identity would compute, each bound to its file's realpath, size and mtime_ns, sealed. A file whose size or mtime moved is hashed as without it; environment values are always read live. Not part of the identity. Image builds set it (KernelBox MCP, studio). |
| `KBOX_IDENTITY_WATCH` | `1` (on) | `0` walks | Whether the verifier identity watches its trees (Linux inotify, local filesystems only) after one walk per process, draining the watch at each identity read and record instead of walking about 1,300 files again. Any change the watch sees, or a queue overflow, makes the process stale (it records nothing verified until it restarts) and walks from then on, as does a backstop walk, which an identity starts once the last one is 120 s old, that finds a change the watch missed. `0` walks the trees on every identity, as before the watch. Not part of the identity. |
| `KBOX_WORKFLOW_POOL_DIR` | `$XDG_CACHE_HOME/kernelbox/workflow-pool` | dir path | Where the pool keeps its socket directories, one per identity AND cgroup: `k<key16>s<cgroup tag>`, the tag a hash of the caller's cgroup namespace and cgroup v2 path (`0::` in `/proc/self/cgroup`); `k<key16>` alone where no cgroup reads (macOS, a v1-only host). A job in another cgroup (another memory-capped scope, another systemd unit) never reuses these workers: it spawns its own, in its own cgroup, so a worker's memory always counts against the cap and `memory.peak` of the jobs it serves. Inside one cgroup (an interactive shell's session, a serve's unit, a container) warm reuse is unchanged. To keep warm workers across a lane's many short jobs, run them inside one parent scope. An idle worker also leaves at its next idle tick (5 s) once nothing but pool processes is left in its cgroup (the job that owned the scope ended or was OOM-killed), when its cgroup is gone, or when it was moved out of it; a process it cannot see (another user's, another pid namespace's) counts as an owner, and a worker whose own `cgroup.procs` does not list it keeps its idle exit alone. A daemon the job leaves behind keeps the workers. Keep the path short: a unix socket path must fit ~100 bytes, or the pool answers None and the process path runs. |
| `KBOX_WORKFLOW_FDS` | unset | set by `workflow_pool.spawn_fd_workers`, not a knob | Resident workers on inherited socket pairs, for a process that can neither bind nor connect a socket (a sandboxed job): comma-separated `fd:pid:start:inode` entries naming the client ends this process and its forks hold. A batch goes to a free one of them even with `KBOX_WORKFLOW_POOL` off; a process that holds no socket of that inode at that fd (an exec'd child keeps the variable but not the fd) ignores the entry. Every exchange carries a nonce the worker echoes, so a report a killed client never read is skipped by the next. A worker is retired by its pid and group only while its start time still matches. Out of the identity key. |
| `KBOX_WORKFLOW_POOL_MEMBER` | set by the pool (`1`) | not a knob | Marks a spawned pool worker and every child that keeps its environment (`sass serve`, cuda-edit) as a pool process, never an owner, for the cgroup rule above (`workflow_pool._owners`, which reads `/proc/<pid>/environ`; a worker's children that drop it still count through the worker's session). Do not set it yourself: a process carrying it is not counted as anyone's owner. Out of the identity key. |

## Which NVRTC compiles your kernels (library-side, read once per process)

**Read this if `make setup` or a compile just refused.** kernelbox compiles
through `from cuda.bindings import nvrtc`, and cuda-python finds that library
through `cuda.pathfinder`, which looks in **pip wheels before `$CUDA_HOME`**.
That matters because torch's pip wheel installs its own `nvidia-cuda-nvrtc`, often from
an older CUDA release, and an older NVRTC emits *different cubin bytes* than the pinned
13.5 compiler.

So kernelbox takes its compiler from the **system** CUDA install instead:
`cuda_toolchain.preload_system_nvrtc()` dlopens `$CUDA_HOME/lib64/libnvrtc.so.13`
at `import kernelbox` (~6 ms), and pathfinder adopts it through its own
`was-already-loaded-from-elsewhere` step. `ensure_nvrtc()` then checks what
actually loaded, before every compile, and **raises `NvrtcMismatch`** if it is
not the pin, so a wrong compiler is loud, never silent. torch keeps its own
wheels for its own use; nothing forces the two to agree, because nothing can.

**Order decides.** Both libraries end up in the same global ELF scope (torch
publishes its own under the supported `TORCH_USE_RTLD_GLOBAL=1`), and the first
one loaded wins — measured. Importing kernelbox pulls the pinned library in
first, so every entry point through the package is safe; a hand-written script
that does `import torch` before `import kernelbox` under
`TORCH_USE_RTLD_GLOBAL=1` gets the loud refusal, with that cause named in the
message. `make smoke` probes this order explicitly and warns.

| Env var | Default | Range | When to tune |
|---|---|---|---|
| `KBOX_CUDA_HOME` | unset | absolute path to a CUDA install | Where to look for the system NVRTC, ahead of `CUDA_PATH`, `CUDA_HOME`, `/usr/local/cuda` and `/usr/local/cuda-<major>.<minor>`. Use it when the pinned toolkit is not the default one on the box (several CUDA versions installed side by side). |
| `KBOX_NVRTC_LIB` | unset | absolute path to `libnvrtc.so.13` | Name the library outright and skip discovery entirely. The last resort when a toolkit lives somewhere unusual, or when a distro layout defeats the search. |
| `KBOX_NVRTC_SOURCE` | `auto` | `auto` \| `system` \| `wheel` | `wheel` skips the system preload — **the supported recipe for a box with no CUDA toolkit at all**: `KBOX_NVRTC_SOURCE=wheel make setup` installs the pinned NVRTC wheel (`cuda-pin`) and compiles with that, exactly like the Modal images. `system` refuses to fall back to a wheel. `auto` prefers system, falls back to wheel, verifies either way. A typo is refused, not treated as `auto`. |
| `KBOX_NVRTC_ALLOW_MISMATCH` | unset (=off) | truthy/unset | Compile anyway with a non-pinned NVRTC. **Cubins will not match this tree's schemas, stall tables or oracle** — for experiments only, never for anything that produces a recorded artifact. (It also tags the NVRTC disk cache, so those cubins never mix with pinned ones.) |
| `KBOX_CUDA_STRICT` | unset (=strict everywhere) | `0`/unset | Strict is the default in every checkout, install, release and hosted image: a compile with an NVRTC that is not the pin raises `NvrtcMismatch`. Only an explicit `0` (or `false`, `no`, `off`) asks for best effort: `ensure_nvrtc()` then warns instead of raising, and with no toolkit epoch and no pinned `nvidia-cuda-nvrtc` wheel installed, `find_system_nvrtc()` may preload the newest system `libnvrtc.so.*` of another major.minor, never one the pin check refused. Like `KBOX_NVRTC_ALLOW_MISMATCH`, it makes the Modal cubin cache (`kbox-cubin-cache`) keep and serve nothing (`kerneltools.cuda_toolchain.strict_by_default`). |
| `KBOX_NVRTC_ALLOW_PATCH_DRIFT` | unset (=off) | truthy/unset | Accept a system NVRTC whose *patch* differs from the pin (`13.5.50` vs `13.5.37`). **Refused by default**: `nvrtcVersion()` reports only major.minor, so once such a library is adopted nothing downstream can tell it from the pin, and the filename is the only place the difference is visible. |
| `KBOX_NVRTC_SOCKET_DIR` | unset (= `$XDG_RUNTIME_DIR/kt-nvrtc-<uid>`, else `/tmp/kt-nvrtc-<uid>`) | a private directory | Where the warm NVRTC compiler (`studio/kerneltools/python/kerneltools/nvrtc_compile.py`) keeps its socket, lock and ready line. A person's confined KernelScope serve sets it to a short link to `.nvrtc` in its own work dir (`nvrtc_compile.private_link`), because its jail may write only there, and its server answers on a socket pair rather than a socket there; the directory must be this user's and closed to everyone else. Not a knob to set by hand. |
| `KBOX_NVRTC_INCLUDE_JAIL` | unset (=on everywhere) | `off`/unset | The include jail for kernel_source strings (`studio/kerneltools/python/kerneltools/include_jail.py`): uses Landlock on hosts with Landlock ABI, or static read-only chroot (`KBOX_NVRTC_CHROOT_DIR`) + unprivileged user (`KBOX_NVRTC_CHROOT_USER`) on container runtimes including Modal. A host with neither backend refuses those compiles (on Modal without Landlock, `run_harness_batch_isolated` sets `off` only when dropping root to `kboxuser` + `NO_NEW_PRIVS` + non-dumpable if unset, since the dropped child cannot `chroot`); `off` compiles them unjailed, and **a kernel_source can then read any file the server's user can read**. A server environment knob: a payload's `env` cannot set it. With it `off`, a local network server takes a source string from no caller, and refuses it before any compile ([MCP_AUTH.md](MCP_AUTH.md#tier-model)). |
| `KBOX_NVRTC_CHROOT_DIR` | unset (`/opt/kbox-nvrtc-jail` in Modal images) | absolute root-owned non-writable directory | Static read-only chroot root for Backend B NVRTC include confinement when Landlock is unavailable. Empty-include compiles use `<dir>-empty` when present. |
| `KBOX_NVRTC_CHROOT_USER` | `kboxuser` | non-root username | Unprivileged system account to drop to after `chroot` (`KBOX_NVRTC_CHROOT_DIR`) and for `harness_eval` isolated children when running as root. |
| `KBOX_CUDA_TOOLKIT_VERSION` | `13.5.37` | wheel version | THE pin (see the Modal deploy table above). Everything on this page compares against it. |
| `KBOX_CUDA_WHEEL_INDEX` | `https://pypi.nvidia.com` | index URL | Where the wheel FALLBACK comes from (`make cuda-pin`, the slim Modal images' toolkit). A preview's exact wheel versions are on NVIDIA's index only, but since 13.4 GA the same exact release versions are on pypi.org too, so a pin to a released toolkit does not need this index. Irrelevant to the system-toolkit compile path. |
| `KBOX_SKIP_CUDA_CHECK` | unset (=off) | truthy/unset | Makefile-only: let `make setup` provision the Python side on a box without the pinned toolkit. It skips `check-cuda` **and downgrades the post-setup `smoke` gate to advisory**, so setup really does complete (it would be a poor instruction otherwise) — and *compiles* refuse, deliberately, so the failure lands where the wrong bytes would have been produced. |

Diagnostics, in increasing order of "prove it":

```bash
make -C studio/kernelbox check-cuda    # is the system toolkit the pin? (2s, no venv needed)
make -C studio/kernelbox cuda-verify   # what is ACTUALLY loaded here, with hashes
make -C studio/kernelbox smoke         # compile a kernel + import everything a recipe assumes
```

## Cubin cache

| Env var | Default | Range | When to tune |
|---|---|---|---|
| `KBOX_CUBIN_TTL_DAYS` | `7` | int days, `> 0` | Nightly sweep age-out for the cross-container NVRTC cubin cache (`kbox-cubin-cache` Modal Dict). Each key names the image that compiled the cubin (`MODAL_IMAGE_ID`), so a new image misses and its predecessor's entries only wait for this sweep; lengthen it for very stable images. |
| `KBOX_DEBUG_COMPILE` | unset (=off) | truthy/unset | When set, NVRTC compiles with `--device-debug` (adds DWARF, ~3-10× slower cubin). The cache key includes a debug tag, so debug cubins never mix with normal ones. |
| `KBOX_NVRTC_DISK_CACHE` | **unset (=ON at `~/.cache/kernelbox/nvrtc`)** | absolute directory path, or `0`/`off`/`none`/empty to disable | Cross-process NVRTC cubin **disk** cache for `_compile_to_cubin` (`python/kernelbox/nvrtc.py`). Default-on: repeated `kbox iterate --once` invocations (the agent inner loop) repaid a ~290ms NVRTC compile per spawn for unchanged sources. Point it at a persistent volume for Modal batch validation; disable only when measuring true cold-compile times. See below. |
| `KBOX_DEPCAPS_CACHE` | **unset (=ON at `~/.cache/kernelbox/provenance-v1.json`)** | absolute file path, or `0`/`off`/`no`/`false`/empty to disable | Cross-process disk cache for the `sass_workflow` dependency-capability and script provenance reports (`studio/kerneltools/python/kerneltools/sassedit/provenance.py`). The report costs two `git` subprocesses per repository and the tool files' hashes, and every process wrote the same bytes. A passing RET.REL/RET.ABS probe answer is kept for an hour in `provenance-v1.ret-probe.json` beside it. Disable it when you want a fresh probe, for example right after rebuilding cuda-edit outside a repository. It is off while `GIT_DIR`, `GIT_WORK_TREE` or `GIT_COMMON_DIR` is set. |
| `KBOX_DEPCAPS_TTL` | `600` (seconds) | float seconds, `<= 0` disables the cache | How long a cached provenance report may be served. The cache key covers commits, checkouts, fetches and rebuilt tools, and the report records no working-tree state, so this TTL only bounds an entry's age. |

### `KBOX_NVRTC_DISK_CACHE` (library-side, read per compile call)

Unlike the deploy-time vars above, this one is read on **every**
`_compile_to_cubin` call (`nvrtc.py:_disk_cache_dir`), not at module import —
exporting it in the shell that runs the validation/batch process is enough; no
redeploy involved. Semantics (all verifiable in `nvrtc.py`):

- **Default on:** unset resolves to
  `$XDG_CACHE_HOME/kernelbox/nvrtc` (or `~/.cache/kernelbox/nvrtc`); a set
  value relocates the cache, and `0`/`off`/`none`/empty disables it.
- **Lookup order:** in-process LRU (`_compile_cache`, 128 entries) → disk cache
  → real NVRTC compile (which then populates both).
- **Key:** everything NVRTC is handed (`nvrtc._request_key`): the NVRTC library that
  compiles, by content with its builtins (`kerneltools.cuda_toolchain.nvrtc_identity`, so
  torch's wheel, a patch update in place or a drifted system copy never answers for the
  pinned library), the exact option list (arch, line info, math switches, `--device-debug`
  under `KBOX_DEBUG_COMPILE`, the include directories), the file's name and place, the include
  jail, the function name and the text with its defines. Each entry also holds the read set of
  the compile (every header its includes reach, and the places an include found no file), and
  is served only while that set is current (KB-1). Entries live in `<dir>/store` as
  `rsi_core.identity.Store` entries; the flat `*.vN.json` files of the older layout are never
  read.
- **Writes are atomic and best-effort:** a temporary file and `os.replace`, after the
  compile's read set is checked; any `OSError` is swallowed. The cache can slow-path but never fail a compile.
- **Batch validation:** point it at a persistent volume. The registry and
  numscope suites recompile about 241 unchanged kernels at about 0.5 s each
  (about 123 s per run, profiled) without it.
- **When to disable it:** only when measuring true cold NVRTC compile times.
  Within one live process the in-process LRU wins anyway; the disk cache is
  what makes the cost survive process exits — repeated `--once` spawns, batch
  validation, separate agent invocations.
- **Bounds:** there is no TTL or size bound (`KBOX_CUBIN_TTL_DAYS` sweeps only
  the Modal Dict cache, a separate mechanism for the deployed evaluator).

## Local worker session (library-side, read per KernelSession)

| Env var | Default | Range | When to tune |
|---|---|---|---|
| `KBOX_WORKER_START_TIMEOUT_S` | `30` | float seconds, `0 < x <= 120` | How long Python waits for a freshly spawned `kbox_worker_daemon` to come up before declaring the spawn failed. The daemon starts in 0.3-1.7 s on L4 and B200 but past 5 s now and then on RTX PRO 6000 and B300, and a late worker is healthy, so the default is generous. The connect, handshake and arena steps after the socket exists, and a pool's close, keep 5 s (or this value when smaller). Modal GPU containers take it from the deploy shell. |
| `KBOX_WORKER_STDOUT` | unset = `capture` | `capture` \| `inherit` \| `0`/`off`/`devnull` | Where kernel `printf` output goes. `capture` (default) pipes the daemon's stdout into a bounded 64 KiB tail drained on a background thread; `KernelSession.take_worker_stdout()` reads it and the `run_cubin` result carries it as the `logs` echo. `inherit` keeps the QuickRunCUDA-compat contract (printf reaches the caller's stdout, no capture). Off spellings restore the old silent discard. An ncu-profiled worker's stdout is its ncu log regardless. |
| `KBOX_WORKER_STDERR_ECHO` | `1` (echo on) | `0` \| `false` \| empty to silence | Echo the worker daemon's stderr into the caller's stderr (`dev.py`). Default ON deliberately: the cost of not seeing worker lines has been measured in hours. Silence it only when the noise is genuinely the problem. |
| `KBOX_WORKER_PEER_UID` | unset (peer uid must equal the daemon's own uid) | numeric uid | **Security-relevant.** The single uid the worker daemon will serve, checked against `SO_PEERCRED` after `accept()` (`kbox_worker_daemon.c`). Exists because NCU profiling needs a *root* daemon while the client stays non-root, so the default "peer uid == our uid" would refuse the very process it is for. The socket is still mode 0600 and every connection is still SO_PEERCRED-verified; this widens the check to one named uid, it does not remove it. Unset is the safe default — set it only when running the daemon as root on purpose (see `KBOX_NCU_SUDO`). |
| `KBOX_WORKER_EXEC_SIDE` | unset (the whole GPU) | `<domain>` or `any`, then `+supplemental`, `,sm_count=N` and `,coschedule=N` when asked | Internal: the parent sets it on the worker it spawns for a run item's `exec_side` (`_worker_spawn.py`), and `src/cuda_check.c` then makes the worker's context a green context on that locality domain's SMs, exiting with a stderr line when the split or the creation fails. Never set it by hand: a session that did not ask for exec_side keeps it out of the worker's env, and the result's `exec_side` block comes only from the session (`kbox_help('exec_side')`). |
| `KBOX_WORKER_CONFINE` | `on`, and `required` on a storeless server | `on` \| `off` \| `required` | How a worker confines itself once it is ready to serve (`src/confine.c`). Its Landlock rule set lets it open the NVIDIA device nodes, `/dev/null` and `/dev/urandom`, read beneath `/usr`, `/lib`, `/lib64`, `/etc`, `/proc`, `/sys`, `CUDA_HOME` and the folders of the libraries it has loaded, and write into the folder of a requested `CUDA_COREDUMP_FILE` or a profile's private NCU lock folder. It binds and connects no TCP port and signals no process outside itself. Right after the rule set, a system call filter lets none of its threads make a socket or a socket pair, connect, bind, listen or use io_uring; the sockets it already holds keep working. `on` applies the rule set where the kernel has Landlock version 6 (Linux 6.12), to every thread from version 8 and otherwise to the worker's own thread and the threads it starts, then the filter. Where the rule set cannot be applied at all, `on` prints one stderr line and goes on unconfined, as on Modal, whose sandbox has no Landlock. Where version 8 refuses the rule set on every thread, `on` applies it to the worker's own thread and the threads it starts, and where only the filter does not install, the worker goes on without it: either way the worker serves with what applied, and its one confined line says what did not. `required` starts no worker without the rule set on every thread, which needs Landlock version 8 (Linux 7.0 has it), and the filter: the worker exits, and every run is refused with `error_code` `confinement_unavailable`, `retryable` false. `off` is a recovery setting, for a kernel or driver the rule set cannot serve on a box that runs only its owner's kernels. A storeless server (`kbox mcp --storeless`, as every self-host install runs) gives its workers `required` unless its environment says exactly `on` or `off`. No other server ever gives `required`, so there the word `required` reads as `on`. The self-host supervisor gives `on` to an install for its owner alone (or the launcher's `off` or `required`), and to an install whose people run kernels no word: it leaves out a launcher's `on` or `off` there with a WARNING line, so that install's GPU runs need Landlock version 8. A host that names its own MPS folder is not proved under the filter, because the driver reaches an MPS server through a UNIX socket. Until a check on a real GPU driver, neither is the worker's own empty MPS folder at a context the worker makes after its start (a context reset after a fault, or a helper GPU's context). cuda-gdb, which decodes a run's coredump, follows the same word for its filter: where the filter does not install, it does not start under `required` and otherwise runs without it after one stderr line. A worker under NCU or compute-sanitizer gets the same word, and its tool starts under the worker binary's exec wrapper (`kbox_worker_daemon --confine-exec`), which applies an outer layer of the rule set before the tool starts, so the tool and the worker it starts hold it from their first instruction. The outer layer adds execute beneath `/usr`, `/lib`, `/lib64`, `/bin`, `CUDA_HOME`, the code folders and the tool's install folder, the listing of every folder beneath `/dev` (names only: no file there opens by it), file writes in the report or log folder, and a private 0700 run folder that is the tool's `TMPDIR`, `HOME` and working folder and holds the worker's socket (the worker finds it in `KBOX_WORKER_TOOL_DIR`, and the server's own folders in `KBOX_SERVER_HOME` and `KBOX_SERVER_TMPDIR`). A server whose `TMPDIR` or `HOME` lies beneath `/dev` (such as `/dev/shm`) gets no outer layer, because the listing of `/dev` would reach it, and the wrapper's line names the conflict: under `required` its NCU and compute-sanitizer runs are refused, and under `on` they run without the rule set. Once the outer layer holds, the wrapper raises the tool's OOM score to 500 where it is lower and the write is allowed, through a file it opened before the layer, so a profiled worker still goes first at the memory cap. Once ready, the worker applies its own rule set and filter inside it, leaving the run folder read-only except for `KBOX_WORKER_LOCK_DIR`. A client's kernel cannot write the report or the tool's other files (Landlock does not govern `chmod`, so it can still change the modes of the run folder's entries). ncu's own logs, which it writes in its `TMPDIR`, are copied out of the run folder before the folder goes, the newest 16, each its last MiB under a name of its own, into the server's temp folder (its `TMPDIR` if absolute and present, otherwise `/tmp`), where an unconfined ncu would have written them; a profile's verdict and its retry after a refused clock lock read only that profile's copies, which are removed once read, or once the copies of 64 newer profiles wait to be read. The wrapper leaves an empty `.kbox-confined` file in the run folder once the outer layer holds, and a profile with a launch whose run folder lacks it also reads ncu's own logs in the server's temp folder and in `/tmp`, as before the wrapper, beside the copies it kept. Under `required` the wrapper starts no tool without the outer layer, and a profile run as root through sudo (`KBOX_NCU_SUDO`), whose worker binds in `/tmp` and chowns its socket by path, is refused before anything starts, with `confinement_unavailable` and words that name the driver setting that allows profiling without root (`NVreg_RestrictProfilingToAdminUsers=0`). Under `on` a root profile runs without the rule set, as before, and where the outer layer cannot be applied, as on Modal, the wrapper prints one stderr line and gives the worker `off`, so the run goes on as before: the tool keeps the `TMPDIR`, `HOME` and working folder it would have without the wrapper and its own OOM score, gets none of the settings only a confined tool gets, and writes its own logs in its `TMPDIR`, which a worker's environment takes from the server's, and the profile reads them in the server's temp folder and in `/tmp`, as above. A root profile, and a run whose worker binary predates the wrapper, print no such line. The one thing the wrapper cannot put back is no-new-privileges, which it sets right before the layer: where the kernel then refuses the layer, for any reason (past its 16 layers, say), the tool runs with it set. A worker binary from before the wrapper runs a tool the old way under `on` and is refused under `required`. Set it in the server's environment, which passes it on to each worker it starts (`_worker_spawn.py`). Every worker also gets `CUDA_CACHE_DISABLE=1`, so the driver's JIT cache in the server user's home is never shared between workers. |
| `KBOX_WORKER_LOCK_DIR` | unset | absolute directory path | Internal. The exec wrapper passes `--lock-dir` to the worker only for confined NCU profiles. The spawner makes `nvidia/nsight_compute` with mode 0700 inside this run's `KBOX_WORKER_TOOL_DIR`. Both Landlock layers check the path and open it without following links (`openat2`). The worker may create, write and remove files there. Each profile has its own locks. With this set, a folder above the lock folder that the rule set refuses to open for reading opens as a bare handle (`O_PATH`), which can neither read nor list it, because NCU 2026.4 opens every folder on the way to its lock (`src/worker/worker_lockwalk.c`). Under `required` a missing folder, a link or a path outside the run folder stops the start and the refusal names the path. Under `on` a wrapper that cannot grant the folder starts the tool without the outer layer, a worker that cannot grant it leaves out only that grant, and each says why. A tool that starts without the outer layer keeps its original `TMPDIR` and gets no lock setting. |
| `KBOX_WORKER_PAGEABLE_ACCESS` | unset (a worker runs a kernel only where a kernel reaches device memory alone) | `allow` | For a box that runs only its owner's kernels. With the driver's pageable memory access on (HMM, which `nvidia-smi -q` shows as `Addressing Mode : HMM`) a kernel reads and writes the pageable host memory of the process that runs it. A worker turns that off for its own process: it defines and exports `ioctl()`, so libcuda's `UVM_INITIALIZE` on `/dev/nvidia-uvm` gets the per-process flag of the `nvidia_uvm` version (`0x1` from 530 to 595, `0x4` from 610, none on other versions or off x86-64; `src/worker/worker_uvm.c`). Before each context it makes, it reads `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS` of the GPU (`src/cuda_check.c` `cu_device_memory_only`), and after it the worker asks the driver about each `/dev/nvidia-uvm` file it holds (`UVM_PAGEABLE_MEM_ACCESS`). So where the flag holds, HMM on refuses nothing, and plain, NCU and compute-sanitizer runs go on. Where a kernel would still reach its host memory (the flag fails: an `nvidia_uvm` version with no flag or one it cannot read, a machine that is not x86-64, a driver that refuses the flag, a binary that does not export `ioctl()`), it refuses: it ends, and every run there is refused with `error_code` `pageable_host_memory`, `retryable` false, with words that say why its flag did not hold, except that under a required rule set on a kernel without Landlock version 8 a run with an NCU profile or a compute-sanitizer gets `confinement_unavailable` first. It refuses a GPU or file whose driver does not answer the read too, and where it cannot list its open files or, having initialised driver files, finds no initialised one among them, with `error_code` `pageable_access_unknown`, so the first code is only ever said of a driver that answered. `allow` skips both refusals, for every run. A box that serves other people can also turn the feature off for every process, by loading `nvidia_uvm` with `uvm_disable_hmm=1` (a `modprobe.d` line, then a reload of the module or a reboot). `allow` runs the worker's kernels where its flag does not hold all the same, and while it is set a personal install's server refuses a person's kernel before any worker starts wherever its own read finds a GPU with HMM on or a driver that does not answer, whatever the Landlock version (`mcp/sched.py`). Set it in the server's environment, which passes it on to each worker it starts (`_worker_spawn.py`), on the `sudo -n env` command line too for a profile under `KBOX_NCU_SUDO`, whose sudo drops the environment (`_ncu_profile.py` `build_ncu_worker_command`). |
| `KBOX_ALLOW_POSIX_SPAWN` | unset (off) | `1` | Skip the fork-safety `preexec_fn` no-op when spawning the worker so CPython may use `posix_spawn`. Leave off unless measured spawn latency matters and the host is fork-safe. |
| `KBOX_KERNEL_TIMEOUT_S` | `0.75` | float seconds, `0 < x <= 120` | Default per-execution worker watchdog for `KernelSession` when the caller doesn't pass `timeout=` (e.g. `kbox batch` registry gates, `kbox iterate` without `--timeout` or a state `timeout`). On timeout the worker is force-killed and respawned. 0.75s suits dedicated cloud GPUs; on shared/desktop boxes (DE compositor + NVRTC compiles competing for CPU) raise it (e.g. `3`) to stop rare spurious timeout kills under full-gate load (observed on an SM120 workstation box). An explicit `KernelSession(timeout=...)` always wins. |

## Inline SASS pre-step (library-side, read per compile)

`iterate` builds a kernel source that contains a `__sass__` block through
the kernelscope CLI `lineinfo-split inline-sass`, not through NVRTC. The
pre-step auto-detects the marker; every other source is untouched. It
fails closed: a refusal ends the build. See `kernelbox/ITERATE.md`.

| Env var | Default | Range | What it does |
|---|---|---|---|
| `KBOX_INLINE_SASS` | unset = on (auto-detect) | `0` \| `off` \| `no` \| `false` \| `none` to opt out | The opt-out. When off, a source holding a `__sass__` block goes to NVRTC unchanged and fails there. Read on every compile, so a long-lived iterate session picks the change up on the next edit. `watch_file(inline_sass=...)` wins over it. |
| `KBOX_INLINE_SASS_MODE` | unset (`KG_SCHED_DEFAULT`, then `nvidia_mimicry`) | `nvidia_mimicry` \| `conservative` \| `exact`; the old names `exact_safe` and `nvidia_safe` work | The scheduling preset of the build's free rows, passed as the CLI's `--mode`: a global level for `kbox run`'s inline SASS, more specific than `KG_SCHED_DEFAULT`. A per-block `sched(...)` option in the source overrides it, and only a block may name a lowering (`hardware`, `nvidia_mimicry+rows`). A lowering or any other value is refused before the CLI runs, naming the variable. |
| `KBOX_INLINE_SASS_TIMEOUT_S` | `300` | float seconds | Wall-clock cap on one CLI run. A cold scheduler bundle costs ~20 s, so keep headroom. A timeout is a refusal, never a fallback compile. |
| `KBOX_INLINE_SASS_WORKDIR` | a new private `$TMPDIR/kbox_inline_sass_*` per process | dir path | Where the pre-step writes the source it built, the cubin, and the `--json` report. Kept after the run so a refusal can be read. Unset, each process makes its own directory, mode 0700. A directory named here must be the user's own, not writable by others and not a link, and no folder above it may be writable by others unless sticky (as `/tmp` is), or the build is refused. |
| `KSCOPE_INLINE_SASS_CLI` | unset (`lineinfo-split` on PATH, then the monorepo-sibling kernelscope checkout; a set `KSCOPE_SRC` goes before both) | command line | First step of the CLI resolver. Split like a shell splits, so `"<python> -m lineinfo_split.cli"` works. The first token must be a file or a program on PATH. Monorepo env contract: root `AGENTS.md`, cross-unit rule 2. With it unset, a set `KSCOPE_SRC` (kernelscope's `src/`) wins over the `lineinfo-split` on PATH, which may be another checkout's, and one that does not hold `lineinfo_split/cli.py` is refused. |

## Scheduling presets (library-side, read per edit)

The scheduler of record fills an edit's rows under a preset of `rsi_core.sched_presets`
([docs/SASS_EDITING.md](docs/SASS_EDITING.md#scheduling-presets---sched) lists them and the
levels). An edit's own `--sched` (MCP `sched`) beats a request's `--sched-mode`, which beats the
global default, which beats `nvidia_mimicry`.

- `KG_SCHED_DEFAULT=<preset>` — the global default scheduling preset of every KernelBox path that
  fills rows: `kbox sass` `apply-project`, `text-edit`, `insert` and `reschedule`, the MCP server's
  `sass_*` tools (read once at start-up into its `sched_default` setting, which `--sched-default`
  overrides) and `kbox run`'s inline SASS (below `KBOX_INLINE_SASS_MODE`). It takes `nvidia_mimicry`,
  `conservative` or `exact`, and the old names `exact_safe` and `nvidia_safe`. A lowering
  (`hardware`, `nvidia_mimicry+rows`) is refused: only one edit or an inline block may name one.
  Unset or empty, the built-in default `nvidia_mimicry` runs. A bad value refuses where it is read,
  naming the variable, and the MCP server does not start with one.

## Data I/O (h5, library-side)

| Env var | Default | Range | What it does |
|---|---|---|---|
| `KBOX_H5_MAX_DATASET_BYTES` | `536870912` (512 MiB) | int bytes, `1 KiB <= x <= 16 GiB` | Per-dataset size ceiling for H5/`.pt` loading (`h5.py`); oversized datasets raise with a message naming this var. |
| `KBOX_H5_MAX_CACHE_ENTRIES` | `128` | int, `1..100000` | Entry cap for the H5 file cache (bounded insertion-order/FIFO eviction, not LRU). |
| `KBOX_H5WEB_BUNDLE_DIR` | unset (parent-directory walk) | dir path | Where `report.py` finds the h5web viewer bundle. The bundle is a build ARTIFACT and is never vendored into the repo, so this names it explicitly when the walk cannot. |

## Dev & debug knobs (library + scripts)

| Env var | Default | What it does |
|---|---|---|
| `KBOX_GATE_DEBUG` | unset (off) | Truthy: `kbox batch` registry gates print input/got/expected slices for each failing case (`tools/kbox_batch.py`). |
| `KBOX_PROBE_DEBUG` | unset (off) | Truthy: `[probe]`-labelled stderr logging in `probe.py` / `raw_aten.py` (aten-coverage probe diagnostics; default sweep stays quiet). |
| `KBOX_SASS_ASSEMBLER_DIR` | unset (monorepo-sibling walk) | Path to a `sass-isa` checkout providing the SASS text-assembler backend (`_sass_edit.py`); an alias of `SASS_ISA_ROOT` (`rsi_core.paths`), which wins when both are set, so the assembler, the decoder and the scheduler read one tree. The Modal images set it to their overlay (`modal_shared.py`), which proves itself as a sass-isa root. Monorepo env contract: root `AGENTS.md`, cross-unit rule 2. |
| `KBOX_NCU_BIN` | `which ncu` | Path to Nsight Compute for NCU profiling (`_ncu_profile.py`). |
| `KBOX_NCU_SUDO` | unset (off) | Truthy: run `ncu` under sudo when not already root (perf-counter permissions on desktop boxes). |
| `KBOX_PYTHON` | set by the installed `kbox` wrapper (venv python) | Interpreter the `kbox` C launcher execs for the Python tools (`tools/kbox.c`, `make install`). |
| `KBOX_VERBOSE` | unset (off) | `1`: the `kbox sass` command line (`tools/kbox_sass.py`, `python -m kernelbox.sassedit`, `python -m kernelbox.sass_workflow`) prints the scheduler's operator lines on stderr: the fast-load marker (`sass_sched: fast-load sm_120a: tables hit, rw_synth hit`), startup timing, floor-shard progress and heartbeats. Off, they go nowhere, because an agent reads that stderr; the scheduler's warnings and every refusal print either way. In-process verbs and MCP replies never carry them (their recording sends them to the process's own stderr); `server_status.sass_fastload` has the same facts as data. Not `SASS_SCHED_QUIET`, which the verifier identity reads. |
| `KBOX_SCHED_DEBUG` | unset (off) | Path (or any value: `/tmp/kbox_sched_debug.log`): `sass_workflow` appends one line per scheduler fill (mode, tiers, reference, pinned rows). |
| `KBOX_SCHED_CAPTURE` | unset (off) | Path: `sass_workflow` appends the exact engine inputs of each fill as a JSON line (fixture seam for the fill-identity tests). |
| `KBOX_SCHED_RUST` | unset (off) | `on`: Rust plans Optimize's whole-kernel refills, and Python plans each one it or a check refuses. `shadow`: Python plans them, and one log line compares the two (`sassedit/rust_refill.py`). |
| `KBOX_PRISTINE_CACHE` | on | `0`: off. On, the pristine-pair waiver's pre-edit side (the scheduler's walk of the pre-edit words and their proven transfers, `sassedit/sched.py` `waiver_programs`) is kept on disk under `$XDG_CACHE_HOME/cudaexplorer/pristine/`, keyed on the verifier identity (`identity.py`: every tree the verifier runs from by content, the bundle, the environment it reads, the binaries), the pre-edit words, their jump-table landings and the engine's arch, mode and switches; a later build of the same kernel reads it. Nothing is kept or read without an identity, by a process whose code is older than its trees, or for a request that keeps nothing (a person-tier guest's, `rsi_core.serve_mode.keep_nothing`). regflow's liveness of the pre-edit words never reaches the disk: the process that serves the kernel keeps it in RAM under the same rules (`sched_waiver._sched_live`). |
| `KBOX_SCHED_SPECULATE` | by size | `0`: no speculation; any other value: always. Unset, a kernel of 2,000 rows or more speculates (`sched.SPEC_MIN_ROWS`): forking a resident engine costs ~0.05 s and its copy-on-write faults slow the parent's next calls, which outweighs the overlap on a smaller kernel (a 351-row ktime shard's apply: 0.44 s serial, 1.0 s with its four forks; the 8,392-row Llama shard's: 100 s serial, 49 s forked). Speculating, a fill whose reference attempt may refuse starts the reference-free ladder (the call the fill makes next when it does) in a forked child beside that attempt, and uses its answer only when the attempt refuses and the child printed nothing; so the words, the refusal and the output are the serial run's. With the accept rule armed (inline SASS), the accept rule's seamed fill and the reference attempt, which the additive attempt's failure asks for next, start beside that attempt too (`sassedit/sched.py` `_FillBeside`), from 600 rows (`sched.ACCEPT_BESIDE_MIN_ROWS`: with the mode diff's partner fill below, a warm 728-row patch took about 4.0 s with all three in process and 3.4 to 3.6 s forked), and a child's answer is taken only for the very same call (`_fill_key`). The same for each tier's unpruned retry beside its pruned fill (`sass_sched` `fill_ladder(speculate=True)`) and for the post-fill gates beside the exact audit (`sassedit/plan.py` `_PostFill`). An inline-SASS build's report-only mode_diff starts its partner fill from the pre-fill snapshot beside the apply (KernelScope `inline_sass/mode_diff.py` `BesideFills`, `sass_sched` `fill_partial_beside`), with room for four copies, a 10 s stall window, and a function of 600 rows or more. No fork without room for one more copy-on-write copy of the parent (its resident size, at least 1 GiB, per copy not yet charged; MemAvailable or a cgroup's headroom); a child that printed, dies, stalls 20 s with no CPU progress or cannot pickle its answer is dropped and the call runs in the process (`rsi_core.speculate`). |
| `KBOX_SASS_GATE_PREWARM` | on | `0`: off. On, an exact `apply-project --oracle-gate` starts the oracle gate's nvdisasm pass beside its last kernel's floor audit, on the bytes it will write if the audit asks for no NOP pads, and throws that answer away (`sassedit/gate_prewarm.py`). The real gate then makes the same call: the nvdisasm door answers it from its store or memo, or it waits on the run already under way, and a wrong prediction runs as before. Offered only when the door keeps listings (`rsi_core.nvdisasm.keeps_listings`), never with `--defer-verify` or `--line-map`; the output, narration, facts and refusals are the same either way. |
| `KBOX_WORKFLOW_DEBUG` | unset (off) | Truthy: `workflow_pool` prints the traceback when the identity key cannot be computed. |
| `KG_MOVED_STRICT` | unset (off); `1` in every pytest run (`testing/rsi_pytest.py`) | `1`: an import of an old KernelBox path of a module that moved to kerneltools (`kernelbox.sassedit`, `kernelbox.quantize`, ...) fails with `OldPathImport` when any frame of the import is a file of this checkout, so no old spelling survives in the repo; callers outside it (other repositories, notebooks, old pickles, `python -m kernelbox.<entry>`) keep working (`python/kernelbox/_moved.py`). `0` turns it off. |

## Internal — set by kernelbox itself; do not set

Plumbing kernelbox sets for its own children/containers, or niche
read-with-default sizing details with sane defaults. Not operator surface;
listed so that "internal" is not mistaken for "forgotten".

- `KBOX_ATEN_VALIDATE_SEEDS`, `KBOX_ATEN_VALIDATE_RANDOM_SEED_COUNT`, `KBOX_ATEN_VALIDATE_FUZZ_SHAPES`, `KBOX_ATEN_VALIDATE_BENCH_SHAPES`, `KBOX_ATEN_VALIDATE_AUTO_FUZZ_SEEDS`, `KBOX_ATEN_VALIDATE_DEPTH` — validation-override knobs that `ref_kernels/aten_tasks.py` reads for hidden-task generation.
- `KBOX_NVRTC_TARGET_ARCH` — SM arch pin set by the Modal evaluators for in-container NVRTC (`nvrtc.py`).
- `KBOX_GPU_WORKER_INPUT_ARENA_MIB`, `KBOX_GPU_WORKER_OUTPUT_ARENA_MIB` — deployed-evaluator worker arena sizing (`modal_sandbox.py`).
- `KBOX_GPU_WORKER_SIDE_INPUT_ARENA_MIB`, `KBOX_GPU_WORKER_SIDE_OUTPUT_ARENA_MIB` — dormant per-side input and output arena pre-warming sizes (64 MiB default) activated after a placed checkout on two-die GPUs (`modal_sandbox.py`).
- `KBOX_VMM_ARENA_POOL_UNPLACED_MIB`, `KBOX_VMM_ARENA_POOL_SIDE_MIB` — parent-owned VMM handle pool caps for unplaced slabs (512 MiB) and per-side slabs (2048 MiB) across independent runs (`_arena_pool.py`).
- `KBOX_BATCH_ARENA_HWM_CAP_MIB` — per-slot cap in MiB on upfront batch high-water-mark arena sizing in `_run_group` (`one_off_run.py`).
- `KBOX_MODAL_CPU_NVRTC_CPU`, `KBOX_MODAL_CPU_NVRTC_MEMORY_MB`, `KBOX_MODAL_CPU_NVRTC_SNAPSHOT` — CPU precompile worker sizing/snapshot flags (`_gpu_client.py`, `modal_sandbox.py`).
- `KBOX_WORKER_PREALLOC_WAIT_S` — session prealloc grace wait (`_worker_spawn.py`).
- `KBOX_WORKER_SANITIZER`, `KBOX_WORKER_SANITIZER_TOOL`, `KBOX_WORKER_SANITIZER_LOG` — deploy-wide compute-sanitizer defaults for every worker `_worker_spawn.py` (`_spawn_worker_daemon`) starts, but an ncu or coredump worker, which overrides them; nothing here sets them (their setter, `modal_sanitizer.py`, went to kbox-arena). A worker under them runs under its Landlock rule set, in the two layers `KBOX_WORKER_CONFINE` describes. The self-host supervisor still gives them only to an install for its owner alone, and leaves them out of an install whose people run kernels with a WARNING line, because the sanitizer's own process around every person's worker but an NCU profile's or a coredump run's holds only the outer layer and no system call filter. Set, a run gets what a payload sanitizer gets: the 30 s worker startup allowance, and for a run_cubin item a worker of its own (the worker pools pre-start none) and the 30 s watchdog floor (`run_sanitizer.deploy_wide`). Sanitize one run with a run_cubin item's `sanitizer` (`run_sanitizer.py`), which wins over them, not with env.
  - The background watchdog cap (`mcp/sched.py`) reads the MCP server's own env, not a GPU container's: it caps no item when the server has `KBOX_WORKER_SANITIZER`, and still caps when only the container (Modal) has it, where the container's 30 s floor then overrides the cap.
- `KBOX_VMM_INPUT_ARENA_MIN_MIB`, `KBOX_VMM_OUTPUT_ARENA_MIN_MIB` — local VMM arena minimum sizes (`_session_layout.py`).
- `KBOX_VMM_SIDE_INPUT_ARENA_MIN_MIB`, `KBOX_VMM_SIDE_OUTPUT_ARENA_MIN_MIB` — local per-side VMM arena minimum sizes (64 MiB default) when a specific side slot is active (`_session_layout.py`).

## Read by the run_harness build cache (inside the harness container)

Not knobs: the torch extension build cache (`python/kernelbox/harness_ext_cache.py`)
reads them as torch's build does, to key a build; the router setting
`KBOX_HARNESS_EXT_CACHE` turns the cache on.

- `CXX` — the host compiler torch builds with; its `--version` is one of the key's facts.
- `TORCH_EXTENSIONS_DIR` — where torch builds an extension with no build_directory; what is already there is keyed by content.

## Key source locations

- `python/kernelbox/mcp/settings.py` — every server knob: its env names, CLI flag, default and parser (tokens: `auth.py`)
- `python/kernelbox/mcp/modal.py` — the Modal defaults and the container-lifecycle decorator values
- `python/kernelbox/modal_sandbox.py` — Modal deploy + cubin-cache vars
- `python/kernelbox/nvrtc.py` — `_NVRTC_DEBUG` flag (reads `KBOX_DEBUG_COMPILE`); `_disk_cache_dir` / `_disk_cache_load` / `_disk_cache_store` (read `KBOX_NVRTC_DISK_CACHE` per compile call)
- `studio/kerneltools/python/kerneltools/cuda_toolchain.py` — the toolchain pin and the compile-path loader: `TOOLKIT_VERSION` (`KBOX_CUDA_TOOLKIT_VERSION`, read in `rsi_core/toolkit.py` and re-exported here), `WHEEL_INDEX` (`KBOX_CUDA_WHEEL_INDEX`), `find_system_nvrtc` / `ensure_nvrtc` (`KBOX_CUDA_HOME`, `KBOX_NVRTC_LIB`, `KBOX_NVRTC_SOURCE`, `KBOX_NVRTC_ALLOW_MISMATCH`, `KBOX_NVRTC_ALLOW_PATCH_DRIFT`, `KBOX_CUDA_STRICT`)
- `python/kernelbox/one_off_eval.py` — `KBOX_ONE_OFF_FILE_ROOT` (file-staged one-off inputs; read per call in `_resolve_file_input_path`)
- `python/kernelbox/_run_buffers.py` — `KBOX_ONE_OFF_MAX_OUTPUT_BYTES` (aggregate output-byte cap; read per call in `_max_total_output_bytes`); `KBOX_INPUT_SHA256_MAX_MIB` (the largest input `input_sha256` hashes; read per item in `_input_sha256_max_bytes`)
