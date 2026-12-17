# KernelBox MCP operator reference

How to run, configure, inspect and repair the KernelBox MCP server, locally
(`kbox mcp`, the same as `python -m kernelbox.mcp`) or as the Modal ASGI app
(`kernelbox.mcp.modal`). Companions:
[MCP_ARCHITECTURE.md](../MCP_ARCHITECTURE.md) (components and deployments),
[MCP_AUTH.md](../MCP_AUTH.md) (tokens and tiers),
[MCP_TOOLS.md](../MCP_TOOLS.md) (every tool, from the registry's docstrings) and
[ENV_VARS.md](../ENV_VARS.md) (every variable).

## 1. Settings

Every server knob is a row of `python/kernelbox/mcp/settings.py` (`FIELDS`).
The server reads the environment once, at start-up, and `kbox mcp` derives its
flags from the same rows, so the table below is the `FIELDS` rows that have a flag. A flag beats the environment, which beats the table
default; the Mode C preset (`--mode-c`) yields to both, and the Modal entry
point starts from `MODAL_DEFAULTS`. A strict setting that does not parse
stops the server with a message naming the variable; the scheduler's lenient
settings (`KBOX_MCP_SCHED_SLOTS`, `KBOX_MCP_LLM_MIN_*`, the background-batch
rows) warn and keep their default instead. The environment-only rows are in
[ENV_VARS.md](../ENV_VARS.md); the command line is below.

| Flag | Environment | Default | What |
|---|---|---|---|
| `--mode-c`, `--modal-workers` |  | off | Mac/laptop preset: run the MCP server locally while Modal handles GPU work. Defaults to streamable-http on localhost, gpu=modal, local durable stores, and stateless JSON responses unless explicitly overridden. |
| `--storeless` | `KBOX_MCP_STORELESS` | off | Storeless mode, local GPU only (--gpu-backend local): no task, artifact or persistence store, no blob staging and no CompileIQ, and NCU reports and power series come back inline in the reply. It never restarts and keeps its compile caches (KBOX_MCP_STORELESS=1) |
| `--transport` |  | stdio | MCP transport (default: stdio) |
| `--host` |  | 127.0.0.1 | Host to bind (default: 127.0.0.1) |
| `--port` |  | 8000 | Port (default: 8000) |
| `--tokens-file` |  | unset | JSON file mapping tokens to agent IDs |
| `--generate-token` |  | off | Generate a secure random token and exit |
| `--selftest` |  | off | Do NOT start a server. Run the client-side health probe of the MCP/Modal boundary (token file, reachability, handshake, local-vs-deployed tool parity, per-agent tier confirmed by observation) and exit 0=ok / 1=FAIL / 2=UNMEASURABLE. Runs no GPU work. |
| `--selftest-url` |  | unset | --selftest only: MCP endpoint to probe (default: KBOX_MCP_URL) |
| `--selftest-token-file` |  | unset | --selftest only: token JSON to probe with (default: KBOX_MCP_TOKEN_FILE, then ~/.config/kernelbox-mcp/tokens.json) |
| `--selftest-timeout` |  | 60 | --selftest only: per-request deadline (default: 60) |
| `--selftest-json` |  | off | --selftest only: emit the probe report as JSON |
| `--rate-limit` | `KBOX_MCP_RPM` | 30; Modal: 60; Mode C: 60 | Max GPU requests/min per agent (default: 30, KBOX_MCP_RPM) |
| `--burst` | `KBOX_MCP_BURST` | 5; Modal: 10; Mode C: 10 | Rate limit burst allowance (default: 5, KBOX_MCP_BURST) |
| `--storage-rate-limit` | `KBOX_MCP_STORAGE_RPM` | 600; Mode C: 1200 | Max storage requests/min per agent for the blob tools (stage_blob, fetch_blob, promote_blob, share_blob; default: 600, KBOX_MCP_STORAGE_RPM) |
| `--storage-burst` | `KBOX_MCP_STORAGE_BURST` | 100; Mode C: 200 | Storage rate limit burst allowance (default: 100, KBOX_MCP_STORAGE_BURST) |
| `--gpu-concurrency` | `KBOX_MCP_GPU_CONCURRENCY` | unset; Modal: 4; Mode C: 4 | Max concurrent GPU evaluations (default: local 1, Modal 4; KBOX_MCP_GPU_CONCURRENCY) |
| `--max-queue` | `KBOX_MCP_MAX_QUEUE` | 20; Mode C: 32 | Max queued GPU requests before rejecting (default: 20, KBOX_MCP_MAX_QUEUE) |
| `--gpu-per-agent-cap` | `KBOX_MCP_GPU_PER_AGENT_CAP`, `KBOX_GPU_QUEUE_PER_AGENT_CAP` | 4; Mode C: 4 | Max active+queued GPU requests for one non-admin agent (default: 4, KBOX_MCP_GPU_PER_AGENT_CAP; legacy fallback KBOX_GPU_QUEUE_PER_AGENT_CAP) |
| `--timeout` | `KBOX_MCP_TIMEOUT` | 120 | Submission wall-clock timeout (default: 120, KBOX_MCP_TIMEOUT) |
| `--gpu-task-timeout` | `KBOX_MCP_GPU_TASK_TIMEOUT_S` | 120 | Default per-GPU-task timeout (a tool's timeout_s overrides it) (default: 120, KBOX_MCP_GPU_TASK_TIMEOUT_S) |
| `--gpu-eval-timeout` | `KBOX_MCP_GPU_EVAL_TIMEOUT_S` | 10 | In-container validation timeout passed to the GPU evaluator (default: 10, KBOX_MCP_GPU_EVAL_TIMEOUT_S) |
| `--placement-s` | `KBOX_MCP_PLACEMENT_S` | 300 | Seconds a Modal GPU call may wait for a container to be placed, ON TOP of the task timeout (a cold B200 took 170-300 s); 0 = the task timeout counts from the call (default: 300, KBOX_MCP_PLACEMENT_S) |
| `--async-placement-s` | `KBOX_MCP_ASYNC_PLACEMENT_S` | 300 | Seconds a submit_cubin_batch job may wait for Modal to place it on a GPU, on top of its task timeout. It holds no request open, and while a fresh read shows no container of its GPU type up, it waits in a pool as large as --gpu-concurrency instead of a GPU slot; any other read counts it on a slot. A job a fresh read shows on no container at the end is stopped. A call's own placement_wait_s (up to 1800) replaces it for that job. Blocking calls keep --placement-s (default: 300, KBOX_MCP_ASYNC_PLACEMENT_S) |
| `--gpu-backend` | `KBOX_MCP_GPU_BACKEND` | local; Modal: modal | Where cubins execute: local C daemon or Modal GPU (default: local; KBOX_MCP_GPU_BACKEND) |
| `--modal-gpu` | `KBOX_MCP_MODAL_GPU`, `KBOX_VALIDATE_GPU`, `KBOX_MODAL_GPU` | H100 | Modal GPU type when gpu-backend=modal (default: H100, overridable via KBOX_MCP_MODAL_GPU/KBOX_VALIDATE_GPU/KBOX_MODAL_GPU) |
| `--allowed-paths` |  | unset | Restrict server-side file reads (iterate) to these directories. If unset, all paths allowed (local dev only). |
| `--task-store` |  | unset | Server state directory: <DIR>/staging holds staged blobs and <DIR>/artifacts the artifact store (the Modal kbox-task-store volume layout) |
| `--artifact-store` |  | unset | Directory for MCP-owned debug artifacts. If omitted and --task-store is set, defaults to <task-store>/artifacts. |
| `--local-state-dir` | `KBOX_MCP_LOCAL_STATE_DIR` | unset | Base directory for local Mode C state. In --mode-c this defaults to ~/.cache/kernelbox/mcp and seeds the state, artifact, and persistence stores unless those paths are overridden. |
| `--persistence-store` | `KBOX_MCP_PERSISTENCE_STORE` | unset | SQLite file used to persist local MCP coordinator state (rate limits). In --mode-c this defaults under --local-state-dir. |
| `--log-level` | `KBOX_MCP_LOG_LEVEL` | INFO | log level |
| `--log-json` | `KBOX_MCP_LOG_JSON` | off | Emit logs as JSON (for structured log ingestion) |
| `--stateless-json` |  | off | For streamable-http, mirror the Modal-hosted MCP transport: stateless_http=True, json_response=True, and reject long-lived stream GETs. |
| `--sched-default` | `KG_SCHED_DEFAULT` | unset | Scheduling preset of the sass_* tools when a call names none: nvidia_mimicry (the default), conservative, conservative_edits or exact; the old names still work. A lowering is refused (KG_SCHED_DEFAULT) |

`kbox mcp --version` prints the package version and the commit the server
runs (with "dirty" when tracked files changed) and exits. It is not a
setting, so the table above does not list it; `--help` does.

## 2. Tiers and actor classes

- **Tier** (`admin` or `standard`) comes from the token that authenticated the
  request; the token sources and their precedence are in
  [MCP_AUTH.md](../MCP_AUTH.md). An unknown tier value falls back to
  `standard` with a warning (fail closed).
- **Admin-only** today: `precompile_kernels`, `disassemble_kernel` on the
  Modal backend (a local-GPU server compiles it on its own host at any tier,
  but with its include jail off a network server takes no source at all,
  [MCP_AUTH.md](../MCP_AUTH.md#tier-model)),
  `profile_cubin` and `profile_cubin_batch` on a local-GPU server whose ncu
  runs through sudo (`KBOX_NCU_SUDO=1`; any tier elsewhere), and
  `artifact_list(include_all=True)`.
  The gate is `auth._require_admin()`: it raises
  `PermissionError("Admin access required (your tier: 'standard')")` and logs
  a `tier:` line so probes can be alerted on. Everything else is standard
  tier, and owner-scoped where it names another agent's work (artifacts,
  async batch jobs, CompileIQ campaigns).
- **Actor class** (`human` or `llm`) is orthogonal to tier. It comes from the
  token's `"class"` (default `KBOX_MCP_DEFAULT_CLASS`) and matters only when
  the priority scheduler is on: `human` work dispatches first. A request may
  downgrade itself (`priority="background"`), never upgrade.
- **Posture** (`untrusted` or `trusted`) picks the GPU lane on Modal: a
  single-use sandbox, or the warm `TrustedGpu` for agents listed in
  `KBOX_TRUSTED_POSTURE_AGENTS`. A listed agent that names no posture gets
  `trusted` (and can still ask for `untrusted`); anyone else gets `untrusted`,
  and asking for `trusted` is downgraded, and the envelope says so. A page
  link's own agent (a page caller, [PAGE_LINK.md](PAGE_LINK.md)) is trusted
  without being listed (`trusted_posture_granted` in `mcp/tools/run.py`). Posture is
  separate from tier: list your own agents' standard tokens, so they run warm
  without admin rights. `server_status().your_posture` tells a caller its lane.
  A trusted machine stays up, billed, about 13 s after a run at the default
  `KBOX_TRUSTED_GPU_IDLE_S` of 5 s (its own idle stop ends it once its next
  wait for an input ends), against about 2 s for a single-use one; `gpu_warm` with no posture acts
  on the caller's own lane.

Which tools a deployment really serves, at your tier, is answered by
`kbox_orient` (one call: tools, GPUs, limits, vocabularies) and by
`server_status().capabilities`, the `{capability: bool}` probe. Branch on
those, never on a doc: the SASS tools, for example, need nvdisasm or the
sass-isa assembler, which a given image may lack.

## 3. Result transport limits

- **Request and response caps.** A Modal GPU call carries at most 128 MiB of
  payload and 64 MiB of response (`_gpu_client.py`); split larger batches.
  The HTTP body cap is `KBOX_MCP_MAX_REQUEST_MIB` (64), advertised as
  `capabilities.max_request_body_bytes`. All requests together, the page
  routes included, hold at most four such bodies' bytes at once (256 MiB at
  the default cap), each body from its arrival until its request ends; the
  first MiB of each body is not counted, so small calls always pass. A
  request past that is refused before it runs: on `/mcp` with HTTP 503, the
  headers `Retry-After: 2` and `X-Kbox-Busy: 1` and `retry_after_s` in its
  JSON, and on a page route with 503 `busy` and `retry_after_s` in its JSON
  only (no header; [PAGE_LINK.md](PAGE_LINK.md)). `rsi_core.mcp` waits out such
  a 503 and sends the call again, within its retries (`KBOX_MCP_RETRIES`). It
  never resends a GPU verb on a 503 without `X-Kbox-Busy`, because a proxy in
  front of the server may send one after the call ran.
- **Result spill** (`capabilities.result_spill`). Modal caps a spawned call's
  serialized return at 8 KiB, and no GPU container can take the blob fallback:
  hardened ones get a bare `401`, and `TrustedGpu`'s `block_network` stops the
  upload's own connection. The router therefore starts
  each GPU call as a SYNC call, whose cap is 2 MiB, when the GPU app is of its
  own build, and sends the call's budget with it (`reply_budget`, 2 MiB less
  64 KiB): such a reply comes back inline, with no volume write, commit or read
  (`_gpu_client._start_call`). A spawned call, the fallback when the Modal client
  lacks the private method or the GPU app is older, keeps the old budget, and a
  warm run's reply past it may still travel zlib-packed inline
  (`result_spill.inline_zlib`). A GPU
  batch whose result strings together pass its call's budget
  (`KBOX_RESULT_SPILL_BYTES`, 7600, for a spawned call; this is the
  `result_spill_budget_bytes` that `server_status` shows) writes its
  largest strings to the `returns/` volume (for `run_harness`, a per-call ephemeral volume that only
  that container mounts and that is deleted after the call; on a 1.36 MB Run
  reply the spill took 0.9 to 1.6 s) and the server resolves the references before you see the
  result (`kernelbox/result_spill.py`). The budget is on the whole list, not
  per string. The capability is derived from the methods of the classes with
  `block_network` or `restrict_modal_access` that really call `spill_results`,
  and is absent when the mechanism is. When even the references exceed 8 KiB,
  one `kbox/result-manifest@1` reference names their ordered list. Deploy the
  GPU producer and the resolver together. A warm `TrustedGpu` container has no
  exit after each call, so it commits the task store before a spilled reply
  leaves; a failed commit is tried again, and a reply whose commit keeps
  failing or outlasts its 10 s wait leaves without it, so the resolver waits
  for the files as it does for the single-use classes' exit commit. A warm
  spill never writes beside a commit of its container's committer: one that
  finds such a commit still running after 30 s fails the batch as
  `spill_unavailable`, which may be sent again. Modal's own background commit
  is not held back. In a run, a head return's commit (KernelScope's full
  readback) waits until the reply is decided, so a spilled reply has one commit
  for the head stores and its own files, not two in a row; a profile keeps two.
  When the reply has room for the
  mark (about 40 bytes), the spill's time shows as `task_store_spill_s`, not in
  `modal_return_s`, and with room for about 70 bytes more,
  `task_store_spill_split` says where it went: `hold_s` waiting for a commit in
  flight, `write_s` writing, `commit_s` the commit. A
  router without the task store's reload hook (any but the Modal router, such
  as a local Mode C server, §5.4, whatever folder sits at the worker's file
  root) reads the spilled files
  through the volume's API, several at once on one of 4 reader slots of its
  own per batch (a fixed count, not `KBOX_MCP_GPU_CONCURRENCY`; a batch whose
  read stalls keeps its slot until that call returns, and with all 4 so held
  every spilled reply fails as busy until one returns or the router
  restarts), and
  once the batch is accepted hands them to one removal worker, which the
  batch does not wait for; a file that worker cannot remove stays for
  eviction. A call cancelled while its router waits for a spilled file ends
  that wait at the router's next look, on either path, and frees its GPU slot:
  within about a second, unless a volume reload under way holds that look.
- **Resolution checks.** The resolver checks declared sizes, then file size,
  content hash and the whole JSON batch, before deleting anything; at most
  64 MiB of UTF-8 per item and 128 MiB per batch. A rejected batch stays on
  the volume for a retry, until the returns sweep of a router that mounts the
  task store removes it (`KBOX_RETURNS_TTL_S`) or, once it is 120 s old, a
  writer that needs room evicts it. A Mode C router runs no such sweep.
- **`returns/` admission.** `KBOX_RETURNS_MAX_BYTES` (2 GiB per writer
  process) bounds what one process may write to `returns/`
  (`capabilities.blob_store_policy.returns_admission`). The store is shared
  fairly between sessions: each return's file name carries a tag of its run's
  client key, and at the limit the session holding the most bytes gives up
  its oldest finished returns until the new one fits, so one session's
  volume never refuses or evicts a session that holds less. The returns of a
  call still open (a batch, including one that yields its GPU slot) are never
  evicted, so a reply never names a file removed while it ran. Nor, for 120 s
  after its write, is a spilled reply's file evicted by any writer, whichever
  container wrote it (`returns_store.TRANSPORT_KEEP_S`, told by the file's
  name and mtime), so a warm container's next batch, or another container's,
  leaves the last reply for its router to read. The keep covers every
  spilled reply, a single-use class's and a rejected batch's too, so unread
  spills hold their room from every writer for those 120 s, and a large
  write meanwhile can be refused where it would have evicted them. The keep
  is not a promise that the router finds its file: a writer of an older
  version, during a deployment overlap, does not know the name and may evict
  the file at once; the 120 s run from the write, so the commit and the
  reply's way back count against them as well as the router's wait, and a
  wait set past 120 s (`KBOX_RESULT_SPILL_WAIT_S`) always outlasts them; a
  skew between two containers' clocks moves the keep's end by as much; and
  the returns sweep (`KBOX_RETURNS_TTL_S`) removes files by its own age
  rule. A write is
  refused only when one return is larger than the store, or when the writer
  already holds the most and nothing it holds may give way; while open calls'
  returns alone fill the store, a write waits for them to finish. A fetch of a
  return this server gave up fails at once and says so. A Modal GPU
  container's writes are one holder there, so the share is per client on a
  local server only. It is a per-mount,
  per-process bound, not a global quota: `W` writers that each start from a
  stale view with baseline `B` under limit `C` can admit up to
  `B + W × (C − B)` together. The TTL sweep, run on activity, bounds how long
  those files live.
- **A structured result without its text copy.** The MCP SDK sends each structured
  result twice, once as `structuredContent` and once as an indented JSON text copy of
  it in `content`. The copy can be more than half of a run's reply (106 KB of a 181 KB
  five-input-set run), and over an ssh tunnel to a GPU box a reply that size took two
  more 20 ms round trips after an idle second. A `tools/call`
  whose `params._meta` holds `"kbox_structured_only": true` gets `content: []` and the
  same `structuredContent` (`app.py:_without_text_copy`). An error keeps its text, and
  any other value of the key changes nothing. rsi_core's `call` sends it, because it
  reads `structuredContent` first (`rsi_core.mcp:STRUCTURED_ONLY_META`). Its
  `call_once` does not send it, because that hands the SDK's result to callers that
  read the text. An agent's own MCP client never sends it, so an agent sees both, as before.

## 4. Run options operators get asked about

- **Power during timed items.** Every timed `run_cubin` item samples the
  GPU's power on its own thread unless it says `benchmark.power: false`
  ([BENCH_POWER.md](BENCH_POWER.md): what it reads, the rates measured, the A/B that
  shows it does not move the timings). The server's default for items that
  do not say:
- `KBOX_POWER_SAMPLES=0` — the MCP server sends `benchmark.power: false` in every timed item that does not set it (an item's own `true` or `"raw"` still samples); unset or any other value: on. The GPU worker must have `run_cubin_power_samples` (an older one refuses the key).
- **Benchmark L2 start state.** `run_cubin` benchmark options are
  `benchtime`, `warmup`, `wall_time` and `l2_start`, the L2 state every
  timed launch starts from: `full-clean` (the default: memset scratch, then
  a read sweep), `full-dirty` (a read sweep, then the memset; both sweeps
  evict evict_last lines), `warm` (the kernel's own
  previous run: the plan once, untimed, right before each timed launch) or
  `none` (`rsi_core/l2_policy.py`, `kbox_help("l2_start")`). `l2_mode`
  names the preparation instead (`memset_read`, `memset`, `read`, `none`)
  and is accepted as before; send one of the two. `l2_dirty`, `l2_flush`
  and `l2_read_only` are legacy spellings that cannot be combined with
  either. Every benchmark result reports its own `l2_start` and `l2_mode`,
  and one that ran a prep reports its version, `l2_prep` (a result without
  it came from prep 1). Times from two preps do not compare.
  An item's own `l2_start` prepares its first launch (the one whose outputs
  come back); that is how ktime and the traces start their captures, and its
  `warm_steps` name what the warm launch runs instead of the plan (ktime and
  the traces: the uninstrumented kernel; echoed as `l2_warm`). `warm`
  refuses a plan that hands a kernel worker scratch; what its resets do to
  L2 is in `kbox_help("l2_start")`. Unknown option names refuse, and the
  booleans require JSON booleans.
- **Chained launches, the check launch and clocks.** `launches` (an int
  1..1024 or `"auto"`, default 1) times that many launches back to back
  between one event pair and reports every stat per launch; `"auto"` picks
  N so a sample spans `launch_window_us` (default 200). One launch per
  pair ends on the GPU's completion tick (~2.05 us on the RTX PRO 6000).
  Launches 2..N start from the L2 and outputs the launch before left
  (`l2_between_launches` in the result). `verify` (default true) runs one
  more timed launch after the timed ones from the item's start state and
  compares it with `expected` or the first launch's bytes. An output that
  fails `expected`, or that the check launch left at its start state,
  withholds the timings (`benchmark.withheld`, `benchmark.verify`) and sets
  `ok` false, because the returned outputs come from the first launch and
  a kernel with `__device__` state could skip later launches. An output it
  wrote unlike the first launch changes run to run (atomics): the timings
  stand and `benchmark.verify.warning` says so. Where the timed launches
  started from the outputs the launch before left (a chain, or a plan that
  does not clear), launches from that state must write again the sampled
  elements put back to their start bytes (`benchmark.verify.rewrite`): a
  done flag kept in an output would skip them. Outputs two launches both
  change (in place: `rewrite.read_write`) are instead put back whole to
  their start state and must match `expected` or the first launch. An
  output whose values change every launch by design (a timestamp or
  launch-counter log) would withhold every timing, so give it
  `outputs[i].role: "probe"` (capability `run_cubin_probe_outputs`): it
  is read back and returned as before, but both checks leave it out and
  `benchmark.verify.ignored_probes` names it (`probe_note` says so in
  words). Nothing verifies a probe: it takes no `expected` (refused), a
  default `repeat` leaves it out and naming it in `repeat.outputs` is
  refused; with only probes, `verify.ok` is null (unchecked). Every other
  output is checked exactly as before. An older worker refuses the role
  value. Each timed
  item also carries `sm_clock_mhz`: one NVML read right before and one
  right after the timed launches, none during them, and
  `benchmark.power`: NVML power sampled on its own thread over the timed
  launches (a few numbers per item, or `{off|unavailable: why}`;
  `benchmark.power: false` turns it off, `"raw"` adds every reading as one
  artifact per call; [BENCH_POWER.md](BENCH_POWER.md)). Every result's `gpu.clocks_mhz`
  carries `lock`: whether the host's admin fixed the clocks, and at what
  ([FIXED_CLOCKS.md](FIXED_CLOCKS.md)). `samples: true`
  adds `benchmark.samples`: every timed sample's per-launch time as int32
  ns in launch order (zlib+b64, `count`, `total`, `stride`; at most 8192,
  every `stride`-th past that; none when withheld). Capabilities:
  `run_cubin_bench_launches`, `run_cubin_bench_verify`,
  `run_cubin_bench_clock`, `run_cubin_bench_samples`,
  `run_cubin_power_samples`, and
  `run_cubin_gpu_facts` for the result's
  `gpu.facts` (the board's catalog facts, matched by device name) and
  `gpu.l2_bytes`. The whole story is in [SASS_EDITING.md](SASS_EDITING.md),
  "Remote run and A/B".
- **Judged benchmarks (KernelScope's score).** Each key is opt-in,
  advertised by its own capability, and echoed in the result; a client
  reads no echo as not honoured.
  - `refresh_inputs: true` (`run_cubin_bench_refresh`): every seeded
    buffer, inputs and outputs, back from a device seed copy, the others
    to zeros and the arenas' slack filled, before each warmup launch,
    timed sample and the check launch, outside the timed window; one
    launch per sample. Echo `benchmark.refresh_inputs {from: "seed_copy",
    slack_filled, ...}`; `KBOX_BENCH_REFRESH_MAX_MIB` bounds the copy.
  - `verify_sample: {"seed": "<32..128 hex>"}` (`run_cubin_bench_verify_sample`,
    needs `refresh_inputs`, refuses `verify: false`): timed samples picked
    from the seed are checked exactly as the check launch is, right after
    their end event and before the next sample's reset; their times stay
    in the timings. The pick is a k-slot reservoir checked on entry
    (k = 8, `one_off_run.VERIFY_SAMPLE_SLOTS`): the first k samples, then
    sample i with probability k/(i+1), one HMAC-SHA256(seed, i) draw per
    sample, independent of the others. The sample count stays benchtime
    driven. A kernel that skips the work on a set S of samples escapes
    with probability prod over S of (1 - min(1, k/(i+1))); moving the
    median needs S past half of the n samples, and the best such S, the
    last half, escapes with at most 2^-k (0.0034 at n = 200). A failed pick
    withholds the timings as a failed check launch does. Echo
    `benchmark.verify.sample {ok, index (the last checked), checked (how
    many), samples, slots, exact, seed_sha256, failed_index?}`; the seed
    itself is never echoed. The checks' time is left out of the benchtime
    budget, so the sample count does not depend on the picks.
    `verify_sample.exact: true` (for a deterministic task) makes every
    checked launch, the picks and the check launch, reproduce the first
    launch's bytes: without it an output written everywhere, unlike the
    first launch, passes as changing run to run (atomics), and so would a
    constant written on the timed samples. `verify_sample.loose: [i, ...]`
    (with exact) leaves those outputs loose: a task's scratch, whose bytes
    may differ launch to launch. A nondeterministic kernel fails exact,
    so its checks stay loose (a known limit). The verify fingerprint's
    coefficients are keyed per worker process, so equal fingerprints
    cannot be solved for from outside.
  - `poison_outputs: {"outputs": [i, ...]}` and `inputs_unchanged:
    {"outputs": [i, ...]}` (`run_cubin_bench_poison`, need
    `refresh_inputs` and `verify`; an output named by both refuses). The
    poisoned outputs (unseeded or zero-seeded, never role input or probe;
    a plan with a step that clears its outputs refuses) are filled after
    every reset with bytes 1..255 drawn per fill from a key the worker
    makes per item; a checked launch (the check launch, each
    `verify_sample` pick) that leaves an element at its poison where the
    first launch wrote other bytes withholds the timings
    (`verify.poison.unwritten`); without `verify_sample.exact`, up to 4x
    the count chance puts on their poison (255^-size per changed element)
    plus 3 are read as chance. The named seeded buffers are compared with
    their seed copy (zeros for a zero seed) after the first launch (before
    any repeat; a repeat of more than 2 runs refuses), each pick and the
    check launch (`verify.inputs_unchanged {ok, outputs,
    checks, changed}`). Echo `benchmark.poison_outputs {outputs, fills,
    from: "worker_secret"}`. A request the item cannot honour fails with
    `error_code` `bench_poison_refused`, nothing timed.
  - `verify_last_launch: true` (`run_cubin_bench_verify_last_launch`, refuses
    `verify: false` and `phased`): the check launch starts from the item's start
    state, so it says nothing of the timed launches of a kernel whose state spans
    launches. Before every timed sample the worker puts back the seed of each
    seeded output the first launch wrote. A zero-filled output keeps what the launch
    before left only when the plan's first step says `clear_outputs: false` (every
    KernelScope run); under the default clear the worker zeroes it before each sample
    too. With this key the outputs the last timed launch left
    are judged as the check launch's are (against `expected`, else the first
    launch's bytes; role probe skipped), after the last sample's end event and
    before the check launch; a difference withholds the timings. Echo
    `benchmark.verify.last_launch {ok, sample, launch_in_sample, outputs}`. An item
    whose check launch cannot run fails with `error_code`
    `bench_verify_last_launch_refused`, nothing timed.
  - `readback_last_launch: true` (`run_cubin_bench_readback_last_launch`, refuses
    `phased`, `repeat`, `numscope`, `per_gpu_readback` and an output `reference`):
    the item returns, and judges against `expected`, the outputs the last timed
    launch left, read before the check launch, instead of the first launch's (a
    freshly loaded module, cold code and TLB). Echo `benchmark.readback_last_launch
    {sample, launch_in_sample, outputs}`, kept when the timings are withheld.
  - Both echoes name the last timed launch: `sample` is the last sample (`iters`
    minus 1 on an undithered block) and `launch_in_sample` is `launches_per_sample`.
    A client (`kerneltools.run_echoes.bench_key_echo_refusal`) refuses one that names
    another launch, and a `verify.last_launch` whose `ok` is not true under a
    `verify.ok` of true.
  - Every timed item holds the worker pool over its timed samples
    (`KernelWorkerPool.hold_refills`, as phased timing does): it waits up to 30 s for a
    worker start or reap in flight, and the pool starts no refill and its watcher no reap
    until the samples end, because another CUDA context's work time-slices with the timed
    stream. Only another item on the same pool at the same time can still start a
    worker or a reap meanwhile, and the hold may not see it. `benchmark.pool` is
    `{waited_s, in_flight, still_in_flight, during}`, and `benchmark.pool_overlap` lists what
    the hold could not keep out, empty when nothing; the run summary says `pool overlap`.
- **Sanitizer.** `sanitizer: {}` and `sanitizer: true` both request memcheck
  in an isolated instrumented worker with the sanitizer watchdog floor, and
  keep the report on a kernel failure. Only an omitted value, `null` or
  `false` disables it; a malformed falsey value is refused.
- **Coredump.** `coredump: true` or `{memory, keep_file}` spawns the item's
  worker fresh with the driver's coredump-on-exception env
  (`CUDA_ENABLE_COREDUMP_ON_EXCEPTION`, `CUDA_COREDUMP_FILE`,
  `CUDA_COREDUMP_GENERATION_FLAGS=skip_abort,...`; `kernelbox/_run_coredump.py`
  cites the sources), with a 15 s watchdog floor, and returns a `coredump`
  block summarized by one bounded `cuda-gdb -nx -batch` call (built-in
  commands only, host source suppressed). Off by default; the error hint
  offers it only after compute-sanitizer. `memory: true` (the full device
  memory in the core) is operator-gated behind `KBOX_COREDUMP_ALLOW_MEMORY=1`,
  because the driver writes the core and a multi-GB dump could fill the
  worker's tmp mount; the default lightweight core and `keep_file` (≤256 MiB)
  need no opt-in. **cuda-gdb must be in the GPU image for the summary.** The
  FAST package has none: it returns `summary: null` with a `why`, and
  `keep_file` serves the raw core. The FULL package's image diet
  (`_gpu_full_diet`) keeps `cuda-gdb-minimal` and `share/gdb`. Refused with `sanitizer` and `benchmark`.
  A root server runs cuda-gdb as the `kboxgdb` account when that account
  exists, its primary group is a `kboxgdb` group with no other member, no other
  account has its uid or takes that group as primary, and neither is the harness
  account's (`KBOX_NVRTC_CHROOT_USER`, default `kboxuser`). Only that group may
  then read the core. Otherwise cuda-gdb runs as root.
  Item doc: `kbox_help("coredump")`.

The item schema itself is `kbox_help("run_cubin")`.

## 5. Recipes

### 5.1 A fresh Modal deploy

```bash
# 1. Mint tokens (admin + per-agent standard).
modal secret create kbox-mcp-tokens \
    KBOX_MCP_TOKENS_JSON='{"agents":{
        "ops":     {"token":"sk-kbox-ADMIN","tier":"admin"},
        "agent-a": {"token":"sk-kbox-A","tier":"standard"}}}'

# 2. Optional: tune the deploy from the deploying shell. Only the names in
#    settings.MODAL_IMAGE_ENV are baked into the image.
export KBOX_MCP_RPM=120 KBOX_MCP_GPU_CONCURRENCY=4

# 3. Deploy from studio/kernelbox. From a worktree, prefix
#    PYTHONPATH=python:../kerneltools/python:
#    the venv's editable install may import kernelbox from another checkout,
#    and the image mounts the tree the imported package lives in. Check with
#    `modal app history kernelbox` (commit column). A user install does all
#    of this with `uv run deploy.py --kernelbox-only` (docs/kernelbox.md).
cd studio/kernelbox
../.venv/bin/python -m kernelbox.deploy deploy --env <environment>

# 4. Smoke test: the boundary probe spends no GPU time.
../.venv/bin/python -m kernelbox.mcp --selftest --selftest-url https://<modal-url>/mcp
```

The deploy refuses to start when the `kbox-mcp-tokens` Secret is missing, and
the server refuses to start when it holds no usable token (fail closed).

The deploy also refuses:

- an environment that is not named: name it with `--env`, or set
  `MODAL_ENVIRONMENT`. Modal's own default (`main`) is never used, and
  `main` needs `--env main` itself;
- a checkout with tracked changes (exit 6), unless `--allow-dirty`, which
  prints the changes and logs the deploy in
  `$XDG_STATE_HOME/kernelbox/modal-deploys.jsonl`. An installer image (no `.git`) is not judged.

Deploy KernelScope and KernelBox from one release. Staged blobs are each
client's own, so a KernelScope older than that hands agents
`staging/blob-<sha256>.bin` refs that a newer KernelBox resolves in the
agent's own staging directory, where they miss.

### 5.2 Inspecting live state

`server_status` returns `uptime_s`, `code_version`, `started_at`,
`stale_code`, `config`, `backends`, `your_tier` and `capabilities`; the
cross-agent parts (the queue by agent, submission history) are admin-only.
`gpu_queue` shows who holds and who wants the GPU right now, within
`KBOX_MCP_QUEUE_VISIBILITY` for non-admins.

**Which code is this server running?** `code_version` is the commit the
server process started from, plus a `dirty` flag. `stale_code` is true when a
source file the process already imported changed after it started, and then
`stale_hint` says what to do. A stdio server (`kbox mcp` spawned per client
session) keeps running the code it started with; restarting the HTTP daemon
does not update it. Check these fields before concluding that a fix did not
work.

**Did this container start warm?** `sass_fastload` says whether the SASS
tools used the image's bakes ("hit", "loaded", "used") or paid at run time
("built", a missing identity bake, a rejected bundle stamp). A cold state is
only slower, never a different answer. It stays `{"engines": {}}` until a
SASS tool has run in that process. `kbox_help("server_status")` lists every
state and its cause.

`your_stats.total` counts the retained window (at most `window_max` entries of
the last 24 h, shared by every client of the token), so it stops rising at the
cap. To confirm a run landed, read the call's own `submission_id`.
`your_stats.recent` is the last five runs of any tool; `your_stats.by_tool`
counts the same window per tool (`total`, `passed`, `failed`) with each
tool's `last` run (`id`, `ok`, `ts`, `duration_s`, `error`), so a
`run_harness` run stays listed after later `run_cubin` batches. A run shows
there once it ends; one still running is in `batch_status`.

If `gpu_queue` keeps growing, raise `KBOX_MCP_MAX_QUEUE` or
`KBOX_MCP_GPU_CONCURRENCY` (capped at 10).

**GPU concurrency and cost (Modal).** By default an install runs 4 GPU calls
at once over all GPU types (`KBOX_MCP_GPU_CONCURRENCY` unset; the local backend
keeps 1, one real GPU behind the slot), but at most one of each GPU type
(`KBOX_MODAL_GPU_MAX_CONTAINERS`, default 1). That one setting is each GPU
class's `max_containers` and the router queue's per-type limit: the queue passes
over a call whose type is busy, so it holds no slot while it waits, and it counts
against the queue depth and the per-agent cap like any waiting call. A second
B200 call waits until the first has really ended; its `gpu_queue` row says it
waits for "the B200 GPU", and the wait counts in its
`queue_wait_s` and against a blocking call's deadline. The priority scheduler
still puts a person's call first, but under the per-type limit it runs no short
lane (`server_status` capability `short_lane_items` is 0, whatever
`KBOX_MCP_SCHED_SHORT_ITEMS` says): its bulk starvation clock cannot tell a bulk
job held back by a busy type from one passed over, so agents' calls take plain
round-robin turns instead. Modal's `max_containers` cannot do this alone,
because each set of call options (a per-call timeout, a harness volume) is its
own Modal pool. `gpu_warm boot` starts a container outside the queue, and a
cancelled call's Modal input may run for a few seconds after its place is given
back. To let more
of one type run together, set `KBOX_MODAL_GPU_MAX_CONTAINERS=N` (at most 10) in
the deploying shell and deploy. Each call bills its own container
seconds, and each GPU container serves one call at a time, so two calls never
share a GPU. The per-agent cap (4) and the queue depth (20) are unchanged. Set
`KBOX_MCP_GPU_CONCURRENCY=1` in the deploy shell to serialise every type.

### 5.3 Routine tasks

- **Rotate tokens:** replace the Secret (`modal secret create kbox-mcp-tokens
  --force …`) and redeploy. The new container loads tokens at boot; for the
  zero-downtime overlap see [MCP_AUTH.md](../MCP_AUTH.md).
- **Pause admissions:** there is no pause switch. `KBOX_MCP_GPU_CONCURRENCY=0`
  and `KBOX_MCP_MAX_QUEUE=0` are both refused at start-up. A low
  `KBOX_MCP_MAX_QUEUE` only caps how many requests wait (the next one is
  refused with "GPU queue full"); the concurrency slots keep running. To stop
  GPU work, let in-flight work finish, then stop or redeploy the server.
- **Reset rate limits or history:** delete the Modal Dicts
  `kbox-mcp-rate-limiter` and `kbox-mcp-tracker`; the next container recreates
  them empty.
- **Async batch jobs** (`submit_cubin_batch`) live in the server process only:
  a redeploy or restart forgets them, and an unknown id afterwards is reported
  as unknown.

On a local GPU, a profile's admitted dispatch deadline includes the physical-GPU identity
probe, waits for the shared profiler lock and waits to regain a local GPU slot. A wait that
exhausts this deadline returns the retryable `profiler_busy` failure. The worker's own kernel
timeout starts after profiler admission, and the dispatch deadline can stop it sooner. A
profile holds the shared lock only after it owns a local slot. While waiting, it gives other
local GPU work a turn and its queue row names the resource it needs. The GPU clock starts
again when a visible wait ends. An uncontended profile keeps its clock.

### 5.4 Mode C (macOS or no local CUDA)

`kbox mcp --mode-c` runs the server locally and sends GPU work to Modal. It
sets `transport=streamable-http`, `host=127.0.0.1` and `gpu-backend=modal`,
turns on stateless JSON, puts the task, artifact and persistence stores under
`--local-state-dir` (default `~/.cache/kernelbox/mcp`), raises the QoS rows
to the Mode C column of §1, and mints a local admin token when none is
configured (`kernelbox/mcp/cli.py` `apply_mode_c`). The minted token goes to
the file `~/.config/kernelbox-mcp/mode-c-token` (mode 600, in
`KBOX_MCP_CONFIG_DIR` when that is set). stderr shows only that path and a
fingerprint, so the token never reaches the journal under systemd. A client
reads it with `KBOX_MCP_TOKEN_FILE=<that path>`. Each start mints a new token
and replaces the file, so two Mode C servers of one user need their own
`--tokens-file` or config dir. A value the command line or the environment gave is
kept. On macOS a local GPU backend is refused.

### 5.5 Cooperative GPU lease (local backend)

A local GPU may be shared with a lower-priority tenant, such as a training job.
Training load can power-cap the GPU (in one case the SM clock fell from about
2.0 to 1.5 GHz), so
plain time-slicing corrupts timings; the lease hands the whole GPU to
KernelBox for each run.

**Protocol.** `KBOX_GPU_LEASE=/run/lock/gpu` names two files:

- `/run/lock/gpu.want`: KernelBox touches its mtime every 1 s while it holds
  any GPU slot or waits for a killed worker to exit. It sets the mtime to 0
  when the last holder finishes and no dispatch waits for its slot; one that
  waits takes the lease at once, and if it never does the heartbeat sets 0
  within two seconds. A tenant treats a heartbeat older than five seconds as a
  lost server.
- `/run/lock/gpu.busy`: each tenant rank holds a shared flock on it while its
  kernels are in flight. A run polls for the exclusive lock, so it starts on a
  drained GPU (plus a 150 ms clock settle). The wait is bounded by
  `KBOX_GPU_LEASE_DRAIN_MAX_S` (10 s); past it the run starts anyway, the
  server logs it, and the result carries `lease_undrained`. Treat such
  timings as suspect.

Each local dispatch gets `KBOX_GPU_LEASE_PROGRESS_S` (300 s by default,
with a range of 0.001 to 300 s) from admission. Completing a measured item
or a batch chunk explicitly renews that dispatch. The file heartbeat only
tells co-tenants that the reservation is occupied. A batch waiting in the
queue or a profiler that lends its slot drops its reservation and gets a
fresh deadline at readmission. A stalled item takes the existing worker stop
path. Co-tenants wait for the outstanding dispatch and any known killed
worker to exit before they resume. To run experiments that need more than
five minutes, split them into measured items that finish inside the interval.

Every `run_cubin` / `run_cubin_batch` dispatch waits for the drain, with or
without a `benchmark` block (ktime reads in-kernel cycle counts from plain
items). `gpu_lease_prefetch` only signals: it takes the lease ahead of a job
and releases it by itself; KernelScope calls it in its op prologue
(`KSCOPE_GPU_LEASE_PREFETCH=0` turns that off). A GPU job beside KernelBox
must hold a shared flock on `gpu.busy`
while its kernels run, and sync and release it while `gpu.want` is fresh.

**Deploy checks.** The alphabetically
last drop-in that sets `PYTHONPATH` picks the served checkout, and a checkout
without the lease code silently has no lease: check that
`gpu_lease_prefetch(seconds=0)` returns `enabled: true` and that
`stat -c %y /run/lock/gpu.want` shows 1970 while the server is idle. A lease
path that cannot be opened stops the server at start-up.
Restarting the server kills in-flight jobs, so check `server_status` and
`gpu_queue` first.

**Turns from a cuda-queue broker (`KBOX_GPU_BROKER`).** On a host whose GPUs
a cuda-queue broker shares,
`KBOX_GPU_BROKER=/run/cuda-queue/admit.sock` with
`KBOX_GPU_BROKER_SDK=/opt/cuda-queue` (the checkout whose `gpuqueue` client
holds the lease) replaces `KBOX_GPU_LEASE`. Setting both, or only one of the
pair, stops the server at start-up.

- KernelBox asks the broker for a turn as app `kernelbox` when a dispatch is
  admitted, and gives it back as soon as no dispatch holds or waits for a GPU
  slot. A turn is never held idle, so `gpu_lease_prefetch` does nothing and
  answers `enabled: false`.
- After each item of a dispatch, between a dispatch and the next one in the
  queue, and whenever a dispatch starts or ends while others run, KernelBox
  asks whether a peer is owed the GPU. When the broker says so, every running
  dispatch stops at its next item boundary, new dispatches wait, and the GPU
  goes to the peer once all of them stand there or have ended. An item is
  never cut in half, so a peer waits at most for the end of the items that
  are running. A dispatch that reports no items (`run_harness`, a one-item
  run) is a single item: it keeps the turn until it ends, bounded only by its
  progress deadline (below). Waiting for the turn counts as queue time, not
  GPU time: it is left out of the call's timeout and `backend_s`, for a
  profile that comes back for its slot too. A dispatch stopped at a
  boundary, and one admitted while the turn drains, waits for the handover
  however long the running items take, as it would for a GPU slot; their
  progress deadlines bound those items. `KBOX_GPU_LEASE_DRAIN_MAX_S` bounds
  only the waits for the broker: for a grant, and for the turn to come back
  after the peer's. Past it the dispatch runs on, flagged. A dispatch stopped meanwhile (cancelled, or
  preempted for a person) leaves the wait at once and sends no further item.
- The broker's per-app policy decides everything about the turns, and its web
  console (`gpuq web`, Workloads) edits it live: `priority`, `peer_slice_ms`
  (the turn before an equal-priority peer is owed the GPU), and the peer's
  `idle_ms` and `host_gap_ms` (how soon an idle peer gives the GPU back). With
  `kernelbox` and the peer at one priority and `peer_slice_ms: 200` on both,
  KernelBox keeps the GPU for 200 ms and then to the end of its items, and the
  peer keeps it until 200 ms after its grant, or until it goes idle. KernelBox
  holds no setting of its own for this.
- A dedicated controller process (`mcp/gpu_broker_controller.py`) holds the
  lease, because the broker's watchdog kills the holder of a lease not renewed
  within `explicit_lease_ms`. KernelBox renews it whenever work progresses: at
  a dispatch's admission, after each finished item, and when the turn passes to
  a queued dispatch, at most every 10 s and at least four times per lease
  (the broker's answers give its length). A dispatch's progress deadline
  (`KBOX_GPU_LEASE_PROGRESS_S`) is shortened to the lease less two renewal
  intervals (280 s of a 300 s lease), so KernelBox stops a stalled dispatch
  before the broker's watchdog would. It starts at the grant and stops while
  the dispatch waits for its turn. Keep `kernelbox`'s `explicit_lease_ms` at
  20000 or more: under a lease of L seconds below 40 s the deadline is L/2,
  and the server logs a warning when the broker reports a lease under 20 s.
- A controller that fails or exits takes the turn with it: every item finished
  after that, in any dispatch admitted before, carries `lease_undrained`, and so
  does a dispatch that reports no items (`run_harness`) or a background batch's
  chunk when it ends. New
  demand starts a new controller at once, even while those dispatches run;
  repeated failures back off, up to a minute, and the dispatches admitted
  meanwhile run at once, flagged, rather than wait. Every request to the
  broker has a bound, so a broker that stops answering costs one dispatch a
  wait of `KBOX_GPU_LEASE_DRAIN_MAX_S` each time a new controller tries. No
  dispatch hands over while a worker it killed may still run on the GPU, and
  the turn stays held, renewed, until such a worker has exited.
- The server starts even when the broker's socket does not exist yet (at
  boot, before `cuda-queue.service`), with a warning: its dispatches run
  flagged, without a turn, until the broker answers. Order the units with
  `After=cuda-queue.service` and `Wants=cuda-queue.service`.
- The lease covers the GPUs of `CUDA_VISIBLE_DEVICES` when it names whole
  UUIDs, or indices with `CUDA_DEVICE_ORDER=PCI_BUS_ID` (the broker's order);
  else the whole node.
- There is no 150 ms clock settle, because the broker's peers so far kept the
  GPU at its maximum clock. A co-tenant that power-caps the GPU needs one.
- Keep the server and its workers outside the broker's automatic injection
  (`UnsetEnvironment=CUDA_INJECTION64_PATH CUDA_QUEUE_DEFAULT_SOCKET`), or a
  worker would take a second, automatic turn for the same work.

### 5.6 Retired keep-nothing switches

`kbox mcp --ephemeral`, `--unhardened-host` and `KG_EPHEMERAL` (set to anything but empty or `0`)
are refused by name at start-up, because a server that ignored them would keep what they asked it
to keep nothing of. `--storeless` (§5.7) is the one KernelBox that keeps no store. The
per-request header that went with the old mode, `X-Kbox-Ephemeral: 1`, is refused by a KernelBox
that keeps stores (403, code `keep_nothing_form_removed`), and served as usual by a storeless one.

### 5.7 Storeless mode (--storeless)

`kbox mcp --storeless` (or `KBOX_MCP_STORELESS=1`) runs one KernelBox that a
GPU host shares between its owner and every person, with one GPU queue
(`kernelbox/mcp/storeless.py`). It is strictly opt-in: a Modal router refuses
the variable, and every other server, Mode C's included, keeps its stores,
staging and CompileIQ. It:

- **keeps no store**: `--task-store`, `--artifact-store` and
  `--persistence-store` (or `KBOX_MCP_PERSISTENCE_STORE`) refuse, Mode C's
  stores are dropped, and the submission tracker and rate limits stay in
  memory;
- **runs GPU work only on this host's GPU**: any `--gpu-backend` but
  `local` refuses, Mode C's included unless it names `--gpu-backend local`,
  because Modal dispatch keeps large results in the task-store Volume;
- **offers no staging, artifact store, run_harness or CompileIQ**: `stage_blob`,
  `stage_blob_status`, `promote_blob`, `share_blob`, `fetch_blob`, `artifact_*`,
  `run_harness` and `compileiq_*` refuse before they run with code
  `storeless`, and each reads
  false in `server_status.capabilities`; `compileiq_capabilities` answers
  `available: false`. A run field that reaches a store (a staged input, a
  volume or head return, a kept core dump, a report sink other than inline)
  refuses by name;
- **sends the bytes back inline**: an NCU report stays in
  `report.data_b64`, a power series in `benchmark.power.raw` and numscope
  HTML in `numscope.html_payload`, sent at once or lost;
- **keeps its hashed caches**: the NVRTC cache and the SASS verdict store
  (`$KBOX_VERDICT_STORE`, else a `verdicts` folder in the user's cache, keyed by
  cubin sha) serve its owner's requests as on any server. A person token's
  SASS edits run in a serve scope with no owner
  instead, whose verdict store is a temporary directory that ends with the
  call, so they neither record in the shared store nor read it;
- **needs a token on a network transport** (a token Mode C generates counts,
  since it never restarts), and **serves streamable-http as stateless JSON**,
  so each request's identity and sub-client reach its tool. A person token
  ([MCP_AUTH.md](../MCP_AUTH.md#a-person-token-tier-person)) needs that.

It never restarts (plain uvicorn, no serve lock), and it keeps the normal warm
worker reserve and the hashed compile caches. `server_status` says
`"storeless": true`. A person token is served only here: any other server refuses
its calls but `server_status`.

## 6. Failure modes

- **`Admin access required (your tier: 'standard')`**: an admin-only tool
  (§2) from a standard token.
- **`Rate limit exceeded … Retry after Xs`** (GPU bucket, or the SASS bucket
  when it says `SASS tool calls/min`) or **`Storage rate limit exceeded …`**
  (blob tools): sleep the printed time, which is rounded up. The GPU and
  storage limiters' state survives restarts through the persistence store
  (`kbox-mcp-rate-limiter` on Modal); the SASS bucket's is kept in memory only
  ([ENV_VARS.md](../ENV_VARS.md), "Three rate-limit buckets").
- **HTTP 503 with `Retry-After` and `X-Kbox-Busy: 1`, `Server busy: it holds
  as many request bodies as it takes at once`:** every request together
  already holds four bodies' worth of bytes past their first MiB (§3). Nothing
  ran; send the request again after the wait. `rsi_core.mcp` does that by
  itself when the 503 carries `X-Kbox-Busy` and the wait fits within the
  call's retries and before its deadline, and it counts that answer as a sign
  the server is up. Otherwise the call ends with an `mcp-connect` error saying
  the server is busy and ran nothing. A page route answers 503
  `busy` with `retry_after_s` instead.
- **`busy: every place for a SASS read on this KernelBox stayed taken …`:** at
  most four `sass_analyze` and `sass_reschedule` calls run at once on one
  KernelBox; a read past them waits in line for a place, for up to 60 s from
  the call's start (`KBOX_MCP_TIMEOUT` when that is shorter), and is refused
  only when that wait runs out. The refused read's token goes back; send it
  again later. One caller (its rate-limit key) may use all four places while
  no other caller with fewer than two waits. Once one does, a caller with two
  or more takes no new place, and the next free place goes to the first
  caller in line who holds fewer than two, which may be the caller that just
  gave one back. So a caller that finds every place taken, even by one other
  caller, waits for one of those reads to end, however long they run, and is
  refused busy if none ends within its wait.
- **`busy: 4 of your calls already wait for a place for a SASS read …`:** one
  caller may keep at most four SASS reads waiting in line; a fifth is refused
  at once, and its token goes back.
- **Per-agent cap reached:** the agent already has
  `KBOX_MCP_GPU_PER_AGENT_CAP` GPU requests active or queued (admins bypass
  it; a studio's token, `KBOX_MCP_STUDIO_AGENTS`, has
  `KBOX_MCP_STUDIO_GPU_CAP` for all its users, at any tier); unfinished
  async jobs are capped separately by
  `KBOX_MCP_BATCH_PER_AGENT_CAP`, which counts every blocking GPU call in
  flight too (admins included).
- **GPU limit per person reached:** a person-tier token's sub-client already
  has `KBOX_MCP_PERSON_GPU_CAP` (3) GPU jobs running or waiting, its share of
  the shared token's caps ([MCP_AUTH.md](../MCP_AUTH.md#a-person-token-tier-person)).
- **A blocking call answered `pending: true`:** it was still running after
  `KBOX_MCP_SYNC_PENDING_S` (45 s; the call's `wait_s` sets its own) and goes
  on as a batch job: `batch_result` collects it, `batch_cancel` stops it, a
  restart or deploy loses it. `0` turns this off
  ([design/SYNC_THEN_PENDING.md](design/SYNC_THEN_PENDING.md)).
- **A run waits on Modal for a GPU:** while Modal's counters say no GPU took
  it, `batch_status` and a pending reply carry `gpu_wait` `{gpu_type, since,
  waited_s}`; past 10 s (`GPU_WAIT_SLOW_S`) also `slow` and a hint. A container
  usually starts in seconds, so minutes mean Modal has none of that GPU free
  (an RTX PRO 6000 once took 191 to 430 s). Then `batch_cancel`, and run on
  another `gpu_type`.
- **A Modal call stalls or times out:** `KBOX_MODAL_GPU_STALL_RETRY_S` and
  `KBOX_MODAL_GPU_STALL_RETRIES` retry a stall before placement; the wall
  clock is bounded by `KBOX_MCP_TIMEOUT`, `KBOX_MCP_GPU_TASK_TIMEOUT_S` and
  the MCP container's `KBOX_MCP_TIMEOUT_S` (300 s).
- **`payload too large` / `server response too large`:** the 128 MiB / 64 MiB
  caps of §3; split the batch.
- **The server refuses to start:** a setting that does not parse, a lease path
  that cannot be opened, or no usable token. The message names the cause.

## 7. Where things live

- `python/kernelbox/mcp/`: `app.py` (FastMCP wiring), `cli.py` (the command
  line and Mode C), `settings.py` (every knob), `auth.py` (tokens, tiers, the
  request identity), `state.py` (`ServerState`), `sched.py` (the GPU queue and
  lease), `limits.py`, `persist.py`, `batch_jobs.py`, `modal.py` (the Modal
  ASGI app), `tools/` (one module per tool family), `help/` (`kbox_help`
  topics).
- `python/kernelbox/_gpu_client.py`: the Modal client, stall retries and the
  payload and response caps. `python/kernelbox/modal_shared.py`: images,
  regions and the app definition.
