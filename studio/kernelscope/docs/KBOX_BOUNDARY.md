# The KernelBox execution boundary

**Every CUDA execution in the studio happens on a KernelBox MCP server, by
default an ephemeral Modal GPU, or a dedicated GPU box you name
([GPU_BACKENDS.md](GPU_BACKENDS.md)). There is no in-process runner, and
there is no fallback to one.**

This page is the contract that the source, the UI's hint text and refusal
messages cite by section, so its section numbers and the numbered rules of
§7 are stable. Where it and the code disagree, the code wins.

*Paths are relative to `studio/kernelscope/src/lineinfo_split/` unless they
begin with `studio/` or `core/`.*

---

## §1 No in-process executors

The serve never loads `libcuda`, never calls `cuLaunchKernel` or
`cuModuleLoadData`, never probes `nvidia-smi`, and never imports an
in-process device stack (`cuda.bindings`, `cupy`, `pycuda`, `torch.cuda`'s
launch surface). The local execution stacks that once did (a ctypes harness,
in-process KernelBox runners for runs and value traces, and a live
`cuda-gdb` path) were removed, not deprecated.

The studio reaches KernelBox's shared code only through the `kerneltools`
library, and only for modules that execute nothing: the SASS editor's public
API, quantization, seed patterns, the workflow pool, GPU state, the GPU
catalog, launch limits, the A/B verdict, result echoes, roofs and the SM side
probe.

**Why a local GPU is not the question.** A machine with a GPU is neither
necessary nor sufficient. Nothing in the serve can use it, and a run still
needs the boundary. A gate spelled `shutil.which("nvidia-smi")` asks the wrong
question. (`uv run local.py --gpu` runs KernelBox beside the studio on the same
machine, but the studio still reaches it over MCP.)

---

## §2 The transport

`kbox_client.py` and its parts (`kbox_batch.py`, `kbox_policy.py`,
`kbox_answers.py`) own the transport, and the shared MCP client is
`core/rsi_core/mcp.py`. Everything above them is a verb: `mcp_exec.py` and
`mcp_dispatch.py` run prebuilt cubins and read buffers back, and
`mcp_trace.py` runs value traces.

**The boundary is discovered, not configured by hand.** The client resolves,
in order:

1. `KBOX_MCP_OFFLINE`, which forces the boundary absent;
2. a named boundary, when one is selected (a request's `boundary`, the serve's
   persisted `default_boundary`, or `KBOX_MCP_BOUNDARY`), resolved from
   `boundaries.json` in the config dir and from nothing else, so an unknown
   name is an `mcp-config` error, never a fallback;
3. the environment: `KBOX_MCP_URL` and `KBOX_MCP_TOKEN_FILE`, with the agent
   from `KBOX_MCP_AGENT`;
4. `boundaries.json`'s own `"default"`, when the file has one;
5. the config dir (`~/.config/kernelbox-mcp/`): `tokens.json` for the token,
   and `config.json` `{"url": …}` or a `url` file for the endpoint.

Steps 4 and 5 choose nothing, and neither does the installer's placeholder in
`KBOX_MCP_URL` while step 4 has a `"default"`. A call that reaches a boundary
through them, other than `server_status` and `gpu_catalog`, goes out only when
that server's `server_status` names a `local` GPU backend. A billed one refuses
at stage `boundary` before the call is sent (`rsi_core.mcp.boundary_chosen_by`).

So one serve can talk to several servers, such as the Modal deployment and a
dedicated GPU box behind an SSH tunnel, and the run record names which one
(`execution.boundary`, `execution.endpoint_id`). Everything below holds for
each server.

Local Modal profile labels are not workspace names, so the client never
builds a hostname from them. To select an existing deployment's endpoint, run
this from the repository root:

```bash
KBOX_MCP_URL=$(uv run python -m kernelbox.deploy endpoint) && export KBOX_MCP_URL
```

It reads the deployed function's metadata under the current Modal profile and
environment. It does not deploy, run a kernel, change profiles or write
configuration. For a lasting setup, put that URL in `config.json` outside Git.

`KBOX_MCP_CONFIG_DIR` moves the file search, and `KBOX_MCP_DISCOVER=0` turns
file discovery off (environment only).

**Failures are structured and actionable.** A boundary error carries its stage
and an operator hint into the HTTP response. It is never swallowed and never
turned into a silent local fallback. `rsi_core.mcp.configured()` answers the
configuration question without touching the network, which is what capability
gates and the UI's status chip use.

**The web pane gets plain words for two of them** (`serve/boundary_words.py`,
for a browser caller only). A web user cannot raise `KBOX_MCP_CALL_TIMEOUT_S`,
so an `mcp-timeout` reads "No result after 420 s: the GPU stayed busy, or the
run took too long", with a Retry or GPU-queue hint and the queue counts. That
timeout means the call waited for the GPU slot or the run ran long, never that
the router died (a router restart is an `Unknown submission_id` refusal, left
as it is). The client's breaker hold reads "Not sent: the last GPU request
failed 4 s ago …, so this one waits. Press Retry in 26 s". Scripts, `/mcp` and
the CLI keep the operator words, and the web reply keeps them too, under
`operator_words`.

---

## §3 Capabilities

Where the boundary cannot do something, the code fails closed and says so. It
never degrades to a guess.

- **Hung-kernel partial capture.** A hung kernel is still a worker watchdog
  kill, but a server that advertises `run_cubin_salvage` reads the named
  outputs while the kernel runs and after the kill (`kbox_help` topic
  `salvage`). The value trace asks for its probe buffer, so a deadlock or
  livelock comes back as a partial trace with its frontier and a
  `hang.verdict`. A server without the capability never sees the key, and a
  hang there stays the watchdog's error.
- **Remote SASS value trace.** The cross-validation value check and
  `/api/sass_capture` run on the boundary with no new verb: the SASS capture
  is two ordinary `run_cubin@1` items. On the host, `sass_vtrace.py
  --instrument` patches the split cubin so every dump lands in a region
  appended to one of the kernel's own output buffers (the carrier), addressed
  from that pointer parameter, so no absolute address is baked in. The
  reference and instrumented cubins ride in the same `run_cubin_batch` as the
  source trace (`mcp_trace.run_trace_mcp`'s `dispatch` seam), so all three
  captures come from one worker and one GPU. The gate is that the reference
  run's outputs equal the instrumented run's. Seeds are proven equal by sha256
  on both sides, and a difference is `error: seed-mismatch`. A kernel with a
  CALL/RET subroutine is refused by name (`vtrace-unsupported`), a hung kernel
  is `vtrace-exec`, and so is a torn dump. The one gate is
  `crossval.available()`, which the status caps and both ops read.
- **`cuda-gdb -G` validation** went with the in-process GPU.

---

## §4 The compile seam, and the arch coherence rule

**Analysis stays on the host, and execution goes remote.** `nvcc`, `ptxas`,
`cuobjdump` and `nvdisasm` run on the host, because splitting, verification,
attribution and the latency model are CPU work. A host with no CUDA toolchain
reports `execution.compile.available` false in `/api/status`
(`nvtools_compile.py:compile_status`) rather than compiling somewhere else.

### The coherence rule: the selected GPU drives the arch

A cubin does not JIT. An `sm_120` module will not load on an `sm_90` worker, so
the GPU is chosen, never defaulted into:

- the catalog arch of the request's `gpu_type` is authoritative, and a
  `gpu_type` the catalog does not list, or gives no arch, is refused
  (`gpu_unresolved`);
- an explicit request `arch` is honoured only when it agrees, so
  `{gpu_type: H100, arch: sm_89}` is refused up front
  (`serve/validate.py:_validated_arch`);
- with no `gpu_type`, an explicit `arch` stands (a dedicated box's only GPU
  counts as selected, so its arch is checked like a named one);
- with neither, a rebuild of an existing artifact keeps the arch it was built
  for, unless a dedicated box's only GPU cannot load it, or it is a project
  target;
- otherwise the serve's saved default GPU (`default_gpu_type`), else the
  boundary's current default in the catalog. A catalog that cannot name that
  GPU refuses the request (`gpu_unresolved`), and the serve's `cfg.arch`
  stands in only while no catalog is at hand.

**A project target never keeps its last-built arch**, because the Project
pane's ops send no GPU and would otherwise pin a target to whatever GPU first
built it. A project op takes its GPU from the first of these that names one:
the request's `gpu_type` or `arch` (a build takes the `arch`, because a build
runs nowhere; a run refuses an `arch` that contradicts its GPU); for a run or a
trace, the target's launch plan `gpu_type`; for a program run, the program's
own `gpu_type`; the project's `gpu_type`; and last the saved default GPU or the
boundary's default. The project listing marks a target `stale`, with a
`stale_reason`, when it is built for another arch than its builds resolve to. A
TOML plan whose evaluation is older than its text pins the GPU its own text
names (`serve/project2.py:_toml_text_gpu`). The code is in `serve/project2.py`
(`admit_project_target`, `project_plan_facts`) and `serve/program_ops.py`.

The saved default GPU is the serve's, shared by every client, so a request's
`gpu_type` is that request's only, and no op writes it back to the settings.

**Compile only** (the `compile_only_arch` serve setting) is the one exception:
no GPU is selected, the boundary is absent (`rsi_core.mcp.set_offline`), and
every build targets the picked arch. A request `gpu_type`, or an `arch` that
differs, is refused (`compile_only`).

In the UI, `"auto"` is the GPU the picker names, as in `auto (L4)`: the
catalog's default GPU (`webui/boundary.js` `autoGpu`). A GPU that the kernel's
launch plan pins outranks both auto and the header's pick
(`webui/launchpane.js` `pinnedGpu`), and a project target's source builds for
the project's `gpu_type` when no plan pins one (`webui/boundary.js`
`projectGpu`). A run that ships an already-built cubin takes the default GPU
when that GPU loads the cubin's arch, and otherwise the GPU matching it
(`resolveRunGpu`).

Arch-**variant** spelling matters: a plain `sm_120` cubin loads on `sm_120a`
silicon, but an arch-specific `sm_90a` cubin needs exactly `sm_90a`.
Arch-**name** spelling does not: every comparison canonicalizes first (§8).

A build whose every compiler error says the target arch lacks something
answers with `arch_refused: {arch, missing, floor, built_for}` beside its
stderr. The page names the arch and what it lacks, and offers a GPU that
compiles it.

A compare's two sides always go in **one** batch dispatch: one submission, one
worker, one GPU. A comparison that straddled hardware would not be a
comparison.

**The preflight refusal** (`launch/gpu.py:preflight_refusal`). A run, SASS
trace or ktime whose cubin the resolved GPU cannot load, by the cached catalog,
is refused before anything is sent, with `stage: "preflight"`. The message is
one line, such as `Built for sm_120a; L4 needs sm_89.`, and the fix rides as
data: `rebuild: {arch, gpu_type}`, `hint`, `why` and `where`. When a launch
plan or the kernel's saved launch chose the GPU, `name_the_pin` says so. The
web UI (`boundary.js` `preflightHtml`) shows the line and a **Rebuild for
<arch>, then <verb>** button, which runs the ordinary build aimed at the
refused GPU and then the refused press.

---

## §5 Testing

A plain test run never reaches a real boundary. Tests that need a KernelBox but
no GPU use a fake boundary that answers from a table at the transport's seams,
and tests that dispatch real, possibly billed GPU work run only behind an
explicit live opt-in with a named boundary. Do not gate a test on a local
`nvidia-smi`.

---

## §6 The wire: which tools cross, and in what shape

The boundary is: **the serve or CLI process → the `mcp` SDK over streamable
HTTP → a CPU FastMCP server → a GPU worker** (an ephemeral Modal container, or
the dedicated box's own worker). Every tool call crosses it through
`rsi_core.mcp.call`.

| tool | caller | contract |
|---|---|---|
| `run_cubin_batch` | `mcp_dispatch.py` (sassrun, compare, bench) | N `run_cubin@1` items, one dispatch |
| `run_cubin` | `mcp_trace.py` (value trace) | one item |
| `run_cubin_batch` (3 items) | `crossval.py` through `mcp_trace.run_trace_mcp(dispatch=...)` | one dispatch for the whole value check |
| `profile_cubin` | `serve/profile_ops.py` | `ncu_profile@1`, admin tier |
| `server_status` and `gpu_catalog` | the boundary probe | cached 30 s |
| `submit_cubin_batch` and `batch_result` (with `batch_status` and `batch_cancel`) | `kbox_batch.py`, for every dispatch when the server lists them | the async form of `run_cubin_batch`: same items, same envelope |

### Where a batch is (the async form)

`run_cubin_batch` is one blocking request, so a caller cannot see whether its
wait went to the server's admission queue, to Modal's queue, to a cold start or
to the kernel. `submit_cubin_batch` runs the same dispatch as a background job
and returns an id at once. `batch_status(id, wait_s)` says where the job is
(`queued`, `admitted`, `queued_on_modal`, `starting`, `running`, `collecting`,
then `finished`, `failed`, `timed_out` or `cancelled`), and `batch_result(id)`
returns the `run_cubin_batch` envelope plus a `batch` block with the timeline.
A failed job raises the blocking tool's own error with the state at the
deadline appended. Results live for `KBOX_MCP_BATCH_RESULT_TTL_S` (600 s), and
nothing survives a server restart.

The client uses this form whenever the server lists the tools (a capability
read from the tool listing, never a version string), and falls back to the
blocking call otherwise. `batch_result(id, wait_s)` waits for the job's end and
carries the envelope in the same reply, so a warm run costs two requests. A job
the server no longer knows (a restart or a redeploy) is submitted once more, and
the envelope says `resubmitted`. The blocking calls (`run_harness`,
`profile_cubin`, the fallback `run_cubin_batch`) send `wait_s: 0` to a server
that lists `sync_pending_s`, so they never answer `{pending: true}`
(`studio/kernelbox/docs/design/SYNC_THEN_PENDING.md`).

A serve `run` is granted queue credit (`kbox_policy.set_queue_credit`, up to
900 s): time the batch sat before a GPU took it is not charged to the client's
deadline. A run that outlives its caller's wait answers `pending` with an id
for `run_status` and `run_result` (`serve/run_pending.py`,
[HEADLESS.md](HEADLESS.md#remote-gpu-execution)).

**A long wait for a placement.** When Modal has no machine of the asked GPU
type free, a run, `bench_pair`, a sweep or a compare waits for one in a single
job, and it is never sent again meanwhile. KernelBox lets such a job wait its
task timeout plus `config.async_placement_s` (300 s by default), and a job may
ask for its own allowance with `placement_wait_s` (above 0, at most 1800 s).

| Caller | Placement allowance of its jobs |
|---|---|
| A person: a signed `human:<person>`, or the page at its own serve, judged by the request's facts (loopback, a browser User-Agent, no Bearer token, not `/mcp`; `serve/principal.py:placement_person`) | 1800 s, unless the request names a shorter `placement_wait_s` |
| Anyone else: agent tokens, MCP requests, a loopback script or curl, a gateway, an unknown caller | KernelBox's 300 s, unless a `run`, `ktime`, `bench_pair` or `sweep` request names `placement_wait_s` |
| A page linked to a person's KernelBox (`/page/v1/call`) | what its call asks, up to 1800 s, else 300 s |
| A direct `submit_cubin_batch` caller | its `placement_wait_s`, else `config.async_placement_s` |
| A blocking call (`run_cubin_batch`, `profile_cubin`) | `config.placement_s` (300 s) |

The studio sends the key only to a KernelBox whose `server_status` lists
`capabilities.placement_wait_s`, and otherwise the run's `placement_note` says
the ask was not sent. While it waits for a placement, the call answers
`pending` with an id, and `run_status` shows `status: starting` or
`queued_on_modal`, a `gpu_wait` record and a note such as "waiting 236 s for a
B200 on Modal; Modal may have none free". A caller who has waited enough
cancels it (`cancel`, or `gpu_queue_cancel` on its row). When the allowance runs
out and Modal still shows no container of that type, the job fails as timed
out "waiting for placement": it most likely never ran.

### The serve's hard op timeout

An exec op (sassrun, profile, ktime, trace, sass_trace, project_run,
project_trace, inline_sass, crossval and others) is killed at the longest of a
floor (300 s, or 780 s for a SASS edit, whose work is on the host), the
client's GPU wait plus 60 s of host work, and KernelBox's dispatch deadline
plus a 60 s reply margin plus the host work (`serve/op_table.py:_exec_tier_s`).
KernelBox's rule is `max(submission_timeout_s, task) + placement_s`, and the
client reads it from the cached `server_status`
(`kbox_batch.dispatch_deadline_s`). An op that dispatches more than once gets
the cap again from each new dispatch's start, up to 8 dispatches. There is no
default `--op-timeout`, and an explicit one still lowers every tier.

A cap hit (504, `stage: timeout`) says where the GPU dispatch was, from the
worker's last batch signal, such as "KernelBox job <id> was still waiting for a
GPU container (queued_on_modal) for N s", and `hint` says what to do. Refusals
a person reads (`kbox_policy.user_refusal`) carry no environment variable names
or `modal` CLI advice.

The endpoint recipe hint (`rsi_core.mcp.stage_hint("mcp-config")`) is attached
only to `mcp-config` and `mcp-connect` failures, and with the token advice to
`mcp-auth`. A server that ran the tool and refused (`mcp-tool`) or a call-level
timeout (`mcp-timeout`) never carries it, because the endpoint was reached.

Server side, the tools are defined in
`studio/kernelbox/python/kernelbox/mcp/tools/`, the job state machine is
`studio/kernelbox/python/kernelbox/mcp/batch_jobs.py`, and the GPU work runs in
`one_off_run`.

### `run_cubin@1`, the request

Built on the execution path by `mcp_item_build.build_run_item` and by
`mcp_trace.run_trace_mcp`, which must stay shape-compatible.

```
{cubins: [b64,…]                  # XOR kernel_source: str (NVRTC on the worker)
 func_names: [str,…]              # positional, len == len(cubins)
 plan: {steps: [{kernel: <index into cubins>, grid:[3], block:[3], smem: int,
                 params: [ {ptr:"output", idx:<index into outputs>}
                         | {scalar:"<numpy dtype>", value:<num>} ],
                 clear_outputs: false}]}
 outputs: [{spec:   "<dtype>;n=<count>",
            seed:   {fill:"zeros"} | {data_b64, encoding:"zlib+b64"} | recipe | {file, sha256},
            return: {mode:"none"|"inline", max_bytes?,
                     layout?:"count_prefixed", header_bytes?, record_bytes?}}]
 inputs?: [{dtype, shape, distribution:"raw", data_b64, encoding}]
 n: int, eval_timeout_s: float, cooperative?: true,
 benchmark?: {benchtime, warmup, wall_time}, per_step_dispatch?: bool}
```

These details carry weight:

- **Every sassrun and trace buffer is an output.** In/out is modelled as an
  output carrying exact seed bytes with `clear_outputs: false`. The studio never
  uses the `inputs` channel on these paths.
- **`role: "input"` marks a buffer the kernel only reads.** It is still an
  output, seeded and returned as before, and KernelBox's `benchmark.l2_note`
  then counts only the written buffers. `build_run_item` sets it on an output
  whose every buffer is a pointer to const, and leaves the key out otherwise.
  When a launch changes such a buffer, the result's `warnings` say so, and the
  run reply's `role_warning` names the parameter.
- `params[].idx` indexes **`outputs`**, never `cubins`.
- The value trace ships the same cubin **twice**, because the cubin and
  function-name pairing is positional.
- Seed and expected blobs are capped at 256 MiB decompressed, checked during
  decompression.
- `cooperative: true` asks for a cooperative grid launch. It is written only
  when true, and the result must echo it (§7 rule 2):
  `mcp_result.result_to_runresult` refuses a result without the echo
  (`stage: cooperative-echo`).
- A symbolic grid X (`["num_sms", 1, 1]` or `["N*num_sms", 1, 1]`) rides only
  when the boundary advertises `run_cubin_grid_symbols`. Without the
  capability the serve sends the literal it resolved from the catalog's
  `num_sms`, or refuses in words.

### `run_cubin_result@1`, the response

`{kind, ok, outputs, inputs_transform, input_transform_schema, gpu, timings,
mode, security}`, plus `compare` when any output declared `expected` and
`benchmark` when one was requested. Per output:
`{nbytes, sha256, returned_bytes, encoding, data?, count?}`.

- `sha256` covers the **full** buffer, not the returned prefix, so never
  compare it against a `read_back` slice.
- `count_prefixed` returns `header_bytes + count*record_bytes`, with `count`
  read as a `<I` at offset 0, and the client re-derives the count so a
  truncated blob stays safe.
- `run_cubin_batch` wraps results as `{ok, results, count, submission_id,
  duration_s, queue_wait_s, agent}`. The client asserts one result per item
  and merges the bookkeeping into each result, which
  `mcp_result.run_provenance` turns into the `execution` block on every run
  record.
- `ok is not True` is never an exception on the sassrun path. It becomes a
  structured refused run.
- `cooperative: true` at the top level is the echo of the request key.
- A result may carry `kernels: [{function, cubin_sha256}]`, hashed from the
  worker session's own bytes. The studio refuses a malformed or mismatched
  record and keeps a matching hash as `RunResult.worker_cubin_sha256`, while
  `RunResult.cubin_sha256` stays the submitted identity.

### `ncu_profile@1`, the profile

Item: `{cubins, func_names, buffers:[{name, dwords, seed?}], args, grid, block,
smem, launch_count, timeout_s, metrics?}`, built in `serve/profile_ops.py`.
Buffers over 8 MiB use the plan's digest-bound seed recipe when the worker
advertises `profile_cubin_seed_patterns`, and the studio requires the digest
echo before storing a profile. The result is `ncu_profile_result@1`:
`{kind, ok, kernel_name, metrics, summary, report, gpu, timings, mode,
security, seeds, kernels}` (`studio/kernelbox/python/kernelbox/ncu_run.py`).

**Section sets and the raw `.ncu-rep` are additive, and the default item is
unchanged by them.** The item may carry `profile` (one of
`NCU_PROFILE_MODES`: `metrics`, the default, plus `sol`, `kbox`, `basic`,
`detailed`, `full` and `roofline`), `sections`, `return_report`,
`report_max_bytes`, `report_compression`, `store_artifact` and `report_sink`.
`serve/profile_request.py:_profile_item_extras` is the one place that stamps
them, and it adds nothing when `/api/profile` is called without them. A mode
that collects `SourceCounters` also sets `return_report` with the volume sink,
so the serve can read the per-instruction page from the report
([NCU_SOURCE.md](NCU_SOURCE.md)).

**The clock frame and setup launches are additive too.** `clock_control:
"base"|"none"` selects NCU's `--clock-control`, and omitting it means `"base"`,
which pins the SM clock and makes per-cycle figures read low against an
unprofiled run. Every result of a run that happened carries `report.clock`
`{control, measure_clock, measured, ghz, source?|reason?}`, and
`measure_clock: true` collects the counters `ghz` comes from in the same run.
`setup: [{func_name, cubin?, grid?, block?, smem?, args?}]` runs unprofiled
preparation launches first, and `report.setup` is echoed on every result of a
run that happened, so a result without it comes from a worker that predates the
field. A result with `ok: false` from a payload that died before the measured
run has no `report` key at all, so read the frame only off an `ok` result.

`/api/profile` takes `clock_control`, `measure_clock` and `cache_control`
(`all`, ncu's default cold-cache frame, or `none`), validated by
`profile_request._validated_clock`. The request echoes as
`collect.clock_control` and `collect.measure_clock` (what was asked) and the
worker's `report.clock` rides through as `ncu.report.clock` (what was applied).
Never infer one from the other. The reply also carries `ncu.summary_header`,
the worker's one-line frame statement.

**The applied frame is on the stored record and in `compare_key`.**
`build_record` freezes `report.clock` onto the record
(`serve/profile_diff.py:clock_frame`) and puts the clock, `measure_clock` and
the cache frame into `compare_key`. Two profiles under different frames are
refused as incomparable (`clock_mismatch`, `cache_mismatch`) instead of diffing
as a win made of the clock moving. A record with no stated frame refuses with
`clock_frame_unknown` rather than being back-filled to `"base"`. A worker that
accepts `clock_control` and profiles at base anyway is refused at stage
`profile-echo` before anything is stored.

Two limits hold on the host side. `timeout` caps at 240 s, because the MCP
server awaits one profile dispatch for `max(gpu_task_timeout_s, 240 s * items)`,
and the 64-metric cap is on the combined list after `measure_clock` appends its
counters. The redeploy hint for a rejected field names only the capabilities
the request used (`profile_cubin_clock_controls`, `profile_cubin_sets`,
`profile_cubin_report`).

Two rules are not obvious from either side alone:

- **A section returns no numbers to the host.** `sections` fills the
  `.ncu-rep`, while `metrics` is what comes back as values, so a section-mode
  request sends both.
- **`report_sink: "volume"` keeps the report off the result leg.** It is the
  default whenever `capabilities.profile_cubin_report_sinks` lists it
  (`profile_request._default_report_sink`). The GPU container writes the
  report to the task-store volume (`ncu_capture.stage_report_to_volume`), the
  result's `report` block carries `{sink:"volume", report_id, stored_name,
  file_bytes, sha256}` and no data, and the MCP server files it as an artifact
  after checking its size and hash. The studio then pages it home with
  `artifact_read` (`serve/profile_reports.py:_fetch_volume_report`). `report.sink`
  is echoed on every result, and `profile_request._echo_refusal` refuses a
  result without it. The inline path keeps a 1.4 MB default `report_max_bytes`.

---

## §7 Worker redeploys: the backward-compatibility rules

Serve and worker deploy independently and are never swapped atomically. So
**worker changes must be backward compatible, with additive fields and
old-behaviour defaults, so that the old serve keeps working the instant the new
worker is live.** In the order a change is likely to bite:

1. **Additive request fields only.** An older worker ignores keys it does not
   know and returns `ok: true` on untransformed data, so a new request field
   against an old worker is silently a no-op, never an error.
2. **Because of rule 1, a new capability must carry a response echo, and the
   client must refuse when the echo is missing or different.** The input
   transform is the model: `inputs_transform` (one entry per input, `null` for
   untransformed) and `input_transform_schema`. `input_transform.py` owns the
   spec, the host-side application and the check, and
   `input_transform.verify_echo`'s docstring holds the matrix. "Not asked, but
   the echo carries a transform" is refused, because on the host-applied path
   it means the bytes were quantized twice. The echo lives at the top level of
   both verbs (`one_off_eval._transform_echo_fields`). On the sassrun, compare
   and trace path, which has no payload `inputs`, the host quantizes the seed
   bytes with `kerneltools.quantize` itself, so host- and worker-applied are
   the same transform byte for byte.
3. **Do not gate on a capability flag.** `server_status.capabilities`
   (`studio/kernelbox/python/kernelbox/mcp/tools/meta.py`) sits behind the
   client's probe cache, so a client can read a stale value straight across a
   redeploy. The per-result echo carries the weight, and the flag is a hint.
4. **Verb versions live in `kind`.** `run_cubin@1` and `run_cubin_result@1`,
   `ncu_profile@1` and `ncu_profile_result@1`, `run_harness@1`,
   `kernelbox/gpu_catalog@1`. A `@2` is a new verb, not an edit of `@1`.
5. **A tool can be registered locally and absent from the deployment.**
   `studio/kernelbox/tools/mcp_boundary_ack.json` is the checked allowlist of
   that skew (`kernelbox/mcp/selftest.py:classify_tool_parity`). A caller of
   such a tool can fail `mcp-tool` against a live, healthy boundary.
6. **The GPU catalog is a client-visible contract.** It drives arch resolution
   (§4), so removing a `gpu_type` or changing an `sm_arch` invalidates pinned
   cubins.
7. **A redeploy that changes execution changes results, not just an API.**
   Seed bytes are computed on the host (`mcp_seeds._seed_bytes`) so that results
   stay bit-comparable across runners. Anything worker-side that touches buffer
   contents must land in run provenance, or two runs of "the same" thing stop
   being comparable.

Additive capabilities that follow these rules:

- **Symbolic grid dimensions** (`run_cubin_grid_symbols`, whose list is
  `kerneltools.launch_limits.GRID_SYMBOLS`). No echo is needed, because an old
  worker either resolves the expression the same way or refuses the plan with
  a loud unknown-name error. On a non-Modal backend the served catalog carries
  the device's real SM count.
- **Kernel printf capture.** The worker's stdout goes into a bounded 64 KiB
  tail (`_worker_spawn._WorkerStdoutTail`, `KBOX_WORKER_STDOUT`), and every
  result from a capturing worker carries `logs: {stdout_tail,
  stdout_truncated?}`, which is the echo. Its absence maps to `stdout: null`,
  and the UI says "unavailable", never a fabricated empty capture.
- **Request-raisable readback.** `/api/sassrun` `args[i].read_back` (0 to
  65536 elements, clamped to the buffer) overrides the derived default
  (`KSCOPE_READBACK_ELEMS`). The summed readback of every captured buffer is
  budgeted by `abi.py:readback_total_bytes`, which reads a request's own budget
  first, then `KSCOPE_READBACK_TOTAL_BYTES`, then a default chosen by where the
  reply comes from. Explicit read-backs over it are refused in words before any
  GPU work, and derived defaults shrink uniformly.

---

## §8 Traps

**The result leg is the bounded one.** A spawned Modal call's output is
inlined only up to a few KiB, and anything larger would go to blob storage
that the hardened GPU evaluators may not use. So the GPU container keeps its
return value small: a result over `KBOX_RESULT_SPILL_BYTES` (6 KiB) is written
to the task-store volume and replaced by a short reference, which the MCP
server resolves, checks and deletes before anyone parses it
(`kernelbox.result_spill`). The request side keeps its own ceiling,
`mcp_item_build._MAX_ITEM_BYTES` (1900 KiB, `KBOX_MCP_MAX_ITEM_BYTES`), and the
trace keeps `mcp_trace._MAX_TRACE_RETURN_BYTES` (1.4 MB), both checked against
the exact `json.dumps` of the assembled item.

**Seeds are bytes-free where they can be.** Every sassrun buffer is still an
output with a seed, but the seed goes out in the cheapest form the worker can
apply (`mcp_item_build.SeedEncoder`): all zeros becomes `{"fill": "zeros"}`; a
pattern fill with no host-side transform becomes a recipe
`{"pattern", "elem", "count", "seed", "salt", "sha256"}` that the worker
expands with `kerneltools.seed_patterns` (the host uses the same module); real
data of at least 1 MiB (`KBOX_STAGE_MIN_BYTES`) is uploaded once by content
through `stage_blob` and named `{"file", "sha256"}`; and an item still over the
item ceiling promotes its largest inline seeds to staged files before it
refuses. The worker echoes one `{source, sha256}` per output under `seeds`, and
`mcp_result.check_seed_echo` refuses a result that was sent a recipe or a file
and came back without the matching echo. The capabilities
(`run_cubin_seed_patterns`, `run_cubin_seed_file`, `stage_blob`) are cached per
endpoint, so an old deployment gets inline bytes, never a doomed round trip.

**A cubin does not JIT, and arch acceptance is asymmetric** (§4). The rule has
two implementations on this side of the wire that must agree: `arch_accepts`
(`core/rsi_core/arches.py`, re-exported by `launch/gpu.py`) and
`webui/boundary.js` `archAccepts`, which sits between `ARCHSPELL` markers so a
test can run it against the Python over a cross-product of spellings. The
worker enforces the same rule: same major generation, forward only.

**The arch-specific bit is in the cubin, not in `e_flags`.** nvcc writes the
same SM number in `e_flags` for `sm_100`, `sm_100a` and `sm_100f`. The bit that
makes a build arch-specific is attribute `0x09` of the `.nv.compat` section
(1 in an `a` build, 0 in a plain or `f` one), and `cubin_arch` reads it, so an
`sm_100a` cubin is refused by name on `sm_103a` instead of failing at module
load after a dispatch.

**Spelling is not part of the rule.** Both sides canonicalize an arch name
before comparing it (`occupancy.canon_arch` and `boundary.js` `canonArch`), so
`SM103a`, `sm103a` and `SM_103A` are all `sm_103a`. A declared spelling is kept
wherever it is displayed. An unrecognised name canonicalizes to nothing and
never accepts, and `compute_*` is deliberately not folded in, since a virtual
PTX arch JITs rather than loads. `_validated_arch` canonicalizes a request
`arch` and then applies the fail-closed `^sm_[0-9]{2,3}[af]?$` shape check.
That gate is on the request path only, so an operator's `serve --arch` value
reaches nvcc unchanged. Both regexes spell digits `[0-9]`, not `\d`, because
Python's `\d` matches every Unicode digit and JavaScript's does not.

**The GPU catalog must outlive the process that fetched it.** `GET
/api/boundary` probes in the HTTP process, but every op runs in a spawned
worker whose module globals start empty. So `kbox_answers.cached_probe()` falls
back to a catalog on disk, at `$KBOX_MCP_CACHE_DIR/gpu-catalog.json` when that
variable is set, else `<$XDG_CACHE_HOME or ~/.cache>/kernelbox-mcp/gpu-catalog.json`.
Every successful probe writes it with mode 0600, keyed by the endpoint's keyed
digest (`endpoint_id`, `saved_endpoint.py`) and by the agent that fetched it,
because a catalog belongs to a deployment and its `selectable` flags to a tier.
It lives 24 hours, `KBOX_MCP_CATALOG_CACHE=0` turns it off, and a stale,
malformed or offline read degrades to "no catalog", never to a wrong pick.

**`precompile_kernels` is admin tier.** `rsi_core.mcp._ADMIN_TOOLS` holds
`profile_cubin`, `profile_cubin_batch` and `precompile_kernels`, so token
selection prefers an admin agent for them.

**Environment**, all optional on a set-up machine: `KBOX_MCP_URL`,
`KBOX_MCP_TOKEN`, `KBOX_MCP_TOKEN_FILE`, `KBOX_MCP_AGENT`,
`KBOX_MCP_BOUNDARIES` (the named-boundary registry file), `KBOX_MCP_BOUNDARY`
(select one name for the process), `KBOX_MCP_CONFIG_DIR`, `KBOX_MCP_DISCOVER`,
`KBOX_MCP_OFFLINE`, `KBOX_MCP_CALL_TIMEOUT_S` (unset, a GPU dispatch waits the
server's `gpu_task_timeout_s` plus 120 s; `kbox_batch._gpu_wait_s`),
`KBOX_MCP_RETRIES` (cold-start transients only) and `KBOX_MCP_MAX_ITEM_BYTES`.
