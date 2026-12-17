# KernelBox MCP architecture

The KernelBox MCP server is the execution boundary for kernels that run on a
GPU somewhere else: KernelScope, agents and scripts send it pre-built cubins
or CUDA source plus a declarative launch plan, and it compiles, queues, runs,
profiles and returns bytes. This page describes its parts, how a request
flows, where it can be deployed and what each part is trusted with. The
per-tool reference is `kbox_help(<tool>)` on the server and
[MCP_TOOLS.md](MCP_TOOLS.md), and operating it is described in
[docs/MCP_OPERATOR_REFERENCE.md](docs/MCP_OPERATOR_REFERENCE.md). To install it, see
[docs/kernelbox.md](../../docs/kernelbox.md) for Modal and
[docs/local.md](../../docs/local.md#use-the-local-cli-and-mcp-server) for your own GPU.

## 1. Parts

```
 agent / KernelScope / script
        │  MCP: stdio, or streamable-http (Bearer token)
        ▼
 ┌─────────────── MCP server (kernelbox.mcp) ────────────────┐
 │ auth ─ rate limits ─ GPU queue + lease ─ tools/<family>    │
 │ ServerState: settings, stores, tracker, batch jobs         │
 └────────────┬──────────────────────────────┬───────────────┘
              │ kernelbox.backends           │ CPU NVRTC (precompile,
              ▼                              ▼  disassemble)
     LocalGPU: C worker daemon       ModalGPU: OneOffGpuEvaluator,
     on this host's GPU              TrustedGpu, HarnessGpuEvaluator
```

- **The server package** `python/kernelbox/mcp/`. `app.create_app` builds one
  `ServerState` (settings, rate limiters, the GPU queue and lease, the
  submission tracker, stores and caches, the persistence writer, async batch
  jobs) and registers every tool with it bound; a tool is a plain function
  `f(st, ...)` and `st` never appears in its input schema. `settings.py` is
  the one table of knobs, read once at start-up; only it and `auth.py` read
  the environment. `cli.py` is `kbox mcp`; `modal.py` is the same server as a
  Modal ASGI app.
- **Tools**, one module per family under `mcp/tools/` (build, meta, gpu, run,
  batch, profile, sass, artifacts, blobs, compileiq). `tools/registry.py`
  `ORDER` is the order tools/list advertises; a new tool goes last. A tool's
  first docstring paragraph is its description and the rest is its
  `kbox_help` long form; concept topics are `mcp/help/*.md`.
- **Backends** (`kernelbox.backends`). `LocalGPU` runs items on this host's
  GPU through the C worker daemon (a private per-run process over a Unix
  socket, with a reserve of pre-spawned clean workers, `KBOX_LOCAL_WORKER_RESERVE`).
  `ModalGPU` sends them to a Modal GPU class. Both implement
  `run_cubin_batch(items, posture=...)`.
- **Modal classes** (`modal_sandbox.py`):
  - `OneOffGpuEvaluator`: `run_cubin@1` and `ncu_profile@1` payloads in a
    single-use, network-blocked container with Modal access restricted. It
    receives JSON and cubins only; no user Python runs there.
  - `TrustedGpu`: the same two methods in a warm container with a reserve of
    clean workers (each call still gets a fresh single-use worker). Only
    agents the server authorises (`KBOX_TRUSTED_POSTURE_AGENTS`, and the page
    link's own agent, `mcp/tools/run.py` `trusted_posture_granted`) reach it,
    never a studio's shared token: the server refuses to start with an id on
    both that list and `KBOX_MCP_STUDIO_AGENTS`.
  - `HarnessGpuEvaluator`: `run_harness@1`, the one class that runs posted
    Python (an iterate-style test file), in a fresh single-use,
    network-blocked, access-restricted container discarded after one batch.
  - `CpuNvrtcCompiler` / `CpuNvrtcBatchCompiler`: CPU NVRTC for
    `precompile_kernels` and `disassemble_kernel`, feeding the shared cubin
    cache (`kbox-cubin-cache`, swept by `cubin_cache_sweep`).
- **Stores.** The task store (`--task-store`, on Modal the `kbox-task-store`
  volume) holds `staging/` (content-addressed uploads, one directory per
  client, `staging/own-<tag>/`), `returns/` (large
  read-backs and spilled results), `artifacts/` and `ncu_reports/`. Rate
  limits and the tracker persist to SQLite locally or Modal Dicts
  (`kbox-mcp-rate-limiter`, `kbox-mcp-tracker`). Async batch jobs live in
  memory only. A local server makes its task store and artifact store 0700 at
  start (a folder of its own with a looser mode is set back to 0700, and the
  log says so), and keeps its SQLite file 0600 in a folder it makes 0700. It
  refuses to start with a store folder that is a symbolic link (name the real
  path: a systemd `DynamicUser=` state folder under `/var/lib/private`, for
  one), that another user owns or could have written into, that sits in a
  parent that a user other than root owns or that others can write without the
  sticky bit, or that it
  cannot make 0700 (a filesystem that ignores modes). `returns/` and
  `ncu_reports/` are the task store's only where the worker's file root,
  `KBOX_ONE_OFF_FILE_ROOT`, is the task store.

## 2. A request's path

1. **Auth.** The Bearer token names the agent, its tier (`admin` /
   `standard`) and its actor class (`human` / `llm`). stdio ignores tokens:
   every call runs as agent `anonymous` at standard tier. A server on a
   network transport refuses to start without a token
   ([MCP_AUTH.md](MCP_AUTH.md#how-tokens-are-loaded)).
2. **Validation.** Arguments are normalised and checked before anything is
   queued (`mcp/validate.py`); a bad request refuses in words, never by
   guessing. Admin-only tools call `auth._require_admin()`.
3. **Rate limit.** GPU tools draw the per-agent GPU bucket; `stage_blob`,
   `fetch_blob`, `promote_blob` and `share_blob` draw a separate storage bucket.
4. **Admission.** The GPU queue (`mcp/gpu_queue.py`, driven by `mcp/sched.py`) bounds concurrency, total
   depth and per-agent depth. With the priority scheduler on
   (`KBOX_MCP_PRIORITY_SCHED`), `human` work dispatches before `llm` work,
   and on the local backend a background batch yields its slot between items
   or is preempted mid-item for a waiting human
   ([docs/KBOX_PREEMPTION.md](docs/KBOX_PREEMPTION.md)).
5. **Lease.** On a local GPU shared with a trainer, the cooperative lease
   (`KBOX_GPU_LEASE`) drains the co-tenant before each run. Behind a cuda-queue
   broker (`KBOX_GPU_BROKER`), KernelBox takes turns with its peers instead, and
   hands over only between two items (`mcp/gpu_broker.py`).
6. **Dispatch.** The backend runs the batch: `LocalGPU` in-process through
   the worker, `ModalGPU` through `_gpu_client.run_batch_on_modal_gpu` to the
   posture's class. Items of one batch run serially on one worker; a local
   batch may use one grouped session (one CUDA context) for state-equivalent
   items.
7. **Return.** Outputs come back inline up to the transport ceilings, or as
   `returns/` references paged home with `fetch_blob`. A Modal GPU batch
   whose result strings pass its call's inline budget (about 1.9 MiB for the
   router's SYNC calls, 7,600 bytes for a spawned call) spills them to the
   volume, from every GPU class, since none can upload a large return to
   Modal's blob storage, and the server resolves them
   (`kernelbox/result_spill.py`).
   `run_harness` spills instead to a fresh `modal.Volume.ephemeral()` the
   server creates for each dispatch, mounts on that one container and reads
   back through the volume API; it is gone when the dispatch ends.
   `run_cubin_batch` envelopes carry a server-side time split
   (`handler_duration_s`, `worker_s`, `server_s`, `backend_s`, `handoff_s`,
   `clock_sample_s`, `seed_memo_s`, `batch_glue_s`), defined in
   [docs/BATCH_ENVELOPE_TIMING.md](docs/BATCH_ENVELOPE_TIMING.md). A Modal
   router also writes each GPU operation's seconds to its cost log, the Volume
   `kbox-usage`, which `python -m kernelbox.usage` prints in USD
   ([docs/USAGE_LOG.md](docs/USAGE_LOG.md)).

`submit_cubin_batch` runs the same dispatch as a background task and adds
visible state (`queued`, `admitted`, `on_modal`, `running`, `collecting`,
`finished`, `failed`, `cancelled`) that `batch_status` reports while the call
is in flight. `finished` means the dispatch ended, not that the items passed:
a finished job's status adds `items_ok`, `items_failed`, `items_total`,
`all_failed` and a one-line `outcome`, read from the stored result. CompileIQ campaigns (`compileiq_*`,
[docs/COMPILEIQ.md](docs/COMPILEIQ.md)) drive their GPU trials through the
same `run_cubin_batch` admission at background priority.

## 3. Deployments

| Deployment | How | GPU | Used for |
|---|---|---|---|
| Local stdio | `kbox mcp` spawned by the client | this host (`--gpu-backend local`) | one developer or agent on a GPU box |
| Local HTTP service | `kbox mcp --transport streamable-http --stateless-json --host 127.0.0.1 --gpu-backend local --tokens-file FILE --task-store DIR`, run by systemd or started by `uv run local.py --gpu` ([docs/local.md](../../docs/local.md)) | this host | the shared GPU box that KernelScope serves and agents queue on |
| Mode C | `kbox mcp --mode-c` on a laptop | Modal | a machine without CUDA |
| Modal-hosted | `uv run deploy.py --kernelbox-only` for users, `python -m kernelbox.deploy deploy --env <env>` for developers (the function `mcp_server` in `kernelbox/mcp/modal.py`) | Modal | a hosted server with no operator host |

- **Local HTTP.** Give it a tokens file (it refuses to start without a
  token), bind to loopback and put an authenticated proxy in front of
  it, because the server's own `--allowed-paths` does not make an
  open port safe. `--stateless-json` mirrors the Modal transport. The
  cooperative lease and the background-batch preemption exist for this
  deployment.
- **Mode C.** A local server whose GPU work runs on Modal, with local stores
  under `~/.cache/kernelbox/mcp` and a local admin token minted when none is
  configured ([docs/MCP_OPERATOR_REFERENCE.md](docs/MCP_OPERATOR_REFERENCE.md) §5.4).
- **Modal-hosted.** One ASGI container (`max_containers=1`,
  `@modal.concurrent(max_inputs=100)`, 0.125 CPU / 2 GiB, or 2 CPU / 4 GiB
  with CompileIQ), always on by default (`KBOX_MCP_MIN_CONTAINERS=1`), because at
  scale-to-zero every idle gap cold-started the router and lost its
  in-memory state. FastMCP runs stateless (`stateless_http=True`,
  JSON responses) because Modal gives no container affinity; long-lived
  stream GETs are refused unless `KBOX_MCP_ALLOW_STREAM_GET`. Tokens come
  only from the `kbox-mcp-tokens` Secret, and the function does not start
  without it. The GPU classes are not kept warm by default (idle GPU time is
  billed); a caller opts a pool in with `gpu_warm` or a per-request
  `keep_warm_s`.
- **Deploying by hand.** A developer deploys with
  `python -m kernelbox.deploy deploy --env <env>`, which needs the environment named (never
  Modal's default, and `main` only with `--env main`) and a clean checkout unless
  `--allow-dirty` is given. Never use `modal deploy kernelbox.modal_sandbox`, because that imports
  the module both as `__main__` and under its package name and deploys only half the app
  (`deploy.py` checks the full set of functions). From a worktree, prefix
  `PYTHONPATH=python:../kerneltools/python`, or the image mounts whichever checkout the venv's
  editable install points at.
- **Placement.** GPU classes and the MCP container are placed independently
  (`KBOX_MODAL_GPU_REGION`, `KBOX_MCP_REGION`; automatic by default). Pin
  both to one region only when co-location measurably helps: Modal's control
  plane is in us-east, and control-plane calls from a distant region pay the
  round trip.

### Why one Modal container

The server keeps state that cannot be split: the rate-limiter windows, the
tracker, async batch jobs, and volume writes that a sibling would not see
until it reloaded. `max_containers=1` still allows scale-to-zero; the
100-way `@modal.concurrent` gives the concurrency. A deploy briefly overlaps
the old and new container (about 60 s), and during that window route state is
split. Relaxing the pin means moving the rate limiter and tracker fully behind
shared storage and making batch jobs durable; nothing has needed it yet.

## 4. Trust

```
 full trust ─────────────────────────────────────────────── untrusted input
 MCP server process          GPU classes (JSON + cubins)     HarnessGpuEvaluator
 (auth, queue, stores;       OneOffGpuEvaluator: hardened    (posted Python, one
  never imports torch or     TrustedGpu: warm, no network,   use, no network, no
  execs user code)           authorised agents only          Modal access)
```

"Hardened" means `block_network=True` and `restrict_modal_access=True`: the
container reaches neither the network nor Modal's API. `TrustedGpu`, the one
warm class, has `block_network` alone, so it keeps Modal's API but, like the
hardened classes, spills a reply past its call's inline budget to the task store
([docs/HARNESS_SECURITY.md](docs/HARNESS_SECURITY.md#the-warm-trusted-class)).

- The server never executes user code. CUDA source is compiled by NVRTC
  (in the CPU compiler containers, or in the GPU worker for its own arch),
  and launch plans are declarative JSON evaluated by the worker.
- `OneOffGpuEvaluator` receives only structured JSON and cubins. The only
  class that runs posted Python is `HarnessGpuEvaluator`, and the two
  postures are separate classes so the promise of the first cannot blur.
- `TrustedGpu` is a latency trade, not a trust grant to the caller: a
  request never asserts its own posture; the server decides from
  `KBOX_TRUSTED_POSTURE_AGENTS`, which the page link's own agent joins
  (`mcp/tools/run.py` `trusted_posture_granted`), and each call still gets a
  fresh worker.
  An id on `KBOX_MCP_STUDIO_AGENTS`, a studio's token, which carries other
  people's work, never gets that lane: the server refuses to start with one
  on both lists, and a call from one is never trusted even where a Modal
  tokens Secret lists it on both. Nothing checks other tokens that carry
  several people's work, so keep those off the list too.
- A run item carries no environment: there is no `env` key, so a caller
  cannot set any variable in the GPU container.
- Hardened containers cannot upload blobs (a bare `401`), and `TrustedGpu`'s
  `block_network` stops its upload too, which is why results spill to the
  volume; staged inputs are content-addressed and
  sha-verified, and `fetch_blob` reads only `staging/` and `returns/`.
  A run reads only `staging/`; `promote_blob` copies a `returns/` blob
  there on the server (sha-verified, the `returns/` file untouched), and
  the submit-time check (`one_off_eval.check_staged_path`) refuses any
  other path before the queue.
- Staged blobs are each client's own (`staging_owner.py`). A
  client still names one `staging/blob-<sha256>.bin`, but the blob lives in
  `staging/own-<tag>/`, where the tag is a hash of its client key (the
  token's agent, and its `X-Kbox-Client` sub-client when the token keeps
  sub-clients apart). `stage_blob`, `stage_blob_status`, `fetch_blob` and
  `promote_blob` resolve every staged name there, and
  `ephemeral_stores.check` moves each staged path of a validated run item
  there before dispatch and refuses a path into another client's directory.
  So another token's upload of the same content is never found, read or
  told of, and a partial upload is per client too. The sub-clients of one
  token are kept apart only as the token's other stores keep them: the
  header is the token holder's to choose, so whoever holds the token can
  name any of its sub-clients, and a request without it has the token's
  bare directory. An operator's file at the top of `staging/` under another
  name keeps its name.
- A staged blob is handed to another client by `share_blob`, which copies
  it to `staging/share-<nonce>/blob-<sha256>.bin`. The nonce is 128 bits of
  an HMAC of the store's secret, the client key and the sha256
  (`staging_owner.share_dir`), so it is stable, not random: the owner gets
  the same path back each time it shares that blob, and the copy is renewed
  rather than made again. That path is its own capability, as a `returns/`
  name's nonce is: anyone it is given to can run on it or fetch it, and
  nobody finds it without it. It cannot be revoked while the owner keeps
  sharing the blob, and goes when it ages out of the staging cache like any
  blob. KernelScope's cubin refs and exported items hand what a serve
  staged to an agent this way.
- Eviction (`tools/blobs.py`). The whole store holds `KBOX_STAGING_MAX_BYTES`
  (2 GiB): past it the sweep removes the store's least recently used blobs,
  whichever client's, and shared copies count with them under no client's
  cap, so one client's staging can evict another's. A blob also goes
  `KBOX_STAGING_TTL_S` (7 days) after its last use. No eviction takes a blob
  that a queued or running job names: each run, batch, submitted batch and
  profile holds the staged paths it names from its dispatch to its end, and a
  CompileIQ campaign from its start to its end, between trials too
  (`blobs.hold`). The holds live in the router's memory, as the batch jobs
  do, and every eviction runs in the router, which on Modal is one container.
  When held blobs keep the store over its limit, it stays over until those
  jobs end and the next sweep after them; no job is refused for it. A deploy's
  overlap of two routers (about 60 s) is the one gap: the new router does not
  know the old one's jobs.
- An artifact (`_artifact_seed.py`) is a weight staged once as shards of up
  to 256 MiB plus a manifest naming them (`rsi_core.run_cubin_schema`
  `kbox-artifact@1`); its handle is the manifest's sha256, which KernelScope's
  `put_artifact` op gives. A run's `outputs[].seed = {artifact: <handle>,
  elem?}` binds it: `ephemeral_stores` moves the handle into the caller's own
  directory, so another client's handle is never found. That field is the
  only one a worker reads an artifact from: an `artifact` in an expected or a
  profile's buffer is refused by name, on the router and on the worker. The
  GPU container's reload reads that field's manifest to learn its shards
  (`_modal_committer._reload_refs`), and no other field's; the worker holds
  the manifest's element type to the buffer's (the seed's `elem`, else the
  output spec's) and checks each shard's sha256 before it fills the buffer,
  zero-padded past them. A manifest lists each shard once, so a bind reads no
  more than is staged. A storeless server and a person-tier token refuse the
  field.
- A blob is an artifact's when a manifest in its own client directory names
  it. An artifact is evicted whole, the manifest first and then each shard no
  other manifest names, never in part, and it has two bounds of its own: one
  client's artifacts hold at most `KBOX_STAGING_OWNER_MAX_BYTES` (1 GiB, the
  personal retention size), past which a publish removes that client's least
  recently used artifacts, never another client's
  (`blobs._fit_owner_artifacts`), and an artifact goes
  `KBOX_STAGING_ARTIFACT_TTL_S` (72 h) after its last use. A run that binds
  it is a use: its dispatch renews the manifest's and the shards' age
  (`blobs.renew`). Every other staged blob keeps the plain store's rules
  above.

## 5. Checking a deployment

```
kbox mcp --selftest --selftest-url <url>   # no GPU time: tokens, auth
                                            # negative controls, handshake,
                                            # tool parity, tiers by observation
call kbox_orient    → tools at your tier, GPUs, limits, vocabularies
call server_status  → code_version, stale_code, config, capabilities
call gpu_catalog    → the GPU types this caller may select
call run_cubin ...  → one small kernel end to end
```

`server_status().capabilities` is the answer to "is this tool live here";
branch on it, not on a doc. A client should also check that a result echoes
the feature it asked for (for example a `repeat` count), because an older
worker may ignore a field it does not know.

## 6. Related docs

- [docs/MCP_OPERATOR_REFERENCE.md](docs/MCP_OPERATOR_REFERENCE.md): flags,
  tiers, transport limits, recipes, the GPU lease, failure modes.
- [MCP_AUTH.md](MCP_AUTH.md): token formats, tiers, rotation.
- [ENV_VARS.md](ENV_VARS.md): every variable, with the server table built
  from `settings.py`.
- [docs/KBOX_SCHEDULER_INTERNALS.md](docs/KBOX_SCHEDULER_INTERNALS.md): the
  priority scheduler's design and mechanics.
- [docs/KBOX_MODAL_TOPOLOGY.md](docs/KBOX_MODAL_TOPOLOGY.md): the Modal
  classes, regions and the trusted and untrusted posture lanes.
- [docs/HARNESS_SECURITY.md](docs/HARNESS_SECURITY.md): the `run_harness` sandbox and the warm
  trusted class.
- [docs/USAGE_LOG.md](docs/USAGE_LOG.md): the Modal cost log.
