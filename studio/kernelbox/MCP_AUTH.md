# KernelBox MCP authentication

A KernelBox MCP server on a network transport uses **static Bearer tokens** with three tiers:
`admin`, `standard` and `person`. There is no OAuth flow, no database and no session state. Tokens
are loaded once when the server starts (on Modal, from a Modal Secret) and checked on every request.

This page covers how tokens are resolved, how to add and rotate them, what each tier can do, how
several clients share one token, and how to point an MCP client at the server. A user who installed
KernelBox with `uv run deploy.py --kernelbox-only` gets their tokens from the installer
([docs/kernelbox.md](../../docs/kernelbox.md)) and does not need most of this page.

## Tier model

| Tier       | Can do |
|------------|--------|
| `person`   | One serve's token for many people, each a sub-client of its own ([below](#a-person-token-tier-person)): compile, run and profile, and read or cancel only its own sub-client's jobs. No artifact, blob or CompileIQ tool |
| `standard` | Run and read tools: `run_cubin`, `run_cubin_batch`, `submit_cubin_batch` and the `batch_*` tools, `run_harness`, `profile_cubin` and `profile_cubin_batch`, `gpu_catalog`, `gpu_queue`, `server_status`, `kbox_help`, `kbox_orient`, the SASS tools, artifacts and staged blobs (its own artifacts only) |
| `admin`    | Everything `standard` can do, plus `precompile_kernels`, `disassemble_kernel` on the Modal backend (a local-GPU server runs it on its own host at any tier, unless it is a network server whose include jail is off, see below), limits above a standard caller's (a profile's dispatch budget among them), and access to other agents' artifacts |

Nsight Compute profiling is open to every tier, on the Modal backend and on a local-GPU server,
except on a local server whose `ncu` runs as root through sudo (`KBOX_NCU_SUDO=1`). There the worker
that reads the caller's cubin runs as root too, so profiling stays admin-only.

With the include jail off (`KBOX_NVRTC_INCLUDE_JAIL=off`), a local server on a network transport
compiles a `kernel_source` string in its own process, where an `#include` can read any file of the
server's Unix user, its tokens file among them. Nothing a call carries tells the owner's agents
from other people's work, so such a server accepts a source string (`kernel_source` in the run
tools, `kernel_source` and `baseline_source` in `disassemble_kernel`) from no caller, whatever its
tier, and refuses it before any compile. `capabilities.disassemble_kernel` is false there. Send a
built cubin instead, or turn the jail back on. A stdio server and a Modal router are not affected.

`server_status.capabilities` reports, per caller, which admin-gated tools the caller's tier can
reach, and `server_status` echoes `your_tier` and `your_class` so that a client can check them.

The gate is enforced in `python/kernelbox/mcp/auth.py`:

- `_require_admin()` guards the admin-only tools.
- `ephemeral_stores.refuse_tool()` refuses the tools a person token may not call, before the tool
  runs (`app._bind`).
- The `_agent_tier_var` and `agent_id_var` ContextVars are set per request by the ASGI middleware.
- Artifacts and async batch jobs are isolated per agent, and narrowed per sub-client for a
  `subclients` token ([below](#sub-clients-subclients-true)).

## How tokens are loaded

`_load_tokens()` checks the primary sources in this order and uses the first that resolves:

1. The `--tokens-file <path>` flag, a JSON file in either format below. The file must be a regular
   file, not a symbolic link, owned by the user the server runs as and readable by nobody else
   (mode 0600 or stricter), or the server refuses to start.
2. The single admin token that `--mode-c` generates for itself when no other source is set. It goes
   to a 0600 file in the client config folder, never to the command line or a log.
3. The `KBOX_MCP_TOKENS_JSON` environment variable, a JSON blob with mixed tiers. This is what the
   Modal deployment uses.
4. The `KBOX_MCP_TOKENS` environment variable, comma-separated `token:agent_id` pairs, all of
   standard tier.
5. The `KBOX_MCP_TOKEN` environment variable, a single token of admin tier.

The command line takes no token itself, because a token there shows in every process listing.
`kbox mcp --token` is refused by name, in both the `--token VALUE` and the `--token=VALUE`
spelling, without echoing the value, and the refusal points at `--tokens-file`.

`KBOX_MCP_EXTRA_TOKENS_JSON` is then merged into the token map loaded from the environment. It
lets an operator add a token, such as a local validator's admin token, to the Modal Secret without
reading or rewriting the primary `KBOX_MCP_TOKENS_JSON` value.

If no source resolves, a server on a network transport (`sse` or `streamable-http`) refuses to
start, on any address, loopback included. Without a token every caller that reaches the port,
another user of the same host included, would be the one agent `anonymous`, which may read and
cancel every other caller's jobs. `kbox mcp --generate-token` prints a new token for a tokens file,
and `--mode-c` makes and keeps one for itself. A stdio server needs none, because its one caller is
the process that started it, and a page-only server (`KBOX_PAGE_ONLY`) loads none, because it
serves no MCP. The Modal deploy attaches the `kbox-mcp-tokens` Secret to the `mcp_server` function,
so Modal refuses to start the container without it.

### Token loading fails loudly

The server tells an unconfigured source from a misconfigured one. A source that is present but
yields no valid token stops the start with exit code 1 instead of starting without tokens:

- Empty or whitespace-only tokens and malformed agent ids are dropped at every source, with a
  warning for each dropped entry.
- A configured source whose entries are all invalid, including JSON of the wrong shape (a
  top-level list or scalar, or an `"agents"` value that is not an object) and a whitespace-only
  `KBOX_MCP_TOKENS`, stops the start (`SystemExit(1)`) with a message that names the source.
- A set but empty `KBOX_MCP_TOKEN`, or an empty single admin token in the server's settings, also
  stops the start instead of falling through to the next source.
- A `"tier"` the server does not know (a typo such as `"Admn"`) warns and becomes `standard`,
  except on a server without stores (`--storeless`), where it becomes the lowest tier, `person`,
  because there `standard` is more than a person may do and a person must name its own sub-client.

Only sources that are really unset fall through, and an empty JSON object (`{}` or
`{"agents": {}}`) counts as unconfigured. If a container exits with 1 at start, look in its log for
the messages `has no usable token`, `is set but empty` or `single admin token is empty`, and for a
tokens file that is too open, a symbolic link or owned by another user.

### JSON formats

The simple format gives every token the standard tier:

```json
{
  "sk-kbox-xxxxxxxxxxxx": "alice",
  "sk-kbox-yyyyyyyyyyyy": "bob"
}
```

The full format sets a tier per agent. Use it for any deployment with roles:

```json
{
  "agents": {
    "alice": {"token": "sk-kbox-xxxxxxxxxxxx", "tier": "admin"},
    "bob":   {"token": "sk-kbox-yyyyyyyyyyyy", "tier": "standard"}
  }
}
```

A full-format entry takes these optional fields:

| Field | Values | Default | What it decides |
|---|---|---|---|
| `class` | `human`, `llm` | `KBOX_MCP_DEFAULT_CLASS` (`human`) | The priority scheduler's class: `human` work goes first, and `llm` work is background ([MCP_QUEUE.md](docs/MCP_QUEUE.md#queue-policy)). A request can lower its own class (`priority: "background"`), never raise it. |
| `subclients` | `true`, `false` | `false` | Whether a request may name a sub-client with the `X-Kbox-Client` header ([below](#sub-clients-subclients-true)). Only an explicit `true` turns it on. |
| `fair` | `true`, `false` | `false` | Whether the token's sub-clients take weighted turns ([below](#fair-turns-fair-true)). It needs `"subclients": true` and means nothing without it. |
| `person_credentials` | `true`, `false` | `false` | On a `person` token with `"subclients": true` only: the token itself may call only `server_status` and `session_end`, and each person sends a credential of their own ([below](#a-persons-own-credential)). |

### Sub-clients (`"subclients": true`)

Every agent on a host usually reaches the server through one token, and the server then sees one
agent. The fair share round-robins between agent ids, so those agents would queue first come,
first served among themselves, share one rate bucket, and see all their rows flagged as `mine` in
`gpu_queue`. A token with `"subclients": true` fixes that. Each request may send
`X-Kbox-Client: <id>`, and the server then keys five things by `<agent_id>/<id>` instead of
`<agent_id>`:

- The fair-share key of the priority scheduler, so two sub-clients of one token alternate under
  contention instead of queueing in arrival order. The round-robin goes token by token first and
  then sub-client by sub-client, so a token's sessions share one turn against other tokens.
- The rate-limit buckets (GPU and storage), one per sub-client.
- Ownership. `gpu_queue` flags only the sub-client's own rows as `mine` (and names their
  `client`), and `batch_status`, `batch_result` and `batch_cancel` refuse another sub-client's job
  of the same token, as the `compileiq_*` tools refuse its campaigns.
- The CompileIQ campaign slot. One campaign runs per sub-client, and a second start queues behind
  it ([docs/COMPILEIQ.md](docs/COMPILEIQ.md)).
- The staging directory ([MCP_ARCHITECTURE.md](MCP_ARCHITECTURE.md#4-trust)). A blob a sub-client
  stages is found only under its own key. Unlike a job, a blob staged with no sub-client is not
  reachable from a sub-client, nor the other way round, and `share_blob` hands one on.

The sub-client id is a key, never a credential. Tier and class always come from the token, so no
header value can raise either, and a sub-client id only narrows what the token may do. The token
without a header still reaches all of its jobs, and a job made without a sub-client stays reachable
from every sub-client. The narrowing holds for an admin token too, so one agent session cannot
cancel another's batch by a stale id, while an admin's rights over other tokens' jobs are unchanged.
Within one token it is a guard against accidents, not a wall, because every holder of the token can
name any sub-client id. That is why a person token's people can each carry a credential of their
own instead ([below](#a-persons-own-credential)). The `/` separator is outside the agent-id rule,
so a sub-client can never be keyed as another token's agent.

The per-agent GPU cap (`KBOX_MCP_GPU_PER_AGENT_CAP`, which admin tokens skip and
[a studio's token](#a-studios-token-kbox_mcp_studio_agents) replaces with its own) and the
per-agent batch cap (`KBOX_MCP_BATCH_PER_AGENT_CAP`, 8 unfinished `submit_cubin_batch` jobs) stay
on the token, so all of its sessions share them. Only a [person token](#a-person-token-tier-person)'s
sub-clients also have a share of their own inside them.

Limits:

- An id must match the agent-id rule (`[A-Za-z0-9_.@-]{1,64}`).
- At most 64 distinct ids per token are tracked as live at once (`KBOX_MCP_SUBCLIENT_MAX`), and an
  id unseen for an hour stops being live. At the cap a new id takes the place of the least recently
  seen one, which loses nothing, because the table only feeds a log line and never decides who gets
  in.
- An invalid id, or the token's own agent id, is keyed as the token itself and the request goes on.
  The server logs an invalid id as a warning, and a full table as info, at most once a minute each.
- All of a subclients token's requests, with or without the header, also draw a token-wide bucket
  of 10 times the per-client rate and burst, so minting ids buys at most ten clients' worth of
  requests.
- The rate limiter prunes buckets that have been unused for burst / rate seconds once its table
  holds at least 1,024 buckets and twice what the last prune kept, so a flood of fresh ids costs it
  at most two bucket visits per id. A prune of 8,192 buckets holds the lock for about 0.5 ms.

Without the header nothing changes, and a token without `subclients` ignores the header. Every key
hangs off the agent id, so two tokens configured with the same agent id are one principal and share
its jobs, buckets and token-wide cap. `KBOX_MCP_HUMAN_RATE_LIMIT_EXEMPT` exempts a `human`-class
token from every bucket, the token-wide one included.

`server_status` echoes `your_client` (the sub-client id in force, or null) and `your_client_state`
(`used`; `ignored`, when the token has no sub-clients; `invalid`; or `self`) whenever the request
sent the header. `rsi_core.mcp` sends the header on every request, and so does `kbox compileiq`.
The id is `KBOX_MCP_CLIENT_ID` if it is set, else `s-` followed by a short hash of
`CLAUDE_CODE_SESSION_ID` (the raw value is never sent), else `<hostname>-<ppid>`, and it stays fixed
for the life of the process. `kbox doctor --agent` prints the id and what the server made of it.

### Fair turns (`"fair": true`)

A serve that sends each of its users as a sub-client of its one token wants those users to take
fair turns, with an admin's turn weighing more. On a token with `"fair": true` and
`"subclients": true`, under the priority scheduler (`KBOX_MCP_PRIORITY_SCHED=1`), three things
change for that token's jobs:

- The token's sub-clients take turns by weighted stride (`rsi_core.fairq.pick`) instead of plain
  round-robin. A sub-client that has waited 10 s since its last turn goes first. Otherwise the next
  turn goes to the sub-client whose weighted turns are furthest behind the others' since the group's
  queue was last empty, and ties go to the one served least recently. Between tokens there is still
  one turn per token.
- A request's weight comes from the `X-Kbox-Client-Weight` header, a whole number from 1 to 100.
  The server honours it only on a sub-client request of a fair token of `admin` tier, so a user's
  own token cannot claim more turns. Any other request, and a missing, malformed or out-of-range
  value, weighs 1. KernelScope's serve sends 3 for an admin's work and 1 for everyone else's.
- `priority: "background"` moves the request into the `llm` class, as on any token, so a user's
  agent waits behind every person's work. On the local backend its `run_cubin_batch` runs in chunks
  that hand the GPU to a person who arrives, so a person's run starts within about one chunk
  (`KBOX_MCP_SCHED_BG_CHUNK_S`, 0.25 s). Other agent calls, such as a profile, are not chunked, so a
  person can wait for one of them. Inside the `llm` class the token's sub-clients still take
  weighted turns.

A batch that yielded or was preempted keeps its place ahead of fresh work, as on every token, and
is not charged a turn. A token without `fair` behaves as before. With `KBOX_MCP_LLM_MIN_SHARE` at
its default of 0, an `llm` request waits behind all of the fair token's interactive work, so a
server with a fair token should give the `llm` class a share, such as 0.25, so that agents keep a
quarter of the GPU time.

### The agents token

Agents need a token of their own. It should have class `llm`, so that a call that forgets
`priority: "background"` still runs behind the humans, and sub-clients, so that each agent session
gets its own fair share and rate bucket. The recommended entry, shared by every agent on one host,
is:

```json
{"agents": {
  "box-agents": {"token": "sk-kbox-...", "tier": "admin", "class": "llm",
                 "subclients": true}
}}
```

A human's own token (a KernelScope serve's, for example) stays `human` without sub-clients.
`kbox doctor --agent` warns when an agent's server answers `your_class != llm`.

On a self-hosted server, run KernelBox as a dedicated unprivileged user that owns nothing else,
never as root, so that a kernel that escaped its worker reaches only that user's files. Keep its
tokens file at mode 600 and its stores in that user's home. The worker's file root
(`KBOX_ONE_OFF_FILE_ROOT`) and the Nsight Compute report folder (`KBOX_NCU_REPORT_DIR`) default
under `/var/kbox-task-store`, so point them into the task store, because the server refuses a store
folder another user owns. The server reads its tokens only at start, so a new token needs a
restart.

### A studio's token (`KBOX_MCP_STUDIO_AGENTS`)

A hosted studio's KernelScope serve reaches KernelBox through one token for all its users, the
owner and every agent. List its agent id in `KBOX_MCP_STUDIO_AGENTS`, keep it standard tier, and
keep it off `KBOX_TRUSTED_POSTURE_AGENTS`. The token carries every user's work, and the trusted
lane's warm containers also run the owner's own agents and stay up between callers, so an id on
`KBOX_MCP_STUDIO_AGENTS` never gets that lane. KernelBox refuses to start, and a Modal deploy
refuses to deploy, with an agent id on both lists, and the refusal names the id to remove from
`KBOX_TRUSTED_POSTURE_AGENTS`. A Modal router whose tokens Secret lists one on both anyway starts,
says so in its log, gives that id the single-use lane all the same, and counts such ids in
`server_status.boot.trusted_studio_overlap`. The check covers only ids on `KBOX_MCP_STUDIO_AGENTS`.
Any other token that carries several people's work belongs off the trusted list too, and nothing
checks that.

The studio's runs take the single-use lane, a fresh container for each item, which costs seconds
of start time on each cold call, and its keep-warm, pool stop and cubin sharing are refused. Its
serve should ask for that lane (`KBOX_MCP_POSTURE=untrusted` in its environment), or each call it
sends as `trusted` is moved to the single-use lane with a warning line. KernelBox then gives it the
studio's GPU cap, `KBOX_MCP_STUDIO_GPU_CAP` (8 requests running or waiting, all its users together),
in place of the per-agent cap, at any tier. An admin token skips the per-agent cap, so without this
one looping agent behind KernelScope could fill the whole GPU queue (`KBOX_MCP_MAX_QUEUE`) for
everyone. Like the per-agent cap it bounds queued work, not spend, because what runs at once stays
bounded by `KBOX_MCP_GPU_CONCURRENCY`. The token's tier and everything else stay as configured.

### A person token (`"tier": "person"`)

A server that runs one KernelBox for its owner and every person who uses its KernelScope holds one
person token, and its front gives each person's serve a credential of that person's own
([below](#a-persons-own-credential)), so every person's work runs as a sub-client of its own:

```json
{"agents": {
  "kscope-person": {"token": "sk-kbox-...", "tier": "person", "subclients": true,
                    "person_credentials": true}
}}
```

A person-tier request:

- belongs only on a storeless server. A server that keeps runs (not `--storeless`) answers its
  `server_status` (`storeless` false, and every other tool false in `capabilities`) and refuses every
  other call with code `person_tier`, so a client that cached an older answer stops before it sends
  a person's inputs;
- must name its own sub-client. The person's own credential names it, and otherwise
  `X-Kbox-Client` does (a stable id per person, never the token's agent id). Without one, or with a
  token that lacks `"subclients": true`, it is refused with 403 and code `person_tier`, so two
  people never share a key, a rate bucket or their jobs;
- is refused by a stateful server (SSE, or streamable-http without `--stateless-json`) with 403 and
  code `person_tier`, because such a server runs a session's calls as the request that opened it.
  `--storeless` serves streamable-http as stateless JSON;
- compiles, runs and profiles, and reads or cancels only its own sub-client's jobs
  (`auth._may_act_on`), never the token's own ones;
- may not call `artifact_list`, `artifact_read`, `artifact_delete`, `fetch_blob`, `stage_blob`,
  `stage_blob_status`, `promote_blob`, `share_blob`, `run_harness` (its build cache keeps extension
  binaries) or any `compileiq_*` tool, nor any admin-only tool. Each is refused before it runs (code
  `person_tier`) and reads false in `server_status.capabilities`;
- may not use a run field that reaches a store (a staged cubin, seed, artifact, expected buffer or
  file input, a volume or head return, a kept core dump, or a report sink other than inline). Its
  NCU reports, power series and NumScope HTML stay in its reply and are never stored. Its SASS
  edits record nothing in the shared verdict store and read nothing from it;
- runs as a request that keeps nothing (`rsi_core.serve_mode.keep_nothing`), so its sources,
  cubins and SASS listings never reach a cache that outlives it (the NVRTC disk cache, the nvdisasm
  store, the scheduler's and editor's memos), and a failed batch logs only its exception type;
- sees `gpu_queue` without other callers' agent, client or submission ids, and its
  `server_status.your_stats` counts only its own sub-client's runs, in memory;
- gets bounded GPU time. On the local backend one GPU call (a run, a batch or a profile) holds the
  GPU slot for at most `KBOX_MCP_PERSON_GPU_CALL_MAX_S` (60 s by default), its dispatch deadline,
  at which the worker is killed. Only time holding the slot counts, so time in the queue does not,
  while a `kernel_source` compile does (its include-jail child is killed at the ceiling, and with the
  jail off a person's `kernel_source` is refused). A person's `disassemble_kernel` is held to the
  same number. A call cut there fails with an error that starts with `person_gpu_call_limit:`. A
  profile's `timeout_s` is clamped to the same ceiling. On Modal, where a call's one deadline also
  covers its import, queue and placement, there is no call ceiling. One launch's watchdog is at most
  `KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S` (10 s by default), except that an item with a benchmark gets
  the call ceiling, and the worker never lets a sanitizer item's watchdog below 30 s or a coredump
  item's below 15 s. A clamp is never a refusal. Every result of a person's call names the limit
  that held its item as `person_limit`, with `limit_s`, `kind` (`launch`, `call`, `sanitizer`,
  `coredump` or `profile`), `call_s` and `clamped`;
- never has its `X-Kbox-Client-Weight` honoured, because only a fair admin token's sub-clients may
  weigh their turns.

A person token's sub-clients share the token's per-agent GPU cap (`KBOX_MCP_GPU_PER_AGENT_CAP`), so
a server for many people sets it to fit, while its batch caps count each person alone. Inside the
GPU cap each person may have at most `KBOX_MCP_PERSON_GPU_CAP` (3) GPU jobs running or waiting, so a
few people cannot fill the token's cap for everyone. One more is refused, not queued, with words
about that person's own limit, and a preempted job's return to the queue is never refused. The
share bounds a person's unfinished batch jobs too, because a job takes its GPU row as soon as it is
submitted.

When the token's own GPU cap or the batch table refuses a person, the person keeps a place in line
(`gpu_queue._PlaceLine`). A place that frees goes to the person refused longest ago, who keeps
their place while sending again within 15 s (`gpu_queue.LINE_KEEP_S`). A waiting person holds a
freed place only while their call was sent within the last 8 s (`gpu_queue.LINE_HOLD_S`), so one
who stopped sending leaves a free place empty no longer than that. A person's place serves their
oldest call, and their newer calls wait behind everyone else's, so people are served in turn. The
batch table keeps its last 4 free slots (`batch_jobs.TABLE_RESERVE`) for callers that hold no
uncollected result, so a person who collects each result finds one free while a caller that never
collects holds the rest. A caller that holds one is told to collect its oldest result with
`batch_result` and send again. A caller whose uncollected result the full table dropped counts as
holding one for up to 180 s after the drop (`batch_jobs.LET_DROP_S`).

#### A person's own credential

A serve that holds a person token need not hand the token to the processes it runs for each
person. It can give each person a credential of their own that lasts until a date,
`kp-<id>.<until>.<mac>`. Here `<id>` is the person's sub-client id, `<until>` is the Unix time the
credential lasts until, in 10 digits, and `<mac>` is the first 32 hex digits of HMAC-SHA256, keyed
by the token, of `kbox-person-until`, a zero byte, `<id>`, a zero byte and `<until>`
(`auth.person_dated_mac`). KernelScope's front makes it in
`studio/kernelscope/src/lineinfo_split/serve/private_remote.py`. A request that bears one runs as
the token's agent at person tier with `<id>` as its sub-client, and its `X-Kbox-Client` header is
ignored, so a process that holds one credential can reach only that person's jobs, rate bucket and
share, and only until `<until>`.

KernelBox checks the date against its own clock at each request, and accepts the credential only
while `now < <until> <= now + 30 hours`: the day a front's credential lasts
(`auth.PERSON_CREDENTIAL_LIFE_S`, 86400 s) plus 6 hours of allowance for clock steps
(`auth.PERSON_CLOCK_STEP_S`, 21600 s). Outside that window it is refused with 401 and code
`person_credential_expired`. So no credential passes for more than 30 hours of the clock that checks
it, whoever made it, although setting the clock back can stretch that in real time. A credential
with a wrong mac (a changed date included), one that names the token's own agent id, or one made
from a token that is not a person token with `"subclients": true` is refused with 401 as an unknown
token is. The token table is consulted first, so a token whose value happens to start with `kp-`
keeps working.

KernelScope's front makes each credential when the person's serve starts, to last one day
(`private_remote.CREDENTIAL_LIFE_S`). Each restart of the serve renews it, and from ten minutes
before the date (`people.py:FORCED_STOP_MARGIN_S`) the front stops the serve whatever it is running,
so that the person's next request starts a serve with a fresh credential.

The older form without a date, `kp-<id>.<mac>`, whose `<mac>` is keyed the same way over
`kbox-person`, a zero byte and `<id>` (`auth.person_credential_mac`), never ends. KernelBox refuses
it with 401 as an unknown token unless its operator sets `KBOX_MCP_PERSON_UNDATED_CREDENTIALS=1`
(exactly `1`), which is only for an older front running against this KernelBox.

With `"person_credentials": true` on the entry, the token itself may call only `server_status` and
`session_end`, which take no person's input. Every other call is refused with code `person_tier`
and reads false in `server_status.capabilities`. A person token without the mark accepts its
people's credentials and otherwise behaves as described above, so an operator's own person token
that a serve uses with sub-client headers keeps working.

Nothing ends a credential before its date. Stopping a person's serve does not invalidate a
credential copied out of it earlier. A new value for the token makes every credential made from
the old one unknown at once.

## Creating or rotating the Modal Secret

The Modal deployment's Secret is `kbox-mcp-tokens`. It holds one environment variable,
`KBOX_MCP_TOKENS_JSON`, whose value is a **string** containing the JSON blob. A user install
manages it for you (`uv run deploy.py --kernelbox-only --rotate-tokens agents`,
[docs/kernelbox.md](../../docs/kernelbox.md)). To create or replace it by hand:

```bash
# 1. Generate fresh tokens
python3 -c 'import secrets; print(f"sk-kbox-{secrets.token_urlsafe(32)}")'

# 2. Write the JSON into a private file (--from-json is easier than shell escaping).
#    The value of KBOX_MCP_TOKENS_JSON is itself a JSON string.
(umask 077; cat > kbox-mcp-tokens.json) <<'EOF'
{
  "KBOX_MCP_TOKENS_JSON": "{\"agents\":{\"alice\":{\"token\":\"sk-kbox-ADMIN\",\"tier\":\"admin\"},\"agent-a\":{\"token\":\"sk-kbox-STANDARD\",\"tier\":\"standard\"}}}"
}
EOF

# 3. Create the Secret, or replace it with --force
modal secret create kbox-mcp-tokens --from-json kbox-mcp-tokens.json --force

# 4. Remove the file
rm kbox-mcp-tokens.json

# 5. Redeploy so that the MCP container picks up the new Secret
python -m kernelbox.deploy deploy --env <environment>
```

A running container keeps its old tokens until it is replaced, so rotation is soft: old tokens
keep working while the old and new containers overlap during the deploy.

## Pointing an MCP client at the server

The endpoint is `<your deployment's web URL>/mcp`. Ask the deployment for it rather than copying
one from a doc, because deployments move:

```bash
export KBOX_MCP_URL=$(python -m kernelbox.deploy endpoint)   # prints <url>/mcp
```

`rsi_core.mcp` finds the same URL through `KBOX_MCP_URL`, else `~/.config/kernelbox-mcp/config.json`
(`{"url": ...}`), else a named boundary in `boundaries.json` (`scripts/rsi_core/mcp.py` documents the
order). [docs/clients.md](../../docs/clients.md#6-connect-an-mcp-client) covers connecting agents
to an installed CUDA Explorer.

### Claude Code (HTTP transport)

User scope (one config for all directories):

```bash
claude mcp add --transport http --scope user \
    --header "Authorization: Bearer sk-kbox-YOUR-TOKEN" \
    -- kernelbox "$KBOX_MCP_URL"
```

Or edit `~/.claude.json` directly:

```json
{
  "mcpServers": {
    "kernelbox": {
      "type": "http",
      "url": "<the output of python -m kernelbox.deploy endpoint>",
      "headers": {
        "Authorization": "Bearer sk-kbox-YOUR-TOKEN"
      }
    }
  }
}
```

Project-scope configs (`./.mcp.json`) use the same `mcpServers` block. Check with
`claude mcp list`, which should show `kernelbox: ... (HTTP) - ✓ Connected`. Then call the
`server_status` tool and check that `your_tier` matches your token's tier.

### Raw MCP Python client

```python
import asyncio
import os
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

URL = os.environ["KBOX_MCP_URL"]   # python -m kernelbox.deploy endpoint
TOKEN = "sk-kbox-YOUR-TOKEN"

async def main():
    async with streamablehttp_client(
        URL, headers={"Authorization": f"Bearer {TOKEN}"}
    ) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            print(await s.call_tool("server_status", {}))

asyncio.run(main())
```

### Query-parameter fallback (off by default)

Query-string tokens (`?token=<token>`) are off by default on both `kbox mcp` and Modal
(`allow_query_token=False`), because bearer tokens in URLs leak into server logs and referrer
headers. A server constructed explicitly with `allow_query_token=True`, which is meant for old SSE
EventSource clients that cannot send a header, accepts `?token=` on `GET /sse` only. It never
accepts one on `/mcp`, on a `POST` or on a WebSocket request, and a valid Bearer header wins over the
query string.

## Paths that need no token

The ASGI middleware answers these paths before it checks the Authorization header:

| Path | Behaviour |
|---|---|
| `GET /health` | `200` (`ok` or `degraded`) or `503` (`starting`), JSON with `status` and `uptime_s` |
| `GET /.well-known/oauth-authorization-server` | 404 JSON stub |
| `GET /.well-known/oauth-protected-resource` | 404 JSON stub |
| `GET /.well-known/openid-configuration` | 404 JSON stub |

The `/.well-known/*` stubs exist because MCP clients, Claude Code included, probe for OAuth
discovery metadata, and some SDKs fail on plain-text 404 bodies. A JSON 404 lets them fall through
to static Bearer auth cleanly, so no `mcp-remote` bridge is needed.

## Unauthorized response

Every other path without a valid token returns:

```
HTTP/1.1 401 Unauthorized
WWW-Authenticate: Bearer realm="kernelbox"
Content-Type: application/json

{"error":"Unauthorized","hint":"The token is missing or not known to this server. Send the header 'Authorization: Bearer <token>' with a token this server issued; its operator gives them out."}
```

## Verifying end to end

```bash
kbox mcp --selftest        # the whole boundary in one command, with no GPU work
```

This does not start a server. It is a client-side health probe of the MCP boundary. It checks the
token file (presence, mode, parse and agent set), reachability, the MCP handshake, `tools/list`,
the tool names this tree registers against the names the deployment offers, and each agent's tier.
The implementation is `python/kernelbox/mcp/selftest.py`.

It has three outcomes with three exit codes: 0 means ok, 1 means FAIL and 2 means UNMEASURABLE. An
absent token file is UNMEASURABLE, never a pass, and a run in which nothing was measured exits
with 2. Two properties are worth knowing before you trust a green result:

- **The tier is confirmed by behaviour, not by the file.** The probe treats the `"tier"` string in
  the tokens file as a label and checks it against `server_status.your_tier` and against which gate
  actually fires for a read-only admin-gated call. Any disagreement between the three is a finding.
  If no agent is ever refused, the gate was never exercised and the check reports UNMEASURABLE.
- **It never runs GPU work.** Gate probes use read-only admin-gated calls and non-admin tokens only,
  because an admin token is the one credential that could pass a gate and reach a GPU.

Known differences between the local and the deployed tool lists live in
`tools/mcp_boundary_ack.json`, each with a stated cause. An unacknowledged difference fails, and so
does an acknowledgement that no longer matches reality.

The raw HTTP checks, if you want them one by one:

```bash
# /health works without auth
curl -s "${KBOX_MCP_URL%/mcp}/health"
# {"status":"ok"}

# /mcp without auth answers 401 with WWW-Authenticate: Bearer.
# Use POST, because an outer ASGI layer (_RejectStreamGetApp) answers a GET with 405
# before auth is consulted, so a GET would test the wrong thing.
curl -s -o /dev/null -D - -X POST \
     -H "Content-Type: application/json" \
     -H "Accept: application/json, text/event-stream" \
     --data '{"jsonrpc":"2.0","id":0,"method":"initialize"}' \
     "$KBOX_MCP_URL" | grep -i "HTTP/\|www-auth"
```

## Non-goals

- **No token rotation command for hand-made deployments.** Rotation is `modal secret create --force`
  and a redeploy.
- **No per-agent quota beyond the rate limiter**, which is per agent and per minute.
- **No audit log on disk.** The submission tracker records each agent's submissions, and
  `server_status` shows a caller its own recent ones.
- **No OAuth or OIDC.** Bearer tokens and Modal Secrets cover the threat model of a small, trusted
  set of agents and users.
