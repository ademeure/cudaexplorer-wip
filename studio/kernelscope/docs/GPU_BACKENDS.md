# GPU backends: Modal or a dedicated GPU box

The studio's serve never runs a kernel itself. Every run goes to a **KernelBox MCP
server** ([KBOX_BOUNDARY.md](KBOX_BOUNDARY.md)). A serve can know several such
servers, by name, and you pick one. This page says how that works, for humans and
for agents. For the plain single-machine setup, where `uv run local.py --gpu`
starts KernelBox beside the studio, see [Run on a dedicated GPU server](../../../docs/local.md#run-on-a-dedicated-gpu-server).

## The two kinds of server

| kind | where the GPU is | how CUDA Explorer reaches it | GPUs on offer |
|---|---|---|---|
| **Modal** | Modal's cloud, a new container per run | HTTPS to the deployed `kernelbox` app | many types (L4, H100, B200, B300, ...) |
| **dedicated box** | one GPU in one machine you control | `kbox-mcp --gpu-backend local` on that box, loopback only, reached through an SSH tunnel | exactly that one GPU |

Both speak the same MCP tools (`run_cubin_batch`, `profile_cubin`, ...).
The dedicated box runs the same evaluator code the Modal worker runs
(kernelbox `one_off_run`), so results have the same shape and the same
checks. Only the transport and the hardware differ.

The MCP server for a dedicated box **must run on that box**. A Modal-hosted
MCP server cannot reach a GPU outside Modal. The server listens on the
box's loopback and the client reaches it through an SSH tunnel.

## Named boundaries

A **boundary** is one KernelBox MCP server: a URL, a credential, and an
optional execution posture. Boundaries live in `boundaries.json`, next to
`tokens.json` in the KernelBox config dir (`~/.config/kernelbox-mcp/`, or
`KBOX_MCP_CONFIG_DIR`; `KBOX_MCP_BOUNDARIES=<path>` names the file
directly, and a path that names no file is refused; `KBOX_MCP_BOUNDARIES=none`
means no registry). The file is outside Git, because it holds machine names and ports.

```json
{
  "schema": "kernelbox-mcp/boundaries@1",
  "default": "modal",
  "boundaries": {
    "modal": {
      "url": "https://<workspace>--kernelbox-mcp-server.modal.run/mcp",
      "label": "Modal (ephemeral GPUs, many types)",
      "posture": "trusted"
    },
    "b300": {
      "url": "http://127.0.0.1:18000/mcp",
      "label": "dedicated B300 box, sm_103a, through the SSH tunnel",
      "agent": "kscope-admin"
    }
  }
}
```

Per boundary:

- `url` is required.
- `token_file` or `token` is optional, and defaults to the config dir's
  `tokens.json`.
- `agent` is a name in that tokens file. By default the serve picks the sole
  standard-tier agent, or an admin agent for admin tools. The env
  `KBOX_MCP_AGENT` is **not** read for a named boundary.
- `posture` is `trusted` or `untrusted`. By default nothing is sent. The env
  `KBOX_MCP_POSTURE` is **not** read for a named boundary.
- `label` and `note` are for display only, in status and the settings menu, never in MCP help.
- `public_note` says what every agent should know about this boundary, such as whether its
  `places` are real locality-domain allocations. `help {topic: "deployment"}` shows it under
  the boundary's name to every MCP client (cut past 1 000 characters), so it must hold nothing
  secret. A fact about the whole serve goes in `KSCOPE_MCP_NOTES` instead.

### How a name is chosen

Highest first:

1. A request's own `boundary` field (see "For agents").
2. The serve's persisted default (`POST /api/settings {"default_boundary": …}`,
   or the `where` selector in the header).
3. `KBOX_MCP_BOUNDARY=<name>` in the environment of the process.
4. No name: the old single-boundary rules. `KBOX_MCP_URL` if set, else the
   file's `"default"`, else `config.json`/`url` in the config dir. The
   last two choose nothing (nor does the installer's placeholder URL
   beside a `"default"`), so every call through them except
   `server_status` and `gpu_catalog` goes out only when the server's GPU
   backend is `local`; on a billed one it refuses at stage `boundary` and
   names the ways to select one. The arch a compile needs still comes
   from the catalog.

Between 1 and 2, a serve may route by arch:

- `KSCOPE_BOUNDARY_BY_ARCH` — the serve's default boundary for a run, chosen by the run's arch.
  It is `arch=boundary` pairs joined by commas, such as `sm_120a=rtx5070,*=modal`, where `*`
  takes every arch the list does not name. Only the request's own `arch` routes, never its
  kernel's recorded arch, which a recompile can change while the request waits, so one request
  always names one boundary. A request with no `arch`, such as a run of a built kernel, inline
  source, a `project_run`, a `gpu_type` alone or a queue cancel, goes to the persisted default,
  so the default is the box for that work and the one whose queue the status shows. A request's
  own `boundary` still wins, and unset sends every run to the persisted default as before. A bad
  pair, an arch named twice or a boundary `boundaries.json` does not define refuses the serve at
  start (`serve/server.py:boundary_by_arch`). A run's `where` block names the boundary it went
  to, and its `box` says it in a few words, such as `rtx5070 (RTX-5070)`. For "the RTX 5070 box where
  sm_120a serves, Modal only for other arches", set the default to `rtx5070` and this to
  `sm_120a=rtx5070,*=modal`: work for B200 then names `arch` or `boundary`, and a kernel built
  for another arch that runs with neither goes to the box, which refuses a cubin its GPU cannot load.
  Nothing checks that a boundary's GPU loads the arch it is given. A person's own serve does
  not get this setting, and runs on its own KernelBox.

Two rules that matter:

- **A selected name never falls back.** If `b300` is chosen and the tunnel
  is down, the run fails with `stage: mcp-connect` and says which endpoint
  it could not reach. Nothing is sent to Modal instead. The same holds for
  a persisted default the registry no longer defines: the serve keeps the
  name, every run refuses with `mcp-config` naming it, the status chip is
  red, and one settings POST (or the `where` selector) picks another.
- **A box without `boundaries.json` behaves exactly as before.** The whole
  layer is additive.

### The GPU follows the boundary

A GPU label belongs to the server that lists it. Modal's `B300` is not the
dedicated box's `B300`. So the default GPU is saved **per boundary**
(`gpu_type_by_boundary` in `settings.json`), and switching the boundary
switches the GPU list, the default GPU, and therefore the compile arch
([KBOX_BOUNDARY.md](KBOX_BOUNDARY.md) section 4: the selected GPU drives the arch).

A dedicated box serves a catalog in which only its own GPU is selectable,
and that GPU is the catalog default. With no GPU chosen on such a boundary,
CUDA Explorer treats that one GPU as selected: a serve started with
`--arch sm_89` compiles for `sm_103a` when its boundary is a B300 box.
This is not a guess. It is the only run that can happen there.

Do not pick a GPU the boundary does not have. `POST /api/settings` refuses a
`default_gpu_type` that the target boundary's catalog does not list as
selectable. Send `"boundary": "<name>"` in the same POST to save a GPU for a
boundary other than the current default.

## Switching, for humans

- **Header**: the `where` selector appears left of the `GPU` selector when
  the serve knows two or more boundaries. Pick one. The serve saves it, the
  GPU list re-loads from that server, and the status chip names it.
- **Settings dialog** (gear, `Ctrl/⌘+,`): the "KernelBox server" row.
- **Command line** against a running serve (8321 is a bare serve's default port; the studio
  that `local.py` starts listens on 8764):

  ```bash
  curl -s -X POST -H 'Content-Type: application/json' \
       -d '{"default_boundary": "b300"}' http://127.0.0.1:8321/api/settings
  curl -s http://127.0.0.1:8321/api/boundary?boundary=b300   # probe one
  curl -s http://127.0.0.1:8321/api/status | jq .execution   # what is set
  ```

Nothing restarts. In-flight runs finish where they started.

## One die's SMs of a B200 or B300

A plan's `[exec] side` runs the launch on one locality domain's SMs, in a
green context KernelBox makes on a driver with the CUDA 13.4 API. `%smid`
stays physical, the worker is a plain process, and the result must echo the
domain it ran on. It is a plan key, never a serve setting. See
the "One die's SMs" section of [LAUNCH_PLAN.md](LAUNCH_PLAN.md).

## For agents

Every execution endpoint (`/api/sassrun`, `/api/trace`, `/api/profile`,
`/api/ktime`, `/api/recompile`, ...) accepts an optional
`"boundary": "<name>"` in its JSON body. It wins over the serve default for
that request only. An unknown name is refused with HTTP 400 before any work,
and the error lists the defined names.

To discover the names: `GET /api/status` → `execution.boundaries[].name`,
`execution.default_boundary` (the persisted choice, or null) and
`execution.boundary_name` (where a request with no `boundary` goes right now).

Every run and profile record's `execution` block carries `boundary` (the
name) and `endpoint_id` (a digest of the endpoint's URL keyed by this install's
own key, never the URL, whose host is a live address) beside the GPU's device
name and UUID (`run_cubin_batch` puts them in the batch envelope; `profile_cubin`
and `run_harness` results carry them at top level; `src/lineinfo_split/saved_endpoint.py`).
`KSCOPE_KEEP_ENDPOINT_URLS=1` keeps the URL as `endpoint` too, without its user
name, password, query or fragment, for debugging. A record stored before
digests keeps its URL until it is deleted.
Two runs on two boundaries are two hardware results. Do not compare them as one.

Agents that talk to KernelBox MCP directly (not through CUDA Explorer) pick a
server by connecting to its URL with `KBOX_MCP_URL`; on a box with the
tunnel that is `http://127.0.0.1:18000/mcp`. The tokens are the same file.

## The tunnel, and the box's server

On the GPU box, the MCP server is a systemd service, loopback only:

```
kbox-mcp --gpu-backend local \
         --transport streamable-http --host 127.0.0.1 --port 8000 \
         --tokens-file ~/.config/kernelbox-mcp/tokens.json \
         --task-store <dir>
```

with `KBOX_MCP_OPEN_GPU_TYPES=all` (safe on a single-GPU box: the server only
ever offers the arch the driver reports; see `studio/kerneltools/python/kerneltools/gpu_catalog.py`) and
`KBOX_ONE_OFF_FILE_ROOT=<the same task-store dir>` so staged seeds resolve.

On the CUDA Explorer host, a user systemd unit keeps an SSH tunnel up:

```
ssh -N -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=accept-new \
    -L 18000:127.0.0.1:8000 <ssh alias of the box>
```

Address the box by its **ssh alias**, never a raw IP: rented boxes change
IPs, and a changed host key must stay a loud event. The unit and alias are
machine-local (`~/.config/systemd/user/`, `~/.ssh/config`); this document
does not name hosts.

### Checks before trusting a new box

1. `nvidia-smi --query-gpu=name,uuid,compute_cap --format=csv` on the box.
2. `GET /api/boundary?boundary=<name>` from the serve: exactly one
   `selectable: true` entry, its `sm_arch` equal to the box's compute
   capability, `gpu_backend: "local"`, `num_sms` the measured count.
3. One small `sassrun` with a known answer. Read `execution.gpu.uuid` off
   the run record. That UUID is the board identity for every later
   comparison.

## What still differs from Modal

- **No autoscaling.** One GPU, one queue (`--gpu-concurrency 1`). A busy
  box makes the next run wait; the MCP server's admission queue reports it.
- **Keep-warm is a Modal idea.** The `gpu_warm` tool is a no-op or absent on
  a local backend; the setting is ignored there.
- **`run_harness` is refused** on a local backend (posted Python runs only
  in the Modal sandbox). `precompile_kernels` (remote nvcc) is Modal-only
  too; compile stays host-side, which is the default anyway.
- **Profiling needs `ncu` on the box** and permission to read GPU counters
  (root, or the `NVreg_RestrictProfilingToAdminUsers=0` module option).
- **The box may vanish.** A rented box is disposable; the tunnel unit
  restarts forever, the serve reports `mcp-connect` until it is back, and
  the switch to `modal` is one setting.
