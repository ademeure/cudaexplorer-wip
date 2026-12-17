# CompileIQ GPU feedback campaigns

NVIDIA CompileIQ is an evolutionary tuner over ptxas "Advanced Controls". A
candidate is an ACF file that `ptxas --apply-controls` applies to the same
PTX. KernelBox runs the search on an MCP server and scores every candidate
by real GPU latency, so neither client needs a local GPU or CompileIQ.

Three surfaces drive the same owner-scoped campaign:

- the MCP tools `compileiq_*` (table at the end);
- the CLI `kbox compileiq` (also installed as `kbox-compileiq`);
- KernelScope's **Output → compiler tab → CompileIQ** section.

**The engine is optional.** The `compileiq` Python package is installed by an
operator on the MCP coordinator only. KernelBox never depends on it, and it
is never vendored or bundled into this repository or a default image (NVIDIA
EULA). Only the search child process (`kernelbox.compileiq_worker`) imports
it. A server without it still registers the tools: `compileiq_capabilities`
answers `available: false` with the reason and a setup hint, and
`compileiq_start` refuses with the same words.

## Setup

On a dedicated or CLI MCP server, install the engine in the server's Python
and give it a CUDA ptxas the engine supports, ideally the repository's pinned
13.5 (the search-space version must match the real ptxas):

```sh
python -m pip install compileiq==1.0.0
export KBOX_PTXAS=/path/to/cuda/bin/ptxas     # else ptxas on PATH
# Start the normal authenticated MCP server with --artifact-store configured.
```

Campaign records live under the MCP artifact store, so a server without
`--artifact-store` refuses every campaign.

### Modal (opt-in, never the default)

`KBOX_MCP_COMPILEIQ=1` in the deploy shell switches the MCP coordinator's
image and resources. Unset, the image is exactly the lean default.

```sh
KBOX_MCP_COMPILEIQ=1 python -m kernelbox.deploy deploy --env <environment>
```

With the opt-in the coordinator image is Ubuntu 24.04 (CompileIQ's native
`libciq.so` needs GLIBCXX_3.4.32; Debian slim ships GCC 12), with
`compileiq==1.0.0`, a load check of its native library, `mcp` pinned to 1.x
for the server bootstrap, and the repository's pinned CUDA ptxas
(`nvidia-cuda-nvcc` at `kerneltools.cuda_toolchain.TOOLKIT_VERSION`) at
`KBOX_PTXAS=/opt/kbox-ptxas/nvidia/cu13/bin/ptxas`. The coordinator
reserves 2 CPUs and 4 GiB instead of the router's 0.125 CPU / 2 GiB,
because ptxas and the search run in it. `KBOX_MCP_COMPILEIQ` is on the image
env allowlist, so the container's re-import of `kernelbox.mcp.modal` (also
importable as `kernelbox.modal_mcp_server`) builds the same definition as the deploy shell. Keep `KBOX_MCP_MIN_CONTAINERS=1` (the
default): scale-to-zero can interrupt a detached campaign. GPU workers stay
demand-driven. Search catalogs need outbound network access on the
coordinator.

**A side-by-side preview app** avoids changing the main `kernelbox` app. It
is an operator recipe, not a code path: rebind the shared app object before the
server module is imported, then deploy under the new name.

```python
# KBOX_MCP_COMPILEIQ=1 python deploy_preview.py
import modal
from kernelbox import modal_shared
modal_shared.app = modal.App("kernelbox-compileiq-preview")
from kernelbox import modal_mcp_server          # registers on the rebound app
with modal.enable_output():
    modal_shared.app.deploy(name="kernelbox-compileiq-preview")
    print(modal_mcp_server.mcp_server.get_web_url())
```

Register the printed URL as its own boundary in the client's
`kernelbox-mcp/boundaries.json` config file (a name, the URL, the token file).
A deploy spends Modal resources and replaces whatever that app runs: it is
an operator decision, never a side effect of a test or a client.

Check a server with:

```sh
kbox compileiq doctor --boundary compileiq-preview
```

Connection flags are accepted after each subcommand. A credential only
ever goes to the server it belongs to:

- The server is the first of `--boundary`, `--url`, `KBOX_MCP_BOUNDARY`,
  `KBOX_MCP_URL`, the registry's `default`, and the config dir's own `url`
  (`config.json`, a `url` file or `tokens.json`'s `url`). Under
  `KBOX_MCP_DISCOVER=0` the config dir is not read at all, its
  `boundaries.json` and `tokens.json` included, unless `KBOX_MCP_BOUNDARIES`
  names the registry. A selection the calling process already holds
  (`rsi_core.mcp.using` or `set_default_boundary`) counts as `--boundary`.
  `--url` together with `--boundary` is refused.
- A named boundary uses its own `url` and the credential it names: its
  `token`, else its `token_file`, read for its `agent` (`--agent` picks
  another agent of that file). A boundary that names neither is refused; it
  never borrows the config dir's `tokens.json`. `KBOX_MCP_TOKEN`,
  `KBOX_MCP_TOKEN_FILE` and `KBOX_MCP_AGENT` are not read for it, and
  `--token-file` is refused.
- An explicit URL (`--url` or `KBOX_MCP_URL`) uses only a credential paired
  with it: `--token-file` on the same command line, or `KBOX_MCP_TOKEN` /
  `KBOX_MCP_TOKEN_FILE` when `KBOX_MCP_URL` names that same URL. Never a
  registry or config-dir one: an environment credential is refused for a
  `--url` that `KBOX_MCP_URL` does not name. With none, the request goes out
  without a credential, and a 401 says so.
- The config dir's own `url` (the single-server layout) takes
  `--token-file`, `KBOX_MCP_TOKEN` or `KBOX_MCP_TOKEN_FILE`, else that
  dir's `tokens.json`.

Apart from `--url`, `rsi_core.mcp` picks the server, in the order every kbox
client uses, so the registry and the config dir are read in one place. When
nothing chose the server (the registry's `default`, or the config dir's own
`url`), each command first asks it for `server_status` and sends nothing more
unless its GPU backend is local. `list` and `cancel` are not checked, because
neither can start billed work and `cancel` is how a user stops spending
(`rsi_core.mcp.UNCHECKED_TOOLS`). A billed one is refused with "nothing
selected a boundary", as every other kbox GPU call is
(`rsi_core.mcp.refuse_unchosen_billed`), so name it with `--boundary`
or `KBOX_MCP_BOUNDARY`. The installer's placeholder in `KBOX_MCP_URL` counts
as a choice while no registry entry wins over it, as it does there.
`KBOX_MCP_OFFLINE` refuses every command, `--url` included. Tokens are read
by path and never printed.

## KernelScope

The compiler tab's **CompileIQ** section is the KernelScope surface (the
serve's `/api/compileiq_*` ops in `lineinfo_split/serve/compileiq_ops.py`). When the tab is first
shown it probes `compileiq_capabilities` on every boundary the serve knows
(answers cached five minutes; `Re-check` asks again), lists them with why
each one can or cannot run it, and lets you pick only the servers that answer
`available: true`: the one you picked last time, else the header's default
when it offers CompileIQ, else the first that does — never silently the
default. When none does, the section
says so and names the switch (`KBOX_MCP_COMPILEIQ=1`). It freezes the selected version's retained PTX,
its cubin and the kernel's saved **launch plan** into one campaign request,
starts it, shows progress and the validation interval, and applies a
validated winner as a new patch and version of the kernel (the winner's
cubin, tagged "NVIDIA CompileIQ"; no rebuild). The ACF can be downloaded for
future builds: a source recompile does not reuse it automatically.

Each campaign belongs to the KernelScope user who started it. The serve
reaches a server with one credential for all of its users, and KernelBox
keeps a campaign for the credential that started it, so the serve keeps its
own ledger (`compileiq_campaigns.json` in its workdir, never under the
served `/data`): every campaign it starts or validates is recorded for the
requesting user (the gateway-signed user, a bearer-token agent, or
`human:local` on loopback) and the server it runs on.
Status, result, cancel, validate and apply answer `404 unknown_campaign` for
a campaign the serve did not start for that user on that server, and the
recent-campaign list shows only their own. A request without a verified
user starts nothing (`403 no_principal`), and a ledger that cannot be read
refuses every campaign verb. A campaign started elsewhere, from the CLI or
another serve, is not listed in KernelScope: `kbox compileiq list` shows the
campaigns of the CLI's own credential (on a `subclients` token, its session's;
see below). The server runs one campaign per
credential at a time and queues the next, so when two KernelScope users of
one serve start campaigns, the second waits in line: the card shows its
place ("Queued on the KernelBox server · 1 of 1 in line"), Cancel removes
it, and it starts by itself when the first ends.

None of these calls holds an MCP session (`rsi_core.mcp.call(...,
keep_open=False)`): each opens one connection and closes it after the call,
and never touches the sessions the serve keeps warm for its runs. A cached
session is pinged every ~30 s for the life of the serve, and the probe
reaches every named server: holding one per server would keep a
scale-to-zero deployment (`KBOX_MCP_MIN_CONTAINERS=0`) awake for nothing.
The cost is one MCP handshake per call (about a second on Modal).

Candidates compile with the build's own ptxas flags: its -O level,
register cap and fmad switch, including ones the kernel's extra flags forward
with `-Xptxas` (`-v` is ignored). A build that hands ptxas anything the
engine cannot apply, or a `-G` build, is refused with the reason; export the
request through the CLI to choose flags yourself. A missing PTX snapshot, a
stale selected version, or a server without CompileIQ is refused with a
reason. Changing kernels or servers detaches the
section; it does not cancel the remote job, and the recent-campaign list
reconnects to it (a campaign that is still running is followed again as soon
as its kernel is opened).

## CLI

```sh
kbox compileiq start --boundary compileiq-preview --request kernel-compileiq.json \
  --gpu B200 --trials 64 --seconds 1800 --wait --out results/experiment-1
kbox compileiq list --boundary compileiq-preview
kbox compileiq status ciq_ID --boundary compileiq-preview --watch
kbox compileiq cancel ciq_ID --boundary compileiq-preview
kbox compileiq result ciq_ID --boundary compileiq-preview --out results/experiment-1
kbox compileiq validate ciq_ID --boundary compileiq-preview --rounds 12 --seconds 600 \
  --wait --out results/recovered-validation
```

Replace `ciq_ID` with the returned campaign identifier. Ctrl-C detaches a
watcher; use `cancel` to stop the server job.

**From a kernel an agent already runs** (no KernelScope, no JSON by hand),
`start` takes `kbox run`'s launch:

```sh
nvcc -arch=sm_120a -ptx -lineinfo -O3 -o k.ptx k.cu
kbox compileiq start --ptx k.ptx --plan-file k.toml --source k.cu \
  --benchtime 1 --trials 40 --seconds 1200 --out results/k-ciq
```

- `--plan-file K.toml [--shape NAME] --source K.cu` (a KernelScope TOML
  launch plan: [SASS_EDITING.md](SASS_EDITING.md#remote-run-and-ab-no-local-gpu))
  or `--kernel`, `--grid`, `--block`, `--smem`, `--args @args.json` (or
  `--buf` with a comma `--args`) and `--cooperative` build the one case
  exactly as `kbox run` builds its item; a flag given outranks the plan.
  `--source` is required with a plan: the baseline is a cubin, which
  carries no parameter names. The arch is the PTX's `.target` unless
  `--arch` says otherwise.
- The baseline is this host's `ptxas -lineinfo` build of the PTX with the
  request's flags (`--ptxas-flag=-O3`, repeatable; spelt with `=`), which is
  the untuned build the campaign also compiles. `--cubin` names another
  baseline, such as an nvcc build or a KernelScope version.
- Every buffer is compared byte for byte unless `--compare 2,3` names the
  outputs.
- `--benchtime` sets every case's timed seconds, also for `--request` and
  `--case`.
- `--dry-run` runs the server's request check (`validate_request`; GPU
  admission is checked only by `start`) and calls no server.
  `--save-request FILE` writes a request that passed it.

**Reading a campaign.** `--wait` and `--out` print one line per trial (on
stderr, not with `--json`): its
search speedup, registers and spills, read from the candidate's `ptxas -v`
log. They poll `compileiq_status` with the trial cursor. `status`, `result`
and a finished `start` print a summary of about 1-3 KB
(`kernelbox/compileiq-summary@1`); the record behind it is 300-500 KB for 40
trials. The summary holds the baseline and untuned timings, the trial
spread and the top five with their resources, the validation interval, and
for a winner the commands that rebuild it. `--json` prints it as JSON,
`--json --full` prints the whole record.

**Exports.** Export directories must be new. Every terminal outcome writes
`evidence.json` (the record), `request.json` (the frozen inputs and search
settings), `kernel.ptx` and `summary.json`. A validated winner adds:

- `winner.acf` and `winner.cubin`, every byte checked against its SHA-256
  before anything is written;
- `apply.sh`, the ptxas command that rebuilds the winner;
- `default.cubin`, the untuned build;
- `rebuilt.cubin`, this host's rebuild from the ACF;
- the `sass` block of `summary.json`: instruction count, opcode mix,
  static stall cycles, registers and spills, from the untuned build to the
  winner, and whether this host's ptxas rebuilds the winner's SASS.

For a broader independent search, reuse that request and override the
controls:

```sh
kbox compileiq start --boundary compileiq-preview --request results/experiment-1/request.json \
  --gpu B200 --trials 128 --seconds 1800 --pool-size 16 --generations 16 \
  --mutate-rate 0.5 --initial-exploration 50 --wait --out results/experiment-2
```

This starts a new search; it does not resume the previous engine population.
The [integer-kernel acceptance example](../examples/compileiq/README.md) is a
small end-to-end setup check.

Without KernelScope, supply `--ptx kernel.ptx --arch sm_100a --case
launch.json --compare-output 0`. Each case file is a public **run_cubin MCP
tool input** (`cubins`, `func_names`, `plan`, `outputs`, `benchmark`), with a
pinned baseline cubin in `cubins[0]`. Repeat `--case` and `--compare-output`
for a case suite. Every case launches one function in one step; other shapes
are refused. The selected output indices are full writable buffers, not
returned prefixes.

Reuse controls with the same compiler and the intended PTX/architecture:

```sh
ptxas -arch=sm_100a -O3 -lineinfo --apply-controls results/experiment-1/winner.acf \
  kernel.ptx -o tuned.cubin
nvcc -arch=sm_100a -cubin -lineinfo -Xptxas -O3 -Xptxas --apply-controls=winner.acf k.cu -o tuned.cubin
```

Keep the recorded `ptxas_flags`. The nvcc form gives the winner's SASS only
when nvcc's PTX is the campaign's: the same source, `-D` defines and flags.
Changing the compiler, PTX, architecture, launch or inputs needs new
correctness and GPU validation: `kbox sass ab --remote` of the two cubins
is that check.

**The controls are opaque.** A CompileIQ 1.0 ACF is a 2.6 KB binary blob that
only ptxas reads. The engine passes it as bytes, and no tool names the
controls it sets. What an agent can learn is the effect: the trial lines,
the summary's `top`, and the SASS change of a winner.

### Every trial's SASS

Usually the winner is enough. When a trial jumped well ahead of the rest,
its SASS says what the compiler changed, and so what the bottleneck was
and may still be. `--trials` exports the trials themselves:

```sh
kbox compileiq result ciq_ID --out results/k-ciq --trials top:3     # or all, or 3,7
kbox compileiq start ... --out results/k-ciq --export-trials top:3   # start's --trials is its budget
```

`validate --out --trials` exports the trials of the search it validated.
`DIR/trials/` then holds:

- `trial-NNNN.acf` and `trial-NNNN.cubin` of each selected trial, and
  `default.cubin`, the campaign's own untuned build (the server's ptxas;
  the export's top-level `default.cubin` is this host's rebuild). Every
  file is checked against the SHA-256 the campaign record holds for it
  before anything is written. A trial ptxas refused has an ACF and no cubin.
- `trials.tsv`: one row for the untuned build, then one per trial:
  status, search speedup, registers and spills (from its `ptxas -v` log),
  instruction count and static stall cycles and their change from the untuned
  build, `same_sass_as` (the untuned build or the first trial with the same
  instruction words), the largest opcode-count changes, and a rejected trial's
  reason. Trials with the same SASS and different speedups show the search's
  noise. The SASS columns read the kernel of the request's first case.
- `NAME.sass`: one instruction per line with its control span and no
  address, so `diff -u default.sass trial-0007.sass` shows the changed rows.
- `top.txt`: the SASS change of the `--sass-top` fastest exported trials
  (default 3), as in the winner's summary.

The console adds about five lines: where the files are, how many distinct
SASS builds there were, and one line per top trial. The SASS columns need
nvdisasm on this host; without it the TSV keeps the ptxas columns.

On the server this is `compileiq_result(campaign_id, trials=...)`. Up to 1
MiB of bytes come inline; a larger selection comes as one `fetch_blob`
bundle, and over 64 MiB the call is refused (select fewer). A server offers
it when `server_status` has `capabilities.compileiq_result_trials`. On an
older server the CLI refuses `--trials` before it starts or reads anything.
That server keeps the trial files in its campaign store
(`<artifact-store>/compileiq/ciq_ID/`) until an operator removes the
campaign, so they can be exported once it is updated, before the store's
limits (in [Evidence and limits](#evidence-and-limits)) remove the campaign.

## Evidence and limits

- The original selected cubin is the reference. An untuned compile of the
  frozen PTX must match all selected output buffers before search starts.
- Every candidate must match full-buffer SHA-256 and byte counts. The worker
  must attest the executed cubin SHA-256 and the requested L2 policy. This is
  equivalence to the supplied baseline on the supplied cases, not a proof
  that the baseline implements the intended mathematics.
- Search scores use a fresh original/candidate pair in the same GPU batch,
  alternating order and requiring matching GPU UUIDs. CompileIQ minimizes
  the geometric mean of relative latency across cases.
- The best candidate receives 4–30 fresh alternating A/B rounds. Each case's
  lower bound of the paired log-ratio **99% Student-t interval** must exceed
  the requested minimum speedup. Launches within a round are not treated as
  independent samples. GPU identities, clocks and benchmark evidence are
  kept for every arm. Search estimates are never promoted by themselves.
- **Campaign GPU work runs at `priority="background"`.** A campaign is an
  automated search of many dispatches, so it queues behind interactive runs
  (inert when the server's priority scheduler is off). Under contention a
  campaign takes longer, and a preempted item is re-run; a pair whose arms do
  not attest one GPU is rejected, never scored.
- **Every dispatch counts against the owner's GPU rate limit** (30 requests
  a minute with a burst of 5 by default), and a campaign on a short kernel
  dispatches faster than that. A refusal comes before any GPU work, so the
  campaign sleeps the limiter's wait and sends the same batch again. From
  its first refusal on it also sends at most one batch per two refill
  intervals (4 s at 30 a minute), which leaves half the credential's rate to
  its other users: agents often share one credential. The record's
  `rate_limited` counts the waits and their seconds and gives the pace.
- The wall-clock budget includes compilation, scheduling, GPU evaluation and
  holdout. Search reserves 30% of its remaining time for validation. A
  timeout can still prevent validation; such a campaign exports no winner.
- Optional effective-bandwidth numbers use user-supplied bytes/launch and
  peak GB/s. They are **estimates**, not Nsight DRAM counters. Count the
  bytes the selected kernel touches, not all allocated buffers.
- Jobs are sequential within a campaign and bounded by the normal MCP quotas,
  512 candidates and two hours. One campaign runs per client at a time (see
  [One campaign per client, the rest queue](#one-campaign-per-client-the-rest-queue)),
  four per server. Records live under the MCP artifact store (`compileiq/ciq_…`). Modal
  checkpoints closed artifacts before each GPU dispatch and on termination.
  A coordinator restart marks unfinished jobs interrupted; automatic search
  resume is not implemented. `validate` recovers the best completed candidate
  for fresh GPU validation without rerunning the search engine. It also works
  for a completed campaign; each attempt is kept separately, and the reported
  confidence interval describes that attempt only.
- **How long the store keeps a campaign.** A campaign counts as finished
  once it is no longer queued or running, and its age is read from its
  record's last write, which is when it finished (for a record a restart
  left queued or running, its last write until a read marks it
  interrupted, which counts from that read). Any start removes a
  campaign that finished more than 7 days ago, whoever's start it is. A
  client (a credential, or one of its sessions) keeps at most 16 campaigns
  and a credential's sessions 32 together. A start past the client's 16
  removes the client's own oldest finished campaigns. A start past the
  credential's 32 removes the oldest finished ones among the caller's own
  and those of the credential's other sessions that finished at least 24
  hours ago. So another session's start can remove a finished campaign 24
  hours after it finished, and its own client's start past a cap at any
  time. The start names the caller's own removals in `removed_campaigns`
  (the kbox CLI prints them) and does not name another session's. Fetching
  a result does not change when a campaign goes, so export what you keep
  (`kbox compileiq result ID --out DIR`) within a day of its end. A queued
  or running campaign never goes, nor the campaign a queued or running
  validation reads. Only folders named `ciq_` and 24 hex digits, the ids
  a start makes, are counted or removed. In effect a credential's sessions share
  32 campaigns a day: once its 32 all finished within the last 24 hours, a
  session with none of its own to give up waits until the oldest is a day
  old. When too few can go, the start is refused. A caller one place short
  with a queued or running campaign of its own is told that a place frees
  as soon as one of those finishes (its next start then removes it, so
  export it first), the UTC time another session's campaign frees one at
  the latest, and that
  cancelling one (`kbox compileiq cancel ID`, or `compileiq_cancel`) frees
  one now. Any other caller is told the UTC time a place frees, or, when
  none of the other sessions' campaigns has finished, that one frees 24
  hours after one of them does. A start that is refused removes nothing.
  One whose request is cancelled before it answers removes nothing else
  either, and while it still waits in the queue it leaves no campaign of
  its own: nobody holds its id, so its folder goes rather than take one of
  its caller's places (one a slot took meanwhile runs). The store holds at most
  256 campaigns.

### What to expect

Treat "no validated improvement" as a normal outcome. Campaigns run with an
earlier ptxas showed the pattern, and it is worth knowing before you spend a
budget:

- A deliberately unoptimized `-O0` kernel (the integer acceptance example)
  validates a gain, as its baseline invites. A production `-O3` kernel often
  finds none.
- **The trial spread says what matters.** On an RTX PRO 6000, 40 trials at
  `--benchtime 1` took 2-8 minutes of wall time and about 90 s of GPU per
  kernel, and every candidate kept its outputs byte-identical. A spilling
  SGEMM (`__launch_bounds__(256, 3)`) ranged from 0.34x to 1.86x and
  validated 1.7x by cutting spills, an NVFP4 GEMV validated 1.06x by using
  fewer registers, an FFMA-bound SGEMM 1.07x by rescheduling the same
  instructions, and a memory-bound RMSNorm stayed within 0.1%.
- **Gains come in jumps.** A trial's speedup lands on one of a few levels,
  because a control set either works or it does not, and the first jump came
  in the first generation for every kernel that gained. Later generations
  raised the search's best by up to 12%, but fresh rounds confirmed much
  less, since the best of many noisy trials overstates.
- **A winner may not carry to another shape**, and it is no substitute for a
  source fix: the tuned spilling SGEMM still ran 3.8x slower than the
  untuned `(256, 2)` build.

`--trials`, `--seconds`, `--pool-size` and `--generations` set the budget. A
campaign cannot be resumed, only its best candidate validated again.

The objective protocol reserves room for future static SASS analysis.
`gpu_latency` is the only implemented objective; static scoring is refused
and must never be presented as measured GPU performance.

## MCP surface

| Tool | Purpose |
|---|---|
| `compileiq_capabilities` | Optional engine/compiler availability on this server; `available`, `version`, `ptxas` or `reason` + `hint`; `artifact_store`; `open_campaigns`, every caller's running and queued campaigns, a count any tier reads (the hosted studio's busy check: `compileiq_list` shows a standard token only its own) |
| `compileiq_start` | Validate a bounded campaign and start it, or queue it (below) |
| `compileiq_status` | Progress and up to 64 trials after a cursor |
| `compileiq_result` | Full evidence and validated artifacts; `include_request` exports the frozen request; `trials` adds the selected trials' ACF and cubin |
| `compileiq_cancel` | Drain compiler/search and in-flight GPU work; a queued campaign leaves the queue |
| `compileiq_list` | Recent owner-visible campaigns |

The record schema is `kernelbox/compileiq@1`. Every call needs the same MCP
authentication as the other tools; campaign reads and cancellation are
owner/admin scoped. GPU selection and execution posture use the existing MCP
authorization. `compileiq_start` checks the request's shape first, so a
malformed request is refused the same way on a server with or without the
engine; then the engine, then the GPU admission every run goes through.
For recovery, call `compileiq_start` with `validate_campaign_id` and a
`request` holding only optional `budget` overrides. The new record has
`mode: "validation"` and `validation_parent`; all launch inputs and
candidate bytes come from the retained campaign. Its staged seeds and file
inputs resolve in the caller's own staging directory, so a
validation started under another client key, an admin's or another
sub-client's, misses them unless that client stages the same blobs first.
Changing the compiler or GPU type needs a new search. This does not resume
the engine's population.
`kbox_help("compileiq")` is the short form of this page.

### One campaign per client, the rest queue

A client is the credential or, on a token with `"subclients": true` (such as
the agents token of [MCP_AUTH.md](../MCP_AUTH.md#the-agents-token)), one agent session: its `X-Kbox-Client` sub-client
([MCP_AUTH.md](../MCP_AUTH.md#sub-clients-subclients-true)), the key the GPU
fair share and the rate limit already use. `kbox compileiq` sends it:
`KBOX_MCP_CLIENT_ID`, else a hash of `CLAUDE_CODE_SESSION_ID` (one Claude Code
session), else `<hostname>-<ppid>` (one shell).

- One campaign runs per client at a time, at most three of one
  credential's sessions together (so one busy token never holds every
  slot), and four per server. A start past any of these is checked in full as usual, then accepted with `status: "queued"`,
  `queue_position` (its place in line, 1 the oldest), `queue_length` and
  `waiting_for`. It starts by itself (`starting`, then `baseline`), first
  come first served, except that a queued campaign whose client still runs
  one (or whose credential runs three) is passed over until that one ends: a
  free slot goes to the oldest campaign that may run, so position 1 is not
  always next. A
  start that runs at once answers `status: "starting"`.
- At most four campaigns of one client, eight of one credential's sessions
  together, and sixteen in all, wait. Past any limit the start is refused,
  and the refusal names the limit. A start whose request is cancelled
  before it answers (its client went away) leaves the queue: nobody holds
  its id.
- A queued campaign draws its GPU rate-limit start token when it starts
  (a refusal is waited out, counted in `rate_limited`); its wall-clock
  budget starts after that. The record's `started_at` says when it started;
  `elapsed_s` counts from there (a queued campaign's, from its creation).
  Queueing itself draws one storage-rate token (it writes the campaign to
  the store), so a start/cancel loop cannot fill the 256-campaign store
  unmetered.
- `compileiq_cancel` removes a queued campaign (`cancelled`: it never ran).
  A server restart loses the queue: a queued campaign then reads
  `interrupted` ("it never ran. Start it again.").
- `compileiq_status` and `compileiq_list` give a queued campaign's place.
  The CLI prints it (`queued · 2 of 3 in line · waiting for ...`; `list`
  shows `queued #2`), and `status --watch`, `start --wait` and `--out`
  follow it through to the result.
- The record names its `client`. A session sees its own campaigns and the
  credential's header-less ones, never another session's. The credential
  without a sub-client (`KBOX_MCP_CLIENT_ID=<its agent id>`) sees all of its
  sessions' campaigns, and an admin token sees other credentials' too (the
  batch-job rule, `auth._may_act_on`). A new Claude Code session is a new
  session: its `list` does not show the last session's campaigns, and
  `status ID` of one answers "unknown or inaccessible". Run the command with
  `KBOX_MCP_CLIENT_ID=<the token's agent id>` (such as `box-agents`) to
  reach every session's campaigns, or set one fixed `KBOX_MCP_CLIENT_ID`
  for the work that spans sessions.

NVIDIA references: [CompileIQ](https://github.com/NVIDIA/CompileIQ),
[product overview](https://developer.nvidia.com/cuda/compileiq).
