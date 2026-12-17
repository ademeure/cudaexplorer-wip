# The kernel-optimization loop, for agents

How an agent makes a CUDA kernel faster with CUDA Explorer's tools, either
through the two MCP servers or from a shell on a host with no GPU (the GPU sits
behind the KernelBox MCP boundary). It covers how to use the tools. How SASS
works, stall cycles and the hazard rules are in the SASS guide that both
servers serve (`help {topic: "sass"}`, `kbox_help('sass')`).

Pick your path first. **With only the MCP servers** (a studio hosted on Modal
gives you two MCP URLs and tokens, with no checkout and no shell), read §1,
which says how to connect and how to check a kernel, then the short sections
§3 to §6, and follow the loop through the servers' own `help`. **With a
checkout and a GPU behind a KernelBox MCP server**, read the same sections,
then §2, which maps each step of the shell loop to its section from §7 on.

The shell commands run top to bottom on one example, `k_ldg`
(`out[i] = a[i] * b[i] + 1`), whose source §7 writes.

## 1. The two MCP servers

Both servers document themselves to any MCP client, so this section holds only
what you need before you can reach one, and how to check a kernel with no
shell. Once you are connected, read the servers' own help: it is kept with the
code, so it is current where a copy here would drift.

**KernelScope's `/mcp`** offers every op of a serve as an MCP tool, and lists a default menu
of them: the loop, a read for each pane of the web UI and every tool that is the only path to its
answer. `help {topic: "tools"}` names the rest, and `/mcp?profile=all` lists every tool. From a
checkout you can also run your own serve and connect to it (§7).

- The `initialize` reply gives the recipe, and the `help` tool has the rest,
  one topic per call (`results` says which client limits shaped it):
  `help {topic: "start"}` is the one page to read first (the shortest path to a
  measured speedup, the tool that answers each question, and when to write
  inline SASS), `help {topic: "loop"}` walks every step of the loop, pairing with a person,
  the refusals, traps and costs, and `lenses` names the tool behind each pane
  of the web UI. `results` covers reply size, paging and detail levels,
  `keys` with `tool: "<name>"` documents every key of one tool, and `plans`,
  `plan_keys`, `fills`, `inline_sass`, `inline_sass_reference`, `vsass`, `sass`, `tools`, `tutorials` and
  `deployment` cover the rest. On a B200 or B300, read `b200` before you optimize; a build
  for `sm_100a` or `sm_103a` says so in its reply's `guide`. `help {}` lists the topics. A key a tool does
  not take is refused with `code: unknown_key` and `detail.allowed`, so branch
  on `code`, not on the text.
- Call the tools over `/mcp`, not with `curl` to `/api/*`, because only `/mcp` rides the shared
  GPU queue's background line (§5; `help {topic: "loop"}`).
- Build and read SASS through the serve, not with a local `nvcc`, `nvdisasm` or `cuobjdump`:
  `propose_version` compiles there and says each function's registers, spills, instruction count
  and most frequent opcodes,
  `sass_range {opcodes: true}` counts every opcode, `sass_provenance {by: "line"}` maps rows to
  source lines, and every measuring tool reads that same build. A local build cannot read a
  `__sass__` block, and its SASS is not the one KernelScope runs. Agents that built and
  disassembled in a shell mostly counted registers, spills and opcodes that these replies
  already carry. More:
  [HEADLESS.md](../../kernelscope/docs/HEADLESS.md#connect-an-mcp-client).

**The KernelBox MCP** is the runner. From the shell you reach it through
`kbox run`, `kbox sass ab` and `rsi_core.mcp.call(tool, args)` (§7), and from an
MCP client as in
[MCP_AUTH.md](../MCP_AUTH.md#pointing-an-mcp-client-at-the-server).

- Call `kbox_orient` first, because it names your tier, the tools you can
  reach, the limits and the recipes. Then `kbox_help('run_cubin')` gives the
  item schema, `kbox_help('ab')` a worked A/B, `kbox_help('batching')` how to
  put many cells and items in few calls (up to 64 items in one
  `run_cubin_batch`), and `kbox_help('traps')` the output return modes and
  their caps.
- `whole_step: true` lets a call whose results alone let you resume (one run,
  one A/B, one ktime capture) go ahead of queued campaign batches, and the
  run tools' own descriptions give the rule.
- `kbox_help('disasm')` says how a `kernel_source` item's `return_compiled`
  returns the SASS it compiled, even when the run fails.

### Modal only: no shell, no host

With a studio deployed on Modal (see [docs/modal.md](../../../docs/modal.md)) an
agent needs no checkout, no venv and no GPU host, only the two MCP servers. The
installer keeps both URLs and tokens in a mode-600 file and prints no token. Add
each server with a header helper that reads its agent token from a mode-600 file,
never with a token in a command, where a shell's history and `ps` show it.
[docs/clients.md](../../../docs/clients.md) shows how to register an MCP server
with each client.

Each URL ends in `/mcp` and is printed by the installer, so copy the printed
ones. The KernelScope URL lists the default menu, and the `initialize` reply says
how many of all the tools that is. Every tool stays callable, and `?profile=all`
on the URL lists every tool. If the tools are missing, run `claude mcp list`: a
server that fails to connect needs its URL and token set again.

- Raise Claude Code's tool timeout for these servers by setting
  `MCP_TOOL_TIMEOUT=900000` (milliseconds) in the agent's environment. The
  default cut a `run` that waited for a B200 at exactly 60 s, while the
  server kept working, and the abandoned call then held the serve's queue.
- Use the studio's agent token `agent` and KernelBox's `agent` token
  (standard tier), from the installer's tokens file (from a checkout,
  `studio/cloud/deploy.py init --agent <id>` makes them). Never hand an agent the studio's
  owner token, or KernelBox's `owner` (admin) or `kscope-admin` (the studio's
  own) token.
- Always pass `gpu_type`. KernelBox's default GPU is H100 (or the installer's
  `--gpu`), and KernelScope's `run` without one picks a GPU that loads the
  cubin only when it has KernelBox's catalog cached. Otherwise it falls back
  to that default, which can send an `sm_120a` kernel to an H100.
- Use KernelScope's tools for the loop, and KernelBox's for what KernelScope has
  no tool for (`help {topic: "loop"}` names them).
- Modal's web hop, its cold starts and the "no container seen for it" deadline
  note are in the studio's deployment notes (`help {topic: "deployment"}`).

### Check a new kernel without a shell

A plan's `[expected]` takes only literal values or an HDF5 file, which an
MCP-only agent seldom has, so judge a new kernel against a second build you
trust. `help {topic: "loop"}` covers this under "Checking outputs" and
"Timing", and these are its three checks.

- **Against a reference version.** Build a plain, obviously right version of
  the kernel (one that sums in fp64, say) with `propose_version`, keeping the
  function and parameter names, because the reference binds its parameters by
  name. Note its `v_…` id, then build yours and run `run {name, function,
  compare: true, ref: "v_…", input_checks: {seeds: 2, nonfinite: 1}, gpu_type}`.
  Both builds run in one dispatch, and each judged output is compared element
  by element within the plan's `atol` and `rtol`, on your inputs and then on
  the further input sets that apply: here two fresh random seeds, and one set
  that puts one NaN or Inf value (`nonfinite` is the count per buffer) into
  each generated floating-point input. A set that cannot apply is turned off
  with only a note, for example for captured inputs, a plan's `[expected]`, a
  packed buffer, an older GPU server or no seeded input, so read the verdict's
  `input_checks` (`off`, `failed`, `unchecked`, `notes`) before you trust a
  pass. Pass `ref_launch: {grid, block, shmem}` when the reference launches
  differently. `ref: "ref"` uses the pinned reference (`ref_set`) instead.
  Without `ref`, `compare: true` needs a `patch_id`, because it then checks a
  SASS patch against the original, the unpatched build of the current source.
- **Bit for bit against a trusted run.** `run {name, function, same_as: "<a
  trusted run_id>"}` compares every output's sha256 digest with that run's on
  the same inputs, so it fits a change that must not move one bit. Read the
  reply's `same_as.state`: a buffer with no digest leaves it `incomplete`, and
  the run can still pass on its `[expected]` values.
- **Two kernels in one source.** `bench_pair {name, a: {function: "ref"}, b:
  {function: "mine"}, bench: true, outputs: "same", gpu_type}` checks b's
  outputs against a's within `atol` and `rtol` and times both in one dispatch.
  It needs both sides to write the same buffer names with the same element
  types, counts and readback windows, starting from the same fills, and
  refuses otherwise (`pair_outputs_unmatched`, `pair_inputs_differ`). A pair
  makes a timing call (FASTER, PARITY, SLOWER or INCONCLUSIVE) only when the
  results behind it were checked, so a side with nothing to check under the
  default `outputs: "each"` makes the call INCONCLUSIVE
  (`pair_outputs_unchecked`).

### Read SASS by line, profile, and sweep a define, over MCP

These three are what a kernel agent most often needs after its first build, and
each has one tool.

- **SASS by source line.** `sass_provenance {name, function, by: "line",
  format: "text"}` lists every SASS row with the file, line and
  sub-expression it came from. With `rows: false` it gives only the groups,
  and `{key}` then gives one group's rows. `sass_range`, `sass_deps` and
  `sass_pipe` read a span of rows, their dependencies and their issue
  timeline.
- **Nsight Compute.** `profile {name, function, gpu_type}` runs Nsight
  Compute on the GPU, where the deployment has it, and `profile_source` reads
  its counters per SASS row. `profile_diff` compares two profiles. `ktime`
  measures where the cycles go per SASS row with no profiler.
- **A sweep over a SASS define.** Write the plan in the `.cu` file as a
  `/* #plan ... */` block above the kernel, set the value under
  `[sass_defines]`, read it in a `__sass__` row as `#NAME`, and name it in the
  `[sweep]` table: `product = { SCALE = [1, 2, 4] }`. One build serves every
  point, because each point is a patch of the same cubin with its own value,
  and `sweep {name, function, reference: {point: "SCALE2"}, gpu_type}` runs
  them all in one dispatch against that point. A value that C++ also reads is
  a `[defines]` entry, which a sweep cannot vary. `help {topic: "defines"}`
  has the rules and an example that builds.

### Every UI lens has a tool

`help {topic: "lenses"}` names the tool behind each pane of the KernelScope web
UI (with the address and column conventions), and `help {topic: "keys", tool: "<name>"}`
documents each tool's keys. Outside a build,
`python3 sass-isa/tools/isa_atlas.py --arch sm_120a --resolve '<line>'` gives the ISA atlas's
reading of one `__sass__` line ([ISA_ATLAS.md](../../../sass-isa/docs/ISA_ATLAS.md)).

## 2. The shell loop at a glance

Each step of the loop from a shell, its key commands, and the section that
holds the detail. The MCP path takes the same steps through the tools that
`help {topic: "loop"}` names.

| Step | Key commands | Detail |
|---|---|---|
| Set up the shell once: `PYTHONPATH`, the `kbox` and `lineinfo-split` functions, the boundary | `kbox doctor --agent`, rerun until it exits 0 | §7 |
| Build and read the SASS | `nvcc -cubin -lineinfo`, then `kbox sass disasm`, `analyze` and `lookup` | §8 |
| Describe the launch in one TOML plan, which every verb takes as `--plan-file` | `lineinfo-split plan-new`, `lineinfo-split plan-args` | §9 |
| Run, check and A/B on the remote GPU | `kbox run` with `--bench` or `--expect`; `kbox sass ab` with `--remote` | §10 |
| Keep only faster, correct candidates | `kbox climb init`, `kbox climb try`, `kbox climb status` | §10 |
| Find the bottleneck: a matched copy, then where the cycles go | a `run_cubin_batch` of arms; `lineinfo-split ktime` with `--quick`; `lineinfo-split sass-trace`, `lineinfo-split trace`, `lineinfo-split explain`; `kbox profile` (NCU) | §11 |
| Tune ptxas controls on the GPU | `kbox compileiq start`, `kbox compileiq status`, `kbox compileiq result` | §12 |
| Edit the SASS under the hazard gate | `lineinfo-split inline-sass`; `kbox sass text-edit`, `kbox sass text`, `kbox sass control`, `kbox sass insert`, `kbox sass diff` | §13 |

## 3. What it costs

Wall time on a shared host and an RTX PRO 6000 (`sm_120a`) on a KernelBox
agent line, measured with an idle GPU queue. Behind other agents' batches a GPU
call can wait tens of seconds; a `whole_step` call (§1) jumps the queue.

| Step | Wall |
|---|---|
| `nvcc -cubin` (a small kernel); `kbox sass disasm`, `analyze`, `lookup`, `diff` | 0.6 s; 0.2-1.0 s |
| `kbox doctor --agent` | 4 s |
| `lineinfo-split pipeline` | 6.6 s |
| `kbox sass text-edit` dump / `--check` | 1.1 / 3.5 s |
| `kbox sass text` / `control` | 10 / 7.8 s |
| `lineinfo-split inline-sass` (CLI, cold) | 9.6 s; a serve (`/mcp inline_sass`) about 3.4 s |
| `kbox run`, one item | 2.4 s |
| a remote A/B of two cubins, 4 rounds (§10) | 3.6 s |
| one `run_cubin_batch` | 1.4-2.2 s; 42 arms in one call 16 s |
| `profile_cubin_batch` (NCU) | 3-4 s; 8 items 14-26 s |
| `ktime --quick`, a small kernel | 20 s (host build ~8 s) |
| `ktime` on RMSNorm: quick / detailed / lifetime; `/mcp ktime` | 33 / 20 / 21 s; 11 s |
| `ktime-report`, `ktime-get`, `sass-trace-get` | 2-5 s, no GPU |
| `ktime-sql`: the first query builds the database (131k warps) / later ones | 4-14 s / 0.2 s, no GPU |
| `sass-trace` | 8-11 s |
| `trace` / `explain` | 11 / 13 s |
| block trace, CLI / `/mcp` | 36 / 25 s |
| `kbox climb try`, the saxpy example (26 checked and 40 timed launches) | 19-33 s in 2 GPU calls, 41-42 s in 3 when accepted; a build or signature refusal under 2 s ([CLIMB.md](CLIMB.md#what-it-costs)) |
| `kbox compileiq start`, 40 trials at `--benchtime 1` | 2-8 min wall, about 90 s of GPU |
| NCU section sets | a replay per metric pass; 180 s timeout |

A Modal GPU call should take seconds. A cold B200 call paid
about 15 s of first-use costs against 10 ms warm, so widen the warm window with
`gpu_warm` for the session (120 s costs about 0.22 USD of idle B200 each time
calls stop) and reset it after. Cap readback in a sweep's plan
(`readback = { big_buffer = 0 }`): reading back and hashing 1.1 GB took 2.3 s a
point. Put variants in one `[sweep]`, because each warm dispatch adds about 2.3 s.

## 4. Read this, not that

Sizes measured on a busy serve's data directory.

| Output | Read | Not |
|---|---|---|
| `k_ldg.ktime.json` (median 146 KB, p90 3.5 MB, max 79 MB; mostly `warps`) | the lens `ktime` prints; `ktime-get`; `ktime-report`; its `--warp-table` for chosen warps; `ktime-sql` for any other question; `/mcp` `ktime {summary_only: true}`, `ktime_query` | the file |
| `k_ldg.sasstrace.json` and `.bin` | `sass-trace-get` pages: `--format jsonl`, a few lanes, a filter | `--format rows` at 32 lanes (~0.8 MB a page) |
| the SASS | `kbox sass disasm`; `text-edit --dump-only --ctrl` (~60 B a row) | nvdisasm alone (no control bits); `sass_analyze` on a big kernel (~220 B a row, cut at `max_rows`) |
| an artifact (median 1.6 MB) | `lineinfo-split provenance`; `/mcp` `artifact_slice` | `get_version {include: ["artifact"]}` |
| a CUDA trace (p90 6 MB) | `trace --text`; `explain` | the JSON |
| NCU | `summary_header`, `summary`; a stored `.ncu-rep` through `ncu --import r.ncu-rep --page details --csv` | the raw metric dump |

## 5. Etiquette on a shared GPU

For a self-hosted GPU several people share (a boundary in your `boundaries.json`).
On Modal, and on your own Modal studio, the GPUs are yours alone; the watchdog below still holds.

- One GPU serves the owner's KernelScope, other agents and campaigns. All GPU
  work goes through the KernelBox MCP on the background line: from a shell
  that means the agent boundary, an `llm`-class token and `KBOX_MCP_PRIORITY`,
  which §7 sets up, and in a direct call `priority: "background"`. A
  human's run preempts yours and your item re-runs, so a batch can take
  longer than its GPU time. Background work is shared round-robin between
  agent sessions (your `X-Kbox-Client` id), and each session has its own
  rate limit; keep one id per session (never set `KBOX_MCP_CLIENT_ID` per
  call to jump the line).
- Every launch has a watchdog: 0.75 s unless the item sets `eval_timeout_s`
  (at most 60 s; a server may cap background work lower with `KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S`, named in
  the reply as `eval_timeout_cap_s`). Shrink a launch it kills. Never run raw CUDA on the
  GPU box; never restart, redeploy or reconfigure a shared service (the live
  KernelScope serve on port 8321, the KernelBox MCP server, their tunnels). If
  the boundary is down, say so and stop.
- One call at a time, each with every arm. Before a timing run, and when a run
  is slow, `gpu_queue` shows who holds and who waits for the GPU (`mine`
  marks your session's rows). Report `gpu.uuid` and the device with every
  number.
- `whole_step` (§1) moves a small call ahead of campaign batches. It is
  honest only when that call's results alone let you resume: splitting a
  big step into small flagged calls delays everyone's batches and yours.
- Write only into your own directories (`--out` defaults to `webui/data` under
  the current directory: from `studio/kernelscope`, the web UI's data). Stop
  only what you started: keep its PID (`$!` after `&`, or a pidfile) and kill
  that PID, or a process group you made with `setsid`. Never `pkill -f`: it
  matches every command line you may signal, other agents' work included.

## 6. Pitfalls that cost a session

1. A timeout is not a verdict on the kernel: `no container seen for it`
   means a probe a few seconds before the deadline showed no container of the
   type up (a cold pool, or one short of that type), `placement unknown` that
   it could have run, and `running on a GPU for N s` that a launch may hang. Before blaming an instruction, run the most trivial kernel of the
   same cubin on the same GPU.
2. ptxas folds and deletes code inside `asm volatile`, and a lever can compile
   out: count the target opcode in the SASS (`kbox sass disasm`,
   `return_compiled`), `kbox sass diff` the two builds, and route every probe
   value to a live output.
3. `.WIDE`, `.64` and a 64-bit `CS2R` write a register pair; nvdisasm names
   only the first. A store reads its sources late: overwrite them only after a
   wait on a read scoreboard the store set (`R` in its span).
4. nvdisasm-clean is not hardware-legal (register count, pairs, reserved
   bits): only a run proves an edit.
5. In-kernel clocks: the first plan step of an item runs cold (+2.3-2.8 k
   cycles), so lead with a throwaway step; a runtime `%` or `/` in a timed loop
   costs 190-350 cycles an iteration and looks like hardware.
6. Two instruments that disagree are data (events and NCU start from different
   L2 states and clocks): suspect the harness before the noise.
7. Medians quantize and some kernels are bimodal: interleave the arms
   (`kbox sass ab` does) and read the interval, not one run. A short sample
   hides a race: `repeat` (`kbox_help('repeat')`) counts wrong words on the GPU.
8. Read `device_name` and `gpu.uuid` on every result, because a Modal
   `gpu_type` can hand out another board than the one it names. `"H100"` is
   always an H100 board (KernelBox asks Modal for its strict H100, which may
   queue longer), and `"H200"` is an H200.
9. A job piped through `tail` or `head` shows nothing until it exits: log to a file.
10. On Modal each dispatch lands on whichever board of the type is free, and
    boards differ: one shape ran 288 us on one B200 and 303 us on two others,
    and B200s have differed by up to 6 %. Compare two kernels only
    inside one dispatch (`bench_pair`, `kbox sass ab`, or A B B A in one
    container), never across dispatches.

## 7. Set up the shell

The examples use the `modal` boundary (billed per run, and `--gpu-type` picks
the card), so use your own boundary's name. Without `--gpu-type` a cubin goes to
the server's default GPU. When that GPU cannot load the cubin, kbox refuses
before any GPU work and names the cheapest GPU that can, because it never
chooses a billed GPU for you.

Once per shell, in an up-to-date checkout:

```bash
K=$(git rev-parse --show-toplevel)
PY=$K/studio/.venv/bin/python      # any venv built by: make -C studio/kernelbox setup
export PYTHONPATH=$K/studio/kernelscope/src:$K/studio/kernelbox/python:$K/studio/kerneltools/python:$K/core
export PYTHONDONTWRITEBYTECODE=1
export KBOX_MCP_BOUNDARY=modal KBOX_MCP_PRIORITY=background   # your boundary's name
OUT=$(mktemp -d)
cat > $OUT/k.cu <<'EOF'
extern "C" __global__ void k_ldg(const float* __restrict__ a, const float* __restrict__ b,
                                 float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i] + 1.0f;
}
EOF
lineinfo-split() { "$PY" -m lineinfo_split.cli "$@"; }
kbox() { local v=$1; shift; case $v in run) "$PY" -m kernelbox.remote_run "$@" ;;
    doctor) "$PY" -m kernelbox.doctor "$@" ;; sass) "$PY" -m kernelbox.sassedit "$@" ;;
    compileiq) "$PY" -m kernelbox.compileiq_cli "$@" ;; climb) "$PY" -m kernelbox.climb "$@" ;;
    profile) "$PY" -m kernelbox.profile_cli "$@" ;;
    *) echo "kbox $v: needs the built kbox and a local GPU" >&2; return 2 ;; esac; }
kbox doctor --agent
```

- `PYTHONPATH` decides which code runs (`rsi_core` is required). The functions
  stand in for `kbox` and `lineinfo-split`, which are not on `PATH` here. The
  built `kbox` binary (`tools/kbox.c`) takes the same verbs.
- The owner's GPU work runs on Modal: `--gpu-type RTX-PRO-6000` (`sm_120a`),
  `B300` (`sm_103a`), `B200`, `H100`; Modal is billed per run, and `kbox run`
  refuses a billed boundary unless it is selected (`--boundary` or
  `KBOX_MCP_BOUNDARY`). A self-hosted GPU is just another boundary in your
  `boundaries.json`. On a shared line agents authenticate as class `llm`
  (an admin token: behind the humans' work, NCU allowed), so a call that
  forgets `priority: "background"` still waits behind the owner. Each shell
  sends its own `X-Kbox-Client` id (a short hash of `CLAUDE_CODE_SESSION_ID`,
  or `KBOX_MCP_CLIENT_ID`): with a `subclients` token your session gets its
  own fair share, rate bucket and `gpu_queue` `mine`
  ([MCP_AUTH.md](../MCP_AUTH.md#sub-clients-subclients-true)). Die sides (`place`,
  `exec_side`) exist only on B200/B300; any other GPU refuses them.
- `kbox doctor --agent` checks the boundary, priority and watchdog, your
  token's class and client id, `rsi_core` and the MCP SDK, the SASS decoder
  and oracle (`SASS_SERVE_BIN`, `SYNTH_SASS_BIN`), `cuda-edit`, CUDA 13.5
  `nvdisasm`, the scheduler bundle (`SASS_SCHED_DATA`) and every path the
  tools write, and prints an `export` per gap: rerun until it exits 0. An
  `agent class` warning means the boundary's token is not class `llm`: say
  so, and pass `priority: "background"` on every call until the operator
  fixes it. Do not source the serve's `kernelscope.env`: it resets
  `PYTHONPATH`.
- **A sandboxed agent (a read-only home).** ktime, inline SASS and the
  edits write the synth scratch (`XDG_CACHE_HOME`), the nvdisasm SQLite store
  (`NVDISASM_CACHE_DB`) and slot locks (`XDG_RUNTIME_DIR`). Doctor probes each
  with a real write and prints the move; the usual set is:

```bash
B=${TMPDIR:-$PWD}/kbox-agent; mkdir -p $B/cache; mkdir -p -m 700 $B/run
export XDG_CACHE_HOME=$B/cache XDG_RUNTIME_DIR=$B/run NVDISASM_CACHE_DB=$B/nvdisasm.sqlite
```

### The MCP servers from the shell

To run your own KernelScope serve, pick a free port (`ss -tlnp`) and start it
from the interpreter so that `$!` is the serve (its workers exit with it), then
connect:

```bash
KSCOPE_MAX_WORKERS=3 KSCOPE_WORKER_MEM_BUDGET_GB=6 "$PY" -m lineinfo_split.cli serve --port 8391 --data $OUT/data --workdir $OUT/work > $OUT/serve.log 2>&1 &
SERVE_PID=$!      # when done: kill $SERVE_PID
claude mcp add --transport http kscope-mine http://127.0.0.1:8391/mcp
```

- `kbox run`, the remote `kbox sass ab`, ktime and sass-trace set
  `whole_step` (§1) for you, so in a shell loop over them pass
  `--no-whole-step`, because the loop is your step, not each call.
- `rsi_core.mcp.call` sends no priority, so pass `"priority": "background"`.
  The `sass_*` tools accept it and ignore it, but an older server refuses it
  there, so leave it out if one does.
- `rsi_core.mcp.call` marks an output entry that came back as a prefix with
  `truncated: true`, and warns on stderr when you set no `max_bytes`.
  `rsi_core.mcp.fetch_output(entry)` pages a volume entry home, checks its
  length and sha256, refuses a prefix unless you pass `allow_prefix=True`,
  and returns just the slice when the item asked for `return.offset`. If you
  page by hand, check that `returned_bytes == nbytes`.

## 8. Build and read the SASS

```bash
nvcc -arch=sm_120a -cubin -lineinfo -O3 -o $OUT/k.cubin $OUT/k.cu
kbox sass disasm $OUT/k.cubin
kbox sass analyze $OUT/k.cubin
kbox sass lookup LDG.E.CONSTANT --arch sm_120a
```

- Build with `nvcc` when flags matter (`-D`, `-maxrregcount`): the capture
  verbs compile a `.cu` with fixed flags, so hand them the `.cubin`.
- `disasm` prints `/*0110*/ FFMA R9, R2, R5, 1 ;  // [17] {S5 Y W- R- B4} live=21`: the
  index `[17]` for one-row edits and `--edit`, and the control word as a span
  (`S` stall, `Y` may yield, `W`/`R` the scoreboard set, `B` those waited on),
  spelt so by every tool. `live` is the registers occupied at the row, NVIDIA's
  `nvdisasm -plr` count (KernelScope's live column); `?` where nvdisasm has no
  row (the trailing NOP pad); `--no-live` skips that pass. `analyze` adds pipes, latency-safe stalls (`SB`: wait
  on the scoreboard) and the rows the scheduler of record calls unsafe, each
  with its fix. `lookup` answers NVIDIA's contract first: per dependency row
  the contract spacing, then the silicon `observed` value, which below the
  contract is a lower bound for an opt-in unsafe mode only. Its `safe_stall`
  is null (basis `scoreboard`) where no stall is safe, and for a `sm_120a`
  warp MMA (basis `fixed-over-15`: no scoreboard, the result lands after
  `mma_result_cycles`: 28 / 28 for an F32 accumulator, the next MMA reading
  D after 29; observed 20 / 28 / 1). sm_100a and sm_103a say "contract
  unknown". It refuses an opcode the arch's schema lacks (FFMA2 on sm_120a),
  naming the nearest real ones. Rates and latencies come from sass-isa's
  timing law (`timing/law.json`, the numbers KernelScope's pipe column and
  PIPELINE view show) where its value is NVIDIA's contract, a measurement,
  or not below kbox's; else a kbox table answers and says so
  (`throughput_basis`, `dependent_latency_basis`, cost's `peak_basis` and
  `latency_basis`), the law's unmeasured value beside it as information
  (`law_throughput_stall_inferred`). `cost`'s estimate is contract-based;
  `latency_observed_cy` is the observed lower bound.
- `lineinfo-split pipeline $OUT/k.cu --arch sm_120a --out $OUT` builds the
  KernelScope artifact (SASS mapped to source, the latency model);
  `lineinfo-split provenance $OUT/k.json --top 20` says where rows come from.
- Without `--arch`, a verb takes a `.cubin`'s arch, else the selected boundary's
  GPU (`--boundary`, `KBOX_MCP_BOUNDARY`), else the default boundary's, and says
  which on stderr (`rsi_core.target_arch`); asking a boundary is a network call, so pass `--arch sm_120a` (an RTX PRO 6000) when you know it.
- ptxas may turn the last of several predicated loads in a loop into a branch
  (`BSSY`, `@!P BRA`, `BSYNC`), which sends that load only after the others' data
  returns and adds divergence that stall sums do not show. After building such a
  loop, look for a branch around a load. If there is one, make one load
  unpredicated, since lanes that do not need it read the same addresses. sm_100a
  accepts `ld.relaxed.sys.global.v8.b32` (a 32-byte strong load).
- An empty `asm volatile("" : "+r"(x))` emits no PTX, so ptxas still knows x and
  may rebuild a constant after it, into a register a pending store still reads.
  Pin a value ptxas cannot rebuild (one from a kernel argument, a load or a
  special register). ptxas also aggregates a PTX `red` whose address it can prove
  warp-uniform. Read the SASS around any instruction you meant to move before an A/B.
- A one-way latency between B200's two dies cannot be measured, because each die
  reads its own `%globaltimer` and a path asymmetry is indistinguishable from a
  timer offset. State die placement from round trips timed by one SM's clock.
- On a B200, `LDG.E.NA.LTC256B` aimed at the second 128-byte line of a 256-byte
  row fetches only that line, so a stream that spreads its lanes over both lines
  over-counts its bytes (a fake 20 % per-SM win): count only first-line loads.
  Plain LDG streaming tops out near 410 GB/s per SM and falls per SM as SMs are
  added, while TMA copies, which skip L1, reached 7.46 TB/s with 8 SMs per die.
  Never stream weights into L2 with `prefetch.global.L2`: it is a
  hint that may prefetch nothing, cannot use the 256-byte promotion and costs
  twice the load-issue port per byte. Use TMA copies with
  256-byte L2 promotion or the loaders' own loads.

## 9. Describe the launch

One TOML launch plan describes the run, and every verb takes it as
`--plan-file`: `kbox run`, `kbox sass ab` (remote), `kbox compileiq start`,
`kbox profile`, `ktime`, `sass-trace`, `trace` and `explain` (with a `.cubin`,
also `--source`: a cubin carries no parameter names). The run optimized here
is 65536 elements at grid 512 × block 128:

```bash
cat > $OUT/k.toml <<'EOF'
grid = "cdiv(n, 128)"
block = 128
readback = { out = 64 }

[dims]
n = 65536

[args]
a = { fill = "randn", n = "n", seed = 1 }
b = { fill = "randn", n = "n", seed = 2 }
out = { fill = "zero", n = "n" }
n = "n"
EOF
lineinfo-split plan-args $OUT/k.toml --source $OUT/k.cu -o $OUT/k.args.json
```

The plan binds arguments by name and carries fills, `[dims]` expressions,
expected outputs, tolerances, grid and block
([LAUNCH_PLAN.md](../../kernelscope/docs/LAUNCH_PLAN.md)); named
`[shapes.<name>]` tables and `--shape NAME` give one plan several problem
sizes ([PLAN_TASKS.md](../../kernelscope/docs/PLAN_TASKS.md)). A flag given
on the command line (`--grid`, `--block`, and `--smem` on the kbox verbs,
`--shmem` on ktime and sass-trace) outranks the plan. To
start a plan for a new kernel,
`lineinfo-split plan-new $OUT/k.cu --kernel k_ldg --arch sm_120a -o $OUT/k0.toml`
writes a commented default (sized for 4096 elements: set yours).
`plan-args` writes the run_cubin@1 launches the kbox verbs send, one per
shape (`lineinfo-split/plan-args@1`), for a Python script (§11); `kbox run`
with `--dry-run` prints the MCP item itself. `readback = { out = 64 }`
returns the first 64 values of `out` (and hashes all of it); ktime's numeric
gate compares them (§11). A hand-written `--args @args.json` (the
run_cubin@1 args_spec) still works wherever a plan does.

**bf16.** A `bf16` buffer travels as `int16`, which holds its bits. A
plan's `randn` fill with no `fast`, like `x` below, draws the mix fill, which
computes in f32 and rounds to bf16 half away from zero. With `fast = false`
it draws the full stream instead, which rounds to nearest even. A NumPy
reference regenerates the input with the worker's generator,
`kerneltools.seed_patterns.pattern_bytes`, and passes the recipe's own
`salt` and `fast`. `kbox run` with `--dry-run` prints both in the buffer's
seed recipe. For `x` below, the item's `outputs[0].seed` says `"seed": 7, "salt":
0, "fast": "mix"`. Read them there rather than guess, because a plan with a
`[task]` table draws in full by default
([LAUNCH_PLAN.md](../../kernelscope/docs/LAUNCH_PLAN.md) §1.0). The salt is
the parameter index for seed 0 or 1, and 0 for any other seed. `--expect`
names an output by the plan's parameter name, or by index:

```bash
cat > $OUT/kb.cu <<'EOF'
#include <cuda_bf16.h>
extern "C" __global__ void k_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * 2.0f + 1.0f);
}
EOF
nvcc -arch=sm_120a -cubin -O3 -o $OUT/kb.cubin $OUT/kb.cu
cat > $OUT/kb.toml <<'EOF'
grid = 16
block = 256
[args]
x = { fill = "randn", n = 4096, seed = 7 }
y = { fill = "zero", n = 4096 }
n = 4096
EOF
"$PY" - -o $OUT/want.npy <<'EOF'
import sys, numpy as np
from kerneltools import seed_patterns as sp
x = np.frombuffer(sp.pattern_bytes("randn", "bf16", 4096, seed=7, salt=0, fast="mix"), np.uint16)
xf = (x.astype(np.uint32) << 16).view(np.float32)        # bf16 bits -> f32, exact
np.save(sys.argv[2], sp.bf16_bits_from_f32(xf * 2 + 1))  # f32 -> bf16 bits, round to nearest even
EOF
kbox run $OUT/kb.cubin --plan-file $OUT/kb.toml --source $OUT/kb.cu --expect y=$OUT/want.npy --atol 0 --rtol 0
```

The worker compares those bits, so a bf16 `--expect` is bit-exact (`kbox run`
refuses a tolerance there, so a plan's bf16 `[expected]` needs `atol = 0`
and `rtol = 0`). A plan's `[expected]` otherwise rides with each output's own
tolerance (`tol`), and an explicit `--expect` wins. For a tolerance on bf16,
read the output back (`readback`; `kbox run` with `--json` prints its bytes)
and compare the values in NumPy.

## 10. Run, check, A/B

```bash
kbox run $OUT/k.cubin --plan-file $OUT/k.toml --source $OUT/k.cu --bench
kbox run $OUT/k.cubin --plan-file $OUT/k.toml --source $OUT/k.cu --dry-run
kbox sass ab $OUT/k.cubin --edit 17 "FFMA R9, R5, R2, 1" --auto-stall --remote --plan-file $OUT/k.toml --source $OUT/k.cu --rounds 4
```

- `kbox run` sends one item on the background line and prints the status, each
  output's sha256 and first `--head` values, the benchmark and the GPU (uuid,
  device, SMs). `--expect out=want.npy` checks an output on the worker (so
  does a plan's `[expected]`); a failed expect withholds the timings. Exit 0 ok, 1 an expect or the check launch
  failed, 2 refused. A `.cu` target is built by the server's NVRTC (not a
  `__sass__` source) with `--use_fast_math`; `--no-fast-math` builds it IEEE,
  and the `math` line says which. Every kbox build of a source defaults to fast
  math; an A/B of two maths leads with a warning.
- `--dry-run` prints the request with the cubin bytes elided; `--emit-request
  req.json` (`-` = stdout) writes it whole with no GPU work: its `items` (and
  `gpu_type`) are the arguments of the KernelBox MCP's `submit_cubin_batch` or
  `run_cubin_batch`, so a plan converts once for a caller that only has the MCP.
  It asks the boundary's `server_status` and passes the live run's checks
  (item cap, inline readback budget, `benchmark.samples`), else uses the
  built-in defaults; stderr says which.
- `kbox sass ab` needs equal bytes. Two versions that differ by rounding (bf16,
  a reordered sum) need their own interleaved rounds in one `run_cubin_batch`
  and a NumPy check, as the matched copy of §11 is timed.
- The A/B gates before it times: the nvdisasm gate, equal seeds, every output
  equal byte for byte, each cubin run twice to prove it deterministic (where
  the server has `repeat`); a mismatch withholds the timings (exit 1). It then
  times `--rounds` interleaved rounds (A,B then B,A) into one verdict: PARITY
  within the noise, FASTER, SLOWER, or INCONCLUSIVE with no variance. B is a
  second cubin (§13) or derived from A by `--edit`, `--control`, `--insert` or
  `--delete` through the hazard gate of §13
  ([SASS_EDITING.md](SASS_EDITING.md#remote-run-and-ab-no-local-gpu)).
- Read the `timer:` line before trusting a small difference. One launch per
  event pair ends on the GPU's ~2.05 us tick (RTX PRO 6000), and the tick's
  phase is locked to the L2 preparation before it: undithered, a 1 us change
  reads as 0 or 2 us. So `kbox run` and the remote A/B phase-dither
  one-launch timings by default: a 1-3 tick spin runs first inside the event
  pair, a reference item times it alone, and the `bench:` line is the
  kernel's time per launch (mean less the reference, the kernel plus the
  gap its launch adds in a stream), resolved far below the tick
  (`timer: ... phase-dithered`; `--no-dither` for the raw tick). That gap is
  ~0.7 us for any plain launch and ~2.05 us for a cooperative one, so a null
  twin (the same launch with no work) measures it and the `split:` line gives
  the kernel alone. Differences between arms that launch alike are exact;
  ratios per launch are slightly conservative (pulled toward 1); verdicts and
  `--promote` read the time per launch, a launch's real cost. Compare
  kernels across launch configs, and against a roof (`--bytes`), on the
  kernel alone; `LAUNCH:` flags arms that launch differently. On a server
  with `benchmark.launches`, `--l2-start warm` (or `none`) chains ~200 us of
  launches per sample instead. A benchmark whose check launch after the timed
  ones skipped work is withheld; outputs that change run to run only warn.
  `--bytes N` prints the percent of the copy roof (`kbox_help('machine')`).
  The `power:` line is NVML power over the timed window (50 driver samples a
  second); it is the kernel's only when its note does not say "the window's
  power" (chain launches, or a longer kernel, for that); `--no-power` turns
  it off ([BENCH_POWER.md](BENCH_POWER.md)).
  Before a climb keeps a step, run `--promote 1.01` on fresh rounds, the
  threshold climb itself uses (1 + its default `min_gain` of 0.01). The test
  is a 99% bound above the minimum on the phase-dithered rounds; an undithered
  arm, `--no-dither` or a round that fell back to medians, also gives up one
  timer step. A
  `GUARD` line (a clock gap, the batch yielding, another GPU holder) means
  rerun, and `dropped rounds` (an item another context's time slice hit
  more than once) means fewer rounds were judged.

### Hill-climb: keep only what is faster and still right

When the loop is "try an idea, keep it if it is really faster", `kbox climb`
does the bookkeeping. The ideas are yours; climb never proposes one. A task directory states the kernel's contract once: the
shapes and their launches, a numpy reference with its tolerances, hidden input
variants, and the bytes and flops ([CLIMB.md](CLIMB.md#the-task-format)). On
the saxpy example:

```bash
kbox climb init $K/studio/kernelbox/examples/climb/saxpy --workdir $OUT/climb
cp $K/studio/kernelbox/examples/climb/saxpy/candidates/faster.cu $OUT/cand.cu
kbox climb try $OUT/cand.cu --note "2x float4 per thread, evict-first" -w $OUT/climb
kbox climb status -w $OUT/climb
kbox climb log -w $OUT/climb
kbox climb why -w $OUT/climb --candidate baseline --shape mid
```

- `init` copies the task into the workdir, builds `baseline.cu`, checks it
  and times it: it is the first incumbent. Every repo task is written for
  `sm_120a`, and `init --arch sm_100a --gpu-type B200` climbs it on a B200
  instead: the workdir keeps the arch for every later command.
- `try` builds the candidate and runs its gates in order, stopping at the
  first that fails: build, schedule, signature, correctness (every shape on the args as
  written and on hidden inputs drawn with a secret seed, every output element
  against `ref.py`), poison (outputs filled with NaN before the launch),
  determinism (two launches, the same bytes), then a paired A/B against the
  incumbent on every shape: FASTER, PARITY, SLOWER or INCONCLUSIVE. The
  candidate becomes the incumbent only when it is FASTER by 1% on the target
  shapes, again in fresh rounds, and SLOWER on no shape, target or not. Exit 0 accepted, 1
  correct but not faster, 2 refused by a gate, 3 could not run. The same
  cubin and launch again is a DUPLICATE and is not rerun; `--again` times it
  once more.
- Where the server checks the timed launches (its capabilities list
  `run_cubin_bench_verify`), `remote_run.promote_verdict` makes the
  update on at least 4 fresh rounds. Where it does not, the verdict prints
  `unverified   the server lacks ...` and `log` marks it `?`
  ([CLIMB.md](CLIMB.md#the-promotion-test-and-what-the-server-can-check)).
- The schedule gate refuses, before the GPU, a schedule nobody verified: a
  `__sass__` build that is forced, `exact` with floor findings, or raw words
  (its `--json` says so), a build whose report is missing, and any `.cubin`
  (`kbox sass --allow-hazard` output looks like any other). The refusal lists
  the rows and their fixes. `--allow-unverified` times it anyway, marked
  `UNVERIFIED` in `log`, `status` and `best`; once one is the incumbent,
  every `try` needs the flag until a verified one replaces it
  ([CLIMB.md](CLIMB.md#schedules-nobody-verified)).
- Below NVIDIA's contract on purpose: a `sched(nvidia_mimicry+rows)` block runs
  only the whitelisted rows (today the sm_120a F32 / S32 MMA accumulate
  chain, 1 cycle instead of 29) and is labelled `below_contract`, not
  guaranteed. Climb with `--allow-unverified`; when you stop iterating,
  `kbox climb validate --unsafe` stress-tests the kept incumbent once (five
  occupancy shapes, 2,000 launches each, bitwise against an ultrasafe
  reference; `--max-trust` 15,000 for a release). Never validate per try
  ([CLIMB.md](CLIMB.md#validate-the-kept-incumbent)).
- A candidate may change its launch: a `// climb-launch: grid = cdiv(n, 1024);
  block = 256` line in its source, or `--grid`, `--block` and `--smem`.
- Once the CUDA is reasonable and the next step is SASS, a compute-bound
  incumbent may get one CompileIQ campaign (§12), then its controls on every
  shape: `kbox climb best --launch SHAPE` prints the incumbent's launch as
  `kbox run` flags ([CLIMB.md](CLIMB.md#where-climb-fits-in-the-loop)).
- `status`, `log`, `best` and `show N` read the append-only journal in a few
  hundred bytes; `why` prints ktime's lens for the incumbent (or
  `--candidate`) on one shape (`--ncu` adds an NCU summary; `--ncu-only`
  when ktime cannot instrument the kernel, as for `faster.cu`).

## 11. Find the bottleneck

The order that works: (1) a
measured speed of light (a reference with the same bytes, hints, shape and
timer; `time = fixed + bytes / bandwidth` over 4-6 sizes); (2) explanations as
arms of one batch, one kernel each; (3) NCU for the mechanism, knowing what it
hides; (4) ktime for where warps wait and for tails; (5) only then the SASS.

### The speed of light: a matched copy

A copy that moves the kernel's bytes (reads `a` and `b`, writes `out`, the same
plan) is the floor to beat. Its best grid is not the kernel's, so sweep
it, and time both in one batch, interleaved:

```bash
cat > $OUT/copy.cu <<'EOF'
extern "C" __global__ void copy_ldg(const uint4* __restrict__ a, const uint4* __restrict__ b,
                                    uint4* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += gridDim.x * blockDim.x) {
        uint4 x = a[i], y = b[i];
        out[i] = make_uint4(x.x ^ y.x, x.y ^ y.y, x.z ^ y.z, x.w ^ y.w);
    }
}
EOF
nvcc -arch=sm_120a -cubin -O3 -o $OUT/copy.cubin $OUT/copy.cu
"$PY" - $OUT <<'EOF'
import json, sys
from rsi_core import mcp
from kernelbox import remote_run as rr
out = sys.argv[1]
spec = json.load(open(f"{out}/k.args.json"))["shapes"][0]["args_spec"]
arms = [("k_ldg", "k.cubin", 512)] + [("copy", "copy.cubin", g) for g in (64, 128, 188, 376, 752)]
items, names = [], []
for rnd in range(2):                                  # two rounds, the second reversed
    for name, cubin, grid in (arms if rnd == 0 else arms[::-1]):
        fields, _ = rr.read_target(f"{out}/{cubin}")
        launch = rr.launch_from_args_spec(spec, grid=str(grid), block="128")
        items.append(rr.make_item(fields, launch, benchmark={"benchtime": 0.1}))
        names.append(f"{name} grid {grid}")
with mcp.using("modal"):
    res = mcp.call("run_cubin_batch", {"items": items, "gpu_type": "RTX-PRO-6000",
                                       "priority": "background"}, timeout_s=300)
for name, r in zip(names, res["results"]):
    print(f"{name:16} {r['benchmark']['median_ms'] * 1e3:8.3f} us  {r['gpu']['uuid']}")
EOF
```

On an RTX PRO 6000 (`sm_120a`) k_ldg ran 2.91-2.94 us, the copy 2.88-2.94 us from grid
128 up and 4.9 us at grid 64: at this size both are launch-bound. Repeat at
4-6 sizes for the bandwidth term. The copy is a measured comparator, not a
physical bound: an untuned one can be beaten.

### ktime: where the cycles go

```bash
lineinfo-split ktime $OUT/k.cubin --kernel k_ldg --plan-file $OUT/k.toml --source $OUT/k.cu --quick --classes global-load,mbarrier,barsync --out $OUT
lineinfo-split ktime $OUT/k.cubin --kernel k_ldg --plan-file $OUT/k.toml --source $OUT/k.cu --quick --out $OUT
lineinfo-split ktime-get $OUT/k_ldg.ktime.json --points
lineinfo-split ktime-report $OUT/k_ldg.ktime.json
lineinfo-split ktime-report $OUT/k_ldg.ktime.json --warp-table slowest:4,sample:8 --by-sm
lineinfo-split ktime-sql $OUT/k_ldg.ktime.json .schema
lineinfo-split ktime-sql $OUT/k_ldg.ktime.json "SELECT sm, t_exit, slow_warp, slow_cy FROM sms ORDER BY t_exit DESC LIMIT 5"
```

- ktime reads the clock around every scoreboard and mbarrier wait, runs the
  base kernel and the instrumented shards in one dispatch, and prints a 1-2 KB
  lens: the headline wait, the waiting and producing rows with source lines,
  median and max cycles, each wait's share. A scoreboard join names its
  producers (`join of 61 producers: LDG.E.U16.CONSTANT at 0xa0, 0xb0, 0xc0,
  +58 more (line 112)`; `ktime-get --points` lists them all), a barrier the
  warps it waits for. `--quick` builds one shard, `--classes` times only those
  waits. Every fleet arch from sm_80 to sm_120a (Modal: L4 sm_89, A100-40GB
  sm_80, H100 sm_90a).
- The numeric gate compares the instrumented runs' outputs with the base's
  only for buffers read back (`readback` in the plan, `read_back` in an
  args file), plus a whole-buffer hash. With none, the lens notes "the numeric gate
  compared no outputs": nothing then shows the instrumented kernel computed
  the same results.
- More: `--points '{"force": ["0x110"]}'`, `--loops ring` (every loop firing), `--latency total`,
  `--warps '{"early": 4, "late": 4}'` (then `ktime-get` with `--warps early`),
  `--capture-mode lifetime` (occupancy and tails in `ktime-report`) or `hang`.
- The report states the median warp, and its `## load returns` the bytes
  the captured warps' LDGs returned per time bucket, at each wait's end:
  the shape of the returns over time (ramp, body, tail), not a DRAM rate
  for the roof (`--sm K` for one SM's curves). `--warp-table` lists individual warps
  as TSV under a short legend: entry and exit on one axis, cycles, one gap
  cell per point (the segment that took a slow warp's extra cycles), waits
  per class; `--by-sm` one row per SM (busy share, last exit, slowest warp).
  Select with `slowest:N`, `sample:N` (evenly in entry time), `latest:N`, `sm:K`,
  `cta:A-B` or ids; about 90 B a row. `all@0`, `all@256`, ... page every
  warp; `--warp-cols wait` puts each point's wait in its cell; `--warp-long`
  adds one row per kept loop firing. Past 256 rows or for any other
  question, the legend's last line names the capture's SQL (`ktime-sql`,
  `/mcp ktime_query`). On RMSNorm (`sm_120a`, lifetime) the
  median warp is 16.3 K cycles, but `sample:24` shows 19 K in the first
  wave, 6-15 K until a third of the way in, then 13-27 K (mostly ~20 K).
  `--plan-only` and `--build-only` check the host side with no GPU; a refusal
  exits 3 and fills `--error-file`. Reading captures:
  [HEADLESS.md](../../kernelscope/docs/HEADLESS.md#reading-a-ktime-capture).
- Any other question is SQL: `ktime-sql` queries every warp, point and kept
  firing (tables `warps`, `stamps`, `points`, `ctas` with their wave, `sms`,
  `marks`, ...; `.schema` names every column; `median()` and `pctl()` are
  defined) and answers 50 rows of TSV with a paging line. The first query
  builds the database beside the capture in about 5 s; `/mcp` `ktime_query
  {run_id, sql}` is the same. Worked questions (which SMs finish last and
  where their slowest warps wait; a point's wait by CTA wave; warps whose
  loop body exceeds 2x the median; the segments the slowest 1% lose; each
  wave's span):
  [HEADLESS.md](../../kernelscope/docs/HEADLESS.md#querying-a-capture-sql).

### SASS trace: the values each row wrote

```bash
lineinfo-split sass-trace $OUT/k.cubin --kernel k_ldg --plan-file $OUT/k.toml --source $OUT/k.cu --warps 0,1 --range 12,19 --out $OUT
lineinfo-split sass-trace-get $OUT/k_ldg.sasstrace.json --format jsonl --lanes 0-3 --limit 64 --collapse-uniform
lineinfo-split sass-trace-get $OUT/k_ldg.sasstrace.json --format table --op LDG --as f32 --lanes 0-7
```

It records every write of the rows in `--range` (`LO <= idx < HI`, the volume
lever) for the traced warps (`--warps FIRST,COUNT`, or `--cta 5 --warp all`);
`--capture-mode crash` reads a kernel that faults or hangs. Read it in pages
and filtered: `--dest R2`, `--rows 12:19`, `--op LDG`, `--as bf16x2`, `--list`.
Over `/mcp` the same keys ride `sass_trace` and `sass_trace_get` (`dest`,
`rows: [lo, hi]`, `opcode` (the CLI's `--op`), `as`, `collapse_uniform`), and a page is 64 records
as `rows` by default.

### CUDA trace and explain

```bash
lineinfo-split trace $OUT/k.cu --kernel k_ldg --plan-file $OUT/k.toml --text --out $OUT
sed 's/x \* y + 1.0f/__fmul_rn(x, y) + 1.0f/' $OUT/k.cu > $OUT/k_new.cu
lineinfo-split explain $OUT/k_new.cu --against $OUT/k.cu --plan-file $OUT/k.toml -o $OUT/explain.md
```

`trace` records every source sub-expression's value (`--text`: the LLM
projection; `trace-get <k.trace.json> --lanes 0-7 --iter 0-3` reads a stored
one: its verdict, then the waveform, one line per instance). `explain` bundles where two CUDA versions first diverge and the
dependency chain behind it. Here the edit (an unfused multiply-add) shows as
changed sub-expressions and a STRUCTURAL-ONLY verdict: no matched value
diverges on the traced warp. With `--against` it exits as `trace-diff` does:
0 identical, 1 the two differ (a STRUCTURAL-ONLY verdict too; the bundle was
written), 2 an error, 4 identical over a partial capture, 5 different inputs.

Over `/mcp` nothing is captured twice: the `trace` reply carries the capture
`id`, `total`, the first NaN/Inf and, for a hang, `hang {verdict, stuck}` (the
three biggest groups of warps by where they stopped). Then `trace_get {id}`
pages the waveform (`warp`, `lanes`, `lines`, `iter`), `trace_diff {a, b}`
diffs two stored traces (text: the first divergence and its context), and
`trace_explain {id, against}` is the bundle above without its SASS layers.

### NCU through the KernelBox MCP

```bash
kbox profile $OUT/k.cubin --plan-file $OUT/k.toml --source $OUT/k.cu
kbox profile $OUT/k.cubin --plan-file $OUT/k.toml --source $OUT/k.cu --metrics dram__bytes_read.sum,dram__bytes_write.sum --clock-control none
```

`kbox profile` sends one `profile_cubin_batch` item (any tier) built from
the launch `kbox run` takes, each buffer seeded with the recipe `kbox run`
sends, and prints the `summary_header` and
`summary`. `--section`, `--profile full`, `--cache-control` and `--json`
(the item, elided, and the tool's result) are there too; `--dry-run`
prints the item.

Read `summary_header` first: it states the frame. The SM clock is `base` by
default (`clock_control`) and measured (`measure_clock`, on by default): quote
`report.clock.ghz`. `cache_control` `all` (default) flushes and invalidates the
caches before every replay pass, `none` starts each pass from the last;
`replay_mode` is `kernel`. The summary has `sm_cycles_active_min/avg/max` (a
tail) and `dram_bytes_read/write`. `dram_bytes_write` counts what DRAM took
during the kernel: L2 is write-back (128 MB on the RTX PRO 6000), so output
still dirty in L2 at the end is not counted (a 32 MiB output showed ~17 KiB).
Judge stores by their logical bytes over the time. NCU cannot see a kernel's
starting L2 state, which the benchmark prepares its own way (`l2_mode`): when
the two disagree, suspect the start states before the noise. More:
`kbox_help('profile_cubin')`.

Read the width metrics in every profile before concluding a kernel is
latency-bound: `smsp__sass_average_data_bytes_per_sector_mem_global_op_{ld,st}.pct`
(under 90 % means a flood of narrow accesses: find them in the SASS) and
`l1tex__t_sectors_*` against `l1tex__t_requests_*` (sectors per request show the
width mix), and count load instructions per FMA in the inner loop. SOL
percentages and stall reasons cannot show a width problem, because
`long_scoreboard` grows the same when L1 is clogged with narrow requests as when
DRAM is slow, and LSU cost is per instruction slot and per sector, not per byte.
Pass these names with `--metrics`.

`/usr/local/cuda-X.Y/bin/ncu` is NVIDIA's wrapper script, which runs the newest
Nsight Compute installed under `/opt/nvidia/nsight-compute/`, so a toolkit path
never pins an NCU version (a `KBOX_NCU_BIN` A/B between two toolkit paths
measured one Nsight Compute against itself). To pin one, name
`/opt/nvidia/nsight-compute/<version>/ncu`, and check `ncu_version` in the reply.

## 12. Tune ptxas before editing SASS: CompileIQ

NVIDIA CompileIQ searches ptxas "Advanced Controls": each candidate is an ACF
file that `ptxas --apply-controls` applies to the same PTX, timed on the GPU
against your baseline, with every output byte-identical. A 40-trial campaign
takes 2-8 minutes of wall time and about 90 s of GPU (§3), so run it late: once the CUDA is reasonable (the algorithm
and launch settled, source-level ideas tried) and the next step is SASS. A
winner is a better baseline to edit, and the trial log shows what other
compilations of the same PTX do (registers, spills, time). Skip it for a
memory-bound kernel: it found nothing there. Guide: [COMPILEIQ.md](COMPILEIQ.md).

Budget it. In the measured campaigns every kernel that gained showed its
first jump inside the first generation (trials 1-8). Later generations raised
the search's best by up to 12%, but fresh validation confirmed about 5% at most
([COMPILEIQ.md](COMPILEIQ.md)). So start 24
trials (three generations of 8) without `--out`, follow them with `status ID
--watch`, and `cancel ID` when no trial has reached about 1.005x by trial 8;
`result ID --out` exports a finished campaign.

```bash
nvcc -arch=sm_120a -ptx -lineinfo -O3 -o $OUT/k.ptx $OUT/k.cu
kbox compileiq doctor
kbox compileiq start --ptx $OUT/k.ptx --plan-file $OUT/k.toml --source $OUT/k.cu --benchtime 1 --trials 24 --seconds 900 --dry-run
kbox compileiq start --ptx $OUT/k.ptx --plan-file $OUT/k.toml --source $OUT/k.cu --benchtime 1 --trials 24 --seconds 900
kbox compileiq status ID --watch                 # cancel ID if nothing reaches ~1.005x by trial 8
kbox compileiq result ID --out $OUT/ciq
nvcc -arch=sm_120a -cubin -lineinfo -O3 -Xptxas --apply-controls=$OUT/ciq/winner.acf -o $OUT/k_ciq.cubin $OUT/k.cu
kbox sass ab $OUT/k.cubin $OUT/k_ciq.cubin --remote --plan-file $OUT/k.toml --source $OUT/k.cu --rounds 8
```

- `start` takes `kbox run`'s launch (`--plan-file`, or `--args`). The baseline is this host's ptxas build
  of the PTX, the untuned build (or `--cubin`). Every buffer must stay
  byte-identical (`--compare 2` narrows that). `--dry-run` checks the request
  and calls no server. `start --out` (or `result ID --out`) waits, prints a
  line per trial (search speedup, registers, spills) and a summary, and writes `summary.json`,
  `evidence.json` and `kernel.ptx`. Only a validated winner adds `winner.acf`,
  `winner.cubin`, `apply.sh`, the untuned `default.cubin` and the SASS change.
- A winner must beat the baseline in fresh paired rounds (the 99% interval
  above `--min-speedup`, default 1.01). "no validated improvement" is a
  normal answer, usually for a kernel already at its memory bound.
- The ACF is opaque: nothing names the controls it sets. Learn from the
  effect: the trial lines, `summary.json` and its `sass` block (instruction
  count, opcode mix, static stall cycles).
- `result ID --out DIR --trials top:3` also exports the trials' cubins, a
  `trials.tsv` and their SASS change. Usually not needed; read them when a
  big jump needs explaining ([COMPILEIQ.md](COMPILEIQ.md#every-trials-sass)).
- A winner fits one PTX, one launch and one ptxas. The `nvcc` line rebuilds
  it only from the same PTX (same source, `-D`, flags); another shape needs its
  own A/B, where the gain may shrink to nothing. The export says whether this
  host's ptxas rebuilds the winner's SASS.
- Each trial's dispatch counts against the server's 30 GPU requests a minute
  per credential. The server waits a refusal out and then paces the campaign
  at half that rate. One without that fix fails the campaign on
  "Rate limit exceeded": keep `--benchtime 1` there, and
  `kbox compileiq validate ID` recovers its best candidate. One campaign per
  session runs at a time; another start queues, prints its place in line
  and starts by itself: `kbox compileiq list`, `status ID --watch`,
  `cancel ID`.

## 13. Edit the SASS

Read [the SASS guide](../../kerneltools/python/kerneltools/guides/sass.md) before
your first edit: the SM's performance model, the scheduler presets, and the
tricks and traps measured on B200, B300 and RTX PRO 6000. Both MCP servers serve
the same file as a help topic (`help {topic: "sass"}`, `kbox_help('sass')`), and
[the B200 and B300 guide](../../kerneltools/python/kerneltools/guides/b200.md) as
`help {topic: "b200"}` and `kbox_help('b200')`: when an edit beats ptxas there, and
the measured limits.

Each way checks its control words with the scheduler of record and its bytes
with the nvdisasm oracle, or refuses with the reason and the fix.

Write each instruction as nvdisasm prints it, every source operand included:
`FFMA R1, R2, R3, RZ`, not `FFMA R1, R2, R3`; `ISETP.GE.AND P0, PT, R5, UR5,
PT` with its trailing PT. A short form that leaves a source out refuses
(`ElidedSourceError`): the assembler would fill it with RZ, URZ or PT, which
changes the result (on sm_80 `DFMA R4, R2, R6` read as R2 * URZ + R6). The
refusal names the operand and the full spelling. Only a discarded destination
may be left out (`IADD3 R4, R2, R3, RZ` for sm_120a's `IADD3 R4, PT, PT, R2,
R3, RZ`).

**Inline SASS.** `ki.cu` writes the multiply-add as a `__sass__` block whose
`else` states its meaning in CUDA; build it, A/B it against the plain build,
and trace the block against its `else`:

```bash
cat > $OUT/ki.cu <<'EOF'
extern "C" __global__ void k_ldg(const float* __restrict__ a, const float* __restrict__ b,
                                 float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i], r;
    __sass__(in(x), in(y), out(r)) {
        FFMA $r, $x, $y, 1
    } else {
        r = x * y + 1.0f;
    }
    out[i] = r;
}
EOF
lineinfo-split inline-sass $OUT/ki.cu --arch sm_120a -o $OUT/ki.cubin --json $OUT/ki.json
kbox sass ab $OUT/k.cubin $OUT/ki.cubin --remote --plan-file $OUT/k.toml --source $OUT/k.cu --rounds 4
lineinfo-split trace $OUT/ki.cu --kernel k_ldg --scope block --plan-file $OUT/k.toml --out $OUT
```

The block trace takes the plan's launch (`--plan-file`) or `--grid/--block`.
The default preset, `nvidia_mimicry` (old name `exact_safe`), is NVIDIA's
predicted spacing plus measured floors that only raise a stall (`--mode exact`
has none; `conservative` keeps NVIDIA's tightest spacing; `KG_SCHED_DEFAULT`
sets the default for every tool); a span you write (`{S4 W1}`) is kept, or
refused below a floor. Exit 0 pass, 2 unavailable, 1 refusal with a code and its fix
([INLINE_SASS.md §10](../../kernelscope/docs/INLINE_SASS.md#10-when-the-tool-says-no)).
The block trace runs the SASS and the `else` on one GPU and diffs only the
blocks' values ([§15](../../kernelscope/docs/INLINE_SASS.md#15-tracing-a-block)).

**The whole kernel as text.**

```bash
kbox sass text-edit $OUT/k.cubin --dump-only --ctrl --text-out $OUT/k.sass
kbox sass text-edit $OUT/k.cubin --from-file $OUT/k.sass --ctrl --ctrl-mode pins --check
kbox sass text-edit $OUT/k.cubin --from-file $OUT/k.sass --ctrl --ctrl-mode pins -o $OUT/k3.cubin
```

One row per line, `[0x110] {S5 Y W- R- B4} FFMA R9, R2, R5, 1;`; `[NEW]` rows
insert. `--ctrl-mode auto` (default) schedules changed and new rows, `pins`
keeps each span you changed or marked `{!...}`, `manual` every span. `--check`
writes nothing and judges the spans as written, the way `pins` and `manual`
apply them. Its first stderr line is the apply's verdict: `refused: <the
finding and its fix>` or `ok`. The JSON's `gate` has the same verdict, and
`gate.input` lists what the input cubin already carries. The apply keeps
those, and both print a `WARNING` for them. KernelScope's `sass_textedit`
check of a text that changes the kernel gives them as one line of `warnings`,
with their count and the first, and the whole list as `input_findings`. Rows
the apply's scheduler
places (a `[NEW]` row without a span; under `pins` also a changed row whose
span you left alone) hold `gate.pending` findings, not a refusal. Under
`auto` the apply ignores edited spans, so a span that would refuse as written
checks `ok` with `gate.as_written: "refuse"`, and so does a refusal under
`--allow-hazard` (`gate.allowed`), which the apply writes anyway. A deletion the apply refuses fails `--check` too,
and so does an edit that breaks the sm_120 LDGSTS fill rule, in every mode
([SASS_EDITING.md](SASS_EDITING.md#the-ldgsts-guard)).
**Virtual registers.** Rows may name registers by role, and the edit picks
physical ones before it assembles, with the same allocator and the same
refusals as KernelScope's `sass_textedit` (one implementation,
`kerneltools.vsass_edit`). `V0` is any R register, `D0` an aligned pair
(`D0`, `D0.y`), `Q0` a quad (`.y`, `.z`, `.w`), `UV0` a uniform register
and `VP0` a predicate; `.vreg acc V` names one, and `.set i = 0` with `V{i}`
or `R{i*2}` and `.repeat 4 as i ... .endrepeat` generate rows:

```text
.vreg acc V
[NEW] MOV acc, 0x3f800000 ;
[NEW] FFMA acc, acc, R4, acc ;
```

A name gets a register the kernel never uses, else one whose live ranges
never meet it, else the edit refuses. `--vsass-pressure grow` raises the
register count instead, and `rename` moves an existing register and prints
every row it changed. `--vsass-dry-run` prints the allocated text and writes
nothing, and `--vsass-report r.json` keeps the allocation as JSON. The
KernelBox MCP's `sass_textedit` takes the same text and `vsass` options for a
cubin you hold. The full language is KernelScope's `help {topic: "vsass"}`.
An applied edit of a cubin compiled on this machine, whose new and changed
rows the default scheduler filled, is recorded verified, as `kbox sass
insert` and MCP `sass_resize` are. Anything else reads unverified, and the
MCP and KernelScope replies say `why` and the `next` step.

**One row.**

```bash
kbox sass text $OUT/k.cubin 17 "FFMA R9, R5, R2, 1" --auto-stall -o $OUT/k2.cubin
kbox sass control $OUT/k.cubin 17 --stall 6 -o $OUT/k4.cubin
kbox sass insert $OUT/k.cubin 17 --sass "NOP" -o $OUT/k5.cubin
kbox sass diff $OUT/k.cubin $OUT/k2.cubin
```

- The hazard gate: control words written as given (`control`, `text`,
  `text-edit` in `pins` or `manual` mode, `insert` with stall or scoreboard
  flags) are checked by the scheduler of record first. A dependency they leave
  short refuses, with the finding and its fix on the first line:
  `refused: [17] FFMA -> [18] STG.E on R9: RAW spacing 1 < floor 5 cycles; fix: ...`.
  `--allow-hazard` writes it anyway: only for a negative control.
- `kbox sass` exit codes match inline SASS: 0 done, 1 the gate refused the
  edit as written (line 1 is the fix), 2 it could not run (bad input, a
  missing tool, the check unavailable, or nvdisasm rejecting the bytes).
- `kbox sass analyze` lists the dependencies the same check calls unsafe,
  and on sm_120 the LDGSTS fill rule's findings, with fixes. The compiler's
  own words can appear there; an edit is refused only for what it adds.
- Without control flags the scheduler places the words. `reschedule` renames
  and reschedules a straight-line region: A/B its output. `diff` first: an
  edit that changed nothing times as a null.

## 14. Where the details live

[HEADLESS.md](../../kernelscope/docs/HEADLESS.md), [INLINE_SASS.md](../../kernelscope/docs/INLINE_SASS.md),
[SASS_EDITING.md](SASS_EDITING.md), [CLIMB.md](CLIMB.md), [SASS_TRACE.md](../../kernelscope/docs/SASS_TRACE.md)
and [MCP_TOOLS.md](../MCP_TOOLS.md).

Tasks to climb on: [bench/sm120](../bench/sm120/README.md) holds nine
`sm_120a` tasks (an LLM-inference op each, with a reference, a baseline and
a measured speed of light). `bench.py run TASK --kernel my.cu` checks a kernel
on fresh inputs, checks every timed shape, and times it, in one batch
([bench/README.md](../bench/README.md)).
