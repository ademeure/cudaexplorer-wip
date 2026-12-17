# Use CUDA Explorer from a terminal or an MCP client

This guide shows you how to drive CUDA Explorer from a shell with `cx.py`, or from an AI
agent over MCP, to run kernels, compare versions, and collect traces and profiles.

You need an installation first, [on Modal](modal.md) or [on your own Linux server](local.md).
Run the commands from the root of your clone. They work on a laptop without CUDA.

There are two MCP servers. KernelScope works on your saved projects, the same ones you see
in the IDE, with their versions, SASS edits, runs, traces and profiles. KernelBox takes one
JSON request at a time, CUDA source or a cubin plus a launch plan, and returns outputs,
timings and SASS. It keeps no projects.

Building, reading SASS, editing and comparing all run on CPUs. GPU jobs cost money on Modal,
so the commands below that start one are marked, and so are the tool descriptions.

## 1. Pick the right server

These commands check your installation. They wake the CPU services if needed but never
submit a GPU job. If you installed everything on Modal:

```sh
uv run cx.py status
uv run cx.py --studio tools trace
uv run cx.py --kbox call gpu_catalog
uv run cx.py --kbox call gpu_warm '{"action":"status"}'
```

If you installed only the KernelBox MCP server (`deploy.py --kernelbox-only`), use
`--kernelbox-only` wherever this guide says `--kbox`:

```sh
uv run cx.py --kernelbox-only status
uv run cx.py --kernelbox-only call gpu_catalog
```

`--studio` picks KernelScope and `--kbox` picks KernelBox. A CPU-only installation has only
KernelScope. If you installed with `--env my-lab`, add `--env my-lab` to every command.

`status` also tells you what to pass when you do want a GPU. `studio.backend` and
`studio.default_gpu_type`, for example `modal` and `L4`, are your values for `--boundary`
and `--gpu-type`, and `targets` lists the architectures the compiler supports.

On your own server, add the `--config "$CX_CONFIG"` setting that `local.py` prints (see the
[local guide](local.md#use-the-local-cli-and-mcp-server)). The file it points to holds your
tokens, so keep it private and out of Git.

## 2. Read a tool's inputs

`tools` finds a tool by part of its name, and `describe` prints its input schema:

```sh
uv run cx.py --kbox tools sass
uv run cx.py --kbox describe run_cubin
uv run cx.py --kbox call kbox_help '{"topic":"run_cubin"}'
uv run cx.py --kbox call sass_lookup '{"arch":"sm_120a","opcode":"FFMA"}'
```

The last one reads the measured Blackwell instruction table, which works whatever GPU you
deployed on.

`call` takes the tool's input as one JSON object. For a bigger request, write `@file.json`,
or `-` to read it from standard input. The result is JSON on standard output, and
`--timing` adds elapsed times on standard error.

## 3. Compile and run a small kernel directly

**This uses a GPU, which costs money on Modal.** The checked-in
[scale request](../examples/scale.json) launches one block of 32 threads, and the first 16
write twice their index to an output buffer. It also asks for a short benchmark and the
compiled SASS.

```sh
uv run cx.py --kbox --boundary modal --gpu-type L4 --timing call run_cubin @examples/scale.json
```

On a KernelBox-only installation, replace `--kbox` with `--kernelbox-only`. If you deployed
another GPU, use its name from `gpu_catalog`. On your own server, use `--config`,
`--boundary local` and your card's label.

You should see `ok: true`, and `outputs[0].values` should be
`[0, 2, 4, 6, 8, ..., 28, 30]`. `compiled.cubins[0].sass` holds the instructions with their
control words, and `benchmark.median_us` is the measured time per launch. A kernel this
small is for checking your setup, not for estimating throughput. To tell worker startup and
compilation apart from time spent in the kernel, see
[Read the first GPU request](kernelbox.md#read-the-first-gpu-request).

KernelBox can also check the output for you if you add the expected values and
[ask for a NumScope report](kernelbox.md#check-a-kernel-with-numscope).

### Check two cases with one GPU request

The [batch example](../examples/scale_batch.py) runs the same kernel twice in one request,
with the multiplier set to 2 and then 3. `uv run examples/scale_batch.py` prints the JSON
without sending anything. **The next command sends one paid batch:**

```sh
uv run examples/scale_batch.py |
  uv run cx.py --kernelbox-only --boundary modal --gpu-type L4 --timing call run_cubin_batch - |
  uv run examples/scale_batch.py --check
```

(On a full installation, use `--kbox`.) The last step checks all 32 values and prints:

```text
2 × i passed for all 16 elements. Last value 30.
3 × i passed for all 16 elements. Last value 45.
```

Most of a first request's time is spent getting a GPU and starting a worker. In two runs of
this batch on an L4, each waiting for a new worker, the whole call took 11.6 s and 22.2 s,
while the two kernels ran for 1.3 s and 1.5 s. The wait for a GPU varies a lot, so if a call
seems stuck, [check on it](#when-a-request-takes-a-while) before you retry.

## 4. Inspect the same project as the browser

These examples need the full installation. They use the stock `demo_saxpy_fma` project, so
you can open it in the IDE and follow along. Its CUDA version is the reference, and its
first SASS edit is `patch:demo_saxpy_fma:p1`.

```sh
uv run cx.py --studio call list_kernels '{"limit":3}'
uv run cx.py --studio call get_version '{"id":"demo_saxpy_fma","include":["source"]}'
uv run cx.py --studio call plan '{"name":"demo_saxpy_fma","function":"saxpy","format":"toml"}'
uv run cx.py --studio call sass_diff '{"a":"demo_saxpy_fma","b":"patch:demo_saxpy_fma:p1"}'
uv run cx.py --studio call sass_deps '{"name":"demo_saxpy_fma","function":"saxpy","patch_id":1,"idx":2}'
```

`sass_diff` shows instruction changes and encoding changes separately. Leave out `function`
to compare every kernel the two versions share. `sass_deps` explains the registers and
scoreboards used by one instruction row.

For a project with several files, look at the `project` field in each row of
`list_kernels`. That's the ID the project tools take:

```sh
uv run cx.py --studio call list_kernels '{"limit":50}'
uv run cx.py --studio call project_entries '{"id":"tiny"}'
uv run cx.py --studio call project_load '{"id":"tiny"}'
```

Replace `tiny` with your project's ID. `project_entries` lists its kernels and
`project_load` returns the project with the source of its files.

Two more checks that run on the CPU. The first asks the assembler about one instruction,
and the second asks whether the saved edit can be instrumented for a Warp Timeline:

```sh
uv run cx.py --studio call sass_check '{"arch":"sm_89","text":"FFMA R0, R1, R2, R3;"}'
uv run cx.py --studio call ktime '{"name":"demo_saxpy_fma","function":"saxpy","patch_id":1,"check":true}'
```

`all_exact` says whether the assembler encoded every row, and `blockers` lists anything
that stops a timeline. `uv run cx.py --studio --all-tools tools` shows the less common tools.

You can create projects from here too. The next section uses two fresh
[starters](examples.md#start-with-a-fresh-copy), a multiply-add to compare and a loop to
trace. Build them for the card you'll run on, then refresh the kernel list in the IDE to
see them:

```sh
uv run cx.py --studio call kernel_new '{"name":"my_fma","template":"starter_saxpy_fma","gpu_type":"L4"}'
uv run cx.py --studio call kernel_new '{"name":"my_loop","template":"starter_loopy","gpu_type":"L4"}'
```

If a name is taken, `kernel_new` suggests a `free_name`. Use that name in every later
command for that project.

## 5. Compare, measure and trace

**These commands use the GPU.** Run the correctness comparison first:

```sh
uv run cx.py --studio --boundary modal --gpu-type L4 call run '{"name":"my_fma","function":"saxpy","patch_id":1,"compare":true,"ref":"stated","bench":true,"wait_s":30}'
```

Look at `verdict.pass` and `outcome.note`. The starter compares all 65,536 elements of `y`,
and a pass within tolerance can still show a nonzero `outcome.worst.abs`. Compare
`original.benchmark` with `patched.benchmark`, but expect small differences to be noise. If
`schedule_verdict` says `unverified`, stop and look at the edit before going further.

Once it passes, measure and trace:

```sh
uv run cx.py --studio --boundary modal --gpu-type L4 call ktime '{"name":"my_fma","function":"saxpy","patch_id":1,"quick":true,"wait_s":30}'
uv run cx.py --studio --boundary modal --gpu-type L4 call sass_trace '{"name":"my_fma","function":"saxpy","patch_id":1,"warps":{"first":0,"count":1},"limit":10}'
uv run cx.py --studio --boundary modal --gpu-type L4 call trace '{"name":"my_loop","function":"loopy","scope":"block","warp":0}'
```

`ktime` measures where a warp waits, `sass_trace` follows the machine instructions, and
`trace` follows the CUDA source. Each capture is saved, so you can open it in the matching
pane of the IDE.

### Profile one metric on Blackwell

Every installation includes Nsight Compute. This example deploys a second installation on an
RTX PRO 6000, so check that your Modal workspace can use those GPUs first. **The deploy and
the last two commands cost money.** If you already have an installation on that GPU, skip
the deploy and use its environment name.

```sh
uv run deploy.py --env my-profiles --gpu RTX-PRO-6000
uv run cx.py --env my-profiles --studio call kernel_new '{"name":"profile_fma","template":"starter_saxpy_fma","gpu_type":"RTX-PRO-6000"}'
```

Check that the build's `arch` is `sm_120a` and `inline_sass_patch.patch_id` is `1`. Then run
the correctness check, and go on only if `verdict.pass` is `true` and
`schedule_verdict.state` is `verified`:

```sh
uv run cx.py --env my-profiles --studio --boundary modal --gpu-type RTX-PRO-6000 call run '{"name":"profile_fma","function":"saxpy","patch_id":1,"compare":true,"ref":"stated","wait_s":30}'
```

Then ask for one counter:

```sh
uv run cx.py --env my-profiles --studio --boundary modal --gpu-type RTX-PRO-6000 call profile '{"name":"profile_fma","function":"saxpy","patch_id":1,"profile":"metrics","metrics":["sm__cycles_elapsed.avg"],"wait_s":30}'
```

The answer is in `ncu.metrics["sm__cycles_elapsed.avg"]`. One capture with Nsight Compute
2026.2 reported 8,585.53 cycles for us, but expect it to vary. The profiler can replay a
kernel, so use a normal benchmark when you compare timings.

## 6. Connect an MCP client

To check that a real MCP client can talk to your servers, pipe the settings into the
[Python SDK example](../examples/check_mcp.py). It starts the local adapter for each server,
lists the tools and asks for the first three kernels or the default GPU, without using a GPU.

```sh
uv run cx.py config | uv run examples/check_mcp.py
```

(For a KernelBox-only installation, use `uv run cx.py --kernelbox-only config`.)

The adapter is a small local program that your client starts over stdio. It opens a fresh
HTTP connection for each request, so an idle client doesn't keep your Modal services awake.

### Connect your agent

`cx.py config --for CLIENT` prints the setup for one client. Add the same options you use
for other commands, such as `--kernelbox-only` or `--env`.

| Client | Command | Then |
| --- | --- | --- |
| Claude Code | `uv run cx.py config --for claude-code \| sh` | Nothing. To replace a server you added before, run `claude mcp remove NAME -s user` first. |
| Codex | `uv run cx.py config --for codex >> ~/.codex/config.toml` | Delete any older `[mcp_servers.NAME]` table with the same name. |
| Cursor | `uv run cx.py config --for cursor` | Merge the printed `mcpServers` into `~/.cursor/mcp.json`, or `.cursor/mcp.json` for one project. |
| Anything else | `uv run cx.py config` | Copy `command`, `args` and `env` from one entry into the client's settings for a stdio server. |

The printed settings contain absolute paths to your private files, so keep them out of Git.
Run `config` again if you move the clone.

By default the adapter only allows CPU work, although an agent can still save changes to
projects. To let it start paid GPU jobs, add the GPU options and set the client up again.
Only do this for clients you trust.

```sh
uv run cx.py --boundary modal --gpu-type L4 config --for claude-code | sh
```

Here's a first prompt to try on the full installation:

> List the saved kernels. Read the plan for demo_saxpy_fma and compare its
> current instructions with patch 1. Explain the change in rounding. Leave
> the project untouched and don't launch a GPU.

And one for KernelBox on its own:

> Use gpu_catalog to tell me the default card and its architecture. Read
> kbox_help for run_cubin. Explain which buffers a scale kernel needs and how
> you would check its output. Do not launch it.

A few things worth knowing:

* A first build can take minutes, so the Claude Code and Codex setups give each call up to
  10 minutes, and the Codex setup gives a server 30 seconds to start. A long KernelScope run
  answers `pending` with an `id` after 45 seconds, and the agent then calls `run_result`.
* KernelScope has a big menu of tools. Claude Code loads tool definitions only when it needs
  them, but other clients read them all at the start, which costs about 24,000 tokens for
  KernelScope and 17,000 for KernelBox. Add `--sass-tools` before `config` for a smaller
  KernelScope menu aimed at SASS tuning, or `--all-tools` for every tool. Any tool can still
  be called by name.
* With `--env lab`, the servers are named `kernelscope-lab` and `kernelbox-lab`, so you can
  add several installations side by side. Without `--env` they're `kernelscope` and
  `kernelbox`.

If your client supports remote HTTP servers with headers read from a private file, you can
skip the adapter and use the endpoint and agent header file from the [Modal guide](modal.md).
Your client then handles pending requests itself, and the `--boundary` guard doesn't apply.
In Claude Code, with the **mcp** link from `uv run deploy.py info`:

```sh
claude mcp add-json --scope user kernelscope-http \
  '{"type":"http","url":"MCP_LINK","headersHelper":"cat /path/to/cudaexplorer.kernelscope.headers.json"}'
```

### Use KernelScope from another computer

A second computer doesn't need to sign in to Modal. On the machine where you installed,
save an agent file for KernelScope (for KernelBox, see
[the KernelBox guide](kernelbox.md#use-an-agent-on-another-computer)):

```sh
uv run cx.py --studio agent-file "$HOME/.config/cudaexplorer/studio-agent.json"
```

This file can do whatever your agent can, including spending money on GPUs, so treat it like
a password. Copy it privately to the same path on the other computer, clone this repository
there, install uv, and run:

```sh
agent="$HOME/.config/cudaexplorer/studio-agent.json"
chmod 600 "$agent"
uv run cx.py --config "$agent" status
uv run cx.py --config "$agent" call list_kernels '{"limit":3}'
uv run cx.py --config "$agent" config | uv run examples/check_mcp.py
```

It sees the same projects as the browser. Use `--config "$agent"` where this guide says
`--studio`, and generate the MCP settings with `config` on the computer where the client
runs.

## Measure startup without a GPU job

To see how long an editor or agent waits before it can ask its first question:

```sh
uv run cx.py --timing measure
```

It opens two MCP sessions in a row to each server, labelled `first` and `repeat`, and prints
seconds. `connect_s` includes any cold start, `tool_s` is the status request, and
`elapsed_s` is both. The `router_start` and `studio_start` fields break down how the servers
started, including `studio_start.restore_s` for restoring your saved projects.

For a cold measurement, close browser tabs and other clients, and wait until the Modal
dashboard shows the containers scaled to zero. To include uv's own startup, run
`time uv run cx.py measure`, and if the first run downloaded Python or packages, run it
again before you compare.

To time a GPU request, add `--timing` to the
[scale example](#3-compile-and-run-a-small-kernel-directly) and look at `worker.cold`,
`worker.reused`, `worker.session_s` and `worker.compiled_s`. With `call run` in KernelScope,
`batch.gpu_active_ms` and `batch.modal_queue_ms` give the time on the GPU and in Modal's
queue for the whole batch.

## When a request takes a while

Waiting for a Modal GPU can take much longer than the kernel itself. KernelBox reports this as
`modal_queue_s`, `kbox_queue_s` and `setup_s`.

`wait_s` only limits one wait. It doesn't cancel the job. `cx.py` keeps following a pending
job for up to 510 seconds, and prints a lookup command on standard error. If you stop it,
run that `uv run cx.py ...` line to check on the same job without submitting it again.
`--no-wait` returns the first reply straight away.

An MCP client gets the pending reply itself. For KernelBox, call `batch_result` with the same
`submission_id` and a `wait_s` of 30 or less. For KernelScope, call `run_result` with the
returned `id`. If a connection drops, check `run_status` or `batch_status` before starting
another job, because the first one may still be running. Collect pending results before you
redeploy.

If an example fails, run `uv run cx.py status` and `describe` the tool, and check the
environment and card you passed. If uv says a package is missing from its cache, run
`config` as the user that starts your MCP client. `uv run deploy.py verify` checks which commit is installed.
A reply can carry a refusal even when the connection worked, so look at `ok`, `code` and
`error` before you use the result.
