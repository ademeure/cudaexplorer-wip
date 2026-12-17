# Run KernelBox MCP on Modal

KernelBox takes one CUDA or cubin request with a launch plan, runs it on a GPU and sends back
the outputs, timings and SASS. This guide installs just KernelBox in your Modal account, so
your terminal or AI agent can run kernels on GPUs that start on demand. If you also want the
IDE, use the [full installation](modal.md), which includes KernelBox. If you run the IDE on
your own Linux machine with `--gpu`, you already have a
[local KernelBox](local.md#use-the-local-cli-and-mcp-server).

## Install it

You need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a Modal
account. A Mac without CUDA is fine. From the root of a clone, run

```sh
uv run deploy.py --kernelbox-only
uv run deploy.py --kernelbox-only verify
```

The first command signs you in to Modal if needed, shows the workspace it will bill, and
installs KernelBox in its own Modal environment, `cudaexplorer-kbox`. It ends by listing the
commands you'll need next, and `uv run deploy.py --kernelbox-only info` shows the MCP link
and where your two private files are. The second command checks that the server runs your
clone's commit and names the default card, an L4 on a fresh install. Neither runs a GPU job.

## Connect an agent

```sh
uv run cx.py --kernelbox-only config | uv run examples/check_mcp.py
```

This starts a real MCP client, lists the tools and reports the default GPU without starting
one. To set up your own agent, run `uv run cx.py --kernelbox-only config --for claude-code`
(or `codex` or `cursor`), as the [CLI and MCP guide](clients.md#connect-your-agent) explains.
That guide also walks you through your first kernel run. On the full installation, use
`--kbox` instead of `--kernelbox-only` with `cx.py`.

Try asking your agent to "look up FFMA on sm_120a with sass_lookup and explain the result,
without launching a GPU". Agents can only do CPU work until you allow GPU jobs, which cost
money, by adding `--boundary modal --gpu-type L4` before `config`. Only do that for agents you
trust to run code and spend your GPU budget.

## Find what your agent can use

These calls start no GPU.

```sh
uv run cx.py --kernelbox-only call kbox_orient
uv run cx.py --kernelbox-only call server_status
```

`kbox_orient` lists the cards you can pick, the batch limits and some recipes, and says which
tools are `available` to you and what to use `instead` when one isn't. Every Modal
installation can profile with Nsight Compute (`profile_cubin`) and check a kernel against a
PyTorch reference (`run_harness`). Each `run_harness` job runs in a fresh, billed container,
and your own computer doesn't need PyTorch.

## Check a kernel with NumScope

NumScope compares a kernel's output with the values you expect and reports how they differ.
**This command runs one paid GPU job.** It takes the
[scale example](../examples/scale.json), drops its benchmark and compiler listing, and adds the
16 expected values as little-endian 32-bit floats.

```sh
uv run python - <<'PY' | uv run cx.py --kernelbox-only --boundary modal --gpu-type L4 --timing call run_cubin -
import base64
import json
import struct
from pathlib import Path

case = json.loads(Path("examples/scale.json").read_text())
del case["benchmark"], case["return_compiled"]
expected = struct.pack("<16f", *range(0, 32, 2))
case["outputs"][0]["expected"] = {
    "data_b64": base64.b64encode(expected).decode(),
    "atol": 0,
    "rtol": 0,
}
case["numscope"] = {"bitwise": True}
print(json.dumps(case))
PY
```

Look for `ok: true`. For this kernel, `numscope.cases[0].outputs[0].abs.max` should be zero and
`numscope.cases[0].bitwise[0].identical` should be true. You can also
[compare saved outputs offline](local.md#analyze-saved-outputs-with-numscope).

## Read the first GPU request

`--timing` prints client and server times on standard error, and the first request is mostly
startup. In one run on an L4, a cold worker took 10.55 seconds of server time. Modal's queue
took 1.72 seconds and the GPU 17 microseconds, and 8.83 seconds of `setup_s` went to starting
the worker and compiling. For the time a launch takes on the GPU, add a `benchmark` as the
[CLI and MCP guide](clients.md#3-compile-and-run-a-small-kernel-directly) does, and check the
Modal dashboard for what you were billed.

The reply's `worker` section shows where the startup time went.

| Field | Meaning |
| --- | --- |
| `cold` | The request waited for a new worker to start. |
| `warm_at_submit` | A worker was already up when the request arrived. |
| `snapshot` | `taken` if the worker saved a CPU memory snapshot, `restored` if it started from one, `off` if it started without one. |
| `load_s` | Loading the worker's imports, 3.38 seconds in this run. A restored worker repeats the original figure. |
| `session_s` | Setting up the session, including compiling your source, 0.85 seconds here. |

Some of these times overlap, so don't add them up.

## Reuse a worker and check its cost

Starting a worker is the slow part, so share one where you can. A
[batch](clients.md#check-two-cases-with-one-gpu-request) sends up to 64 independent items to
one GPU, and back-to-back calls from your agent reuse a warm worker of the same GPU type.
If you installed the IDE too, its runs share these workers.

The `gpu_warm` tool manages the workers for one card. Checking them doesn't start a GPU.

```sh
uv run cx.py --kernelbox-only --boundary modal --gpu-type L4 call gpu_warm '{"action":"status"}'
```

`window_s` is how long an idle worker stays up, five seconds by default, and `idle_tail_usd`
estimates what that costs. Swap the action for `stop` to stop idle workers now, `boot` to
start a billed worker ahead of your next run, or `reset` to restore the default window.
`{"action":"set","keep_warm_s":2}` changes the window to anything from 0 to 600 seconds,
though Modal won't go below 2, and it lasts until you change it again or redeploy.

## Update or change the default card

To update after pulling a new release, run `uv run deploy.py --kernelbox-only` again. Your
agent credential, default card and snapshot setting carry over.

```sh
uv run deploy.py --kernelbox-only gpus
uv run deploy.py --kernelbox-only --gpu H100
```

The first command lists the supported cards with dated price estimates, and the second
redeploys with an H100 as the default. Neither reserves a GPU, so check that the card is
[available in your workspace](https://modal.com/docs/guide/gpu). To use another card for one
request, just change `--gpu-type`.

| Goal | Command |
| --- | --- |
| Show the MCP link and the private files | `uv run deploy.py --kernelbox-only info` |
| Restore the private files on the machine you installed from | `uv run deploy.py --kernelbox-only tokens` |
| Replace a leaked agent token, then export new agent files | `uv run deploy.py --kernelbox-only --rotate-tokens agents` |
| Take KernelBox offline until you install again | `uv run deploy.py --kernelbox-only stop` |
| Stop KernelBox and start it again | `uv run deploy.py --kernelbox-only restart` |

To remove it for good, delete the Modal environment `cudaexplorer-kbox`.

### Use a separate environment

If you have the full installation, `uv run cx.py --kbox status` already reaches its KernelBox.
To install another standalone KernelBox, add an unused name such as `--env my-kbox` to every
`deploy.py` and `cx.py` command. Its MCP server is then called `kernelbox-my-kbox`, so it can
sit next to `kernelbox` in your agent's settings.

## Use an agent on another computer

If your MCP client speaks Streamable HTTP and can read headers from a private file, run
`uv run deploy.py --kernelbox-only info` and give the client the MCP link and the
`cudaexplorer.kernelbox.headers.json` file it names. That client picks its own GPU and spends
your budget directly.

For a stdio client, export an agent file on the machine you installed from. It grants the
same access as your own agent, paid GPU jobs included, so keep it outside the clone, out of
chat and readable only by you.

```sh
uv run cx.py --kernelbox-only agent-file "$HOME/.config/cudaexplorer/kernelbox-agent.json"
```

Copy it privately to the same path on the other computer, which needs a clone and uv but no
Modal login. Then run

```sh
agent="$HOME/.config/cudaexplorer/kernelbox-agent.json"
chmod 600 "$agent"
uv run cx.py --config "$agent" status
uv run cx.py --config "$agent" config
```

The last command prints that computer's MCP settings. Add `--boundary modal --gpu-type L4`
before `config` to allow paid GPU jobs.

## If something goes wrong

- **The environment is already in use.** Each installation needs its own Modal environment.
  The full installation uses `cudaexplorer` and KernelBox alone uses `cudaexplorer-kbox`, so
  pick another name with `--env`.
- **The first request is slow.** The router sleeps after three minutes without requests, and the
  first GPU request waits for a card. New installs use CPU memory snapshots to start workers
  faster. If snapshots cause trouble, install again with `--no-worker-snapshots`.
- **Another installer is running.** Let it finish. If you stopped one yourself, its lock can
  last up to 65 minutes.
- **The build failed.** The installer shows the end of Modal's log, and the whole log is
  `install.log` next to your private files. Fix the cause and run the same command again.
  `--verbose` prints every step.
- **The client can't connect.** Run `info` and `verify` with the flags you installed with. If
  you deleted `cudaexplorer.json` or the header file, `tokens` restores them. Leave
  `installation.json` next to them.

## Develop kernels on your own GPU

On a Linux machine with an NVIDIA GPU, the `kbox` command reruns a kernel and checks it every time
you save, runs folders of test files, and scores kernels against measured speed-of-light curves.
[studio/kernelbox/README.md](../studio/kernelbox/README.md) explains how to set it up and lists the
tutorial, the benchmark tasks and the precision and operator scripts that come with it.
