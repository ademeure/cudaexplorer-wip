# Deploy CUDA Explorer on Modal

This guide sets up your own private CUDA Explorer in your own [Modal](https://modal.com/)
account. If you'd like to try it first, [www.cudaexplorer.com](https://www.cudaexplorer.com)
is the public deployment and free to use.

You need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a Mac or
Linux computer. The IDE, the compiler, the ISA Viewer and both MCP servers run on Modal
CPUs, and a GPU worker starts only when you run, trace, benchmark or profile a kernel.

## First install

From a clone of this repository, run one command.

```sh
uv run deploy.py
```

If this computer isn't signed in to Modal yet, the command opens Modal's sign-in page and
then shows the workspace it will bill. It installs everything into a Modal environment
called `cudaexplorer` and ends by printing a sign-in link, which it also copies to your
clipboard. Open it to sign in as the owner. The link works once and expires within
10 minutes, or sooner if the IDE goes idle, and whoever opens it first gets in, so don't share it. Next time, or in
another browser, run `uv run deploy.py open` for a new one.
If the install is interrupted, run the same command again and it picks up where it
stopped.

Open `demo_saxpy_fma`, press **Build**, then **Run**, and check the comparison against
the CUDA reference. To work from a terminal or an AI agent, see the
[CLI and MCP guide](clients.md).

A release checkout installs the images that the release published, which takes two to
three minutes. Any other checkout builds every image in your Modal workspace, which takes
about 9 minutes the first time and 2 to 4 minutes after an edit. Editing the guides,
tests, examples or the commands that run on your computer, such as `deploy.py`, keeps the
published images, but a change to anything the server runs means a source build.
`uv run deploy.py check` tells you which one you'll get without touching Modal.

## Choose what runs

| Command | What it does |
| --- | --- |
| `uv run deploy.py` | Install or update. A new installation runs GPU work on an L4. |
| `uv run deploy.py gpus` | List the GPUs this release supports, with their prices. |
| `uv run deploy.py --gpu RTX-PRO-6000` | Switch GPU work to another card. |
| `uv run deploy.py --cpu-only` | Leave out the GPU workers, so you can edit, build and inspect but not run. Use it for a new installation. |
| `uv run deploy.py open` | Print and copy a new sign-in link. |
| `uv run deploy.py idle 10` | Keep the IDE up for 10 minutes after your last request instead of 3. Choose 1 to 360, or leave the number out to see the current setting. |
| `uv run deploy.py info` | List your addresses and the private file that holds your tokens. |
| `uv run deploy.py verify` | Check the services without running a GPU job. |
| `uv run deploy.py stop` | Stop everything and keep your projects. |
| `uv run deploy.py restart` | Start a stopped installation, or replace a running one's containers. It also updates it if you pulled. |

Each installation lives in its own Modal environment. Add `--env my-lab` to any of these
commands for a second, independent installation, and keep adding it for that one.
[KernelBox alone](kernelbox.md) uses `cudaexplorer-kbox`, so it can sit next to the full
installation.

The GPU has to be [available in your Modal workspace](https://modal.com/docs/guide/gpu).
Some instructions exist on only one architecture, so choose the GPU in the toolbar before
you build a kernel you want to measure. To compile without running, choose
**Compile only** in the GPU menu, or **Build for** in a CPU-only installation.

## Enable Blackwell optimization and profiling

Every installation includes Nsight Compute, and profiling works on every GPU. You can
[inspect an optimizer proposal](optimization.md#inspect-an-optimizer-proposal) without a
GPU by compiling for `RTX-PRO-6000`. To benchmark and profile it on that card, check that
your workspace can use it and switch to it.

```sh
uv run deploy.py --gpu RTX-PRO-6000
uv run deploy.py verify
```

Choose the RTX PRO 6000 in the toolbar and rebuild the kernel. Compare the result with
the original before you time it, and in **NCU profile** start with one metric,
`sm__cycles_elapsed.avg`. This card costs about $3.39 an hour, against $0.74 for the L4,
so switch back with `uv run deploy.py --gpu L4` when you're done. To profile on Blackwell
without changing your installation, use a
[separate environment from the terminal](clients.md#profile-one-metric-on-blackwell).

## Which examples will I see?

The published images hold a small set of [examples](examples.md#what-a-new-workspace-holds)
built for the L4, so with another GPU press **Build** to rebuild one for it. An install from
source builds the set for your GPU instead. Every card gets a project with several files and the trace, timeline and
launch plan tutorials. An A100, L4 or newer card adds the multiply-add, control word and
register examples. Hopper adds the inline SASS playground and tour, and Blackwell adds the
SASS editor tutorial. The RTX PRO 6000 and B300 also get a captured Triton example. A
CPU-only install from source builds the examples for `sm_120a`, which you can inspect
without a GPU.

You'll find more under **New kernel**, in **Starters, short examples and
tutorials**. Give one a new name to build a fresh copy without replacing your existing
kernels.

## Keep run history

The IDE keeps your kernels, versions, projects and settings. Runs, traces, Nsight Compute
reports and build files can disappear when it scales down. To keep those too, open the
**console** (`uv run deploy.py info` lists its address), set
**What is kept between restarts** to **Everything** and click **Save settings**. For a
permanent copy, [download your results](studio.md#keep-the-results).

Updates and GPU changes keep your saved projects. After changing the GPU, build your
kernels again before you run them.

## Understand startup and cost

Modal bills GPU time by the second, and CPU, memory and storage on top. At
[Modal's published rates](https://modal.com/pricing) on 16 December 2026, a minute of GPU
time cost about $0.0124 on the L4 and $0.0565 on the RTX PRO 6000, and
`uv run deploy.py gpus` lists the other cards. Rates change, so check Modal's pricing page
and your usage in the Modal dashboard.

A kernel that finishes in microseconds can still use seconds of billed time, because a
worker has to start, compile, warm up and run the benchmark.

Everything scales down by itself when it's idle. The IDE stops after three minutes, the
request router after one, and GPU workers about five seconds after their last job. No GPU
stays reserved, so you don't need to stop anything between sessions.

Your next request starts what it needs again. If that happens too often, keep the IDE up for
longer with `uv run deploy.py idle 10`, or in the **console**. It costs CPU and memory while it
waits, but no GPU. The GPU menu in the IDE sets how long a GPU worker waits for your next run,
and that does cost GPU time.

Your runs from the IDE and from your agents reuse the same GPU workers, which makes a run that
follows another one much faster. That's meant for a deployment that only you use. If you change
it to sign other people in, give each run a container of its own again, as the comments beside
`TRUSTED_AGENTS` in `studio/cloud/bootstrap.py` describe.

### Keep costs predictable

* Build first, and check correctness with a single **Run** on a small input. **Perf**,
  sweeps and profiling run a kernel many times, so save them for when the result is right.
* From a terminal or an agent, [send related checks as a batch](clients.md#check-two-cases-with-one-gpu-request),
  so that they share one GPU worker.
* When you're done, fetch any pending batch results. In the **console**,
  **Release warm GPUs now** lets the workers go early, and **Stop everything now** stops
  the router and the IDE as well. Your next request starts them again.
* New installations restore GPU workers from CPU memory snapshots, which made later cold
  starts on an L4 about 3 seconds faster. Install with `--no-worker-snapshots` to turn
  this off, or with `--worker-snapshots` to turn it on for an older installation.

### Measure an installation

Two fresh installs of the published images took 108 s and 171 s. To time your own, add
`--timing` to an install, an update or `verify`, and it prints one JSON line of timings on
standard error. `uv run deploy.py check --timing` times packing the source, without a
Modal account. The app deployments overlap, so the parts don't add up to the total.
`--verbose` shows each image build step as it runs. To time how fast the services answer
without a GPU job, see [measuring startup](clients.md#measure-startup-without-a-gpu-job).

## Update and recover access

To update, pull the new version and run `uv run deploy.py` again, with the same `--env`
and `--kernelbox-only` options if you used them. The installer deploys what's committed,
so commit your own changes first. Updates keep your projects, tokens and settings, and a
CPU-only installation stays CPU-only until you add `--gpu`. Before you update, check the
time of the last successful save in the **console**, and run `uv run deploy.py verify`
afterwards.

Your tokens live in a private file under `~/.config/cudaexplorer/`, in a folder for each
workspace and environment, and `uv run deploy.py info` shows where. If you lose it or move
to another computer, sign in to the same Modal workspace and run `uv run deploy.py tokens`
to restore it. If the installation is stopped, `uv run deploy.py restart` starts it and
restores the file. Keep tokens out of prompts, shell history, project files and logs. For an
agent, the installer writes a header file for each MCP connection, and the
[CLI and MCP guide](clients.md#6-connect-an-mcp-client) shows how to use it.

### Replace a leaked token

If a token may have leaked, replace it from the computer you installed from.

```sh
uv run deploy.py --rotate-tokens owner
```

`owner` replaces the owner token and signs every browser out, `agents` replaces the tokens
that MCP clients use, and `all` replaces every token. The command updates the installation
too. Afterwards, sign in again with `uv run deploy.py open`, restart your agents and MCP
clients so they read the new files, and export a new agent file for each computer that
used `cx.py agent-file`. Old tokens stop working within a few minutes. If the command fails
partway, run it again.

## Stop a deployment

To take an installation offline, check the last save in the **console** and run this.

```sh
uv run deploy.py stop
```

Your projects and tokens stay, though they still cost a little storage, and
`uv run deploy.py` brings everything back.

To delete an installation for good, download your work first, then delete its Modal
environment. This deletes its projects too.

```sh
uv run --python 3.12 --with modal==1.5.5 modal environment delete cudaexplorer
```

For KernelBox alone the environment is `cudaexplorer-kbox`, and otherwise it's the name you
gave `--env`.
