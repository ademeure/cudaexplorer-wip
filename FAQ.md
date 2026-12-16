# Frequently asked questions

## Can I try CUDA Explorer without installing anything?

Yes. [www.cudaexplorer.com](https://www.cudaexplorer.com) is the public deployment, and
it's free to use. This repository is everything you need to run your own private instance,
[on Modal](docs/modal.md) or [on your own computer](docs/local.md).

## Where should I start?

To build and run a kernel and see what changed, [deploy on Modal](docs/modal.md) and follow
the [IDE tour](docs/studio.md). To run CUDA from a terminal or an agent without the IDE,
install just [KernelBox](docs/kernelbox.md). To look up an instruction, run
`uv run local.py --viewer`, which needs no GPU or CUDA.

## What works on a laptop without CUDA?

The [offline editor](docs/local.md#edit-and-compare-files-offline), the
[ISA Viewer](docs/local.md#browse-the-isa-without-cuda) with [Corpus Search](docs/corpus.md),
and the [standalone assembler](docs/assembler.md). The editor keeps revisions in your
browser, so come back with the same browser profile, address and port, and download your
files before you clear site data. To compile and run kernels from a laptop, use Modal. It
does the work while your laptop runs the browser, the CLI or your MCP client.

## Why are some ISA Viewer tabs greyed out?

The local viewer reads the instruction tables but runs no NVIDIA tools, so its
**Reference mode** turns off SASS Static Check, Decode, Explain encoding and the Encoding
Lab. Hover over a greyed tab to see why.
[Build `sass` once and start the viewer with `--sass`](docs/local.md#assemble-in-the-offline-viewer)
to bring back Static Check and Decode, even offline. Explain encoding and the Encoding Lab
need the full viewer, in the [Linux IDE](docs/local.md#build-and-inspect-kernels-on-linux)
or on [Modal](docs/modal.md).

## Why does deployment need a Git clone?

The installer packs a committed revision, and a downloaded ZIP has neither the revision nor
the file modes. Clone with Git and run `uv run deploy.py check` from the root. Commit your
own edits first, because the installer only packs what's committed.

## The first request is slow. Is it running?

Probably. After an idle spell the IDE has to start and restore your projects, and a GPU run
can wait for a card. `uv run deploy.py verify` checks the services, and
`uv run cx.py --timing measure` [times the connections](docs/clients.md#measure-startup-without-a-gpu-job).
For KernelBox alone, add `--kernelbox-only` to both. Check a job's status before you submit
another copy.

## Why does the CLI find a different installation?

It uses the Modal workspace and `--env` you give it, so match the ones you installed with,
or pass `--config` with that installation's private JSON file. On your own Linux server, run
the `CX_CONFIG` line that the launcher prints in a second terminal, and keep the launcher
open. The [CLI and MCP guide](docs/clients.md) has the details.

## Where are my changes after an update?

Open the same Modal workspace and environment, and check the time of the last successful
save in the **console**. If changes are still pending, keep the IDE open, download your
sources and wait for the save before you update or stop. If you can't sign in, run
`uv run deploy.py open` for a new link, or see
[update and recover access](docs/modal.md#update-and-recover-access).

If an example has older edits, or a build for another card, make a
[fresh copy](docs/examples.md#start-with-a-fresh-copy) under a new name from **New kernel**.
You keep the old one to compare.

## Where did yesterday's run go?

Select the same project and version in **H5 Explorer**, or expand **show all**. On Modal,
the IDE keeps projects and versions by default, and [run history](docs/modal.md#keep-run-history)
keeps recent results too. If a file holds only the first few values,
[change the buffer settings](docs/studio.md#keep-the-results) before your next run. Neither
setting brings back older data.

## Why does a build work when a run or an edit fails?

The compiler can target a GPU that your installation doesn't have, so choose a matching
card, build again and check the launch plan. Inline SASS needs at least `sm_80` and a
supported assembler table. For `sm_107a`, use **Compile only** with ordinary CUDA and read
the disassembly.

A scheduler refusal means the tool couldn't verify the instruction sequence. Start from the
[working scoreboard example](docs/examples.md#read-a-scoreboard) and change one thing at a
time. A matching output alone doesn't prove that a schedule is safe.

## What do "missing table" and "does not match its pin" mean?

The scheduler expects the exact measurements that came with your checkout.
[Run the local table check](docs/assembler.md#check-the-scheduler-files), and for a refusal
on one architecture, read the [editing limits](docs/assembler.md#which-edits-can-i-try).

## Why does the optimizer report `arch_unsupported` on an L4?

The optimizer uses measurements from Blackwell GPUs. The L4 can still assemble, schedule
and verify inline SASS. You can [try a proposal](docs/optimization.md#inspect-an-optimizer-proposal)
on a CPU by compiling the register example for `RTX-PRO-6000`, but measuring the result
needs that GPU.

## Why can I time a kernel but not profile it?

Every Modal installation includes Nsight Compute, and profiling works there on any GPU. On
[your own GPU machine](docs/local.md#run-on-a-dedicated-gpu-server), `ncu` has to be
installed and your account needs access to the GPU performance counters.

For anything else, see [local troubleshooting](docs/local.md#troubleshooting) or
[report a problem](CONTRIBUTING.md#report-a-problem).
