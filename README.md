# CUDA Explorer

**[BETA WIP - full release in a few days]**

CUDA Explorer is the world's most over-engineered CUDA editor and the first unofficial
NVIDIA SASS assembler that's feature-complete and (maybe probably kinda) production-grade.
If you’ve used Compiler Explorer, this is basically the “CUDA Assembly Singularity Feature
Creep Edition” version of that!

The quickest way to try it is [www.cudaexplorer.com](https://www.cudaexplorer.com), the
public deployment, which is free to use. This repository is everything you need to run
your own private instance, on Modal or on your own computer.

[![CUDA source beside the SASS it became, with pipes, wait barriers and stall counts. Below, an output comparison on an L4 and the ISA Atlas.](docs/cuda-explorer.png)](docs/studio.md)

## Deploy your own on Modal

Everything runs in your own [Modal](https://modal.com/) account, including the IDE, the
compiler, both MCP servers and the GPUs, which start on demand. You need Git,
[uv](https://docs.astral.sh/uv/getting-started/installation/) and a Mac or Linux computer.

```sh
git clone https://github.com/ademeure/cudaexplorer-wip
cd cudaexplorer-wip
uv run deploy.py
```

That's the only command you need. It signs you in to Modal if you aren't already, installs
everything in two to three minutes and gives you a link, which it also copies to your
clipboard. Open the link and you're signed in. It works once and expires within ten minutes,
so it's fine that it stays in your terminal.

The IDE comes with examples and its own documentation, so it takes over from there. These
are the other commands you may need:

```sh
uv run deploy.py open      # a new sign-in link, for next time or another browser
uv run deploy.py stop      # stop everything and keep your projects
uv run deploy.py restart   # start it again, with fresh containers
uv run deploy.py idle 10   # keep the IDE up for 10 minutes after your last request, not 3
```

To update, `git pull` and run `uv run deploy.py` again.

If you only want to run CUDA on Modal GPUs from a terminal or agent, deploy just the
[KernelBox MCP server](docs/kernelbox.md) with `uv run deploy.py --kernelbox-only`.

Modal bills you for what you use. GPU work runs on an L4 by default, at about $0.74 per
GPU hour, and everything scales to zero when idle. The [Modal guide](docs/modal.md) covers
[cost](docs/modal.md#understand-startup-and-cost) and
[other GPUs](docs/modal.md#choose-what-runs).

## Run it on your own computer

You need a clone and [uv](https://docs.astral.sh/uv/getting-started/installation/). The
servers listen only on your computer and are meant for one trusted user. Ctrl+C stops them.

### Just the ISA Viewer, on a Mac or Linux

This needs no GPU, CUDA or account.

```sh
uv run local.py --viewer
```

Open http://127.0.0.1:8765/ a second or two later. You can look up every instruction and
search 33,751 compiled kernels.

### The editor, on a Mac or Linux

`uv run local.py` opens a CUDA and SASS editor with saved revisions and comparisons at
http://127.0.0.1:8764/. It can't compile on a Mac, because NVIDIA's compiler doesn't run
there. To build and run kernels from a Mac, use [Modal](#deploy-your-own-on-modal), or
start the IDE on your own Linux machine as described below, and open it from the Mac with
`python3 local.py --ssh your-server`.

### The whole IDE, on Linux with an NVIDIA GPU

You need x86-64 Linux and [CUDA 13.5.37](docs/local.md#install-cuda-13537), which you can
install without root next to another version.

```sh
export CUDA_HOME=/usr/local/cuda-13.5   # or wherever you installed it
uv run local.py --gpu                   # or --cpu to compile and inspect without a GPU
```

The first start builds the tools and downloads PyTorch, so give it several minutes. Then
open the IDE at http://127.0.0.1:8764/ and the ISA Viewer at http://127.0.0.1:8765/.
`--gpu` also starts both MCP servers. Check the
[GPU requirements](docs/local.md#run-on-a-dedicated-gpu-server) first.

The [local guide](docs/local.md) has the details.

## The rest of the documentation

The IDE has its own documentation for the people using it. In this repository, the
[Modal guide](docs/modal.md), the [local guide](docs/local.md) and the [FAQ](FAQ.md) are for
you. Most of the other files in [docs](docs) are reference for AI agents, so the easiest way
to use them is to point your agent at this repository and ask. `uv run cx.py config` prints
the settings that connect an agent to your deployment.

The [uarch wiki](uarch-wiki/README.md) holds what we measured about how Blackwell GPUs run
instructions, and [agent-wiki](agent-wiki/README.md) pairs a dense version for agents ([agent-wiki/uarch](agent-wiki/uarch/README.md))
with a Pure-SASS and Warp Timeline optimization playbook ([agent-wiki/playbook](agent-wiki/playbook/01-sol-architecture.md)).
AI coding agents working in this repository start from [AGENTS.md](AGENTS.md).

If you'd like to help, start with [CONTRIBUTING.md](CONTRIBUTING.md).

## Architecture support

The assembler covers `sm_75`, `sm_80`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a` and
`sm_120a`. Inline SASS starts at `sm_80`, and Turing has
[editing limits](docs/assembler.md#which-edits-can-i-try).

Vera Rubin (`sm_107a`) supports ordinary CUDA compilation and disassembly only. It hasn't
had enough hardware validation, and I'm keeping it as an independent test of whether the
inference and measurement approach developed on earlier architectures generalises.

## Thanks

CUDA Explorer grew out of three open source projects, and I'm grateful to their authors.
Our SASS parsing goes back to cloudcores' [CuAssembler](https://github.com/cloudcores/CuAssembler),
whose parser Kuter Dinel's [nv_isa_solver](https://github.com/kuterd/nv_isa_solver) built
on. nv_isa_solver showed that instruction encodings can be inferred by probing NVIDIA's
disassembler, and our instruction set work began as a fork of it. Vivek Panyam's
[cudaparsers](https://github.com/VivekPanyam/cudaparsers) gave us our first reader for
CUDA binaries.

Little of their code is left, because CUDA Explorer has since grown into a much larger
project. Our SASS parser still follows CuAssembler's and nv_isa_solver's tables and
naming, and the cubin library is still a fork of cudaparsers.

## License

[MIT](LICENSE), with [Apache 2.0](cudaparsers/LICENSE) for cudaparsers. The
[credits and notices](THIRD_PARTY_NOTICES.md) list what remains of each project and the
licenses for bundled code and data.
