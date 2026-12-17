# Where the docs are

CUDA Explorer keeps its user docs in this folder and each package's developer docs beside the package's
code. A package's `AGENTS.md` is the short guide for working on it: its commands, its rules and the pages
to read next. (`CLAUDE.md` and `GEMINI.md` beside it only include `AGENTS.md`.)

## Using CUDA Explorer

| Page | What it covers |
| --- | --- |
| [local.md](local.md) | Running CUDA Explorer on your own computer |
| [modal.md](modal.md) | Deploying it on your Modal account |
| [studio.md](studio.md) | A first experiment in the IDE |
| [examples.md](examples.md) | The experiments that come with it |
| [LAUNCH_PLAN.md](LAUNCH_PLAN.md) | Launching a kernel with a plan |
| [optimization.md](optimization.md) | Trying another build or instruction order |
| [assembler.md](assembler.md) | Assembling and decoding SASS without a GPU |
| [isa-forms.md](isa-forms.md) and [corpus.md](corpus.md) | Searching instruction forms and the corpus |
| [clients.md](clients.md) | Using it from a terminal or an MCP client |
| [kernelbox.md](kernelbox.md) | Running KernelBox MCP on Modal |

The IDE also has its own [User Guide](../studio/kernelscope/webui/guide.html).

## Developing CUDA Explorer

[development.md](development.md) explains how to build, test and check a change, and
[releasing.md](releasing.md) how to publish a release's images.
[KTIME_PLAN.md](KTIME_PLAN.md) is the design contract of ktime, the SASS-level timer.

| Package | What it is | Start with |
| --- | --- | --- |
| `studio/kernelscope/` | The studio: the IDE's server, web UI, splitter, inline SASS, traces and timing | [AGENTS.md](../studio/kernelscope/AGENTS.md), [docs/INDEX.md](../studio/kernelscope/docs/INDEX.md) |
| `studio/kernelbox/` | The GPU worker, the `kbox` CLI and the KernelBox MCP server | [AGENTS.md](../studio/kernelbox/AGENTS.md), [GUIDE.md](../studio/kernelbox/GUIDE.md), [docs/AGENT_REFERENCE.md](../studio/kernelbox/docs/AGENT_REFERENCE.md) |
| `studio/kerneltools/` | SASS analysis, editing and scheduling helpers, and the SASS atlas | [AGENTS.md](../studio/kerneltools/AGENTS.md), [docs/AGENT_REFERENCE.md](../studio/kerneltools/docs/AGENT_REFERENCE.md) |
| `studio/numscope/` | Numerical comparison of a kernel's outputs with a reference | [AGENTS.md](../studio/numscope/AGENTS.md), [README.md](../studio/numscope/README.md) |
| `studio/cloud/` | The studio's deployment on Modal | [AGENTS.md](../studio/cloud/AGENTS.md), [docs/AGENT_REFERENCE.md](../studio/cloud/docs/AGENT_REFERENCE.md) |
| `core/` | `rsi_core`, the shared foundation every package imports | [AGENTS.md](../core/AGENTS.md), [README.md](../core/README.md) |
| `cudaparsers/` | The cubin parser and the `cuda-edit` tool | [AGENTS.md](../cudaparsers/AGENTS.md), [README.md](../cudaparsers/README.md) |
| `torchgraph/` | PyTorch graph capture and op dumps | [AGENTS.md](../torchgraph/AGENTS.md), [README.md](../torchgraph/README.md) |
| `scripts/` | Install, build and release scripts | [AGENTS.md](../scripts/AGENTS.md) |
| `sass-isa/viewer/` | The ISA Viewer | [README.md](../sass-isa/viewer/README.md) |

Each package's `docs/` folder holds its longer pages. KernelBox also keeps its MCP help topics, the text an
agent reads through the `kbox_help` tool, in `studio/kernelbox/python/kernelbox/mcp/help/`.
