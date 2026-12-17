# Credits and third-party notices

The [root license](LICENSE) covers this project's contributions, including the published instruction tables and measurements, to the extent that we hold rights in them. The following components retain their own notices and terms.

## Where the project started

CUDA Explorer grew out of three open source projects. It has since become a much larger one, and
little of their code is left, but it would not exist without them. Thank you!

**[CuAssembler](https://github.com/cloudcores/CuAssembler)** by cloudcores showed how to infer
instruction encodings, and we still use many of its names. **[nv_isa_solver](https://github.com/kuterd/nv_isa_solver)**
by Kuter Dinel took that further by probing NVIDIA's disassembler, with a
[parser](https://github.com/kuterd/nv_isa_solver/blob/3640363b7d7f3ddd4a65b67502687d2d5f147d92/nv_isa_solver/parser.py)
based on [CuAssembler's](https://github.com/cloudcores/CuAssembler/blob/96a9f72baf00f40b9b299653fcef8d3e2b4a3d49/CuAsm/CuInsParser.py).
Our instruction set work began as a fork of it. Their Python code has been replaced, but our tools
still follow their names and tables:

* The [operand lexer](sass-isa/regen-rs/crates/sass/src/parser/lex.rs) uses the same
  four names for operand prefixes and the solver's register types, including `SBSET`
  and `gsb`. The [address parser](sass-isa/regen-rs/crates/sass/src/parser/mod.rs)
  lists the same 13 branch and call mnemonics.
* The [modifier rules](sass-isa/regen-rs/crates/sass/src/parser/ast.rs) share 13 base
  data types, six extended integer types, the color and logic modifiers and the grouping
  of 25 instructions whose modifiers depend on position. Our rules add six more
  types for `F2F`, `F2FP`, `HMMA` and `IMMA`.
* Instruction keys such as `FFMA_R_R_R_R`, the base mnemonic followed by the kind of
  each operand, follow CuAssembler's scheme as the solver extends it. A few variant keys
  in the tables keep the solver's `opcode.KEY` form.
* The control-code field names that our decoders use (`stall`, `y`, `r-bar`, `w-bar`
  and `b-mask`, with `reuse` in the tables) are the solver's. We kept its barrier
  labels, which name the read and write barriers the other way round, and the decoders
  document the swap.

An early SM103a table shared 814 variant keys with the solver's
[instruction table](https://github.com/kuterd/nv_isa_solver/blob/3640363b7d7f3ddd4a65b67502687d2d5f147d92/isa.json),
and the example disassembly of 617 of them matched exactly. The current tables share no variant key with it.
A few hundred of each architecture's encoding examples equal instruction words in the solver's table, nearly all
of them opcode words with zero operand fields, as any generator would produce. The precise ancestry of the
earliest data remains uncertain. The [ISA license](sass-isa/LICENSE) keeps Kuter's notice beside ours, and the
MIT notices of [CuAssembler](licenses/CuAssembler.txt) and [nv_isa_solver](licenses/nv_isa_solver.txt) are included.

**[cudaparsers](https://github.com/VivekPanyam/cudaparsers)** by Vivek Panyam gave us our first reader for CUDA
binaries. Our [fork](cudaparsers/) is still under its [Apache License 2.0](cudaparsers/LICENSE). Most of it has
been rewritten, and the cubin editor is new. What remains of the original:

* The [fat binary reader](cudaparsers/src/fatbin.rs) keeps the original's container and
  entry header fields, its magic number and its way of measuring a fat binary. It now
  reads checked byte slices instead of raw pointers.
* The [metadata reader](cudaparsers/src/nvinfo.rs) keeps the original's list of
  `.nv.info` attributes in the same order, with one name corrected and newer
  attributes added, and its record layout.
* The [formatter](cudaparsers/src/format.rs) follows the `cuobjdump`-style output of the
  original's tests.
* The crate root, the [ELF reader](cudaparsers/src/elf.rs) and the
  [cubin module](cudaparsers/src/cubin/mod.rs) replace the original's `lib.rs` and the
  section lookup in its `cubin.rs`.

These six files keep the original's Apache 2.0 header and say what changed. Copyright
2023 Vivek Panyam and 2026 Aroun Demeure.

The solver in turn credits [TuringAs](https://github.com/daadaada/turingas) by Da Yan and
[Yan et al.](https://doi.org/10.1145/3332466.3374520) for its cubin generation and
[Zhang et al.](https://doi.org/10.1145/3018743.3018755) for its original fuzzing
algorithm. Those ideas shaped our early work, though none of their code is included.

## Data sources

The ISA Viewer's [instruction categories](sass-isa/viewer/categories/nvidia_tables.tsv)
pair opcodes with section headings from the Instruction Set Reference in
[NVIDIA CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html).
The table omits instruction descriptions. The viewer and Atlas use short explanations written for
this release. The initial H100, GH200 and GB200 page placement
masks in [the architecture registry](core/rsi_core/arches.py) came from the
`FORCED_HASH` values in CUDA L2 Side Boost (`cuda-side-boost` revision
`c84c790b0c68`, `sideaware_alloc.cu`, line 30). Copyright (c) 2025 Aroun Demeure.
The [MIT license](LICENSE) applies to those contributions. [KernelBox](studio/kernelbox/python/kernelbox/pageside.py) uses the same model to
map existing allocations.

## Bundled code and assets

| Component | What is included |
| --- | --- |
| [Monaco Editor](studio/kernelscope/webui/vendor/monaco/MANIFEST.json) | Microsoft, [MIT](studio/kernelscope/webui/vendor/monaco/LICENSE). The editor bundle also includes [DOMPurify](licenses/DOMPurify.txt), [marked](licenses/marked.txt) and a port of the Node.js path library (Joyent and Node contributors, MIT), which Monaco's [own notices](studio/kernelscope/webui/vendor/monaco/ThirdPartyNotices.txt) cover. [srcide_index.js](studio/kernelscope/webui/srcide_index.js) adapts Monaco's indentation range provider, [srcearly.js](studio/kernelscope/webui/srcearly.js) follows its grammar, color, line break and indentation guide rules, and [launchedit.js](studio/kernelscope/webui/launchedit.js) follows its grammars' string and number rules. |
| [Codicons](https://github.com/microsoft/vscode-codicons) | Monaco's CSS embeds the unmodified [font from VS Code](https://github.com/microsoft/vscode/tree/86f5a62f058e3905f74a9fa65d04b2f3b533408e/src/vs/base/browser/ui/codicons) by Microsoft and contributors. The icons use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [notices](licenses/Codicons.txt) also include the MIT license for code. |
| [Lucide and Feather](studio/kernelscope/webui/icons.js) | Adapted icons. The file credits the Lucide contributors and Cole Bemis, and the ISA viewer's [comment switch](sass-isa/viewer/tipswitch.js) repeats two of them. See the [ISC and MIT licenses](licenses/Lucide.txt). |
| [H5Web viewer](torchgraph/torch_graph/h5web_bundle/THIRD_PARTY_LICENSES.md) | The [license texts](licenses/h5web.txt) cover the locked runtime dependencies, including h5wasm and the HDF5 library compiled to WebAssembly. The graph pages that torch-graph's visualizer writes embed the bundle together with these texts. |
| [KernelBench-Hard and KernelBench-Mega](studio/kernelbox/bench/NOTICE) | Elliot Arledge, MIT. The [benchmark suite](studio/kernelbox/bench/) adapts problem shapes, grading formulas, assumed peaks and published numbers from `benchmarks/hard` and `benchmarks/mega` of kernelbench.com at a pinned commit. Each ported task's README names its upstream path, and the NOTICE holds the license and says what was not taken. |
| [Python MCP SDK](licenses/mcp.txt) | Anthropic, PBC, MIT. [The transport](core/rsi_core/mcp.py) adapts the SDK's server-sent event handler. |
| [Zstandard](https://github.com/facebook/zstd) | The self-host bundle's `bin/zstd`, version 1.5.7, built from its release tarball. Meta Platforms, Inc. and affiliates, [BSD 3-Clause](licenses/zstd.txt). |
| [Rust crates](licenses/rust-crates.txt) | The native tools and libraries are linked with these crates. The file lists each one with its license and copyright notices. |
| [serde_json](sass-isa/regen-rs/vendor/serde_json/) | Vendored with a change to the hash implementation. The [number parser](sass-isa/regen-rs/vendor/serde_json/src/lexical/mod.rs) includes code derived from `lexical`, copyright Alexander Huszagh. The [MIT](sass-isa/regen-rs/vendor/serde_json/LICENSE-MIT) and [Apache 2.0](sass-isa/regen-rs/vendor/serde_json/LICENSE-APACHE) licenses are included. |

The [torch-graph recipes](torchgraph/recipes/) clone Andrej Karpathy's nanoGPT, llm.c and nanochat
(each under the MIT license) from GitHub when they run. The recipes include none of their code. The torch-graph
examples `02_nanogpt.py` and `04_aten_export.py` and the test model `extra-tests/torchgraph/test_repo/model.py`
adapt nanoGPT's model, copyright (c) 2022 Andrej Karpathy, under the MIT license, whose terms are those of the
[llm.c license](studio/kernelscope/examples/llmc/LICENSE).

The [llm.c example](studio/kernelscope/examples/llmc/) includes kernels and headers from
[llm.c](https://github.com/karpathy/llm.c) by Andrej Karpathy under its [MIT license](studio/kernelscope/examples/llmc/LICENSE),
with one marked local edit. Three of those files carry code that llm.c took from others:
`dev_cuda/attention_forward.cu` adapts a kernel of Peter Kim's
[flash-attention-minimal](https://github.com/tspeterkim/flash-attention-minimal) under the
[Apache License 2.0](cudaparsers/LICENSE), `train/llmc/rand.h` implements the MT19937 Mersenne Twister of Makoto
Matsumoto and Takuji Nishimura under its [BSD 3-Clause license](licenses/MT19937.txt), and
`dev_cuda/nccl_all_reduce.cu` and `train/llmc/zero.cuh` copy a short example from NVIDIA's NCCL documentation.
Its captured activations (`data/*.h5`) come from OpenAI's GPT-2 small model, whose
weights OpenAI released under a modified MIT license, run through Hugging Face Transformers. The
[nanochat example](studio/kernelscope/examples/nanochat/) ports three operations of
[nanochat](https://github.com/karpathy/nanochat) by Andrej Karpathy, under its [MIT license](studio/kernelscope/examples/nanochat/LICENSE),
and its captured activations come from nanochat's modules with seeded random weights.
[validate_corpus2.sh](studio/kernelscope/scripts/validate_corpus2.sh) fetches flash-attention-minimal, the CUDA samples
and CCCL at pinned commits when it runs, and [validate_real_kernels.sh](studio/kernelscope/scripts/validate_real_kernels.sh)
fetches llm.c's `dev/cuda` files. Neither script itself includes their code.

The [Triton example](studio/kernelscope/demos/starting/triton_dsl/) includes the
project's vector addition source and its Triton 3.7.1 compiler output for two targets.
The [GPU stress test](studio/kernelbox/python/kernelbox/stress/noise.cu) includes
the CUDA source and its two matching binaries built with CUDA 13.4.92.

The GPU worker ships three CUDA 13.5.37 fat binaries alongside their sources.
[bytes_check](studio/kernelbox/python/kernelbox/bytes_check.cu) checks output bytes,
[seed_mix_fill](studio/kernelbox/python/kernelbox/seed_mix_fill.cu) generates
repeatable inputs and [worker_l2](studio/kernelbox/python/kernelbox/worker_l2.cu)
reads the L2 cache. The [builder](studio/kernelbox/python/kernelbox/_fatbins.py)
also embeds the last binary and its source in the C worker.

Corpus Search contains compiler output from this project's CUDA demos,
[TorchGraph reference kernels](studio/kernelbox/python/kernelbox/ref_kernels/)
and generated PTX examples. Identical source can yield different instructions for
each architecture.

The PTX and cuTile examples include the project's source and compiled output.
The instruction tables retain descriptive strings and measurements from
earlier ISA work. The viewer's encoding examples are generated from the
schema. They illustrate instruction formats and carry no claim of compiler
emission, schedule safety or execution on a GPU. The scheduler uses a
[register classification table](sass-isa/tools/stall/sass_sched/rowrw_trusted.json)
derived from earlier ISA samples and compiler output. Corpus Search draws
its examples from the separate collection described above.

The installer obtains compilers, profilers and other dependencies separately. NVIDIA tools remain subject to the [CUDA Toolkit agreement](https://docs.nvidia.com/cuda/eula/index.html). CUDA Explorer is an independent project.
