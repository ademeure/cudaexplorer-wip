# lineinfo-split

**Make `nvcc`/`ptxas` `-lineinfo` precise — then build a kernel lab on top of
it.** A complex CUDA line like

```cuda
c[i] = a[i] * b[i] + d[i] * a[i] - b[i] / d[i];
```

compiles to a dozen-plus SASS instructions (loads, multiplies, FMAs, a divide,
a store) that `-lineinfo` all attributes to the *same* source line. Profilers
can only say "this line is hot" — not whether it's the divide or the loads.

`lineinfo-split` rewrites the source so each primitive operation lands on its
own line with a temporary, **preserving evaluation order and association so
`ptxas` emits byte-identical SASS** — just with operation-granular line
attribution. Every SASS instruction then maps back to the exact character
range of the original sub-expression, and everything else is built on that
foundation:

- **SASS ↔ sub-expression mapping** — hover any sub-expression, see its
  instructions, and vice-versa (char-precise, in the web UI).
- **Register ↔ variable bindings** for optimized code (`-O3` emits *no*
  register debug info at all — the split line table is what makes a static
  mapping possible), plus an exact, cuda-gdb-validated `-G` mode.
- **Runtime value tracing** of every sub-expression — per-warp, per-lane,
  per loop iteration, including partial traces of deadlocked/livelocked
  kernels (captured via a separately instrumented build, never mixed into
  the verified split).
- **Trace diffing** — run a kernel against a reference version and locate the
  first diverging value per thread.
- **`explain`** — a single self-contained markdown bundle (verdict, first
  divergence, dependency chain with values, sources, caveats) that a human
  *or an LLM* can diagnose from with no other context.
- **Library attribution** — for kernels whose device code lives entirely in
  library headers (e.g. CUTLASS), attribute every instruction to the header
  lines that produced it, with the library sources embedded in the artifact.
- **A live loop** — `lineinfo-split serve` recompiles posted source to a fully
  verified artifact in ~1.9 s and refreshes runtime values in ~1.4–2 s
  (measured).

## The guarantee

The splitter is treated as an **untrusted** transform; the **verifier** is the
trusted component. Every split is compiled alongside the original with
identical flags and proven **machine-code identical** at three levels: the
per-function instruction *text* (`nvdisasm -g`), the per-function **128-bit
instruction encodings** (`nvdisasm -g -hex` — scheduling control bits and
branch offsets the text doesn't render), and **every ELF section
byte-for-byte** outside an explicit debug/line-info allowlist (`.debug_line`,
`.debug_str`, `.nv_debug_line_sass`, `.nv_debug_ptx_txt` and their
`.rel`/`.rela`/`.nv.merc` forms — the metadata the split exists to change).
Sections that embed the compile *path* (assert/`__FILE__` strings in
`.nv.global.init`, nvcc module-id symbol names in `.symtab`/`.strtab`) are
accepted only when a control compile — the *original* text at the split
file's path — reproduces the split cubin byte-for-byte outside the allowlist,
and they are listed in the report. `split_verified` returns
either a split verified that way, or — worst case, per statement — the
original unchanged. Never an unverified guess. The second rule: **no silent heuristics** — every result is exact,
verified, or explicitly labeled speculative with its full evidence attached
(the register map's `fused(?)` / `CSE'd(?)` guesses, the unrolling flag, every
caveat in an `explain` bundle).

Measured, reproducible results:

- **55/55 device kernels across 11 real `llm.c` files split machine-code
  identical** (re-validated under the strengthened three-tier check), verified in three configurations: cuda parse mode @ sm_89, cuda @
  sm_103a, and shim parse mode @ sm_89 (`scripts/validate_real_kernels.sh`).
- **112/112 functions identical** on the test corpus (28 files ×
  sm_80/89/90/103a); **60/60** in the 3-kernel × 5-arch × 4-opt-level sweep;
  **16/16 CUDA feature categories clean** in the robustness sweep.
- Corpus 2 (flash-attention-minimal, cooperative-groups samples, cub):
  **271/271 kernels identical** at the pinned expectations
  (`scripts/validate_corpus2.sh`; re-validated under the strengthened check —
  the historical `clock()` divergers are fixed and ratcheted).
- CPU-safe unit tests run without a GPU; toolchain- and GPU-backed integration
  tests skip with explicit prerequisite reasons.
- The `-G` register map once agreed with live cuda-gdb on **320/320** per-lane
  checks. That is a historical measurement, because the `-G` mode has since been
  removed ([docs/REGISTER_MAPPING.md](docs/REGISTER_MAPPING.md)).

## Tour

**The main view** links source lines and sub-expressions to their SASS rows.
Use **Advanced** to open Bindings, Split Source or Project. The Execution
pane’s CUDA trace tab shows recorded values by lane and iteration.

**Bindings as dataflow** — each value's split-form expression, its home
register (or an honest `fused(?)` / `CSE'd(?)` / `no output`), and connected
registers. Here a tiled-GEMM FMA chain: `t22 = t20 * t21` has zero attributed
SASS and is labeled a *speculative, lexical* guess that it fused into `acc` —
never presented as fact:

![bindings dataflow](docs/img/bindings-dataflow.png)

**Value waveform** — one warp, sub-expressions × lanes, in execution order.
Loops unroll in time (`ITER 0/1/2 …`) with per-lane trip counts and
divergence hatching:

![value waveform with loops](docs/img/waveform-loops.png)

**Trace diff** — `stencil_ref` vs `stencil_bug` (one tap index changed). The
banner names the first divergence (thread 2, line 11, `A=10 B=10.5`), red
cells mark each thread's first divergence, and changed sub-expressions with no
counterpart are hatched, not guessed:

![trace diff waveform](docs/img/trace-diff.png)

**Deadlocks are data too** — the partial trace of a kernel that never
returns, ending exactly at the spin: `warp stuck at flag[0] == 0 (line 7)`:

![deadlock waveform](docs/img/waveform-deadlock.png)

**CUTLASS attribution** — a `.cu` with no device code of its own; the emitted
SGEMM kernel (2,352 SASS instructions) lives entirely in CUTLASS headers.
Nothing is split (`0 stmts split`, SASS identical), but every instruction is
attributed to a library-header line and the headers ride along as file tabs —
512 mainloop FFMAs attribute to the one FMA line (74) of `mma_sm50.h`:

![CUTLASS attribution](docs/img/cutlass-attribution.png)

The source shown is NVIDIA CUTLASS 4.2.1, Copyright NVIDIA Corporation, under the BSD 3-Clause license.

## Quick start

Requires the CUDA 13.5 compiler tools (`nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`) plus
libclang 18. Splitting and verification are CPU-side; runtime tracing uses the configured
KernelBox GPU boundary. Most people start the whole studio with `uv run local.py --cpu` or
`--gpu` from the repository root ([docs/local.md](../../docs/local.md)); the command line
below is for scripts and development.

```bash
# From studio/kernelscope, with a Python 3.12 environment that has the studio's packages
# (scripts/venv_requirements.txt at the repository root lists them).
alias lis='PYTHONPATH=src:../../core:../kernelbox/python:../kerneltools/python python3 -m lineinfo_split.cli'

# Split one kernel (shadow tree + JSON provenance map, verified by default):
lis split tests/kernels/complex_math.cu

# Prove SASS equivalence + report the attribution-granularity win:
lis verify tests/kernels/complex_math.cu --arch sm_89

# Build web-UI artifacts for a set of kernels (writes webui/data/):
lis pipeline tests/kernels/*.cu --arch sm_89

# Capture a runtime value trace — the CUDA trace (GPU; handles deadlocks with a partial dump):
lis trace tests/kernels/stencil_bug.cu --block 32

# Diff a kernel against a reference, or emit the LLM-ready bundle:
lis trace-diff --run tests/kernels/stencil_bug.cu --against tests/kernels/stencil_ref.cu
lis explain tests/kernels/stencil_bug.cu --against tests/kernels/stencil_ref.cu -o bundle.md

# SASS trace: every destination write of every SASS row of warp 0 (docs/SASS_TRACE.md).
# It needs a launch plan (or --args), so write a default one first:
lis plan-new tests/kernels/stencil_bug.cu --kernel stencil_bug -o /tmp/stencil_bug.toml --force
lis sass-trace tests/kernels/stencil_bug.cu --kernel stencil_bug --plan-file /tmp/stencil_bug.toml --warps 0

# Offline arbitrary-version workflow: lossless comparison, then bounded
# cross-wave relationship search:
lis compare reference.json current.json -o comparison.json
lis correlate comparison.json --anchor a:17 --against both -o relationships.json

# Serve the UI + the live recompile/trace API:
lis serve --port 8321
```

For a guided editor tour with real captured workloads, run one of the bundled
one-command demos from `studio/kernelscope`:

```bash
make llmc-demo       # GPT-2 kernels and captures on http://127.0.0.1:8410
make nanochat-demo   # compact transformer block on :8411
make deepseek-demo   # FP8/FP4 reference kernels on :8412
```

### Viewer workspace

The main viewer uses a two-lane dockboard: code and analysis panes share the
work lane, while enabling **Waveform** opens it full-width in the bottom dock.
Drag a pane's `⠿` grip (or its toolbar pill) to reorder or move it between
lanes; drag the sashes to resize. The `•••` menu is the keyboard-friendly route
to the same actions and can focus one pane temporarily. Layout choices persist
per viewer URL, and **Layout → Reset workspace** restores the defaults.

Other subcommands: `disasm` (lineinfo-aware disassembly) and
`trace-diff` on prebuilt trace JSONs. Run the tests from the repository root:
`make test` runs the quick CPU checks, and `make extra-tests ARGS="extra-tests/kernelscope"`
the rest of KernelScope's CPU tests ([docs/development.md](../../docs/development.md)).

The developer tools in [`scripts/`](scripts/README.md) measure the studio's speed, check the
web UI, regenerate generated files and check the splitter on real code, and
[`examples/`](examples/README.md) holds the larger worked projects.

## Where this is going

One unified live view for CUDA & SASS kernel iteration — edit source (or
SASS), recompile, rerun, and watch every layer update: the verified split,
attribution, registers, values, control flow, and a latency timeline. It
composes with its sibling projects: KernelBox for execution and sass-isa for
ISA facts.

## Documentation

The user guides are in the repository's [docs/](../../docs/), starting with
[studio.md](../../docs/studio.md). This folder's [docs/](docs/) holds developer
notes on single features, among them [EXPLAIN](docs/EXPLAIN.md),
[CUTLASS](docs/CUTLASS.md), [REGISTER_MAPPING](docs/REGISTER_MAPPING.md),
[MATCHING](docs/MATCHING.md), [VARIANTS](docs/VARIANTS.md) and
[SMOKE_CHECK](docs/SMOKE_CHECK.md).

## License

MIT — see [LICENSE](LICENSE).
