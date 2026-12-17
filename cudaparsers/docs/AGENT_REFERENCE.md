# cudaparsers agent reference

The guide ([AGENTS.md](../AGENTS.md)) keeps the commands and rules every session in this directory needs.
This page holds the reference it points to, so read the section a task needs.

## What it is

- A parser and byte-exact serializer for ELF, the per-kernel `.nv.info` attribute records, parameters,
  constant banks, jump tables and DWARF line tables, so that `Cubin::parse(bytes).to_bytes() == bytes`.
- A kernel rewriter that fixes every structure holding an instruction offset, also for a body of a new
  length, and regenerates the `.nv.constant2` jump table when a `BRX` (indirect branch) moves relative to
  its targets. A duplicated body's copied `BRX`s can get their own runs and records, through a `.map`
  file's `jtcopy` lines ([EDITING.md](../EDITING.md#4-review-control-flow)).
- A fatbin reader for plain, LZ4-variant and zstd payloads.
- The rest of the repository uses it as the `cuda-edit` subprocess, and through the
  [FFI library](../ffi/README.md) for a few in-process parsers. No other Cargo crate depends on the library.

## How it works

```
cuda-edit dump BIN DIR   ->  DIR/manifest.{txt,json} + cubin<N>/ (cubin.cubin, <kernel>.bin/.sass/.map)
  the caller edits a .bin (the assembler encodes it, sass_sched checks the schedule)
cuda-edit apply DIR OUT  ->  rewrite_kernel per changed kernel: splice, fix offsets,
                             rebuild jump tables, refuse sm_75 schedule changes
cuda-edit line-map ...   ->  remap DWARF line tables with the caller's provenance map
```

| Verb | Called by |
|---|---|
| `dump`, `list`, `apply` | the SASS editor (`kerneltools/sassedit/apply.py`, `project.py`) and KernelScope's inline SASS (`inline_sass/driver.py`, `patch.py`) |
| `line-map` | `kerneltools/sassedit/apply.py:_rewrite_line_tables` |
| `param-append` | KernelScope's ktime and SASS trace (`ktime/driver/cubin_io.py`, `sasstrace/driver.py`) |
| `regcount` | ktime's builder (`ktime/driver/cubin_io.py:set_regcount`). The SASS editor and inline SASS set the count in Python instead (`kerneltools/sassedit/reschedule.py:set_regcount_bytes`). |
| `frame-grow` | ktime's spill slots (`ktime/driver/cubin_io.py`) |
| `patch-words` | `kerneltools/sassedit/cubin.py`, `suspension.py` |
| `cluster-dims` | `lineinfo_split/cubin_cluster.py` |
| `compose` | the SASS composer (`kerneltools/compose/emit.py`) |

`kernelbox/doctor.py` reads the `USAGE` text. It fails when `dump`, `apply` or `patch-words` is missing, and
warns when `line-map`, `param-append` or `regcount` is.

## Entry points

- The CLI is `src/bin/cuda-edit.rs:main`, built by `make cuda-edit` at the root. Its verbs are `dump
  [--no-disasm]`, `list`, `apply`, `line-map`, `param-append`, `regcount`, `frame-grow`, `patch-words`,
  `cluster-dims`, `compose` and `nvinfo-layouts`. Its `USAGE` text is what callers search.
- The versioned stdout lines are `line-map@1`, `param-append@1`, `regcount@1`, `frame-grow@1`,
  `cluster-dims@1`, `compose@1` and `apply`'s `jtcopy@1`.
- `dump` and `apply` live in `src/toolchain/`. `apply --assembler CMD` runs CMD per kernel with
  `CUDA_EDIT_{KERNEL_NAME,SM,ORIG_BIN,DEST_BIN,MAP}` set, and no caller in the repository passes it.
- The library's entry points are `Cubin::parse`, `to_bytes`, `rewrite_kernel`, `replace_kernel_text`,
  `offset_sites` (the editor's checklist), `set_regcount` and `validate`, in `src/cubin/`.

## Common tasks

| Task | Start at | Proof |
|---|---|---|
| Fix or extend a verb | `src/bin/cuda-edit.rs`, then the module it calls | `cargo test --locked --release` here, then the callers' tests |
| Change a stdout line or verb shape | `src/bin/cuda-edit.rs`, with a new `@N` version | the callers' tests |
| Offset or jump-table bug after a rewrite | `src/cubin/rewrite.rs:Cubin::rewrite_kernel`, `src/jumptable.rs` | the crate's tests, then the SASS editor's tests |
| DWARF line-table rewrite | `src/dwarf_line.rs` | its unit tests |
| Parameter or register-count edit | `src/param.rs`, `cmd_param_append`, `Cubin::set_regcount` | the crate's tests, then ktime's callers |
| Long kernel names in `dump` | `src/toolchain/manifest.rs:kernel_file_stem` and `rsi_core.names.kernel_file_stem` | `extra-tests/core/test_names.py` and the Rust tests |
| Suspend or lift edits on an arch | `src/suspended.rs:SUSPENDED_SMS` and `rsi_core.edit_suspension.SUSPENDED_EDIT_ARCHS` | both sides' tests |

Before a push, also run `cargo clippy --all-targets -- -D warnings` and `cargo fmt --all -- --check`.

## Pitfalls

- A length change with no provenance map refuses, because `cuda-edit` never guesses what moved.
- LZ4 fatbin entries are read, but an edit to one refuses, because there is no compressor.
- `apply` refuses a changed `cubin.cubin` mixed with changed per-kernel `.bin`, `.map` or `.sass` files.
- `patch-words` checks every original word before it writes, and changes only the requested bytes.
- `cuda-edit` never assembles, schedules or checks semantics. Its callers own that gate, which is the
  nvdisasm round trip and `sass_sched`.
- The callers that search the usage text are `kerneltools/sassedit/apply.py:_cuda_edit_supports_line_map`,
  `lineinfo_split/cubin_cluster.py` and `doctor.py`, so a renamed `USAGE` line silently turns a feature
  off.
- `kernel_file_stem` turns a name over 128 bytes into an 80-byte prefix plus an 8-hex-digit hash.
- `dump` runs nvdisasm directly (`$NVDISASM`, else `PATH`), not through `rsi_core.nvdisasm`. Without
  nvdisasm, use `--no-disasm`.
- Prove a rewrite on a GPU through KernelBox, not with a hand-written CUDA harness.

## Env overrides

- `CUDA_EDIT` points consumers at a binary. Otherwise `rsi_core.paths.cuda_edit` walks up to
  `cudaparsers/target/{release,debug}/cuda-edit`, release first.
- `NVDISASM` picks the disassembler `dump` runs. An empty value means unset.

## Directory map

| Path | What |
|---|---|
| `src/cubin/`, `elf.rs`, `nvinfo.rs`, `param.rs` | parse and serialize; `src/cubin/` also rewrites a kernel and remaps its offsets |
| `src/patch.rs`, `jumptable.rs`, `dwarf_line.rs` | same-size word patches (`patch-words`), jump tables, DWARF lines |
| `src/cluster.rs`, `suspended.rs` | `cluster-dims`, and the per-arch edit suspension |
| `src/compose/`, `json.rs` | `compose`, and the JSON reader of `compose` and `line-map` specs |
| `src/fatbin.rs`, `format.rs` | the fatbin container and its payloads |
| `src/toolchain/`, `src/bin/cuda-edit.rs` | `dump`, `apply` and the CLI |
| `ffi/` | the C library of in-process ports ([README](../ffi/README.md)) |
