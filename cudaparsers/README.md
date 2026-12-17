# cuda_parsers

CUDA Explorer uses this Rust library to read CUDA binaries, preserve metadata
during an edit and put the result back in a cubin or fatbin. The `ffi/` crate
exposes a C interface. The main crate also builds the `cuda-edit` command.

With Rust 1.93.1, run these commands from this directory to build and test it.

```sh
cargo build --locked --release --bin cuda-edit
cargo test --locked --release
```

Inspect the included vector-addition kernel without running it. You can do
this offline without a CUDA toolkit or driver.

```sh
src=../studio/kernelscope/demos/starting/triton_dsl/sm_120a/bundle/kernel.cubin
work=$(mktemp -d)
target/release/cuda-edit dump "$src" "$work/dump" --no-disasm
target/release/cuda-edit list "$work/dump"
target/release/cuda-edit apply "$work/dump" "$work/copy.cubin"
cmp "$src" "$work/copy.cubin"
```

The list includes `vadd_kernel`. With no edits, `cmp` should print nothing.
Next, try the [offset map example](TOOLCHAIN.md), see [which edits need
metadata changes](EDITING.md), or [encode an instruction](../docs/assembler.md).

The `examples/` folder holds small programs that use the library directly. Each
one reads a cubin and runs offline.

```sh
cargo run --example inspect      -- file.cubin               # summarize kernels and metadata
cargo run --example edit_sites   -- file.cubin kernel        # the editor's text-offset checklist
cargo run --example inject_nop   -- file.cubin k out.cubin   # prepend a NOP, fixing all offsets
cargo run --example rewrite      -- file.cubin k out.cubin   # the provenance-based rewrite API
cargo run --example fatbin_check -- file.fatbin              # list and decompress fatbin entries
```

`fuzz/` holds a coverage-guided fuzz target for every parser that reads bytes
from a user. It needs nightly Rust and `cargo install cargo-fuzz`, and then
runs with `cd fuzz && cargo +nightly fuzz run parse`.

This fork of [Vivek Panyam's cudaparsers](https://github.com/VivekPanyam/cudaparsers)
changes how the parser handles ELF sections, fatbins and NVIDIA metadata, and adds
the editor. It is distributed under the [Apache License 2.0](LICENSE).
