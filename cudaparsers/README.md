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

This fork of [Vivek Panyam's cudaparsers](https://github.com/VivekPanyam/cudaparsers)
changes how the parser handles ELF sections, fatbins and NVIDIA metadata, and adds
the editor. It is distributed under the [Apache License 2.0](LICENSE).
