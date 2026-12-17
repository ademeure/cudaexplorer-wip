# cudaparsers: the cubin parser and `cuda-edit`

## What it is

The `cuda_parsers` Rust crate and its `cuda-edit` CLI take a cubin or a fatbin apart and put it back byte for
byte, and rewrite a kernel's code while fixing every stored offset, jump table and line table. The rest of
the repository uses it as the `cuda-edit` subprocess, whose stdout lines the Python callers parse, and in
process through [ffi/](ffi/README.md), which says how to build and test that library.

## Commands

- **Build and test.** `cargo test --locked --release` here. `make native-tests` at the root runs it with the
  other Cargo workspaces.
- **Rebuild the CLI after a Rust change.** Run `make cuda-edit` at the root, and `make cudaparsers-ffi` if you
  touch the FFI library (`CUDAPARSERS_NATIVE=0` runs the Python originals instead). Callers run the built
  `target/release/cuda-edit`, so without a rebuild they test the old binary.
- **After any verb change**, run the callers' tests: `make extra-tests ARGS="extra-tests/kerneltools
  extra-tests/kernelbox/test_doctor_sass.py"`, and `make test`, which covers `extra-tests/core/test_names.py`.

## Rules

1. Keep a no-edit round trip byte-identical for a cubin, a fatbin and a host binary.
2. Fail closed on malformed input. A truncated container or an inconsistent length is an error, never a
   shorter plausible list.
3. Fix every stored text offset in a rewrite, or refuse. Refuse a length change with no provenance map.
4. Change a verb, the dump layout or an `@1` stdout line only with a new version, because Python callers
   parse those lines.
5. Never rename a `USAGE` line, because callers and `kernelbox/doctor.py` detect features by searching it.
6. Change `kernel_file_stem` and the sm_75 edit suspension in Rust and in `rsi_core` together. No test
   compares the two sides.

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): the dump and apply flow, which caller uses which verb,
  entry points, tasks, pitfalls, env and the directory map.
- [TOOLCHAIN.md](TOOLCHAIN.md): the `dump`, edit and `apply` workflow, the manifest and `.map` formats.
- [EDITING.md](EDITING.md): every position-dependent structure, and the contracts of `line-map`,
  `param-append`, `regcount`, `frame-grow`, `cluster-dims` and `compose`.
- [FORMAT.md](FORMAT.md): the binary format.
