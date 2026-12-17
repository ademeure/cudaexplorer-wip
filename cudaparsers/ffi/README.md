# `cudaparsers_ffi`

This crate is a C library (`ABI = 6`) of native ports of Python parsers and readers, plus in-memory cubin
helpers. `rsi_core.cudaparsers_native` loads it.

| Entry point | Original or role |
|---|---|
| `cp_abi` | Returns the ABI version (`6`) |
| `cp_source` | Returns the build-input record `build.rs` wrote (`Cargo.toml`, `Cargo.lock`, `src/**/*.rs`), which the loader hashes and checks |
| `cp_free` | Frees a buffer an entry point returned |
| `cp_line_rows` | The `.nv_debug_line_sass` decoder of `sass-isa/tools/corpus_disasm.py` |
| `cp_twin_line_units` | `studio/kernelscope/src/lineinfo_split/twin_listing.py:_decode_line_units_py` |
| `cp_parse_disasm` | `studio/kernelscope/src/lineinfo_split/nvtools_parse.py:_parse_disasm_py` |
| `cp_note_labels` | `nvtools_parse.py:_note_labels_py` |
| `cp_derive_listing` | `nvtools_disasm.py:_derive_listing_py`, with `rsi_core.nvdisasm.plain_of_inline` |
| `cp_twin_elf_tables` | The symbol and relocation tables of `twin_listing.py:_read_elf_py` |
| `cp_device_text` | Whether a file holds callable device code |
| `cp_line_inputs` | The line and PTX sections and relocation symbol names of `corpus_disasm.py:_read_line_inputs_py` |
| `cp_lz4_block` | NVIDIA LZ4-variant fatbin decompression into the caller's buffer |
| `cp_zstd_block` | Zstd fatbin decompression into the caller's buffer |
| `cp_patch_words` | In-memory 16-byte word patching in `.text.<kernel>`, which honours `SUSPENDED_SMS` |
| `cp_dump_cubin_mem` | In-memory ELF64 cubin inspection (`CPDC` v1 wire format) |
| `cp_set_regcount_mem` | In-memory update of `EIATTR_REGCOUNT` and of the register count in `.text.<kernel>`'s `sh_info` |
| `cp_nvinfo_parse` | A strict `.nv.info*` record parser (`CPNI` v1 wire format) |
| `cp_brx_imm` | Decoding of the `BRX`/`BRXU` indirect branch immediate |

A port gives one of three answers: a value, which equals its original's; refused, where its original
raises; or outside, for an input outside its domain. Outside inputs include a non-ASCII listing, a listing
of 2 GiB or more, a number past 64 bits, a decimal number of more than 18 digits, a file that pyelftools may
read otherwise than plainly or that holds a name with a byte past 0x7F or longer than 16 KiB, a file over
512 MiB, and an LZ4 or zstd stream that does not decode to exactly its declared size or that a reference
decoder refuses. On refused and outside the bridge runs the original, so the caller gets the original's
value or its own exception.

`CUDAPARSERS_NATIVE` picks the mode at each call. Unset or `1` runs the port, `0` runs the originals alone,
and `shadow-strict` runs both on every call and raises on any disagreement.

The one dependency is the `zstd` crate, without its default features. `Cargo.lock` pins the same versions
as `cudaparsers/Cargo.lock`. `zstd-sys` compiles the zstd C library that it vendors, so a build needs a C
compiler.

## Build and test

`make cudaparsers-ffi` at the root builds `target/release/libcudaparsers_ffi.so`, and `make native-libs`
builds it with the other native libraries. The library is in the registry of native libraries,
`scripts/native_libs.py` `LIBS`, which the launchers use to build and check every library, and
`extra-tests/core/test_native_lib_lists.py` holds the Makefile's and the studio image's lists to it. The
KernelBox Modal images do not ship the library, so they run the Python originals: every image that ships
`rsi_core` sets `CUDAPARSERS_NATIVE=0` (`modal_shared.IMAGE_ENV`).

`build.rs` records the crate's build inputs in the library, so any `cargo build` stamps it, and the bridge
refuses a library whose record does not hash to the identity of the sources beside it. The identity is a
sha256 over `Cargo.toml`, `Cargo.lock` and every `.rs` file under `src/`, so an edit to anything else here,
this README included, leaves the library current. `CUDAPARSERS_NATIVE_LIB` names another library file,
which is checked against this crate the same way. `cargo test --locked --release` here runs the Rust tests,
and `make native-tests` at the root runs them with the other workspaces.

## Contract

- `cp_abi() -> u32` is the ABI version, which changes with any entry point's arguments or wire format.
  The bridge reads it before it calls any other entry point.
- `cp_source` returns the build inputs `build.rs` recorded: each of `Cargo.toml`, `Cargo.lock` and the
  `.rs` files under `src/`, in sorted order of their path, as the path, a NUL, the byte length in decimal,
  a NUL and the bytes. Their sha256 is the source identity.
- `cp_free(ptr, len)` frees a buffer an entry point returned.
- An entry point returns 0 with its result, or a negative code with no result: -1 bad arguments,
  -2 refused, -3 outside the domain, -4 a panic, -5 an allocation failed. Only `cp_lz4_block` and
  `cp_zstd_block` write into a buffer the caller allocated at the declared size, and they return the code
  only. The zstd decoder's one allocation is its fixed-size context, which the C library reports as null
  when it fails, and that is -5. For these two the bridge reads -5, and a failed allocation of the buffer
  itself, as outside, because their original (cuobjdump) allocates nothing in the caller's process. Before
  it allocates that buffer, the bridge also treats a member as outside when it declares more bytes than its
  compressed bytes could decode to (`_lz4_within_bound` and `_zstd_within_bound` in the bridge).
- `cp_device_text` and `cp_line_inputs` read a whole file, which the bridge reads with one read of its
  size and passes like any other buffer. A file over 512 MiB is outside and is not read, and a path that is
  not a regular file is outside and is not opened. A read that does not return exactly the size the file
  had at its `fstat` is outside, and so is a failed allocation for that read, because the original
  (pyelftools, reading lazily) never holds the whole file.
- Every buffer, vector, map and set whose size the input drives grows through a fallible reservation, so
  a failed allocation there returns -5, and the bridge raises `MemoryError` as the original would.
  Allocations of a fixed size (a panic's payload) and the Rust runtime's own can still abort the process
  if they fail, as they could in any native extension.

## Limits

- The ports give the original's answer for every input, but not in every environment. Under a cgroup
  memory cap an allocation does not fail, because the kernel kills the process instead, so "a failed
  allocation is outside" holds only under an address-space limit.
- A concurrent change to the run's own input is not guarded against. A regular file replaced by a FIFO
  between the bridge's `stat` and its `open` is opened twice, and the original's open can then block.
- The 16 KiB name bound limits each name's scan, not the file's. `cp_device_text` admits and names every
  section before it answers (about 2 GiB of scanning for 65,535 sections, and a later section can make it
  outside where the original has already answered), and `cp_line_inputs` resolves each relocation's symbol
  name with no cache. Neither changes a value.
