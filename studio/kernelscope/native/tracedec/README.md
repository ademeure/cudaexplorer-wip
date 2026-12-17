# `tracedec`: sasstrace's native decoder

`tracedec` is a Rust `cdylib` with no dependencies that runs the hot loops of KernelScope's SASS trace
reader (`src/lineinfo_split/sasstrace/`), through the ctypes bridge `sasstrace/_native.py`:

- **The ring decoder (`sasstrace.rs`)** reads every traced warp's ring of a read-back buffer, for the
  `vector` (512-byte slots), `ustgr` and `dead` (256-byte slots) profiles, under keep `newest` and keep
  `first`, with `partial` reads. `decode.decode_buffer` checks the buffer's length and header itself, as
  main does, and words every native refusal and note in the Python decoder's words
  (`decode._decode_refusal`). The Python twins are the decoder as it was before the native one, so the shadow modes compare
  the native path with main itself, struct.error included where main reads past the buffer. A ring
  smaller than its slot (a stored document's) holds no slot: keep `newest` reads none natively, as main
  does, and keep `first` runs main's code, which reads a tail at slot -1 there, a bug in main not ported.
  Removing the twin must restore a documented no-slot refusal for that keep `first` case.
  A layout whose integers leave an int64 (one that does not fit its C type, or an offset `sasstrace.rs`
  finds past an int64, `ERR_OFFSET_RANGE`), or whose values are not plain ints (a float stride, say), also
  runs main's code, whose integers are unbounded; removing the twin must turn that dispatch into
  a documented refusal for both cases.
- **The guard scan (`guard.rs`)** is `decode.zero_guard`: the bytes of a guard that differ from its fill.

The decoder hands its records back packed (156 bytes each, `abi.rs` `PackedRecord`), and `decode.py` turns
them into the plain list of `Record` the Python decoder returns, so every caller gets a real list. The page
filter (`page.record_filter`) stays Python: a native filter over the packed records would miss an edit a
caller made to a `Record`, and it saved only about a fifth of a page's time.

The Python twins (`decode._decode_rings_py`, `decode._zero_guard_py` and their helpers) are the legacy
path, kept until they are removed; `git grep -n 'LEGACY('` lists every piece.

## Environment Knobs

- `SASSTRACE_NATIVE` — a legacy switch: `1` (the default, also unset or empty) runs libtracedec; `0` the legacy Python twins; `shadow` runs both and logs a difference; `shadow-strict` raises on one. Other values refuse.
- `SASSTRACE_NATIVE_LIB` — the library to load instead of the build tree's, opened at exactly that path made absolute (never a loader search); a missing or unusable one raises.
- `KSCOPE_FAST_NATIVE` — `1` (default when unset or empty) runs KernelScope's native acceleration entry points in libtracedec (`sassflow`, `bank_timing`, `ktime`, `sassdiff`, `page_fmt`); `0` runs pure Python; `shadow` and `shadow-strict` compare native against Python.
- `KSCOPE_FAST_NATIVE_LIB` — explicit shared library path for `libtracedec` when overriding the default build tree path (`SASSTRACE_NATIVE_LIB` is used when this is unset).

Under `1`, a missing or stale library raises `_native.LibraryError` at the native call ("libtracedec is
missing or stale: run `make tracedec-native`, or set SASSTRACE_NATIVE=0 for the legacy Python path"), and
Python never runs in its place. Both shadow modes need the library too, and return the native result. In
plain `shadow` a difference is a warning on the `kernelscope.sasstrace.native` logger, which Python prints
on stderr when the process set up no logging of its own.

## Freshness

A library loads only when it matches this checkout three ways:

- its ABI version (`abi.rs` `ABI_VERSION`, `_native.py` `ABI_VERSION`);
- its source hash (`abi.rs` `SRC_HASH`, FNV-1a over `src/*.rs`), so it is refused when the crate sources
  are not there to check;
- its port stamp (`REF_SHA`, the sha256 of the syntax trees of the Python twins that `_native.py` `PORTED`
  names, `model.Layout.slots` among them because `sasstrace.rs` computes the slot count itself), so a change
  to a twin refuses the library until the change is ported here.

After changing a twin, port the change to the crate, then stamp it and rebuild:

```bash
cd studio/kernelscope/src && python3 -m lineinfo_split.sasstrace._native --write
make tracedec-native
```

A library that loaded and passed every check stays in use for the life of the process, as the stall tools'
cfgwalk and stallwalk libraries do: deploys restart their processes, so no call checks it again. A missing
library, or one `dlopen` could not load, is tried again at the next call, so building it fixes a running
process. One that loaded and was then refused stays mapped, because CPython never unloads a `CDLL` and
`dlopen` hands back the mapped file for the same path, so its error says to run `make tracedec-native` and
then restart the process.

## Measured A/B

Measured on 2026-12-03 on a 24-core Linux machine under a load of about 19, with a `--release` library, over 95 real stored SASS traces (407.3 MiB of record buffers, 194,379
records). Each trace was decoded, then 4 filters (none, `dests`, `ops`, `rows`) paged over up to 8 warps
(832 pages), in both modes alternately in one process, 5 repeats, and every decode and page was equal. The
times are medians of the repeats, summed over the traces.

| Workload | Python (`SASSTRACE_NATIVE=0`) | Native (`1`) | Gain |
| --- | --- | --- | --- |
| `decode_buffer`, every trace | 2.465 s | 0.794 s | 3.1x |
| `page_of`, 832 pages | 0.896 s | 0.868 s | 1.0x |

Most of the native decode's time is Python making the `Record` objects and their 32-word lane lists from
the packed records, which both decoders must hand back: the same decode took 0.109 s in an
earlier version that kept the records packed. Both modes page through the same Python filter, so their page times
differ only by noise.

## Build and Test

```bash
make tracedec-native
cd studio/kernelscope/native/tracedec && cargo test --release
uv run tests/extra.py extra-tests/kernelscope   # the Python side's tests
```
