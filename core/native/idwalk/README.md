# idwalk

`libidwalk` is a Rust `cdylib` with no dependencies beyond `std`. It is the native twin of
`rsi_core.identity`'s tree walk (`walk_tree`) and of the file hashing behind `stat_digests`. The verifier
identity (`kerneltools.sassedit.identity.tree_digest`) walks and hashes its trees through them, and
`core/rsi_core/_idwalk.py` loads the library and decodes its answers.

## Build and test

Run these from the repository root.

```bash
make idwalk-native        # build the library
make native-tests         # the Rust tests of every Cargo workspace, this one included
```

The build needs a stable Rust toolchain (edition 2021) and no crates. It writes
`core/native/idwalk/target/release/libidwalk.so` (`libidwalk.dylib` on macOS), the library that
`rsi_core.identity` loads unless `RSI_IDWALK_LIB` names another.

## Contracts

- **The only path.** With `RSI_IDWALK_NATIVE` unset or `1`, the walk and the hashing run here and nowhere
  else. A library that is missing, cannot be loaded, has another ABI (`ABI_VERSION`) or was built from
  other sources than those on disk raises `rsi_core.idwalk.Unusable` at the first walk or hash, naming
  `make idwalk-native`. Python walks only with `RSI_IDWALK_NATIVE=0`, the legacy path.
- **Python's answer.** Each call answers exactly as its Python twin in `core/rsi_core/identity.py`
  (`_walk_tree_py`, `_hash_files_py` and `_hash`) would, entry order and errors included, so change a twin
  and its Rust together. Paths resolve as Python 3.12's `os.path.realpath` resolves them (the Rust is a port
  of it, not of realpath(3)), and names sort as the file system encoding, UTF-8 or ASCII, orders their
  `str`. Any other encoding raises `Unusable`.
- **Shadow mode.** `RSI_IDWALK_NATIVE=shadow-strict` runs both twins and raises
  `rsi_core.idwalk.ShadowMismatch` on any difference. It is a `BaseException`, as `KeyboardInterrupt` is,
  because a difference is a parity failure and never a result, so no `except Exception` on the identity
  and verdict paths can turn it into an ordinary failure. Each mismatch also records its text, cut to 2,000
  characters, in the process where it happened (`rsi_core.idwalk.take_mismatches()`), so a harness can fail
  a run whose mismatch a thread, a Future or a handler swallowed. A mismatch in another process is recorded
  in that process only.
- **Deep link chains go to Python.** The port resolves at most 32 links nested one inside another (Linux
  itself follows 40), so its stack stays a few KiB deep in any thread. A deeper chain answers `RECURSED`,
  and the glue asks Python's own `os.path.realpath`, whose answer or `RecursionError` depends on the
  interpreter's recursion limit and the caller's depth. So the port resolves up to 32 nested links whatever
  recursion budget the caller has left, where Python raises `RecursionError` only for a caller within about
  35 frames of its limit. Removing the Python twin must turn this fallback into a documented refusal.
- **Sources stamp.** The library carries its own sources (`idwalk_source`), and the loader uses it only
  while they are the files on disk. A library that a process opened stays loaded for the life of the
  process, because ctypes cannot unload one, so after a rebuild a process that holds a stale one says to
  restart.
- **No state between calls.** Hashing threads are scoped to one call, so `os.fork()` is safe. The calling
  thread hashes too, so a thread that cannot start only slows a call, and one that panics fails it.
- **Signals.** A call holds no Python lock, but Python runs a Ctrl-C handler only once the call returns.
