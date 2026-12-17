# core

## What it is

`rsi_core` is the standard-library-only package that every other part of CUDA Explorer imports, so an edit
here reaches all of them at once. It holds the path resolvers, the arch fleet, atomic writes, the SASS
control-word layout and text forms, the env registry, the KernelBox MCP client, the one door to nvdisasm,
the pristine-pair waiver and cache identity. sass-isa tools import it under `/usr/bin/python3` with no
venv, through the `sass-isa/tools/rsi_core` symlink.

## Commands

Run these from the repository root.

- **Test one file.** `make extra-tests ARGS="extra-tests/core/test_<x>.py"`. Core's tests live in
  `extra-tests/core/`, and `make test` runs the quick CPU suite, which includes several of them.
- **Rebuild the identity walker** ([native/idwalk/](native/idwalk/README.md)) with `make idwalk-native`, and
  run its Rust tests with `make native-tests`, which tests every Cargo workspace.
- **See the registered environment names** with `PYTHONPATH=core python3 -m rsi_core env [--unit U]`, and the
  CUDA toolkit this shell resolves with `PYTHONPATH=core python3 -m rsi_core toolkit`.

## Rules

- **Import only the standard library at module level.** A third-party import (the `mcp` SDK, `blake3`) goes
  inside the function that needs it, because a module-level one breaks every sass-isa tool.
- **Read nothing at import time**, the environment included, because the value would freeze for every
  process. The import watch (`rsi_core/_import_watch.py`) is the package's one import-time effect, and
  `rsi_core.toolkit`'s toolkit names are its only import-time reads.
- **Twins.** Change `names.kernel_file_stem` and `edit_suspension` together with cudaparsers
  (`cudaparsers/src/toolchain/manifest.rs` and `cudaparsers/src/suspended.rs`). Change `identity`'s walk
  together with `native/idwalk/` (`RSI_IDWALK_NATIVE=shadow-strict` runs both and raises on a difference).
- **Patching the transport in a test.** Patch a name on `rsi_core.mcp` with `monkeypatch.setattr`, never on
  KernelScope's `kbox_client`, or the test passes with the patch doing nothing. Fake the wire with
  `rsi_core/mcp.py:answered_by` or the `dispatch` seams.
- **Resolvers memoise.** Treat an empty override as unset, and call `paths.clear_cache()` once a resolver's
  proof files change.
- **Keep the README section titles that code cites**, such as "The target arch", "The toolkit epoch", "The
  pristine-pair waiver", "Stand-ins" and "Accepting the compiler's own pairs", because docstrings point at
  them by name.

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): each module and what it owns, task routes and their
  tests, pitfalls, environment overrides and the directory map.
- [README.md](README.md): atomic writes, the MCP transport and how a test patches it, the pristine-pair
  waiver and the accept rule, the target arch, the toolkit epoch, resolver rules and the env registry.
