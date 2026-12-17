# KernelScope

## What it is

KernelScope (package `lineinfo_split` in `src/lineinfo_split/`, CLI `kernelscope` or `lineinfo-split`) maps
CUDA source to SASS and back, instruments kernels (ktime, SASS trace, CUDA value trace) and edits SASS. The
serve (`kernelscope serve`) answers every op over `POST /api/<op>` and `POST /mcp`, behind the web UI in
`webui/`. `src/lineinfo_split/serve/` and `src/lineinfo_split/ktime/` have their own guides.

## Commands

Run these from the repository root.

- **Test one file.** `make extra-tests ARGS="extra-tests/kernelscope/test_<x>.py"`. KernelScope's tests live
  in `extra-tests/kernelscope/`, and `make test` runs the quick CPU suite, which includes a few of them.
- **Rebuild the trace decoder** ([native/tracedec/](native/tracedec/README.md), which says how to port a
  change) with `make tracedec-native` (`SASSTRACE_NATIVE=0` runs the Python decoder instead).
- **Smoke against a serve of your own**: `kernelscope serve --port 0` with a scratch `--data` and
  `--workdir` (set `KERNELSCOPE_NO_PREWARM=1` under a tight memory cap). Port 8321 is the default serve, so
  never leave smoke kernels on a serve someone else is using.
- **Make a kernel faster.** [docs/optimization.md](../../docs/optimization.md).

## Rules

- **The split's SASS identity is byte for byte.** Never loosen it. Verify every split (`kernelscope verify`)
  and flag any case that is not identical (only the optimized register map is best effort). Quick Split Mode
  shows the original compile's SASS and flags aligned rows in changed functions on a best-effort basis
  ([docs/VERIFY_MODES.md](docs/VERIFY_MODES.md)).
- **Keep the serve on loopback.** Its API compiles and runs posted code unsandboxed, so `--host 0.0.0.0`
  belongs only on a trusted private network. On Linux it accepts only its own Unix account's programs as its
  owner (`serve/principal.py:loopback_peer_is_ours`), so run your browser and agents as that account.
- **Patch the module that reads a name**, not a re-export (`serve/__init__.py`, `splitter.py`, `verify.py`,
  `cli`, `pipeline`), or the test passes with the patch doing nothing.
- **A recorded build's includes and defines** come from `serve/buildmemo.py:source_build`, never from your
  own `-I` or `-D` list.
- **A new kind of work file that must survive a hosted restart** needs `studio/cloud/persist.py:classify` to
  keep it.

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): internals, the task router, invariants, pitfalls,
  environment variables and module maps, for this guide, the serve and ktime.
- [docs/HEADLESS.md](docs/HEADLESS.md): capture verbs and reading captures, a headless session, MCP clients.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the split guarantee and its data flow.
- [docs/WEBUI_MAP.md](docs/WEBUI_MAP.md) and [docs/INDEX.md](docs/INDEX.md): which file owns each UI
  concern, and every design doc (long, so grep it).
