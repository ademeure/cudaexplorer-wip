# Contributing to CUDA Explorer

Thanks for helping. Almost everything here runs on a Mac or Linux computer without a GPU,
a CUDA toolkit or a Modal account. You need Git, Make and [uv](https://docs.astral.sh/uv/),
which fetches the right Python by itself. Rust is only needed for the native tools.

## Make your first change

1. Fork the repository, clone your fork and run `make test` in its root. The first run
   downloads Python and the test packages, and after that it takes about ten seconds.
2. Look up the code you want to change in [Find the code](#find-the-code), and work on a
   new branch.
3. Run `make test` again, plus the check for your area from [Test a change](#test-a-change).
   To see a UI change in the browser, follow the [development guide](docs/development.md).
4. Commit, push and open a pull request. Say what you changed, how you checked it and on
   which platform. GitHub runs the checks in [Run the tests](#run-the-tests) on Linux, and
   `make test` on macOS as well.

Good first changes are an error message that confused you, a test for a bug you found, a
clearer example or a fix to these guides.

## Run the tests

| Command | What it checks | Time |
| --- | --- | --- |
| `make test` | The SASS parser, the instruction and scheduler tables, cubins, the MCP tools' names and arguments, the local editor and what each installation packs | About ten seconds |
| `make extra-tests` | Everything else in `extra-tests/`. Tests that need `make tools`, Node or PyTorch skip without them, and so do the secret lint's until `make kg-check` has built its judge. | About ten seconds, a minute more with the secret lint |
| `make lint` | The [repository lints](docs/development.md#run-the-repository-lints): no secret, private name or e-mail address in a tracked file, pinned and read-only workflows, whole vendored folders | About a minute |
| `make check-tools` | Builds `sass` and `cuda-edit` and tests them on all seven tables | A minute or two the first time |
| `make native-tests` | `cargo test` in every Cargo workspace | Several minutes the first time |

Choose tests with `ARGS`, for example `make extra-tests ARGS="extra-tests/isa"` or
`make test ARGS="-k depbar"`. Without Make, run `uv run tests/unit.py` or
`uv run tests/extra.py extra-tests/isa`.

If you change an MCP tool's name or arguments on purpose, `make test` fails and lists the
change. Rewrite the record with `UPDATE_SNAPSHOT=1 make test` and commit
`extra-tests/core/mcp_tools.json` with your change, because agents rely on these names.

## Report a problem

Open an issue with the smallest example that shows the problem, the steps to reproduce it,
what you expected and what happened, including the exact message. It also helps to add:

* the commit (`git rev-parse HEAD`), your operating system and your browser or client
* how you installed CUDA Explorer, and the compiler version, GPU and target architecture
  if they matter
* for a numerical difference, the input shape, seed, tolerance, first differing element
  and largest error, and for a timing change, how you measured it and whether it was a
  first or a warm run

Remove account details, private endpoints, tokens and private data first, and remember that
a saved run can contain the original inputs. Never attach an installation record, a headers
file or credentials. For a security problem, follow the
[private reporting instructions](SECURITY.md).

## Find the code

A good way in is to follow one request. On a full installation,
`uv run cx.py --studio describe sass_check` shows its inputs, and `sass_check` in the
operation table leads to its handler. The browser and KernelScope MCP use the same
operations.

| Area | Start here |
| --- | --- |
| GPU-free editor | `local.py` serves `scripts/editor/` and the bundled Monaco editor. |
| IDE | `studio/kernelscope/webui/` is the browser side, and `studio/kernelscope/src/lineinfo_split/serve/op_table.py` maps operations to handlers. |
| Standalone GPU requests | `cx.py` is the client. KernelBox's handlers are in `studio/kernelbox/python/kernelbox/mcp/tools/` and its reference kernels in `studio/kernelbox/python/kernelbox/ref_kernels/`. |
| Machine code | `sass-isa/regen-rs/crates/` reads the tables in `sass-isa/schemas/`, and `cudaparsers/` reads and rewrites cubins. Scheduling starts in `sass-isa/tools/stall/sass_sched/`. |
| ISA Viewer and search | `sass-isa/viewer/server/` serves the viewer, and `sass-isa/search.py` searches the same gallery from the command line. |
| Deployment | `deploy.py` packages a Git commit for Modal, `studio/cloud/` runs the hosted IDE, and `scripts/serve.py` runs a local Linux one. |

## Test a change

Keep a change focused. Start from a failing example, fix it, and check that the original
example and a nearby case work. Put the commands and results in your pull request, with the
platforms or GPUs you tried.

| If you change | Start with |
| --- | --- |
| Browser editing | `uv run local.py --editor`, then `uv run tests/editor.py` in another terminal. |
| ISA Viewer or Corpus Search | `uv run local.py --viewer`, then `uv run tests/viewer.py` in another terminal. Add `--assembly` to the test for the [assembler-backed viewer](docs/local.md#assemble-in-the-offline-viewer). |
| Compilation or the IDE | On Linux with CUDA, `uv run tests/studio.py` in a disposable checkout. |
| The assembler or cubin tools | `make check-tools`, which runs the [table checks](docs/assembler.md#check-all-seven-tables), then `make test`, which uses your build. |
| Other Rust code | `make native-tests CARGO_WORKSPACES=path/to/workspace`. |
| Image packaging | Commit locally, then run `uv run deploy.py check` and `uv run deploy.py --kernelbox-only check`. |

The browser tests need Chromium, and [the local guide](docs/local.md#check-the-installation-in-a-disposable-browser)
shows how to install it. None of these checks starts a GPU job. If a test needs a paid
service, keep it separate and say what it runs.

To try your own assembler in the [offline viewer](docs/local.md#assemble-in-the-offline-viewer),
start it with your build. The Makefile writes `sass` to this path even if you set
`CARGO_TARGET_DIR`, and if you built with Cargo yourself, pass your own binary.

```sh
uv run local.py --viewer --sass sass-isa/regen-rs/target/release/sass
```

The IDE checks the assembler against a pinned build, so follow the
[native development workflow](docs/development.md#pin-a-changed-assembler) to update the pin
in your fork before you deploy.

## Keep changes reproducible

When a change affects code generation, show the input, target, flags and the disassembly
before and after. For scheduling changes, include the verification results as well as the
output comparisons. Say how any new data was produced, with its source, version, license and
notices. Leave out build outputs, caches, personal settings and unrelated generated files.
