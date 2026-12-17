# Develop in a fork

Run these commands from a full Git clone. You can edit, build and test locally
without connecting a Modal account or running a GPU. The local launchers read
the files on disk. The Modal installer packages a committed Git snapshot.

## See a UI change

Start the service for the part you changed. Leave it running and use the
test command in another terminal after [installing Chromium](local.md#check-the-installation-in-a-disposable-browser).

| Edit | Start | Check |
| --- | --- | --- |
| Offline editor in `scripts/editor/` | `uv run local.py --editor` | `uv run tests/editor.py` |
| ISA Viewer in `sass-isa/viewer/` | `uv run local.py --viewer` | `uv run tests/viewer.py` |
| Full studio in `studio/kernelscope/webui/`, on x86-64 Linux with the CUDA toolkit or an Apple silicon Mac | `uv run local.py --cpu --data .local/dev` | `uv run tests/studio.py --starters` starts a separate instance |

Save your edits and reload the page for changes to existing HTML, CSS or
JavaScript files. Restart the launcher after a Python change. In the browser
offline editor, a new asset also needs a route in `local.py`. Browser drafts belong to
the site origin, so changing the port opens a different set of drafts.

The ISA Viewer has its own [README](../sass-isa/viewer/README.md) and reference docs in
`sass-isa/viewer/docs/`: every server setting, each page, the evidence rules, and the
maintainer tools that check a running viewer, bake it into one offline HTML file, build
kernel labels for a shared viewer and measure its memory estimates.

The [Linux studio](local.md#build-and-inspect-kernels-on-linux) needs the
CUDA toolkit. On a Mac, the studio [compiles on Modal](local.md#run-the-ide-on-a-mac),
and you can also deploy your branch to your own [Modal](modal.md) account.
`make extra-tests` checks some of the page's logic in Node without a browser. Use a fresh `--data` directory when changing the startup
examples. An existing directory keeps its projects across restarts, including
any edits you made to the originals. Stop a local service with Ctrl+C.

## Build a native change

For the standalone command-line tools, install [Rust and the build
tools](assembler.md#build-the-tools-once) and run the following commands.

```sh
make check-tools
uv run local.py --viewer --sass sass-isa/regen-rs/target/release/sass
```

In another terminal, run `uv run tests/viewer.py --assembly`. You can try
an encoding change here before it is ready for the studio.

The studio manages a separate assembler and a set of native libraries. On
Linux the assembler is the pinned static build, and a Mac builds its own.
The launcher checks their source and output hashes on startup.
After a Rust edit, expect the first launch to fetch the build tools and
rebuild the set. You can do that before starting the UI, and on Linux
then work offline.

```sh
uv run local.py --cpu --prepare --data .local/dev
uv run --offline local.py --cpu --offline --data .local/dev
```

Pass `--rebuild --verbose` to the first command to force a fresh build and
see compiler output. For an isolated native library, `make native-libs`
(or one target, such as `make timing-native`) uses your own Cargo toolchain.
When a library and the `.rs` files under its crate's `src/` are the only
things that changed, the launcher asks each changed library's loader to
prove it was built from those sources (`scripts/native_libs.py`). If they
all prove, it refreshes `.local/native.json` and builds nothing. Any other
change, such as a manifest, a lock file, a `build.rs` or a library that is
older than its sources, rebuilds the whole set as before.

A change to the assembler binary also needs [a new pin](#pin-a-changed-assembler),
or the studio stops after the rebuild.

The GPU worker that runs kernels is C code in `studio/kernelbox/src/` and
`studio/kernelbox/tools/`. On Linux with the CUDA toolkit,
`make -C studio/kernelbox tools` builds it in a few seconds. Running it needs
an NVIDIA GPU, through the Linux studio with `--gpu` or your own Modal
installation.

## Test torch-graph

The torch-graph suite in `extra-tests/torchgraph/` needs PyTorch, which the CPU suites leave out, so
`tests/extra.py` skips it. [torchgraph/TESTS.md](../torchgraph/TESTS.md) sets up an environment with
CPU PyTorch and runs it.

## Check the scheduler on your own kernels

[Scheduler development tools](../sass-isa/docs/stall-tools.md) explains how to
build a pool from your own cubins and measure how often the stall predictor
matches ptxas on it. The same page covers the Rust and Python scheduler
comparison, the native-walk smoke test, the cycle-level SM model and the
assembler timing harness.

## Pin a changed assembler

Deployments and the Linux studio use one static assembler build, and its
SHA-256 is pinned because the shipped ISA data was checked against that exact
binary. So a change to `sass-isa/regen-rs/`, `scripts/build_assembler.sh` or
`scripts/regen_build_static.sh` needs one more step before you deploy, and so
does a new Rust or Zig version in `scripts/build_runtime.py`. `uv run deploy.py check`
prints a warning when the pinned source no longer matches. A change that
leaves the binary as it was, such as a test or a comment, needs the step too,
but the step finds the binary unchanged and only records the new source.

Run `make check-tools` first. Then, on a Linux x86-64 machine with Git, uv,
a C and C++ compiler, binutils, curl, tar and xz, stage your change and run the
repin. It takes about three minutes.

```sh
git add -A sass-isa/regen-rs scripts
uv run scripts/repin_assembler.py
git diff -- DISTRIBUTION.json sass-isa/tools/ruler.py studio/kernelbox/python/kernelbox/modal_bins.py
```

The command downloads the installer's pinned Rust and Zig and builds the static
assembler twice, once from your checkout and once from the commit that set the
current pin. It decodes every shipped instruction example with both builds and
reassembles every distinct spelling across all seven tables, and it checks
that the CUDA-only targets still refuse. It changes the pins only when both
builds agree everywhere. Add `--check` to report without changing anything,
or `--reference /path/to/sass` to compare with a saved copy of the pinned
build instead of rebuilding it. The rebuild needs the Git history, so a
shallow clone may need `git fetch --unshallow`.

When an instruction decodes or assembles differently, the command stops and
names the first difference. That change needs its own investigation, because
this check cannot validate new behaviour on hardware.

Commit the updated digests with your source change, and keep the built
executables out of Git. The installer rebuilds the assembler from the
committed source and checks the digest again. To try the result locally, run
`uv run local.py --cpu --prepare --data .local/dev` and then
`uv run tests/studio.py --starters`.

On a Mac, you can still build and test assembler changes
with `make check-tools` and the [offline viewer](local.md#assemble-in-the-offline-viewer).
Say in your pull request that the pin needs updating, and someone with a Linux
machine can run the command.

## Check a deployment without uploading

```sh
git status --short
git diff --cached
# After committing the intended changes locally
uv run deploy.py check
uv run deploy.py check --kernelbox-only
```

Both commands package the last commit locally. They do not build the
remote images or run the application. Untracked files stay out of the
packages. For a live test, use your own [Modal environment](modal.md).

## Developer tools

[studio/kernelscope/scripts](../studio/kernelscope/scripts/README.md) holds the tools for working on the studio
itself: the generators of shipped files such as `webui/theme.css` and `plan_keys.json`, speed and load
measurements, web UI checks, checks of the splitter on real public code, and a read-only
[smoke check](../studio/kernelscope/docs/SMOKE_CHECK.md) of a running studio.
[kscope_capture](../studio/kernelscope/capture/README.md) sends Triton, CuTe DSL and cuTile builds to the studio
and loads an edited kernel back into your program, and
[COMPOSE_FUZZ.md](../studio/kerneltools/docs/COMPOSE_FUZZ.md) describes the SASS composer's differential fuzzer.

## Run the tests

`make test` runs the quick CPU suite in seconds, and `make extra-tests` the rest of `extra-tests/` as plain
pytest. The tier runner in `testing/` runs each unit's tests (`units.toml`) by tier, as concurrent legs that
share the machine's memory and cores: `make quick` runs the tests your change reaches, `make check-regular` a
rotating sample of the slow ones with everything quick, `make check-extreme` every CPU, corpus and browser
test, and `make check-gpu` the GPU and Modal tiers. They build the native tools and libraries first, which
needs Rust (`BUILDS=0` skips the builds). To run one unit or one file:

```sh
uv run testing/tier.py run --units kernelscope
uv run testing/tier.py run -- extra-tests/kernelbox/test_x.py::test_y
```

[docs/dev/TEST_TIERS.md](dev/TEST_TIERS.md) says what each tier runs and costs, and
[testing/README.md](../testing/README.md) how a run works and where a new test goes.

## Run the repository lints

`make lint` runs every repository lint over the files Git tracks and prints each one's result. It takes
about a minute on a laptop, most of it the secret lint reading the ISA schemas, so `make test` leaves it out.

| Lint | Refuses |
| --- | --- |
| `scripts/secret_lint.py` | a credential-shaped string in a tracked file, its path or its staged copy |
| `scripts/privacy_scan.py` | a home folder, a mount path, an e-mail address, a Modal workspace host, or a word of your private word file |
| `scripts/workflow_lint.py` | a GitHub workflow that grants write access, runs an action not pinned to a commit, keeps its token after checkout, or installs unpinned packages |
| `scripts/vendor_manifest_lint.py` | a vendored folder whose files differ from its `MANIFEST.json` |
| `scripts/tracked_ignored_check.py` | a tracked file that a `.gitignore` rule also matches |
| `scripts/atomic_writer_lint.py` | a hand-written temp-file-and-rename instead of `rsi_core.io` |
| `scripts/mp_start_method_lint.py` | a worker pool that does not name its start method |
| `scripts/tree_scan_lint.py` | a test that lists and reads the tree it checks without the `tree_scan` mark |
| `scripts/python_floor.py` | code that a package's declared `requires-python` floor cannot run |
| `scripts/docs.py check` | a stale generated doc (`docs/PUBLIC_API.md`, the unit table) or a broken relative link |

The secret lint's judge is a small Rust program in `scripts/kg-check`, which `make lint` builds first with
`make kg-check`. Run one lint alone with `python3 scripts/<name>.py`, and most take `--selftest` to show that
they can fail. The last two keep a baseline of known sites in `scripts/*_baseline.txt`, each with its reason.
A new site fails until it is fixed or its reason is added with `--update-baseline`.

The privacy scan cannot list the names that must stay out, because the list would itself publish them. Write
them in `.local/private-words`, which Git ignores, one `<kind> <word>` per line, and `chmod 600` it. The kinds
are `machine`, `host`, `person`, `login` and `account`, and `scripts/privacy_scan.py` says how each is
matched. Without the file the scan checks the generic shapes alone.

`make install-hooks` copies `scripts/hooks/` into your clone. The pre-commit hook then runs the privacy scan,
and the workflow lint when a workflow is staged, which takes a few seconds. The pre-push hook runs `make lint`
and `make test`. Skip a hook once with `--no-verify`. If several people or agents share one clone, run
`git config cudaexplorer.primaryReadOnly true` there, and the hooks refuse commits, merges and rebases in the
primary checkout while leaving linked worktrees alone.

`python3 scripts/toolkit_check.py` prints which CUDA toolkit the tests and tools would use, and warns when
your shell's `PATH` runs a different one.

After a change to `units.toml`, `make docs-gen` rewrites the generated docs. `make api-check` checks them and
probes every public surface `units.toml` declares (`scripts/contract_smoke.py`), and `make pin-audit` reports
test patches that reach no reader.

## Read the design notes

`docs/design/` explains how shipped features work and why: among them the KernelScope item store, share links,
the personal jail and environment, retention and bookmarks, the front door with its seats, invites and fair
turns, cache identity, build-input security, phased timing and the SASS composer with its fuzzer. `docs/perf/`
holds the measurements behind the edit loop, the operation costs, the Modal boot and the native walks, and
`docs/ARCHITECTURE.md` and `docs/CONCEPTS.md` map the units and where each concept lives. `docs/dev/STYLE.md` describes how code is written here,
`docs/mcp/MCP_CATALOG.md` describes every MCP tool in plain words, and `docs/perf/SASS_OPTIMIZER.md` describes
the local SASS optimizer.
