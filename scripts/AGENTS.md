# scripts

## What it is

The tools behind the root launchers and the release, and the repository lints:

- `serve.py` builds and runs CUDA Explorer for `local.py`, with a local or Modal GPU worker, and
  `install_examples.py` builds the first kernel or the whole example gallery in a personal studio.
- `modal_account.py`, `worker_access.py`, `dedicated.py` and `clients.py` set up a Modal environment, connect a
  studio to one KernelBox, run a loopback-only KernelBox on a personal CUDA server, and keep the client
  records the CLI and `deploy.py check` share. `check_install.py` checks an installation with read-only
  requests.
- `native_libs.py` is the registry of the native libraries the Python code loads, and the check that each
  one loads. `build_runtime.py`, `build_assembler.sh` and `regen_build_static.sh` build the Linux tools and
  the static assembler, `repin_assembler.py` re-pins a changed assembler, and `rust_notices.py` writes the
  Rust crates' licence notices.
- `publish_images.py` and `nvidia_parts.py` publish a release's images, for maintainers.
- `editor/` is the browser editor's page, and `rsi_core` is a link to `core/rsi_core`, so a script here can
  import it without an environment.
- The repository lints (`secret_lint.py`, `privacy_scan.py`, `workflow_lint.py` and the others), their
  baselines, `kg_check.py` with its Rust judge in `kg-check/`, and the git hooks in `hooks/`.

## Commands

- **Run the lints.** `make lint` at the root, or one lint alone with `python3 scripts/<name>.py`. Most take
  `--selftest`.
- **Check the native libraries.** `python3 scripts/native_libs.py` prints one line per library and names the
  make target that builds a missing or stale one.
- **Test.** The lints' tests are `make extra-tests ARGS="extra-tests/dev"`, and
  `extra-tests/core/test_native_lib_lists.py` holds the Makefile's and the studio image's lists to
  `native_libs.py`.

## Rules

- **Baselines only shrink.** A lint baseline (`scripts/*_baseline.txt`) may lose sites, never gain them,
  unless a deliberate site goes in with its reason through `--update-baseline`.
- **A new native library goes in `native_libs.py` `LIBS`**, so that every route that builds and checks the
  libraries finds it, and in the Makefile's `LIBS`.
- **A change to the assembler's sources or build scripts needs a new pin.** Follow
  [Pin a changed assembler](../docs/development.md#pin-a-changed-assembler).

## Docs

- [docs/development.md](../docs/development.md): developing in a fork, native builds, the assembler pin and
  the repository lints.
- [docs/releasing.md](../docs/releasing.md): publishing a release's images.
