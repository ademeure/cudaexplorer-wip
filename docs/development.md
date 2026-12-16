# Develop in a fork

Run these commands from a full Git clone. You can edit, build and test locally
without connecting a Modal account or running a GPU. The local launchers read
the files on disk. The Modal installer packages a committed Git snapshot.

## See a UI change

Start the service for the part you changed. Leave it running and use the
test command in another terminal after [installing Chromium](local.md#check-the-installation-in-a-disposable-browser).

| Edit | Start | Check |
| --- | --- | --- |
| Browser editor in `scripts/editor/` | `uv run local.py` | `uv run tests/editor.py` |
| ISA Viewer in `sass-isa/viewer/` | `uv run local.py --viewer` | `uv run tests/viewer.py` |
| Full studio in `studio/kernelscope/webui/`, on x86-64 Linux with the CUDA toolkit | `uv run local.py --cpu --data .local/dev` | `uv run tests/studio.py --starters` starts a separate instance |

Save your edits and reload the page for changes to existing HTML, CSS or
JavaScript files. Restart the launcher after a Python change. In the browser
editor, a new asset also needs a route in `local.py`. Browser drafts belong to
the site origin, so changing the port opens a different set of drafts.

The [Linux studio](local.md#build-and-inspect-kernels-on-linux) needs the
CUDA toolkit. On a Mac, run it on a Linux machine and [open it over
SSH](local.md#open-the-linux-ui-over-ssh), or deploy your branch to your own
[Modal](modal.md) account. `make extra-tests` checks some of the page's logic in Node
without a browser. Use a fresh `--data` directory when changing the startup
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

The Linux studio manages a separate static assembler and a set of native
libraries. The launcher checks their source and output hashes on startup.
After a Rust edit, expect the first launch to fetch the build tools and
rebuild the set. You can do that before starting the UI.

```sh
uv run local.py --cpu --prepare --data .local/dev
uv run --offline local.py --cpu --offline --data .local/dev
```

Pass `--rebuild --verbose` to the first command to force a fresh build and
see compiler output. For an isolated native library, `make native-libs`
uses your own Cargo toolchain. The studio rebuilds if the output hashes
no longer match its cache.

A change to the assembler binary also needs [a new pin](#pin-a-changed-assembler),
or the studio stops after the rebuild.

The GPU worker that runs kernels is C code in `studio/kernelbox/src/` and
`studio/kernelbox/tools/`. On Linux with the CUDA toolkit,
`make -C studio/kernelbox tools` builds it in a few seconds. Running it needs
an NVIDIA GPU, through the Linux studio with `--gpu` or your own Modal
installation.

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
