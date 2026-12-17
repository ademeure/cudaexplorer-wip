# Publish a release's images

This page is for maintainers. Users never run these commands.

A release publishes a prebuilt image for each part of an installation, so that
`uv run deploy.py` at a release pulls those images instead of building
everything from source in the user's Modal workspace. There are two ways to
install, and an installation never mixes them:

- **From a published release.** HEAD holds the two release records, and every
  file that an image can carry is exactly the release's. deploy.py pulls every image by
  digest and builds nothing. This holds for any `--gpu`: the studio's example
  projects are built for the L4, and on another card deploy.py says in one line
  that Build rebuilds them for it.
- **From source.** Any other tree, or `uv run deploy.py --source`. deploy.py
  builds every image in the user's workspace and says why in one line.

## How an install recognises a release

A release is recognised by its files, not by its history, because the public
repository starts as one squashed commit and people also make shallow clones.
Both records carry `tree_sha256`: the sha256 over the sorted path, mode and Git
blob id of every tracked file that an image can carry, which leaves out the two
records, the guides, the tests and the commands that run on the user's computer
(`tree_digest` in `core/rsi_core/release_records.py`, which both
`scripts/publish_images.py` and deploy.py use). deploy.py computes it for HEAD
and pulls the images only when it equals the records'. Copying the records into
a tree leaves its digest unchanged. Any change to the other files, including a
file mode, makes a source build. The records also name the source commit that was built,
for information only, because a user's clone may not contain it.

Inside the installer, `INSTALLER.json` names the release's commit and tree
digest, and the KernelBox and studio deploys refuse a record that names
anything else. The pulled images report the commit the release built, so
`uv run deploy.py verify` accepts that commit when HEAD's tree digest is the
records', and says that the services run the published release.

## When a pull or restore fails

If the registry is down or rate-limits the pull, or NVIDIA's or PyTorch's
download server fails or no longer has a package, the install stops. The log
lines deploy.py prints name the real cause, and its last line gives the command
that builds everything from source instead, `uv run deploy.py --source` with the
user's other options. Nothing falls back on its own.

## What the images contain

The images are built exactly as a source install builds them, with NVIDIA's
CUDA toolkit present, so the scheduler caches and the example gallery are baked
in. Each image is then published **without any NVIDIA file**:

| Image | Used by | Published without |
| --- | --- | --- |
| `studio` | Everything | nvcc, ptxas, cicc, NVVM, the CUDA runtime and headers, nvdisasm, cuobjdump, NVRTC, and the exact ptxas builds the import check uses |
| `mcp` | both products | nvdisasm and cuobjdump |
| `cpu-nvrtc` | both products | the CUDA toolkit wheels, NVRTC and cuda-python |
| `gpu` | both products | the CUDA toolkit wheels, compute-sanitizer, cuda-gdb, the CUDA compatibility driver, cuda-python and PyTorch |
| `gpu-full` | `run_harness` | the same, with PyTorch's CUDA libraries |

The export step (`scripts/nvidia_parts.py`) compares every file's bytes with
every member of the NVIDIA wheels, NVIDIA .debs, NVIDIA redistributable
archives and PyTorch wheels that the image definitions fetch. A matching file
goes into the image's restore list instead of its layers. A file in NVIDIA's
directories that matches nothing must be our own, such as the generated
PyTorch stubs, or the export fails and names it.

On install, each pulled image gets one layer that runs
`python3 /opt/cudaexplorer-nvidia/nvidia_parts.py restore`. It downloads only
the archive members it needs from NVIDIA's own servers (and PyTorch from
PyTorch's index), using byte ranges where an archive is large, and checks
every file against the sha256 the build had. The user's Modal workspace
therefore fetches NVIDIA's parts itself, and the result is the image a source
build makes.

The restore ends by compiling the fetched Python packages, because the images
never write bytecode at run time.

Each published image also holds `/opt/cudaexplorer-notices` with the license,
the [credits](../THIRD_PARTY_NOTICES.md), the component licenses and where to
get the source of the Linux packages. After a `Cargo.lock` changes, refresh the
list of Rust crates with `uv run scripts/rust_notices.py`.

To leave a file out of an image altogether, add its path pattern to `DROP` in
`scripts/publish_images.py`, with the reason beside it. A dropped file is
neither published nor fetched.

## One command

Run it from a clean checkout of the commit you release, on a machine that can
reach Modal and push to the registry. It needs `crane`
([go-containerregistry](https://github.com/google/go-containerregistry)) and
about 10 GB of disk for the layers.

```sh
MODAL_PROFILE=<release workspace> DOCKER_CONFIG=<registry login directory> \
  uv run scripts/publish_images.py release --env cx-release \
  --repo ghcr.io/<owner>/cudaexplorer --secret cudaexplorer-registry --public
```

While the packages are private, run the six steps below one at a time, because the
installer makes the environment and the Secret has to be in it before `verify`.
`--secret` names a Modal Secret in the release environment with
`REGISTRY_USERNAME` and `REGISTRY_PASSWORD` (a read-only token), which `verify`
pulls with while the packages are still private. `--public` writes records that
pull without a Secret, which is what users need.

It runs six steps, which you can also run one at a time with the same `--run`:

1. `build` installs from source into the release environment with the L4 as
   the default GPU, so the studio's examples are built for it, with an export
   step on every image. It notes the commit and its tree digest in the run's
   `build.json`, and `record` refuses any other commit, as does `push --commit`.
   The installation is a working one, so you can check it with
   `uv run deploy.py verify --env cx-release`.
2. `fetch` downloads the exported layers into `--out`.
3. `check` scans every layer about to be pushed. It fails on any file whose
   bytes equal a member of any NVIDIA archive the build used (a match of up to
   512 bytes outside NVIDIA's folders is only listed), any file named
   like one of NVIDIA's tools, libraries or headers, any packaging record of an
   NVIDIA package, and any file in an NVIDIA, PyTorch or Triton package folder
   that this project did not generate. It lists files that only mention NVIDIA
   for a person to look at. Each image's report is `nvidia-check.json`.
4. `push` pushes each image to `<repo>-<label>` and records its digest. Without
   `--public` it also proves that a pull without credentials is refused, so leave
   `--public` out of this step until the packages are public.
5. `verify` pulls each image into Modal exactly as an install does, restores
   NVIDIA's parts, and compares every path, mode and sha256 with the build. It
   also compares the environment and platform, and checks that a changed byte
   is noticed. Every count must be zero.
6. `record` writes `studio/cloud/release/studio-image.json` and
   `studio/kernelbox/release/kbox-images.json`.

Commit the two records on top of the commit you released. They name a digest of
every file that an image can carry. A later fix to a guide, a test, an example
in `examples/` or a command that runs on the user's computer, such as
`deploy.py`, keeps the published images. Any other change makes installs build
from source until you publish the next release.

For private test images, leave out `--public`. The records then name the
Secret, and each environment that installs needs a Secret of that name.

## The first public release

The public repository is created as one commit from the reviewed application
tree, so the release is built in the private repository first:

1. In a clean checkout of the private repository at the final application
   commit, run the six steps above one at a time. Leave `--public` out of
   `push`, which then proves that the five new packages
   `ghcr.io/<owner>/cudaexplorer-<label>` are private, and give it to `record`,
   so that the two records need no Secret.
2. Commit the records on top of that commit, in the private repository.
3. Create the public repository's single commit from that commit's tree,
   records included. Its tree digest equals the records', so it installs the
   published images even though it does not contain the commit they name.
   Before pushing it, run `uv run deploy.py check` in it. It contacts no one
   and must say "This checkout installs the published images".
4. Make each of the five packages public in its GitHub package settings, then
   check that a pull without credentials works, for example
   `DOCKER_CONFIG=$(mktemp -d) crane manifest <ref>` for each ref in the records.
5. Push the public repository.

## The next releases

Releases are then made in the public repository. Run the same command from a
clean checkout of the commit you release, commit the records on top and tag
that commit, for example `v1.1`. The packages are public already, so keep
`--public`. Users who check out that tag, or a later commit whose server files
are the same, get the published images. A commit with any other change builds
from source until the next release, and `deploy.py` then tells the user to check
out the newest release. Tag the first public commit too, for example `v1.0`, so
that every release has a ref to check out.

## GitHub Actions

`.github/workflows/publish-images.yml` runs the same command for a release
tag, once the packages are public, and commits the records on the branch
`release/<tag>`, whose tip is then the commit users install. The tag itself
does not hold those records, so a user who checks out the tag builds from
source: point users at `release/<tag>` in the release notes. It does nothing
until the repository variable `PUBLISH_IMAGES` is `enabled`, and it needs the
Modal token of a workspace used only for releases as secrets.
