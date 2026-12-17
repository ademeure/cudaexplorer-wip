# studio/cloud: the studio on Modal

## What it is

This directory is the server side of a Modal installation. A user runs the root `deploy.py`
([docs/modal.md](../../docs/modal.md)), which packs the last commit, starts an installer container in the chosen
Modal environment and runs `bootstrap.py` there, or `box_install.py` for `--kernelbox-only`. `bootstrap.py`
deploys KernelBox and the studio into that environment and hands the tokens back. `deploy.py` in this directory
holds the deployment steps the installer calls, so it is not the user's entry point.

`app.py` is the studio's Modal app, which an installation names `cudaexplorer` (the root `deploy.py` passes
`--app cudaexplorer`, and the deploy hands it to `app.py` as `KG_STUDIO_APP`). One CPU
container runs KernelScope, the ISA viewer and an authenticated front door (`frontdoor.py:Door`), and GPU work
goes to the KernelBox deployment beside it. `release/studio-image.json` records the studio image a release
published, and `scripts/publish_images.py` writes it ([docs/releasing.md](../../docs/releasing.md)).

The door also holds the code for a studio shared by several people: sign-up, invites, the person registry,
erases, temporary accounts, the captcha and the visitor preview (`door_*.py`, `preview_build.py`). Nothing in
the release turns it on, because the Modal studio runs its door without a person registry.
[docs/PERSON_DATA.md](docs/PERSON_DATA.md) describes what that code keeps for a person.

## Commands

- **Test.** `make test` runs the quick suite, which includes the door, token rotation, install options and
  published-release tests. Run one file from the checkout root with
  `uv run tests/extra.py extra-tests/security/test_door.py`. The tests of this directory are
  `extra-tests/security/test_door.py`, `test_rotate_tokens.py` and `test_published_release.py`, and
  `extra-tests/core/test_install_options.py`. They use stand-ins for Modal and never reach it.
- **Check a deployment without Modal.** Commit, then run `uv run deploy.py check`. It packs the last commit
  locally and says whether this checkout installs the published images or builds every image from source.
- **Try it live** in your own Modal workspace with `uv run deploy.py --env <name>`, then
  `uv run deploy.py verify --env <name>`. The installer deploys what is committed, not your working tree.
  Never run a raw `modal deploy studio/cloud/app.py`, because `app.py` refuses any deploy that the installer
  did not start (`rsi_core.deploy_guard.unsupported_deploy`).

## Rules

- **Name the Modal environment on every Modal command** (`--env` or `MODAL_ENVIRONMENT`), never Modal's default.
  Each installation lives in an environment of its own.
- **Never print or log a token.** `bootstrap.py` hands tokens back through the files named by `KG_TOKENS_OUT` and
  `KG_TOKENS_JSON_OUT` (mode 600), and the root `deploy.py` keeps them on the user's machine under
  `~/.config/cudaexplorer/`. Only `bootstrap.py:show_tokens` shows them, on purpose.
- **Let `scripts/publish_images.py` write the release records** (`release/studio-image.json` and
  `studio/kernelbox/release/kbox-images.json`), never a hand edit. A change to anything the server runs makes a
  checkout build from source instead of pulling the published images.
- **Never rename KernelBox's `[deploy] KBOX_ROUTER_READY`, `KBOX_GPU_READY` or `KBOX_GPU_FAILED` lines**,
  because `bootstrap.py` and the root `deploy.py` parse them.
- **Keep `PACKAGE_ARCHES` in `app.py` a literal dictionary**, because `bootstrap.py:studio_image_arches` reads it
  from the file by AST.
- **An image of a release keeps the environment it was built with.** `app.py` reads `KG_STUDIO_*` at import, so
  a switch that a deploy sets reaches the containers of a pulled image only through the deployment Secret
  (`app.py:DEPLOYMENT_FN_SECRETS`), never through the image.
- **Persistence.** A new kind of KernelScope work file that must survive a restart needs a case in
  `persist.py:classify`, because the default `essentials` mode drops whatever no rule keeps.

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): how a container starts, the installer's steps, Modal state,
  environment switches and pitfalls.
- [docs/PERSON_DATA.md](docs/PERSON_DATA.md): what the multi-person door keeps for a person, and how a reset or a
  delete removes it.
- [docs/modal.md](../../docs/modal.md): the user's guide to installing, updating and stopping a deployment.
- [docs/releasing.md](../../docs/releasing.md): how a release publishes its images and records.
- [docs/development.md](../../docs/development.md#check-a-deployment-without-uploading): developing in a fork.
