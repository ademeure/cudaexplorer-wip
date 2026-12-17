# studio/cloud agent reference

The guide ([AGENTS.md](../AGENTS.md)) keeps the commands and rules every session in this directory needs. This page
holds the reference behind it, so read the section a task needs. The user's side of an installation is in
[docs/modal.md](../../../docs/modal.md).

## How an installation is made

1. The root `deploy.py` packs the last commit, starts an installer container in the user's dedicated Modal
   environment, and runs `studio/cloud/bootstrap.py install --app cudaexplorer ...` there, or `box_install.py`
   for `--kernelbox-only`. A checkout whose server files match a published release installs that release's
   images instead of building them (`studio_prebuilt.py` checks the studio's record, and
   [docs/releasing.md](../../../docs/releasing.md) explains the rest).
2. `bootstrap.py` keeps its own record of what it made in the Volume `cudaexplorer-installer` (`state.json`),
   mints the tokens through `deploy.py:cmd_init`, and makes the endpoint key's Secret when a GPU studio has none
   (`deploy.py:create_endpoint_key`).
3. It deploys KernelBox (`python -m kernelbox.deploy deploy --env ENV`) and the studio
   (`modal deploy -e ENV studio/cloud/app.py`) side by side, and follows KernelBox's
   `[deploy] KBOX_ROUTER_READY`, `KBOX_GPU_READY` and `KBOX_GPU_FAILED` lines.
4. It hands the addresses and tokens back through the files named by `KG_TOKENS_OUT` and `KG_TOKENS_JSON_OUT`,
   both mode 600, never into the container's log. The root `deploy.py` receives them as the Modal function's
   return value and keeps them under `~/.config/cudaexplorer/<workspace>/<environment>/`. A direct run of
   `bootstrap.py` with neither variable set prints the token block on standard output.

`studio/cloud/deploy.py` holds the deployment steps for one studio app: `init` (mint tokens), `secret`,
`endpoint-key`, `sched` (upload scheduler slices to the Volume `<app>-sched`), `deploy`, `prime`, `status`,
`settings [--set K=V]`, `release`, `console`, `urls` and `stop`. `bootstrap.py` imports it and calls the steps
and helpers it needs, such as `cmd_init`, directly. Its `deploy` refuses a checkout with tracked changes unless `--allow-dirty` is
given (`rsi_core.deploy_guard.clean_tree`), and a raw `modal deploy studio/cloud/app.py` refuses at once, because
`app.py` deploys only under a `modal deploy` that `deploy.py deploy` or the installer started and marked
(`rsi_core.deploy_guard.unsupported_deploy`).

## How the studio container works

- **The image.** `_app_image.py:_image` and `_studio_image` build it, and `app.py:_repo_ignore` and `app.py:_diet`
  decide what of the tree goes in. `warm.py` bakes the scheduler caches at image build, and `release_stamp.py`
  makes the build stamp (in the image's environment) and the deploy stamp (in the first function Secret) that
  KernelScope's About box and the status `build` block read.
- **A start** (`_app_control.py:Deployment.start`). The container restores from a memory snapshot when one
  exists (`kszygote.py` imports KernelScope before the snapshot is taken), recovers and refreshes the settings from
  the Modal Dict (`versioned.py`, compare-and-set revisions), takes the fenced lease (`lease.py`, one writer at a
  time), restores state from the Volume, starts the serves on loopback (the viewer on port 8765, KernelScope on
  8321) and opens the door on port 8000. A container of the inactive web function stays passive and runs the door
  alone.
- **While it is up** (`Deployment.loop`, `_app_sync.py`). The lease holder mirrors studio state to the Volume
  (`persist.py`, mode `off`, `essentials` or `full`, under a size cap). The guard cron (`app.py:guard`,
  `guard_policy.py`, `KG_STUDIO_GUARD` set to `auto`, `on` or `off`) releases a warm hold that has expired.
  `release` stops what is kept warm: KernelBox's router, its GPU workers or the studio.
- **Two web functions.** `Web` and `WebNP` (nonpreemptible) both serve port 8000. The settings choose the active
  one, and the other redirects to it.
- **The door** (`frontdoor.py:Door`). It sends `/lineinfo/` to KernelScope, `/isa/` to the viewer and `/mcp` to
  KernelScope's MCP endpoint, and answers `/_kg/` itself (sign-in, the owner's console and its API). The viewer's
  old `/viewer/` path gets a 308 to the same place under `/isa/` before any sign-in (`Door._viewer_moved`). The
  owner signs in with a cookie, and agents send Bearer tokens.
- **GPU work** leaves through KernelScope's `kbox_client` to the KernelBox deployment named in the app's Secret,
  which holds its URL and token.

## Pitfalls

- **Address suffixes.** `KG_STUDIO_LABEL_SUFFIX` labels both web functions (`app.py:WEB_LABEL`, `WEB_NP_LABEL`).
  The installer and `deploy.py init` draw it once and keep it in the installation's record. It rides in a Secret
  of its own (`app.py:LABEL_SUFFIX_SECRETS`), last in every function's list, because a later Secret wins in a
  container. The named Secret holds only a recovery copy, under `KG_INSTALL_LABEL_SUFFIX`, which no container
  reads. Modal's host forms live in `rsi_core.deploy_guard` (`modal_host`, `host_keeps_label`, `stopped_refusal`,
  `modal_deploy_target`), and `deploy.py:check_addresses` asks Modal itself for the studio's two addresses.
  `console.html:modalHost` copies the host form in JavaScript.
- **Switches of a pulled image.** A published image keeps the environment it was built with, so a deploy-time
  switch reaches its containers only through the deployment Secret (`app.py:DEPLOYMENT_FN_ENV`). `KG_CPU_ONLY`
  (a CPU-only studio) always rides there, in a built image too, so the image stays the GPU installation's own.
- **The endpoint key.** KernelScope names the KernelBox endpoint of a saved record by a keyed digest
  (`studio/kernelscope/src/lineinfo_split/saved_endpoint.py`). The container keeps no `~/.config` across a
  restart, so the key lives in the Modal Secret `<app>-endpoint-key` as `KSCOPE_ENDPOINT_KEY`.
  `deploy.py endpoint-key` makes it once from 32 random bytes it never prints, and never replaces it.
  `deploy.py deploy` attaches it when it exists and says so in a `[deploy] endpoint key:` line, and the container
  moves the value out of its environment into a mode-600 file outside the Volume before any child starts
  (`app.py:take_endpoint_key`). A CPU-only studio calls no KernelBox and gets none. Until the Secret exists,
  KernelScope makes a new key at each start, and records saved before a restart name an endpoint it can no
  longer check.
- **Package arches.** `bootstrap.py:studio_image_arches` reads `app.py`'s `PACKAGE_ARCHES` by AST and refuses an
  install whose arches differ from the image's.
- **Persistence.** `persist.py:classify` sorts each file as `essential`, `history`, `item` or `skip`, and the
  default `essentials` mode saves no `history` file. A work file counts as essential through `WORK_ESSENTIAL_NAMES`, `WORK_ESSENTIAL_DIRS` and `WORK_ESSENTIAL_SUFFIXES`.

## Modal state of one studio app

| What | Name | Holds |
|---|---|---|
| Dict | `<app>-state` | settings revisions and lease grants |
| Volume | `<app>-data` | the mirror of the studio's state |
| Volume | `<app>-sched` | scheduler slices that `deploy.py sched` uploads |
| Secret | `<app>` | the tokens, and KernelBox's URL and token |
| Secret | `<app>-endpoint-key` | KernelScope's endpoint key |
| Volume | `cudaexplorer-installer` | the installer's record of what it made in this environment |

## Directory map

| Path | What |
|---|---|
| `app.py`, `_app_*.py` | the Modal app: image, `Deployment`, `Web` and `WebNP`, the guard cron |
| `bootstrap.py`, `box_install.py` | the installer that runs in the user's environment, for the full install and for KernelBox alone |
| `deploy.py` | the deployment steps of one studio app |
| `frontdoor.py`, `_frontdoor_*.py`, `console.html` | routing, sign-in and the owner's console |
| `door_*.py`, `preview_build.py` | the multi-person door and the visitor preview, which the release does not turn on ([PERSON_DATA.md](PERSON_DATA.md)) |
| `lease.py`, `versioned.py`, `persist.py`, `guard_policy.py`, `kszygote.py`, `warm.py` | state and start-up helpers |
| `studio_prebuilt.py`, `release/` | resolving and checking a published studio image, and its record |
| `release_stamp.py` | the build and deploy stamps |
