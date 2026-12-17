# Run CUDA Explorer for several people on your own Linux box

This guide is for someone who wants to run CUDA Explorer as a multi-user studio on a Linux machine of their own, as
the public deployment does. One command, `cudaexplorer`, supervises everything as a systemd user service: a front
door that signs people in, KernelScope with its page and its MCP server for agents, the SASS ISA Viewer, and, on a
machine with an NVIDIA GPU, a KernelBox that runs and times kernels on that GPU. Each person you invite gets a
workspace of their own.

The other ways to run CUDA Explorer need none of this. `uv run local.py` runs it for yourself from a checkout
([local.md](local.md)), and `uv run deploy.py` installs it in your own Modal account ([modal.md](modal.md)).

The code lives in `studio/cloud/selfhost/`. `kernelgod.py` there is the `cudaexplorer` command, `installer.py` and
`install.sh` install it, `build_bundle.py` and `natives.py` build what an install installs, and `hotupdate.py`
carries a code-only fix to a running studio. The gateway in `studio/gateway/` can put the studio behind TLS.

## What you get

- One service, `cudaexplorer.service`, a systemd user service that runs as you, never as root. Every part of it
  listens on `127.0.0.1` only.
- A front door on port 8800 that signs people in, with KernelScope and the ISA viewer behind it. The owner's console
  is at `/_kg/console`, and its People card lists people, makes sign-in links and removes workspaces.
- On a GPU install, KernelBox's MCP server for agents' GPU work, on port 8801 when that port is free. It serves you
  and every person you invite in one GPU queue, and keeps no runs.
- Everything under `~/.local/share/cudaexplorer` (or the folder you pass with `--home`), the settings and secrets
  under `~/.config/cudaexplorer` (each file mode 600), and the command at `~/.local/bin/cudaexplorer`.

## What the machine needs

- Linux on x86-64 with glibc 2.28 or later: Ubuntu 20.04 or later, Debian 11 or later, or RHEL, Rocky or Alma 8 or
  later. ARM machines are not supported.
- `curl`, `tar` and `gzip`. The installer fetches uv and Python 3.12 itself and needs no root.
- About 4 GB of free disk for a CPU-only install and about 9 GB for a GPU install. A CPU-only install measured
  4.8 GB after its first start: 2.1 GB of download cache, 1.6 GB of release and 0.9 GB of store.
- For a GPU install, an NVIDIA GPU in the machine, a driver of R580 or later, and a GPU architecture CUDA Explorer
  has a schema for. The installer refuses another card and offers `--cpu-only`.
- For the default install, where each invited person gets a workspace of their own, Linux 6.12 or later, because
  each person's serve is sandboxed with Landlock version 6. On an older kernel the installer refuses and names the
  two other choices: `--retention shared --page-only` (one shared workspace that people use through the page alone,
  Linux 5.13 or later) or `--retention shared` (yourself and your agents alone, any kernel).
- GPU runs of other people's kernels need Landlock version 8 (Linux 7.0), because KernelBox starts its GPU workers
  only under a rule set that holds every thread. On an older kernel such a studio refuses every GPU run with the
  code `confinement_unavailable`, so install it with `--cpu-only` there. An install for yourself alone runs GPU work
  on any kernel.
- Person isolation, which a fresh install with a workspace per person requires: each person's serve gets its own
  view of the filesystem and its own cgroup. On Ubuntu 23.10 or later the view needs an AppArmor profile that root
  installs once, and the cgroup needs systemd 254 or later and a systemd user manager for your account. See
  "Person isolation" below.

This guide was last checked end to end on Ubuntu 26.04 (Linux 7.0, which has Landlock version 8, glibc 2.43 and
systemd 259) with a CPU-only install. There, building the natives from a checkout took about 90 s and the bundle
about 30 s on 32 cores, and an install took about 9 minutes, almost 8 of them the first start, which adds the
example kernels, the tutorials and the lessons to the store.

### Person isolation

A studio that gives each person a workspace of their own starts a person's serve only where the machine can give it
two things, and refuses that person's work with the code `personal_isolation_unavailable` until it can:

- **Its own view of the filesystem**, made in a user namespace. Ubuntu 23.10 and later let a program use one only
  when an AppArmor profile allows it (`kernel.apparmor_restrict_unprivileged_userns = 1`). The installer prints the
  profile with your install's path in it, and root installs it once:

  ```sh
  sudo tee /etc/apparmor.d/cudaexplorer-serve <<'EOF'
  abi <abi/4.0>,
  include <tunables/global>
  profile cudaexplorer-serve /home/<you>/.local/share/cudaexplorer/releases/*/venv/bin/kscope-warm-python.* flags=(unconfined) {
    userns,
  }
  EOF
  sudo apparmor_parser -r /etc/apparmor.d/cudaexplorer-serve
  ```

  A second install on the same machine needs a profile of its own, in a file of another name and with that name
  after `profile`.
- **Its own cgroup**, which the studio gets only as a systemd user service, on systemd 254 or later. That needs a
  systemd user manager that runs for your account with the same HOME as the install, which a login session or
  lingering (`sudo loginctl enable-linger <you>`) gives. Without one, such as in a container without systemd or in a
  shell from `sudo -u` without `XDG_RUNTIME_DIR`, `cudaexplorer` starts the studio as a plain background process
  with no cgroup. It then also skips the install's fast-load bake, which needs a scope for its memory cap, so the
  first schedules after a start build their tables as they run. The install says so, and once a user manager runs,
  `cudaexplorer bake-fastload` bakes the current release.

`cudaexplorer status` says what is missing (`namespace_view`). `cudaexplorer people --isolation off`, then
`cudaexplorer start`, lets people's serves start without isolation. Choose that only for people you trust with your
account, because their builds then run with your account's view of the machine.

### Kernels and the host's memory (HMM)

With the NVIDIA driver's HMM on, a kernel can read and write the host memory of the process that runs it. KernelBox
runs every kernel in a worker process, and the worker turns HMM off for itself with every driver release CUDA
Explorer supports, then checks with the driver before it runs any kernel. Turning HMM off for the whole machine is
still worth doing, because it covers every other program too. HMM is off where both lines print what the comments
say:

```sh
nvidia-smi -q | grep -i 'Addressing Mode'                 # None
cat /sys/module/nvidia_uvm/parameters/uvm_disable_hmm     # Y
```

To turn it off, as root:

```sh
echo 'options nvidia_uvm uvm_disable_hmm=1' > /etc/modprobe.d/nvidia-uvm-hmm.conf
update-initramfs -u      # dracut --force on RHEL, Rocky and Alma
reboot
```

Where the worker cannot turn HMM off for itself, every GPU run is refused with the code `pageable_host_memory` until
HMM is off. On a machine that runs only your own kernels, `KBOX_WORKER_PAGEABLE_ACCESS=allow` in the service's
environment (`systemctl --user edit cudaexplorer.service`) lets your own runs start anyway, and the kernels of
people you invite stay refused.

## Build a bundle

An install installs a bundle: one OCI image that holds a release, built from a commit of this repository. Nothing
NVIDIA makes is in it, because the installer fetches nvcc, nvdisasm and the CUDA libraries from NVIDIA's own wheels.
Build it on a Linux x86-64 machine with Rust, uv and git, from a clean checkout of the commit you want to ship.

1. Build the static assembler, which goes into the bundle's `bin/sass`:

   ```sh
   uv run scripts/build_runtime.py --native
   ```

2. Build the native programs and libraries for old glibc. `natives.py build` runs one CPU function in your Modal
   account, on a manylinux 2.28 image, and writes a tarball with a manifest:

   ```sh
   uv run studio/cloud/selfhost/natives.py build --env <your Modal environment> --out ~/cx-natives
   ```

   A bundle for a machine whose glibc is at least your build machine's can use this checkout's own builds instead,
   which needs no Modal account. With `CUDA_HOME` naming a CUDA 13.5 toolkit, whose headers and NVRTC the KernelBox
   worker builds against, run:

   ```sh
   make native-libs cuda-edit kg-edge
   make -C studio/kernelbox build/tools/kbox build/tools/kbox_worker_daemon
   make -C studio/kerneltools seedmix
   bash core/native/nvdisasm_forkserver/build.sh
   ```

   then pass `--host-natives` below in place of `--natives`. The bundle records that it holds such builds.

3. For a GPU install only, export KernelBox's torch stubs from a Python that has the pinned torch installed:

   ```sh
   python studio/kernelbox/python/kernelbox/_torch_stubs.py export --out ~/cx-stubs
   ```

4. Build the bundle:

   ```sh
   python3 studio/cloud/selfhost/build_bundle.py --rev HEAD --out ~/cx-bundle \
       --natives ~/cx-natives/natives-<commit>.tar.gz [--stubs ~/cx-stubs]
   ```

   It writes an image layout folder, and `install.sh` beside it with the installer inside. It refuses a bundle in
   which any file looks like a secret. `--push ghcr.io/<you>/cudaexplorer-bundle` also pushes it to a registry with
   `crane`, and refuses a package that anyone can read.

## Install

Copy the bundle folder to the machine, or push it, and run the installer from a checkout:

```sh
sh studio/cloud/selfhost/install.sh --bundle ~/cx-bundle              # a GPU machine
sh studio/cloud/selfhost/install.sh --bundle ~/cx-bundle --cpu-only   # no GPU runs
```

The `install.sh` that `build_bundle.py` wrote beside the bundle carries the installer inside it, so the machine needs
no checkout when you run that one instead. For an image in a registry, give its reference
(`host/repo@sha256:...`) to `--bundle`, and keep a read token for it in `~/.config/cudaexplorer/registry-token`
(mode 600) or pass `--token-file FILE`.

The installer pins every NVIDIA wheel at CUDA 13.5.37, nvdisasm included, as the hosted studio does, so a
self-hosted studio's listings and verdicts are the hosted studio's. People compile with that toolkit only, and
the machine's own `/usr/local/cuda-X.Y` installs stay out of the compiler picker. The
installer checks the machine, builds the
release, then starts it on spare ports and checks it there: the page
loads, a small kernel compiles and, on a GPU machine, a short run passes. A release that fails that check is never
switched to, so a running studio stays as it was. `install.sh --help` lists every flag. These are the ones most
people want:

| Flag | What it does |
|---|---|
| `--cpu-only` | no KernelBox and no driver check; `--gpu` turns GPU runs back on later |
| `--retention shared` | one workspace that everyone shares, for a kernel older than 6.12. The default, `--retention personal`, gives each person a workspace that goes 72 hours after their last activity |
| `--page-only` | people use the studio through the page alone, with no MCP server for agents |
| `--port N` | the front door's port, 8800 unless you give one |
| `--inner-ports FIRST-LAST` | where the serve's, the viewer's and KernelBox's own ports come from, 8300-8999 unless you give a span. Use it when those ports belong to something else on the machine |
| `--home DIR` | install somewhere other than `~/.local/share/cudaexplorer`; every later install must name it again |
| `--forwarded-for` | the door sits behind a proxy on this machine that adds the client's address to `X-Forwarded-For` (see "Put TLS in front") |
| `--preview link` or `public` | someone with an invite link, or anyone, may look around the default kernel before registering. Run `cudaexplorer preview-build` after each install or update, because the door shows a preview only when its snapshot matches the release |
| `--person-invites N` | each person may invite N people of their own, from 0 (the default) to 100 |
| `--registration invite` | sign-up needs an invite from everyone |
| `--no-service` | install and check the release, but start nothing |
| `--notice S` | on an update, every open page counts down S seconds before the restart |

Two things to check once it has run. The command is `~/.local/bin/cudaexplorer`, so put that folder on your `PATH`.
And the service keeps running after you log out only when systemd lets your user linger. The installer asks for it,
and when that was refused, ask the machine's administrator to run `sudo loginctl enable-linger <you>`.

## Sign in

The installer prints the address, a one-time sign-in link that works for 10 minutes, and the ssh line that forwards
the studio's ports to your laptop:

```sh
ssh -N -L 8800:127.0.0.1:8800 <you>@<the machine>
```

`cudaexplorer open --owner` prints a new link at any time. The link signs in whoever holds it, so keep it out of
shared logs. On your account page you can then set a username and a password of your own.

Agents run on the machine itself, over ssh. `cudaexplorer mcp claude` prints the `claude mcp add-json` line for
Claude Code, and `cudaexplorer mcp codex` prints what to add to Codex's config. Neither config holds a token: Claude
Code asks `cudaexplorer mcp-headers` each time it connects, and Codex reads the token from a variable.

## Invite people

Put the studio behind HTTPS before anyone else uses it (next section), because passwords and cookies would cross the
network in the clear otherwise, and never expose KernelBox's port, which takes bearer tokens.

- `cudaexplorer invite --base https://<the studio's public address>` prints an invite link. Each person who opens it
  signs up with a username and a password of their own. `--uses N` lets N people use one link, `--days N` sets how
  long it lasts, and the address is kept, so later invites need no `--base`.
- `cudaexplorer invite --list` shows the invites, `--revoke ID` withdraws an unused one, and `--pause` and `--resume`
  stop and restart every sign-up at once.
- `cudaexplorer open --label NAME` makes a one-time link that signs in a new person. No link ever signs in a person
  who already exists, so each workspace is its person's alone.
- `cudaexplorer people` lists the people with their ids, labels and how much they used the studio.
  `--suspend PERSON` signs one out and keeps their data, `--resume PERSON` lets them back in, and
  `--forget PERSON --yes` signs them out and removes their workspace.
- The owner console at `/_kg/console` does the same from the browser. Its People card lists each person with their
  last action and workspace size, makes a sign-in link for a new person, removes a workspace or forgets a person,
  sets how long an idle workspace is kept and how much it may hold, and lists people who are likely the same person
  because they share a network or a browser.
- `cudaexplorer people --load` prints the front's counters and one health line, and exits 3 when that line names
  trouble, so it suits a timer. `cudaexplorer activity` prints what runs and waits now as JSON that names nobody,
  and `studio/cloud/selfhost/activity_page.py`, copied to your own machine, draws it as a private page over ssh:
  `python3 activity_page.py HOST:USER --open`.
- `"seats": N` in `~/.config/cudaexplorer/install.json` is how many people work at once (20 by default); the rest
  wait in line. `"max_people"` and `"max_people_per_day"` cap the accounts the door makes. Each takes effect at the
  studio's next start.

## Put TLS in front

The studio listens on loopback only, so something on the machine has to serve HTTPS to other people. Pick one:

- **The gateway in this repository** (`studio/gateway/`). It adds TLS, HTTP Basic authentication, a random port and
  an unlisted path prefix in front of the door. In `studio/gateway`, run `./setup.sh` once, which writes
  `gateway.env` with generated secrets and a self-signed certificate, then set `GW_APPS=lineinfo:8800` and add
  `GW_LINEINFO_DOOR=1` there, so the gateway proxies the studio's door instead of starting a serve of its own, and
  run `./start.sh`. It prints the private URL and login. The studio's door is at `<that URL>lineinfo/`: its sign-in
  and join pages open without the gateway's login, every other path needs that login or a session of the door, and
  a path without the secret prefix gets a 404. The gateway runs kg-edge, its Rust build, which
  `make kg-edge` makes. [studio/gateway/README.md](../studio/gateway/README.md) explains every setting, how to use a
  real certificate, and `./funnel.sh`, which publishes the gateway through Tailscale Funnel with a trusted
  certificate and no open port.
- **A reverse proxy you already run**, such as Caddy or nginx, on the same machine, forwarding to
  `127.0.0.1:8800`. Install again with `--forwarded-for`, so the door can tell people apart behind the proxy. nginx
  needs `proxy_buffer_size 16k;`, because the page's Content-Security-Policy header is about 11 KB.
- **Tailscale**, for people on your tailnet only: `tailscale serve --bg 8800`.

## Update

- **A full update** runs the installer again with a newer bundle, and the same `--home` if you gave one. It builds and
  checks the new release beside the old one and switches only when the check passes. Before it switches, it keeps a
  snapshot of your store as the old release left it (a store over 5 GB gets none, and the installer says so).
  `--notice 120` gives every open page two minutes' warning.
- **A hot update** carries a code-only change in a minute or two, with no bundle. In a checkout, build a patch from
  the commit the studio runs (`cudaexplorer status` prints it) to the new one, which must be pushed to `origin`:

  ```sh
  python3 studio/cloud/selfhost/hotupdate.py build --base <running commit> --to <new commit> --out fix.tar.gz
  ```

  Copy `fix.tar.gz` to the machine and run `cudaexplorer update fix.tar.gz`. The build refuses a change that only a
  full bundle can carry, such as native sources, Python dependencies, the CUDA pins or the scheduler tables, and
  `hotupdate.py needs --base <running> --to <new>` answers that question alone. `cudaexplorer update fix.tar.gz
  --bake-only` builds the release and warms its scheduler cache while the old one still serves, so the switch after
  it is quick.
  Like a full update, a hot update keeps a snapshot of your store as the old release left it. A copy is only
  consistent while nothing writes the store, so a running studio is stopped for the copy and started on the new
  release after it, and the door is down for that time. A store that gets no snapshot (an empty one, or one over
  5 GB) keeps the door up through a reload of the studio's processes instead. When the copy fails, nothing is
  switched and the old release starts again. `--no-restart` leaves the studio running, so it keeps no snapshot and
  says so, and a rollback after it keeps the store as it is.
  A hot update took 17 s from the command to the restarted studio in the check above.
- **Roll back** with `cudaexplorer rollback`, which goes back to the previous release. It asks before it puts back
  the store's snapshot: `--yes` puts it back unasked, and `--keep-store` keeps the store as it is.
- `cudaexplorer releases` lists what the next prune of old release folders removes, and `--prune` prunes now. An
  install and each update that ends well keep the current, previous and three newest releases, and remove at most 20
  older ones.

## Back up

The studio keeps some copies on the same disk, which guard against a damaged file but not a lost disk:

- Every update keeps a snapshot of your store as the release before it left it, under
  `~/.local/share/cudaexplorer/snapshots/`, except a hot update with `--no-restart` and a store over 5 GB. The
  snapshots of older releases are removed only once the new release has come up, so a new release that fails and
  is put back leaves the rollback snapshot of the release before it in place. `cudaexplorer snapshots` lists them
  with their sizes.
- The front door's folder, which holds every account, password hash and invite, is copied to
  `door-snapshots/<UTC time>/` at each start and then every hour when it changed, keeping 48. `cudaexplorer
  door-snapshots` lists them, and `cudaexplorer stop`, then `cudaexplorer door-snapshots --restore NAME --yes`, then
  `cudaexplorer start` puts one back.

For a copy that survives the machine, stop the studio and copy these two folders somewhere else, then start it again:

```sh
cudaexplorer stop
tar -czf cudaexplorer-backup.tgz -C ~ .local/share/cudaexplorer/data .local/share/cudaexplorer/door .config/cudaexplorer
cudaexplorer start
```

The archive holds the owner and agent tokens and every person's password hash, so keep it as private as the machine.
People's own workspaces are in the store folder, so they are in it too.

## Remove it

`cudaexplorer uninstall` stops the service and removes the releases, the command and the unit. It keeps your store,
its snapshots, the list of people and `~/.config/cudaexplorer` unless you add `--purge`, which removes those too, and
then nothing of the install is left in your home folder.
`sh studio/cloud/selfhost/install.sh --uninstall [--purge]` does the same from a checkout. Three things root may have
added stay until root removes them: the AppArmor profile `/etc/apparmor.d/cudaexplorer-serve`, the clock unit
`cudaexplorer-clocks.service` if you fixed the GPU's clocks (the uninstall prints its removal command), and the
lingering of your user (`sudo loginctl disable-linger <you>`).

### The nightly scrub

An install reads every file it wrote back from the disk and compares it with the bundle before it switches, and
writes a file that differs again, up to 5 times. Once a night, from 03:00 UTC, the studio's supervisor also starts
`cudaexplorer scrub --repair`, which reads the current release back against the bundle layers its install recorded,
at the lowest CPU and disk priority. A file that may have changed by itself (a regular file, last written before the
release was installed, and not one a hot update wrote) is written again from the bundle and named under `scrub` in
`cudaexplorer status`. Running programs read a repaired file from their next start (`restart_wanted`), so restart the
studio when you see one. Anything else that differs differs on purpose: a hot update's file, a link, a file written
or removed since the install. The scrub names those and leaves them alone, and it never scrubs a release patched by
hand. It reads nothing of the people you invited, and it downloads nothing: it reads the layers from `cache/blobs`, and
a layer that is no longer there is reported as not checked. A release installed before the installer recorded its
layers is not scrubbed until the next install. The scrub reads and writes its copies without the update lock and takes
it only for the moment it renames a repaired file in, so it never holds up an install for long; an update during the
scrub makes it try again later that night. Run `cudaexplorer scrub` to check by hand (exit 3 when a file differs, 4
when a part was not checked; its report goes to `run/scrub-check.json`), and set `"nightly_scrub": false` in
`~/.config/cudaexplorer/install.json` to stop the nightly run, which a reinstall and a rollback keep.

## Where things live

| Path | What it holds |
|---|---|
| `~/.local/share/cudaexplorer/current` | the release that runs; `previous` is the one before |
| `~/.local/share/cudaexplorer/data/` | your store and people's workspaces: kernels, builds, runs and captures |
| `~/.local/share/cudaexplorer/snapshots/` | the store as an older release left it |
| `~/.local/share/cudaexplorer/door/` | the front door's people, logins and invites |
| `~/.local/share/cudaexplorer/door-snapshots/` | copies of `door/`, newest 48 |
| `~/.local/share/cudaexplorer/logs/` | the service's logs, which hold no secret |
| `~/.config/cudaexplorer/` | the settings (`install.json`) and the secrets, each mode 600 |
| `~/.config/systemd/user/cudaexplorer.service` and `~/.local/bin/cudaexplorer` | the unit and the command |

Keep `~/.config/cudaexplorer` private: anyone who reads it can sign in as you.

## For developers

The self-host tests run on any machine with the CPU suite's environment:

```sh
uv run tests/extra.py extra-tests/selfhost extra-tests/gateway extra-tests/kernelbox/test_page_install_cell.py
```

Some of them need Linux, because they exercise systemd scopes, `/proc`, `ss`, user namespaces or cgroups, and skip
or fail elsewhere. The gateway's parity tests (`extra-tests/gateway/test_kg_edge_parity.py`) need a kg-edge build
from `make kg-edge`, and `make native-tests` runs kg-edge's own Rust tests with the other workspaces.
